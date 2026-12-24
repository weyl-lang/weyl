//! Linked-cluster evaluation over connected sets of perturbation operators.
//!
//! Two perturbation operators are adjacent when they act on each other
//! ([`Dynamics::interacts`]); a cluster is a connected set of operators. The vacuum energy
//! of a set of operators is additive over its connected components, and so is the reduced
//! one-particle amplitude `⟨q|H_eff|p⟩ − δ_{pq} ⟨0|H_eff|0⟩`. By inclusion and exclusion the
//! part of either that no proper subset accounts for is the sum over the operator
//! sequences that use every operator of the set at least once, and that part vanishes
//! unless the set is connected. Hence, per unit cell of the infinite lattice,
//!
//! `e_k = Σ_C W_vac(C)`, `t_δ = Σ_C Σ_{q − p = δ} W(C; p → q)`,
//!
//! where `C` runs over the clusters of at most `k` operators, one per translation class,
//! and `W` counts the order-`k` sequences that use all of `C`. The lattice is represented
//! by a periodic box that no cluster of the requested order can wrap around; the
//! representative of a class is the cluster whose first operator, by row, then cell, then
//! kind, is anchored in the origin cell.

use super::*;

/// The periodic box of an expansion, and where its cells lie relative to the origin cell.
struct Frame {
    size: StripSize,
    /// Rows of the box.
    rows: i32,
    /// Cells a cluster can extend from the origin, plus the margin around it.
    window: i32,
    open: bool,
}

impl Frame {
    /// The box for clusters of at most `max_order` operators.
    fn new(
        sir: &SirModel,
        lattice: &Lattice,
        roles: &ParamRoles,
        max_order: u32,
    ) -> Result<Self, ClusterError> {
        if lattice.topology == Topology::Cylinder && !lattice.chain {
            return Err(ClusterError::Unsupported(
                "operator-graph clusters on a strip with boundaries (they need a lattice that is translation invariant in every direction)".to_string(),
            ));
        }
        if max_order as usize > MAX_MARKED {
            return Err(ClusterError::Unsupported(format!(
                "order {max_order} on operator-graph clusters (at most {MAX_MARKED})"
            )));
        }
        if let Some(lc) = lattice
            .open_chain_length()
            .map_err(ClusterError::Unsupported)?
        {
            return Ok(Self {
                size: StripSize { lc, wc: 0 },
                rows: 1,
                window: lc,
                open: true,
            });
        }
        let reach = reach_of(sir, roles);
        let span = reach.span();
        let bound = i32::try_from(span.saturating_mul(2).saturating_add(1))
            .map_err(|_| ClusterError::Overflow("interaction range".to_string()))?;
        let side = bound.saturating_mul(2).saturating_add(3);
        let probe = StripSize {
            lc: side,
            wc: side - 1,
        };
        let prep = prepare_within(sir, lattice, roles, probe, 1, 1)?;
        let (strip, dyn_) = &prep.models[0];
        let rows = strip.wc + 1;
        let mut range = 1;
        for (a, x) in strip.v.iter().enumerate() {
            if (x.cell, x.row) != (0, 0) {
                continue;
            }
            for (b, y) in strip.v.iter().enumerate() {
                if dyn_.interacts(a, b) {
                    range = range
                        .max(y.cell.min(side - y.cell))
                        .max(y.row.min(rows - y.row));
                }
            }
        }
        if range > bound {
            return Err(ClusterError::Stabilizer(format!(
                "perturbation operators {range} cells apart interact, beyond the geometric bound {bound}"
            )));
        }
        let extent = (max_order.max(1) as i32 - 1).saturating_mul(range);
        let window = extent.saturating_add(bound).saturating_add(1);
        let lc = window.saturating_mul(2).saturating_add(1);
        let wc = if lattice.chain { 0 } else { window + bound + 1 };
        Ok(Self {
            size: StripSize { lc, wc },
            rows: wc + 1,
            window,
            open: false,
        })
    }

    /// Position of a box cell relative to the origin cell.
    fn unwrap(&self, cell: i32, row: i32) -> Shift {
        let x = if cell > self.window {
            cell - self.size.lc
        } else {
            cell
        };
        let y = if row > self.window {
            row - self.rows
        } else {
            row
        };
        [x, y]
    }
}

/// The clusters of at most `max_size` operators, one per translation class, each sorted.
fn clusters(
    strip: &StripModel,
    dyn_: &Dynamics,
    frame: &Frame,
    max_size: usize,
) -> Vec<Vec<usize>> {
    let n = strip.v.len();
    // Translation-invariant position of every operator: row, cell, kind within the cell.
    let mut kinds: BTreeMap<(i32, i32), usize> = BTreeMap::new();
    let position: Vec<(i32, i32, usize)> = strip
        .v
        .iter()
        .map(|op| {
            let kind = kinds.entry((op.cell, op.row)).or_insert(0);
            *kind += 1;
            let [x, y] = frame.unwrap(op.cell, op.row);
            (y, x, *kind - 1)
        })
        .collect();
    // Operators a cluster rooted at the origin can hold.
    let near: Vec<usize> = (0..n)
        .filter(|&o| position[o] >= (0, 0, 0) && position[o].0 < frame.window)
        .filter(|&o| position[o].1.abs() < frame.window)
        .collect();
    let mut adjacent: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, &a) in near.iter().enumerate() {
        for &b in &near[i + 1..] {
            if dyn_.interacts(a, b) {
                adjacent[a].push(b);
                adjacent[b].push(a);
            }
        }
    }

    struct Walk<'a> {
        adjacent: &'a [Vec<usize>],
        max_size: usize,
        blocked: Vec<bool>,
        members: Vec<usize>,
        out: Vec<Vec<usize>>,
    }
    impl Walk<'_> {
        /// Every connected extension of `members` by operators of `frontier` and beyond.
        /// `blocked` holds the members, their neighbours, and the operators before the root.
        fn extend(&mut self, mut frontier: Vec<usize>) {
            let mut cluster = self.members.clone();
            cluster.sort_unstable();
            self.out.push(cluster);
            if self.members.len() == self.max_size {
                return;
            }
            while let Some(w) = frontier.pop() {
                let mut next = frontier.clone();
                let mut fresh = Vec::new();
                for &u in &self.adjacent[w] {
                    if !self.blocked[u] {
                        self.blocked[u] = true;
                        fresh.push(u);
                        next.push(u);
                    }
                }
                self.members.push(w);
                self.extend(next);
                self.members.pop();
                for u in fresh {
                    self.blocked[u] = false;
                }
            }
        }
    }

    let mut walk = Walk {
        adjacent: &adjacent,
        max_size,
        blocked: vec![false; n],
        members: Vec::new(),
        out: Vec::new(),
    };
    if max_size == 0 {
        return walk.out;
    }
    for &root in near
        .iter()
        .filter(|&&o| frame.open || (position[o].0 == 0 && position[o].1 == 0))
    {
        walk.blocked = (0..n).map(|o| position[o] <= position[root]).collect();
        let mut frontier = Vec::new();
        for &u in &adjacent[root] {
            if !walk.blocked[u] {
                walk.blocked[u] = true;
                frontier.push(u);
            }
        }
        walk.members = vec![root];
        walk.extend(frontier);
    }
    walk.out
}

/// The one-particle band of the box.
struct Band {
    template: SmolStr,
    /// One state per unit cell: its position, its `H₀` term and the state itself.
    members: Vec<(Shift, usize, Key)>,
    /// Every state of one quantum with a single violated term.
    one_quantum: Vec<(usize, Key)>,
}

impl Band {
    fn find(prep: &Prepared, frame: &Frame, roles: &ParamRoles) -> Result<Self, ClusterError> {
        let (strip, dyn_) = &prep.models[0];
        let mut bands: BTreeMap<SmolStr, Vec<(Shift, usize, Key)>> = BTreeMap::new();
        let mut one_quantum = Vec::new();
        for (t, term) in dyn_.terms.iter().enumerate() {
            if term.cost != 1 {
                continue;
            }
            let Some(key) = dyn_.single_excitation(t) else {
                continue;
            };
            one_quantum.push((t, key.clone()));
            if prep.costs_by_assignment.iter().all(|costs| costs[t] == 1) {
                let (cell, row) = strip.h0_cells[term.term_index];
                bands
                    .entry(strip.h0_templates[term.term_index].clone())
                    .or_default()
                    .push((frame.unwrap(cell, row), t, key));
            }
        }
        bands.retain(|_, members| {
            members
                .iter()
                .any(|(_, t, _)| dyn_.ops.iter().any(|op| op.affected.contains(t)))
        });
        let (template, members) = match bands.len() {
            1 => bands.into_iter().next().expect("one band"),
            0 => {
                return Err(ClusterError::Unsupported(format!(
                    "no unperturbed term that the perturbation toggles has a single violation of energy ε₀ = {} for every value of {:?}; there is no one-particle band",
                    dyn_.epsilon_0, roles.integers
                )));
            }
            _ => {
                return Err(ClusterError::Unsupported(format!(
                    "several one-particle bands of energy ε₀ ({}); the single-band formula does not apply",
                    bands
                        .keys()
                        .map(|n| format!("`{n}`"))
                        .collect::<Vec<_>>()
                        .join(", ")
                )));
            }
        };
        let cells: std::collections::BTreeSet<Shift> = members.iter().map(|(c, _, _)| *c).collect();
        let states: std::collections::BTreeSet<&Key> = members.iter().map(|(_, _, k)| k).collect();
        let expected = frame.size.lc as usize * frame.rows as usize;
        if members.len() != expected || cells.len() != expected || states.len() != expected {
            return Err(ClusterError::Unsupported(format!(
                "the one-particle band `{template}` does not have exactly one state per unit cell"
            )));
        }
        Ok(Self {
            template,
            members,
            one_quantum,
        })
    }
}

/// Whether operator `o` acts differently on the state with the single violation `(t, key)`
/// than on the vacuum: it toggles the violated term, or its sign depends on it.
fn touches(dyn_: &Dynamics, o: usize, t: usize, key: &[u64]) -> bool {
    let op = &dyn_.ops[o];
    let state_words = dyn_.words - 1;
    op.affected.contains(&t) || parity_and(&op.sign[..state_words], &key[..state_words]) == 1
}

/// What one cluster contributes at one order, by monomial index.
struct Weight {
    vacuum: Vec<Rational>,
    hops: BTreeMap<(Shift, usize), Rational>,
    stats: EvalStats,
}

struct Evaluation<'a> {
    dyn_: &'a Dynamics,
    tables: &'a PcutExpansion,
    plan: &'a OrderPlan,
    band: Option<&'a Band>,
    deadline: Option<Instant>,
}

impl Evaluation<'_> {
    /// The order-`k` sequences that use every operator of `ops`: their vacuum expectation,
    /// and their reduced amplitudes on the band. `None` when the deadline passed.
    fn weight(&self, ops: &[usize]) -> Result<Option<Weight>, ClusterError> {
        let Evaluation {
            dyn_,
            tables,
            plan,
            band,
            deadline,
        } = *self;
        let radius = (plan.k - 1) / 2;
        let n_mono = plan.monomials.len();
        let required = Marks::Each.required(ops.len());
        let mut stats = EvalStats {
            segments: 1,
            ..EvalStats::default()
        };

        let (kernel, _) = dyn_.compact(&dyn_.zero_key(), ops, Marks::Each);
        let zero = kernel.zero_key();
        let ball = Ball::build(&kernel, std::slice::from_ref(&zero), radius, 1 << 21);
        let mut roots = FxHashMap::default();
        roots.insert(zero.clone(), Gauss { re: 1, im: 0 });
        let mut targets = FxHashMap::default();
        targets.insert(kernel.tagged(&zero, required), 0usize);
        let Some(out) = plan.run(OrderInput {
            dyn_: &kernel,
            tables,
            ball: &ball,
            roots: &roots,
            targets: &targets,
            mode: Mode::VacuumCluster,
            required,
            deadline,
        })?
        else {
            return Ok(None);
        };
        stats.absorb(&out.stats);
        let vacuum = out.values;
        let mut hops: BTreeMap<(Shift, usize), Rational> = BTreeMap::new();
        let Some(band) = band else {
            return Ok(Some(Weight {
                vacuum,
                hops,
                stats,
            }));
        };

        let touched = |t: usize, key: &[u64]| ops.iter().any(|&o| touches(dyn_, o, t, key));
        let mut pending: Vec<usize> = (0..band.members.len())
            .filter(|&i| touched(band.members[i].1, &band.members[i].2))
            .collect();
        // Particles the cluster cannot move between sit in different coordinates: one
        // search per set of starts that share them.
        while let Some(&first) = pending.first() {
            let (kernel, proj) = dyn_.compact(&band.members[first].2, ops, Marks::Each);
            let in_reach: Vec<(usize, Key)> = band
                .members
                .iter()
                .enumerate()
                .filter_map(|(i, (_, _, key))| proj.project(key).map(|compact| (i, compact)))
                .collect();
            let starts: Vec<&(usize, Key)> = in_reach
                .iter()
                .filter(|(i, _)| pending.contains(i))
                .collect();
            pending.retain(|i| !starts.iter().any(|(j, _)| i == j));
            let seeds: Vec<Key> = band
                .one_quantum
                .iter()
                .filter(|(t, key)| touched(*t, key))
                .filter_map(|(_, key)| proj.project(key))
                .collect();
            let ball = Ball::build(&kernel, &seeds, radius, 1 << 21);
            stats.ball_states = stats.ball_states.max(ball.dist.len() as u64);
            stats.ball_radius = stats.ball_radius.max(ball.radius);
            let n_targets = in_reach.len();
            let mut roots = FxHashMap::default();
            let mut targets = FxHashMap::default();
            for (pi, (_, key)) in starts.iter().enumerate() {
                let tag = pi as u64 + 1;
                roots.insert(kernel.tagged(key, tag), Gauss { re: 1, im: 0 });
                for (ti, (_, target)) in in_reach.iter().enumerate() {
                    targets.insert(kernel.tagged(target, tag | required), pi * n_targets + ti);
                }
            }
            let Some(out) = plan.run_sparse(
                OrderInput {
                    dyn_: &kernel,
                    tables,
                    ball: &ball,
                    roots: &roots,
                    targets: &targets,
                    mode: Mode::OneParticle,
                    required,
                    deadline,
                },
                starts.len() * n_targets,
            )?
            else {
                return Ok(None);
            };
            stats.absorb(&out.stats);
            for (j, v) in out.values.iter().enumerate() {
                let (slot, mi) = (j / n_mono, j % n_mono);
                let p = starts[slot / n_targets].0;
                let q = in_reach[slot % n_targets].0;
                let v = if q == p { v - &vacuum[mi] } else { v.clone() };
                if v.is_zero() {
                    continue;
                }
                let (from, to) = (band.members[p].0, band.members[q].0);
                let entry = hops
                    .entry(([to[0] - from[0], to[1] - from[1]], mi))
                    .or_insert_with(Rational::zero);
                *entry = &*entry + &v;
            }
        }
        hops.retain(|_, v| !v.is_zero());
        Ok(Some(Weight {
            vacuum,
            hops,
            stats,
        }))
    }
}

/// The sum of the weights of `clusters` at the order of `eval.plan`, evaluated side by
/// side. `None` when the deadline passed.
fn order_sum(
    eval: &Evaluation<'_>,
    clusters: &[&Vec<usize>],
    workers: usize,
) -> Result<Option<Weight>, ClusterError> {
    let n_mono = eval.plan.monomials.len();
    let empty = || Weight {
        vacuum: vec![Rational::zero(); n_mono],
        hops: BTreeMap::new(),
        stats: EvalStats::default(),
    };
    let cursor = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let work = || -> (Weight, Option<(usize, ClusterError)>, bool) {
        let mut sum = empty();
        loop {
            if stop.load(Ordering::Relaxed) {
                return (sum, None, true);
            }
            let i = cursor.fetch_add(1, Ordering::Relaxed);
            let Some(ops) = clusters.get(i) else {
                return (sum, None, false);
            };
            match eval.weight(ops) {
                Ok(Some(part)) => {
                    for (total, v) in sum.vacuum.iter_mut().zip(&part.vacuum) {
                        *total = &*total + v;
                    }
                    for (key, v) in part.hops {
                        let entry = sum.hops.entry(key).or_insert_with(Rational::zero);
                        *entry = &*entry + &v;
                    }
                    sum.stats.absorb(&part.stats);
                }
                Ok(None) => {
                    stop.store(true, Ordering::Relaxed);
                    return (sum, None, true);
                }
                Err(e) => {
                    stop.store(true, Ordering::Relaxed);
                    return (sum, Some((i, e)), true);
                }
            }
        }
    };
    let parts: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers.min(clusters.len()).max(1))
            .map(|_| scope.spawn(work))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("cluster worker panicked"))
            .collect()
    });
    let mut total = empty();
    let mut first_err: Option<(usize, ClusterError)> = None;
    let mut cut_short = false;
    for (part, err, stopped) in parts {
        cut_short |= stopped;
        if let Some((i, e)) = err
            && first_err.as_ref().is_none_or(|(j, _)| i < *j)
        {
            first_err = Some((i, e));
        }
        for (sum, v) in total.vacuum.iter_mut().zip(&part.vacuum) {
            *sum = &*sum + v;
        }
        for (key, v) in part.hops {
            let entry = total.hops.entry(key).or_insert_with(Rational::zero);
            *entry = &*entry + &v;
        }
        total.stats.absorb(&part.stats);
    }
    if let Some((_, e)) = first_err {
        return Err(e);
    }
    total.hops.retain(|_, v| !v.is_zero());
    Ok((!cut_short).then_some(total))
}

/// The box, its dynamics and its clusters for an expansion through `max_order`.
struct Expansion {
    frame: Frame,
    prep: Prepared,
    clusters: Vec<Vec<usize>>,
}

impl Expansion {
    fn new(
        sir: &SirModel,
        lattice: &Lattice,
        roles: &ParamRoles,
        max_order: u32,
    ) -> Result<Self, ClusterError> {
        let frame = Frame::new(sir, lattice, roles, max_order)?;
        let prep = prepare_within(
            sir,
            lattice,
            roles,
            frame.size,
            max_order,
            max_order.max(1) as usize,
        )?;
        let (strip, dyn_) = &prep.models[0];
        let clusters = clusters(strip, dyn_, &frame, max_order as usize);
        Ok(Self {
            frame,
            prep,
            clusters,
        })
    }

    /// The sum over the clusters of at most `k` operators at order `k`.
    fn order(
        &self,
        tables: &PcutExpansion,
        k: u32,
        band: Option<&Band>,
        opts: &EvalOpts,
    ) -> Result<Option<(OrderPlan, Weight)>, ClusterError> {
        let single = EvalOpts {
            threads: Some(1),
            ..opts.clone()
        };
        let plan = OrderPlan::new(&self.prep, tables, k, &single)?;
        let eval = Evaluation {
            dyn_: &self.prep.models[0].1,
            tables,
            plan: &plan,
            band,
            deadline: opts.deadline,
        };
        let clusters: Vec<&Vec<usize>> = self
            .clusters
            .iter()
            .filter(|c| c.len() <= k as usize)
            .collect();
        let sum = order_sum(&eval, &clusters, opts.workers())?;
        Ok(sum.map(|sum| (plan, sum)))
    }
}

/// The per-cell vacuum energy from operator-graph clusters.
pub(super) fn vacuum(
    sir: &SirModel,
    lattice: &Lattice,
    roles: &ParamRoles,
    max_order: u32,
    tables: &PcutExpansion,
    opts: &EvalOpts,
    prefix: Option<VacuumSeries>,
) -> Result<VacuumSeries, ClusterError> {
    let max_order = max_order.min(tables.max_order());
    let expansion = Expansion::new(sir, lattice, roles, max_order)?;
    let dyn_ = &expansion.prep.models[0].1;
    let cells = i64::from(expansion.frame.size.lc) * i64::from(expansion.frame.rows);
    let mut sum = VacuumSum::new(dyn_, cells, roles, EvalStats::default())?;
    if let Some(old) = prefix.filter(|v| {
        OrderLog::resumable(v.reached, &v.primes_per_order, max_order, opts)
            && v.epsilon_0 == dyn_.epsilon_0
    }) {
        sum.resume(old);
    }
    for k in sum.log.reached + 1..=max_order {
        if opts.deadline.is_some_and(|d| Instant::now() > d) {
            break;
        }
        let t0 = Instant::now();
        let Some((plan, order)) = expansion.order(tables, k, None, opts)? else {
            break;
        };
        sum.log.stats.absorb(&order.stats);
        let density = order.vacuum.into_iter().map(|value| {
            if expansion.frame.open {
                value / Rational::from_i64(cells)
            } else {
                value
            }
        });
        sum.push(k, &plan, density, t0);
    }
    Ok(sum.finish(&expansion.prep, roles, expansion.frame.size, max_order))
}

/// The one-particle hopping amplitudes from operator-graph clusters. The vacuum energy the
/// same clusters give must reproduce `vacuum`; this is checked at every order.
#[allow(clippy::too_many_arguments)]
pub(super) fn hopping(
    sir: &SirModel,
    lattice: &Lattice,
    roles: &ParamRoles,
    max_order: u32,
    tables: &PcutExpansion,
    vacuum: &VacuumSeries,
    opts: &EvalOpts,
    prefix: Option<HoppingSeries>,
) -> Result<HoppingSeries, ClusterError> {
    let max_order = max_order.min(tables.max_order());
    let expansion = Expansion::new(sir, lattice, roles, max_order)?;
    let dyn_ = &expansion.prep.models[0].1;
    let band = Band::find(&expansion.prep, &expansion.frame, roles)?;
    let mut sum = HoppingSum::new(dyn_.epsilon_0, roles);
    if let Some(old) = prefix.filter(|h| {
        OrderLog::resumable(h.reached, &h.primes_per_order, max_order, opts)
            && h.band == band.template
            && h.epsilon_0 == dyn_.epsilon_0
    }) {
        sum.resume(old);
    }
    for k in sum.log.reached + 1..=max_order {
        if opts.deadline.is_some_and(|d| Instant::now() > d) {
            break;
        }
        let t0 = Instant::now();
        let Some((plan, order)) = expansion.order(tables, k, Some(&band), opts)? else {
            break;
        };
        sum.log.stats.absorb(&order.stats);
        for (mono, value) in plan.monomials.iter().zip(&order.vacuum) {
            let expected = vacuum
                .terms
                .get(mono)
                .cloned()
                .unwrap_or_else(Rational::zero);
            if *value != expected && crate::fault::self_checks_enabled() {
                return Err(ClusterError::Stabilizer(format!(
                    "the order-{k} vacuum energy per cell at exponents {mono:?} is {value} from the clusters of the one-particle block but {expected} in the vacuum series"
                )));
            }
        }
        for ((d, mi), v) in order.hops {
            sum.add(k, d, &plan.monomials[mi], v);
        }
        sum.log.record(k, &plan, t0);
    }
    sum.finish(
        &expansion.prep,
        roles,
        expansion.frame.size,
        max_order,
        (band.template, 0),
    )
}
