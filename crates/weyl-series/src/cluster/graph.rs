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

/// Boundary geometry of an operator-graph expansion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpenMode {
    /// Periodic in every direction (infinite lattice).
    Periodic,
    /// Open chain of fixed length `L`.
    FixedOpen,
    /// Open chain of symbolic length `L`: `E₀(L) = L · e₀ + e_end`, where `mid` is an
    /// interior anchor cell isolated from both endpoints through `max_order`.
    SymbolicOpen { mid: i32 },
}

impl OpenMode {
    fn is_open(self) -> bool {
        !matches!(self, Self::Periodic)
    }
}

/// The periodic box of an expansion, and where its cells lie relative to the origin cell.
struct Frame {
    size: StripSize,
    /// Rows of the box.
    rows: i32,
    /// Cells a cluster can extend from the origin, plus the margin around it.
    window: i32,
    mode: OpenMode,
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
                mode: OpenMode::FixedOpen,
            });
        }
        let symbolic_open = lattice.symbolic_open_chain();
        let reach = reach_of(sir, roles);
        let span = reach.span();
        let bound = i32::try_from(span.saturating_mul(2).saturating_add(1))
            .map_err(|_| ClusterError::Overflow("interaction range".to_string()))?;
        let side = bound.saturating_mul(2).saturating_add(3);
        let probe = StripSize {
            lc: side,
            wc: if symbolic_open { 0 } else { side - 1 },
        };
        let prep = prepare_within(sir, lattice, roles, probe, 1, 1)?;
        let (strip, dyn_) = &prep.models[0];
        let rows = strip.wc + 1;
        let anchor_cell = if symbolic_open { bound + 1 } else { 0 };
        let mut range = 1;
        for (a, x) in strip.v.iter().enumerate() {
            if (x.cell, x.row) != (anchor_cell, 0) {
                continue;
            }
            for (b, y) in strip.v.iter().enumerate() {
                if dyn_.interacts(a, b) {
                    if symbolic_open {
                        range = range.max((y.cell - anchor_cell).abs());
                    } else {
                        range = range
                            .max(y.cell.min(side - y.cell))
                            .max(y.row.min(rows - y.row));
                    }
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
        if symbolic_open {
            return Ok(Self {
                size: StripSize { lc, wc: 0 },
                rows: 1,
                window: lc,
                mode: OpenMode::SymbolicOpen { mid: window },
            });
        }
        let wc = if lattice.chain { 0 } else { window + bound + 1 };
        Ok(Self {
            size: StripSize { lc, wc },
            rows: wc + 1,
            window,
            mode: OpenMode::Periodic,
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

/// One point-group symmetry of the infinite periodic lattice model.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PointSym {
    /// Crystal symmetry on `(cell, sublattice)`.
    crystal: weyl_rep::crystal::Symmetry,
    /// Linear action on cell coordinates `[x, y]`.
    linear: [[i32; 2]; 2],
    /// Action on each perturbation template `k` anchored at `(0, 0)`:
    /// `g(T_k + R) = T_{next_k} + (linear * R + shift)`.
    v_map: Vec<(Shift, usize)>,
    /// Action on each `H₀` template index at `(0, 0)` (maps `m` to `next_m`).
    h0_map: Vec<usize>,
}

/// One orbit of translation-class clusters under a lattice point group.
#[derive(Debug, Clone)]
struct Orbit {
    /// Box operator indices of the representative cluster (sorted).
    ops: Vec<usize>,
    /// Linear transforms `A_g` mapping the representative onto each distinct cluster in its orbit.
    transforms: Vec<[[i32; 2]; 2]>,
}

type FactorList = Vec<(Shift, u32, weyl_canonical::PauliAxis)>;
type OpPos = (i32, i32, usize);

fn apply_linear(mat: [[i32; 2]; 2], v: Shift) -> Shift {
    [
        mat[0][0] * v[0] + mat[0][1] * v[1],
        mat[1][0] * v[0] + mat[1][1] * v[1],
    ]
}

fn apply_factors(
    g: &weyl_rep::crystal::Symmetry,
    factors: &[(Shift, u32, weyl_canonical::PauliAxis)],
) -> FactorList {
    let mut out: FactorList = factors
        .iter()
        .map(|&([x, y], s, axis)| {
            let ([u, v, _], t) = g.apply(([x, y, 0], s));
            ([u, v], t, axis)
        })
        .collect();
    out.sort_unstable();
    out
}

/// If `img` is a cell translation of `target`, return the shift `s` with `target + s == img`.
fn match_shifted(
    target: &[(Shift, u32, weyl_canonical::PauliAxis)],
    img: &[(Shift, u32, weyl_canonical::PauliAxis)],
) -> Option<Shift> {
    if target.len() != img.len() {
        return None;
    }
    let Some(&(t0, _, _)) = target.first() else {
        return Some([0, 0]);
    };
    let (i0, _, _) = img[0];
    let shift = [i0[0] - t0[0], i0[1] - t0[1]];
    target
        .iter()
        .zip(img)
        .all(|(&(tp, ts, ta), &(ip, is_, ia))| {
            ts == is_ && ta == ia && tp[0] + shift[0] == ip[0] && tp[1] + shift[1] == ip[1]
        })
        .then_some(shift)
}

fn decode_word_factors(word: &PauliWord, frame: &Frame, n_sub: u32) -> FactorList {
    let mut factors: FactorList = word
        .entries()
        .map(|(q, axis)| {
            let s = q % n_sub;
            let rem = (q / n_sub) as i32;
            let row = rem % frame.rows;
            let cell = rem / frame.rows;
            (frame.unwrap(cell, row), s, axis)
        })
        .collect();
    factors.sort_unstable();
    factors
}

fn decode_relative_factors(
    word: &PauliWord,
    origin: Shift,
    frame: &Frame,
    n_sub: u32,
) -> FactorList {
    let lc = frame.size.lc;
    let rows = frame.rows;
    let mut factors: FactorList = word
        .entries()
        .map(|(q, axis)| {
            let s = q % n_sub;
            let rem = (q / n_sub) as i32;
            let row = rem % rows;
            let cell = rem / rows;
            let dx = (cell - origin[0]).rem_euclid(lc);
            let dy = (row - origin[1]).rem_euclid(rows);
            let sx = if dx > lc / 2 { dx - lc } else { dx };
            let sy = if dy > rows / 2 { dy - rows } else { dy };
            ([sx, sy], s, axis)
        })
        .collect();
    factors.sort_unstable();
    factors
}

/// Exact point-group symmetries of the infinite periodic model `(H₀, V)`.
fn point_group(prep: &Prepared, lattice: &Lattice, frame: &Frame) -> Vec<PointSym> {
    if frame.mode.is_open() {
        return Vec::new();
    }
    let (strip0, dyn0) = &prep.models[0];
    // When logical qubits exist, Evaluation::weight evaluates in the specific tableau state
    // with logical bits zero; a lattice symmetry can map that state to another logical sector
    // with different logical-Z-dependent diagonal amplitudes.
    if dyn0.n_logical != 0 {
        return Vec::new();
    }
    let cells = frame.size.lc as usize * frame.rows as usize;
    if cells == 0 || strip0.n_qubits == 0 || !strip0.n_qubits.is_multiple_of(cells) {
        return Vec::new();
    }
    let n_sub = (strip0.n_qubits / cells) as u32;

    // Collect `v` templates anchored at `(0, 0)` and verify every cell has the same template count.
    let v0_indices: Vec<usize> = strip0
        .v
        .iter()
        .enumerate()
        .filter(|(_, op)| (op.cell, op.row) == (0, 0))
        .map(|(i, _)| i)
        .collect();
    let n_kinds = v0_indices.len();
    if n_kinds == 0 || strip0.v.len() != n_kinds * cells {
        return Vec::new();
    }
    let mut per_cell = vec![0usize; cells];
    for op in &strip0.v {
        let idx = op.cell as usize * frame.rows as usize + op.row as usize;
        per_cell[idx] += 1;
    }
    if per_cell.iter().any(|&c| c != n_kinds) {
        return Vec::new();
    }

    struct VTmpl {
        var: usize,
        phase: Phase,
        coeffs: Vec<Rational>,
        factors: FactorList,
    }
    let v_tmpls: Vec<VTmpl> = v0_indices
        .iter()
        .map(|&idx| {
            let op0 = &strip0.v[idx];
            VTmpl {
                var: op0.var,
                phase: op0.phase,
                coeffs: prep
                    .models
                    .iter()
                    .map(|(s, _)| s.v[idx].coeff.clone())
                    .collect(),
                factors: decode_word_factors(&op0.word, frame, n_sub),
            }
        })
        .collect();

    let h0_indices: Vec<usize> = strip0
        .h0_cells
        .iter()
        .enumerate()
        .filter(|(_, c)| **c == (0, 0))
        .map(|(i, _)| i)
        .collect();
    if h0_indices.is_empty() || strip0.h0.len() != h0_indices.len() * cells {
        return Vec::new();
    }
    struct H0Tmpl {
        phase: Phase,
        weights: Vec<u64>,
        factors: FactorList,
    }
    let h0_tmpls: Vec<H0Tmpl> = h0_indices
        .iter()
        .map(|&idx| {
            let t0 = &strip0.h0[idx];
            H0Tmpl {
                phase: t0.phase,
                weights: prep.models.iter().map(|(s, _)| s.h0[idx].weight).collect(),
                factors: decode_word_factors(&t0.word, frame, n_sub),
            }
        })
        .collect();

    let mut bonds: Vec<(u32, u32, [i32; 3])> = Vec::new();
    for factors in h0_tmpls
        .iter()
        .map(|t| &t.factors)
        .chain(v_tmpls.iter().map(|t| &t.factors))
    {
        for i in 0..factors.len() {
            for j in i + 1..factors.len() {
                let (pi, si, _) = factors[i];
                let (pj, sj, _) = factors[j];
                bonds.push((si, sj, [pj[0] - pi[0], pj[1] - pi[1], 0]));
            }
        }
    }
    if bonds.is_empty() {
        return Vec::new();
    }

    let rank = if lattice.chain { 1 } else { 2 };
    let candidates = weyl_rep::crystal::point_group(n_sub, rank, bonds);
    let mut syms: Vec<PointSym> = Vec::new();
    'cand: for g in candidates {
        let mut h0_map = Vec::with_capacity(h0_tmpls.len());
        let mut used_h0 = vec![false; h0_tmpls.len()];
        for t in &h0_tmpls {
            let img = apply_factors(&g, &t.factors);
            let found = h0_tmpls.iter().enumerate().find(|&(m, other)| {
                !used_h0[m]
                    && other.phase == t.phase
                    && other.weights == t.weights
                    && match_shifted(&other.factors, &img).is_some()
            });
            let Some((m, _)) = found else {
                continue 'cand;
            };
            used_h0[m] = true;
            h0_map.push(m);
        }

        let mut v_map = Vec::with_capacity(v_tmpls.len());
        let mut used_v = vec![false; v_tmpls.len()];
        for t in &v_tmpls {
            let img = apply_factors(&g, &t.factors);
            let found = v_tmpls.iter().enumerate().find_map(|(k, other)| {
                if !used_v[k]
                    && other.var == t.var
                    && other.phase == t.phase
                    && other.coeffs == t.coeffs
                {
                    match_shifted(&other.factors, &img).map(|shift| (shift, k))
                } else {
                    None
                }
            });
            let Some((shift, k)) = found else {
                continue 'cand;
            };
            used_v[k] = true;
            v_map.push((shift, k));
        }

        let linear = [
            [g.linear[0][0], g.linear[0][1]],
            [g.linear[1][0], g.linear[1][1]],
        ];
        syms.push(PointSym {
            crystal: g,
            linear,
            v_map,
            h0_map,
        });
    }

    // Verify closure under composition; fall back to trivial if not a closed subgroup.
    let closed = syms.iter().all(|a| {
        syms.iter().all(|b| {
            let c = a.crystal.compose(&b.crystal);
            syms.iter().any(|s| s.crystal == c)
        })
    });
    if !closed {
        return Vec::new();
    }
    syms
}

/// Filter `group` to the subgroup that also leaves the one-particle band basis covariant
/// with a uniform phase across all unit cells, so `W(g(C); g(p) → g(q)) = W(C; p → q)`.
fn band_point_group(
    group: &[PointSym],
    prep: &Prepared,
    frame: &Frame,
    band: &Band,
) -> Vec<PointSym> {
    if group.len() <= 1 || frame.mode.is_open() {
        return Vec::new();
    }
    let (strip0, _) = &prep.models[0];
    let cells = frame.size.lc as usize * frame.rows as usize;
    if cells == 0 || strip0.n_qubits == 0 || !strip0.n_qubits.is_multiple_of(cells) {
        return Vec::new();
    }
    let n_sub = (strip0.n_qubits / cells) as u32;
    let h0_templates_at_0: Vec<&SmolStr> = strip0
        .h0_cells
        .iter()
        .enumerate()
        .filter(|(_, c)| **c == (0, 0))
        .map(|(i, _)| &strip0.h0_templates[i])
        .collect();
    let Ok(rule) = DeltaQRule::from_weighted_terms(strip0.n_qubits, &strip0.h0) else {
        return Vec::new();
    };
    let tab = rule.tableau();
    let destabs = tab.destabilizers();
    let mut common_destab: Option<(Phase, FactorList)> = None;
    for &(origin, _, ref key) in &band.members {
        let mut phase = Phase::One;
        let mut word = PauliWord::identity();
        for (j, (dp, dw)) in destabs.iter().enumerate() {
            if key[j / 64] >> (j % 64) & 1 == 1 {
                let (p, prod) = word.mul_word(dw);
                phase = phase * *dp * p;
                word = prod;
            }
        }
        let rel = decode_relative_factors(&word, origin, frame, n_sub);
        match &common_destab {
            None => common_destab = Some((phase, rel)),
            Some((p0, f0)) if *p0 == phase && *f0 == rel => {}
            Some(_) => return Vec::new(),
        }
    }
    let Some((_, local_destab)) = common_destab else {
        return Vec::new();
    };

    let filtered: Vec<PointSym> = group
        .iter()
        .filter(|sym| {
            let preserves_band = h0_templates_at_0
                .iter()
                .enumerate()
                .filter(|(_, name)| ***name == band.template)
                .all(|(m, _)| h0_templates_at_0[sym.h0_map[m]] == &band.template);
            if !preserves_band {
                return false;
            }
            let img = apply_factors(&sym.crystal, &local_destab);
            match_shifted(&local_destab, &img).is_some()
        })
        .cloned()
        .collect();

    let closed = filtered.iter().all(|a| {
        filtered.iter().all(|b| {
            let c = a.crystal.compose(&b.crystal);
            filtered.iter().any(|s| s.crystal == c)
        })
    });
    if !closed {
        return Vec::new();
    }
    filtered
}

fn trivial_orbits(clusters: &[Vec<usize>]) -> Vec<Orbit> {
    const ID: [[i32; 2]; 2] = [[1, 0], [0, 1]];
    clusters
        .iter()
        .map(|ops| Orbit {
            ops: ops.clone(),
            transforms: vec![ID],
        })
        .collect()
}

/// Group translation-class `clusters` into orbits under `group`.
fn build_orbits(
    clusters: &[Vec<usize>],
    position: &[(i32, i32, usize)],
    group: &[PointSym],
) -> Vec<Orbit> {
    if group.len() <= 1 || clusters.is_empty() {
        return trivial_orbits(clusters);
    }
    type ClusterKey = Vec<(i32, i32, usize)>;
    let mut keys: Vec<ClusterKey> = Vec::with_capacity(clusters.len());
    let mut key_to_idx: BTreeMap<ClusterKey, usize> = BTreeMap::new();
    for (idx, ops) in clusters.iter().enumerate() {
        let mut key: ClusterKey = ops.iter().map(|&o| position[o]).collect();
        key.sort_unstable();
        if key_to_idx.insert(key.clone(), idx).is_some() {
            return trivial_orbits(clusters);
        }
        keys.push(key);
    }
    let mut visited = vec![false; clusters.len()];
    let mut orbits = Vec::new();
    for idx in 0..clusters.len() {
        if visited[idx] {
            continue;
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut transforms = Vec::new();
        for sym in group {
            let mut img: ClusterKey = keys[idx]
                .iter()
                .map(|&(y, x, kind)| {
                    let (shift, next_kind) = sym.v_map[kind];
                    let [nx, ny] = apply_linear(sym.linear, [x, y]);
                    (ny + shift[1], nx + shift[0], next_kind)
                })
                .collect();
            img.sort_unstable();
            if let Some(&(y0, x0, _)) = img.first() {
                for (y, x, _) in &mut img {
                    *y -= y0;
                    *x -= x0;
                }
            }
            let Some(&member) = key_to_idx.get(&img) else {
                return trivial_orbits(clusters);
            };
            if seen.insert(member) {
                if visited[member] {
                    return trivial_orbits(clusters);
                }
                visited[member] = true;
                transforms.push(sym.linear);
            }
        }
        orbits.push(Orbit {
            ops: clusters[idx].clone(),
            transforms,
        });
    }
    orbits
}

/// The clusters of at most `max_size` operators, one per translation class, each sorted,
/// together with each box operator's translation-invariant `(row, cell, kind)` position.
fn clusters(
    strip: &StripModel,
    dyn_: &Dynamics,
    frame: &Frame,
    max_size: usize,
) -> (Vec<Vec<usize>>, Vec<OpPos>) {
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
        return (walk.out, position);
    }
    for &root in near
        .iter()
        .filter(|&&o| frame.mode.is_open() || (position[o].0 == 0 && position[o].1 == 0))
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
    (walk.out, position)
}

/// The one-particle band of the box.
struct Band {
    template: SmolStr,
    /// Number of distinct one-particle states per cell, independent of its geometry.
    dim: usize,
    /// Each state's position, its `H₀` term and the state itself.
    members: Vec<(Shift, usize, Key)>,
    /// Intra-cell index for each member, in H₀ template order.
    basis: Vec<usize>,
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
        // Distinct templates can span the same Q=1 eigenspace. Retain all
        // of them and recover basis indices from the original SIR order.
        let (template, mut members) = if bands.len() > 1 {
            let label = bands
                .keys()
                .map(SmolStr::as_str)
                .collect::<Vec<_>>()
                .join("+");
            (SmolStr::new(label), bands.into_values().flatten().collect())
        } else {
            single_band(bands, dyn_.epsilon_0, roles, |n| format!("`{n}`"))?
        };
        let cells = frame.size.lc as usize * frame.rows as usize;
        let states = members
            .iter()
            .map(|(_, _, k)| k)
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        // The SIR instantiates each translated template before the next. Recover
        // that order explicitly; the tableau need not retain the input ordering.
        members.sort_by_key(|(_, t, _)| dyn_.terms[*t].term_index);
        let mut counts = BTreeMap::<Shift, usize>::new();
        let basis = members
            .iter()
            .map(|(pos, _, _)| {
                let slot = counts.entry(*pos).or_default();
                *slot += 1;
                *slot - 1
            })
            .collect();
        let dim = counts.values().next().copied().unwrap_or(0);
        if dim == 0
            || counts.len() != cells
            || counts.values().any(|&n| n != dim)
            || states != members.len()
        {
            return Err(ClusterError::Unsupported(format!(
                "the one-particle band `{template}` must have the same number of distinct states in every unit cell"
            )));
        }
        Ok(Self {
            template,
            dim,
            members,
            basis,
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
type HopKey = ([usize; 2], Shift, usize, bool);
struct Weight {
    vacuum: Vec<Rational>,
    hops: BTreeMap<HopKey, Rational>,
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
        let mut hops: BTreeMap<HopKey, Rational> = BTreeMap::new();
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
                true,
            )?
            else {
                return Ok(None);
            };
            stats.absorb(&out.stats);
            for (j, v, imag) in out
                .values
                .iter()
                .enumerate()
                .map(|(j, v)| (j, v, false))
                .chain(out.imaginary.iter().map(|(&j, v)| (j, v, true)))
            {
                let (slot, mi) = (j / n_mono, j % n_mono);
                let p = starts[slot / n_targets].0;
                let q = in_reach[slot % n_targets].0;
                let v = if q == p && !imag {
                    v - &vacuum[mi]
                } else {
                    v.clone()
                };
                if v.is_zero() {
                    continue;
                }
                let (from, to) = (band.members[p].0, band.members[q].0);
                let entry = hops
                    .entry((
                        [band.basis[p], band.basis[q]],
                        [to[0] - from[0], to[1] - from[1]],
                        mi,
                        imag,
                    ))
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

/// The sum of the weights of `orbits` at the order of `eval.plan`, evaluated side by
/// side. `None` when the deadline passed.
fn order_sum(
    eval: &Evaluation<'_>,
    orbits: &[&Orbit],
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
            let Some(orbit) = orbits.get(i) else {
                return (sum, None, false);
            };
            match eval.weight(&orbit.ops) {
                Ok(Some(part)) => {
                    let mult = Rational::from_i64(orbit.transforms.len() as i64);
                    for (total, v) in sum.vacuum.iter_mut().zip(&part.vacuum) {
                        if !v.is_zero() {
                            *total = &*total + &(v * &mult);
                        }
                    }
                    for (&(pair, d, mi, imag), v) in &part.hops {
                        for &mat in &orbit.transforms {
                            let td = apply_linear(mat, d);
                            let entry = sum
                                .hops
                                .entry((pair, td, mi, imag))
                                .or_insert_with(Rational::zero);
                            *entry = &*entry + v;
                        }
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
        let handles: Vec<_> = (0..workers.min(orbits.len()).max(1))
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
    position: Vec<(i32, i32, usize)>,
    group: Vec<PointSym>,
    vacuum_orbits: Vec<Orbit>,
}

impl Expansion {
    fn new(
        sir: &SirModel,
        lattice: &Lattice,
        roles: &ParamRoles,
        max_order: u32,
        unreduced: bool,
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
        let (clusters, position) = clusters(strip, dyn_, &frame, max_order as usize);
        let group = if unreduced {
            Vec::new()
        } else {
            point_group(&prep, lattice, &frame)
        };
        let vacuum_orbits = build_orbits(&clusters, &position, &group);
        Ok(Self {
            frame,
            prep,
            clusters,
            position,
            group,
            vacuum_orbits,
        })
    }

    /// The sum over the orbits of at most `k` operators at order `k`.
    fn order(
        &self,
        tables: &PcutExpansion,
        k: u32,
        band: Option<&Band>,
        orbits: &[Orbit],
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
        let selected: Vec<&Orbit> = orbits
            .iter()
            .filter(|o| o.ops.len() <= k as usize)
            .collect();
        let sum = order_sum(&eval, &selected, opts.workers())?;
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
    let expansion = Expansion::new(sir, lattice, roles, max_order, opts.unreduced)?;
    let (strip0, dyn_) = &expansion.prep.models[0];
    let cells = i64::from(expansion.frame.size.lc) * i64::from(expansion.frame.rows);
    let mut sum = VacuumSum::new(dyn_, cells, roles, EvalStats::default())?;

    type EndpointState = (
        Vec<Rational>,
        BTreeMap<Vec<u32>, Rational>,
        Vec<(BTreeMap<SmolStr, i64>, i64)>,
    );
    let mut endpoint_state: Option<EndpointState> = if let OpenMode::SymbolicOpen { mid } =
        expansion.frame.mode
    {
        let bulk_e_ref = |strip: &StripModel| -> Result<i64, ClusterError> {
            let mut acc = 0i64;
            for (i, term) in strip.h0.iter().enumerate() {
                if strip.h0_cells[i] == (mid, 0) {
                    let w = i64::try_from(term.weight)
                        .map_err(|_| ClusterError::Overflow("unperturbed weight".into()))?;
                    acc = acc
                        .checked_sub(w)
                        .ok_or_else(|| ClusterError::Overflow("bulk reference energy".into()))?;
                }
            }
            Ok(acc)
        };
        let base_bulk = bulk_e_ref(strip0)?;
        let base_bulk_q = Rational::from_i64(base_bulk);
        let base_end = dyn_
            .e_ref
            .checked_sub(
                cells
                    .checked_mul(base_bulk)
                    .ok_or_else(|| ClusterError::Overflow("bulk reference energy".into()))?,
            )
            .ok_or_else(|| ClusterError::Overflow("endpoint reference energy".into()))?;
        let base_end_q = Rational::from_i64(base_end);
        let zero_mono = vec![0u32; roles.vars.len()];
        sum.per_cell[0] = base_bulk_q.clone();
        sum.terms.insert(zero_mono.clone(), base_bulk_q);
        let mut scaled_e_ref = Vec::with_capacity(expansion.prep.e_ref.len());
        for ((assign, _), (strip_m, _)) in expansion.prep.e_ref.iter().zip(&expansion.prep.models) {
            let b = bulk_e_ref(strip_m)?;
            let total_b = cells
                .checked_mul(b)
                .ok_or_else(|| ClusterError::Overflow("bulk reference energy".into()))?;
            scaled_e_ref.push((assign.clone(), total_b));
        }
        Some((
            vec![base_end_q.clone()],
            BTreeMap::from([(zero_mono, base_end_q)]),
            scaled_e_ref,
        ))
    } else {
        None
    };

    if let Some(old) = prefix.filter(|v| {
        OrderLog::resumable(v.reached, &v.primes_per_order, max_order, opts)
            && v.epsilon_0 == dyn_.epsilon_0
            && (endpoint_state.is_none() || old_has_endpoint(v))
    }) {
        if let Some((ref mut end_ray, ref mut end_terms, _)) = endpoint_state
            && let Some(old_end) = old.endpoint.clone()
        {
            let c0 = end_ray[0].clone();
            *end_ray = old_end;
            end_ray[0] = c0;
            end_terms.extend(
                old.endpoint_terms
                    .clone()
                    .into_iter()
                    .filter(|(m, _)| m.iter().any(|e| *e > 0)),
            );
        }
        sum.resume(old);
    }

    let symbolic_split = match expansion.frame.mode {
        OpenMode::SymbolicOpen { mid } => {
            let mut mid_orbits = Vec::new();
            let mut other_orbits = Vec::new();
            for orbit in &expansion.vacuum_orbits {
                let root_x = orbit.ops.iter().map(|&o| expansion.position[o].1).min();
                if root_x == Some(mid) {
                    mid_orbits.push(orbit.clone());
                } else {
                    other_orbits.push(orbit.clone());
                }
            }
            Some((mid_orbits, other_orbits))
        }
        _ => None,
    };

    let cells_q = Rational::from_i64(cells);
    for k in sum.log.reached + 1..=max_order {
        if opts.deadline.is_some_and(|d| Instant::now() > d) {
            break;
        }
        let t0 = Instant::now();
        if let Some((ref mid_orbits, ref other_orbits)) = symbolic_split {
            let Some((plan, mid_order)) = expansion.order(tables, k, None, mid_orbits, opts)?
            else {
                break;
            };
            let Some((_, other_order)) = expansion.order(tables, k, None, other_orbits, opts)?
            else {
                break;
            };
            sum.log.stats.absorb(&mid_order.stats);
            sum.log.stats.absorb(&other_order.stats);
            if let Some((ref mut end_ray, ref mut end_terms, _)) = endpoint_state {
                let mut end_total = Rational::zero();
                for ((mono, bulk_v), other_v) in plan
                    .monomials
                    .iter()
                    .zip(&mid_order.vacuum)
                    .zip(&other_order.vacuum)
                {
                    let open_v = bulk_v + other_v;
                    let end_v = &open_v - &(&cells_q * bulk_v);
                    end_total = &end_total + &end_v;
                    end_terms.insert(mono.clone(), end_v);
                }
                end_ray.push(end_total);
            }
            sum.push(k, &plan, mid_order.vacuum, t0);
        } else {
            let Some((plan, order)) =
                expansion.order(tables, k, None, &expansion.vacuum_orbits, opts)?
            else {
                break;
            };
            sum.log.stats.absorb(&order.stats);
            let density = order.vacuum.into_iter().map(|value| {
                if expansion.frame.mode == OpenMode::FixedOpen {
                    value / Rational::from_i64(cells)
                } else {
                    value
                }
            });
            sum.push(k, &plan, density, t0);
        }
    }
    let mut out = sum.finish(&expansion.prep, roles, expansion.frame.size, max_order);
    if let Some((end_ray, end_terms, scaled_e_ref)) = endpoint_state {
        out.endpoint = Some(end_ray);
        out.endpoint_terms = end_terms;
        out.e_ref = scaled_e_ref;
    }
    Ok(out)
}

fn old_has_endpoint(v: &VacuumSeries) -> bool {
    v.endpoint.is_some()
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
    let expansion = Expansion::new(sir, lattice, roles, max_order, opts.unreduced)?;
    let dyn_ = &expansion.prep.models[0].1;
    let band = Band::find(&expansion.prep, &expansion.frame, roles)?;
    let dim = band.dim;
    // A crystal symmetry may exchange the basis vertices and add different
    // translations to the two ends. A linear map of δ alone then does not suffice.
    let band_group = if dim == 1 {
        band_point_group(&expansion.group, &expansion.prep, &expansion.frame, &band)
    } else {
        Vec::new()
    };
    let hopping_orbits = build_orbits(&expansion.clusters, &expansion.position, &band_group);
    let mut sum = HoppingSum::new(dyn_.epsilon_0, roles);
    let mut matrix = vec![vec![BlochEntry::default(); dim]; dim];
    for (a, row) in matrix.iter_mut().enumerate() {
        row[a].real = sum.terms.clone();
    }
    if let Some(old) = prefix.filter(|h| {
        OrderLog::resumable(h.reached, &h.primes_per_order, max_order, opts)
            && h.dimension() == dim
            && h.band == band.template
            && h.epsilon_0 == dyn_.epsilon_0
    }) {
        matrix = old.bloch_matrix();
        sum.resume(old);
    }
    for k in sum.log.reached + 1..=max_order {
        if opts.deadline.is_some_and(|d| Instant::now() > d) {
            break;
        }
        let t0 = Instant::now();
        let Some((plan, order)) = expansion.order(tables, k, Some(&band), &hopping_orbits, opts)?
        else {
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
        for (&([a, b], [x, y], mi, imag), v) in &order.hops {
            let partner = ([b, a], [-x, -y], mi, imag);
            let expected = if imag {
                Rational::zero() - v.clone()
            } else {
                v.clone()
            };
            if order.hops.get(&partner) != Some(&expected) {
                return Err(ClusterError::Stabilizer(format!(
                    "non-Hermitian Bloch hopping at order {k}, ({a},{b}), displacement ({x},{y}), monomial {mi}"
                )));
            }
        }
        for (([a, b], d, mi, imag), v) in order.hops {
            if a == 0 && b == 0 && !imag {
                sum.add(k, d, &plan.monomials[mi], v.clone());
            }
            let entry = &mut matrix[a][b];
            let block = if imag {
                &mut entry.imaginary
            } else {
                &mut entry.real
            };
            block
                .entry(d)
                .or_default()
                .insert(plan.monomials[mi].clone(), v);
        }
        sum.log.record(k, &plan, t0);
    }
    let mut result = sum.finish(
        &expansion.prep,
        roles,
        expansion.frame.size,
        max_order,
        (band.template, 0),
    )?;
    let real = matrix.iter().flatten().all(|e| e.imaginary.is_empty());
    if real && dim == 2 && matrix[0][0] == matrix[1][1] {
        result.off_diagonal = Some(std::mem::take(&mut matrix[0][1].real));
    } else if !real || dim > 1 {
        result.matrix = Some(matrix);
    }
    Ok(result)
}
