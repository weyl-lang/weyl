//! Independent linked-cluster check on a finite patch around cell zero.
//!
//! Grow connected supports by total perturbative degree, closing each
//! under H₀ at zero cost. Lift periodic interactions by minimum image.
//! The ball of radius n therefore contains every contributing cluster meeting
//! zero. Translation invariance lets us compare just the coefficients whose
//! first occupied cell is zero, and the scalar density. This is the same
//! comparison as summing both operators on a torus wider than twice the ball,
//! without allocating copies for all translations.
//!
//! Match a cluster by its *Hamiltonian*, including oriented bonds, not its
//! labels or a symmetry recorded by the expansion.

use crate::{InconclusiveCause, OracleDiag, Verdict};
use std::collections::{BTreeMap, BTreeSet};
use weyl_canonical::CRational;
use weyl_num::Rational;
use weyl_sir::{EffectiveHamiltonian, FermiSwModel, FermiTerm, SwLattice};

type Site = (i64, i64, u32);
type Mode = (Site, u32);

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct Word {
    create: Vec<Mode>,
    annihilate: Vec<Mode>,
    bose: Vec<(Mode, u16, u16)>,
    spin: Vec<(Mode, i16, i16)>,
}

type Operator = BTreeMap<(Vec<u8>, Word), CRational>;
type Widths = [u32; 3];

impl Word {
    fn read(t: &FermiTerm, at: impl Fn(usize, u32) -> Option<Mode>) -> Option<Self> {
        let fermions = |modes: &[u32]| modes.iter().map(|&i| at(0, i)).collect::<Option<Vec<_>>>();
        Some(Self {
            create: fermions(&t.create)?,
            annihilate: fermions(&t.annihilate)?,
            bose: t
                .bose
                .iter()
                .map(|b| Some((at(1, b.mode)?, b.create, b.annihilate)))
                .collect::<Option<_>>()?,
            spin: t
                .spin
                .iter()
                .map(|s| Some((at(2, s.spin)?, s.shift, s.m2)))
                .collect::<Option<_>>()?,
        })
    }

    fn add_density(mut self, op: &mut Operator, powers: &[u8], c: CRational) {
        if let Some(&(x, y, _)) = self.sites().first() {
            self.map_sites(|(a, b, s)| (a - x, b - y, s));
        }
        self.add(op, powers, c);
    }

    fn sites(&self) -> BTreeSet<Site> {
        self.create
            .iter()
            .chain(&self.annihilate)
            .chain(self.bose.iter().map(|b| &b.0))
            .chain(self.spin.iter().map(|s| &s.0))
            .map(|m| m.0)
            .collect()
    }

    fn map_sites(&mut self, mut f: impl FnMut(Site) -> Site) {
        for m in self
            .create
            .iter_mut()
            .chain(&mut self.annihilate)
            .chain(self.bose.iter_mut().map(|b| &mut b.0))
            .chain(self.spin.iter_mut().map(|s| &mut s.0))
        {
            m.0 = f(m.0);
        }
    }

    fn add(mut self, op: &mut Operator, powers: &[u8], mut c: CRational) {
        // Site injection preserves normal order between creators and
        // annihilators. Only inversions within each exterior power matter.
        for modes in [&mut self.create, &mut self.annihilate] {
            for i in 1..modes.len() {
                if modes[..i].iter().filter(|&&m| m > modes[i]).count() % 2 == 1 {
                    c = -c;
                }
            }
            modes.sort_unstable();
        }
        self.bose.sort_unstable();
        self.spin.sort_unstable();
        let sum = op
            .entry((powers.to_vec(), self))
            .or_insert_with(CRational::zero);
        *sum = &*sum + &c;
    }
}

fn degree(e: &[u8]) -> u32 {
    e.iter().copied().map(u32::from).sum()
}

fn origin(sites: &mut [Site]) {
    sites.sort_unstable();
    let (x, y, _) = sites[0];
    for p in sites {
        p.0 -= x;
        p.1 -= y;
    }
}

fn widths(m: &FermiSwModel, sites: u32) -> Option<Widths> {
    let counts = [
        m.modes.len() as u32,
        m.bose_modes.len() as u32,
        m.spins.len() as u32,
    ];
    (sites > 0 && counts.iter().all(|n| n.is_multiple_of(sites))).then(|| counts.map(|n| n / sites))
}

// Each anchor stores all incident monomials in relative cell coordinates.
type Graph = BTreeMap<Site, Operator>;

fn graph(
    m: &FermiSwModel,
    width: Widths,
    lattice: Option<SwLattice>,
    scalar: &mut Operator,
) -> Option<Graph> {
    let mut graph = Graph::new();
    let bare = (vec![0; m.perturbations.len()], m.h0.as_slice());
    let count = lattice.map_or(m.geometry.sites, |l| l.dims.0 * l.dims.1 * l.per_cell);
    for (powers, terms) in std::iter::once(bare).chain(super::perturbation_terms(m)) {
        let bare = degree(&powers) == 0;
        for t in terms {
            let word = Word::read(t, |k, i| {
                let site = i.checked_div(width[k])?;
                if site >= count {
                    return None;
                }
                let (x, y, s) = lattice.map_or((0, 0, site), |l| l.cell(site));
                Some(((x.into(), y.into(), s), i % width[k]))
            })?;
            let sites = word.sites();
            if sites.is_empty() {
                if !bare && let Some(l) = lattice {
                    let cells = i64::from(l.dims.0) * i64::from(l.dims.1);
                    word.add(
                        scalar,
                        &powers,
                        t.coeff.scale(&Rational::new_i64(1, cells).ok()?),
                    );
                }
                continue;
            }
            for &(x, y, a) in &sites {
                let mut offsets = BTreeMap::new();
                for &(u, v, b) in &sites {
                    let mut d = (u - x, v - y, b);
                    if let Some(l) = lattice {
                        d = (delta(d.0, l.dims.0)?, delta(d.1, l.dims.1)?, b);
                    }
                    offsets.insert((u, v, b), d);
                }
                if let Some(l) = lattice {
                    for &(u, v, _) in offsets.values() {
                        if offsets.values().any(|&(i, j, _)| {
                            2 * (i - u).abs() >= i64::from(l.dims.0)
                                || 2 * (j - v).abs() >= i64::from(l.dims.1)
                        }) {
                            return None;
                        }
                    }
                }
                let mut label = word.clone();
                label.map_sites(|p| offsets[&p]);
                label.add(
                    graph.entry((x, y, a)).or_default(),
                    &powers,
                    t.coeff.clone(),
                );
            }
        }
    }
    let Some(l) = lattice else { return Some(graph) };
    // Every displacement must occur with identical directed labels in
    // every cell. A half-period displacement has no unique lift.
    let mut patch = Graph::new();
    let total = graph.len();
    for ((_, _, a), op) in graph {
        let key = (0, 0, a);
        if let Some(prev) = patch.insert(key, op)
            && prev != patch[&key]
        {
            return None;
        }
    }
    (total == patch.len() * l.dims.0 as usize * l.dims.1 as usize).then_some(patch)
}

fn delta(d: i64, n: u32) -> Option<i64> {
    let n = i64::from(n);
    if n == 0 {
        return None;
    }
    let v = d.rem_euclid(n);
    (2 * v != n).then_some(if 2 * v > n { v - n } else { v })
}

fn induced(graph: &Graph, image: &[Site]) -> Operator {
    let mut op = Operator::new();
    let &(x, y, a) = image.last().unwrap();
    for ((e, w), c) in graph.get(&(0, 0, a)).into_iter().flatten() {
        let mut word = w.clone();
        let mut complete = true;
        word.map_sites(|(dx, dy, b)| {
            let j = image.iter().position(|s| *s == (x + dx, y + dy, b));
            complete &= j.is_some();
            (0, 0, j.unwrap_or_default() as u32)
        });
        if complete {
            word.add(&mut op, e, c.clone());
        }
    }
    op
}

// Backtrack over site bijections, rejecting a partial map at its first
// mismatched on-site term, missing edge, coefficient or fermionic sign.
fn embed(
    host: &Graph,
    sites: &[Site],
    local: &Graph,
    image: &mut Vec<Site>,
    budget: &mut usize,
) -> Result<bool, InconclusiveCause> {
    if image.len() == sites.len() {
        return Ok(true);
    }
    let expected = induced(
        local,
        &(0..=image.len() as u32)
            .map(|i| (0, 0, i))
            .collect::<Vec<_>>(),
    );
    for &p in sites {
        *budget = budget
            .checked_sub(1)
            .ok_or(InconclusiveCause::ResourceLimit)?;
        if image.contains(&p) {
            continue;
        }
        image.push(p);
        if induced(host, image) == expected && embed(host, sites, local, image, budget)? {
            return Ok(true);
        }
        image.pop();
    }
    Ok(false)
}

/// Collect one translate of each connected site set. Invert the incidence
/// matrix from largest to smallest: each embedded subset must receive total
/// weight one after counting all its supersets, including repeated translates.
fn multiplicities(host: &Graph, per_cell: u32, order: u32) -> Option<BTreeMap<Vec<Site>, i64>> {
    let mut counts = BTreeMap::new();
    let mut queue: BTreeSet<_> = (0..per_cell).map(|s| (0u32, vec![(0, 0, s)])).collect();
    let mut seen = BTreeSet::new();
    while let Some((cost, set)) = queue.pop_first() {
        if !seen.insert(set.clone()) {
            continue;
        }
        let mut closed = true;
        'grow: for &(x, y, s) in &set {
            for (powers, word) in host.get(&(0, 0, s)).into_iter().flat_map(|op| op.keys()) {
                let step = degree(powers);
                if step > order - cost {
                    continue;
                }
                let mut grown = set.clone();
                for (dx, dy, b) in word.sites() {
                    let p = (x + dx, y + dy, b);
                    if !grown.contains(&p) {
                        grown.push(p);
                    }
                }
                if grown.len() == set.len() {
                    continue;
                }
                if grown.len() > 16 || queue.len() + seen.len() > 8192 {
                    return None;
                }
                origin(&mut grown);
                queue.insert((cost + step, grown));
                if step == 0 {
                    closed = false;
                    break 'grow;
                }
            }
        }
        if closed {
            counts.insert(set, 1i64);
        }
    }
    let mut sets: Vec<_> = counts.keys().cloned().collect();
    sets.sort_by_key(|s| std::cmp::Reverse(s.len()));
    for set in sets {
        let n = counts[&set];
        if n == 0 {
            continue;
        }
        for mask in 1..(1usize << set.len()) - 1 {
            let mut part: Vec<_> = set
                .iter()
                .enumerate()
                .filter(|(j, _)| mask >> j & 1 == 1)
                .map(|(_, p)| *p)
                .collect();
            origin(&mut part);
            if let Some(k) = counts.get_mut(&part) {
                *k = k.checked_sub(n)?;
            }
        }
    }
    Some(counts)
}

fn compare(
    m: &FermiSwModel,
    l: SwLattice,
    published: &EffectiveHamiltonian,
    clusters: &[(FermiSwModel, EffectiveHamiltonian)],
    order: u32,
) -> Result<Option<(u32, String)>, InconclusiveCause> {
    use InconclusiveCause::{MissingInput, ResourceLimit, Unsupported};
    let sites = l
        .dims
        .0
        .checked_mul(l.dims.1)
        .and_then(|n| n.checked_mul(l.per_cell))
        .ok_or(ResourceLimit)?;
    if order > 8 || sites > 4096 || l.per_cell > 32 || clusters.len() > 4096 {
        return Err(ResourceLimit);
    }
    let w = widths(m, sites).ok_or(Unsupported)?;
    // A finite local space may use several spin bits and exclude some
    // configurations. Site permutations must preserve that encoding.
    let same_layout = |model: &FermiSwModel| {
        model.spins.iter().enumerate().all(|(i, spin)| {
            let k = i as u32 % w[2];
            let reference = &m.spins[k as usize];
            spin.two_s == reference.two_s
                && spin.pauli == reference.pauli
                && model.physical.get(&(i as u32)) == m.physical.get(&k)
        }) && (0..model.bose_modes.len())
            .all(|i| model.bose_max_occ.get(i) == m.bose_max_occ.get(i % w[1] as usize))
    };
    if !same_layout(m) {
        return Err(Unsupported);
    }
    let cell = published.cell.as_ref().ok_or(MissingInput)?;
    if published.order < order
        || !published
            .vars
            .iter()
            .eq(m.perturbations.iter().map(|p| &p.0))
    {
        return Err(MissingInput);
    }
    let mut diff = Operator::new();
    let host = graph(m, w, Some(l), &mut diff).ok_or(Unsupported)?;
    diff.retain(|(e, _), _| degree(e) <= order);
    let counts = multiplicities(&host, l.per_cell, order).ok_or(ResourceLimit)?;
    let mut candidates = Vec::new();
    for (model, h) in clusters {
        let size = model.geometry.sites;
        if widths(model, size) != Some(w)
            || !same_layout(model)
            || h.order < order
            || h.vars != published.vars
            || model.kind != m.kind
            || !model.perturbations.iter().map(|p| &p.0).eq(&published.vars)
        {
            return Err(MissingInput);
        }
        candidates.push((
            size as usize,
            graph(model, w, None, &mut diff).ok_or(Unsupported)?,
            h,
        ));
    }
    let mut budget = 2_000_000usize;
    for (set, n) in counts {
        if n == 0 {
            continue;
        }
        if !set.iter().any(|&(x, y, a)| {
            host.get(&(0, 0, a)).is_some_and(|op| {
                op.keys().any(|(e, w)| {
                    (1..=order).contains(&degree(e))
                        && w.sites()
                            .iter()
                            .all(|&(dx, dy, b)| set.contains(&(x + dx, y + dy, b)))
                })
            })
        }) {
            continue;
        }
        let mut image = Vec::new();
        let mut matched = None;
        for (size, local, h) in &candidates {
            if *size == set.len() && embed(&host, &set, local, &mut image, &mut budget)? {
                matched = Some(*h);
                break;
            }
        }
        let h = matched.ok_or(MissingInput)?;
        let factor = Rational::from_i64(n);
        for (e, terms) in &h.terms {
            if degree(e) > order {
                continue;
            }
            budget = budget.checked_sub(terms.len()).ok_or(ResourceLimit)?;
            for t in terms {
                let word = Word::read(t, |k, i| {
                    let j = i.checked_div(w[k])?;
                    Some((*image.get(j as usize)?, i % w[k]))
                })
                .ok_or(MissingInput)?;
                word.add_density(&mut diff, e, t.coeff.scale(&factor));
            }
        }
    }
    let locations = [&cell.fermion_at, &cell.boson_at, &cell.spin_at];
    for (e, terms) in &published.terms {
        if degree(e) > order {
            continue;
        }
        budget = budget.checked_sub(terms.len()).ok_or(ResourceLimit)?;
        for t in terms {
            let word = Word::read(t, |k, i| {
                let &(x, y, s, a) = locations[k].get(i as usize)?;
                Some(((x.into(), y.into(), s), a))
            })
            .ok_or(MissingInput)?;
            word.add_density(&mut diff, e, -t.coeff.clone());
        }
    }
    Ok(diff
        .into_iter()
        .filter(|(_, c)| !c.is_zero())
        .min_by_key(|((e, _), _)| degree(e))
        .map(|((e, word), c)| {
            (
                degree(&e),
                format!("cluster sum minus published operator at powers {e:?}, {word:?}: {c:?}"),
            )
        }))
}

/// Verify the per-cell corrections through total degree `order`. H₀ itself is
/// supplied separately by the model. The caller checks the finite spectra.
pub fn check_lattice_assembly(
    m: &FermiSwModel,
    l: SwLattice,
    published: &EffectiveHamiltonian,
    clusters: &[(FermiSwModel, EffectiveHamiltonian)],
    order: u32,
) -> Verdict {
    match compare(m, l, published, clusters, order) {
        Ok(None) => Verdict::Pass,
        Ok(Some((n, message))) => Verdict::Fail(OracleDiag {
            kind: crate::FailureKind::DerivationRefuted,
            oracle: "sw_lattice_assembly".into(),
            observable: published.name.to_string(),
            message,
            first_bad_order: Some(n),
            precision: Default::default(),
            hints: vec![],
            counterexample: None,
            residual_slope: None,
            expected_slope: None,
        }),
        Err(cause) => Verdict::Inconclusive {
            cause,
            reason: format!(
                "lattice assembly at order {order}: {}",
                match cause {
                    InconclusiveCause::ResourceLimit =>
                        "finite patch or embedding search exceeds the oracle budget",
                    InconclusiveCause::MissingInput =>
                        "missing matching finite cluster or cell data",
                    _ =>
                        "expected uniform sites and interactions with unambiguous periodic displacements",
                }
            ),
        },
    }
}
