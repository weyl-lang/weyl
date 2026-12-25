//! Schrieffer–Wolff on a translation-invariant lattice by linked clusters.
//!
//! The front end writes the model on a periodic box that no cluster of the requested
//! order wraps around. The terms of the box are read back as templates on the infinite
//! lattice; `H₀` groups the sites into units (single sites for an on-site `H₀`), and a
//! cluster is a set of units connected by perturbation terms. The expansion `P(C)` of a
//! cluster is that of the terms inside it, its weight is
//! `W(C) = P(C) − Σ_{C' ⊊ C} W(C')` over the connected proper subclusters, and
//! `H_eff = H₀ + Σ_R T_R Σ_C W(C)` over one cluster `C` per translation class. The
//! canonical expansion is additive over disconnected parts, so `W(C)` starts at the
//! order of the fewest perturbation terms that connect `C`; the driver checks this for
//! every cluster it reaches.
//!
//! The integer maps of the cell coordinates that leave `H₀` and every perturbation
//! unchanged form the point group of the model. Only one cluster per orbit is expanded;
//! the weights of the others are its images.
//!
//! An observable `O = Σ_R T_R o` whose local part `o` acts inside one unit is carried
//! into the frame of `H_eff` the same way: with `S(C)` the generator of a cluster and
//! `T(C; u) = e^{S(C)} u e^{−S(C)}` for a word `u` of `o` placed in `C`, the weight is
//! `W(C; u) = T(C; u) − Σ_{u ⊆ C' ⊊ C} W(C'; u)`, and `e^S o e^{−S} = Σ_{C ∋ u} W(C; u)`
//! over the clusters around one placement of `o`. The generator is additive over
//! disconnected parts, so a part of a cluster away from `u` leaves `T` unchanged.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::sw::{
    SwError, SwOptions, SwProblem, schrieffer_wolff_fermi, schrieffer_wolff_mixed,
    transformed_fermi, transformed_mixed,
};
use smol_str::SmolStr;
use weyl_canonical::CRational;
use weyl_num::Rational;
use weyl_sir::{
    BosePower, CellModes, ClusterGeometry, EffectiveHamiltonian, FermiSwModel, FermiTerm,
    SpinPower, SpinRotations, SpinSite, SwLattice, fermi_poly, fermi_terms,
    mixed_poly_with_bose_caps,
};

/// A site of the infinite lattice: row, column and sublattice, in the order of the
/// box's site numbers.
pub type Pos = (i32, i32, u32);
/// The `k`-th fermion mode, boson mode or spin of a site.
type Mode = (Pos, u32);
pub type Exponent = Vec<u8>;
type Shift = (i32, i32);
use weyl_rep::crystal::Symmetry as Map;
fn mapped(g: &Map, (y, x, s): Pos) -> Pos {
    let ([u, v, _], t) = g.apply(([x, y, 0], s));
    (v, u, t)
}

/// Sort a product of distinct fermion operators; whether the sorting is an odd
/// permutation.
fn sorted(mut modes: Vec<Mode>) -> (Vec<Mode>, bool) {
    let mut odd = false;
    for i in 1..modes.len() {
        let mut j = i;
        while j > 0 && modes[j - 1] > modes[j] {
            modes.swap(j - 1, j);
            odd = !odd;
            j -= 1;
        }
    }
    (modes, odd)
}

/// The largest group of sites `H₀` may tie together.
const MAX_UNIT: usize = 16;
/// The most units of a cluster whose subclusters are enumerated.
const MAX_UNITS: usize = 16;

#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Word {
    create: Vec<Mode>,
    annihilate: Vec<Mode>,
    bose: Vec<(Mode, u16, u16)>,
    spin: Vec<(Mode, i16, i16)>,
}

impl Word {
    fn sites(&self) -> BTreeSet<Pos> {
        self.create
            .iter()
            .chain(&self.annihilate)
            .map(|m| m.0)
            .chain(self.bose.iter().map(|b| b.0.0))
            .chain(self.spin.iter().map(|s| s.0.0))
            .collect()
    }

    fn shifted(&self, (dy, dx): Shift) -> Self {
        let at = |((y, x, s), k): Mode| ((y + dy, x + dx, s), k);
        Self {
            create: self.create.iter().map(|&m| at(m)).collect(),
            annihilate: self.annihilate.iter().map(|&m| at(m)).collect(),
            bose: self.bose.iter().map(|&(m, c, a)| (at(m), c, a)).collect(),
            spin: self.spin.iter().map(|&(m, s, w)| (at(m), s, w)).collect(),
        }
    }

    /// The word shifted by `(dy, dx)` and wrapped into the `ly × lx` periodic box, in
    /// normal order, and whether reordering its fermion operators flips the sign.
    fn shifted_wrapped(&self, (dy, dx): Shift, (ly, lx): (i32, i32)) -> (Self, bool) {
        let at = |((y, x, s), k): Mode| (((y + dy).rem_euclid(ly), (x + dx).rem_euclid(lx), s), k);
        let (create, a) = sorted(self.create.iter().map(|&m| at(m)).collect());
        let (annihilate, b) = sorted(self.annihilate.iter().map(|&m| at(m)).collect());
        let mut bose: Vec<_> = self.bose.iter().map(|&(m, c, a)| (at(m), c, a)).collect();
        let mut spin: Vec<_> = self.spin.iter().map(|&(m, s, w)| (at(m), s, w)).collect();
        bose.sort();
        spin.sort();
        (
            Self {
                create,
                annihilate,
                bose,
                spin,
            },
            a != b,
        )
    }

    /// The word with every site moved by `g`, in normal order, and whether reordering
    /// its fermion operators changes the sign.
    fn transformed(&self, g: &Map) -> (Self, bool) {
        let at = |(p, k): Mode| (mapped(g, p), k);
        let (create, a) = sorted(self.create.iter().map(|&m| at(m)).collect());
        let (annihilate, b) = sorted(self.annihilate.iter().map(|&m| at(m)).collect());
        let mut bose: Vec<_> = self.bose.iter().map(|&(m, c, a)| (at(m), c, a)).collect();
        let mut spin: Vec<_> = self.spin.iter().map(|&(m, s, w)| (at(m), s, w)).collect();
        bose.sort();
        spin.sort();
        (
            Self {
                create,
                annihilate,
                bose,
                spin,
            },
            a != b,
        )
    }
}

/// The image of `op` under `g` followed by the translation `shift`.
fn transformed(op: &Op, g: &Map, shift: Shift) -> Op {
    let mut out = Op::new();
    for (word, c) in op {
        let (image, negative) = word.transformed(g);
        let c = if negative {
            c.scale(&Rational::from_i64(-1))
        } else {
            c.clone()
        };
        add_to(&mut out, image.shifted(shift), &c);
    }
    out
}

/// Every word of `op` moved to have the corner of its bounding box at the origin.
fn anchored(op: &Op) -> Op {
    let mut out = Op::new();
    for (word, c) in op {
        let (y, x) = corner(&word.sites());
        add_to(&mut out, word.shifted((-y, -x)), c);
    }
    out.retain(|_, c| !c.is_zero());
    out
}

type Op = BTreeMap<Word, CRational>;
type Series = BTreeMap<Exponent, Op>;

fn corner(sites: &BTreeSet<Pos>) -> Shift {
    (
        sites.iter().map(|p| p.0).min().unwrap_or(0),
        sites.iter().map(|p| p.1).min().unwrap_or(0),
    )
}

fn moved(sites: &BTreeSet<Pos>, (dy, dx): Shift) -> BTreeSet<Pos> {
    sites.iter().map(|&(y, x, s)| (y + dy, x + dx, s)).collect()
}

/// The translate of `sites` with the corner of its bounding box at the origin, and the
/// corner it was moved from.
fn canonical(sites: &BTreeSet<Pos>) -> (Vec<Pos>, Shift) {
    let (y, x) = corner(sites);
    (moved(sites, (-y, -x)).into_iter().collect(), (y, x))
}

fn add_to(op: &mut Op, word: Word, c: &CRational) {
    let entry = op.entry(word).or_insert_with(CRational::zero);
    *entry = &*entry + c;
}

fn degree(e: &[u8]) -> u32 {
    e.iter().map(|&k| u32::from(k)).sum()
}

/// Why a lattice expansion did not run.
pub enum LatticeError {
    Sw(SwError),
    Model(String),
    Disagreement(Exponent),
    MissingSupport(u32, Vec<Pos>),
}

/// The per-cell effective Hamiltonian and the cluster expansions it was assembled from.
pub struct LatticeExpansion {
    pub effective: EffectiveHamiltonian,
    /// Every cluster with a perturbation inside, as a finite model and its expansion.
    pub clusters: Vec<(FermiSwModel, EffectiveHamiltonian)>,
    /// The clusters in the order their weights were formed, with what each subtracts.
    pub plan: serde_json::Value,
    /// The model of one unit cell with the constant `H₀` has per cell, when a cell is one
    /// site that `H₀` ties to no other.
    pub cell: Option<FermiSwModel>,
    /// The local part of each observable of the model, placed on the cell at the origin,
    /// in the frame of the effective Hamiltonian.
    pub probes: Vec<(SmolStr, EffectiveHamiltonian)>,
    pub peak_terms: usize,
    pub stopped: Option<SwError>,
}

struct Host<'a> {
    model: &'a FermiSwModel,
    lattice: SwLattice,
    nf: u32,
    nb: u32,
    ns: u32,
    h0: Op,
    perturbations: Vec<Op>,
    bonds: BTreeSet<(Pos, Pos)>,
    /// The site sets of the terms of `H₀` over several sites.
    ties: Vec<Vec<Pos>>,
    /// The site sets of the perturbation terms.
    links: Vec<Vec<Pos>>,
    /// The local part of each observable, as templates without their constants.
    probes: Vec<(SmolStr, Op)>,
    /// The words of the single-unit observables' templates.
    probe_words: Vec<Word>,
    /// The words of observables spanning multiple `H₀` units (bond / multi-unit operators).
    multi_unit_probe_words: Vec<Word>,
}

/// One cluster: its sites in canonical position and what its weight subtracts.
struct Cluster {
    sites: Vec<Pos>,
    /// The fewest perturbation terms that connect it, when the growth reached it.
    steps: Option<u32>,
    subclusters: Vec<(Vec<Pos>, Shift)>,
    /// For a cluster that is not the representative of its orbit under the point group:
    /// the representative, and the map and translation that carry it onto this cluster.
    image_of: Option<(Vec<Pos>, Map, Shift)>,
}

impl<'a> Host<'a> {
    fn new(model: &'a FermiSwModel, lattice: SwLattice) -> Result<Self, String> {
        let sites = model.geometry.sites.max(1);
        let counts = [model.modes.len(), model.bose_modes.len(), model.spins.len()];
        if lattice.per_cell == 0 || counts.iter().any(|&n| !(n as u32).is_multiple_of(sites)) {
            return Err("internal: the modes do not fill the sites of the host box evenly".into());
        }
        let per_site = |n: usize| (n as u32) / sites;
        let mut host = Self {
            model,
            lattice,
            nf: per_site(model.modes.len()),
            nb: per_site(model.bose_modes.len()),
            ns: per_site(model.spins.len()),
            h0: Op::new(),
            perturbations: Vec::new(),
            bonds: BTreeSet::new(),
            ties: Vec::new(),
            links: Vec::new(),
            probes: Vec::new(),
            probe_words: Vec::new(),
            multi_unit_probe_words: Vec::new(),
        };
        host.h0 = host.templates(&model.h0, "the Hamiltonian")?;
        host.perturbations = model
            .perturbations
            .iter()
            .map(|(_, terms)| host.templates(terms, "the Hamiltonian"))
            .collect::<Result<_, _>>()?;
        let supports = |ops: &[&Op], least: usize| -> Vec<Vec<Pos>> {
            ops.iter()
                .flat_map(|op| op.keys())
                .map(|w| w.sites().into_iter().collect::<Vec<_>>())
                .filter(|s| s.len() >= least)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect()
        };
        host.ties = supports(&[&host.h0], 2);
        host.links = supports(&host.perturbations.iter().collect::<Vec<_>>(), 1);
        let mut single_unit_words = BTreeSet::new();
        let mut multi_unit_words = BTreeSet::new();
        for (name, terms) in &model.probes {
            let mut local = host.templates(terms, &format!("the observable `{name}`"))?;
            local.remove(&Word::default());
            for word in local.keys() {
                let sites = word.sites();
                let unit = match sites.first() {
                    Some(&p) => host.unit(p)?,
                    None => BTreeSet::new(),
                };
                if sites.is_subset(&unit) {
                    single_unit_words.insert(word.clone());
                } else {
                    let closed = host.closed(sites)?;
                    let units = host.unit_count(&closed)?;
                    if units > MAX_UNITS {
                        return Err(format!(
                            "the observable `{name}` spans {units} H₀ units (at most {MAX_UNITS})"
                        ));
                    }
                    multi_unit_words.insert(word.clone());
                }
            }
            host.probes.push((name.clone(), local));
        }
        host.probe_words = single_unit_words.into_iter().collect();
        host.multi_unit_probe_words = multi_unit_words.into_iter().collect();
        for &(a, b) in &model.geometry.bonds {
            let pair: BTreeSet<Pos> = [host.pos(a), host.pos(b)].into();
            if host.fits(&pair) {
                let (sites, _) = canonical(&pair);
                if let [p, q] = sites[..] {
                    host.bonds.insert((p, q));
                }
            }
        }
        Ok(host)
    }

    fn pos(&self, site: u32) -> Pos {
        let (x, y, s) = self.lattice.cell(site);
        (y, x, s)
    }

    fn word(&self, term: &FermiTerm) -> Word {
        let at = |mode: u32, per_site: u32| (self.pos(mode / per_site), mode % per_site);
        Word {
            create: term.create.iter().map(|&m| at(m, self.nf)).collect(),
            annihilate: term.annihilate.iter().map(|&m| at(m, self.nf)).collect(),
            bose: term
                .bose
                .iter()
                .map(|b| (at(b.mode, self.nb), b.create, b.annihilate))
                .collect(),
            spin: term
                .spin
                .iter()
                .map(|s| (at(s.spin, self.ns), s.shift, s.m2))
                .collect(),
        }
    }

    /// Whether a set of box sites reads the same on the infinite lattice: it does not
    /// cross the seam of the box.
    fn fits(&self, sites: &BTreeSet<Pos>) -> bool {
        let span = |f: fn(&Pos) -> i32| {
            let all = sites.iter().map(f);
            all.clone().max().unwrap_or(0) - all.min().unwrap_or(0)
        };
        let (lx, ly) = self.lattice.dims;
        2 * span(|p| p.1) < lx as i32 && 2 * span(|p| p.0) < ly as i32
    }

    /// The terms of the box as templates on the infinite lattice, each with the corner
    /// of its bounding box at the origin. A translation-invariant operator has every
    /// template once per cell with one coefficient.
    fn templates(&self, terms: &[FermiTerm], what: &str) -> Result<Op, String> {
        let (lx, ly) = (self.lattice.dims.0 as i32, self.lattice.dims.1 as i32);
        let mut box_op = Op::new();
        let mut out = Op::new();
        let mut seen: BTreeMap<Word, usize> = BTreeMap::new();
        for term in terms {
            let word = self.word(term);
            let sites = word.sites();
            let c = CRational::new(term.re.clone(), term.im.clone());
            add_to(&mut box_op, word.clone(), &c);
            if sites.is_empty() {
                let cells = Rational::from_i64(i64::from(lx) * i64::from(ly));
                let per_cell = cells.inv().map_err(|e| e.to_string())?;
                add_to(&mut out, word, &c.scale(&per_cell));
                continue;
            }
            if !self.fits(&sites) {
                continue;
            }
            let (y, x) = corner(&sites);
            let template = word.shifted((-y, -x));
            match out.get(&template) {
                Some(known) if *known != c => {
                    return Err(format!(
                        "{what} is not invariant under the translations of the lattice"
                    ));
                }
                Some(_) => {}
                None => {
                    out.insert(template.clone(), c);
                }
            }
            *seen.entry(template).or_default() += 1;
        }
        for (template, count) in seen {
            let sites = template.sites();
            let wide = sites.iter().map(|p| p.1).max().unwrap_or(0);
            let tall = sites.iter().map(|p| p.0).max().unwrap_or(0);
            if count != ((lx - wide) * (ly - tall)) as usize {
                return Err(format!(
                    "{what} is not invariant under the translations of the lattice"
                ));
            }
        }
        let mut rebuilt = Op::new();
        for (template, c) in &out {
            for dy in 0..ly {
                for dx in 0..lx {
                    let (wrapped, negative) = template.shifted_wrapped((dy, dx), (ly, lx));
                    let coeff = if negative {
                        c.scale(&Rational::from_i64(-1))
                    } else {
                        c.clone()
                    };
                    add_to(&mut rebuilt, wrapped, &coeff);
                }
            }
        }
        box_op.retain(|_, c| !c.is_zero());
        rebuilt.retain(|_, c| !c.is_zero());
        if rebuilt != box_op {
            return Err(format!(
                "{what} contains terms that cannot be reconstructed from the {lx}×{ly} periodic box (not translation-invariant or spanning at least half the box)"
            ));
        }
        Ok(out)
    }

    /// The sites `H₀` ties to `p`, `p` included.
    fn unit(&self, p: Pos) -> Result<BTreeSet<Pos>, String> {
        let mut unit = BTreeSet::from([p]);
        let mut queue = vec![p];
        while let Some(q) = queue.pop() {
            for tie in &self.ties {
                for a in tie.iter().filter(|a| a.2 == q.2) {
                    let (dy, dx) = (q.0 - a.0, q.1 - a.1);
                    for b in tie {
                        let r = (b.0 + dy, b.1 + dx, b.2);
                        if unit.insert(r) {
                            if unit.len() > MAX_UNIT {
                                return Err(format!(
                                    "the unperturbed Hamiltonian ties more than {MAX_UNIT} sites together; a linked-cluster expansion needs it to be a sum over bounded groups of sites"
                                ));
                            }
                            queue.push(r);
                        }
                    }
                }
            }
        }
        Ok(unit)
    }

    fn point_group(&self) -> Vec<Map> {
        weyl_rep::crystal::point_group(
            self.lattice.per_cell,
            if self.lattice.dims.1 == 1 { 1 } else { 2 },
            self.bonds
                .iter()
                .map(|&((y, x, s), (v, u, t))| (s, t, [u - x, v - y, 0])),
        )
        .into_iter()
        .filter(|g| {
            let fixed = |op: &Op| anchored(&transformed(op, g, (0, 0))) == *op;
            fixed(&self.h0)
                && self.perturbations.iter().all(fixed)
                && self.probe_words.iter().all(|word| {
                    let (image, _) = word.transformed(g);
                    let (y, x) = corner(&image.sites());
                    self.probe_words.contains(&image.shifted((-y, -x)))
                })
        })
        .collect()
    }

    /// The representative of the orbit of a cluster under `group`, and the map and
    /// translation that carry the representative onto the cluster.
    fn representative(&self, sites: &[Pos], group: &[Map]) -> (Vec<Pos>, Map, Shift) {
        let image = |from: &[Pos], g: &Map| {
            canonical(&from.iter().map(|&p| mapped(g, p)).collect::<BTreeSet<_>>())
        };
        let least = group
            .iter()
            .map(|g| image(sites, g).0)
            .min()
            .unwrap_or_else(|| sites.to_vec());
        for g in group {
            let (back, (y, x)) = image(&least, g);
            if back == sites {
                return (least, g.clone(), (-y, -x));
            }
        }
        (sites.to_vec(), Map::identity(self.lattice.per_cell), (0, 0))
    }

    fn closed(&self, sites: impl IntoIterator<Item = Pos>) -> Result<BTreeSet<Pos>, String> {
        let mut out = BTreeSet::new();
        for p in sites {
            if !out.contains(&p) {
                out.extend(self.unit(p)?);
            }
        }
        Ok(out)
    }

    fn unit_count(&self, sites: &BTreeSet<Pos>) -> Result<usize, String> {
        let mut covered = BTreeSet::new();
        let mut count = 0usize;
        for &p in sites {
            if covered.contains(&p) {
                continue;
            }
            covered.extend(self.unit(p)?);
            count += 1;
        }
        Ok(count)
    }

    /// The translations that put `support` inside `sites`.
    fn placements(support: &[Pos], sites: &BTreeSet<Pos>) -> Vec<Shift> {
        let Some(first) = support.first() else {
            return Vec::new();
        };
        sites
            .iter()
            .filter(|p| p.2 == first.2)
            .map(|p| (p.0 - first.0, p.1 - first.1))
            .filter(|&(dy, dx)| {
                support
                    .iter()
                    .all(|&(y, x, s)| sites.contains(&(y + dy, x + dx, s)))
            })
            .collect()
    }

    /// Every word of the observables at every place inside `sites`.
    fn placed(&self, sites: &[Pos]) -> Vec<Word> {
        let set: BTreeSet<Pos> = sites.iter().copied().collect();
        let mut out = Vec::new();
        for word in &self.probe_words {
            let support: Vec<Pos> = word.sites().into_iter().collect();
            for shift in Self::placements(&support, &set) {
                out.push(word.shifted(shift));
            }
        }
        out
    }

    /// The translation classes of the clusters that at most `order` perturbation terms
    /// connect, each with the fewest terms that do.
    fn grow(&self, order: u32) -> Result<BTreeMap<Vec<Pos>, u32>, String> {
        let mut steps: BTreeMap<Vec<Pos>, u32> = BTreeMap::new();
        let mut frontier = Vec::new();
        for s in 0..self.lattice.per_cell {
            let (seed, _) = canonical(&self.unit((0, 0, s))?);
            if steps.insert(seed.clone(), 0).is_none() {
                frontier.push(seed);
            }
        }
        for step in 1..=order {
            let mut next = Vec::new();
            for cluster in &frontier {
                let sites: BTreeSet<Pos> = cluster.iter().copied().collect();
                for link in &self.links {
                    for a in link {
                        for p in cluster.iter().filter(|p| p.2 == a.2) {
                            let (dy, dx) = (p.0 - a.0, p.1 - a.1);
                            let placed: Vec<Pos> =
                                link.iter().map(|&(y, x, s)| (y + dy, x + dx, s)).collect();
                            if placed.iter().all(|q| sites.contains(q)) {
                                continue;
                            }
                            let mut grown = sites.clone();
                            grown.extend(self.closed(placed)?);
                            let (key, _) = canonical(&grown);
                            if !steps.contains_key(&key) {
                                steps.insert(key.clone(), step);
                                next.push(key);
                            }
                        }
                    }
                }
            }
            frontier = next;
        }
        Ok(steps)
    }

    /// Partition `sites` into connected components under `H₀` ties and perturbation links
    /// whose support lies inside `sites`.
    fn components(&self, sites: &BTreeSet<Pos>) -> Vec<Vec<Pos>> {
        let list: Vec<Pos> = sites.iter().copied().collect();
        let index: BTreeMap<Pos, usize> = list.iter().enumerate().map(|(i, &p)| (p, i)).collect();
        let mut parent: Vec<usize> = (0..list.len()).collect();
        fn find(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        for group in self.ties.iter().chain(&self.links) {
            for shift in Self::placements(group, sites) {
                let mut first = None;
                for &(y, x, s) in group {
                    let p = (y + shift.0, x + shift.1, s);
                    let Some(&i) = index.get(&p) else { continue };
                    let root = find(&mut parent, i);
                    match first {
                        None => first = Some(root),
                        Some(f) => parent[root] = f,
                    }
                }
            }
        }
        let mut by_root: BTreeMap<usize, Vec<Pos>> = BTreeMap::new();
        for (i, &p) in list.iter().enumerate() {
            by_root.entry(find(&mut parent, i)).or_default().push(p);
        }
        by_root.into_values().collect()
    }

    /// Transform `word` by `e^{S} word e^{−S}` through `order` on the finite site set `sites`,
    /// where `generator` is the lattice-coordinate SW generator supported on `sites`.
    fn transform_word(
        &self,
        sites: &[Pos],
        generator: &Series,
        word: &Word,
        order: u32,
        opts: &SwOptions,
    ) -> Result<Series, LatticeError> {
        let n_vars = self.perturbations.len();
        if generator.is_empty() {
            return Ok(Series::from([(
                vec![0u8; n_vars],
                Op::from([(word.clone(), CRational::one())]),
            )]));
        }
        let site_index: BTreeMap<Pos, u32> = sites
            .iter()
            .enumerate()
            .map(|(i, &p)| (p, i as u32))
            .collect();
        let fermion = |(p, k): Mode| site_index[&p] * self.nf + k;
        let boson = |(p, k): Mode| site_index[&p] * self.nb + k;
        let spin_at = |(p, k): Mode| site_index[&p] * self.ns + k;
        let probe_op = Op::from([(word.clone(), CRational::one())]);
        let probe_terms = Self::terms_in(&probe_op, &fermion, &boson, &spin_at);

        let local_model = self.restricted(sites);
        if local_model.bose_modes.is_empty() && local_model.spins.is_empty() {
            let gen_poly: BTreeMap<Exponent, weyl_canonical::FermiPoly> = generator
                .iter()
                .map(|(e, op)| {
                    (
                        e.clone(),
                        fermi_poly(&Self::terms_in(op, &fermion, &boson, &spin_at)),
                    )
                })
                .collect();
            let t = transformed_fermi(&gen_poly, &fermi_poly(&probe_terms), n_vars, order, opts);
            if let Some(limit) = t.stopped {
                return Err(LatticeError::Sw(limit));
            }
            let mut out = Series::new();
            for (e, op) in t.series {
                if degree(&e) <= order {
                    out.insert(e, self.lifted(sites, &fermi_terms(&op)));
                }
            }
            Ok(out)
        } else {
            let poly = |terms: &[FermiTerm]| {
                mixed_poly_with_bose_caps(terms, &local_model.spins, &local_model.bose_max_occ)
                    .ok_or_else(|| {
                        LatticeError::Model(
                            "internal: a bond-observable cluster names an undeclared spin".into(),
                        )
                    })
            };
            let mut gen_poly = BTreeMap::new();
            for (e, op) in generator {
                gen_poly.insert(
                    e.clone(),
                    poly(&Self::terms_in(op, &fermion, &boson, &spin_at))?,
                );
            }
            let t = transformed_mixed(&gen_poly, &poly(&probe_terms)?, n_vars, order, opts);
            if let Some(limit) = t.stopped {
                return Err(LatticeError::Sw(limit));
            }
            let mut out = Series::new();
            for (e, op) in t.series {
                if degree(&e) <= order {
                    out.insert(e, self.lifted(sites, &local_model.physical_terms(&op)));
                }
            }
            Ok(out)
        }
    }

    fn connected(&self, sites: &BTreeSet<Pos>) -> Result<bool, String> {
        let index: BTreeMap<Pos, usize> = sites.iter().enumerate().map(|(i, &p)| (p, i)).collect();
        let mut parent: Vec<usize> = (0..sites.len()).collect();
        fn find(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        let mut join = |group: &mut dyn Iterator<Item = Pos>| {
            let mut first = None;
            for p in group {
                let Some(&i) = index.get(&p) else { continue };
                let root = find(&mut parent, i);
                match first {
                    None => first = Some(root),
                    Some(f) => parent[root] = f,
                }
            }
        };
        for &p in sites {
            join(&mut self.unit(p)?.into_iter());
        }
        for link in &self.links {
            for (dy, dx) in Self::placements(link, sites) {
                join(&mut link.iter().map(|&(y, x, s)| (y + dy, x + dx, s)));
            }
        }
        let root = find(&mut parent, 0);
        Ok((0..sites.len()).all(|i| find(&mut parent, i) == root))
    }

    /// The connected proper subclusters of `sites`, as translation class and position.
    fn subclusters(&self, sites: &[Pos]) -> Result<Vec<(Vec<Pos>, Shift)>, String> {
        let mut units: Vec<BTreeSet<Pos>> = Vec::new();
        for &p in sites {
            if !units.iter().any(|u| u.contains(&p)) {
                units.push(self.unit(p)?);
            }
        }
        if units.len() > MAX_UNITS {
            return Err(format!(
                "a cluster of {} units: the subclusters of more than {MAX_UNITS} are not enumerated",
                units.len()
            ));
        }
        let mut out = Vec::new();
        for mask in 1..(1u32 << units.len()) - 1 {
            let part: BTreeSet<Pos> = units
                .iter()
                .enumerate()
                .filter(|(i, _)| mask >> i & 1 == 1)
                .flat_map(|(_, u)| u.iter().copied())
                .collect();
            if self.connected(&part)? {
                out.push(canonical(&part));
            }
        }
        out.sort();
        Ok(out)
    }

    fn field(name: &SmolStr) -> &str {
        name.rsplit_once('_')
            .map_or(name.as_str(), |(field, _)| field)
    }

    fn label(&self, field: &str, (y, x, s): Pos) -> SmolStr {
        let sub = match (self.lattice.per_cell, s) {
            (1, _) => String::new(),
            (_, s) => format!(",{}", (b'A' + s as u8) as char),
        };
        if self.lattice.dims.1 > 1 {
            SmolStr::new(format!("{field}[{x},{y}{sub}]"))
        } else {
            SmolStr::new(format!("{field}[{x}{sub}]"))
        }
    }

    /// The term list of `op` with its fermion modes, boson modes and spins numbered by
    /// `fermion`, `boson` and `spin`.
    fn terms_in(
        op: &Op,
        fermion: &dyn Fn(Mode) -> u32,
        boson: &dyn Fn(Mode) -> u32,
        spin: &dyn Fn(Mode) -> u32,
    ) -> Vec<FermiTerm> {
        op.iter()
            .filter(|(_, c)| !c.is_zero())
            .map(|(w, c)| FermiTerm {
                re: c.re.clone(),
                im: c.im.clone(),
                create: w.create.iter().map(|&m| fermion(m)).collect(),
                annihilate: w.annihilate.iter().map(|&m| fermion(m)).collect(),
                bose: w
                    .bose
                    .iter()
                    .map(|&(m, create, annihilate)| BosePower {
                        mode: boson(m),
                        create,
                        annihilate,
                    })
                    .collect(),
                spin: w
                    .spin
                    .iter()
                    .map(|&(m, shift, m2)| SpinPower {
                        spin: spin(m),
                        shift,
                        m2,
                    })
                    .collect(),
            })
            .collect()
    }

    /// The finite model of the terms inside a cluster, its modes numbered site by site.
    fn restricted(&self, sites: &[Pos]) -> FermiSwModel {
        let set: BTreeSet<Pos> = sites.iter().copied().collect();
        let index: BTreeMap<Pos, u32> = sites
            .iter()
            .enumerate()
            .map(|(i, &p)| (p, i as u32))
            .collect();
        let index = &index;
        let number = |per_site: u32| move |(p, k): Mode| index[&p] * per_site + k;
        let (fermion, boson, spin_at) = (number(self.nf), number(self.nb), number(self.ns));
        let inside = |op: &Op| -> Vec<FermiTerm> {
            let mut placed = Op::new();
            for (word, c) in op {
                let support: Vec<Pos> = word.sites().into_iter().collect();
                for shift in Self::placements(&support, &set) {
                    add_to(&mut placed, word.shifted(shift), c);
                }
            }
            Self::terms_in(&placed, &fermion, &boson, &spin_at)
        };
        let names = |fields: &[SmolStr], per_site: u32| -> Vec<SmolStr> {
            sites
                .iter()
                .flat_map(|&p| {
                    (0..per_site as usize).map(move |k| self.label(Self::field(&fields[k]), p))
                })
                .collect()
        };
        let site_of = |per_site: u32| -> Vec<u32> {
            (0..sites.len() as u32)
                .flat_map(|i| std::iter::repeat_n(i, per_site as usize))
                .collect()
        };
        let mut bonds = Vec::new();
        for &(a, b) in &self.bonds {
            for (dy, dx) in Self::placements(&[a, b], &set) {
                let at = |(y, x, s): Pos| index[&(y + dy, x + dx, s)];
                bonds.push((at(a), at(b)));
            }
        }
        bonds.sort();
        let spin = self.model.spin.as_ref().and_then(|spin| {
            let pairs: Vec<(u32, u32)> = spin
                .doublets
                .iter()
                .take_while(|(up, down)| up / self.nf == 0 && down / self.nf == 0)
                .copied()
                .collect();
            (!pairs.is_empty()).then(|| SpinRotations {
                group: spin.group.clone(),
                doublets: (0..sites.len() as u32)
                    .flat_map(|i| {
                        pairs
                            .iter()
                            .map(move |&(up, down)| (i * self.nf + up, i * self.nf + down))
                    })
                    .collect(),
            })
        });
        FermiSwModel {
            physical: (0..sites.len() as u32)
                .flat_map(|i| {
                    self.model
                        .physical
                        .range(..self.ns)
                        .map(move |(&k, &d)| (i * self.ns + k, d))
                })
                .collect(),
            higher: Vec::new(),
            name: self.model.name.clone(),
            modes: names(&self.model.modes, self.nf),
            h0: inside(&self.h0),
            perturbations: self
                .model
                .perturbations
                .iter()
                .zip(&self.perturbations)
                .map(|((name, _), op)| (name.clone(), inside(op)))
                .collect(),
            order: self.model.order,
            symmetry: None,
            spin,
            bose_modes: names(&self.model.bose_modes, self.nb),
            host: self.model.host.clone(),
            bose_max_occ: if self.model.bose_max_occ.is_empty() {
                Vec::new()
            } else {
                (0..sites.len())
                    .flat_map(|_| {
                        self.model
                            .bose_max_occ
                            .iter()
                            .take(self.nb as usize)
                            .copied()
                    })
                    .collect()
            },
            spins: sites
                .iter()
                .flat_map(|&p| {
                    (0..self.ns as usize).map(move |k| {
                        let host = &self.model.spins[k];
                        SpinSite {
                            name: self.label(Self::field(&host.name), p),
                            two_s: host.two_s,
                            pauli: host.pauli,
                        }
                    })
                })
                .collect(),
            geometry: ClusterGeometry {
                sites: sites.len() as u32,
                bonds,
                fermion_site: site_of(self.nf),
                boson_site: site_of(self.nb),
                spin_site: site_of(self.ns),
            },
            lattice: None,
            probes: self
                .placed(sites)
                .into_iter()
                .enumerate()
                .map(|(i, word)| {
                    let op = Op::from([(word, CRational::one())]);
                    (
                        SmolStr::new(i.to_string()),
                        Self::terms_in(&op, &fermion, &boson, &spin_at),
                    )
                })
                .collect(),
            dressed_probes: Vec::new(),
        }
    }

    /// A series of operators around the cell at the origin, its modes numbered in lattice
    /// order.
    fn per_cell(
        &self,
        name: SmolStr,
        series: &Series,
        order: u32,
        transfers: &[Vec<String>],
    ) -> EffectiveHamiltonian {
        let model = self.model;
        let mut fermions = BTreeSet::new();
        let mut bosons = BTreeSet::new();
        let mut spins = BTreeSet::new();
        for word in series.values().flat_map(|op| op.keys()) {
            fermions.extend(word.create.iter().chain(&word.annihilate).copied());
            bosons.extend(word.bose.iter().map(|b| b.0));
            spins.extend(word.spin.iter().map(|s| s.0));
        }
        let numbered = |modes: &BTreeSet<Mode>| -> BTreeMap<Mode, u32> {
            modes
                .iter()
                .enumerate()
                .map(|(i, &m)| (m, i as u32))
                .collect()
        };
        let (f_index, b_index, s_index) =
            (numbered(&fermions), numbered(&bosons), numbered(&spins));
        let at = |modes: &BTreeSet<Mode>| -> Vec<(i32, i32, u32, u32)> {
            modes.iter().map(|&((y, x, s), k)| (x, y, s, k)).collect()
        };
        let named = |modes: &BTreeSet<Mode>, fields: &[SmolStr]| -> Vec<SmolStr> {
            modes
                .iter()
                .map(|&(p, k)| self.label(Self::field(&fields[k as usize]), p))
                .collect()
        };
        EffectiveHamiltonian {
            name,
            vars: model.perturbations.iter().map(|(n, _)| n.clone()).collect(),
            order,
            modes: named(&fermions, &model.modes),
            bose_modes: named(&bosons, &model.bose_modes),
            spins: spins
                .iter()
                .map(|&(p, k)| {
                    let host_spin = &model.spins[k as usize];
                    SpinSite {
                        name: self.label(Self::field(&host_spin.name), p),
                        two_s: host_spin.two_s,
                        pauli: host_spin.pauli,
                    }
                })
                .collect(),
            terms: series
                .iter()
                .map(|(e, op)| {
                    (
                        e.clone(),
                        Self::terms_in(op, &|m| f_index[&m], &|m| b_index[&m], &|m| s_index[&m]),
                    )
                })
                .collect(),
            transfers: transfers.to_vec(),
            reduced: None,
            dressed: BTreeMap::new(),
            cell: Some(CellModes {
                fermion_at: at(&fermions),
                boson_at: at(&bosons),
                spin_at: at(&spins),
                planar: self.lattice.dims.1 > 1,
            }),
        }
    }

    /// The operator a term list of a restricted model denotes on the lattice.
    fn lifted(&self, sites: &[Pos], terms: &[FermiTerm]) -> Op {
        let at = |mode: u32, per_site: u32| (sites[(mode / per_site) as usize], mode % per_site);
        let mut op = Op::new();
        for t in terms {
            let word = Word {
                create: t.create.iter().map(|&m| at(m, self.nf)).collect(),
                annihilate: t.annihilate.iter().map(|&m| at(m, self.nf)).collect(),
                bose: t
                    .bose
                    .iter()
                    .map(|b| (at(b.mode, self.nb), b.create, b.annihilate))
                    .collect(),
                spin: t
                    .spin
                    .iter()
                    .map(|s| (at(s.spin, self.ns), s.shift, s.m2))
                    .collect(),
            };
            add_to(&mut op, word, &CRational::new(t.re.clone(), t.im.clone()));
        }
        op
    }
}

/// What one cluster's expansion gave.
struct Expanded {
    order: u32,
    terms: Vec<(Exponent, Vec<FermiTerm>)>,
    /// The anti-Hermitian SW generator `S(C)` on the cluster's site numbering.
    generator: Vec<(Exponent, Vec<FermiTerm>)>,
    transfers: Vec<Vec<Rational>>,
    /// `e^S u e^{−S}` for each observable word `u` of the model, in their order.
    probes: Vec<Vec<(Exponent, Vec<FermiTerm>)>>,
    peak_terms: usize,
    stopped: Option<SwError>,
}

/// The expansion of a finite model in the parameters that have a term on it; the
/// exponents are those of all the model's parameters.
fn expand(model: &FermiSwModel, opts: &SwOptions) -> Result<Expanded, LatticeError> {
    let used: Vec<usize> = (0..model.perturbations.len())
        .filter(|&j| !model.perturbations[j].1.is_empty())
        .collect();
    let n_vars = model.perturbations.len();
    let widen = |e: &Exponent| {
        let mut full = vec![0u8; n_vars];
        for (&j, &k) in used.iter().zip(e) {
            full[j] = k;
        }
        full
    };
    let spread = |transfers: Vec<Vec<Rational>>| {
        let mut full = vec![Vec::new(); n_vars];
        for (&j, t) in used.iter().zip(transfers) {
            full[j] = t;
        }
        full
    };
    if model.bose_modes.is_empty() && model.spins.is_empty() {
        let problem = SwProblem {
            higher: Vec::new(),
            h0: fermi_poly(&model.h0),
            perturbations: used
                .iter()
                .map(|&j| {
                    let (name, terms) = &model.perturbations[j];
                    (name.clone(), fermi_poly(terms))
                })
                .collect(),
        };
        let r = schrieffer_wolff_fermi(&problem, opts).map_err(LatticeError::Sw)?;
        let (mut order, mut stopped) = (r.order, r.stopped.clone());
        let mut probes = Vec::new();
        for (_, terms) in &model.probes {
            let t = transformed_fermi(&r.generator, &fermi_poly(terms), used.len(), r.order, opts);
            order = order.min(t.order);
            stopped = stopped.or(t.stopped);
            probes.push(
                t.series
                    .iter()
                    .map(|(e, op)| (widen(e), fermi_terms(op)))
                    .collect(),
            );
        }
        return Ok(Expanded {
            probes,
            order,
            terms: r
                .h_eff
                .iter()
                .map(|(e, op)| (widen(e), fermi_terms(op)))
                .collect(),
            generator: r
                .generator
                .iter()
                .map(|(e, op)| (widen(e), fermi_terms(op)))
                .collect(),
            transfers: spread(r.transfers),
            peak_terms: r.peak_terms,
            stopped,
        });
    }
    let poly = |terms: &[FermiTerm]| {
        mixed_poly_with_bose_caps(terms, &model.spins, &model.bose_max_occ).ok_or_else(|| {
            LatticeError::Model(
                "internal: a cluster model names a spin or a weight it does not declare".into(),
            )
        })
    };
    let problem = SwProblem {
        higher: Vec::new(),
        h0: poly(&model.h0)?,
        perturbations: used
            .iter()
            .map(|&j| {
                let (name, terms) = &model.perturbations[j];
                Ok((name.clone(), poly(terms)?))
            })
            .collect::<Result<_, LatticeError>>()?,
    };
    let r = schrieffer_wolff_mixed(&problem, opts).map_err(LatticeError::Sw)?;
    let (mut order, mut stopped) = (r.order, r.stopped.clone());
    let mut probes = Vec::new();
    for (_, terms) in &model.probes {
        let t = transformed_mixed(&r.generator, &poly(terms)?, used.len(), r.order, opts);
        order = order.min(t.order);
        stopped = stopped.or(t.stopped);
        probes.push(
            t.series
                .iter()
                .map(|(e, op)| (widen(e), model.physical_terms(op)))
                .collect(),
        );
    }
    Ok(Expanded {
        probes,
        order,
        terms: r
            .h_eff
            .iter()
            .map(|(e, op)| (widen(e), model.physical_terms(op)))
            .collect(),
        generator: r
            .generator
            .iter()
            .map(|(e, op)| (widen(e), model.physical_terms(op)))
            .collect(),
        transfers: spread(r.transfers),
        peak_terms: r.peak_terms,
        stopped,
    })
}

/// Run `job` on every item, on as many threads as the machine offers; the results come
/// back in the order of the items.
fn in_parallel<T: Sync, R: Send>(items: &[T], job: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(items.len().max(1));
    let next = AtomicUsize::new(0);
    let mut slots: Vec<Option<R>> = (0..items.len()).map(|_| None).collect();
    let parts: Vec<Vec<(usize, R)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(i) else { break };
                        done.push((i, job(item)));
                    }
                    done
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a cluster expansion panicked"))
            .collect()
    });
    for (i, r) in parts.into_iter().flatten() {
        slots[i] = Some(r);
    }
    slots
        .into_iter()
        .map(|r| r.expect("every item ran"))
        .collect()
}

fn check_by_embeddings(
    host: &Host<'_>,
    clusters: &[Cluster],
    results: &[Option<Expanded>],
    reached: u32,
    per_cell: &Series,
) -> Result<(), LatticeError> {
    let mut incident: BTreeMap<u32, BTreeSet<Vec<Pos>>> = BTreeMap::new();
    for word in host.perturbations.iter().flat_map(|op| op.keys()) {
        let support = host.closed(word.sites()).map_err(LatticeError::Model)?;
        for &(y, x, s) in &support {
            incident
                .entry(s)
                .or_default()
                .insert(moved(&support, (-y, -x)).into_iter().collect());
        }
    }
    let mut animals = BTreeMap::new();
    let mut queue = std::collections::VecDeque::new();
    for s in 0..host.lattice.per_cell {
        queue.push_back((host.unit((0, 0, s)).map_err(LatticeError::Model)?, 0));
    }
    while let Some((sites, n)) = queue.pop_front() {
        let key = canonical(&sites).0;
        if animals.contains_key(&key) {
            continue;
        }
        animals.insert(key, n);
        if n >= reached {
            continue;
        }
        for &(y, x, s) in &sites {
            for patch in incident.get(&s).into_iter().flatten() {
                let mut union = sites.clone();
                union.extend(patch.iter().map(|&(dy, dx, t)| (y + dy, x + dx, t)));
                if union.len() > sites.len() {
                    queue.push_back((union, n + 1));
                }
            }
        }
    }
    let planned: BTreeMap<_, _> = clusters
        .iter()
        .filter_map(|c| {
            c.steps
                .filter(|&n| n <= reached)
                .map(|n| (c.sites.clone(), n))
        })
        .collect();
    for (sites, &n) in animals.iter().chain(&planned) {
        if animals.get(sites) != planned.get(sites) {
            return Err(LatticeError::MissingSupport(n, sites.clone()));
        }
    }
    let mut multiplicities = vec![1i64; clusters.len()];
    let mut direct = Series::new();
    let indices: BTreeMap<_, _> = clusters
        .iter()
        .enumerate()
        .map(|(i, c)| (&c.sites, i))
        .collect();
    for (i, cluster) in clusters.iter().enumerate().rev() {
        let count = multiplicities[i];
        if count == 0 {
            continue;
        }
        let sites = cluster.sites.iter().copied().collect();
        for (j, sub) in clusters[..i]
            .iter()
            .enumerate()
            .take_while(|(_, s)| s.sites.len() < cluster.sites.len())
        {
            let copies = Host::placements(&sub.sites, &sites).len() as i64;
            multiplicities[j] -= count * copies;
        }
        let raw = cluster
            .image_of
            .as_ref()
            .map_or(i, |(rep, _, _)| indices[rep]);
        let Some(result) = &results[raw] else {
            continue;
        };
        let scale = Rational::from_i64(count);
        for (e, terms) in &result.terms {
            if degree(e) > reached {
                continue;
            }
            let mut op = host.lifted(&clusters[raw].sites, terms);
            if let Some((_, g, shift)) = &cluster.image_of {
                op = transformed(&op, g, *shift);
            }
            let target = direct.entry(e.clone()).or_default();
            for (word, c) in anchored(&op) {
                add_to(target, word, &c.scale(&scale));
            }
        }
    }
    let mismatch = direct
        .keys()
        .chain(per_cell.keys())
        .filter(|e| {
            let a = direct.get(*e);
            let b = per_cell.get(*e);
            a.into_iter().chain(b).flat_map(|op| op.keys()).any(|word| {
                a.and_then(|op| op.get(word)).filter(|c| !c.is_zero())
                    != b.and_then(|op| op.get(word)).filter(|c| !c.is_zero())
            })
        })
        .min_by_key(|e| degree(e));
    if let Some(e) = mismatch {
        return Err(LatticeError::Disagreement(e.clone()));
    }
    Ok(())
}

fn plan_clusters(host: &Host<'_>, order: u32) -> Result<Vec<Cluster>, String> {
    let grown = host.grow(order)?;

    let group = host.point_group();

    // Close the set under connected subclusters and orbit representatives. Smaller
    // clusters come first, and among those of one size the representatives.
    let mut clusters: BTreeMap<(usize, bool, Vec<Pos>), Cluster> = BTreeMap::new();
    let mut pending: Vec<Vec<Pos>> = grown.keys().cloned().collect();
    let mut known: BTreeSet<Vec<Pos>> = BTreeSet::new();
    while let Some(sites) = pending.pop() {
        if !known.insert(sites.clone()) {
            continue;
        }
        let (least, g, shift) = host.representative(&sites, &group);
        let image_of = (least != sites).then_some((least, g, shift));
        let subclusters = match &image_of {
            Some((least, _, _)) => {
                pending.push(least.clone());
                Vec::new()
            }
            None => host.subclusters(&sites)?,
        };
        pending.extend(subclusters.iter().map(|(s, _)| s.clone()));
        clusters.insert(
            (sites.len(), image_of.is_some(), sites.clone()),
            Cluster {
                steps: grown.get(&sites).copied(),
                sites,
                subclusters,
                image_of,
            },
        );
    }
    Ok(clusters.into_values().collect())
}

pub fn representative_model(
    model: &FermiSwModel,
    lattice: SwLattice,
    index: Option<usize>,
) -> Result<FermiSwModel, String> {
    let host = Host::new(model, lattice)?;
    let mut reps = plan_clusters(&host, model.order)?
        .into_iter()
        .filter(|c| c.image_of.is_none())
        .map(|c| host.restricted(&c.sites))
        .filter(|m| m.perturbations.iter().any(|(_, terms)| !terms.is_empty()));
    match index {
        Some(i) => reps.nth(i),
        None => reps.next_back(),
    }
    .ok_or_else(|| "no such finite SW cluster representative".into())
}

/// Dress observable words whose support spans multiple `H₀` units (bond operators).
///
/// For a word `u` spanning units `U(u)`, the generator `S(C) = Σ_a S(C_a)` is additive
/// over `V`-connected components `C_a`. Any component disjoint from `U(u)` commutes with
/// `u` and cancels under Möbius subtraction, so only clusters `C ⊇ U(u)` where every
/// `V`-connected component intersects `U(u)` can have non-zero weight `W(C; u)`.
fn dress_multi_unit_words(
    host: &Host<'_>,
    clusters: &[Cluster],
    results: &[Option<Expanded>],
    reached: u32,
    opts: &SwOptions,
    dressed: &mut [Series],
) -> Result<(), LatticeError> {
    if host.multi_unit_probe_words.is_empty() {
        return Ok(());
    }
    let mut gen_cache: BTreeMap<Vec<Pos>, Series> = BTreeMap::new();
    for (cluster, result) in clusters.iter().zip(results) {
        let generator = if let Some((least, g, shift)) = &cluster.image_of {
            gen_cache
                .get(least)
                .map(|src| {
                    src.iter()
                        .map(|(e, op)| (e.clone(), transformed(op, g, *shift)))
                        .collect()
                })
                .unwrap_or_default()
        } else if let Some(r) = result {
            r.generator
                .iter()
                .filter(|(e, _)| degree(e) <= reached)
                .map(|(e, terms)| (e.clone(), host.lifted(&cluster.sites, terms)))
                .collect()
        } else {
            Series::new()
        };
        gen_cache.insert(cluster.sites.clone(), generator);
    }

    let check_deadline = || -> Result<(), LatticeError> {
        if opts
            .deadline
            .is_some_and(|d| std::time::Instant::now() >= d)
        {
            return Err(LatticeError::Sw(SwError::Deadline));
        }
        Ok(())
    };

    for word in &host.multi_unit_probe_words {
        check_deadline()?;
        let seed = host.closed(word.sites()).map_err(LatticeError::Model)?;
        let seed_vec: Vec<Pos> = seed.iter().copied().collect();
        let mut steps_map: BTreeMap<Vec<Pos>, u32> = BTreeMap::from([(seed_vec.clone(), 0)]);
        let mut frontier = vec![seed_vec];
        for step in 1..=reached {
            check_deadline()?;
            let mut next = Vec::new();
            for cluster_sites in &frontier {
                check_deadline()?;
                let set: BTreeSet<Pos> = cluster_sites.iter().copied().collect();
                for link in &host.links {
                    for a in link {
                        for p in cluster_sites.iter().filter(|p| p.2 == a.2) {
                            let (dy, dx) = (p.0 - a.0, p.1 - a.1);
                            let placed: Vec<Pos> =
                                link.iter().map(|&(y, x, s)| (y + dy, x + dx, s)).collect();
                            if placed.iter().all(|q| set.contains(q)) {
                                continue;
                            }
                            let mut grown = set.clone();
                            grown.extend(host.closed(placed).map_err(LatticeError::Model)?);
                            let units = host.unit_count(&grown).map_err(LatticeError::Model)?;
                            if units > MAX_UNITS {
                                return Err(LatticeError::Model(format!(
                                    "a bond-observable cluster grew to {units} H₀ units (at most {MAX_UNITS})"
                                )));
                            }
                            let key: Vec<Pos> = grown.into_iter().collect();
                            if !steps_map.contains_key(&key) {
                                steps_map.insert(key.clone(), step);
                                next.push(key);
                            }
                        }
                    }
                }
            }
            frontier = next;
        }

        // Close under all proper anchored subclusters containing `seed`.
        let is_anchored = |sites: &BTreeSet<Pos>| -> bool {
            host.components(sites)
                .into_iter()
                .all(|comp| comp.iter().any(|p| seed.contains(p)))
        };
        let mut all_clusters: BTreeSet<Vec<Pos>> = steps_map.keys().cloned().collect();
        let mut queue: Vec<Vec<Pos>> = steps_map.keys().cloned().collect();
        while let Some(c_sites) = queue.pop() {
            check_deadline()?;
            let mut extra_units: Vec<BTreeSet<Pos>> = Vec::new();
            let mut covered = seed.clone();
            for &p in &c_sites {
                if covered.contains(&p) {
                    continue;
                }
                let unit = host.unit(p).map_err(LatticeError::Model)?;
                covered.extend(unit.iter().copied());
                extra_units.push(unit);
            }
            if extra_units.len() > 14 {
                return Err(LatticeError::Model(format!(
                    "a bond-observable cluster spans {} extra H₀ units beyond the observable (at most 14)",
                    extra_units.len()
                )));
            }
            let total_masks = 1usize << extra_units.len();
            for mask in 0..(total_masks - 1) {
                if mask % 256 == 0 {
                    check_deadline()?;
                }
                let mut sub = seed.clone();
                for (bit, unit) in extra_units.iter().enumerate() {
                    if (mask >> bit) & 1 == 1 {
                        sub.extend(unit.iter().copied());
                    }
                }
                if is_anchored(&sub) {
                    let key: Vec<Pos> = sub.into_iter().collect();
                    if all_clusters.insert(key.clone()) {
                        queue.push(key);
                    }
                }
            }
        }

        let mut ordered: Vec<Vec<Pos>> = all_clusters.into_iter().collect();
        ordered.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));

        let mut anchored_weights: BTreeMap<Vec<Pos>, Series> = BTreeMap::new();
        for c_sites in &ordered {
            check_deadline()?;
            let c_set: BTreeSet<Pos> = c_sites.iter().copied().collect();
            let mut gen_c = Series::new();
            for comp in host.components(&c_set) {
                let comp_set: BTreeSet<Pos> = comp.into_iter().collect();
                let (canon_comp, shift) = canonical(&comp_set);
                if !gen_cache.contains_key(&canon_comp) {
                    let mut m = host.restricted(&canon_comp);
                    m.probes.clear();
                    let generator = if m.perturbations.iter().all(|(_, t)| t.is_empty()) {
                        Series::new()
                    } else {
                        let comp_opts = SwOptions {
                            order: reached,
                            ..opts.clone()
                        };
                        let r = expand(&m, &comp_opts)?;
                        if r.order < reached {
                            return Err(LatticeError::Sw(r.stopped.unwrap_or(SwError::Deadline)));
                        }
                        r.generator
                            .iter()
                            .filter(|(e, _)| degree(e) <= reached)
                            .map(|(e, terms)| (e.clone(), host.lifted(&canon_comp, terms)))
                            .collect()
                    };
                    gen_cache.insert(canon_comp.clone(), generator);
                }
                if let Some(comp_gen) = gen_cache.get(&canon_comp) {
                    for (e, op) in comp_gen {
                        let dst = gen_c.entry(e.clone()).or_default();
                        for (w, coeff) in op {
                            add_to(dst, w.shifted(shift), coeff);
                        }
                    }
                }
            }
            for op in gen_c.values_mut() {
                op.retain(|_, c| !c.is_zero());
            }
            gen_c.retain(|_, op| !op.is_empty());

            let mut weight = host.transform_word(c_sites, &gen_c, word, reached, opts)?;
            for (sub, sub_weight) in &anchored_weights {
                if sub.len() < c_sites.len() && sub.iter().all(|p| c_set.contains(p)) {
                    for (e, op) in sub_weight {
                        let target = weight.entry(e.clone()).or_default();
                        for (w, coeff) in op {
                            add_to(target, w.clone(), &coeff.scale(&Rational::from_i64(-1)));
                        }
                    }
                }
            }
            for op in weight.values_mut() {
                op.retain(|_, c| !c.is_zero());
            }
            weight.retain(|_, op| !op.is_empty());
            if let Some(&steps) = steps_map.get(c_sites)
                && let Some(e) = weight.keys().find(|e| degree(e) < steps)
            {
                return Err(LatticeError::Model(format!(
                    "internal: a bond observable on a cluster that {steps} perturbation terms connect has a weight of order {}; the generator is not additive over disconnected clusters",
                    degree(e)
                )));
            }
            for ((_, local), total) in host.probes.iter().zip(dressed.iter_mut()) {
                let Some(coefficient) = local.get(word) else {
                    continue;
                };
                for (e, op) in &weight {
                    let target = total.entry(e.clone()).or_default();
                    for (w, coeff) in op {
                        add_to(target, w.clone(), &(coeff * coefficient));
                    }
                }
            }
            anchored_weights.insert(c_sites.clone(), weight);
        }
    }
    Ok(())
}

/// The linked-cluster expansion of a lattice model written on its periodic box.
pub fn expand_lattice(
    model: &FermiSwModel,
    lattice: SwLattice,
    opts: &SwOptions,
) -> Result<LatticeExpansion, LatticeError> {
    let host = Host::new(model, lattice).map_err(LatticeError::Model)?;
    let clusters = plan_clusters(&host, opts.order).map_err(LatticeError::Model)?;
    let models: Vec<Option<FermiSwModel>> = clusters
        .iter()
        .map(|c| c.image_of.is_none().then(|| host.restricted(&c.sites)))
        .collect();
    let expanded = in_parallel(&models, |m| {
        let Some(m) = m else { return Ok(None) };
        if m.perturbations.iter().all(|(_, terms)| terms.is_empty()) {
            return Ok(None);
        }
        expand(m, opts).map(Some)
    });
    let mut results = Vec::with_capacity(expanded.len());
    for r in expanded {
        results.push(r?);
    }

    let reached = results
        .iter()
        .flatten()
        .map(|r| r.order)
        .min()
        .unwrap_or(opts.order);
    let stopped = results.iter().flatten().find_map(|r| r.stopped.clone());
    let peak_terms = results
        .iter()
        .flatten()
        .map(|r| r.peak_terms)
        .max()
        .unwrap_or(0);

    let mut weights: BTreeMap<&[Pos], Series> = BTreeMap::new();
    let mut per_cell = Series::new();
    let mut probe_weights: BTreeMap<&[Pos], BTreeMap<Word, Series>> = BTreeMap::new();
    let mut dressed: Vec<Series> = vec![Series::new(); host.probes.len()];
    for (cluster, result) in clusters.iter().zip(&results) {
        let mut carried: BTreeMap<Word, Series> = BTreeMap::new();
        if let Some((least, g, shift)) = &cluster.image_of {
            for (word, series) in &probe_weights[least.as_slice()] {
                let (image, negative) = word.transformed(g);
                let sign = Rational::from_i64(if negative { -1 } else { 1 });
                let series = series
                    .iter()
                    .map(|(e, op)| {
                        let mut op = transformed(op, g, *shift);
                        op.values_mut().for_each(|c| *c = c.scale(&sign));
                        (e.clone(), op)
                    })
                    .collect();
                carried.insert(image.shifted(*shift), series);
            }
        } else {
            for (i, word) in host.placed(&cluster.sites).into_iter().enumerate() {
                let mut weight = Series::new();
                match result {
                    Some(r) => {
                        for (e, terms) in &r.probes[i] {
                            if degree(e) <= reached {
                                weight.insert(e.clone(), host.lifted(&cluster.sites, terms));
                            }
                        }
                    }
                    None => {
                        weight.insert(
                            vec![0u8; host.perturbations.len()],
                            Op::from([(word.clone(), CRational::one())]),
                        );
                    }
                }
                for (sub, shift) in &cluster.subclusters {
                    let inside = word.shifted((-shift.0, -shift.1));
                    let Some(series) = probe_weights[sub.as_slice()].get(&inside) else {
                        continue;
                    };
                    for (e, op) in series {
                        let target = weight.entry(e.clone()).or_default();
                        for (w, c) in op {
                            add_to(target, w.shifted(*shift), &c.scale(&Rational::from_i64(-1)));
                        }
                    }
                }
                for op in weight.values_mut() {
                    op.retain(|_, c| !c.is_zero());
                }
                weight.retain(|_, op| !op.is_empty());
                if let Some(steps) = cluster.steps
                    && let Some(e) = weight.keys().find(|e| degree(e) < steps)
                {
                    return Err(LatticeError::Model(format!(
                        "internal: an observable on a cluster that {steps} perturbation terms connect has a weight of order {}; the generator is not additive over disconnected clusters",
                        degree(e)
                    )));
                }
                carried.insert(word, weight);
            }
        }
        for (word, weight) in &carried {
            let (y, x) = corner(&word.sites());
            let template = word.shifted((-y, -x));
            for ((_, local), total) in host.probes.iter().zip(&mut dressed) {
                let Some(coefficient) = local.get(&template) else {
                    continue;
                };
                for (e, op) in weight {
                    let target = total.entry(e.clone()).or_default();
                    for (w, c) in op {
                        add_to(target, w.shifted((-y, -x)), &(c * coefficient));
                    }
                }
            }
        }
        probe_weights.insert(&cluster.sites, carried);
        let mut weight = Series::new();
        if let Some((least, g, shift)) = &cluster.image_of {
            for (e, op) in &weights[least.as_slice()] {
                weight.insert(e.clone(), transformed(op, g, *shift));
            }
        }
        for (e, terms) in result.iter().flat_map(|r| &r.terms) {
            if degree(e) <= reached {
                weight.insert(e.clone(), host.lifted(&cluster.sites, terms));
            }
        }
        for (sub, shift) in &cluster.subclusters {
            for (e, op) in &weights[sub.as_slice()] {
                let target = weight.entry(e.clone()).or_default();
                for (word, c) in op {
                    add_to(
                        target,
                        word.shifted(*shift),
                        &c.scale(&Rational::from_i64(-1)),
                    );
                }
            }
        }
        for op in weight.values_mut() {
            op.retain(|_, c| !c.is_zero());
        }
        weight.retain(|_, op| !op.is_empty());
        if let Some(steps) = cluster.steps
            && let Some(e) = weight.keys().find(|e| degree(e) < steps)
        {
            return Err(LatticeError::Model(format!(
                "internal: the weight of a cluster that {steps} perturbation terms connect has a term of order {}; the expansion is not additive over disconnected clusters",
                degree(e)
            )));
        }
        for (e, op) in &weight {
            let target = per_cell.entry(e.clone()).or_default();
            for (word, c) in op {
                let (y, x) = corner(&word.sites());
                add_to(target, word.shifted((-y, -x)), c);
            }
        }
        weights.insert(&cluster.sites, weight);
    }
    dress_multi_unit_words(&host, &clusters, &results, reached, opts, &mut dressed)?;
    check_by_embeddings(&host, &clusters, &results, reached, &per_cell)?;
    // A multiple of the identity commutes with every generator: the expansion carries the
    // constant of each perturbation over at first order, and no cluster holds it.
    for (j, op) in host.perturbations.iter().enumerate() {
        if let Some(c) = op.get(&Word::default())
            && reached >= 1
        {
            let mut e = vec![0u8; host.perturbations.len()];
            e[j] = 1;
            add_to(per_cell.entry(e).or_default(), Word::default(), c);
        }
    }
    for op in per_cell.values_mut() {
        op.retain(|_, c| !c.is_zero());
    }
    per_cell.retain(|_, op| !op.is_empty());

    let mut transfers: Vec<BTreeSet<Rational>> = vec![BTreeSet::new(); model.perturbations.len()];
    for r in results.iter().flatten() {
        for (all, own) in transfers.iter_mut().zip(&r.transfers) {
            all.extend(own.iter().cloned());
        }
    }
    let transfers: Vec<Vec<String>> = transfers
        .iter()
        .map(|ts| ts.iter().map(ToString::to_string).collect())
        .collect();
    let vars: Vec<SmolStr> = model.perturbations.iter().map(|(n, _)| n.clone()).collect();
    let effective = host.per_cell(model.name.clone(), &per_cell, reached, &transfers);
    let probes = host
        .probes
        .iter()
        .zip(&mut dressed)
        .map(|((name, _), series)| {
            for op in series.values_mut() {
                op.retain(|_, c| !c.is_zero());
            }
            series.retain(|_, op| !op.is_empty());
            (
                name.clone(),
                host.per_cell(name.clone(), series, reached, &transfers),
            )
        })
        .collect();

    let position: BTreeMap<&[Pos], usize> = clusters
        .iter()
        .enumerate()
        .map(|(i, c)| (c.sites.as_slice(), i))
        .collect();
    let plan = serde_json::Value::Array(
        clusters
            .iter()
            .map(|c| {
                if let Some((least, g, (dy, dx))) = &c.image_of {
                    return serde_json::json!({
                        "sites": c.sites.iter().map(|&(y, x, s)| (x, y, s)).collect::<Vec<_>>(),
                        "connecting_terms": c.steps,
                        "image_of": position[least.as_slice()],
                        "map": [g.linear[0][0],g.linear[0][1],g.linear[1][0],g.linear[1][1]],
                        "site_images": g.images.iter().map(|&([x,y,_],s)|(x,y,s)).collect::<Vec<_>>(),
                        "shift": (dx, dy),
                    });
                }
                serde_json::json!({
                    "sites": c.sites.iter().map(|&(y, x, s)| (x, y, s)).collect::<Vec<_>>(),
                    "connecting_terms": c.steps,
                    "subtract": c
                        .subclusters
                        .iter()
                        .map(|(sub, (dy, dx))| serde_json::json!({
                            "cluster": position[sub.as_slice()],
                            "shift": (dx, dy),
                        }))
                        .collect::<Vec<_>>(),
                })
            })
            .collect(),
    );
    let finite = models
        .into_iter()
        .zip(results)
        .filter_map(|(m, r)| {
            let (m, r) = (m?, r?);
            let effective = EffectiveHamiltonian {
                name: m.name.clone(),
                vars: vars.clone(),
                order: reached,
                modes: m.modes.clone(),
                bose_modes: m.bose_modes.clone(),
                spins: m.spins.clone(),
                terms: r
                    .terms
                    .into_iter()
                    .filter(|(e, _)| degree(e) <= reached)
                    .collect(),
                transfers: r
                    .transfers
                    .iter()
                    .map(|ts| ts.iter().map(ToString::to_string).collect())
                    .collect(),
                reduced: None,
                dressed: BTreeMap::new(),
                cell: None,
            };
            Some((m, effective))
        })
        .collect();
    let h0_in_cell = host.h0.keys().all(|w| {
        let sites = w.sites();
        sites
            .first()
            .is_none_or(|&(y, x, _)| sites.iter().all(|&(y2, x2, _)| (y2, x2) == (y, x)))
    });
    let cell = h0_in_cell.then(|| {
        let sites: Vec<Pos> = (0..lattice.per_cell).map(|s| (0, 0, s)).collect();
        let mut cell = host.restricted(&sites);
        if let Some(c) = host.h0.get(&Word::default()) {
            cell.h0.push(FermiTerm {
                re: c.re.clone(),
                im: c.im.clone(),
                create: Vec::new(),
                annihilate: Vec::new(),
                bose: Vec::new(),
                spin: Vec::new(),
            });
        }
        cell
    });
    Ok(LatticeExpansion {
        effective,
        clusters: finite,
        plan,
        cell,
        probes,
        peak_terms,
        stopped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_box_spanning_interaction_is_rejected_not_dropped() {
        let lattice = SwLattice {
            dims: (4, 1),
            per_cell: 1,
        };
        let nnn = |a: u32, b: u32| FermiTerm {
            re: Rational::from_i64(1),
            im: Rational::from_i64(0),
            create: vec![a],
            annihilate: vec![b],
            bose: Vec::new(),
            spin: Vec::new(),
        };
        let model = FermiSwModel {
            physical: BTreeMap::new(),
            name: SmolStr::new("nnn_chain"),
            modes: (0..4).map(|i| SmolStr::new(format!("c_{i}"))).collect(),
            h0: Vec::new(),
            perturbations: vec![(
                SmolStr::new("t"),
                vec![nnn(0, 2), nnn(1, 3), nnn(2, 0), nnn(3, 1)],
            )],
            higher: Vec::new(),
            order: 2,
            symmetry: None,
            spin: None,
            bose_modes: Vec::new(),
            bose_max_occ: Vec::new(),
            host: None,
            spins: Vec::new(),
            geometry: ClusterGeometry {
                sites: 4,
                bonds: vec![(0, 1), (1, 2), (2, 3), (3, 0)],
                fermion_site: vec![0, 1, 2, 3],
                boson_site: Vec::new(),
                spin_site: Vec::new(),
            },
            lattice: Some(lattice),
            probes: Vec::new(),
            dressed_probes: Vec::new(),
        };
        let err = Host::new(&model, lattice).err().unwrap();
        assert!(err.contains("cannot be reconstructed"), "{err}");
    }
}
