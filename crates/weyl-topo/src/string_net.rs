//! Multiplicity-free Levin–Wen string nets on oriented trivalent cell complexes.
//!
//! **Face frame.** A face is read along its traversal. At vertex i the inward outer leg
//! b_i fuses with the incoming boundary label a_(i-1) to the outgoing label a_i, so the
//! vertex is the comb vector Ψ^{a_(i-1) b_i}_{a_i}. Labels are oriented by the traversal
//! (boundary) or inward (legs); a reversed edge reads as the dual. Sliding a clockwise
//! loop s through vertex i uses the coefficient action (transpose of the stored F-table)
//! F^{s,a'_(i-1),b_i}_{a_i}[a_(i-1),a'_i]; see [`StringNet::loop_block`]. All of this
//! depends on the face length only, so one [`PlaquetteBlocks`] serves every hexagon.
//!
use std::collections::{BTreeMap, BTreeSet};

use weyl_canonical::OperatorAlgebra;
use weyl_num::Cyclotomic;

use crate::{FusionData, GaugeLattice, MatrixUnitOp};
use weyl_group::FinGroup;

type Configuration = Vec<u32>;
pub(crate) type State = BTreeMap<Configuration, Cyclotomic>;
type Column = Vec<(Configuration, Cyclotomic)>;
type Columns = BTreeMap<Configuration, Column>;

/// The diagonal norm ⟨I|I⟩ = Π_v base^{k(v)/2} of the configuration basis, with k read
/// from the face-frame vertex triple (a_(i-1), b_i, a_i). Data in a unitary gauge use
/// the empty table. A gauge whose vertex norms leave the coefficient field (Fibonacci
/// over Q(ζ₁₀): √φ per τττ vertex) still yields in-field ratios as long as Σ k has one
/// parity on every outer sector, which [`StringNet::plaquette_blocks`] checks. The base
/// must be positive and the table invariant under ρ, so that the norm belongs to the
/// physical vertex rather than to the face it is read from.
#[derive(Debug, Clone)]
pub struct VertexMetric {
    pub base: Cyclotomic,
    pub exponents: BTreeMap<[u32; 3], u32>,
}

#[derive(Debug, Clone)]
pub struct StringNet {
    pub category: FusionData,
    /// The clockwise loop values d_s, giving B_p = Σ_s d_s B_p^s / Σ_s d_s d_s̄.
    pub dimensions: Vec<Cyclotomic>,
    bends: Vec<Cyclotomic>,
    pub metric: VertexMetric,
}

/// A face placed in a lattice: its boundary in traversal order, the outer leg at the
/// start of each boundary edge, and how many rotations ρ take each vertex from this
/// face's reading to its canonical one (whose incoming edge has the least identifier).
#[derive(Debug, Clone)]
pub struct Face {
    pub boundary: Vec<(u32, bool)>,
    pub outer: Vec<(u32, bool)>,
    rotations: Vec<u8>,
}

/// The projected loop operator of a face of fixed length, one block per outer sector,
/// in the face frame.
#[derive(Debug, Clone)]
pub struct PlaquetteBlocks {
    pub sectors: BTreeMap<Configuration, MatrixUnitOp>,
    columns: BTreeMap<Configuration, Columns>,
}

type Sink<'a> = Option<&'a mut dyn FnMut(ContractionStep<'_>)>;

pub enum ContractionStep<'a> {
    Projectors(&'a PlaquetteBlocks),
    /// A term of the reverse composition in a commutator column.
    ReverseProduct(&'a [u32], &'a Cyclotomic, &'a Cyclotomic),
    EndCommutator,
    Product(&'a [u32], &'a Cyclotomic, &'a Cyclotomic),
    Column(&'a State),
    Diagonal(&'a Cyclotomic),
    Trace(&'a Cyclotomic),
}

impl PlaquetteBlocks {
    /// Index face-frame sector operators on the slots `0..len` by input column.
    /// Identity slots are restored so that every key spells whole configurations.
    pub(crate) fn from_sectors(sectors: BTreeMap<Configuration, MatrixUnitOp>, len: usize) -> Self {
        let sites: Vec<_> = (0..len as u32).collect();
        let columns = sectors
            .iter()
            .map(|(legs, op)| {
                let mut by_input: Columns = BTreeMap::new();
                for (key, c) in op.entries_on(&sites) {
                    let (row, col) = split(&key);
                    by_input.entry(col).or_default().push((row, c));
                }
                (legs.clone(), by_input)
            })
            .collect();
        Self { sectors, columns }
    }
}

#[derive(Debug, Clone)]
pub struct StringNetReport {
    pub vertices: usize,
    pub edges: usize,
    pub plaquettes: usize,
    pub allowed_states: usize,
    pub adjacent_pairs: usize,
    pub ground_state_degeneracy: Cyclotomic,
}

pub(crate) fn configurations(dim: u32, size: usize) -> Vec<Configuration> {
    (0..size).fold(vec![vec![]], |out, _| {
        out.into_iter()
            .flat_map(|v| {
                (0..dim).map(move |a| {
                    let mut next = v.clone();
                    next.push(a);
                    next
                })
            })
            .collect()
    })
}

pub(crate) fn add(into: &mut State, key: Configuration, value: Cyclotomic) {
    let sum = into
        .get(&key)
        .map_or_else(|| value.clone(), |old| old + &value);
    if sum.is_zero() {
        into.remove(&key);
    } else {
        into.insert(key, sum);
    }
}

fn split(key: &[(u32, u32)]) -> (Configuration, Configuration) {
    key.iter().copied().unzip()
}

impl Face {
    pub fn of(lattice: &GaugeLattice, p: usize) -> Self {
        let boundary = lattice.plaquettes[p].clone();
        let outer = lattice.plaquette_outer_legs(p);
        let len = boundary.len();
        let rotations = (0..len)
            .map(|i| {
                let (prev, leg, next) =
                    (boundary[(i + len - 1) % len].0, outer[i].0, boundary[i].0);
                // ρ sends (prev, leg, next) to (leg, next, prev).
                match prev.min(leg).min(next) {
                    e if e == prev => 0,
                    e if e == leg => 1,
                    _ => 2,
                }
            })
            .collect();
        Self {
            boundary,
            outer,
            rotations,
        }
    }

    fn edges(&self) -> impl Iterator<Item = u32> + '_ {
        self.boundary.iter().chain(&self.outer).map(|&(e, _)| e)
    }

    /// Whether either face's loop rewrites an edge the other one reads.
    fn touches(&self, other: &Self) -> bool {
        let rewrites =
            |a: &Self, b: &Self| b.edges().any(|e| a.boundary.iter().any(|&(f, _)| e == f));
        rewrites(self, other) || rewrites(other, self)
    }

    /// Rename edges by a monotone map, which keeps every canonical vertex frame.
    fn relabel(&self, map: impl Fn(u32) -> u32) -> Self {
        let rename = |path: &[(u32, bool)]| path.iter().map(|&(e, f)| (map(e), f)).collect();
        Self {
            boundary: rename(&self.boundary),
            outer: rename(&self.outer),
            rotations: self.rotations.clone(),
        }
    }
}

impl StringNet {
    pub(crate) fn apply_column(
        &self,
        blocks: &PlaquetteBlocks,
        face: &Face,
        column: &State,
        emit: &mut dyn FnMut(ContractionStep<'_>),
    ) -> State {
        let mut next = State::new();
        self.column_products(blocks, face, column, |output, c, d| {
            emit(ContractionStep::Product(&output, c, d));
            add(&mut next, output, c * d);
        });
        next
    }

    pub(crate) fn column_products(
        &self,
        blocks: &PlaquetteBlocks,
        face: &Face,
        column: &State,
        mut product: impl FnMut(Configuration, &Cyclotomic, &Cyclotomic),
    ) {
        for (input, c) in column {
            for (output, d) in self.apply(blocks, face, input) {
                product(output, c, &d);
            }
        }
    }

    pub fn new(category: FusionData) -> Result<Self, String> {
        let (n, size) = (category.n, category.simples());
        if category.has_multiplicities() {
            return Err("string-net edges require multiplicity-free fusion data".into());
        }
        let unit = (0, 0, 0);
        let mut dimensions = Vec::with_capacity(size);
        let mut bends = Vec::with_capacity(size);
        for a in 0..size {
            let dual = category.dual(a);
            let zigzag = category.f(a, dual, a, a, unit, unit);
            let dimension = if category.product(a, dual) == [0] {
                Cyclotomic::one(n)
            } else {
                zigzag.inv().ok_or_else(|| {
                    format!("{} has no nondegenerate evaluation", category.names[a])
                })?
            };
            bends.push(&zigzag * &dimension);
            dimensions.push(dimension);
        }
        for a in 0..size {
            for b in 0..size {
                let sum = (0..size)
                    .filter(|&c| category.multiplicity(a, b, c) == 1)
                    .fold(Cyclotomic::zero(n), |s, c| &s + &dimensions[c]);
                if &dimensions[a] * &dimensions[b] != sum {
                    return Err(format!(
                        "loop values violate d_a d_b = Σ N_ab^c d_c at ({a}, {b})"
                    ));
                }
            }
        }
        let net = Self {
            metric: VertexMetric {
                base: Cyclotomic::one(n),
                exponents: BTreeMap::new(),
            },
            category,
            dimensions,
            bends,
        };
        for v in net.vertices() {
            let once = net.rotate(v);
            let cycle = &(&net.rotation(v) * &net.rotation(once)) * &net.rotation(net.rotate(once));
            if !cycle.is_one() {
                return Err(format!(
                    "vertex rotation of {v:?} does not have order three"
                ));
            }
        }
        Ok(net)
    }

    pub fn with_metric(mut self, metric: VertexMetric) -> Self {
        self.metric = metric;
        self
    }

    /// Fibonacci in the gauge of [`FusionData::fibonacci`], whose τττ vertices carry √φ.
    pub fn fibonacci() -> Self {
        let phi = &Cyclotomic::root(10, 1) + &Cyclotomic::root(10, -1);
        Self::new(FusionData::fibonacci())
            .expect("Fibonacci is a spherical fusion category")
            .with_metric(VertexMetric {
                base: phi,
                exponents: BTreeMap::from([([1, 1, 1], 1)]),
            })
    }

    /// Ising over `Q(ζ₁₆)` in the unitary gauge of [`FusionData::ising`].
    pub fn ising() -> Self {
        Self::new(FusionData::ising()).expect("Ising is a spherical fusion category")
    }

    /// `Rep(S₃)` over `ℚ` in the rational gauge of [`FusionData::rep_s3`], whose σσσ
    /// vertices carry norm factor `1/√2` relative to the `1`/`ε` channels.
    pub fn rep_s3() -> Self {
        let half =
            Cyclotomic::from_rational(2, weyl_num::Rational::new_i64(1, 2).expect("nonzero"));
        Self::new(FusionData::rep_s3())
            .expect("Rep(S₃) is a spherical fusion category")
            .with_metric(VertexMetric {
                base: half,
                exponents: BTreeMap::from([([2, 2, 2], 1)]),
            })
    }

    /// Vec_G: trivial associator, unit loop values, the ordinary inner product.
    pub fn pointed(group: &FinGroup) -> Self {
        let names: Vec<_> = (0..group.order).map(|g| g.to_string()).collect();
        let refs: Vec<_> = names.iter().map(String::as_str).collect();
        let category = FusionData::new(
            1,
            &refs,
            |a, b| vec![group.multiply(a as u32, b as u32) as usize],
            BTreeMap::new(),
            None,
        )
        .expect("group multiplication is associative");
        Self::new(category).expect("Vec_G is a spherical fusion category")
    }

    fn simples(&self) -> u32 {
        self.category.simples() as u32
    }

    fn one(&self) -> Cyclotomic {
        Cyclotomic::one(self.category.n)
    }

    fn dual(&self, a: u32) -> u32 {
        self.category.dual(a as usize) as u32
    }

    pub(crate) fn oriented(&self, a: u32, forward: bool) -> u32 {
        if forward { a } else { self.dual(a) }
    }

    fn admits(&self, [a, b, c]: [u32; 3]) -> bool {
        self.category
            .multiplicity(a as usize, b as usize, c as usize)
            == 1
    }

    fn vertices(&self) -> impl Iterator<Item = [u32; 3]> + '_ {
        configurations(self.simples(), 3)
            .into_iter()
            .map(|v| [v[0], v[1], v[2]])
            .filter(|&v| self.admits(v))
    }

    /// The face-frame vertex triples (a_(i-1), b_i, a_i) of a face configuration.
    fn triples<'a>(inner: &'a [u32], outer: &'a [u32]) -> impl Iterator<Item = [u32; 3]> + 'a {
        let len = inner.len();
        (0..len).map(move |i| [inner[(i + len - 1) % len], outer[i], inner[i]])
    }

    /// ρ(a, b; c) = (b, c̄; ā): the reading of the same vertex from the face across a.
    fn rotate(&self, [a, b, c]: [u32; 3]) -> [u32; 3] {
        [b, self.dual(c), self.dual(a)]
    }

    fn rotation(&self, [a, b, c]: [u32; 3]) -> Cyclotomic {
        let [a, b, c] = [a, b, c].map(|x| x as usize);
        let (cd, ad) = (self.category.dual(c), self.category.dual(a));
        &self.bends[a] * &self.category.f(a, b, cd, 0, (c, 0, 0), (ad, 0, 0))
    }

    /// κ with Ψ_canonical = κ Ψ_face for a vertex `k` rotations from its canonical frame.
    fn frame_factor(&self, v: [u32; 3], k: u8) -> Cyclotomic {
        let mut acc = self.one();
        let mut at = v;
        for _ in 0..k {
            acc = &acc * &self.rotation(at);
            at = self.rotate(at);
        }
        acc.inv().expect("admissible vertices rotate invertibly")
    }

    pub(crate) fn frame(&self, face: &Face, inner: &[u32], outer: &[u32]) -> Cyclotomic {
        Self::triples(inner, outer)
            .zip(&face.rotations)
            .zip(&face.boundary)
            .fold(self.one(), |acc, ((v, &k), &(_, forward))| {
                let value = &acc * &self.frame_factor(v, k);
                if forward {
                    value
                } else {
                    &value * &self.bends[v[2] as usize]
                }
            })
    }

    /// Fusion-rule projector at an oriented vertex. The local cyclic order is read
    /// from a face boundary rather than inferred from numerical edge identifiers.
    pub fn vertex_projector(
        &self,
        lattice: &GaugeLattice,
        vertex: u32,
    ) -> Result<MatrixUnitOp, String> {
        let (p, i) = lattice
            .plaquettes
            .iter()
            .enumerate()
            .find_map(|(p, path)| {
                path.iter()
                    .position(|&(e, f)| {
                        let (u, v) = lattice.edges[e as usize];
                        if f { u == vertex } else { v == vertex }
                    })
                    .map(|i| (p, i))
            })
            .ok_or("vertex has no incident face")?;
        let path = &lattice.plaquettes[p];
        let prev = path[(i + path.len() - 1) % path.len()];
        let next = path[i];
        let leg = lattice.plaquette_outer_legs(p)[i];
        let terms = configurations(self.simples(), 3)
            .into_iter()
            .filter(|a| {
                self.admits([
                    self.oriented(a[0], prev.1),
                    self.oriented(a[1], !leg.1),
                    self.oriented(a[2], next.1),
                ])
            })
            .map(|a| (a.into_iter().map(|x| (x, x)).collect(), self.one()));
        Ok(MatrixUnitOp::from_terms(
            self.category.n,
            self.simples(),
            vec![prev.0, leg.0, next.0],
            terms,
        ))
    }

    fn inner_states(&self, outer: &[u32]) -> Vec<Configuration> {
        let mut states = Vec::new();
        for start in 0..self.simples() {
            let mut paths = vec![Vec::new()];
            for &b in outer {
                paths = paths
                    .into_iter()
                    .flat_map(|path| {
                        let a = path.last().copied().unwrap_or(start);
                        self.category
                            .product(a as usize, b as usize)
                            .iter()
                            .map(move |&c| {
                                let mut next = path.clone();
                                next.push(c as u32);
                                next
                            })
                    })
                    .collect();
            }
            states.extend(paths.into_iter().filter(|p| p.last() == Some(&start)));
        }
        states
    }

    /// The exponent Σ k of the configuration norm (see [`VertexMetric`]).
    fn metric_exponent(&self, inner: &[u32], outer: &[u32]) -> u32 {
        Self::triples(inner, outer)
            .map(|v| self.metric.exponents.get(&v).copied().unwrap_or(0))
            .sum()
    }

    /// The loop operator B^s on one outer sector in the face frame, with Q_v included by
    /// keeping only fusion-admissible input and output states. Sites are the boundary
    /// slots `0..outer.len()`; the coefficient of |a'⟩⟨a| is
    /// Π_i F^{s, a'_(i-1), b_i}_{a_i}[a_(i-1), a'_i]. Only F (never F⁻¹) enters, and only
    /// through oriented labels, so any multiplicity-free associator, including a
    /// nontrivial 3-cocycle, is used as given.
    pub fn loop_block(&self, outer: &[u32], s: usize) -> MatrixUnitOp {
        let len = outer.len();
        let states = self.inner_states(outer);
        let mut terms = Vec::new();
        for input in &states {
            for output in &states {
                let mut c = self.one();
                for i in 0..len {
                    let prev = (i + len - 1) % len;
                    c = &c
                        * &self.category.f(
                            s,
                            output[prev] as usize,
                            outer[i] as usize,
                            input[i] as usize,
                            (input[prev] as usize, 0, 0),
                            (output[i] as usize, 0, 0),
                        );
                    if c.is_zero() {
                        break;
                    }
                }
                if !c.is_zero() {
                    terms.push((output.iter().zip(input).map(|(&i, &j)| (i, j)).collect(), c));
                }
            }
        }
        MatrixUnitOp::from_terms(
            self.category.n,
            self.simples(),
            (0..len as u32).collect(),
            terms,
        )
    }

    /// B_p = Σ_s d_s B^s / Σ_s d_s d_s̄ for a face of length `len`, sector by sector, with
    /// exact checks of idempotency and of Hermiticity in the configuration metric.
    pub fn plaquette_blocks(&self, len: usize) -> Result<PlaquetteBlocks, String> {
        self.build_blocks(len, true)
    }

    pub(crate) fn build_blocks(
        &self,
        len: usize,
        check_square: bool,
    ) -> Result<PlaquetteBlocks, String> {
        if self.metric.base.order() != self.category.n || !self.metric.base.is_positive_real() {
            return Err(
                "vertex metric requires a positive real base in the coefficient field".into(),
            );
        }
        let exponent = |v| self.metric.exponents.get(&v).copied().unwrap_or(0);
        if self
            .vertices()
            .any(|v| exponent(v) != exponent(self.rotate(v)))
        {
            return Err("vertex metric depends on the face frame".into());
        }
        let n = self.category.n;
        let inverse = (0..self.category.simples())
            .fold(Cyclotomic::zero(n), |a, s| {
                &a + &(&self.dimensions[s] * &self.dimensions[self.category.dual(s)])
            })
            .inv()
            .ok_or("zero total quantum dimension")?;
        let sites: Vec<_> = (0..len as u32).collect();
        let mut sectors = BTreeMap::new();
        for legs in configurations(self.simples(), len) {
            let b =
                (0..self.category.simples()).fold(MatrixUnitOp::zero(n, self.simples()), |b, s| {
                    b.add(
                        &self
                            .loop_block(&legs, s)
                            .scale(&(&self.dimensions[s] * &inverse)),
                    )
                });
            if b.is_zero() {
                continue;
            }
            if check_square && b.mul(&b) != b {
                return Err(format!("idempotency fails in outer sector {legs:?}"));
            }
            // Identity slots are restored so that every key spells whole configurations.
            let entries = b.entries_on(&sites);
            let parities: BTreeSet<_> = entries
                .keys()
                .flat_map(|key| {
                    let (row, col) = split(key);
                    [row, col].map(|a| self.metric_exponent(&a, &legs) % 2)
                })
                .collect();
            if parities.len() > 1 {
                return Err(format!(
                    "vertex metric leaves the coefficient field in sector {legs:?}"
                ));
            }
            let weight = |a: &[u32]| self.metric.base.pow(self.metric_exponent(a, &legs) / 2);
            if let Some(key) = b.config_metric_defect(&sites, weight) {
                let (row, col) = split(&key);
                return Err(format!(
                    "metric Hermiticity fails in outer sector {legs:?} at {col:?} -> {row:?}"
                ));
            }
            sectors.insert(legs, b);
        }
        Ok(PlaquetteBlocks::from_sectors(sectors, len))
    }

    /// Face-frame labels of a lattice configuration: (inner, outer).
    pub(crate) fn read(&self, face: &Face, config: &[u32]) -> (Configuration, Configuration) {
        (
            face.boundary
                .iter()
                .map(|&(e, f)| self.oriented(config[e as usize], f))
                .collect(),
            face.outer
                .iter()
                .map(|&(e, out)| self.oriented(config[e as usize], !out))
                .collect(),
        )
    }

    /// The column of B_p at a lattice configuration, in canonical vertex frames.
    /// Outer legs are never boundary edges, so the loop leaves the sector unchanged.
    pub fn apply(&self, blocks: &PlaquetteBlocks, face: &Face, config: &[u32]) -> Column {
        let (inner, outer) = self.read(face, config);
        let Some(column) = blocks.columns.get(&outer).and_then(|b| b.get(&inner)) else {
            return vec![];
        };
        let from = self.frame(face, &inner, &outer);
        column
            .iter()
            .map(|(output, c)| {
                let mut next = config.to_vec();
                for (&(edge, f), &a) in face.boundary.iter().zip(output) {
                    next[edge as usize] = self.oriented(a, f);
                }
                let to = self
                    .frame(face, output, &outer)
                    .inv()
                    .expect("frame factors are units");
                (next, &(c * &from) * &to)
            })
            .collect()
    }

    /// B_p embedded into its physical edge support in canonical frames. Legs that
    /// coincide on a small torus are identified, and sectors that would give one edge
    /// two labels are dropped. Useful for comparing independently built local models.
    pub fn plaquette_operator(&self, blocks: &PlaquetteBlocks, face: &Face) -> MatrixUnitOp {
        let sites: Vec<_> = face.edges().collect::<BTreeSet<_>>().into_iter().collect();
        let local = face.relabel(|e| sites.binary_search(&e).expect("support edge") as u32);
        let mut terms = Vec::new();
        for (outer, columns) in &blocks.columns {
            for input in columns.keys() {
                let mut config = vec![0; sites.len()];
                for (&(e, f), &a) in local.boundary.iter().zip(input) {
                    config[e as usize] = self.oriented(a, f);
                }
                for (&(e, out), &a) in local.outer.iter().zip(outer) {
                    config[e as usize] = self.oriented(a, !out);
                }
                if self.read(&local, &config) != (input.clone(), outer.clone()) {
                    continue;
                }
                for (output, c) in self.apply(blocks, &local, &config) {
                    terms.push((output.into_iter().zip(config.iter().copied()).collect(), c));
                }
            }
        }
        MatrixUnitOp::from_terms(self.category.n, self.simples(), sites, terms)
    }

    /// Emit both orders of each column as sparse products. Standalone numerical
    /// callers without a certificate sink evaluate the same products locally.
    fn commutator_defect<'a>(
        &self,
        blocks: &PlaquetteBlocks,
        p: &Face,
        q: &Face,
        states: &'a [Configuration],
        emit: &mut Sink<'_>,
    ) -> Option<&'a Configuration> {
        for state in states {
            let mut difference = State::new();
            for (first, after, reverse) in [(p, q, false), (q, p, true)] {
                for (middle, a) in self.apply(blocks, first, state) {
                    for (end, b) in self.apply(blocks, after, &middle) {
                        if let Some(record) = emit {
                            record(if reverse {
                                ContractionStep::ReverseProduct(&end, &a, &b)
                            } else {
                                ContractionStep::Product(&end, &a, &b)
                            });
                        } else {
                            let term = &a * &b;
                            add(&mut difference, end, if reverse { -term } else { term });
                        }
                    }
                }
            }
            if let Some(record) = emit {
                record(ContractionStep::EndCommutator);
            } else if !difference.is_empty() {
                return Some(state);
            }
        }
        None
    }

    /// Enumerate the Q_v = 1 subspace, pruning a vertex as soon as its last edge is fixed.
    fn admissible(&self, edges: &[(u32, u32)], faces: &[Face]) -> Vec<Configuration> {
        let mut constraints = BTreeMap::new();
        for face in faces {
            let len = face.boundary.len();
            for i in 0..len {
                let (e, f) = face.boundary[i];
                let (u, v) = edges[e as usize];
                constraints.entry(if f { u } else { v }).or_insert((
                    face.boundary[(i + len - 1) % len],
                    face.outer[i],
                    (e, f),
                ));
            }
        }
        let mut states = vec![vec![]];
        for e in 0..edges.len() {
            let ready: Vec<_> = constraints
                .values()
                .filter(|&&(a, b, c)| a.0.max(b.0).max(c.0) as usize == e)
                .collect();
            states = states
                .into_iter()
                .flat_map(|state| {
                    (0..self.simples()).map(move |a| {
                        let mut next = state.clone();
                        next.push(a);
                        next
                    })
                })
                .filter(|state| {
                    ready.iter().all(|&&(a, b, c)| {
                        self.admits([
                            self.oriented(state[a.0 as usize], a.1),
                            self.oriented(state[b.0 as usize], !b.1),
                            self.oriented(state[c.0 as usize], c.1),
                        ])
                    })
                })
                .collect();
        }
        states
    }

    /// The actual 19-edge union of two neighboring hexagons, including every outer
    /// sector. Jointly inadmissible states are annihilated by both compositions:
    /// each loop preserves every vertex constraint, including its neighbor's.
    pub fn verify_adjacent(&self) -> Result<usize, String> {
        self.adjacent(&self.plaquette_blocks(6)?, &mut None)
    }

    fn adjacent(&self, blocks: &PlaquetteBlocks, emit: &mut Sink<'_>) -> Result<usize, String> {
        let lattice = GaugeLattice::honeycomb_torus(4, 4);
        let p = Face::of(&lattice, 0);
        let q = (1..lattice.plaquettes.len())
            .map(|q| Face::of(&lattice, q))
            .find(|q| {
                q.boundary
                    .iter()
                    .filter(|(e, _)| p.boundary.iter().any(|(f, _)| e == f))
                    .count()
                    == 1
            })
            .ok_or("no neighboring plaquette")?;
        let support: Vec<_> = p
            .edges()
            .chain(q.edges())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if support.len() != 19 {
            return Err("neighboring honeycomb patch must have 19 edges".into());
        }
        let local = |e: u32| support.binary_search(&e).expect("edge in support") as u32;
        let faces = [p.relabel(local), q.relabel(local)];
        let edges: Vec<_> = support.iter().map(|&e| lattice.edges[e as usize]).collect();
        let states = self.admissible(&edges, &faces);
        if let Some(state) = self.commutator_defect(blocks, &faces[0], &faces[1], &states, emit) {
            return Err(format!(
                "adjacent plaquette commutator is nonzero in configuration {state:?}"
            ));
        }
        Ok(states.len())
    }

    /// Exact finite torus calculation: projected local algebra, commutators of every
    /// pair whose loops touch, and the ordinary trace of the product of all commuting
    /// idempotents on Q_v = 1, which is the ground-space dimension in any order.
    pub fn verify_torus(&self, lx: u32, ly: u32) -> Result<StringNetReport, String> {
        self.torus(lx, ly, None, false).map(|(report, _)| report)
    }

    /// Emit sparse equations for a finite torus. The caller certifies them.
    pub fn torus_contractions(
        &self,
        lx: u32,
        ly: u32,
        mut emit: impl FnMut(ContractionStep<'_>),
    ) -> Result<StringNetReport, String> {
        self.torus(lx, ly, Some(&mut emit), false)
            .map(|(report, _)| report)
    }

    /// Generate a torus trace and the 19-edge patch from one set of blocks.
    /// The consumer must certify the projector and commutator equations.
    pub fn torus_and_patch_contractions(
        &self,
        lx: u32,
        ly: u32,
        mut emit: impl FnMut(ContractionStep<'_>),
    ) -> Result<(StringNetReport, usize), String> {
        self.torus(lx, ly, Some(&mut emit), true)
    }

    fn torus(
        &self,
        lx: u32,
        ly: u32,
        mut certificate: Sink<'_>,
        include_patch: bool,
    ) -> Result<(StringNetReport, usize), String> {
        if lx < 2 || ly < 2 {
            return Err("string-net torus periods must be at least two".into());
        }
        let edges = lx
            .checked_mul(ly)
            .and_then(|x| x.checked_mul(3))
            .ok_or("torus is too large")?;
        let pointed = (0..self.category.simples())
            .all(|a| self.category.product(a, self.category.dual(a)) == [0]);
        let trace_exponent = if pointed { 2 * (edges / 3) + 1 } else { edges };
        if edges > 24
            || u64::from(self.simples())
                .checked_pow(trace_exponent)
                .is_none_or(|n| n > 2_000_000)
        {
            return Err("finite torus exceeds the two-million-configuration budget".into());
        }
        let lattice = GaugeLattice::honeycomb_torus(lx, ly);
        let blocks = self.build_blocks(6, certificate.is_none())?;
        let faces: Vec<_> = (0..lattice.plaquettes.len())
            .map(|p| Face::of(&lattice, p))
            .collect();
        let states = self.admissible(&lattice.edges, &faces);
        let pairs: Vec<_> = (0..faces.len())
            .flat_map(|p| (p + 1..faces.len()).map(move |q| (p, q)))
            .filter(|&(p, q)| faces[p].touches(&faces[q]))
            .collect();
        for &(p, q) in &pairs {
            if let Some(state) =
                self.commutator_defect(&blocks, &faces[p], &faces[q], &states, &mut certificate)
            {
                return Err(format!(
                    "plaquettes {p} and {q} do not commute on {state:?}"
                ));
            }
        }
        let adjacent = if let Some(record) = &mut certificate {
            record(ContractionStep::Projectors(&blocks));
            if include_patch {
                self.adjacent(&blocks, &mut certificate)?
            } else {
                0
            }
        } else {
            0
        };
        let mut emit = |step: ContractionStep<'_>| {
            if let Some(record) = &mut certificate {
                record(step);
            }
        };
        let mut trace = Cyclotomic::zero(self.category.n);
        for state in &states {
            let mut column = BTreeMap::from([(state.clone(), self.one())]);
            for face in &faces {
                column = self.apply_column(&blocks, face, &column, &mut emit);
                emit(ContractionStep::Column(&column));
            }
            if let Some(c) = column.get(state) {
                emit(ContractionStep::Diagonal(c));
                trace = &trace + c;
            }
        }
        emit(ContractionStep::Trace(&trace));
        Ok((
            StringNetReport {
                vertices: lattice.n_vertices,
                edges: lattice.edges.len(),
                plaquettes: faces.len(),
                allowed_states: states.len(),
                adjacent_pairs: pairs.len(),
                ground_state_degeneracy: trace,
            },
            adjacent,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Vec_{ℤ_N}^ω for the generator ω(a, b, c) = ζ_N^{a (b + c − [b + c]) / N}.
    fn twisted_cyclic(order: usize) -> StringNet {
        let mut f = BTreeMap::new();
        for a in 0..order {
            for b in 0..order {
                for c in 0..order {
                    let k = a * (b + c - (b + c) % order) / order;
                    if !k.is_multiple_of(order) {
                        f.insert(
                            [
                                a,
                                b,
                                c,
                                (a + b + c) % order,
                                (a + b) % order,
                                (b + c) % order,
                            ],
                            Cyclotomic::root(order as u32, k as i64),
                        );
                    }
                }
            }
        }
        let names: Vec<_> = (0..order).map(|g| g.to_string()).collect();
        let refs: Vec<_> = names.iter().map(String::as_str).collect();
        let category = FusionData::new(order as u32, &refs, |a, b| vec![(a + b) % order], f, None)
            .expect("ω is a 3-cocycle");
        StringNet::new(category).unwrap()
    }

    #[test]
    fn fibonacci_loop_projectors_and_torus() {
        let net = StringNet::fibonacci();
        let report = net.verify_torus(2, 2).unwrap();
        assert_eq!(report.ground_state_degeneracy, Cyclotomic::from_i64(10, 4));
        assert_eq!(
            (report.vertices, report.edges, report.plaquettes),
            (8, 12, 4)
        );
    }

    #[test]
    fn fibonacci_adjacent_hexagons() {
        assert!(StringNet::fibonacci().verify_adjacent().unwrap() > 0);
    }

    #[test]
    fn twisted_pointed_string_nets_are_twisted_quantum_doubles() {
        for order in [2, 3] {
            let net = twisted_cyclic(order);
            assert!(net.verify_adjacent().unwrap() > 0);
            let gsd = net.verify_torus(2, 2).unwrap().ground_state_degeneracy;
            assert_eq!(
                gsd,
                Cyclotomic::from_i64(order as u32, (order * order) as i64)
            );
        }
    }

    #[test]
    fn mixed_twist_on_klein_four_matches_the_double() {
        let z2 = FinGroup::cyclic(2);
        let group = FinGroup::direct_product(&z2, &z2);
        let omega = crate::GroupCohomology::compute(&group, 3)
            .unwrap()
            .generator(1)
            .unwrap();
        let net = StringNet::new(FusionData::vec_group_twisted(&group, &omega).unwrap()).unwrap();
        let double = crate::TwistedQuantumDouble::new(group, omega).unwrap();
        assert_eq!(double.n_anyons(), 16);
        assert_eq!(
            net.verify_torus(2, 2).unwrap().ground_state_degeneracy,
            Cyclotomic::from_i64(net.category.n, double.n_anyons() as i64)
        );
    }

    #[test]
    fn spherical_dimensions_and_vertex_norms() {
        let phi = &Cyclotomic::root(10, 1) + &Cyclotomic::root(10, -1);
        assert_eq!(
            StringNet::fibonacci().dimensions,
            [Cyclotomic::one(10), phi]
        );
        let semion = StringNet::new(FusionData::semion()).unwrap();
        assert_eq!(
            semion.dimensions,
            vec![Cyclotomic::one(semion.category.n); 2]
        );
        assert_eq!(twisted_cyclic(3).dimensions, vec![Cyclotomic::one(3); 3]);
        let unmetrized = StringNet::new(FusionData::fibonacci()).unwrap();
        assert!(
            unmetrized
                .plaquette_blocks(6)
                .unwrap_err()
                .contains("Hermiticity")
        );
    }

    fn dual(lattice: &GaugeLattice) -> GaugeLattice {
        let mut edges = vec![(u32::MAX, u32::MAX); lattice.edges.len()];
        for (p, path) in lattice.plaquettes.iter().enumerate() {
            for &(e, f) in path {
                if f {
                    edges[e as usize].0 = p as u32;
                } else {
                    edges[e as usize].1 = p as u32;
                }
            }
        }
        let mut plaquettes = vec![vec![]; lattice.n_vertices];
        for (p, path) in lattice.plaquettes.iter().enumerate() {
            let legs = lattice.plaquette_outer_legs(p);
            for (i, &(e, f)) in path.iter().enumerate() {
                let (u, v) = lattice.edges[e as usize];
                let vertex = if f { u } else { v };
                if plaquettes[vertex as usize].is_empty() {
                    let prev = path[(i + path.len() - 1) % path.len()];
                    plaquettes[vertex as usize] = vec![prev, (legs[i].0, !legs[i].1), (e, !f)];
                }
            }
        }
        GaugeLattice {
            n_vertices: lattice.plaquettes.len(),
            edges,
            plaquettes,
            vertex_boundary: vec![None; lattice.plaquettes.len()],
            edge_boundary: vec![None; lattice.edges.len()],
        }
    }

    fn group_operator(op: &MatrixUnitOp, g: &FinGroup) -> weyl_group::QuditOp {
        op.terms()
            .iter()
            .fold(weyl_group::QuditOp::zero(op.order()), |sum, (key, c)| {
                let word = op.sites().iter().zip(key).fold(
                    weyl_group::QuditOp::identity(op.order()),
                    |a, (&site, &(i, j))| {
                        a.mul(
                            g,
                            &weyl_group::QuditOp::left(
                                g,
                                op.order(),
                                site,
                                g.multiply(i, g.inverse(j)),
                            )
                            .mul(g, &weyl_group::QuditOp::delta(op.order(), site, j)),
                        )
                    },
                );
                sum.add(g, &word.scale(c))
            })
    }

    #[test]
    fn pointed_string_net_matches_dual_gauge_terms() {
        let lattice = GaugeLattice::honeycomb_torus(2, 2);
        let dual = dual(&lattice);
        for size in [2, 3] {
            let group = FinGroup::cyclic(size);
            let net = StringNet::pointed(&group);
            for v in 0..lattice.n_vertices as u32 {
                assert_eq!(
                    group_operator(&net.vertex_projector(&lattice, v).unwrap(), &group),
                    dual.plaquette_term(&group, 1, v as usize)
                );
            }
            if size == 2 {
                let blocks = net.plaquette_blocks(6).unwrap();
                for p in 0..lattice.plaquettes.len() {
                    let b = net.plaquette_operator(&blocks, &Face::of(&lattice, p));
                    let projected = lattice.plaquettes[p].iter().fold(
                        dual.vertex_term(&group, 1, p as u32, &[]),
                        |a, &(e, f)| {
                            let (u, v) = lattice.edges[e as usize];
                            a.mul(
                                &group,
                                &dual.plaquette_term(&group, 1, if f { u } else { v } as usize),
                            )
                        },
                    );
                    assert_eq!(group_operator(&b, &group), projected);
                }
                assert_eq!(
                    net.verify_torus(2, 2).unwrap().ground_state_degeneracy,
                    Cyclotomic::from_i64(1, dual.ground_state_degeneracy(&group, &[]) as i64)
                );
            } else {
                // Non-self-dual labels: every loop in the vacuum outer sector acts
                // by inverse left multiplication on all six oriented inner edges.
                let loop_one = net.loop_block(&[0; 6], 1);
                for (key, c) in loop_one.terms() {
                    assert_eq!(*c, Cyclotomic::one(1));
                    for &(output, input) in key {
                        assert_eq!(output, group.multiply(group.inverse(1), input));
                    }
                }
            }
        }
    }
}
