//! Exact evaluation of string diagrams in a fusion category given by its fusion
//! multiplicities `N` and its `F` and `R` symbols over `Q(ζ_n)` (instance mode).
//!
//! Conventions, all fixed here and checked by [`FusionData::with_multiplicities`]:
//!
//! * Simple objects are numbered from zero; object `0` is the unit. `Hom(c, a ⊗ b)` has
//!   dimension `N_ab^c` and a fixed basis of *vertices* `0, …, N_ab^c − 1`.
//! * `Hom(c, x₁ ⊗ … ⊗ x_k)` has the *comb basis*: the edges `(e₁, v₁), …, (e_k, v_k)`
//!   with `e₁ = x₁`, `e_k = c` and `v_j` a vertex of `Hom(e_j, e_{j−1} ⊗ x_j)` (`e₀` is
//!   the unit, so `v₁ = 0`), standing for the splitting tree `((x₁ x₂)_{e₂} x₃)_{e₃} …`.
//! * `F`: `((a b)_{e,α} c)_{d,β} = Σ_{f,μ,ν} F^{abc}_d[(e,α,β), (f,μ,ν)] · (a (b c)_{f,μ})_{d,ν}`
//!   with the vertices `α ∈ Hom(e, a ⊗ b)`, `β ∈ Hom(d, e ⊗ c)`, `μ ∈ Hom(f, b ⊗ c)` and
//!   `ν ∈ Hom(d, a ⊗ f)`. A triple `(e, α, β)` or `(f, μ, ν)` is a [`Channel`].
//! * `R`: the braiding `a ⊗ b → b ⊗ a` sends the tree `(a b)_{c,α}` to
//!   `Σ_{α'} R^{ab}_c[α, α'] · (b a)_{c,α'}`.
//!
//! A morphism `X → Y` between tensor products of simple objects is stored by its action
//! `Hom(c, X) → Hom(c, Y)` for every simple `c`, as a matrix in the comb bases; by
//! semisimplicity that determines it. Composition is the matrix product, and a box is
//! placed between wires ([`FusionData::whisker`]) by regrouping with `F`.
//!
//! Duals, rigidity, the pentagon and both hexagons are verified exactly before the data is used, so a
//! value computed here is a statement about an actual braided fusion category.

pub mod coordinates;
use coordinates::Coordinates;
use std::collections::BTreeMap;
use std::sync::Arc;

use rustc_hash::FxHashMap;
use weyl_num::Cyclotomic;

use crate::linalg::{Matrix, identity as unit_matrix, invert, multiply};

/// A simple object.
pub type Simple = usize;
/// One step of a comb state: the label reached and the vertex by which it is reached.
pub type Edge = (Simple, usize);
/// A comb state.
pub type State = Vec<Edge>;
/// An internal label of an `F`-move with its two vertices: `(e, α, β)` on the left,
/// `(f, μ, ν)` on the right.
pub type Channel = (Simple, usize, usize);
/// `F^{abc}_d[left, right]` is keyed `([a, b, c, d], left, right)`.
pub type FKey = ([Simple; 4], Channel, Channel);
/// `R^{ab}_c[α, α']` is keyed `([a, b, c], α, α')`.
pub type RKey = ([Simple; 3], usize, usize);

/// The nonzero entries of every row of the `F`-matrices.
type Rows = FxHashMap<([Simple; 4], Channel), Vec<(Channel, Cyclotomic)>>;
/// Grouped states `(g, comb state, vertex)`, comb states, and the matrix between them.
type Grouping = (Vec<(Simple, State, usize)>, Vec<State>, Matrix);
/// The edges before a box and from its end on.
type Context = (State, State);

/// Why a set of symbols is not a braided fusion category.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FusionError {
    #[error("object 0 is not a unit for the fusion rules at {0}")]
    Unit(String),
    #[error("the fusion rules are not associative at ({0} ⊗ {1}) ⊗ {2} → {3}")]
    Associativity(String, String, String, String),
    #[error("the F-matrix with a unit leg is not the identity: F^{{{0} {1} {2}}}_{{{3}}}")]
    UnitF(String, String, String, String),
    #[error("the F-matrix F^{{{0} {1} {2}}}_{{{3}}} is not invertible")]
    Singular(String, String, String, String),
    #[error("the pentagon fails at a = {0}, b = {1}, c = {2}, d = {3}, total {4}")]
    Pentagon(String, String, String, String, String),
    #[error("R^{{{0} {1}}}_{{{2}}} is missing or not invertible")]
    MissingR(String, String, String),
    #[error("{2} occurs a different number of times in {0} ⊗ {1} and in {1} ⊗ {0}")]
    Commutativity(String, String, String),
    #[error("a hexagon fails at a = {0}, b = {1}, c = {2}, total {3}")]
    Hexagon(String, String, String, String),
    #[error("the category has no braiding")]
    NotBraided,
    #[error(
        "{0} has no dual: there must be a unique simple b with N_{{{0} b}}^1 = N_{{b {0}}}^1 = 1"
    )]
    NoDual(String),
    #[error(
        "{0} is not rigid: the zig-zag through its dual vanishes, since F^{{{0} {1} {0}}}_{{{0}}}[1, 1] = 0"
    )]
    NotRigid(String, String),
    #[error("{0}")]
    Shape(String),
}

/// A morphism between tensor products of simple objects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Morphism {
    pub dom: Vec<Simple>,
    pub cod: Vec<Simple>,
    /// Field order `n` of the parent category's coefficient field `Q(ζ_n)`.
    pub field_order: u32,
    /// For every total charge with a nonzero block: rows are the comb states of `cod`,
    /// columns those of `dom`.
    pub blocks: BTreeMap<Simple, Matrix>,
}

impl Morphism {
    /// The scalar of an endomorphism of the unit.
    pub fn scalar(&self) -> Option<Cyclotomic> {
        (self.dom.is_empty() && self.cod.is_empty()).then(|| {
            self.blocks
                .get(&0)
                .map(|m| m[0][0].clone())
                .unwrap_or_else(|| Cyclotomic::zero(self.field_order))
        })
    }
}

/// The symbols of a fusion category, braided if `R` is given.
#[derive(Debug, Clone)]
pub struct FusionData {
    /// Coefficients live in `Q(ζ_n)`.
    pub n: u32,
    pub names: Vec<String>,
    /// `fusion[a][b]`: the simple objects in `a ⊗ b`, increasing.
    fusion: Vec<Vec<Vec<Simple>>>,
    /// `mult[a][b][c] = N_ab^c`.
    mult: Vec<Vec<Vec<usize>>>,
    /// `dual[a] = ā`, the unique simple with `N_{a ā}^1 = N_{ā a}^1 = 1`.
    dual: Vec<Simple>,
    coherence: Arc<Coordinates>,
    f: Rows,
    /// The inverse matrices: rows are right channels.
    g: Rows,
    /// For every allowed `[a, b, c]`: the matrix `R^{ab}_c[α][α']` and its inverse.
    r: Option<FxHashMap<[Simple; 3], (Matrix, Matrix)>>,
}

#[derive(Default)]
pub(crate) struct CoherenceEquation<'a> {
    pub pairs: Vec<[&'a Cyclotomic; 2]>,
    pub left: Vec<[&'a Cyclotomic; 3]>,
    pub right: Vec<[&'a Cyclotomic; 3]>,
}

impl CoherenceEquation<'_> {
    fn holds(&self, n: u32) -> bool {
        let (lhs, rhs) = self.values(n);
        lhs == rhs
    }

    pub(crate) fn values(&self, n: u32) -> (Cyclotomic, Cyclotomic) {
        let add_triples = |sum: Cyclotomic, [a, b, c]: &[&Cyclotomic; 3]| &sum + &(&(*a * *b) * *c);
        let pairs = self
            .pairs
            .iter()
            .fold(Cyclotomic::zero(n), |sum, [a, b]| &sum + &(*a * *b));
        (
            self.left.iter().fold(pairs, add_triples),
            self.right.iter().fold(Cyclotomic::zero(n), add_triples),
        )
    }
}

/// The ASCII spelling of a simple object's label.
pub fn ascii_label(label: &str) -> &str {
    match label {
        "τ" => "tau",
        "σ" => "sigma",
        "ψ" => "psi",
        "ε" => "eps",
        other => other,
    }
}

impl FusionData {
    /// The pointed category Vec_G^ω, checked with the full pentagon equations.
    pub fn vec_group_twisted(
        group: &weyl_group::FinGroup,
        omega: &crate::cohomology::NCocycle,
    ) -> Result<Self, FusionError> {
        if omega.degree != 3 || !omega.is_cocycle(group) {
            return Err(FusionError::Shape(
                "expected a normalized group 3-cocycle".into(),
            ));
        }
        let names: Vec<_> = (0..group.order).map(|a| a.to_string()).collect();
        let refs: Vec<_> = names.iter().map(String::as_str).collect();
        let mut f = BTreeMap::new();
        for a in 0..group.order {
            for b in 0..group.order {
                for c in 0..group.order {
                    let ab = group.multiply(a, b);
                    let bc = group.multiply(b, c);
                    f.insert(
                        [
                            a as usize,
                            b as usize,
                            c as usize,
                            group.multiply(ab, c) as usize,
                            ab as usize,
                            bc as usize,
                        ],
                        Cyclotomic::root(omega.den, i64::from(omega.value(&[a, b, c]))),
                    );
                }
            }
        }
        Self::new(
            omega.den,
            &refs,
            |a, b| vec![group.multiply(a as u32, b as u32) as usize],
            f,
            None,
        )
    }

    /// Build and verify a multiplicity-free category. `fusion(a, b)` lists `a ⊗ b`; `f`
    /// holds the F-symbols that are not `1`, keyed `[a, b, c, d, e, f]`; `r` the
    /// R-symbols keyed `[a, b, c]`.
    pub fn new(
        n: u32,
        names: &[&str],
        fusion: impl Fn(Simple, Simple) -> Vec<Simple>,
        f: BTreeMap<[Simple; 6], Cyclotomic>,
        r: Option<BTreeMap<[Simple; 3], Cyclotomic>>,
    ) -> Result<Self, FusionError> {
        let size = names.len();
        let table: Vec<Vec<Vec<Simple>>> = (0..size)
            .map(|a| (0..size).map(|b| fusion(a, b)).collect())
            .collect();
        let f = f
            .into_iter()
            .map(|([a, b, c, d, e, x], value)| (([a, b, c, d], (e, 0, 0), (x, 0, 0)), value))
            .collect();
        let r = r.map(|r| {
            r.into_iter()
                .map(|(key, value)| ((key, 0, 0), value))
                .collect()
        });
        Self::with_multiplicities(
            n,
            names,
            |a, b, c| usize::from(table[a][b].contains(&c)),
            f,
            r,
        )
    }

    /// Build and verify. `multiplicity(a, b, c)` is `N_ab^c`. An `F`-matrix with a single
    /// channel on each side may be left out and is then `1`; every other entry that is
    /// left out is `0`, and so is an entry of `R`, except that braiding with the unit is
    /// trivial unless given.
    pub fn with_multiplicities(
        n: u32,
        names: &[&str],
        multiplicity: impl Fn(Simple, Simple, Simple) -> usize,
        f: BTreeMap<FKey, Cyclotomic>,
        r: Option<BTreeMap<RKey, Cyclotomic>>,
    ) -> Result<Self, FusionError> {
        let size = names.len();
        let mult: Vec<Vec<Vec<usize>>> = (0..size)
            .map(|a| {
                (0..size)
                    .map(|b| (0..size).map(|c| multiplicity(a, b, c)).collect())
                    .collect()
            })
            .collect();
        let fusion = mult
            .iter()
            .map(|row| {
                row.iter()
                    .map(|ns| (0..size).filter(|c| ns[*c] > 0).collect())
                    .collect()
            })
            .collect();
        let mut data = Self {
            n,
            names: names.iter().map(|s| (*s).to_string()).collect(),
            fusion,
            mult,
            dual: Vec::new(),
            f: Rows::default(),
            g: Rows::default(),
            r: None,
            coherence: Arc::default(),
        };
        data.coherence = Arc::new(data.validate(&f, r.as_ref())?);
        Ok(data)
    }

    pub fn simples(&self) -> usize {
        self.names.len()
    }

    /// Resolve a simple object label (exact or ASCII spelling such as `tau`/`sigma`/`psi`/`eps`).
    pub fn resolve_simple(&self, label: &str) -> Option<Simple> {
        self.names.iter().position(|n| n == label).or_else(|| {
            let normalized = match label {
                "epsilon" => "eps",
                "I" => "1",
                other => other,
            };
            self.names.iter().position(|n| ascii_label(n) == normalized)
        })
    }

    /// Replace one associator entry and reconstruct through the same exact coherence
    /// checks as user-supplied fusion data. Invalid data never produce a category.
    pub fn with_f_symbol(&self, key: FKey, value: Cyclotomic) -> Result<Self, FusionError> {
        if value.order() != self.n || key.0.iter().any(|&a| a >= self.simples()) {
            return Err(FusionError::Shape(
                "invalid F-symbol field or object label".into(),
            ));
        }
        let [a, b, c, d] = key.0;
        let (left, right) = self.channels(a, b, c, d);
        if !left.contains(&key.1) || !right.contains(&key.2) {
            return Err(FusionError::Shape(
                "F-symbol refers to a forbidden fusion channel".into(),
            ));
        }
        let mut f: BTreeMap<_, _> = self
            .f
            .iter()
            .flat_map(|(&(abcd, left), row)| {
                row.iter()
                    .map(move |(right, c)| ((abcd, left, *right), c.clone()))
            })
            .collect();
        f.insert(key, value);
        let r = self.r.as_ref().map(|matrices| {
            matrices
                .iter()
                .flat_map(|(&abc, (m, _))| {
                    m.iter().enumerate().flat_map(move |(i, row)| {
                        row.iter()
                            .enumerate()
                            .map(move |(j, c)| ((abc, i, j), c.clone()))
                    })
                })
                .collect()
        });
        let names: Vec<_> = self.names.iter().map(String::as_str).collect();
        Self::with_multiplicities(self.n, &names, |a, b, c| self.mult[a][b][c], f, r)
    }

    /// The simple objects in `a ⊗ b`.
    pub fn product(&self, a: Simple, b: Simple) -> &[Simple] {
        &self.fusion[a][b]
    }

    /// `N_ab^c`: the number of vertices `c → a ⊗ b`.
    pub fn multiplicity(&self, a: Simple, b: Simple, c: Simple) -> usize {
        self.mult[a][b][c]
    }

    /// Whether some `N_ab^c` exceeds one.
    pub fn has_multiplicities(&self) -> bool {
        self.mult.iter().flatten().flatten().any(|n| *n > 1)
    }

    /// The dual `ā` of a simple object: the unique simple with `N_{a ā}^1 = N_{ā a}^1 = 1`.
    pub fn dual(&self, a: Simple) -> Simple {
        self.dual[a]
    }

    pub fn is_braided(&self) -> bool {
        self.r.is_some()
    }

    fn name(&self, a: Simple) -> String {
        self.names[a].clone()
    }

    /// The channels `(e, α, β)` of `((a b)_e c)_d` and `(f, μ, ν)` of `(a (b c)_f)_d`.
    pub fn channels(
        &self,
        a: Simple,
        b: Simple,
        c: Simple,
        d: Simple,
    ) -> (Vec<Channel>, Vec<Channel>) {
        let mut left = Vec::new();
        for &e in &self.fusion[a][b] {
            for alpha in 0..self.mult[a][b][e] {
                left.extend((0..self.mult[e][c][d]).map(|beta| (e, alpha, beta)));
            }
        }
        let mut right = Vec::new();
        for &f in &self.fusion[b][c] {
            for mu in 0..self.mult[b][c][f] {
                right.extend((0..self.mult[a][f][d]).map(|nu| (f, mu, nu)));
            }
        }
        (left, right)
    }

    fn row(rows: &Rows, key: [Simple; 4], channel: Channel) -> &[(Channel, Cyclotomic)] {
        rows.get(&(key, channel)).map_or(&[][..], Vec::as_slice)
    }

    fn entry(&self, rows: &Rows, key: [Simple; 4], from: Channel, to: Channel) -> Cyclotomic {
        Self::row(rows, key, from)
            .iter()
            .find(|(channel, _)| *channel == to)
            .map_or_else(|| Cyclotomic::zero(self.n), |(_, value)| value.clone())
    }

    /// `F^{abc}_d[left, right]`.
    pub fn f(
        &self,
        a: Simple,
        b: Simple,
        c: Simple,
        d: Simple,
        left: Channel,
        right: Channel,
    ) -> Cyclotomic {
        self.entry(&self.f, [a, b, c, d], left, right)
    }

    /// Inverse change of basis. The input is a right channel and the output
    /// a left channel, the opposite order from [`Self::f`].
    pub fn f_inverse(
        &self,
        a: Simple,
        b: Simple,
        c: Simple,
        d: Simple,
        right: Channel,
        left: Channel,
    ) -> Cyclotomic {
        self.entry(&self.g, [a, b, c, d], right, left)
    }

    /// `R^{ab}_c[α, α']`.
    pub fn r(
        &self,
        a: Simple,
        b: Simple,
        c: Simple,
        alpha: usize,
        alpha_prime: usize,
    ) -> Result<Cyclotomic, FusionError> {
        let table = self.r.as_ref().ok_or(FusionError::NotBraided)?;
        Ok(table
            .get(&[a, b, c])
            .and_then(|(matrix, _)| matrix.get(alpha)?.get(alpha_prime).cloned())
            .unwrap_or_else(|| Cyclotomic::zero(self.n)))
    }

    /// The matrix `[α][α']` by which the braiding (or, with `inverse`, the inverse of the
    /// braiding `b ⊗ a → a ⊗ b`) maps the vertices of `Hom(c, a ⊗ b)` to those of
    /// `Hom(c, b ⊗ a)`.
    fn braiding(
        &self,
        a: Simple,
        b: Simple,
        c: Simple,
        inverse: bool,
    ) -> Result<&Matrix, FusionError> {
        let table = self.r.as_ref().ok_or(FusionError::NotBraided)?;
        let found = if inverse {
            table.get(&[b, a, c]).map(|(_, back)| back)
        } else {
            table.get(&[a, b, c]).map(|(matrix, _)| matrix)
        };
        found.ok_or_else(|| FusionError::MissingR(self.name(a), self.name(b), self.name(c)))
    }

    fn validate(
        &mut self,
        f: &BTreeMap<FKey, Cyclotomic>,
        r: Option<&BTreeMap<RKey, Cyclotomic>>,
    ) -> Result<Coordinates, FusionError> {
        let size = self.simples();
        let all = || 0..size;
        // Check supplied entries before projecting onto the admissible matrices: every
        // entry must name existing objects in the declared field, and a nonzero entry
        // must sit on vertices that exist. An explicit zero on an absent channel is the
        // same as leaving it out.
        let supplied = |value: &Cyclotomic, objects: &[Simple], kind: &str| {
            if value.order() != self.n || objects.iter().any(|&o| o >= size) {
                return Err(FusionError::Shape(format!(
                    "invalid {kind}-symbol field or object label"
                )));
            }
            Ok(!value.is_zero())
        };
        let channel = |kind: &str, (u, v, w, vertex): (Simple, Simple, Simple, usize)| {
            if vertex < self.mult[u][v][w] {
                Ok(())
            } else {
                Err(FusionError::Shape(format!(
                    "nonzero {kind}-symbol on forbidden channel {u} ⊗ {v} → {w}, vertex {vertex}"
                )))
            }
        };
        for (([a, b, c, d], (e, alpha, beta), (x, mu, nu)), value) in f {
            if supplied(value, &[*a, *b, *c, *d, *e, *x], "F")? {
                for vertex in [
                    (*a, *b, *e, *alpha),
                    (*e, *c, *d, *beta),
                    (*b, *c, *x, *mu),
                    (*a, *x, *d, *nu),
                ] {
                    channel("F", vertex)?;
                }
            }
        }
        for (([a, b, c], alpha, beta), value) in r.into_iter().flatten() {
            if supplied(value, &[*a, *b, *c], "R")? {
                channel("R", (*a, *b, *c, *alpha))?;
                channel("R", (*b, *a, *c, *beta))?;
            }
        }
        for a in all() {
            for c in all() {
                if self.mult[0][a][c] != usize::from(a == c)
                    || self.mult[a][0][c] != usize::from(a == c)
                {
                    return Err(FusionError::Unit(self.name(a)));
                }
            }
        }
        // Duals on the level of fusion rules. In a rigid semisimple category the
        // adjunctions Hom(1, a ⊗ b) ≅ Hom(a*, b) and Hom(b ⊗ a, 1) ≅ Hom(b, a*) give
        // N_ab^1 = N_ba^1 = δ_{b, a*} (EGNO §4.8), so a* must be the only simple b with
        // N_ab^1 ≠ 0, the only one with N_ba^1 ≠ 0, and both multiplicities are 1. Then
        // ā̄ = a, and the unit axiom above already makes the unit self-dual.
        let mut dual = Vec::with_capacity(size);
        for a in all() {
            let right: Vec<Simple> = all().filter(|b| self.mult[a][*b][0] > 0).collect();
            let left: Vec<Simple> = all().filter(|b| self.mult[*b][a][0] > 0).collect();
            match (&right[..], &left[..]) {
                ([b], [b2]) if b == b2 && self.mult[a][*b][0] == 1 && self.mult[*b][a][0] == 1 => {
                    dual.push(*b)
                }
                _ => return Err(FusionError::NoDual(self.name(a))),
            }
        }
        self.dual = dual;
        let (mut rows, mut inverse_rows) = (Rows::default(), Rows::default());
        for a in all() {
            for b in all() {
                for c in all() {
                    for d in all() {
                        let key = [a, b, c, d];
                        let names = || (self.name(a), self.name(b), self.name(c), self.name(d));
                        let (left, right) = self.channels(a, b, c, d);
                        if left.len() != right.len() {
                            let (a, b, c, d) = names();
                            return Err(FusionError::Associativity(a, b, c, d));
                        }
                        if left.is_empty() {
                            continue;
                        }
                        // Unlisted symbols: the identity when there is one channel on each side.
                        let missing = if left.len() == 1 {
                            Cyclotomic::one(self.n)
                        } else {
                            Cyclotomic::zero(self.n)
                        };
                        let matrix: Matrix = left
                            .iter()
                            .map(|l| {
                                right
                                    .iter()
                                    .map(|r| {
                                        f.get(&(key, *l, *r))
                                            .cloned()
                                            .unwrap_or_else(|| missing.clone())
                                    })
                                    .collect()
                            })
                            .collect();
                        if (a == 0 || b == 0 || c == 0) && matrix != unit_matrix(self.n, left.len())
                        {
                            let (a, b, c, d) = names();
                            return Err(FusionError::UnitF(a, b, c, d));
                        }
                        let Some(inverse) = invert(self.n, &matrix) else {
                            let (a, b, c, d) = names();
                            return Err(FusionError::Singular(a, b, c, d));
                        };
                        for (i, l) in left.iter().enumerate() {
                            let entries: Vec<(Channel, Cyclotomic)> = right
                                .iter()
                                .zip(&matrix[i])
                                .filter(|(_, x)| !x.is_zero())
                                .map(|(r, x)| (*r, x.clone()))
                                .collect();
                            rows.insert((key, *l), entries);
                        }
                        for (i, r) in right.iter().enumerate() {
                            let entries: Vec<(Channel, Cyclotomic)> = left
                                .iter()
                                .zip(&inverse[i])
                                .filter(|(_, x)| !x.is_zero())
                                .map(|(l, x)| (*l, x.clone()))
                                .collect();
                            inverse_rows.insert((key, *r), entries);
                        }
                    }
                }
            }
        }
        self.f = rows;
        self.g = inverse_rows;
        let mut coherence = Coordinates::default();
        self.pentagon(|e| coherence.check(self.n, e))?;
        self.rigidity()?;
        let Some(r) = r else { return Ok(coherence) };
        let mut table = FxHashMap::default();
        for a in all() {
            for b in all() {
                for &c in &self.fusion[a][b] {
                    let count = self.mult[a][b][c];
                    if self.mult[b][a][c] != count {
                        return Err(FusionError::Commutativity(
                            self.name(a),
                            self.name(b),
                            self.name(c),
                        ));
                    }
                    let matrix: Matrix = (0..count)
                        .map(|x| {
                            (0..count)
                                .map(|y| match r.get(&([a, b, c], x, y)) {
                                    Some(value) => value.clone(),
                                    // Braiding with the unit is trivial.
                                    None if (a == 0 || b == 0) && x == y => Cyclotomic::one(self.n),
                                    None => Cyclotomic::zero(self.n),
                                })
                                .collect()
                        })
                        .collect();
                    let inverse = invert(self.n, &matrix).ok_or_else(|| {
                        FusionError::MissingR(self.name(a), self.name(b), self.name(c))
                    })?;
                    table.insert([a, b, c], (matrix, inverse));
                }
            }
        }
        self.r = Some(table);
        self.hexagons(|e| coherence.check(self.n, e))?;
        Ok(coherence)
    }

    pub fn coherence(&self) -> &Coordinates {
        &self.coherence
    }

    /// The pentagon, for every tree `(((a b)_{p,α} c)_{q,β} d)_{u,γ}`: moving to
    /// `(a (b (c d)_{s,σ})_{t,τ})_{u,υ}` through `(p (c d)_s)` and `F^{pcd}_u F^{abs}_u`
    /// agrees with moving through `(a (b c)_x)` and `F^{abc}_q F^{axd}_u F^{bcd}_t`.
    fn pentagon(
        &self,
        mut check: impl FnMut(&CoherenceEquation<'_>) -> bool,
    ) -> Result<(), FusionError> {
        let size = self.simples();
        let all = || 0..size;
        for a in all() {
            for b in all() {
                for &p in &self.fusion[a][b] {
                    for c in all() {
                        for &q in &self.fusion[p][c] {
                            for d in all() {
                                for &u in &self.fusion[q][d] {
                                    for alpha in 0..self.mult[a][b][p] {
                                        for beta in 0..self.mult[p][c][q] {
                                            for gamma in 0..self.mult[q][d][u] {
                                                // Keyed [s, σ, t, τ, υ]: one path minus the other.
                                                let mut equations: BTreeMap<
                                                    [usize; 5],
                                                    CoherenceEquation<'_>,
                                                > = BTreeMap::new();
                                                for ((s, sigma, delta), x1) in Self::row(
                                                    &self.f,
                                                    [p, c, d, u],
                                                    (q, beta, gamma),
                                                ) {
                                                    for ((t, tau, upsilon), x2) in Self::row(
                                                        &self.f,
                                                        [a, b, *s, u],
                                                        (p, alpha, *delta),
                                                    ) {
                                                        equations
                                                            .entry([*s, *sigma, *t, *tau, *upsilon])
                                                            .or_default()
                                                            .pairs
                                                            .push([x1, x2]);
                                                    }
                                                }
                                                for ((x, epsilon, zeta), y1) in Self::row(
                                                    &self.f,
                                                    [a, b, c, q],
                                                    (p, alpha, beta),
                                                ) {
                                                    for ((t, eta, upsilon), y2) in Self::row(
                                                        &self.f,
                                                        [a, *x, d, u],
                                                        (q, *zeta, gamma),
                                                    ) {
                                                        for ((s, sigma, tau), y3) in Self::row(
                                                            &self.f,
                                                            [b, c, d, *t],
                                                            (*x, *epsilon, *eta),
                                                        ) {
                                                            equations
                                                                .entry([
                                                                    *s, *sigma, *t, *tau, *upsilon,
                                                                ])
                                                                .or_default()
                                                                .right
                                                                .push([y1, y2, y3]);
                                                        }
                                                    }
                                                }
                                                if equations.values().any(|eq| !check(eq)) {
                                                    return Err(FusionError::Pentagon(
                                                        self.name(a),
                                                        self.name(b),
                                                        self.name(c),
                                                        self.name(d),
                                                        self.name(u),
                                                    ));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Rigidity, given the duals of the fusion rules. Take the unique (up to scale)
    /// `coev: 1 → a ⊗ ā` and `ev: ā ⊗ a → 1`. The zig-zag
    /// `a → (a ā)_1 a → a (ā a)_1 → a` is an endomorphism of the simple `a`, hence a
    /// scalar `λ`; in the comb bases `coev ⊗ 1` is the left channel `(0, 0, 0)` of
    /// `F^{a ā a}_a` (through the unit, object `0`), and `1 ⊗ ev` is a nonzero multiple
    /// of the projection onto the right channel `(0, 0, 0)`, so `λ` is a nonzero multiple
    /// of `F^{a ā a}_a[(0,0,0), (0,0,0)]` (the `[1, 1]` entry in the usual notation). The other zig-zag `ā → ā a ā → ā` is a scalar `μ`,
    /// and evaluating `(ev ⊗ ev) ∘ (1_ā ⊗ coev ⊗ 1_a)` in the two possible orders gives
    /// `λ · ev = μ · ev`, so `λ = μ`. Hence `a` has a left dual `ā` (after rescaling `ev`
    /// by `1/λ`) exactly when this entry is nonzero; the same condition for `ā` gives the
    /// right dual of `a`, and duals of simples extend to all objects by semisimplicity.
    ///
    /// The entry is checked explicitly: invertibility of `F^{a ā a}_a` does not make a
    /// particular entry nonzero once the matrix is larger than `1 × 1`, and no derivation
    /// of its nonvanishing from the pentagon is relied on here. When `a ⊗ ā = ā ⊗ a = 1`
    /// (invertible objects) the matrix is `1 × 1` and the check is implied by the
    /// invertibility check.
    fn rigidity(&self) -> Result<(), FusionError> {
        for a in 0..self.simples() {
            let b = self.dual[a];
            if self.f(a, b, a, a, (0, 0, 0), (0, 0, 0)).is_zero() {
                return Err(FusionError::NotRigid(self.name(a), self.name(b)));
            }
        }
        Ok(())
    }

    /// The hexagons, for the braiding and for its inverse, on every tree
    /// `((a b)_{p,α} c)_{u,β}`: braiding `a` past `b` and then past `c`, through
    /// `R^{ab}_p F^{bac}_u R^{ac}_y`, agrees with braiding it past `(b c)_x` at once,
    /// through `F^{abc}_u R^{ax}_u F^{bca}_u`; both end in `(b (c a)_{y,μ'})_{u,ν}`.
    fn hexagons(
        &self,
        mut check: impl FnMut(&CoherenceEquation<'_>) -> bool,
    ) -> Result<(), FusionError> {
        let size = self.simples();
        let all = || 0..size;
        for inverse in [false, true] {
            for a in all() {
                for b in all() {
                    for &p in &self.fusion[a][b] {
                        for c in all() {
                            for &u in &self.fusion[p][c] {
                                for alpha in 0..self.mult[a][b][p] {
                                    for beta in 0..self.mult[p][c][u] {
                                        // Keyed [y, μ', ν].
                                        let mut equations: BTreeMap<
                                            [usize; 3],
                                            CoherenceEquation<'_>,
                                        > = BTreeMap::new();
                                        for (alpha_prime, r1) in self.braiding(a, b, p, inverse)?
                                            [alpha]
                                            .iter()
                                            .enumerate()
                                            .filter(|(_, x)| !x.is_zero())
                                        {
                                            for ((y, mu, nu), x) in Self::row(
                                                &self.f,
                                                [b, a, c, u],
                                                (p, alpha_prime, beta),
                                            ) {
                                                for (mu_prime, r2) in self
                                                    .braiding(a, c, *y, inverse)?[*mu]
                                                    .iter()
                                                    .enumerate()
                                                    .filter(|(_, x)| !x.is_zero())
                                                {
                                                    equations
                                                        .entry([*y, mu_prime, *nu])
                                                        .or_default()
                                                        .left
                                                        .push([r1, x, r2]);
                                                }
                                            }
                                        }
                                        for ((x, epsilon, zeta), y1) in
                                            Self::row(&self.f, [a, b, c, u], (p, alpha, beta))
                                        {
                                            for (zeta_prime, r) in self
                                                .braiding(a, *x, u, inverse)?[*zeta]
                                                .iter()
                                                .enumerate()
                                                .filter(|(_, x)| !x.is_zero())
                                            {
                                                for ((y, mu_prime, nu), y2) in Self::row(
                                                    &self.f,
                                                    [b, c, a, u],
                                                    (*x, *epsilon, zeta_prime),
                                                ) {
                                                    equations
                                                        .entry([*y, *mu_prime, *nu])
                                                        .or_default()
                                                        .right
                                                        .push([y1, r, y2]);
                                                }
                                            }
                                        }
                                        if equations.values().any(|eq| !check(eq)) {
                                            return Err(FusionError::Hexagon(
                                                self.name(a),
                                                self.name(b),
                                                self.name(c),
                                                self.name(u),
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The comb states of `Hom(total, wires)`, in lexicographic order, continuing from
    /// the charge `start` on the left.
    fn states_from(&self, start: Simple, wires: &[Simple], total: Simple) -> Vec<State> {
        let mut out = Vec::new();
        let mut current = Vec::with_capacity(wires.len());
        self.extend_states(start, wires, total, &mut current, &mut out);
        out
    }

    fn extend_states(
        &self,
        at: Simple,
        wires: &[Simple],
        total: Simple,
        current: &mut State,
        out: &mut Vec<State>,
    ) {
        match wires.split_first() {
            None => {
                if at == total {
                    out.push(current.clone());
                }
            }
            Some((x, rest)) => {
                for e in &self.fusion[at][*x] {
                    for vertex in 0..self.mult[at][*x][*e] {
                        current.push((*e, vertex));
                        self.extend_states(*e, rest, total, current, out);
                        current.pop();
                    }
                }
            }
        }
    }

    /// The comb states of `Hom(total, wires)`.
    pub fn states(&self, wires: &[Simple], total: Simple) -> Vec<State> {
        self.states_from(0, wires, total)
    }

    fn zero_matrix(&self, rows: usize, cols: usize) -> Matrix {
        vec![vec![Cyclotomic::zero(self.n); cols]; rows]
    }

    /// The identity on a tensor product.
    pub fn identity(&self, wires: &[Simple]) -> Morphism {
        let mut blocks = BTreeMap::new();
        for c in 0..self.simples() {
            let size = self.states(wires, c).len();
            if size > 0 {
                blocks.insert(c, unit_matrix(self.n, size));
            }
        }
        Morphism {
            dom: wires.to_vec(),
            cod: wires.to_vec(),
            field_order: self.n,
            blocks,
        }
    }

    /// A morphism from its blocks, checking their shapes; zero blocks may be omitted.
    pub fn morphism(
        &self,
        dom: &[Simple],
        cod: &[Simple],
        blocks: BTreeMap<Simple, Matrix>,
    ) -> Result<Morphism, FusionError> {
        if dom.iter().any(|&a| a >= self.names.len()) || cod.iter().any(|&a| a >= self.names.len())
        {
            return Err(FusionError::Shape(
                "morphism domain or codomain references an unknown simple object".to_string(),
            ));
        }
        let mut kept = BTreeMap::new();
        for (c, m) in blocks {
            if c >= self.names.len() {
                return Err(FusionError::Shape(format!(
                    "block total charge {c} is out of range"
                )));
            }
            let (rows, cols) = (self.states(cod, c).len(), self.states(dom, c).len());
            if m.len() != rows || m.iter().any(|row| row.len() != cols) {
                return Err(FusionError::Shape(format!(
                    "the block of total charge {} is not {rows} × {cols}",
                    self.names[c]
                )));
            }
            if let Some(bad) = m.iter().flatten().find(|x| x.order() != self.n) {
                return Err(FusionError::Shape(format!(
                    "block of total charge {} has coefficient in Q(ζ_{}), expected Q(ζ_{})",
                    self.names[c],
                    bad.order(),
                    self.n
                )));
            }
            if m.iter().flatten().any(|x| !x.is_zero()) {
                kept.insert(c, m);
            }
        }
        Ok(Morphism {
            dom: dom.to_vec(),
            cod: cod.to_vec(),
            field_order: self.n,
            blocks: kept,
        })
    }

    /// The vertices of `Hom(c, a ⊗ b)` as a unit vector at `vertex`; without one, the
    /// vertex must be unique.
    fn vertex(
        &self,
        a: Simple,
        b: Simple,
        c: Simple,
        vertex: Option<usize>,
    ) -> Result<Vec<Cyclotomic>, FusionError> {
        let count = self.mult[a][b][c];
        let describe = || format!("{} ⊗ {} → {}", self.names[a], self.names[b], self.names[c]);
        let at = match vertex {
            _ if count == 0 => {
                return Err(FusionError::Shape(format!(
                    "{} is not in {} ⊗ {}",
                    self.names[c], self.names[a], self.names[b]
                )));
            }
            Some(v) if v < count => v,
            Some(v) => {
                return Err(FusionError::Shape(format!(
                    "{} has {count} vertices; there is no vertex {v}",
                    describe()
                )));
            }
            None if count == 1 => 0,
            None => {
                return Err(FusionError::Shape(format!(
                    "{} has {count} vertices; name one",
                    describe()
                )));
            }
        };
        Ok((0..count)
            .map(|v| {
                if v == at {
                    Cyclotomic::one(self.n)
                } else {
                    Cyclotomic::zero(self.n)
                }
            })
            .collect())
    }

    /// The splitting vertex `c → a ⊗ b` of a multiplicity-free channel.
    pub fn split(&self, c: Simple, a: Simple, b: Simple) -> Result<Morphism, FusionError> {
        let column = self.vertex(a, b, c, None)?;
        self.morphism(
            &[c],
            &[a, b],
            BTreeMap::from([(c, column.into_iter().map(|x| vec![x]).collect())]),
        )
    }

    /// The splitting vertex number `vertex` of `Hom(c, a ⊗ b)`.
    pub fn split_at(
        &self,
        c: Simple,
        a: Simple,
        b: Simple,
        vertex: usize,
    ) -> Result<Morphism, FusionError> {
        let column = self.vertex(a, b, c, Some(vertex))?;
        self.morphism(
            &[c],
            &[a, b],
            BTreeMap::from([(c, column.into_iter().map(|x| vec![x]).collect())]),
        )
    }

    /// The fusion vertex `a ⊗ b → c`, dual to [`Self::split`]: `fuse ∘ split = 1_c`.
    pub fn fuse(&self, a: Simple, b: Simple, c: Simple) -> Result<Morphism, FusionError> {
        let row = self.vertex(a, b, c, None)?;
        self.morphism(&[a, b], &[c], BTreeMap::from([(c, vec![row])]))
    }

    /// The fusion vertex dual to [`Self::split_at`]: `fuse_at(v) ∘ split_at(w) = δ_vw 1_c`.
    pub fn fuse_at(
        &self,
        a: Simple,
        b: Simple,
        c: Simple,
        vertex: usize,
    ) -> Result<Morphism, FusionError> {
        let row = self.vertex(a, b, c, Some(vertex))?;
        self.morphism(&[a, b], &[c], BTreeMap::from([(c, vec![row])]))
    }

    /// The braiding `a ⊗ b → b ⊗ a`, or the inverse of the braiding `b ⊗ a → a ⊗ b`.
    pub fn braid(&self, a: Simple, b: Simple, inverse: bool) -> Result<Morphism, FusionError> {
        let mut blocks = BTreeMap::new();
        for &c in &self.fusion[a][b] {
            let matrix = self.braiding(a, b, c, inverse)?;
            let count = matrix.len();
            // Rows are the vertices of the codomain.
            blocks.insert(
                c,
                (0..count)
                    .map(|to| (0..count).map(|from| matrix[from][to].clone()).collect())
                    .collect(),
            );
        }
        self.morphism(&[a, b], &[b, a], blocks)
    }

    /// `after ∘ first`.
    pub fn compose(&self, first: &Morphism, after: &Morphism) -> Result<Morphism, FusionError> {
        if first.field_order != self.n || after.field_order != self.n {
            return Err(FusionError::Shape(format!(
                "morphism coefficient field does not match category field Q(ζ_{})",
                self.n
            )));
        }
        if first.cod != after.dom {
            return Err(FusionError::Shape(
                "the codomain of the first morphism is not the domain of the second".to_string(),
            ));
        }
        let mut blocks = BTreeMap::new();
        for (c, m) in &first.blocks {
            if let Some(m2) = after.blocks.get(c) {
                let product = multiply(self.n, m2, m);
                if product.iter().flatten().any(|x| !x.is_zero()) {
                    blocks.insert(*c, product);
                }
            }
        }
        Ok(Morphism {
            dom: first.dom.clone(),
            cod: after.cod.clone(),
            field_order: self.n,
            blocks,
        })
    }

    /// The change of basis from the comb on `wires` continuing the charge `left` to the
    /// grouped basis `(left ⊗ (wires)_g)_{end,ω}`: rows are `(g, comb state of wires with
    /// total g, ω)`, columns the comb states from `left` ending in `end`.
    fn grouping(&self, left: Simple, wires: &[Simple], end: Simple) -> Grouping {
        let cols = self.states_from(left, wires, end);
        let mut rows: Vec<(Simple, State, usize)> = Vec::new();
        for g in 0..self.simples() {
            let count = self.mult[left][g][end];
            if count > 0 {
                for state in self.states(wires, g) {
                    rows.extend((0..count).map(|omega| (g, state.clone(), omega)));
                }
            }
        }
        let mut matrix = self.zero_matrix(rows.len(), cols.len());
        for (i, (_, grouped, omega)) in rows.iter().enumerate() {
            for (j, comb) in cols.iter().enumerate() {
                if wires.is_empty() {
                    matrix[i][j] = Cyclotomic::one(self.n);
                    continue;
                }
                // After j wires the tree is (left (x₁ … x_j)_{g_j})_{e_j, ω_j}; the next
                // wire is absorbed by F^{left, g_j, x_{j+1}}_{e_{j+1}}. `amplitudes` is
                // indexed by ω_j and starts at the comb's own first vertex.
                let mut amplitudes: Vec<Cyclotomic> = (0..self.mult[left][wires[0]][comb[0].0])
                    .map(|w| {
                        if w == comb[0].1 {
                            Cyclotomic::one(self.n)
                        } else {
                            Cyclotomic::zero(self.n)
                        }
                    })
                    .collect();
                for k in 0..wires.len() - 1 {
                    let ((e, _), (e_next, v)) = (comb[k], comb[k + 1]);
                    let ((g, _), (g_next, w)) = (grouped[k], grouped[k + 1]);
                    let mut next = vec![Cyclotomic::zero(self.n); self.mult[left][g_next][e_next]];
                    for (from, amplitude) in
                        amplitudes.iter().enumerate().filter(|(_, x)| !x.is_zero())
                    {
                        for ((f, mu, nu), value) in
                            Self::row(&self.f, [left, g, wires[k + 1], e_next], (e, from, v))
                        {
                            if (*f, *mu) == (g_next, w) {
                                next[*nu] = &next[*nu] + &(amplitude * value);
                            }
                        }
                    }
                    amplitudes = next;
                    if amplitudes.iter().all(Cyclotomic::is_zero) {
                        break;
                    }
                }
                if let Some(amplitude) = amplitudes.get(*omega) {
                    matrix[i][j] = amplitude.clone();
                }
            }
        }
        (rows, cols, matrix)
    }

    /// `1_left ⊗ inner ⊗ 1_right`.
    pub fn whisker(
        &self,
        left: &[Simple],
        inner: &Morphism,
        right: &[Simple],
    ) -> Result<Morphism, FusionError> {
        let dom: Vec<Simple> = left
            .iter()
            .chain(&inner.dom)
            .chain(right)
            .copied()
            .collect();
        let cod: Vec<Simple> = left
            .iter()
            .chain(&inner.cod)
            .chain(right)
            .copied()
            .collect();
        let l = left.len();
        let (m, k) = (inner.dom.len(), inner.cod.len());
        let mut blocks = BTreeMap::new();
        for total in 0..self.simples() {
            let from = self.states(&dom, total);
            let to = self.states(&cod, total);
            if from.is_empty() || to.is_empty() {
                continue;
            }
            let mut matrix = self.zero_matrix(to.len(), from.len());
            // The edges before the box and from its end on are spectators.
            let mut by_context: BTreeMap<Context, (Vec<usize>, Vec<usize>)> = BTreeMap::new();
            for (j, state) in from.iter().enumerate() {
                by_context
                    .entry((state[..l].to_vec(), state[l + m..].to_vec()))
                    .or_default()
                    .0
                    .push(j);
            }
            for (i, state) in to.iter().enumerate() {
                by_context
                    .entry((state[..l].to_vec(), state[l + k..].to_vec()))
                    .or_default()
                    .1
                    .push(i);
            }
            for ((before, _), (columns, rows)) in &by_context {
                if columns.is_empty() || rows.is_empty() {
                    continue;
                }
                let start = before.last().map_or(0, |edge| edge.0);
                // The charge accumulated up to the end of the box.
                let end_of = |state: &State, width: usize| -> Simple {
                    if l + width == 0 {
                        0
                    } else {
                        state[l + width - 1].0
                    }
                };
                let mut ends: Vec<Simple> = columns.iter().map(|j| end_of(&from[*j], m)).collect();
                ends.sort_unstable();
                ends.dedup();
                for end in ends {
                    let (rows_d, cols_d, u_dom) = self.grouping(start, &inner.dom, end);
                    let (rows_c, cols_c, u_cod) = self.grouping(start, &inner.cod, end);
                    if cols_c.is_empty() || cols_d.is_empty() {
                        continue;
                    }
                    let back = invert(self.n, &u_cod).ok_or_else(|| {
                        FusionError::Shape("a regrouping is not invertible".to_string())
                    })?;
                    // The box in the grouped bases: it acts on the comb state inside a
                    // group and leaves the group's charge and outer vertex alone.
                    let mut grouped = self.zero_matrix(rows_c.len(), rows_d.len());
                    for (x, (g, state_dom, omega)) in rows_d.iter().enumerate() {
                        let Some(block) = inner.blocks.get(g) else {
                            continue;
                        };
                        let source = self
                            .states(&inner.dom, *g)
                            .iter()
                            .position(|s| s == state_dom)
                            .expect("a comb state");
                        let targets = self.states(&inner.cod, *g);
                        for (y, (g2, state_cod, omega2)) in rows_c.iter().enumerate() {
                            if g2 == g && omega2 == omega {
                                let target = targets
                                    .iter()
                                    .position(|s| s == state_cod)
                                    .expect("a comb state");
                                grouped[y][x] = block[target][source].clone();
                            }
                        }
                    }
                    let local = multiply(self.n, &multiply(self.n, &back, &grouped), &u_dom);
                    for &j in columns.iter().filter(|j| end_of(&from[**j], m) == end) {
                        let col = cols_d
                            .iter()
                            .position(|s| s[..] == from[j][l..l + m])
                            .expect("a comb state");
                        for &i in rows.iter().filter(|i| end_of(&to[**i], k) == end) {
                            let row = cols_c
                                .iter()
                                .position(|s| s[..] == to[i][l..l + k])
                                .expect("a comb state");
                            matrix[i][j] = local[row][col].clone();
                        }
                    }
                }
            }
            if matrix.iter().flatten().any(|x| !x.is_zero()) {
                blocks.insert(total, matrix);
            }
        }
        Ok(Morphism {
            dom,
            cod,
            field_order: self.n,
            blocks,
        })
    }

    /// The pointed category of `Z_N` with trivial associator and braiding
    /// `R^{ab} = ζ_N^{ab}` (for `N = 2`: the toric code's `e` line taken with itself is
    /// bosonic only for the trivial bicharacter, so this is the `Z_N` anyon theory
    /// `Z_N^{(1)}`).
    pub fn cyclic(order: u32) -> Self {
        let size = order as usize;
        let names: Vec<String> = (0..size).map(|a| a.to_string()).collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let mut r = BTreeMap::new();
        for a in 0..size {
            for b in 0..size {
                r.insert(
                    [a, b, (a + b) % size],
                    Cyclotomic::root(order, (a * b) as i64),
                );
            }
        }
        Self::new(
            order,
            &refs,
            |a, b| vec![(a + b) % size],
            BTreeMap::new(),
            Some(r),
        )
        .expect("a bicharacter gives a braided pointed category")
    }

    /// The quantum double of `Z_N` as a pointed braided category: the anyons `e^a m^b`
    /// with trivial associator and `R^{(a₁,b₁),(a₂,b₂)} = ζ_N^{a₁ b₂}`. For `N = 2` this
    /// is the toric code, with simple objects `1`, `m`, `e`, `em`.
    pub fn abelian_double(order: u32) -> Self {
        let size = (order * order) as usize;
        let n = order as usize;
        let part = |letter: &str, k: usize| match k {
            0 => String::new(),
            1 => letter.to_string(),
            _ => format!("{letter}{k}"),
        };
        let names: Vec<String> = (0..size)
            .map(|i| {
                let name = format!("{}{}", part("e", i / n), part("m", i % n));
                if name.is_empty() {
                    "1".to_string()
                } else {
                    name
                }
            })
            .collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let add = |x: usize, y: usize| ((x / n + y / n) % n) * n + (x % n + y % n) % n;
        let mut r = BTreeMap::new();
        for x in 0..size {
            for y in 0..size {
                r.insert(
                    [x, y, add(x, y)],
                    Cyclotomic::root(order, ((x / n) * (y % n)) as i64),
                );
            }
        }
        Self::new(
            order,
            &refs,
            |x, y| vec![add(x, y)],
            BTreeMap::new(),
            Some(r),
        )
        .expect("a bicharacter gives a braided pointed category")
    }

    /// The semion theory: `Z_2` with the nontrivial 3-cocycle and `R^{ss} = i`.
    pub fn semion() -> Self {
        let f = BTreeMap::from([([1, 1, 1, 1, 0, 0], Cyclotomic::from_i64(4, -1))]);
        let r = BTreeMap::from([([1, 1, 0], Cyclotomic::root(4, 1))]);
        Self::new(4, &["1", "s"], |a, b| vec![(a + b) % 2], f, Some(r))
            .expect("the semion data satisfy the pentagon and the hexagons")
    }

    /// The Fibonacci category over `Q(ζ₁₀)`, in the gauge `F^{τττ}_τ = [[φ⁻¹, φ⁻¹], [1, −φ⁻¹]]`.
    pub fn fibonacci() -> Self {
        let n = 10;
        let z = |k: i64| Cyclotomic::root(n, k);
        // φ⁻¹ = 2 cos(2π/5) = ζ₁₀² + ζ₁₀⁻².
        let inv_phi = &z(2) + &z(-2);
        let f = BTreeMap::from([
            ([1, 1, 1, 1, 0, 0], inv_phi.clone()),
            ([1, 1, 1, 1, 0, 1], inv_phi.clone()),
            ([1, 1, 1, 1, 1, 0], Cyclotomic::one(n)),
            ([1, 1, 1, 1, 1, 1], -&inv_phi),
        ]);
        let r = BTreeMap::from([([1, 1, 0], z(-4)), ([1, 1, 1], z(3))]);
        let fusion = |a: Simple, b: Simple| match (a, b) {
            (0, x) | (x, 0) => vec![x],
            _ => vec![0, 1],
        };
        Self::new(n, &["1", "τ"], fusion, f, Some(r))
            .expect("the Fibonacci data satisfy the pentagon and the hexagons")
    }

    /// The Ising category over `Q(ζ₁₆)`: objects `1`, `σ`, `ψ`.
    pub fn ising() -> Self {
        let n = 16;
        let z = |k: i64| Cyclotomic::root(n, k);
        // 1/√2 = (ζ₁₆² + ζ₁₆⁻²)/2.
        let half =
            Cyclotomic::from_rational(n, weyl_num::Rational::new_i64(1, 2).expect("nonzero"));
        let s = &(&z(2) + &z(-2)) * &half;
        let minus = Cyclotomic::from_i64(n, -1);
        let f = BTreeMap::from([
            ([1, 1, 1, 1, 0, 0], s.clone()),
            ([1, 1, 1, 1, 0, 2], s.clone()),
            ([1, 1, 1, 1, 2, 0], s.clone()),
            ([1, 1, 1, 1, 2, 2], -&s),
            ([1, 2, 1, 2, 1, 1], minus.clone()),
            ([2, 1, 2, 1, 1, 1], minus.clone()),
        ]);
        let r = BTreeMap::from([
            ([1, 1, 0], z(-1)),
            ([1, 1, 2], z(3)),
            ([1, 2, 1], z(-4)),
            ([2, 1, 1], z(-4)),
            ([2, 2, 0], minus),
        ]);
        let fusion = |a: Simple, b: Simple| match (a, b) {
            (0, x) | (x, 0) => vec![x],
            (1, 1) => vec![0, 2],
            (1, 2) | (2, 1) => vec![1],
            _ => vec![0],
        };
        Self::new(n, &["1", "σ", "ψ"], fusion, f, Some(r))
            .expect("the Ising data satisfy the pentagon and the hexagons")
    }

    /// The symmetric fusion category `Rep(S₃)` over `ℚ`: simple objects `1` (trivial),
    /// `ε` (sign), `σ` (2-dimensional standard irrep), with `σ ⊗ σ = 1 ⊕ ε ⊕ σ`.
    pub fn rep_s3() -> Self {
        let n = 2;
        let half =
            Cyclotomic::from_rational(n, weyl_num::Rational::new_i64(1, 2).expect("nonzero"));
        let neg_half = -&half;
        let one = Cyclotomic::one(n);
        let minus = Cyclotomic::from_i64(n, -1);
        let f = BTreeMap::from([
            // F^{εσσ}_σ = -1
            ([1, 2, 2, 2, 2, 2], minus.clone()),
            // F^{σεσ}_1 = -1, F^{σεσ}_ε = -1
            ([2, 1, 2, 0, 2, 2], minus.clone()),
            ([2, 1, 2, 1, 2, 2], minus.clone()),
            // F^{σσε}_1 = -1, F^{σσε}_ε = -1, F^{σσε}_σ = -1
            ([2, 2, 1, 0, 1, 2], minus.clone()),
            ([2, 2, 1, 1, 0, 2], minus.clone()),
            ([2, 2, 1, 2, 2, 2], minus.clone()),
            // F^{σσσ}_ε = -1
            ([2, 2, 2, 1, 2, 2], minus.clone()),
            // F^{σσσ}_σ = [[1/2, -1/2, 1], [1/2, -1/2, -1], [1/2, 1/2, 0]]
            ([2, 2, 2, 2, 0, 0], half.clone()),
            ([2, 2, 2, 2, 0, 1], neg_half.clone()),
            ([2, 2, 2, 2, 0, 2], one.clone()),
            ([2, 2, 2, 2, 1, 0], half.clone()),
            ([2, 2, 2, 2, 1, 1], neg_half),
            ([2, 2, 2, 2, 1, 2], minus.clone()),
            ([2, 2, 2, 2, 2, 0], half.clone()),
            ([2, 2, 2, 2, 2, 1], half),
            ([2, 2, 2, 2, 2, 2], Cyclotomic::zero(n)),
        ]);
        // Symmetric braiding: R^{σσ}_ε = -1 (antisymmetric wedge), all other admissible R = +1.
        let r = BTreeMap::from([
            ([1, 1, 0], one.clone()),
            ([1, 2, 2], one.clone()),
            ([2, 1, 2], one.clone()),
            ([2, 2, 0], one.clone()),
            ([2, 2, 1], minus),
            ([2, 2, 2], one),
        ]);
        let fusion = |a: Simple, b: Simple| match (a, b) {
            (0, x) | (x, 0) => vec![x],
            (1, 1) => vec![0],
            (1, 2) | (2, 1) => vec![2],
            _ => vec![0, 1, 2],
        };
        Self::new(n, &["1", "ε", "σ"], fusion, f, Some(r))
            .expect("Rep(S₃) data satisfy the pentagon and the hexagons")
    }

    /// Exact spherical quantum dimensions `d_a ∈ ℚ(ζ_n)` verified against `d_a d_b = Σ_c N_ab^c d_c`.
    pub fn quantum_dimensions(&self) -> Result<Vec<Cyclotomic>, String> {
        if self.has_multiplicities() {
            return Err("quantum_dimensions requires multiplicity-free fusion data".into());
        }
        let size = self.simples();
        let unit = (0, 0, 0);
        let mut dims = Vec::with_capacity(size);
        for a in 0..size {
            let dual = self.dual(a);
            let zigzag = self.f(a, dual, a, a, unit, unit);
            let dim = if self.product(a, dual) == [0] {
                Cyclotomic::one(self.n)
            } else {
                let raw = zigzag
                    .inv()
                    .ok_or_else(|| format!("{} has zero rigidity zigzag", self.names[a]))?;
                if raw.is_positive_real() { raw } else { -&raw }
            };
            dims.push(dim);
        }
        for a in 0..size {
            for b in 0..size {
                let rhs = self
                    .product(a, b)
                    .iter()
                    .fold(Cyclotomic::zero(self.n), |acc, &c| &acc + &dims[c]);
                if &dims[a] * &dims[b] != rhs {
                    return Err(format!(
                        "quantum dimensions fail d_{} * d_{} = Σ N d_c",
                        self.names[a], self.names[b]
                    ));
                }
            }
        }
        Ok(dims)
    }

    /// Exact ribbon twists `θ_a ∈ ℚ(ζ_n)` for a multiplicity-free braided spherical category,
    /// verified directly against the balancing equation `R^{ab}_c R^{ba}_c = θ_c / (θ_a θ_b)`.
    pub fn ribbon_twists(&self) -> Result<Vec<Cyclotomic>, String> {
        self.twists_with_dims(&self.quantum_dimensions()?)
    }

    fn twists_with_dims(&self, dims: &[Cyclotomic]) -> Result<Vec<Cyclotomic>, String> {
        if !self.is_braided() {
            return Err("ribbon twists require a braided category".into());
        }
        let size = self.simples();
        let unit = (0, 0, 0);
        let mut twists = Vec::with_capacity(size);
        for a in 0..size {
            if a == 0 {
                twists.push(Cyclotomic::one(self.n));
                continue;
            }
            let ad = self.dual(a);
            let r_vac = self.r(a, ad, 0, 0, 0).map_err(|e| e.to_string())?;
            let inv_r = r_vac.inv().ok_or_else(|| {
                format!(
                    "R^{{{} {}}}_1 is not invertible",
                    self.names[a], self.names[ad]
                )
            })?;
            let fs = &dims[a] * &self.f(a, ad, a, a, unit, unit);
            twists.push(&fs * &inv_r);
        }
        // Verify balancing R^{ab}_c R^{ba}_c = θ_c / (θ_a θ_b) on every admissible triple.
        for a in 0..size {
            for b in 0..size {
                for &c in self.product(a, b) {
                    let r_ab = self.r(a, b, c, 0, 0).map_err(|e| e.to_string())?;
                    let r_ba = self.r(b, a, c, 0, 0).map_err(|e| e.to_string())?;
                    let lhs = &r_ab * &r_ba;
                    let denom = &twists[a] * &twists[b];
                    let rhs = &twists[c]
                        * &denom
                            .inv()
                            .ok_or_else(|| "non-invertible ribbon twist".to_string())?;
                    if lhs != rhs {
                        return Err(format!(
                            "balancing equation fails at ({}, {}, {}): R^2 = {lhs}, θ_c/(θ_a θ_b) = {rhs}",
                            self.names[a], self.names[b], self.names[c]
                        ));
                    }
                }
            }
        }
        Ok(twists)
    }

    /// Exact unnormalized modular S-matrix `S̃_{ab} = Σ_c N_{ab}^c (θ_c / (θ_a θ_b)) d_c`.
    pub fn modular_s_tilde(&self) -> Result<Vec<Vec<Cyclotomic>>, String> {
        self.chiral_data().map(|(_, _, s)| s)
    }

    /// Compute dimensions, twists and unnormalized S together, sharing the
    /// rigidity and balancing calculations across all three tables.
    pub(crate) fn chiral_data(&self) -> Result<(Vec<Cyclotomic>, Vec<Cyclotomic>, Matrix), String> {
        let dims = self.quantum_dimensions()?;
        let twists = self.twists_with_dims(&dims)?;
        let size = self.simples();
        let mut s = vec![vec![Cyclotomic::zero(self.n); size]; size];
        for a in 0..size {
            for b in 0..size {
                let inv_ab = (&twists[a] * &twists[b])
                    .inv()
                    .ok_or_else(|| "non-invertible twist".to_string())?;
                let mut acc = Cyclotomic::zero(self.n);
                for &c in self.product(a, b) {
                    let term = &(&twists[c] * &inv_ab) * &dims[c];
                    acc = &acc + &term;
                }
                s[a][b] = acc;
            }
        }
        Ok((dims, twists, s))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supplied_symbols_must_use_admissible_channels() {
        let fusion = |a, b| vec![(a + b) % 2];
        // Isolate each vertex of one F move, including the final a ⊗ f → d leg.
        for forbidden in [(0, 1, 4), (4, 2, 3), (1, 2, 5), (0, 5, 3)] {
            let f = BTreeMap::from([(([0, 1, 2, 3], (4, 0, 0), (5, 0, 0)), Cyclotomic::one(2))]);
            let err = FusionData::with_multiplicities(
                2,
                &["a", "b", "c", "d", "e", "f"],
                |a, b, c| usize::from((a, b, c) != forbidden),
                f,
                None,
            )
            .unwrap_err();
            assert!(
                matches!(err, FusionError::Shape(ref s) if s.contains(&format!(
                "{} ⊗ {} → {}", forbidden.0, forbidden.1, forbidden.2)))
            );
        }
        assert!(matches!(
            FusionData::new(
                2,
                &["1", "x"],
                fusion,
                BTreeMap::from([([1, 1, 1, 1, 1, 0], Cyclotomic::one(2))]),
                None
            ),
            Err(FusionError::Shape(_))
        ));
        let r = BTreeMap::from([([1, 1, 1], Cyclotomic::one(2))]);
        assert!(matches!(
            FusionData::new(2, &["1", "x"], fusion, BTreeMap::new(), Some(r)),
            Err(FusionError::Shape(_))
        ));
        // Labels and fields are checked whatever the value.
        for (key, value) in [
            ([1, 1, 1, 1, 1, 7], Cyclotomic::zero(2)),
            ([1, 1, 1, 1, 1, 0], Cyclotomic::one(4)),
        ] {
            assert!(matches!(
                FusionData::new(2, &["1", "x"], fusion, BTreeMap::from([(key, value)]), None),
                Err(FusionError::Shape(_))
            ));
        }
        // Explicit zero entries on absent channels carry no morphism.
        assert!(
            FusionData::new(
                2,
                &["1", "x"],
                fusion,
                BTreeMap::from([([1, 1, 1, 1, 1, 0], Cyclotomic::zero(2))]),
                None
            )
            .is_ok()
        );
        let f = BTreeMap::from([(([1, 1, 1, 1], (0, 1, 0), (0, 0, 0)), Cyclotomic::one(2))]);
        assert!(matches!(
            FusionData::with_multiplicities(
                2,
                &["1", "x"],
                |a, b, c| usize::from(c == (a + b) % 2),
                f,
                None
            ),
            Err(FusionError::Shape(_))
        ));
    }

    #[test]
    fn the_built_in_categories_satisfy_pentagon_and_hexagons() {
        for data in [
            FusionData::cyclic(2),
            FusionData::cyclic(5),
            FusionData::semion(),
            FusionData::fibonacci(),
            FusionData::ising(),
        ] {
            assert!(data.is_braided());
            assert_eq!(data.states(&[], 0), [State::new()]);
        }
        // A wrong sign in F breaks the pentagon; a wrong R breaks a hexagon.
        let bad_f = BTreeMap::from([([1, 1, 1, 1, 0, 0], Cyclotomic::from_i64(4, -1))]);
        let bad_r = BTreeMap::from([([1, 1, 0], Cyclotomic::one(4))]);
        assert!(matches!(
            FusionData::new(4, &["1", "s"], |a, b| vec![(a + b) % 2], bad_f, Some(bad_r)),
            Err(FusionError::Hexagon(..))
        ));
        let fib = |a: Simple, b: Simple| match (a, b) {
            (0, x) | (x, 0) => vec![x],
            _ => vec![0, 1],
        };
        assert!(matches!(
            FusionData::new(10, &["1", "τ"], fib, BTreeMap::new(), None),
            Err(FusionError::Singular(..) | FusionError::Pentagon(..))
        ));
    }

    #[test]
    fn nonrigid_data_is_rejected() {
        // {1, a} with a ⊗ a = a and every F = 1 satisfies the pentagon, but a has no dual.
        let idempotent = FusionData::new(
            1,
            &["1", "a"],
            |a, b| if a == 0 { vec![b] } else { vec![a] },
            BTreeMap::new(),
            None,
        );
        assert_eq!(
            idempotent.unwrap_err(),
            FusionError::NoDual("a".to_string())
        );
        // Duals must agree on both sides: a ⊗ b ∋ 1 but b ⊗ a ∌ 1.
        let lopsided = FusionData::with_multiplicities(
            1,
            &["1", "a", "b"],
            |x, y, z| {
                usize::from(match (x, y) {
                    (0, w) | (w, 0) => z == w,
                    (1, 2) => z == 0,
                    _ => z == 1,
                })
            },
            BTreeMap::new(),
            None,
        );
        assert_eq!(lopsided.unwrap_err(), FusionError::NoDual("a".to_string()));
        // Ising rules with an invertible F^{σσσ}_σ whose [1, 1] entry vanishes: the
        // zig-zag of σ is zero. (Rigidity is checked after the pentagon, which these
        // symbols already fail, so call the check directly.)
        let mut ising = FusionData::ising();
        let key = ([1, 1, 1, 1], (0, 0, 0));
        ising.f.insert(
            key,
            ising.f[&key]
                .iter()
                .filter(|(channel, _)| channel.0 != 0)
                .cloned()
                .collect(),
        );
        assert_eq!(
            ising.rigidity(),
            Err(FusionError::NotRigid("σ".to_string(), "σ".to_string()))
        );
    }

    #[test]
    fn duals_of_the_built_in_categories() {
        let z5 = FusionData::cyclic(5);
        assert_eq!(
            (0..5).map(|k| z5.dual(k)).collect::<Vec<_>>(),
            [0, 4, 3, 2, 1]
        );
        for data in [
            FusionData::cyclic(2),
            FusionData::semion(),
            FusionData::fibonacci(),
            FusionData::ising(),
        ] {
            assert!((0..data.simples()).all(|a| data.dual(a) == a));
        }
        let toric = FusionData::abelian_double(3);
        // e^a m^b is dual to e^{−a} m^{−b}.
        assert!((0..9).all(|x| toric.dual(x) == ((3 - x / 3) % 3) * 3 + (3 - x % 3) % 3));
    }

    #[test]
    fn vertices_and_braids_in_fibonacci() {
        let c = FusionData::fibonacci();
        let tau = 1;
        // fuse ∘ split = 1, and the two channels resolve the identity of τ ⊗ τ.
        for channel in [0, tau] {
            let bubble = c
                .compose(
                    &c.split(channel, tau, tau).unwrap(),
                    &c.fuse(tau, tau, channel).unwrap(),
                )
                .unwrap();
            assert_eq!(bubble, c.identity(&[channel]));
        }
        let project = |channel| {
            c.compose(
                &c.fuse(tau, tau, channel).unwrap(),
                &c.split(channel, tau, tau).unwrap(),
            )
            .unwrap()
        };
        let (p0, p1) = (project(0), project(tau));
        let mut sum = p0.clone();
        for (charge, block) in &p1.blocks {
            sum.blocks.insert(*charge, block.clone());
        }
        assert_eq!(sum, c.identity(&[tau, tau]));
        // The braid generators on three strands satisfy the Yang–Baxter equation, and
        // the braiding has order 10 on two strands.
        let sigma = c.braid(tau, tau, false).unwrap();
        let s1 = c.whisker(&[], &sigma, &[tau]).unwrap();
        let s2 = c.whisker(&[tau], &sigma, &[]).unwrap();
        let chain = |ms: &[&Morphism]| {
            ms[1..]
                .iter()
                .fold(ms[0].clone(), |acc, m| c.compose(&acc, m).unwrap())
        };
        assert_eq!(chain(&[&s1, &s2, &s1]), chain(&[&s2, &s1, &s2]));
        assert_ne!(chain(&[&s1, &s2]), chain(&[&s2, &s1]));
        let power =
            |k: usize| (1..k).fold(sigma.clone(), |acc, _| c.compose(&acc, &sigma).unwrap());
        assert_eq!(power(10), c.identity(&[tau, tau]));
        assert_ne!(power(5), c.identity(&[tau, tau]));
        // The inverse braid undoes the braid, also between other strands.
        let back = c.braid(tau, tau, true).unwrap();
        assert_eq!(c.compose(&sigma, &back).unwrap(), c.identity(&[tau, tau]));
        let undo = c.whisker(&[tau], &back, &[tau]).unwrap();
        let cross = c.whisker(&[tau], &sigma, &[tau]).unwrap();
        assert_eq!(
            c.compose(&cross, &undo).unwrap(),
            c.identity(&[tau, tau, tau, tau])
        );
        // Interchange: boxes on disjoint wires commute.
        let left = c.whisker(&[], &sigma, &[tau, tau]).unwrap();
        let right = c.whisker(&[tau, tau], &sigma, &[]).unwrap();
        assert_eq!(
            c.compose(&left, &right).unwrap(),
            c.compose(&right, &left).unwrap()
        );
    }

    #[test]
    fn naturality_of_the_braiding() {
        // Sliding a vertex under a strand: (split ⊗ 1) then crossing both legs over the
        // strand equals crossing first and splitting afterwards, in Ising and Fibonacci.
        for c in [
            FusionData::ising(),
            FusionData::fibonacci(),
            FusionData::semion(),
        ] {
            let size = c.simples();
            for a in 0..size {
                for b in 0..size {
                    for total in c.product(a, b).to_vec() {
                        for x in 0..size {
                            let split = c.split(total, a, b).unwrap();
                            // (total, x) → (a, b, x) → (a, x, b) → (x, a, b)
                            let first = c.whisker(&[], &split, &[x]).unwrap();
                            let cross_b = c
                                .whisker(&[a], &c.braid(b, x, false).unwrap(), &[])
                                .unwrap();
                            let cross_a = c
                                .whisker(&[], &c.braid(a, x, false).unwrap(), &[b])
                                .unwrap();
                            let lhs = c
                                .compose(&c.compose(&first, &cross_b).unwrap(), &cross_a)
                                .unwrap();
                            // (total, x) → (x, total) → (x, a, b)
                            let cross = c.braid(total, x, false).unwrap();
                            let rhs = c
                                .compose(&cross, &c.whisker(&[x], &split, &[]).unwrap())
                                .unwrap();
                            assert_eq!(
                                lhs, rhs,
                                "{} {} {} {}",
                                c.names[a], c.names[b], c.names[total], c.names[x]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn scalars_and_twists() {
        // The topological spin from the braiding: fuse ∘ σ ∘ split on the vacuum channel
        // of σ ⊗ σ in Ising is R^{σσ}_1 = e^{−iπ/8}.
        let c = FusionData::ising();
        let loop_value = c
            .compose(
                &c.compose(&c.split(0, 1, 1).unwrap(), &c.braid(1, 1, false).unwrap())
                    .unwrap(),
                &c.fuse(1, 1, 0).unwrap(),
            )
            .unwrap();
        assert_eq!(loop_value.blocks[&0][0][0], Cyclotomic::root(16, -1));
        // With no wires at all a morphism is a scalar.
        let unit = c
            .morphism(
                &[],
                &[],
                BTreeMap::from([(0, vec![vec![Cyclotomic::root(16, 3)]])]),
            )
            .unwrap();
        assert_eq!(
            c.whisker(&[1], &unit, &[1]).unwrap().blocks[&2][0][0],
            Cyclotomic::root(16, 3)
        );
        assert_eq!(unit.scalar(), Some(Cyclotomic::root(16, 3)));
        // ψ is a fermion: its self-braiding is −1; ψ around σ gives −1 as a double braid.
        assert_eq!(
            c.braid(2, 2, false).unwrap().blocks[&0][0][0],
            Cyclotomic::from_i64(16, -1)
        );
        let double = c
            .compose(
                &c.braid(1, 2, false).unwrap(),
                &c.braid(2, 1, false).unwrap(),
            )
            .unwrap();
        assert_eq!(double.blocks[&1][0][0], Cyclotomic::from_i64(16, -1));
        // In Z_5 the double braid of charges 1 and 2 is ζ₅⁴.
        let z5 = FusionData::cyclic(5);
        let double = z5
            .compose(
                &z5.braid(1, 2, false).unwrap(),
                &z5.braid(2, 1, false).unwrap(),
            )
            .unwrap();
        assert_eq!(double.blocks[&3][0][0], Cyclotomic::root(5, 4));
    }
}
