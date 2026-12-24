//! Schrieffer–Wolff expansion to arbitrary order for multi-orbital, multi-parameter
//! models.
//!
//! Input: `H = H₀ + Σ_j x_j V_j` in any normal-form polynomial algebra
//! ([`Poly`] over Pauli, Majorana, CAR, CCR words or their graded tensor products).
//! Output: the anti-Hermitian generator `S = Σ S_e x^e` and `H_eff = e^S H e^{−S}`
//! truncated at total degree `order`, with `[H_eff, H₀] = 0` exactly at every order.
//!
//! Unlike pCUT (`crate::pcut`), the unperturbed spectrum need not be equidistant: `H₀`
//! may have several incommensurate rational scales (Hubbard `U`, inter-orbital `U′`,
//! Hund `J`, crystal field `Δ`). The method is a spectral one:
//!
//! 1. Each `V_j` is split into eigen-operators of `ad_{H₀}`, `[H₀, T_m] = m T_m`. The
//!    energy transfers `m` are the roots of the minimal polynomial of `ad_{H₀}` on the
//!    Krylov space of `V_j`, found exactly; the `T_m` are Lagrange projections.
//! 2. Every operator of the recursion is kept as a map `m ↦ component`. Products add
//!    energy transfers, so the homological equation `[H₀, S_e] = od(W_e)` is solved by
//!    dividing each component by its `m`, and the block-diagonal part is the `m = 0`
//!    component.
//!
//! With a symmetry group (an [`OrbitFrame`]), `H₀` is invariant and each `V_j` transforms
//! by a one-dimensional representation `χ_j` (`g·V_j = χ_j(g) V_j`). Every operator of the
//! recursion at order `x^e` then transforms by `χ^e = Π_j χ_j^{e_j}`: that is the selection
//! rule, and the recursion is written in it. Such an operator is kept only by its
//! coefficients on one representative per orbit of monomials: a *seed* `a` stands for
//! `R_χ(a) = |G|⁻¹ Σ_g χ(g)* g·a`. Since `[A, R_ψ(b)] = R_{χψ}([A, b])` when `A` transforms
//! by `χ`, a commutator multiplies the full generator by a seed and folds the product back
//! onto representatives, about `|G|` times fewer products than on full operators; every
//! monomial whose orbit cannot carry `χ^e` (its stabilizer acts on it by another phase)
//! is dropped as soon as it is produced. The coefficients of `H_eff` on representatives
//! come out directly.
//!
//! All arithmetic is exact in `ℚ(i)`. The result is checked inside the routine
//! (components reassemble `V`, `S` is anti-Hermitian, `H_eff` is Hermitian and commutes
//! with `H₀`); the tests add an independent isospectrality check against dense matrices.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt;

use smol_str::SmolStr;
use weyl_canonical::{
    BoseWord, CRational, FermiWord, Monomial, OperatorAlgebra, Poly, SpinWord, Tensor,
};
use weyl_num::Rational;
use weyl_types::Trunc;

/// Exponent vector of a monomial in the perturbation parameters.
pub type Exponent = Vec<u8>;

/// A one-dimensional representation of the group of a frame, `g ↦ χ(g)`, by element
/// index; empty for [`FullFrame`].
pub type Character = Vec<CRational>;

/// `χ ψ`, pointwise.
pub fn character_product(a: &Character, b: &Character) -> Character {
    a.iter().zip(b).map(|(x, y)| x * y).collect()
}

/// `Π_j χ_j^{e_j}`: how an operator at order `x^e` transforms.
pub fn character_at(trivial: &Character, characters: &[Character], e: &[u8]) -> Character {
    let mut out = trivial.clone();
    for (chi, k) in characters.iter().zip(e) {
        for _ in 0..*k {
            out = character_product(&out, chi);
        }
    }
    out
}

/// An operator resolved by energy transfer: `m ↦ X_m` with `[H₀, X_m] = m X_m`.
pub type Spectral<W> = BTreeMap<Rational, Poly<W>>;

/// `H = H₀ + Σ_j x_j V_j + Σ_e x^e V_e`.
#[derive(Debug, Clone)]
pub struct SwProblem<W: Monomial> {
    pub h0: Poly<W>,
    /// The perturbations with the names of their small parameters. A parameter that
    /// enters through `higher` only has the zero operator here.
    pub perturbations: Vec<(SmolStr, Poly<W>)>,
    /// The part of the perturbation of total degree two and more in the parameters, by
    /// exponent over `perturbations`: the Hamiltonian is itself a series, as the result
    /// of an earlier expansion is.
    pub higher: Vec<(Exponent, Poly<W>)>,
}

/// A resource limit read while an expansion runs: the name of the exhausted resource
/// once it is exhausted.
#[derive(Clone)]
pub struct Gauge(pub std::sync::Arc<dyn Fn() -> Option<&'static str> + Send + Sync>);

impl fmt::Debug for Gauge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Gauge")
    }
}

/// Limits of one expansion. Reaching the deadline, the gauge or the term limit ends the
/// expansion at the last order it completed, see [`SwResult::stopped`].
#[derive(Debug, Clone)]
pub struct SwOptions {
    pub deadline: Option<std::time::Instant>,
    /// Polled wherever the deadline is.
    pub gauge: Option<Gauge>,
    /// Highest total degree in the parameters that is kept.
    pub order: u32,
    /// Largest number of distinct energy transfers a perturbation may have.
    pub max_transfers: usize,
    /// Stop when a single operator component exceeds this many normal-form terms.
    pub max_terms: usize,
}

impl Default for SwOptions {
    fn default() -> Self {
        Self {
            deadline: None,
            gauge: None,
            order: 2,
            max_transfers: 256,
            max_terms: 2_000_000,
        }
    }
}

/// Why an expansion could not be carried out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SwError {
    OrderLimit(u32),
    Deadline,
    /// The resource named ran out, see [`SwOptions::gauge`].
    Exhausted(&'static str),
    /// `H₀` or a perturbation is not Hermitian.
    NotHermitian {
        what: String,
    },
    /// A perturbation commutes with nothing useful: there is no parameter to expand in.
    NoPerturbation,
    /// The energy transfers of a perturbation are not all rational, so the energy
    /// denominators leave `ℚ`.
    IrrationalSpectrum {
        parameter: SmolStr,
        degree: usize,
        rational_roots: usize,
    },
    /// The Krylov space of a perturbation under `ad_{H₀}` did not close.
    TooManyTransfers {
        parameter: SmolStr,
        limit: usize,
    },
    /// An intermediate operator outgrew [`SwOptions::max_terms`].
    Budget {
        order: u32,
        terms: usize,
    },
    /// `H₀` is not invariant under the group of the frame.
    NotInvariant {
        what: String,
    },
    /// A perturbation does not transform by a one-dimensional representation of the group
    /// of the frame.
    NotCovariant {
        what: String,
    },
    /// A built-in consistency check failed; the result must not be used.
    Internal(String),
}

impl fmt::Display for SwError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OrderLimit(order) => write!(
                f,
                "requested SW order {order} exceeds maximum supported order 200"
            ),
            Self::Deadline => write!(f, "deadline reached"),
            Self::Exhausted(resource) => write!(f, "{resource} budget reached"),
            Self::NotHermitian { what } => write!(f, "{what} is not Hermitian"),
            Self::NoPerturbation => write!(f, "no perturbation was given"),
            Self::IrrationalSpectrum {
                parameter,
                degree,
                rational_roots,
            } => write!(
                f,
                "the perturbation in `{parameter}` connects {degree} energy levels of H₀ but only {rational_roots} of the energy differences are rational; the Schrieffer–Wolff denominators would not be rational numbers"
            ),
            Self::TooManyTransfers { parameter, limit } => write!(
                f,
                "the perturbation in `{parameter}` has more than {limit} distinct energy transfers under H₀"
            ),
            Self::Budget { order, terms } => write!(
                f,
                "an operator at order {order} has {terms} terms, above the configured limit"
            ),
            Self::NotInvariant { what } => {
                write!(f, "{what} is not invariant under the symmetry group")
            }
            Self::NotCovariant { what } => write!(
                f,
                "{what} does not transform by a one-dimensional representation of the symmetry group"
            ),
            Self::Internal(msg) => write!(f, "internal consistency check failed: {msg}"),
        }
    }
}

impl std::error::Error for SwError {}

/// The outcome of a Schrieffer–Wolff expansion.
#[derive(Debug, Clone)]
pub struct SwResult<W: Monomial> {
    pub vars: Vec<SmolStr>,
    pub order: u32,
    /// `H_eff = H₀ + Σ_e h_eff[e] x^e`, `1 ≤ |e| ≤ order`. Every entry commutes with `H₀`.
    pub h_eff: BTreeMap<Exponent, Poly<W>>,
    /// `S = Σ_e generator[e] x^e`, anti-Hermitian, with no block-diagonal part.
    pub generator: BTreeMap<Exponent, Poly<W>>,
    /// The energy transfers of each perturbation, ascending.
    pub transfers: Vec<Vec<Rational>>,
    /// `H_eff` order by order on orbit representatives (`h_eff[e] = R_{χ^e}(seeds[e])`);
    /// without a group, the same as `h_eff`.
    pub seeds: BTreeMap<Exponent, Poly<W>>,
    /// `χ_j` of each perturbation, `g·V_j = χ_j(g) V_j` (empty entries without a group).
    pub characters: Vec<Character>,
    /// Order of the group the recursion ran in (1 without one).
    pub frame_order: usize,
    /// Largest number of terms of any operator the recursion stored.
    pub peak_terms: usize,
    /// The limit that ended the expansion below the requested order.
    pub stopped: Option<SwError>,
}

impl<W: Monomial> SwResult<W> {
    /// The static remainder of `H_eff`: every monomial of total degree above `order`.
    pub fn trunc(&self) -> Trunc {
        let vars: Vec<&str> = self.vars.iter().map(SmolStr::as_str).collect();
        Trunc::total_trunc(&vars, self.order + 1)
    }

    /// The sum of the terms of `H_eff` of total degree exactly `degree` (`degree ≥ 1`),
    /// with the parameters set to `values`.
    pub fn h_eff_at_degree(&self, degree: u32, values: &[Rational]) -> Poly<W> {
        assert_eq!(values.len(), self.vars.len(), "one value per parameter");
        let mut out = Poly::zero();
        for (e, op) in &self.h_eff {
            if e.iter().map(|k| u32::from(*k)).sum::<u32>() != degree {
                continue;
            }
            let mut weight = Rational::one();
            for (k, v) in e.iter().zip(values) {
                for _ in 0..*k {
                    weight = &weight * v;
                }
            }
            out += op.scale(&CRational::real(weight));
        }
        out
    }
}

/// The coordinates the recursion works in.
pub trait Frame<W: Monomial> {
    /// The order of the group (1 for full operators).
    fn order(&self) -> usize;
    /// The trivial character.
    fn trivial(&self) -> Character;
    /// `χ` with `g·op = χ(g) op` for every element, or `None` when `op` is not of that form.
    fn character_of(&self, op: &Poly<W>) -> Option<Character>;
    /// The seed of `op`, which need not transform by `chi`: the seed of `R_χ(op)`.
    fn reduce(&self, op: Poly<W>, chi: &Character) -> Result<Poly<W>, SwError>;
    /// The operator `R_χ(seed)` a seed stands for.
    fn expand(&self, seed: &Poly<W>, chi: &Character) -> Poly<W>;
}

/// Full operators, no group.
pub struct FullFrame;

impl<W: Monomial> Frame<W> for FullFrame {
    fn order(&self) -> usize {
        1
    }
    fn trivial(&self) -> Character {
        Vec::new()
    }
    fn character_of(&self, _: &Poly<W>) -> Option<Character> {
        Some(Vec::new())
    }
    fn reduce(&self, op: Poly<W>, _: &Character) -> Result<Poly<W>, SwError> {
        Ok(op)
    }
    fn expand(&self, seed: &Poly<W>, _: &Character) -> Poly<W> {
        seed.clone()
    }
}

/// `(character index, monomial) ↦ (representative, phase)`, or `None` when it projects to 0.
type CanonicalCache<W> = BTreeMap<(usize, W), Option<(W, CRational)>>;

/// A finite group of linear automorphisms that map every monomial to a multiple of a
/// monomial (signed permutations of modes, phases), given by `act(g, w) = g·w`.
///
/// Each orbit of monomials is represented by its least element `r`. A monomial `w` with
/// `h·w = μ r` satisfies `R_χ(w) = χ(h)* μ R_χ(r)`; when the stabilizer of `r` acts on it
/// by a phase other than `χ`, `R_χ(r) = 0` and the orbit carries nothing that transforms
/// by `χ`.
pub struct OrbitFrame<W: Monomial, F: Fn(usize, &W) -> Poly<W>> {
    order: usize,
    act: F,
    /// The characters met so far; the cache is keyed by their index.
    characters: RefCell<Vec<Character>>,
    canonical: RefCell<CanonicalCache<W>>,
}

impl<W: Monomial, F: Fn(usize, &W) -> Poly<W>> OrbitFrame<W, F> {
    /// `act(g, ·)` for `g < order` must be the elements of a group, `act(0, ·)` included.
    pub fn new(order: usize, act: F) -> Self {
        assert!(order >= 1, "a group has at least one element");
        Self {
            order,
            act,
            characters: RefCell::new(Vec::new()),
            canonical: RefCell::new(BTreeMap::new()),
        }
    }

    fn character_index(&self, chi: &Character) -> usize {
        let mut known = self.characters.borrow_mut();
        if let Some(i) = known.iter().position(|c| c == chi) {
            return i;
        }
        known.push(chi.clone());
        known.len() - 1
    }

    fn act_on(&self, g: usize, op: &Poly<W>) -> Poly<W> {
        let mut terms = Vec::with_capacity(op.n_terms());
        for (w, c) in op.terms() {
            for (image, d) in (self.act)(g, w).terms() {
                terms.push((image.clone(), c * d));
            }
        }
        Poly::from_terms(terms)
    }

    /// `(r, μ)` with `R_χ(w) = μ R_χ(r)`, or `None` when `R_χ(w) = 0`.
    fn canonical(&self, w: &W, chi: &Character) -> Result<Option<(W, CRational)>, SwError> {
        let key = (self.character_index(chi), w.clone());
        if let Some(hit) = self.canonical.borrow().get(&key) {
            return Ok(hit.clone());
        }
        let mut images = Vec::with_capacity(self.order);
        for (g, chi_g) in chi.iter().enumerate().take(self.order) {
            let image = (self.act)(g, w);
            let mut terms = image.terms();
            let (Some((word, c)), None) = (terms.next(), terms.next()) else {
                return Err(SwError::Internal(
                    "a group element does not map a monomial to a monomial".into(),
                ));
            };
            images.push((word.clone(), &chi_g.conj() * c));
        }
        let rep = images
            .iter()
            .map(|(word, _)| word)
            .min()
            .expect("order ≥ 1")
            .clone();
        let mut phases = images
            .iter()
            .filter(|(word, _)| *word == rep)
            .map(|(_, c)| c);
        let first = phases.next().expect("the least image occurs").clone();
        let out = phases.all(|c| *c == first).then_some((rep, first));
        self.canonical.borrow_mut().insert(key, out.clone());
        Ok(out)
    }
}

impl<W: Monomial, F: Fn(usize, &W) -> Poly<W>> Frame<W> for OrbitFrame<W, F> {
    fn order(&self) -> usize {
        self.order
    }

    fn trivial(&self) -> Character {
        vec![CRational::one(); self.order]
    }

    fn character_of(&self, op: &Poly<W>) -> Option<Character> {
        let Some((w0, c0)) = op.terms().next() else {
            return Some(self.trivial());
        };
        let inv = c0.inv()?;
        (0..self.order)
            .map(|g| {
                let image = self.act_on(g, op);
                let chi = &image.coeff(w0) * &inv;
                (image == op.scale(&chi)).then_some(chi)
            })
            .collect()
    }

    fn reduce(&self, op: Poly<W>, chi: &Character) -> Result<Poly<W>, SwError> {
        let mut terms = Vec::with_capacity(op.n_terms());
        for (w, c) in op.terms() {
            if let Some((rep, mu)) = self.canonical(w, chi)? {
                terms.push((rep, c * &mu));
            }
        }
        Ok(Poly::from_terms(terms))
    }

    fn expand(&self, seed: &Poly<W>, chi: &Character) -> Poly<W> {
        let weight = CRational::real(Rational::new_i64(1, self.order as i64).expect("order ≥ 1"));
        let mut terms = Vec::with_capacity(seed.n_terms() * self.order);
        for (w, c) in seed.terms() {
            let c = c * &weight;
            for (g, chi_g) in chi.iter().enumerate().take(self.order) {
                let c = &c * &chi_g.conj();
                for (image, d) in (self.act)(g, w).terms() {
                    terms.push((image.clone(), &c * d));
                }
            }
        }
        Poly::from_terms(terms)
    }
}

/// Threshold on `a.n_terms() * b.n_terms()` above which a commutator is split across
/// worker threads. Chunks are reduced in fixed index order so results are bit-identical
/// to single-threaded evaluation regardless of thread count.
const PARALLEL_COMM_WORK: usize = 16_384;

fn parallel_commutator<W: Monomial>(a: &Poly<W>, b: &Poly<W>) -> Poly<W> {
    let (na, nb) = (a.n_terms(), b.n_terms());
    if na == 0 || nb == 0 {
        return Poly::zero();
    }
    if na.saturating_mul(nb) < PARALLEL_COMM_WORK {
        return a.commutator(b);
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(8);
    if workers <= 1 {
        return a.commutator(b);
    }
    // Split the larger polynomial across threads so each chunk has roughly equal work.
    if na >= nb {
        let terms: Vec<(W, CRational)> = a.terms().map(|(w, c)| (w.clone(), c.clone())).collect();
        let chunk_size = terms.len().div_ceil(workers);
        let parts: Vec<Poly<W>> = std::thread::scope(|scope| {
            let handles: Vec<_> = terms
                .chunks(chunk_size)
                .map(|chunk| {
                    scope.spawn(move || {
                        let sub = Poly::from_terms(chunk.iter().cloned());
                        sub.commutator(b)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("commutator worker panicked"))
                .collect()
        });
        let mut total = Poly::zero();
        for part in parts {
            total += part;
        }
        total
    } else {
        let terms: Vec<(W, CRational)> = b.terms().map(|(w, c)| (w.clone(), c.clone())).collect();
        let chunk_size = terms.len().div_ceil(workers);
        let parts: Vec<Poly<W>> = std::thread::scope(|scope| {
            let handles: Vec<_> = terms
                .chunks(chunk_size)
                .map(|chunk| {
                    scope.spawn(move || {
                        let sub = Poly::from_terms(chunk.iter().cloned());
                        a.commutator(&sub)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("commutator worker panicked"))
                .collect()
        });
        let mut total = Poly::zero();
        for part in parts {
            total += part;
        }
        total
    }
}

fn flatten<W: Monomial>(x: &Spectral<W>) -> Poly<W> {
    x.values().fold(Poly::zero(), |mut acc, op| {
        acc += op;
        acc
    })
}

/// Split `v`, a seed transforming by `chi`, into eigen-operators of `ad_{h0}`:
/// `v = Σ_m T_m`, `[h0, T_m] = m T_m`. `ad_{H₀}` acts on seeds since `H₀` is invariant. `budget` is the order being solved and the largest number of terms
/// a Krylov vector may have; `halted` is the limit that has been reached, if any.
#[allow(clippy::too_many_arguments)]
fn decompose_in<W: Monomial, Fr: Frame<W>>(
    frame: &Fr,
    chi: &Character,
    h0: &Poly<W>,
    v: &Poly<W>,
    parameter: &SmolStr,
    max_transfers: usize,
    budget: (u32, usize),
    halted: &dyn Fn() -> Option<SwError>,
) -> Result<Spectral<W>, SwError> {
    let ad = |x: &Poly<W>| frame.reduce(parallel_commutator(h0, x), chi);
    if v.is_zero() {
        return Ok(Spectral::new());
    }
    // Krylov vectors v_k = ad^k v, and an echelon basis of their span in which each
    // reduced vector remembers its expansion in the v_k.
    let mut krylov: Vec<Poly<W>> = vec![v.clone()];
    let mut echelon: Vec<(W, Poly<W>, Vec<CRational>)> = Vec::new();
    let minimal: Vec<CRational> = loop {
        if let Some(limit) = halted() {
            return Err(limit);
        }
        let k = krylov.len() - 1;
        let mut rest = krylov[k].clone();
        let mut combo = vec![CRational::zero(); k + 1];
        combo[k] = CRational::one();
        for (pivot, reduced, expansion) in &echelon {
            let c = rest.coeff(pivot);
            if c.is_zero() {
                continue;
            }
            rest = rest.sub(&reduced.scale(&c));
            for (slot, e) in combo.iter_mut().zip(expansion) {
                *slot = &*slot - &(&c * e);
            }
        }
        let Some((pivot, lead)) = rest.terms().next().map(|(w, c)| (w.clone(), c.clone())) else {
            // v_k is a combination of the earlier ones: Σ_j combo[j] v_j = 0, monic.
            break combo;
        };
        if krylov.len() > max_transfers {
            return Err(SwError::TooManyTransfers {
                parameter: parameter.clone(),
                limit: max_transfers,
            });
        }
        let inv = lead.inv().expect("a stored coefficient is nonzero");
        let expansion = combo.iter().map(|c| c * &inv).collect();
        echelon.push((pivot, rest.scale(&inv), expansion));
        let next = ad(&krylov[k])?;
        if next.n_terms() > budget.1 {
            return Err(SwError::Budget {
                order: budget.0,
                terms: next.n_terms(),
            });
        }
        krylov.push(next);
    };

    let degree = minimal.len() - 1;
    let irrational = |found: usize| SwError::IrrationalSpectrum {
        parameter: parameter.clone(),
        degree,
        rational_roots: found,
    };
    let Some(coeffs) = minimal
        .iter()
        .map(|c| c.as_real().cloned())
        .collect::<Option<Vec<Rational>>>()
    else {
        return Err(irrational(0));
    };
    let roots = rational_roots(&coeffs, h0).map_err(SwError::Internal)?;
    if roots.len() != degree {
        return Err(irrational(roots.len()));
    }

    // Lagrange projection onto each root: T_i = Π_{k≠i} (ad − m_k)/(m_i − m_k) v.
    let mut out = Spectral::new();
    for (i, m) in roots.iter().enumerate() {
        let mut numer = vec![Rational::one()];
        let mut denom = Rational::one();
        for (k, other) in roots.iter().enumerate() {
            if k == i {
                continue;
            }
            // numer ← numer · (λ − other)
            let mut next = vec![Rational::zero(); numer.len() + 1];
            for (j, c) in numer.iter().enumerate() {
                next[j + 1] = &next[j + 1] + c;
                next[j] = &next[j] - &(c * other);
            }
            numer = next;
            denom = &denom * &(m - other);
        }
        let mut component = Poly::zero();
        for (c, vk) in numer.iter().zip(&krylov) {
            component += vk.scale(&CRational::real(c / &denom));
        }
        if ad(&component)? != component.scale(&CRational::real(m.clone())) {
            return Err(SwError::Internal(format!(
                "the component of `{parameter}` at energy transfer {m} is not an eigen-operator"
            )));
        }
        out.insert(m.clone(), component);
    }
    if flatten(&out) != *v {
        return Err(SwError::Internal(format!(
            "the spectral components of `{parameter}` do not sum to the perturbation"
        )));
    }
    Ok(out)
}

/// All distinct rational roots of the monic polynomial `Σ_k coeffs[k] λ^k`.
///
/// Clears denominators to a primitive integer polynomial, strips `λ = 0`, solves degree 1
/// and degree 2 exactly (scale-invariant), and uses the Rational Root Theorem with exact
/// synthetic-division deflation for higher degrees. Returns `Err` only if an unfactorable
/// high-degree polynomial exceeds the computational search limit, so callers never confuse
/// a resource cutoff with a proven irrational spectrum.
fn rational_roots<W: Monomial>(coeffs: &[Rational], h0: &Poly<W>) -> Result<Vec<Rational>, String> {
    use num_bigint::{BigInt, BigUint, Sign};
    use num_integer::Integer;
    use num_traits::{One, Signed, ToPrimitive, Zero};

    let degree = coeffs.len().saturating_sub(1);
    if degree == 0 {
        return Ok(Vec::new());
    }

    // Clear denominators to obtain a primitive integer polynomial Σ a[k] λ^k with a[d] > 0.
    let mut lcm_den = BigUint::one();
    for c in coeffs {
        lcm_den = lcm_den.lcm(c.denom());
    }
    let mut a: Vec<BigInt> = coeffs
        .iter()
        .map(|c| {
            let scale = BigInt::from(&lcm_den / c.denom());
            c.numer() * scale
        })
        .collect();
    normalize_int_poly(&mut a);

    let mut roots: Vec<Rational> = Vec::new();
    let push_root = |roots: &mut Vec<Rational>, r: Rational| {
        if !roots.contains(&r) {
            roots.push(r);
        }
    };

    // Strip all λ = 0 factors first.
    while a.len() > 1 && a[0].is_zero() {
        push_root(&mut roots, Rational::zero());
        a.remove(0);
    }

    // Repeatedly solve or deflate until degree 0 or no rational roots remain.
    while a.len() > 1 {
        let deg = a.len() - 1;
        if deg == 1 {
            if let Ok(r) = Rational::new(-a[0].clone(), a[1].clone()) {
                push_root(&mut roots, r);
            }
            return Ok(roots);
        }
        if deg == 2 {
            // Exact discriminant Δ = b² − 4ac.
            let disc = &a[1] * &a[1] - BigInt::from(4) * &a[2] * &a[0];
            if !disc.is_negative() {
                let s = disc.sqrt();
                if &s * &s == disc {
                    let two_a = BigInt::from(2) * &a[2];
                    if let Ok(r1) = Rational::new(-&a[1] + &s, two_a.clone()) {
                        push_root(&mut roots, r1);
                    }
                    if let Ok(r2) = Rational::new(-&a[1] - &s, two_a) {
                        push_root(&mut roots, r2);
                    }
                }
            }
            return Ok(roots);
        }

        // Degree >= 3: Rational Root Theorem (p | a[0], q | a[deg], gcd(p, q) = 1).
        let p_divs = positive_divisors(a[0].magnitude(), 4096);
        let q_divs = positive_divisors(a[deg].magnitude(), 512);
        if let (Some(ps), Some(qs)) = (p_divs, q_divs) {
            let mut found = None;
            'search: for q in &qs {
                for p in &ps {
                    if !p.gcd(q).is_one() {
                        continue;
                    }
                    for sign in [Sign::Plus, Sign::Minus] {
                        let p_int = BigInt::from_biguint(sign, p.clone());
                        let q_int = BigInt::from(q.clone());
                        if eval_homog(&a, &p_int, &q_int).is_zero() {
                            found = Some((p_int, q_int));
                            break 'search;
                        }
                    }
                }
            }
            let Some((p_int, q_int)) = found else {
                // Rational Root Theorem was exhaustive: no further rational roots exist.
                return Ok(roots);
            };
            if let Ok(r) = Rational::new(p_int.clone(), q_int.clone()) {
                push_root(&mut roots, r);
            }
            a = deflate_int_poly(&a, &p_int, &q_int);
            normalize_int_poly(&mut a);
            continue;
        }

        // Fallback when |a[0]| or |a[deg]| has too many or unfactorable divisors:
        // bounded grid search on the H₀ denominator lattice, returning a resource error
        // if the bound is exceeded so we never misclassify it as IrrationalSpectrum.
        let mut denominator = BigInt::one();
        for (_, c) in h0.terms() {
            for part in [&c.re, &c.im] {
                denominator = denominator.lcm(&BigInt::from(part.denom().clone()));
            }
        }
        let deg_f = deg;
        let bound = (1..=deg_f)
            .map(|k| {
                Rational::new(a[deg_f - k].clone(), a[deg_f].clone())
                    .map(|r| r.abs().to_f64().powf(1.0 / k as f64))
                    .unwrap_or(f64::INFINITY)
            })
            .fold(0.0f64, f64::max)
            * 2.0
            + 1.0;
        let mut found_in_grid = None;
        let mut exceeded = false;
        'grid: for multiple in [1u32, 2, 3, 4, 6, 12] {
            let grid = &denominator * BigInt::from(multiple);
            let Some(grid_f) = grid.to_f64() else {
                exceeded = true;
                break;
            };
            let reach = (bound * grid_f).ceil();
            if !reach.is_finite() || reach > 4.0e6 {
                exceeded = true;
                break;
            }
            for n in -(reach as i64)..=reach as i64 {
                if n == 0 {
                    continue;
                }
                let Ok(cand) = Rational::new(BigInt::from(n), grid.clone()) else {
                    continue;
                };
                let p_int = cand.numer().clone();
                let q_int = BigInt::from(cand.denom().clone());
                if eval_homog(&a, &p_int, &q_int).is_zero() {
                    found_in_grid = Some((p_int, q_int));
                    break 'grid;
                }
            }
        }
        if let Some((p_int, q_int)) = found_in_grid {
            if let Ok(r) = Rational::new(p_int.clone(), q_int.clone()) {
                push_root(&mut roots, r);
            }
            a = deflate_int_poly(&a, &p_int, &q_int);
            normalize_int_poly(&mut a);
            continue;
        }
        if exceeded {
            return Err(format!(
                "rational root search exceeded divisor and grid bounds for degree-{deg} minimal polynomial"
            ));
        }
        return Ok(roots);
    }

    Ok(roots)
}

fn normalize_int_poly(a: &mut Vec<num_bigint::BigInt>) {
    use num_integer::Integer;
    use num_traits::{Signed, Zero};
    while a.len() > 1 && a.last().is_some_and(Zero::is_zero) {
        a.pop();
    }
    let mut g = num_bigint::BigInt::zero();
    for c in a.iter() {
        g = g.gcd(&c.abs());
    }
    if !g.is_zero() && g != num_bigint::BigInt::from(1) {
        for c in a.iter_mut() {
            *c = &*c / &g;
        }
    }
    if a.last().is_some_and(Signed::is_negative) {
        for c in a.iter_mut() {
            *c = -&*c;
        }
    }
}

/// Evaluate `q^d · P(p/q) = Σ_{k=0}^d a[k] p^k q^{d-k}` exactly in `BigInt`.
fn eval_homog(
    a: &[num_bigint::BigInt],
    p: &num_bigint::BigInt,
    q: &num_bigint::BigInt,
) -> num_bigint::BigInt {
    use num_traits::One;
    let mut acc = a.last().cloned().unwrap_or_default();
    let mut q_pow = num_bigint::BigInt::one();
    for c in a.iter().rev().skip(1) {
        q_pow *= q;
        acc = acc * p + c * &q_pow;
    }
    acc
}

/// Exact division of primitive integer polynomial `a` by `(q λ - p)` (assuming `P(p/q) = 0`).
fn deflate_int_poly(
    a: &[num_bigint::BigInt],
    p: &num_bigint::BigInt,
    q: &num_bigint::BigInt,
) -> Vec<num_bigint::BigInt> {
    let d = a.len() - 1;
    let mut out = vec![num_bigint::BigInt::from(0); d];
    let mut rem = a[d].clone();
    for k in (0..d).rev() {
        let coeff = &rem / q;
        out[k] = coeff.clone();
        rem = &a[k] + &coeff * p;
    }
    out
}

/// All positive divisors of `n > 0` if `n` factors completely by trial division up to 10_000
/// (plus at most one remaining prime cofactor) and has at most `max_divisors` divisors.
fn positive_divisors(
    n: &num_bigint::BigUint,
    max_divisors: usize,
) -> Option<Vec<num_bigint::BigUint>> {
    use num_bigint::BigUint;
    use num_integer::Integer;
    use num_traits::{One, Zero};

    if n.is_zero() {
        return None;
    }
    let mut rem = n.clone();
    let mut factors: Vec<(BigUint, u32)> = Vec::new();

    // Factor out 2 first.
    let mut exp2 = 0u32;
    while rem.is_even() {
        rem >>= 1;
        exp2 += 1;
    }
    if exp2 > 0 {
        factors.push((BigUint::from(2u32), exp2));
    }

    // Trial division by odd integers up to 10_000.
    let mut d = 3u32;
    while d <= 10_000 && !rem.is_one() {
        let d_big = BigUint::from(d);
        if &d_big * &d_big > rem {
            break;
        }
        let mut e = 0u32;
        while (&rem % d).is_zero() {
            rem /= d;
            e += 1;
        }
        if e > 0 {
            factors.push((d_big, e));
        }
        d += 2;
    }

    // If a cofactor exceeds 10_000^2, we cannot assume it is prime without factoring.
    if !rem.is_one() {
        if rem > BigUint::from(100_000_000u64) {
            return None;
        }
        factors.push((rem, 1));
    }

    let mut total = 1usize;
    for &(_, e) in &factors {
        total = total.checked_mul((e as usize) + 1)?;
        if total > max_divisors {
            return None;
        }
    }
    let mut divs = vec![BigUint::one()];
    for (p, e) in factors {
        let base_len = divs.len();
        let mut p_pow = BigUint::one();
        for _ in 0..e {
            p_pow *= &p;
            for i in 0..base_len {
                divs.push(&divs[i] * &p_pow);
            }
        }
    }
    Some(divs)
}

fn degree_of(e: &[u8]) -> u32 {
    e.iter().map(|k| u32::from(*k)).sum()
}

/// All exponent vectors of `n_vars` variables with total degree `degree`.
fn exponents(n_vars: usize, degree: u32) -> Vec<Exponent> {
    fn rec(slot: usize, left: u32, current: &mut Exponent, out: &mut Vec<Exponent>) {
        if slot + 1 == current.len() {
            current[slot] = left as u8;
            out.push(current.clone());
            return;
        }
        for k in 0..=left {
            current[slot] = k as u8;
            rec(slot + 1, left - k, current, out);
        }
    }
    let mut out = Vec::new();
    if n_vars > 0 {
        rec(0, degree, &mut vec![0; n_vars], &mut out);
    }
    out
}

/// `e − a` if `a ≤ e` componentwise.
fn exponent_sub(e: &[u8], a: &[u8]) -> Option<Exponent> {
    e.iter().zip(a).map(|(x, y)| x.checked_sub(*y)).collect()
}

/// Carry out the Schrieffer–Wolff expansion of `problem` to `opts.order`.
pub fn schrieffer_wolff<W: Monomial>(
    problem: &SwProblem<W>,
    opts: &SwOptions,
) -> Result<SwResult<W>, SwError> {
    schrieffer_wolff_in(&FullFrame, problem, opts)
}

type MixedWord = Tensor<FermiWord, Tensor<BoseWord, SpinWord>>;

/// [`schrieffer_wolff`] on fermion words. Not generic: the recursion is compiled here, at
/// this crate's optimization level, whatever the level of the caller.
pub fn schrieffer_wolff_fermi(
    problem: &SwProblem<FermiWord>,
    opts: &SwOptions,
) -> Result<SwResult<FermiWord>, SwError> {
    schrieffer_wolff_in(&FullFrame, problem, opts)
}

/// [`schrieffer_wolff`] on words of fermions, bosons and spins. Not generic, for the
/// reason given at [`schrieffer_wolff_fermi`].
pub fn schrieffer_wolff_mixed(
    problem: &SwProblem<MixedWord>,
    opts: &SwOptions,
) -> Result<SwResult<MixedWord>, SwError> {
    schrieffer_wolff_in(&FullFrame, problem, opts)
}

fn limit_reached(opts: &SwOptions) -> Option<SwError> {
    if opts
        .deadline
        .is_some_and(|d| std::time::Instant::now() >= d)
    {
        return Some(SwError::Deadline);
    }
    let gauge = opts.gauge.as_ref()?;
    (gauge.0)().map(SwError::Exhausted)
}

/// An observable in the frame of the effective Hamiltonian.
#[derive(Debug, Clone)]
pub struct Transformed<W: Monomial> {
    /// The highest total degree that completed.
    pub order: u32,
    /// `e^S O e^{−S} = Σ_e series[e] x^e`, `|e| ≤ order`.
    pub series: BTreeMap<Exponent, Poly<W>>,
    /// The limit that ended the series below the order of the generator.
    pub stopped: Option<SwError>,
}

/// `e^S O e^{−S} = Σ_k ad_S^k(O)/k!` through total degree `order`, for the generator
/// `S = Σ_e S_e x^e` of an expansion in `n_vars` parameters: the observable `O` in the
/// frame in which the Hamiltonian is `H_eff`. The series is built degree by degree under
/// the deadline, the gauge and the term limit of `opts`, and ends at the last degree that
/// completed.
fn transformed<W: Monomial>(
    generator: &BTreeMap<Exponent, Poly<W>>,
    observable: &Poly<W>,
    n_vars: usize,
    order: u32,
    opts: &SwOptions,
) -> Transformed<W> {
    let zero: Exponent = vec![0; n_vars];
    let mut nested: Vec<BTreeMap<Exponent, Poly<W>>> = vec![BTreeMap::new(); order as usize + 1];
    nested[0].insert(zero.clone(), observable.clone());
    let mut series = BTreeMap::from([(zero, observable.clone())]);
    let mut weights = vec![Rational::one()];
    for k in 1..=order {
        let last = &weights[k as usize - 1];
        weights.push(
            last * &Rational::from_i64(i64::from(k))
                .inv()
                .expect("k is nonzero"),
        );
    }
    let mut reached = 0;
    let mut stopped = None;
    'degrees: for n in 1..=order {
        let mut fresh: Vec<BTreeMap<Exponent, Poly<W>>> = Vec::new();
        for k in 1..=n {
            let mut level: BTreeMap<Exponent, Poly<W>> = BTreeMap::new();
            for (a, s_a) in generator {
                let step = degree_of(a);
                if step == 0 || step > n {
                    continue;
                }
                for (b, prev) in &nested[k as usize - 1] {
                    if degree_of(b) != n - step {
                        continue;
                    }
                    if let Some(limit) = limit_reached(opts) {
                        stopped = Some(limit);
                        break 'degrees;
                    }
                    let e: Exponent = a.iter().zip(b).map(|(x, y)| x + y).collect();
                    let entry = level.entry(e).or_insert_with(Poly::zero);
                    *entry += parallel_commutator(s_a, prev);
                    if entry.n_terms() > opts.max_terms {
                        stopped = Some(SwError::Budget {
                            order: n,
                            terms: entry.n_terms(),
                        });
                        break 'degrees;
                    }
                }
            }
            level.retain(|_, op| !op.is_zero());
            fresh.push(level);
        }
        for (k, level) in fresh.into_iter().enumerate() {
            let weight = CRational::real(weights[k + 1].clone());
            for (e, op) in level {
                *series.entry(e.clone()).or_insert_with(Poly::zero) += op.scale(&weight);
                nested[k + 1].insert(e, op);
            }
        }
        reached = n;
    }
    series.retain(|e, op| degree_of(e) <= reached && !op.is_zero());
    Transformed {
        order: reached,
        series,
        stopped,
    }
}

/// [`transformed`] on fermion words; not generic, as [`schrieffer_wolff_fermi`].
pub fn transformed_fermi(
    generator: &BTreeMap<Exponent, Poly<FermiWord>>,
    observable: &Poly<FermiWord>,
    n_vars: usize,
    order: u32,
    opts: &SwOptions,
) -> Transformed<FermiWord> {
    transformed(generator, observable, n_vars, order, opts)
}

/// [`transformed`] on words of fermions, bosons and spins.
pub fn transformed_mixed(
    generator: &BTreeMap<Exponent, Poly<MixedWord>>,
    observable: &Poly<MixedWord>,
    n_vars: usize,
    order: u32,
    opts: &SwOptions,
) -> Transformed<MixedWord> {
    transformed(generator, observable, n_vars, order, opts)
}

/// The expansion with every operator kept as a seed in `frame`. `H₀` must be invariant
/// under its group ([`SwError::NotInvariant`] otherwise) and every perturbation must
/// transform by a one-dimensional representation ([`SwError::NotCovariant`]). The returned
/// `h_eff` and `generator` are full operators.
pub fn schrieffer_wolff_in<W: Monomial, Fr: Frame<W>>(
    frame: &Fr,
    problem: &SwProblem<W>,
    opts: &SwOptions,
) -> Result<SwResult<W>, SwError> {
    if opts.order > 200 {
        return Err(SwError::OrderLimit(opts.order));
    }
    if !problem.h0.is_hermitian() {
        return Err(SwError::NotHermitian {
            what: "H₀".into()
        });
    }
    if problem.perturbations.is_empty() {
        return Err(SwError::NoPerturbation);
    }
    let trivial = frame.trivial();
    if frame.character_of(&problem.h0).as_ref() != Some(&trivial) {
        return Err(SwError::NotInvariant {
            what: "H₀".into()
        });
    }
    let n_vars = problem.perturbations.len();
    let mut v: BTreeMap<Exponent, Poly<W>> = BTreeMap::new();
    let mut names: BTreeMap<Exponent, SmolStr> = BTreeMap::new();
    let mut characters = Vec::with_capacity(n_vars);
    for (j, (name, op)) in problem.perturbations.iter().enumerate() {
        let what = format!("the perturbation in `{name}`");
        if !op.is_hermitian() {
            return Err(SwError::NotHermitian { what });
        }
        let Some(chi) = frame.character_of(op) else {
            return Err(SwError::NotCovariant { what });
        };
        let seed = frame.reduce(op.clone(), &chi)?;
        if frame.expand(&seed, &chi) != *op {
            return Err(SwError::Internal(format!(
                "the seed of {what} does not reassemble it"
            )));
        }
        characters.push(chi);
        let mut e = vec![0u8; n_vars];
        e[j] = 1;
        names.insert(e.clone(), name.clone());
        v.insert(e, seed);
    }
    let grade = |e: &[u8]| character_at(&trivial, &characters, e);
    for (e, op) in &problem.higher {
        if e.len() != n_vars || degree_of(e) < 2 {
            return Err(SwError::Internal(
                "a higher-order perturbation is not of degree two or more in the parameters".into(),
            ));
        }
        let what = "a higher-order term of the perturbation".to_string();
        if !op.is_hermitian() {
            return Err(SwError::NotHermitian { what });
        }
        let chi = grade(e);
        let seed = frame.reduce(op.clone(), &chi)?;
        if frame.expand(&seed, &chi) != *op {
            return Err(SwError::NotCovariant { what });
        }
        *v.entry(e.clone()).or_insert_with(Poly::zero) += seed;
    }

    let zero = Rational::zero();
    // Seeds throughout: s[e] the generator, c[k][e] the order-e part of ad_S^k (H₀ + V),
    // k ≥ 1, w the right-hand side. `s_full` holds R(s[e]), the left factor of every
    // commutator. Only W_e is resolved by energy transfer, which is all the homological
    // equation needs.
    let mut s: BTreeMap<Exponent, Poly<W>> = BTreeMap::new();
    let mut s_full: BTreeMap<Exponent, Poly<W>> = BTreeMap::new();
    let mut c: Vec<BTreeMap<Exponent, Poly<W>>> = vec![BTreeMap::new(); opts.order as usize + 1];
    let mut h_eff: BTreeMap<Exponent, Poly<W>> = BTreeMap::new();
    let mut transfers = vec![Vec::new(); n_vars];
    let mut peak = 0usize;
    let mut track = |order: u32, op: &Poly<W>| {
        peak = peak.max(op.n_terms());
        (op.n_terms() > opts.max_terms).then(|| SwError::Budget {
            order,
            terms: op.n_terms(),
        })
    };

    let halted = || limit_reached(opts);
    let mut stopped = None;
    let mut order = 0;
    'degrees: for n in 1..=opts.order {
        if let Some(limit) = halted() {
            stopped = Some(limit);
            break;
        }
        let mut solved: Vec<(Exponent, Poly<W>, Poly<W>, Character)> = Vec::new();
        let mut nested: Vec<(usize, Exponent, Poly<W>)> = Vec::new();
        for e in exponents(n_vars, n) {
            if let Some(limit) = halted() {
                stopped = Some(limit);
                break 'degrees;
            }
            // Everything at order x^e transforms by χ^e.
            let chi = grade(&e);
            // ad_S (V) without the unknown S_e, which only enters through [S_e, H₀].
            let mut c1 = Poly::zero();
            for (a, s_a) in &s_full {
                if let Some(b) = exponent_sub(&e, a)
                    && let Some(v_b) = v.get(&b)
                {
                    c1 += parallel_commutator(s_a, v_b);
                }
            }
            let c1 = frame.reduce(c1, &chi)?;
            let mut w = c1.clone();
            if let Some(v_e) = v.get(&e) {
                w += v_e;
            }
            let mut factorial = Rational::one();
            for k in 2..=n as usize {
                if let Some(limit) = halted() {
                    stopped = Some(limit);
                    break 'degrees;
                }
                factorial = &factorial * &Rational::from_i64(k as i64);
                let mut ck = Poly::zero();
                for (a, s_a) in &s_full {
                    if let Some(b) = exponent_sub(&e, a)
                        && let Some(prev) = c[k - 1].get(&b)
                    {
                        ck += parallel_commutator(s_a, prev);
                    }
                }
                let ck = frame.reduce(ck, &chi)?;
                let weight = CRational::real(factorial.inv().expect("k! is nonzero"));
                w += ck.scale(&weight);
                if let Some(limit) = track(n, &ck) {
                    stopped = Some(limit);
                    break 'degrees;
                }
                nested.push((k, e.clone(), ck));
            }
            if let Some(limit) = track(n, &w) {
                stopped = Some(limit);
                break 'degrees;
            }
            solved.push((e, w, c1, chi));
        }
        for (k, e, ck) in nested {
            if !ck.is_zero() {
                c[k].insert(e, ck);
            }
        }
        // Solve [H₀, S_e] = od(W_e) for every exponent of this degree, then publish.
        for (e, w, c1, chi) in solved {
            if let Some(limit) = halted() {
                stopped = Some(limit);
                break 'degrees;
            }
            let label = names.get(&e).cloned().unwrap_or_else(|| {
                let parts: Vec<String> = problem
                    .perturbations
                    .iter()
                    .zip(&e)
                    .filter(|(_, k)| **k > 0)
                    .map(|((name, _), k)| format!("{name}^{k}"))
                    .collect();
                SmolStr::new(parts.join("·"))
            });
            let parts = match decompose_in(
                frame,
                &chi,
                &problem.h0,
                &w,
                &label,
                opts.max_transfers,
                (n, opts.max_terms),
                &halted,
            ) {
                Err(
                    limit @ (SwError::Deadline | SwError::Exhausted(_) | SwError::Budget { .. }),
                ) => {
                    stopped = Some(limit);
                    break 'degrees;
                }
                result => result?,
            };
            if n == 1
                && let Some(j) = e.iter().position(|k| *k == 1)
            {
                transfers[j] = parts.keys().cloned().collect();
            }
            let mut s_e = Poly::zero();
            let mut off_diagonal = Poly::zero();
            for (m, op) in &parts {
                if *m == zero {
                    h_eff.insert(e.clone(), op.clone());
                } else {
                    let inv = CRational::real(m.inv().expect("a nonzero energy transfer"));
                    s_e += op.scale(&inv);
                    off_diagonal += op;
                }
            }
            // [S_e, H₀] = −Σ_m m (S_e)_m = −od(W_e).
            let c1 = c1.sub(&off_diagonal);
            if !c1.is_zero() {
                c[1].insert(e.clone(), c1);
            }
            if !s_e.is_zero() {
                let full = frame.expand(&s_e, &chi);
                if let Some(limit) = track(n, &full) {
                    stopped = Some(limit);
                    break 'degrees;
                }
                s_full.insert(e.clone(), full);
                s.insert(e, s_e);
            }
        }
        order = n;
    }
    if let Some(limit) = &stopped {
        if order == 0 {
            return Err(limit.clone());
        }
        s_full.retain(|e, _| degree_of(e) <= order);
        h_eff.retain(|e, _| degree_of(e) <= order);
    }

    let generator = s_full;
    for (e, op) in &generator {
        if !op.is_anti_hermitian() {
            return Err(SwError::Internal(format!(
                "the generator at order {} is not anti-Hermitian",
                degree_of(e)
            )));
        }
    }
    let seeds = h_eff;
    let h_eff: BTreeMap<Exponent, Poly<W>> = seeds
        .iter()
        .map(|(e, seed)| (e.clone(), frame.expand(seed, &grade(e))))
        .collect();
    for (e, op) in &h_eff {
        if !op.is_hermitian() || !op.commutes_with(&problem.h0) {
            return Err(SwError::Internal(format!(
                "the effective Hamiltonian at order {} is not a Hermitian block-diagonal operator",
                degree_of(e)
            )));
        }
    }
    Ok(SwResult {
        vars: problem
            .perturbations
            .iter()
            .map(|(n, _)| n.clone())
            .collect(),
        order,
        h_eff,
        generator,
        transfers,
        seeds,
        characters,
        frame_order: frame.order(),
        peak_terms: peak,
        stopped,
    })
}

#[cfg(test)]
mod tests {
    use weyl_canonical::{BosePoly, FermiPoly, PauliAxis, PauliPoly};

    use super::*;

    type Mat = Vec<Vec<CRational>>;

    fn q(n: i64, d: i64) -> Rational {
        Rational::new_i64(n, d).unwrap()
    }

    fn real(n: i64, d: i64) -> CRational {
        CRational::real(q(n, d))
    }

    /// The matrix of `op` on the span of the Fock states `states`, which it must preserve.
    fn sector_matrix(op: &FermiPoly, states: &[u64]) -> Mat {
        let mut m = vec![vec![CRational::zero(); states.len()]; states.len()];
        for (col, s) in states.iter().enumerate() {
            let mut images: BTreeMap<u64, CRational> = BTreeMap::new();
            for (image, amp) in op.apply(*s) {
                let slot = images.entry(image).or_default();
                *slot = &*slot + &amp;
            }
            for (image, amp) in images {
                if amp.is_zero() {
                    continue;
                }
                let row = states
                    .iter()
                    .position(|x| *x == image)
                    .expect("the operator leaves the sector");
                m[row][col] = amp;
            }
        }
        m
    }

    /// Matrices with entries polynomial in one parameter, truncated above `order`.
    fn series_mul(a: &[Mat], b: &[Mat], order: usize) -> Vec<Mat> {
        let n = a[0].len();
        let mut out = vec![vec![vec![CRational::zero(); n]; n]; order + 1];
        for (i, x) in a.iter().enumerate() {
            for (j, y) in b.iter().enumerate() {
                if i + j > order {
                    continue;
                }
                for r in 0..n {
                    for k in 0..n {
                        if x[r][k].is_zero() {
                            continue;
                        }
                        for c in 0..n {
                            if !y[k][c].is_zero() {
                                out[i + j][r][c] = &out[i + j][r][c] + &(&x[r][k] * &y[k][c]);
                            }
                        }
                    }
                }
            }
        }
        out
    }

    fn series_trace(a: &[Mat]) -> Vec<CRational> {
        a.iter()
            .map(|m| (0..m.len()).fold(CRational::zero(), |acc, i| &acc + &m[i][i]))
            .collect()
    }

    /// `H_eff` is unitarily equivalent to `H` as a formal series: along the ray
    /// `x_j = values[j]·t`, `Tr H(t)^k = Tr H_eff(t)^k` through `t^order` for every `k`.
    fn assert_isospectral(
        problem: &SwProblem<weyl_canonical::FermiWord>,
        result: &SwResult<weyl_canonical::FermiWord>,
        values: &[Rational],
        states: &[u64],
        max_power: usize,
    ) {
        let order = result.order as usize;
        let h0 = sector_matrix(&problem.h0, states);
        let v = problem.perturbations.iter().zip(values).fold(
            FermiPoly::zero(),
            |mut acc, ((_, op), x)| {
                acc += op.scale(&CRational::real(x.clone()));
                acc
            },
        );
        let bare = vec![h0.clone(), sector_matrix(&v, states)];
        let mut eff = vec![h0];
        for d in 1..=result.order {
            eff.push(sector_matrix(&result.h_eff_at_degree(d, values), states));
        }
        let (mut pb, mut pe) = (bare.clone(), eff.clone());
        for power in 1..=max_power {
            let (tb, te) = (series_trace(&pb), series_trace(&pe));
            for (d, rhs) in te.iter().enumerate().take(order + 1) {
                let lhs = tb.get(d).cloned().unwrap_or_default();
                assert_eq!(lhs, *rhs, "Tr H^{power} at order {d}");
            }
            pb = series_mul(&pb, &bare, order);
            pe = series_mul(&pe, &eff, order);
        }
    }

    fn states_with(n_modes: u32, keep: impl Fn(u64) -> bool) -> Vec<u64> {
        (0..1u64 << n_modes).filter(|s| keep(*s)).collect()
    }

    /// Hubbard dimer, modes `2·site + spin`.
    fn hubbard_dimer() -> SwProblem<weyl_canonical::FermiWord> {
        let n = FermiPoly::number;
        let h0 = n(0).mul(&n(1)).add(&n(2).mul(&n(3)));
        let hop = (0..2).fold(FermiPoly::zero(), |mut acc, spin| {
            acc += FermiPoly::hop(spin, 2 + spin);
            acc += FermiPoly::hop(2 + spin, spin);
            acc
        });
        SwProblem {
            higher: Vec::new(),
            h0,
            perturbations: vec![("t".into(), hop.neg())],
        }
    }

    #[test]
    fn a_perturbation_quadratic_in_its_parameter_expands_as_a_second_parameter_set_to_the_square() {
        let dimer = hubbard_dimer();
        let hop_up = FermiPoly::hop(0, 2).add(&FermiPoly::hop(2, 0));
        let opts = SwOptions {
            order: 4,
            ..SwOptions::default()
        };
        let series = schrieffer_wolff(
            &SwProblem {
                higher: vec![(vec![2], hop_up.clone())],
                ..dimer.clone()
            },
            &opts,
        )
        .unwrap();
        let mut two = dimer;
        two.perturbations.push(("s".into(), hop_up));
        let reference = schrieffer_wolff(&two, &opts).unwrap();
        for d in 1..=4u8 {
            let mut want = FermiPoly::zero();
            for b in 0..=d / 2 {
                if let Some(op) = reference.h_eff.get(&vec![d - 2 * b, b]) {
                    want += op;
                }
            }
            let got = series.h_eff.get(&vec![d]).cloned().unwrap_or_default();
            assert_eq!(got, want, "order {d}");
        }
        assert!(!series.h_eff[&vec![3]].is_zero());
    }

    #[test]
    fn hubbard_dimer_reproduces_the_exact_singlet_series_and_the_tj_model() {
        let problem = hubbard_dimer();
        let result = schrieffer_wolff(
            &problem,
            &SwOptions {
                order: 6,
                ..SwOptions::default()
            },
        )
        .unwrap();
        assert_eq!(result.transfers, vec![vec![q(-1, 1), q(0, 1), q(1, 1)]]);
        assert_eq!(result.trunc(), Trunc::total_trunc(&["t"], 7));

        // E_singlet = (U − √(U² + 16t²))/2 = −4t² + 16t⁴ − 128t⁶ + … at U = 1, and the
        // triplet stays at zero. On {|↑,↓⟩, |↓,↑⟩} the block is [[a, b], [b, a]].
        let (ud, du) = (0b1001u64, 0b0110u64);
        let expected = [0, -4, 0, 16, 0, -128];
        for (d, want) in (1..=6).zip(expected) {
            let m = sector_matrix(&result.h_eff_at_degree(d, &[q(1, 1)]), &[ud, du]);
            assert_eq!(m[0][0], m[1][1]);
            assert_eq!(
                &m[0][0] + &m[0][0],
                real(want, 1),
                "singlet energy at order {d}"
            );
            // The triplet combination has energy zero: a + b = 0 or a − b = 0.
            assert!(
                (&m[0][0] + &m[0][1]).is_zero() || (&m[0][0] - &m[0][1]).is_zero(),
                "triplet energy at order {d}"
            );
        }

        // Second order on the singly occupied states is the t–J exchange
        // J (S₁·S₂ − n₁n₂/4) with J = 4t²/U.
        let spin_flip = |site: u32| FermiPoly::hop(2 * site, 2 * site + 1);
        let sz = |site: u32| {
            FermiPoly::number(2 * site)
                .sub(&FermiPoly::number(2 * site + 1))
                .scale(&real(1, 2))
        };
        let dens = |site: u32| FermiPoly::number(2 * site).add(&FermiPoly::number(2 * site + 1));
        let exchange = spin_flip(0)
            .mul(&spin_flip(1).adjoint())
            .add(&spin_flip(0).adjoint().mul(&spin_flip(1)))
            .scale(&real(1, 2))
            .add(&sz(0).mul(&sz(1)))
            .sub(&dens(0).mul(&dens(1)).scale(&real(1, 4)))
            .scale(&real(4, 1));
        let singly = states_with(4, |s| {
            (s & 3).count_ones() == 1 && (s >> 2).count_ones() == 1
        });
        assert_eq!(
            sector_matrix(&result.h_eff_at_degree(2, &[q(1, 1)]), &singly),
            sector_matrix(&exchange, &singly)
        );

        assert_isospectral(&problem, &result, &[q(1, 1)], &states_with(4, |_| true), 5);
    }

    /// Spinless two-orbital dimer, modes `2·site + orbital`: inter-orbital repulsion
    /// `U′`, crystal field `Δ` on orbital `b`, hoppings `t_a`, `t_b`, `t_ab`.
    fn two_orbital() -> SwProblem<weyl_canonical::FermiWord> {
        let n = FermiPoly::number;
        let h0 = n(0)
            .mul(&n(1))
            .add(&n(2).mul(&n(3)))
            .scale(&real(3, 1))
            .add(&n(1).add(&n(3)).scale(&real(2, 3)));
        let hop = |i: u32, j: u32| FermiPoly::hop(i, j).add(&FermiPoly::hop(j, i)).neg();
        SwProblem {
            higher: Vec::new(),
            h0,
            perturbations: vec![
                ("t_a".into(), hop(0, 2)),
                ("t_b".into(), hop(1, 3)),
                ("t_ab".into(), hop(0, 3).add(&hop(1, 2))),
            ],
        }
    }

    /// The group of the Hubbard dimer generated by the site swap `P` and the spin rotation
    /// `S: c↑ ↦ c↓, c↓ ↦ −c↑`, as signed permutations of the four modes.
    fn dimer_group() -> Vec<[(u32, i64); 4]> {
        let p = [(2, 1), (3, 1), (0, 1), (1, 1)];
        let s = [(1, 1), (0, -1), (3, 1), (2, -1)];
        let mut elements = vec![[(0, 1), (1, 1), (2, 1), (3, 1)]];
        let mut k = 0;
        while k < elements.len() {
            for generator in [p, s] {
                let g = elements[k];
                let h: [(u32, i64); 4] = std::array::from_fn(|m| {
                    let (a, sa) = g[m];
                    let (b, sb) = generator[a as usize];
                    (b, sa * sb)
                });
                if !elements.contains(&h) {
                    elements.push(h);
                }
            }
            k += 1;
        }
        elements
    }

    fn act(g: &[(u32, i64); 4], w: &weyl_canonical::FermiWord) -> FermiPoly {
        let mut out = FermiPoly::identity();
        for &m in w.creators() {
            let (to, sign) = g[m as usize];
            out = out.mul(&FermiPoly::create(to).scale(&real(sign, 1)));
        }
        for &m in w.annihilators() {
            let (to, sign) = g[m as usize];
            out = out.mul(&FermiPoly::annihilate(to).scale(&real(sign, 1)));
        }
        out
    }

    #[test]
    fn a_limit_ends_the_expansion_at_the_last_complete_order() {
        // A three-site Hubbard chain: the operators keep growing with the order.
        let n = FermiPoly::number;
        let h0 = (0..3).fold(FermiPoly::zero(), |acc, site| {
            acc.add(&n(2 * site).mul(&n(2 * site + 1)))
        });
        let hop = (0..4).fold(FermiPoly::zero(), |mut acc, mode| {
            acc += FermiPoly::hop(mode, mode + 2);
            acc += FermiPoly::hop(mode + 2, mode);
            acc
        });
        let problem = SwProblem {
            higher: Vec::new(),
            h0,
            perturbations: vec![("t".into(), hop.neg())],
        };
        let through = |order: u32| {
            schrieffer_wolff(
                &problem,
                &SwOptions {
                    order,
                    ..SwOptions::default()
                },
            )
            .unwrap()
        };
        let (low, full) = (through(2), through(4));
        assert_eq!(full.stopped, None);
        assert!(low.peak_terms < full.peak_terms);
        // The term limit: what two orders need is not enough for four.
        let capped = schrieffer_wolff(
            &problem,
            &SwOptions {
                order: 4,
                max_terms: low.peak_terms,
                ..SwOptions::default()
            },
        )
        .unwrap();
        assert!((2..4).contains(&capped.order), "{}", capped.order);
        assert!(
            matches!(capped.stopped, Some(SwError::Budget { order, .. }) if order == capped.order + 1)
        );
        assert_eq!(capped.trunc(), Trunc::total_trunc(&["t"], capped.order + 1));
        for (e, op) in &capped.h_eff {
            assert!(u32::from(e[0]) <= capped.order);
            assert_eq!(Some(op), full.h_eff.get(e));
        }
        // A gauge that runs out after a number of readings.
        let readings = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = readings.clone();
        let gauged = schrieffer_wolff(
            &problem,
            &SwOptions {
                order: 4,
                gauge: Some(Gauge(std::sync::Arc::new(move || {
                    (seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 12)
                        .then_some("memory")
                }))),
                ..SwOptions::default()
            },
        )
        .unwrap();
        assert!((1..4).contains(&gauged.order), "{}", gauged.order);
        assert_eq!(gauged.stopped, Some(SwError::Exhausted("memory")));
        // Nothing completed: the limit is the error.
        let none = schrieffer_wolff(
            &problem,
            &SwOptions {
                order: 4,
                gauge: Some(Gauge(std::sync::Arc::new(|| Some("CPU")))),
                ..SwOptions::default()
            },
        );
        assert_eq!(none.err(), Some(SwError::Exhausted("CPU")));
    }

    #[test]
    fn a_krylov_sequence_that_outgrows_the_term_limit_is_stopped() {
        // H₀ = a†a†aa: the hop a†b + b†a has an energy transfer for every occupation.
        let (a, ad) = (BosePoly::annihilate(0), BosePoly::create(0));
        let (b, bd) = (BosePoly::annihilate(1), BosePoly::create(1));
        let h0 = ad
            .mul(&ad)
            .mul(&a)
            .mul(&a)
            .add(&bd.mul(&bd).mul(&b).mul(&b));
        let hop = ad.mul(&b).add(&bd.mul(&a));
        let result = schrieffer_wolff(
            &SwProblem {
                higher: Vec::new(),
                h0,
                perturbations: vec![("t".into(), hop)],
            },
            &SwOptions {
                order: 2,
                max_terms: 64,
                ..SwOptions::default()
            },
        );
        assert!(
            matches!(result, Err(SwError::Budget { order: 1, .. })),
            "{result:?}"
        );
    }

    #[test]
    fn the_hamiltonian_carried_by_the_generator_is_the_effective_hamiltonian() {
        let problem = hubbard_dimer();
        let opts = SwOptions {
            order: 4,
            ..SwOptions::default()
        };
        let r = schrieffer_wolff(&problem, &opts).unwrap();
        let unperturbed = transformed(&r.generator, &problem.h0, 1, 4, &opts);
        let perturbation = transformed(&r.generator, &problem.perturbations[0].1, 1, 3, &opts);
        assert_eq!((unperturbed.order, perturbation.order), (4, 3));
        assert_eq!(unperturbed.stopped.or(perturbation.stopped), None);
        let mut carried = unperturbed.series;
        for (e, op) in perturbation.series {
            *carried.entry(vec![e[0] + 1]).or_insert_with(Poly::zero) += op;
        }
        carried.retain(|_, op| !op.is_zero());
        let mut expected = r.h_eff.clone();
        expected.insert(vec![0], problem.h0.clone());
        assert_eq!(carried, expected);

        let capped = transformed(
            &r.generator,
            &problem.h0,
            1,
            4,
            &SwOptions {
                max_terms: 1,
                ..opts
            },
        );
        assert!(capped.order < 4, "{}", capped.order);
        assert!(
            matches!(capped.stopped, Some(SwError::Budget { order, .. }) if order == capped.order + 1)
        );
        assert!(capped.series.keys().all(|e| degree_of(e) <= capped.order));
    }

    #[test]
    fn the_expansion_on_orbit_representatives_agrees_with_full_operators() {
        let problem = hubbard_dimer();
        let opts = SwOptions {
            order: 6,
            ..SwOptions::default()
        };
        let full = schrieffer_wolff(&problem, &opts).unwrap();
        let group = dimer_group();
        assert_eq!(group.len(), 8);
        let frame = OrbitFrame::new(group.len(), |g, w| act(&group[g], w));
        let reduced = schrieffer_wolff_in(&frame, &problem, &opts).unwrap();
        assert_eq!(reduced.frame_order, 8);
        assert_eq!(reduced.h_eff, full.h_eff);
        assert_eq!(reduced.generator, full.generator);
        assert_eq!(reduced.transfers, full.transfers);
        // Each order of H_eff is stored on far fewer monomials than it has.
        for (e, seed) in &reduced.seeds {
            assert!(seed.n_terms() * 2 <= full.h_eff[e].n_terms(), "order {e:?}");
            assert_eq!(frame.expand(seed, &frame.trivial()), full.h_eff[e]);
        }
        assert!(reduced.peak_terms < full.peak_terms);

        // A Zeeman field is odd under the spin rotation S, a staggered potential under the
        // site exchange P: each transforms by a character, and every order x^e by χ^e.
        let n = FermiPoly::number;
        let zeeman = n(0).sub(&n(1)).add(&n(2)).sub(&n(3));
        let staggered = n(0).add(&n(1)).sub(&n(2)).sub(&n(3));
        let mut broken = problem.clone();
        broken.perturbations.push(("h".into(), zeeman));
        broken.perturbations.push(("d".into(), staggered));
        let opts = SwOptions {
            order: 4,
            ..SwOptions::default()
        };
        let full = schrieffer_wolff(&broken, &opts).unwrap();
        let reduced = schrieffer_wolff_in(&frame, &broken, &opts).unwrap();
        assert_eq!(reduced.h_eff, full.h_eff);
        assert_eq!(reduced.generator, full.generator);
        let trivial = frame.trivial();
        assert_eq!(reduced.characters[0], trivial);
        assert_ne!(reduced.characters[1], trivial);
        assert_ne!(reduced.characters[2], trivial);
        for (e, seed) in &reduced.seeds {
            let chi = character_at(&trivial, &reduced.characters, e);
            assert_eq!(frame.character_of(&full.h_eff[e]), Some(chi.clone()));
            assert_eq!(frame.expand(seed, &chi), full.h_eff[e]);
        }
        // The Zeeman field commutes with H₀ and the hopping, so it stays at first order;
        // the staggered potential dresses the exchange, t²d, odd under P.
        assert!(
            full.h_eff
                .keys()
                .all(|e| e[1] == 0 || e == &vec![0u8, 1, 0])
        );
        assert!(full.h_eff.contains_key(&vec![2u8, 0, 1]));

        // A potential on one mode is no eigen-operator of P: the frame refuses it instead
        // of symmetrizing it away.
        let mut lopsided = problem.clone();
        lopsided.perturbations.push(("w".into(), n(0)));
        assert!(matches!(
            schrieffer_wolff_in(&frame, &lopsided, &opts),
            Err(SwError::NotCovariant { .. })
        ));
    }

    #[test]
    fn two_orbital_model_with_incommensurate_scales_is_block_diagonalized() {
        let problem = two_orbital();
        let result = schrieffer_wolff(
            &problem,
            &SwOptions {
                order: 4,
                ..SwOptions::default()
            },
        )
        .unwrap();
        // Intra-orbital hopping only sees U′; inter-orbital hopping also pays ±Δ, so the
        // spectrum is not equidistant and pCUT does not apply.
        assert_eq!(result.transfers[0], vec![q(-3, 1), q(0, 1), q(3, 1)]);
        assert_eq!(
            result.transfers[2],
            vec![q(-11, 3), q(-7, 3), q(-2, 3), q(2, 3), q(7, 3), q(11, 3)]
        );
        assert_eq!(
            result.trunc(),
            Trunc::total_trunc(&["t_a", "t_b", "t_ab"], 5)
        );
        // Total particle number is conserved order by order.
        assert!(result.h_eff.values().all(|op| op.conserves(|_| 1)));
        // A mixed third-order term exists: t_a t_ab² processes do not cancel.
        assert!(result.h_eff.contains_key(&vec![1u8, 0, 2]));

        let all = states_with(4, |_| true);
        for ray in [[q(1, 1), q(1, 1), q(1, 1)], [q(1, 1), q(-2, 1), q(1, 3)]] {
            assert_isospectral(&problem, &result, &ray, &all, 5);
        }
    }

    /// Two sites, two orbitals, spin ½ with the rotationally invariant Kanamori
    /// interaction (`U′ = U − 2J`); modes `4·site + 2·orbital + spin`.
    fn kanamori() -> SwProblem<weyl_canonical::FermiWord> {
        let (u, j) = (real(4, 1), real(1, 1));
        let u_prime = real(2, 1);
        let n = FermiPoly::number;
        let mut h0 = FermiPoly::zero();
        for site in 0..2u32 {
            let m = |orb: u32, spin: u32| 4 * site + 2 * orb + spin;
            let dens = |orb: u32| n(m(orb, 0)).add(&n(m(orb, 1)));
            let flip = |orb: u32| FermiPoly::hop(m(orb, 0), m(orb, 1));
            let sz = |orb: u32| n(m(orb, 0)).sub(&n(m(orb, 1))).scale(&real(1, 2));
            let spin_dot = flip(0)
                .mul(&flip(1).adjoint())
                .add(&flip(0).adjoint().mul(&flip(1)))
                .scale(&real(1, 2))
                .add(&sz(0).mul(&sz(1)));
            let pair = |orb: u32| FermiPoly::create(m(orb, 0)).mul(&FermiPoly::create(m(orb, 1)));
            let pair_hop = pair(0).mul(&pair(1).adjoint());
            h0 = h0
                .add(
                    &n(m(0, 0))
                        .mul(&n(m(0, 1)))
                        .add(&n(m(1, 0)).mul(&n(m(1, 1))))
                        .scale(&u),
                )
                .add(&dens(0).mul(&dens(1)).scale(&u_prime))
                .sub(
                    &spin_dot
                        .add(&dens(0).mul(&dens(1)).scale(&real(1, 4)))
                        .scale(&(&j * &real(2, 1))),
                )
                .add(&pair_hop.add(&pair_hop.adjoint()).scale(&j));
        }
        let hop = |orb: u32| {
            (0..2u32).fold(FermiPoly::zero(), |acc, spin| {
                let (a, b) = (2 * orb + spin, 4 + 2 * orb + spin);
                acc.sub(&FermiPoly::hop(a, b)).sub(&FermiPoly::hop(b, a))
            })
        };
        SwProblem {
            higher: Vec::new(),
            h0,
            perturbations: vec![("t_a".into(), hop(0)), ("t_b".into(), hop(1))],
        }
    }

    #[test]
    fn kanamori_dimer_gives_a_spin_rotation_invariant_exchange_model() {
        let problem = kanamori();
        let result = schrieffer_wolff(&problem, &SwOptions::default()).unwrap();
        // Total spin is conserved by every order of H_eff.
        let s_plus = (0..4u32).fold(FermiPoly::zero(), |mut acc, k| {
            acc += FermiPoly::hop(2 * k, 2 * k + 1);
            acc
        });
        let s_z = |mode: u32| if mode.is_multiple_of(2) { 1 } else { -1 };
        for op in result.h_eff.values() {
            assert!(op.commutes_with(&s_plus));
            assert!(op.conserves(s_z) && op.conserves(|_| 1));
        }
        // Hund's rule ground states are spin 1 on each site. The fully polarized state
        // cannot hop (Pauli), so it gains nothing at second order …
        let polarized = 0b0101_0101u64;
        let second = result.h_eff_at_degree(2, &[q(1, 1), q(1, 1)]);
        assert!(sector_matrix(&second, &[polarized])[0][0].is_zero());
        // … while the Néel-like state |S^z = 1, S^z = −1⟩ does: virtual hops reach the
        // intermediate states at energy U + J above the ground manifold.
        let neel = 0b1010_0101u64;
        let diagonal = second
            .apply(neel)
            .into_iter()
            .filter(|(s, _)| *s == neel)
            .fold(CRational::zero(), |acc, (_, amp)| &acc + &amp);
        assert_eq!(diagonal, real(-4, 5));

        let sector = states_with(8, |s| {
            s.count_ones() == 4 && (s & 0b0101_0101).count_ones() == 2
        });
        assert_eq!(sector.len(), 36);
        for ray in [[q(1, 1), q(1, 1)], [q(1, 1), q(2, 1)]] {
            assert_isospectral(&problem, &result, &ray, &sector, 4);
        }
    }

    #[test]
    fn the_expansion_is_generic_over_the_operator_algebra() {
        // Spins: H₀ = −Σ Zᵢ/2 on two sites, V = X₀X₁. The flip–flop part commutes with
        // H₀; the pair creation part is integrated out, leaving −(Z₀ + Z₁)/4 at x².
        let z = |i| PauliPoly::pauli(i, PauliAxis::Z);
        let x = |i| PauliPoly::pauli(i, PauliAxis::X);
        let spins = SwProblem {
            higher: Vec::new(),
            h0: z(0).add(&z(1)).scale(&real(-1, 2)),
            perturbations: vec![("x".into(), x(0).mul(&x(1)))],
        };
        let out = schrieffer_wolff(&spins, &SwOptions::default()).unwrap();
        assert_eq!(out.transfers, vec![vec![q(-2, 1), q(0, 1), q(2, 1)]]);
        assert_eq!(out.h_eff[&vec![2u8]], z(0).add(&z(1)).scale(&real(-1, 4)));

        // Bosons: a displaced oscillator ω a†a + g (a + a†) has the exact shift −g²/ω
        // and nothing beyond second order.
        let (a, ad) = (BosePoly::annihilate(0), BosePoly::create(0));
        let oscillator = SwProblem {
            higher: Vec::new(),
            h0: BosePoly::number(0).scale(&real(3, 1)),
            perturbations: vec![("g".into(), a.add(&ad))],
        };
        let out = schrieffer_wolff(
            &oscillator,
            &SwOptions {
                order: 4,
                ..SwOptions::default()
            },
        )
        .unwrap();
        assert_eq!(out.h_eff.len(), 1);
        assert_eq!(out.h_eff[&vec![2u8]], BosePoly::scalar(real(-1, 3)));
    }

    #[test]
    fn ill_posed_problems_are_refused() {
        // A non-Hermitian perturbation.
        let bad = SwProblem {
            higher: Vec::new(),
            h0: FermiPoly::number(0),
            perturbations: vec![("t".into(), FermiPoly::hop(0, 1))],
        };
        assert!(matches!(
            schrieffer_wolff(&bad, &SwOptions::default()),
            Err(SwError::NotHermitian { .. })
        ));
        // H₀ = X₀ + Z₀ has the irrational level spacing 2√2.
        let (x, z) = (
            PauliPoly::pauli(0, PauliAxis::X),
            PauliPoly::pauli(0, PauliAxis::Z),
        );
        let irrational = SwProblem {
            higher: Vec::new(),
            h0: x.add(&z),
            perturbations: vec![("g".into(), z)],
        };
        assert!(matches!(
            schrieffer_wolff(&irrational, &SwOptions::default()),
            Err(SwError::IrrationalSpectrum { .. })
        ));
    }
}
