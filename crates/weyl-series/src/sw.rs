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
//! All arithmetic is exact in `ℚ(i)`. The result is checked inside the routine
//! (components reassemble `V`, `S` is anti-Hermitian, `H_eff` is Hermitian and commutes
//! with `H₀`); the tests add an independent isospectrality check against dense matrices.

use std::collections::BTreeMap;
use std::fmt;

use smol_str::SmolStr;
use weyl_canonical::{CRational, Monomial, OperatorAlgebra, Poly};
use weyl_num::Rational;
use weyl_types::Trunc;

/// Exponent vector of a monomial in the perturbation parameters.
pub type Exponent = Vec<u8>;

/// An operator resolved by energy transfer: `m ↦ X_m` with `[H₀, X_m] = m X_m`.
pub type Spectral<W> = BTreeMap<Rational, Poly<W>>;

/// `H = H₀ + Σ_j x_j V_j`.
#[derive(Debug, Clone)]
pub struct SwProblem<W: Monomial> {
    pub h0: Poly<W>,
    /// The perturbations with the names of their small parameters.
    pub perturbations: Vec<(SmolStr, Poly<W>)>,
}

/// Limits of one expansion.
#[derive(Debug, Clone)]
pub struct SwOptions {
    /// Highest total degree in the parameters that is kept.
    pub order: u32,
    /// Largest number of distinct energy transfers a perturbation may have.
    pub max_transfers: usize,
    /// Abort when a single operator component exceeds this many normal-form terms.
    pub max_terms: usize,
}

impl Default for SwOptions {
    fn default() -> Self {
        Self {
            order: 2,
            max_transfers: 256,
            max_terms: 2_000_000,
        }
    }
}

/// Why an expansion could not be carried out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SwError {
    /// `H₀` or a perturbation is not Hermitian.
    NotHermitian { what: String },
    /// A perturbation commutes with nothing useful: there is no parameter to expand in.
    NoPerturbation,
    /// The energy transfers of a perturbation are not all rational, so the energy
    /// denominators leave `ℚ`.
    IrrationalSpectrum { parameter: SmolStr, degree: usize, rational_roots: usize },
    /// The Krylov space of a perturbation under `ad_{H₀}` did not close.
    TooManyTransfers { parameter: SmolStr, limit: usize },
    /// An intermediate operator outgrew [`SwOptions::max_terms`].
    Budget { order: u32, terms: usize },
    /// A built-in consistency check failed; the result must not be used.
    Internal(String),
}

impl fmt::Display for SwError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotHermitian { what } => write!(f, "{what} is not Hermitian"),
            Self::NoPerturbation => write!(f, "no perturbation was given"),
            Self::IrrationalSpectrum { parameter, degree, rational_roots } => write!(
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
            out = out.add(&op.scale(&CRational::real(weight)));
        }
        out
    }

    /// `H_eff − H₀` with the parameters set to `values`, through the kept order.
    pub fn h_eff_correction(&self, values: &[Rational]) -> Poly<W> {
        (1..=self.order).fold(Poly::zero(), |acc, d| acc.add(&self.h_eff_at_degree(d, values)))
    }
}

fn flatten<W: Monomial>(x: &Spectral<W>) -> Poly<W> {
    x.values().fold(Poly::zero(), |acc, op| acc.add(op))
}

/// Split `v` into eigen-operators of `ad_{h0}`: `v = Σ_m T_m`, `[h0, T_m] = m T_m`.
pub fn spectral_decompose<W: Monomial>(
    h0: &Poly<W>,
    v: &Poly<W>,
    parameter: &SmolStr,
    max_transfers: usize,
) -> Result<Spectral<W>, SwError> {
    if v.is_zero() {
        return Ok(Spectral::new());
    }
    // Krylov vectors v_k = ad^k v, and an echelon basis of their span in which each
    // reduced vector remembers its expansion in the v_k.
    let mut krylov: Vec<Poly<W>> = vec![v.clone()];
    let mut echelon: Vec<(W, Poly<W>, Vec<CRational>)> = Vec::new();
    let minimal: Vec<CRational> = loop {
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
        krylov.push(h0.commutator(&krylov[k]));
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
    let roots = rational_roots(&coeffs, h0);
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
            component = component.add(&vk.scale(&CRational::real(c / &denom)));
        }
        if h0.commutator(&component) != component.scale(&CRational::real(m.clone())) {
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

/// The rational roots of the monic polynomial `Σ_k coeffs[k] λ^k`.
///
/// The roots are energy differences of `h0`, so their denominators divide a small
/// multiple of the common denominator of its coefficients; candidates on that grid
/// inside the root bound are tested exactly.
fn rational_roots<W: Monomial>(coeffs: &[Rational], h0: &Poly<W>) -> Vec<Rational> {
    use num_bigint::BigInt;
    use num_integer::Integer;
    use num_traits::{One, ToPrimitive};

    let degree = coeffs.len() - 1;
    if degree == 0 {
        return Vec::new();
    }
    let mut denominator = BigInt::one();
    for (_, c) in h0.terms() {
        for part in [&c.re, &c.im] {
            denominator = denominator.lcm(&BigInt::from(part.denom().clone()));
        }
    }
    // Fujiwara bound: every root has modulus at most 2 max_k |c_{d−k}|^{1/k}.
    let bound = (1..=degree)
        .map(|k| coeffs[degree - k].abs().to_f64().powf(1.0 / k as f64))
        .fold(0.0f64, f64::max)
        * 2.0
        + 1.0;
    let eval = |x: &Rational| {
        coeffs
            .iter()
            .rev()
            .fold(Rational::zero(), |acc, c| &(&acc * x) + c)
    };
    let mut best = Vec::new();
    for multiple in [1u32, 2, 3, 4, 6, 12] {
        let grid = &denominator * BigInt::from(multiple);
        let Some(grid_f) = grid.to_f64() else {
            break;
        };
        let reach = (bound * grid_f).ceil();
        if !reach.is_finite() || reach > 4.0e6 {
            break;
        }
        let mut roots = Vec::new();
        for n in -(reach as i64)..=reach as i64 {
            let Ok(x) = Rational::new(BigInt::from(n), grid.clone()) else {
                continue;
            };
            if eval(&x).is_zero() {
                roots.push(x);
            }
        }
        if roots.len() > best.len() {
            best = roots;
        }
        if best.len() == degree {
            break;
        }
    }
    best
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
    assert!(opts.order <= 200, "exponents are stored in a byte");
    if !problem.h0.is_hermitian() {
        return Err(SwError::NotHermitian { what: "H₀".into() });
    }
    if problem.perturbations.is_empty() {
        return Err(SwError::NoPerturbation);
    }
    let n_vars = problem.perturbations.len();
    let mut v: BTreeMap<Exponent, Poly<W>> = BTreeMap::new();
    let mut names: BTreeMap<Exponent, SmolStr> = BTreeMap::new();
    for (j, (name, op)) in problem.perturbations.iter().enumerate() {
        if !op.is_hermitian() {
            return Err(SwError::NotHermitian {
                what: format!("the perturbation in `{name}`"),
            });
        }
        let mut e = vec![0u8; n_vars];
        e[j] = 1;
        names.insert(e.clone(), name.clone());
        v.insert(e, op.clone());
    }

    let zero = Rational::zero();
    // s[e]: generator; c[k][e]: the order-e part of ad_S^k (H₀ + V), k ≥ 1. Products are
    // taken on whole operators; only W_e is resolved by energy transfer, which is all
    // the homological equation needs.
    let mut s: BTreeMap<Exponent, Poly<W>> = BTreeMap::new();
    let mut c: Vec<BTreeMap<Exponent, Poly<W>>> = vec![BTreeMap::new(); opts.order as usize + 1];
    let mut h_eff: BTreeMap<Exponent, Poly<W>> = BTreeMap::new();
    let mut transfers = vec![Vec::new(); n_vars];
    let over_budget = |order: u32, op: &Poly<W>| {
        (op.n_terms() > opts.max_terms).then(|| SwError::Budget {
            order,
            terms: op.n_terms(),
        })
    };

    for n in 1..=opts.order {
        let mut solved: Vec<(Exponent, Poly<W>, Poly<W>)> = Vec::new();
        let mut nested: Vec<(usize, Exponent, Poly<W>)> = Vec::new();
        for e in exponents(n_vars, n) {
            // ad_S (V) without the unknown S_e, which only enters through [S_e, H₀].
            let mut c1 = Poly::zero();
            for (a, s_a) in &s {
                if let Some(b) = exponent_sub(&e, a)
                    && let Some(v_b) = v.get(&b)
                {
                    c1 = c1.add(&s_a.commutator(v_b));
                }
            }
            let mut w = c1.clone();
            if let Some(v_e) = v.get(&e) {
                w = w.add(v_e);
            }
            let mut factorial = Rational::one();
            for k in 2..=n as usize {
                factorial = &factorial * &Rational::from_i64(k as i64);
                let mut ck = Poly::zero();
                for (a, s_a) in &s {
                    if let Some(b) = exponent_sub(&e, a)
                        && let Some(prev) = c[k - 1].get(&b)
                    {
                        ck = ck.add(&s_a.commutator(prev));
                    }
                }
                let weight = CRational::real(factorial.inv().expect("k! is nonzero"));
                w = w.add(&ck.scale(&weight));
                if let Some(err) = over_budget(n, &ck) {
                    return Err(err);
                }
                nested.push((k, e.clone(), ck));
            }
            if let Some(err) = over_budget(n, &w) {
                return Err(err);
            }
            solved.push((e, w, c1));
        }
        for (k, e, ck) in nested {
            if !ck.is_zero() {
                c[k].insert(e, ck);
            }
        }
        // Solve [H₀, S_e] = od(W_e) for every exponent of this degree, then publish.
        for (e, w, c1) in solved {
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
            let parts = spectral_decompose(&problem.h0, &w, &label, opts.max_transfers)?;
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
                    s_e = s_e.add(&op.scale(&inv));
                    off_diagonal = off_diagonal.add(op);
                }
            }
            // [S_e, H₀] = −Σ_m m (S_e)_m = −od(W_e).
            let c1 = c1.sub(&off_diagonal);
            if !c1.is_zero() {
                c[1].insert(e.clone(), c1);
            }
            if !s_e.is_zero() {
                s.insert(e, s_e);
            }
        }
    }

    let generator = s;
    for (e, op) in &generator {
        if !op.is_anti_hermitian() {
            return Err(SwError::Internal(format!(
                "the generator at order {} is not anti-Hermitian",
                degree_of(e)
            )));
        }
    }
    for (e, op) in &h_eff {
        if !op.is_hermitian() || !op.commutes_with(&problem.h0) {
            return Err(SwError::Internal(format!(
                "the effective Hamiltonian at order {} is not a Hermitian block-diagonal operator",
                degree_of(e)
            )));
        }
    }
    Ok(SwResult {
        vars: problem.perturbations.iter().map(|(n, _)| n.clone()).collect(),
        order: opts.order,
        h_eff,
        generator,
        transfers,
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
        let v = problem
            .perturbations
            .iter()
            .zip(values)
            .fold(FermiPoly::zero(), |acc, ((_, op), x)| {
                acc.add(&op.scale(&CRational::real(x.clone())))
            });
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
        let hop = (0..2).fold(FermiPoly::zero(), |acc, spin| {
            acc.add(&FermiPoly::hop(spin, 2 + spin))
                .add(&FermiPoly::hop(2 + spin, spin))
        });
        SwProblem {
            h0,
            perturbations: vec![("t".into(), hop.neg())],
        }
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
            assert_eq!(&m[0][0] + &m[0][0], real(want, 1), "singlet energy at order {d}");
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
        let singly = states_with(4, |s| (s & 3).count_ones() == 1 && (s >> 2).count_ones() == 1);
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
            h0,
            perturbations: vec![
                ("t_a".into(), hop(0, 2)),
                ("t_b".into(), hop(1, 3)),
                ("t_ab".into(), hop(0, 3).add(&hop(1, 2))),
            ],
        }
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
        assert_eq!(result.trunc(), Trunc::total_trunc(&["t_a", "t_b", "t_ab"], 5));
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
                .add(&n(m(0, 0)).mul(&n(m(0, 1))).add(&n(m(1, 0)).mul(&n(m(1, 1)))).scale(&u))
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
            h0,
            perturbations: vec![("t_a".into(), hop(0)), ("t_b".into(), hop(1))],
        }
    }

    #[test]
    fn kanamori_dimer_gives_a_spin_rotation_invariant_exchange_model() {
        let problem = kanamori();
        let result = schrieffer_wolff(&problem, &SwOptions::default()).unwrap();
        // Total spin is conserved by every order of H_eff.
        let s_plus = (0..4u32).fold(FermiPoly::zero(), |acc, k| {
            acc.add(&FermiPoly::hop(2 * k, 2 * k + 1))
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
            h0: FermiPoly::number(0),
            perturbations: vec![("t".into(), FermiPoly::hop(0, 1))],
        };
        assert!(matches!(
            schrieffer_wolff(&bad, &SwOptions::default()),
            Err(SwError::NotHermitian { .. })
        ));
        // H₀ = X₀ + Z₀ has the irrational level spacing 2√2.
        let (x, z) = (PauliPoly::pauli(0, PauliAxis::X), PauliPoly::pauli(0, PauliAxis::Z));
        let irrational = SwProblem {
            h0: x.add(&z),
            perturbations: vec![("g".into(), z)],
        };
        assert!(matches!(
            schrieffer_wolff(&irrational, &SwOptions::default()),
            Err(SwError::IrrationalSpectrum { .. })
        ));
    }
}
