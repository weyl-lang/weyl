//! Independent check of a Schrieffer–Wolff effective Hamiltonian.
//!
//! The expansion claims `H_eff = e^S (H₀ + V) e^{−S}` as a formal power series, with
//! `[H_eff, H₀] = 0`. This oracle shares no code with the expansion: it rebuilds every
//! operator as a dense matrix on Fock space from the plain term lists, with its own
//! Jordan–Wigner signs, and tests the two consequences that do not need `S`:
//!
//! 1. every coefficient of `H_eff` commutes with `H₀`;
//! 2. `Tr H(t)^k = Tr H_eff(t)^k` through `t^order` for `k = 1 … K`, along several rays
//!    `x_j = r_j t` in parameter space, separately in every symmetry block;
//! 3. when the model declares symmetries, the same identities weighted by them:
//!    `Tr g·H(t)^k = Tr g·H_eff(t)^k` for every linear element `g` of the finite group,
//!    times `(S⃗²)^m` when spin rotations are declared. `e^S` commutes with every
//!    symmetry of `H₀` and `V`, so these hold, and together they compare the spectrum
//!    irrep by irrep: an `H_eff` with the right levels in the wrong irreps (or spin
//!    multiplets) fails. The symmetry actions on Fock space are rebuilt here from the
//!    images of the modes, not taken from the expansion.
//!
//! Arithmetic is exact modulo 63-bit primes `p ≡ 1 (mod 4)` (so that `i` exists), at
//! more than one prime: a rational identity that fails is caught unless every prime
//! divides the defect. The trace identities are necessary for isospectrality, not
//! sufficient; together with block diagonality they pin the spectrum sector by sector
//! up to the tested power. Spins enter the dense reference in the basis
//! `|j) = (S⁻)^j |S⟩`, on which `S⁻|j) = |j+1)` and `S⁺|j) = j(2S+1−j) |j−1)`: integer
//! matrix elements, similar to the orthonormal ones, so every trace is unchanged.
//! Clusters beyond the dense reference (more than 20 bits of fermion occupations and
//! spin weights, or bosons) are checked manifold by manifold, see [`manifold`]. Inside
//! the dense reference the moments of `H_eff` on every `H₀` manifold of a block are
//! compared with those of Bloch's effective operator; an `H₀` that is not diagonal in
//! the occupation basis is first brought to an eigenbasis modulo the prime, see
//! [`eigen`]. A separate locality criterion, [`check_sw_footprint`], rejects monomials
//! no connected chain of perturbation terms can produce.

use weyl_num::{PRIMES_63, Rational, mod_inv_u64};
use weyl_sir::{EffectiveHamiltonian, FermiSwModel, FermiTerm, SpinPower, SymmetryGenerator};

use crate::{OracleCounterexample, OracleDiag, Verdict};

mod bound;
mod eigen;
mod footprint;
mod lattice;
pub use lattice::check_lattice_assembly;
mod manifold;
mod probes;

pub use bound::{SwTruncationBound, certified_remainder_bound, verify_canonical_sw_on_ground};
pub use footprint::{FootprintReport, check_sw_footprint, check_sw_footprint_with_budget};

#[derive(Debug, Clone, serde::Serialize)]
pub struct SpectralError {
    pub target: String,
    pub order: u32,
    pub parameter: String,
    pub value: Rational,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub h0_at: Vec<(String, Rational)>,
    pub levels: usize,
    pub max_error: f64,
    pub solver_residual: f64,
    pub observed_order: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remainder_estimate: Option<SwTruncationBound>,
}

/// Direct finite-cluster diagonalization, independent of the SW algebra and spin extraction.
/// The result is a measured floating-point discrepancy, not a certified error bound.
pub fn diagonalize_sw(
    model: &FermiSwModel,
    effective: &EffectiveHamiltonian,
    value: Rational,
) -> Result<SpectralError, String> {
    let modes = model.modes.len();
    let sites = modes / 2;
    let geometry_mismatch = model.geometry.sites != 0
        && (model.geometry.sites as usize != sites
            || model.geometry.fermion_site.len() != modes
            || !(0..sites).all(|s| {
                model.geometry.fermion_site[2 * s] == s as u32
                    && model.geometry.fermion_site[2 * s + 1] == s as u32
            }));
    if model.perturbations.len() != 1
        || !modes.is_multiple_of(2)
        || geometry_mismatch
        || model.spin.as_ref().is_none_or(|s| {
            s.doublets
                != (0..sites as u32)
                    .map(|i| (2 * i, 2 * i + 1))
                    .collect::<Vec<_>>()
        })
    {
        return Err(
            "SW diagonalization requires one parameter and one declared spin doublet per site"
                .into(),
        );
    }
    if modes >= 64 || binom_exceeds(modes, sites, MAX_BLOCK) {
        return Err(format!("half-filled ED block exceeds {MAX_BLOCK} states"));
    }
    let states: Vec<u64> = (0..1u64 << modes)
        .filter(|s| s.count_ones() as usize == sites)
        .collect();
    if states.len() > MAX_BLOCK {
        return Err(format!("half-filled ED block exceeds {MAX_BLOCK} states"));
    }
    let spins: Vec<u64> = (0..1usize << sites)
        .map(|s| (0..sites).map(|i| 1u64 << (2 * i + ((s >> i) & 1))).sum())
        .collect();
    let rational_matrix =
        |terms: &[FermiTerm], basis: &[u64]| -> Result<Vec<Vec<Rational>>, String> {
            let mut out = vec![vec![Rational::zero(); basis.len()]; basis.len()];
            for (col, state) in basis.iter().enumerate() {
                let mut images = std::collections::BTreeMap::<u64, Rational>::new();
                for term in terms {
                    if !term.coeff.im.is_zero() {
                        return Err("real symmetric ED requires real operator coefficients".into());
                    }
                    if let Some((image, negative)) = act(term, *state) {
                        let c = if negative {
                            -term.coeff.re.clone()
                        } else {
                            term.coeff.re.clone()
                        };
                        let v = images.entry(image).or_insert_with(Rational::zero);
                        *v = v.clone() + c;
                    }
                }
                for (image, v) in images {
                    if let Some(row) = basis.iter().position(|s| *s == image) {
                        out[row][col] = v;
                    } else if !v.is_zero() {
                        return Err("operator leaves the requested ED sector".into());
                    }
                }
            }
            for i in 0..out.len() {
                for j in 0..i {
                    if out[i][j] != out[j][i] {
                        return Err("ED matrix is not real symmetric".into());
                    }
                }
            }
            Ok(out)
        };
    let to_f64_matrix = |mat: &[Vec<Rational>]| -> Result<Vec<Vec<f64>>, String> {
        let out: Vec<Vec<f64>> = mat
            .iter()
            .map(|row| row.iter().map(Rational::to_f64).collect())
            .collect();
        if out.iter().flatten().any(|x| !x.is_finite()) {
            return Err("nonfinite ED matrix".into());
        }
        Ok(out)
    };
    let matrix = |terms: &[FermiTerm], basis: &[u64]| -> Result<Vec<Vec<f64>>, String> {
        to_f64_matrix(&rational_matrix(terms, basis)?)
    };
    let exact_h0_q = rational_matrix(&model.h0, &states)?;
    let mut exact = to_f64_matrix(&exact_h0_q)?;
    let mut approx = matrix(&model.h0, &spins)?;
    let e0 = approx[0][0];
    if !model.h0.iter().all(|term| term.create == term.annihilate)
        || (0..spins.len()).any(|i| approx[i][i] != e0)
        || states
            .iter()
            .enumerate()
            .any(|(i, s)| !spins.contains(s) && exact[i][i] <= e0)
    {
        return Err(
            "singly occupied states must form the isolated ground manifold of diagonal H₀".into(),
        );
    }
    let hopping = value.to_f64();
    if !hopping.is_finite() {
        return Err("nonfinite ED parameter".into());
    }
    let v1_q = rational_matrix(&model.perturbations[0].1, &states)?;
    let v1 = to_f64_matrix(&v1_q)?;
    for i in 0..states.len() {
        for j in 0..states.len() {
            exact[i][j] += hopping * v1[i][j];
        }
    }
    for (e, terms) in &model.higher {
        let perturbation = matrix(terms, &states)?;
        let weight = hopping.powi(i32::from(e[0]));
        for i in 0..states.len() {
            for j in 0..states.len() {
                exact[i][j] += weight * perturbation[i][j];
            }
        }
    }
    if exact.iter().flatten().any(|x| !x.is_finite()) {
        return Err("nonfinite assembled exact ED matrix".into());
    }
    if effective.vars.len() != 1 || effective.vars[0] != model.perturbations[0].0 {
        return Err(format!(
            "effective Hamiltonian variables {:?} do not match single perturbation `{}`",
            effective.vars, model.perturbations[0].0
        ));
    }
    if effective.modes != model.modes {
        return Err("effective Hamiltonian modes do not match microscopic model".into());
    }
    let mut eff_by_order: std::collections::BTreeMap<u32, Vec<Vec<Rational>>> =
        std::collections::BTreeMap::new();
    for (exponent, terms) in &effective.terms {
        if exponent.len() != 1 {
            return Err(format!(
                "effective Hamiltonian term exponent length {} != 1",
                exponent.len()
            ));
        }
        let coeff_q = rational_matrix(terms, &spins)?;
        let deg = u32::from(exponent[0]);
        let entry = eff_by_order
            .entry(deg)
            .or_insert_with(|| vec![vec![Rational::zero(); spins.len()]; spins.len()]);
        for i in 0..spins.len() {
            for j in 0..spins.len() {
                entry[i][j] = &entry[i][j] + &coeff_q[i][j];
            }
        }
        let coefficient = to_f64_matrix(&coeff_q)?;
        let weight = hopping.powi(i32::from(exponent[0]));
        if !weight.is_finite() {
            return Err("nonfinite ED expansion weight".into());
        }
        for i in 0..spins.len() {
            for j in 0..spins.len() {
                approx[i][j] += weight * coefficient[i][j];
            }
        }
    }
    let remainder_estimate = if model.higher.is_empty() {
        let h0_diag: Vec<Rational> = (0..states.len())
            .map(|i| exact_h0_q[i][i].clone())
            .collect();
        let ground_indices: Vec<usize> = spins
            .iter()
            .filter_map(|s| states.iter().position(|st| st == s))
            .collect();
        if ground_indices.len() == spins.len()
            && verify_canonical_sw_on_ground(
                &h0_diag,
                &v1_q,
                &ground_indices,
                &eff_by_order,
                effective.order,
            )
        {
            certified_remainder_bound(&h0_diag, &v1_q, &value, effective.order)
        } else {
            None
        }
    } else {
        None
    };
    if approx.iter().flatten().any(|x| !x.is_finite()) {
        return Err("nonfinite assembled effective ED matrix".into());
    }
    let (exact, _, exact_residual) = crate::ed::jacobi(exact)?;
    let (approx, _, approx_residual) = crate::ed::jacobi(approx)?;
    if exact.iter().any(|x| !x.is_finite()) || approx.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite ED eigenvalues".into());
    }
    let mut max_error = 0.0f64;
    for (a, b) in exact.iter().zip(&approx) {
        let diff = (a - b).abs();
        if !diff.is_finite() {
            return Err("nonfinite ED eigenvalue difference".into());
        }
        if diff > max_error {
            max_error = diff;
        }
    }
    Ok(SpectralError {
        target: model.name.to_string(),
        order: effective.order,
        parameter: model.perturbations[0].0.to_string(),
        value,
        h0_at: Vec::new(),
        levels: spins.len(),
        max_error,
        solver_residual: exact_residual + approx_residual,
        observed_order: None,
        remainder_estimate,
    })
}

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct BlockCoverage {
    pub first_state: u64,
    pub dimension: usize,
    pub weights: usize,
    pub spin_sectors: usize,
}

/// What the check covered, for telemetry.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SwSpectrumReport {
    pub blocks: usize,
    pub largest_block: usize,
    pub powers: u32,
    pub rays: usize,
    pub primes: usize,
    pub comparisons: u64,
    pub coverage: Vec<BlockCoverage>,
    /// Seeded `H₀` manifolds the manifold-local check could not take (size caps, budget).
    pub manifolds_skipped: usize,
}

/// Blocks above this dimension are not multiplied out.
const MAX_BLOCK: usize = 512;
/// Symmetry weights are built for blocks up to this dimension, and at most this many
/// group elements are enumerated.
const MAX_WEIGHTED_BLOCK: usize = 128;
const MAX_ELEMENTS: usize = 64;
const MAX_POWER: u32 = 4;

#[inline(always)]
fn mul(a: u64, b: u64, p: u64) -> u64 {
    let x = u128::from(a) * u128::from(b);
    const TWO_63: u64 = 1u64 << 63;
    const MASK_63: u128 = (1u128 << 63) - 1;
    // Fast pseudo-Mersenne reduction for 63-bit primes p = 2^63 - c with c < 2^16.
    if p < TWO_63 && (TWO_63 - p) < (1u64 << 16) {
        let c = TWO_63 - p;
        let y = (x >> 63) * u128::from(c) + (x & MASK_63);
        let z = ((y >> 63) as u64) * c + ((y & MASK_63) as u64);
        return if z >= p { z - p } else { z };
    }
    (x % u128::from(p)) as u64
}

#[inline(always)]
fn add(a: u64, b: u64, p: u64) -> u64 {
    let s = a + b;
    if s >= p { s - p } else { s }
}

fn pow(mut base: u64, mut exp: u64, p: u64) -> u64 {
    let mut out = 1;
    while exp > 0 {
        if exp & 1 == 1 {
            out = mul(out, base, p);
        }
        base = mul(base, base, p);
        exp >>= 1;
    }
    out
}

/// A square root of −1 modulo `p ≡ 1 (mod 4)`.
fn imaginary_unit(p: u64) -> Option<u64> {
    (2..200u64)
        .map(|g| pow(g, (p - 1) / 4, p))
        .find(|x| mul(*x, *x, p) == p - 1)
}

fn residue(q: &Rational, p: u64) -> Option<u64> {
    use num_bigint::{BigInt, BigUint};
    let modulus = BigInt::from(p);
    let num = ((q.numer() % &modulus) + &modulus) % &modulus;
    let den = q.denom() % BigUint::from(p);
    let to_u64 = |digits: Vec<u64>| digits.first().copied().unwrap_or(0);
    let den = to_u64(den.to_u64_digits());
    let num = to_u64(num.to_u64_digits().1);
    Some(mul(num, mod_inv_u64(den, p)?, p))
}

/// `term |state⟩ = sign · |image⟩` in the occupation basis, with
/// `|n⟩ = Π_{m ascending} (c†_m)^{n_m} |0⟩`; `None` if the term annihilates the state.
fn act<C>(term: &FermiTerm<C>, state: u64) -> Option<(u64, bool)> {
    let mut s = state;
    let mut negative = false;
    for &m in term.annihilate.iter().rev() {
        if s >> m & 1 == 0 {
            return None;
        }
        negative ^= (s & ((1u64 << m) - 1)).count_ones() & 1 == 1;
        s &= !(1u64 << m);
    }
    for &m in term.create.iter().rev() {
        if s >> m & 1 == 1 {
            return None;
        }
        negative ^= (s & ((1u64 << m) - 1)).count_ones() & 1 == 1;
        s |= 1u64 << m;
    }
    Some((s, negative))
}

/// Independent action on raw occupation numbers, without normal ordering or
/// the SU(2) decomposition used to construct the multiplicity matrices.
pub fn verify_spin_block<C>(
    op: &[FermiTerm<C>],
    ladders: &[Vec<std::collections::BTreeMap<u64, weyl_canonical::CRational>>],
    block: &[Vec<weyl_canonical::SymRatFunc>],
    lift: impl Fn(&C) -> weyl_canonical::SymRatFunc,
    particles: u32,
    twice_spin: u32,
) -> Result<(), String> {
    use weyl_canonical::SymRatFunc as F;
    if ladders.is_empty()
        || block.len() != ladders.len()
        || block.iter().any(|r| r.len() != ladders.len())
        || ladders.iter().any(|l| l.len() != twice_spin as usize + 1)
        || op.iter().any(|t| {
            !t.bose.is_empty()
                || !t.spin.is_empty()
                || t.create.iter().chain(&t.annihilate).any(|&i| i >= 64)
        })
    {
        return Err("invalid spin-block shape or fermionic support".into());
    }
    for (col, ladder) in ladders.iter().enumerate() {
        for (k, ket) in ladder.iter().enumerate() {
            let mut residual = std::collections::BTreeMap::new();
            if ket.is_empty() || ket.keys().any(|s| s.count_ones() != particles) {
                return Err("missing or wrong-charge spin state".into());
            }
            for (&state, c) in ket {
                for t in op {
                    if let Some((dest, negative)) = act(t, state) {
                        let z = lift(&t.coeff).scale(c);
                        let r = residual.entry(dest).or_insert_with(F::zero);
                        *r = if negative { r.sub(&z) } else { r.add(&z) };
                    }
                }
            }
            for (row, target) in ladders.iter().enumerate() {
                for (&state, c) in &target[k] {
                    let r = residual.entry(state).or_insert_with(F::zero);
                    *r = r.sub(&block[row][col].scale(c));
                }
            }
            if let Some((&state, _)) = residual.iter().find(|(_, x)| !x.is_zero()) {
                return Err(format!(
                    "spin block disagrees with Fock action at 2S={twice_spin}, column {col}, depth {k}, state {state:#b}"
                ));
            }
        }
    }
    Ok(())
}

/// `E_{shift, m} |j)` on one spin `S = two_s / 2`, with `j = S − m` the number of
/// lowerings from the top weight: the image `j` and the factors of the integer matrix
/// element, or `None` if the factor annihilates the state.
fn spin_step(f: &SpinPower, two_s: u16, j: u16) -> Option<(u16, Vec<u16>)> {
    if j > two_s || i32::from(two_s) - 2 * i32::from(j) != i32::from(f.m2) {
        return None;
    }
    if f.shift >= 0 {
        let a = f.shift.unsigned_abs();
        let image = j.checked_sub(a)?;
        let factors = (0..a).flat_map(|k| [j - k, two_s + 1 - (j - k)]).collect();
        Some((image, factors))
    } else {
        let image = j.checked_add(f.shift.unsigned_abs())?;
        (image <= two_s).then(|| (image, Vec::new()))
    }
}

/// Where a basis state of the dense reference keeps each degree of freedom: fermion
/// occupations in the low bits, then one bit field per spin holding `j = S − m`.
struct Layout<'a> {
    model: &'a FermiSwModel,
    /// `(offset, width, 2S)` of every spin.
    fields: Vec<(u32, u32, u16)>,
    bits: u32,
}

impl<'a> Layout<'a> {
    fn of(model: &'a FermiSwModel) -> Self {
        let mut bits = model.modes.len() as u32;
        let fields = model
            .spins
            .iter()
            .map(|s| {
                let width = u16::BITS - s.two_s.leading_zeros();
                let field = (bits, width, s.two_s);
                bits += width;
                field
            })
            .collect();
        Self {
            model,
            fields,
            bits,
        }
    }

    fn digit(&self, state: u64, spin: usize) -> u16 {
        let (offset, width, _) = self.fields[spin];
        (state >> offset & ((1u64 << width) - 1)) as u16
    }

    /// Whether every spin field holds a weight of its spin.
    fn valid(&self, state: u64) -> bool {
        (0..self.fields.len()).all(|k| self.digit(state, k) <= self.fields[k].2)
            && self.model.is_physical(|k| self.digit(state, k) == 0)
    }

    /// `term |state) = c |image)` modulo `p`; `None` if the term annihilates the state.
    fn act(&self, term: &FermiTerm, state: u64, p: u64) -> Option<(u64, u64)> {
        let mut s = state;
        let mut c = 1 % p;
        for f in term.spin.iter().rev() {
            let (offset, width, two_s) = *self.fields.get(f.spin as usize)?;
            let (image, factors) = spin_step(f, two_s, self.digit(s, f.spin as usize))?;
            for k in factors {
                c = mul(c, u64::from(k), p);
            }
            s = s & !(((1u64 << width) - 1) << offset) | u64::from(image) << offset;
        }
        // Keep images outside the encoding until block_matrix has summed the
        // entire coefficient. Individual terms may cancel there.
        let (image, negative) = act(term, s)?;
        Some((image, if negative { (p - c) % p } else { c }))
    }

    /// A term naming a spin the model does not declare, or a weight outside its range.
    fn misfit<'b>(&self, terms: impl IntoIterator<Item = &'b FermiTerm>) -> Option<&'b FermiTerm> {
        terms.into_iter().find(|t| {
            t.spin.iter().any(|f| {
                self.fields
                    .get(f.spin as usize)
                    .is_none_or(|&(_, _, two_s)| {
                        let (s2, m2) = (i32::from(two_s), i32::from(f.m2));
                        (s2 - m2) % 2 != 0
                            || m2.abs() > s2
                            || (m2 + 2 * i32::from(f.shift)).abs() > s2
                    })
            })
        })
    }
}

/// Row-major dense matrix modulo `p`.
type Matrix = Vec<u64>;

fn matmul(a: &Matrix, b: &Matrix, n: usize, p: u64) -> Matrix {
    let mut out = vec![0u64; n * n];
    for r in 0..n {
        for k in 0..n {
            let x = a[r * n + k];
            if x == 0 {
                continue;
            }
            for c in 0..n {
                let y = b[k * n + c];
                if y != 0 {
                    out[r * n + c] = add(out[r * n + c], mul(x, y, p), p);
                }
            }
        }
    }
    out
}

fn binom_exceeds(n: usize, k: usize, limit: usize) -> bool {
    let k = k.min(n - k);
    let mut acc: u128 = 1;
    for i in 1..=k {
        acc = acc * (n - k + i) as u128 / i as u128;
        if acc > limit as u128 {
            return true;
        }
    }
    false
}

fn perturbation_terms(model: &FermiSwModel) -> impl Iterator<Item = (Vec<u8>, &[FermiTerm])> {
    model
        .perturbations
        .iter()
        .enumerate()
        .map(|(i, (_, terms))| {
            let mut exponent = vec![0; model.perturbations.len()];
            exponent[i] = 1;
            (exponent, terms.as_slice())
        })
        .chain(
            model
                .higher
                .iter()
                .map(|(e, terms)| (e.clone(), terms.as_slice())),
        )
}

fn ray_term(exponent: &[u8], ray: &[u64], p: u64) -> (usize, u64) {
    exponent
        .iter()
        .zip(ray)
        .fold((0, 1), |(degree, weight), (&k, &r)| {
            (
                degree + usize::from(k),
                mul(weight, pow(r % p, u64::from(k), p), p),
            )
        })
}

fn prime_divides_any_denom(model: &FermiSwModel, effective: &EffectiveHamiltonian, p: u64) -> bool {
    use num_bigint::BigUint;
    let m = BigUint::from(p);
    let zero = BigUint::from(0u32);
    let bad =
        |t: &FermiTerm| (t.coeff.re.denom() % &m) == zero || (t.coeff.im.denom() % &m) == zero;
    model.h0.iter().any(bad)
        || perturbation_terms(model).any(|(_, terms)| terms.iter().any(bad))
        || effective
            .terms
            .iter()
            .any(|(_, terms)| terms.iter().any(bad))
}

enum BlockError {
    LeavesBlock(u64),
    BadPrime,
}

/// The matrix of an operator on the span of `states`; `Err` if the operator leaves the
/// span or a coefficient denominator is divisible by `p`. Single terms may leave the span
/// where their sum does not: `c†₁c₂(1 − n₃)` is written as two monomials that each act on
/// the states with mode 3 occupied.
fn block_matrix(
    terms: &[FermiTerm],
    states: &[u64],
    layout: &Layout,
    p: u64,
    i_unit: u64,
) -> Result<Matrix, BlockError> {
    let n = states.len();
    let mut m = vec![0u64; n * n];
    let mut outside: std::collections::BTreeMap<(u64, u64), u64> =
        std::collections::BTreeMap::new();
    for term in terms {
        let (Some(re), Some(im)) = (residue(&term.coeff.re, p), residue(&term.coeff.im, p)) else {
            return Err(BlockError::BadPrime);
        };
        let coeff = add(re, mul(im, i_unit, p), p);
        for (col, &state) in states.iter().enumerate() {
            let Some((image, k)) = layout.act(term, state, p) else {
                continue;
            };
            let value = mul(coeff, k, p);
            match states.binary_search(&image) {
                Ok(row) => m[row * n + col] = add(m[row * n + col], value, p),
                Err(_) => {
                    let slot = outside.entry((state, image)).or_insert(0);
                    *slot = add(*slot, value, p);
                }
            }
        }
    }
    if let Some(((state, _), _)) = outside.iter().find(|(_, value)| **value != 0) {
        return Err(BlockError::LeavesBlock(*state));
    }
    Ok(m)
}

/// A sparse vector on Fock space: `(state, coefficient mod p)`.
type Sparse = Vec<(u64, u64)>;

fn push(out: &mut Sparse, state: u64, c: u64, p: u64) {
    if c == 0 {
        return;
    }
    match out.iter_mut().find(|(s, _)| *s == state) {
        Some(slot) => slot.1 = add(slot.1, c, p),
        None => out.push((state, c)),
    }
}

fn apply_term(term: &FermiTerm, coeff: u64, v: &Sparse, p: u64) -> Sparse {
    let mut out = Sparse::new();
    for &(s, c) in v {
        if let Some((image, negative)) = act(term, s) {
            let x = mul(c, coeff, p);
            push(&mut out, image, if negative { (p - x) % p } else { x }, p);
        }
    }
    out
}

fn single(create: Vec<u32>, annihilate: Vec<u32>) -> FermiTerm {
    FermiTerm {
        coeff: weyl_canonical::CRational::new(Rational::one(), Rational::zero()),
        create,
        annihilate,
        bose: Vec::new(),
        spin: Vec::new(),
    }
}

/// A linear symmetry that fixes the vacuum, as `c†_m ↦ Σ_n u*_{mn} c†_n` modulo `p`.
struct FockAction {
    name: String,
    creators: Vec<Vec<(u32, u64)>>,
}

impl FockAction {
    /// From the declared images `c_m ↦ Σ_n u_{mn} c_n`; `None` for an antilinear
    /// generator or an image that is not a combination of annihilators.
    fn new(g: &SymmetryGenerator, n_modes: usize, p: u64, i_unit: u64) -> Option<Self> {
        if g.antilinear {
            return None;
        }
        let mut creators: Vec<Vec<(u32, u64)>> =
            (0..n_modes as u32).map(|m| vec![(m, 1)]).collect();
        for (m, image) in &g.images {
            let mut row = Vec::new();
            for t in image {
                if !t.create.is_empty() || t.annihilate.len() != 1 {
                    return None;
                }
                let (re, im) = (residue(&t.coeff.re, p)?, residue(&t.coeff.im, p)?);
                // The creator picks up the complex conjugate.
                row.push((t.annihilate[0], add(re, (p - mul(im, i_unit, p)) % p, p)));
            }
            *creators.get_mut(*m as usize)? = row;
        }
        Some(Self {
            name: g.name.to_string(),
            creators,
        })
    }

    /// `g |s⟩ = (g c†_{m₁}) ⋯ (g c†_{m_k}) |0⟩`, applied right to left.
    fn image(&self, state: u64, p: u64) -> Sparse {
        // Only the low fermionic bits transform. The spin weights are spectators.
        let mask = u64::MAX
            .checked_shl(self.creators.len() as u32)
            .unwrap_or(0);
        let mut v: Sparse = vec![(state & mask, 1)];
        for m in (0..self.creators.len())
            .rev()
            .filter(|m| state >> m & 1 == 1)
        {
            let mut next = Sparse::new();
            for &(n, c) in &self.creators[m] {
                for (s, x) in apply_term(&single(vec![n], vec![]), c, &v, p) {
                    push(&mut next, s, x, p);
                }
            }
            v = next;
        }
        v
    }
}

/// `S⃗² = S^z(S^z + 1) + S⁻S⁺` on a basis state.
fn casimir_image(doublets: &[(u32, u32)], state: u64, p: u64) -> Sparse {
    let two_sz = doublets.iter().fold(0i64, |acc, &(u, d)| {
        acc + i64::from((state >> u & 1) as u8) - i64::from((state >> d & 1) as u8)
    });
    let diag = residue(
        &Rational::new_i64(two_sz * (two_sz + 2), 4).expect("nonzero"),
        p,
    )
    .expect("4 is invertible");
    let mut out = Sparse::new();
    push(&mut out, state, diag, p);
    let v: Sparse = vec![(state, 1)];
    for &(ui, di) in doublets {
        let raised = apply_term(&single(vec![ui], vec![di]), 1, &v, p);
        for &(uj, dj) in doublets {
            for (s, x) in apply_term(&single(vec![dj], vec![uj]), 1, &raised, p) {
                push(&mut out, s, x, p);
            }
        }
    }
    out
}

/// The matrix of a map given on basis states, or `None` if it leaves the span.
fn dense(states: &[u64], f: impl Fn(u64) -> Sparse) -> Option<Matrix> {
    let n = states.len();
    let mut m = vec![0u64; n * n];
    for (col, &s) in states.iter().enumerate() {
        for (image, c) in f(s) {
            let row = states.binary_search(&image).ok()?;
            m[row * n + col] = c;
        }
    }
    Some(m)
}

/// The symmetry weights on a block: the identity, every element of the group generated
/// by the linear generators (up to `MAX_ELEMENTS`) that commutes with `H₀` and every
/// perturbation `v` on the block, and, when `S⃗²` commutes with them too, their products
/// with `(S⃗²)^m`. An element under which a perturbation changes sign does not commute
/// with `H`, so `Tr g·H^k` is not an invariant of the expansion; the subgroup fixing
/// `H₀` and every `V_j` is.
fn weights(
    model: &FermiSwModel,
    states: &[u64],
    h0: &Matrix,
    v: &[Matrix],
    p: u64,
    i_unit: u64,
    incomplete: &mut std::collections::BTreeSet<&'static str>,
) -> (Vec<(String, Matrix)>, usize) {
    let n = states.len();
    let identity: Matrix = (0..n * n).map(|i| u64::from(i % (n + 1) == 0)).collect();
    let mut elements: Vec<(String, Matrix)> = vec![("1".into(), identity)];
    if model.spin.is_none() && model.symmetry.is_none() {
        return (elements, 0);
    }
    if n > MAX_WEIGHTED_BLOCK {
        incomplete.insert("symmetry block exceeds the dimension limit for weighted traces");
        return (elements, 0);
    }
    let gens: Vec<(String, Matrix)> = model
        .symmetry
        .iter()
        .flat_map(|sym| &sym.generators)
        .filter_map(|g| {
            let matrix = FockAction::new(g, model.modes.len(), p, i_unit)
                .and_then(|a| Some((a.name.clone(), dense(states, |s| a.image(s, p))?)));
            if matrix.is_none() {
                incomplete.insert("a symmetry generator could not be represented on the block");
            }
            matrix
        })
        .collect();
    let mut frontier = 0;
    'closure: while frontier < elements.len() {
        let (word, m) = elements[frontier].clone();
        for (name, g) in &gens {
            let prod = matmul(g, &m, n, p);
            if !elements.iter().any(|(_, e)| *e == prod) {
                if elements.len() == MAX_ELEMENTS {
                    incomplete.insert("symmetry group closure exceeds the element limit");
                    break 'closure;
                }
                let word = if word == "1" {
                    name.clone()
                } else {
                    format!("{name}·{word}")
                };
                elements.push((word, prod));
            }
        }
        frontier += 1;
    }
    let commutes_with_h = |g: &Matrix| {
        std::iter::once(h0)
            .chain(v)
            .all(|x| matmul(g, x, n, p) == matmul(x, g, n, p))
    };
    elements.retain(|(_, g)| commutes_with_h(g));
    let Some(spin) = &model.spin else {
        return (elements, 0);
    };
    let Some(c2) = dense(states, |s| casimir_image(&spin.doublets, s, p)) else {
        incomplete.insert("total spin leaves the block");
        return (elements, 0);
    };
    // A term breaking SU(2) (a staggered or transverse field, spin–orbit coupling) does
    // not conserve the total spin, and `Tr (S⃗²)^m H^k` is then no invariant.
    if !commutes_with_h(&c2) {
        incomplete.insert("total spin is not conserved");
        return (elements, 0);
    }
    let mut out = elements.clone();
    let mut power = c2.clone();
    let mut spins = std::collections::BTreeSet::new();
    for &state in states {
        let mut up = 0usize;
        let mut down = 0usize;
        for &(u, d) in &spin.doublets {
            match ((state >> u) & 1, (state >> d) & 1) {
                (1, 0) => up += 1,
                (0, 1) => down += 1,
                _ => {}
            }
        }
        spins.extend((up.abs_diff(down)..=up + down).step_by(2));
    }
    for m in 1..spins.len() {
        let label = if m == 1 {
            "S⃗²".to_string()
        } else {
            format!("(S⃗²)^{m}")
        };
        for (word, g) in &elements {
            let w = if word == "1" {
                label.clone()
            } else {
                format!("{label}·{word}")
            };
            out.push((w, matmul(&power, g, n, p)));
        }
        power = matmul(&power, &c2, n, p);
    }
    (out, spins.len())
}

/// `Tr(A B)` without forming the product.
fn trace_of_product(a: &Matrix, b: &Matrix, n: usize, p: u64) -> u64 {
    let mut t = 0;
    for i in 0..n {
        for j in 0..n {
            let (x, y) = (a[i * n + j], b[j * n + i]);
            if x != 0 && y != 0 {
                t = add(t, mul(x, y, p), p);
            }
        }
    }
    t
}

/// Connected components of the state space under the terms of `H₀` and `V` and the
/// declared symmetries.
fn blocks(model: &FermiSwModel, layout: &Layout) -> Vec<Vec<u64>> {
    let dim = 1usize << layout.bits;
    let mut parent: Vec<u32> = (0..dim as u32).collect();
    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            parent[x as usize] = parent[parent[x as usize] as usize];
            x = parent[x as usize];
        }
        x
    }
    let all_terms = model
        .h0
        .iter()
        .chain(perturbation_terms(model).flat_map(|(_, terms)| terms));
    let support = PRIMES_63[0];
    for term in all_terms {
        for state in (0..dim as u64).filter(|s| layout.valid(*s)) {
            if let Some((image, _)) = layout.act(term, state, support)
                && layout.valid(image)
            {
                let (a, b) = (
                    find(&mut parent, state as u32),
                    find(&mut parent, image as u32),
                );
                if a != b {
                    parent[a as usize] = b;
                }
            }
        }
    }
    // Merge blocks that the declared symmetries connect (S may flip S^z, P may swap two
    // blocks), so that the weighted traces see whole orbits. Only the support matters.
    let p = PRIMES_63.iter().copied().find(|p| p % 4 == 1);
    if let Some((p, i_unit)) = p.and_then(|p| Some((p, imaginary_unit(p)?))) {
        let actions: Vec<FockAction> = model
            .symmetry
            .iter()
            .flat_map(|sym| &sym.generators)
            .filter_map(|g| FockAction::new(g, model.modes.len(), p, i_unit))
            .collect();
        for state in 0..dim as u64 {
            let mut images: Vec<u64> = actions
                .iter()
                .flat_map(|g| g.image(state, p))
                .map(|(s, _)| s)
                .collect();
            if let Some(spin) = &model.spin {
                images.extend(
                    casimir_image(&spin.doublets, state, p)
                        .into_iter()
                        .map(|(s, _)| s),
                );
            }
            for image in images {
                let (a, b) = (
                    find(&mut parent, state as u32),
                    find(&mut parent, image as u32),
                );
                if a != b {
                    parent[a as usize] = b;
                }
            }
        }
    }
    let mut groups: std::collections::BTreeMap<u32, Vec<u64>> = std::collections::BTreeMap::new();
    for state in (0..dim as u32).filter(|s| layout.valid(u64::from(*s))) {
        let root = find(&mut parent, state);
        groups.entry(root).or_default().push(u64::from(state));
    }
    groups.into_values().collect()
}

fn fail(
    observable: &str,
    message: String,
    first_bad_order: Option<u32>,
    counterexample: OracleCounterexample,
) -> Verdict {
    Verdict::Fail(OracleDiag {
        kind: crate::FailureKind::DerivationRefuted,
        oracle: "sw_spectrum".to_string(),
        observable: observable.to_string(),
        message,
        residual_slope: None,
        expected_slope: None,
        first_bad_order,
        precision: Default::default(),
        hints: vec![
            "the check rebuilds H and H_eff as Fock-space matrices and does not use the generator"
                .to_string(),
        ],
        counterexample: Some(Box::new(counterexample)),
    })
}

struct SplittingCheck<'a> {
    name: &'a str,
    ray: &'a [u64],
    p: u64,
}

impl SplittingCheck<'_> {
    fn compare(
        &self,
        a: &[Matrix],
        b: &[Matrix],
        n: usize,
        report: &mut SwSpectrumReport,
    ) -> Option<Verdict> {
        if a == b {
            return None;
        }
        let start = a.iter().zip(b).position(|(x, y)| {
            x != y
                || x.iter()
                    .enumerate()
                    .any(|(i, &v)| v != if i % (n + 1) == 0 { x[0] } else { 0 })
        })?;
        let (a, b) = (&a[start..], &b[start..]);
        let (mut left, mut right) = (a.to_vec(), b.to_vec());
        let p = self.p;
        for power in 1..=n {
            for (degree, (x, y)) in left.iter().zip(&right).enumerate() {
                let lhs = manifold::trace(x, n, p);
                let rhs = manifold::trace(y, n, p);
                report.comparisons += 1;
                if lhs != rhs {
                    let order = (start + degree) as u32;
                    return Some(fail(
                        self.name,
                        format!(
                            "H₀ manifold of dimension {n}: splitting differs at order {order} in moment {power} after removing the common scalar terms below order {start}"
                        ),
                        Some(order),
                        OracleCounterexample::SwTraceMismatch {
                            weight_word: format!("splitting from order {start}"),
                            power: power as u32,
                            order,
                            block_dim: n,
                            ray: self.ray.to_vec(),
                            prime: p,
                            bare_trace_mod_p: lhs,
                            dressed_trace_mod_p: rhs,
                        },
                    ));
                }
            }
            if power < n {
                left = manifold::series_mul(&left, a, n, a.len() - 1, p);
                right = manifold::series_mul(&right, b, n, b.len() - 1, p);
            }
        }
        None
    }

    fn dense(
        &self,
        h0: &Matrix,
        v: &[Matrix],
        dressed: &[Matrix],
        n: usize,
        report: &mut SwSpectrumReport,
    ) -> Option<Verdict> {
        let p = self.p;
        let mut spaces = std::collections::BTreeMap::<u64, Vec<usize>>::new();
        for i in 0..n {
            spaces.entry(h0[i * n + i]).or_default().push(i);
        }
        for (e, indices) in spaces {
            let d = indices.len();
            let mut perm = indices.clone();
            perm.extend((0..n).filter(|i| h0[i * n + i] != e));
            let inv: Vec<_> = perm[d..]
                .iter()
                .map(|&i| mod_inv_u64(add(e, p - h0[i * n + i], p), p).expect("distinct energies"))
                .collect();
            let restricted: Vec<Matrix> = dressed
                .iter()
                .map(|m| {
                    indices
                        .iter()
                        .flat_map(|&i| indices.iter().map(move |&j| m[i * n + j]))
                        .collect()
                })
                .collect();
            let identity_e = (0..d * d)
                .map(|i| if i % (d + 1) == 0 { e } else { 0 })
                .collect();
            let bloch = manifold::bloch_series(
                d,
                identity_e,
                &inv,
                dressed.len() - 1,
                p,
                v.len(),
                |degree, columns| {
                    let v = &v[degree - 1];
                    columns
                        .iter()
                        .map(|col| {
                            let mut out = vec![0; n];
                            for (&j, &x) in perm.iter().zip(col).filter(|(_, x)| **x != 0) {
                                for (slot, &i) in out.iter_mut().zip(&perm) {
                                    *slot = add(*slot, mul(v[i * n + j], x, p), p);
                                }
                            }
                            out
                        })
                        .collect()
                },
            );
            if let Some(failure) = self.compare(&bloch, &restricted, d, report) {
                return Some(failure);
            }
        }
        None
    }
}

/// Check `effective` against the microscopic `model`.
pub fn check_sw_spectrum(
    model: &FermiSwModel,
    effective: &EffectiveHamiltonian,
) -> (Verdict, SwSpectrumReport) {
    check_sw_spectrum_with_budget(model, effective, None)
}

/// Check `effective` against the microscopic `model`, aborting with
/// [`crate::InconclusiveCause::ResourceLimit`] if `deadline` is reached.
pub fn check_sw_spectrum_with_budget(
    model: &FermiSwModel,
    effective: &EffectiveHamiltonian,
    deadline: Option<std::time::Instant>,
) -> (Verdict, SwSpectrumReport) {
    let mut report = SwSpectrumReport::default();
    let budget_exceeded = || deadline.is_some_and(|d| std::time::Instant::now() >= d);
    let budget_verdict = || Verdict::Inconclusive {
        cause: crate::InconclusiveCause::ResourceLimit,
        reason: "session budget deadline exceeded".into(),
    };
    if budget_exceeded() {
        return (budget_verdict(), report);
    }
    let name = effective.name.as_str();
    if model.higher.iter().any(|(e, _)| {
        e.len() != model.perturbations.len() || e.iter().map(|&x| usize::from(x)).sum::<usize>() < 2
    }) {
        return (
            Verdict::Inconclusive {
                cause: crate::InconclusiveCause::Unsupported,
                reason: format!("invalid perturbation exponent in `{name}`"),
            },
            report,
        );
    }
    // The dense reference holds every block of a cluster whose fermion occupations and
    // spin weights fit 20 bits; beyond that, or with bosons, the check runs manifold by
    // manifold.
    let layout = Layout::of(model);
    let local = layout.bits > 20 || !model.bose_modes.is_empty();
    let every_term = model
        .h0
        .iter()
        .chain(perturbation_terms(model).flat_map(|(_, terms)| terms))
        .chain(effective.terms.iter().flat_map(|(_, terms)| terms))
        .chain(
            model
                .dressed_probes
                .iter()
                .flat_map(|(_, s)| s.iter().flat_map(|(_, t)| t)),
        )
        .chain(
            effective
                .dressed
                .values()
                .flat_map(|s| s.iter().flat_map(|(_, t)| t)),
        );
    if let Some(term) = layout.misfit(every_term) {
        let operator = term.format_operator(&model.modes, &model.bose_modes, &model.spins);
        return (
            fail(
                name,
                format!(
                    "the term {operator} acts on a spin or a weight the model does not declare"
                ),
                None,
                OracleCounterexample::SwBlockViolation {
                    violation: "undeclared_spin".to_string(),
                    monomial: Some(operator),
                    order: None,
                    block_dim: 0,
                    state_bits: None,
                    prime: 0,
                },
            ),
            report,
        );
    }
    let order = effective.order as usize;
    let n_vars = model.perturbations.len();
    let mut var_perm = Vec::with_capacity(effective.vars.len());
    let mut seen_vars = std::collections::HashSet::new();
    for vname in &effective.vars {
        if !seen_vars.insert(vname.as_str()) {
            return (
                fail(
                    name,
                    format!("effective Hamiltonian lists duplicate parameter `{vname}`"),
                    None,
                    OracleCounterexample::SwBlockViolation {
                        violation: "duplicate_effective_var".to_string(),
                        monomial: Some(vname.to_string()),
                        order: None,
                        block_dim: 0,
                        state_bits: None,
                        prime: 0,
                    },
                ),
                report,
            );
        }
        let Some(pos) = model.perturbations.iter().position(|(n, _)| n == vname) else {
            return (
                fail(
                    name,
                    format!("effective Hamiltonian references unknown parameter `{vname}`"),
                    None,
                    OracleCounterexample::SwBlockViolation {
                        violation: "unknown_effective_var".to_string(),
                        monomial: Some(vname.to_string()),
                        order: None,
                        block_dim: 0,
                        state_bits: None,
                        prime: 0,
                    },
                ),
                report,
            );
        };
        var_perm.push(pos);
    }
    report.powers = MAX_POWER;

    // Rays x_j = r_j t:
    // - For n_vars == 1: the unit ray [1] is exact at all orders.
    // - For n_vars > 1: include all n_vars coordinate rays e_j (which check every first-order
    //   parameter coefficient and every pure-variable term x_j^d independently and exactly),
    //   plus the diagonal ray [1, ..., 1] and three deterministic SplitMix64-derived mixed rays
    //   with 48-bit nonzero coordinates so no low-degree algebraic nullspace (such as finite
    //   differences across Vandermonde rays) can hide cross-term errors.
    let mut rays: Vec<Vec<u64>> = Vec::new();
    if n_vars <= 1 {
        rays.push(vec![1u64; n_vars]);
    } else {
        // Coordinate rays e_j: exact, independent check for every linear and pure-power term.
        for j in 0..n_vars {
            let mut unit = vec![0u64; n_vars];
            unit[j] = 1;
            rays.push(unit);
        }
        // Pairwise rays e_i + e_j: exact, full-rank check for every mixed quadratic monomial
        // x_i x_j (combined with coordinate rays e_i and e_j).
        if order >= 2 && n_vars <= 8 {
            for i in 0..n_vars {
                for j in (i + 1)..n_vars {
                    let mut pair = vec![0u64; n_vars];
                    pair[i] = 1;
                    pair[j] = 1;
                    rays.push(pair);
                }
            }
        }
        rays.push(vec![1u64; n_vars]);
        let mixed_count = (n_vars as u64).max(4);
        for ray_idx in 0u64..mixed_count {
            let ray = (0..n_vars)
                .map(|j| {
                    let mut z = 0x9E37_79B9_7F4A_7C15u64
                        .wrapping_mul(ray_idx.wrapping_add(1))
                        .wrapping_add(
                            (j as u64)
                                .wrapping_add(1)
                                .wrapping_mul(0xBF58_476D_1CE4_E5B9),
                        );
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    z ^= z >> 31;
                    (z & ((1u64 << 48) - 1)).max(1)
                })
                .collect();
            rays.push(ray);
        }
    }
    report.rays = rays.len();

    let primes: Vec<u64> = PRIMES_63
        .iter()
        .copied()
        .filter(|&p| p % 4 == 1 && !prime_divides_any_denom(model, effective, p))
        .take(2)
        .collect();
    report.primes = primes.len();
    if primes.is_empty() {
        let reason =
            "no prime ≡ 1 (mod 4) in the prime table is coprime to all rational denominators"
                .to_string();
        return (
            Verdict::Inconclusive {
                cause: crate::InconclusiveCause::Arithmetic,
                reason,
            },
            report,
        );
    }
    if local {
        if budget_exceeded() {
            return (budget_verdict(), report);
        }
        let with_i: Vec<(u64, u64)> = primes
            .iter()
            .filter_map(|&p| Some((p, imaginary_unit(p)?)))
            .collect();
        let verdict =
            manifold::check_manifolds(model, effective, &var_perm, &rays, &with_i, &mut report);
        if verdict.is_pass() && (model.spin.is_some() || model.symmetry.is_some()) {
            return (
                Verdict::Inconclusive {
                    cause: crate::InconclusiveCause::SymmetryCoverage,
                    reason: "the local manifold calculation checks unweighted spectra only".into(),
                },
                report,
            );
        }
        if verdict.is_pass() && (!model.dressed_probes.is_empty() || !effective.dressed.is_empty())
        {
            return (
                Verdict::Inconclusive {
                    cause: crate::InconclusiveCause::ManifoldDimension,
                    reason: "the manifold spectrum alone does not verify dressed observables"
                        .into(),
                },
                report,
            );
        }
        return (verdict, report);
    }
    let sectors = blocks(model, &layout);
    report.blocks = sectors.len();
    report.coverage = sectors
        .iter()
        .map(|s| BlockCoverage {
            first_state: s[0],
            dimension: s.len(),
            ..Default::default()
        })
        .collect();
    report.largest_block = sectors.iter().map(Vec::len).max().unwrap_or(0);
    let skipped = sectors.iter().filter(|s| s.len() > MAX_BLOCK).count();

    let mut incomplete = std::collections::BTreeSet::new();
    for &p in &primes {
        if budget_exceeded() {
            return (budget_verdict(), report);
        }
        let Some(i_unit) = imaginary_unit(p) else {
            incomplete.insert("no imaginary unit for a selected prime");
            continue;
        };
        for (block, states) in sectors
            .iter()
            .enumerate()
            .filter(|(_, s)| s.len() <= MAX_BLOCK)
        {
            if budget_exceeded() {
                return (budget_verdict(), report);
            }
            let n = states.len();
            let build = |terms: &[FermiTerm]| block_matrix(terms, states, &layout, p, i_unit);
            let h0 = match build(&model.h0) {
                Ok(m) => m,
                Err(BlockError::BadPrime) => {
                    return (
                        Verdict::Inconclusive {
                            cause: crate::InconclusiveCause::Arithmetic,
                            reason: format!("denominator divisible by selected prime {p}"),
                        },
                        report,
                    );
                }
                Err(BlockError::LeavesBlock(state)) => {
                    return (
                        fail(
                            name,
                            "H₀ leaves its own symmetry block".into(),
                            None,
                            OracleCounterexample::SwBlockViolation {
                                violation: "h0_leaves_block".to_string(),
                                monomial: None,
                                order: Some(0),
                                block_dim: n,
                                state_bits: Some(format!("{state:#b}")),
                                prime: p,
                            },
                        ),
                        report,
                    );
                }
            };
            let mut v = Vec::new();
            let mut exponents = Vec::new();
            for (exponent, terms) in perturbation_terms(model) {
                match build(terms) {
                    Ok(m) => {
                        v.push(m);
                        exponents.push(exponent);
                    }
                    Err(BlockError::BadPrime) => {
                        return (
                            Verdict::Inconclusive {
                                cause: crate::InconclusiveCause::Arithmetic,
                                reason: format!("denominator divisible by selected prime {p}"),
                            },
                            report,
                        );
                    }
                    Err(BlockError::LeavesBlock(state)) => {
                        let msg = "a perturbation leaves its symmetry block".to_string();
                        return (
                            fail(
                                name,
                                msg,
                                None,
                                OracleCounterexample::SwBlockViolation {
                                    violation: "perturbation_leaves_block".to_string(),
                                    monomial: Some(format!("{exponent:?}")),
                                    order: Some(exponent.iter().map(|&x| u32::from(x)).sum()),
                                    block_dim: n,
                                    state_bits: Some(format!("{state:#b}")),
                                    prime: p,
                                },
                            ),
                            report,
                        );
                    }
                }
            }
            let (mut weights, spin_sectors) =
                weights(model, states, &h0, &v, p, i_unit, &mut incomplete);
            let diagonal = |m: &Matrix| {
                m.iter()
                    .enumerate()
                    .all(|(i, x)| i % (n + 1) == 0 || *x == 0)
            };
            let eigenbasis = if diagonal(&h0) {
                None
            } else {
                eigen::Eigenbasis::of(&h0, n, p)
            };
            let rotate = |m: Matrix| match &eigenbasis {
                Some(basis) => basis.conjugate(&m, p),
                None => m,
            };
            let h0 = rotate(h0);
            let v: Vec<Matrix> = v.into_iter().map(rotate).collect();
            for (_, w) in &mut weights {
                *w = rotate(std::mem::take(w));
            }
            let coverage = &mut report.coverage[block];
            if coverage.weights == 0 || weights.len() < coverage.weights {
                coverage.weights = weights.len();
                coverage.spin_sectors = spin_sectors;
            }
            let mut eff: Vec<(&Vec<u8>, Matrix)> = Vec::new();
            for (exponent, terms) in &effective.terms {
                if budget_exceeded() {
                    return (budget_verdict(), report);
                }
                let degree: u32 = exponent.iter().map(|k| u32::from(*k)).sum();
                match build(terms).map(rotate) {
                    Ok(m) => {
                        // 1. Block diagonality: [H_eff_e, H₀] = 0.
                        report.comparisons += 1;
                        if matmul(&m, &h0, n, p) != matmul(&h0, &m, n, p) {
                            let monomial = effective.format_monomial(exponent);
                            let msg =
                                format!("the coefficient of {monomial} does not commute with H₀");
                            return (
                                fail(
                                    name,
                                    msg,
                                    Some(degree),
                                    OracleCounterexample::SwBlockViolation {
                                        violation: "non_commuting_h0".to_string(),
                                        monomial: Some(monomial),
                                        order: Some(degree),
                                        block_dim: n,
                                        state_bits: None,
                                        prime: p,
                                    },
                                ),
                                report,
                            );
                        }
                        eff.push((exponent, m));
                    }
                    Err(BlockError::BadPrime) => {
                        return (
                            Verdict::Inconclusive {
                                cause: crate::InconclusiveCause::Arithmetic,
                                reason: format!("denominator divisible by selected prime {p}"),
                            },
                            report,
                        );
                    }
                    Err(BlockError::LeavesBlock(state)) => {
                        let monomial = effective.format_monomial(exponent);
                        let msg = format!(
                            "the coefficient of {monomial} maps the state {state:#b} out of its symmetry block"
                        );
                        return (
                            fail(
                                name,
                                msg,
                                Some(degree),
                                OracleCounterexample::SwBlockViolation {
                                    violation: "effective_leaves_block".to_string(),
                                    monomial: Some(monomial),
                                    order: Some(degree),
                                    block_dim: n,
                                    state_bits: Some(format!("{state:#b}")),
                                    prime: p,
                                },
                            ),
                            report,
                        );
                    }
                }
            }

            // 2. Trace identities along each ray.
            for ray in &rays {
                if budget_exceeded() {
                    return (budget_verdict(), report);
                }
                let zero = vec![0u64; n * n];
                let mut bare = vec![h0.clone()];
                for (exponent, vj) in exponents.iter().zip(&v) {
                    let (degree, weight) = ray_term(exponent, ray, p);
                    if degree > order || weight == 0 {
                        continue;
                    }
                    if bare.len() <= degree {
                        bare.resize(degree + 1, zero.clone());
                    }
                    for (slot, x) in bare[degree].iter_mut().zip(vj) {
                        *slot = add(*slot, mul(*x, weight, p), p);
                    }
                }
                let mut dressed = vec![zero.clone(); order + 1];
                dressed[0] = h0.clone();
                for (exponent, m) in &eff {
                    let degree: usize = exponent.iter().map(|k| usize::from(*k)).sum();
                    if degree > order {
                        continue;
                    }
                    let weight = exponent.iter().zip(&var_perm).fold(1u64, |acc, (k, &pos)| {
                        mul(acc, pow(ray[pos] % p, u64::from(*k), p), p)
                    });
                    for (slot, x) in dressed[degree].iter_mut().zip(m) {
                        *slot = add(*slot, mul(*x, weight, p), p);
                    }
                }
                if diagonal(&h0) {
                    if let Some(failure) = (SplittingCheck { name, ray, p }).dense(
                        &h0,
                        &bare[1..],
                        &dressed,
                        n,
                        &mut report,
                    ) {
                        return (failure, report);
                    }
                } else {
                    incomplete.insert(
                        "H₀ has no eigenbasis modulo a selected prime, which prevents the manifold splitting check",
                    );
                }
                let series_mul = |a: &[Matrix], b: &[Matrix]| -> Vec<Matrix> {
                    let mut out = vec![zero.clone(); order + 1];
                    for (i, x) in a.iter().enumerate() {
                        for (j, y) in b.iter().enumerate().take(order + 1 - i.min(order)) {
                            if i + j > order {
                                continue;
                            }
                            let prod = matmul(x, y, n, p);
                            for (slot, z) in out[i + j].iter_mut().zip(&prod) {
                                *slot = add(*slot, *z, p);
                            }
                        }
                    }
                    out
                };
                let (mut pb, mut pd) = (bare.clone(), dressed.clone());
                for power in 1..=MAX_POWER {
                    if budget_exceeded() {
                        return (budget_verdict(), report);
                    }
                    for (word, w) in &weights {
                        for (d, dressed_d) in pd.iter().enumerate() {
                            report.comparisons += 1;
                            let lhs = pb.get(d).map_or(0, |m| trace_of_product(w, m, n, p));
                            let rhs = trace_of_product(w, dressed_d, n, p);
                            if lhs == rhs {
                                continue;
                            }
                            let msg = if word == "1" {
                                format!(
                                    "Tr H^{power} and Tr H_eff^{power} differ at order {d} in a block of dimension {n}: the effective Hamiltonian is not unitarily equivalent to H at that order"
                                )
                            } else {
                                format!(
                                    "Tr {word}·H^{power} and Tr {word}·H_eff^{power} differ at order {d} in a block of dimension {n}: the levels of the effective Hamiltonian sit in the wrong irreps of the symmetry at that order"
                                )
                            };
                            return (
                                fail(
                                    name,
                                    msg,
                                    Some(d as u32),
                                    OracleCounterexample::SwTraceMismatch {
                                        weight_word: word.clone(),
                                        power,
                                        order: d as u32,
                                        block_dim: n,
                                        ray: ray.clone(),
                                        prime: p,
                                        bare_trace_mod_p: lhs,
                                        dressed_trace_mod_p: rhs,
                                    },
                                ),
                                report,
                            );
                        }
                    }
                    if power < MAX_POWER {
                        pb = series_mul(&pb, &bare);
                        pd = series_mul(&pd, &dressed);
                    }
                }
            }
        }
    }
    if !incomplete.is_empty() {
        return (
            Verdict::Inconclusive {
                cause: crate::InconclusiveCause::SymmetryCoverage,
                reason: incomplete.into_iter().collect::<Vec<_>>().join("; "),
            },
            report,
        );
    }
    if skipped > 0 {
        let reason = format!(
            "{skipped} symmetry block(s) exceed dimension {MAX_BLOCK} and were not checked; the others agree"
        );
        return (
            Verdict::Inconclusive {
                cause: crate::InconclusiveCause::ManifoldDimension,
                reason,
            },
            report,
        );
    }
    if budget_exceeded() {
        return (budget_verdict(), report);
    }
    if let Err(verdict) = probes::check(&layout, effective, &var_perm, &rays, &primes, &mut report)
    {
        return (verdict, report);
    }
    (Verdict::Pass, report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use weyl_sir::{ClusterSymmetry, SpinRotations};

    fn term(c: i64, create: &[u32], annihilate: &[u32]) -> FermiTerm {
        FermiTerm {
            coeff: weyl_canonical::CRational::new(Rational::from_i64(c), Rational::zero()),
            create: create.to_vec(),
            annihilate: annihilate.to_vec(),
            bose: Vec::new(),
            spin: Vec::new(),
        }
    }

    fn model(modes: usize, v: Vec<FermiTerm>) -> FermiSwModel {
        FermiSwModel {
            physical: Default::default(),
            kind: Default::default(),
            higher: Vec::new(),
            name: "H_eff".into(),
            modes: (0..modes).map(|m| format!("c_{m}").into()).collect(),
            h0: vec![],
            perturbations: vec![("t".into(), v)],
            order: 1,
            symmetry: None,
            spin: None,
            bose_modes: Vec::new(),
            bose_max_occ: Vec::new(),
            host: None,
            spins: Vec::new(),
            geometry: Default::default(),
            lattice: None,
            probes: Vec::new(),
            dressed_probes: Vec::new(),
        }
    }

    fn effective(model: &FermiSwModel, first: Vec<FermiTerm>) -> EffectiveHamiltonian {
        EffectiveHamiltonian {
            name: "H_eff".into(),
            vars: vec!["t".into()],
            order: 1,
            modes: model.modes.clone(),
            bose_modes: Vec::new(),
            spins: Vec::new(),
            terms: vec![(vec![1], first)],
            transfers: vec![],
            reduced: None,
            dressed: Default::default(),
            generator_poles: Vec::new(),
            cell: None,
        }
    }

    #[test]
    fn dressing_is_checked_even_when_the_spectrum_is_unchanged() {
        let hop = vec![term(1, &[0], &[1]), term(1, &[1], &[0])];
        let mut m = model(2, hop.clone());
        m.h0 = vec![term(1, &[0], &[0])];
        let number = vec![(vec![0], m.h0.clone())];
        m.dressed_probes.push(("N".into(), number.clone()));
        let mut h = effective(&m, vec![]);
        h.dressed.insert("N".into(), number);
        assert!(matches!(check_sw_spectrum(&m, &h).0, Verdict::Fail(_)));
        h.dressed.get_mut("N").unwrap().push((
            vec![1],
            hop.into_iter()
                .map(|mut t| {
                    t.coeff = -t.coeff;
                    t
                })
                .collect(),
        ));
        assert!(check_sw_spectrum(&m, &h).0.is_pass());
    }

    #[test]
    fn assembly_respects_fermion_orientation_across_the_periodic_seam() {
        // Spinless pairing with H₀ = 0. Reversing the site numbering in
        // the verified dimer reverses both exterior products.
        let pair = |a, b, c| [term(c, &[a, b], &[]), term(-c, &[], &[a, b])];
        let lattice = weyl_sir::SwLattice {
            dims: (3, 1),
            per_cell: 1,
        };
        let mut host = model(3, [pair(0, 1, 1), pair(1, 2, 1), pair(0, 2, -1)].concat());
        host.lattice = Some(lattice);
        let mut dimer = model(2, pair(0, 1, -1).to_vec());
        dimer.geometry.sites = 2;
        let verified = effective(&dimer, pair(0, 1, -1).to_vec());
        let mut cell = effective(&dimer, pair(0, 1, 1).to_vec());
        cell.cell = Some(weyl_sir::CellModes {
            fermion_at: vec![(0, 0, 0, 0), (1, 0, 0, 0)],
            ..Default::default()
        });
        let clusters = [(dimer, verified)];
        let check =
            |h: &EffectiveHamiltonian| check_lattice_assembly(&host, lattice, h, &clusters, 1);
        assert_eq!(check(&cell), Verdict::Pass);
        assert!(matches!(
            check_lattice_assembly(&host, lattice, &cell, &[], 1),
            Verdict::Inconclusive { .. }
        ));
        assert!(matches!(
            check_lattice_assembly(&host, lattice, &cell, &clusters, 99),
            Verdict::Inconclusive {
                cause: crate::InconclusiveCause::ResourceLimit,
                ..
            }
        ));
        for mutation in 0..4 {
            let mut bad = cell.clone();
            match mutation {
                0 => bad.terms[0].1[0].coeff = weyl_canonical::CRational::ratio(3, 2),
                1 => bad.terms[0].1.truncate(1),
                2 => bad.terms[0].1[0].create.reverse(),
                _ => bad.cell.as_mut().unwrap().fermion_at[1].0 = 2,
            }
            assert!(
                matches!(check(&bad),Verdict::Fail(d) if d.oracle=="sw_lattice_assembly" && d.first_bad_order==Some(1))
            );
        }
    }

    #[test]
    fn levels_in_the_wrong_irrep_are_caught() {
        // Two sites, H₀ = 0: H_eff = V exactly. The bonding orbital (even under the site
        // exchange P) is at −1, the antibonding one (odd) at +1.
        let hop = vec![term(-1, &[0], &[1]), term(-1, &[1], &[0])];
        let mut m = model(2, hop.clone());
        assert!(matches!(
            check_sw_spectrum(&m, &effective(&m, vec![])).0,
            Verdict::Fail(_)
        ));
        let flipped: Vec<FermiTerm> = hop
            .iter()
            .map(|t| term(1, &t.create, &t.annihilate))
            .collect();
        // −V has the same spectrum: without the symmetry the traces cannot tell.
        assert!(
            check_sw_spectrum(&m, &effective(&m, flipped.clone()))
                .0
                .is_pass()
        );
        m.symmetry = Some(ClusterSymmetry {
            group: "P".into(),
            generators: vec![SymmetryGenerator {
                name: "P".into(),
                antilinear: false,
                images: vec![(0, vec![term(1, &[], &[1])]), (1, vec![term(1, &[], &[0])])],
            }],
        });
        let (verdict, report) = check_sw_spectrum(&m, &effective(&m, hop));
        assert!(verdict.is_pass(), "{verdict:?}");
        assert!(report.coverage.iter().any(|b| b.weights == 2));
        match check_sw_spectrum(&m, &effective(&m, flipped)).0 {
            Verdict::Fail(d) => assert!(d.message.contains("Tr P·H^1"), "{}", d.message),
            other => panic!("expected a failure, got {other:?}"),
        }
    }

    #[test]
    fn levels_in_the_wrong_spin_multiplet_are_caught() {
        // Modes 0 = c↑₁, 1 = c↓₁, 2 = c↑₂, 3 = c↓₂. V = S₁·S₂: singlet −¾, triplet ¼.
        // The term (create [a, b], annihilate [c, d]) is c†_a c†_b c_c c_d.
        let n = |a: u32, b: u32| term(1, &[a, b], &[b, a]);
        let quarter = |t: FermiTerm, q: i64| FermiTerm {
            coeff: &t.coeff * &weyl_canonical::CRational::ratio(q, 4),
            ..t
        };
        // S^z₁S^z₂ = ¼(n↑₁ − n↓₁)(n↑₂ − n↓₂), with n_a n_b = c†_a c†_b c_b c_a.
        let szsz = vec![
            quarter(n(0, 2), 1),
            quarter(n(1, 3), 1),
            quarter(n(0, 3), -1),
            quarter(n(1, 2), -1),
        ];
        // ½(S⁺₁S⁻₂ + S⁻₁S⁺₂): c†↑₁c↓₁ c†↓₂c↑₂ = c†↑₁c†↓₂ c↑₂c↓₁, and its adjoint.
        let flip = |a: u32, b: u32, c: u32, d: u32| FermiTerm {
            coeff: weyl_canonical::CRational::ratio(1, 2),
            ..term(0, &[a, b], &[c, d])
        };
        let mut heisenberg = szsz.clone();
        heisenberg.push(flip(0, 3, 2, 1));
        heisenberg.push(flip(1, 2, 3, 0));
        // The same levels in every block, but diagonal: −¾ on |↑,↓⟩, ¼ on |↓,↑⟩.
        // ½(n↓₁n↑₂ − n↑₁n↓₂) restricted to singly occupied sites, so that it vanishes
        // outside half filling: n_A for a set A of modes is c†_A c_{reverse A}.
        let nn = |modes: &[u32], c: i64| {
            let rev: Vec<u32> = modes.iter().rev().copied().collect();
            FermiTerm {
                coeff: weyl_canonical::CRational::ratio(c, 2),
                ..term(0, modes, &rev)
            }
        };
        let mut ising = szsz;
        ising.extend([
            nn(&[1, 2], 1),
            nn(&[0, 1, 2], -1),
            nn(&[1, 2, 3], -1),
            nn(&[0, 3], -1),
            nn(&[0, 1, 3], 1),
            nn(&[0, 2, 3], 1),
        ]);
        let mut m = model(4, heisenberg.clone());
        assert!(
            check_sw_spectrum(&m, &effective(&m, ising.clone()))
                .0
                .is_pass()
        );
        m.spin = Some(SpinRotations {
            group: "𝒮".into(),
            doublets: vec![(0, 1), (2, 3)],
        });
        let (verdict, report) = check_sw_spectrum(&m, &effective(&m, heisenberg));
        assert!(verdict.is_pass(), "{verdict:?}");
        assert!(report.coverage.iter().any(|b| b.weights == 2));
        match check_sw_spectrum(&m, &effective(&m, ising)).0 {
            Verdict::Fail(d) => assert!(d.message.contains("Tr S⃗²·H^1"), "{}", d.message),
            other => panic!("expected a failure, got {other:?}"),
        }
    }

    #[test]
    fn five_parameter_rays_distinguish_first_and_fifth_variables() {
        let diag = vec![term(1, &[0], &[0])];
        let m = FermiSwModel {
            physical: Default::default(),
            kind: Default::default(),
            higher: Vec::new(),
            name: "H_eff".into(),
            modes: vec!["c_0".into(), "c_1".into()],
            h0: vec![],
            perturbations: vec![
                ("x1".into(), diag.clone()),
                ("x2".into(), vec![]),
                ("x3".into(), vec![]),
                ("x4".into(), vec![]),
                ("x5".into(), vec![]),
            ],
            order: 1,
            symmetry: None,
            spin: None,
            bose_modes: Vec::new(),
            bose_max_occ: Vec::new(),
            host: None,
            spins: Vec::new(),
            geometry: Default::default(),
            lattice: None,
            probes: Vec::new(),
            dressed_probes: Vec::new(),
        };
        let wrong = EffectiveHamiltonian {
            name: "H_eff".into(),
            modes: m.modes.clone(),
            bose_modes: Vec::new(),
            spins: Vec::new(),
            vars: m.perturbations.iter().map(|(v, _)| v.clone()).collect(),
            order: 1,
            terms: vec![(vec![0, 0, 0, 0, 1], diag)],
            reduced: None,
            dressed: Default::default(),
            generator_poles: Vec::new(),
            cell: None,
            transfers: vec![],
        };
        assert!(matches!(check_sw_spectrum(&m, &wrong).0, Verdict::Fail(_)));
    }

    #[test]
    fn sw_diagonalize_rejects_large_mode_count_without_enumerating() {
        let modes = 64;
        let sites = modes / 2;
        let m = FermiSwModel {
            physical: Default::default(),
            kind: Default::default(),
            higher: Vec::new(),
            name: "H_eff".into(),
            modes: (0..modes).map(|i| format!("c_{i}").into()).collect(),
            h0: vec![],
            perturbations: vec![("t".into(), vec![])],
            order: 1,
            symmetry: None,
            spin: Some(SpinRotations {
                group: "𝒮".into(),
                doublets: (0..sites as u32).map(|i| (2 * i, 2 * i + 1)).collect(),
            }),
            bose_modes: Vec::new(),
            bose_max_occ: Vec::new(),
            host: None,
            spins: Vec::new(),
            geometry: Default::default(),
            lattice: None,
            probes: Vec::new(),
            dressed_probes: Vec::new(),
        };
        let eff = EffectiveHamiltonian {
            name: "H_eff".into(),
            modes: m.modes.clone(),
            bose_modes: Vec::new(),
            spins: Vec::new(),
            vars: vec!["t".into()],
            order: 1,
            terms: vec![],
            reduced: None,
            dressed: Default::default(),
            generator_poles: Vec::new(),
            cell: None,
            transfers: vec![],
        };
        assert!(diagonalize_sw(&m, &eff, Rational::new_i64(1, 10).unwrap()).is_err());
    }

    #[test]
    fn sw_diagonalize_rejects_multi_orbital_cluster() {
        let m = FermiSwModel {
            physical: Default::default(),
            kind: Default::default(),
            higher: Vec::new(),
            name: "H_eff".into(),
            modes: (0..8).map(|i| format!("c_{i}").into()).collect(),
            h0: vec![],
            perturbations: vec![("t".into(), vec![])],
            order: 2,
            symmetry: None,
            spin: Some(SpinRotations {
                group: "𝒮".into(),
                doublets: (0..4).map(|i| (2 * i, 2 * i + 1)).collect(),
            }),
            bose_modes: Vec::new(),
            bose_max_occ: Vec::new(),
            host: None,
            spins: Vec::new(),
            geometry: weyl_sir::ClusterGeometry {
                sites: 2,
                bonds: vec![(0, 1)],
                fermion_site: vec![0, 0, 0, 0, 1, 1, 1, 1],
                boson_site: Vec::new(),
                spin_site: Vec::new(),
            },
            lattice: None,
            probes: Vec::new(),
            dressed_probes: Vec::new(),
        };
        let eff = EffectiveHamiltonian {
            name: "H_eff".into(),
            modes: m.modes.clone(),
            bose_modes: Vec::new(),
            spins: Vec::new(),
            vars: vec!["t".into()],
            order: 2,
            terms: vec![],
            reduced: None,
            dressed: Default::default(),
            generator_poles: Vec::new(),
            cell: None,
            transfers: vec![],
        };
        assert!(diagonalize_sw(&m, &eff, Rational::new_i64(1, 10).unwrap()).is_err());
    }

    fn with_bose(mut t: FermiTerm, bose: &[(u32, u16, u16)]) -> FermiTerm {
        t.bose = bose
            .iter()
            .map(|&(mode, create, annihilate)| weyl_sir::BosePower {
                mode,
                create,
                annihilate,
            })
            .collect();
        t
    }

    fn scaled(c: (i64, i64), t: FermiTerm) -> FermiTerm {
        FermiTerm {
            coeff: weyl_canonical::CRational::ratio(c.0, c.1),
            ..t
        }
    }

    /// Phonon-assisted hopping on a dimer, `H₀ = a†a + 3 n₂`, `V = g (c†₁ c₂ a† + h.c.)`:
    /// second order shifts `|c₂, n⟩` by `g²(n+1)/2` and `|c₁, n⟩` by `−g² n/2`.
    fn phonon_dimer(second: Vec<FermiTerm>) -> (FermiSwModel, EffectiveHamiltonian) {
        let model = FermiSwModel {
            physical: Default::default(),
            kind: Default::default(),
            higher: Vec::new(),
            name: "H_eff".into(),
            modes: vec!["c_1".into(), "c_2".into()],
            h0: vec![
                with_bose(term(1, &[], &[]), &[(0, 1, 1)]),
                term(3, &[1], &[1]),
            ],
            perturbations: vec![(
                "g".into(),
                vec![
                    with_bose(term(1, &[0], &[1]), &[(0, 1, 0)]),
                    with_bose(term(1, &[1], &[0]), &[(0, 0, 1)]),
                ],
            )],
            order: 3,
            symmetry: None,
            spin: None,
            bose_modes: vec!["a_1".into()],
            bose_max_occ: Vec::new(),
            host: None,
            spins: Vec::new(),
            geometry: Default::default(),
            lattice: None,
            probes: Vec::new(),
            dressed_probes: Vec::new(),
        };
        let effective = EffectiveHamiltonian {
            name: "H_eff".into(),
            vars: vec!["g".into()],
            order: 2,
            modes: model.modes.clone(),
            bose_modes: model.bose_modes.clone(),
            spins: Vec::new(),
            terms: vec![(vec![2], second)],
            transfers: vec![],
            reduced: None,
            dressed: Default::default(),
            generator_poles: Vec::new(),
            cell: None,
        };
        (model, effective)
    }

    fn phonon_dimer_second_order(n2_shift: (i64, i64)) -> Vec<FermiTerm> {
        vec![
            scaled((-1, 2), with_bose(term(1, &[0], &[0]), &[(0, 1, 1)])),
            scaled((1, 2), term(1, &[0, 1], &[0, 1])),
            scaled(n2_shift, term(1, &[1], &[1])),
            scaled((1, 2), with_bose(term(1, &[1], &[1]), &[(0, 1, 1)])),
        ]
    }

    #[test]
    fn phonon_assisted_hopping_is_checked_manifold_by_manifold() {
        let (model, good) = phonon_dimer(phonon_dimer_second_order((1, 2)));
        let (verdict, report) = check_sw_spectrum(&model, &good);
        assert_eq!(verdict, Verdict::Pass, "{report:?}");
        assert!(report.blocks >= 3, "{report:?}");
        assert_eq!(check_sw_footprint(&model, &good).0, Verdict::Pass);
        // The zero-point shift of |c₂, 0⟩ is g²/2, not g²/3.
        let (model, wrong) = phonon_dimer(phonon_dimer_second_order((1, 3)));
        match check_sw_spectrum(&model, &wrong).0 {
            Verdict::Fail(diag) => {
                assert!(diag.message.contains("H₀ manifold"), "{}", diag.message)
            }
            other => panic!("expected a trace mismatch, got {other:?}"),
        }
        // A phonon-number-changing term does not commute with H₀.
        let mut leaking = phonon_dimer_second_order((1, 2));
        leaking.push(with_bose(term(1, &[1], &[1]), &[(0, 1, 0)]));
        let (model, leaking) = phonon_dimer(leaking);
        match check_sw_spectrum(&model, &leaking).0 {
            Verdict::Fail(diag) => assert!(
                diag.message.contains("does not commute with H₀"),
                "{}",
                diag.message
            ),
            other => panic!("expected a block violation, got {other:?}"),
        }
    }

    #[test]
    fn clusters_beyond_twenty_modes_use_the_local_check() {
        // 22 modes, H₀ = n₀, V = c†₀ c₁ + c†₁ c₀: H_eff = n₀ + t² (n₀ − n₁).
        let modes = 22;
        let mut m = model(modes, vec![term(1, &[0], &[1]), term(1, &[1], &[0])]);
        m.h0 = vec![term(1, &[0], &[0])];
        let eff = |n0: i64| EffectiveHamiltonian {
            name: "H_eff".into(),
            vars: vec!["t".into()],
            order: 2,
            modes: m.modes.clone(),
            bose_modes: Vec::new(),
            spins: Vec::new(),
            terms: vec![(vec![2], vec![term(n0, &[0], &[0]), term(-1, &[1], &[1])])],
            transfers: vec![],
            reduced: None,
            dressed: Default::default(),
            generator_poles: Vec::new(),
            cell: None,
        };
        let (verdict, report) = check_sw_spectrum(&m, &eff(1));
        assert_eq!(verdict, Verdict::Pass, "{report:?}");
        assert!(report.blocks >= 2);
        assert_eq!(check_sw_footprint(&m, &eff(1)).0, Verdict::Pass);
        assert!(matches!(check_sw_spectrum(&m, &eff(2)).0, Verdict::Fail(_)));
    }

    #[test]
    fn monomials_beyond_every_connected_chain_fail_the_footprint() {
        // Open chain 0–1–2–3, H₀ = Σ n_i (each term reads one mode), V = Σ_bonds hopping.
        let bonds = [(0, 1), (1, 2), (2, 3)];
        let hop: Vec<FermiTerm> = bonds
            .iter()
            .flat_map(|&(a, b)| [term(1, &[a], &[b]), term(1, &[b], &[a])])
            .collect();
        let mut m = model(4, hop);
        m.h0 = (0..4).map(|i| term(1, &[i], &[i])).collect();
        let eff = |terms: Vec<(Vec<u8>, Vec<FermiTerm>)>| EffectiveHamiltonian {
            name: "H_eff".into(),
            vars: vec!["t".into()],
            order: 3,
            modes: m.modes.clone(),
            bose_modes: Vec::new(),
            spins: Vec::new(),
            terms,
            transfers: vec![],
            reduced: None,
            dressed: Default::default(),
            generator_poles: Vec::new(),
            cell: None,
        };
        // Two bonds sharing site 1 reach 0 and 2; the constant H₀ part is always allowed.
        let near = eff(vec![
            (vec![0], vec![term(1, &[0], &[0])]),
            (
                vec![2],
                vec![term(1, &[0], &[2]), term(1, &[1, 2], &[2, 1])],
            ),
            (vec![3], vec![term(1, &[0], &[3])]),
        ]);
        let (verdict, report) = check_sw_footprint(&m, &near);
        assert_eq!(verdict, Verdict::Pass, "{report:?}");
        assert_eq!(report.monomials, 4);
        assert_eq!(report.largest, 4);
        // At t² no chain of two bonds spans 0…3.
        let far = eff(vec![(vec![2], vec![term(1, &[0], &[3])])]);
        match check_sw_footprint(&m, &far).0 {
            Verdict::Fail(d) => {
                assert!(d.message.contains("no chain of 2"), "{}", d.message);
                assert!(d.message.contains("{c_0, c_3}"), "{}", d.message);
            }
            other => panic!("expected a failure, got {other:?}"),
        }
        // A fermion-odd perturbation breaks the commutation argument.
        let mut odd = m.clone();
        odd.perturbations[0].1.push(term(1, &[0], &[]));
        assert!(matches!(
            check_sw_footprint(&odd, &near).0,
            Verdict::Inconclusive { .. }
        ));
    }

    #[test]
    fn non_diagonal_h0_dresses_by_its_connected_modes() {
        // H₀ hops 1 ↔ 2, so ad_{H₀}^{-1} can spread anything touching 1 over {1, 2}:
        // V = n₀ n₁ makes c†₀ c†₂ c₂ c₀ reachable at first order, but not mode 3.
        let mut m = model(4, vec![term(1, &[0, 1], &[1, 0])]);
        m.h0 = vec![term(1, &[1], &[2]), term(1, &[2], &[1])];
        let eff = |t: FermiTerm| EffectiveHamiltonian {
            name: "H_eff".into(),
            vars: vec!["t".into()],
            order: 1,
            modes: m.modes.clone(),
            bose_modes: Vec::new(),
            spins: Vec::new(),
            terms: vec![(vec![1], vec![t])],
            transfers: vec![],
            reduced: None,
            dressed: Default::default(),
            generator_poles: Vec::new(),
            cell: None,
        };
        assert_eq!(
            check_sw_footprint(&m, &eff(term(1, &[0, 2], &[2, 0]))).0,
            Verdict::Pass
        );
        assert!(matches!(
            check_sw_footprint(&m, &eff(term(1, &[0, 3], &[3, 0]))).0,
            Verdict::Fail(_)
        ));
    }

    #[test]
    fn sw_spectrum_and_footprint_respect_expired_deadline() {
        let hop = vec![term(1, &[0], &[1]), term(1, &[1], &[0])];
        let m = model(2, hop.clone());
        let h = effective(&m, hop);
        let expired = Some(std::time::Instant::now());
        assert!(matches!(
            check_sw_spectrum_with_budget(&m, &h, expired).0,
            Verdict::Inconclusive {
                cause: crate::InconclusiveCause::ResourceLimit,
                ..
            }
        ));
        assert!(matches!(
            check_sw_footprint_with_budget(&m, &h, expired).0,
            Verdict::Inconclusive {
                cause: crate::InconclusiveCause::ResourceLimit,
                ..
            }
        ));
    }
}
