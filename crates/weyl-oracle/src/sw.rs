//! Independent check of a Schrieffer–Wolff effective Hamiltonian.
//!
//! The expansion claims `H_eff = e^S (H₀ + V) e^{−S}` as a formal power series, with
//! `[H_eff, H₀] = 0`. This oracle shares no code with the expansion: it rebuilds every
//! operator as a dense matrix on Fock space from the plain term lists, with its own
//! Jordan–Wigner signs, and tests the two consequences that do not need `S`:
//!
//! 1. every coefficient of `H_eff` commutes with `H₀`;
//! 2. `Tr H(t)^k = Tr H_eff(t)^k` through `t^order` for `k = 1 … K`, along several rays
//!    `x_j = r_j t` in parameter space, separately in every symmetry block.
//!
//! Arithmetic is exact modulo 63-bit primes `p ≡ 1 (mod 4)` (so that `i` exists), at
//! more than one prime: a rational identity that fails is caught unless every prime
//! divides the defect. The trace identities are necessary for isospectrality, not
//! sufficient; together with block diagonality they pin the spectrum sector by sector
//! up to the tested power.

use weyl_hir::{EffectiveHamiltonian, FermiSwModel, FermiTerm};
use weyl_num::{PRIMES_63, Rational, mod_inv_u64};

use crate::{OracleDiag, Verdict};

/// What the check covered, for telemetry.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SwSpectrumReport {
    pub blocks: usize,
    pub largest_block: usize,
    pub powers: u32,
    pub rays: usize,
    pub primes: usize,
    pub comparisons: u64,
}

/// Blocks above this dimension are not multiplied out.
const MAX_BLOCK: usize = 512;
const MAX_POWER: u32 = 4;

fn mul(a: u64, b: u64, p: u64) -> u64 {
    (u128::from(a) * u128::from(b) % u128::from(p)) as u64
}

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
fn act(term: &FermiTerm, state: u64) -> Option<(u64, bool)> {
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

/// The matrix of an operator on the span of `states`; `Err` with the offending state if
/// the operator leaves the span.
fn block_matrix(terms: &[FermiTerm], states: &[u64], p: u64, i_unit: u64) -> Result<Matrix, u64> {
    let n = states.len();
    let mut m = vec![0u64; n * n];
    for term in terms {
        let (Some(re), Some(im)) = (residue(&term.re, p), residue(&term.im, p)) else {
            continue;
        };
        let coeff = add(re, mul(im, i_unit, p), p);
        for (col, &state) in states.iter().enumerate() {
            let Some((image, negative)) = act(term, state) else {
                continue;
            };
            let row = states.binary_search(&image).map_err(|_| state)?;
            let value = if negative { (p - coeff) % p } else { coeff };
            m[row * n + col] = add(m[row * n + col], value, p);
        }
    }
    Ok(m)
}

/// Connected components of Fock space under the terms of `H₀` and `V`.
fn blocks(model: &FermiSwModel) -> Vec<Vec<u64>> {
    let dim = 1usize << model.modes.len();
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
        .chain(model.perturbations.iter().flat_map(|(_, terms)| terms));
    for term in all_terms {
        for state in 0..dim as u64 {
            if let Some((image, _)) = act(term, state) {
                let (a, b) = (find(&mut parent, state as u32), find(&mut parent, image as u32));
                if a != b {
                    parent[a as usize] = b;
                }
            }
        }
    }
    let mut groups: std::collections::BTreeMap<u32, Vec<u64>> = std::collections::BTreeMap::new();
    for state in 0..dim as u32 {
        let root = find(&mut parent, state);
        groups.entry(root).or_default().push(u64::from(state));
    }
    groups.into_values().collect()
}

fn fail(observable: &str, message: String, first_bad_order: Option<u32>) -> Verdict {
    Verdict::Fail(OracleDiag {
        oracle: "sw_spectrum".to_string(),
        observable: observable.to_string(),
        message,
        residual_slope: None,
        expected_slope: None,
        first_bad_order,
        precision: Default::default(),
        hints: vec![
            "the check rebuilds H and H_eff as Fock-space matrices and does not use the generator".to_string(),
        ],
    })
}

/// Check `effective` against the microscopic `model`.
pub fn check_sw_spectrum(
    model: &FermiSwModel,
    effective: &EffectiveHamiltonian,
) -> (Verdict, SwSpectrumReport) {
    let mut report = SwSpectrumReport::default();
    let name = effective.name.as_str();
    if model.modes.len() > 20 {
        let reason = format!("{} modes are beyond the dense reference", model.modes.len());
        return (Verdict::Inconclusive { reason }, report);
    }
    let order = effective.order as usize;
    let n_vars = model.perturbations.len();
    let sectors = blocks(model);
    report.blocks = sectors.len();
    report.largest_block = sectors.iter().map(Vec::len).max().unwrap_or(0);
    report.powers = MAX_POWER;
    let skipped = sectors.iter().filter(|s| s.len() > MAX_BLOCK).count();

    // Rays x_j = r_j t: the diagonal, and two with distinct small integer weights.
    let rays: Vec<Vec<u64>> = [[1u64, 1, 1, 1], [1, 2, 3, 5], [3, 1, 4, 2]]
        .iter()
        .take(if n_vars == 1 { 1 } else { 3 })
        .map(|r| (0..n_vars).map(|j| r[j % 4]).collect())
        .collect();
    report.rays = rays.len();

    let primes: Vec<u64> = PRIMES_63.iter().copied().filter(|p| p % 4 == 1).take(2).collect();
    report.primes = primes.len();
    if primes.is_empty() {
        let reason = "no prime ≡ 1 (mod 4) in the prime table".to_string();
        return (Verdict::Inconclusive { reason }, report);
    }

    for &p in &primes {
        let Some(i_unit) = imaginary_unit(p) else {
            continue;
        };
        for states in sectors.iter().filter(|s| s.len() <= MAX_BLOCK) {
            let n = states.len();
            let build = |terms: &[FermiTerm]| block_matrix(terms, states, p, i_unit);
            let Ok(h0) = build(&model.h0) else {
                return (fail(name, "H₀ leaves its own symmetry block".into(), None), report);
            };
            let mut v = Vec::new();
            for (_, terms) in &model.perturbations {
                match build(terms) {
                    Ok(m) => v.push(m),
                    Err(_) => {
                        let msg = "a perturbation leaves its symmetry block".to_string();
                        return (fail(name, msg, None), report);
                    }
                }
            }
            let mut eff: Vec<(&Vec<u8>, Matrix)> = Vec::new();
            for (exponent, terms) in &effective.terms {
                let degree: u32 = exponent.iter().map(|k| u32::from(*k)).sum();
                match build(terms) {
                    Ok(m) => {
                        // 1. Block diagonality: [H_eff_e, H₀] = 0.
                        report.comparisons += 1;
                        if matmul(&m, &h0, n, p) != matmul(&h0, &m, n, p) {
                            let msg = format!(
                                "the coefficient of {} does not commute with H₀",
                                effective.format_monomial(exponent)
                            );
                            return (fail(name, msg, Some(degree)), report);
                        }
                        eff.push((exponent, m));
                    }
                    Err(state) => {
                        let msg = format!(
                            "the coefficient of {} maps the state {state:#b} out of its symmetry block",
                            effective.format_monomial(exponent)
                        );
                        return (fail(name, msg, Some(degree)), report);
                    }
                }
            }

            // 2. Trace identities along each ray.
            for ray in &rays {
                let zero = vec![0u64; n * n];
                let mut bare = vec![h0.clone(), zero.clone()];
                for (j, vj) in v.iter().enumerate() {
                    for (slot, x) in bare[1].iter_mut().zip(vj) {
                        *slot = add(*slot, mul(*x, ray[j] % p, p), p);
                    }
                }
                let mut dressed = vec![zero.clone(); order + 1];
                dressed[0] = h0.clone();
                for (exponent, m) in &eff {
                    let degree: usize = exponent.iter().map(|k| usize::from(*k)).sum();
                    if degree > order {
                        continue;
                    }
                    let weight = exponent
                        .iter()
                        .zip(ray)
                        .fold(1u64, |acc, (k, r)| mul(acc, pow(*r % p, u64::from(*k), p), p));
                    for (slot, x) in dressed[degree].iter_mut().zip(m) {
                        *slot = add(*slot, mul(*x, weight, p), p);
                    }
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
                let trace = |m: &Matrix| (0..n).fold(0u64, |acc, i| add(acc, m[i * n + i], p));
                let (mut pb, mut pd) = (bare.clone(), dressed.clone());
                for power in 1..=MAX_POWER {
                    for (d, dressed_d) in pd.iter().enumerate() {
                        report.comparisons += 1;
                        let lhs = pb.get(d).map_or(0, &trace);
                        if lhs != trace(dressed_d) {
                            let msg = format!(
                                "Tr H^{power} and Tr H_eff^{power} differ at order {d} in a block of dimension {n}: the effective Hamiltonian is not unitarily equivalent to H at that order"
                            );
                            return (fail(name, msg, Some(d as u32)), report);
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
    if skipped > 0 {
        let reason = format!(
            "{skipped} symmetry block(s) exceed dimension {MAX_BLOCK} and were not checked; the others agree"
        );
        return (Verdict::Inconclusive { reason }, report);
    }
    (Verdict::Pass, report)
}
