//! The unreduced control of the ED oracle.
//!
//! The oracle diagonalizes a Hamiltonian reduced by its own stabilizer algebra. Before a
//! verdict from that reduction is trusted, the same sector energies are computed once
//! without it: the microscopic Hamiltonian is taken from the HIR as a TIR `MatVec`
//! kernel over the full `2^N` computational basis, compiled by the Cranelift backend,
//! and diagonalized by a Lanczos iteration that is kept in the sector by projecting with
//! the microscopic symmetry operators themselves. The full basis confines this to small
//! rings (`N = (2W + 2)·L ≤ 24`, so `L ≤ 4` at `W = 2`); it checks the reduction, not the
//! series.

#![cfg_attr(not(feature = "jit"), allow(unused_imports, dead_code))]

use std::collections::BTreeMap;

use smol_str::SmolStr;
use weyl_hir::HirModule;
use weyl_num::Rational;
use weyl_oracle::EdOracle;
use weyl_oracle::ed::{
    BlockHamiltonian, LanczosOpts, Momentum, MomentumBasis, Reference, Sector, lowest_eigenvalue,
};
use weyl_oracle::micro::{CssType, MicroModel, Reduced, eval_poly};
use weyl_tir::Precision;

/// One sector energy computed both ways.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ControlPoint {
    pub sector: String,
    pub reduced: f64,
    pub unreduced: f64,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ControlReport {
    pub size_l: u32,
    pub height_w: u32,
    pub qubits: usize,
    /// Pauli words in the compiled kernel.
    pub kernel_terms: usize,
    pub points: Vec<ControlPoint>,
    /// Largest difference between the two computations.
    pub max_difference: f64,
}

/// Agreement required between the reduced and the unreduced energies (both in `f64`).
pub const CONTROL_TOLERANCE: f64 = 1e-9;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn scaled_norm(v: &[f64]) -> f64 {
    let max_abs = v.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
    if max_abs == 0.0 || !max_abs.is_finite() {
        return max_abs;
    }
    let sum_sq: f64 = v
        .iter()
        .map(|&x| {
            let y = x / max_abs;
            y * y
        })
        .sum();
    max_abs * sum_sq.sqrt()
}

/// Lowest eigenvalue of the tridiagonal matrix `(alpha, beta)` by bisection on its Sturm
/// sequence, scaled by the largest entry magnitude so both very small and very large spectra
/// are resolved without underflow or overflow.
fn lowest_ritz(alpha: &[f64], beta: &[f64]) -> f64 {
    if alpha.is_empty() {
        return f64::NAN;
    }
    if alpha.iter().chain(beta).any(|x| !x.is_finite()) {
        return f64::NAN;
    }
    let scale = alpha.iter().chain(beta).fold(0.0f64, |m, x| m.max(x.abs()));
    if scale == 0.0 {
        return 0.0;
    }
    let (mut lo, mut hi) = (-3.0f64, 3.0f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        let mut below = false;
        let mut d = 1.0f64;
        for i in 0..alpha.len() {
            let off = if i == 0 {
                0.0
            } else {
                let b = beta[i - 1] / scale;
                b * b
            };
            d = alpha[i] / scale - mid - off / if d == 0.0 { f64::MIN_POSITIVE } else { d };
            if d < 0.0 {
                below = true;
                break;
            }
        }
        if below { hi = mid } else { lo = mid }
    }
    0.5 * (lo + hi) * scale
}

/// Compare the reduced solver with the unreduced Hamiltonian on an `l × w` cylinder at
/// the parameter point `at`, in the vacuum sector and in the one-particle sector of `band`
/// (or, without a name, of the particle a symmetry separates from the vacuum), both at
/// momentum zero.
/// Without the `jit` feature there is no fast full-space matvec, so no control is made.
#[cfg(not(feature = "jit"))]
pub fn unreduced_control(
    hir: &HirModule,
    l: u32,
    w: u32,
    at: &BTreeMap<SmolStr, Rational>,
    band: Option<&SmolStr>,
) -> Result<ControlReport, String> {
    unreduced_control_for_expand(hir, None, l, w, at, band)
}

#[cfg(not(feature = "jit"))]
pub fn unreduced_control_for_expand(
    _hir: &HirModule,
    _expand_name: Option<&str>,
    _l: u32,
    _w: u32,
    _at: &BTreeMap<SmolStr, Rational>,
    _band: Option<&SmolStr>,
) -> Result<ControlReport, String> {
    Err("weylc was built without the `jit` feature, which the unreduced control needs".into())
}

#[cfg(feature = "jit")]
pub fn unreduced_control(
    hir: &HirModule,
    l: u32,
    w: u32,
    at: &BTreeMap<SmolStr, Rational>,
    band: Option<&SmolStr>,
) -> Result<ControlReport, String> {
    unreduced_control_for_expand(hir, None, l, w, at, band)
}

#[cfg(feature = "jit")]
pub fn unreduced_control_for_expand(
    hir: &HirModule,
    expand_name: Option<&str>,
    l: u32,
    w: u32,
    at: &BTreeMap<SmolStr, Rational>,
    band: Option<&SmolStr>,
) -> Result<ControlReport, String> {
    let sir = match expand_name {
        Some(name) => weyl_hir::lower_sir_for_expand(hir, name),
        None => weyl_hir::lower_to_sir(hir).0,
    };
    let model = MicroModel::place(&sir, &hir.lattice, l as i32, w as i32)?;
    let n = model.n_qubits;
    let kernel =
        EdOracle::build_microscopic_matvec_for_expand(hir, expand_name, l, w, at, Precision::F64)?;
    let compiled = weyl_jit_clif::compile_matvec(&kernel).map_err(|e| e.to_string())?;
    let dim = compiled.basis_dim();

    // The conserved terms, straight from the microscopic words: those commuting with
    // every term, each at its eigenvalue of lowest energy.
    let mut active = Vec::new();
    for t in &model.terms {
        let c = eval_poly(&t.coeff, at)?;
        if !c.is_zero() {
            active.push((t, c));
        }
    }
    let anticommute = |a: &weyl_oracle::micro::MicroTerm, b: &weyl_oracle::micro::MicroTerm| {
        ((a.x & b.z).count_ones() + (a.z & b.x).count_ones()) % 2 == 1
    };
    let conserved: Vec<(bool, usize, f64)> = active
        .iter()
        .filter(|(t, _)| active.iter().all(|(u, _)| !anticommute(t, u)))
        .map(|(t, c)| {
            (
                t.css_type() == Some(CssType::X),
                (t.x | t.z) as usize,
                if *c < Rational::zero() { 1.0 } else { -1.0 },
            )
        })
        .collect();
    // Translation by one cell as a permutation of the computational basis.
    let translate: Vec<u32> = (0..dim)
        .map(|b| (0..n).fold(0usize, |acc, q| acc | (b >> q & 1) << model.shift[q]) as u32)
        .collect();

    let red = Reduced::new(&model, at)?;
    let mut references = vec![Reference::Vacuum];
    // The named particle, or the one a symmetry separates from the vacuum, if any.
    let band = band
        .cloned()
        .or_else(|| weyl_oracle::protocol::isolated_particle(&red, at).ok());
    if let Some(template) = band {
        references.push(Reference::Particle { template });
    }
    let mut points = Vec::new();
    for reference in &references {
        let sector = Sector::of(&red, reference, at)?;
        // Reduced energy.
        let perm = red
            .translation
            .as_ref()
            .and_then(|map| sector.translation(map))
            .ok_or("translation does not act on the reduced basis")?;
        let basis = MomentumBasis::new(&perm, l as usize, Momentum::Zero)?;
        let h = BlockHamiltonian::<f64>::new(&red, &sector, &basis, at)?;
        let start = basis.project(&sector.reference_state::<f64>(&red)?);
        let ev = lowest_eigenvalue(&h, start, None, &LanczosOpts::default())?;
        if !ev.converged {
            return Err(format!(
                "reduced Lanczos did not converge in {reference:?} (residual {:.2e} after {} iterations)",
                ev.residual, ev.iterations
            ));
        }
        let reduced = ev.value;

        // Unreduced energy: Lanczos in the full space, projected at every step onto the
        // conserved eigenvalues, the sector's symmetry eigenvalues and momentum zero.
        let symmetries: Vec<(usize, f64)> = sector
            .symmetry_words(&red)
            .into_iter()
            .zip(&sector.symmetry_values)
            .map(|(word, value)| (word as usize, f64::from(*value)))
            .collect();
        let project = |v: &[f64]| -> Vec<f64> {
            let mut out = v.to_vec();
            for &(is_x, mask, e) in &conserved {
                if is_x {
                    out = (0..dim)
                        .map(|b| 0.5 * (out[b] + e * out[b ^ mask]))
                        .collect();
                } else {
                    for (b, x) in out.iter_mut().enumerate() {
                        if ((b & mask).count_ones() % 2 == 1) != (e < 0.0) {
                            *x = 0.0;
                        }
                    }
                }
            }
            for &(mask, e) in &symmetries {
                for (b, x) in out.iter_mut().enumerate() {
                    if ((b & mask).count_ones() % 2 == 1) != (e < 0.0) {
                        *x = 0.0;
                    }
                }
            }
            let mut acc = out.clone();
            let mut cur = out;
            for _ in 1..l {
                let mut next = vec![0.0; dim];
                for (b, &x) in cur.iter().enumerate() {
                    next[translate[b] as usize] = x;
                }
                cur = next;
                acc.iter_mut().zip(&cur).for_each(|(a, c)| *a += c);
            }
            acc.iter_mut().for_each(|a| *a /= f64::from(l));
            acc
        };
        // A fixed start with weight on every basis state.
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let start: Vec<f64> = (0..dim)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect();
        let mut v = project(&start);
        let norm = scaled_norm(&v);
        if norm < 1e-9 {
            return Err(format!(
                "the sector of {reference:?} is empty in the full space"
            ));
        }
        v.iter_mut().for_each(|x| *x /= norm);
        let mut previous = vec![0.0; dim];
        let (mut alpha, mut beta): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
        let mut hv = vec![0.0; dim];
        let mut unreduced = f64::INFINITY;
        let mut converged = false;
        let mut op_scale = 0.0f64;
        for step in 0..400 {
            compiled.apply_f64(&v, &mut hv);
            let mut w = project(&hv);
            let a = dot(&w, &v);
            if !a.is_finite() {
                return Err(format!(
                    "unreduced control produced a non-finite diagonal in {reference:?}"
                ));
            }
            alpha.push(a);
            let b_prev = beta.last().copied().unwrap_or(0.0);
            for i in 0..dim {
                w[i] -= a * v[i] + b_prev * previous[i];
            }
            let b = scaled_norm(&w);
            if !b.is_finite() {
                return Err(format!(
                    "unreduced control produced a non-finite residual in {reference:?}"
                ));
            }
            op_scale = op_scale.max(a.abs()).max(b);
            let theta = lowest_ritz(&alpha, &beta);
            if !theta.is_finite() {
                return Err(format!(
                    "unreduced control produced a non-finite Ritz value in {reference:?}"
                ));
            }
            let tol_scale = op_scale.max(f64::MIN_POSITIVE);
            let settled = (theta - unreduced).abs() <= 1e-13 * tol_scale && step > 8;
            unreduced = theta;
            if settled || b <= 1e-12 * op_scale {
                converged = true;
                break;
            }
            beta.push(b);
            previous = std::mem::replace(&mut v, w.iter().map(|x| x / b).collect());
        }
        if !converged {
            return Err(format!(
                "unreduced control Lanczos did not converge in {reference:?}"
            ));
        }
        if !reduced.is_finite() || !unreduced.is_finite() {
            return Err(format!(
                "unreduced control produced a non-finite energy in {reference:?}"
            ));
        }
        points.push(ControlPoint {
            sector: format!("{reference:?}"),
            reduced,
            unreduced,
        });
    }
    let mut max_difference = 0.0f64;
    for p in &points {
        let diff = (p.reduced - p.unreduced).abs();
        if !diff.is_finite() {
            return Err(format!(
                "non-finite energy difference in control sector {}",
                p.sector
            ));
        }
        if diff > max_difference {
            max_difference = diff;
        }
    }
    Ok(ControlReport {
        size_l: l,
        height_w: w,
        qubits: n,
        kernel_terms: compiled.n_terms(),
        points,
        max_difference,
    })
}
