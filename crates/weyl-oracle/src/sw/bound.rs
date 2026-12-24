//! Certified finite-dimensional Schrieffer–Wolff truncation remainder bound.
//!
//! Given a diagonal unperturbed Hamiltonian `H₀` and a real-symmetric perturbation `V` on
//! a finite Hilbert space sector, this module computes an exact-rational majorant for the
//! canonical Schrieffer–Wolff series `H_eff(λ) = e^{S(λ)} (H₀ + λ V) e^{−S(λ)}` and
//! verifies absolute operator-norm convergence via exact rational Taylor bounds. When the
//! convergence inequality holds, every eigenvalue of `H(λ)` lies within the returned
//! `bound` of an eigenvalue of the order-`n` truncation `H_eff^{(n)}(λ)`, and vice versa
//! (matching `WeylLib.SchriefferWolff.low_spectrum` and `reverse_low_spectrum`).

use weyl_num::Rational;

/// Certified upper bound on `‖H_eff^{(n)}(λ) − H_eff(λ)‖_op` and hence on the Hausdorff
/// distance between the spectra of `H(λ)` and `H_eff^{(n)}(λ)`.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct SwTruncationBound {
    /// Rigorous upper bound on the spectral remainder at the evaluated point.
    pub bound: f64,
    /// Smallest gap `Δ = min_{a ≠ b} |E_a − E_b|` between distinct eigenvalues of `H₀`.
    pub gap: Rational,
    /// Matrix 1-norm upper bound `‖V‖_op ≤ ‖V‖₁` on the evaluated sector.
    pub perturbation_norm: Rational,
    /// Schur-test resolvent bound `C = max_a Σ_{b ≠ a} 1 / |E_a − E_b|`.
    pub resolvent: Rational,
    /// Whether the sharper `ℤ₂`-graded two-manifold majorant (`r = 2`) was used.
    pub two_level: bool,
}

const MAX_EXACT_PREFIX: usize = 24;

fn poly_mul(a: &[Rational], b: &[Rational], max_deg: usize) -> Vec<Rational> {
    let mut out = vec![Rational::zero(); max_deg + 1];
    for (i, ai) in a.iter().enumerate().take(max_deg + 1) {
        if ai.is_zero() {
            continue;
        }
        for (j, bj) in b.iter().enumerate().take(max_deg + 1 - i) {
            if !bj.is_zero() {
                out[i + j] = &out[i + j] + &(ai * bj);
            }
        }
    }
    out
}

/// Exact truncated Taylor series `exp(y)` through degree `deg`, for `y[0] = 0`.
fn poly_exp(y: &[Rational], deg: usize) -> Vec<Rational> {
    let mut out = vec![Rational::zero(); deg + 1];
    out[0] = Rational::one();
    let mut power = out.clone();
    let mut fact = Rational::one();
    for k in 1..=deg {
        power = poly_mul(&power, y, deg);
        fact = &fact * &Rational::from_i64(k as i64);
        let Ok(inv) = fact.inv() else {
            break;
        };
        for (dst, p) in out.iter_mut().zip(&power) {
            if !p.is_zero() {
                *dst = &*dst + &(p * &inv);
            }
        }
    }
    out
}

/// Exact truncated Taylor series `(sinh(y), cosh(y))` through degree `deg`, for `y[0] = 0`.
fn poly_sinh_cosh(y: &[Rational], deg: usize) -> (Vec<Rational>, Vec<Rational>) {
    let mut sh = vec![Rational::zero(); deg + 1];
    let mut ch = vec![Rational::zero(); deg + 1];
    ch[0] = Rational::one();
    let mut power = ch.clone();
    let mut fact = Rational::one();
    for k in 1..=deg {
        power = poly_mul(&power, y, deg);
        fact = &fact * &Rational::from_i64(k as i64);
        let Ok(inv) = fact.inv() else {
            break;
        };
        let target = if k % 2 == 1 { &mut sh } else { &mut ch };
        for (dst, p) in target.iter_mut().zip(&power) {
            if !p.is_zero() {
                *dst = &*dst + &(p * &inv);
            }
        }
    }
    (sh, ch)
}

/// Exact rational upper bound `exp_hi >= exp(y)` for rational `y > 0`.
fn exp_upper(y: &Rational, terms: usize) -> Option<Rational> {
    let mut sum = Rational::one();
    let mut term = Rational::one();
    for k in 1..=terms {
        term = &(&term * y) / &Rational::from_i64(k as i64);
        sum = &sum + &term;
    }
    let next = &(&term * y) / &Rational::from_i64((terms + 1) as i64);
    let ratio = y / &Rational::from_i64((terms + 2) as i64);
    if ratio >= Rational::one() {
        return None;
    }
    let denom = &Rational::one() - &ratio;
    Some(&sum + &(&next / &denom))
}

/// Exact rational upper bounds `(sinh_hi, cosh_hi)` for rational `y > 0`.
fn sinh_cosh_upper(y: &Rational, pairs: usize) -> Option<(Rational, Rational)> {
    let y2 = y * y;
    let mut ch_sum = Rational::one();
    let mut sh_sum = y.clone();
    let mut ch_term = Rational::one();
    let mut sh_term = y.clone();
    for j in 1..=pairs {
        let k2 = (2 * j) as i64;
        ch_term = &(&ch_term * &y2) / &Rational::from_i64((k2 - 1) * k2);
        ch_sum = &ch_sum + &ch_term;
        sh_term = &(&sh_term * &y2) / &Rational::from_i64(k2 * (k2 + 1));
        sh_sum = &sh_sum + &sh_term;
    }
    let m = (2 * pairs) as i64;
    let ch_next = &(&ch_term * &y2) / &Rational::from_i64((m + 1) * (m + 2));
    let ch_ratio = &y2 / &Rational::from_i64((m + 3) * (m + 4));
    let sh_next = &(&sh_term * &y2) / &Rational::from_i64((m + 2) * (m + 3));
    let sh_ratio = &y2 / &Rational::from_i64((m + 4) * (m + 5));
    if ch_ratio >= Rational::one() || sh_ratio >= Rational::one() {
        return None;
    }
    let ch_hi = &ch_sum + &(&ch_next / &(&Rational::one() - &ch_ratio));
    let sh_hi = &sh_sum + &(&sh_next / &(&Rational::one() - &sh_ratio));
    Some((sh_hi, ch_hi))
}

fn rational_to_f64_up(q: &Rational) -> Option<f64> {
    if q.is_zero() {
        return Some(0.0);
    }
    let val = q.to_f64();
    if !val.is_finite() || val < 0.0 {
        return None;
    }
    let bumped = (val * (1.0 + 1e-12)).max(val.next_up());
    bumped.is_finite().then_some(bumped)
}

fn candidate_rational(y: f64) -> Option<Rational> {
    if !y.is_finite() || y <= 0.0 {
        return None;
    }
    const SCALE: f64 = 1_000_000_000.0;
    let num = (y * SCALE).ceil();
    if !num.is_finite() || num <= 0.0 || num > (i64::MAX / 2) as f64 {
        return None;
    }
    Rational::new_i64(num as i64, SCALE as i64).ok()
}

/// Compute a certified upper bound on `‖H_eff^{(order)}(λ) − H_eff(λ)‖_op` for diagonal
/// `H₀` and real-symmetric `V` on a finite-dimensional sector. Returns `None` if `λ` lies
/// outside the verified convergence domain.
pub fn certified_remainder_bound(
    h0_diag: &[Rational],
    v_mat: &[Vec<Rational>],
    lambda: &Rational,
    order: u32,
) -> Option<SwTruncationBound> {
    let dim = h0_diag.len();
    if dim == 0 || v_mat.len() != dim || v_mat.iter().any(|r| r.len() != dim) {
        return None;
    }
    let mut evals: Vec<Rational> = h0_diag.to_vec();
    evals.sort();
    evals.dedup();
    if evals.len() < 2 {
        return None;
    }
    let gap = evals
        .windows(2)
        .map(|w| &w[1] - &w[0])
        .min()
        .filter(|g| *g > Rational::zero())?;

    let mut resolvent = Rational::zero();
    for (a, ea) in evals.iter().enumerate() {
        let mut row_sum = Rational::zero();
        for (b, eb) in evals.iter().enumerate() {
            if a == b {
                continue;
            }
            let inv = (ea - eb).abs().inv().ok()?;
            row_sum = &row_sum + &inv;
        }
        if row_sum > resolvent {
            resolvent = row_sum;
        }
    }
    if resolvent <= Rational::zero() {
        return None;
    }

    let mut v_norm = Rational::zero();
    let mut v_d_norm = Rational::zero();
    let mut v_od_norm = Rational::zero();
    for j in 0..dim {
        let mut col = Rational::zero();
        let mut col_d = Rational::zero();
        let mut col_od = Rational::zero();
        for i in 0..dim {
            let a = v_mat[i][j].abs();
            if a.is_zero() {
                continue;
            }
            col = &col + &a;
            if h0_diag[i] == h0_diag[j] {
                col_d = &col_d + &a;
            } else {
                col_od = &col_od + &a;
            }
        }
        if col > v_norm {
            v_norm = col;
        }
        if col_d > v_d_norm {
            v_d_norm = col_d;
        }
        if col_od > v_od_norm {
            v_od_norm = col_od;
        }
    }

    let abs_lambda = lambda.abs();
    let two = Rational::from_i64(2);
    // Require the ground manifold of H₀ to stay spectrally isolated from excited manifolds
    // under λ V (Weyl perturbation bound: 2 |λ| ‖V‖₁ < E₁ − E₀), preventing level crossings
    // between the compared low-energy subspace and higher manifolds.
    let ground_gap = &evals[1] - &evals[0];
    if (&(&two * &abs_lambda) * &v_norm) >= ground_gap {
        return None;
    }

    let two_level = evals.len() == 2;
    if abs_lambda.is_zero() || (v_od_norm.is_zero() && order >= 1) {
        return Some(SwTruncationBound {
            bound: 0.0,
            gap,
            perturbation_norm: v_norm,
            resolvent,
            two_level,
        });
    }

    let two_c = &two * &resolvent;
    let prefix = (order as usize).min(MAX_EXACT_PREFIX);

    let tail_q = if two_level {
        let rho_d = &(&two_c * &v_d_norm) * &abs_lambda;
        let rho_od = &(&two_c * &v_od_norm) * &abs_lambda;
        let rd = rho_d.to_f64();
        let rod = rho_od.to_f64();
        if !rd.is_finite() || !rod.is_finite() || rod <= 0.0 {
            return None;
        }
        let f = |y: f64| 2.0 * y - (1.0 + rd) * y.sinh() - rod * y.cosh();
        let df = |y: f64| 2.0 - (1.0 + rd) * y.cosh() - rod * y.sinh();
        if df(0.0) <= 0.0 {
            return None;
        }
        let (mut lo, mut hi) = (0.0f64, 2.0f64);
        while df(hi) > 0.0 && hi < 32.0 {
            hi *= 2.0;
        }
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if df(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let y_max = 0.5 * (lo + hi);
        if f(y_max) <= 0.0 {
            return None;
        }
        let (mut r_lo, mut r_hi) = (0.0f64, y_max);
        for _ in 0..80 {
            let mid = 0.5 * (r_lo + r_hi);
            if f(mid) < 0.0 {
                r_lo = mid;
            } else {
                r_hi = mid;
            }
        }
        let y_root = r_hi;
        let mut verified = None;
        for step in [1e-9, 1e-7, 1e-5, 1e-3, 0.5] {
            let y_try = if step == 0.5 {
                0.5 * (y_root + y_max)
            } else {
                (y_root + step).min(0.5 * (y_root + y_max))
            };
            let Some(yq) = candidate_rational(y_try) else {
                continue;
            };
            let Some((sh_hi, ch_hi)) = sinh_cosh_upper(&yq, 10) else {
                continue;
            };
            let lhs = &two * &yq;
            let rhs = &(&(&Rational::one() + &rho_d) * &sh_hi) + &(&rho_od * &ch_hi);
            if lhs > rhs {
                verified = Some((sh_hi, ch_hi));
                break;
            }
        }
        let (sh_hi, ch_hi) = verified?;

        let mut y_series = vec![Rational::zero(); prefix + 1];
        for k in 1..=prefix {
            let (sh, ch) = poly_sinh_cosh(&y_series, k);
            y_series[k] = &(&sh[k] + &(&rho_od * &ch[k - 1])) + &(&rho_d * &sh[k - 1]);
        }
        let (sh, ch) = poly_sinh_cosh(&y_series, prefix);
        let mut g_sum = Rational::zero();
        for k in 1..=prefix {
            let gk = &(&ch[k] + &(&rho_d * &ch[k - 1])) + &(&rho_od * &sh[k - 1]);
            g_sum = &g_sum + &gk;
        }
        let g_hi = &(&(&ch_hi - &Rational::one()) + &(&rho_d * &ch_hi)) + &(&rho_od * &sh_hi);
        let rem = &g_hi - &g_sum;
        if rem < Rational::zero() {
            return None;
        }
        &rem / &two_c
    } else {
        let rho = &(&two_c * &v_norm) * &abs_lambda;
        let r = rho.to_f64();
        if !r.is_finite() || r <= 0.0 || 2.0 + r >= 3.0 {
            return None;
        }
        let y_max = (3.0 / (2.0 + r)).ln();
        let f = |y: f64| 3.0 * y - (2.0 + r) * y.exp() + 2.0;
        if y_max <= 0.0 || f(y_max) <= 0.0 {
            return None;
        }
        let (mut r_lo, mut r_hi) = (0.0f64, y_max);
        for _ in 0..80 {
            let mid = 0.5 * (r_lo + r_hi);
            if f(mid) < 0.0 {
                r_lo = mid;
            } else {
                r_hi = mid;
            }
        }
        let y_root = r_hi;
        let three = Rational::from_i64(3);
        let two_plus_rho = &two + &rho;
        let mut verified = None;
        for step in [1e-9, 1e-7, 1e-5, 1e-3, 0.5] {
            let y_try = if step == 0.5 {
                0.5 * (y_root + y_max)
            } else {
                (y_root + step).min(0.5 * (y_root + y_max))
            };
            let Some(yq) = candidate_rational(y_try) else {
                continue;
            };
            let Some(exp_hi) = exp_upper(&yq, 16) else {
                continue;
            };
            let lhs = &(&three * &yq) + &two;
            let rhs = &two_plus_rho * &exp_hi;
            if lhs > rhs {
                verified = Some(yq);
                break;
            }
        }
        let yq = verified?;

        let mut y_series = vec![Rational::zero(); prefix + 1];
        for k in 1..=prefix {
            let e = poly_exp(&y_series, k);
            y_series[k] = &(&two * &e[k]) + &(&rho * &e[k - 1]);
        }
        let y_sum = y_series
            .iter()
            .skip(1)
            .fold(Rational::zero(), |acc, c| &acc + c);
        let rem = &yq - &y_sum;
        if rem < Rational::zero() {
            return None;
        }
        &rem / &two_c
    };

    Some(SwTruncationBound {
        bound: rational_to_f64_up(&tail_q)?,
        gap,
        perturbation_norm: v_norm,
        resolvent,
        two_level,
    })
}

const MAX_VERIFY_DIM: usize = 128;
const MAX_VERIFY_ORDER: u32 = 8;

type SparseMat = std::collections::BTreeMap<(usize, usize), Rational>;

fn sparse_from_dense(mat: &[Vec<Rational>]) -> SparseMat {
    let mut out = SparseMat::new();
    for (i, row) in mat.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            if !v.is_zero() {
                out.insert((i, j), v.clone());
            }
        }
    }
    out
}

fn sparse_comm(a: &SparseMat, b: &SparseMat) -> SparseMat {
    if a.is_empty() || b.is_empty() {
        return SparseMat::new();
    }
    let mut b_rows: std::collections::BTreeMap<usize, Vec<(usize, &Rational)>> =
        std::collections::BTreeMap::new();
    for (&(k, j), v) in b {
        b_rows.entry(k).or_default().push((j, v));
    }
    let mut a_rows: std::collections::BTreeMap<usize, Vec<(usize, &Rational)>> =
        std::collections::BTreeMap::new();
    for (&(k, j), v) in a {
        a_rows.entry(k).or_default().push((j, v));
    }
    let mut out = SparseMat::new();
    for (&(i, k), av) in a {
        if let Some(row) = b_rows.get(&k) {
            for &(j, bv) in row {
                let entry = out.entry((i, j)).or_insert_with(Rational::zero);
                *entry = &*entry + &(av * bv);
            }
        }
    }
    for (&(i, k), bv) in b {
        if let Some(row) = a_rows.get(&k) {
            for &(j, av) in row {
                let entry = out.entry((i, j)).or_insert_with(Rational::zero);
                *entry = &*entry - &(bv * av);
            }
        }
    }
    out.retain(|_, v| !v.is_zero());
    out
}

fn sparse_add_scaled(dst: &mut SparseMat, src: &SparseMat, scale: &Rational) {
    if scale.is_zero() {
        return;
    }
    for (&key, v) in src {
        let entry = dst.entry(key).or_insert_with(Rational::zero);
        *entry = &*entry + &(v * scale);
    }
    dst.retain(|_, v| !v.is_zero());
}

/// Verify in exact rational arithmetic that the supplied effective Hamiltonian's matrix
/// coefficients on `ground_indices` match the canonical Schrieffer–Wolff truncation of
/// `H₀ + λ V` through `order`.
pub fn verify_canonical_sw_on_ground(
    h0_diag: &[Rational],
    v_mat: &[Vec<Rational>],
    ground_indices: &[usize],
    effective_by_order: &std::collections::BTreeMap<u32, Vec<Vec<Rational>>>,
    order: u32,
) -> bool {
    let dim = h0_diag.len();
    let g_dim = ground_indices.len();
    if dim == 0
        || g_dim == 0
        || dim > MAX_VERIFY_DIM
        || order == 0
        || order > MAX_VERIFY_ORDER
        || v_mat.len() != dim
        || v_mat.iter().any(|r| r.len() != dim)
    {
        return false;
    }
    let Some(min_eval) = h0_diag.iter().min() else {
        return false;
    };
    let expected_ground: std::collections::BTreeSet<usize> = h0_diag
        .iter()
        .enumerate()
        .filter_map(|(i, e)| (e == min_eval).then_some(i))
        .collect();
    let mut seen_ground = std::collections::BTreeSet::new();
    for &idx in ground_indices {
        if idx >= dim || !seen_ground.insert(idx) {
            return false;
        }
    }
    if seen_ground != expected_ground {
        return false;
    }
    for (&deg, mat) in effective_by_order {
        if mat.len() != g_dim || mat.iter().any(|r| r.len() != g_dim) {
            return false;
        }
        if !(1..=order).contains(&deg) && mat.iter().flatten().any(|v| !v.is_zero()) {
            return false;
        }
    }
    let ord = order as usize;
    let mut inv_fact = Vec::with_capacity(ord + 2);
    inv_fact.push(Rational::one());
    let mut fact = Rational::one();
    for k in 1..=ord + 1 {
        fact = &fact * &Rational::from_i64(k as i64);
        let Ok(inv) = fact.inv() else {
            return false;
        };
        inv_fact.push(inv);
    }

    let mut s_ops: Vec<SparseMat> = vec![SparseMat::new(); ord + 1];
    let mut p_v: Vec<Vec<SparseMat>> = vec![vec![SparseMat::new(); ord + 1]; ord + 1];
    let mut p_a: Vec<Vec<SparseMat>> = vec![vec![SparseMat::new(); ord + 1]; ord + 1];
    p_v[0][1] = sparse_from_dense(v_mat);

    for k in 1..=ord {
        for m in 1..k {
            let mut acc_v = SparseMat::new();
            let mut acc_a = SparseMat::new();
            for j in 1..=(k - m) {
                let cv = sparse_comm(&s_ops[j], &p_v[m - 1][k - j]);
                sparse_add_scaled(&mut acc_v, &cv, &Rational::one());
                let ca = sparse_comm(&s_ops[j], &p_a[m - 1][k - j]);
                sparse_add_scaled(&mut acc_a, &ca, &Rational::one());
            }
            p_v[m][k] = acc_v;
            p_a[m][k] = acc_a;
        }
        let mut u_k = p_v[0][k].clone();
        for m in 1..k {
            sparse_add_scaled(&mut u_k, &p_v[m][k], &inv_fact[m]);
            sparse_add_scaled(&mut u_k, &p_a[m][k], &(-inv_fact[m + 1].clone()));
        }

        let mut h_k = SparseMat::new();
        let mut a_k = SparseMat::new();
        let mut s_k = SparseMat::new();
        for (&(i, j), v) in &u_k {
            if h0_diag[i] == h0_diag[j] {
                h_k.insert((i, j), v.clone());
            } else {
                a_k.insert((i, j), v.clone());
                let Ok(inv_de) = (&h0_diag[i] - &h0_diag[j]).inv() else {
                    return false;
                };
                s_k.insert((i, j), v * &inv_de);
            }
        }
        p_a[0][k] = a_k;
        s_ops[k] = s_k;

        let supplied = effective_by_order.get(&(k as u32));
        for (gi, &row_idx) in ground_indices.iter().enumerate() {
            for (gj, &col_idx) in ground_indices.iter().enumerate() {
                let expected = h_k
                    .get(&(row_idx, col_idx))
                    .cloned()
                    .unwrap_or_else(Rational::zero);
                let actual = supplied
                    .and_then(|m| m.get(gi))
                    .and_then(|r| r.get(gj))
                    .cloned()
                    .unwrap_or_else(Rational::zero);
                if expected != actual {
                    return false;
                }
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(n: i64, d: i64) -> Rational {
        Rational::new_i64(n, d).unwrap()
    }

    #[test]
    fn hubbard_dimer_bound_dominates_exact_spectral_error() {
        // Half-filled 2-site Hubbard dimer: 4 singly-occupied states (E=0) and 2 doubly-occupied (E=1).
        let h0 = vec![q(0, 1), q(0, 1), q(0, 1), q(0, 1), q(1, 1), q(1, 1)];
        // Each singly-occupied state couples to doubly-occupied with ‖V‖₁ = 2.
        let mut v = vec![vec![q(0, 1); 6]; 6];
        for &(i, j) in &[(0, 4), (0, 5), (1, 4), (1, 5)] {
            v[i][j] = q(1, 1);
            v[j][i] = q(1, 1);
        }
        let t = q(1, 20);
        let b4 = certified_remainder_bound(&h0, &v, &t, 4).expect("t=1/20 is inside domain");
        assert!(b4.two_level);
        assert_eq!(b4.gap, q(1, 1));
        assert_eq!(b4.perturbation_norm, q(2, 1));
        assert_eq!(b4.resolvent, q(1, 1));
        let exact = (1.0 - (1.0 + 16.0 * 0.05f64 * 0.05).sqrt()) / 2.0;
        let trunc = -4.0 * 0.05f64.powi(2) + 16.0 * 0.05f64.powi(4);
        let err = (exact - trunc).abs();
        assert!(b4.bound >= err, "bound {} < exact error {}", b4.bound, err);
        assert!(b4.bound < 1e-3, "bound unexpectedly loose: {}", b4.bound);

        // Outside convergence domain: returns None instead of fabricating a bound.
        assert!(certified_remainder_bound(&h0, &v, &q(1, 2), 4).is_none());

        // Block-diagonal perturbation that causes a level crossing (V = -2 H_0 at λ = 1):
        // must NOT return a zero bound for the low-energy spectrum.
        let mut v_diag_cross = vec![vec![q(0, 1); 6]; 6];
        v_diag_cross[4][4] = q(-2, 1);
        v_diag_cross[5][5] = q(-2, 1);
        assert!(certified_remainder_bound(&h0, &v_diag_cross, &q(1, 1), 2).is_none());
        // Small block-diagonal perturbation without level crossing (λ = 1/5): exact 0 remainder.
        let safe_diag = certified_remainder_bound(&h0, &v_diag_cross, &q(1, 5), 2)
            .expect("no level crossing at λ = 1/5");
        assert_eq!(safe_diag.bound, 0.0);

        // Tampered effective coefficients fail exact canonical SW verification.
        let empty = std::collections::BTreeMap::new();
        assert!(!verify_canonical_sw_on_ground(
            &h0,
            &v,
            &[0, 1, 2, 3],
            &empty,
            2
        ));
    }

    #[test]
    fn three_level_bound_converges_and_tightens_with_order() {
        let h0 = vec![q(0, 1), q(1, 1), q(2, 1)];
        let v = vec![
            vec![q(0, 1), q(1, 1), q(0, 1)],
            vec![q(1, 1), q(0, 1), q(1, 1)],
            vec![q(0, 1), q(1, 1), q(0, 1)],
        ];
        let b2 = certified_remainder_bound(&h0, &v, &q(1, 100), 2).expect("inside domain");
        let b4 = certified_remainder_bound(&h0, &v, &q(1, 100), 4).expect("inside domain");
        assert!(!b2.two_level);
        assert_eq!(b2.gap, q(1, 1));
        assert_eq!(b2.resolvent, q(2, 1));
        assert!(b4.bound < b2.bound);
        assert!(b4.bound > 0.0);
    }
}
