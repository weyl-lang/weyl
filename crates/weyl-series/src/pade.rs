//! dlog-Padé extrapolation of a critical point and exponent.
//!
//! For a gap series `Δ(x)` that closes as `Δ ∼ (x_c − x)^{zν}`, the logarithmic derivative
//! `D = Δ′/Δ` has a simple pole at `x_c` with residue `+zν`. Every `[L/M]` approximant of
//! `D` with `M ≥ 1` and `L + M ≤ n − 1` is built exactly over ℚ:
//!
//! - The approximant is the minimal-degree rational reconstruction from the extended
//!   Euclidean algorithm on `(x^{L+M+1}, D)`. A rank-deficient system therefore yields its
//!   lower-degree solution, never one padded with free parameters.
//! - Numerator and denominator are divided by their gcd and the denominator is normalised
//!   to constant term 1 before any pole is looked at. Candidates whose denominator vanishes
//!   at the origin do not match the series and are rejected, as is any candidate that fails
//!   the explicit matching check `Q·D − P = O(x^{L+M+1})`.
//! - Approximants that coincide after reduction are counted once.
//!
//! Poles and residues are then located numerically; approximants with a pole–zero pair
//! close to or inside the physical region are defective and dropped.
//!
//! Singularity classification is kept apart from gap closure. Only a positive residue
//! describes a closing gap: `Δ ∼ (x_c − x)^p` gives `D ∼ p/(x − x_c)`, residue `+p > 0`.
//! A nonpositive residue at the nearest positive real pole is a divergence
//! (`Δ = 1/(1 − x)` gives `D = 1/(1 − x)`, residue −1). Such an approximant is rejected
//! with a reason that names the divergence; it is not skipped in favour of a farther
//! positive-residue pole, because a function that diverges at `x₁` has no meaningful
//! continuation along the real axis to a gap closure at `x₂ > x₁` within this
//! approximant. Disqualifying is the conservative choice.
//!
//! The spread of the surviving family, and the rational value they may all agree on, are
//! diagnostics of how well the rational approximants agree with one another. They are not
//! error bounds on the physical critical point: a finite series is matched by infinitely
//! many functions (`1 − x` and `1 − x + x¹⁶` agree through order 15, yet the second has no
//! real zero), so family agreement cannot certify a physical uncertainty.

use std::fmt;

use serde::{Deserialize, Serialize};
use weyl_num::Rational;

/// Why no estimate could be formed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PadeError {
    /// The series is too short for any `[L/M]` with `M ≥ 1`.
    TooShort { known_order: usize },
    /// The series vanishes at the origin, so its logarithm has no power series there.
    ZeroConstantTerm,
    /// The logarithmic derivative is identically zero through the known orders.
    ConstantSeries,
    /// No approximant has a pole on the positive real axis.
    NoPhysicalPole { tried: usize },
    /// Approximants do have a nearest positive real pole, but every one with such a pole
    /// has a nonpositive residue there: the singularity is a divergence, not a gap closure.
    NoGapClosure { tried: usize, divergent: usize },
}

impl fmt::Display for PadeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort { known_order } => write!(
                f,
                "a series known through order {known_order} is too short for a dlog-Padé approximant"
            ),
            Self::ZeroConstantTerm => {
                write!(
                    f,
                    "the series vanishes at the origin; its logarithmic derivative has no power series"
                )
            }
            Self::ConstantSeries => write!(
                f,
                "the series is constant through the known orders; there is no singularity to locate"
            ),
            Self::NoPhysicalPole { tried } => write!(
                f,
                "none of the {tried} distinct approximants has a pole on the positive real axis"
            ),
            Self::NoGapClosure { tried, divergent } => write!(
                f,
                "none of the {tried} distinct approximants describes a closing gap: in {divergent} of them \
                 the nearest positive real pole of Δ′/Δ has a nonpositive residue, so the singularity \
                 there is a divergence of the gap, not a gap closure"
            ),
        }
    }
}

impl std::error::Error for PadeError {}

// =============================================================================
// Polynomials over ℚ (coefficients in ascending order, no trailing zeros)
// =============================================================================

type Poly = Vec<Rational>;

fn trim(mut p: Poly) -> Poly {
    while p.last().is_some_and(Rational::is_zero) {
        p.pop();
    }
    p
}

fn degree(p: &Poly) -> Option<usize> {
    p.len().checked_sub(1)
}

fn sub(a: &Poly, b: &Poly) -> Poly {
    let mut out = vec![Rational::zero(); a.len().max(b.len())];
    for (i, c) in a.iter().enumerate() {
        out[i] = c.clone();
    }
    for (i, c) in b.iter().enumerate() {
        out[i] = &out[i] - c;
    }
    trim(out)
}

fn mul(a: &Poly, b: &Poly) -> Poly {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![Rational::zero(); a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            out[i + j] = &out[i + j] + &(x * y);
        }
    }
    trim(out)
}

/// Quotient and remainder of `a / b`, `b ≠ 0`.
fn div_rem(a: &Poly, b: &Poly) -> (Poly, Poly) {
    let db = degree(b).expect("division by the zero polynomial");
    let lead = &b[db];
    let mut rem = a.clone();
    let mut quo = vec![Rational::zero(); a.len().saturating_sub(db)];
    while let Some(dr) = degree(&rem) {
        if dr < db {
            break;
        }
        let c = &rem[dr] / lead;
        for (i, y) in b.iter().enumerate() {
            rem[dr - db + i] = &rem[dr - db + i] - &(&c * y);
        }
        quo[dr - db] = c;
        rem = trim(rem);
    }
    (trim(quo), rem)
}

fn gcd(a: &Poly, b: &Poly) -> Poly {
    let (mut x, mut y) = (a.clone(), b.clone());
    while !y.is_empty() {
        let (_, r) = div_rem(&x, &y);
        x = y;
        y = r;
    }
    x
}

fn scale(p: &Poly, c: &Rational) -> Poly {
    p.iter().map(|x| x * c).collect()
}

fn eval_f64(p: &[f64], x: (f64, f64)) -> (f64, f64) {
    let mut acc = (0.0, 0.0);
    for &c in p.iter().rev() {
        acc = (acc.0 * x.0 - acc.1 * x.1 + c, acc.0 * x.1 + acc.1 * x.0);
    }
    acc
}

fn derivative_poly(p: &[Rational]) -> Poly {
    let out: Poly = p
        .iter()
        .enumerate()
        .skip(1)
        .map(|(i, c)| c * &Rational::from_i64(i as i64))
        .collect();
    trim(out)
}

fn derivative(p: &[f64]) -> Vec<f64> {
    p.iter()
        .enumerate()
        .skip(1)
        .map(|(i, c)| c * i as f64)
        .collect()
}

fn cdiv(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let n = b.0 * b.0 + b.1 * b.1;
    ((a.0 * b.0 + a.1 * b.1) / n, (a.1 * b.0 - a.0 * b.1) / n)
}

/// All complex roots of a real polynomial (Durand–Kerner, then Newton polishing).
fn roots(p: &[f64]) -> Result<Vec<(f64, f64)>, String> {
    let n = p.len().saturating_sub(1);
    if n == 0 {
        return Ok(Vec::new());
    }
    if p[0] == 0.0 {
        let mut z = roots(&p[1..])?;
        z.push((0., 0.));
        return Ok(z);
    }
    let lead = p[n];
    let monic: Vec<f64> = p.iter().map(|c| c / lead).collect();
    // Cauchy bound on the root moduli sets the scale of the starting points.
    let radius = 1.0 + monic[..n].iter().fold(0.0f64, |m, c| m.max(c.abs()));
    let mut z: Vec<(f64, f64)> = (0..n)
        .map(|i| {
            let a = 2.0 * std::f64::consts::PI * (i as f64 + 0.25) / n as f64;
            (0.5 * radius * a.cos(), 0.5 * radius * a.sin())
        })
        .collect();
    let mut converged = false;
    for _ in 0..2000 {
        let mut moved = 0.0f64;
        for i in 0..n {
            let mut den = (1.0, 0.0);
            for j in 0..n {
                if i != j {
                    let d = (z[i].0 - z[j].0, z[i].1 - z[j].1);
                    den = (den.0 * d.0 - den.1 * d.1, den.0 * d.1 + den.1 * d.0);
                }
            }
            let step = cdiv(eval_f64(&monic, z[i]), den);
            z[i] = (z[i].0 - step.0, z[i].1 - step.1);
            let relative = step.0.hypot(step.1) / (1.0 + z[i].0.hypot(z[i].1));
            if !relative.is_finite() {
                return Err("non-finite polynomial root iteration".into());
            }
            moved = moved.max(relative);
        }
        if moved <= 32.0 * f64::EPSILON * n as f64 {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err("polynomial root iteration did not converge".into());
    }
    let dp = derivative(&monic);
    for r in &mut z {
        for _ in 0..4 {
            let d = eval_f64(&dp, *r);
            if d.0.hypot(d.1) == 0.0 {
                break;
            }
            let step = cdiv(eval_f64(&monic, *r), d);
            *r = (r.0 - step.0, r.1 - step.1);
        }
        let value = eval_f64(p, *r);
        let scale = p
            .iter()
            .rev()
            .fold(0.0, |a, c| a * r.0.hypot(r.1) + c.abs());
        let residual = value.0.hypot(value.1) / scale;
        if !scale.is_finite() || !residual.is_finite() || residual > 64.0 * n as f64 * f64::EPSILON
        {
            return Err("polynomial root failed the normalized residual check".into());
        }
    }
    Ok(z)
}

// =============================================================================
// Approximants
// =============================================================================

/// One reduced `[L/M]` approximant `P/Q` of the logarithmic derivative.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Approximant {
    /// Every requested `(L, M)` that reduces to this rational function.
    pub requested: Vec<(u32, u32)>,
    /// Numerator and denominator, ascending coefficients, `Q(0) = 1`, `gcd(P, Q) = 1`.
    pub numerator: Vec<Rational>,
    pub denominator: Vec<Rational>,
    /// The physical pole: the smallest positive real root of `Q`.
    pub pole: f64,
    /// The residue of `P/Q` there; always positive for a member of the family.
    pub residue: f64,
    /// The pole and residue of this rational function as rationals, when `Q` is linear.
    /// Exact arithmetic on the approximant; says nothing about the physical value.
    pub rational: Option<(Rational, Rational)>,
}

/// A requested approximant that does not enter the estimate, and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rejected {
    pub l: u32,
    pub m: u32,
    pub reason: String,
}

/// The dlog-Padé estimate of `(x_c, zν)` with its family.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DlogPade {
    /// Median physical pole over the requests at the two highest total orders `L + M`.
    pub x_c: f64,
    /// Median residue there.
    pub z_nu: f64,
    /// Largest deviation from the median among those requests; zero when they all agree,
    /// and always zero for a single surviving approximant. A diagnostic of agreement among
    /// the rational approximants, not an error bound on the physical value.
    pub x_c_spread: f64,
    pub z_nu_spread: f64,
    /// The rational pole and residue every member of the family agrees on, if any. This is
    /// agreement of the rational approximants computed in exact arithmetic, not physical
    /// exactness: a different function with the same series through the known orders can
    /// have another critical point, or none.
    pub agreed_rational: Option<(Rational, Rational)>,
    pub family: Vec<Approximant>,
    pub rejected: Vec<Rejected>,
    /// Highest order of the input series.
    pub known_order: usize,
}

/// Power series of `Δ′/Δ` through order `n − 1` from `Δ` through order `n`.
fn log_derivative(series: &[Rational]) -> Result<Vec<Rational>, PadeError> {
    let a0 = series.first().filter(|c| !c.is_zero());
    let Some(a0) = a0 else {
        return Err(PadeError::ZeroConstantTerm);
    };
    let n = series.len() - 1;
    // Δ · D = Δ′  ⇒  a₀ d_i = (i + 1) a_{i+1} − Σ_{j=1..i} a_j d_{i−j}.
    let mut d: Vec<Rational> = Vec::with_capacity(n);
    for i in 0..n {
        let mut acc = &series[i + 1] * &Rational::from_i64(i as i64 + 1);
        for j in 1..=i {
            acc = &acc - &(&series[j] * &d[i - j]);
        }
        d.push(&acc / a0);
    }
    Ok(d)
}

/// The minimal rational reconstruction `P/Q ≡ D (mod x^{L+M+1})` with `deg P ≤ L`,
/// `deg Q ≤ M`, reduced and normalised; `Err` says why `[L/M]` does not exist.
fn reconstruct(d: &[Rational], l: usize, m: usize) -> Result<(Poly, Poly), String> {
    let modulus_degree = l + m + 1;
    let mut r0: Poly = vec![Rational::zero(); modulus_degree];
    r0.push(Rational::one());
    let mut r1: Poly = trim(d[..modulus_degree].to_vec());
    // Invariant: r_i ≡ t_i · D (mod x^{L+M+1}).
    let mut t0: Poly = Vec::new();
    let mut t1: Poly = vec![Rational::one()];
    while degree(&r1).is_some_and(|dr| dr > l) {
        let (q, r) = div_rem(&r0, &r1);
        let t = sub(&t0, &mul(&q, &t1));
        r0 = r1;
        r1 = r;
        t0 = t1;
        t1 = t;
    }
    let (mut p, mut q) = (r1, t1);
    if degree(&q).is_none_or(|dq| dq > m) {
        return Err("no denominator of the requested degree".to_string());
    }
    let g = gcd(&p, &q);
    if degree(&g).is_some_and(|dg| dg > 0) {
        p = div_rem(&p, &g).0;
        q = div_rem(&q, &g).0;
    }
    if q[0].is_zero() {
        return Err(
            "the denominator vanishes at the origin, so the series is not matched".to_string(),
        );
    }
    let norm = Rational::one() / q[0].clone();
    p = scale(&p, &norm);
    q = scale(&q, &norm);
    // Matching condition on the original series.
    let lhs = mul(&q, &trim(d[..modulus_degree].to_vec()));
    let diff = sub(&lhs, &p);
    if diff.iter().take(modulus_degree).any(|c| !c.is_zero()) {
        return Err("the reduced form does not match the series to the required order".to_string());
    }
    Ok((p, q))
}

fn to_f64(p: &Poly) -> Vec<f64> {
    p.iter().map(Rational::to_f64).collect()
}

/// Relative distance below which a pole and a zero count as a defect pair.
const DEFECT_TOLERANCE: f64 = 1e-3;
/// Imaginary part, relative to the modulus, below which a root counts as real.
const REAL_TOLERANCE: f64 = 1e-9;

/// Why an approximant does not enter the gap-closing family.
struct Unusable {
    reason: String,
    /// The nearest positive real pole is a divergence (nonpositive residue).
    divergent: bool,
}

impl From<String> for Unusable {
    fn from(reason: String) -> Self {
        Self {
            reason,
            divergent: false,
        }
    }
}

/// The physical pole and residue of `P/Q`, or why the approximant is unusable. The
/// physical pole is the smallest positive real pole; it must have a positive residue.
fn physical_pole(p: &Poly, q: &Poly) -> Result<(f64, f64), Unusable> {
    let (pf, qf) = (to_f64(p), to_f64(q));
    let poles = roots(&qf)?;
    let zeros = roots(&pf)?;
    let pole = poles
        .iter()
        .filter(|z| z.0 > 0.0 && z.1.abs() <= REAL_TOLERANCE * z.0.hypot(z.1))
        .map(|z| z.0)
        .fold(f64::INFINITY, f64::min);
    if !pole.is_finite() {
        return Err("no pole on the positive real axis".to_string().into());
    }
    // A pole with a zero next to it, at or inside the physical radius, is a defect.
    for z in &poles {
        let modulus = z.0.hypot(z.1);
        if modulus > pole * (1.0 + DEFECT_TOLERANCE) {
            continue;
        }
        if zeros
            .iter()
            .any(|w| (z.0 - w.0).hypot(z.1 - w.1) <= DEFECT_TOLERANCE * modulus)
        {
            return Err(format!(
                "defect: a pole and a zero nearly cancel at {:.6}{:+.6}i",
                z.0, z.1
            )
            .into());
        }
    }
    // Reject exact multiple poles using the exact polynomial gcd(Q, Q') and near-multiple
    // poles where two roots of Q cluster at the physical pole.
    let q_poly: Poly = q.to_vec();
    let q_mult = gcd(&q_poly, &derivative_poly(&q_poly));
    if degree(&q_mult).is_some_and(|d| d >= 1) {
        let mf: Vec<f64> = q_mult.iter().map(Rational::to_f64).collect();
        if roots(&mf)?
            .iter()
            .any(|z| (z.0 - pole).hypot(z.1) <= DEFECT_TOLERANCE * pole)
        {
            return Err("the physical pole is not simple".to_string().into());
        }
    }
    let cluster_count = poles
        .iter()
        .filter(|z| (z.0 - pole).hypot(z.1) <= DEFECT_TOLERANCE * pole)
        .count();
    if cluster_count > 1 {
        return Err("the physical pole is not simple".to_string().into());
    }
    let num = eval_f64(&pf, (pole, 0.0)).0;
    let den = eval_f64(&derivative(&qf), (pole, 0.0)).0;
    if den == 0.0 {
        return Err("the physical pole is not simple".to_string().into());
    }
    let residue = num / den;
    // A closing gap Δ ∼ (x_c − x)^p has residue +p > 0. The nearest positive real
    // singularity decides: a farther positive-residue pole is not used instead.
    if !residue.is_finite() || residue <= 0.0 {
        return Err(Unusable {
            reason: format!(
                "divergence, not a gap closure: the nearest positive real pole {pole:.6} has residue \
                 {residue:.6} (non-finite or ≤ 0), so the gap diverges or stays finite there instead of closing"
            ),
            divergent: true,
        });
    }
    Ok((pole, residue))
}

/// Estimate `(x_c, zν)` from the series of a gap, `series[k]` being the coefficient of `x^k`.
pub fn dlog_pade(series: &[Rational]) -> Result<DlogPade, PadeError> {
    let known_order = series.len().saturating_sub(1);
    let d = log_derivative(series)?;
    if d.iter().all(Rational::is_zero) {
        return Err(if known_order < 2 {
            PadeError::TooShort { known_order }
        } else {
            PadeError::ConstantSeries
        });
    }
    // D is known through order n − 1; [L/M] uses orders 0..=L+M.
    let Some(top) = d.len().checked_sub(1).filter(|t| *t >= 1) else {
        return Err(PadeError::TooShort { known_order });
    };

    let mut family: Vec<Approximant> = Vec::new();
    let mut rejected = Vec::new();
    let mut divergent = 0usize;
    for m in 1..=top {
        for l in 0..=top - m {
            let reject = |reason: String| Rejected {
                l: l as u32,
                m: m as u32,
                reason,
            };
            let (p, q) = match reconstruct(&d, l, m) {
                Ok(pq) => pq,
                Err(reason) => {
                    rejected.push(reject(reason));
                    continue;
                }
            };
            if let Some(same) = family
                .iter_mut()
                .find(|a| a.numerator == p && a.denominator == q)
            {
                same.requested.push((l as u32, m as u32));
                continue;
            }
            if degree(&q) == Some(0) {
                rejected.push(reject("reduces to a polynomial: no pole".to_string()));
                continue;
            }
            match physical_pole(&p, &q) {
                Ok((pole, residue)) => {
                    // Linear denominator 1 + q₁x: pole −1/q₁, residue P(pole)/q₁, exactly.
                    let rational = (degree(&q) == Some(1)).then(|| {
                        let x = -(Rational::one() / q[1].clone());
                        let mut value = Rational::zero();
                        for c in p.iter().rev() {
                            value = &(&value * &x) + c;
                        }
                        let residue = &value / &q[1];
                        (x, residue)
                    });
                    family.push(Approximant {
                        requested: vec![(l as u32, m as u32)],
                        numerator: p,
                        denominator: q,
                        pole,
                        residue,
                        rational,
                    });
                }
                Err(why) => {
                    divergent += usize::from(why.divergent);
                    rejected.push(reject(why.reason));
                }
            }
        }
    }
    if family.is_empty() {
        let tried = rejected.len();
        return Err(if divergent > 0 {
            PadeError::NoGapClosure { tried, divergent }
        } else {
            PadeError::NoPhysicalPole { tried }
        });
    }

    // The estimate rests on the approximants that use the most of the series: those
    // requested at the two highest total orders L + M. Each such request counts once, so an
    // approximant many requests reduce to weighs accordingly. The central value is the
    // median; the spread is the largest deviation from it.
    let weight = |a: &Approximant| {
        a.requested
            .iter()
            .filter(|(l, m)| (l + m) as usize + 1 >= top)
            .count()
    };
    let mut poles: Vec<(f64, f64)> = Vec::new();
    for a in &family {
        poles.extend(std::iter::repeat_n((a.pole, a.residue), weight(a)));
    }
    if poles.is_empty() {
        // Only lower orders survived; they are all there is.
        poles.extend(family.iter().map(|a| (a.pole, a.residue)));
    }
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        let mid = v.len() / 2;
        if v.len() % 2 == 1 {
            v[mid]
        } else {
            0.5 * (v[mid - 1] + v[mid])
        }
    };
    let x_c = median(poles.iter().map(|p| p.0).collect());
    let z_nu = median(poles.iter().map(|p| p.1).collect());
    let x_c_spread = poles.iter().map(|p| (p.0 - x_c).abs()).fold(0.0, f64::max);
    let z_nu_spread = poles.iter().map(|p| (p.1 - z_nu).abs()).fold(0.0, f64::max);
    let agreed_rational = family[0]
        .rational
        .clone()
        .filter(|e| family.iter().all(|a| a.rational.as_ref() == Some(e)));
    let (x_c, z_nu) = match &agreed_rational {
        Some((x, r)) => (x.to_f64(), r.to_f64()),
        None => (x_c, z_nu),
    };
    Ok(DlogPade {
        x_c,
        z_nu,
        x_c_spread,
        z_nu_spread,
        agreed_rational,
        family,
        rejected,
        known_order,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(n: i64, d: i64) -> Rational {
        Rational::new_i64(n, d).unwrap()
    }

    /// Taylor coefficients of `(1 − x/xc)^e` through `order`, for rational `xc`, `e`.
    fn power_law(xc: &Rational, e: &Rational, order: usize) -> Vec<Rational> {
        let mut out = vec![Rational::one()];
        for k in 0..order {
            // c_{k+1} = c_k · (e − k)/(k + 1) · (−1/xc)
            let step = &(&(e - &Rational::from_i64(k as i64)) / &Rational::from_i64(k as i64 + 1))
                * &(-(Rational::one() / xc.clone()));
            let next = &out[k] * &step;
            out.push(next);
        }
        out
    }

    #[test]
    fn stage_a_gap_gives_exact_critical_point() {
        // Δ = 2 − 2x through order 14.
        let mut series = vec![Rational::zero(); 15];
        series[0] = q(2, 1);
        series[1] = q(-2, 1);
        let est = dlog_pade(&series).unwrap();
        assert_eq!(est.agreed_rational, Some((q(1, 1), q(1, 1))));
        assert_eq!(est.x_c, 1.0);
        assert_eq!(est.z_nu, 1.0);
        assert_eq!(est.x_c_spread, 0.0);
        assert_eq!(est.z_nu_spread, 0.0);
        // Every [L/M] reduces to the single approximant −1/(1 − x).
        assert_eq!(est.family.len(), 1);
        assert_eq!(est.family[0].numerator, vec![q(-1, 1)]);
        assert_eq!(est.family[0].denominator, vec![q(1, 1), q(-1, 1)]);
        assert_eq!(est.family[0].requested.len(), 13 * 14 / 2);
        assert!(est.rejected.is_empty(), "{:?}", est.rejected);
    }

    #[test]
    fn pure_power_law_is_recovered_exactly() {
        let series = power_law(&q(3, 2), &q(5, 8), 9);
        let est = dlog_pade(&series).unwrap();
        assert_eq!(est.agreed_rational, Some((q(3, 2), q(5, 8))));
        assert_eq!(est.family.len(), 1);
    }

    #[test]
    fn product_of_singularities_selects_the_nearest_positive_pole() {
        // (1 − x/2)^{1/2} · (1 + x/3)^{2}: poles of the log-derivative at 2 and −3.
        let a = power_law(&q(2, 1), &q(1, 2), 10);
        let b = power_law(&q(-3, 1), &q(2, 1), 10);
        let series: Vec<Rational> = mul(&a, &b).into_iter().take(11).collect();
        let est = dlog_pade(&series).unwrap();
        assert!((est.x_c - 2.0).abs() < 1e-9, "x_c = {}", est.x_c);
        assert!((est.z_nu - 0.5).abs() < 1e-9, "zν = {}", est.z_nu);
        // [L/1] approximants cannot hold both poles and disagree; the family records them.
        assert!(est.family.len() > 1);
        assert!(est.family.iter().any(|a| a.denominator.len() == 3));
    }

    #[test]
    fn nonanalytic_background_gives_a_finite_spread() {
        // Δ = (1 − x)·e^{x}·(1 + x²/7): D = −1/(1−x) + 1 + (2x/7)/(1 + x²/7).
        let lin = vec![q(1, 1), q(-1, 1)];
        let mut exp = vec![Rational::one()];
        for k in 1..=12 {
            let prev = exp[k - 1].clone();
            exp.push(&prev / &Rational::from_i64(k as i64));
        }
        let quad = vec![q(1, 1), Rational::zero(), q(1, 7)];
        let series: Vec<Rational> = mul(&mul(&lin, &exp), &quad).into_iter().take(13).collect();
        let est = dlog_pade(&series).unwrap();
        assert!(est.agreed_rational.is_none());
        assert!((est.x_c - 1.0).abs() < 1e-3, "x_c = {}", est.x_c);
        assert!((est.z_nu - 1.0).abs() < 1e-2, "zν = {}", est.z_nu);
        assert!(est.x_c_spread > 0.0);
    }

    #[test]
    fn degenerate_inputs_are_reported() {
        assert_eq!(
            dlog_pade(&[Rational::zero(), q(1, 1), q(1, 1)]),
            Err(PadeError::ZeroConstantTerm)
        );
        assert_eq!(
            dlog_pade(&[q(1, 1), q(1, 1)]),
            Err(PadeError::TooShort { known_order: 1 })
        );
        assert_eq!(
            dlog_pade(&[
                q(3, 1),
                Rational::zero(),
                Rational::zero(),
                Rational::zero()
            ]),
            Err(PadeError::ConstantSeries)
        );
        // e^x: the log-derivative is 1, a polynomial; no approximant has a pole.
        let mut exp = vec![Rational::one()];
        for k in 1..=6 {
            let prev = exp[k - 1].clone();
            exp.push(&prev / &Rational::from_i64(k as i64));
        }
        assert!(matches!(
            dlog_pade(&exp),
            Err(PadeError::NoPhysicalPole { .. })
        ));
    }

    #[test]
    fn divergent_gap_is_not_a_gap_closure() {
        // Δ = 1/(1 − x): D = 1/(1 − x), residue −1 at x = 1. The gap diverges there.
        let err = dlog_pade(&[q(1, 1), q(1, 1), q(1, 1)]).unwrap_err();
        assert_eq!(
            err,
            PadeError::NoGapClosure {
                tried: 1,
                divergent: 1
            }
        );
        assert!(err.to_string().contains("divergence"), "{err}");
        // Longer series of the same function: still no estimate.
        let err = dlog_pade(&vec![q(1, 1); 12]).unwrap_err();
        assert!(matches!(err, PadeError::NoGapClosure { .. }), "{err}");
    }

    #[test]
    fn a_nearer_divergence_disqualifies_a_farther_closure() {
        // Δ = (1 − x/2)^{1/2} / (1 − x): a divergence at 1 and a closure at 2. Every
        // approximant has the divergence as its nearest positive pole; none is re-read at
        // the farther closing pole, so there is no estimate.
        let a = power_law(&q(2, 1), &q(1, 2), 10);
        let b = vec![q(1, 1); 11];
        let series: Vec<Rational> = mul(&a, &b).into_iter().take(11).collect();
        match dlog_pade(&series).unwrap_err() {
            PadeError::NoGapClosure { tried, divergent } => assert_eq!(tried, divergent),
            e => panic!("{e}"),
        }
    }

    #[test]
    fn a_farther_divergence_does_not_disturb_the_closure() {
        // Δ = (1 − x) / (1 − x/3): closure at 1 with residue +1, divergence at 3 beyond it.
        let a = vec![q(1, 1), q(-1, 1)];
        let b = power_law(&q(3, 1), &q(-1, 1), 10);
        let series: Vec<Rational> = mul(&a, &b).into_iter().take(11).collect();
        let est = dlog_pade(&series).unwrap();
        assert_eq!(est.agreed_rational, None);
        assert!((est.x_c - 1.0).abs() < 1e-9, "x_c = {}", est.x_c);
        assert!((est.z_nu - 1.0).abs() < 1e-9, "zν = {}", est.z_nu);
        assert!(est.family.iter().all(|a| a.residue > 0.0));
    }

    #[test]
    fn matching_series_do_not_establish_a_gap_closure() {
        // 1 − x and 1 − x + x¹⁶ agree through order 14; the second has no nonnegative real
        // zero, yet the family is a single approximant with zero spread. The agreed rational
        // value describes the approximants, not the physics.
        let mut series = vec![Rational::zero(); 15];
        series[0] = q(1, 1);
        series[1] = q(-1, 1);
        let est = dlog_pade(&series).unwrap();
        assert_eq!(est.family.len(), 1);
        assert_eq!(est.x_c_spread, 0.0);
        assert_eq!(est.agreed_rational, Some((q(1, 1), q(1, 1))));
    }

    #[test]
    fn short_series_without_a_real_zero_gives_a_single_zero_spread_approximant() {
        // Δ = 1 − x + x²/3 has no real zero. Through order 2 only [0/1] exists:
        // −1/(1 − x/3), pole 3 with residue +3, spread 0 by construction.
        let est = dlog_pade(&[q(1, 1), q(-1, 1), q(1, 3)]).unwrap();
        assert_eq!(est.family.len(), 1);
        assert_eq!(est.agreed_rational, Some((q(3, 1), q(3, 1))));
        assert_eq!(est.x_c_spread, 0.0);
        assert_eq!(est.z_nu_spread, 0.0);
    }

    #[test]
    fn roots_of_a_cubic() {
        // (x − 1)(x − 2)(x + 3) = x³ − 7x + 6
        let mut r: Vec<f64> = roots(&[6.0, -7.0, 0.0, 1.0])
            .unwrap()
            .iter()
            .map(|z| z.0)
            .collect();
        r.sort_by(f64::total_cmp);
        for (got, want) in r.iter().zip([-3.0, 1.0, 2.0]) {
            assert!((got - want).abs() < 1e-10, "{got} vs {want}");
        }
    }
}
