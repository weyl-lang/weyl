//! The residual protocol of the ED oracle.
//!
//! A multi-parameter series is compared with exact diagonalization along rays through the
//! origin, `(x, κ₁, κ₂) = t · (α, β₁, β₂)`. Along a ray the series is a polynomial in `t`
//! known through total order `n`, so the difference to the exact finite-size value must
//! vanish as `t^r`, with `r` the first omitted order that does not vanish. The oracle fits
//! the slope of `log |residual|` against `log t` and compares it with `r`:
//!
//! - Only residuals more than ten times above the estimated numerical error enter the fit.
//! - The fit uses the points of smallest `t`; larger ones are dropped while the slope is
//!   still bent by higher orders.
//! - A slope within 0.3 of `r`, or above it (the first omitted coefficient happens to
//!   vanish on this ray), passes. A slope more than 0.3 below `r` means a known order is
//!   wrong, and fails; the bad order is reported only when the slope sits within 0.3 of an
//!   integer no larger than `n`.
//! - Linked clusters that wrap around the ring enter at order `L`, so the comparison is
//!   conclusive only for `r < L`.
//!
//! A pass states agreement of a finite-size numerical value with the series. It proves
//! nothing about the symbolic derivation and never upgrades an error tag.

use std::collections::BTreeMap;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use smol_str::SmolStr;
use weyl_hir::lattice::{Extent, Lattice};
use weyl_hir::{ParamPoly, SirModel};
use weyl_num::Rational;
use weyl_tir::{Precision, TirKernel};

use crate::dd::{Dd, Real};
use crate::ed::{
    BlockHamiltonian, LanczosOpts, LinOp, Momentum, MomentumBasis, Reference, Sector,
    lowest_eigenvalue,
};
use crate::micro::{MicroModel, Reduced, ZLoop, eval_poly};
use crate::{Budget, OracleCounterexample, OracleDiag, RayPointWitness, Verdict};

/// What an observable is, in terms the solver can compute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EdQuantity {
    /// `(E_vac − offset) / L`, with `offset` a polynomial in the model parameters and the
    /// lattice extents.
    VacuumDensity { offset: ParamPoly },
    /// `E_min(k, one-particle sector) − E_min(0, vacuum sector)` at `k = 0` or `π`.
    Gap { momentum: Momentum },
}

/// One series to check.
#[derive(Debug, Clone)]
pub struct EdObservable {
    pub name: String,
    pub quantity: EdQuantity,
    /// A [`TirKernel::MultiSeriesTable`] over the claim's variables.
    pub series: TirKernel,
}

/// A comparison of series with exact diagonalization on one cylinder.
#[derive(Debug, Clone)]
pub struct EdClaim {
    /// The microscopic Hamiltonian, as SIR templates lowered from the HIR by the caller of
    /// the oracle (never the scheduler's working copy, which rewrites may have touched).
    pub sir: SirModel,
    pub lattice: Lattice,
    pub size_l: u32,
    pub height_w: u32,
    /// The expansion variables, in the order of the series' exponent vectors.
    pub vars: Vec<SmolStr>,
    /// Every other parameter of the model, at its value.
    pub fixed: BTreeMap<SmolStr, Rational>,
    pub observables: Vec<EdObservable>,
    /// The `H₀` template whose single violation is the particle of the gap observables.
    pub band: Option<SmolStr>,
    /// Directions `(α, β₁, …)` of the rays.
    pub rays: Vec<Vec<Rational>>,
    /// Values of `t`, ascending.
    pub t_values: Vec<Rational>,
    pub precision: Precision,
    /// Named loops whose eigenvalue in each sector the report states.
    pub z_loops: Vec<ZLoop>,
}

/// One symmetry sector the comparison diagonalized in.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SectorReport {
    /// `Vacuum` or the particle's `H₀` template.
    pub reference: Reference,
    pub momentum: Momentum,
    /// Eigenvalue of each symmetry generator the oracle found, in its own order.
    pub symmetry_values: Vec<i8>,
    /// Dimension of the momentum block.
    pub dimension: usize,
    /// Eigenvalue of each named loop of the claim; `None` if the loop is not a symmetry
    /// of the Hamiltonian (or the lattice has no such row).
    pub loops: Vec<(String, Option<i8>)>,
}

/// The default `t` values: seven points spanning the window `[0.01, 0.15]`.
pub fn default_t_values() -> Vec<Rational> {
    [
        (1, 100),
        (1, 64),
        (1, 40),
        (1, 25),
        (1, 16),
        (1, 10),
        (3, 20),
    ]
    .into_iter()
    .map(|(n, d)| Rational::new_i64(n, d).expect("nonzero denominator"))
    .collect()
}

/// How one observable fared on one ray.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RayOutcome {
    pub observable: String,
    pub ray: Vec<String>,
    /// Highest order of the series.
    pub known_order: u32,
    /// First omitted order expected not to vanish.
    pub expected_slope: f64,
    pub fitted_slope: Option<f64>,
    /// The `t` window of the fit.
    pub window: Option<(f64, f64)>,
    /// `(t, exact − series, numerical error)` at every `t`.
    pub residuals: Vec<(f64, f64, f64)>,
    pub status: RayStatus,
    pub first_bad_order: Option<u32>,
    pub note: String,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RayStatus {
    Pass,
    Fail,
    Inconclusive,
}

/// Everything the oracle did for a claim.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EdReport {
    pub outcomes: Vec<RayOutcome>,
    pub size_l: u32,
    pub height_w: u32,
    pub precision: Precision,
    /// Effective qubits after the stabilizer reduction and the conserved generators fixed.
    pub effective_qubits: usize,
    pub conserved: (usize, usize),
    /// Each sector used.
    pub sectors: Vec<SectorReport>,
    pub lanczos_iterations_max: usize,
    /// The `H₀` template of the one-particle sector, when a gap was compared.
    pub band: Option<String>,
    pub wall_ms: u64,
}

/// Least-squares slope of `ln y` against `ln x`.
fn slope(points: &[(f64, f64)]) -> f64 {
    let n = points.len() as f64;
    let (mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0);
    for &(x, y) in points {
        let (lx, ly) = (x.ln(), y.ln());
        sx += lx;
        sy += ly;
        sxx += lx * lx;
        sxy += lx * ly;
    }
    (n * sxy - sx * sy) / (n * sxx - sx * sx)
}

/// The first order above `n` not excluded by a parity pattern of the known coefficients:
/// if every known odd (or every known even, positive) order vanishes, so will the next.
fn first_omitted_order(coeffs: &[Rational]) -> u32 {
    let n = coeffs.len() as u32 - 1;
    let vanishes = |parity: u32| {
        let mut orders = (1..=n).filter(|k| k % 2 == parity).peekable();
        // At least two known orders of that parity, all zero.
        orders.peek().is_some()
            && (1..=n).filter(|k| k % 2 == parity).count() >= 2
            && orders.all(|k| coeffs[k as usize].is_zero())
    };
    let next = n + 1;
    if vanishes(next % 2) { next + 1 } else { next }
}

/// Judge one observable on one ray from its residuals `(t, residual, error)`, ascending.
fn judge(
    observable: &str,
    ray: &[Rational],
    coeffs: &[Rational],
    size_l: u32,
    residuals: Vec<(f64, f64, f64)>,
) -> RayOutcome {
    let known_order = coeffs.len() as u32 - 1;
    let r = first_omitted_order(coeffs);
    let mut out = RayOutcome {
        observable: observable.to_string(),
        ray: ray.iter().map(ToString::to_string).collect(),
        known_order,
        expected_slope: f64::from(r),
        fitted_slope: None,
        window: None,
        residuals,
        status: RayStatus::Inconclusive,
        first_bad_order: None,
        note: String::new(),
    };
    if r >= size_l {
        out.note = format!(
            "the first omitted order {r} is not below wrap order {size_l}: clusters wrapping the ring enter at order {size_l}, so a larger ring is needed"
        );
        return out;
    }
    // Signed residuals above the numerical noise, ascending in t.
    let usable: Vec<(f64, f64)> = out
        .residuals
        .iter()
        .filter(|(_, res, err)| res.abs() > 10.0 * *err)
        .map(|&(t, res, _)| (t, res))
        .collect();
    if usable.len() < 3 {
        out.note = format!(
            "only {} of {} residuals exceed ten times the numerical error",
            usable.len(),
            out.residuals.len()
        );
        return out;
    }
    let expected = f64::from(r);
    let same_sign = |pts: &[(f64, f64)]| pts.iter().all(|p| (p.1 > 0.0) == (pts[0].1 > 0.0));
    let abs = |pts: &[(f64, f64)]| -> Vec<(f64, f64)> {
        pts.iter().map(|&(t, res)| (t, res.abs())).collect()
    };
    // Largest window of smallest t, free of sign changes, whose slope matches.
    for len in (3..=usable.len()).rev() {
        if !same_sign(&usable[..len]) {
            continue;
        }
        let s = slope(&abs(&usable[..len]));
        if (s - expected).abs() <= 0.3 {
            out.fitted_slope = Some(s);
            out.window = Some((usable[0].0, usable[len - 1].0));
            out.status = RayStatus::Pass;
            out.note = format!("slope {s:.2} over {len} points");
            return out;
        }
    }
    let head = &usable[..3];
    let s = slope(&abs(head));
    out.fitted_slope = Some(s);
    out.window = Some((usable[0].0, usable[2].0));
    if same_sign(head) && s > expected {
        out.status = RayStatus::Pass;
        out.note = format!(
            "slope {s:.2} exceeds {r}: the order-{r} coefficient is negligible on this ray, and no known order is contradicted"
        );
        return out;
    }
    // The next order competes inside the window (typically the residual changes sign, as
    // for `ω(π)`, and a plain slope means nothing). If the known orders are right,
    // g(t) = residual / t^r is analytic at 0 and its linear extrapolations to t = 0 from
    // successive pairs of points agree; a wrong order m < r makes g grow like t^(m−r), and
    // the extrapolations grow with it by the ratio of successive t at least. The window
    // must be wide (t_3 >= 1.5 t_0) for that growth to show.
    if usable.len() >= 4
        && usable[..4].windows(2).all(|w| w[0].0 < w[1].0)
        && usable[3].0 >= 1.5 * usable[0].0
    {
        let g: Vec<(f64, f64)> = usable[..4]
            .iter()
            .map(|&(t, res)| (t, res / t.powf(expected)))
            .collect();
        let extrapolated: Vec<f64> = g
            .windows(2)
            .map(|w| (w[0].1 * w[1].0 - w[1].1 * w[0].0) / (w[1].0 - w[0].0))
            .collect();
        if extrapolated.iter().all(|a| a.is_finite()) {
            let (lo, hi) = extrapolated
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &a| {
                    (lo.min(a), hi.max(a))
                });
            let scale = lo.abs().max(hi.abs());
            if scale > 0.0 && hi - lo <= 0.3 * scale {
                let a = extrapolated[0];
                out.fitted_slope = Some(expected);
                out.window = Some((g[0].0, g[3].0));
                out.status = RayStatus::Pass;
                out.note = format!(
                    "orders {r} and {} compete in the window; residual / t^{r} extrapolates to a finite {a:.3e} at t = 0 from every pair of the four smallest t",
                    r + 1
                );
                return out;
            }
        }
    }
    // A failure needs a clean power law below the expected one: one sign, and the same
    // local slope on both halves of the window.
    let local = |p: (f64, f64), q: (f64, f64)| (q.1.abs() / p.1.abs()).ln() / (q.0 / p.0).ln();
    let clean = same_sign(head) && (local(head[0], head[1]) - local(head[1], head[2])).abs() <= 0.5;
    let min_valid_slope = f64::from(known_order + 1) - 0.5;
    if !clean {
        out.note = format!(
            "the residual is not a power law in the window (apparent slope {s:.2}): higher orders are not under control on this ray"
        );
        return out;
    }
    // A series known through `known_order` is mathematically valid whenever its remainder
    // decays at least as fast as `t^(known_order + 1)`, even if the parity heuristic
    // predicted a higher order `r = known_order + 2`.
    if s >= min_valid_slope {
        out.status = RayStatus::Pass;
        out.note = format!(
            "residual decays with slope {s:.2} >= {} (valid O(t^{}) remainder)",
            known_order + 1,
            known_order + 1
        );
        return out;
    }
    out.status = RayStatus::Fail;
    let nearest = s.round();
    if (s - nearest).abs() <= 0.3 && nearest >= 0.0 && nearest <= f64::from(known_order) {
        out.first_bad_order = Some(nearest as u32);
        out.note = format!(
            "slope {s:.2} instead of {r}: the series disagrees with exact diagonalization at order {nearest}"
        );
    } else {
        out.note = format!(
            "slope {s:.2} instead of {r}: a known order disagrees with exact diagonalization (not localized)"
        );
    }
    out
}

/// The parameter values at `t` on a ray.
fn point(claim: &EdClaim, ray: &[Rational], t: &Rational) -> BTreeMap<SmolStr, Rational> {
    let mut at = claim.fixed.clone();
    for (v, d) in claim.vars.iter().zip(ray) {
        at.insert(v.clone(), t * d);
    }
    for (extent, value) in [
        (&claim.lattice.circumference, claim.size_l),
        (&claim.lattice.height, claim.height_w),
    ] {
        if let Some(Extent::Symbol(s)) = extent {
            at.insert(s.clone(), Rational::from_i64(i64::from(value)));
        }
    }
    at
}

/// The `H₀` template whose single violation leaves the vacuum's symmetry sector: such a
/// particle cannot decay into the vacuum sector's states, so the lowest state of its
/// sector at small coupling is an isolated one-particle branch.
pub fn isolated_particle(
    red: &Reduced,
    at: &BTreeMap<SmolStr, Rational>,
) -> Result<SmolStr, String> {
    let vacuum = Sector::of(red, &Reference::Vacuum, at)?;
    let mut names: Vec<SmolStr> = Vec::new();
    for t in red
        .x_terms
        .iter()
        .chain(&red.z_terms)
        .filter(|t| t.unperturbed)
    {
        if !names.contains(&t.template) {
            names.push(t.template.clone());
        }
    }
    let isolated: Vec<SmolStr> = names
        .into_iter()
        .filter(|name| {
            Sector::of(
                red,
                &Reference::Particle {
                    template: name.clone(),
                },
                at,
            )
            .is_ok_and(|s| s.symmetry_values != vacuum.symmetry_values)
        })
        .collect();
    match isolated.as_slice() {
        [one] => Ok(one.clone()),
        [] => Err("no single excitation of H₀ is separated from the vacuum by a symmetry; the one-particle branch cannot be isolated".to_string()),
        many => Err(format!(
            "several excitations of H₀ leave the vacuum sector ({}); name the particle of the gap",
            many.iter().map(SmolStr::as_str).collect::<Vec<_>>().join(", ")
        )),
    }
}

fn inconclusive(reason: impl Into<String>) -> (Verdict, Option<EdReport>) {
    (
        Verdict::Inconclusive {
            reason: reason.into(),
        },
        None,
    )
}

/// Run the protocol at the claim's precision.
pub fn check_ed(claim: &EdClaim, budget: &Budget) -> (Verdict, Option<EdReport>) {
    match claim.precision {
        Precision::F64 => run::<f64>(claim, budget),
        Precision::DoubleDouble => run::<Dd>(claim, budget),
    }
}

fn run<R: Real>(claim: &EdClaim, budget: &Budget) -> (Verdict, Option<EdReport>) {
    let t0 = Instant::now();
    let over_budget = || t0.elapsed().as_millis() as u64 > budget.max_wall_ms;
    if claim.observables.is_empty() {
        return inconclusive("no series to compare");
    }
    if claim.rays.is_empty() || claim.t_values.len() < 3 {
        return inconclusive("the protocol needs at least one ray and three values of t");
    }
    if claim.t_values.iter().any(|t| *t <= Rational::zero())
        || !claim.t_values.windows(2).all(|w| w[0] < w[1])
    {
        return inconclusive("t_values must be positive and strictly increasing");
    }
    if let Some(ray) = claim.rays.iter().find(|r| r.len() != claim.vars.len()) {
        return inconclusive(format!(
            "ray {ray:?} does not have one component per expansion variable"
        ));
    }
    let model = match MicroModel::place(
        &claim.sir,
        &claim.lattice,
        claim.size_l as i32,
        claim.height_w as i32,
    ) {
        Ok(m) => m,
        Err(e) => return inconclusive(format!("microscopic model: {e}")),
    };
    let wants_gap = |m: Momentum| {
        claim
            .observables
            .iter()
            .any(|o| o.quantity == EdQuantity::Gap { momentum: m })
    };

    let mut report = EdReport {
        outcomes: Vec::new(),
        size_l: claim.size_l,
        height_w: claim.height_w,
        precision: claim.precision,
        effective_qubits: 0,
        conserved: (0, 0),
        sectors: Vec::new(),
        lanczos_iterations_max: 0,
        band: None,
        wall_ms: 0,
    };
    // Smallest perturbation order at which a connected cluster can wrap the ring of length L.
    let horizontal_span = |unperturbed: bool| -> u64 {
        claim
            .sir
            .terms
            .iter()
            .filter(|t| t.tags.is_unperturbed == unperturbed)
            .filter_map(|t| {
                let lo = t
                    .local
                    .factors
                    .iter()
                    .map(|f| i64::from(f.offset.0[0]))
                    .min()?;
                let hi = t
                    .local
                    .factors
                    .iter()
                    .map(|f| i64::from(f.offset.0[0]))
                    .max()?;
                Some(hi.abs_diff(lo))
            })
            .max()
            .unwrap_or(0)
    };
    let max_step = horizontal_span(false)
        .saturating_add(horizontal_span(true))
        .max(1);
    let wrap_order = u64::from(claim.size_l)
        .div_ceil(max_step)
        .min(u64::from(u32::MAX)) as u32;

    for ray in &claim.rays {
        // Choose a generic point on the ray where every term active at any sampled t is
        // nonzero, so Reduced::new never permanently drops a term that only vanishes at t = 1.
        let mut ever_active = vec![false; model.terms.len()];
        for t in &claim.t_values {
            let at = point(claim, ray, t);
            for (idx, term) in model.terms.iter().enumerate() {
                if !ever_active[idx] {
                    match eval_poly(&term.coeff, &at) {
                        Ok(v) if !v.is_zero() => ever_active[idx] = true,
                        Ok(_) => {}
                        Err(e) => return inconclusive(format!("parameter evaluation: {e}")),
                    }
                }
            }
        }
        let mut generic = point(claim, ray, &Rational::one());
        let covers_all = |at: &BTreeMap<SmolStr, Rational>| -> Result<bool, String> {
            for (idx, term) in model.terms.iter().enumerate() {
                if ever_active[idx] && eval_poly(&term.coeff, at)?.is_zero() {
                    return Ok(false);
                }
            }
            Ok(true)
        };
        let mut covered = match covers_all(&generic) {
            Ok(c) => c,
            Err(e) => return inconclusive(format!("parameter evaluation: {e}")),
        };
        if !covered {
            let mut candidates: Vec<Rational> = claim.t_values.clone();
            for k in 2i64..=64 {
                candidates.push(Rational::from_i64(k));
                candidates.push(Rational::new_i64(1, k + 1).expect("nonzero denominator"));
            }
            for cand in &candidates {
                let at = point(claim, ray, cand);
                match covers_all(&at) {
                    Ok(true) => {
                        generic = at;
                        covered = true;
                        break;
                    }
                    Ok(false) => {}
                    Err(e) => return inconclusive(format!("parameter evaluation: {e}")),
                }
            }
            if !covered {
                return inconclusive(
                    "could not find a generic point on the ray where all active terms are simultaneously nonzero",
                );
            }
        }
        let red = match Reduced::new(&model, &generic) {
            Ok(r) => r,
            Err(e) => return inconclusive(format!("stabilizer reduction: {e}")),
        };
        report.effective_qubits = red.n_eff;
        report.conserved = (red.rank_x, red.rank_z);

        // The sectors this ray needs: (reference, momentum).
        let mut wanted: Vec<(Reference, Momentum)> = vec![(Reference::Vacuum, Momentum::Zero)];
        if wants_gap(Momentum::Zero) || wants_gap(Momentum::Pi) {
            let band = match &claim.band {
                Some(b) => b.clone(),
                None => match isolated_particle(&red, &generic) {
                    Ok(b) => b,
                    Err(e) => return inconclusive(e),
                },
            };
            report.band = Some(band.to_string());
            for m in [Momentum::Zero, Momentum::Pi] {
                if wants_gap(m) {
                    wanted.push((
                        Reference::Particle {
                            template: band.clone(),
                        },
                        m,
                    ));
                }
            }
        }
        struct Prepared<R> {
            sector: Sector,
            basis: MomentumBasis,
            start: Vec<R>,
        }
        let mut prepared: Vec<Prepared<R>> = Vec::new();
        for (reference, momentum) in &wanted {
            let sector = match Sector::of(&red, reference, &generic) {
                Ok(s) => s,
                Err(e) => return inconclusive(format!("sector of {reference:?}: {e}")),
            };
            // Building the momentum basis needs one vector of the whole sector and the
            // orbit tables (6 bytes per state).
            let bytes = (sector.dim() as u64).saturating_mul(R::BYTES + 10);
            if bytes.saturating_mul(2) > budget.max_mem_bytes {
                return inconclusive(format!(
                    "a sector of dimension 2^{} needs {} MiB for its orbit tables; the memory budget is {} MiB",
                    sector.nf,
                    bytes >> 20,
                    budget.max_mem_bytes >> 20
                ));
            }
            let Some(perm) = red
                .translation
                .as_ref()
                .and_then(|map| sector.translation(map))
            else {
                return inconclusive(
                    "translation does not act as a permutation of the reduced basis; momentum sectors are unavailable",
                );
            };
            let basis = match MomentumBasis::new(&perm, claim.size_l as usize, *momentum) {
                Ok(b) => b,
                Err(e) => return inconclusive(e),
            };
            drop(perm);
            let start = match sector.reference_state::<R>(&red) {
                Ok(v) => basis.project(&v),
                Err(e) => return inconclusive(format!("reference state of {reference:?}: {e}")),
            };
            if !report
                .sectors
                .iter()
                .any(|s| s.reference == *reference && s.momentum == *momentum)
            {
                let loops = claim
                    .z_loops
                    .iter()
                    .map(|lp| {
                        let value = model
                            .z_loop_word(lp)
                            .and_then(|word| red.reduce_z_word(word))
                            .and_then(|(sign, mask)| sector.z_value(mask).map(|v| v * sign));
                        (lp.name.clone(), value)
                    })
                    .collect();
                report.sectors.push(SectorReport {
                    reference: reference.clone(),
                    momentum: *momentum,
                    symmetry_values: sector.symmetry_values.clone(),
                    dimension: basis.dim(),
                    loops,
                });
            }
            prepared.push(Prepared {
                sector,
                basis,
                start,
            });
        }

        // Energies `[sector][t]` with their error estimates.
        let mut energies: Vec<Vec<(R, f64)>> = vec![Vec::new(); prepared.len()];
        for t in &claim.t_values {
            let at = point(claim, ray, t);
            for (i, p) in prepared.iter().enumerate() {
                if over_budget() {
                    return inconclusive(format!(
                        "wall-clock budget of {} s exhausted after {} of {} eigenvalue problems on ray {:?} (L = {}, sector dimension 2^{})",
                        budget.max_wall_ms / 1000,
                        energies.iter().map(Vec::len).sum::<usize>(),
                        prepared.len() * claim.t_values.len(),
                        ray.iter().map(ToString::to_string).collect::<Vec<_>>(),
                        claim.size_l,
                        p.sector.nf
                    ));
                }
                let h = match BlockHamiltonian::<R>::new(&red, &p.sector, &p.basis, &at) {
                    Ok(h) => h,
                    Err(e) => return inconclusive(format!("sector Hamiltonian: {e}")),
                };
                // Reorthogonalized Lanczos keeps its vectors: as many as fit.
                let denom = (h.dim().max(1) as u64).saturating_mul(R::BYTES);
                let max_vectors = ((budget.max_mem_bytes / 2 / denom) as usize).min(200);
                if max_vectors < 16 {
                    return inconclusive(format!(
                        "a momentum block of dimension {} leaves room for only {max_vectors} Lanczos vectors in the memory budget of {} MiB",
                        h.dim(),
                        budget.max_mem_bytes >> 20
                    ));
                }
                let opts = LanczosOpts {
                    max_vectors,
                    ..LanczosOpts::default()
                };
                let e = match lowest_eigenvalue(&h, p.start.clone(), None, &opts) {
                    Ok(e) => e,
                    Err(e) => return inconclusive(format!("Lanczos: {e}")),
                };
                if !e.converged {
                    return inconclusive(format!(
                        "Lanczos did not converge in {} steps at t = {t} (residual {:.1e}, gap {:.1e})",
                        e.iterations, e.residual, e.gap
                    ));
                }
                report.lanczos_iterations_max = report.lanczos_iterations_max.max(e.iterations);
                energies[i].push((e.value, e.error));
            }
        }

        for obs in &claim.observables {
            // Reorder the ray direction by variable name to match `obs.series`'s own variable
            // order, rejecting missing, duplicate, or extra variables.
            let series_vars = match &obs.series {
                TirKernel::MultiSeriesTable { vars, .. }
                | TirKernel::OperatorSeries { vars, .. } => Some(vars.as_slice()),
                _ => None,
            };
            let aligned_ray: Option<Vec<Rational>> = series_vars.and_then(|sv| {
                let mut claim_map = std::collections::HashMap::new();
                for (name, val) in claim.vars.iter().zip(ray.iter()) {
                    if claim_map.insert(name.as_str(), val.clone()).is_some() {
                        return None;
                    }
                }
                if sv.len() != claim_map.len() {
                    return None;
                }
                let mut seen = std::collections::HashSet::new();
                let mut dir = Vec::with_capacity(sv.len());
                for v in sv {
                    if !seen.insert(v.as_str()) {
                        return None;
                    }
                    dir.push(claim_map.get(v.as_str())?.clone());
                }
                Some(dir)
            });
            let Some(coeffs) = aligned_ray
                .as_deref()
                .and_then(|dir| obs.series.along_ray(dir, series_order(&obs.series)))
                .filter(|c| !c.is_empty())
            else {
                return inconclusive(format!(
                    "`{}` is not a multi-parameter series over the claim's variables",
                    obs.name
                ));
            };
            let sector_of = |reference_is_vacuum: bool, momentum: Momentum| {
                wanted
                    .iter()
                    .position(|(r, m)| {
                        matches!(r, Reference::Vacuum) == reference_is_vacuum && *m == momentum
                    })
                    .expect("sector prepared")
            };
            let mut residuals = Vec::new();
            for (ti, t) in claim.t_values.iter().enumerate() {
                let at = point(claim, ray, t);
                let (e_vac, err_vac) = energies[sector_of(true, Momentum::Zero)][ti];
                let (exact, err) = match &obs.quantity {
                    EdQuantity::VacuumDensity { offset } => {
                        let offset = match eval_poly(offset, &at) {
                            Ok(v) => v,
                            Err(e) => {
                                return inconclusive(format!("offset of `{}`: {e}", obs.name));
                            }
                        };
                        let cells = R::from_f64(f64::from(claim.size_l));
                        (
                            (e_vac - R::from_rational(&offset)) / cells,
                            err_vac / f64::from(claim.size_l),
                        )
                    }
                    EdQuantity::Gap { momentum } => {
                        let (e_p, err_p) = energies[sector_of(false, *momentum)][ti];
                        (e_p - e_vac, err_p + err_vac)
                    }
                };
                // Horner evaluation of the series at t, at working precision.
                let tt = R::from_rational(t);
                let series = coeffs
                    .iter()
                    .rev()
                    .fold(R::ZERO, |acc, c| acc * tt + R::from_rational(c));
                let residual = (exact - series).to_f64();
                let roundoff = 64.0 * R::EPSILON * exact.to_f64().abs().max(1.0);
                residuals.push((t.to_f64(), residual, err + roundoff));
            }
            report
                .outcomes
                .push(judge(&obs.name, ray, &coeffs, wrap_order, residuals));
        }
    }
    report.wall_ms = t0.elapsed().as_millis() as u64;

    let verdict = if let Some(bad) = report.outcomes.iter().find(|o| o.status == RayStatus::Fail) {
        let worst_point = bad
            .residuals
            .iter()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map(|&(t, residual, numerical_error)| RayPointWitness {
                t,
                residual,
                numerical_error,
            });
        Verdict::Fail(OracleDiag {
            oracle: "oracle.ed".to_string(),
            observable: bad.observable.clone(),
            message: format!("on ray ({}): {}", bad.ray.join(", "), bad.note),
            residual_slope: bad.fitted_slope,
            expected_slope: Some(bad.expected_slope),
            first_bad_order: bad.first_bad_order,
            precision: claim.precision,
            hints: vec![format!(
                "L = {}, W = {}, {} effective qubits, fit window {:?}",
                claim.size_l, claim.height_w, report.effective_qubits, bad.window
            )],
            counterexample: Some(Box::new(OracleCounterexample::RayResidual {
                observable: bad.observable.clone(),
                ray: bad.ray.clone(),
                size_l: claim.size_l,
                height_w: claim.height_w,
                fit_window: bad.window,
                fitted_slope: bad.fitted_slope,
                expected_slope: bad.expected_slope,
                first_bad_order: bad.first_bad_order,
                worst_point,
            })),
        })
    } else if let Some(open) = report
        .outcomes
        .iter()
        .find(|o| o.status == RayStatus::Inconclusive)
    {
        Verdict::Inconclusive {
            reason: format!(
                "`{}` on ray ({}): {}",
                open.observable,
                open.ray.join(", "),
                open.note
            ),
        }
    } else {
        Verdict::Pass
    };
    (verdict, Some(report))
}

/// Highest total order a series is known through: one below its truncation, or its highest
/// term when it carries no truncation.
fn series_order(series: &TirKernel) -> u32 {
    match series {
        TirKernel::MultiSeriesTable { terms, err, .. }
        | TirKernel::OperatorSeries { terms, err, .. } => err
            .trunc
            .generators
            .iter()
            .map(|g| g.total_degree())
            .min()
            .map(|d| d.saturating_sub(1))
            .unwrap_or_else(|| {
                terms
                    .iter()
                    .map(|(e, _)| {
                        let deg: u64 = e.iter().map(|&x| u64::from(x)).sum();
                        u32::try_from(deg).unwrap_or(u32::MAX)
                    })
                    .max()
                    .unwrap_or(0)
            }),
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(n: i64, d: i64) -> Rational {
        Rational::new_i64(n, d).unwrap()
    }

    fn residuals(f: impl Fn(f64) -> f64) -> Vec<(f64, f64, f64)> {
        default_t_values()
            .iter()
            .map(|t| (t.to_f64(), f(t.to_f64()), 1e-28))
            .collect()
    }

    #[test]
    fn omitted_order_respects_parity_patterns() {
        let z = Rational::zero;
        // 1 + x² + x⁴: odd orders vanish, so after order 4 the next is 6.
        assert_eq!(
            first_omitted_order(&[q(1, 1), z(), q(1, 1), z(), q(1, 1)]),
            6
        );
        // After order 5 of the same series the next is 6 as well.
        assert_eq!(
            first_omitted_order(&[q(1, 1), z(), q(1, 1), z(), q(1, 1), z()]),
            6
        );
        assert_eq!(first_omitted_order(&[q(1, 1), q(1, 1), q(1, 1)]), 3);
        // One vanishing odd order is not a pattern.
        assert_eq!(first_omitted_order(&[q(1, 1), z(), q(1, 1)]), 3);
    }

    #[test]
    fn clean_power_law_passes_and_wrong_order_fails_with_location() {
        let coeffs = vec![q(1, 1); 7]; // known through order 6, next is 7
        let ray = [q(1, 1)];
        let pass = judge("e", &ray, &coeffs, 12, residuals(|t| 3.0 * t.powi(7)));
        assert_eq!(pass.status, RayStatus::Pass, "{}", pass.note);
        assert!((pass.fitted_slope.unwrap() - 7.0).abs() < 0.05);

        // A wrong order-4 coefficient leaves a t⁴ residual.
        let fail = judge(
            "e",
            &ray,
            &coeffs,
            12,
            residuals(|t| 0.5 * t.powi(4) + 3.0 * t.powi(7)),
        );
        assert_eq!(fail.status, RayStatus::Fail);
        assert_eq!(fail.first_bad_order, Some(4));
    }

    #[test]
    fn higher_order_bending_shrinks_the_window() {
        let coeffs = vec![q(1, 1); 5]; // next order 5
        let ray = [q(1, 1)];
        // A large t⁶ correction bends the slope at the upper end of the window.
        let out = judge(
            "e",
            &ray,
            &coeffs,
            12,
            residuals(|t| t.powi(5) * (1.0 + 60.0 * t)),
        );
        assert_eq!(out.status, RayStatus::Pass, "{}", out.note);
        assert!(out.window.unwrap().1 < 0.15);
    }

    #[test]
    fn noise_and_wrapping_are_inconclusive() {
        let coeffs = vec![q(1, 1); 5];
        let ray = [q(1, 1)];
        let noisy = judge("e", &ray, &coeffs, 12, residuals(|_| 1e-28));
        assert_eq!(noisy.status, RayStatus::Inconclusive);
        // Next order 5 on a ring of 5 cells: wrapping clusters enter at the same order.
        let wrapped = judge("e", &ray, &coeffs, 5, residuals(|t| t.powi(5)));
        assert_eq!(wrapped.status, RayStatus::Inconclusive);
        assert!(wrapped.note.contains("larger ring"));
    }

    #[test]
    fn competing_next_order_passes_only_when_the_known_orders_hold() {
        let coeffs = vec![q(1, 1); 6]; // known through order 5, next is 6
        let ray = [q(1, 1)];
        // t⁶(0.45 − 18 t): the residual changes sign near t = 0.025.
        let ok = judge(
            "e",
            &ray,
            &coeffs,
            12,
            residuals(|t| t.powi(6) * (0.45 - 18.0 * t)),
        );
        assert_eq!(ok.status, RayStatus::Pass, "{}", ok.note);
        assert!(ok.note.contains("compete"));
        // A wrong order 5 that changes sign against a legitimate order 6 is not passed,
        // and not localized either.
        let mixed = judge(
            "e",
            &ray,
            &coeffs,
            12,
            residuals(|t| t.powi(6) - 0.02 * t.powi(5)),
        );
        assert_eq!(mixed.status, RayStatus::Inconclusive, "{}", mixed.note);
        // A wrong order 4 that dominates is a failure with its order.
        let bad = judge(
            "e",
            &ray,
            &coeffs,
            12,
            residuals(|t| 1e-3 * t.powi(4) + t.powi(6) * (0.45 - 18.0 * t)),
        );
        assert_eq!(bad.status, RayStatus::Fail, "{}", bad.note);
        assert_eq!(bad.first_bad_order, Some(4));
    }

    #[test]
    fn faster_decay_than_expected_is_not_a_failure() {
        let coeffs = vec![q(1, 1); 5];
        let ray = [q(1, 1)];
        let out = judge("e", &ray, &coeffs, 12, residuals(|t| t.powi(7)));
        assert_eq!(out.status, RayStatus::Pass);
        assert!(out.note.contains("negligible"));
    }
}
