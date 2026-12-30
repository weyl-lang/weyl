//! The residual protocol of the ED oracle.
//!
//! A multi-parameter series is compared with exact diagonalization along rays through the
//! origin, `(x, κ₁, κ₂) = t · (α, β₁, β₂)`. Along a ray the series is a polynomial in `t`
//! known through total order `n`. The expected residual is `O(t^(n+1))`. Its fitted
//! log–log slope can exceed `n+1` if the leading coefficient vanishes on the ray.
//!
//! The target order must be below the wrap order. Only residuals exceeding ten times
//! the numerical error enter the fit. Stable same-sign windows and extrapolations of
//! the signed residual divided by `t^(n+1)` distinguish competing orders from a
//! mismatch. Failure requires a stable three-point slope at or below `n+0.5`.
//!
//! A pass states agreement of a finite-size numerical value with the series. It proves
//! nothing about the symbolic derivation and never upgrades an error tag.

use std::collections::BTreeMap;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use smol_str::SmolStr;
use weyl_num::Rational;
use weyl_sir::lattice::{Extent, Lattice};
use weyl_sir::{ParamPoly, SirModel};
use weyl_tir::{Precision, TirKernel};

use crate::dd::{Dd, Real};
use crate::ed::{
    BlockHamiltonian, Eigenvalue, LanczosOpts, LanczosTiming, LinOp, Momentum, MomentumBasis,
    Reference, Sector, lowest_eigenvalue_timed,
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
    /// Target slope `known_order + 1`.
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct OrderCoverage {
    pub from: u32,
    pub through: u32,
    pub truncated_at: u32,
    pub verdict: RayStatus,
}

pub fn order_coverage(
    reached: u32,
    requested: Option<u32>,
    status: RayStatus,
    first_bad: Option<u32>,
) -> Vec<OrderCoverage> {
    let mut ranges = Vec::new();
    let mut record = |from, through, verdict| {
        ranges.push(OrderCoverage {
            from,
            through,
            truncated_at: reached,
            verdict,
        })
    };
    if let Some(bad) = first_bad.filter(|&n| n <= reached) {
        if bad > 0 {
            record(0, bad - 1, RayStatus::Inconclusive);
        }
        record(bad, bad, RayStatus::Fail);
        if bad < reached {
            record(bad + 1, reached, RayStatus::Inconclusive);
        }
    } else {
        record(0, reached, status);
    }
    if let Some(n) = requested.filter(|&n| n > reached) {
        record(reached + 1, n, RayStatus::Inconclusive);
    }
    ranges
}

impl RayOutcome {
    pub fn coefficient_coverage(&self, requested: Option<u32>) -> Vec<OrderCoverage> {
        order_coverage(
            self.known_order,
            requested,
            self.status,
            self.first_bad_order,
        )
    }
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
    /// Who computed the eigenvalues: the oracle's own Lanczos, or the external solver
    /// as it names itself.
    #[serde(default)]
    pub solver: String,
    /// The eigenvalues the protocol judged, one document per ray in the schema an
    /// external solver returns ([`ENERGIES_SCHEMA`]), rounded to f64.
    #[serde(default)]
    pub energies: Vec<ExternalEnergies>,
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

/// Judge one observable on one ray from its residuals `(t, residual, error)`, ascending.
fn judge(
    observable: &str,
    ray: &[Rational],
    coeffs: &[Rational],
    size_l: u32,
    residuals: Vec<(f64, f64, f64)>,
) -> RayOutcome {
    judge_residuals(
        observable,
        ray,
        coeffs.len() as u32 - 1,
        Some(size_l),
        residuals,
    )
}

pub(crate) fn judge_residuals(
    observable: &str,
    ray: &[Rational],
    known_order: u32,
    wrap: Option<u32>,
    residuals: Vec<(f64, f64, f64)>,
) -> RayOutcome {
    let r = known_order + 1;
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
    if let Some(size_l) = wrap
        && r >= size_l
    {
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
    let head = &usable[..3];
    let local = |p: (f64, f64), q: (f64, f64)| (q.1.abs() / p.1.abs()).ln() / (q.0 / p.0).ln();
    let first_slope = local(head[0], head[1]);
    let clean = same_sign(head) && (first_slope - local(head[1], head[2])).abs() <= 0.5;
    // A higher-order correction can make a wrong leading power look right on
    // a wider window. Never let that fit override a clean low-order conflict.
    let s = slope(&abs(head));
    let low_order_conflict = clean && s <= expected - 0.5;
    for len in (3..=usable.len()).rev() {
        if !clean || low_order_conflict || !same_sign(&usable[..len]) {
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
    out.fitted_slope = Some(s);
    out.window = Some((usable[0].0, usable[2].0));
    if clean && s > expected {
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
    // the extrapolations grow with it by the ratio of successive t at least.
    if usable.len() >= 4
        && (s < expected || !same_sign(&usable[..4]))
        && usable[..4].windows(2).all(|w| w[0].0 < w[1].0)
        && usable[..4].windows(3).all(|w| w[2].0 >= 1.5 * w[0].0)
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
                // Cancellation of consecutive orders can bend the slope down
                // as t increases. Require the smallest pair to have recovered
                // from the low-order conflict before accepting that explanation.
                if low_order_conflict && first_slope <= expected - 0.5 {
                    out.note = format!(
                        "the three smallest usable points have slope {s:.2} instead of {r}, but extrapolation suggests competing orders; sample smaller t"
                    );
                    return out;
                }
                let a = extrapolated[0];
                out.window = Some((g[0].0, g[3].0));
                out.fitted_slope = Some(slope(&abs(&usable[..4])));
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
    if !low_order_conflict {
        out.note = format!(
            "the residual is not a power law in the window (apparent slope {s:.2}): higher orders are not under control on this ray"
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
pub(crate) fn point(
    claim: &EdClaim,
    ray: &[Rational],
    t: &Rational,
) -> BTreeMap<SmolStr, Rational> {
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
            cause: crate::InconclusiveCause::Comparison,
            reason: reason.into(),
        },
        None,
    )
}

/// What one ray needs before any eigenvalue: a generic point of the ray, the stabilizer
/// reduction there, the particle of the gap observables, and the sectors to diagonalize.
pub(crate) struct RaySetup {
    pub(crate) red: Reduced,
    pub(crate) band: Option<SmolStr>,
    /// `(reference, momentum, sector)`, the vacuum at momentum 0 first.
    pub(crate) wanted: Vec<(Reference, Momentum, Sector)>,
}

pub(crate) fn ray_setup(
    claim: &EdClaim,
    model: &MicroModel,
    ray: &[Rational],
) -> Result<RaySetup, String> {
    let wants_gap = |m: Momentum| {
        claim
            .observables
            .iter()
            .any(|o| o.quantity == EdQuantity::Gap { momentum: m })
    };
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
                    Err(e) => return Err(format!("parameter evaluation: {e}")),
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
        Err(e) => return Err(format!("parameter evaluation: {e}")),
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
                Err(e) => return Err(format!("parameter evaluation: {e}")),
            }
        }
        if !covered {
            return Err(
                "could not find a generic point on the ray where all active terms are simultaneously nonzero"
                    .to_string(),
            );
        }
    }
    // The eigenproblem solved is H at the sampled t: a term that vanishes at all of them is
    // not part of it, and must not cost the reduction a symmetry the samples have.
    let sampled = MicroModel {
        terms: model
            .terms
            .iter()
            .zip(&ever_active)
            .filter(|&(_, &active)| active)
            .map(|(t, _)| t.clone())
            .collect(),
        ..model.clone()
    };
    let red = Reduced::new(&sampled, &generic).map_err(|e| format!("stabilizer reduction: {e}"))?;

    // The sectors this ray needs: (reference, momentum).
    let mut wanted: Vec<(Reference, Momentum)> = vec![(Reference::Vacuum, Momentum::Zero)];
    let mut band = None;
    if wants_gap(Momentum::Zero) || wants_gap(Momentum::Pi) {
        let template = match &claim.band {
            Some(b) => b.clone(),
            None => isolated_particle(&red, &generic)?,
        };
        band = Some(template.clone());
        for m in [Momentum::Zero, Momentum::Pi] {
            if wants_gap(m) {
                wanted.push((
                    Reference::Particle {
                        template: template.clone(),
                    },
                    m,
                ));
            }
        }
    }
    let wanted = wanted
        .into_iter()
        .map(|(reference, momentum)| {
            let sector = Sector::of(&red, &reference, &generic)
                .map_err(|e| format!("sector of {reference:?}: {e}"))?;
            Ok((reference, momentum, sector))
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(RaySetup { red, band, wanted })
}

/// Converged energies retain their working precision; Krylov vectors are released
/// after each solve. The reduced operator and sector include the ray-dependent
/// stabilizer signs, symmetry generators and reference state.
#[derive(Debug, Default)]
pub struct EdEnergyCache {
    f64_blocks: Vec<ReducedSpectrum<f64>>,
    dd_blocks: Vec<ReducedSpectrum<Dd>>,
}

#[derive(Debug)]
struct ReducedSpectrum<R> {
    seed: u64,
    size: (u32, u32),
    red: Reduced,
    blocks: Vec<BlockSpectrum<R>>,
}

#[derive(Debug)]
struct BlockSpectrum<R> {
    sector: Sector,
    momentum: Momentum,
    dimension: usize,
    points: BTreeMap<BTreeMap<SmolStr, Rational>, Eigenvalue<R>>,
}

#[derive(Debug, Default, Serialize)]
pub struct EdWork {
    pub solves: usize,
    pub energy_hits: usize,
    pub preparation_us: u64,
    pub hamiltonian_us: u64,
    pub lanczos_us: u64,
    /// Subsets of lanczos_us.
    pub matvec_us: u64,
    pub reorthogonalization_us: u64,
    pub comparison_us: u64,
}

impl EdEnergyCache {
    /// Re-evaluate the current observables against converged energies.
    pub fn check(
        &mut self,
        claim: &EdClaim,
        budget: &Budget,
        work: &mut EdWork,
    ) -> (Verdict, Option<EdReport>) {
        match claim.precision {
            Precision::F64 => run(claim, budget, None, &mut self.f64_blocks, work),
            Precision::DoubleDouble => run(claim, budget, None, &mut self.dd_blocks, work),
        }
    }
}

pub fn check_ed(claim: &EdClaim, budget: &Budget) -> (Verdict, Option<EdReport>) {
    EdEnergyCache::default().check(claim, budget, &mut EdWork::default())
}

/// Run the protocol on eigenvalues an external solver computed from the models of
/// [`crate::export::export_claim`], one [`ExternalEnergies`] per ray. The sectors, the
/// series and the judgement are the oracle's own; only the eigenvalues come from outside,
/// and every block must be the sector the oracle would have diagonalized: same reference,
/// momentum, symmetry eigenvalues, loop eigenvalues and dimension, at the claim's `t`.
///
/// The eigenvalues and their stated errors are taken on trust: what is checked is that they
/// belong to the exported model and to the oracle's sectors, not that they are eigenvalues
/// of it. The check is a cross-check of two solvers, not a certificate.
pub fn check_ed_external(
    claim: &EdClaim,
    budget: &Budget,
    external: &[ExternalEnergies],
) -> (Verdict, Option<EdReport>) {
    if let Err(e) = validate_external(claim, external) {
        return inconclusive(format!("external solver: {e}"));
    }
    run::<f64>(
        claim,
        budget,
        Some(external),
        &mut Vec::new(),
        &mut EdWork::default(),
    )
}

/// The keys of an exported model that fix its Hamiltonian; an [`ExternalEnergies`] echoes
/// them so its eigenvalues are bound to the model they were computed from.
pub const MODEL_KEYS: [&str; 5] = ["n_eff", "z_terms", "x_terms", "translation", "points"];

/// What every set of external eigenvalues must satisfy before any of it is used: a known
/// schema, one document per ray of the claim, the very model exported for that ray, one
/// block per sector and momentum, and a reference overlap in `[0, 1]` for every eigenvalue.
fn validate_external(claim: &EdClaim, external: &[ExternalEnergies]) -> Result<(), String> {
    let exported = crate::export::export_claim(claim)?;
    let mut seen: Vec<Vec<Rational>> = Vec::new();
    for e in external {
        if e.schema != ENERGIES_SCHEMA {
            return Err(format!("unsupported schema `{}`", e.schema));
        }
        let ray = e
            .ray
            .iter()
            .map(|s| {
                s.parse::<Rational>()
                    .map_err(|err| format!("`{s}` is not an exact rational: {err}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let ray_text = e.ray.join(", ");
        if seen.contains(&ray) {
            return Err(format!("two sets of eigenvalues for ray ({ray_text})"));
        }
        let Some(index) = claim.rays.iter().position(|r| *r == ray) else {
            return Err(format!(
                "eigenvalues for ray ({ray_text}), which the claim does not have"
            ));
        };
        seen.push(ray);
        for key in MODEL_KEYS {
            if e.model.get(key) != exported[index].get(key) {
                return Err(format!(
                    "the eigenvalues for ray ({ray_text}) belong to a model whose `{key}` is not \
                     the exported one"
                ));
            }
        }
        for (i, block) in e.blocks.iter().enumerate() {
            let what = format!(
                "{} sector at k = {} on ray ({ray_text})",
                block.sector, block.momentum
            );
            if e.blocks[..i].iter().any(|b| {
                b.sector == block.sector && b.band == block.band && b.momentum == block.momentum
            }) {
                return Err(format!("{} returned the {what} twice", e.solver));
            }
            for energy in &block.energies {
                match energy.reference_overlap {
                    None => {
                        return Err(format!(
                            "the {what} at t = {} states no reference overlap",
                            energy.t
                        ));
                    }
                    Some(o) if !(0.0..=1.0 + 1e-9).contains(&o) => {
                        return Err(format!(
                            "the {what} at t = {} has reference overlap {o}, outside [0, 1]",
                            energy.t
                        ));
                    }
                    Some(_) => {}
                }
            }
        }
    }
    Ok(())
}

/// Least weight the reference state must have in the lowest level an external solver
/// reports, at every `t`.
pub const MIN_REFERENCE_OVERLAP: f64 = 0.5;

/// Schema of the eigenvalues an external solver returns.
pub const ENERGIES_SCHEMA: &str = "weyl.ed-energies";

/// The lowest eigenvalue of every block of one exported ray, as an external solver found it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalEnergies {
    pub schema: String,
    /// The solver and its version, as it reports itself.
    pub solver: String,
    /// The ray direction, one exact rational per expansion variable.
    pub ray: Vec<String>,
    /// The exported model the eigenvalues belong to, restricted to [`MODEL_KEYS`]
    /// when only the identifying fields are retained.
    #[serde(default)]
    pub model: serde_json::Value,
    pub blocks: Vec<ExternalBlock>,
}

/// One sector at one momentum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalBlock {
    /// `vacuum` or `one-particle`.
    pub sector: String,
    /// The particle's `H₀` template.
    pub band: Option<String>,
    /// `0` or `pi`.
    pub momentum: String,
    /// The symmetry generators the solver imposed, as hexadecimal `Z̃` masks.
    pub symmetry_generators: Vec<String>,
    /// The eigenvalue it imposed for each of them.
    pub symmetry_values: Vec<i8>,
    /// The eigenvalue of each named loop in the block (`None` if it is not conserved).
    pub wilson: BTreeMap<String, Option<i8>>,
    /// Dimension of the momentum block the solver diagonalized.
    pub dimension: usize,
    pub energies: Vec<ExternalEnergy>,
}

/// The lowest eigenvalue at one point of the ray.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalEnergy {
    pub t: String,
    pub value: f64,
    /// Bound on the eigenvalue error the solver states (its eigen-residual norm).
    pub error: f64,
    /// Weight of the reference state in the solver's lowest level; required of an
    /// external solver or the internal reference-state Lanczos solve.
    #[serde(default)]
    pub reference_overlap: Option<f64>,
}

/// Value, error and reference weight of each block at each sampling point.
type EnergyTable = Vec<Vec<(f64, f64, Option<f64>)>>;

/// The external eigenvalues of one ray as `[block][t]`, after checking that every block is
/// the sector the oracle prepared.
fn external_energies(
    external: &[ExternalEnergies],
    claim: &EdClaim,
    ray: &[Rational],
    blocks: &[(&Sector, &SectorReport)],
) -> Result<(String, EnergyTable), String> {
    let rational = |s: &str| {
        s.parse::<Rational>()
            .map_err(|e| format!("`{s}` is not an exact rational: {e}"))
    };
    let ray_text = ray
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let mut doc = None;
    for e in external {
        if e.schema != ENERGIES_SCHEMA {
            return Err(format!("unsupported schema `{}`", e.schema));
        }
        let dir = e
            .ray
            .iter()
            .map(|s| rational(s))
            .collect::<Result<Vec<_>, _>>()?;
        if dir == ray && doc.replace(e).is_some() {
            return Err(format!("two sets of eigenvalues for ray ({ray_text})"));
        }
    }
    let doc = doc.ok_or_else(|| format!("no eigenvalues for ray ({ray_text})"))?;
    let label = |m: Momentum| match m {
        Momentum::Zero => "0",
        Momentum::Pi => "pi",
    };
    let mut table = Vec::new();
    let mut used = vec![false; doc.blocks.len()];
    for &(sector, labels) in blocks {
        let (reference, momentum, dimension) =
            (&labels.reference, labels.momentum, labels.dimension);
        let (name, band) = match reference {
            Reference::Vacuum => ("vacuum", None),
            Reference::Particle { template } => ("one-particle", Some(template.as_str())),
        };
        let what = format!(
            "{name} sector at k = {} on ray ({ray_text})",
            label(momentum)
        );
        let mut candidates = doc
            .blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| b.sector == name && b.momentum == label(momentum));
        let (index, block) = candidates
            .next()
            .ok_or_else(|| format!("{} returned no {what}", doc.solver))?;
        if candidates.next().is_some() {
            return Err(format!("{} returned the {what} twice", doc.solver));
        }
        used[index] = true;
        let generators = block
            .symmetry_generators
            .iter()
            .map(|g| {
                u64::from_str_radix(g.trim_start_matches("0x"), 16)
                    .map_err(|e| format!("the {what} has symmetry generator `{g}`: {e}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if generators != sector.symmetries() {
            return Err(format!(
                "the {what} imposes symmetry generators {:?}, not the oracle's {:?}",
                block.symmetry_generators,
                sector
                    .symmetries()
                    .iter()
                    .map(|m| format!("{m:#x}"))
                    .collect::<Vec<_>>()
            ));
        }
        if block.band.as_deref() != band {
            return Err(format!(
                "the {what} has particle {:?}, not {band:?}",
                block.band
            ));
        }
        if block.symmetry_values != sector.symmetry_values {
            return Err(format!(
                "the {what} has symmetry eigenvalues {:?}; the reference state's are {:?}",
                block.symmetry_values, sector.symmetry_values
            ));
        }
        if block.dimension != dimension {
            return Err(format!(
                "the {what} has dimension {}, not {dimension}",
                block.dimension
            ));
        }
        if block.wilson.len() != labels.loops.len() {
            return Err(format!(
                "the {what} names loops {:?}, not the oracle's {:?}",
                block.wilson.keys().collect::<Vec<_>>(),
                labels.loops.iter().map(|(n, _)| n).collect::<Vec<_>>()
            ));
        }
        for (loop_name, value) in &labels.loops {
            let Some(&theirs) = block.wilson.get(loop_name) else {
                return Err(format!("the {what} does not give {loop_name}"));
            };
            if theirs != *value {
                return Err(format!(
                    "the {what} has {loop_name} = {theirs:?}, not {value:?}"
                ));
            }
        }
        if block.energies.len() != claim.t_values.len() {
            return Err(format!(
                "the {what} has {} eigenvalues for {} values of t",
                block.energies.len(),
                claim.t_values.len()
            ));
        }
        let mut column = Vec::new();
        for (e, t) in block.energies.iter().zip(&claim.t_values) {
            if rational(&e.t)? != *t {
                return Err(format!("the {what} lists t = {} where {t} is due", e.t));
            }
            if !e.value.is_finite() || !e.error.is_finite() || e.error < 0.0 {
                return Err(format!(
                    "the {what} at t = {t} has eigenvalue {} with error {}",
                    e.value, e.error
                ));
            }
            // The value is an f64: its own rounding is part of its error.
            column.push((
                e.value,
                e.error + 0.5 * f64::EPSILON * e.value.abs(),
                e.reference_overlap,
            ));
        }
        // At every t the level must be the one issuing from the reference state: at the
        // smallest it names the sector's level, at the others a crossing would hand the
        // series another branch.
        for (e, t) in block.energies.iter().zip(&claim.t_values) {
            if let Some(overlap) = e.reference_overlap
                && (overlap.is_nan() || overlap < MIN_REFERENCE_OVERLAP)
            {
                return Err(format!(
                    "the {what} at t = {t} has reference-state weight {overlap} in its lowest \
                     level, less than {MIN_REFERENCE_OVERLAP}: it is not the level of the \
                     sector's reference"
                ));
            }
        }
        table.push(column);
    }
    if let Some(extra) = used.iter().position(|&u| !u) {
        let b = &doc.blocks[extra];
        return Err(format!(
            "{} returned a {} block at k = {} on ray ({ray_text}) that the oracle does not \
             diagonalize",
            doc.solver, b.sector, b.momentum
        ));
    }
    Ok((doc.solver.clone(), table))
}

/// Two independent Krylov spaces: the random start locates the sector ground
/// level, the reference start measures its spectral weight (including degeneracy).
fn reference_ground_level<R: Real>(
    h: &impl LinOp<R>,
    reference: &[R],
    seed: u64,
    opts: &LanczosOpts,
    timing: &mut LanczosTiming,
) -> Result<Eigenvalue<R>, String> {
    let solve = |start, timing: &mut LanczosTiming| {
        let e = lowest_eigenvalue_timed(h, start, None, opts, timing)?;
        if e.converged {
            Ok(e)
        } else {
            Err(format!(
                "did not converge in {} steps (residual {:.1e}, gap {:.1e})",
                e.iterations, e.residual, e.gap
            ))
        }
    };
    let mut rng = weyl_num::DetRng::from_u64(seed);
    let independent = (0..h.dim())
        .map(|_| R::from_f64(rng.next_f64() - 0.5))
        .collect();
    let ground = solve(independent, timing)?;
    let mut e = solve(reference.to_vec(), timing)?;
    if (e.value - ground.value).abs().to_f64() > e.error + ground.error {
        return Err(format!(
            "the reference level {:.12e} differs from the sector ground level {:.12e}",
            e.value.to_f64(),
            ground.value.to_f64()
        ));
    }
    if e.start_overlap < MIN_REFERENCE_OVERLAP {
        return Err(format!(
            "reference-state weight {} is below {MIN_REFERENCE_OVERLAP} in the lowest level",
            e.start_overlap
        ));
    }
    e.iterations = e.iterations.max(ground.iterations);
    Ok(e)
}

/// The eigenvalues of one ray, `[block][t]` in the order of `setup.wanted`, as an
/// [`ExternalEnergies`] document.
fn energies_document<R: Real>(
    solver: &str,
    claim: &EdClaim,
    ray: &[Rational],
    setup: &RaySetup,
    sectors: &[SectorReport],
    energies: &[Vec<(R, f64, Option<f64>)>],
    model: serde_json::Value,
) -> ExternalEnergies {
    // `sectors` holds this ray's labels, one per block of `setup.wanted`.
    let blocks = setup
        .wanted
        .iter()
        .zip(sectors)
        .zip(energies)
        .map(|(((reference, momentum, sector), labels), column)| {
            let (name, band) = match reference {
                Reference::Vacuum => ("vacuum", None),
                Reference::Particle { template } => ("one-particle", Some(template.to_string())),
            };
            ExternalBlock {
                sector: name.to_string(),
                band,
                momentum: match momentum {
                    Momentum::Zero => "0",
                    Momentum::Pi => "pi",
                }
                .to_string(),
                symmetry_generators: sector
                    .symmetries()
                    .iter()
                    .map(|m| format!("{m:#x}"))
                    .collect(),
                symmetry_values: sector.symmetry_values.clone(),
                wilson: labels.loops.iter().cloned().collect(),
                dimension: labels.dimension,
                energies: column
                    .iter()
                    .zip(&claim.t_values)
                    .map(|(&(value, error, reference_overlap), t)| {
                        let value = value.to_f64();
                        // Rounding a double-double to f64 costs up to half an ulp.
                        let rounding = if R::BYTES > 8 {
                            0.5 * f64::EPSILON * value.abs()
                        } else {
                            0.0
                        };
                        ExternalEnergy {
                            t: t.to_string(),
                            value,
                            error: error + rounding,
                            reference_overlap,
                        }
                    })
                    .collect(),
            }
        })
        .collect();
    ExternalEnergies {
        schema: ENERGIES_SCHEMA.to_string(),
        solver: solver.to_string(),
        ray: ray.iter().map(ToString::to_string).collect(),
        model,
        blocks,
    }
}

fn run<R: Real>(
    claim: &EdClaim,
    budget: &Budget,
    external: Option<&[ExternalEnergies]>,
    cache: &mut Vec<ReducedSpectrum<R>>,
    work: &mut EdWork,
) -> (Verdict, Option<EdReport>) {
    let t0 = Instant::now();
    let over_budget = || t0.elapsed().as_millis() as u64 > budget.max_wall_ms;
    if claim.observables.is_empty() {
        return inconclusive("no series to compare");
    }
    if claim
        .observables
        .iter()
        .any(|obs| matches!(obs.series, TirKernel::OperatorSeries { .. }))
    {
        return inconclusive(
            "scalar ED requires a projected observable, not a bare operator coefficient",
        );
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
    let mut report = EdReport {
        outcomes: Vec::new(),
        size_l: claim.size_l,
        height_w: claim.height_w,
        // External solvers work in f64.
        precision: if external.is_some() {
            Precision::F64
        } else {
            claim.precision
        },
        effective_qubits: 0,
        conserved: (0, 0),
        sectors: Vec::new(),
        lanczos_iterations_max: 0,
        band: None,
        wall_ms: 0,
        solver: "weyl-oracle Lanczos".to_string(),
        energies: Vec::new(),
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

    work.preparation_us += t0.elapsed().as_micros() as u64;
    for ray in &claim.rays {
        let preparing = Instant::now();
        let setup = match ray_setup(claim, &model, ray) {
            Ok(s) => s,
            Err(e) => return inconclusive(e),
        };
        let red = &setup.red;
        report.effective_qubits = red.n_eff;
        report.conserved = (red.rank_x, red.rank_z);
        if let Some(band) = &setup.band {
            report.band = Some(band.to_string());
        }
        let size = (claim.size_l, claim.height_w);
        let index = cache
            .iter()
            .position(|entry| entry.seed == budget.seed && entry.size == size && entry.red == *red)
            .unwrap_or_else(|| {
                cache.push(ReducedSpectrum {
                    seed: budget.seed,
                    size,
                    red: red.clone(),
                    blocks: Vec::new(),
                });
                cache.len() - 1
            });
        let blocks = &mut cache[index].blocks;
        let points: Vec<_> = claim
            .t_values
            .iter()
            .map(|t| point(claim, ray, t))
            .collect();
        struct Prepared<R> {
            block: usize,
            basis_start: Option<(MomentumBasis, Vec<R>)>,
        }
        let mut prepared = Vec::new();
        let mut ray_sectors: Vec<SectorReport> = Vec::new();
        for (reference, momentum, sector) in &setup.wanted {
            let block = blocks
                .iter()
                .position(|b| b.sector == *sector && b.momentum == *momentum)
                .unwrap_or_else(|| {
                    blocks.push(BlockSpectrum {
                        sector: sector.clone(),
                        momentum: *momentum,
                        dimension: 0,
                        points: BTreeMap::new(),
                    });
                    blocks.len() - 1
                });
            let needs_basis = external.is_some()
                || points
                    .iter()
                    .any(|at| !blocks[block].points.contains_key(at));
            let basis_start = if needs_basis {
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
                let start = match sector.reference_state::<R>(red) {
                    Ok(v) => basis.project(&v),
                    Err(e) => {
                        return inconclusive(format!("reference state of {reference:?}: {e}"));
                    }
                };
                blocks[block].dimension = basis.dim();
                Some((basis, start))
            } else {
                None
            };
            // The reduction, and so the sector's labels, depend on the ray.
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
            let sector_report = SectorReport {
                reference: reference.clone(),
                momentum: *momentum,
                symmetry_values: sector.symmetry_values.clone(),
                dimension: blocks[block].dimension,
                loops,
            };
            if !report.sectors.contains(&sector_report) {
                report.sectors.push(sector_report.clone());
            }
            ray_sectors.push(sector_report);
            prepared.push(Prepared { block, basis_start });
        }

        work.preparation_us += preparing.elapsed().as_micros() as u64;
        // Energies `[sector][t]` with their error estimates.
        let mut energies: Vec<Vec<(R, f64, Option<f64>)>> = vec![Vec::new(); prepared.len()];
        if let Some(external) = external {
            let blocks: Vec<_> = setup
                .wanted
                .iter()
                .zip(&ray_sectors)
                .map(|((_, _, sector), labels)| (sector, labels))
                .collect();
            match external_energies(external, claim, ray, &blocks) {
                Ok((solver, table)) => {
                    report.solver = solver;
                    for (slot, column) in energies.iter_mut().zip(table) {
                        *slot = column
                            .into_iter()
                            .map(|(value, error, overlap)| (R::from_f64(value), error, overlap))
                            .collect();
                    }
                }
                Err(e) => return inconclusive(format!("external solver: {e}")),
            }
        } else {
            for (t, at) in claim.t_values.iter().zip(&points) {
                for (i, p) in prepared.iter().enumerate() {
                    let block = &mut blocks[p.block];
                    if let Some(e) = block.points.get(at) {
                        work.energy_hits += 1;
                        report.lanczos_iterations_max =
                            report.lanczos_iterations_max.max(e.iterations);
                        energies[i].push((e.value, e.error, Some(e.start_overlap)));
                        continue;
                    }
                    if over_budget() {
                        return inconclusive(format!(
                            "wall-clock budget of {} s exhausted after {} of {} eigenvalue problems on ray {:?} (L = {}, sector dimension 2^{})",
                            budget.max_wall_ms / 1000,
                            energies.iter().map(Vec::len).sum::<usize>(),
                            prepared.len() * claim.t_values.len(),
                            ray.iter().map(ToString::to_string).collect::<Vec<_>>(),
                            claim.size_l,
                            block.sector.nf
                        ));
                    }
                    let (basis, start) = p.basis_start.as_ref().expect("prepared unsolved sector");
                    let tick = Instant::now();
                    let h = match BlockHamiltonian::<R>::new(red, &block.sector, basis, at) {
                        Ok(h) => h,
                        Err(e) => return inconclusive(format!("sector Hamiltonian: {e}")),
                    };
                    work.hamiltonian_us += tick.elapsed().as_micros() as u64;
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
                    let tick = Instant::now();
                    let mut timing = LanczosTiming::default();
                    work.solves += 1;
                    let result = reference_ground_level(&h, start, budget.seed, &opts, &mut timing);
                    work.matvec_us += timing.matvec.as_micros() as u64;
                    work.reorthogonalization_us += timing.reorthogonalize.as_micros() as u64;
                    work.lanczos_us += tick.elapsed().as_micros() as u64;
                    let e = match result {
                        Ok(e) => e,
                        Err(e) => return inconclusive(format!("Lanczos at t = {t}: {e}")),
                    };
                    report.lanczos_iterations_max = report.lanczos_iterations_max.max(e.iterations);
                    block.points.insert(at.clone(), e);
                    energies[i].push((e.value, e.error, Some(e.start_overlap)));
                }
            }
        }

        let comparing = Instant::now();
        report.energies.push(energies_document(
            &report.solver,
            claim,
            ray,
            &setup,
            &ray_sectors,
            &energies,
            match crate::export::claim_document(claim, &model, ray, &setup) {
                Ok(doc) => doc,
                Err(err) => return inconclusive(err),
            },
        ));

        for obs in &claim.observables {
            // Reorder the ray direction by variable name to match `obs.series`'s own variable
            // order, rejecting missing, duplicate, or extra variables.
            let series_vars = match &obs.series {
                TirKernel::MultiSeriesTable { vars, .. } => Some(vars.as_slice()),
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
                setup
                    .wanted
                    .iter()
                    .position(|(r, m, _)| {
                        matches!(r, Reference::Vacuum) == reference_is_vacuum && *m == momentum
                    })
                    .expect("sector prepared")
            };
            let mut residuals = Vec::new();
            for (ti, t) in claim.t_values.iter().enumerate() {
                let at = point(claim, ray, t);
                let (e_vac, err_vac, _) = energies[sector_of(true, Momentum::Zero)][ti];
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
                        let (e_p, err_p, _) = energies[sector_of(false, *momentum)][ti];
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
        work.comparison_us += comparing.elapsed().as_micros() as u64;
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
            kind: crate::FailureKind::DerivationRefuted,
            oracle: "oracle.ed".to_string(),
            observable: bad.observable.clone(),
            message: format!("on ray ({}): {}", bad.ray.join(", "), bad.note),
            residual_slope: bad.fitted_slope,
            expected_slope: Some(bad.expected_slope),
            first_bad_order: bad.first_bad_order,
            precision: report.precision,
            hints: vec![format!(
                "L = {}, W = {}, {} effective qubits, fit window {:?}, eigenvalues from {}",
                claim.size_l, claim.height_w, report.effective_qubits, bad.window, report.solver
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
            cause: crate::InconclusiveCause::Comparison,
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
            .minimum_degree()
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
    fn reference_weight_is_measured_in_the_sector_ground_level() {
        struct Doublet;
        impl LinOp<f64> for Doublet {
            fn dim(&self) -> usize {
                3
            }
            fn apply(&self, x: &[f64]) -> Vec<f64> {
                vec![0.0, 0.0, x[2]]
            }
        }
        let solve = |reference: &[f64]| {
            reference_ground_level(
                &Doublet,
                reference,
                Budget::default().seed,
                &LanczosOpts::default(),
                &mut LanczosTiming::default(),
            )
        };
        assert!(solve(&[0.0, 0.0, 1.0]).unwrap_err().contains("differs"));
        let e = solve(&[1.0, 1.0, 1.0]).unwrap();
        assert!((e.start_overlap - 2.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn residual_order_requires_stable_scaling() {
        let coeffs = [q(1, 1), q(0, 1), q(1, 1), q(0, 1), q(1, 1)];
        let ray = [q(1, 1)];
        let valid = judge("e", &ray, &coeffs, 6, residuals(|t| t.powi(5)));
        assert_eq!(valid.status, RayStatus::Pass);
        let cancellation = judge(
            "e",
            &ray,
            &coeffs,
            12,
            residuals(|t| t.powi(4) * (1.0 - 101.0 * t)),
        );
        assert_eq!(cancellation.status, RayStatus::Inconclusive);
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
    fn wider_windows_cannot_hide_a_missing_second_order_term() {
        let samples = residuals(|t| t.powi(2) + 625.0 * t.powi(4));
        let all: Vec<_> = samples.iter().map(|&(t, y, _)| (t, y)).collect();
        assert!((slope(&all) - 3.0).abs() < 0.03);
        for len in 3..=samples.len() {
            let out = judge_residuals("e", &[q(1, 1)], 2, None, samples[..len].to_vec());
            assert_eq!(out.status, RayStatus::Fail, "{}", out.note);
            assert_eq!(out.first_bad_order, Some(2));
            assert!(
                out.coefficient_coverage(None)
                    .iter()
                    .all(|c| c.verdict != RayStatus::Pass)
            );
        }
    }

    #[test]
    fn competing_orders_cannot_certify_a_conflicting_small_t_window() {
        // Pairwise extrapolations agree within 30%, but even the smallest
        // pair contradicts third-order scaling.
        let samples =
            [0.01_f64, 0.0125, 0.016, 0.020].map(|t| (t, t.powi(2) + 50.0 * t.powi(3), 1e-28));
        let out = judge_residuals("e", &[q(1, 1)], 2, None, samples.to_vec());
        assert_eq!(out.status, RayStatus::Inconclusive, "{}", out.note);
        assert!(out.note.contains("sample smaller t"));

        // Genuine cancellation: close to the origin the slope recovers,
        // and the normalized residual is linear.
        let samples = residuals(|t| t.powi(3) * (1.0 - 20.0 * t));
        let out = judge_residuals("e", &[q(1, 1)], 2, None, samples);
        assert_eq!(out.status, RayStatus::Pass, "{}", out.note);
        assert!(out.note.contains("compete"));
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
