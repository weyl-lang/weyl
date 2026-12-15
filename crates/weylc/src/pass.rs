//! Pass trait (`Pass`), execution context (`PassCx`), and built-in deterministic
//! heuristic scheduler.

use std::time::Instant;

use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use weyl_egraph::{EquivalenceProof, SirRewriter};

use smol_str::SmolStr;
use weyl_hir::{
    DeriveGraph, Extent, GivenIdentity, HirModule, Item, NodeState, ParamPoly, PassNode, SirModel,
};
use weyl_mcp::{
    IrStats, OracleTelemetry, SessionBudget, TELEMETRY_SCHEMA, TelemetryRecord, TimingStats,
};
use weyl_num::Rational;
use weyl_oracle::{Budget, Claim, EdOracle, FreeFermionOracle, Oracle, Verdict};
use weyl_series::cluster::{
    ClusterError, EvalOpts, HoppingSeries, ParamRoles, VacuumSeries, delta_q_values,
    one_particle_series_extending, vacuum_energy_series_extending,
};
use weyl_series::pade::{DlogPade, PadeError, dlog_pade};
use weyl_series::slice::total_order_slice;
use weyl_series::{ExpandOpts, PcutTableCache};
use weyl_syntax::{DiagCode, Diagnostic};
use weyl_tir::{Precision, TirKernel};
use weyl_types::{EpiKind, EpiMethod, EpiSource, Err, Trunc};

/// Outcome returned by a [`Pass::run`] invocation.
#[derive(Debug, Clone)]
pub enum PassOutcome {
    Done { telemetry: Box<TelemetryRecord> },
    NeedsMore { hint: String },
    Failed(Diagnostic),
}

/// What a computed series is the series of.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SeriesKind {
    /// A vacuum-energy density `(⟨vac|H_eff|vac⟩ − E_ref)/L`.
    VacuumDensity {
        density: Option<String>,
        reference_shift: Rational,
    },
    /// The hopping amplitude `t_δ` of a one-particle dispersion.
    Hopping { dispersion: String, delta: i32 },
    /// A one-particle dispersion at momentum `0` or `π`.
    DispersionPoint {
        dispersion: String,
        momentum: String,
    },
}

/// A value of a positive-integer parameter: a positive integer, or `∞`, the exact limit of
/// the family as the parameter grows without bound.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(untagged)]
pub enum IntegerPoint {
    Value(i64),
    Limit(Unbounded),
}

/// The written `∞` of an [`IntegerPoint`].
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
pub enum Unbounded {
    #[serde(rename = "∞")]
    Infinity,
}

impl IntegerPoint {
    pub const INFINITY: IntegerPoint = IntegerPoint::Limit(Unbounded::Infinity);

    pub fn value(self) -> Option<i64> {
        match self {
            IntegerPoint::Value(v) => Some(v),
            IntegerPoint::Limit(_) => None,
        }
    }

    /// Whether `x` is this point: equal to the value, or `∞`.
    pub fn matches(self, x: &weyl_hir::hir::PointValue) -> bool {
        match (self, x) {
            (IntegerPoint::Value(v), weyl_hir::hir::PointValue::Exact(q)) => {
                *q == Rational::from_i64(v)
            }
            (IntegerPoint::Limit(_), weyl_hir::hir::PointValue::Infinity) => true,
            _ => false,
        }
    }
}

impl std::fmt::Display for IntegerPoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IntegerPoint::Value(v) => write!(f, "{v}"),
            IntegerPoint::Limit(_) => write!(f, "∞"),
        }
    }
}

/// A series produced by the pipeline, under the name the program gave it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct NamedSeries {
    pub name: String,
    /// The `expand` it derives from.
    pub source: String,
    /// The values the positive-integer parameters were fixed at; empty when the series
    /// holds for all of them.
    pub fixed: BTreeMap<String, IntegerPoint>,
    pub kind: SeriesKind,
    pub kernel: TirKernel,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slice: Option<SeriesSlice>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SeriesSlice {
    pub point: String,
    pub at: Vec<(String, Rational)>,
    pub coefficient_errors: Vec<Err>,
}

/// An extrapolated number with what is known about its error.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Estimate {
    pub name: String,
    pub value: f64,
    /// Spread of the approximant family: a diagnostic of how well the approximants agree,
    /// not an error bound. Zero for a single approximant and whenever the family agrees.
    pub spread: f64,
    /// The rational value every approximant of the family agrees on, if any. Agreement of
    /// rational approximants in exact arithmetic, not physical exactness.
    pub agreed_rational: Option<String>,
    /// Distinct approximants behind the estimate.
    pub family_size: usize,
    pub method: String,
    pub err: Err,
    /// An error bound justified independently of the approximant family. Only this can
    /// satisfy `require uncertainty of T < ε`; no pass produces one yet.
    pub certified_bound: Option<CertifiedBound>,
}

/// One fixed-parameter critical analysis of Stage B: the series in the extrapolation
/// variable taken from a multi-parameter table at fixed integer parameters (`J`) and fixed
/// small parameters (`κ₁`, `κ₂`), and its dlog-Padé estimate or why there is none.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CriticalSlice {
    /// The point as written in the `at` clause (`J = 1, κ₁ = 1/100`); the estimates from
    /// the slice are named `x_c @ <point>`.
    pub point: String,
    /// The multi-parameter series it is taken from (`Δ @ J = 1`).
    pub source: String,
    /// The integer parameters that series is fixed at.
    pub fixed: BTreeMap<String, IntegerPoint>,
    /// The variable kept and extrapolated in.
    pub var: String,
    /// The values every other variable of the series is fixed at, in its variable order
    /// (zero where the `at` clause does not name it).
    pub at: Vec<(String, Rational)>,
    /// The coefficients of `var⁰ … var^{N−1}`.
    pub coeffs: Vec<Rational>,
    pub coefficient_errors: Vec<Err>,
    /// The error tag of the slice. Its truncation is the table's total-order ideal with
    /// every variable fixed at zero formally substituted away: `Box{var: N}` at the origin
    /// (the formal substitution, exact through `var^{N−1}`), but a total-order ideal still
    /// containing each variable fixed at a nonzero value, whose missing monomials of total
    /// order `≥ N` the coefficients lack. Each such variable also contributes a
    /// `TruncationAt` source at `N`.
    pub err: Err,
    /// The tag every estimate from the slice carries: the slice's with `var` projected out
    /// by the extrapolation, joined with the extrapolation source.
    pub estimate_err: Err,
    /// At the origin of the small parameters, the number of orders on which the slice was
    /// checked to coincide exactly with the Stage A series; `None` elsewhere or without one.
    pub stage_a_orders: Option<usize>,
    /// The estimate with its approximant family and rejections, or why there is none.
    pub outcome: Result<DlogPade, String>,
}

impl CriticalSlice {
    /// `J = 1, κ₁ = 1/100`: where the slice was taken, as written.
    pub fn point_label(&self) -> &str {
        &self.point
    }
}

/// A bound on `|estimate − true value|` with what justifies it: a rigorous remainder
/// estimate, an independent exact or numerical solution with its own error control, and
/// the like. Agreement among approximants built from the same finite series does not
/// qualify.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CertifiedBound {
    pub bound: f64,
    pub source: String,
}

/// Positive-order physical coefficients are local to this expansion and parameter slice.
#[derive(Debug)]
struct ClusterPrefix {
    sir: SirModel,
    lattice: weyl_hir::Lattice,
    roles: ParamRoles,
    delta_q: Vec<i32>,
    vacuum: Option<VacuumSeries>,
    hopping: Option<HoppingSeries>,
}

type ClusterPrefixes = BTreeMap<(SmolStr, Option<BTreeMap<SmolStr, i64>>), ClusterPrefix>;

impl ClusterPrefix {
    fn for_slice<'a>(
        prefixes: &'a mut ClusterPrefixes,
        name: &SmolStr,
        sir: &SirModel,
        lattice: &weyl_hir::Lattice,
        roles: &ParamRoles,
    ) -> Result<&'a mut Self, ClusterError> {
        use std::collections::btree_map::Entry;
        let create = || -> Result<Self, ClusterError> {
            Ok(Self {
                delta_q: delta_q_values(sir, lattice, roles)?,
                sir: sir.clone(),
                lattice: lattice.clone(),
                roles: roles.clone(),
                vacuum: None,
                hopping: None,
            })
        };
        Ok(match prefixes.entry((name.clone(), roles.fixed.clone())) {
            Entry::Vacant(e) => e.insert(create()?),
            Entry::Occupied(mut e) => {
                let old = e.get();
                if old.roles != *roles || old.sir != *sir || old.lattice != *lattice {
                    e.insert(create()?);
                }
                e.into_mut()
            }
        })
    }
}

#[derive(Debug)]
struct CachedControl {
    sir: SirModel,
    lattice: weyl_hir::Lattice,
    at: BTreeMap<SmolStr, Rational>,
    report: crate::control::ControlReport,
}

/// Shared execution context passed to compiler passes.
#[derive(Debug)]
pub struct PassCx {
    pub remarks: Vec<weyl_egraph::RewriteRemark>,
    tables: PcutTableCache,
    prefixes: ClusterPrefixes,
    ed_energies: weyl_oracle::protocol::EdEnergyCache,
    ed_controls: Vec<CachedControl>,
    pub run_id: String,
    pub hir: HirModule,
    pub sir: SirModel,
    expansion_models: BTreeMap<SmolStr, SirModel>,
    pub rewrites: BTreeMap<SmolStr, EquivalenceProof>,
    pub tir_kernels: Vec<TirKernel>,
    pub series: Vec<NamedSeries>,
    pub estimates: Vec<Estimate>,
    /// Stage B critical analyses at fixed parameters, failed ones included.
    pub critical: Vec<CriticalSlice>,
    pub verdicts: Vec<(String, Verdict)>,
    pub telemetry: Vec<TelemetryRecord>,
    pub budget: SessionBudget,
    pub(crate) deadline: Option<Instant>,
    /// Effective Hamiltonians produced by `sw.expand`.
    pub effective: Vec<weyl_hir::EffectiveHamiltonian>,
    pub observables: BTreeMap<String, Rational>,
    pub spectral_errors: Vec<weyl_oracle::sw::SpectralError>,
}

impl PassCx {
    pub fn new(hir: HirModule, sir: SirModel, budget: SessionBudget) -> Self {
        Self::with_priority(hir, sir, budget, &[])
    }
    pub fn with_priority(
        hir: HirModule,
        sir: SirModel,
        budget: SessionBudget,
        priority: &[String],
    ) -> Self {
        let deadline =
            Instant::now().checked_add(std::time::Duration::from_millis(budget.wall_ms()));
        let mut rewrites = BTreeMap::new();
        let mut remarks = Vec::new();
        let mut optimize = |name: &str, model: SirModel| {
            if model.terms.is_empty() {
                return model;
            }
            let (simplified, proof) = SirRewriter {
                priority: priority.to_vec(),
                ..Default::default()
            }
            .simplify(&model);
            remarks.extend(proof.remarks.iter().cloned());
            rewrites.insert(SmolStr::new(name), proof);
            weyl_egraph::physical_model(simplified)
        };
        let mut expansions = hir.items.iter().filter_map(|(_, item)| match item {
            Item::Expand(e) => Some(e),
            _ => None,
        });
        let primary = expansions.next().map_or("model", |e| e.name.as_str());
        let sir = optimize(primary, sir);
        let expansion_models = expansions
            .filter(|e| e.method == weyl_hir::hir::ExpansionMethod::Pcut)
            .map(|e| {
                let model = weyl_hir::lower_sir_for_expand(&hir, &e.name);
                (e.name.clone(), optimize(&e.name, model))
            })
            .collect();
        Self {
            tables: Default::default(),
            remarks,
            prefixes: Default::default(),
            ed_energies: Default::default(),
            ed_controls: Vec::new(),
            run_id: "r-000001".to_string(),
            hir,
            sir,
            rewrites,
            expansion_models,
            tir_kernels: Vec::new(),
            series: Vec::new(),
            estimates: Vec::new(),
            critical: Vec::new(),
            verdicts: Vec::new(),
            telemetry: Vec::new(),
            deadline,
            budget,
            effective: Vec::new(),
            observables: BTreeMap::new(),
            spectral_errors: Vec::new(),
        }
    }
}

/// Core compiler pass abstraction whose parameter space is exposed as a JSON Schema
/// for both the built-in scheduler and LLM MCP agents.
pub trait Pass {
    const NAME: &'static str;
    type Params: Serialize + DeserializeOwned + JsonSchema;

    fn run(&self, node: &mut PassNode, cx: &mut PassCx, p: &Self::Params) -> PassOutcome;
}

// =============================================================================
// Built-in Phase 1 M0 Passes
// =============================================================================

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct PcutCoeffsParams {
    #[serde(default = "default_order")]
    pub max_order: u32,
    /// The ΔQ selection rule the plan assumes. It is not a choice: the kernel derives the
    /// rule from the model, and a plan that states a different one is rejected.
    #[serde(default)]
    pub n_set: Option<Vec<i32>>,
    /// The energy quantum `ε₀` the plan assumes; checked against the model like `n_set`.
    #[serde(default)]
    pub energy_quantum: Option<u32>,
}

fn default_order() -> u32 {
    4
}

/// The ΔQ selection rule of the model's perturbation, from the SIR tags derived by the
/// type checker; the Stage A rule when no template carries a fixed-integer rule.
pub fn sir_delta_q(sir: &SirModel) -> Vec<i32> {
    let mut dq: Vec<i32> = sir
        .terms
        .iter()
        .filter(|t| !t.tags.is_unperturbed)
        .flat_map(|t| t.tags.allowed_delta_q.iter().copied())
        .collect();
    dq.sort_unstable();
    dq.dedup();
    if dq.is_empty() { vec![-2, 0, 2] } else { dq }
}

pub struct PcutCoeffsPass;

impl Pass for PcutCoeffsPass {
    const NAME: &'static str = "pcut.coeffs";
    type Params = PcutCoeffsParams;

    fn run(&self, node: &mut PassNode, cx: &mut PassCx, p: &Self::Params) -> PassOutcome {
        let t0 = Instant::now();
        let name = node.label.strip_suffix("_coeffs").unwrap_or(&node.label);
        let sir = cx.expansion_models.get(name).unwrap_or(&cx.sir);
        if let Some(proof) = cx.rewrites.get(name)
            && let Some(obj) = node.params.as_object_mut()
        {
            obj.insert(
                "rewrite_verified".to_string(),
                serde_json::json!(proof.verified),
            );
            obj.insert(
                "rewrite_rules".to_string(),
                serde_json::json!(proof.rules_applied()),
            );
        }

        // What a plan states about the model is checked, never adopted.
        let derived = sir_delta_q(sir);
        if let Some(n_set) = &p.n_set
            && weyl_series::canonical_delta_q(n_set) != weyl_series::canonical_delta_q(&derived)
        {
            return pcut_failure(
                node,
                DiagCode::E0412,
                format!(
                    "the plan states the selection rule ΔQ ∈ {n_set:?}; the model's is {derived:?}"
                ),
            );
        }
        let mut opts = ExpandOpts {
            max_order: p.max_order,
            allowed_delta_q: derived,
            ..Default::default()
        };
        match expansion_roles(&cx.hir, name)
            .map(|roles| weyl_series::cluster::energy_quantum(sir, &cx.hir.lattice, &roles))
        {
            Some(Ok(eps)) => {
                if let Some(stated) = p.energy_quantum
                    && i64::from(stated) != eps
                {
                    return pcut_failure(
                        node,
                        DiagCode::E0412,
                        format!(
                            "the plan states the energy quantum ε₀ = {stated}; the model's is {eps}"
                        ),
                    );
                }
                if let Ok(eps) = u32::try_from(eps) {
                    opts.energy_quantum = eps;
                }
            }
            // No strip to read ε₀ from: a stated value cannot be confirmed.
            _ if p.energy_quantum.is_some() => {
                return pcut_failure(
                    node,
                    DiagCode::E0412,
                    "the plan states an energy quantum, but the model has no single-variable expansion to derive it from".to_string(),
                );
            }
            _ => {}
        }
        let (tables, _) = cx.tables.get(
            &opts.allowed_delta_q,
            opts.max_order,
            coefficient_cache_dir().as_deref(),
        );
        let plan = tables.plan(sir, &opts);
        node.state = NodeState::Done;
        let mut rec = TelemetryRecord::done(
            &cx.run_id,
            Self::NAME,
            &node.out_err,
            t0.elapsed().as_millis() as u64,
        );
        rec.ir = IrStats {
            layer: "SIR".to_string(),
            terms_peak: plan.estimated_sequences,
            bytes_peak: 0,
            spill_bytes: 0,
            clusters: plan.n_clusters as u32,
        };
        PassOutcome::Done {
            telemetry: Box::new(rec),
        }
    }
}

/// How `cluster.eval` cuts up the one-particle block (see [`weyl_series::cluster::Shard`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ShardParam {
    /// One search per order that counts the linked sequences directly.
    #[default]
    Linked,
    /// One shard per cluster length, subtracted by the term-stream kernel.
    ByClusterLength,
}

impl From<ShardParam> for weyl_series::cluster::Shard {
    fn from(s: ShardParam) -> Self {
        match s {
            ShardParam::Linked => Self::Linked,
            ShardParam::ByClusterLength => Self::ByClusterLength,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ClusterEvalParams {
    /// Highest order to evaluate; defaults to the order below the expansion's truncation.
    #[serde(default)]
    pub order: Option<u32>,
    #[serde(default)]
    pub order_limit: Option<u32>,
    /// Number of reconstruction primes every order uses at least. The a-priori bound of
    /// each order may require more and is never undercut; fewer than 4 is raised to 4.
    #[serde(default = "default_primes")]
    pub primes: usize,
    /// How the one-particle block is sharded. Does not change a coefficient.
    #[serde(default)]
    pub shard: ShardParam,
    /// Memory this node may use, in GiB; at most the session's. The state search fails
    /// rather than exceed it, and the term-stream kernel spills.
    #[serde(default)]
    pub mem_gb: Option<u32>,
    /// Worker threads; default: all cores. Does not change a coefficient.
    #[serde(default)]
    pub threads: Option<usize>,
    /// Wall-clock limit in milliseconds; defaults to the session budget. When it passes,
    /// the series stops at the last complete order and the error tag says so.
    #[serde(default)]
    pub deadline_ms: Option<u64>,
    /// Highest total order of the multi-parameter expansion (`to total order N in (…)
    /// otherwise`); defaults to the program's, and `0` skips that expansion.
    #[serde(default)]
    pub alt_order: Option<u32>,
    /// Values at which the positive-integer parameters are fixed, one run each, for the
    /// multi-parameter expansion, whose coefficients depend on them. `"∞"` is the exact
    /// limit: every coefficient is reconstructed as a rational function of the parameter
    /// from runs at large enough values, certified at further ones, and taken to infinity.
    #[serde(default = "default_integer_values")]
    pub integer_values: Vec<IntegerPoint>,
}

fn default_primes() -> usize {
    4
}

fn default_integer_values() -> Vec<IntegerPoint> {
    vec![IntegerPoint::Value(1), IntegerPoint::Value(2)]
}

/// The highest complete total order of a total-degree truncation in several variables.
fn total_order(trunc: &Trunc) -> Option<(Vec<SmolStr>, u32)> {
    let vars = trunc.vars.vars.clone();
    (vars.len() >= 2).then_some((vars, trunc.total_order()?.checked_sub(1)?))
}

/// Directory for persisted pCUT coefficient tables: `$WEYL_CACHE_DIR`, else
/// `$XDG_CACHE_HOME/weyl`, else `~/.cache/weyl`.
pub fn coefficient_cache_dir() -> Option<std::path::PathBuf> {
    use std::path::PathBuf;
    let nonempty = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty());
    nonempty("WEYL_CACHE_DIR")
        .map(PathBuf::from)
        .or_else(|| nonempty("XDG_CACHE_HOME").map(|d| PathBuf::from(d).join("weyl")))
        .or_else(|| nonempty("HOME").map(|h| PathBuf::from(h).join(".cache").join("weyl")))
}

/// The expansion variable and the highest complete order of a single-variable truncation
/// `O(x^N)`.
fn single_var_order(trunc: &Trunc) -> Option<(SmolStr, u32)> {
    let [var] = trunc.vars.vars.as_slice() else {
        return None;
    };
    Some((var.clone(), trunc.total_order()?.checked_sub(1)?))
}

fn expansion_roles(hir: &HirModule, name: &str) -> Option<ParamRoles> {
    let (var, zeroed, fixed) = hir.items.iter().find_map(|(_, item)| match item {
        Item::Expand(e) if e.name == name && e.method == weyl_hir::hir::ExpansionMethod::Pcut => {
            single_var_order(&e.primary_trunc).map(|(var, _)| {
                let mut zeroed = e.zeroed.clone();
                zeroed.extend(e.point.iter().map(|(v, _)| v.clone()));
                (
                    var,
                    zeroed,
                    (!e.integers.is_empty()).then(|| e.integers.clone()),
                )
            })
        }
        _ => None,
    })?;
    let mut integers: Vec<SmolStr> = Vec::new();
    for (_, item) in hir.items.iter() {
        let Item::Given(g) = item else { continue };
        if matches!(g.identity, GivenIdentity::PositiveInteger) {
            integers.extend(g.names.iter().cloned());
        }
    }
    Some(ParamRoles {
        zeroed,
        vars: vec![var],
        integers,
        fixed,
    })
}

/// One series of one run of the multi-parameter expansion, before it is named in the
/// session: its coefficients at a fixed integer value, complete through `reached`.
#[derive(Clone)]
struct SampledSeries {
    name: String,
    kind: SeriesKind,
    terms: BTreeMap<Vec<u32>, Rational>,
    reached: u32,
}

/// Runs beyond the minimum that every reconstructed coefficient is checked at.
const LIMIT_CHECKS: u32 = 2;

/// The integer values the `param → ∞` limit is read off, and the bounds that make the
/// reconstruction exact: `samples_needed` values past the last resonance `J*`, then
/// [`LIMIT_CHECKS`] more.
fn limit_samples(
    sir: &weyl_hir::SirModel,
    lattice: &weyl_hir::lattice::Lattice,
    roles: &ParamRoles,
    param: &SmolStr,
    alt_order: u32,
) -> Result<(Vec<i64>, weyl_series::jlimit::FamilyBounds), String> {
    let family = weyl_series::cluster::integer_family(sir, lattice, roles, param)
        .map_err(|e| e.to_string())?;
    let bounds =
        weyl_series::jlimit::family_bounds(&family.delta_q, &family.term_energies, alt_order)
            .map_err(|e| e.to_string())?;
    let first = bounds.j_star.max(0) + 1;
    let n = i64::from(bounds.samples_needed() + LIMIT_CHECKS);
    Ok(((first..first + n).collect(), bounds))
}

/// Each series of the runs `sampled` (one per integer value, in the same order) at the
/// parameter's `∞`: every coefficient of total order `k` is the rational function
/// `P(J)/D_k(J)` with `deg P ≤ num_deg` interpolated through the first `num_deg + 1` runs
/// and checked at every other one, then taken to infinity. A series whose coefficients do
/// not all converge, or whose reconstruction fails a check, is dropped with the reason.
fn limit_series(
    bounds: &weyl_series::jlimit::FamilyBounds,
    sampled: &[(i64, Vec<SampledSeries>)],
) -> (Vec<SampledSeries>, Vec<String>) {
    use weyl_num::interp::{Limit, interpolate_with_denominator};
    let mut out = Vec::new();
    let mut dropped = Vec::new();
    // Series are joined by name over every run: a hopping table lists only the
    // displacements with surviving terms, so one cancellation at one sampled value would
    // shift every later position, and a hopping may first appear in a later run.
    let mut heads: Vec<&SampledSeries> = Vec::new();
    for s in sampled.iter().flat_map(|(_, run)| run) {
        if !heads.iter().any(|h| h.name == s.name) {
            heads.push(s);
        }
    }
    let dispersion_of = |kind: &SeriesKind| match kind {
        SeriesKind::Hopping { dispersion, .. } | SeriesKind::DispersionPoint { dispersion, .. } => {
            Some(dispersion.clone())
        }
        SeriesKind::VacuumDensity { .. } => None,
    };
    'series: for head in heads {
        let mut runs: Vec<(i64, std::borrow::Cow<'_, SampledSeries>)> = Vec::new();
        for (j, run) in sampled {
            if let Some(s) = run.iter().find(|s| s.name == head.name) {
                runs.push((*j, std::borrow::Cow::Borrowed(s)));
                continue;
            }
            // A hopping absent from a run whose one-particle block was computed vanished
            // there through the order that block reached; anything else was not computed.
            let sibling = matches!(head.kind, SeriesKind::Hopping { .. })
                .then(|| {
                    run.iter()
                        .find(|s| dispersion_of(&s.kind) == dispersion_of(&head.kind))
                })
                .flatten();
            let Some(sibling) = sibling else {
                dropped.push(format!("`{}` is not computed at every run", head.name));
                continue 'series;
            };
            runs.push((
                *j,
                std::borrow::Cow::Owned(SampledSeries {
                    name: head.name.clone(),
                    kind: head.kind.clone(),
                    terms: BTreeMap::new(),
                    reached: sibling.reached,
                }),
            ));
        }
        let reached = runs.iter().map(|(_, s)| s.reached).min().unwrap_or(0);
        let monomials: BTreeSet<&Vec<u32>> = runs
            .iter()
            .flat_map(|(_, s)| s.terms.keys())
            .filter(|m| m.iter().sum::<u32>() <= reached)
            .collect();
        let mut terms = BTreeMap::new();
        for m in monomials {
            let k: u32 = m.iter().sum();
            let Some(ob) = bounds.orders.iter().find(|o| o.order == k) else {
                dropped.push(format!("`{}`: no bound at order {k}", head.name));
                continue 'series;
            };
            let points: Vec<(Rational, Rational)> = runs
                .iter()
                .map(|(j, s)| {
                    (
                        Rational::from_i64(*j),
                        s.terms.get(m).cloned().unwrap_or_else(Rational::zero),
                    )
                })
                .collect();
            let f = match interpolate_with_denominator(&points, &ob.den_poly(), ob.num_deg) {
                Ok(f) => f,
                Err(e) => {
                    dropped.push(format!(
                        "`{}`: the coefficient of {m:?} is not P/D_{k} with deg P ≤ {}: {e}",
                        head.name, ob.num_deg
                    ));
                    continue 'series;
                }
            };
            match f.limit_at_infinity() {
                Limit::Finite(v) => {
                    if !v.is_zero() {
                        terms.insert(m.clone(), v);
                    }
                }
                Limit::Infinite { .. } => {
                    dropped.push(format!(
                        "`{}` has no limit: its coefficient of {m:?} is {f}, unbounded",
                        head.name
                    ));
                    continue 'series;
                }
            }
        }
        out.push(SampledSeries {
            name: head.name.clone(),
            kind: head.kind.clone(),
            terms,
            reached,
        });
    }
    (out, dropped)
}

fn pcut_failure(node: &mut PassNode, code: DiagCode, msg: String) -> PassOutcome {
    node.state = NodeState::Failed;
    PassOutcome::Failed(Diagnostic::error(code, msg))
}

/// Evaluate `poly` at integer values of its parameters.
fn eval_poly_at(poly: &ParamPoly, values: &BTreeMap<SmolStr, i64>) -> Option<Rational> {
    let mut acc = Rational::zero();
    for (mono, c) in &poly.terms {
        let mut term = c.clone();
        for (v, &e) in mono {
            let n = Rational::from_i64(*values.get(v)?);
            for _ in 0..e {
                term = &term * &n;
            }
        }
        acc = acc + term;
    }
    Some(acc)
}

fn density_constant(
    density: &weyl_hir::query::VacuumDensity,
    series: &VacuumSeries,
    lattice: &weyl_hir::Lattice,
) -> Result<Rational, String> {
    if !matches!(&lattice.circumference, Some(Extent::Symbol(per)) if per == &density.per) {
        return Err(format!(
            "`{}` divides by `{}`, which is not the lattice circumference",
            density.name, density.per
        ));
    }
    let cells = i64::from(series.strip.lc);
    let mut result = None;
    for (assignment, energy) in &series.e_ref {
        let mut at = assignment.clone();
        at.insert(density.per.clone(), cells);
        if let Some(Extent::Symbol(height)) = &lattice.height {
            at.insert(height.clone(), i64::from(series.strip.wc));
        }
        let offset = eval_poly_at(&density.offset, &at).ok_or_else(|| format!("the offset of `{}` depends on parameters other than lattice extents and fixed integers", density.name))?;
        let value = (Rational::from_i64(*energy) - offset) / Rational::from_i64(cells);
        if let Some(previous) = &result
            && previous != &value
        {
            return Err(format!(
                "the order-0 value of `{}` changes from {previous} to {value} at {assignment:?}",
                density.name
            ));
        }
        result = Some(value);
    }
    result.ok_or_else(|| format!("missing vacuum reference for {}", density.name))
}

/// `cluster.eval`: the vacuum-energy series of the expansion named by the node, computed from
/// the model's own SIR by linked-cluster evaluation on a periodic strip and reconstructed
/// exactly from a-priori prime plans.
fn slice_errors(var: &str, at: &[(String, Rational)], first: u32) -> (Err, Vec<Err>) {
    let names: Vec<_> = at
        .iter()
        .filter(|(_, v)| !v.is_zero())
        .map(|(n, _)| n.as_str())
        .collect();
    let errors = (0..first)
        .map(|i| Err::sliced_total(None, &names, first - i))
        .collect();
    (Err::sliced_total(Some(var), &names, first), errors)
}

pub struct ClusterEvalPass;

impl Pass for ClusterEvalPass {
    const NAME: &'static str = "cluster.eval";
    type Params = ClusterEvalParams;

    fn run(&self, node: &mut PassNode, cx: &mut PassCx, p: &Self::Params) -> PassOutcome {
        let t0 = Instant::now();
        let Some(exp) = cx.hir.items.iter().find_map(|(_, item)| match item {
            Item::Expand(e) if e.name == node.label => Some(e.clone()),
            _ => None,
        }) else {
            return pcut_failure(
                node,
                DiagCode::E0412,
                format!("no `expand {} ≔ …` declaration to evaluate", node.label),
            );
        };
        let Some((var, trunc_order)) = single_var_order(&exp.primary_trunc) else {
            return pcut_failure(
                node,
                DiagCode::E0412,
                format!(
                    "cluster evaluation needs a single-variable truncation O(x^N); `{}` is truncated at {}",
                    exp.name, exp.primary_trunc
                ),
            );
        };
        let order = match p.order {
            Some(req) if req > trunc_order => {
                return pcut_failure(
                    node,
                    DiagCode::E0412,
                    format!(
                        "requested order {req} exceeds declared truncation order {trunc_order} of `{}`",
                        exp.name
                    ),
                );
            }
            Some(req) => req,
            None => trunc_order,
        };
        let order = order.min(p.order_limit.unwrap_or(u32::MAX));

        // Every other small parameter is set to zero; positive integers must drop out.
        let mut small: Vec<SmolStr> = Vec::new();
        let mut integers: Vec<SmolStr> = Vec::new();
        for (_, item) in cx.hir.items.iter() {
            let Item::Given(g) = item else { continue };
            match g.identity {
                GivenIdentity::SmallParameter => small.extend(g.names.iter().cloned()),
                GivenIdentity::PositiveInteger => integers.extend(g.names.iter().cloned()),
                _ => {}
            }
        }
        let roles = ParamRoles {
            vars: vec![var.clone()],
            zeroed: small.iter().filter(|n| **n != var).cloned().collect(),
            integers: integers.clone(),
            fixed: (!exp.integers.is_empty()).then(|| exp.integers.clone()),
        };

        let eval_sir = cx.expansion_models.get(&exp.name).unwrap_or(&cx.sir);

        let deadline = p
            .deadline_ms
            .and_then(|ms| t0.checked_add(std::time::Duration::from_millis(ms)))
            .into_iter()
            .chain(cx.deadline)
            .min();
        let mem_gb = p.mem_gb.unwrap_or(cx.budget.max_mem_gb);
        if mem_gb == 0 || mem_gb > cx.budget.max_mem_gb {
            return pcut_failure(
                node,
                DiagCode::E0412,
                format!(
                    "`cluster.eval` asks for {mem_gb} GB of memory; the session allows {}",
                    cx.budget.max_mem_gb
                ),
            );
        }
        let eval = EvalOpts {
            deadline,
            min_primes: p.primes,
            shard: p.shard.into(),
            mem_bytes: Some(u64::from(mem_gb) << 30),
            threads: p.threads.filter(|&t| t > 0),
            spill: coefficient_cache_dir().map(|d| d.join("spill")),
        };
        // Work of every evaluation of this node, for the telemetry.
        let mut work = weyl_series::cluster::EvalStats::default();
        let mut densities: Vec<_> = weyl_hir::query::vacuum_densities(&cx.hir)
            .into_iter()
            .filter(|d| d.operator == exp.name)
            .map(|d| (d.name.to_string(), Some(d)))
            .collect();
        if densities.is_empty() {
            densities.push((format!("(E₀({var}) − E₀(0)) / L of {}", exp.name), None));
        }
        let mut hopping_reached = None;
        let dispersions: Vec<_> = weyl_hir::query::dispersions(&cx.hir)
            .into_iter()
            .filter(|d| d.operator == exp.name)
            .collect();

        let dir = coefficient_cache_dir();
        let shifted = !exp.point.is_empty();
        let origin_requested = cx.hir.items.iter().any(|(_, item)| {
            matches!(item,
            Item::Compare(c) if c.target == exp.name && c.free_fermion_point.as_ref()
                .is_some_and(|names| exp.point.iter().all(|(n,_)| names.contains(n))))
        });
        let mut reached = order;
        if !shifted || origin_requested {
            let start = cx.series.len();
            let fixed: BTreeMap<_, _> = exp
                .integers
                .iter()
                .map(|(n, v)| (n.to_string(), IntegerPoint::Value(*v)))
                .collect();
            // The selection rule is read off the instantiated strip.
            let prefix = match ClusterPrefix::for_slice(
                &mut cx.prefixes,
                &exp.name,
                eval_sir,
                &cx.hir.lattice,
                &roles,
            ) {
                Ok(prefix) => prefix,
                Err(e) => {
                    return pcut_failure(
                        node,
                        DiagCode::E0412,
                        format!("cluster evaluation of `{}` failed: {e}", exp.name),
                    );
                }
            };

            let (tables, cache) = cx.tables.get(&prefix.delta_q, order, dir.as_deref());

            let series = match vacuum_energy_series_extending(
                eval_sir,
                &cx.hir.lattice,
                &roles,
                order,
                tables,
                &eval,
                prefix.vacuum.take(),
            ) {
                Ok(s) => s,
                Err(e) => {
                    let code = match e {
                        ClusterError::Stabilizer(_) => DiagCode::E0413,
                        _ => DiagCode::E0412,
                    };
                    return pcut_failure(
                        node,
                        code,
                        format!("cluster evaluation of `{}` failed: {e}", exp.name),
                    );
                }
            };
            work.absorb(&series.stats);
            if let Some(k) = series.primes_per_order[1..]
                .iter()
                .position(|&n| n < p.primes)
            {
                return pcut_failure(
                    node,
                    DiagCode::E0412,
                    format!(
                        "order {} was reconstructed from {} primes, fewer than the required {}",
                        k + 1,
                        series.primes_per_order[k + 1],
                        p.primes
                    ),
                );
            }

            let err = Err::perturbative(Trunc::box_trunc(&[(var.as_str(), series.reached + 1)]));
            node.out_err = err.clone();
            if let Some(obj) = node.params.as_object_mut() {
                obj.insert(
                    "observables".to_string(),
                    serde_json::json!(densities.iter().map(|(name, _)| name).collect::<Vec<_>>()),
                );
                obj.insert(
                    "zeroed".to_string(),
                    serde_json::json!(roles.zeroed.iter().map(SmolStr::as_str).collect::<Vec<_>>()),
                );
                obj.insert(
                    "independent_of".to_string(),
                    serde_json::json!(
                        roles
                            .integers
                            .iter()
                            .map(SmolStr::as_str)
                            .collect::<Vec<_>>()
                    ),
                );
                obj.insert("requested_order".to_string(), serde_json::json!(order));
                obj.insert(
                    "reached_order".to_string(),
                    serde_json::json!(series.reached),
                );
                obj.insert(
                    "strip".to_string(),
                    serde_json::json!({
                        "cells": series.strip.lc,
                        "rows": series.strip.wc + 1,
                        "qubits": series.n_qubits,
                        "perturbation_ops": series.n_ops,
                    }),
                );
                obj.insert("epsilon_0".to_string(), serde_json::json!(series.epsilon_0));
                obj.insert(
                    "primes_per_order".to_string(),
                    serde_json::json!(series.primes_per_order),
                );
                obj.insert(
                    "denominators".to_string(),
                    serde_json::json!(series.denominators),
                );
                obj.insert("coefficient_tables".to_string(), serde_json::json!(cache));
                obj.insert(
                    "wall_ms_per_order".to_string(),
                    serde_json::json!(series.stats.wall_ms_per_order),
                );
            }
            for (name, density) in &densities {
                let mut coeffs = series.per_cell.clone();
                let reference_shift = if let Some(d) = density {
                    coeffs[0] = match density_constant(d, &series, &cx.hir.lattice) {
                        Ok(value) => value,
                        Err(e) => return pcut_failure(node, DiagCode::E0412, e),
                    };
                    let mut at = BTreeMap::from([(d.per.clone(), i64::from(series.strip.lc))]);
                    if let Some(Extent::Symbol(h)) = &cx.hir.lattice.height {
                        at.insert(h.clone(), i64::from(series.strip.wc));
                    }
                    at.extend(roles.integers.iter().cloned().map(|n| (n, 0)));
                    let offset = eval_poly_at(&d.offset, &at).unwrap();
                    -offset / Rational::from_i64(i64::from(series.strip.lc))
                } else {
                    coeffs[0] = Rational::zero();
                    Rational::one()
                };
                let kernel = TirKernel::SeriesTable {
                    var: var.to_string(),
                    coeffs,
                    err: err.clone(),
                };
                cx.tir_kernels.push(kernel.clone());
                cx.series.push(NamedSeries {
                    slice: None,
                    name: name.clone(),
                    source: exp.name.to_string(),
                    fixed: fixed.clone(),
                    kind: SeriesKind::VacuumDensity {
                        density: density.as_ref().map(|d| d.name.to_string()),
                        reference_shift,
                    },
                    kernel,
                });
            }

            // One-particle block, when the program defines a dispersion of this operator.
            if !dispersions.is_empty() {
                let hops = match one_particle_series_extending(
                    eval_sir,
                    &cx.hir.lattice,
                    &roles,
                    series.reached,
                    tables,
                    &series,
                    &eval,
                    prefix.hopping.take(),
                ) {
                    Ok(h) => {
                        work.absorb(&h.stats);
                        h
                    }
                    Err(e) => {
                        return pcut_failure(
                            node,
                            DiagCode::E0412,
                            format!(
                                "one-particle block of `{}` (needed by `{}`) failed: {e}",
                                exp.name, dispersions[0].name
                            ),
                        );
                    }
                };
                let hop_err =
                    Err::perturbative(Trunc::box_trunc(&[(var.as_str(), hops.reached + 1)]));
                let table = |coeffs: Vec<Rational>| TirKernel::SeriesTable {
                    var: var.to_string(),
                    coeffs,
                    err: hop_err.clone(),
                };
                let points = weyl_hir::query::dispersion_points(&cx.hir);
                for d in &dispersions {
                    // t_δ = t_{−δ} was verified by the evaluator; one series per |δ|.
                    for (&delta, coeffs) in hops.hops.iter().filter(|(d, _)| **d >= 0) {
                        let kernel = table(coeffs.clone());
                        cx.tir_kernels.push(kernel.clone());
                        cx.series.push(NamedSeries {
                            slice: None,
                            name: format!("{}.t[{delta}]", d.name),
                            source: exp.name.to_string(),
                            fixed: fixed.clone(),
                            kind: SeriesKind::Hopping {
                                dispersion: d.name.to_string(),
                                delta,
                            },
                            kernel,
                        });
                    }
                    for pt in points.iter().filter(|pt| pt.function == d.name) {
                        let (coeffs, momentum) = match pt.momentum {
                            weyl_hir::query::Momentum::Zero => (hops.omega_zero(), "0"),
                            weyl_hir::query::Momentum::Pi => (hops.omega_pi(), "π"),
                        };
                        let kernel = table(coeffs);
                        cx.tir_kernels.push(kernel.clone());
                        cx.series.push(NamedSeries {
                            slice: None,
                            name: pt.name.to_string(),
                            source: exp.name.to_string(),
                            fixed: fixed.clone(),
                            kind: SeriesKind::DispersionPoint {
                                dispersion: d.name.to_string(),
                                momentum: momentum.to_string(),
                            },
                            kernel,
                        });
                    }
                }
                if let Some(obj) = node.params.as_object_mut() {
                    obj.insert(
                    "one_particle".to_string(),
                    serde_json::json!({
                        "band": hops.band.as_str(),
                        "band_row": hops.band_row,
                        "reached_order": hops.reached,
                        "max_displacement": hops.hops.keys().next_back().copied().unwrap_or(0),
                        "strip": { "cells": hops.strip.lc, "rows": hops.strip.wc + 1, "qubits": hops.n_qubits },
                        "primes_per_order": hops.primes_per_order,
                        "wall_ms_per_order": hops.stats.wall_ms_per_order,
                    }),
                );
                }
                // The effective operator as a whole is known only as far as its weakest block.
                if hops.reached < series.reached {
                    node.out_err = hop_err;
                }
                hopping_reached = Some(hops.reached);
                prefix.hopping = Some(hops);
            }

            if !fixed.is_empty()
                && let Some(params) = node.params.as_object_mut()
            {
                params.remove("independent_of");
            }
            reached = series.reached;
            prefix.vacuum = Some(series);
            if shifted {
                for s in &mut cx.series[start..] {
                    s.name.push_str(" @ origin");
                }
            }
        }
        let mut alt_hints = Vec::new();
        let mut jobs = Vec::new();
        if let Some(alt) = &exp.alt_trunc {
            let Some((vars, alt_trunc_order)) = total_order(alt) else {
                return pcut_failure(
                    node,
                    DiagCode::E0412,
                    format!(
                        "the multi-parameter truncation {alt} of `{}` is not a total-order truncation",
                        exp.name
                    ),
                );
            };
            if let Some(v) = vars.iter().find(|v| !small.contains(v)) {
                return pcut_failure(
                    node,
                    DiagCode::E0412,
                    format!(
                        "`{v}` in the truncation of `{}` is not a small parameter",
                        exp.name
                    ),
                );
            }
            let alt_order = match p.alt_order {
                Some(req) if req > alt_trunc_order => {
                    return pcut_failure(
                        node,
                        DiagCode::E0412,
                        format!(
                            "requested alternate order {req} exceeds declared alternate truncation order {alt_trunc_order} of `{}`",
                            exp.name
                        ),
                    );
                }
                Some(req) => req,
                None => alt_trunc_order,
            };
            if alt_order > 0 {
                jobs.push((
                    vars,
                    alt_order.min(p.order_limit.unwrap_or(u32::MAX)),
                    false,
                ));
            }
        }
        if shifted {
            let mut vars = vec![var.clone()];
            vars.extend(exp.point.iter().map(|(n, _)| n.clone()));
            vars.sort();
            jobs.push((vars, order, true));
        }
        for (vars, alt_order, slice) in jobs {
            let mut runs = Vec::new();
            let var_names: Vec<String> = vars.iter().map(SmolStr::to_string).collect();
            let name_refs: Vec<&str> = var_names.iter().map(String::as_str).collect();
            let err_through =
                |reached: u32| Err::perturbative(Trunc::total_trunc(&name_refs, reached + 1));
            let points = if integers.is_empty() || (slice && !exp.integers.is_empty()) {
                vec![IntegerPoint::Value(1)]
            } else {
                p.integer_values.clone()
            };
            if slice && points.is_empty() {
                return pcut_failure(
                    node,
                    DiagCode::E0412,
                    "a nonzero expansion point needs integer parameter values".into(),
                );
            }
            for point in points {
                let fixed: BTreeMap<String, IntegerPoint> = integers
                    .iter()
                    .map(|n| {
                        (
                            n.to_string(),
                            if slice {
                                exp.integers
                                    .get(n)
                                    .copied()
                                    .map(IntegerPoint::Value)
                                    .unwrap_or(point)
                            } else {
                                point
                            },
                        )
                    })
                    .collect();
                let point_label = fixed
                    .iter()
                    .map(|(n, v)| format!("{n} = {v}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                let suffix = if point_label.is_empty() {
                    String::new()
                } else {
                    format!(" @ {point_label}")
                };
                // The runs this point is read off: the value itself, or for `∞` the values
                // past every resonance the coefficients are reconstructed from.
                let (samples, bounds) = match point {
                    IntegerPoint::Value(v) => (vec![v], None),
                    IntegerPoint::Limit(_) => {
                        let [param] = integers.as_slice() else {
                            return pcut_failure(
                                node,
                                DiagCode::E0412,
                                format!(
                                    "the `∞` limit of `{}` is taken along one positive-integer parameter; the model has {integers:?}",
                                    exp.name
                                ),
                            );
                        };
                        let roles = ParamRoles {
                            vars: vars.clone(),
                            zeroed: small
                                .iter()
                                .filter(|n| !vars.contains(n))
                                .cloned()
                                .collect(),
                            integers: integers.clone(),
                            fixed: None,
                        };
                        match limit_samples(eval_sir, &cx.hir.lattice, &roles, param, alt_order) {
                            Ok((samples, bounds)) => (samples, Some(bounds)),
                            Err(why) => {
                                return pcut_failure(
                                    node,
                                    DiagCode::E0412,
                                    format!(
                                        "the `{param} → ∞` limit of `{}` in ({}): {why}",
                                        exp.name,
                                        vars.join(", ")
                                    ),
                                );
                            }
                        }
                    }
                };
                let mut sampled: Vec<(i64, Vec<SampledSeries>)> = Vec::new();
                for &value in &samples {
                    let mut out: Vec<SampledSeries> = Vec::new();
                    let at: BTreeMap<SmolStr, i64> = integers
                        .iter()
                        .map(|n| (n.clone(), fixed[n.as_str()].value().unwrap_or(value)))
                        .collect();
                    let label = at
                        .iter()
                        .map(|(n, v)| format!("{n} = {v}"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let roles = ParamRoles {
                        vars: vars.clone(),
                        zeroed: small
                            .iter()
                            .filter(|n| !vars.contains(n))
                            .cloned()
                            .collect(),
                        integers: integers.clone(),
                        fixed: Some(at.clone()),
                    };
                    let fail = |node: &mut PassNode, e: ClusterError| {
                        pcut_failure(
                            node,
                            DiagCode::E0412,
                            format!(
                                "cluster evaluation of `{}` in ({}) at {label} failed: {e}",
                                exp.name,
                                vars.join(", ")
                            ),
                        )
                    };
                    let prefix = match ClusterPrefix::for_slice(
                        &mut cx.prefixes,
                        &exp.name,
                        eval_sir,
                        &cx.hir.lattice,
                        &roles,
                    ) {
                        Ok(prefix) => prefix,
                        Err(e) => return fail(node, e),
                    };
                    let (tables, _) = cx.tables.get(&prefix.delta_q, alt_order, dir.as_deref());
                    let vac = match vacuum_energy_series_extending(
                        eval_sir,
                        &cx.hir.lattice,
                        &roles,
                        alt_order,
                        tables,
                        &eval,
                        prefix.vacuum.take(),
                    ) {
                        Ok(v) => {
                            work.absorb(&v.stats);
                            v
                        }
                        Err(e) => return fail(node, e),
                    };

                    for (name, density) in &densities {
                        let mut terms = vac.terms.clone();
                        let value = match density {
                            Some(d) => match density_constant(d, &vac, &cx.hir.lattice) {
                                Ok(value) => value,
                                Err(e) => return pcut_failure(node, DiagCode::E0412, e),
                            },
                            None => Rational::zero(),
                        };
                        terms.insert(vec![0; vars.len()], value);
                        out.push(SampledSeries {
                            name: format!("{name}{suffix}"),
                            kind: SeriesKind::VacuumDensity {
                                density: density.as_ref().map(|d| d.name.to_string()),
                                reference_shift: Rational::zero(),
                            },
                            terms,
                            reached: vac.reached,
                        });
                    }

                    let mut hop_reached = None;
                    if !dispersions.is_empty() {
                        let hops = match one_particle_series_extending(
                            eval_sir,
                            &cx.hir.lattice,
                            &roles,
                            vac.reached,
                            tables,
                            &vac,
                            &eval,
                            prefix.hopping.take(),
                        ) {
                            Ok(h) => {
                                work.absorb(&h.stats);
                                h
                            }
                            Err(e) => return fail(node, e),
                        };
                        let points = weyl_hir::query::dispersion_points(&cx.hir);
                        for d in &dispersions {
                            for (&delta, terms) in hops.terms.iter().filter(|(d, _)| **d >= 0) {
                                out.push(SampledSeries {
                                    name: format!("{}.t[{delta}]{suffix}", d.name),
                                    kind: SeriesKind::Hopping {
                                        dispersion: d.name.to_string(),
                                        delta,
                                    },
                                    terms: terms.clone(),
                                    reached: hops.reached,
                                });
                            }
                            for pt in points.iter().filter(|pt| pt.function == d.name) {
                                let (terms, momentum) = match pt.momentum {
                                    weyl_hir::query::Momentum::Zero => {
                                        (hops.omega_zero_terms(), "0")
                                    }
                                    weyl_hir::query::Momentum::Pi => (hops.omega_pi_terms(), "π"),
                                };
                                out.push(SampledSeries {
                                    name: format!("{}{suffix}", pt.name),
                                    kind: SeriesKind::DispersionPoint {
                                        dispersion: d.name.to_string(),
                                        momentum: momentum.to_string(),
                                    },
                                    terms,
                                    reached: hops.reached,
                                });
                            }
                        }
                        hop_reached = Some(hops.reached);
                        if hops.reached < alt_order {
                            alt_hints.push(format!(
                            "deadline reached: one-particle block in ({}) at {label} complete through total order {} of {alt_order}",
                            vars.join(", "),
                            hops.reached
                        ));
                        }
                        prefix.hopping = Some(hops);
                    }
                    if vac.reached < alt_order {
                        alt_hints.push(format!(
                        "deadline reached: vacuum energy in ({}) at {label} complete through total order {} of {alt_order}",
                        vars.join(", "),
                        vac.reached
                    ));
                    }
                    runs.push(serde_json::json!({
                    "at": at,
                    "for": point_label,
                    "delta_q": prefix.delta_q,
                    "epsilon_0": vac.epsilon_0,
                    "requested_order": alt_order,
                    "vacuum_reached_order": vac.reached,
                    "one_particle_reached_order": hop_reached,
                    "strip": { "cells": vac.strip.lc, "rows": vac.strip.wc + 1, "qubits": vac.n_qubits },
                    "vacuum_wall_ms_per_order": vac.stats.wall_ms_per_order,
                }));
                    prefix.vacuum = Some(vac);
                    sampled.push((value, out));
                }
                let emitted: Vec<SampledSeries> = match &bounds {
                    None => sampled.pop().map(|(_, out)| out).unwrap_or_default(),
                    Some(bounds) => {
                        let (series, dropped) = limit_series(bounds, &sampled);
                        for why in dropped {
                            alt_hints.push(format!("{point_label}: {why}"));
                        }
                        if let Some(obj) = node.params.as_object_mut() {
                            obj.insert(
                                "integer_limit".to_string(),
                                serde_json::json!({
                                    "at": point_label,
                                    "threshold": bounds.j_star,
                                    "samples": samples,
                                    "orders": bounds.orders.iter().map(|o| serde_json::json!({
                                        "order": o.order,
                                        "denominator": o.den.iter().map(|(f, e)| format!("({f})^{e}")).collect::<Vec<_>>(),
                                        "numerator_degree": o.num_deg,
                                        "sequences": o.sequences,
                                    })).collect::<Vec<_>>(),
                                }),
                            );
                        }
                        series
                    }
                };
                for s in emitted {
                    if slice {
                        let at: Vec<_> = exp
                            .point
                            .iter()
                            .map(|(n, v)| (n.to_string(), v.clone()))
                            .collect();
                        let first = s.reached + 1;
                        let terms: Vec<_> = s.terms.into_iter().collect();
                        let coeffs = match total_order_slice(&var_names, &terms, &var, &at, first) {
                            Ok(c) => c,
                            Err(e) => return pcut_failure(node, DiagCode::E0412, e.to_string()),
                        };
                        let (err, coefficient_errors) = slice_errors(&var, &at, first);
                        let label = fixed
                            .iter()
                            .map(|(n, v)| format!("{n} = {v}"))
                            .chain(at.iter().map(|(n, v)| format!("{n} = {v}")))
                            .collect::<Vec<_>>()
                            .join(", ");
                        let kernel = TirKernel::SeriesTable {
                            var: var.to_string(),
                            coeffs,
                            err,
                        };
                        cx.tir_kernels.push(kernel.clone());
                        cx.series.push(NamedSeries {
                            name: s.name.strip_suffix(&suffix).unwrap_or(&s.name).to_string(),
                            source: exp.name.to_string(),
                            fixed: fixed.clone(),
                            kind: s.kind,
                            kernel,
                            slice: Some(SeriesSlice {
                                point: label,
                                at,
                                coefficient_errors,
                            }),
                        });
                        reached = reached.min(s.reached);
                        continue;
                    }
                    let kernel =
                        TirKernel::multi_series(var_names.clone(), s.terms, err_through(s.reached));
                    cx.tir_kernels.push(kernel.clone());
                    cx.series.push(NamedSeries {
                        slice: None,
                        name: s.name,
                        source: exp.name.to_string(),
                        fixed: fixed.clone(),
                        kind: s.kind,
                        kernel,
                    });
                }
            }
            if let Some(obj) = node.params.as_object_mut() {
                obj.insert(
                    if slice {
                        "primary_table"
                    } else {
                        "multi_parameter"
                    }
                    .to_string(),
                    serde_json::json!({
                        "vars": vars.iter().map(SmolStr::as_str).collect::<Vec<_>>(),
                        "runs": runs,
                    }),
                );
            }
        }

        if shifted {
            let names: Vec<_> = exp.point.iter().map(|(n, _)| n.as_str()).collect();
            node.out_err = Err::sliced_total(Some(&var), &names, reached + 1);
            node.params["requested_order"] = serde_json::json!(order);
            node.params["reached_order"] = serde_json::json!(reached);
            node.params["zeroed"] = serde_json::json!(exp.zeroed);
            if let Some(params) = node.params.as_object_mut() {
                params.remove("independent_of");
            }
        }
        node.state = NodeState::Done;
        let mut rec = TelemetryRecord::done(
            &cx.run_id,
            Self::NAME,
            &node.out_err,
            t0.elapsed().as_millis() as u64,
        );
        rec.ir = IrStats {
            layer: "KIR".to_string(),
            terms_peak: work.states_peak.max(work.stream_terms),
            bytes_peak: work.states_peak * 16,
            spill_bytes: work.spill_bytes,
            // The ring of the vacuum block, and every chain segment of the band block.
            clusters: 1 + work.segments,
        };
        rec.timing_ms.normalize_ms = work.normalize_ms;
        if reached < order {
            rec.hints.push(format!(
                "deadline reached: series complete through order {} of {order}",
                reached
            ));
        }
        if let Some(r) = hopping_reached.filter(|r| *r < order) {
            rec.hints.push(format!(
                "deadline reached: one-particle block complete through order {r} of {order}"
            ));
        }
        if !rec.hints.is_empty() || !alt_hints.is_empty() {
            node.state = NodeState::Pending;
            rec.status = "needs_more".into();
        }
        rec.hints.extend(alt_hints);
        rec.err = weyl_mcp::err_value(&node.out_err);
        PassOutcome::Done {
            telemetry: Box::new(rec),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct OracleParams {
    #[serde(default)]
    pub target: String,
    #[serde(default)]
    pub reference: String,
    /// Compare through this order only; default: every order the series has.
    #[serde(default)]
    pub order: Option<u32>,
}

pub(crate) fn comparison_verdict(
    verdict: Verdict,
    requested: Option<u32>,
    reached: u32,
) -> Verdict {
    if let Some(order) = requested
        && order > reached
        && !matches!(verdict, Verdict::Fail(_))
    {
        let mut reason =
            format!("requested comparison through order {order}, computed through order {reached}");
        if let Verdict::Inconclusive { reason: detail, .. } = verdict {
            reason.push_str(&format!("; {detail}"));
        }
        return Verdict::Inconclusive {
            cause: weyl_oracle::InconclusiveCause::ExpansionOrder,
            reason,
        };
    }
    verdict
}

fn through_order(kernel: &TirKernel, order: Option<u32>) -> TirKernel {
    match (kernel, order) {
        (TirKernel::SeriesTable { var, coeffs, err }, Some(order))
            if (order as usize) < coeffs.len().saturating_sub(1) =>
        {
            let mut err = err.clone();
            err.trunc = Trunc::box_trunc(&[(var.as_str(), order + 1)]);
            TirKernel::SeriesTable {
                var: var.clone(),
                coeffs: coeffs[..=order as usize].to_vec(),
                err,
            }
        }
        (TirKernel::MultiSeriesTable { vars, terms, err }, Some(order))
            if total_order(&err.trunc).is_some_and(|(_, n)| n > order) =>
        {
            let mut err = err.clone();
            err.trunc = Trunc::total_trunc(
                &vars.iter().map(String::as_str).collect::<Vec<_>>(),
                order + 1,
            );
            TirKernel::MultiSeriesTable {
                vars: vars.clone(),
                terms: terms
                    .iter()
                    .filter(|(e, _)| e.iter().sum::<u32>() <= order)
                    .cloned()
                    .collect(),
                err,
            }
        }
        _ => kernel.clone(),
    }
}

pub struct FreeFermionOraclePass;

impl Pass for FreeFermionOraclePass {
    const NAME: &'static str = "oracle.free_fermion";
    type Params = OracleParams;

    fn run(&self, node: &mut PassNode, cx: &mut PassCx, p: &Self::Params) -> PassOutcome {
        let t0 = Instant::now();
        // Every series of the compared operator that the closed form covers: the vacuum
        // density and each hopping amplitude. All of them are compared, term by term.
        let claims: Vec<Claim> = cx
            .series
            .iter()
            .filter(|s| p.target.is_empty() || s.source == p.target)
            // The closed form is the κ₁ = κ₂ = 0 model, which holds for every J.
            .filter(|s| s.slice.is_none() && matches!(s.kernel, TirKernel::SeriesTable { .. }))
            .filter_map(|s| match &s.kind {
                SeriesKind::VacuumDensity {
                    reference_shift, ..
                } => Some(Claim::FreeFermionGroundEnergy {
                    reference_shift: reference_shift.clone(),
                    observable: s.name.clone(),
                    series: through_order(&s.kernel, p.order),
                }),
                SeriesKind::Hopping { delta, .. } => Some(Claim::FreeFermionHopping {
                    observable: s.name.clone(),
                    delta: *delta,
                    series: through_order(&s.kernel, p.order),
                }),
                SeriesKind::DispersionPoint { .. } => None,
            })
            .collect();
        if claims.is_empty()
            && cx
                .series
                .iter()
                .any(|s| s.source == p.target && s.slice.is_some())
        {
            let reason = format!(
                "the free-fermion comparison of {} requires an explicit zero point for the auxiliary couplings",
                p.target
            );
            cx.verdicts.push((
                Self::NAME.into(),
                Verdict::Inconclusive {
                    cause: weyl_oracle::InconclusiveCause::MissingInput,
                    reason: reason.clone(),
                },
            ));
            node.state = NodeState::Done;
            return PassOutcome::NeedsMore { hint: reason };
        }
        if claims.is_empty() {
            node.state = NodeState::Failed;
            return PassOutcome::Failed(Diagnostic::error(
                DiagCode::E0330,
                format!(
                    "no series of `{}` is available for the free-fermion comparison",
                    p.target
                ),
            ));
        }

        let oracle = FreeFermionOracle;
        let mut compared = Vec::new();
        let mut verdict = Verdict::Pass;
        for claim in &claims {
            let (name, series) = match claim {
                Claim::FreeFermionGroundEnergy {
                    observable, series, ..
                }
                | Claim::FreeFermionHopping {
                    observable, series, ..
                } => (observable.clone(), series),
                Claim::ExactDiagonalization(_) => unreachable!("built above"),
            };
            let TirKernel::SeriesTable { coeffs, .. } = series else {
                unreachable!()
            };
            match comparison_verdict(
                oracle.check(claim, &Budget::default()),
                p.order,
                coeffs.len().saturating_sub(1) as u32,
            ) {
                Verdict::Pass => compared.push(name),
                // Every series is compared; the failure reported is the one at the
                // lowest order, which is where the damage starts.
                Verdict::Fail(diag) => {
                    let earlier = match &verdict {
                        Verdict::Fail(best) => {
                            diag.first_bad_order.unwrap_or(u32::MAX)
                                < best.first_bad_order.unwrap_or(u32::MAX)
                        }
                        _ => true,
                    };
                    if earlier {
                        verdict = Verdict::Fail(diag);
                    }
                }
                other => {
                    if verdict.is_pass() {
                        verdict = other;
                    }
                }
            }
        }
        cx.verdicts
            .push((oracle.name().to_string(), verdict.clone()));
        if let Some(obj) = node.params.as_object_mut() {
            obj.insert("compared".to_string(), serde_json::json!(compared));
        }

        let wall_ms = t0.elapsed().as_millis() as u64;
        match verdict {
            Verdict::Pass => {
                node.state = NodeState::Done;
                let rec = TelemetryRecord {
                    obligations: vec![],
                    remarks: vec![],
                    schema: TELEMETRY_SCHEMA.to_string(),
                    run_id: cx.run_id.clone(),
                    node: Self::NAME.to_string(),
                    status: "pass".to_string(),
                    ir: IrStats {
                        layer: "TIR".to_string(),
                        ..Default::default()
                    },
                    timing_ms: TimingStats {
                        wall_ms,
                        normalize_ms: 0,
                    },
                    err: weyl_mcp::err_value(&node.out_err),
                    oracle: Some(OracleTelemetry {
                        kind: "free_fermion".to_string(),
                        verdict: "pass".to_string(),
                        observable: compared.join(", "),
                        residual_slope: None,
                        expected_slope: None,
                        first_bad_order: None,
                        sectors: None,
                        precision: Some("exact rational".to_string()),
                        size_l: None,
                        comparisons: None,
                        unreduced_control: None,
                        ed_work: None,
                        counterexample: None,
                    }),
                    hints: Vec::new(),
                };
                PassOutcome::Done {
                    telemetry: Box::new(rec),
                }
            }
            Verdict::Fail(diag) => {
                node.state = NodeState::Failed;
                PassOutcome::Failed(diag.to_compiler_diagnostic())
            }
            Verdict::Inconclusive { reason, .. } => {
                node.state = NodeState::Done;
                PassOutcome::NeedsMore { hint: reason }
            }
        }
    }
}

/// Parameters of the ED comparison. Unset fields come from the `compare` statement.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct EdOracleParams {
    #[serde(default)]
    pub order: Option<u32>,
    #[serde(default)]
    pub target: String,
    #[serde(default)]
    pub reference: String,
    /// The full text of the `compare` statement.
    #[serde(default)]
    pub raw: String,
    /// Ring circumference; default: `L = …` of the statement.
    #[serde(default)]
    pub size_l: Option<u32>,
    /// Cylinder height; default: `W = …` of the statement.
    #[serde(default)]
    pub height_w: Option<u32>,
    /// `"f64"` or `"double-double"`; default: what the statement names, else double-double.
    #[serde(default)]
    pub precision: Option<String>,
    /// Ray directions, one rational per expansion variable (`"1"`, `"-1/2"`).
    #[serde(default)]
    pub rays: Option<Vec<Vec<String>>>,
    /// Wall-clock limit of the whole comparison; default: the session budget.
    #[serde(default)]
    pub max_wall_ms: Option<u64>,
    /// Ring length of the unreduced control that checks the oracle's stabilizer reduction
    /// against the full microscopic Hamiltonian; default 3, `0` skips the control. The
    /// full basis limits it to `(2W + 2)·L ≤ 24` qubits.
    #[serde(default)]
    pub control_size: Option<u32>,
}

#[derive(Default)]
struct SectorRequest {
    particle: bool,
    momentum: Option<weyl_oracle::ed::Momentum>,
    loops: BTreeMap<String, i8>,
}

fn requested_sectors(raw: &str) -> Result<Vec<SectorRequest>, String> {
    use weyl_oracle::ed::Momentum;
    let text = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = Vec::new();
    for (key, particle) in [("vacuum sector", false), ("one-particle sector", true)] {
        let Some((_, tail)) = text.split_once(key) else {
            continue;
        };
        let body = tail
            .trim_start()
            .strip_prefix('(')
            .and_then(|s| s.split_once(')'))
            .ok_or_else(|| format!("expected {key} (k, symmetry = ±1)"))?
            .0;
        let mut request = SectorRequest {
            particle,
            ..Default::default()
        };
        for part in body.split(',') {
            let part = part.trim();
            if part == "k" {
                continue;
            }
            let (name, value) = part
                .split_once('=')
                .ok_or_else(|| format!("invalid {key} entry: {part}"))?;
            let name = name.trim();
            let value = value.split_whitespace().collect::<String>();
            if name == "k" {
                let k = match value.as_str() {
                    "0" => Momentum::Zero,
                    "π" | "pi" => Momentum::Pi,
                    _ => return Err(format!("unsupported {key} momentum {value}")),
                };
                if request.momentum.replace(k).is_some() {
                    return Err(format!("duplicate momentum in {key}"));
                }
            } else {
                let sign = match value.as_str() {
                    "1" | "+1" => 1,
                    "-1" | "−1" => -1,
                    _ => return Err(format!("{key}: {name} requires eigenvalue ±1, got {value}")),
                };
                if request.loops.insert(name.to_string(), sign).is_some() {
                    return Err(format!("duplicate {name} in {key}"));
                }
            }
        }
        out.push(request);
    }
    Ok(out)
}

/// The loop a symmetry name denotes: `W_e^top` and `W_e^bottom` are the `σᶻ` Wilson loops
/// along the horizontal edges of the top and bottom rows.
pub fn named_loop(name: &str) -> Option<weyl_oracle::micro::ZLoop> {
    use weyl_oracle::micro::{LoopRow, ZLoop};
    let row = match name {
        "W_e^top" => LoopRow::Top,
        "W_e^bottom" => LoopRow::Bottom,
        _ => return None,
    };
    Some(ZLoop {
        name: name.to_string(),
        sublattice: SmolStr::new("h"),
        row,
    })
}

/// The telemetry key of a named loop (`W_e^top` is `wilson_top`).
fn loop_key(name: &str) -> String {
    match name.strip_prefix("W_e^") {
        Some(row) => format!("wilson_{row}"),
        None => name.to_string(),
    }
}

/// The sectors of a report in the telemetry's form: the vacuum sector and the excitation
/// sector, each with its momentum and the eigenvalue of every named loop.
fn sectors_json(sectors: &[weyl_oracle::protocol::SectorReport]) -> serde_json::Value {
    use weyl_oracle::ed::{Momentum, Reference};
    let momentum = |m: Momentum| match m {
        Momentum::Zero => "0",
        Momentum::Pi => "pi",
    };
    let mut out = serde_json::Map::new();
    for (key, particle) in [("vacuum", false), ("excitation", true)] {
        let members: Vec<_> = sectors
            .iter()
            .filter(|s| matches!(s.reference, Reference::Particle { .. }) == particle)
            .collect();
        let Some(first) = members.first() else {
            continue;
        };
        let mut doc = serde_json::Map::new();
        let momenta: Vec<&str> = members.iter().map(|s| momentum(s.momentum)).collect();
        doc.insert(
            "momentum".to_string(),
            match momenta.as_slice() {
                [one] => serde_json::json!(one),
                many => serde_json::json!(many),
            },
        );
        for (name, value) in &first.loops {
            doc.insert(loop_key(name), serde_json::json!(value));
        }
        if let Reference::Particle { template } = &first.reference {
            doc.insert("band".to_string(), serde_json::json!(template));
        }
        doc.insert(
            "symmetry_eigenvalues".to_string(),
            serde_json::json!(first.symmetry_values),
        );
        doc.insert(
            "dimension".to_string(),
            serde_json::json!(members.iter().map(|s| s.dimension).collect::<Vec<_>>()),
        );
        out.insert(key.to_string(), serde_json::Value::Object(doc));
    }
    serde_json::Value::Object(out)
}

/// Why the sectors the oracle diagonalized in are not the ones the comparison states, if
/// they are not.
fn sector_mismatch(
    stated: &[SectorRequest],
    sectors: &[weyl_oracle::protocol::SectorReport],
) -> Option<String> {
    use weyl_oracle::ed::Reference;
    for st in stated {
        let kind = if st.particle {
            "one-particle"
        } else {
            "vacuum"
        };
        let mut matched = false;
        for sector in sectors.iter().filter(|s| {
            matches!(s.reference, Reference::Particle { .. }) == st.particle
                && st.momentum.is_none_or(|k| k == s.momentum)
        }) {
            matched = true;
            for (name, value) in &st.loops {
                match sector.loops.iter().find(|(n, _)| n == name) {
                    Some((_, Some(v))) if v == value => {}
                    Some((_, Some(v))) => {
                        return Some(format!(
                            "the comparison states {name} = {value:+} in the {kind} sector; the sector of the oracle's reference state has {name} = {v:+}"
                        ));
                    }
                    _ => {
                        return Some(format!(
                            "the comparison states {name} = {value:+} in the {kind} sector, but {name} is not a symmetry of the Hamiltonian on this cylinder"
                        ));
                    }
                }
            }
        }
        if !matched {
            return Some(format!(
                "no {kind} sector with requested momentum {:?} was computed",
                st.momentum
            ));
        }
    }
    None
}

pub(crate) fn number_after(text: &str, key: &str) -> Option<u32> {
    let mut rest = text;
    while let Some(i) = rest.find(key) {
        let before_ok = rest[..i]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric() && c != '_');
        let tail = rest[i + key.len()..].trim_start();
        if before_ok && let Some(value) = tail.strip_prefix('=') {
            let digits: String = value
                .trim_start()
                .chars()
                .take_while(char::is_ascii_digit)
                .collect();
            if let Ok(n) = digits.parse() {
                return Some(n);
            }
        }
        rest = &rest[i + key.len()..];
    }
    None
}

fn default_rays(n: usize) -> Vec<Vec<Rational>> {
    let basis: Vec<_> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    if i == j + 1 {
                        Rational::new_i64(1, 2).unwrap()
                    } else {
                        Rational::one()
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let mut rays = basis.clone();
    for (i, a) in basis.iter().enumerate() {
        for b in &basis[..i] {
            rays.push(
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x + y) / Rational::from_i64(2))
                    .collect(),
            );
        }
    }
    rays
}

pub struct EdOraclePass;

impl Pass for EdOraclePass {
    const NAME: &'static str = "oracle.ed";
    type Params = EdOracleParams;

    fn run(&self, node: &mut PassNode, cx: &mut PassCx, p: &Self::Params) -> PassOutcome {
        use weyl_oracle::EdRequest;
        use weyl_oracle::ed::Momentum;
        use weyl_oracle::protocol::{EdObservable, EdQuantity, RayStatus, default_t_values};

        let t0 = Instant::now();
        let lattice = &cx.hir.lattice;
        let symbol = |e: &Option<Extent>| match e {
            Some(Extent::Symbol(s)) => Some(s.to_string()),
            _ => None,
        };
        let size_l = p
            .size_l
            .or_else(|| symbol(&lattice.circumference).and_then(|s| number_after(&p.raw, &s)));
        let height_w = p
            .height_w
            .or_else(|| symbol(&lattice.height).and_then(|s| number_after(&p.raw, &s)));
        let precision = match p.precision.as_deref() {
            Some("f64") => Precision::F64,
            Some(_) => Precision::DoubleDouble,
            None if p.raw.contains("f64") && !p.raw.contains("double-double") => Precision::F64,
            None => Precision::DoubleDouble,
        };
        let precision_name = match precision {
            Precision::F64 => "f64",
            Precision::DoubleDouble => "double-double",
        };

        // The multi-parameter series of the compared operator, grouped by the expand item
        // and the values of the fixed parameters. The single-variable series are the
        // free-fermion oracle's.
        // A table at an integer parameter's `∞` has no finite Hamiltonian to diagonalize;
        // it is checked against Stage A by the slice instead.
        let mut groups: BTreeMap<(String, BTreeMap<String, i64>), Vec<&NamedSeries>> =
            BTreeMap::new();
        for s in cx.series.iter().filter(|s| {
            (p.target.is_empty() || s.source == p.target)
                && matches!(s.kernel, TirKernel::MultiSeriesTable { .. })
        }) {
            let Some(fixed) = s
                .fixed
                .iter()
                .map(|(n, v)| v.value().map(|v| (n.clone(), v)))
                .collect::<Option<BTreeMap<String, i64>>>()
            else {
                continue;
            };
            groups.entry((s.source.clone(), fixed)).or_default().push(s);
        }
        let densities = weyl_hir::query::vacuum_densities(&cx.hir);

        let budget_ms =
            p.max_wall_ms
                .unwrap_or(u64::MAX)
                .min(cx.deadline.map_or(u64::MAX, |end| {
                    end.saturating_duration_since(t0).as_millis() as u64
                }));
        let max_mem_bytes = u64::from(cx.budget.max_mem_gb) << 29; // half the session's memory
        let oracle = EdOracle;
        // The sectors the comparison states, and the loops they are stated with. Without a
        // statement the report still names the top Wilson loop.
        let (stated, invalid) = match requested_sectors(&p.raw) {
            Ok(s) => (s, None),
            Err(reason) => (Vec::new(), Some(reason)),
        };
        let mut loop_names: Vec<String> = stated
            .iter()
            .flat_map(|s| s.loops.keys().cloned())
            .collect();
        if loop_names.is_empty() {
            loop_names.push("W_e^top".to_string());
        }
        loop_names.sort();
        loop_names.dedup();
        let unknown_loop = loop_names.iter().find(|n| named_loop(n).is_none()).cloned();
        let z_loops: Vec<_> = loop_names.iter().filter_map(|n| named_loop(n)).collect();
        let mut verdict = match (size_l, height_w) {
            _ if invalid.is_some() => Verdict::Inconclusive {
                cause: weyl_oracle::InconclusiveCause::MissingInput,
                reason: invalid.unwrap(),
            },
            _ if stated
                .iter()
                .any(|s| !s.particle && s.momentum == Some(Momentum::Pi)) =>
            {
                Verdict::Inconclusive {
                    cause: weyl_oracle::InconclusiveCause::MissingInput,
                    reason: "the vacuum reference has k = 0, requested k = π".into(),
                }
            }
            _ if unknown_loop.is_some() => Verdict::Inconclusive {
                cause: weyl_oracle::InconclusiveCause::SymmetryCoverage,
                reason: format!(
                    "the comparison names the symmetry `{}`, which the oracle cannot construct (known: W_e^top, W_e^bottom)",
                    unknown_loop.unwrap_or_default()
                ),
            },
            _ if groups.is_empty() => Verdict::Inconclusive {
                cause: weyl_oracle::InconclusiveCause::MissingInput,
                reason: format!(
                    "no multi-parameter series of `{}` to compare with exact diagonalization",
                    p.target
                ),
            },
            (Some(_), Some(_)) => Verdict::Pass,
            _ => Verdict::Inconclusive {
                cause: weyl_oracle::InconclusiveCause::MissingInput,
                reason: "the comparison does not state the cylinder size (`on L = …, W = …`)"
                    .to_string(),
            },
        };
        let mut comparisons = Vec::new();
        let mut work = weyl_oracle::protocol::EdWork::default();
        let mut control_us = 0u64;
        let mut control_hits = 0;
        let mut control_runs = 0;
        let mut controls: Vec<serde_json::Value> = Vec::new();
        let mut sectors = serde_json::Value::Null;
        let mut observables_done: Vec<String> = Vec::new();
        let mut worst: Option<(f64, f64, Option<u32>)> = None;
        if verdict.is_pass() {
            let (size_l, height_w) = (size_l.expect("checked"), height_w.expect("checked"));
            let n_groups = groups.len() as u64;
            for (index, ((source, fixed), members)) in groups.iter().enumerate() {
                let vars: Vec<SmolStr> = match &members[0].kernel {
                    TirKernel::MultiSeriesTable { vars, .. } => {
                        vars.iter().map(SmolStr::new).collect()
                    }
                    _ => unreachable!("filtered above"),
                };
                let mut observables = Vec::new();
                let mut has_pi = BTreeSet::new();
                let mut hoppings = BTreeMap::<&str, Vec<(&NamedSeries, i32)>>::new();
                for s in members {
                    let quantity = match &s.kind {
                        SeriesKind::VacuumDensity { density, .. } => densities
                            .iter()
                            .find(|d| {
                                d.operator == s.source
                                    && Some(d.name.as_str()) == density.as_deref()
                            })
                            .map(|d| EdQuantity::VacuumDensity {
                                offset: d.offset.clone(),
                            }),
                        SeriesKind::DispersionPoint { momentum, .. } if momentum == "0" => {
                            Some(EdQuantity::Gap {
                                momentum: Momentum::Zero,
                            })
                        }
                        SeriesKind::Hopping { dispersion, delta } if size_l % 2 == 0 => {
                            hoppings.entry(dispersion).or_default().push((s, *delta));
                            None
                        }
                        SeriesKind::DispersionPoint { dispersion, .. } if size_l % 2 == 0 => {
                            has_pi.insert(dispersion.as_str());
                            Some(EdQuantity::Gap {
                                momentum: Momentum::Pi,
                            })
                        }
                        _ => None,
                    };
                    if let Some(quantity) = quantity {
                        observables.push(EdObservable {
                            name: s.name.clone(),
                            quantity,
                            series: s.kernel.clone(),
                        });
                    }
                }
                // ω(π) = Σ_δ (−1)^δ t_δ tests every hopping amplitude with alternating
                // weights; build it from the amplitudes when the program did not.
                for (dispersion, hops) in hoppings {
                    if has_pi.contains(dispersion) {
                        continue;
                    }
                    let mut terms: BTreeMap<Vec<u32>, Rational> = BTreeMap::new();
                    let mut err = None;

                    for (s, delta) in &hops {
                        let TirKernel::MultiSeriesTable {
                            terms: t, err: e, ..
                        } = &s.kernel
                        else {
                            continue;
                        };

                        err.get_or_insert_with(|| e.clone());
                        let weight = Rational::from_i64(
                            if *delta == 0 { 1 } else { 2 } * if delta % 2 == 0 { 1 } else { -1 },
                        );
                        for (exps, c) in t {
                            let slot = terms.entry(exps.clone()).or_insert_with(Rational::zero);
                            *slot = slot.clone() + c.clone() * weight.clone();
                        }
                    }
                    if let Some(err) = err {
                        let label: Vec<String> =
                            fixed.iter().map(|(n, v)| format!("{n} = {v}")).collect();
                        observables.push(EdObservable {
                            name: format!("{dispersion}(π) @ {}", label.join(", ")),
                            quantity: EdQuantity::Gap {
                                momentum: Momentum::Pi,
                            },
                            series: TirKernel::multi_series(
                                vars.iter().map(SmolStr::to_string).collect(),
                                terms,
                                err,
                            ),
                        });
                    }
                }
                if let Some(k) = stated.iter().find(|s| s.particle).and_then(|s| s.momentum) {
                    observables.retain(
                        |o| !matches!(o.quantity, EdQuantity::Gap { momentum } if momentum != k),
                    );
                    if !observables
                        .iter()
                        .any(|o| matches!(o.quantity, EdQuantity::Gap { .. }))
                    {
                        verdict = Verdict::Inconclusive {
                            cause: weyl_oracle::InconclusiveCause::MissingInput,
                            reason: format!(
                                "no one-particle observable at requested momentum {k:?}"
                            ),
                        };
                        break;
                    }
                }
                let reached = observables
                    .iter()
                    .filter_map(|o| match &o.series {
                        TirKernel::MultiSeriesTable { err, .. } => {
                            total_order(&err.trunc).map(|(_, k)| k)
                        }
                        _ => None,
                    })
                    .min()
                    .unwrap_or(0);
                if p.order.is_some() {
                    for obs in &mut observables {
                        obs.series = through_order(&obs.series, p.order);
                    }
                }
                let rays = match &p.rays {
                    Some(rays) => {
                        let parsed: Option<Vec<Vec<Rational>>> = rays
                            .iter()
                            .map(|r| r.iter().map(|x| x.parse::<Rational>().ok()).collect())
                            .collect();
                        match parsed {
                            Some(r) => r,
                            None => {
                                verdict = Verdict::Inconclusive {
                                    cause: weyl_oracle::InconclusiveCause::MissingInput,
                                    reason: "a ray component is not a rational number".to_string(),
                                };
                                break;
                            }
                        }
                    }
                    None => default_rays(vars.len()),
                };
                // The unreduced control: before the reduction is used at this point of the
                // fixed parameters, its sector energies are checked against the compiled
                // microscopic Hamiltonian on a small ring.
                let control_l = p.control_size.unwrap_or(3);
                if control_l > 0 {
                    let mut at: BTreeMap<SmolStr, Rational> = fixed
                        .iter()
                        .map(|(n, v)| (SmolStr::new(n), Rational::from_i64(*v)))
                        .collect();
                    for v in &vars {
                        at.insert(v.clone(), Rational::new_i64(1, 8).expect("nonzero"));
                    }
                    for (extent, value) in [
                        (&lattice.circumference, control_l),
                        (&lattice.height, height_w),
                    ] {
                        if let Some(Extent::Symbol(s)) = extent {
                            at.insert(s.clone(), Rational::from_i64(i64::from(value)));
                        }
                    }
                    let tick = Instant::now();
                    let sir = weyl_hir::lower_sir_for_expand(&cx.hir, source);
                    let result = if let Some(entry) = cx.ed_controls.iter().find(|entry| {
                        entry.report.size_l == control_l
                            && entry.report.height_w == height_w
                            && entry.at == at
                            && entry.sir == sir
                            && entry.lattice == *lattice
                    }) {
                        control_hits += 1;
                        Ok(entry.report.clone())
                    } else {
                        control_runs += 1;
                        crate::control::unreduced_control_for_expand(
                            &cx.hir,
                            Some(source.as_str()),
                            control_l,
                            height_w,
                            &at,
                            None,
                        )
                        .inspect(|report| {
                            if report.max_difference < crate::control::CONTROL_TOLERANCE {
                                cx.ed_controls.push(CachedControl {
                                    sir,
                                    lattice: lattice.clone(),
                                    at,
                                    report: report.clone(),
                                });
                            }
                        })
                    };
                    control_us += tick.elapsed().as_micros() as u64;
                    match result {
                        Ok(report) => {
                            let agrees = report.max_difference < crate::control::CONTROL_TOLERANCE;
                            controls.push(serde_json::json!({ "at": fixed, "agrees": agrees, "report": report }));
                            if !agrees {
                                verdict = Verdict::Inconclusive {
                                    cause: weyl_oracle::InconclusiveCause::MissingInput,
                                    reason: format!(
                                        "the oracle's stabilizer reduction disagrees with the unreduced Hamiltonian on L = {control_l}, W = {height_w} by {:.2e}; no comparison of the series is made with it",
                                        report.max_difference
                                    ),
                                };
                                break;
                            }
                        }
                        Err(e) => {
                            verdict = Verdict::Inconclusive {
                                cause: weyl_oracle::InconclusiveCause::MissingInput,
                                reason: format!(
                                    "the unreduced control on L = {control_l}, W = {height_w} could not run: {e}"
                                ),
                            };
                            break;
                        }
                    }
                }
                let spent = t0.elapsed().as_millis() as u64;
                // Each group gets an equal share of what is left.
                let share = budget_ms.saturating_sub(spent) / (n_groups - index as u64);
                let claim = Claim::ExactDiagonalization(Box::new(EdRequest {
                    hir: cx.hir.clone(),
                    expand_name: Some(source.clone()),
                    size_l,
                    height_w,
                    vars,
                    fixed: fixed
                        .iter()
                        .map(|(n, v)| (SmolStr::new(n), Rational::from_i64(*v)))
                        .collect(),
                    observables,
                    band: None,
                    rays,
                    t_values: default_t_values(),
                    precision,
                    z_loops: z_loops.clone(),
                }));
                let budget = Budget {
                    max_wall_ms: share,
                    max_mem_bytes,
                    ..Budget::default()
                };
                let (v, report) =
                    oracle.check_cached(&claim, &budget, &mut cx.ed_energies, &mut work);
                if let Some(report) = &report {
                    sectors = sectors_json(&report.sectors);
                    // A comparison in other sectors than the stated ones is not the
                    // comparison the program asks for, whatever its residuals say.
                    if let Some(reason) = sector_mismatch(&stated, &report.sectors) {
                        verdict = Verdict::Inconclusive {
                            cause: weyl_oracle::InconclusiveCause::Comparison,
                            reason,
                        };
                        break;
                    }
                    for o in &report.outcomes {
                        if o.status == RayStatus::Pass && !observables_done.contains(&o.observable)
                        {
                            observables_done.push(o.observable.clone());
                        }
                        if o.status == RayStatus::Fail && worst.is_none() {
                            worst = Some((
                                o.fitted_slope.unwrap_or(f64::NAN),
                                o.expected_slope,
                                o.first_bad_order,
                            ));
                        }
                        comparisons.push(serde_json::json!({
                            "at": fixed,
                            "observable": o.observable,
                            "ray": o.ray,
                            "known_order": o.known_order,
                            "expected_slope": o.expected_slope,
                            "fitted_slope": o.fitted_slope,
                            "fit_window_t": o.window,
                            "residuals": o.residuals,
                            "status": o.status,
                            "first_bad_order": o.first_bad_order,
                            "note": o.note,
                            "finite_size": format!(
                                "ring of {} cells; conclusive only while the first omitted order stays below it",
                                report.size_l
                            ),
                            "effective_qubits": report.effective_qubits,
                            "lanczos_iterations_max": report.lanczos_iterations_max,
                            "wall_ms": report.wall_ms,
                        }));
                    }
                }
                match comparison_verdict(v, p.order, reached) {
                    Verdict::Pass => {}
                    failure @ Verdict::Fail(_) => {
                        verdict = failure;
                        break;
                    }
                    unknown @ Verdict::Inconclusive { .. } => {
                        if verdict.is_pass() {
                            verdict = unknown;
                        }
                    }
                }
            }
        }
        cx.verdicts
            .push((oracle.name().to_string(), verdict.clone()));
        if let Some(obj) = node.params.as_object_mut() {
            obj.insert("compared".to_string(), serde_json::json!(observables_done));
            obj.insert("comparisons".to_string(), serde_json::json!(comparisons));
            obj.insert("unreduced_control".to_string(), serde_json::json!(controls));
        }

        let status = match &verdict {
            Verdict::Pass => "pass",
            Verdict::Fail(_) => "oracle_failed",
            Verdict::Inconclusive { .. } => "inconclusive",
        };
        let (residual_slope, expected_slope, first_bad_order) = match worst {
            Some((s, e, o)) => (Some(s), Some(e), o),
            None => (None, None, None),
        };
        let rec = TelemetryRecord {
obligations:vec![],remarks:vec![],
            schema: TELEMETRY_SCHEMA.to_string(),
            run_id: cx.run_id.clone(),
            node: Self::NAME.to_string(),
            status: status.to_string(),
            ir: IrStats {
                layer: "TIR".to_string(),
                ..Default::default()
            },
            timing_ms: TimingStats {
                wall_ms: t0.elapsed().as_millis() as u64,
                normalize_ms: 0,
            },
            err: weyl_mcp::err_value(&node.out_err),
            oracle: Some(OracleTelemetry {
                kind: "ed".to_string(),
                verdict: status.to_string(),
                observable: match &verdict {
                    Verdict::Fail(d) => d.observable.clone(),
                    _ => p.target.clone(),
                },
                residual_slope,
                expected_slope,
                first_bad_order,
                sectors: (!sectors.is_null()).then_some(sectors),
                precision: Some(precision_name.to_string()),
                size_l,
                comparisons: (!comparisons.is_empty()).then(|| serde_json::json!(comparisons)),
                ed_work: Some(serde_json::json!({ "spectrum": work, "control_us": control_us, "control_runs": control_runs, "control_hits": control_hits })),
                unreduced_control: (!controls.is_empty()).then(|| serde_json::json!(controls)),
                counterexample: match &verdict {
                    Verdict::Fail(d) => d
                        .counterexample
                        .as_ref()
                        .and_then(|c| serde_json::to_value(c).ok()),
                    _ => None,
                },
            }),
            hints: match &verdict {
                Verdict::Inconclusive { reason,.. } => vec![reason.clone()],
                Verdict::Fail(d) => d.hints.clone(),
                Verdict::Pass => vec![
                    "finite-size residuals agree on the sampled rays; this checks directional series only"
                        .to_string(),
                ],
            },
        };
        match verdict {
            Verdict::Fail(mut diag) => {
                node.state = NodeState::Failed;
                cx.telemetry.push(rec);
                // Every comparison made, so the failing one can be read against the rest.
                for c in &comparisons {
                    diag.hints.push(format!(
                        "{} on ray ({}): {} (slope {}, expected {})",
                        c["observable"].as_str().unwrap_or("?"),
                        c["ray"]
                            .as_array()
                            .map(|r| r
                                .iter()
                                .filter_map(|x| x.as_str())
                                .collect::<Vec<_>>()
                                .join(", "))
                            .unwrap_or_default(),
                        c["status"].as_str().unwrap_or("?"),
                        c["fitted_slope"]
                            .as_f64()
                            .map_or("none".to_string(), |s| format!("{s:.2}")),
                        c["expected_slope"],
                    ));
                    if c["status"] == "fail" {
                        diag.hints
                            .push(format!("  (t, |residual|, error): {}", c["residuals"]));
                    }
                }
                PassOutcome::Failed(diag.to_compiler_diagnostic())
            }
            _ => {
                node.state = NodeState::Done;
                PassOutcome::Done {
                    telemetry: Box::new(rec),
                }
            }
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct DlogPadeParams {
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub var: String,
    /// `estimate (x_c, zν) from Δ at J = 1, κ₁ = 1/100 by dlog-Padé in x`: the bare
    /// targets, the point as written, and its `(name, exact value)` pairs. The integer
    /// names select the Stage B table computed at those values; the others fix its small
    /// parameters, unnamed ones at zero. Without them the estimate is from the Stage A
    /// series `source` itself.
    #[serde(default)]
    pub method: String,
    #[serde(default)]
    pub targets: Vec<String>,
    #[serde(default)]
    pub point: Option<String>,
    #[serde(default)]
    pub at: Vec<(String, String)>,
}

pub struct DlogPadePass;

impl Pass for DlogPadePass {
    const NAME: &'static str = "series.dlog_pade";
    type Params = DlogPadeParams;

    fn run(&self, node: &mut PassNode, cx: &mut PassCx, p: &Self::Params) -> PassOutcome {
        let t0 = Instant::now();
        if (!p.method.is_empty() && p.method != "dlog-Padé")
            || p.targets.is_empty()
            || p.targets
                .iter()
                .any(|t| !matches!(t.as_str(), "x_c" | "zν"))
        {
            return pcut_failure(
                node,
                DiagCode::E0101,
                "expected a dlog-Padé estimate of x_c or zν".into(),
            );
        }
        let source = if p.source.is_empty() {
            node.label.to_string()
        } else {
            p.source.clone()
        };
        let pending = |node: &mut PassNode, why: String| {
            node.state = NodeState::Pending;
            PassOutcome::NeedsMore {
                hint: format!("dlog-Padé estimate from `{source}` not produced: {why}"),
            }
        };
        let stage_a = cx
            .series
            .iter()
            .find(|s| {
                s.name == source
                    && s.slice.is_none()
                    && matches!(s.kernel, TirKernel::SeriesTable { .. })
            })
            .cloned();
        // The extrapolation source is always kept, spread or no spread.
        let pade = EpiKind::from_source(
            EpiSource::PadeSpread {
                family: "dlog-Padé".into(),
            },
            EpiMethod::JointEnsemble,
        );
        let finish = |node: &mut PassNode, cx: &PassCx, hints: Vec<String>| {
            let out_err = node.out_err.clone();
            node.state = NodeState::Done;
            let mut rec = TelemetryRecord::done(
                &cx.run_id,
                Self::NAME,
                &out_err,
                t0.elapsed().as_millis() as u64,
            );
            rec.ir.layer = "TIR".to_string();
            rec.hints = hints;
            PassOutcome::Done {
                telemetry: Box::new(rec),
            }
        };

        let Some(point) = p.point.clone().filter(|_| !p.at.is_empty()) else {
            let inputs: Vec<_> = cx
                .series
                .iter()
                .filter(|s| s.name == source && matches!(s.kernel, TirKernel::SeriesTable { .. }))
                .cloned()
                .collect();
            if inputs.is_empty() {
                return pending(node, "no series of that name was computed (it must be a dispersion at a fixed momentum, such as ω(0))".into());
            }
            let mut hints = Vec::new();
            let mut failures = Vec::new();
            let mut combined = Err::exact();
            for input in inputs {
                let TirKernel::SeriesTable { var, coeffs, err } = &input.kernel else {
                    unreachable!()
                };
                if !p.var.is_empty() && p.var != *var {
                    return pending(
                        node,
                        format!("the series is in `{var}`, not in `{}`", p.var),
                    );
                }
                let point = input.slice.as_ref().map(|s| s.point.as_str());
                let out_err = Err {
                    trunc: err.trunc.extrapolate_var(var),
                    epi: err.epi.join(&pade),
                };
                combined.trunc = combined.trunc.join(&out_err.trunc);
                combined.epi = combined.epi.join(&out_err.epi);
                let est = match dlog_pade(coeffs) {
                    Ok(est) => est,
                    Err(e) if point.is_some() || matches!(e, PadeError::TooShort { .. }) => {
                        failures.push(format!("{} {e}", point.unwrap_or_default()));
                        continue;
                    }
                    Err(e) => {
                        return slice_failure(
                            node,
                            format!("dlog-Padé estimate from `{source}` failed: {e}"),
                        );
                    }
                };
                push_estimates(cx, &p.targets, point, &est, &out_err);
                hints.extend(
                    est.rejected
                        .iter()
                        .take(4)
                        .map(|r| format!("[{}/{}] rejected: {}", r.l, r.m, r.reason)),
                );
                if let Some(label) = point {
                    node.params["points"][label] = serde_json::json!(family_summary(&est));
                } else if let Some(obj) = node.params.as_object_mut() {
                    obj.extend(family_summary(&est));
                }
            }
            node.out_err = combined;
            if !failures.is_empty() {
                return pending(node, failures.join(", "));
            }
            return finish(node, cx, hints);
        };

        // Stage B at a point: the table at the written integer values, sliced at the
        // written small-parameter values.
        use weyl_hir::hir::PointValue;
        let mut values = Vec::new();
        for (name, text) in &p.at {
            let value = if text.trim() == "∞" {
                PointValue::Infinity
            } else if let Ok(q) = text.parse::<Rational>() {
                PointValue::Exact(q)
            } else {
                return slice_failure(
                    node,
                    format!("`{name} = {text}` is neither an exact rational value nor `∞`"),
                );
            };
            values.push((name.clone(), value));
        }
        let prefix = format!("{source} @ ");
        let tables: Vec<&NamedSeries> = cx
            .series
            .iter()
            .filter(|s| {
                (s.name.starts_with(&prefix) || s.name == source)
                    && matches!(s.kernel, TirKernel::MultiSeriesTable { .. })
            })
            .collect();
        if tables.is_empty() {
            return pending(
                node,
                format!(
                    "no multi-parameter table of `{source}` was computed (Stage B needs `cluster.eval` with a nonzero `alt_order`)"
                ),
            );
        }
        // The integer parameters are those the tables are fixed at; every one must be named.
        let integer_names: BTreeSet<&String> = tables.iter().flat_map(|s| s.fixed.keys()).collect();
        if let Some(missing) = integer_names
            .iter()
            .find(|n| !values.iter().any(|(m, _)| m == **n))
        {
            return slice_failure(
                node,
                format!(
                    "`{missing}` must be fixed: the tables of `{source}` are computed at fixed {missing}"
                ),
            );
        }
        let selected = tables.iter().find(|s| {
            s.fixed
                .iter()
                .all(|(k, v)| values.iter().any(|(m, x)| m == k && v.matches(x)))
        });
        let Some(input) = selected.map(|s| (*s).clone()) else {
            let computed: Vec<&str> = tables.iter().map(|s| s.name.as_str()).collect();
            return pending(
                node,
                format!(
                    "no table at {point} was computed (have {}); add the value to `cluster.eval` `integer_values`",
                    computed.join(", ")
                ),
            );
        };
        let TirKernel::MultiSeriesTable { vars, terms, err } = &input.kernel else {
            unreachable!("filtered on the kernel");
        };
        let var = if p.var.is_empty() {
            "x".to_string()
        } else {
            p.var.clone()
        };
        let mut small: Vec<(String, Rational)> = Vec::new();
        for (n, v) in values.iter().filter(|(n, _)| !integer_names.contains(n)) {
            let Some(v) = v.exact() else {
                return slice_failure(
                    node,
                    format!(
                        "`{n}` is not an integer parameter of `{}`; it cannot be `∞`",
                        input.name
                    ),
                );
            };
            small.push((n.clone(), v.clone()));
        }
        if let Some((n, _)) = small.iter().find(|(n, _)| *n == var || !vars.contains(n)) {
            return slice_failure(
                node,
                format!(
                    "`{n}` is not a variable of `{}` other than `{var}`",
                    input.name
                ),
            );
        }
        let Some(first_unknown) = total_order(&err.trunc)
            .filter(|(tv, _)| {
                tv.iter()
                    .map(SmolStr::as_str)
                    .eq(vars.iter().map(String::as_str))
            })
            .map(|(_, reached)| reached + 1)
        else {
            return slice_failure(
                node,
                format!(
                    "`{}` is not truncated at a total order in ({}): its tag is {}",
                    input.name,
                    vars.join(", "),
                    err.trunc
                ),
            );
        };
        // Every other variable in the series' order, unnamed ones at zero.
        let at: Vec<(String, Rational)> = vars
            .iter()
            .filter(|v| **v != var)
            .map(|o| {
                let value = small
                    .iter()
                    .find(|(n, _)| n == o)
                    .map_or_else(Rational::zero, |(_, v)| v.clone());
                (o.clone(), value)
            })
            .collect();
        let coeffs = match total_order_slice(vars, terms, &var, &at, first_unknown) {
            Ok(c) => c,
            Err(e) => return slice_failure(node, format!("slice of `{}`: {e}", input.name)),
        };
        let (slice_err, coefficient_errors) = slice_errors(&var, &at, first_unknown);
        // Built from the table actually computed: the static tag of the node assumed the
        // order declared in the program, which a schedule may lower.
        let estimate_err = Err {
            trunc: slice_err.trunc.extrapolate_var(&var),
            epi: slice_err.epi.join(&pade),
        };
        // At the origin the slice is the formal substitution κ = 0 and must be the Stage A
        // series, order by order and exactly: the boundary decouples from the bulk there
        // whatever J is.
        let mut stage_a_orders = None;
        if at.iter().all(|(_, v)| v.is_zero())
            && let Some(TirKernel::SeriesTable { coeffs: a, .. }) =
                stage_a.as_ref().map(|s| &s.kernel)
        {
            let n = a.len().min(coeffs.len());
            if let Some(k) = (0..n).find(|&k| a[k] != coeffs[k]) {
                node.state = NodeState::Failed;
                return PassOutcome::Failed(Diagnostic::error(
                    DiagCode::E0330,
                    format!(
                        "`{}` at {point} differs from the Stage A series `{source}` at {var}^{k}: {} ≠ {}",
                        input.name, coeffs[k], a[k]
                    ),
                ));
            }
            stage_a_orders = Some(n);
        }
        let outcome = dlog_pade(&coeffs);
        let mut slice = CriticalSlice {
            point: point.clone(),
            source: input.name.clone(),
            fixed: input.fixed.clone(),
            var: var.clone(),
            at,
            coeffs,
            err: slice_err,
            coefficient_errors,
            estimate_err: estimate_err.clone(),
            stage_a_orders,
            outcome: Err(String::new()),
        };
        let est = match outcome {
            Ok(est) => est,
            Err(e @ PadeError::TooShort { .. }) => {
                return pending(node, format!("at {point}: {e}"));
            }
            Err(e) => {
                slice.outcome = Err(e.to_string());
                cx.critical.push(slice);
                node.state = NodeState::Failed;
                return PassOutcome::Failed(Diagnostic::error(
                    DiagCode::E0330,
                    format!(
                        "dlog-Padé estimate from `{}` at {point} failed: {e}",
                        input.name
                    ),
                ));
            }
        };
        push_estimates(cx, &p.targets, Some(&point), &est, &estimate_err);
        let hints = est
            .rejected
            .iter()
            .take(4)
            .map(|r| format!("[{}/{}] rejected at {point}: {}", r.l, r.m, r.reason))
            .collect();
        if let Some(obj) = node.params.as_object_mut() {
            obj.extend(family_summary(&est));
            obj.insert("slice_source".to_string(), serde_json::json!(input.name));
            obj.insert(
                "slice_err".to_string(),
                serde_json::json!(slice.err.to_string()),
            );
            obj.insert(
                "stage_a_orders".to_string(),
                serde_json::json!(stage_a_orders),
            );
        }
        slice.outcome = Ok(est);
        cx.critical.push(slice);
        node.out_err = estimate_err;
        finish(node, cx, hints)
    }
}

fn slice_failure(node: &mut PassNode, why: String) -> PassOutcome {
    node.state = NodeState::Failed;
    PassOutcome::Failed(Diagnostic::error(
        DiagCode::E0330,
        format!("fixed-parameter dlog-Padé analysis not possible: {why}"),
    ))
}

fn push_estimates(
    cx: &mut PassCx,
    targets: &[String],
    point: Option<&str>,
    est: &DlogPade,
    err: &Err,
) {
    for target in targets {
        let (value, spread, agreed_rational) = match target.as_str() {
            "x_c" => (
                est.x_c,
                est.x_c_spread,
                est.agreed_rational.as_ref().map(|e| e.0.to_string()),
            ),
            "zν" => (
                est.z_nu,
                est.z_nu_spread,
                est.agreed_rational.as_ref().map(|e| e.1.to_string()),
            ),
            _ => unreachable!(),
        };
        cx.estimates.push(Estimate {
            name: point.map_or_else(|| target.clone(), |p| format!("{target} @ {p}")),
            value,
            spread,
            agreed_rational,
            family_size: est.family.len(),
            method: "dlog-Padé".to_string(),
            err: err.clone(),
            // The spread of approximants from one finite series bounds nothing.
            certified_bound: None,
        });
    }
}

/// The family diagnostics of an estimate, for the node parameters.
fn family_summary(est: &DlogPade) -> serde_json::Map<String, serde_json::Value> {
    let serde_json::Value::Object(map) = serde_json::json!({
        "known_order": est.known_order,
        "x_c": est.x_c,
        "z_nu": est.z_nu,
        "x_c_spread": est.x_c_spread,
        "z_nu_spread": est.z_nu_spread,
        "family": est
            .family
            .iter()
            .map(|a| serde_json::json!({
                "requested": a.requested.len(),
                "degrees": [a.numerator.len().saturating_sub(1), a.denominator.len() - 1],
                "pole": a.pole,
                "residue": a.residue,
            }))
            .collect::<Vec<_>>(),
        "rejected": est.rejected.len(),
    }) else {
        unreachable!()
    };
    map
}

/// Parameters of a runtime threshold gate `require uncertainty of T < ε`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct UncertaintyGateParams {
    #[serde(default)]
    pub target: String,
    /// The threshold as written (`10⁻³`, `1e-3`, `5·10⁻⁴`).
    #[serde(default)]
    pub threshold: String,
    /// `"fallback"` when the statement has an `otherwise` clause, else `"error"`.
    #[serde(default)]
    pub on_violation: String,
}

/// Parameters of the fallback a violated gate runs.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FallbackParams {
    /// The `otherwise` clause as written.
    #[serde(default)]
    pub action: String,
    /// The gated quantity.
    #[serde(default)]
    pub reruns: String,
    /// Orders added per round by `expand to higher order`.
    #[serde(default = "default_fallback_step")]
    pub step: u32,
    /// Rounds after which a still violated gate is a hard error.
    #[serde(default = "default_fallback_rounds")]
    pub max_rounds: u32,
}

fn default_fallback_step() -> u32 {
    2
}

fn default_fallback_rounds() -> u32 {
    3
}

impl Default for FallbackParams {
    fn default() -> Self {
        Self {
            action: String::new(),
            reruns: String::new(),
            step: default_fallback_step(),
            max_rounds: default_fallback_rounds(),
        }
    }
}

pub const GATE_UNCERTAINTY: &str = "gate.uncertainty";
pub const GATE_FALLBACK: &str = "gate.fallback";
pub const ORACLE_CHECK: &str = "oracle.check";

/// A threshold literal: `0.001`, `1e-3`, `10⁻³`, `10^-3`, `5·10⁻⁴`.
pub fn parse_threshold(text: &str) -> Option<f64> {
    let mut plain = String::new();
    let mut in_superscript = false;
    for c in text.trim().chars() {
        let sup = match c {
            '⁰' => Some('0'),
            '¹' => Some('1'),
            '²' => Some('2'),
            '³' => Some('3'),
            '⁴' => Some('4'),
            '⁵' => Some('5'),
            '⁶' => Some('6'),
            '⁷' => Some('7'),
            '⁸' => Some('8'),
            '⁹' => Some('9'),
            '⁻' => Some('-'),
            '⁺' => Some('+'),
            _ => None,
        };
        if let Some(ch) = sup {
            if !in_superscript {
                plain.push('^');
                in_superscript = true;
            }
            plain.push(ch);
            continue;
        }
        in_superscript = false;
        match c {
            '−' => plain.push('-'),
            ' ' => {}
            '·' | '×' => plain.push('*'),
            c => plain.push(c),
        }
    }
    let value = match plain.split_once('*') {
        Some((mantissa, power)) => mantissa.trim().parse::<f64>().ok()? * power_of_ten(power)?,
        None => match power_of_ten(&plain) {
            Some(v) => v,
            None => plain.parse::<f64>().ok()?,
        },
    };
    value.is_finite().then_some(value)
}

/// `10^<exponent>` (from `10^-3` or `10⁻³`).
fn power_of_ten(text: &str) -> Option<f64> {
    let exponent: i32 = text.trim().strip_prefix("10^")?.parse().ok()?;
    Some(10f64.powi(exponent))
}

/// What a run knows about the error of an estimated quantity.
#[derive(Debug, Clone, PartialEq)]
enum UncertaintyEvidence {
    /// An independently justified bound on the error.
    Certified {
        bound: f64,
        source: String,
    },
    /// Only the spread of the approximant family is known: a diagnostic, not a bound.
    SpreadOnly {
        spread: f64,
        family_size: usize,
    },
    Formal(String),
}

/// The evidence about the uncertainty of `target`, or `None` without an estimate of it.
/// Agreement of the approximant family, exact rational agreement included, never counts
/// as a certified bound.
fn runtime_uncertainty(cx: &PassCx, target: &str) -> Option<UncertaintyEvidence> {
    let estimates = cx.estimates.iter().filter(|e| {
        e.name == target
            || e.name
                .strip_prefix(target)
                .is_some_and(|s| s.starts_with(" @ "))
    });
    if let Some(e) = estimates
        .clone()
        .filter(|e| e.certified_bound.is_none())
        .max_by(|a, b| a.spread.total_cmp(&b.spread))
    {
        return Some(UncertaintyEvidence::SpreadOnly {
            spread: e.spread.abs(),
            family_size: e.family_size,
        });
    }
    if let Some(b) = estimates
        .filter_map(|e| e.certified_bound.as_ref())
        .max_by(|a, b| a.bound.abs().total_cmp(&b.bound.abs()))
    {
        return Some(UncertaintyEvidence::Certified {
            bound: b.bound.abs(),
            source: b.source.clone(),
        });
    }
    cx.series.iter().find_map(|s| match &s.kernel {
        TirKernel::SeriesTable { err, .. } if s.slice.is_some() && (s.name == target || s.source == target ||
            matches!(&s.kind, SeriesKind::Hopping { dispersion, .. } if dispersion == target)) =>
                Some(UncertaintyEvidence::Formal(err.to_string())),
        _ => None,
    })
}

/// Whether `evidence` satisfies `require uncertainty of target < threshold`: `Ok` with
/// the certified bound, or `Err` with a record for the history and the reason it does not.
fn judge_uncertainty(
    evidence: &UncertaintyEvidence,
    target: &str,
    threshold_text: &str,
    threshold: f64,
) -> Result<(f64, String), (String, String)> {
    let requirement = format!("`require uncertainty of {target} < {threshold_text}`");
    match evidence {
        UncertaintyEvidence::Formal(tag) => Err((
            tag.clone(),
            format!(
                "{requirement} requires a certified error bound, the computed series carries {tag}"
            ),
        )),
        UncertaintyEvidence::Certified { bound, source } if *bound < threshold => {
            Ok((*bound, source.clone()))
        }
        UncertaintyEvidence::Certified { bound, source } => Err((
            format!("bound {bound:.3e}"),
            format!(
                "{requirement} is violated: the certified error bound is {bound:.3e} ({source})"
            ),
        )),
        UncertaintyEvidence::SpreadOnly {
            spread,
            family_size,
        } => Err((
            format!("spread {spread:.3e}"),
            format!(
                "{requirement} is not satisfied: there is no certified error bound for `{target}`. \
                 The spread {spread:.3e} of its {family_size} distinct approximant(s) is a diagnostic \
                 of how well the rational approximants agree, not an error bound, and family \
                 agreement alone cannot certify an uncertainty"
            ),
        )),
    }
}

#[cfg(test)]
mod uncertainty_tests {
    use super::{UncertaintyEvidence, judge_uncertainty};

    #[test]
    fn zero_spread_never_satisfies_a_threshold() {
        let spread = UncertaintyEvidence::SpreadOnly {
            spread: 0.0,
            family_size: 1,
        };
        let (record, why) = judge_uncertainty(&spread, "x_c", "10⁻³", 1e-3).unwrap_err();
        assert_eq!(record, "spread 0.000e0");
        assert!(why.contains("not an error bound"), "{why}");
        assert!(why.contains("1 distinct approximant"), "{why}");
    }

    #[test]
    fn only_a_certified_bound_below_the_threshold_satisfies_it() {
        let ok = UncertaintyEvidence::Certified {
            bound: 1e-4,
            source: "test".into(),
        };
        assert_eq!(
            judge_uncertainty(&ok, "x_c", "10⁻³", 1e-3),
            Ok((1e-4, "test".to_string()))
        );
        let big = UncertaintyEvidence::Certified {
            bound: 1e-2,
            source: "test".into(),
        };
        let (_, why) = judge_uncertainty(&big, "x_c", "10⁻³", 1e-3).unwrap_err();
        assert!(why.contains("is violated"), "{why}");
    }
}

/// Metadata + JSON Schema for each registered pass (exposed via `weyl.passes.list`).
#[derive(Debug, Clone, Serialize)]
pub struct PassDescriptor {
    pub name: &'static str,
    pub params_schema: serde_json::Value,
}

/// Built-in sequential deterministic heuristic scheduler.
#[derive(Debug, Default)]
pub struct HeuristicScheduler;

impl HeuristicScheduler {
    pub fn new() -> Self {
        Self
    }

    /// List all registered passes with their parameter JSON Schemas.
    pub fn available_passes(&self) -> Vec<PassDescriptor> {
        vec![
            #[cfg(feature = "mlir")]
            PassDescriptor {
                name: "tensor.replan",
                params_schema: serde_json::to_value(schemars::schema_for!(
                    weyl_tir::tensor::TensorPlan
                ))
                .unwrap(),
            },
            PassDescriptor {
                name: "neural.evaluate",
                params_schema: serde_json::to_value(schemars::schema_for!(
                    crate::neural::NeuralPlan
                ))
                .unwrap_or_default(),
            },
            PassDescriptor {
                name: "ibp.reduce",
                params_schema: serde_json::to_value(schemars::schema_for!(crate::ibp::IbpPlan))
                    .unwrap_or_default(),
            },
            PassDescriptor {
                name: "ibp.optimize",
                params_schema: serde_json::to_value(schemars::schema_for!(crate::ibp::IbpSearch))
                    .unwrap_or_default(),
            },
            #[cfg(feature = "mlir")]
            PassDescriptor {
                name: "aot.optimize",
                params_schema: serde_json::to_value(schemars::schema_for!(
                    crate::aot::NativeSchedule
                ))
                .unwrap_or_default(),
            },
            PassDescriptor {
                name: PcutCoeffsPass::NAME,
                params_schema: serde_json::to_value(schemars::schema_for!(PcutCoeffsParams))
                    .unwrap_or_default(),
            },
            PassDescriptor {
                name: ClusterEvalPass::NAME,
                params_schema: serde_json::to_value(schemars::schema_for!(ClusterEvalParams))
                    .unwrap_or_default(),
            },
            PassDescriptor {
                name: DlogPadePass::NAME,
                params_schema: serde_json::to_value(schemars::schema_for!(DlogPadeParams))
                    .unwrap_or_default(),
            },
            PassDescriptor {
                name: FreeFermionOraclePass::NAME,
                params_schema: serde_json::to_value(schemars::schema_for!(OracleParams))
                    .unwrap_or_default(),
            },
            PassDescriptor {
                name: EdOraclePass::NAME,
                params_schema: serde_json::to_value(schemars::schema_for!(EdOracleParams))
                    .unwrap_or_default(),
            },
            PassDescriptor {
                name: crate::sw_pass::SwExpandPass::NAME,
                params_schema: serde_json::to_value(schemars::schema_for!(
                    crate::sw_pass::SwExpandParams
                ))
                .unwrap_or_default(),
            },
            PassDescriptor {
                name: crate::sw_observables::SpinExchangePass::NAME,
                params_schema: serde_json::to_value(schemars::schema_for!(
                    crate::sw_observables::Params
                ))
                .unwrap_or_default(),
            },
            PassDescriptor {
                name: crate::sw_pass::SwSpectrumOraclePass::NAME,
                params_schema: serde_json::to_value(schemars::schema_for!(
                    crate::sw_pass::SwOracleParams
                ))
                .unwrap_or_default(),
            },
            PassDescriptor {
                name: GATE_UNCERTAINTY,
                params_schema: serde_json::to_value(schemars::schema_for!(UncertaintyGateParams))
                    .unwrap_or_default(),
            },
            PassDescriptor {
                name: GATE_FALLBACK,
                params_schema: serde_json::to_value(schemars::schema_for!(FallbackParams))
                    .unwrap_or_default(),
            },
        ]
    }

    /// Check one planned step against the registered passes: the pass must exist, every
    /// parameter must be one its schema declares, and the values must have the schema's
    /// types. This is the whole parameter space an action can reach.
    pub fn validate_step(&self, pass: &str, params: &serde_json::Value) -> Result<(), String> {
        let Some(descriptor) = self.available_passes().into_iter().find(|d| d.name == pass) else {
            return Err(format!("no pass named `{pass}`"));
        };
        let Some(given) = params.as_object() else {
            return Err(format!("the parameters of `{pass}` must be a JSON object"));
        };
        let known = descriptor.params_schema["properties"].as_object();
        for key in given.keys() {
            if !known.is_some_and(|k| k.contains_key(key)) {
                return Err(format!("`{pass}` has no parameter `{key}`"));
            }
        }
        let typed = match pass {
            "neural.evaluate" => {
                serde_json::from_value::<crate::neural::NeuralPlan>(params.clone()).map(drop)
            }
            "ibp.reduce" => serde_json::from_value::<crate::ibp::IbpPlan>(params.clone()).map(drop),
            "ibp.optimize" => {
                serde_json::from_value::<crate::ibp::IbpSearch>(params.clone()).map(drop)
            }
            #[cfg(feature = "mlir")]
            "aot.optimize" => {
                let params: crate::aot::NativeSchedule =
                    serde_json::from_value(params.clone()).map_err(|e| e.to_string())?;
                params.search.validate().map_err(|e| e.to_string())?;
                if params.kernels.is_empty() {
                    return Err("select at least one kernel".into());
                }
                Ok(())
            }
            crate::sw_observables::SpinExchangePass::NAME => {
                serde_json::from_value::<crate::sw_observables::Params>(params.clone()).map(drop)
            }
            PcutCoeffsPass::NAME => {
                serde_json::from_value::<PcutCoeffsParams>(params.clone()).map(drop)
            }
            ClusterEvalPass::NAME => {
                serde_json::from_value::<ClusterEvalParams>(params.clone()).map(drop)
            }
            DlogPadePass::NAME => {
                serde_json::from_value::<DlogPadeParams>(params.clone()).map(drop)
            }
            FreeFermionOraclePass::NAME => {
                serde_json::from_value::<OracleParams>(params.clone()).map(drop)
            }
            EdOraclePass::NAME => {
                serde_json::from_value::<EdOracleParams>(params.clone()).map(drop)
            }
            crate::sw_pass::SwExpandPass::NAME => {
                serde_json::from_value::<crate::sw_pass::SwExpandParams>(params.clone()).map(drop)
            }
            crate::sw_pass::SwSpectrumOraclePass::NAME => {
                serde_json::from_value::<crate::sw_pass::SwOracleParams>(params.clone()).map(drop)
            }
            GATE_UNCERTAINTY => {
                serde_json::from_value::<UncertaintyGateParams>(params.clone()).map(drop)
            }
            GATE_FALLBACK => serde_json::from_value::<FallbackParams>(params.clone()).map(drop),
            _ => Ok(()),
        };
        typed.map_err(|e| format!("parameters of `{pass}`: {e}"))
    }

    /// Run the executor of one node.
    fn run_node(
        &self,
        graph: &mut DeriveGraph,
        id: weyl_hir::NodeId,
        cx: &mut PassCx,
    ) -> PassOutcome {
        let node = &mut graph.nodes[id];
        node.state = NodeState::Running;
        fn parse_params<T: serde::de::DeserializeOwned>(
            node: &mut PassNode,
        ) -> Result<T, Box<Diagnostic>> {
            let raw = if node.params.is_null() {
                serde_json::Value::Object(serde_json::Map::new())
            } else {
                node.params.clone()
            };
            serde_json::from_value(raw).map_err(|e| {
                node.state = NodeState::Failed;
                Box::new(Diagnostic::error(
                    DiagCode::E0412,
                    format!("invalid parameters for pass `{}`: {e}", node.pass),
                ))
            })
        }
        match node.pass.as_str() {
            PcutCoeffsPass::NAME => {
                let params: PcutCoeffsParams = match parse_params(node) {
                    Ok(p) => p,
                    Err(diag) => return PassOutcome::Failed(*diag),
                };
                PcutCoeffsPass.run(node, cx, &params)
            }
            ClusterEvalPass::NAME => {
                let params: ClusterEvalParams = match parse_params(node) {
                    Ok(p) => p,
                    Err(diag) => return PassOutcome::Failed(*diag),
                };
                ClusterEvalPass.run(node, cx, &params)
            }
            DlogPadePass::NAME => {
                let params: DlogPadeParams = match parse_params(node) {
                    Ok(p) => p,
                    Err(diag) => return PassOutcome::Failed(*diag),
                };
                DlogPadePass.run(node, cx, &params)
            }
            FreeFermionOraclePass::NAME => {
                let params: OracleParams = match parse_params(node) {
                    Ok(p) => p,
                    Err(diag) => return PassOutcome::Failed(*diag),
                };
                FreeFermionOraclePass.run(node, cx, &params)
            }
            EdOraclePass::NAME => {
                let params: EdOracleParams = match parse_params(node) {
                    Ok(p) => p,
                    Err(diag) => return PassOutcome::Failed(*diag),
                };
                EdOraclePass.run(node, cx, &params)
            }
            crate::sw_pass::SwExpandPass::NAME => {
                let params: crate::sw_pass::SwExpandParams = match parse_params(node) {
                    Ok(p) => p,
                    Err(diag) => return PassOutcome::Failed(*diag),
                };
                crate::sw_pass::SwExpandPass.run(node, cx, &params)
            }
            crate::sw_observables::SpinExchangePass::NAME => {
                let params: crate::sw_observables::Params = match parse_params(node) {
                    Ok(p) => p,
                    Err(diag) => return PassOutcome::Failed(*diag),
                };
                crate::sw_observables::SpinExchangePass.run(node, cx, &params)
            }
            crate::sw_pass::SwSpectrumOraclePass::NAME => {
                let params: crate::sw_pass::SwOracleParams = match parse_params(node) {
                    Ok(p) => p,
                    Err(diag) => return PassOutcome::Failed(*diag),
                };
                crate::sw_pass::SwSpectrumOraclePass.run(node, cx, &params)
            }
            ORACLE_CHECK => {
                // A comparison against a reference no oracle of this build implements. It
                // is reported as undecided, never as passed.
                let reference = node.params["reference"].as_str().unwrap_or("").to_string();
                let target = node.params["target"].as_str().unwrap_or("").to_string();
                let reason = format!(
                    "no oracle for the reference `{reference}`; available: free fermions (exact, at vanishing κ) and exact diagonalization (finite size)"
                );
                cx.verdicts.push((
                    ORACLE_CHECK.to_string(),
                    Verdict::Inconclusive {
                        cause: weyl_oracle::InconclusiveCause::MissingInput,
                        reason: reason.clone(),
                    },
                ));
                node.state = NodeState::Done;
                let mut rec = TelemetryRecord::done(&cx.run_id, ORACLE_CHECK, &node.out_err, 0);
                rec.status = "inconclusive".to_string();
                rec.oracle = Some(OracleTelemetry {
                    kind: "none".to_string(),
                    verdict: "inconclusive".to_string(),
                    observable: target,
                    residual_slope: None,
                    expected_slope: None,
                    first_bad_order: None,
                    sectors: None,
                    precision: None,
                    size_l: None,
                    comparisons: None,
                    unreduced_control: None,
                    ed_work: None,
                    counterexample: None,
                });
                rec.hints.push(reason);
                PassOutcome::Done {
                    telemetry: Box::new(rec),
                }
            }
            other => {
                // No executor is registered for this pass: never report it as done.
                let other = other.to_string();
                node.state = NodeState::Pending;
                PassOutcome::NeedsMore {
                    hint: format!(
                        "no executor for pass `{other}` in this build; node `{}` left pending",
                        node.label
                    ),
                }
            }
        }
    }

    fn settle(
        &self,
        graph: &DeriveGraph,
        id: weyl_hir::NodeId,
        cx: &mut PassCx,
        outcome: PassOutcome,
    ) -> Result<(), Vec<Diagnostic>> {
        match outcome {
            PassOutcome::Done { telemetry } => cx.telemetry.push(*telemetry),
            PassOutcome::NeedsMore { hint } => {
                let node = &graph.nodes[id];
                let mut rec =
                    TelemetryRecord::done(&cx.run_id, node.pass.as_str(), &node.out_err, 0);
                rec.status = if node.state == NodeState::Done {
                    "inconclusive"
                } else {
                    "needs_more"
                }
                .into();
                rec.hints.push(hint);
                cx.telemetry.push(rec);
            }
            PassOutcome::Failed(diag) => return Err(vec![diag]),
        }
        Ok(())
    }

    /// Execute all pending nodes in `graph` sequentially in topological order; stop on failure.
    pub fn run_all(&self, graph: &mut DeriveGraph, cx: &mut PassCx) -> Result<(), Vec<Diagnostic>> {
        self.run_selected(graph, cx, &[])
    }
    pub fn run_selected(
        &self,
        graph: &mut DeriveGraph,
        cx: &mut PassCx,
        targets: &[String],
    ) -> Result<(), Vec<Diagnostic>> {
        let mut selected: Vec<_> = graph
            .nodes
            .iter()
            .filter(|(_, n)| {
                targets.is_empty()
                    || targets
                        .iter()
                        .any(|t| t == n.pass.as_str() || t == n.label.as_str())
            })
            .map(|(id, _)| id)
            .collect();
        let mut i = 0;
        while i < selected.len() {
            for &(from, to, _) in &graph.edges {
                if to == selected[i] && !selected.contains(&from) {
                    selected.push(from)
                }
            }
            i += 1;
        }
        let node_ids: Vec<_> = graph
            .nodes
            .iter()
            .map(|(id, _)| id)
            .filter(|id| selected.contains(id))
            .collect();
        for &id in &node_ids {
            if graph.nodes[id].state == NodeState::Done {
                continue;
            }
            match graph.nodes[id].pass.as_str() {
                "gate.truncation" => continue,
                GATE_UNCERTAINTY => self.run_uncertainty_gate(graph, id, &node_ids, cx)?,
                // A fallback runs only from its gate, which also settles its state.
                GATE_FALLBACK => {}
                _ => {
                    let outcome = self.run_node(graph, id, cx);
                    self.settle(graph, id, cx, outcome)?;
                }
            }
        }
        self.check_truncations(graph, cx, &node_ids);
        if let Some(first) = cx.telemetry.first_mut() {
            first
                .remarks
                .extend(cx.remarks.iter().map(|r| serde_json::json!(r)));
        }
        let mut verdicts = cx.verdicts.iter();
        for (i, r) in cx.telemetry.iter_mut().enumerate() {
            let verdict = if r.node.starts_with("oracle.") {
                verdicts.find(|(n, _)| n == &r.node).map(|(_, v)| v)
            } else {
                None
            };
            let (kind, summary) = match verdict {
                Some(Verdict::Inconclusive { cause, reason }) => (
                    serde_json::json!(cause).as_str().unwrap().to_owned(),
                    reason.clone(),
                ),
                _ if matches!(r.status.as_str(), "needs_more" | "inconclusive") => {
                    ("prerequisite".into(), r.hints.join("; "))
                }
                _ => continue,
            };
            let fact = match kind.as_str() {
                "expansion_order" => "Raise the expansion order to the comparison order",
                "manifold_dimension" => {
                    "Supply a smaller invariant manifold or a verified sector decomposition"
                }
                "symmetry_coverage" => {
                    "Supply a verified symmetry action covering the missing sectors"
                }
                "footprint_limit" => {
                    "Reduce the footprint count or certify the connected support bound"
                }
                "resource_limit" => "Increase the node budget or reduce its requested order",
                _ => summary.as_str(),
            }
            .to_string();
            r.obligations.push(weyl_mcp::CompilerObligation {
                id: format!("{}:{i}", cx.run_id),
                node: r.node.clone(),
                kind,
                summary,
                needed_fact: fact,
                suggested_tools: vec!["weyl.query".into(), "weyl.schedule.submit".into()],
            });
        }
        Ok(())
    }

    fn check_truncations(
        &self,
        graph: &mut DeriveGraph,
        cx: &mut PassCx,
        selected: &[weyl_hir::NodeId],
    ) {
        let gates: Vec<_> = graph
            .nodes
            .iter()
            .filter_map(|(id, node)| (node.pass == "gate.truncation").then_some(id))
            .collect();
        let requirements = cx.hir.items.iter().filter_map(|(_, item)| match item {
            Item::Require(req) => match &req.kind {
                weyl_hir::hir::RequireKind::Known { target, trunc } => Some((target, trunc)),
                _ => None,
            },
            _ => None,
        });
        for (id, (target, required)) in gates.into_iter().zip(requirements) {
            if !selected.contains(&id) {
                continue;
            }
            let actual = cx
                .series
                .iter()
                .find_map(|s| match &s.kernel {
                    TirKernel::SeriesTable { err, .. } if s.name == target.as_str() ||
                        matches!(&s.kind, SeriesKind::Hopping { dispersion, .. } if dispersion == target.as_str()) => {
                        Some(err.clone())
                    }
                    _ => None,
                })
                .or_else(|| {
                    graph.nodes.iter().find_map(|(_, node)| {
                        (node.label == *target
                            && matches!(node.pass.as_str(), "sw.expand" | "cluster.eval")
                            && node.state == NodeState::Done)
                            .then(|| node.out_err.clone())
                    })
                })
                .or_else(|| {
                    cx.hir
                        .types
                        .named_types
                        .get(target)
                        .filter(|t| t.err.is_exact())
                        .map(|t| t.err.clone())
                });
            let gate = &mut graph.nodes[id];
            let attained = actual
                .as_ref()
                .is_some_and(|err| err.epi.is_exact() && err.trunc.leq(required));
            let computed = actual
                .as_ref()
                .map_or_else(|| "unavailable".to_string(), |err| err.trunc.to_string());
            if let Some(err) = actual {
                gate.out_err = err;
            }
            gate.params["computed"] = serde_json::json!(computed);
            let mut rec = TelemetryRecord::done(&cx.run_id, "gate.truncation", &gate.out_err, 0);
            if attained {
                gate.state = NodeState::Done;
            } else {
                gate.state = NodeState::Pending;
                rec.status = "needs_more".into();
                rec.hints.push(format!(
                    "require {target} known to {required} (declared {}, computed {computed})",
                    gate.params["declared"].as_str().unwrap_or_default()
                ));
            }
            cx.telemetry.push(rec);
        }
    }

    /// A runtime threshold gate. It holds only on a certified error bound below the
    /// threshold; the spread of an approximant family is a diagnostic and never satisfies
    /// it, however small. When the gate does not hold, it is suspended and its `otherwise`
    /// fallback runs, after which the gate is evaluated again; without a fallback, or once
    /// the fallback's rounds are spent, it is a hard error.
    fn run_uncertainty_gate(
        &self,
        graph: &mut DeriveGraph,
        gate: weyl_hir::NodeId,
        order: &[weyl_hir::NodeId],
        cx: &mut PassCx,
    ) -> Result<(), Vec<Diagnostic>> {
        let t0 = Instant::now();
        let p: UncertaintyGateParams =
            serde_json::from_value(graph.nodes[gate].params.clone()).unwrap_or_default();
        let hard = |message: String| vec![Diagnostic::error(DiagCode::E0331, message)];
        let Some(threshold) = parse_threshold(&p.threshold) else {
            graph.nodes[gate].state = NodeState::Failed;
            return Err(hard(format!(
                "the threshold `{}` of `require uncertainty of {}` is not a number",
                p.threshold, p.target
            )));
        };
        let fallback = graph
            .edges
            .iter()
            .find(|(from, _, kind)| *from == gate && *kind == weyl_hir::ValueKind::Fallback)
            .map(|(_, to, _)| *to);
        let fp: FallbackParams = fallback
            .and_then(|f| serde_json::from_value(graph.nodes[f].params.clone()).ok())
            .unwrap_or_default();
        let mut rounds = 0u32;
        let mut history: Vec<String> = Vec::new();
        loop {
            let Some(evidence) = runtime_uncertainty(cx, &p.target) else {
                graph.nodes[gate].state = NodeState::Failed;
                return Err(hard(format!(
                    "`require uncertainty of {} < {}`: no estimate of `{}` was produced, so its uncertainty is unknown",
                    p.target, p.threshold, p.target
                )));
            };
            if let Some(obj) = graph.nodes[gate].params.as_object_mut() {
                let (bound, spread) = match &evidence {
                    UncertaintyEvidence::Certified { bound, .. } => (Some(*bound), None),
                    UncertaintyEvidence::SpreadOnly { spread, .. } => (None, Some(*spread)),
                    UncertaintyEvidence::Formal(_) => (None, None),
                };
                obj.insert("certified_bound".to_string(), serde_json::json!(bound));
                obj.insert("approximant_spread".to_string(), serde_json::json!(spread));
                obj.insert("fallback_rounds".to_string(), serde_json::json!(rounds));
            }
            let violated = match judge_uncertainty(&evidence, &p.target, &p.threshold, threshold) {
                Err((record, violated)) => {
                    history.push(record);
                    violated
                }
                Ok((measured, source)) => {
                    graph.nodes[gate].state = NodeState::Done;
                    if let Some(obj) = graph.nodes[gate].params.as_object_mut() {
                        obj.insert("measured".to_string(), serde_json::json!(measured));
                    }
                    let mut rec = TelemetryRecord::done(
                        &cx.run_id,
                        GATE_UNCERTAINTY,
                        &graph.nodes[gate].out_err,
                        t0.elapsed().as_millis() as u64,
                    );
                    rec.status = "pass".to_string();
                    rec.hints.push(format!(
                        "certified uncertainty of {} is {measured:.3e} < {threshold:.3e} ({source}) after {rounds} fallback round(s)",
                        p.target
                    ));
                    cx.telemetry.push(rec);
                    if let Some(f) = fallback {
                        graph.nodes[f].state = NodeState::Done;
                        let mut rec = TelemetryRecord::done(
                            &cx.run_id,
                            GATE_FALLBACK,
                            &graph.nodes[f].out_err,
                            0,
                        );
                        rec.status = if rounds == 0 { "not_needed" } else { "done" }.to_string();
                        cx.telemetry.push(rec);
                    }
                    return Ok(());
                }
            };
            let Some(f) = fallback else {
                graph.nodes[gate].state = NodeState::Failed;
                return Err(hard(violated));
            };
            if rounds >= fp.max_rounds {
                graph.nodes[gate].state = NodeState::Failed;
                graph.nodes[f].state = NodeState::Failed;
                return Err(vec![
                    Diagnostic::error(DiagCode::E0331, violated).with_note(format!(
                        "the fallback `{}` ran {rounds} time(s); measured: {}",
                        fp.action,
                        history.join(", ")
                    )),
                ]);
            }
            // Suspend the gate and run the fallback.
            graph.nodes[gate].state = NodeState::Pending;
            let mut rec =
                TelemetryRecord::done(&cx.run_id, GATE_UNCERTAINTY, &graph.nodes[gate].out_err, 0);
            rec.status = "suspended".to_string();
            rec.hints.push(violated.clone());
            cx.telemetry.push(rec);
            self.run_fallback(graph, gate, f, &fp, order, cx)
                .map_err(|mut diags| {
                    if let Some(d) = diags.first_mut() {
                        *d = d.clone().with_note(violated.clone());
                    }
                    diags
                })?;
            rounds += 1;
        }
    }

    /// One round of a gate's fallback. `expand to higher order` raises the order of every
    /// expansion by the fallback's step and reruns what was derived from them.
    fn run_fallback(
        &self,
        graph: &mut DeriveGraph,
        gate: weyl_hir::NodeId,
        fallback: weyl_hir::NodeId,
        fp: &FallbackParams,
        order: &[weyl_hir::NodeId],
        cx: &mut PassCx,
    ) -> Result<(), Vec<Diagnostic>> {
        let action = fp.action.to_lowercase();
        if !(action.contains("higher order") || action.contains("expand")) {
            graph.nodes[fallback].state = NodeState::Failed;
            return Err(vec![Diagnostic::error(
                DiagCode::E0331,
                format!(
                    "the fallback `{}` has no executor in this build (available: `expand to higher order`)",
                    fp.action
                ),
            )]);
        }
        graph.nodes[fallback].state = NodeState::Running;
        let before_gate: Vec<weyl_hir::NodeId> =
            order.iter().copied().take_while(|id| *id != gate).collect();
        let mut raised = Vec::new();
        for &id in &before_gate {
            let node = &mut graph.nodes[id];
            if node.pass != ClusterEvalPass::NAME {
                continue;
            }
            let current = node.params["order"]
                .as_u64()
                .or_else(|| node.params["requested_order"].as_u64());
            let Some(current) = current else {
                continue;
            };
            let limit = node.params["order_limit"]
                .as_u64()
                .unwrap_or(u64::from(u32::MAX));
            if current >= limit {
                continue;
            }
            let next = (current + u64::from(fp.step.max(1))).min(limit) as u32;
            // The Stage B tables are extended with the Stage A series: a fixed-point
            // estimate would otherwise be rederived from the same slice.
            let alt_next = node.params["alt_order"]
                .as_u64()
                .map(|alt| alt as u32 + fp.step.max(1));
            if let Some(obj) = node.params.as_object_mut() {
                obj.insert("order".to_string(), serde_json::json!(next));
                if let Some(alt) = alt_next {
                    obj.insert("alt_order".to_string(), serde_json::json!(alt));
                }
            }
            raised.push(next);
        }
        if raised.is_empty() {
            graph.nodes[fallback].state = NodeState::Failed;
            return Err(vec![Diagnostic::error(
                DiagCode::E0331,
                format!("the fallback `{}` found no expansion to extend", fp.action),
            )]);
        }
        // Everything derived so far is rederived from the longer series.
        cx.series.clear();
        cx.tir_kernels.clear();
        cx.estimates.clear();
        cx.critical.clear();
        cx.verdicts.clear();
        for &id in &before_gate {
            let pass = graph.nodes[id].pass.clone();
            if matches!(
                pass.as_str(),
                GATE_UNCERTAINTY | GATE_FALLBACK | "gate.truncation"
            ) {
                continue;
            }
            let outcome = self.run_node(graph, id, cx);
            self.settle(graph, id, cx, outcome)?;
        }
        let mut rec =
            TelemetryRecord::done(&cx.run_id, GATE_FALLBACK, &graph.nodes[fallback].out_err, 0);
        rec.status = "ran".to_string();
        rec.hints.push(format!(
            "`{}`: expansions extended to order {raised:?}",
            fp.action
        ));
        cx.telemetry.push(rec);
        graph.nodes[fallback].state = NodeState::Pending;
        Ok(())
    }
}
