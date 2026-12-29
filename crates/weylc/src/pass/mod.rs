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
    /// Equal-time response of a finite cluster at a specified multiple of π.
    StaticStructureFactor { phase_pi: u8 },
    /// Real scalar series combined in a definition. The coefficients and source
    /// names identify the full input set even across multiple expansions.
    Combination {
        inputs: BTreeMap<String, Rational>,
        dimension: SeriesDimension,
    },
    /// A vacuum-energy density `(⟨vac|H_eff|vac⟩ − E_ref)/L`.
    VacuumDensity {
        density: Option<String>,
        reference_shift: Rational,
    },
    /// The endpoint energy `e_end` of an open chain of symbolic length `L`
    /// (`E₀(L) = L·e₀ + e_end`).
    EndpointEnergy { density: Option<String> },
    /// The real or the imaginary part of the hopping amplitude `t_δ` of a one-particle
    /// dispersion `ω(k) = Σ_δ t_δ e^{−ik·δ}`, where `t_δ` moves the particle by `δ`.
    Hopping {
        dispersion: String,
        delta: i32,
        /// Displacement across the rows of a lattice that is periodic in both directions.
        #[serde(skip_serializing_if = "is_zero")]
        row: i32,
        #[serde(skip_serializing_if = "is_false")]
        imaginary: bool,
    },
    /// Real hopping from basis vertex 0 to 1. Include both δ and −δ;
    /// the reverse block is its Hermitian conjugate.
    InterbandHopping { dispersion: String, delta: [i32; 2] },
    /// Directed matrix element. Both directions are emitted, including
    /// diagonal translations. An absent coefficient is exactly zero.
    MatrixHopping {
        dispersion: String,
        delta: [i32; 2],
        basis: [usize; 2],
        dim: usize,
        imaginary: bool,
    },
    /// A one-particle dispersion at momentum `0` or `π`.
    DispersionPoint {
        dispersion: String,
        momentum: String,
    },
    /// The real or the imaginary part of the coefficient `w_Δ` of a one-particle weight
    /// `Σ_Δ w_Δ e^{−ik·Δ}`.
    Weight {
        weight: String,
        delta: i32,
        #[serde(skip_serializing_if = "is_zero")]
        row: i32,
        #[serde(skip_serializing_if = "is_false")]
        imaginary: bool,
    },
    /// The real or the imaginary part of a one-particle weight at momentum `0` or `π`.
    WeightPoint {
        weight: String,
        momentum: String,
        #[serde(skip_serializing_if = "is_false")]
        imaginary: bool,
    },
}

pub use weyl_types::QuantityDim as SeriesDimension;
impl SeriesKind {
    pub(crate) fn dimension(&self) -> SeriesDimension {
        match self {
            Self::Combination { dimension, .. } => *dimension,
            Self::VacuumDensity { .. } => SeriesDimension::EnergyPerCell,
            Self::EndpointEnergy { .. }
            | Self::DispersionPoint { .. }
            | Self::InterbandHopping { .. }
            | Self::MatrixHopping { .. }
            | Self::Hopping { .. } => SeriesDimension::Energy,
            Self::StaticStructureFactor { .. } | Self::Weight { .. } | Self::WeightPoint { .. } => {
                SeriesDimension::Dimensionless
            }
        }
    }
}

fn is_false(b: &bool) -> bool {
    !*b
}

fn is_zero(n: &i32) -> bool {
    *n == 0
}

/// One displacement of every pair `±δ`, which carry the same amplitude.
pub(crate) fn forward(d: &weyl_series::cluster::Shift) -> bool {
    d[1] > 0 || (d[1] == 0 && d[0] >= 0)
}

/// The index of `t_δ` in a series name: the cells along a strip or a chain, and both
/// components where particles also move across rows.
pub(crate) fn shift_index(d: weyl_series::cluster::Shift, planar: bool) -> String {
    if planar {
        format!("{},{}", d[0], d[1])
    } else {
        d[0].to_string()
    }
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

impl NamedSeries {
    pub(crate) fn mark_coverage(&mut self, verified: Option<u32>) {
        let last = match &self.kernel {
            TirKernel::SeriesTable { coeffs, .. } => coeffs.len().saturating_sub(1) as u32,
            TirKernel::MultiSeriesTable { err, .. } => match total_order(&err.trunc) {
                Some((_, k)) => k,
                None => return,
            },
            _ => return,
        };
        self.coefficient_coverage = weyl_oracle::protocol::order_coverage(
            verified.unwrap_or(last),
            Some(last),
            if verified.is_some() {
                weyl_oracle::protocol::RayStatus::Pass
            } else {
                weyl_oracle::protocol::RayStatus::Inconclusive
            },
            None,
        );
        for interval in &mut self.coefficient_coverage {
            interval.truncated_at = last;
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
    pub coefficient_coverage: Vec<weyl_oracle::protocol::OrderCoverage>,
    pub name: String,
    /// The expansion or linear definition that produced the series.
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
    /// The variable of the extrapolated series and its first unknown order.
    pub input: (String, u32),
    pub err: Err,
    /// An error bound justified independently of the approximant family. Only this can
    /// satisfy `require uncertainty of T < ε`.
    pub certified_bound: Option<CertifiedBound>,
}

impl Estimate {
    /// Even a single Padé approximant is an extrapolation. A scalar
    /// evaluated directly has no approximants, regardless of its value.
    pub fn extrapolated(&self) -> bool {
        self.family_size != 0
    }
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
    pub(crate) publications: Publications,
    derived_expansions: BTreeSet<SmolStr>,
    pub remarks: Vec<weyl_egraph::RewriteRemark>,
    tables: PcutTableCache,
    prefixes: ClusterPrefixes,
    ed_energies: weyl_oracle::protocol::EdEnergyCache,
    ed_controls: Vec<CachedControl>,
    pub run_id: String,
    pub hir: HirModule,
    pub elaboration: weyl_hir::ElaborationArtifacts,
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
    pub effective: Vec<weyl_hir::sir::SwEffective>,
    pub spin_manifolds: BTreeMap<SmolStr, weyl_series::spin_manifold::Manifold>,
    pub spin_exchange: BTreeMap<SmolStr, crate::sw_exchange::Exchange>,
    /// The finite clusters behind each lattice expansion of `sw.expand`, as model and
    /// expansion, keyed by the name of the effective Hamiltonian.
    pub sw_clusters:
        BTreeMap<SmolStr, Vec<(weyl_hir::FermiSwModel, weyl_hir::EffectiveHamiltonian)>>,
    pub symbolic_observables: BTreeMap<String, weyl_hir::sir::Symbolic<weyl_canonical::SymRatFunc>>,
    pub(crate) spin_waves: BTreeMap<String, crate::sw_observables::wave::Wave>,
    pub mapping_errors: BTreeMap<String, weyl_types::Err>,
    pub observables: BTreeMap<String, Rational>,
    pub spectral_errors: Vec<weyl_oracle::sw::SpectralError>,
    /// The directory data sets are read from: that of the source, when it is a file.
    pub data_root: Option<std::path::PathBuf>,
    /// Workspace-bundled data files keyed by normalized relative path, used when data
    /// sets are supplied inline with a session without reading the filesystem.
    pub data_files: BTreeMap<String, Vec<u8>>,
    pub data_comparisons: Vec<crate::data_compare::DataComparison>,
    pub inferences: Vec<crate::data_compare::Inference>,
    pub model_comparisons: Vec<crate::data_compare::ModelComparison>,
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
            .map(|e| {
                let model = weyl_hir::lower_sir_for_expand(&hir, &e.name);
                (e.name.clone(), optimize(&e.name, model))
            })
            .collect();
        Self {
            publications: Default::default(),
            derived_expansions: Default::default(),
            tables: Default::default(),
            remarks,
            prefixes: Default::default(),
            ed_energies: Default::default(),
            ed_controls: Vec::new(),
            run_id: "r-000001".to_string(),
            hir,
            elaboration: Default::default(),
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
            spin_manifolds: BTreeMap::new(),
            spin_exchange: BTreeMap::new(),
            sw_clusters: BTreeMap::new(),
            symbolic_observables: BTreeMap::new(),
            spin_waves: BTreeMap::new(),
            mapping_errors: BTreeMap::new(),
            observables: BTreeMap::new(),
            spectral_errors: Vec::new(),
            data_root: None,
            data_files: BTreeMap::new(),
            data_comparisons: Vec::new(),
            inferences: Vec::new(),
            model_comparisons: Vec::new(),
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

mod cluster;
mod combine;
mod double;
mod oracle;
mod pade;
mod pcut;
mod scheduler;

pub use cluster::{ClusterEvalParams, ClusterEvalPass, ShardParam, coefficient_cache_dir};
use cluster::{expansion_roles, pcut_failure, total_order};
pub(crate) use oracle::comparison_verdict;
pub use oracle::{EdOracleParams, EdOraclePass, FreeFermionOraclePass, OracleParams, named_loop};
pub use pade::{DlogPadeParams, DlogPadePass};
pub use pcut::{PcutCoeffsParams, PcutCoeffsPass, sir_delta_q};
pub(crate) use scheduler::Publications;
pub use scheduler::{
    DeclaredParams, FallbackParams, GATE_FALLBACK, GATE_UNCERTAINTY, HeuristicScheduler,
    ORACLE_CHECK, PassDescriptor, UncertaintyGateParams,
};
