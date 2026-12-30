//! Independent verification oracle (`weyl-oracle`).
//!
//! Strictly isolated from `weyl-cas` and `weyl-series` (enforced by `xtask check-layers`).
//! Produces direct pass/fail/inconclusive verdicts without certificates and never modifies
//! upstream values or error grades.

pub mod ed;
pub mod export;
pub mod micro;
pub mod protocol;
pub mod quantum_double;
pub mod sw;

/// Double-double arithmetic.
pub use weyl_num::dd;
pub use weyl_types::verdict::{
    CounterexampleSummary, FailureKind, InconclusiveCause, VerdictOutcome, VerificationRecord,
    VerificationStatus, VerifierKind,
};

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};
use smol_str::SmolStr;
use weyl_canonical::{PauliAxis, PauliWord};
use weyl_num::Rational;
use weyl_sir::{FermiSwModel, FermiTerm, Lattice, SirModel, SpinPower};
use weyl_syntax::{DiagCode, Diagnostic};
use weyl_tir::{ApproxF64, BasisKind, PauliTerm, Precision, SectorBasis, SparseEntries, TirKernel};

/// One sample point on a ray where the ED residual exceeded expectation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RayPointWitness {
    pub t: f64,
    pub residual: f64,
    pub numerical_error: f64,
}

/// Concrete original-space witness returned when an oracle rejects a derivation (CEGAR feedback).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OracleCounterexample {
    /// Exact rational coefficient mismatch against a closed-form reference (e.g. free fermions).
    CoefficientMismatch {
        observable: String,
        order: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        delta: Option<i32>,
        got: String,
        expected: String,
        difference: String,
    },
    /// Finite-size ED residual mismatch along a parameter ray.
    RayResidual {
        observable: String,
        ray: Vec<String>,
        size_l: u32,
        height_w: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fit_window: Option<(f64, f64)>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fitted_slope: Option<f64>,
        expected_slope: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        first_bad_order: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        worst_point: Option<RayPointWitness>,
    },
    /// Schrieffer–Wolff block-diagonality or symmetry-sector violation on a Fock-space block.
    SwBlockViolation {
        violation: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        monomial: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        order: Option<u32>,
        block_dim: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        state_bits: Option<String>,
        prime: u64,
    },
    /// Schrieffer–Wolff isospectral trace mismatch `Tr(w·H^k) != Tr(w·H_eff^k) (mod p)`.
    SwTraceMismatch {
        weight_word: String,
        power: u32,
        order: u32,
        block_dim: usize,
        ray: Vec<u64>,
        prime: u64,
        bare_trace_mod_p: u64,
        dressed_trace_mod_p: u64,
    },
}

impl OracleCounterexample {
    pub fn to_summary(&self) -> CounterexampleSummary {
        match self {
            Self::CoefficientMismatch {
                observable,
                order,
                delta,
                got,
                expected,
                difference,
            } => CounterexampleSummary::CoefficientMismatch {
                observable: observable.clone(),
                order: *order,
                delta: *delta,
                got: got.clone(),
                expected: expected.clone(),
                difference: difference.clone(),
            },
            Self::RayResidual {
                observable,
                ray,
                size_l,
                height_w,
                fitted_slope,
                expected_slope,
                first_bad_order,
                ..
            } => CounterexampleSummary::RayResidual {
                observable: observable.clone(),
                ray: ray.clone(),
                size_l: *size_l,
                height_w: *height_w,
                fitted_slope: *fitted_slope,
                expected_slope: *expected_slope,
                first_bad_order: *first_bad_order,
            },
            Self::SwBlockViolation {
                violation,
                monomial,
                order,
                block_dim,
                state_bits,
                prime,
            } => CounterexampleSummary::SwBlockViolation {
                violation: violation.clone(),
                monomial: monomial.clone(),
                order: *order,
                block_dim: *block_dim,
                state_bits: state_bits.clone(),
                prime: *prime,
            },
            Self::SwTraceMismatch {
                weight_word,
                power,
                order,
                block_dim,
                ray,
                prime,
                bare_trace_mod_p,
                dressed_trace_mod_p,
            } => CounterexampleSummary::SwTraceMismatch {
                weight_word: weight_word.clone(),
                power: *power,
                order: *order,
                block_dim: *block_dim,
                ray: ray.clone(),
                prime: *prime,
                bare_trace_mod_p: *bare_trace_mod_p,
                dressed_trace_mod_p: *dressed_trace_mod_p,
            },
        }
    }
}

/// Structured diagnostic returned on [`Verdict::Fail`] (also fed to LLM telemetry).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OracleDiag {
    #[serde(default)]
    pub kind: FailureKind,
    pub oracle: String,
    pub observable: String,
    pub message: String,
    pub residual_slope: Option<f64>,
    pub expected_slope: Option<f64>,
    pub first_bad_order: Option<u32>,
    pub precision: Precision,
    pub hints: Vec<String>,
    /// Concrete original-space counterexample witness for CEGAR / proposer feedback.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counterexample: Option<Box<OracleCounterexample>>,
}

impl OracleDiag {
    pub fn to_compiler_diagnostic(&self) -> Diagnostic {
        let mut d = Diagnostic::error(
            DiagCode::E0330,
            format!(
                "oracle `{}` rejected `{}`: {}",
                self.oracle, self.observable, self.message
            ),
        );
        if let Some(order) = self.first_bad_order {
            d = d.with_note(format!(
                "first mismatch detected at perturbative order {order}"
            ));
        }
        for h in &self.hints {
            d = d.with_note(h.clone());
        }
        d
    }
}

/// Direct oracle judgment (no attached certificates).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Verdict {
    Pass,
    Fail(OracleDiag),
    Inconclusive {
        cause: InconclusiveCause,
        reason: String,
    },
}

impl Verdict {
    pub fn is_pass(&self) -> bool {
        matches!(self, Self::Pass)
    }

    pub fn to_record(
        &self,
        subject: impl Into<String>,
        verifier: VerifierKind,
        oracle_name: impl Into<String>,
    ) -> VerificationRecord {
        let outcome = match self {
            Self::Pass => VerdictOutcome::Pass,
            Self::Fail(d) => VerdictOutcome::Fail {
                kind: d.kind,
                message: d.message.clone(),
                first_bad_order: d.first_bad_order,
                hints: d.hints.clone(),
                counterexample: d
                    .counterexample
                    .as_ref()
                    .map(|ce| Box::new(ce.to_summary())),
            },
            Self::Inconclusive { cause, reason } => VerdictOutcome::Inconclusive {
                cause: *cause,
                reason: reason.clone(),
            },
        };
        VerificationRecord {
            subject: subject.into(),
            verifier,
            oracle_name: oracle_name.into(),
            outcome,
            coverage: None,
            certified_bound: None,
            notes: Vec::new(),
        }
    }
}

/// Execution budget passed to an [`Oracle`].
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Budget {
    pub max_wall_ms: u64,
    pub max_mem_bytes: u64,
    pub seed: u64,
    /// Optional absolute wall-clock deadline (not serialized).
    #[serde(skip)]
    pub deadline: Option<std::time::Instant>,
    /// Optional upper bound on perturbative order verified by an oracle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_order: Option<u32>,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            max_wall_ms: 30_000,
            max_mem_bytes: 1024 * 1024 * 1024,
            seed: 0x5745_594C, // "WEYL"
            deadline: None,
            max_order: None,
        }
    }
}

/// Verification claim submitted to an [`Oracle`].
#[derive(Debug, Clone)]
pub enum Claim {
    /// Stage A exact rational check against the closed-form 1D TFIM free-fermion solution.
    FreeFermionGroundEnergy {
        reference_shift: Rational,
        observable: String,
        series: TirKernel,
    },
    /// Stage A exact rational check of one hopping amplitude `t_δ` of the one-particle
    /// dispersion against the Fourier coefficients of `ω(k) = 2√(1 + x² − 2x cos k)`.
    FreeFermionHopping {
        observable: String,
        delta: i32,
        series: TirKernel,
    },
    ExactDiagonalization(Box<protocol::EdClaim>),
}

/// Independent oracle interface.
pub trait Oracle {
    fn name(&self) -> &'static str;
    fn applicable(&self, claim: &Claim) -> bool;
    fn check(&self, claim: &Claim, budget: &Budget) -> Verdict;
}

/// Exact rational free-fermion oracle for Stage A ($\kappa_1 = \kappa_2 = 0$).
///
/// Compares ground-state energy density $e_0(x) = -\frac{1}{2\pi}\int_0^{2\pi}\sqrt{1+x^2-2x\cos k}\,dk$
/// term-by-term with zero tolerance against the exact rational Taylor series:
/// $$e_0(x) = -\sum_{m=0}^{\infty} \binom{1/2}{m}^2 x^{2m} = -1 - \frac{1}{4}x^2 - \frac{1}{64}x^4 - \frac{1}{256}x^6 - \cdots$$
#[derive(Debug, Default, Copy, Clone)]
pub struct FreeFermionOracle;

impl FreeFermionOracle {
    /// Exact rational coefficient of $x^k$ in $e_0(x)$.
    pub fn exact_e0_coeff(order: u32) -> Rational {
        if order % 2 == 1 {
            return Rational::zero();
        }
        let m = order / 2;
        // Compute binomial(1/2, m) = prod_{j=0}^{m-1} (1/2 - j) / (j + 1)
        let mut binom = Rational::one();
        let half = Rational::new_i64(1, 2).unwrap();
        for j in 0..m {
            let num = half.clone() - Rational::from_i64(j as i64);
            let den = Rational::from_i64((j + 1) as i64);
            binom = binom * (num / den);
        }
        -(binom.clone() * binom)
    }

    /// `(−1)^a · binom(1/2, a)`: the coefficient of `z^a` in `√(1 − z)`.
    fn sqrt_one_minus_coeff(a: u32) -> Rational {
        let half = Rational::new_i64(1, 2).unwrap();
        let mut c = Rational::one();
        for j in 0..a {
            let num = Rational::from_i64(j as i64) - half.clone();
            c = c * (num / Rational::from_i64((j + 1) as i64));
        }
        c
    }

    /// Exact rational coefficient of `x^order` in the hopping amplitude `t_δ`, the Fourier
    /// coefficient of `ω(k) = 2√(1 + x² − 2x cos k) = 2 |1 − x e^{ik}|`:
    /// `t_δ = 2 Σ_{a−b=δ} c_a c_b x^{a+b}` with `c_a` the coefficients of `√(1 − z)`.
    pub fn exact_hopping_coeff(delta: i32, order: u32) -> Rational {
        let d = delta.unsigned_abs();
        if d > order || (order - d) % 2 == 1 {
            return Rational::zero();
        }
        let a = (order + d) / 2;
        let b = (order - d) / 2;
        Rational::from_i64(2) * Self::sqrt_one_minus_coeff(a) * Self::sqrt_one_minus_coeff(b)
    }

    /// Exact rational coefficient of `x^order` in the gap `ω(0) = 2 (1 − x)`.
    pub fn exact_gap_coeff(order: u32) -> Rational {
        match order {
            0 => Rational::from_i64(2),
            1 => Rational::from_i64(-2),
            _ => Rational::zero(),
        }
    }
}

impl Oracle for FreeFermionOracle {
    fn name(&self) -> &'static str {
        "oracle.free_fermion"
    }

    fn applicable(&self, claim: &Claim) -> bool {
        matches!(
            claim,
            Claim::FreeFermionGroundEnergy { .. } | Claim::FreeFermionHopping { .. }
        )
    }

    fn check(&self, claim: &Claim, budget: &Budget) -> Verdict {
        let t0 = std::time::Instant::now();
        let deadline_exceeded = || {
            budget.max_wall_ms == 0
                || budget
                    .deadline
                    .is_some_and(|d| std::time::Instant::now() >= d)
                || t0.elapsed().as_millis() as u64 > budget.max_wall_ms
        };
        if deadline_exceeded() {
            return Verdict::Inconclusive {
                cause: crate::InconclusiveCause::ResourceLimit,
                reason: "free-fermion oracle budget deadline exceeded".to_string(),
            };
        }
        type Exact = Box<dyn Fn(u32) -> Rational>;
        let (observable, delta, series, exact): (&String, Option<i32>, &TirKernel, Exact) =
            match claim {
                Claim::FreeFermionGroundEnergy {
                    observable,
                    series,
                    reference_shift,
                } => {
                    let shift = reference_shift.clone();
                    (
                        observable,
                        None,
                        series,
                        Box::new(move |k| {
                            let value = Self::exact_e0_coeff(k);
                            if k == 0 { value + shift.clone() } else { value }
                        }),
                    )
                }
                Claim::FreeFermionHopping {
                    observable,
                    delta,
                    series,
                } => {
                    let delta = *delta;
                    (
                        observable,
                        Some(delta),
                        series,
                        Box::new(move |k| Self::exact_hopping_coeff(delta, k)),
                    )
                }
                Claim::ExactDiagonalization { .. } => {
                    return Verdict::Inconclusive {
                        cause: crate::InconclusiveCause::Unsupported,
                        reason: "claim is not a free-fermion comparison".to_string(),
                    };
                }
            };
        let TirKernel::SeriesTable { coeffs, .. } = series else {
            return Verdict::Inconclusive {
                cause: crate::InconclusiveCause::Unsupported,
                reason: "expected TirKernel::SeriesTable".to_string(),
            };
        };
        if coeffs.is_empty() {
            return Verdict::Inconclusive {
                cause: crate::InconclusiveCause::Unsupported,
                reason: "the series has no coefficients to compare".to_string(),
            };
        }
        for (order, got) in coeffs.iter().enumerate() {
            if deadline_exceeded() {
                return Verdict::Inconclusive {
                    cause: crate::InconclusiveCause::ResourceLimit,
                    reason: format!(
                        "free-fermion oracle budget deadline exceeded before order {order}"
                    ),
                };
            }
            if let Some(max_order) = budget.max_order
                && (order as u32) > max_order
            {
                return Verdict::Inconclusive {
                    cause: crate::InconclusiveCause::ResourceLimit,
                    reason: format!(
                        "series order {} exceeds oracle max_order budget {max_order}",
                        coeffs.len().saturating_sub(1)
                    ),
                };
            }
            let expected = exact(order as u32);
            if *got != expected {
                let diff = got.clone() - expected.clone();
                return Verdict::Fail(OracleDiag {
                    kind: FailureKind::DerivationRefuted,
                    oracle: self.name().to_string(),
                    observable: observable.clone(),
                    message: format!(
                        "coefficient mismatch at order {order}: got {got}, expected {expected}"
                    ),
                    residual_slope: None,
                    expected_slope: None,
                    first_bad_order: Some(order as u32),
                    precision: Precision::F64,
                    hints: vec![format!(
                        "verify linked-cluster contributions entering at order {order}"
                    )],
                    counterexample: Some(Box::new(OracleCounterexample::CoefficientMismatch {
                        observable: observable.clone(),
                        order: order as u32,
                        delta,
                        got: got.to_string(),
                        expected: expected.to_string(),
                        difference: diff.to_string(),
                    })),
                });
            }
        }
        Verdict::Pass
    }
}

/// Typed error returned by [`EdOracle::build_cluster_sparse_kernel`] and its variants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SparseKernelError {
    /// An active orthonormal boson or spin ladder factor is irrational (`√radicand`).
    IrrationalLadderFactor { radicand: String },
    /// A boson mode has no positive occupation cutoff on either the model or the request.
    UnboundedBosonMode { mode: String },
    /// The Hamiltonian couples states inside the requested fixed fermion-number sector
    /// to states outside it.
    ParticleNumberNotConserved { particles: usize },
    /// Requested numerical precision is incompatible with the sparse kernel build mode.
    InvalidPrecision(String),
    /// Qudit-in-qubit physical encoding metadata is malformed.
    InvalidPhysicalLayout(String),
    /// Any other invalid model, parameter assignment, support, overflow, or dimension-limit error.
    InvalidInput(String),
}

impl std::fmt::Display for SparseKernelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::IrrationalLadderFactor { radicand } => write!(
                f,
                "irrational ladder factor √({radicand}): exact SparseMatrix requires rational elements; use build_cluster_sparse_kernel_approx for f64"
            ),
            Self::UnboundedBosonMode { mode } => write!(
                f,
                "boson mode `{mode}` is untruncated; specify a positive max_boson_occ cutoff"
            ),
            Self::ParticleNumberNotConserved { particles } => write!(
                f,
                "Hamiltonian does not conserve fermion particle number; cannot restrict to fixed particle sector {particles}"
            ),
            Self::InvalidPrecision(msg)
            | Self::InvalidPhysicalLayout(msg)
            | Self::InvalidInput(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for SparseKernelError {}

/// Resolve per-mode boson occupation cutoffs shared by sparse TIR builders and external SW ED export.
pub(crate) fn resolve_boson_cutoffs(
    model: &FermiSwModel,
    max_boson_occ: u32,
) -> Result<Vec<u16>, SparseKernelError> {
    let req_cap = u16::try_from(max_boson_occ).map_err(|_| {
        SparseKernelError::InvalidInput(format!("max_boson_occ {max_boson_occ} exceeds u16::MAX"))
    })?;
    let mut bose_caps: Vec<u16> = Vec::with_capacity(model.bose_modes.len());
    for (m, mode_name) in model.bose_modes.iter().enumerate() {
        let model_cap = model.bose_max_occ.get(m).copied().unwrap_or(0);
        let cap = match (model_cap, req_cap) {
            (0, 0) => {
                return Err(SparseKernelError::UnboundedBosonMode {
                    mode: mode_name.to_string(),
                });
            }
            (0, r) => r,
            (mc, 0) => mc,
            (mc, r) => mc.min(r),
        };
        bose_caps.push(cap);
    }
    Ok(bose_caps)
}

/// The exact-diagonalization oracle.
///
/// It lowers the microscopic Hamiltonian from the HIR itself, reduces it with its own
/// stabilizer algebra ([`micro`]), diagonalizes the vacuum and one-particle sectors
/// ([`ed`]) and compares residual slopes along rays ([`protocol`]).
#[derive(Debug, Default, Copy, Clone)]
pub struct EdOracle;

impl EdOracle {
    /// The microscopic Hamiltonian on an `l × w` cylinder at the rational point `at`, as a
    /// matrix-free `MatVec` kernel over the full computational basis. This is the
    /// unreduced control and is confined to small sizes (`N ≤ 24`).
    pub fn build_microscopic_matvec(
        sir: &SirModel,
        lattice: &Lattice,
        l: u32,
        w: u32,
        at: &BTreeMap<SmolStr, Rational>,
        precision: Precision,
    ) -> Result<TirKernel, String> {
        let model = micro::MicroModel::place(sir, lattice, l as i32, w as i32)?;
        if model.n_qubits > 24 {
            return Err(format!(
                "{} qubits: the unreduced basis is limited to 24",
                model.n_qubits
            ));
        }
        let mut terms = Vec::new();
        for t in &model.terms {
            let coeff = micro::eval_poly(&t.coeff, at)?;
            if coeff.is_zero() {
                continue;
            }
            let factors = (0..model.n_qubits as u32).filter_map(|q| {
                match (t.x >> q & 1 == 1, t.z >> q & 1 == 1) {
                    (true, false) => Some((q, PauliAxis::X)),
                    (false, true) => Some((q, PauliAxis::Z)),
                    (true, true) => Some((q, PauliAxis::Y)),
                    (false, false) => None,
                }
            });
            let (phase, word) = PauliWord::from_factors(factors);
            terms.push(PauliTerm { coeff, phase, word });
        }
        Ok(TirKernel::MatVec {
            basis: SectorBasis::full(model.n_qubits as u32),
            terms,
            precision,
        })
    }

    /// Build a strictly exact-rational finite-cluster [`TirKernel::SparseMatrix`] for
    /// `model` at parameter assignment `point` in the orthonormal Fock/spin/boson basis
    /// (truncating boson occupations at `max_boson_occ`).
    ///
    /// Fails if any active orthonormal ladder factor is irrational; use
    /// [`Self::build_cluster_sparse_kernel_approx`] when `f64`-rounded entries are intended.
    pub fn build_cluster_sparse_kernel(
        model: &FermiSwModel,
        point: &BTreeMap<SmolStr, Rational>,
        max_boson_occ: u32,
        precision: Precision,
    ) -> Result<TirKernel, SparseKernelError> {
        Self::build_cluster_sparse_kernel_in_sector(model, point, max_boson_occ, None, precision)
    }

    /// Build a strictly exact-rational finite-cluster [`TirKernel::SparseMatrix`], optionally
    /// restricted to a fixed fermion particle-number sector `particles`.
    pub fn build_cluster_sparse_kernel_in_sector(
        model: &FermiSwModel,
        point: &BTreeMap<SmolStr, Rational>,
        max_boson_occ: u32,
        particles: Option<usize>,
        precision: Precision,
    ) -> Result<TirKernel, SparseKernelError> {
        Self::build_cluster_sparse_kernel_impl(
            model,
            point,
            max_boson_occ,
            particles,
            precision,
            SparseBuildMode::Exact,
        )
    }

    /// Build an explicitly approximate (`f64`) finite-cluster [`TirKernel::SparseMatrix`]
    /// for `model` at parameter assignment `point` (allowing irrational orthonormal boson/spin
    /// ladder factors). Rejects [`Precision::DoubleDouble`].
    pub fn build_cluster_sparse_kernel_approx(
        model: &FermiSwModel,
        point: &BTreeMap<SmolStr, Rational>,
        max_boson_occ: u32,
        precision: Precision,
    ) -> Result<TirKernel, SparseKernelError> {
        Self::build_cluster_sparse_kernel_approx_in_sector(
            model,
            point,
            max_boson_occ,
            None,
            precision,
        )
    }

    /// Build an explicitly approximate (`f64`) finite-cluster [`TirKernel::SparseMatrix`],
    /// optionally restricted to a fixed fermion particle-number sector `particles`.
    pub fn build_cluster_sparse_kernel_approx_in_sector(
        model: &FermiSwModel,
        point: &BTreeMap<SmolStr, Rational>,
        max_boson_occ: u32,
        particles: Option<usize>,
        precision: Precision,
    ) -> Result<TirKernel, SparseKernelError> {
        Self::build_cluster_sparse_kernel_impl(
            model,
            point,
            max_boson_occ,
            particles,
            precision,
            SparseBuildMode::ApproxF64,
        )
    }

    fn build_cluster_sparse_kernel_impl(
        model: &FermiSwModel,
        point: &BTreeMap<SmolStr, Rational>,
        max_boson_occ: u32,
        particles: Option<usize>,
        precision: Precision,
        mode: SparseBuildMode,
    ) -> Result<TirKernel, SparseKernelError> {
        if mode == SparseBuildMode::ApproxF64 && precision == Precision::DoubleDouble {
            return Err(SparseKernelError::InvalidPrecision(
                "approximate f64 sparse kernel does not support Precision::DoubleDouble".into(),
            ));
        }
        if model.modes.len() >= 64 {
            return Err(SparseKernelError::InvalidInput(format!(
                "{} fermion modes exceed the 63-mode sparse cluster limit",
                model.modes.len()
            )));
        }
        if let Some(p) = particles
            && (model.modes.is_empty() || p > model.modes.len())
        {
            return Err(SparseKernelError::InvalidInput(format!(
                "invalid particle sector {p} for model with {} fermion modes",
                model.modes.len()
            )));
        }

        // Collect all weighted bare Hamiltonian terms H(point) = H₀ + Σ x_j V_j + Σ x^e V_e.
        let mut weighted_terms: Vec<(Rational, &[FermiTerm])> = Vec::new();
        weighted_terms.push((Rational::one(), model.h0.as_slice()));
        let mut param_values = Vec::with_capacity(model.perturbations.len());
        for (var, terms) in &model.perturbations {
            let val = point
                .get(var)
                .ok_or_else(|| {
                    SparseKernelError::InvalidInput(format!("no value for parameter `{var}`"))
                })?
                .clone();
            param_values.push(val.clone());
            if !val.is_zero() {
                weighted_terms.push((val, terms.as_slice()));
            }
        }
        for (exps, terms) in &model.higher {
            if exps.len() != param_values.len() {
                return Err(SparseKernelError::InvalidInput(format!(
                    "higher-order term exponent length {} != {} parameters",
                    exps.len(),
                    param_values.len()
                )));
            }
            let mut weight = Rational::one();
            for (val, &exp) in param_values.iter().zip(exps) {
                for _ in 0..exp {
                    weight = &weight * val;
                }
            }
            if !weight.is_zero() {
                weighted_terms.push((weight, terms.as_slice()));
            }
        }

        // Validate operator support and real-coefficient requirement up front.
        for (_, terms) in &weighted_terms {
            for term in *terms {
                if !term.coeff.im.is_zero() {
                    return Err(SparseKernelError::InvalidInput(
                        "SparseMatrix kernel requires real operator coefficients (nonzero imaginary part)"
                            .into(),
                    ));
                }
                if term
                    .create
                    .iter()
                    .chain(&term.annihilate)
                    .any(|&m| m as usize >= model.modes.len())
                {
                    return Err(SparseKernelError::InvalidInput(
                        "a fermion operator acts outside the declared modes".into(),
                    ));
                }
                if term
                    .bose
                    .iter()
                    .any(|bp| bp.mode as usize >= model.bose_modes.len())
                {
                    return Err(SparseKernelError::InvalidInput(
                        "a boson operator acts outside the declared modes".into(),
                    ));
                }
                for f in &term.spin {
                    let Some(spin) = model.spins.get(f.spin as usize) else {
                        return Err(SparseKernelError::InvalidInput(
                            "a spin operator acts outside the declared spins".into(),
                        ));
                    };
                    let (s2, m2) = (i32::from(spin.two_s), i32::from(f.m2));
                    if (s2 - m2) % 2 != 0
                        || m2.abs() > s2
                        || (m2 + 2 * i32::from(f.shift)).abs() > s2
                    {
                        return Err(SparseKernelError::InvalidInput(
                            "a spin operator names a weight outside its spin".into(),
                        ));
                    }
                }
            }
        }

        // Resolve per-mode boson occupation caps; reject untruncated modes with no positive cutoff.
        let bose_caps = resolve_boson_cutoffs(model, max_boson_occ)?;

        // Validate qudit-in-qubit physical encoding layout before enumerating spin states.
        validate_physical_encoding(model)?;
        let spin_caps: Vec<u16> = model.spins.iter().map(|s| s.two_s).collect();

        let fermion_states =
            enumerate_fermion_sector(model.modes.len(), particles, MAX_CLUSTER_SPARSE_DIM)?;
        let bose_tuples = enumerate_tuples(&bose_caps, MAX_CLUSTER_SPARSE_DIM)?;
        let mut spin_tuples = enumerate_tuples(&spin_caps, 65_536)?;
        if !model.physical.is_empty() {
            spin_tuples.retain(|s| model.is_physical(|k| s[k] == 0));
        }

        let dim = fermion_states
            .len()
            .checked_mul(bose_tuples.len())
            .and_then(|n| n.checked_mul(spin_tuples.len()))
            .filter(|&n| n <= MAX_CLUSTER_SPARSE_DIM)
            .ok_or_else(|| {
                SparseKernelError::InvalidInput(format!(
                    "cluster basis dimension exceeds limit {MAX_CLUSTER_SPARSE_DIM}"
                ))
            })?;

        let mut states: Vec<(u64, Vec<u16>, Vec<u16>)> = Vec::with_capacity(dim);
        let mut state_index: HashMap<(u64, Vec<u16>, Vec<u16>), usize> =
            HashMap::with_capacity(dim);
        for &f in &fermion_states {
            for b in &bose_tuples {
                for s in &spin_tuples {
                    let idx = states.len();
                    let key = (f, b.clone(), s.clone());
                    state_index.insert(key.clone(), idx);
                    states.push(key);
                }
            }
        }

        let mut accum_exact: BTreeMap<(usize, usize), Rational> = BTreeMap::new();
        let mut accum_approx: BTreeMap<(usize, usize), f64> = BTreeMap::new();
        // Exact, scale-invariant out-of-sector leakage accumulator (works identically for
        // Exact and ApproxF64 modes with zero floating-point tolerance).
        let mut outside_exact: OutsideSectorAccum = BTreeMap::new();
        let mut sqrt_factors: Vec<u64> = Vec::new();
        for (weight, terms) in &weighted_terms {
            for term in *terms {
                let base_coeff = weight * &term.coeff.re;
                if base_coeff.is_zero() {
                    continue;
                }
                let base_f64 = if mode == SparseBuildMode::ApproxF64 {
                    let v = base_coeff.to_f64();
                    if !v.is_finite() {
                        return Err(SparseKernelError::InvalidInput(
                            "operator coefficient overflowed finite f64 range".into(),
                        ));
                    }
                    v
                } else {
                    0.0
                };
                for (col, (f, b, s)) in states.iter().enumerate() {
                    let Some((f_out, neg)) = act_fermions(term, *f) else {
                        continue;
                    };
                    sqrt_factors.clear();

                    let mut b_out = b.clone();
                    let mut bose_ok = true;
                    for bp in term.bose.iter().rev() {
                        let m = bp.mode as usize;
                        let n = b_out[m];
                        let cap = bose_caps[m];
                        if n < bp.annihilate {
                            bose_ok = false;
                            break;
                        }
                        let n_mid = n - bp.annihilate;
                        let Some(n_out) = n_mid.checked_add(bp.create) else {
                            bose_ok = false;
                            break;
                        };
                        if n_out > cap {
                            bose_ok = false;
                            break;
                        }
                        for k in 0..bp.annihilate {
                            sqrt_factors.push(u64::from(n - k));
                        }
                        for k in 0..bp.create {
                            sqrt_factors.push(u64::from(n_mid + 1 + k));
                        }
                        b_out[m] = n_out;
                    }
                    if !bose_ok {
                        continue;
                    }

                    let mut s_out = s.clone();
                    let mut spin_ok = true;
                    for f_spin in term.spin.iter().rev() {
                        let idx = f_spin.spin as usize;
                        let two_s = model.spins[idx].two_s;
                        let Some(img) =
                            act_spin_orthonormal(f_spin, two_s, s_out[idx], &mut sqrt_factors)
                        else {
                            spin_ok = false;
                            break;
                        };
                        s_out[idx] = img;
                    }
                    if !spin_ok {
                        continue;
                    }

                    let target = (f_out, b_out, s_out);
                    let row_opt = state_index.get(&target).copied();
                    let leaves_particle_sector = row_opt.is_none()
                        && particles.is_some_and(|p| f_out.count_ones() as usize != p)
                        && (model.physical.is_empty()
                            || model.is_physical(|k| target.2[k] == 0));
                    if row_opt.is_none() && !leaves_particle_sector {
                        continue;
                    }

                    if let Some(row) = row_opt {
                        match mode {
                            SparseBuildMode::Exact => {
                                let factor = sqrt_factors_exact(&sqrt_factors)?;
                                let mut contrib = &base_coeff * &factor;
                                if neg {
                                    contrib = -contrib;
                                }
                                if !contrib.is_zero() {
                                    let slot = accum_exact
                                        .entry((row, col))
                                        .or_insert_with(Rational::zero);
                                    *slot = &*slot + &contrib;
                                }
                            }
                            SparseBuildMode::ApproxF64 => {
                                let factor = sqrt_factors_f64(&sqrt_factors)?;
                                let mut contrib = base_f64 * factor;
                                if neg {
                                    contrib = -contrib;
                                }
                                if !contrib.is_finite() {
                                    return Err(SparseKernelError::InvalidInput(
                                        "approximate sparse matrix contribution overflowed finite f64"
                                            .into(),
                                    ));
                                }
                                if contrib != 0.0 {
                                    let slot = accum_approx.entry((row, col)).or_insert(0.0);
                                    *slot += contrib;
                                    if !slot.is_finite() {
                                        return Err(SparseKernelError::InvalidInput(format!(
                                            "approximate sparse matrix entry ({row}, {col}) overflowed finite f64"
                                        )));
                                    }
                                }
                            }
                        }
                    } else {
                        add_outside_exact(
                            &mut outside_exact,
                            (target, col),
                            &base_coeff,
                            neg,
                            &sqrt_factors,
                        );
                    }
                }
            }
        }

        if let Some(p) = particles
            && outside_exact
                .values()
                .any(|terms| terms.iter().any(|(_, v)| !v.is_zero()))
        {
            return Err(SparseKernelError::ParticleNumberNotConserved { particles: p });
        }

        let entries = match mode {
            SparseBuildMode::Exact => SparseEntries::Exact(
                accum_exact
                    .into_iter()
                    .filter(|(_, val)| !val.is_zero())
                    .map(|((row, col), val)| (row, col, val))
                    .collect(),
            ),
            SparseBuildMode::ApproxF64 => {
                let mut triples = Vec::with_capacity(accum_approx.len());
                for ((row, col), val) in accum_approx {
                    if val == 0.0 {
                        continue;
                    }
                    let finite = ApproxF64::new(val).ok_or_else(|| {
                        SparseKernelError::InvalidInput(format!(
                            "non-finite approximate sparse matrix entry ({row}, {col})"
                        ))
                    })?;
                    triples.push((row, col, finite));
                }
                SparseEntries::ApproxF64(triples)
            }
        };

        let basis_kind = if !model.physical.is_empty() {
            BasisKind::Qudit
        } else if !model.modes.is_empty() || !model.bose_modes.is_empty() {
            BasisKind::Fock
        } else if !model.spins.is_empty() {
            if model.spins.iter().all(|s| s.two_s == 1 && s.pauli) {
                BasisKind::Qubit
            } else {
                BasisKind::Spin
            }
        } else {
            BasisKind::Fock
        };

        Ok(TirKernel::SparseMatrix {
            label: format_cluster_label(model.name.as_str(), point, &bose_caps, particles),
            basis_kind,
            dim,
            entries,
            precision,
        })
    }

    /// The protocol's own form of an ED claim, or why it is not one.
    fn ed_claim(claim: &Claim) -> Result<&protocol::EdClaim, String> {
        let Claim::ExactDiagonalization(req) = claim else {
            return Err("claim is not an ED comparison".to_string());
        };
        Ok(req)
    }

    /// Run the protocol and return the full report next to the verdict.
    pub fn check_with_report(
        &self,
        claim: &Claim,
        budget: &Budget,
    ) -> (Verdict, Option<protocol::EdReport>) {
        match Self::ed_claim(claim) {
            Ok(ed_claim) => protocol::check_ed(ed_claim, budget),
            Err(reason) => (
                Verdict::Inconclusive {
                    cause: crate::InconclusiveCause::Unsupported,
                    reason,
                },
                None,
            ),
        }
    }

    /// Check the current series using this session's converged microscopic energies.
    pub fn check_cached(
        &self,
        claim: &Claim,
        budget: &Budget,
        cache: &mut protocol::EdEnergyCache,
        work: &mut protocol::EdWork,
    ) -> (Verdict, Option<protocol::EdReport>) {
        match Self::ed_claim(claim) {
            Ok(ed_claim) => cache.check(ed_claim, budget, work),
            Err(reason) => (
                Verdict::Inconclusive {
                    cause: crate::InconclusiveCause::Unsupported,
                    reason,
                },
                None,
            ),
        }
    }

    /// The reduced models of an ED claim for an external solver, one document per ray
    /// (schema [`export::MODEL_SCHEMA`]); see [`export::export_claim`].
    pub fn export_external(&self, claim: &Claim) -> Result<Vec<serde_json::Value>, String> {
        export::export_claim(Self::ed_claim(claim)?)
    }

    /// Run the protocol on the eigenvalues an external solver found in the documents of
    /// [`Self::export_external`], one [`protocol::ExternalEnergies`] per ray, in order.
    pub fn check_external(
        &self,
        claim: &Claim,
        external: &[protocol::ExternalEnergies],
        budget: &Budget,
    ) -> (Verdict, Option<protocol::EdReport>) {
        match Self::ed_claim(claim) {
            Ok(ed_claim) => protocol::check_ed_external(ed_claim, budget, external),
            Err(reason) => (
                Verdict::Inconclusive {
                    cause: crate::InconclusiveCause::Unsupported,
                    reason,
                },
                None,
            ),
        }
    }
}

const MAX_CLUSTER_SPARSE_DIM: usize = 4096;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum SparseBuildMode {
    Exact,
    ApproxF64,
}

fn format_cluster_label(
    model_name: &str,
    point: &BTreeMap<SmolStr, Rational>,
    bose_caps: &[u16],
    particles: Option<usize>,
) -> String {
    let mut meta = Vec::new();
    if !point.is_empty() {
        let params: Vec<String> = point.iter().map(|(k, v)| format!("{k}={v}")).collect();
        meta.push(format!("at: {}", params.join(", ")));
    }
    if !bose_caps.is_empty() {
        if bose_caps.iter().all(|&c| c == bose_caps[0]) {
            meta.push(format!("boson_cutoff={}", bose_caps[0]));
        } else {
            let caps: Vec<String> = bose_caps.iter().map(ToString::to_string).collect();
            meta.push(format!("boson_cutoff=[{}]", caps.join(",")));
        }
    }
    if let Some(p) = particles {
        meta.push(format!("particles={p}"));
    }
    if meta.is_empty() {
        model_name.to_string()
    } else {
        format!("{model_name} [{}]", meta.join("; "))
    }
}

type OutsideSectorKey = ((u64, Vec<u16>, Vec<u16>), usize);
type OutsideSectorAccum = BTreeMap<OutsideSectorKey, Vec<(num_bigint::BigUint, Rational)>>;

/// Accumulate an out-of-sector matrix element `±base_coeff * √(Π sqrt_factors)` exactly
/// into square-free radical equivalence classes. By Besicovitch's theorem, distinct
/// square classes of positive integers have linearly independent square roots over ℚ,
/// so the exact out-of-sector amplitude vanishes iff every class coefficient is zero.
fn add_outside_exact(
    outside: &mut OutsideSectorAccum,
    key: OutsideSectorKey,
    base_coeff: &Rational,
    neg: bool,
    sqrt_factors: &[u64],
) {
    use num_bigint::{BigInt, BigUint};
    if base_coeff.is_zero() {
        return;
    }
    let mut prod = BigUint::from(1u64);
    for &f in sqrt_factors {
        if f == 0 {
            return;
        }
        prod *= BigUint::from(f);
    }
    let coeff = if neg {
        -base_coeff.clone()
    } else {
        base_coeff.clone()
    };
    let entry = outside.entry(key).or_default();
    for (rad, slot) in entry.iter_mut() {
        let combined = &prod * &*rad;
        let root = combined.sqrt();
        if &root * &root == combined {
            let ratio = Rational::new(BigInt::from(root), BigInt::from(rad.clone()))
                .expect("radicand is strictly positive");
            *slot = &*slot + &(&coeff * &ratio);
            return;
        }
    }
    entry.push((prod, coeff));
}

fn validate_physical_encoding(model: &FermiSwModel) -> Result<(), SparseKernelError> {
    if model.physical.is_empty() {
        return Ok(());
    }
    let mut occupied = vec![false; model.spins.len()];
    for (&first, &dimension) in &model.physical {
        if dimension == 0 {
            return Err(SparseKernelError::InvalidPhysicalLayout(format!(
                "physical encoding at spin {first} has invalid dimension 0"
            )));
        }
        let pow2 = dimension.checked_next_power_of_two().ok_or_else(|| {
            SparseKernelError::InvalidPhysicalLayout(format!(
                "physical encoding at spin {first} has dimension {dimension} overflowing next power of two"
            ))
        })?;
        let bits = pow2.trailing_zeros().max(1);
        let end = first.checked_add(bits).ok_or_else(|| {
            SparseKernelError::InvalidPhysicalLayout(format!(
                "physical encoding at spin {first} with {bits} bits overflows u32"
            ))
        })?;
        let end_usize = usize::try_from(end).map_err(|_| {
            SparseKernelError::InvalidPhysicalLayout(format!(
                "physical encoding end index {end} overflows usize"
            ))
        })?;
        let start_usize = usize::try_from(first).map_err(|_| {
            SparseKernelError::InvalidPhysicalLayout(format!(
                "physical encoding start index {first} overflows usize"
            ))
        })?;
        if end_usize > model.spins.len() {
            return Err(SparseKernelError::InvalidPhysicalLayout(format!(
                "physical encoding block {first}..{end} (dimension {dimension}) exceeds {} declared spins",
                model.spins.len()
            )));
        }
        for spin_idx in start_usize..end_usize {
            if model.spins[spin_idx].two_s != 1 {
                return Err(SparseKernelError::InvalidPhysicalLayout(format!(
                    "physical encoding spin {spin_idx} (`{}`) must be spin-1/2 (two_s == 1), got two_s == {}",
                    model.spins[spin_idx].name, model.spins[spin_idx].two_s
                )));
            }
            if occupied[spin_idx] {
                return Err(SparseKernelError::InvalidPhysicalLayout(format!(
                    "physical encoding blocks overlap at spin {spin_idx}"
                )));
            }
            occupied[spin_idx] = true;
        }
    }
    Ok(())
}

fn enumerate_fermion_sector(
    n_modes: usize,
    particles: Option<usize>,
    limit: usize,
) -> Result<Vec<u64>, SparseKernelError> {
    let Some(p) = particles else {
        let fermion_dim = 1usize
            .checked_shl(n_modes as u32)
            .filter(|&d| d <= limit)
            .ok_or_else(|| {
                SparseKernelError::InvalidInput(format!(
                    "fermion Fock dimension for {n_modes} modes exceeds limit {limit}"
                ))
            })?;
        return Ok((0..fermion_dim as u64).collect());
    };
    if p > n_modes {
        return Err(SparseKernelError::InvalidInput(format!(
            "particle sector {p} exceeds {n_modes} fermion modes"
        )));
    }
    if p == 0 {
        return Ok(vec![0]);
    }
    let mut states = Vec::new();
    let limit_mask = 1u64 << n_modes;
    let mut x = (1u64 << p) - 1;
    while x < limit_mask {
        if states.len() >= limit {
            return Err(SparseKernelError::InvalidInput(format!(
                "fermion sector ({p} particles in {n_modes} modes) exceeds limit {limit}"
            )));
        }
        states.push(x);
        let c = x & x.wrapping_neg();
        let r = x.wrapping_add(c);
        if r == 0 {
            break;
        }
        x = (((r ^ x) >> 2) / c) | r;
    }
    Ok(states)
}

fn sqrt_factors_exact(factors: &[u64]) -> Result<Rational, SparseKernelError> {
    use num_bigint::{BigInt, BigUint};
    if factors.is_empty() {
        return Ok(Rational::one());
    }
    let mut prod = BigUint::from(1u64);
    for &f in factors {
        if f == 0 {
            return Ok(Rational::zero());
        }
        prod *= BigUint::from(f);
    }
    let root = prod.sqrt();
    if &root * &root == prod {
        Ok(Rational::from_bigint(BigInt::from(root)))
    } else {
        Err(SparseKernelError::IrrationalLadderFactor {
            radicand: prod.to_string(),
        })
    }
}

fn sqrt_factors_f64(factors: &[u64]) -> Result<f64, SparseKernelError> {
    use num_bigint::{BigInt, BigUint};
    if factors.is_empty() {
        return Ok(1.0);
    }
    let mut prod = BigUint::from(1u64);
    let mut prod_f64 = 1.0f64;
    for &f in factors {
        if f == 0 {
            return Ok(0.0);
        }
        prod *= BigUint::from(f);
        prod_f64 *= f as f64;
    }
    let root = prod.sqrt();
    let val = if &root * &root == prod {
        Rational::from_bigint(BigInt::from(root)).to_f64()
    } else if prod_f64.is_finite() {
        prod_f64.sqrt()
    } else {
        factors
            .iter()
            .fold(1.0f64, |acc, &f| acc * (f as f64).sqrt())
    };
    if val.is_finite() {
        Ok(val)
    } else {
        Err(SparseKernelError::InvalidInput(
            "orthonormal ladder factor overflowed finite f64 range".to_string(),
        ))
    }
}

fn act_fermions(term: &FermiTerm, state: u64) -> Option<(u64, bool)> {
    let mut s = state;
    let mut negative = false;
    for &m in term.annihilate.iter().rev() {
        if (s >> m) & 1 == 0 {
            return None;
        }
        negative ^= (s & ((1u64 << m) - 1)).count_ones() & 1 == 1;
        s &= !(1u64 << m);
    }
    for &m in term.create.iter().rev() {
        if (s >> m) & 1 == 1 {
            return None;
        }
        negative ^= (s & ((1u64 << m) - 1)).count_ones() & 1 == 1;
        s |= 1u64 << m;
    }
    Some((s, negative))
}

fn act_spin_orthonormal(
    f: &SpinPower,
    two_s: u16,
    j: u16,
    sqrt_factors: &mut Vec<u64>,
) -> Option<u16> {
    if j > two_s || i32::from(two_s) - 2 * i32::from(j) != i32::from(f.m2) {
        return None;
    }
    if f.shift == 0 {
        return Some(j);
    }
    if f.shift > 0 {
        let a = f.shift.unsigned_abs();
        let image = j.checked_sub(a)?;
        for k in 0..a {
            let step_j = j - k;
            sqrt_factors.push(u64::from(step_j));
            sqrt_factors.push(u64::from(two_s + 1 - step_j));
        }
        Some(image)
    } else {
        let a = f.shift.unsigned_abs();
        let image = j.checked_add(a)?;
        if image > two_s {
            return None;
        }
        for k in 0..a {
            let next_j = j + 1 + k;
            sqrt_factors.push(u64::from(next_j));
            sqrt_factors.push(u64::from(two_s + 1 - next_j));
        }
        Some(image)
    }
}

fn enumerate_tuples(caps: &[u16], limit: usize) -> Result<Vec<Vec<u16>>, SparseKernelError> {
    let mut out: Vec<Vec<u16>> = vec![Vec::with_capacity(caps.len())];
    for &cap in caps {
        let mult = usize::from(cap) + 1;
        let next_len = out
            .len()
            .checked_mul(mult)
            .filter(|&n| n <= limit)
            .ok_or_else(|| {
                SparseKernelError::InvalidInput(format!(
                    "cluster basis dimension exceeds limit {limit}"
                ))
            })?;
        let mut next = Vec::with_capacity(next_len);
        for prefix in &out {
            for val in 0..=cap {
                let mut tuple = prefix.clone();
                tuple.push(val);
                next.push(tuple);
            }
        }
        out = next;
    }
    Ok(out)
}

impl Oracle for EdOracle {
    fn name(&self) -> &'static str {
        "oracle.ed"
    }

    fn applicable(&self, claim: &Claim) -> bool {
        matches!(claim, Claim::ExactDiagonalization(_))
    }

    fn check(&self, claim: &Claim, budget: &Budget) -> Verdict {
        self.check_with_report(claim, budget).0
    }
}

#[cfg(test)]
mod tests {
    use weyl_types::{Err, Trunc};

    use super::*;

    #[test]
    fn free_fermion_oracle_accepts_exact_series_and_catches_mutation() {
        let oracle = FreeFermionOracle;
        let good = TirKernel::SeriesTable {
            var: "x".into(),
            coeffs: vec![
                Rational::from_i64(-1),
                Rational::zero(),
                Rational::new_i64(-1, 4).unwrap(),
                Rational::zero(),
                Rational::new_i64(-1, 64).unwrap(),
                Rational::zero(),
                Rational::new_i64(-1, 256).unwrap(),
            ],
            err: Err::perturbative(Trunc::box_trunc(&[("x", 7)])),
        };
        let claim = Claim::FreeFermionGroundEnergy {
            reference_shift: Rational::zero(),
            observable: "e0".into(),
            series: good,
        };
        assert!(oracle.applicable(&claim));
        assert_eq!(oracle.check(&claim, &Budget::default()), Verdict::Pass);

        // Mutate order-4 sign (mutation test)
        let bad = TirKernel::SeriesTable {
            var: "x".into(),
            coeffs: vec![
                Rational::from_i64(-1),
                Rational::zero(),
                Rational::new_i64(-1, 4).unwrap(),
                Rational::zero(),
                Rational::new_i64(1, 64).unwrap(),
            ],
            err: Err::perturbative(Trunc::box_trunc(&[("x", 5)])),
        };
        let bad_claim = Claim::FreeFermionGroundEnergy {
            reference_shift: Rational::zero(),
            observable: "e0".into(),
            series: bad,
        };
        match oracle.check(&bad_claim, &Budget::default()) {
            Verdict::Fail(diag) => {
                assert_eq!(diag.first_bad_order, Some(4));
                assert_eq!(
                    diag.counterexample.as_deref(),
                    Some(&OracleCounterexample::CoefficientMismatch {
                        observable: "e0".into(),
                        order: 4,
                        delta: None,
                        got: "1/64".into(),
                        expected: "-1/64".into(),
                        difference: "1/32".into(),
                    })
                );
            }
            other => panic!("expected Fail at order 4, got {other:?}"),
        }
    }

    fn minimal_model() -> FermiSwModel {
        FermiSwModel {
            physical: BTreeMap::new(),
            kind: weyl_sir::SwExpansionKind::SchriefferWolff,
            name: SmolStr::new("test_model"),
            modes: Vec::new(),
            h0: Vec::new(),
            perturbations: Vec::new(),
            higher: Vec::new(),
            order: 2,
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

    #[test]
    fn sqrt_factors_exact_handles_large_squares_and_rejects_irrationals() {
        // Product exceeds u128::MAX: (2^63)^4 = (2^126)^2, an exact perfect square.
        let half_word = 1u64 << 63;
        let exact = sqrt_factors_exact(&[half_word, half_word, half_word, half_word]).unwrap();
        let expected = Rational::from_bigint(num_bigint::BigInt::from(1u128 << 126));
        assert_eq!(exact, expected);

        let err = sqrt_factors_exact(&[2]).unwrap_err();
        assert_eq!(
            err,
            SparseKernelError::IrrationalLadderFactor {
                radicand: "2".into()
            }
        );
        let msg = err.to_string();
        assert!(msg.contains("irrational ladder factor"), "{msg}");
        assert!(msg.contains("build_cluster_sparse_kernel_approx"), "{msg}");

        let approx = sqrt_factors_f64(&[2]).unwrap();
        assert!((approx - 2.0f64.sqrt()).abs() < 1e-15);
    }

    #[test]
    fn cluster_sparse_kernel_rejects_untruncated_bosons_at_zero_cutoff() {
        let mut model = minimal_model();
        model.bose_modes.push(SmolStr::new("a_1"));
        let err = EdOracle::build_cluster_sparse_kernel(
            &model,
            &BTreeMap::new(),
            0,
            Precision::F64,
        )
        .unwrap_err();
        assert_eq!(
            err,
            SparseKernelError::UnboundedBosonMode {
                mode: "a_1".into()
            }
        );

        let err_approx = EdOracle::build_cluster_sparse_kernel_approx(
            &model,
            &BTreeMap::new(),
            0,
            Precision::F64,
        )
        .unwrap_err();
        assert_eq!(
            err_approx,
            SparseKernelError::UnboundedBosonMode {
                mode: "a_1".into()
            }
        );
    }

    #[test]
    fn cluster_sparse_kernel_validates_physical_encoding_layout() {
        let qubit = |name: &str, two_s: u16| weyl_sir::SpinSite {
            name: SmolStr::new(name),
            two_s,
            pauli: two_s == 1,
        };

        // 1. dimension == 0
        let mut m0 = minimal_model();
        m0.spins.push(qubit("s0", 1));
        m0.physical.insert(0, 0);
        assert!(matches!(
            EdOracle::build_cluster_sparse_kernel(&m0, &BTreeMap::new(), 0, Precision::F64),
            Err(SparseKernelError::InvalidPhysicalLayout(msg)) if msg.contains("dimension 0")
        ));

        // 2. out of bounds spin block (dimension 3 needs 2 bits, only 1 spin declared)
        let mut m_oob = minimal_model();
        m_oob.spins.push(qubit("s0", 1));
        m_oob.physical.insert(0, 3);
        assert!(matches!(
            EdOracle::build_cluster_sparse_kernel(&m_oob, &BTreeMap::new(), 0, Precision::F64),
            Err(SparseKernelError::InvalidPhysicalLayout(msg)) if msg.contains("exceeds 1 declared spins")
        ));

        // 3. non-qubit spin (two_s != 1)
        let mut m_spin1 = minimal_model();
        m_spin1.spins.push(qubit("s0", 2));
        m_spin1.spins.push(qubit("s1", 1));
        m_spin1.physical.insert(0, 3);
        assert!(matches!(
            EdOracle::build_cluster_sparse_kernel(&m_spin1, &BTreeMap::new(), 0, Precision::F64),
            Err(SparseKernelError::InvalidPhysicalLayout(msg)) if msg.contains("two_s == 1")
        ));

        // 4. overlapping physical blocks (0..2 and 1..3)
        let mut m_overlap = minimal_model();
        m_overlap.spins.push(qubit("s0", 1));
        m_overlap.spins.push(qubit("s1", 1));
        m_overlap.spins.push(qubit("s2", 1));
        m_overlap.physical.insert(0, 3);
        m_overlap.physical.insert(1, 3);
        assert!(matches!(
            EdOracle::build_cluster_sparse_kernel(&m_overlap, &BTreeMap::new(), 0, Precision::F64),
            Err(SparseKernelError::InvalidPhysicalLayout(msg)) if msg.contains("overlap")
        ));
    }

    #[test]
    fn cluster_sparse_kernel_approx_enforces_scale_invariant_particle_conservation() {
        let mut model = minimal_model();
        model.modes = vec![SmolStr::new("c_0"), SmolStr::new("c_1")];
        // Tiny 10^-14 pairing term c†_0 c†_1 + c_1 c_0 violates particle number on the N=0 sector.
        let tiny = weyl_canonical::CRational::ratio(1, 100_000_000_000_000);
        model.h0.push(FermiTerm {
            coeff: tiny.clone(),
            create: vec![0, 1],
            annihilate: vec![],
            bose: vec![],
            spin: vec![],
        });
        model.h0.push(FermiTerm {
            coeff: tiny,
            create: vec![],
            annihilate: vec![1, 0],
            bose: vec![],
            spin: vec![],
        });
        let err = EdOracle::build_cluster_sparse_kernel_approx_in_sector(
            &model,
            &BTreeMap::new(),
            0,
            Some(0),
            Precision::F64,
        )
        .unwrap_err();
        assert_eq!(
            err,
            SparseKernelError::ParticleNumberNotConserved { particles: 0 }
        );

        // Exact cancellation of opposite-sign out-of-sector terms (even with irrational ladder
        // factors) must be accepted cleanly.
        let mut cancelling = minimal_model();
        cancelling.modes = vec![SmolStr::new("c_0")];
        cancelling.bose_modes = vec![SmolStr::new("a_0")];
        cancelling.bose_max_occ = vec![2];
        let bose_up = vec![weyl_sir::BosePower {
            mode: 0,
            create: 1,
            annihilate: 0,
        }];
        cancelling.h0.push(FermiTerm {
            coeff: weyl_canonical::CRational::ratio(1, 3),
            create: vec![0],
            annihilate: vec![],
            bose: bose_up.clone(),
            spin: vec![],
        });
        cancelling.h0.push(FermiTerm {
            coeff: weyl_canonical::CRational::ratio(-1, 3),
            create: vec![0],
            annihilate: vec![],
            bose: bose_up,
            spin: vec![],
        });
        assert!(
            EdOracle::build_cluster_sparse_kernel_approx_in_sector(
                &cancelling,
                &BTreeMap::new(),
                2,
                Some(0),
                Precision::F64,
            )
            .is_ok()
        );
    }

    #[test]
    fn free_fermion_oracle_enforces_deadline_and_max_order_budgets() {
        let oracle = FreeFermionOracle;
        let claim = Claim::FreeFermionGroundEnergy {
            reference_shift: Rational::zero(),
            observable: "e0".into(),
            series: TirKernel::SeriesTable {
                var: "x".into(),
                coeffs: vec![
                    Rational::from_i64(-1),
                    Rational::zero(),
                    Rational::new_i64(-1, 4).unwrap(),
                    Rational::zero(),
                    Rational::new_i64(-1, 64).unwrap(),
                ],
                err: Err::perturbative(Trunc::box_trunc(&[("x", 5)])),
            },
        };
        let zero_wall = Budget {
            max_wall_ms: 0,
            ..Budget::default()
        };
        assert!(matches!(
            oracle.check(&claim, &zero_wall),
            Verdict::Inconclusive {
                cause: InconclusiveCause::ResourceLimit,
                ..
            }
        ));
        let expired = Budget {
            deadline: Some(std::time::Instant::now()),
            ..Budget::default()
        };
        assert!(matches!(
            oracle.check(&claim, &expired),
            Verdict::Inconclusive {
                cause: InconclusiveCause::ResourceLimit,
                ..
            }
        ));
        let capped_order = Budget {
            max_order: Some(2),
            ..Budget::default()
        };
        assert!(matches!(
            oracle.check(&claim, &capped_order),
            Verdict::Inconclusive {
                cause: InconclusiveCause::ResourceLimit,
                ..
            }
        ));
        let sufficient_order = Budget {
            max_order: Some(4),
            ..Budget::default()
        };
        assert_eq!(oracle.check(&claim, &sufficient_order), Verdict::Pass);
    }
}
