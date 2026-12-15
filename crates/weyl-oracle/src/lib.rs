//! Independent verification oracle (`weyl-oracle`).
//!
//! Strictly isolated from `weyl-cas` and `weyl-series` (enforced by `xtask check-layers`).
//! Produces direct pass/fail/inconclusive verdicts without certificates and never modifies
//! upstream values or error grades.

pub mod ed;
pub mod export;
pub mod micro;
pub mod protocol;
pub mod sw;

/// Double-double arithmetic, shared with the JIT backend through `weyl-num`.
pub use weyl_num::dd;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use smol_str::SmolStr;
use weyl_canonical::{PauliAxis, PauliWord};
use weyl_hir::HirModule;
use weyl_num::Rational;
use weyl_syntax::{DiagCode, Diagnostic};
use weyl_tir::{PauliTerm, Precision, SectorBasis, TirKernel};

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

/// Structured diagnostic returned on [`Verdict::Fail`] (also fed to LLM telemetry).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OracleDiag {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InconclusiveCause {
    ManifoldDimension,
    SymmetryCoverage,
    ExpansionOrder,
    FootprintLimit,
    MissingInput,
    ResourceLimit,
    Unsupported,
    Arithmetic,
    Comparison,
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
}

/// Execution budget passed to an [`Oracle`].
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Budget {
    pub max_wall_ms: u64,
    pub max_mem_bytes: u64,
    pub seed: u64,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            max_wall_ms: 30_000,
            max_mem_bytes: 1024 * 1024 * 1024,
            seed: 0x5745_594C, // "WEYL"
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
    /// Stage B finite-size ED residual check: the oracle lowers the microscopic `H` from
    /// the `HirModule` itself and compares along rays.
    ExactDiagonalization(Box<EdRequest>),
}

/// What an ED comparison is asked to check.
#[derive(Debug, Clone)]
pub struct EdRequest {
    pub hir: HirModule,
    /// Optional `expand` item name whose Hamiltonian split should be lowered.
    /// `None` lowers the primary (first) `expand` item.
    pub expand_name: Option<String>,
    pub size_l: u32,
    pub height_w: u32,
    /// Expansion variables, in the order of the series' exponent vectors.
    pub vars: Vec<SmolStr>,
    /// Every other model parameter at its value.
    pub fixed: BTreeMap<SmolStr, Rational>,
    pub observables: Vec<protocol::EdObservable>,
    /// The particle of the gap observables; `None` lets the oracle find the single `H₀`
    /// excitation that a symmetry separates from the vacuum.
    pub band: Option<SmolStr>,
    pub rays: Vec<Vec<Rational>>,
    pub t_values: Vec<Rational>,
    pub precision: Precision,
    /// Named loops whose eigenvalue in each sector the report states.
    pub z_loops: Vec<micro::ZLoop>,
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

    fn check(&self, claim: &Claim, _budget: &Budget) -> Verdict {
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
            let expected = exact(order as u32);
            if *got != expected {
                let diff = got.clone() - expected.clone();
                return Verdict::Fail(OracleDiag {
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
        hir: &HirModule,
        l: u32,
        w: u32,
        at: &BTreeMap<SmolStr, Rational>,
        precision: Precision,
    ) -> Result<TirKernel, String> {
        Self::build_microscopic_matvec_for_expand(hir, None, l, w, at, precision)
    }

    /// Same as [`Self::build_microscopic_matvec`], optionally selecting a specific `expand` item.
    pub fn build_microscopic_matvec_for_expand(
        hir: &HirModule,
        expand_name: Option<&str>,
        l: u32,
        w: u32,
        at: &BTreeMap<SmolStr, Rational>,
        precision: Precision,
    ) -> Result<TirKernel, String> {
        let sir = match expand_name {
            Some(name) => weyl_hir::lower_sir_for_expand(hir, name),
            None => weyl_hir::lower_to_sir(hir).0,
        };
        let model = micro::MicroModel::place(&sir, &hir.lattice, l as i32, w as i32)?;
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

    /// The protocol's own form of an ED claim, or why it is not one.
    fn ed_claim(claim: &Claim) -> Result<protocol::EdClaim, String> {
        let Claim::ExactDiagonalization(req) = claim else {
            return Err("claim is not an ED comparison".to_string());
        };
        let sir = match req.expand_name.as_deref() {
            Some(name) => weyl_hir::lower_sir_for_expand(&req.hir, name),
            None => weyl_hir::lower_to_sir(&req.hir).0,
        };
        Ok(protocol::EdClaim {
            sir,
            lattice: req.hir.lattice.clone(),
            size_l: req.size_l,
            height_w: req.height_w,
            vars: req.vars.clone(),
            fixed: req.fixed.clone(),
            observables: req.observables.clone(),
            band: req.band.clone(),
            rays: req.rays.clone(),
            t_values: req.t_values.clone(),
            precision: req.precision,
            z_loops: req.z_loops.clone(),
        })
    }

    /// Run the protocol and return the full report next to the verdict.
    pub fn check_with_report(
        &self,
        claim: &Claim,
        budget: &Budget,
    ) -> (Verdict, Option<protocol::EdReport>) {
        match Self::ed_claim(claim) {
            Ok(ed_claim) => protocol::check_ed(&ed_claim, budget),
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
            Ok(ed_claim) => cache.check(&ed_claim, budget, work),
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
        export::export_claim(&Self::ed_claim(claim)?)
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
            Ok(ed_claim) => protocol::check_ed_external(&ed_claim, budget, external),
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
}
