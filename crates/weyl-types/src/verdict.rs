//! Canonical typed verification verdicts, records, and status combination shared across all layers.

use serde::{Deserialize, Serialize};

/// Classification of a verification failure, distinguishing refuted derivations from
/// experimental/reference data exclusion, Lean kernel rejection, and contract violations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureKind {
    #[default]
    DerivationRefuted,
    DataExcluded,
    LeanRejected,
    ContractViolated,
}

/// Structured reason why a verifier could not decide a claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
    LeanUnavailable,
    OpenObligation,
    UndecidedData,
}

/// Which independent verifier produced a [`VerificationRecord`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifierKind {
    FreeFermion,
    ExactDiagonalization,
    UnreducedControl,
    QuantumDouble,
    SwSpectrum,
    SwFootprint,
    SwLattice,
    SwSpinBlock,
    SwDiagonalization,
    DataCompare,
    ModelCompare,
    LeastSquares,
    LeanTheorem,
    LeanExactCert,
    LeanCore,
    LeanElaboration,
    StringDiagram,
    ExternalEd,
}

/// Lightweight, dependency-free summary of a counterexample witness attached to a failure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CounterexampleSummary {
    CoefficientMismatch {
        observable: String,
        order: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        delta: Option<i32>,
        got: String,
        expected: String,
        difference: String,
    },
    RayResidual {
        observable: String,
        ray: Vec<String>,
        size_l: u32,
        height_w: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fitted_slope: Option<f64>,
        expected_slope: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        first_bad_order: Option<u32>,
    },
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
    Summary {
        description: String,
    },
}

/// Typed outcome of a single verification check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum VerdictOutcome {
    Pass,
    Fail {
        #[serde(default)]
        kind: FailureKind,
        message: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        first_bad_order: Option<u32>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        hints: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        counterexample: Option<Box<CounterexampleSummary>>,
    },
    Inconclusive {
        cause: InconclusiveCause,
        reason: String,
    },
}

impl VerdictOutcome {
    pub fn is_pass(&self) -> bool {
        matches!(self, Self::Pass)
    }

    pub fn is_fail(&self) -> bool {
        matches!(self, Self::Fail { .. })
    }

    pub fn status(&self) -> VerificationStatus {
        match self {
            Self::Pass => VerificationStatus::Pass,
            Self::Fail { .. } => VerificationStatus::Fail,
            Self::Inconclusive { .. } => VerificationStatus::Inconclusive,
        }
    }
}

/// Unified typed record of one verification check from any oracle or proof backend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerificationRecord {
    pub subject: String,
    pub verifier: VerifierKind,
    pub oracle_name: String,
    pub outcome: VerdictOutcome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coverage: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub certified_bound: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

impl VerificationRecord {
    pub fn pass(
        subject: impl Into<String>,
        verifier: VerifierKind,
        oracle_name: impl Into<String>,
    ) -> Self {
        Self {
            subject: subject.into(),
            verifier,
            oracle_name: oracle_name.into(),
            outcome: VerdictOutcome::Pass,
            coverage: None,
            certified_bound: None,
            notes: Vec::new(),
        }
    }

    pub fn fail(
        subject: impl Into<String>,
        verifier: VerifierKind,
        oracle_name: impl Into<String>,
        kind: FailureKind,
        message: impl Into<String>,
    ) -> Self {
        Self {
            subject: subject.into(),
            verifier,
            oracle_name: oracle_name.into(),
            outcome: VerdictOutcome::Fail {
                kind,
                message: message.into(),
                first_bad_order: None,
                hints: Vec::new(),
                counterexample: None,
            },
            coverage: None,
            certified_bound: None,
            notes: Vec::new(),
        }
    }

    pub fn inconclusive(
        subject: impl Into<String>,
        verifier: VerifierKind,
        oracle_name: impl Into<String>,
        cause: InconclusiveCause,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            subject: subject.into(),
            verifier,
            oracle_name: oracle_name.into(),
            outcome: VerdictOutcome::Inconclusive {
                cause,
                reason: reason.into(),
            },
            coverage: None,
            certified_bound: None,
            notes: Vec::new(),
        }
    }

    pub fn with_coverage(mut self, coverage: impl Into<String>) -> Self {
        self.coverage = Some(coverage.into());
        self
    }

    pub fn with_notes(mut self, notes: Vec<String>) -> Self {
        self.notes = notes;
        self
    }

    pub fn with_hints(mut self, hints: Vec<String>) -> Self {
        if let VerdictOutcome::Fail {
            hints: ref mut slot,
            ..
        } = self.outcome
        {
            *slot = hints;
        }
        self
    }

    pub fn with_counterexample(mut self, counterexample: CounterexampleSummary) -> Self {
        if let VerdictOutcome::Fail {
            counterexample: ref mut slot,
            ..
        } = self.outcome
        {
            *slot = Some(Box::new(counterexample));
        }
        self
    }

    pub fn status(&self) -> VerificationStatus {
        self.outcome.status()
    }
}

/// Overall verification standing across one or more [`VerificationRecord`] entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationStatus {
    Pass,
    #[serde(rename = "failed")]
    Fail,
    Inconclusive,
    NotRequested,
}

impl VerificationStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Fail => "failed",
            Self::Inconclusive => "inconclusive",
            Self::NotRequested => "not_requested",
        }
    }

    /// Monotonic lattice combination: `Fail` > `Inconclusive` > `Pass` > `NotRequested`.
    pub const fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::Fail, _) | (_, Self::Fail) => Self::Fail,
            (Self::Inconclusive, _) | (_, Self::Inconclusive) => Self::Inconclusive,
            (Self::Pass, _) | (_, Self::Pass) => Self::Pass,
            (Self::NotRequested, Self::NotRequested) => Self::NotRequested,
        }
    }

    pub fn try_from_status_str(s: &str) -> Option<Self> {
        [
            Self::Pass,
            Self::Fail,
            Self::Inconclusive,
            Self::NotRequested,
        ]
        .into_iter()
        .find(|status| status.as_str() == s)
    }

    pub fn summarize(records: &[VerificationRecord]) -> Self {
        records
            .iter()
            .fold(Self::NotRequested, |acc, r| acc.combine(r.status()))
    }
}

impl std::fmt::Display for VerificationStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verification_status_combine_is_monotonic_and_commutative() {
        let all = [
            VerificationStatus::NotRequested,
            VerificationStatus::Pass,
            VerificationStatus::Inconclusive,
            VerificationStatus::Fail,
        ];
        for a in all {
            assert_eq!(a.combine(VerificationStatus::NotRequested), a);
            assert_eq!(VerificationStatus::NotRequested.combine(a), a);
            assert_eq!(a.combine(VerificationStatus::Fail), VerificationStatus::Fail);
            assert_eq!(VerificationStatus::Fail.combine(a), VerificationStatus::Fail);
            for b in all {
                assert_eq!(a.combine(b), b.combine(a));
            }
        }
        assert_eq!(
            VerificationStatus::Pass.combine(VerificationStatus::Inconclusive),
            VerificationStatus::Inconclusive
        );
        assert_eq!(VerificationStatus::summarize(&[]), VerificationStatus::NotRequested);
        let pass = VerificationRecord::pass("e0", VerifierKind::FreeFermion, "oracle.free_fermion");
        let inc = VerificationRecord::inconclusive(
            "H",
            VerifierKind::LeanCore,
            "lean.core",
            InconclusiveCause::OpenObligation,
            "open",
        );
        let fail = VerificationRecord::fail(
            "Δ",
            VerifierKind::DataCompare,
            "compare.data",
            FailureKind::DataExcluded,
            "excluded",
        );
        assert_eq!(
            VerificationStatus::try_from_status_str("pass"),
            Some(VerificationStatus::Pass)
        );
        assert_eq!(
            VerificationStatus::try_from_status_str("failed"),
            Some(VerificationStatus::Fail)
        );
        assert_eq!(VerificationStatus::try_from_status_str("bogus"), None);
        assert_eq!(VerificationStatus::summarize(&[pass.clone()]), VerificationStatus::Pass);
        assert_eq!(
            VerificationStatus::summarize(&[pass.clone(), inc.clone()]),
            VerificationStatus::Inconclusive
        );
        assert_eq!(
            VerificationStatus::summarize(&[pass, inc, fail]),
            VerificationStatus::Fail
        );
    }
}
