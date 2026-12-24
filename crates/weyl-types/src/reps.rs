//! The representation content of an operator: one label per symmetry the operator is
//! graded by, each living in a representation ring.
//!
//! | component | group | ring |
//! | --- | --- | --- |
//! | `pauli` | ℤ₂^{2n} acting on the Pauli algebra | characters via the commutation bicharacter |
//! | `parity` | fermion parity ℤ₂ | characters of ℤ₂ |
//! | `anyon` | the topological order | the fusion ring (a direct sum of channels) |
//! | `spacetime` | dilations × 𝒫 × 𝒯 × O(3) | units × parity characters × vector type |
//!
//! Every component has the same three operations, and the type rules are nothing more
//! than these applied componentwise:
//!
//! - a product `a · b` is the tensor product ([`Reps::tensor`]);
//! - a sum `a + b` is the direct sum ([`Reps::direct_sum`]); the spacetime component is
//!   superselected, so mismatched labels are an error rather than a direct sum;
//! - a selection rule asks whether the trivial representation occurs
//!   ([`Reps::superselection_allows`] for the superselected components).
//!
//! The Pauli component also carries the bicharacter ε(g, g′), the exchange phase of two
//! operators, which decides Hermiticity of products and the vanishing of brackets
//! ([`Reps::exchange`]).

use serde::{Deserialize, Serialize};
use weyl_canonical::{Grade, Phase};
use weyl_group::AnyonTheory;
use weyl_syntax::{Diagnostic, Span};

use crate::rules::{UnitContext, check_strict_add};
use crate::traits::{GradingGroup, PauliGrading};
use crate::ty::{AnyonCharge, ChargeSet, GradeSet, PauliGrade, StrictIndices};

/// Bitmask of operator algebra families present in an operator's tensor factors.
///
/// Replaces a single boolean `modes` flag so Pauli, fermion (CAR), boson (CCR), Majorana,
/// spin-$S$, ℤ_N parafermion, and non-abelian group-qudit factors remain distinguishable under tensor
/// products and sums.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct AlgFactors(pub u8);

impl AlgFactors {
    pub const EMPTY: Self = Self(0);
    pub const PAULI: Self = Self(1 << 0);
    pub const FERMION: Self = Self(1 << 1);
    pub const BOSON: Self = Self(1 << 2);
    pub const MAJORANA: Self = Self(1 << 3);
    pub const SPIN: Self = Self(1 << 4);
    pub const GROUP_QUDIT: Self = Self(1 << 5);
    pub const PARAFERMION: Self = Self(1 << 6);

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    /// True if any non-Pauli operator factor (fermion, boson, Majorana, spin, group qudit)
    /// is present, so the Pauli bicharacter alone cannot decide exchange with another
    /// non-Pauli operator.
    pub const fn has_non_pauli(self) -> bool {
        (self.0 & !Self::PAULI.0) != 0
    }
}

/// Fermion parity sectors present in an operator (a non-empty subset of `{Even, Odd}`).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ParitySet {
    #[default]
    Even,
    Odd,
    Mixed,
}

impl ParitySet {
    pub const fn from_grade(grade: Grade) -> Self {
        match grade {
            Grade::Even => Self::Even,
            Grade::Odd => Self::Odd,
        }
    }

    pub const fn from_opt_grade(grade: Option<Grade>) -> Self {
        match grade {
            Some(Grade::Even) => Self::Even,
            Some(Grade::Odd) => Self::Odd,
            None => Self::Mixed,
        }
    }

    pub const fn is_even(self) -> bool {
        matches!(self, Self::Even)
    }

    pub const fn is_odd(self) -> bool {
        matches!(self, Self::Odd)
    }

    /// True if the operator has an even-parity component (purely even or mixed).
    pub const fn contains_even(self) -> bool {
        matches!(self, Self::Even | Self::Mixed)
    }

    /// Tensor product of parity sectors.
    pub const fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::Even, x) | (x, Self::Even) => x,
            (Self::Odd, Self::Odd) => Self::Even,
            (Self::Mixed, _) | (_, Self::Mixed) => Self::Mixed,
        }
    }

    /// Direct sum of parity sectors.
    pub const fn union(self, other: Self) -> Self {
        match (self, other) {
            (Self::Even, Self::Even) => Self::Even,
            (Self::Odd, Self::Odd) => Self::Odd,
            _ => Self::Mixed,
        }
    }
}

/// Representation labels of an operator, one per grading symmetry.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Reps {
    /// Character of the Pauli grading group ℤ₂^{2n}; a direct sum when mixed.
    pub pauli: GradeSet,
    /// Algebra families present in this operator (Pauli, fermion, boson, Majorana, spin,
    /// group qudit). The Pauli bicharacter only covers the Pauli factor.
    #[serde(default)]
    pub factors: AlgFactors,
    /// Fermion parity sectors present in this operator (`Even`, `Odd`, or `Mixed`).
    pub parity: ParitySet,
    /// Element of the fusion ring: the anyon charge, a direct sum of channels.
    pub anyon: ChargeSet,
    /// Dimension, 𝒫/𝒯 characters and O(3) vector type: superselected labels.
    pub spacetime: StrictIndices,
}

/// What the Pauli bicharacter says about the exchange of two operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exchange {
    /// Every pair of components exchanges with this phase.
    Uniform(Phase),
    /// Components exchange with different phases.
    Mixed,
    /// The bicharacter cannot see the exchange (both operators contain mode factors).
    Unknown,
}

impl Default for Reps {
    fn default() -> Self {
        Self::trivial()
    }
}

impl Reps {
    /// The trivial representation in every component (the identity operator).
    pub fn trivial() -> Self {
        Self {
            pauli: GradeSet::identity(),
            factors: AlgFactors::EMPTY,
            parity: ParitySet::Even,
            anyon: ChargeSet::trivial(),
            spacetime: StrictIndices::default(),
        }
    }

    /// True if this operator contains any non-Pauli mode/algebra factor.
    pub const fn has_modes(&self) -> bool {
        self.factors.has_non_pauli()
    }

    pub fn transition_word(&self) -> Option<&PauliGrade> {
        let grade = self.pauli.as_single()?;
        matches!(self.exchange(self), Exchange::Uniform(Phase::One)).then_some(grade)
    }

    /// A single fermion mode `c` / `c†`: parity-odd, trivial in every other component.
    pub fn fermion_mode() -> Self {
        Self {
            factors: AlgFactors::FERMION,
            parity: ParitySet::Odd,
            ..Self::trivial()
        }
    }

    /// A single boson mode `b` / `b†`: parity-even, non-Pauli mode factor.
    pub fn boson_mode() -> Self {
        Self {
            factors: AlgFactors::BOSON,
            parity: ParitySet::Even,
            ..Self::trivial()
        }
    }

    /// A single Majorana mode `γ`: parity-odd, non-Pauli mode factor.
    pub fn majorana_mode() -> Self {
        Self {
            factors: AlgFactors::MAJORANA,
            parity: ParitySet::Odd,
            ..Self::trivial()
        }
    }

    /// A single spin-$S$ generator `Sᵃ`: parity-even, non-Pauli mode factor.
    pub fn spin_mode() -> Self {
        Self {
            factors: AlgFactors::SPIN,
            parity: ParitySet::Even,
            ..Self::trivial()
        }
    }

    /// A single ℤ_N parafermion `χ`: parity-even (odd only for N = 2, refined by the
    /// caller), non-Pauli mode factor.
    pub fn parafermion_mode() -> Self {
        Self {
            factors: AlgFactors::PARAFERMION,
            parity: ParitySet::Even,
            ..Self::trivial()
        }
    }

    /// A Pauli operator with a definite grade and charge.
    pub fn pauli(grade: PauliGrade, charge: AnyonCharge) -> Self {
        Self {
            pauli: GradeSet::Single(grade),
            factors: AlgFactors::PAULI,
            anyon: ChargeSet::Single(charge),
            ..Self::trivial()
        }
    }

    /// Representation content of a product: the tensor product in every ring.
    pub fn tensor<T: AnyonTheory>(&self, other: &Self, theory: &T) -> Self {
        let pauli = if self.pauli.is_unknown() || other.pauli.is_unknown() {
            GradeSet::unknown()
        } else {
            GradeSet::from_grades(
                self.pauli
                    .elems()
                    .flat_map(|ga| other.pauli.elems().map(move |gb| PauliGrading::add(ga, gb))),
            )
        };
        Self {
            pauli,
            factors: self.factors.union(other.factors),
            parity: crate::ChargeTheory::fuse(
                &crate::traits::ParityCharges,
                &self.parity,
                &other.parity,
            )[0],
            anyon: self.anyon.fuse_pairwise(theory, &other.anyon),
            spacetime: self.spacetime.mul(&other.spacetime),
        }
    }

    /// Representation content of the adjoint: the dual in the fusion ring. The Pauli
    /// grade, the parity and the spacetime characters are real, hence self-dual.
    pub fn dual<T: AnyonTheory>(&self, theory: &T) -> Self {
        Self {
            anyon: self.anyon.dual_in(theory),
            ..self.clone()
        }
    }

    /// Representation content of a sum: the direct sum in every ring. Spacetime labels
    /// are superselected (`E0510`, `E0521`, `E0520` when they differ). A sum of distinct
    /// parity sectors is recorded as [`ParitySet::Mixed`], so `T-Ham` still rejects it while
    /// superselection does not falsely certify a zero expectation value.
    pub fn direct_sum(
        &self,
        other: &Self,
        units: &UnitContext,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        Ok(Self {
            pauli: self.pauli.union(&other.pauli),
            factors: self.factors.union(other.factors),
            parity: self.parity.union(other.parity),
            anyon: self.anyon.union(&other.anyon),
            spacetime: check_strict_add(units, &self.spacetime, &other.spacetime, span)?,
        })
    }

    /// The exchange phase of `self` past `other` according to the Pauli bicharacter.
    ///
    /// When exactly one operand contains mode factors the bicharacter is still exact:
    /// Pauli operators are parity-even and act on another tensor factor, so they commute
    /// with every mode operator.
    pub fn exchange(&self, other: &Self) -> Exchange {
        if self.has_modes() && other.has_modes() {
            return Exchange::Unknown;
        }
        if self.factors.contains(AlgFactors::GROUP_QUDIT)
            || other.factors.contains(AlgFactors::GROUP_QUDIT)
        {
            return Exchange::Unknown;
        }
        let mut common: Option<Phase> = None;
        for ga in self.pauli.elems() {
            for gb in other.pauli.elems() {
                let eps = PauliGrading::comm_factor(ga, gb);
                match common {
                    None => common = Some(eps),
                    Some(prev) if prev != eps => return Exchange::Mixed,
                    Some(_) => {}
                }
            }
        }
        common.map_or(Exchange::Mixed, Exchange::Uniform)
    }

    /// Whether `[self, other]` (`anti = false`) or `[self, other]₊` vanishes.
    ///
    /// `Some(true)` certifies zero, `Some(false)` certifies nonzero, `None` is unknown.
    /// Two Pauli operators are decided exactly. With one mode operand only "zero" is
    /// certain, since the mode factor may itself vanish (`c c = 0`); with two the bracket
    /// is left to the normal form.
    pub fn bracket_vanishes(&self, other: &Self, anti: bool) -> Option<bool> {
        let target = if anti { Phase::MinusOne } else { Phase::One };
        let verdict = match self.exchange(other) {
            Exchange::Unknown => return None,
            Exchange::Uniform(eps) => match (self.pauli.as_single(), other.pauli.as_single()) {
                (Some(_), Some(_)) => Some(eps == target),
                _ => (eps == target).then_some(true),
            },
            Exchange::Mixed => None,
        };
        if self.has_modes() || other.has_modes() {
            verdict.filter(|&z| z)
        } else {
            verdict
        }
    }

    /// Whether the superselected components (fermion parity and anyon charge) contain
    /// the trivial representation. When they do not, every expectation value of the
    /// operator vanishes: no physical state mixes parity or topological sectors.
    ///
    /// The Pauli grading is not consulted: it is a grading of the algebra, not a symmetry
    /// of states.
    pub fn superselection_allows<T: AnyonTheory>(&self, theory: &T) -> bool {
        self.parity.contains_even() && self.anyon.net_charges(theory).iter().any(|q| q.0 == 0)
    }
}
