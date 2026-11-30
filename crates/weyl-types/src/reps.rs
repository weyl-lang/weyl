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
use weyl_syntax::{Diagnostic, Span};
use weyl_topo::AnyonTheory;

use crate::rules::{UnitContext, check_strict_add};
use crate::traits::{GradingGroup, PauliGrading};
use crate::ty::{AnyonCharge, ChargeSet, GradeSet, Parity, PauliGrade, StrictIndices};

/// Representation labels of an operator, one per grading symmetry.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Reps {
    /// Character of the Pauli grading group ℤ₂^{2n}; a direct sum when mixed.
    pub pauli: GradeSet,
    /// The operator contains a fermion, boson or Majorana mode factor. The Pauli grading
    /// then covers only the Pauli (spin) factor and says nothing about how the mode
    /// factors exchange: a missing grade means "unknown", never "commutes". Bosons are
    /// parity-even with identity grade, so `parity` alone cannot tell them from Pauli
    /// operators.
    #[serde(default)]
    pub modes: bool,
    /// Fermion parity character.
    pub parity: Grade,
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
            modes: false,
            parity: Grade::Even,
            anyon: ChargeSet::trivial(),
            spacetime: StrictIndices::default(),
        }
    }

    /// A single fermion mode `c` / `c†`: parity-odd, trivial in every other component.
    pub fn fermion_mode() -> Self {
        Self {
            modes: true,
            parity: Grade::Odd,
            ..Self::trivial()
        }
    }

    /// A Pauli operator with a definite grade and charge.
    pub fn pauli(grade: PauliGrade, charge: AnyonCharge) -> Self {
        Self {
            pauli: GradeSet::Single(grade),
            anyon: ChargeSet::Single(charge),
            ..Self::trivial()
        }
    }

    /// Representation content of a product: the tensor product in every ring.
    pub fn tensor<T: AnyonTheory>(&self, other: &Self, theory: &T) -> Self {
        let mut pauli: Option<GradeSet> = None;
        for ga in self.pauli.elems() {
            for gb in other.pauli.elems() {
                let sum = GradeSet::Single(PauliGrading::add(ga, gb));
                pauli = Some(match pauli {
                    None => sum,
                    Some(acc) => acc.union(&sum),
                });
            }
        }
        let (a, b) = (&self.spacetime, &other.spacetime);
        let mut dim = [0i8; 4];
        for (i, d) in dim.iter_mut().enumerate() {
            *d = a.dim[i].saturating_add(b.dim[i]);
        }
        Self {
            pauli: pauli.unwrap_or_else(GradeSet::identity),
            modes: self.modes || other.modes,
            parity: self.parity.combine(other.parity),
            anyon: self.anyon.fuse_pairwise(theory, &other.anyon),
            spacetime: StrictIndices {
                dim,
                vector_kind: a.vector_kind.mul(b.vector_kind),
                t_parity: combine_parity(a.t_parity, b.t_parity),
                p_parity: combine_parity(a.p_parity, b.p_parity),
            },
        }
    }

    /// Representation content of a sum: the direct sum in every ring. Spacetime labels
    /// are superselected (`E0510`, `E0521`, `E0520` when they differ). A sum of parity
    /// sectors is recorded as odd, which is conservative for every rule that reads it.
    #[allow(clippy::result_large_err)]
    pub fn direct_sum(
        &self,
        other: &Self,
        units: &UnitContext,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        Ok(Self {
            pauli: self.pauli.union(&other.pauli),
            modes: self.modes || other.modes,
            parity: if self.parity == other.parity {
                self.parity
            } else {
                Grade::Odd
            },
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
        if self.modes && other.modes {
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
        if self.modes || other.modes {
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
        self.parity == Grade::Even && self.anyon.net_charges(theory).iter().any(|q| q.0 == 0)
    }
}

fn combine_parity(a: Option<Parity>, b: Option<Parity>) -> Option<Parity> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.combine(y)),
        _ => None,
    }
}
