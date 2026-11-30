//! Trusted equivalence checker for SIR rewrites.
//!
//! The checker does not trust whoever produced a rewrite: not the e-graph search, and not a
//! model submitting candidates through `weyl.rewrite.propose`. It expands both models to a
//! normal form (a linear combination of canonical local Pauli words with exact polynomial
//! coefficients) and accepts only when the two are identical and the output templates still
//! carry the types of what they replace.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use smol_str::SmolStr;
use weyl_canonical::{PauliAxis, Phase};
use weyl_hir::query::{poly_add, poly_scale};
use weyl_hir::{ParamPoly, SirModel, TermTemplate};
use weyl_types::{CellOffset, GradeSet, Herm, RegionClassId};

use crate::egraph::{RULE_PAULI_MUL, RULE_PHASE_FLATTEN, RULE_SORT_DISJOINT};

pub const RULE_PHASE_FOLD: &str = "phase-fold";
pub const RULE_ORBIT_SHIFT: &str = "orbit-shift";
pub const RULE_COEFF_NORMAL: &str = "coeff-normal";
pub const RULE_DROP_ZERO: &str = "drop-zero";
pub const RULE_MERGE_COEFF: &str = "merge-coeff";
pub const RULE_FACTOR_SCALAR: &str = "factor-scalar";
/// A rewrite proposed from outside the built-in search.
pub const RULE_EXTERNAL: &str = "external-candidate";

/// Every rule a proof may cite.
pub const KNOWN_RULES: [&str; 10] = [
    RULE_PAULI_MUL,
    RULE_SORT_DISJOINT,
    RULE_PHASE_FLATTEN,
    RULE_PHASE_FOLD,
    RULE_ORBIT_SHIFT,
    RULE_COEFF_NORMAL,
    RULE_DROP_ZERO,
    RULE_MERGE_COEFF,
    RULE_FACTOR_SCALAR,
    RULE_EXTERNAL,
];

/// One rewrite step of a proof trace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProofStep {
    pub rule: String,
    /// Name of the template the step acts on.
    pub template: String,
    pub before: String,
    pub after: String,
}

/// Step-by-step rewrite trace plus the verdict of the trusted checker.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EquivalenceProof {
    pub steps: Vec<ProofStep>,
    /// Set only by [`verify_sir_equivalence`] succeeding.
    pub verified: bool,
}

impl EquivalenceProof {
    /// Names of the rules the trace applies, in order.
    pub fn rules_applied(&self) -> Vec<&str> {
        self.steps.iter().map(|s| s.rule.as_str()).collect()
    }
}

/// Why a rewrite was rejected.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RewriteRejection {
    /// The proof cites a rule the kernel does not know.
    UnknownRule(String),
    /// The two models differ as operators; the string names a local word that differs.
    NotEquivalent(String),
    /// An output template's type tags do not match the operator it stands for.
    TypeNotPreserved(String),
}

impl std::fmt::Display for RewriteRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownRule(r) => write!(f, "proof cites unknown rule `{r}`"),
            Self::NotEquivalent(w) => write!(f, "models differ in normal form at {w}"),
            Self::TypeNotPreserved(w) => write!(f, "type not preserved: {w}"),
        }
    }
}

type Site = (CellOffset, SmolStr);

/// Canonical local word: sorted sites, one axis each.
pub type CanonWord = Vec<(Site, PauliAxis)>;

/// Key of a normal-form entry: where the template lives, which part of the Hamiltonian it
/// belongs to, and its canonical local operator.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct NormalKey {
    pub region: RegionClassId,
    pub is_unperturbed: bool,
    pub word: Vec<(i32, i32, SmolStr, u8)>,
}

fn axis_rank(a: PauliAxis) -> u8 {
    match a {
        PauliAxis::X => 0,
        PauliAxis::Y => 1,
        PauliAxis::Z => 2,
    }
}

/// Multiply out a template's factors in order: same-site factors combine with their phase,
/// different sites commute.
pub fn canonical_word(template: &TermTemplate) -> (Phase, CanonWord) {
    let mut phase = Phase::One;
    let mut sites: BTreeMap<Site, PauliAxis> = BTreeMap::new();
    for f in &template.local.factors {
        let key = (f.offset, f.sublattice.clone());
        match sites.get(&key).copied() {
            None => {
                sites.insert(key, f.axis);
            }
            Some(prev) => {
                let (p, prod) = prev.mul(f.axis);
                phase = phase * p;
                match prod {
                    Some(axis) => {
                        sites.insert(key, axis);
                    }
                    None => {
                        sites.remove(&key);
                    }
                }
            }
        }
    }
    (phase, sites.into_iter().collect())
}

/// Shift a word along the periodic direction so its leftmost site sits in cell `x = 0`.
///
/// Only `x` is normalized: a template summed over a periodic orbit is unchanged by a
/// translation along it, whereas shifting along an open direction would move the sum across
/// region classes.
pub fn shift_to_origin(word: &CanonWord, template: &TermTemplate) -> (CanonWord, i32) {
    let periodic_x = template.orbit.translation_axes.iter().any(|a| a == "x");
    let dx = if periodic_x {
        word.iter().map(|((off, _), _)| off.0[0]).min().unwrap_or(0)
    } else {
        0
    };
    let mut shifted: CanonWord = word
        .iter()
        .map(|((off, sub), ax)| ((CellOffset::new(off.0[0] - dx, off.0[1]), sub.clone()), *ax))
        .collect();
    shifted.sort();
    (shifted, dx)
}

/// Exact normal form of a model: canonical local word → (real, imaginary) coefficient.
pub fn normal_form(model: &SirModel) -> BTreeMap<NormalKey, (ParamPoly, ParamPoly)> {
    let zero = || ParamPoly { terms: Vec::new() };
    let mut out: BTreeMap<NormalKey, (ParamPoly, ParamPoly)> = BTreeMap::new();
    for t in &model.terms {
        let (phase, word) = canonical_word(t);
        let (word, _) = shift_to_origin(&word, t);
        let key = NormalKey {
            region: t.orbit.region_class,
            is_unperturbed: t.tags.is_unperturbed,
            word: word
                .iter()
                .map(|((off, sub), ax)| (off.0[0], off.0[1], sub.clone(), axis_rank(*ax)))
                .collect(),
        };
        let coeff = poly_scale(&t.coeff, 1);
        let (re, im) = match phase {
            Phase::One => (coeff, zero()),
            Phase::MinusOne => (poly_scale(&coeff, -1), zero()),
            Phase::I => (zero(), coeff),
            Phase::MinusI => (zero(), poly_scale(&coeff, -1)),
        };
        let slot = out.entry(key).or_insert_with(|| (zero(), zero()));
        slot.0 = poly_add(&slot.0, &re);
        slot.1 = poly_add(&slot.1, &im);
    }
    out.retain(|_, (re, im)| !re.terms.is_empty() || !im.terms.is_empty());
    out
}

fn describe(key: &NormalKey) -> String {
    let word: Vec<String> = key
        .word
        .iter()
        .map(|(x, y, sub, ax)| format!("{}@({x},{y})[{sub}]", ["X", "Y", "Z"][*ax as usize]))
        .collect();
    format!(
        "region {} {} [{}]",
        key.region.0,
        if key.is_unperturbed { "H0" } else { "V" },
        word.join(" · ")
    )
}

fn delta_q_set(model: &SirModel) -> BTreeMap<NormalKey, BTreeSet<String>> {
    let mut out: BTreeMap<NormalKey, BTreeSet<String>> = BTreeMap::new();
    for t in &model.terms {
        let (_, word) = canonical_word(t);
        let (word, _) = shift_to_origin(&word, t);
        let key = NormalKey {
            region: t.orbit.region_class,
            is_unperturbed: t.tags.is_unperturbed,
            word: word
                .iter()
                .map(|((off, sub), ax)| (off.0[0], off.0[1], sub.clone(), axis_rank(*ax)))
                .collect(),
        };
        let slot = out.entry(key).or_default();
        for p in &t.tags.allowed_delta_q_sym {
            slot.insert(format!("{:?}", poly_scale(p, 1).terms));
        }
        for n in &t.tags.allowed_delta_q {
            slot.insert(format!("int:{n}"));
        }
    }
    out
}

/// Type preservation for one output template: the tags describe
/// the operator the template actually is.
fn check_template_type(t: &TermTemplate) -> Result<(), RewriteRejection> {
    let (phase, word) = canonical_word(t);
    // A Pauli word with a real coefficient is Hermitian; one with an imaginary phase is not.
    if t.tags.herm == Herm::Herm && !phase.is_real() {
        return Err(RewriteRejection::TypeNotPreserved(format!(
            "template `{}` is tagged Hermitian but carries phase {phase}",
            t.name
        )));
    }
    if let Some(op) = &t.tags.op_ty {
        if op.supp.region != t.orbit.region_class {
            return Err(RewriteRejection::TypeNotPreserved(format!(
                "template `{}` lives in region {} but its type says {}",
                t.name, t.orbit.region_class.0, op.supp.region.0
            )));
        }
        if let GradeSet::Single(grade) = &op.reps.pauli {
            let from_type: BTreeMap<Site, PauliAxis> =
                grade.factors.iter().map(|(k, v)| (k.clone(), *v)).collect();
            let from_local: BTreeMap<Site, PauliAxis> = word.into_iter().collect();
            if from_type != from_local {
                return Err(RewriteRejection::TypeNotPreserved(format!(
                    "template `{}` has a local operator different from its type's grade",
                    t.name
                )));
            }
        }
    }
    Ok(())
}

/// Trusted check that `after` is the same operator as `before` and keeps its types.
///
/// `proof` is only inspected for well-formedness; equivalence is decided from the two models
/// alone, so a wrong or fabricated trace cannot make an inequivalent rewrite pass.
pub fn verify_sir_equivalence(
    before: &SirModel,
    after: &SirModel,
    proof: &EquivalenceProof,
) -> Result<(), RewriteRejection> {
    for step in &proof.steps {
        if !KNOWN_RULES.contains(&step.rule.as_str()) {
            return Err(RewriteRejection::UnknownRule(step.rule.clone()));
        }
    }

    let (nf_before, nf_after) = (normal_form(before), normal_form(after));
    for key in nf_before.keys().chain(nf_after.keys()) {
        if nf_before.get(key) != nf_after.get(key) {
            return Err(RewriteRejection::NotEquivalent(describe(key)));
        }
    }

    // The rewrite may not move the model to another geometry or topological order.
    if before.geometry != after.geometry || before.topo != after.topo {
        return Err(RewriteRejection::TypeNotPreserved(
            "geometry or topological data changed".to_string(),
        ));
    }
    for t in &after.terms {
        check_template_type(t)?;
    }
    // The ΔQ selection rule of every surviving local operator is unchanged.
    let (dq_before, dq_after) = (delta_q_set(before), delta_q_set(after));
    for key in nf_after.keys() {
        if dq_before.get(key) != dq_after.get(key) {
            return Err(RewriteRejection::TypeNotPreserved(format!(
                "ΔQ selection rule changed at {}",
                describe(key)
            )));
        }
    }
    Ok(())
}
