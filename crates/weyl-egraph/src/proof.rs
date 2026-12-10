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

use crate::egraph::{
    RULE_ADJ_EVAL, RULE_BRACKET_PHASE, RULE_BRACKET_SYM, RULE_COMM_EVAL, RULE_PAULI_MUL,
    RULE_PHASE_FLATTEN, RULE_PHASE_PULL, RULE_SORT_DISJOINT, RULE_WORD_FLATTEN, RULE_ZERO_ABSORB,
};

pub const RULE_PHASE_FOLD: &str = "phase-fold";
pub const RULE_ORBIT_SHIFT: &str = "orbit-shift";
pub const RULE_COEFF_NORMAL: &str = "coeff-normal";
pub const RULE_DROP_ZERO: &str = "drop-zero";
pub const RULE_MERGE_COEFF: &str = "merge-coeff";
pub const RULE_FACTOR_SCALAR: &str = "factor-scalar";
/// A rewrite proposed from outside the built-in search.
pub const RULE_EXTERNAL: &str = "external-candidate";

/// Every rule a proof may cite.
pub const KNOWN_RULES: [&str; 17] = [
    RULE_PAULI_MUL,
    RULE_SORT_DISJOINT,
    RULE_PHASE_FLATTEN,
    RULE_WORD_FLATTEN,
    RULE_PHASE_PULL,
    RULE_ADJ_EVAL,
    RULE_COMM_EVAL,
    RULE_ZERO_ABSORB,
    RULE_BRACKET_SYM,
    RULE_BRACKET_PHASE,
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

/// Exact original-space witness showing where two SIR models diverge in normal form.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NormalFormCounterexample {
    pub region: u32,
    /// `"H0"` for unperturbed terms, `"V"` for perturbation terms.
    pub part: String,
    /// Canonical local Pauli word (empty string for the identity operator).
    pub word: String,
    pub expected_real: String,
    pub expected_imag: String,
    pub got_real: String,
    pub got_imag: String,
    /// Exact difference `got - expected` (real part).
    pub delta_real: String,
    /// Exact difference `got - expected` (imaginary part).
    pub delta_imag: String,
}

impl NormalFormCounterexample {
    fn summary(&self) -> String {
        format!("region {} {} [{}]", self.region, self.part, self.word)
    }
}

/// Exact witness showing which type/selection-rule invariant a candidate rewrite violated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypeMismatchCounterexample {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template: Option<String>,
    /// Invariant kind: `"hermiticity"`, `"region"`, `"pauli_grade"`,
    /// `"geometry_or_topo"`, or `"delta_q"`.
    pub check: String,
    pub expected: String,
    pub got: String,
    pub detail: String,
}

/// Structured original-space counterexample returned on rewrite rejection (CEGAR feedback).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RewriteCounterexample {
    NormalFormMismatch(NormalFormCounterexample),
    TypeMismatch(TypeMismatchCounterexample),
    UnknownRule {
        rule: String,
        known_rules: Vec<String>,
    },
}

/// Why a rewrite was rejected.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RewriteRejection {
    /// The proof cites a rule the kernel does not know.
    UnknownRule(String),
    /// The two models differ as operators; carries the exact normal-form witness.
    NotEquivalent(Box<NormalFormCounterexample>),
    /// An output template's type tags or selection rules do not match what it replaces.
    TypeNotPreserved(Box<TypeMismatchCounterexample>),
}

impl RewriteRejection {
    fn not_equivalent(witness: NormalFormCounterexample) -> Self {
        Self::NotEquivalent(Box::new(witness))
    }

    fn type_not_preserved(witness: TypeMismatchCounterexample) -> Self {
        Self::TypeNotPreserved(Box::new(witness))
    }

    /// Structured counterexample suitable for feeding back into an external proposer / LLM.
    pub fn counterexample(&self) -> RewriteCounterexample {
        match self {
            Self::UnknownRule(rule) => RewriteCounterexample::UnknownRule {
                rule: rule.clone(),
                known_rules: KNOWN_RULES.iter().map(|r| (*r).to_string()).collect(),
            },
            Self::NotEquivalent(witness) => {
                RewriteCounterexample::NormalFormMismatch((**witness).clone())
            }
            Self::TypeNotPreserved(witness) => {
                RewriteCounterexample::TypeMismatch((**witness).clone())
            }
        }
    }
}

impl std::fmt::Display for RewriteRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownRule(r) => write!(f, "proof cites unknown rule `{r}`"),
            Self::NotEquivalent(w) => write!(f, "models differ in normal form at {}", w.summary()),
            Self::TypeNotPreserved(w) => write!(f, "type not preserved: {}", w.detail),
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
    /// Unperturbed (`H0`) templates are referenced by name in particle-sector resolution,
    /// so their names must be preserved across rewrites and merges.
    pub unperturbed_name: Option<String>,
    pub axes: Vec<String>,
    /// For bulk templates (`region == 0`), the sorted non-bulk region classes specialized
    /// under the same template name (which exclude the bulk template from those rows).
    pub exclusions: Vec<u32>,
    /// Original `(y_offset, sublattice)` placement footprint before same-site Pauli
    /// cancellation, which governs which rows of an open strip a template can occupy.
    pub placement_footprint: Vec<(i32, SmolStr)>,
    pub word: Vec<(i64, i32, SmolStr, u8)>,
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
    let raw_dx = if periodic_x {
        word.iter().map(|((off, _), _)| off.0[0]).min().unwrap_or(0)
    } else {
        0
    };
    let dx = if raw_dx != 0
        && word
            .iter()
            .all(|((off, _), _)| off.0[0].checked_sub(raw_dx).is_some())
    {
        raw_dx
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

fn specialized_regions_by_name(model: &SirModel) -> BTreeMap<&str, Vec<u32>> {
    let mut map: BTreeMap<&str, BTreeSet<u32>> = BTreeMap::new();
    for t in &model.terms {
        if t.orbit.region_class.0 != 0 {
            map.entry(t.name.as_str())
                .or_default()
                .insert(t.orbit.region_class.0);
        }
    }
    map.into_iter()
        .map(|(k, v)| (k, v.into_iter().collect()))
        .collect()
}

fn word_key_shifted(word: &CanonWord, template: &TermTemplate) -> Vec<(i64, i32, SmolStr, u8)> {
    let periodic_x = template.orbit.translation_axes.iter().any(|a| a == "x");
    let dx = if periodic_x {
        word.iter()
            .map(|((off, _), _)| i64::from(off.0[0]))
            .min()
            .unwrap_or(0)
    } else {
        0
    };
    let mut out: Vec<(i64, i32, SmolStr, u8)> = word
        .iter()
        .map(|((off, sub), ax)| {
            (
                i64::from(off.0[0]) - dx,
                off.0[1],
                sub.clone(),
                axis_rank(*ax),
            )
        })
        .collect();
    out.sort();
    out
}

/// Exact normal form of a model: canonical local word → (real, imaginary) coefficient.
pub fn normal_form(model: &SirModel) -> BTreeMap<NormalKey, (ParamPoly, ParamPoly)> {
    let zero = || ParamPoly { terms: Vec::new() };
    let spec_by_name = specialized_regions_by_name(model);
    let mut out: BTreeMap<NormalKey, (ParamPoly, ParamPoly)> = BTreeMap::new();
    for t in &model.terms {
        let (phase, word) = canonical_word(t);
        let word = word_key_shifted(&word, t);
        let mut axes: Vec<String> = t
            .orbit
            .translation_axes
            .iter()
            .map(|a| format!("{a:?}"))
            .collect();
        axes.sort();
        axes.dedup();
        let exclusions = if t.orbit.region_class.0 == 0 {
            spec_by_name
                .get(t.name.as_str())
                .cloned()
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let key = NormalKey {
            region: t.orbit.region_class,
            is_unperturbed: t.tags.is_unperturbed,
            unperturbed_name: t.tags.is_unperturbed.then(|| t.name.to_string()),
            axes,
            exclusions,
            placement_footprint: template_placement_footprint(t),
            word,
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

fn format_word(key: &NormalKey) -> String {
    key.word
        .iter()
        .map(|(x, y, sub, ax)| format!("{}@({x},{y})[{sub}]", ["X", "Y", "Z"][*ax as usize]))
        .collect::<Vec<_>>()
        .join(" · ")
}

fn describe(key: &NormalKey) -> String {
    format!(
        "region {} {} [{}]",
        key.region.0,
        if key.is_unperturbed { "H0" } else { "V" },
        format_word(key)
    )
}

fn format_site_map(map: &BTreeMap<Site, PauliAxis>) -> String {
    map.iter()
        .map(|((off, sub), ax)| format!("{ax}@({},{})[{sub}]", off.0[0], off.0[1]))
        .collect::<Vec<_>>()
        .join(" · ")
}

fn poly_sub(a: &ParamPoly, b: &ParamPoly) -> ParamPoly {
    poly_add(a, &poly_scale(b, -1))
}

fn template_placement_footprint(t: &TermTemplate) -> Vec<(i32, SmolStr)> {
    if t.orbit.region_class.0 != 0 {
        return Vec::new();
    }
    let mut fp: Vec<(i32, SmolStr)> = t
        .local
        .factors
        .iter()
        .map(|f| (f.offset.0[1], f.sublattice.clone()))
        .collect();
    fp.sort();
    fp.dedup();
    fp
}

fn template_normal_key(t: &TermTemplate, spec_by_name: &BTreeMap<&str, Vec<u32>>) -> NormalKey {
    let (_, word) = canonical_word(t);
    let word = word_key_shifted(&word, t);
    let mut axes: Vec<String> = t
        .orbit
        .translation_axes
        .iter()
        .map(|a| format!("{a:?}"))
        .collect();
    axes.sort();
    axes.dedup();
    let exclusions = if t.orbit.region_class.0 == 0 {
        spec_by_name
            .get(t.name.as_str())
            .cloned()
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    NormalKey {
        region: t.orbit.region_class,
        is_unperturbed: t.tags.is_unperturbed,
        unperturbed_name: t.tags.is_unperturbed.then(|| t.name.to_string()),
        axes,
        exclusions,
        placement_footprint: template_placement_footprint(t),
        word,
    }
}

fn delta_q_set(model: &SirModel) -> BTreeMap<NormalKey, BTreeSet<String>> {
    let spec_by_name = specialized_regions_by_name(model);
    let mut out: BTreeMap<NormalKey, BTreeSet<String>> = BTreeMap::new();
    for t in &model.terms {
        let key = template_normal_key(t, &spec_by_name);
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

fn strict_reps_set(model: &SirModel) -> BTreeMap<NormalKey, BTreeSet<String>> {
    let spec_by_name = specialized_regions_by_name(model);
    let mut out: BTreeMap<NormalKey, BTreeSet<String>> = BTreeMap::new();
    for t in &model.terms {
        let key = template_normal_key(t, &spec_by_name);
        let slot = out.entry(key).or_default();
        if let Some(op) = &t.tags.op_ty {
            slot.insert(format!(
                "herm:{:?}|alg:{:?}|spacetime:{:?}|parity:{:?}|anyon:{:?}|factors:{:?}",
                t.tags.herm,
                op.alg,
                op.reps.spacetime,
                op.reps.parity,
                op.reps.anyon,
                op.reps.factors
            ));
        } else {
            slot.insert(format!("herm:{:?}|none", t.tags.herm));
        }
    }
    out
}

/// Type preservation for one output template: the tags describe
/// the operator the template actually is.
fn check_template_type(t: &TermTemplate) -> Result<(), RewriteRejection> {
    let (phase, word) = canonical_word(t);
    // A Pauli word with a real coefficient is Hermitian; one with an imaginary phase is anti-Hermitian.
    if t.tags.herm == Herm::Herm && !phase.is_real() {
        let detail = format!(
            "template `{}` is tagged Hermitian but carries phase {phase}",
            t.name
        );
        return Err(RewriteRejection::type_not_preserved(
            TypeMismatchCounterexample {
                template: Some(t.name.to_string()),
                check: "hermiticity".to_string(),
                expected: "real phase (1 or -1)".to_string(),
                got: phase.to_string(),
                detail,
            },
        ));
    }
    if t.tags.herm == Herm::AntiHerm && phase.is_real() {
        let detail = format!(
            "template `{}` is tagged AntiHermitian but carries real phase {phase}",
            t.name
        );
        return Err(RewriteRejection::type_not_preserved(
            TypeMismatchCounterexample {
                template: Some(t.name.to_string()),
                check: "hermiticity".to_string(),
                expected: "imaginary phase (i or -i)".to_string(),
                got: phase.to_string(),
                detail,
            },
        ));
    }
    if let Some(op) = &t.tags.op_ty {
        if op.herm != t.tags.herm {
            let detail = format!(
                "template `{}` is tagged {:?} but its operator type says {:?}",
                t.name, t.tags.herm, op.herm
            );
            return Err(RewriteRejection::type_not_preserved(
                TypeMismatchCounterexample {
                    template: Some(t.name.to_string()),
                    check: "hermiticity".to_string(),
                    expected: format!("{:?}", op.herm),
                    got: format!("{:?}", t.tags.herm),
                    detail,
                },
            ));
        }
        if op.supp.region != t.orbit.region_class {
            let detail = format!(
                "template `{}` lives in region {} but its type says {}",
                t.name, t.orbit.region_class.0, op.supp.region.0
            );
            return Err(RewriteRejection::type_not_preserved(
                TypeMismatchCounterexample {
                    template: Some(t.name.to_string()),
                    check: "region".to_string(),
                    expected: format!("region {}", t.orbit.region_class.0),
                    got: format!("region {}", op.supp.region.0),
                    detail,
                },
            ));
        }
        for (site, _) in &word {
            if !op.supp.sites.contains(site) {
                let detail = format!(
                    "template `{}` acts on site ({},{})[{}] which is missing from its declared support",
                    t.name, site.0.0[0], site.0.0[1], site.1
                );
                return Err(RewriteRejection::type_not_preserved(
                    TypeMismatchCounterexample {
                        template: Some(t.name.to_string()),
                        check: "support_sites".to_string(),
                        expected: format!("({},{})[{}]", site.0.0[0], site.0.0[1], site.1),
                        got: format!("{} sites", op.supp.sites.len()),
                        detail,
                    },
                ));
            }
        }
        match &op.reps.pauli {
            GradeSet::Single(grade) => {
                let from_type: BTreeMap<Site, PauliAxis> =
                    grade.factors.iter().map(|(k, v)| (k.clone(), *v)).collect();
                let from_local: BTreeMap<Site, PauliAxis> = word.into_iter().collect();
                if from_type != from_local {
                    let detail = format!(
                        "template `{}` has a local operator different from its type's grade",
                        t.name
                    );
                    return Err(RewriteRejection::type_not_preserved(
                        TypeMismatchCounterexample {
                            template: Some(t.name.to_string()),
                            check: "pauli_grade".to_string(),
                            expected: format_site_map(&from_local),
                            got: format_site_map(&from_type),
                            detail,
                        },
                    ));
                }
            }
            GradeSet::Mixed(_) => {
                let from_local: BTreeMap<Site, PauliAxis> = word.into_iter().collect();
                let detail = format!(
                    "template `{}` is a single Pauli word but its type carries a mixed Pauli grade",
                    t.name
                );
                return Err(RewriteRejection::type_not_preserved(
                    TypeMismatchCounterexample {
                        template: Some(t.name.to_string()),
                        check: "pauli_grade".to_string(),
                        expected: format_site_map(&from_local),
                        got: "Mixed".to_string(),
                        detail,
                    },
                ));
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

    let zero = ParamPoly { terms: Vec::new() };
    let (nf_before, nf_after) = (normal_form(before), normal_form(after));
    for key in nf_before.keys().chain(nf_after.keys()) {
        let exp = nf_before.get(key);
        let got = nf_after.get(key);
        if exp != got {
            let (exp_re, exp_im) = exp.map_or((&zero, &zero), |(r, i)| (r, i));
            let (got_re, got_im) = got.map_or((&zero, &zero), |(r, i)| (r, i));
            let delta_re = poly_sub(got_re, exp_re);
            let delta_im = poly_sub(got_im, exp_im);
            return Err(RewriteRejection::not_equivalent(NormalFormCounterexample {
                region: key.region.0,
                part: if key.is_unperturbed {
                    "H0".to_string()
                } else {
                    "V".to_string()
                },
                word: format_word(key),
                expected_real: exp_re.format_human(),
                expected_imag: exp_im.format_human(),
                got_real: got_re.format_human(),
                got_imag: got_im.format_human(),
                delta_real: delta_re.format_human(),
                delta_imag: delta_im.format_human(),
            }));
        }
    }

    // The rewrite may not move the model to another geometry, topological order, or fermion SW model.
    if before.geometry != after.geometry || before.topo != after.topo {
        let detail = "geometry or topological data changed".to_string();
        return Err(RewriteRejection::type_not_preserved(
            TypeMismatchCounterexample {
                template: None,
                check: "geometry_or_topo".to_string(),
                expected: format!("geometry={:?}, topo={:?}", before.geometry, before.topo),
                got: format!("geometry={:?}, topo={:?}", after.geometry, after.topo),
                detail,
            },
        ));
    }
    if before.fermi != after.fermi {
        let detail = "fermion SW model definitions changed".to_string();
        return Err(RewriteRejection::type_not_preserved(
            TypeMismatchCounterexample {
                template: None,
                check: "fermi".to_string(),
                expected: format!("{} fermion model(s)", before.fermi.len()),
                got: format!("{} fermion model(s)", after.fermi.len()),
                detail,
            },
        ));
    }
    for t in &after.terms {
        check_template_type(t)?;
    }
    // The ΔQ selection rule and strict representation indices of every surviving local
    // operator are unchanged (bulk exclusions are part of NormalKey itself).
    let (dq_before, dq_after) = (delta_q_set(before), delta_q_set(after));
    let (reps_before, reps_after) = (strict_reps_set(before), strict_reps_set(after));
    for key in nf_after.keys() {
        if dq_before.get(key) != dq_after.get(key) {
            let expected = dq_before
                .get(key)
                .map(|s| s.iter().cloned().collect::<Vec<_>>().join(", "))
                .unwrap_or_default();
            let got = dq_after
                .get(key)
                .map(|s| s.iter().cloned().collect::<Vec<_>>().join(", "))
                .unwrap_or_default();
            let detail = format!("ΔQ selection rule changed at {}", describe(key));
            return Err(RewriteRejection::type_not_preserved(
                TypeMismatchCounterexample {
                    template: Some(describe(key)),
                    check: "delta_q".to_string(),
                    expected,
                    got,
                    detail,
                },
            ));
        }
        if reps_before.get(key) != reps_after.get(key) {
            let expected = reps_before
                .get(key)
                .map(|s| s.iter().cloned().collect::<Vec<_>>().join(", "))
                .unwrap_or_default();
            let got = reps_after
                .get(key)
                .map(|s| s.iter().cloned().collect::<Vec<_>>().join(", "))
                .unwrap_or_default();
            let detail = format!("strict representation tags changed at {}", describe(key));
            return Err(RewriteRejection::type_not_preserved(
                TypeMismatchCounterexample {
                    template: Some(describe(key)),
                    check: "spacetime_reps".to_string(),
                    expected,
                    got,
                    detail,
                },
            ));
        }
    }
    Ok(())
}
