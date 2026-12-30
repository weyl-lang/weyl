//! SIR equivalence rewriting with checkable proofs.
//!
//! [`SirRewriter::simplify`] normalizes the local operator of every template by bounded
//! equality saturation ([`egraph`]), then folds phases into coefficients, normalizes orbit
//! origins and coefficients, drops zero templates and merges templates with the same local
//! operator. Every rewrite it returns has passed [`verify_sir_equivalence`], the trusted
//! normal-form checker that also gates externally proposed rewrites
//! ([`SirRewriter::accept_candidate`]).

pub mod core_rewrite;
pub mod egraph;
pub mod operator;
pub mod proof;
pub mod trace;

use std::collections::{BTreeMap, BTreeSet};

use smol_str::SmolStr;
use weyl_canonical::Phase;
use weyl_num::Rational;
use weyl_sir::{LocalFactor, LocalOp, ParamPoly, TermTemplate};
pub use weyl_sir::{SirModel, sir::Duality};
use weyl_sir::{poly_add, poly_scale};
use weyl_types::{GradeSet, PauliGrade};

pub use egraph::{EGraph, ENode, Extracted, Factor, Id, Limits};
pub use proof::{
    EquivalenceProof, NormalFormCounterexample, NormalKey, ProofStep, RewriteCounterexample,
    RewriteRejection, TypeMismatchCounterexample, normal_form, verify_sir_equivalence,
};

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RewriteRemark {
    pub rule: String,
    pub template: String,
    pub reason: String,
}
/// Deterministic SIR rewriter.
#[derive(Debug, Default, Clone)]
pub struct SirRewriter {
    pub priority: Vec<String>,
    pub limits: Limits,
}

fn show_local(t: &TermTemplate) -> String {
    let factors: Vec<String> = t
        .local
        .factors
        .iter()
        .map(|f| {
            format!(
                "{}@({},{})[{}]",
                f.axis, f.offset.0[0], f.offset.0[1], f.sublattice
            )
        })
        .collect();
    format!("({}) [{}]", t.coeff.format_human(), factors.join(" · "))
}

/// Cost of a model: number of templates plus total local word length.
pub fn model_cost(model: &SirModel) -> usize {
    model.terms.len()
        + model
            .terms
            .iter()
            .map(|t| t.local.factors.len())
            .sum::<usize>()
}

impl SirRewriter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Simplify `model`, returning the cheapest equivalent model found and its proof.
    ///
    /// If the trusted checker rejects the result, the input is returned unchanged with
    /// `verified = false`: an unverified rewrite never takes effect.
    pub fn simplify(&self, model: &SirModel) -> (SirModel, EquivalenceProof) {
        let mut remarks = Vec::new();
        let mut steps: Vec<ProofStep> = Vec::new();
        let mut step = |rule: &str, name: &str, before: String, after: String| {
            steps.push(ProofStep {
                rule: rule.to_string(),
                template: name.to_string(),
                before,
                after,
            });
        };

        // 1. Local operator words: equality saturation per template.
        let mut rewritten: Vec<TermTemplate> = Vec::with_capacity(model.terms.len());
        let saturate = |t: &TermTemplate| {
            let mut graph = EGraph::new();
            let factors: Vec<Factor> = t
                .local
                .factors
                .iter()
                .map(|f| Factor {
                    site: (f.offset, f.sublattice.clone()),
                    axis: f.axis,
                })
                .collect();
            let root = graph.add_word(&factors);
            graph.saturate_ordered(self.limits, &self.priority);
            (factors, graph, root)
        };
        for batch in model.terms.chunks(64) {
            let graphs: Vec<_> = batch.iter().map(saturate).collect();
            let roots: Vec<_> = graphs.iter().map(|(_, g, root)| (g, *root)).collect();
            let results = EGraph::extract_batch(&roots);
            for ((t, (factors, graph, _)), result) in batch.iter().zip(graphs).zip(results) {
                if graph.truncated {
                    let rule = graph.applied.last().map_or("insert-word", |a| a.rule);
                    remarks.push(RewriteRemark {
                        rule: rule.into(),
                        template: t.name.to_string(),
                        reason: if graph.node_limit {
                            "node_limit"
                        } else {
                            "iteration_limit"
                        }
                        .into(),
                    });
                }
                let mut remark = |reason: &str| {
                    remarks.push(RewriteRemark {
                        rule: egraph::RULE_PAULI_MUL.into(),
                        template: t.name.to_string(),
                        reason: reason.into(),
                    });
                };
                // A product of Pauli factors is never zero; were it, leave the template to the
                // exact layers rather than silently dropping a term.
                let Some((phase, word)) = result.and_then(egraph::Extracted::word) else {
                    rewritten.push(t.clone());
                    continue;
                };
                // An imaginary phase has no place in a rational coefficient. For bulk templates
                // (`region_class == 0`), cancelling factors at a different `(y_offset, sublattice)`
                // would expand the open-strip placement rows (e.g. sublattice `u` ends at W-1
                // while `h` exists through W). Boundary templates sit on a single fixed row.
                let placement_footprint = |fs: &[Factor]| -> Vec<(i32, SmolStr)> {
                    if t.orbit.region_class.0 != 0 {
                        return Vec::new();
                    }
                    let mut fp: Vec<(i32, SmolStr)> = fs
                        .iter()
                        .map(|f| (f.site.0.0[1], f.site.1.clone()))
                        .collect();
                    fp.sort();
                    fp.dedup();
                    fp
                };
                if !phase.is_real() {
                    remark("non_real_phase")
                }
                if placement_footprint(&word) != placement_footprint(&factors) {
                    remark("placement_footprint")
                }
                if !phase.is_real()
                    || word == factors
                    || placement_footprint(&word) != placement_footprint(&factors)
                {
                    rewritten.push(t.clone());
                    continue;
                }
                let mut next = t.clone();
                next.local = LocalOp {
                    factors: word
                        .iter()
                        .map(|f| LocalFactor {
                            offset: f.site.0,
                            sublattice: f.site.1.clone(),
                            axis: f.axis,
                        })
                        .collect(),
                };
                let before = show_local(t);
                let mut rules: Vec<&str> = graph.applied.iter().map(|a| a.rule).collect();
                rules.dedup();
                for rule in rules {
                    step(rule, &t.name, before.clone(), show_local(&next));
                }
                if phase == Phase::MinusOne {
                    let folded_before = show_local(&next);
                    next.coeff = poly_scale(&next.coeff, -1);
                    step(
                        proof::RULE_PHASE_FOLD,
                        &t.name,
                        folded_before,
                        show_local(&next),
                    );
                }
                rewritten.push(next);
            }
        }

        // 2. Orbit origin and coefficient normal forms.
        for t in &mut rewritten {
            let (phase, word) = proof::canonical_word(t);
            // `canonical_word` merges same-site factors and can drop sites; for bulk
            // templates that would change the `(y_offset, sublattice)` placement footprint
            // that step 1 deliberately preserves, so such templates keep their factors. A
            // word whose factors multiply out to a phase other than one is not moved either:
            // the shifted factors would drop that phase. Its coefficient and type tags are
            // still brought to normal form below.
            let footprint_kept = t.orbit.region_class.0 != 0 || {
                let footprint = |it: &mut dyn Iterator<Item = (i32, SmolStr)>| {
                    let mut fp: Vec<(i32, SmolStr)> = it.collect();
                    fp.sort();
                    fp.dedup();
                    fp
                };
                let canon =
                    footprint(&mut word.iter().map(|((off, sub), _)| (off.0[1], sub.clone())));
                let local = footprint(
                    &mut t
                        .local
                        .factors
                        .iter()
                        .map(|f| (f.offset.0[1], f.sublattice.clone())),
                );
                canon == local
            };
            let (shifted, dx) = proof::shift_to_origin(&word, t);
            if phase == Phase::One && footprint_kept && dx != 0 {
                let before = show_local(t);
                t.local = LocalOp {
                    factors: shifted
                        .iter()
                        .map(|((off, sub), ax)| LocalFactor {
                            offset: *off,
                            sublattice: sub.clone(),
                            axis: *ax,
                        })
                        .collect(),
                };
                step(proof::RULE_ORBIT_SHIFT, &t.name, before, show_local(t));
            }
            let normal = poly_scale(&t.coeff, 1);
            if normal != t.coeff {
                let before = show_local(t);
                t.coeff = normal;
                step(proof::RULE_COEFF_NORMAL, &t.name, before, show_local(t));
            }
            // Keep the type tags describing the operator the template now is: its grade is
            // the canonical word (same-site factors multiplied out, cancelled sites gone),
            // while its support keeps every site the factors are placed on.
            let (_, now) = proof::canonical_word(t);
            let placed: BTreeSet<_> = t
                .local
                .factors
                .iter()
                .map(|f| (f.offset, f.sublattice.clone()))
                .collect();
            if let Some(op) = &mut t.tags.op_ty
                && matches!(op.reps.pauli, GradeSet::Single(_))
            {
                op.supp.sites = placed.into_iter().collect();
                op.reps.pauli = GradeSet::Single(PauliGrade {
                    factors: now.into_iter().collect(),
                });
            }
        }

        // 3. Merge templates with the same local operator and identical boundary exclusions,
        // then drop zero coefficients.
        let mut specialized_by_name: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        for t in &rewritten {
            if t.orbit.region_class.0 != 0 {
                let entry = specialized_by_name.entry(t.name.to_string()).or_default();
                if !entry.contains(&t.orbit.region_class.0) {
                    entry.push(t.orbit.region_class.0);
                    entry.sort_unstable();
                }
            }
        }
        let mut merged: Vec<TermTemplate> = Vec::new();
        /// Everything but the coefficient that identifies a template for merging.
        type MergeKey = (
            u32,
            bool,
            Option<String>,
            Vec<String>,
            Vec<u32>,
            Vec<(i32, SmolStr)>,
            String,
        );
        let mut index: BTreeMap<MergeKey, usize> = BTreeMap::new();
        for t in rewritten {
            let exclusions = if t.orbit.region_class.0 == 0 {
                specialized_by_name
                    .get(t.name.as_str())
                    .cloned()
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            let mut axes: Vec<String> = t
                .orbit
                .translation_axes
                .iter()
                .map(|a| format!("{a:?}"))
                .collect();
            axes.sort();
            axes.dedup();
            let placement_footprint: Vec<(i32, SmolStr)> = if t.orbit.region_class.0 == 0 {
                let mut fp: Vec<(i32, SmolStr)> = t
                    .local
                    .factors
                    .iter()
                    .map(|f| (f.offset.0[1], f.sublattice.clone()))
                    .collect();
                fp.sort();
                fp.dedup();
                fp
            } else {
                Vec::new()
            };
            let key = (
                t.orbit.region_class.0,
                t.tags.is_unperturbed,
                t.tags.is_unperturbed.then(|| t.name.to_string()),
                axes,
                exclusions,
                placement_footprint,
                format!("{:?}", t.local.factors),
            );
            match index.get(&key).copied() {
                Some(slot) => {
                    let before = format!("{} + {}", show_local(&merged[slot]), show_local(&t));
                    let target = &mut merged[slot];
                    target.coeff = poly_add(&target.coeff, &t.coeff);
                    for n in &t.tags.allowed_delta_q {
                        if !target.tags.allowed_delta_q.contains(n) {
                            target.tags.allowed_delta_q.push(*n);
                        }
                    }
                    target.tags.allowed_delta_q.sort_unstable();
                    for p in &t.tags.allowed_delta_q_sym {
                        if !target.tags.allowed_delta_q_sym.contains(p) {
                            target.tags.allowed_delta_q_sym.push(p.clone());
                        }
                    }
                    let after = show_local(target);
                    let name = target.name.to_string();
                    step(proof::RULE_MERGE_COEFF, &name, before, after);
                }
                None => {
                    index.insert(key, merged.len());
                    merged.push(t);
                }
            }
        }
        let mut terms = Vec::with_capacity(merged.len());
        for t in merged {
            if t.coeff.terms.is_empty() {
                step(
                    proof::RULE_DROP_ZERO,
                    &t.name,
                    show_local(&t),
                    "0".to_string(),
                );
            } else {
                terms.push(t);
            }
        }

        let candidate = SirModel {
            terms,
            ..model.clone()
        };
        let mut proof = EquivalenceProof {
            remarks,
            steps,
            verified: false,
        };
        match verify_sir_equivalence(model, &candidate, &proof) {
            Ok(()) if model_cost(&candidate) <= model_cost(model) => {
                proof.verified = true;
                (candidate, proof)
            }
            verdict => {
                let reason = if verdict.is_err() {
                    "normal_form"
                } else {
                    "model_cost"
                };
                proof
                    .remarks
                    .extend(proof.steps.drain(..).map(|step| RewriteRemark {
                        rule: step.rule,
                        template: step.template,
                        reason: reason.into(),
                    }));
                (model.clone(), proof)
            }
        }
    }

    /// Scalar common-factor extraction: write the model as `f · M′`, where `f` is the largest
    /// monomial (rational content times common parameter powers) dividing every coefficient.
    /// Returns `None` when the only common factor is 1. The factorisation is checked exactly:
    /// `f` times each reduced coefficient must reproduce the original one.
    pub fn factor_common_scalar(
        &self,
        model: &SirModel,
    ) -> Option<(ParamPoly, SirModel, EquivalenceProof)> {
        let coeffs: Vec<ParamPoly> = model
            .terms
            .iter()
            .map(|t| poly_scale(&t.coeff, 1))
            .collect();
        let all_terms: Vec<&(std::collections::BTreeMap<smol_str::SmolStr, u32>, Rational)> =
            coeffs.iter().flat_map(|c| c.terms.iter()).collect();
        if all_terms.is_empty() || coeffs.iter().any(|c| c.terms.is_empty()) {
            return None;
        }
        // Parameter powers shared by every monomial.
        let mut common = all_terms[0].0.clone();
        for (mono, _) in &all_terms[1..] {
            common.retain(|var, exp| match mono.get(var) {
                Some(e) => {
                    *exp = (*exp).min(*e);
                    true
                }
                None => false,
            });
        }
        // Rational content: the largest rational every coefficient is an integer multiple of.
        let content = all_terms
            .iter()
            .fold(Rational::zero(), |acc, (_, c)| acc.gcd(c));
        if common.is_empty() && content == Rational::one() {
            return None;
        }
        let factor = ParamPoly {
            terms: vec![(common.clone(), content.clone())],
        };
        let mut reduced = model.clone();
        let mut steps = Vec::new();
        for (t, original) in reduced.terms.iter_mut().zip(&coeffs) {
            let quotient = ParamPoly {
                terms: original
                    .terms
                    .iter()
                    .map(|(mono, c)| {
                        let mut m = mono.clone();
                        for (var, exp) in &common {
                            match m.get_mut(var) {
                                Some(e) if *e > *exp => *e -= exp,
                                _ => {
                                    m.remove(var);
                                }
                            }
                        }
                        (m, c / &content)
                    })
                    .collect(),
            };
            let quotient = poly_scale(&quotient, 1);
            // Exact check of this template's factorisation.
            if weyl_sir::poly_mul(&factor, &quotient) != *original {
                return None;
            }
            steps.push(ProofStep {
                rule: proof::RULE_FACTOR_SCALAR.to_string(),
                template: t.name.to_string(),
                before: original.format_human(),
                after: format!(
                    "({}) · ({})",
                    factor.format_human(),
                    quotient.format_human()
                ),
            });
            t.coeff = quotient;
        }
        Some((
            factor,
            reduced,
            EquivalenceProof {
                remarks: vec![],
                steps,
                verified: true,
            },
        ))
    }

    /// Gate for a rewrite proposed from outside (`weyl.rewrite.propose`): it takes effect only
    /// if the trusted checker finds the two models identical in normal form.
    pub fn accept_candidate(
        &self,
        before: &SirModel,
        candidate: &SirModel,
    ) -> Result<EquivalenceProof, RewriteRejection> {
        let mut proof = EquivalenceProof::proposal(before, candidate, proof::RULE_EXTERNAL);
        verify_sir_equivalence(before, candidate, &proof)?;
        proof.verified = true;
        Ok(proof)
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SirRule {
    pub name: String,
    #[serde(default)]
    pub duality: Option<Duality>,
    #[serde(default)]
    pub pattern: Vec<TermTemplate>,
    #[serde(default)]
    pub replacement: Vec<TermTemplate>,
    #[serde(default)]
    pub conserved_axis: Option<weyl_canonical::PauliAxis>,
    #[serde(default)]
    pub lean: bool,
}
fn apply_hadamard(model: &mut SirModel) {
    use weyl_canonical::PauliAxis::{X, Y, Z};
    let swap = |a| match a {
        X => Z,
        Y => Y,
        Z => X,
    };
    for t in &mut model.terms {
        let mut negative = false;
        for f in &mut t.local.factors {
            negative ^= f.axis == Y;
            f.axis = swap(f.axis);
        }
        if negative {
            for (_, q) in &mut t.coeff.terms {
                *q = -q.clone();
            }
        }
        if let Some(op) = &mut t.tags.op_ty {
            let grades: &mut [PauliGrade] = match &mut op.reps.pauli {
                GradeSet::Single(g) => std::slice::from_mut(g),
                GradeSet::Mixed(gs) => gs.as_mut_slice(),
            };
            for g in grades {
                for a in g.factors.values_mut() {
                    *a = swap(*a);
                }
            }
        }
    }
    for a in &mut model.conserved_axes {
        *a = swap(*a);
    }
    model.duality = match model.duality {
        None => Some(Duality::Hadamard),
        Some(Duality::Hadamard) => None,
    };
}

fn supports_hadamard(model: &SirModel) -> bool {
    model.fermi.is_empty() && !model.has_cylinder() && !model.terms.is_empty()
}

pub fn physical_model(mut model: SirModel) -> SirModel {
    if model.duality.is_some() {
        apply_hadamard(&mut model);
    }
    model
}

impl SirRule {
    pub fn instantiate(&self, source: &SirModel) -> Result<SirModel, String> {
        if self.name.is_empty()
            || (self.pattern.is_empty()
                && (self.duality.is_none() && self.conserved_axis.is_none()
                    || !self.replacement.is_empty()))
        {
            return Err("named nonempty rule required".into());
        }
        let mut candidate = source.clone();
        let mut index = candidate.terms.len();
        for t in &self.pattern {
            let i = candidate
                .terms
                .iter()
                .position(|x| x == t)
                .ok_or("rule pattern not present")?;
            index = index.min(i);
            candidate.terms.remove(i);
        }
        candidate
            .terms
            .splice(index..index, self.replacement.clone());
        if let Some(Duality::Hadamard) = self.duality {
            if !supports_hadamard(source) {
                return Err("Hadamard duality requires a spin model".into());
            }
            apply_hadamard(&mut candidate);
        }
        if let Some(axis) = self.conserved_axis
            && !candidate.conserved_axes.contains(&axis)
        {
            candidate.conserved_axes.push(axis);
        }
        Ok(candidate)
    }
}

#[cfg(test)]
mod tests {
    use smol_str::SmolStr;
    use weyl_canonical::PauliAxis;
    use weyl_hir::{Geometry, OrbitSpec, ParamPoly, TermTags, elaborate, lower_to_sir};
    use weyl_syntax::{FileId, parse};
    use weyl_types::{CellOffset, Herm, RegionClassId};

    use super::*;

    const TORIC: &str = include_str!("../../../examples/toric_boundary.weyl");

    fn template(name: &str, coeff: ParamPoly, factors: &[(i32, &str, PauliAxis)]) -> TermTemplate {
        TermTemplate {
            name: SmolStr::new(name),
            coeff,
            local: LocalOp {
                factors: factors
                    .iter()
                    .map(|&(x, sub, axis)| LocalFactor {
                        offset: CellOffset::new(x, 0),
                        sublattice: SmolStr::new(sub),
                        axis,
                    })
                    .collect(),
            },
            orbit: OrbitSpec {
                region_name: SmolStr::new("∂Λ"),
                region_class: RegionClassId(1),
                translation_axes: vec![SmolStr::new("x")],
            },
            tags: TermTags {
                herm: Herm::Herm,
                is_unperturbed: false,
                op_ty: None,
                allowed_delta_q: Vec::new(),
                allowed_delta_q_sym: Vec::new(),
            },
        }
    }

    fn model(terms: Vec<TermTemplate>) -> SirModel {
        SirModel {
            systems: Vec::new(),
            duality: None,
            conserved_axes: vec![],
            name: "test".to_string(),
            geometry: Geometry {
                lattice_name: SmolStr::new("Λ"),
                description: String::new(),
                boundaries: Vec::new(),
                lattice: None,
            },
            terms,
            topo: None,
            fermi: Vec::new(),
        }
    }

    fn x() -> ParamPoly {
        ParamPoly::linear("x", Rational::one())
    }

    #[test]
    fn redundant_templates_are_simplified_with_a_verified_proof() {
        let redundant = model(vec![
            // x · X_d, written with a cancelling Z² and unsorted factors.
            template(
                "a",
                x(),
                &[
                    (0, "h", PauliAxis::Z),
                    (0, "d", PauliAxis::X),
                    (0, "h", PauliAxis::Z),
                ],
            ),
            // The same operator one cell over: same orbit.
            template("b", x(), &[(3, "d", PauliAxis::X)]),
            // Cancels against the next one.
            template(
                "c",
                ParamPoly::linear("κ", Rational::one()),
                &[(0, "h", PauliAxis::Z)],
            ),
            template(
                "d",
                ParamPoly::linear("κ", Rational::from_i64(-1)),
                &[(0, "h", PauliAxis::Z)],
            ),
            // Z·X·Z on one site = −X.
            template(
                "e",
                x(),
                &[
                    (1, "d", PauliAxis::Z),
                    (1, "d", PauliAxis::X),
                    (1, "d", PauliAxis::Z),
                ],
            ),
        ]);
        let (simple, proof) = SirRewriter::new().simplify(&redundant);
        assert!(proof.verified);
        // 2x − x = x on the single surviving X_d template.
        assert_eq!(simple.terms.len(), 1);
        assert_eq!(simple.terms[0].coeff, x());
        assert_eq!(simple.terms[0].local.factors.len(), 1);
        assert!(model_cost(&simple) < model_cost(&redundant));

        let rules = proof.rules_applied();
        for rule in [
            "pauli-mul",
            "sort-disjoint",
            "orbit-shift",
            "merge-coeff",
            "drop-zero",
            "phase-fold",
        ] {
            assert!(rules.contains(&rule), "missing rule {rule}: {rules:?}");
        }
        assert!(verify_sir_equivalence(&redundant, &simple, &proof).is_ok());
        // Simplification is idempotent.
        let (again, _) = SirRewriter::new().simplify(&simple);
        assert_eq!(again, simple);
    }

    #[test]
    fn conserved_products_are_checked_when_learning_and_applying_rules() {
        let terms = vec![template(
            "pair",
            x(),
            &[(0, "h", PauliAxis::X), (1, "h", PauliAxis::X)],
        )];
        let mut source = model(terms.clone());
        let rule = SirRule {
            name: "parity".into(),
            pattern: terms.clone(),
            replacement: terms,
            duality: None,
            conserved_axis: Some(PauliAxis::Z),
            lean: false,
        };
        let candidate = rule.instantiate(&source).unwrap();
        assert_eq!(candidate.conserved_axes, [PauliAxis::Z]);
        let rewriter = SirRewriter::new();
        assert!(rewriter.accept_candidate(&source, &candidate).is_ok());
        source
            .terms
            .push(template("field", x(), &[(1, "h", PauliAxis::X)]));
        let broken = rule.instantiate(&source).unwrap();
        assert!(matches!(
            rewriter.accept_candidate(&source, &broken),
            Err(RewriteRejection::TypeNotPreserved(_))
        ));
    }

    #[test]
    fn common_scalar_factors_are_extracted_exactly() {
        let j2x = ParamPoly {
            terms: vec![(
                [(SmolStr::new("J"), 2), (SmolStr::new("x"), 1)]
                    .into_iter()
                    .collect(),
                Rational::from_i64(4),
            )],
        };
        let jx = ParamPoly {
            terms: vec![(
                [(SmolStr::new("J"), 1), (SmolStr::new("x"), 1)]
                    .into_iter()
                    .collect(),
                Rational::from_i64(-6),
            )],
        };
        let m = model(vec![
            template("a", j2x.clone(), &[(0, "d", PauliAxis::X)]),
            template("b", jx.clone(), &[(0, "h", PauliAxis::Z)]),
        ]);
        let (factor, reduced, proof) = SirRewriter::new().factor_common_scalar(&m).unwrap();
        // 4J²x and −6Jx share 2·J·x.
        assert_eq!(factor.format_human(), "2·J·x");
        assert_eq!(reduced.terms[0].coeff.format_human(), "2·J");
        assert_eq!(reduced.terms[1].coeff.format_human(), "-3");
        assert!(proof.verified && proof.rules_applied().contains(&"factor-scalar"));
        for (t, original) in reduced.terms.iter().zip([&j2x, &jx]) {
            assert_eq!(&weyl_sir::poly_mul(&factor, &t.coeff), original);
        }
        // Coprime coefficients in different parameters have no common factor.
        let coprime = model(vec![
            template("a", x(), &[(0, "d", PauliAxis::X)]),
            template(
                "b",
                ParamPoly::linear("κ", Rational::one()),
                &[(0, "h", PauliAxis::Z)],
            ),
        ]);
        assert!(SirRewriter::new().factor_common_scalar(&coprime).is_none());
    }

    #[test]
    fn tampered_candidates_are_rejected() {
        let before = model(vec![
            template("a", x(), &[(0, "d", PauliAxis::X)]),
            template(
                "b",
                ParamPoly::linear("κ", Rational::one()),
                &[(0, "h", PauliAxis::Z)],
            ),
        ]);
        let rewriter = SirRewriter::new();
        assert!(rewriter.accept_candidate(&before, &before).is_ok());

        // Coefficient changed.
        let mut wrong_coeff = before.clone();
        wrong_coeff.terms[0].coeff = ParamPoly::linear("x", Rational::from_i64(2));
        let err = rewriter
            .accept_candidate(&before, &wrong_coeff)
            .unwrap_err();
        assert!(matches!(err, RewriteRejection::NotEquivalent(_)));
        match err.counterexample() {
            RewriteCounterexample::NormalFormMismatch(w) => {
                assert_eq!(w.part, "V");
                assert_eq!(w.word, "X@(0,0)[d]");
                assert_eq!(w.expected_real, "x");
                assert_eq!(w.got_real, "2·x");
                assert_eq!(w.delta_real, "x");
            }
            other => panic!("expected NormalFormMismatch, got {other:?}"),
        }
        // Sign flipped by a small amount in a rational coefficient.
        let mut off_by_epsilon = before.clone();
        off_by_epsilon.terms[1].coeff =
            ParamPoly::linear("κ", Rational::new_i64(1_000_001, 1_000_000).unwrap());
        assert!(rewriter.accept_candidate(&before, &off_by_epsilon).is_err());
        // Term dropped.
        let mut dropped = before.clone();
        dropped.terms.pop();
        assert!(rewriter.accept_candidate(&before, &dropped).is_err());
        // Axis changed.
        let mut wrong_axis = before.clone();
        wrong_axis.terms[0].local.factors[0].axis = PauliAxis::Y;
        assert!(rewriter.accept_candidate(&before, &wrong_axis).is_err());
        // Moved to another region class.
        let mut wrong_region = before.clone();
        wrong_region.terms[0].orbit.region_class = RegionClassId(0);
        assert!(rewriter.accept_candidate(&before, &wrong_region).is_err());
        // Moved from the perturbation into H₀.
        let mut wrong_part = before.clone();
        wrong_part.terms[0].tags.is_unperturbed = true;
        assert!(rewriter.accept_candidate(&before, &wrong_part).is_err());
        // Shifted along the open direction: not the same orbit sum.
        let mut shifted_y = before.clone();
        shifted_y.terms[1].local.factors[0].offset = CellOffset::new(0, 1);
        assert!(rewriter.accept_candidate(&before, &shifted_y).is_err());

        // A proof citing an unknown rule is rejected even for identical models.
        let forged = EquivalenceProof {
            remarks: vec![],
            steps: vec![ProofStep {
                rule: "trust-me".to_string(),
                template: "a".to_string(),
                before: String::new(),
                after: String::new(),
            }],
            verified: true,
        };
        assert_eq!(
            verify_sir_equivalence(&before, &before, &forged),
            Err(RewriteRejection::UnknownRule("trust-me".to_string()))
        );
    }

    #[test]
    fn cancelling_same_site_factors_keep_a_verified_type_tag() {
        let parsed = parse(TORIC, FileId(0));
        let elab = elaborate(&parsed.syntax(), FileId(0));
        let (mut sir, _) = lower_to_sir(&elab.module);
        // A bulk template written with a cancelling X² on a row of its own: the factors
        // stay as written (the placement footprint is kept), the grade is the product.
        let t = sir
            .terms
            .iter_mut()
            .find(|t| {
                t.orbit.region_class.0 == 0
                    && t.tags
                        .op_ty
                        .as_ref()
                        .is_some_and(|op| matches!(op.reps.pauli, GradeSet::Single(_)))
            })
            .expect("the toric code has a typed bulk term");
        let first = t.local.factors[0].clone();
        let extra = LocalFactor {
            offset: CellOffset::new(first.offset.0[0], first.offset.0[1] + 5),
            sublattice: first.sublattice.clone(),
            axis: PauliAxis::X,
        };
        t.local.factors.insert(0, extra.clone());
        t.local.factors.push(extra);
        let name = t.name.to_string();
        let (simple, proof) = SirRewriter::new().simplify(&sir);
        let rules: Vec<_> = proof
            .remarks
            .iter()
            .filter(|r| r.template == name && r.reason == "placement_footprint")
            .map(|r| r.rule.as_str())
            .collect();
        assert_eq!(rules, [egraph::RULE_PAULI_MUL]);
        assert!(proof.verified);
        assert_eq!(normal_form(&simple), normal_form(&sir));
    }

    #[test]
    fn a_template_with_a_sign_still_gets_normal_coefficients_and_type_tags() {
        let parsed = parse(TORIC, FileId(0));
        let elab = elaborate(&parsed.syntax(), FileId(0));
        let (mut sir, _) = lower_to_sir(&elab.module);
        // A bulk template with X Z X Z = −1 on a row of its own: the row stays (the
        // placement footprint is kept), so its factors multiply out to the phase −1. Its
        // coefficient carries a zero monomial.
        let t = sir
            .terms
            .iter_mut()
            .find(|t| {
                t.orbit.region_class.0 == 0
                    && t.tags
                        .op_ty
                        .as_ref()
                        .is_some_and(|op| matches!(op.reps.pauli, GradeSet::Single(_)))
            })
            .expect("the toric code has a typed bulk term");
        let name = t.name.clone();
        let first = t.local.factors[0].clone();
        let at = |axis| LocalFactor {
            offset: CellOffset::new(first.offset.0[0], first.offset.0[1] + 5),
            sublattice: first.sublattice.clone(),
            axis,
        };
        t.local.factors.extend([
            at(PauliAxis::X),
            at(PauliAxis::Z),
            at(PauliAxis::X),
            at(PauliAxis::Z),
        ]);
        t.coeff
            .terms
            .push((BTreeMap::from([(SmolStr::new("y"), 1)]), Rational::zero()));
        let (simple, proof) = SirRewriter::new().simplify(&sir);
        assert!(proof.verified);
        assert!(proof.rules_applied().contains(&proof::RULE_COEFF_NORMAL));
        assert_eq!(normal_form(&simple), normal_form(&sir));
        let out = simple.terms.iter().find(|t| t.name == name).unwrap();
        assert_eq!(proof::canonical_word(out).0, Phase::MinusOne);
        assert!(out.coeff.terms.iter().all(|(_, c)| !c.is_zero()));
        let Some(GradeSet::Single(grade)) = out.tags.op_ty.as_ref().map(|op| &op.reps.pauli) else {
            panic!("the type tag is kept");
        };
        let word: BTreeMap<_, _> = proof::canonical_word(out).1.into_iter().collect();
        let tagged = grade.factors.clone();
        assert_eq!(tagged, word);
    }

    #[test]
    fn type_tags_must_survive_the_rewrite() {
        let parsed = parse(TORIC, FileId(0));
        let elab = elaborate(&parsed.syntax(), FileId(0));
        let (sir, _) = lower_to_sir(&elab.module);

        // The benchmark model is already canonical: simplification verifies and keeps it.
        let (simple, proof) = SirRewriter::new().simplify(&sir);
        assert!(proof.verified);
        assert_eq!(normal_form(&simple), normal_form(&sir));
        assert_eq!(simple.terms.len(), sir.terms.len());

        // Same operator, but a type tag that no longer describes it.
        let mut bad_type = sir.clone();
        let idx = bad_type.terms.iter().position(|t| t.name == "P").unwrap();
        if let Some(op) = &mut bad_type.terms[idx].tags.op_ty {
            op.supp.region = RegionClassId(0);
        }
        assert!(matches!(
            SirRewriter::new().accept_candidate(&sir, &bad_type),
            Err(RewriteRejection::TypeNotPreserved(_))
        ));
        // Same operator, narrowed ΔQ selection rule.
        let mut bad_dq = sir.clone();
        let idx = bad_dq
            .terms
            .iter()
            .position(|t| !t.tags.is_unperturbed)
            .unwrap();
        bad_dq.terms[idx].tags.allowed_delta_q_sym.pop();
        assert!(matches!(
            SirRewriter::new().accept_candidate(&sir, &bad_dq),
            Err(RewriteRejection::TypeNotPreserved(_))
        ));
    }

    #[test]
    fn random_scrambles_simplify_back_to_the_same_normal_form() {
        let mut rng = weyl_num::DetRng::from_u64(0xE6_4A9);
        let axes = [PauliAxis::X, PauliAxis::Y, PauliAxis::Z];
        for case in 0..60 {
            // Random templates with repeated sites, shifts and duplicate operators.
            let n = 2 + rng.gen_range(5) as usize;
            let terms: Vec<TermTemplate> = (0..n)
                .map(|i| {
                    let len = 1 + rng.gen_range(5) as usize;
                    let factors: Vec<(i32, &str, PauliAxis)> = (0..len)
                        .map(|_| {
                            (
                                rng.gen_range(3) as i32,
                                if rng.gen_range(2) == 0 { "h" } else { "d" },
                                axes[rng.gen_range(3) as usize],
                            )
                        })
                        .collect();
                    let mut t = template(
                        &format!("t{i}"),
                        ParamPoly::linear("x", Rational::from_i64(rng.gen_range(5) as i64 - 2)),
                        &factors,
                    );
                    // Random Pauli products are not Hermitian in general.
                    t.tags.herm = Herm::Gen;
                    t
                })
                .collect();
            let m = model(terms);
            let (simple, proof) = SirRewriter::new().simplify(&m);
            assert!(proof.verified, "case {case}");
            assert_eq!(normal_form(&simple), normal_form(&m), "case {case}");
            assert!(model_cost(&simple) <= model_cost(&m), "case {case}");
        }
    }
}
