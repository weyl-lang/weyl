//! Theory morphisms: maps between theories with a premise and an error contract,
//! in the same family as `dual`, `gauge` and the Schrieffer–Wolff `expand`. A
//! morphism that is not an algebraic identity carries its epistemic source in the
//! grade (`Epi{ScalingLimit}`) unless a verified theorem discharges it.
use super::Elaborator;
use super::states::{Part, operand_text};
use crate::hir::{GivenDecl, GivenIdentity, Item, TheoryMorphism};
use smol_str::SmolStr;
use weyl_types::{EpiKind, EpiMethod, EpiSource, Err, TheoryTy, Ty, Typed};

/// `given M : lattice model from Critical.Ising` binds M to that Lean
/// correlator family. Without `from`, the library name is the Weyl name.
pub(super) fn model_description(desc: &str) -> Option<GivenIdentity> {
    let (kind, external) = desc
        .trim()
        .split_once(" from ")
        .map_or((desc.trim(), None), |(kind, name)| (kind, Some(name)));
    matches!(
        kind,
        "lattice model" | "critical point" | "lattice critical point"
    )
    .then(|| GivenIdentity::LatticeModel {
        family: external.map(SmolStr::new),
    })
}

impl Elaborator {
    /// `scaling_limit of M [by theorem T]`: lattice critical point → continuum CFT data.
    pub(super) fn scaling_limit_morphism(
        &self,
        model: &str,
        rest: &[Part<'_>],
    ) -> Result<(TheoryMorphism, Typed), String> {
        let theorem = match rest {
            [] => None,
            [Part::Word("by"), Part::Word("theorem"), Part::Operand(t)] => {
                let text = operand_text(t);
                Some(
                    (!text.contains(' '))
                        .then_some(text)
                        .ok_or("a theorem is named by a Lean name")?,
                )
            }
            _ => return Err("expected `scaling_limit of M [by theorem T]`".into()),
        };
        let typed = self.scaling_limit_grade(model, theorem.as_deref())?;
        Ok((
            TheoryMorphism::ScalingLimit {
                model: model.into(),
                theorem: theorem.map(SmolStr::from),
            },
            typed,
        ))
    }

    fn scaling_limit_grade(&self, model: &str, theorem: Option<&str>) -> Result<Typed, String> {
        let symbol = self.module.symbols.get(model);
        let external = symbol.and_then(|s| match &self.module.items[s.item] {
            Item::Given(GivenDecl {
                identity: GivenIdentity::LatticeModel { family },
                ..
            }) => Some(family.as_deref().unwrap_or(model)),
            _ => None,
        });
        let input = self.module.types.named_types.get(model);
        if external.is_none()
            && !input.is_some_and(|t| t.ty.as_model().is_some())
            && !self.expanded_models.iter().any(|name| name == model)
        {
            return Err(format!(
                "scaling_limit requires a lattice model or critical point, got `{model}`"
            ));
        }
        let verified = theorem
            .zip(external)
            .is_some_and(|(proof, data)| (self.verify_scaling)(data, proof));
        let mut err = input.map_or_else(Err::exact, |t| t.err.clone());
        if !verified {
            err.epi = err.epi.join(&EpiKind::from_source(
                EpiSource::ScalingLimit,
                EpiMethod::ConservativeBound,
            ));
        }
        Ok(Typed::new(Ty::Theory(TheoryTy::Conformal), err))
    }
}

#[cfg(test)]
mod tests {
    use crate::hir::{Expr, Item, TheoryMorphism};
    use crate::{ElaborateResult, elaborate_with_scaling_proofs};
    use weyl_syntax::{DiagCode, FileId, parse};
    use weyl_types::{EpiSource, TheoryTy, Ty};

    fn check(src: &str) -> ElaborateResult {
        let parsed = parse(src, FileId(0));
        assert!(parsed.is_ok(), "{:?}", parsed.diagnostics);
        // Model the verifier boundary. Only this particular proposition is proven.
        elaborate_with_scaling_proofs(&parsed.syntax(), FileId(0), |data, theorem| {
            data == "Critical.Ising" && theorem == "IsingLimit"
        })
    }

    fn morphism_of<'a>(result: &'a ElaborateResult, name: &str) -> &'a TheoryMorphism {
        let body = result
            .module
            .items
            .iter()
            .find_map(|(_, item)| match item {
                Item::Define(d) if d.name == name => Some(d.body),
                _ => None,
            })
            .expect("definition");
        let Expr::Morphism(morphism) = &result.module.exprs[body] else {
            panic!("`{name}` is not a theory morphism")
        };
        morphism
    }

    #[test]
    fn scaling_proof_is_specific_to_its_model_and_grade_survives_aliases() {
        let result = check(
            "given M : lattice critical point from Critical.Ising\n\
            given N : lattice model\ndefine C ≔ scaling_limit of M by theorem IsingLimit\n\
            define U ≔ scaling_limit of M\ndefine V ≔ scaling_limit of N by theorem IsingLimit\n\
            define W ≔ scaling_limit of M by theorem Unknown\ndefine Alias ≔ U\n\
            claim Alias : exact",
        );
        let types = &result.module.types.named_types;
        assert_eq!(types["C"].ty, Ty::Theory(TheoryTy::Conformal));
        assert!(
            matches!(morphism_of(&result, "C"), TheoryMorphism::ScalingLimit { model, theorem: Some(t) } if model == "M" && t == "IsingLimit")
        );
        assert!(types["C"].err.is_exact());
        for name in ["U", "V", "W", "Alias"] {
            assert_eq!(
                types[name].err.epi.sources.as_slice(),
                &[EpiSource::ScalingLimit]
            );
        }
        assert_eq!(
            result
                .diagnostics
                .iter()
                .map(|d| d.code)
                .collect::<Vec<_>>(),
            [DiagCode::E0330]
        );
        let invalid = check("given a : amplitude\ndefine U ≔ scaling_limit of a");
        assert!(
            invalid
                .diagnostics
                .iter()
                .any(|d| d.code == DiagCode::E0101)
        );
    }
}
