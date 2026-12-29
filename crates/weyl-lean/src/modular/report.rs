//! Report the categorical conclusions separately from the finite table checks.
use super::{Fact, ModularCategory, ModularClaim};
use std::collections::BTreeSet;
use weyl_core::LeanCheck;
use weyl_topo::condensation::ModularOrigin;

/// Called only after auditing the base table. Each additional statement needs
/// its own certificate, even when a different claim uses the same bulk.
pub(super) fn checked(
    category: &ModularCategory,
    claim: &ModularClaim,
    verified: &BTreeSet<Fact>,
) -> LeanCheck {
    let mut proved = vec![
        "S, T, the quantum dimensions and the fusion rules satisfy the modular relations".into(),
        match &category.origin {
            ModularOrigin::Chiral(_) => {
                "the dimensions, S and T agree with the chiral and reverse-chiral product"
            }
            ModularOrigin::Double(_) | ModularOrigin::Twisted(_) => {
                "the dimensions, S and T agree with the commuting-pair character traces"
            }
        }
        .into(),
    ];
    let mut required = if verified.contains(&Fact::Spectrum)
        && !verified.contains(&Fact::Traces)
        && matches!(
            claim,
            ModularClaim::Symmetry(_) | ModularClaim::NotSymmetry(_)
        ) {
        vec![(
            Fact::Spectrum,
            format!(
                "a complete family of pairwise distinct simple objects realizes the dimensions, twists and double-braiding traces (S and T) of {}",
                category.name
            ),
        )]
    } else {
        vec![(
            Fact::Traces,
            format!(
                "the simple objects and categorical traces realize the supplied tables of {}",
                category.name
            ),
        )]
    };
    let mut open = Vec::new();
    let plane = category.cyclic_order().is_some();
    if plane {
        proved.push("the cyclic flux-charge presentation reproduces fusion, twists and inverse double braiding".into());
    }
    match claim {
        ModularClaim::Lagrangian(algebra) => {
            proved.push("the multiplicities solve the Lagrangian conditions, including pairwise fusion support".into());
            if matches!(category.origin, ModularOrigin::Double(_)) {
                proved.push("the subgroup cocycle and fixed-point character expansion give these multiplicities".into());
            }
            if algebra.boundary.branching_complete {
                if matches!(category.origin, ModularOrigin::Chiral(_)) {
                    proved.push("the diagonal multiplicities and branching agree with the input fusion channels of a ⊗ b*".into());
                }
                proved.push("the boundary fusion ring and the branching are consistent".into());
                if algebra.realization.is_some() {
                    proved.push("the declared object images agree with every branching multiplicity under one common labeling of boundary simples".into());
                }
                if plane {
                    proved.push(
                        "branching fibers are the free translation orbits of that subgroup".into(),
                    );
                }
                required.push((Fact::Branching,
                    "the branching matrix gives the free module Hom dimensions up to a common choice of simple labels".into()));
            } else {
                open.push("the boundary fusion ring and the branching beyond the vacuum".into());
            }
            if plane {
                proved.push("the subgroup multiplication is braided commutative and the averaging section is a bimodule splitting".into());
            }
            required.push((
                Fact::Algebra,
                "a connected separable braided commutative algebra realizes these multiplicities"
                    .into(),
            ));
            let modules = if plane {
                "right modules over the subgroup algebra are equivalent to vector spaces graded by the flux-charge orbits with the induced associator".into()
            } else if matches!(category.origin, ModularOrigin::Double(_)) {
                format!(
                    "its modules with the relative tensor product are monoidally equivalent to {}",
                    algebra.boundary.name
                )
            } else {
                format!("its modules form the category {}", algebra.boundary.name)
            };
            required.push((Fact::Modules, modules));
        }
        ModularClaim::NotLagrangian(_) => {
            proved.push("the multiplicities violate a Lagrangian condition on vacuum, dimension, spin, S or pairwise fusion support".into());
            required.push((
                Fact::Obstruction,
                "no Lagrangian algebra has these multiplicities".into(),
            ));
        }
        ModularClaim::Symmetry(_) => {
            proved.push("the permutation of the anyons fixes S and T".into());
            proved.push("the induced action on listed boundary multiplicity vectors".into());
            if plane {
                proved.push("the tensorator equations of a braided tensor symmetry hold in cyclic coordinates".into());
                proved.push(
                    "the tensorator preserves multiplication on every listed subgroup algebra"
                        .into(),
                );
            }
            if verified.contains(&Fact::Restriction) {
                proved.push(
                    "no complex-linear braided autoequivalence induces the permutation".into(),
                );
                // The requested symmetry does not exist, so the claim must not be complete.
                open.push("a braided autoequivalence induces the permutation (refuted)".into());
                return with_required(proved, open, required, verified);
            }
            required.push((
                Fact::Lift,
                "a braided autoequivalence induces the permutation".into(),
            ));
            required.push((
                Fact::Transport,
                "the autoequivalence transports the listed boundary algebra structures".into(),
            ));
        }
        ModularClaim::NotSymmetry(_) => {
            proved.push("the map is not a permutation preserving the vacuum, S and T".into());
            required.push((Fact::Restriction,
                "no complex-linear braided autoequivalence induces the proposed map on simple objects".into()));
        }
        ModularClaim::NoExchange => {
            proved.push("every permutation fixing the vacuum, S and T fixes every listed boundary multiplicity vector".into());
            required.push((Fact::Restriction,
                "every complex-linear braided autoequivalence fixes every listed boundary multiplicity vector".into()));
        }
    }
    with_required(proved, open, required, verified)
}

fn with_required(
    mut proved: Vec<String>,
    mut open: Vec<String>,
    required: Vec<(Fact, String)>,
    verified: &BTreeSet<Fact>,
) -> LeanCheck {
    for (fact, statement) in required {
        if verified.contains(&fact) {
            proved.push(statement);
        } else {
            open.push(statement);
        }
    }
    LeanCheck { proved, open }
}

#[cfg(test)]
mod tests {
    use super::*;
    use weyl_group::FinGroup;

    #[test]
    fn spectrum_does_not_claim_fusion_channels() {
        let category = ModularCategory::from_twisted_double(FinGroup::cyclic(2), &[1]).unwrap();
        let claim = ModularClaim::Symmetry(vec![0, 1, 2, 3]);
        let report = |fact| {
            checked(
                &category,
                &claim,
                &BTreeSet::from([fact, Fact::Lift, Fact::Transport]),
            )
        };
        let partial = report(Fact::Spectrum);
        let full = report(Fact::Traces);
        assert!(partial.is_complete() && full.is_complete());
        assert!(
            partial
                .proved
                .iter()
                .any(|s| s.contains("double-braiding traces"))
        );
        assert!(
            !partial
                .proved
                .iter()
                .any(|s| s.contains("realize the supplied tables"))
        );
        assert!(
            full.proved
                .iter()
                .any(|s| s.contains("realize the supplied tables"))
        );
    }

    #[test]
    fn a_refuted_permutation_is_not_a_complete_claim() {
        let category = ModularCategory::from_twisted_double(FinGroup::cyclic(2), &[1]).unwrap();
        let claim = ModularClaim::Symmetry(vec![0, 1, 2, 3]);
        let facts = BTreeSet::from([Fact::Traces, Fact::Restriction]);
        let check = checked(&category, &claim, &facts);
        assert!(!check.is_complete());
        assert!(
            check
                .proved
                .iter()
                .any(|s| s.starts_with("no complex-linear"))
        );
        assert_eq!(check.open.len(), 1);
        assert!(check.open[0].ends_with("(refuted)"));
    }

    #[test]
    fn trace_realization_alone_does_not_certify_a_categorical_refusal() {
        let category = ModularCategory::from_twisted_double(FinGroup::cyclic(2), &[1]).unwrap();
        for claim in [
            ModularClaim::NoExchange,
            ModularClaim::NotSymmetry(vec![0, 0, 2, 3]),
        ] {
            let partial = checked(&category, &claim, &BTreeSet::from([Fact::Traces]));
            assert_eq!(partial.open.len(), 1);
            assert!(partial.open[0].contains("complex-linear braided autoequivalence"));
            assert!(
                partial
                    .proved
                    .iter()
                    .all(|s| !s.contains("autoequivalence"))
            );
        }
    }
}
