//! An intermediate subgroup need not come from permuting the electric or
//! magnetic boundary. Exercise every D4 stabilizer, including the cocycles.
use weyl_group::FinGroup;
use weyl_lean::lean::LeanProject;
use weyl_lean::modular::{Fact, certificates};
use weyl_topo::condensation::{ModularCategory, ModularClaim};

#[test]
fn dihedral_boundaries_from_projective_characters() {
    let category = ModularCategory::from_quantum_double(FinGroup::dihedral(4)).unwrap();
    let mut claims: Vec<_> = category
        .lagrangians
        .iter()
        .map(|a| {
            assert!(a.boundary.branching_complete, "{}", a.label);
            ModularClaim::Lagrangian(Box::new(a.clone()))
        })
        .collect();
    let first_symmetry = claims.len();
    claims.push(ModularClaim::Symmetry((0..category.dims.len()).collect()));
    let exchange = category.verify_duality("exchange", None).unwrap();
    assert!(exchange.perm.iter().enumerate().any(|(i, &j)| i != j));
    claims.push(ModularClaim::Symmetry(exchange.perm));
    let files = certificates(&category, &claims.iter().collect::<Vec<_>>()).unwrap();
    assert!(!files[0].source.contains("-- Open:"));
    for (i, a) in category.lagrangians.iter().enumerate() {
        for fact in [Fact::Traces, Fact::Algebra, Fact::Modules, Fact::Branching] {
            assert!(
                files.iter().any(|c| c.facts.contains(&(i, fact))),
                "{} lacks {fact:?}",
                a.label
            );
        }
        for symmetry in first_symmetry..claims.len() {
            let transport = format!("Exchange{symmetry}.Transport{i}.transport");
            assert!(
                files.iter().any(|c| c.names.contains(&transport)),
                "{} lacks {transport}",
                a.label
            );
        }
    }
    for symmetry in first_symmetry..claims.len() {
        for fact in [Fact::Lift, Fact::Transport] {
            assert!(
                files.iter().any(|c| c.facts.contains(&(symmetry, fact))),
                "symmetry {symmetry} lacks {fact:?}"
            );
        }
    }
    let project = LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    for file in files.into_iter().rev() {
        project.certify(&file.source, &file.names).unwrap();
    }
}
