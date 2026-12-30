use weyl_group::FinGroup;
use weyl_lean::lean::LeanProject;
use weyl_lean::modular::check_category;
use weyl_topo::condensation::{ModularCategory, ModularClaim};

#[test]
fn cyclic_five_double_and_its_boundaries_are_checked_in_the_kernel() {
    if let Some(reason) = LeanProject::discover().unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let category = ModularCategory::from_quantum_double(FinGroup::cyclic(5)).unwrap();
    assert_eq!(category.dims.len(), 25);
    let mut claims: Vec<_> = category
        .lagrangians
        .iter()
        .cloned()
        .map(|a| ModularClaim::Lagrangian(Box::new(a)))
        .collect();
    assert_eq!(claims.len(), 2);
    let exchange = category.verify_duality("EM", None).unwrap();
    claims.push(ModularClaim::Symmetry(exchange.perm));
    check_category(&category, &claims.iter().collect::<Vec<_>>()).unwrap();
}

#[test]
fn sparse_fusion_witnesses_require_distinct_in_range_indices_and_positive_counts() {
    let project = LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let mut source = include_str!("../../../lean/ModularCheck.lean").to_owned();
    source.push_str(
        r#"
open ModularCheck
def trial (ns : List (Nat × Nat)) : Data :=
  ⟨[1], 2, [1], #[[1]], #[#[[1]]], #[[1]], #[0], #[#[ns]]⟩
theorem sparseShape :
    ((trial [(0,1)]).valid &&
    !(trial [(0,1), (0,1)]).valid &&
    !(trial [(1,1)]).valid &&
    !(trial [(0,0)]).valid &&
    !(trial [(0,2)]).row 0) = true := by decide +kernel
#print axioms sparseShape
"#,
    );
    let names = ["sparseShape".to_string()];
    let output = project.verified(&source, &names, &[]).unwrap();
    assert_eq!(weyl_lean::lean::audit_error(&output, &names, &[]), None);
}

#[test]
fn positive_rejects_negative_and_nonreal_cyclotomic_elements() {
    let project = LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let mut source = include_str!("../../../lean/ModularCheck.lean").to_owned();
    source.push_str(
        r#"
open ModularCheck
theorem positiveCheck :
    (positive [1, 0, 0, 0] 8 [0, 1, 0, -1] &&
    !positive [1, 0, 0, 0] 8 [0, -1, 0, 1] &&
    positive [1, 1, 1, 1] 5 [0, 0, -1, -1] &&
    !positive [1, 1, 1, 1] 5 [2, 0, 2, 2] &&
    !positive [1, 0] 4 [0, 1] &&
    !positive [1, 0] 4 [1, 1] &&
    !positive [1] 2 [0] &&
    !positive [1] 2 [-1] &&
    !positive [] 2 [1]) = true := by decide +kernel
#print axioms positiveCheck
"#,
    );
    let names = ["positiveCheck".to_string()];
    let output = project.verified(&source, &names, &[]).unwrap();
    assert_eq!(weyl_lean::lean::audit_error(&output, &names, &[]), None);
}

#[test]
fn irrational_cyclotomic_positivity_bridge_certifies_in_lean() {
    let category =
        ModularCategory::from_chiral_double("Fibonacci", weyl_topo::FusionData::fibonacci())
            .unwrap();
    let cert = weyl_lean::modular::positivity_certificate(&category).unwrap();
    assert_eq!(weyl_lean::lean::forbidden_word(&cert.source), None);
    let project = LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    project.certify(&cert.source, &cert.names).unwrap();
}
