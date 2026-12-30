//! Kernel checks for transport, including nontriviality and symmetry extension.

use weyl_group::FinGroup;
use weyl_lean::{anomaly::check, lean::LeanProject, modular::cohomology};
use weyl_topo::{
    GroupCohomology, NCocycle, cohomology::CohomologyWitness, trivializes_on_subgroup,
};

#[test]
fn pullback_is_bound_to_the_homomorphism_and_the_reported_class() {
    if let Some(reason) = LeanProject::discover().unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let z2 = FinGroup::cyclic(2);
    let ir = GroupCohomology::compute(&z2, 3).unwrap();
    let w = ir.generator(0).unwrap();
    check(&ir, &ir, &[0, 1], &[1], &[1], &w).unwrap();

    // Both maps are homomorphisms. Using the wrong one must fail *inside*
    // Lean even though the Rust cohomology witness is still correct for w.
    let err = check(&ir, &ir, &[0, 0], &[1], &[1], &w).unwrap_err();
    assert!(err.contains("decide") || err.contains("false"), "{err}");
    assert!(check(&ir, &ir, &[0, 1], &[1], &[0], &w).is_err());

    let z4 = FinGroup::cyclic(4);
    let uv = GroupCohomology::compute(&z4, 3).unwrap();
    let hom = [0, 1, 0, 1];
    let pulled = w.pullback(&z4, &z2, &hom).unwrap();
    check(&uv, &ir, &hom, &[1], &[0], &pulled).unwrap();
    // A map to a trivial cocycle still has to respect multiplication.
    let trivial = ir.cocycle(&[0]).pullback(&z4, &z2, &hom).unwrap();
    assert!(check(&uv, &ir, &[0, 0, 0, 1], &[0], &[0], &trivial).is_err());
}

#[test]
fn smith_and_explicit_product_generators_have_detecting_cycles() {
    if let Some(reason) = LeanProject::discover().unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let z2 = FinGroup::cyclic(2);
    let v4 = FinGroup::direct_product(&z2, &z2);
    for degree in [2, 3] {
        let h = GroupCohomology::compute(&v4, degree).unwrap();
        let coords = vec![1; h.invariants().len()];
        let w = h.cocycle(&coords);
        assert!(!h.separating_cycle(&w).unwrap().is_empty());
        check(&h, &h, &[0, 1, 2, 3], &coords, &coords, &w).unwrap();
    }
}

#[test]
fn cohomology_bridge_certifies_closure_equivalence_and_subgroup_trivialization() {
    if let Some(reason) = LeanProject::discover().unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let z3 = FinGroup::cyclic(3);
    let mut p = NCocycle::trivial(3, 2);
    p.den = 3;
    p.values[4] = 1;
    let exact_w = p.coboundary(&z3);
    let zero3 = NCocycle::trivial(3, 3);
    let p_triv_z3 = trivializes_on_subgroup(&exact_w, &z3, &[0, 1, 2])
        .unwrap()
        .unwrap();

    let z4 = FinGroup::cyclic(4);
    let h3_z4 = GroupCohomology::compute(&z4, 3).unwrap();
    let w2 = h3_z4.cocycle(&[2]);
    let p_triv_sub = trivializes_on_subgroup(&w2, &z4, &[0, 2]).unwrap().unwrap();

    cohomology(
        [&(z3.clone(), exact_w.clone()), &(z4.clone(), w2.clone())].into_iter(),
        &[
            CohomologyWitness::Equivalent(z3.clone(), exact_w.clone(), zero3, p),
            CohomologyWitness::Admissible(z3, exact_w, vec![0, 1, 2], p_triv_z3),
            CohomologyWitness::Admissible(z4.clone(), w2.clone(), vec![0, 2], p_triv_sub.clone()),
        ],
    )
    .unwrap();

    // Passing a subset that is not closed under multiplication must fail inside Lean.
    let err = cohomology(
        std::iter::empty(),
        &[CohomologyWitness::Admissible(z4, w2, vec![0, 1], p_triv_sub)],
    )
    .unwrap_err();
    assert!(err.contains("decide") || err.contains("false"), "{err}");
}
