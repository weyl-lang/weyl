use weyl_group::FinGroup;
use weyl_lean::{lean::LeanProject, modular::cohomology};
use weyl_topo::{NCocycle, cohomology::CohomologyWitness};

#[test]
fn fourth_degree_checks_all_faces_and_the_actual_primitive() {
    if let Some(reason) = LeanProject::discover().unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let group = FinGroup::cyclic(2);
    let zero = NCocycle::trivial(2, 4);
    let mut a = zero.clone();
    let mut primitive = NCocycle::trivial(2, 3);
    // On C₂, δp(1,1,1,1) = 2p(1,1,1). Keep the denominators distinct.
    a.den = 6;
    a.values[15] = 4;
    primitive.den = 3;
    primitive.values[7] = 1;
    let witness = |p| CohomologyWitness::Equivalent(group.clone(), a.clone(), zero.clone(), p);
    let good = witness(primitive.clone());
    cohomology(
        [&(group.clone(), a.clone())].into_iter(),
        std::slice::from_ref(&good),
    )
    .unwrap();

    // Reusing the same pair of cocycles must not suppress a second witness.
    primitive.values[7] = 2;
    let invalid = cohomology(std::iter::empty(), &[good, witness(primitive)]).unwrap_err();
    assert!(invalid.contains("decide"), "{invalid}");

    // A normalized cochain with δw(2,1,1,1,1) = 1/2 must fail closure.
    let mut w = NCocycle::trivial(3, 4);
    w.den = 2;
    w.values[40] = 1;
    let invalid = cohomology([&(FinGroup::cyclic(3), w)].into_iter(), &[]).unwrap_err();
    assert!(invalid.contains("decide"), "{invalid}");
}
