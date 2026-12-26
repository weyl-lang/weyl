//! Negative statements require a witness checked independently of the search.
use weyl_group::FinGroup;
use weyl_lean::lean::LeanProject;
use weyl_lean::modular::{Failure, category_source, check_category, check_claims};
use weyl_topo::condensation::{CandidateError, ModularCategory, ModularClaim};

#[test]
fn no_exchange_quantifies_over_every_permutation() {
    let ds = ModularCategory::from_twisted_double(FinGroup::cyclic(2), &[1]).unwrap();
    let Err(CandidateError::Refuted(_, claim @ ModularClaim::NoExchange)) =
        ds.verify_duality("em", None)
    else {
        panic!("no negative claim for the semion double")
    };
    let (_, names) = category_source(&ds, &[&claim]).unwrap();
    assert!(names.iter().any(|n| n == "fixedBoundaries"));
    if let Some(reason) = LeanProject::discover().unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let project = LeanProject::discover();
    let refusals = [
        &claim,
        &ModularClaim::NotSymmetry(vec![0, 0, 2, 3]),
        &ModularClaim::NotSymmetry(vec![1, 0, 2, 3]),
    ];
    let reports = check_claims(&project, &ds, &refusals).unwrap();
    for report in reports {
        assert!(report.is_complete(), "{report:?}");
        assert!(
            report
                .proved
                .iter()
                .any(|s| s.contains("complex-linear braided autoequivalence"))
        );
    }
    let toric = ModularCategory::from_quantum_double(FinGroup::cyclic(2)).unwrap();
    let refused = check_category(&toric, &[&claim]);
    assert!(matches!(refused, Err(Failure::Refuted(_))), "{refused:?}");
}

#[test]
fn pointed_refusal_checks_vacuum_size_and_multiplicative_support() {
    let lean = LeanProject::discover();
    if let Some(reason) = lean.unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    for cat in [
        ModularCategory::from_quantum_double(FinGroup::cyclic(2)).unwrap(),
        ModularCategory::from_twisted_double(FinGroup::cyclic(2), &[1]).unwrap(),
    ] {
        let claims = [
            ModularClaim::NotLagrangian(vec![0, 1, 0, 0]),
            ModularClaim::NotLagrangian(vec![1, 0, 0, 0]),
        ];
        let proofs =
            weyl_lean::modular::check_claims(&lean, &cat, &claims.iter().collect::<Vec<_>>())
                .unwrap();
        for proof in proofs {
            assert!(proof.is_complete(), "{proof:?}");
            assert!(
                proof
                    .proved
                    .iter()
                    .any(|p| p.contains("no Lagrangian algebra"))
            );
        }
        let true_boundary = ModularClaim::NotLagrangian(cat.lagrangians[0].multiplicities.clone());
        assert!(matches!(
            check_category(&cat, &[&true_boundary]),
            Err(Failure::Refuted(_))
        ));
    }

    // This has the right dimension and consists of bosons, but its support
    // omits the product of the electric and magnetic generators.
    let cat = ModularCategory::from_quantum_double(FinGroup::cyclic(3)).unwrap();
    let invalid = ModularClaim::NotLagrangian(vec![1, 1, 0, 1, 0, 0, 0, 0, 0]);
    let proof = weyl_lean::modular::check_claims(&lean, &cat, &[&invalid]).unwrap();
    assert!(proof[0].is_complete(), "{proof:?}");
}

#[test]
fn categorical_restriction_rejects_a_false_negative() {
    use weyl_lean::lean::audit_error;
    use weyl_lean::modular::{Fact, certificates};
    let project = LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let toric = ModularCategory::from_quantum_double(FinGroup::cyclic(2)).unwrap();
    let fermion = toric.t.iter().position(|x| !x.is_one()).unwrap();
    let mut swap = vec![0, 1, 2, 3];
    swap.swap(1, fermion);
    let proposal = ModularClaim::NotSymmetry(swap.clone());
    let collapsed = ModularClaim::NotSymmetry(vec![0, 0, 2, 3]);
    let shifted = ModularClaim::NotSymmetry(vec![1, 0, 2, 3]);
    let cert = certificates(&toric, &[&proposal, &collapsed, &shifted])
        .unwrap()
        .into_iter()
        .find(|file| file.facts.contains(&(0, Fact::Restriction)))
        .unwrap();
    for i in 0..3 {
        assert!(cert.facts.contains(&(i, Fact::Restriction)));
    }
    assert!(!cert.source.contains("inverseDifference"));
    let output = project.verified(&cert.source, &cert.names, &[]).unwrap();
    assert_eq!(audit_error(&output, &cert.names, &[]), None);
    // Change the rejected map to the identity in the categorical proof alone.
    let forged = cert.source.replace(
        &format!("def proposed0 (k : I) := (#{swap:?}"),
        "def proposed0 (k : I) := (#[0, 1, 2, 3]",
    );
    assert_ne!(forged, cert.source);
    let output = project.verified(&forged, &cert.names, &[]).unwrap();
    let reason = audit_error(&output, &cert.names, &[]).unwrap();
    assert!(reason.contains("decide"), "{reason}");
}

#[test]
fn link_alone_refuses_a_spin_preserving_proposal() {
    let cat = ModularCategory::from_quantum_double(FinGroup::cyclic(3)).unwrap();
    let mut p = (0..cat.t.len()).collect::<Vec<_>>();
    // Exchange two electric lines while fixing every magnetic line.
    p.swap(1, 2);
    assert!(p.iter().enumerate().all(|(i, &j)| cat.t[i] == cat.t[j]));
    assert!((0..p.len()).any(|j| cat.s[1][j] != cat.s[2][p[j]]));
    let project = LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let reports = check_claims(&project, &cat, &[&ModularClaim::NotSymmetry(p)]).unwrap();
    assert!(reports[0].is_complete(), "{reports:?}");
}

#[test]
fn chiral_restriction_uses_the_ordered_pairs() {
    let category =
        ModularCategory::from_chiral_double("semion", weyl_topo::FusionData::semion()).unwrap();
    let claims = [
        &ModularClaim::NoExchange,
        &ModularClaim::NotSymmetry(vec![0, 2, 1, 3]),
    ];
    let project = LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let reports = check_claims(&project, &category, &claims).unwrap();
    assert!(reports.iter().all(|r| r.is_complete()), "{reports:?}");
}
