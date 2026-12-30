//! Modular relations alone cannot detect a permutation of the row labels.

use weyl_group::FinGroup;
use weyl_lean::lean::LeanProject;
use weyl_lean::modular::{Failure, check_category};
use weyl_topo::FusionData;
use weyl_topo::condensation::ModularCategory;

#[test]
fn a_realization_must_match_the_whole_branch_not_just_the_vacuum() {
    use weyl_lean::modular::category_source;
    use weyl_topo::condensation::{BranchingRealization, ModularClaim};
    let project = LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let c = ModularCategory::from_quantum_double(FinGroup::symmetric(3)).unwrap();
    let f = c.resolve_anyon("F").unwrap();
    let mut a = c.verify_condensation(&[("A_Rep", 1)]).unwrap();
    let sigma = a
        .boundary
        .simple_objects
        .iter()
        .position(|x| x == "σ")
        .unwrap();
    let other = 3 - sigma;
    for (labels, row, valid) in [
        (vec![0, sigma], vec![1, 1], true),
        (vec![0], vec![1], false),
        (vec![0, other], vec![1, 1], false),
        (vec![0, sigma, sigma], vec![1, 1, 0], false),
        (vec![sigma, 0], vec![1, 1], false),
    ] {
        a.realization = Some(BranchingRealization {
            labels,
            images: vec![(f, row)],
        });
        let claim = ModularClaim::Lagrangian(Box::new(a.clone()));
        let (source, names) = category_source(&c, &[&claim]).unwrap();
        assert!(source.contains("boundary0.realizes"));
        let result = project.certify(&source, &names);
        if valid {
            result.unwrap();
        } else {
            let err = result.unwrap_err();
            assert!(err.contains("is false"), "{err}");
        }
    }
}

#[test]
fn the_electric_boundary_fuses_by_the_original_group_law() {
    use weyl_lean::modular::category_source;
    use weyl_topo::condensation::ModularClaim;
    let project = LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let g = FinGroup::symmetric(3);
    let c = ModularCategory::from_quantum_double(g.clone()).unwrap();
    let mut a = c.verify_condensation(&[("A_Vec", 1)]).unwrap();
    // The class sums in the branching matrix cannot distinguish these
    // products in S₃ from addition in C₆. A commutative C₆ table still
    // passes the dimension, ring and multiplicativity checks.
    let mut odds = [1, 3, 5].into_iter();
    let mut evens = [2, 4].into_iter();
    let residue: Vec<usize> = (0..6)
        .map(|x| match g.element_order(x) {
            1 => 0,
            2 => odds.next().unwrap(),
            3 => evens.next().unwrap(),
            _ => unreachable!(),
        })
        .collect();
    for (x, row) in a.boundary.fusion_rules.iter_mut().enumerate() {
        for (y, cell) in row.iter_mut().enumerate() {
            for (z, count) in cell.iter_mut().enumerate() {
                *count = u32::from((residue[x] + residue[y]) % 6 == residue[z]);
            }
        }
    }
    let claim = ModularClaim::Lagrangian(Box::new(a));
    let (source, names) = category_source(&c, &[&claim]).unwrap();
    let goal = "boundary0.electric table groupData";
    assert_eq!(source.matches(goal).count(), 1);
    let error = project.certify(&source, &names).unwrap_err();
    assert!(error.contains("is false"), "{error}");
    project
        .certify(&source.replace(goal, "true"), &names)
        .unwrap();
}

#[test]
fn exports_mark_missing_constructions_for_the_right_claim() {
    use weyl_lean::modular::certificates;
    use weyl_topo::condensation::ModularClaim;
    let category = ModularCategory::from_quantum_double(FinGroup::cyclic(2)).unwrap();
    let mut partial = category.lagrangians[0].clone();
    partial.boundary.branching_complete = false;
    let complete = ModularClaim::Lagrangian(Box::new(category.lagrangians[1].clone()));
    let partial = ModularClaim::Lagrangian(Box::new(partial));
    let files = certificates(&category, &[&complete, &partial]).unwrap();
    let source = &files[0].source;
    assert!(source.contains("-- Open: claim 1 \"the boundary fusion ring"));
    assert!(!source.contains("-- Open: claim 0"));
}

#[test]
fn an_incomplete_boundary_keeps_the_table_and_independent_claims() {
    use weyl_lean::modular::check_claims;
    use weyl_topo::condensation::ModularClaim;
    let lean = LeanProject::discover();
    if let Some(reason) = lean.unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let category = ModularCategory::from_quantum_double(FinGroup::cyclic(2)).unwrap();
    // The numerical table remains intact. The categorical module chart has
    // no consistent list of objects, so this witness cannot be constructed.
    let mut malformed = category.lagrangians[0].clone();
    malformed.boundary.simple_objects.pop();
    let incomplete = ModularClaim::Lagrangian(Box::new(malformed));
    let complete = ModularClaim::Lagrangian(Box::new(category.lagrangians[1].clone()));
    let claims = [&incomplete, &complete];
    let files = weyl_lean::modular::certificates(&category, &claims).unwrap();
    assert!(files[0].source.contains("-- Open: claim 0"));
    assert!(!files[0].source.contains("-- Open: claim 1"));
    assert!(
        files
            .iter()
            .any(|file| file.facts.contains(&(1, weyl_lean::modular::Fact::Modules)))
    );
    assert!(
        !files
            .iter()
            .any(|file| file.facts.iter().any(|&(i, _)| i == 0))
    );
    let reports = check_claims(&lean, &category, &claims).unwrap();
    assert_eq!(reports.len(), 2);
    assert!(!reports[0].is_complete());
    assert!(
        reports[0]
            .proved
            .iter()
            .any(|s| s.contains("modular relations"))
    );
    assert!(
        reports[0]
            .open
            .iter()
            .any(|s| s.contains("boundary table shape"))
    );
    assert!(reports[1].is_complete(), "{:?}", reports[1]);
    let strict = check_category(&category, &claims);
    assert!(matches!(strict, Err(Failure::NotRun(_))), "{strict:?}");
}

#[test]
fn relabelled_modular_tables_disagree_with_the_input_witnesses() {
    if let Some(reason) = LeanProject::discover().unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    for mut category in [
        ModularCategory::from_quantum_double(FinGroup::symmetric(3)).unwrap(),
        ModularCategory::from_twisted_double(FinGroup::cyclic(2), &[1]).unwrap(),
        ModularCategory::from_chiral_double("Fibonacci", FusionData::fibonacci()).unwrap(),
    ] {
        // Keep the vacuum fixed and exchange two distinct twists. All modular
        // relations and the Verlinde rules still hold under the new indexing.
        let i = 1;
        let j = (2..category.t.len())
            .find(|&j| category.t[i] != category.t[j])
            .unwrap();
        category.t.swap(i, j);
        category.dims.swap(i, j);
        category.s.swap(i, j);
        for row in &mut category.s {
            row.swap(i, j);
        }
        let result = check_category(&category, &[]);
        assert!(
            // The category was generated from the origin, not submitted as a claim.
            matches!(result, Err(Failure::NotRun(ref reason)) if reason.contains("is false")),
            "{}: {result:?}",
            category.name
        );
    }
}

#[test]
fn exact_group_checks_keep_the_character_labels_even_without_boundaries() {
    use weyl_lean::modular::{check, check_double, check_twisted};
    use weyl_num::Cyclotomic;
    use weyl_topo::{GroupCohomology, QuantumDouble, TwistedQuantumDouble};
    if let Some(reason) = LeanProject::discover().unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let swap = |s: &mut [Vec<Cyclotomic>], t: &mut [Cyclotomic]| {
        let j = (2..t.len()).find(|&j| t[1] != t[j]).unwrap();
        t.swap(1, j);
        s.swap(1, j);
        for row in s {
            row.swap(1, j);
        }
    };
    let g = FinGroup::cyclic(2);
    let mut d = QuantumDouble::new(g.clone()).unwrap();
    check_double(&d).unwrap();
    swap(&mut d.s, &mut d.t);
    check(d.modular(), &[]).unwrap();
    let err = check_double(&d).unwrap_err();
    assert!(err.contains("is false"), "{err}");

    let twist = GroupCohomology::compute(&g, 3)
        .unwrap()
        .generator(0)
        .unwrap();
    let mut d = TwistedQuantumDouble::new(g, twist).unwrap();
    check_twisted(&d, &[], &[]).unwrap();
    swap(&mut d.s, &mut d.t);
    check(d.modular(), &[]).unwrap();
    let err = check_twisted(&d, &[], &[]).unwrap_err();
    assert!(err.contains("is false"), "{err}");
}

#[test]
fn double_boundaries_are_bound_to_normalized_inducing_data() {
    use weyl_topo::condensation::ModularClaim;
    if let Some(reason) = LeanProject::discover().unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let z2 = FinGroup::cyclic(2);
    let toric = ModularCategory::from_quantum_double(z2.clone()).unwrap();
    let reject = |algebra| {
        let result = check_category(&toric, &[&ModularClaim::Lagrangian(Box::new(algebra))]);
        assert!(matches!(result, Err(Failure::Refuted(_))), "{result:?}");
    };
    // The other boundary is individually valid but induces different multiplicities.
    let mut wrong_subgroup = toric.lagrangians[0].clone();
    wrong_subgroup.subgroup_witness = toric.lagrangians[1].subgroup_witness.clone();
    reject(wrong_subgroup);

    // The commutator phase cannot see a constant offset. Normalization must.
    let mut wrong_phase = toric.lagrangians[1].clone();
    let (_, psi) = wrong_phase.subgroup_witness.as_mut().unwrap();
    psi.den = 2;
    psi.values.fill(1);
    reject(wrong_phase);

    let klein = ModularCategory::from_quantum_double(FinGroup::direct_product(&z2, &z2)).unwrap();
    let projective = klein
        .lagrangians
        .iter()
        .find(|a| {
            let (_, psi) = a.subgroup_witness.as_ref().unwrap();
            !psi.is_trivial()
        })
        .unwrap();
    let claim = ModularClaim::Lagrangian(Box::new(projective.clone()));
    check_category(&klein, &[&claim]).unwrap();
}
