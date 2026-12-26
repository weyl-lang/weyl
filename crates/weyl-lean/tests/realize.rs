//! Negative cases preserve all the individual generator types.
use weyl_canonical::PauliAxis::{X, Y, Z};
use weyl_core::{CoreModule, CoreRealize, CoreTerm, CoreTheory, GenAlgebra, GenDecl, Obj};
use weyl_lean::{
    lean::LeanProject,
    realize::{check_module, lean_source},
};

fn presentation(gens: &[(&str, GenAlgebra)], indexed: bool) -> CoreModule {
    let mut theory = CoreTheory {
        name: "T".into(),
        objects: vec!["Q".into()],
        ..Default::default()
    };
    let mut map = CoreRealize {
        name: "R".into(),
        source_theory: "T".into(),
        target_theory: "T".into(),
        obj_map: Default::default(),
        gen_map: Default::default(),
    };
    for (name, alg) in gens {
        let params = if indexed {
            vec![("i".into(), "sites".into())]
        } else {
            vec![]
        };
        theory.generators.insert(
            (*name).into(),
            GenDecl::in_algebra(*name, params, Obj::named("Q"), alg.clone()),
        );
        map.gen_map
            .insert((*name).into(), CoreTerm::generator(*name, vec![]));
    }
    CoreModule {
        theories: [("T".into(), theory)].into(),
        global_realizations: vec![map],
        ..Default::default()
    }
}

#[test]
fn unmapped_operator_and_opaque_target_never_certify() {
    let mut module = presentation(
        &[(
            "a",
            GenAlgebra::Fermion {
                family: "c".into(),
                dagger: false,
            },
        )],
        false,
    );
    let target = CoreTheory {
        name: "D".into(),
        ..Default::default()
    };
    module.theories.insert("D".into(), target);
    module.global_realizations[0].target_theory = "D".into();
    assert!(
        lean_source(&module)
            .unwrap_err()
            .contains("unknown generator")
    );
    module.global_realizations[0].gen_map.clear();
    assert!(lean_source(&module).unwrap_err().contains("unmapped"));
    assert!(lean_source(&CoreModule::default()).unwrap().1.is_empty());
}

#[test]
fn physical_identity_cannot_erase_a_wrong_object() {
    let mut module = presentation(
        &[(
            "p",
            GenAlgebra::Pauli {
                family: "s".into(),
                axis: X,
            },
        )],
        false,
    );
    module
        .theories
        .get_mut("T")
        .unwrap()
        .objects
        .push("Other".into());
    module.global_realizations[0]
        .gen_map
        .insert("p".into(), CoreTerm::Id(Obj::named("Other")));
    let (file, claims) = lean_source(&module).unwrap();
    assert!(file.contains("breaks functoriality"));
    assert!(!claims.iter().any(|name| name.ends_with(".functoriality")));
}

#[test]
fn pauli_orientation_and_indexed_commutation() {
    let project = LeanProject::discover();
    if let Some(why) = project.unavailable() {
        eprintln!("skipped: {why}");
        return;
    }
    let pauli = |axis| GenAlgebra::Pauli {
        family: "s".into(),
        axis,
    };
    let mut module = presentation(&[("a", pauli(X)), ("b", pauli(Y)), ("d", pauli(Z))], true);
    let checked = check_module(&project, &module).unwrap();
    for name in [
        "indexedSlots",
        "slotIdentity",
        "axisOrientation",
        "indexedRelations",
        "functoriality",
    ] {
        assert!(checked.iter().any(|p| p.ends_with(name)), "{checked:?}");
    }
    let mut rotated = module.clone();
    for (name, target) in [("a", "b"), ("b", "d"), ("d", "a")] {
        rotated.global_realizations[0]
            .gen_map
            .insert(name.into(), CoreTerm::generator(target, vec![]));
    }
    check_module(&project, &rotated).unwrap();
    let map = &mut module.global_realizations[0].gen_map;
    map.insert("a".into(), CoreTerm::generator("b", vec![]));
    map.insert("b".into(), CoreTerm::generator("a", vec![]));
    assert!(check_module(&project, &module).is_err());
}

#[test]
fn car_adjoint_and_distinct_modes() {
    let project = LeanProject::discover();
    if let Some(why) = project.unavailable() {
        eprintln!("skipped: {why}");
        return;
    }
    let car = |family: &str, dagger| GenAlgebra::Fermion {
        family: family.into(),
        dagger,
    };
    let mut module = presentation(
        &[
            ("a", car("A", false)),
            ("ad", car("A", true)),
            ("b", car("B", false)),
        ],
        false,
    );
    let a = CoreTerm::generator("a", vec![]);
    module.global_realizations[0]
        .gen_map
        .insert("ad".into(), CoreTerm::adj(a.clone()));
    check_module(&project, &module).unwrap();
    let mut broken = module.clone();
    broken.global_realizations[0]
        .gen_map
        .insert("ad".into(), a.clone());
    assert!(check_module(&project, &broken).is_err());
    module.global_realizations[0].gen_map.insert("b".into(), a);
    assert!(check_module(&project, &module).is_err());
}

#[test]
fn majoranas_can_be_realized_by_fermion_polynomials() {
    let project = LeanProject::discover();
    if let Some(why) = project.unavailable() {
        eprintln!("skipped: {why}");
        return;
    }
    let mut module = presentation(
        &[
            (
                "u",
                GenAlgebra::Majorana {
                    family: "one".into(),
                },
            ),
            (
                "v",
                GenAlgebra::Majorana {
                    family: "two".into(),
                },
            ),
        ],
        false,
    );
    let mut target = presentation(
        &[(
            "a",
            GenAlgebra::Fermion {
                family: "c".into(),
                dagger: false,
            },
        )],
        false,
    )
    .theories
    .remove("T")
    .unwrap();
    target.name = "D".into();
    module.theories.insert("D".into(), target);
    module.global_realizations[0].target_theory = "D".into();
    let a = CoreTerm::generator("a", vec![]);
    let ad = CoreTerm::adj(a.clone());
    let u = CoreTerm::plus(a.clone(), ad.clone());
    let v = CoreTerm::plus(
        CoreTerm::scale(weyl_core::Coeff::imag_unit().neg(), a),
        CoreTerm::scale(weyl_core::Coeff::imag_unit(), ad),
    );
    let map = &mut module.global_realizations[0].gen_map;
    map.insert("u".into(), u.clone());
    map.insert("v".into(), v);
    check_module(&project, &module).unwrap();
    module.global_realizations[0].gen_map.insert("v".into(), u);
    assert!(check_module(&project, &module).is_err());
}
