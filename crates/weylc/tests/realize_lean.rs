use weyl_lean::lean::LeanProject;
use weylc::CompileSession;

#[test]
fn implicit_operator_relations_require_kernel_evidence() {
    let source = "
theory Source {
    obj Q
    gen A : Q -> Q pauli(s, x)
    gen B : Q -> Q pauli(s, z)
    gen c : Q -> Q fermion(f)
    gen cd : Q -> Q fermion(f, dag)
}
theory Target {
    obj D
    gen P : D -> D pauli(t, x)
    gen R : D -> D pauli(t, z)
    gen b : D -> D fermion(g)
    gen bd : D -> D fermion(g, dag)
}
realize Embed : Source -> Target {
    obj Q => D
    gen A => P
    gen B => R
    gen c => b
    gen cd => bd
}
";
    let run = |s: &str| {
        let session = CompileSession::from_source("operator-embedding.weyl", s);
        session
            .run_pipeline()
            .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)))
    };
    let offline = run(source);
    assert!(!offline.realization_lean.as_ref().unwrap().is_complete());
    assert_eq!(offline.verification(), "inconclusive");
    if let Some(reason) = LeanProject::discover().unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let checked = offline.checked_by_lean().unwrap();
    assert!(checked.realization_lean.as_ref().unwrap().is_complete());
    assert_eq!(checked.verification(), "pass");
    // Both substitutions preserve all individual type/adjoint/unitarity tags.
    for broken in [
        source.replace("B => R", "B => P"),
        source.replace("cd => bd", "cd => b"),
    ] {
        assert!(run(&broken).checked_by_lean().is_err());
    }
}

#[test]
fn kernel_replays_car_normalization_and_rejects_a_forged_result() {
    use weyl_core::{CoreTerm, FormatStyle, Obj, format_term};
    use weyl_lean::derivation::check_all;
    let source = "
theory Modes {
    obj F
    gen a : F -> F fermion(c)
    gen ad : F -> F fermion(c, dag)
    derive anticommutator from a ; ad + ad ; a { normalize(canonical) }
}
";
    let session = CompileSession::from_source("car.weyl", source);
    let report = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    let good = &report.core_derivations[0];
    let mut switched = good.clone();
    switched.steps[0].detail = "carrier=fusion".into();
    assert!(
        weyl_lean::derivation::export(&report.hir.core, &switched)
            .unwrap_err()
            .contains("wrong carrier")
    );
    assert_eq!(good.result, CoreTerm::Id(Obj::named("F")));
    let exported = weyl_egraph::trace::export_trace_to_lean(good);
    assert!(exported.contains("theorem operatorStep_1"));
    let project = LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let mut forged = good.clone();
    forged.result = CoreTerm::generator("a", vec![]);
    forged.steps[0].after = format_term(&forged.result, FormatStyle::Ascii);
    forged.steps[0].result = Some(forged.result.clone());
    let checks = check_all(&project, &report.hir.core, &[good.clone(), forged]).unwrap();
    assert!(checks[0].is_complete(), "{checks:?}");
    assert!(!checks[1].is_complete(), "{checks:?}");
}

#[test]
fn physical_realizations_preserve_the_complete_operator_presentation() {
    use weyl_core::{CoreTerm, Obj};
    use weyl_lean::realize::{check_module, lean_source};
    let report = CompileSession::from_source(
        "physical.weyl",
        include_str!("../../../examples/core_symtft_derivation.weyl"),
    )
    .run_pipeline()
    .unwrap();
    let core = &report.hir.core;
    let (source, names) = lean_source(core).unwrap();
    for real in &core.global_realizations {
        if real.target_theory != "SurfaceModel" {
            continue;
        }
        let src = &core.theories[&real.source_theory];
        let has = |name: &str| {
            names
                .iter()
                .any(|th| th.ends_with(&format!("_{}_{name}", real.name)))
        };
        for (name, ..) in src.exact_laws() {
            assert!(has(name), "{name}: {names:?}");
        }
        for g in src.generators.values() {
            if g.hermitian {
                assert!(has(&format!("{}_hermitian", g.name)));
            }
            if g.unitary {
                assert!(has(&format!("{}_unitary_left", g.name)));
                assert!(has(&format!("{}_unitary_right", g.name)));
            }
        }
    }
    assert_eq!(
        names
            .iter()
            .filter(|n| n.contains(".realizeOperators_"))
            .count(),
        42
    );
    assert_eq!(
        names
            .iter()
            .filter(|n| n.ends_with(".functoriality"))
            .count(),
        4
    );
    let project = LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let out = project.verified(&source, &names, &[]).unwrap();
    assert!(
        weyl_lean::lean::audited(&out, &names, &[]),
        "{:?}",
        out.first_error()
    );

    // The zero circuit intertwines everything, but fails the fusion identity.
    let mut broken = core.clone();
    broken
        .global_realizations
        .retain(|r| r.name == "IsingDualBridge");
    broken.global_realizations[0].gen_map.insert(
        "dual_kw".into(),
        CoreTerm::Zero {
            dom: Obj::named("Hilbert"),
            cod: Obj::named("Hilbert"),
        },
    );
    assert!(check_module(&project, &broken).is_err());
}

#[test]
fn physical_sites_are_injective_on_the_entire_indexed_family() {
    let session = CompileSession::from_source(
        "site-map.weyl",
        r#"
theory Source {
    obj Q
    gen X[i,j] : Q -> Q pauli(s, x)
    gen Z[i,j] : Q -> Q pauli(s, z)
    gen c[i] : Q -> Q fermion(f)
    gen cd[i] : Q -> Q fermion(f, dag)
    rel unit : X[2,7] ; X[2,7] = id(Q)
}
theory Target {
    obj D
    gen P[i,j] : D -> D pauli(t, x)
    gen R[i,j] : D -> D pauli(t, z)
    gen b[i] : D -> D fermion(g)
    gen bd[i] : D -> D fermion(g, dag)
}
realize Embed : Source -> Target {
    obj Q => D
    gen X => P
    gen Z => R
    gen c => bd
    gen cd => b
}
derive embed in Source from X[3,7] ; c[2] { realize(Embed) }
"#,
    );
    let report = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    let (source, names) = weyl_lean::realize::lean_source(&report.hir.core).unwrap();
    for suffix in [
        "indexedRelations",
        "physicalRelations",
        "slotIdentity",
        "indexedSlots",
        ".functoriality",
    ] {
        assert!(names.iter().any(|n| n.ends_with(suffix)), "{names:?}");
    }
    assert!(source.contains("(xs : List Port)"));
    assert!(!source.contains("def images"));
    assert!(!source.contains("def operatorImage0"));
    let project = LeanProject::discover();
    if project.unavailable().is_some() {
        return;
    }
    let checked = report.checked_by_lean().unwrap();
    assert_eq!(
        checked.verification(),
        "pass",
        "{:?} {:?}",
        checked.realization_lean,
        checked.core_derivations[0].lean
    );
    // Rebinding just one axis to an independent physical family invalidates
    // the source site's orientation and anticommutation relation.
    let mut broken = checked.hir.core;
    let g = broken
        .theories
        .get_mut("Target")
        .unwrap()
        .generators
        .get_mut("R")
        .unwrap();
    let Some(weyl_core::GenAlgebra::Pauli { family, .. }) = g.algebra.as_mut() else {
        unreachable!()
    };
    *family = "other".into();
    assert!(weyl_lean::realize::check_module(&project, &broken).is_err());
}
