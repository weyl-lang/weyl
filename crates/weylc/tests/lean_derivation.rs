use weyl_core::{CoreTerm, FormatStyle, Obj, format_term};
use weyl_egraph::core_rewrite::export_trace_to_lean;
use weyl_lean::{derivation::check_all, lean::LeanProject};
use weylc::CompileSession;

#[test]
fn kernel_replays_each_fibonacci_step_and_rejects_an_altered_term() {
    let report = CompileSession::from_source(
        "fib.weyl",
        include_str!("../../../examples/core_fibonacci_derivation.weyl"),
    )
    .run_pipeline()
    .unwrap();
    let traces = &report.core_derivations;
    let source = export_trace_to_lean(&traces[0]);
    assert!(source.contains("calc") && source.contains("#print axioms"));
    let project = LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let checks = check_all(&project, &report.hir.core, traces).unwrap();
    assert!(checks.iter().all(|c| c.is_complete()), "{checks:?}");

    // Keep both the AST and printed endpoints consistent. Only Lean can reject this change.
    let mut altered = traces[0].clone();
    altered.result = CoreTerm::Id(Obj::Unit);
    let last = altered.steps.last_mut().unwrap();
    last.result = Some(altered.result.clone());
    last.after = format_term(&altered.result, FormatStyle::Ascii);
    let mut forged = traces[0].clone();
    forged.start = CoreTerm::Id(Obj::Unit);
    forged.steps[0].before = format_term(&forged.start, FormatStyle::Ascii);
    let mixed = check_all(
        &project,
        &report.hir.core,
        &[altered, traces[1].clone(), forged],
    )
    .unwrap();
    assert!(
        mixed[0].open[0].contains("Lean could not prove"),
        "{mixed:?}"
    );
    assert!(mixed[1].is_complete(), "{mixed:?}");
    assert!(mixed[2].open[0].contains("declared start"), "{mixed:?}");
}

#[test]
fn a_transport_is_not_an_equality() {
    let report = CompileSession::from_source(
        "sym.weyl",
        include_str!("../../../examples/core_symtft_derivation.weyl"),
    )
    .run_pipeline()
    .unwrap();
    let project = LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let checks = check_all(&project, &report.hir.core, &report.core_derivations).unwrap();
    assert!(
        !checks[0].is_complete() && checks[2].is_complete(),
        "{checks:?}"
    );
    assert!(
        checks[2].proved.iter().any(|p| p == "transportStep0")
            && checks[2].proved.iter().any(|p| p == "transportStep1"),
        "{checks:?}"
    );
    assert!(
        !checks[2]
            .open
            .iter()
            .any(|s| s.contains("unbound variable")),
        "{checks:?}"
    );
    assert!(
        checks[1].is_complete() && checks[3].is_complete(),
        "{checks:?}"
    );
    let verdicts = weyl_symtft::analyze_core_module(&report.hir.core).verdicts;
    let routed = weyl_lean::derivation::check_all_with_verdicts(
        &project,
        &report.hir.core,
        &report.core_derivations[..1],
        &verdicts,
    )
    .unwrap();
    assert!(routed[0].is_complete(), "{routed:?}");
    assert!(
        routed[0]
            .proved
            .iter()
            .any(|proof| proof.ends_with("MappedSubpresentation.functoriality"))
    );
    // Removing the image of line_m invalidates a source relation even
    // though this particular derivation mentions only line_e.
    let mut broken = report.hir.core.clone();
    let route = broken
        .global_realizations
        .iter_mut()
        .find(|r| r.name == "Condense_e_Map")
        .unwrap();
    route.gen_map.remove("line_m");
    let incomplete = weyl_lean::derivation::check_all_with_verdicts(
        &project,
        &broken,
        &report.core_derivations[..1],
        &verdicts,
    )
    .unwrap();
    assert!(!incomplete[0].is_complete(), "{incomplete:?}");
    let proof = weyl_lean::derivation::export_with_verdicts(
        &report.hir.core,
        &report.core_derivations[2],
        &verdicts,
    )
    .unwrap();
    assert!(!proof.contains("-- Open:"));
    let wrapped = format!(
        "import Std\nnamespace WeylModel.Trace2\n{}\nend WeylModel.Trace2",
        proof.strip_prefix("import Std\n").unwrap()
    );
    let output = project.run(&wrapped).unwrap();
    assert!(output.success, "{:?}", output.first_error());
}

#[test]
fn exact_parameters_are_quantified_and_assumptions_stay_open() {
    let program = r#"
theory T {
    obj H
    gen f : H -> H
    gen g : H -> H
    rule absorb(y : H -> H) : g ; y ~> g @ exact
    rule hyp : f ; f ~> id(H) @ assumed "mean-field-closure"
    derive absorb_f from g ; f {
        saturate(absorb, limit = 8)
    }
    derive assumed_f from f ; f {
        saturate(hyp, limit = 8)
    }
}
"#;
    let report = CompileSession::from_source("params.weyl", program)
        .run_pipeline()
        .unwrap();
    let traces = &report.core_derivations;
    let source = export_trace_to_lean(&traces[0]);
    assert!(source.contains("∀ (p0 : D.Hom"));
    assert!(!export_trace_to_lean(&traces[1]).contains("theorem"));
    let project = LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let checks = check_all(&project, &report.hir.core, traces).unwrap();
    assert!(
        checks[0].is_complete() && checks[1].proved.is_empty() && !checks[1].is_complete(),
        "{checks:?}"
    );
}

#[test]
fn substitution_and_target_normalization_are_distinct_obligations() {
    let program = r#"
theory A {
    obj H
    gen f : H -> H
}
theory B {
    obj K
    gen g : K -> K
}
realize Send : A -> B {
    obj H => K
    gen f => id(K)
}
derive mapped in A from f ; f {
    realize(Send)
}
"#;
    let report = CompileSession::from_source("map.weyl", program)
        .run_pipeline()
        .unwrap();
    let project = LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let trace = &report.core_derivations[0];
    let source = weyl_lean::derivation::export(&report.hir.core, trace).unwrap();
    assert!(source.contains("StrictFunctor laws") && !source.contains("-- Open:"));
    assert!(source.contains("F.map (classOf laws input)"));
    let wrapped = format!(
        "import Std\nnamespace WeylModel.Trace0\n{}\nend WeylModel.Trace0",
        source.strip_prefix("import Std\n").unwrap()
    );
    let out = project.run(&wrapped).unwrap();
    let names = [
        "WeylModel.Trace0.transportStep0".to_string(),
        "WeylModel.Trace0.WeylCore.Audit.Step0.functoriality".to_string(),
        "WeylModel.Trace0.WeylCore.Audit.derive0".to_string(),
    ];
    assert!(weyl_lean::lean::audited(&out, &names, &[]), "{out:?}");
    let mut altered = trace.clone();
    altered.result = CoreTerm::generator("g", vec![]);
    altered.steps[0].after = format_term(&altered.result, FormatStyle::Ascii);
    altered.steps[0].result = Some(altered.result.clone());
    let checks = check_all(&project, &report.hir.core, &[trace.clone(), altered]).unwrap();
    assert_eq!(checks[0].proved.len(), 3, "{checks:?}");
    assert!(checks[0].is_complete(), "{checks:?}");
    assert!(
        checks[1]
            .open
            .iter()
            .any(|s| s.contains("Lean could not prove")),
        "{checks:?}"
    );
    assert_eq!(
        checks[1].proved,
        ["transportStep0", "WeylCore.Audit.Step0.functoriality"]
    );
}

#[test]
fn mapped_relations_require_proof_in_the_target() {
    let project = LeanProject::discover();
    if project.unavailable().is_some() {
        return;
    }
    let program = r#"
theory A {
    obj H
    gen f : H -> H
    rel involution : f ; f = id(H)
    rule right(y : H -> H) : y ; id(H) ~> y @ exact
}
theory B {
    obj K
    gen g : K -> K
    rel involution : g ; g = id(K)
}
realize Send : A -> B {
    obj H => K
    gen f => g
}
derive mapped in A from f {
    realize(Send)
}
"#;
    let mut report = CompileSession::from_source("map.weyl", program)
        .run_pipeline()
        .unwrap();
    for expected in [true, false] {
        // Remove the target law after elaboration to exercise Lean independently.
        if !expected {
            report
                .hir
                .core
                .theories
                .get_mut("B")
                .unwrap()
                .relations
                .clear();
        }
        let checks = check_all(&project, &report.hir.core, &report.core_derivations).unwrap();
        assert_eq!(checks[0].is_complete(), expected, "{checks:?}");
        assert_eq!(
            checks[0]
                .proved
                .iter()
                .any(|p| p.ends_with(".functoriality")),
            expected,
            "{checks:?}"
        );
        assert!(checks[0].proved.iter().any(|p| p == "transportStep0"));
    }
}

#[test]
fn strict_tensor_and_dagger_laws_survive_a_word_valued_object_map() {
    let program = r#"
theory Src {
    obj X
    gen f : X -> X Hermitian
    rel parallel : adj(f * f) = f * f
    rule addid(z : X -> X) : z + zero(X, X) ~> z @ exact
}
theory Dst {
    obj Y, Z
    gen g : Y * Z -> Y * Z Hermitian
    rel parallel : adj(g * g) = g * g
    rule addid(z : Y * Z -> Y * Z) : z + zero(Y * Z, Y * Z) ~> z @ exact
}
realize Send : Src -> Dst {
    obj X => Y * Z
    gen f => g
}
derive mapped in Src from f * f {
    realize(Send)
}
"#;
    let session = CompileSession::from_source("tensor-map.weyl", program);
    let mut report = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    let project = LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let good = check_all(&project, &report.hir.core, &report.core_derivations).unwrap();
    assert!(good[0].is_complete(), "{good:?}");
    let dst = report.hir.core.theories.get_mut("Dst").unwrap();
    dst.generators.get_mut("g").unwrap().hermitian = false;
    let bad = check_all(&project, &report.hir.core, &report.core_derivations).unwrap();
    assert!(!bad[0].is_complete(), "{bad:?}");
    dst_change_domain(&mut report.hir.core);
    let ill_typed = check_all(&project, &report.hir.core, &report.core_derivations).unwrap();
    assert!(!ill_typed[0].is_complete(), "{ill_typed:?}");

    fn dst_change_domain(module: &mut weyl_core::CoreModule) {
        let g = module
            .theories
            .get_mut("Dst")
            .unwrap()
            .generators
            .get_mut("g")
            .unwrap();
        g.hermitian = true;
        g.dom = Obj::named("Y");
        g.cod = Obj::named("Y");
    }
}

#[test]
fn pointed_quotient_maps_identities_only_with_the_verified_branching() {
    let session = CompileSession::from_source(
        "pointed.weyl",
        r#"
theory Bulk { carrier drinfeld(Z2) obj 1, e, m, f }
theory Bdy { obj 1 }
transform C : Bulk -> Bdy = condense {1, e}
derive mapped in Bulk from id(e) { transform(C) }
"#,
    );
    let report = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    let project = LeanProject::discover();
    if project.unavailable().is_some() {
        return;
    }
    let module = &report.hir.core;
    let verdicts = weyl_symtft::analyze_core_module(module).verdicts;
    let checks = weyl_lean::derivation::check_all_with_verdicts(
        &project,
        module,
        &report.core_derivations,
        &verdicts,
    )
    .unwrap();
    assert!(checks[0].is_complete(), "{checks:?}");
    let mut wrong = verdicts.clone();
    wrong.clear();
    let checks = weyl_lean::derivation::check_all_with_verdicts(
        &project,
        module,
        &report.core_derivations,
        &wrong,
    )
    .unwrap();
    assert!(!checks[0].is_complete(), "{checks:?}");
}

#[test]
fn closed_mpo_relations_descend_to_the_fusion_algebra() {
    let session = CompileSession::from_source(
        "closed.weyl",
        include_str!("../../../examples/symtft_closed_loop.weyl"),
    );
    let report = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    let module = &report.hir.core;
    let trace = report
        .core_derivations
        .iter()
        .find(|t| t.name == "rep_s3_mpo_transport")
        .unwrap();
    let source = weyl_lean::derivation::export(module, trace).unwrap();
    assert!(source.contains("FusionCheck.Model") && source.contains("F.map (classOf laws input)"));
    assert!(!source.contains("-- Open:") && !source.contains("RealizeCheck.Model"));
    let project = LeanProject::discover();
    if project.unavailable().is_some() {
        return;
    }
    let check = check_all(&project, module, std::slice::from_ref(trace)).unwrap();
    assert!(
        check[0].is_complete()
            && check[0]
                .proved
                .iter()
                .any(|name| name.ends_with(".functoriality")),
        "{check:?}"
    );
    let out = project.run(&source).unwrap();
    assert!(out.success, "{:?}", out.first_error());
    // The trace itself mentions only sigma. Mapping epsilon to sigma
    // must still fail the check of the defining equations.
    let mut broken = module.clone();
    let real = broken
        .global_realizations
        .iter_mut()
        .find(|r| r.name == "RepS3_To_MPO")
        .unwrap();
    real.gen_map
        .insert("L_eps".into(), real.gen_map["L_sigma"].clone());
    let check = check_all(&project, &broken, std::slice::from_ref(trace)).unwrap();
    assert!(
        !check[0].is_complete() && check[0].proved.iter().any(|p| p == "transportStep0"),
        "{check:?}"
    );
}

#[test]
fn fusion_normalization_recomputes_the_loop_product() {
    let session = CompileSession::from_source(
        "loops.weyl",
        r#"
given C : fusion category Vec(Z4)
derive cube in SurfaceModel from O_g1 ; O_g1 ; O_g1 { normalize(fusion) }
derive adjoint in SurfaceModel from adj(O_g1) ; O_g2 { normalize(fusion) }
"#,
    );
    let mut report = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    let project = LeanProject::discover();
    if project.unavailable().is_some() {
        return;
    }
    let altered = &mut report.core_derivations[1];
    altered.result = CoreTerm::generator("O_g2", vec![]);
    altered.steps[0].result = Some(altered.result.clone());
    altered.steps[0].after = format_term(&altered.result, FormatStyle::Ascii);
    let checks = check_all(&project, &report.hir.core, &report.core_derivations).unwrap();
    assert!(
        checks[0].is_complete() && !checks[1].is_complete(),
        "{checks:?}"
    );
    assert!(
        checks[0].proved.iter().any(|p| p == "fusionRules"),
        "{checks:?}"
    );
}

#[test]
fn true_certificates_for_other_condensations_never_certify_the_report() {
    let session = CompileSession::from_source(
        "subjects.weyl",
        r#"
theory Bulk { carrier drinfeld(Z2) obj 1, e, m, f }
theory Bdy { obj 1, g }
transform E : Bulk -> Bdy = condense {1, e}
transform M : Bulk -> Bdy = condense {1, m}
"#,
    );
    let run = || {
        session
            .run_pipeline()
            .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)))
    };
    let mut stale = session.check();
    stale.hir.core.global_transforms.swap(0, 1);
    assert!(weylc::model_data::lean(&stale).is_err());
    assert!(
        session
            .run_checked_with(stale, &Default::default(), Default::default())
            .is_err()
    );
    let mut swapped = run();
    let claims = &mut swapped.symtft_instances[0].claims;
    assert_ne!(claims[0].1, claims[1].1);
    claims[0].1 = claims[1].1.clone();
    let err = swapped.checked_by_lean().unwrap_err();
    assert!(
        err[0]
            .message
            .contains("does not match the declared transform"),
        "{err:?}"
    );
    let mut repeated = run();
    repeated.symtft_instances[0].claims[0].0 = 1;
    assert!(repeated.checked_by_lean().is_err());
    let mut missing = run();
    missing.symtft_instances.clear();
    assert!(missing.checked_by_lean().is_err());
    let mut unrelated = run();
    unrelated.symtft_instances = run().symtft_instances;
    assert!(unrelated.checked_by_lean().is_err());
    let mut changed = run();
    changed.hir.core.global_transforms.swap(0, 1);
    assert!(changed.checked_by_lean().is_err());
    let mut forged = run();
    for a in &mut forged.symtft_analyses {
        a.lean.proved.push("edited".into());
        a.lean.open.clear();
    }
    assert_eq!(forged.verification(), "inconclusive");
    if LeanProject::discover().unavailable().is_some() {
        return;
    }
    let mut checked = forged.checked_by_lean().unwrap();
    assert_eq!(
        checked.verification(),
        "pass",
        "{:?}",
        checked.symtft_analyses
    );
    checked.symtft_analyses.swap(0, 1);
    assert_eq!(checked.verification(), "inconclusive");
    assert!(checked.checked_by_lean().is_err());
}

#[test]
fn editing_or_dropping_a_checked_trace_revokes_the_report_verdict() {
    let session = CompileSession::from_source(
        "traces.weyl",
        r#"
theory Src { obj X derive unit from id(X) { normalize(monoidal) } }
"#,
    );
    let report = session.run_pipeline().unwrap();
    if LeanProject::discover().unavailable().is_some() {
        return;
    }
    let mut checked = report.checked_by_lean().unwrap();
    assert_eq!(checked.verification(), "pass");
    checked.core_derivations[0].result = CoreTerm::Id(Obj::Unit);
    assert_eq!(checked.verification(), "inconclusive");
    checked.core_derivations.clear();
    assert_eq!(checked.verification(), "inconclusive");
    assert!(checked.checked_by_lean().is_err());
}

#[test]
fn transforms_without_modular_data_cannot_inherit_a_pass() {
    let session = CompileSession::from_source(
        "deferred.weyl",
        r#"
theory Bare { obj 1, e }
theory Bdy { obj 1, g }
transform Unfounded : Bare -> Bdy := condense { 1, e }
"#,
    );
    let source = weylc::model_data::lean(&session.check()).unwrap();
    assert!(source.contains("-- Open: transform \"Unfounded\""));
    let mut offline = session.run_pipeline().unwrap();
    assert!(offline.symtft_instances.is_empty());
    let mut blank = CompileSession::from_source("blank.weyl", "")
        .run_pipeline()
        .unwrap();
    assert_eq!(blank.verification(), "not_requested");
    blank.hir.core = offline.hir.core.clone();
    assert_eq!(blank.verification(), "inconclusive");
    assert!(blank.checked_by_lean().is_err());
    let forged = &mut offline.symtft_analyses[0].lean;
    forged.proved.push("borrowed proof".into());
    forged.open.clear();
    assert_eq!(offline.verification(), "inconclusive");
    let audited = offline.checked_by_lean().unwrap();
    let check = &audited.symtft_analyses[0].lean;
    assert!(check.proved.is_empty() && !check.open.is_empty());
    assert_eq!(audited.verification(), "inconclusive");
}

#[test]
fn a_checked_obstruction_is_a_failed_verification() {
    let session = CompileSession::from_source(
        "fermion.weyl",
        r#"
theory Toric { carrier drinfeld(Z2) obj 1, e, m, f }
theory Bdy { obj 1, g }
transform Fermion : Toric -> Bdy := condense { 1, f }
"#,
    );
    let offline = session.run_pipeline().unwrap();
    assert_eq!(offline.status(), "obstructed");
    assert_eq!(offline.verification(), "inconclusive");
    if LeanProject::discover().unavailable().is_some() {
        return;
    }
    let audited = offline.checked_by_lean().unwrap();
    assert_eq!(audited.status(), "obstructed");
    assert!(audited.symtft_analyses[0].lean.is_complete());
    assert_eq!(audited.verification(), "failed");
}

#[test]
fn standalone_realizations_descend_on_every_hom_set() {
    use weyl_lean::realize::{audit_module, check_module, lean_source};
    let session = CompileSession::from_source(
        "standalone.weyl",
        r#"
theory A {
    obj H
    gen f : H -> H Hermitian
    rel involution : f ; f = id(H)
    rule right(y : H -> H) : y ; id(H) ~> y @ exact
}
theory B {
    obj K
    gen g : K -> K Hermitian
    rel involution : g ; g = id(K)
}
realize Send : A -> B {
    obj H => K
    gen f => g
}
realize Collapse : A -> B {
    obj H => K
    gen f => id(K)
}
"#,
    );
    let offline = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    assert!(offline.core_derivations.is_empty());
    assert_eq!(offline.verification(), "inconclusive");
    let (source, names) = lean_source(&offline.hir.core).unwrap();
    assert_eq!(names.len(), 2);
    assert!(source.contains("∀ F G : StrictFunctor laws"));
    assert!(!source.contains("def input"));
    let dump = weylc::model_data::lean(&session.check()).unwrap();
    assert!(dump.contains("F.unique G x"));
    let project = LeanProject::discover();
    if project.unavailable().is_some() {
        return;
    }
    let mut checked = offline.checked_by_lean().unwrap();
    assert_eq!(
        checked.verification(),
        "pass",
        "{:?}",
        checked.realization_lean
    );
    assert_eq!(checked.realization_lean.unwrap().proved, names);
    // A new target with no involution hypothesis invalidates just Send.
    let core = &mut checked.hir.core;
    core.theories.get_mut("B").unwrap().relations.clear();
    let partial = audit_module(&project, core).unwrap().unwrap();
    assert_eq!(partial.proved.len(), 1, "{partial:?}");
    assert!(
        partial.open.iter().any(|e| e.contains("Send")),
        "{partial:?}"
    );
    assert!(check_module(&project, core).is_err());
}

#[test]
fn forged_quotient_with_the_same_output_is_not_a_transform_witness() {
    use weyl_core::{TransformVerdict, VerifiedTransform};
    use weyl_lean::derivation::{Routes, check_all_with_verdicts, export_with_verdicts};
    let report = CompileSession::from_source(
        "forged.weyl",
        r#"
theory Bulk { carrier drinfeld(Z2) obj 1, e, m, f }
theory Bdy { obj 1 }
transform C : Bulk -> Bdy = condense {1, e}
derive mapped in Bulk from id(e) { transform(C) }
"#,
    )
    .run_pipeline()
    .unwrap();
    let mut core = report.hir.core;
    let (findings, routes) = Routes::analyze(&core);
    let mut forged = findings.verdicts;
    let TransformVerdict::Verified(VerifiedTransform::Quotient { condensed }) =
        forged.get_mut("C").unwrap()
    else {
        panic!("expected quotient")
    };
    // This extra summand cannot be detected by checking the endpoint id(e).
    condensed.insert("m".into(), 1);
    let trace = &report.core_derivations[0];
    let source = export_with_verdicts(&core, trace, &forged).unwrap();
    assert!(source.contains("-- Open:") && !source.contains("theorem transportStep"));
    let checks = check_all_with_verdicts(
        &LeanProject::discover(),
        &core,
        &report.core_derivations,
        &forged,
    )
    .unwrap();
    assert!(!checks[0].is_complete());
    core.global_transforms.clear();
    assert!(routes.export(&core, trace).is_err());
}

#[test]
fn an_endpoint_match_does_not_identify_gauging() {
    let session = CompileSession::from_source(
        "gauge.weyl",
        r#"
theory A { obj H gen f : H -> H }
theory B { obj K gen g : K -> K }
realize Send : A -> B {
    obj H => K
    gen f => g
}
transform G : A -> B = gauge Z2
derive mapped in A from f { transform(G) }
"#,
    );
    let mut report = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    let trace = &report.core_derivations[0];
    let core = &mut report.hir.core;
    let source = weyl_lean::derivation::export(core, trace).unwrap();
    assert!(
        source.contains("implements gauging by Z2"),
        "{:?}",
        source.lines().last()
    );
    let mut unrelated = core.global_realizations[0].clone();
    unrelated.name = "Other".into();
    core.global_realizations.push(unrelated);
    let ambiguous = weyl_lean::derivation::export(core, trace).unwrap();
    assert!(ambiguous.contains("ambiguous gauge realization"));
}

#[test]
fn indexed_functors_quantify_over_the_whole_family() {
    let session = CompileSession::from_source(
        "family.weyl",
        r#"
theory A {
    obj H
    gen f[i,j] : H -> H Hermitian unitary
    rel involution : f[2,7] ; f[2,7] = id(H)
}
theory B {
    obj K
    gen g[i,j] : K -> K Hermitian unitary
    gen c : K -> K Hermitian unitary
    gen unrelated[i] : K -> K pauli(q, x)
}
realize Forward : A -> B {
    obj H => K
    gen f => g
}
realize Constant : A -> B {
    obj H => K
    gen f => c
}
derive through in A from f[3,7] { realize(Forward) }
derive fixed in A from f[2,7] { realize(Constant) }
"#,
    );
    let offline = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    let (source, names) = weyl_lean::realize::lean_source(&offline.hir.core).unwrap();
    assert_eq!(
        names.len(),
        2,
        "{:?}",
        source.lines().rev().take(3).collect::<Vec<_>>()
    );
    assert!(source.contains("∀ (i : WeylCore.Index × WeylCore.Index)"));
    assert!(!source.contains("RealizeCheck.Model"));
    assert!(source.contains(".literal (7)"));
    let project = LeanProject::discover();
    if project.unavailable().is_some() {
        return;
    }
    let mut checked = offline.checked_by_lean().unwrap();
    assert_eq!(
        checked.verification(),
        "pass",
        "{:?} {:?}",
        checked.realization_lean,
        checked
            .core_derivations
            .iter()
            .map(|t| &t.lean)
            .collect::<Vec<_>>()
    );
    let mut forged = checked.core_derivations[0].clone();
    forged.result = CoreTerm::generator(
        "g",
        vec![weyl_core::IndexArg::Int(7), weyl_core::IndexArg::Int(3)],
    );
    forged.steps[0].after = format_term(&forged.result, FormatStyle::Ascii);
    forged.steps[0].result = Some(forged.result.clone());
    let rejected = check_all(&project, &checked.hir.core, &[forged]).unwrap();
    assert!(!rejected[0].is_complete(), "{rejected:?}");
    let core = &mut checked.hir.core;
    core.theories
        .get_mut("B")
        .unwrap()
        .generators
        .get_mut("g")
        .unwrap()
        .unitary = false;
    let partial = weyl_lean::realize::audit_module(&project, core)
        .unwrap()
        .unwrap();
    assert_eq!(partial.proved.len(), 1, "{partial:?}");
    assert!(partial.open[0].contains("Forward"));
}

#[test]
fn rigid_and_braided_transport_respects_structural_maps_and_the_tensor_unit() {
    let session = CompileSession::from_source(
        "braided.weyl",
        r#"
theory A {
    obj X, Z
    rel rigid : (coeval(X) * id(X)) ; (id(X) * eval(X)) = id(X)
    rel cancel : braid(X,Z) ; braid_inv(Z,X) = id(X * Z)
}
theory B {
    obj Y, T
}
realize Keep : A -> B {
    obj X => Y
    obj Z => T
}
realize Forget : A -> B {
    obj X => Y
    obj Z => I
}
derive braided in A from braid(X,Z) { realize(Keep) }
derive dropped in A from braid(X,Z) { realize(Forget) }
derive paired in A from coeval(X) { realize(Keep) }
derive feedback in A from trace(X, braid(X,X)) { realize(Keep) }
derive full in A from trace(I, braid(X,X)) { realize(Keep) }
"#,
    );
    let report = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    let (source, names) = weyl_lean::realize::lean_source(&report.hir.core).unwrap();
    assert_eq!(
        names.len(),
        2,
        "{:?}",
        source.lines().rev().take(4).collect::<Vec<_>>()
    );
    assert!(source.contains("map_braid"));
    assert!(source.contains("Coeval"));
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
        checked
            .core_derivations
            .iter()
            .map(|t| &t.lean)
            .collect::<Vec<_>>()
    );
}
