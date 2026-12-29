use weyl_core::{CoreTerm, FormatStyle, format_term};
use weyl_lean::{derivation, lean::LeanProject};
use weylc::CompileSession;

#[test]
fn kernel_replays_fusion_diagrams_using_the_local_symbols() {
    let session = CompileSession::from_source(
        "comb.weyl",
        "
theory Ising {
    carrier fusion(Ising)
    obj 1, sigma, psi
    gen p : psi * psi -> I
    gen g : sigma * sigma -> psi
    gen s : psi * sigma -> sigma
    gen t : sigma * psi -> sigma
    derive bubble from adj(p) ; p { normalize(fusion) }
    derive spectator from (id(sigma) * adj(g)) ; (id(sigma) * g) { normalize(fusion) }
    derive crossing from braid(psi, psi) { normalize(fusion) }
    derive recouple from adj(s) ; (adj(g) * id(sigma)) ; (id(sigma) * g) ; t ; adj(s) ; (adj(g) * id(sigma)) ; (id(sigma) * g) ; t { normalize(fusion) }
}
theory Fib {
    carrier fusion(Fibonacci)
    obj 1, tau
    gen v : tau * tau -> tau
    derive loopback from (id(tau) * adj(v)) ; (id(tau) * braid(tau, tau)) ; (id(tau) * adj(braid(tau, tau))) ; (id(tau) * v) { normalize(fusion) }
}
",
    );
    let report = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    let mut traces = report.core_derivations;
    assert_eq!(traces.len(), 5);
    let module = &report.hir.core;
    let exported = weylc::model_data::lean(&session.check()).unwrap();
    assert_eq!(exported.matches("theorem fusionDiagramStep_1").count(), 5);
    let project = LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let mut forged = traces
        .iter()
        .find(|t| t.name == "crossing")
        .unwrap()
        .clone();
    let CoreTerm::Scale { body, .. } = &forged.result else {
        panic!("expected -identity, got {:?}", forged.result)
    };
    forged.result = (**body).clone();
    forged.steps[0].after = format_term(&forged.result, FormatStyle::Ascii);
    forged.steps[0].result = Some(forged.result.clone());
    traces.push(forged);
    let checks = derivation::check_all(&project, module, &traces).unwrap();
    assert!(checks[..5].iter().all(|c| c.is_complete()), "{checks:?}");
    assert!(!checks[5].is_complete(), "{checks:?}");
    let output = project.run(&exported).unwrap();
    assert!(output.success, "{:?}", output.first_error());
}

#[test]
fn closed_fusion_laws_require_independent_kernel_evidence() {
    let session = CompileSession::from_source(
        "laws.weyl",
        "
theory Ising {
    carrier fusion(Ising)
    obj 1, sigma, psi
    gen p : psi * psi -> I
    rel bubble : adj(p) ; p = id(I)
    rule crossing : braid(psi, psi) ~> scale(-1, id(psi * psi)) @ exact
}
",
    );
    let offline = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    let pending = offline.fusion_laws_lean.as_ref().unwrap();
    assert_eq!(pending.open, ["Ising.bubble", "Ising.crossing"]);
    assert_eq!(offline.verification(), "inconclusive");
    let exported = weylc::model_data::lean(&session.check()).unwrap();
    assert_eq!(exported.matches("theorem fusionDiagramStep_1").count(), 2);
    if let Some(reason) = LeanProject::discover().unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let mut checked = offline.checked_by_lean().unwrap();
    assert_eq!(checked.verification(), "pass");
    assert!(checked.fusion_laws_lean.as_ref().unwrap().is_complete());

    let theory = checked.hir.core.theories.get_mut("Ising").unwrap();
    let CoreTerm::Scale { body, .. } = &theory.rules[0].rhs else {
        panic!("expected a scaled identity")
    };
    theory.rules[0].rhs = (**body).clone();
    let forged = checked.checked_by_lean().unwrap();
    assert_eq!(forged.verification(), "inconclusive");
    let remaining = forged.fusion_laws_lean.unwrap();
    assert_eq!(remaining.proved, ["Ising.bubble"]);
    assert_eq!(remaining.open.len(), 1);
    assert!(remaining.open[0].starts_with("Ising.crossing"));
}

#[test]
fn fusion_unit_wires_are_empty_in_rust_and_lean() {
    let source = "
theory Ising {
    carrier fusion(Ising)
    obj 1, sigma, psi
    gen p : psi * psi -> I
    rel leftUnit : id(I) * id(psi) = id(psi)
    rel rightUnit : id(psi) * id(I) = id(psi)
    rel cap : (id(sigma) * adj(p)) ; (id(sigma) * p) = id(sigma)
    rel scalar : scale(2, id(I)) * id(psi) = scale(2, id(psi))
}
";
    let session = CompileSession::from_source("unit.weyl", source);
    let offline = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    assert_eq!(offline.fusion_laws_lean.as_ref().unwrap().open.len(), 4);
    let exported = weylc::model_data::lean(&session.check()).unwrap();
    assert_eq!(exported.matches("theorem fusionDiagramStep_1").count(), 4);

    // Erasing a unit wire must leave its scalar coefficient intact.
    let wrong = CompileSession::from_source(
        "wrong.weyl",
        source.replace("= scale(2, id(psi))", "= id(psi)"),
    );
    let diagnostics = wrong.check().diagnostics;
    let rendered = wrong.render_diagnostics(&diagnostics);
    assert!(
        rendered.contains("scalar") && rendered.contains("refuted"),
        "{rendered}"
    );

    if let Some(reason) = LeanProject::discover().unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let checked = offline.checked_by_lean().unwrap();
    assert_eq!(
        checked.verification(),
        "pass",
        "{:?}",
        checked.fusion_laws_lean
    );
}

#[test]
fn symbolic_fusion_hypothesis_stays_open() {
    let session = CompileSession::from_source(
        "symbolic.weyl",
        "
theory Fib {
    carrier fusion(Fibonacci)
    obj 1, tau
    gen v : tau * tau -> tau
    rel symbol : braid(tau, tau) ; v = scale(R_tau, v)
}
",
    );
    let offline = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    let checked = offline.checked_by_lean().unwrap();
    assert_eq!(checked.verification(), "inconclusive");
    assert!(checked.fusion_laws_lean.unwrap().open[0].starts_with("Fib.symbol"));
    let export = weylc::model_data::lean(&session.check()).unwrap();
    assert!(export.contains("-- Open fusion law"));
}
