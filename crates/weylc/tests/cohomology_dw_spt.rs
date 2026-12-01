use weyl_syntax::DiagCode;
use weylc::CompileSession;
const MODEL: &str = include_str!("../../../examples/double_semion_czx.weyl");
const INVALID: &str = include_str!("../../../examples/double_semion_invalid_boundary.weyl");
#[test]
fn double_semion_spt_and_czx_boundary_execute() {
    let session = CompileSession::from_source("double_semion.weyl", MODEL);
    let checked = session.check();
    assert!(
        !checked.has_errors(),
        "{}",
        session.render_diagnostics(&checked.diagnostics)
    );
    let report = weylc::exact::execute(&checked.exact, false);
    assert!(report.ok());
    let text = weylc::exact::render(&checked.exact, &report);
    for expected in [
        "4 anyons",
        "GSD = tr(∏_v Q_v ∏_p B_p) = 4",
        "GSD = 1",
        "[U_g, H] = 0",
        "SPT edge symmetry",
    ] {
        assert!(text.contains(expected), "{text}");
    }
}
#[test]
fn false_equivalence_and_obstructed_boundary_have_specific_diagnostics() {
    for (src, code, reason) in [
        (INVALID.to_owned(), DiagCode::E0372, "non-trivial"),
        (
            MODEL.replace("claim ω ~ ω", "claim ω ~ 0"),
            DiagCode::E0350,
            "not cohomologous",
        ),
    ] {
        let session = CompileSession::from_source("rejected.weyl", src);
        let checked = session.check();
        assert!(
            checked
                .diagnostics
                .iter()
                .any(|d| d.code == code && d.message.contains(reason)),
            "{}",
            session.render_diagnostics(&checked.diagnostics)
        );
    }
}
#[test]
fn fourth_cohomology_and_zero_classes() {
    let source = "model Fourth cohomology\n\ndefine ω ≔ generator 1 of H⁴(ℤ₂ × ℤ₂, U(1))\ndefine z ≔ 0 of H⁴(ℤ₂, U(1))\nclaim ω ~ ω\nclaim z ~ 0\n";
    let session = CompileSession::from_source("h4.weyl", source);
    let checked = session.check();
    assert!(
        !checked.has_errors(),
        "{}",
        session.render_diagnostics(&checked.diagnostics)
    );
    let bad = CompileSession::from_source("bad.weyl", source.replace("claim ω ~ ω", "claim ω ~ 0"))
        .check();
    assert!(bad.diagnostics.iter().any(|d| d.code == DiagCode::E0350));
}
#[test]
fn invalid_claims_are_not_silently_accepted() {
    for claim in [
        "claim [U_g, unknown] = 0",
        "claim g ↦ U_g : representation of ℤ₃",
        "claim dim ground space of H_dw = 5",
        "claim arbitrary nonsense",
        "define U_edge ≔ EdgeSymmetry(ω, 4)",
    ] {
        let session =
            CompileSession::from_source("invalid_claim.weyl", format!("{MODEL}\n{claim}\n"));
        assert!(session.check().has_errors(), "accepted {claim}");
    }
}
#[test]
fn edge_symmetry_and_classifier_limits_are_reported() {
    let z3 = "model Z3 edge\n\nω ≔ generator 1 of H³(ℤ₃, U(1))\ndefine U ≔ EdgeSymmetry(ω, 3)\nclaim U² = I\n";
    let checked = CompileSession::from_source("z3.weyl", z3).check();
    assert!(
        checked
            .diagnostics
            .iter()
            .any(|d| d.message.contains("does not square to identity"))
    );
    // ℤ₄ × ℤ₄ has explicit Künneth generators, but its Smith classifier exceeds the budget:
    // the declaration succeeds and an equivalence claim reports why it cannot be decided.
    let large = "model Large abelian\n\nω ≔ generator 1 of H³(ℤ₄ × ℤ₄, U(1))\nclaim ω ~ ω\n";
    let checked = CompileSession::from_source("large.weyl", large).check();
    assert!(
        checked
            .diagnostics
            .iter()
            .all(|d| d.code == DiagCode::E0350 && d.message.contains("budget")),
        "{:?}",
        checked.diagnostics
    );
    assert!(checked.has_errors());
}
