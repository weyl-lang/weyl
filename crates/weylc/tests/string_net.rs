use weyl_syntax::DiagCode;
use weylc::CompileSession;

const MODEL: &str = include_str!("../../../examples/fibonacci_string_net.weyl");
const INVALID: &str = include_str!("../../../examples/fibonacci_string_net_invalid.weyl");

#[test]
fn fibonacci_source_expands_and_computes_its_ground_space() {
    let cell = include_str!("../../weyl-sir/src/cells.weyl")
        .lines()
        .nth(1)
        .unwrap()
        .split_once(" : ")
        .unwrap()
        .1;
    let source = MODEL.replace(
        "honeycomb lattice on a torus (circumference 2, height 2)",
        &format!("{cell} patch (2,2) on a torus"),
    );
    let session = CompileSession::from_source("fibonacci.weyl", source);
    let checked = session.check();
    assert!(
        !checked.has_errors(),
        "{}",
        session.render_diagnostics(&checked.diagnostics)
    );
    let report = weylc::exact::execute(&checked.exact, false);
    assert!(report.ok(), "{:?}", report.diagnostics);
    let text = weylc::exact::render(&checked.exact, &report);
    assert!(text.contains("19-edge adjacent patch:"));
    assert!(text.contains("GSD = tr(∏_v Q_v ∏_p B_p) = 4"));
    assert!(checked.exact.string_net().unwrap().adjacent_configurations > 0);
    assert!(checked.exact.pure);
}

#[test]
fn incoherent_associator_is_rejected_before_expansion() {
    let checked = CompileSession::from_source("invalid.weyl", INVALID).check();
    assert!(checked.has_errors());
    assert!(
        checked
            .diagnostics
            .iter()
            .any(|d| d.code == DiagCode::E0370 && d.message.contains("pentagon"))
    );
    assert!(checked.exact.string_net().unwrap().report.is_none());
}

#[test]
fn oriented_z3_string_net_has_nine_torus_sectors() {
    let source = MODEL
        .replace("fusion category Fibonacci", "fusion category Vec(ℤ₃)")
        .replace("ground space of H = 4", "ground space of H = 9");
    let session = CompileSession::from_source("z3.weyl", source);
    let checked = session.check();
    assert!(
        !checked.has_errors(),
        "{}",
        session.render_diagnostics(&checked.diagnostics)
    );
    assert_eq!(
        checked
            .exact
            .string_net()
            .unwrap()
            .report
            .as_ref()
            .unwrap()
            .ground_state_degeneracy,
        weyl_num::Cyclotomic::from_i64(1, 9)
    );
    assert!(checked.exact.string_net().unwrap().adjacent_configurations > 0);
}

#[test]
fn wrong_ground_space_claim_is_refuted() {
    let source = MODEL.replace("ground space of H = 4", "ground space of H = 5");
    let checked = CompileSession::from_source("wrong.weyl", source).check();
    assert!(
        checked
            .diagnostics
            .iter()
            .any(|d| d.code == DiagCode::E0341)
    );
}

#[test]
fn semion_twist_is_accepted_through_an_f_override() {
    // F^{111}_1 = −1 on Vec(ℤ₂) is the double-semion cocycle, D^ω(ℤ₂) with four sectors.
    let source = MODEL.replace(
        "fusion category Fibonacci",
        "fusion category Vec(ℤ₂) with F[1,1,1,1,0,0] = -1",
    );
    let session = CompileSession::from_source("semion.weyl", source);
    let checked = session.check();
    assert!(
        !checked.has_errors(),
        "{}",
        session.render_diagnostics(&checked.diagnostics)
    );
}

#[test]
fn second_state_space_is_reported_as_a_duplicate() {
    let source = MODEL.replace(
        "given  q : StringNet<𝒞> on edges(Λ)",
        "given  q : StringNet<𝒞> on edges(Λ)\ngiven  r : StringNet<𝒞> on edges(Λ)",
    );
    let checked = CompileSession::from_source("twice.weyl", source).check();
    assert!(
        checked
            .diagnostics
            .iter()
            .any(|d| d.message.contains("declare one string-net state space"))
    );
}
