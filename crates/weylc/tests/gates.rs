//! Runtime threshold gates and their fallbacks.

use weyl_syntax::DiagCode;
use weylc::{CompileSession, PlanOverrides, parse_threshold};

const TORIC: &str = include_str!("../../../examples/toric_boundary.weyl");

fn run(
    extra: &str,
    fallback: serde_json::Value,
) -> Result<weylc::PipelineReport, Vec<weyl_syntax::Diagnostic>> {
    let source = format!("{TORIC}\n{extra}\n");
    let mut plan = PlanOverrides::new();
    // Stage A only, to order 4: the gate logic is what is under test.
    plan.insert(
        "cluster.eval".into(),
        serde_json::json!({ "order": 4, "alt_order": 0 }),
    );
    plan.insert("gate.fallback".into(), fallback);
    CompileSession::from_source("gated.weyl", source)
        .run_pipeline_with(&plan, weyl_mcp::SessionBudget::default())
}

#[test]
fn thresholds_parse_in_every_written_form() {
    assert_eq!(parse_threshold("10⁻³"), Some(1e-3));
    assert_eq!(parse_threshold("10^-3"), Some(1e-3));
    assert_eq!(parse_threshold("1e-3"), Some(1e-3));
    assert_eq!(parse_threshold("0.001"), Some(0.001));
    assert_eq!(parse_threshold("5·10⁻⁴"), Some(5e-4));
    assert_eq!(parse_threshold("2 × 10^2"), Some(200.0));
    assert_eq!(parse_threshold("10"), Some(10.0));
    assert_eq!(parse_threshold("0"), Some(0.0));
    assert_eq!(parse_threshold("small"), None);
    assert_eq!(parse_threshold(""), None);
}

#[test]
fn zero_spread_estimate_does_not_satisfy_a_threshold() {
    // Stage A through order 4: one approximant, spread 0, agreed rational value 1. Family
    // agreement is not an error bound, so the gate does not hold.
    let diags = run("require uncertainty of x_c < 10⁻³", serde_json::json!({})).unwrap_err();
    assert_eq!(diags[0].code, DiagCode::E0331);
    let message = &diags[0].message;
    assert!(message.contains("is not satisfied"), "{message}");
    assert!(message.contains("no certified error bound"), "{message}");
    assert!(message.contains("not an error bound"), "{message}");
    assert!(message.contains("spread 0.000e0"), "{message}");
    assert!(message.contains("1 distinct approximant"), "{message}");
    assert!(diags[0].notes.is_empty());
}

#[test]
fn zero_spread_estimate_runs_the_fallback_and_then_fails() {
    // Formerly the gate passed with `measured = 0` and the fallback was not run.
    let diags = run(
        "require uncertainty of x_c < 10⁻³ otherwise expand to higher order",
        serde_json::json!({ "step": 1, "max_rounds": 1 }),
    )
    .unwrap_err();
    assert_eq!(diags[0].code, DiagCode::E0331);
    assert!(
        diags[0].message.contains("not an error bound"),
        "{}",
        diags[0].message
    );
    let note = diags[0].notes.join("\n");
    assert!(note.contains("ran 1 time(s)"), "{note}");
    assert_eq!(note.matches("spread ").count(), 2, "{note}");
}

#[test]
fn truncated_series_cannot_certify_an_absurd_threshold() {
    // PROBLEMS.md entry 1: the toric example cut to O(x³) used to satisfy 10⁻³⁰⁰.
    let source = format!("{TORIC}\nrequire uncertainty of x_c < 10⁻³⁰⁰\n");
    let mut plan = PlanOverrides::new();
    plan.insert(
        "cluster.eval".into(),
        serde_json::json!({ "order": 2, "alt_order": 0 }),
    );
    let diags = CompileSession::from_source("absurd.weyl", source)
        .run_pipeline_with(&plan, weyl_mcp::SessionBudget::default())
        .unwrap_err();
    assert_eq!(diags[0].code, DiagCode::E0331);
    assert!(
        diags[0].message.contains("not an error bound"),
        "{}",
        diags[0].message
    );
}

#[test]
fn violated_gate_without_fallback_is_a_hard_error() {
    // An uncertainty is never below zero, so this gate cannot hold.
    let diags = run("require uncertainty of x_c < 0", serde_json::json!({})).unwrap_err();
    assert_eq!(diags[0].code, DiagCode::E0331);
    assert!(
        diags[0].message.contains("is not satisfied"),
        "{}",
        diags[0].message
    );
    assert!(diags[0].notes.is_empty());
}

#[test]
fn violated_gate_runs_its_fallback_until_the_round_limit() {
    let diags = run(
        "require uncertainty of x_c < 0 otherwise expand to higher order",
        serde_json::json!({ "step": 1, "max_rounds": 2 }),
    )
    .unwrap_err();
    assert_eq!(diags[0].code, DiagCode::E0331);
    let note = diags[0].notes.join("\n");
    assert!(note.contains("ran 2 time(s)"), "{note}");
    // Three measurements: before the fallback and after each of its two rounds.
    assert_eq!(note.matches("spread ").count(), 3, "{note}");
}

#[test]
fn unknown_fallback_action_is_reported_not_skipped() {
    let diags = run(
        "require uncertainty of x_c < 0 otherwise switch to the exact solver",
        serde_json::json!({}),
    )
    .unwrap_err();
    assert_eq!(diags[0].code, DiagCode::E0331);
    assert!(
        diags[0].message.contains("no executor"),
        "{}",
        diags[0].message
    );
}

#[test]
fn comparison_without_an_oracle_stays_undecided() {
    let source = format!("{TORIC}\ncompare H_eff with quantum Monte Carlo at β = 20\n");
    let mut plan = PlanOverrides::new();
    plan.insert(
        "cluster.eval".into(),
        serde_json::json!({ "order": 4, "alt_order": 0 }),
    );
    let report = CompileSession::from_source("qmc.weyl", source)
        .run_pipeline_with(&plan, weyl_mcp::SessionBudget::default())
        .unwrap();
    let (_, verdict) = report
        .verdicts
        .iter()
        .find(|(name, _)| name == "oracle.check")
        .expect("the comparison was scheduled");
    assert!(
        matches!(verdict, weyl_oracle::Verdict::Inconclusive { reason } if reason.contains("no oracle"))
    );
}
