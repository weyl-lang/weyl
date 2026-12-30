//! An execution may succeed with open obligations. A proof in another
//! part of the program must never count as a proof of those obligations.
use std::process::Command;
use weylc::{CompileSession, exact};

const ASSUMED: &str = include_str!("fixtures/assumed.weyl");

#[test]
fn an_assumption_survives_a_proved_derivation() {
    if let Some(reason) = weyl_lean::lean::LeanProject::discover().unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let out = Command::new(env!("CARGO_BIN_EXE_weylc"))
        .args(["run", "--json", "tests/fixtures/assumed.weyl"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let run: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(run["status"], "completed");
    assert_eq!(run["verification"], "inconclusive");
    let exact = &run["exact"];
    assert_eq!(exact["verification"], "inconclusive");
    assert!(exact["lean"]["proved"].as_array().unwrap().is_empty());
    assert!(
        exact["lean"]["open"][0]
            .as_str()
            .unwrap()
            .contains("Kitaev")
    );
    let core = &run["pipeline"]["core_derivations"][0]["lean"];
    assert!(core["open"].as_array().unwrap().is_empty(), "{core}");
    assert!(!core["proved"].as_array().unwrap().is_empty(), "{core}");
}

#[test]
fn editing_a_program_cannot_relabel_its_report() {
    let mut program = CompileSession::from_source("original.weyl", ASSUMED)
        .check()
        .exact;
    let report = exact::execute(&program, false);
    assert_ne!(report.verification(), "pass");
    assert!(report.output().contains("assumed"));
    program.theorems.clear();
    let mut tensor = weylc::tensor_model::TensorProgram::default();
    tensor.active = true;
    tensor.output = "unrelated claim".into();
    program.tensor = Some(tensor);
    assert_eq!(exact::render(&program, &report), report.output());
    assert!(!report.output().contains("unrelated claim"));
}

#[test]
fn refuted_operator_theorem_emits_no_duplicate_lean_rejected_record() {
    use weyl_types::verdict::{FailureKind, VerdictOutcome, VerifierKind};

    let src = include_str!("../../../examples/quantum_double_boundary.weyl")
        .replace("[A_v^K, T_l^K] = 0", "[A_v^g, T_l^K] = 0");
    let checked = CompileSession::from_source("refuted_op.weyl", src).check();
    assert!(!checked.has_errors(), "{:?}", checked.diagnostics);
    let report = exact::execute(&checked.exact, false);
    assert_eq!(report.verification(), "failed");
    let records = report.verification_records();
    assert!(
        records.iter().any(|r| {
            r.verifier == VerifierKind::LeanTheorem
                && matches!(
                    r.outcome,
                    VerdictOutcome::Fail {
                        kind: FailureKind::DerivationRefuted,
                        ..
                    }
                )
        }),
        "expected DerivationRefuted record: {records:?}"
    );
    assert!(
        !records.iter().any(|r| {
            matches!(
                r.outcome,
                VerdictOutcome::Fail {
                    kind: FailureKind::LeanRejected,
                    ..
                }
            )
        }),
        "must not synthesize duplicate LeanRejected record for finite counterexample: {records:?}"
    );
}
