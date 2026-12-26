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
    program.tensor.active = true;
    program.tensor.output = "unrelated claim".into();
    assert_eq!(exact::render(&program, &report), report.output());
    assert!(!report.output().contains("unrelated claim"));
}
