//! PROBLEMS.md entry 3 through the driver: brackets of boson and fermion modes are typed by
//! the CAR ⊗ CCR normal form, not by the Pauli commutation bicharacter.

use weyl_syntax::DiagCode;
use weylc::CompileSession;

const HEADER: &str = "\
given  Λ : open chain of 4 sites
given  c : fermion on vertices(Λ)
given  a : boson on vertices(Λ)
given  ω, t : real number
";

fn session(body: &str) -> CompileSession {
    CompileSession::from_source("test.weyl", format!("{HEADER}{body}\n"))
}

fn codes(body: &str) -> Vec<DiagCode> {
    session(body)
        .check()
        .diagnostics
        .iter()
        .map(|d| d.code)
        .collect()
}

fn explain(body: &str) -> String {
    session(body)
        .explain()
        .unwrap_or_else(|d| panic!("rejected: {d:?}"))
}

#[test]
fn canonical_brackets_are_operators_not_zero() {
    let out = explain("define B ≔ Σ_i [a_i, a†_i]\ndefine F ≔ Σ_i [c_i, c†_i]");
    assert!(out.contains("B : Hermitian operator"), "{out}");
    assert!(out.contains("F : Hermitian operator"), "{out}");
    assert!(!out.contains("Zero"), "{out}");
    let out = explain("define Z ≔ Σ_i [a_i, a†_{i+1}]");
    assert!(out.contains("Z : Zero"), "{out}");
}

#[test]
fn a_mixed_boson_fermion_hamiltonian_is_hermitian() {
    let body = "define H ≔ ω Σ_i a†_i a_i + t Σ_i [c_i, c†_i]\nclaim H : Hermitian";
    assert_eq!(codes(body), Vec::new());
    assert!(explain(body).contains("H : Hermitian operator"));
}

#[test]
fn dividing_by_a_canonical_commutator_is_allowed() {
    assert!(!codes("define R ≔ Σ_i ω / [a_i, a†_i]").contains(&DiagCode::E0530));
}

#[test]
fn the_holstein_majorana_example_still_checks() {
    let src = include_str!("../../../examples/holstein_majorana_algebra.weyl");
    let diags = CompileSession::from_source("holstein.weyl", src)
        .check()
        .diagnostics;
    assert!(diags.is_empty(), "{diags:?}");
    let mutated = src.replace("≔ i t Σ_i η_i γ", "≔ t Σ_i η_i γ");
    let diags = CompileSession::from_source("holstein.weyl", &mutated)
        .check()
        .diagnostics;
    assert!(diags.iter().any(|d| d.code == DiagCode::E0301), "{diags:?}");
}
