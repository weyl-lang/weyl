//! Finite-dimensional Schrieffer–Wolff algebraic certificate verification tests
//! against `WeylLib.SchriefferWolff` in Lean's kernel.
//!
//! Tests that invoke Lean run only where the pinned project is built; elsewhere
//! they report why they were skipped and pass vacuously.

use weyl_lean::lean::{LeanProject, forbidden_word};
use weyl_lean::sw::{SwAlgebraicCert, emit_sw_certificate, verify_sw_certificate};
use weyl_num::Rational;

fn lean_available() -> bool {
    match LeanProject::discover().unavailable() {
        None => true,
        Some(reason) => {
            eprintln!("skipped: {reason}");
            false
        }
    }
}

fn r(n: i64) -> Rational {
    Rational::from_i64(n)
}

fn q(n: i64, d: i64) -> Rational {
    Rational::new_i64(n, d).unwrap()
}

fn two_level_order_2_cert() -> SwAlgebraicCert {
    // H₀ = diag(0, 2), V = [[0, 1], [1, 0]], unitary SW U = exp(S) through order 2:
    //   U₁ = [[0, -1/2], [1/2, 0]],      E₁ = 0
    //   U₂ = [[-1/8, 0], [0, -1/8]],     E₂ = [[-1/2, 0], [0, 1/2]]
    // Exact eigenvalues of [[0, ε], [ε, 2]] are 1 ± sqrt(1 + ε²) = -ε²/2 + …, 2 + ε²/2 + ….
    SwAlgebraicCert {
        dim: 2,
        h0_diag: vec![r(0), r(2)],
        h_orders: vec![vec![vec![r(0), r(1)], vec![r(1), r(0)]]],
        u_orders: vec![
            vec![vec![r(0), q(-1, 2)], vec![q(1, 2), r(0)]],
            vec![vec![q(-1, 8), r(0)], vec![r(0), q(-1, 8)]],
        ],
        e_orders: vec![
            vec![vec![r(0), r(0)], vec![r(0), r(0)]],
            vec![vec![q(-1, 2), r(0)], vec![r(0), q(1, 2)]],
        ],
    }
}

#[test]
fn two_level_sw_certified_in_lean() {
    let explicit = two_level_order_2_cert();
    let computed = SwAlgebraicCert::from_unitary_sw(
        2,
        vec![r(0), r(2)],
        vec![vec![r(0), r(1)], vec![r(1), r(0)]],
        2,
    )
    .unwrap();
    assert_eq!(computed, explicit);

    let (source, names) = emit_sw_certificate(&explicit).unwrap();
    assert_eq!(
        names,
        vec![
            "sw_e_block_diagonal_1",
            "sw_e_hermitian_1",
            "sw_intertwining_1",
            "sw_unitary_1",
            "sw_e_block_diagonal_2",
            "sw_e_hermitian_2",
            "sw_intertwining_2",
            "sw_unitary_2",
        ]
    );
    assert_eq!(forbidden_word(&source), None);

    if !lean_available() {
        return;
    }
    verify_sw_certificate(&explicit)
        .unwrap_or_else(|e| panic!("two-level SW certificate failed in Lean: {e}\n{source}"));
}

#[test]
fn four_state_hubbard_dimer_sw_certified_in_lean() {
    // 2-site Hubbard dimer at half-filling (N↑ = 1, N↓ = 1) in the basis
    // {|↑,↓⟩, |↓,↑⟩, |↑↓,0⟩, |0,↑↓⟩} with U = 4 and hopping t = 1:
    //   H₀ = diag(0, 0, 4, 4),
    //   V  couples singly-occupied {|0⟩, |1⟩} to doubly-occupied {|2⟩, |3⟩}.
    // Order-2 superexchange effective Hamiltonian has non-diagonal block-internal
    // singlet-triplet exchange ±1/2 (J = 4 t² / U = 1).
    let h0 = vec![r(0), r(0), r(4), r(4)];
    let v = vec![
        vec![r(0), r(0), r(1), r(-1)],
        vec![r(0), r(0), r(-1), r(1)],
        vec![r(1), r(-1), r(0), r(0)],
        vec![r(-1), r(1), r(0), r(0)],
    ];
    let cert = SwAlgebraicCert::from_unitary_sw(4, h0, v, 2).unwrap();

    assert_eq!(
        cert.e_orders[1],
        vec![
            vec![q(-1, 2), q(1, 2), r(0), r(0)],
            vec![q(1, 2), q(-1, 2), r(0), r(0)],
            vec![r(0), r(0), q(1, 2), q(-1, 2)],
            vec![r(0), r(0), q(-1, 2), q(1, 2)],
        ]
    );

    let (source, names) = emit_sw_certificate(&cert).unwrap();
    assert_eq!(names.len(), 8);
    assert_eq!(forbidden_word(&source), None);

    if !lean_available() {
        return;
    }
    verify_sw_certificate(&cert)
        .unwrap_or_else(|e| panic!("Hubbard dimer SW certificate failed in Lean: {e}\n{source}"));
}

#[test]
fn tampered_effective_hamiltonian_rejected_by_lean() {
    if !lean_available() {
        return;
    }

    // 1. Perturb diagonal entry of E₂: still block-diagonal and Hermitian,
    //    but violates the order-2 intertwining equation.
    let mut bad_energy = two_level_order_2_cert();
    bad_energy.e_orders[1][0][0] = q(-1, 4);
    assert!(
        verify_sw_certificate(&bad_energy).is_err(),
        "Lean must reject a tampered diagonal entry of E₂"
    );

    // 2. Perturb off-diagonal entry of E₂: violates block-diagonality and Hermiticity.
    let mut bad_offdiag = two_level_order_2_cert();
    bad_offdiag.e_orders[1][0][1] = q(1, 4);
    assert!(
        verify_sw_certificate(&bad_offdiag).is_err(),
        "Lean must reject a non-block-diagonal / non-Hermitian E₂"
    );

    // 3. Perturb U₂: violates order-2 unitarity (U * Uᵀ = I).
    let mut bad_unitary = two_level_order_2_cert();
    bad_unitary.u_orders[1][0][0] = r(0);
    assert!(
        verify_sw_certificate(&bad_unitary).is_err(),
        "Lean must reject a non-unitary similarity U"
    );
}

#[test]
fn verify_submitted_checks_order_bounds_and_external_matrices() {
    let explicit = two_level_order_2_cert();
    assert_eq!(explicit.submitted_order(), 2);

    // Excess perturbation orders beyond u_orders.len() must be rejected before Lean runs.
    let mut excess_h = explicit.h_orders.clone();
    excess_h.push(explicit.h_orders[0].clone());
    excess_h.push(explicit.h_orders[0].clone());
    let err = SwAlgebraicCert::verify_submitted(
        explicit.dim,
        explicit.h0_diag.clone(),
        excess_h,
        explicit.u_orders.clone(),
        explicit.e_orders.clone(),
    )
    .unwrap_err();
    assert!(err.contains("exceeding submitted order"), "{err}");

    if !lean_available() {
        return;
    }
    SwAlgebraicCert::verify_submitted(
        explicit.dim,
        explicit.h0_diag,
        explicit.h_orders,
        explicit.u_orders,
        explicit.e_orders,
    )
    .unwrap();
}
