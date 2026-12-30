use weyl_syntax::DiagCode;
use weylc::CompileSession;
const MODEL: &str = include_str!("../../../examples/string_net_peps_mpo.weyl");
#[test]
fn closed_tensor_networks_and_lu_witnesses_execute() {
    let session = CompileSession::from_source("peps.weyl", MODEL);
    let checked = session.check();
    assert!(
        !checked.has_errors(),
        "{}",
        session.render_diagnostics(&checked.diagnostics)
    );
    let report = weylc::exact::execute(&checked.exact, false);
    assert!(report.ok(), "{:?}", report.diagnostics);
    assert_eq!(report.verification(), "inconclusive");
    assert!(
        report
            .lean()
            .open
            .iter()
            .any(|s| s.contains("LU preservation"))
    );
    let source = weylc::model_data::lean(&checked).unwrap();
    for theorem in [
        "contractions0",
        "associatorValid",
        "associatorClass",
        "circuitLayout",
        "boundaryRank0",
        "cylinderDegeneracy0",
        "separated",
    ] {
        assert!(
            source.contains(&format!("theorem {theorem}")),
            "missing {theorem}"
        );
    }
    let output = weylc::exact::render(&checked.exact, &report);
    for expected in [
        "Q_v Ψ = Ψ and B_p Ψ = Ψ",
        "extracted associator class [1]",
        "rank(A) = rank(P_G)",
        "exact LU equivalence",
        "modular T-spectrum separates",
        "MPO fusion algebra verified",
        "cylinder contraction rank = 3, matches D(G)",
        "double-coset boundary rank = 1",
    ] {
        assert!(output.contains(expected), "missing {expected}: {output}");
    }
}
#[test]
fn broken_mpo_reports_exact_named_coordinates() {
    let source = include_str!("../../../examples/peps_pulling_through_invalid.weyl");
    let session = CompileSession::from_source("bad_mpo.weyl", source);
    let checked = session.check();
    assert!(
        checked.diagnostics.iter().any(|d| d.code == DiagCode::E0373
            && d.message.contains("physical_c=")
            && d.message.contains("lhs =")
            && d.message.contains("rhs =")),
        "{}",
        session.render_diagnostics(&checked.diagnostics)
    );
}
#[test]
fn rejects_nonunitary_overlapping_and_false_lu_witnesses() {
    for (source, reason) in [
        (
            "define U ≔ LUCircuit([scale(2,X(0))])\nclaim U : depth 1 unitary",
            "not unitary",
        ),
        (
            "define U ≔ LUCircuit([X(0), Z(0)])\nclaim U : depth 1 unitary",
            "overlapping",
        ),
        (
            "define U ≔ LUCircuit([X(0)])\ndefine H ≔ Z(0)\nclaim U H U† = H",
            "equivalence fails",
        ),
        (
            "define U ≔ LUCircuit([X(0)])\nclaim U : depth 2 unitary",
            "depth is 1",
        ),
        (
            "define U ≔ LUCircuit([])\nclaim U : Hermitian",
            "unsupported",
        ),
    ] {
        let session =
            CompileSession::from_source("bad_lu.weyl", format!("model Invalid LU\n\n{source}\n"));
        let checked = session.check();
        assert!(
            checked
                .diagnostics
                .iter()
                .any(|d| d.code == DiagCode::E0373 && d.message.contains(reason)),
            "{}",
            session.render_diagnostics(&checked.diagnostics)
        );
    }
}
#[test]
fn false_cocycle_class_and_unrelated_hamiltonian_are_rejected() {
    for (source, reason) in [
        (
            MODEL.replace("H³(ℤ₂, U(1)) = [1]", "H³(ℤ₂, U(1)) = [0]"),
            "extracted MPO class",
        ),
        (
            MODEL.replace("LevinWen(Fibonacci, Λ)", "LevinWen(Vec(ℤ₂), Λ)"),
            "PEPS and string net have different",
        ),
    ] {
        let checked = CompileSession::from_source("bad_claim.weyl", source).check();
        assert!(
            checked
                .diagnostics
                .iter()
                .any(|d| d.message.contains(reason)),
            "{:?}",
            checked.diagnostics
        );
    }
}
#[test]
fn a_rejected_declaration_is_reported_in_a_tensor_model() {
    let source = format!("{MODEL}require uncertainty of x_c < 10^1.5\n");
    let session = CompileSession::from_source("peps.weyl", &source);
    let checked = session.check();
    assert!(matches!(
        checked.hir.family,
        weyl_hir::ModelFamily::Tensor(_)
    ));
    assert!(
        checked
            .diagnostics
            .iter()
            .any(|d| d.code == DiagCode::E0412),
        "{}",
        session.render_diagnostics(&checked.diagnostics)
    );
}
