//! `expand … ≔ SW of H around H₀` through the whole pipeline: front-end premises,
//! SIR, the `sw.expand` pass and the independent spectrum oracle, with mutations that
//! the oracle must reject.

use weyl_num::Rational;
use weyl_oracle::Verdict;
use weyl_syntax::DiagCode;
use weylc::{CompileSession, PlanOverrides};

const HUBBARD: &str = include_str!("../../../examples/hubbard_dimer_sw.weyl");
const TWO_ORBITAL: &str = include_str!("../../../examples/two_orbital_sw.weyl");

fn codes(src: &str) -> Vec<DiagCode> {
    CompileSession::from_source("test.weyl", src)
        .check()
        .diagnostics
        .iter()
        .map(|d| d.code)
        .collect()
}

#[test]
fn hubbard_dimer_runs_from_source_to_verdict() {
    let session = CompileSession::from_source("examples/hubbard_dimer_sw.weyl", HUBBARD);
    assert_eq!(session.format(), HUBBARD);
    let report = session.run_pipeline().expect("the example compiles and runs");

    // SIR carries the cluster model; the derive graph has the SW node and its oracle.
    let model = &report.sir.fermi[0];
    assert_eq!(model.modes, ["c↑_1", "c↓_1", "c↑_2", "c↓_2"]);
    assert_eq!(model.order, 4);
    let passes: Vec<&str> = report.graph.nodes.iter().map(|(_, n)| n.pass.as_str()).collect();
    assert_eq!(passes, ["hir.lower_sir", "sw.expand", "oracle.sw_spectrum"]);
    assert!(
        report.graph.nodes.iter().all(|(_, n)| n.state == weyl_hir::NodeState::Done),
        "every node ran"
    );

    // Superexchange: at t² the Néel configuration |↑,↓⟩ gains −2t²/U, i.e. J = 4t²/U,
    // and at t⁴ the correction is +8 (from E = −4t² + 16t⁴ split over two states).
    let eff = &report.effective[0];
    assert_eq!((eff.name.as_str(), eff.order), ("H_eff", 4));
    let neel = |exponent: u8| -> Rational {
        let (_, terms) = eff.terms.iter().find(|(e, _)| e == &vec![exponent]).unwrap();
        // c↑†_1 c↓†_2 c↑_1 c↓_2 = −n↑₁ n↓₂.
        let term = terms
            .iter()
            .find(|t| t.create == [0, 3] && t.annihilate == [0, 3])
            .unwrap();
        -term.re.clone()
    };
    assert_eq!(neel(2), Rational::from_i64(-2));
    assert_eq!(neel(4), Rational::from_i64(8));
    assert!(!eff.terms.iter().any(|(e, _)| e == &vec![3u8]), "odd orders vanish in the block");

    assert!(
        report.verdicts.iter().any(|(name, v)| name == "oracle.sw_spectrum" && v.is_pass()),
        "{:?}",
        report.verdicts
    );
    // The type of H_eff states the remainder the pass left.
    let typed = &report.hir.types.named_types["H_eff"];
    assert_eq!(typed.err.to_string(), "O(t^5)");
}

#[test]
fn a_plan_may_lower_the_order_but_not_raise_it() {
    let session = CompileSession::from_source("hubbard.weyl", HUBBARD);
    let run = |order: u32| {
        let mut plan = PlanOverrides::new();
        plan.insert("sw.expand".into(), serde_json::json!({ "order": order }));
        session
            .run_pipeline_with(&plan, weyl_mcp::SessionBudget::default())
            .unwrap()
    };
    assert_eq!(run(2).effective[0].order, 2);
    assert_eq!(run(9).effective[0].order, 4);
}

#[test]
fn several_parameters_and_incommensurate_scales() {
    let session = CompileSession::from_source("examples/two_orbital_sw.weyl", TWO_ORBITAL);
    let report = session.run_pipeline().expect("the example compiles and runs");
    let eff = &report.effective[0];
    assert_eq!(eff.vars, ["t_a", "t_b", "t_ab"]);
    // Inter-orbital hopping pays ±U′ ± Δ: the spectrum is not equidistant.
    assert_eq!(eff.transfers[2], ["-11/3", "-7/3", "-2/3", "2/3", "7/3", "11/3"]);
    assert!(eff.terms.iter().any(|(e, _)| e == &vec![1u8, 0, 2]));
    assert!(report.verdicts.iter().any(|(n, v)| n == "oracle.sw_spectrum" && v.is_pass()));
}

#[test]
fn the_oracle_rejects_a_tampered_effective_hamiltonian() {
    let session = CompileSession::from_source("hubbard.weyl", HUBBARD);
    let report = session.run_pipeline().unwrap();
    let (model, good) = (&report.sir.fermi[0], &report.effective[0]);
    assert!(weyl_oracle::sw::check_sw_spectrum(model, good).0.is_pass());

    // 1. One fourth-order coefficient off by one.
    let mut wrong = good.clone();
    let (_, terms) = wrong.terms.iter_mut().find(|(e, _)| e == &vec![4u8]).unwrap();
    terms[0].re = &terms[0].re + &Rational::from_i64(1);
    match weyl_oracle::sw::check_sw_spectrum(model, &wrong).0 {
        Verdict::Fail(d) => assert_eq!(d.first_bad_order, Some(4), "{}", d.message),
        other => panic!("expected a failure, got {other:?}"),
    }

    // 2. The second-order term dropped altogether.
    let mut wrong = good.clone();
    wrong.terms.retain(|(e, _)| e != &vec![2u8]);
    match weyl_oracle::sw::check_sw_spectrum(model, &wrong).0 {
        Verdict::Fail(d) => assert_eq!(d.first_bad_order, Some(2), "{}", d.message),
        other => panic!("expected a failure, got {other:?}"),
    }

    // 3. A term that is not block diagonal: the bare hopping put back at first order.
    let mut wrong = good.clone();
    let hop = model.perturbations[0].1.clone();
    wrong.terms.iter_mut().find(|(e, _)| e == &vec![1u8]).unwrap().1 = hop;
    match weyl_oracle::sw::check_sw_spectrum(model, &wrong).0 {
        Verdict::Fail(d) => assert!(d.message.contains("does not commute with H₀"), "{}", d.message),
        other => panic!("expected a failure, got {other:?}"),
    }
}

#[test]
fn the_premises_of_the_expansion_are_checked_statically() {
    // A symbolic H₀ scale: the energy denominators would not be numbers.
    let symbolic = HUBBARD.replace("units  U = 1\n", "");
    assert!(codes(&symbolic).contains(&DiagCode::E0412), "{:?}", codes(&symbolic));
    // No finite cluster.
    let infinite = HUBBARD.replace(
        "given  Λ : open chain of 2 sites",
        "given  Λ : square lattice on a cylinder (circumference L, height W)",
    );
    assert!(codes(&infinite).contains(&DiagCode::E0412), "{:?}", codes(&infinite));
    // A perturbation that is not Hermitian.
    let lopsided = HUBBARD
        .replace("c↑†_i c↑_{i+1} + c↑†_{i+1} c↑_i +", "c↑†_i c↑_{i+1} +")
        .replace("claim  H : Hermitian\n", "");
    assert!(codes(&lopsided).contains(&DiagCode::E0301), "{:?}", codes(&lopsided));
    // A term quadratic in the small parameter does not belong in V.
    let quadratic = HUBBARD.replace("define V  ≔ − t Σ_i", "define V  ≔ − t t Σ_i");
    assert!(codes(&quadratic).contains(&DiagCode::E0412), "{:?}", codes(&quadratic));
    // The unmodified program is clean.
    assert_eq!(codes(HUBBARD), Vec::<DiagCode>::new());
}
