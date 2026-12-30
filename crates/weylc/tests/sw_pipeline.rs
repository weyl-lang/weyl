//! `expand … ≔ SW of H around H₀` through the whole pipeline: front-end premises,
//! SIR, the `sw.expand` pass and the independent spectrum oracle, with mutations that
//! the oracle must reject.

use weyl_num::Rational;
use weyl_oracle::Verdict;
use weyl_syntax::DiagCode;
use weylc::{CompileSession, PlanOverrides};

const HUBBARD: &str = include_str!("../../../examples/hubbard_dimer_sw.weyl");
const TWO_ORBITAL: &str = include_str!("../../../examples/two_orbital_sw.weyl");
const STAGGERED: &str = include_str!("../../../examples/staggered_dimer_sw.weyl");
const PLAQUETTE: &str = include_str!("../../../examples/hubbard_plaquette_sw.weyl");
const PHONON: &str = include_str!("../../../examples/phonon_dimer_sw.weyl");
const JAYNES_CUMMINGS: &str = include_str!("../../../examples/jaynes_cummings_sw.weyl");
const RABI: &str = include_str!("../../../examples/rabi_sw.weyl");
const HEISENBERG: &str = include_str!("../../../examples/heisenberg_dimer_sw.weyl");
const SQUARE: &str = include_str!("../../../examples/hubbard_square_sw.weyl");
const TRIANGULAR: &str = include_str!("../../../examples/hubbard_triangular_sw.weyl");
const ALTERNATING: &str = include_str!("../../../examples/heisenberg_alternating_sw.weyl");

fn assert_exported_operator(report: &weylc::PipelineReport) {
    use std::collections::BTreeMap;
    use weyl_tir::TirKernel;
    for effective in report.effective.iter().filter_map(|e| e.numeric().ok()) {
        let mut reconstructed = BTreeMap::new();
        for kernel in &report.tir_kernels {
            let TirKernel::OperatorSeries {
                operator,
                vars,
                terms,
                err,
            } = kernel
            else {
                continue;
            };
            if operator.source != effective.name.as_str() {
                continue;
            }
            assert_eq!(
                vars,
                &effective
                    .vars
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                operator.modes,
                effective
                    .modes
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
            );
            assert!(!err.trunc.is_exact());
            for (exponent, coefficient) in terms {
                for term in &operator.terms {
                    let key = (
                        exponent.clone(),
                        term.create.clone(),
                        term.annihilate.clone(),
                    );
                    let (re, im) = reconstructed
                        .entry(key)
                        .or_insert_with(|| (Rational::zero(), Rational::zero()));
                    *re = re.clone() + coefficient.clone() * term.re.clone();
                    *im = im.clone() + coefficient.clone() * term.im.clone();
                }
            }
        }
        reconstructed.retain(|_, (re, im)| !re.is_zero() || !im.is_zero());
        let expected: BTreeMap<_, _> = effective
            .terms
            .iter()
            .flat_map(|(exponent, terms)| {
                terms.iter().map(|term| {
                    (
                        (
                            exponent.iter().map(|e| u32::from(*e)).collect::<Vec<_>>(),
                            term.create.clone(),
                            term.annihilate.clone(),
                        ),
                        (term.coeff.re.clone(), term.coeff.im.clone()),
                    )
                })
            })
            .collect();
        assert_eq!(
            reconstructed, expected,
            "coefficient kernels reconstruct {}",
            effective.name
        );
    }
}

#[test]
fn spin_coefficients_and_direct_diagonalization_execute_in_the_pipeline() {
    let source = format!(
        "{HUBBARD}\n\
define J2 ≔ spin_exchange(H_eff, 1, 2, 2)
define J4 ≔ spin_exchange(H_eff, 1, 2, 4)
claim J2 = 4
claim J4 = −16
compare H_eff with exact diagonalization at t = 1/20
"
    );
    let session = CompileSession::from_source("exchange.weyl", &source);
    let report = session
        .run_pipeline()
        .expect("native observables and ED execute");
    assert_eq!(report.observables["J2"], Rational::from_i64(4));
    assert_eq!(report.observables["J4"], Rational::from_i64(-16));
    let ed = &report.spectral_errors[0];
    let t = 0.05f64;
    let exact = (1. - (1. + 16. * t * t).sqrt()) / 2.;
    let truncated = -4. * t * t + 16. * t.powi(4);
    assert_eq!(ed.levels, 4);
    assert!((ed.max_error - (exact - truncated).abs()).abs() < 1e-13);
    let cert = ed
        .remainder_estimate
        .as_ref()
        .expect("t = 1/20 is inside the certified SW convergence domain");
    assert!(cert.two_level);
    assert!(
        cert.bound >= ed.max_error && cert.bound < 1e-3,
        "certified bound {} vs exact error {}",
        cert.bound,
        ed.max_error
    );
    let op_budget = report
        .budget
        .iter()
        .find(|b| b.targets == ["H_eff"])
        .expect("budget for H_eff");
    assert!(
        op_budget.certified.is_none(),
        "unqualified H_eff must not carry a pointwise total bound"
    );
    assert!(
        !op_budget.entries.iter().any(|e| {
            e.source == weyl_types::BudgetSource::Truncation
                && matches!(e.standing, weyl_types::BudgetStanding::Bound(_))
        }),
        "pointwise spectral bound must not be duplicated into the operator budget"
    );
    let spectral_budget = report
        .budget
        .iter()
        .find(|b| b.targets == ["H_eff spectrum (4 levels) at t = 1/20"])
        .expect("scoped spectral budget");
    assert!(
        spectral_budget.certified.is_none(),
        "Rust exact-rational SW remainder estimate must not claim Lean certification"
    );
    assert!(spectral_budget.entries.iter().any(|e| {
        e.source == weyl_types::BudgetSource::Truncation
            && e.detail.contains("not Lean-verified")
            && matches!(e.standing, weyl_types::BudgetStanding::Diagnostic(v) if v == cert.bound)
    }));

    // Outside the proven convergence domain, no certified bound is fabricated.
    let large_t = source.replace("at t = 1/20", "at t = 1/2");
    let large_report = CompileSession::from_source("exchange-large.weyl", &large_t)
        .run_pipeline()
        .expect("ED executes outside SW convergence domain");
    assert!(large_report.spectral_errors[0].remainder_estimate.is_none());
    assert!(large_report.budget.iter().all(|b| b.certified.is_none()));
    let bad = source.replace("claim J4 = −16", "claim J4 = −15");
    let errors = CompileSession::from_source("wrong-exchange.weyl", bad)
        .run_pipeline()
        .unwrap_err();
    assert!(
        errors
            .iter()
            .any(|d| d.message.contains("exchange coefficient claim failed"))
    );
    let unsupported = source.replace("claim J4 = −16", "claim cos(J4) = 1");
    assert!(
        CompileSession::from_source("unsupported-coefficient.weyl", unsupported)
            .run_pipeline()
            .is_err()
    );
}

#[test]
fn spin_coefficient_requests_respect_the_computed_order() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_weylc"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args([
            "run",
            "--json",
            "--order",
            "2",
            "../../examples/hubbard_dimer_sw.weyl",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let run: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(run["pipeline"]["effective"][0]["order"], 2);
    let requested = HUBBARD.replace("compare H_eff with", "compare H_eff through order 10 with");
    let report = CompileSession::from_source("order.weyl", requested)
        .run_pipeline()
        .unwrap();
    assert_eq!(report.status(), "inconclusive");
    assert!(
        matches!(&report.verdicts[0].1, Verdict::Inconclusive { reason,.. } if reason.contains("order 10") && reason.contains("order 4"))
    );
    let source = format!("{HUBBARD}\ndefine J4 ≔ spin_exchange(H_eff, 1, 2, 4)\n");
    let session = CompileSession::from_source("exchange.weyl", &source);
    let mut plan = PlanOverrides::new();
    plan.insert("sw.expand".into(), serde_json::json!({"order": 2}));
    let required = CompileSession::from_source(
        "precision.weyl",
        format!("{HUBBARD}\nrequire H_eff known to O(t⁵)\n"),
    );
    let limited = required
        .run_pipeline_with(&plan, weyl_mcp::SessionBudget::default())
        .unwrap();
    assert_eq!(limited.status(), "pending");
    assert!(
        limited
            .pending()
            .any(|r| r.node == "gate.truncation" && r.hints[0].contains("O(t^3)"))
    );
    assert_eq!(required.run_pipeline().unwrap().status(), "completed");
    let errors = session
        .run_pipeline_with(&plan, weyl_mcp::SessionBudget::default())
        .unwrap_err();
    assert!(
        errors
            .iter()
            .any(|d| d.message.contains("below the requested order"))
    );
    let bad = source.replace(
        "spin_exchange(H_eff, 1, 2, 4)",
        "spin_exchange(H_eff, 1, 3, 4)",
    );
    assert!(
        CompileSession::from_source("bad-site.weyl", bad)
            .check()
            .has_errors()
    );
}

fn codes(src: &str) -> Vec<DiagCode> {
    CompileSession::from_source("test.weyl", src)
        .check()
        .diagnostics
        .iter()
        .map(|d| d.code)
        .collect()
}

const DIMERIZED: &str = "model  Dimerized Heisenberg chain
units  J = 1
given  Λ : open chain of 4 sites
given  σ : spin-1/2 on vertices(Λ)
given  J : energy
given  λ : small parameter
define H₀ ≔ (J/4) (σˣ_1 σˣ_2 + σʸ_1 σʸ_2 + σᶻ_1 σᶻ_2) + (J/4) (σˣ_3 σˣ_4 + σʸ_3 σʸ_4 + σᶻ_3 σᶻ_4)
define V  ≔ (λ/4) (σˣ_2 σˣ_3 + σʸ_2 σʸ_3 + σᶻ_2 σᶻ_3)
define W  ≔ (λ/4) (σˣ_1 σˣ_4 + σʸ_1 σʸ_4 + σᶻ_1 σᶻ_4)
define H  ≔ H₀ + V
expand H_eff ≔ SW of H around H₀ to total order 3 in (λ)
";

#[test]
fn an_expansion_is_an_operator_that_later_statements_expand_again() {
    // Bare W cannot be added directly to H_eff (different canonical frames).
    let bare_mix = format!("{DIMERIZED}define H₂ ≔ H_eff + W\n");
    assert!(
        codes(&bare_mix).contains(&DiagCode::E0305),
        "mixing bare W with H_eff must fail with E0305, got {:?}",
        codes(&bare_mix)
    );

    // Dressing W into H_eff's frame using the same generator S allows valid composition.
    let src = format!(
        "{DIMERIZED}define W_eff ≔ dress W in H_eff
define H₂ ≔ H_eff + W_eff
claim  H₂ : Hermitian
expand Same ≔ SW of H_eff around H₀ to total order 3 in (λ)
define J_same ≔ spin_exchange(Same, 2, 3, 2)
define J_eff ≔ spin_exchange(H_eff, 2, 3, 2)
claim J_same = J_eff
expand K ≔ SW of H₂ around H₀ to total order 3 in (λ)
define K₂ ≔ integrate out H₀ in H₂ to O(λ³)
"
    );
    let session = CompileSession::from_source("test.weyl", &src);
    assert_eq!(session.check().diagnostics, []);
    let report = session.run_pipeline().expect("the model compiles and runs");
    let model = |name: &str| {
        report
            .sir
            .fermi
            .iter()
            .filter_map(|m| m.numeric().ok())
            .find(|m| m.name == name)
            .unwrap_or_else(|| panic!("no model `{name}`"))
    };
    assert!(model("H_eff").higher.is_empty());
    for name in ["Same", "K", "K₂"] {
        let degrees: Vec<&Vec<u8>> = model(name).higher.iter().map(|(e, _)| e).collect();
        assert_eq!(degrees, [&vec![2], &vec![3]], "{name}");
    }
    let effective = |name: &str| {
        report
            .effective
            .iter()
            .filter_map(|e| e.numeric().ok())
            .find(|e| e.name == name)
            .unwrap_or_else(|| panic!("no expansion `{name}`"))
    };
    assert_eq!(effective("Same").terms, effective("H_eff").terms);
    assert_ne!(effective("K").terms, effective("H_eff").terms);
    assert_eq!(effective("K₂").order, 2);
    assert_eq!(effective("K₂").terms[..], effective("K").terms[..2]);
    for name in ["Same", "K", "K₂"] {
        let (verdict, _) = weyl_oracle::sw::check_sw_spectrum(model(name), effective(name));
        assert!(verdict.is_pass(), "{name}: {verdict:?}");
        let (support, _) = weyl_oracle::sw::check_sw_footprint(model(name), effective(name));
        assert!(support.is_pass(), "{name}: {support:?}");
    }
    let mut missing = effective("K").clone();
    missing.terms.retain(|(e, _)| e != &[2]);
    assert!(matches!(
        weyl_oracle::sw::check_sw_spectrum(model("K"), &missing).0,
        Verdict::Fail(_)
    ));
}

#[test]
fn integrate_out_nests_inside_expressions_and_inside_itself() {
    let nested = format!(
        "{DIMERIZED}claim  (integrate out H₀ in H to O(λ³)) : Hermitian
define K ≔ integrate out H₀ in (integrate out H₀ in H to O(λ⁴)) to O(λ⁴)
"
    );
    let session = CompileSession::from_source("test.weyl", &nested);
    assert_eq!(session.check().diagnostics, []);
    let report = session.run_pipeline().expect("the model compiles and runs");
    let named = format!(
        "{DIMERIZED}define K ≔ integrate out H₀ in H_eff to O(λ⁴)
"
    );
    let reference = CompileSession::from_source("test.weyl", &named)
        .run_pipeline()
        .expect("the model compiles and runs");
    let terms = |report: &weylc::PipelineReport| {
        report
            .effective
            .iter()
            .filter_map(|e| e.numeric().ok())
            .find(|e| e.name == "K")
            .expect("K is expanded")
            .terms
            .clone()
    };
    assert_eq!(report.effective.len(), 4);
    assert_eq!(terms(&report), terms(&reference));

    let finite = "model  Field chain
given  Λ : open chain of 3 sites
given  σ : qubit on vertices(Λ)
given  λ : small parameter
define H₀ ≔ σᶻ_1 + σᶻ_2 + σᶻ_3
define V  ≔ λ (σˣ_1 σˣ_2 + σˣ_2 σˣ_3)
define H  ≔ H₀ + V
define K ≔ integrate out H₀ in (integrate out H₀ in H to O(λ³)) to O(λ³)
";
    let explicit = format!(
        "{}expand K ≔ pCUT of H around H₀ to O(λ³)\n",
        finite.split_once("define K").unwrap().0
    );
    let diagnostics = CompileSession::from_source("test.weyl", explicit)
        .check()
        .diagnostics;
    assert!(
        diagnostics
            .iter()
            .any(|d| d.help.as_deref().is_some_and(|h| h.contains("SW"))),
        "{diagnostics:?}"
    );
    let finite = CompileSession::from_source("test.weyl", finite).check();
    assert!(!finite.has_errors(), "{:?}", finite.diagnostics);
    assert_eq!(finite.hir.sw_models().count(), 2);
    let series = "given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given λ : small parameter
define H₀ ≔ − Σ_i σᶻ_i
define H ≔ H₀ + λ Σ_i σˣ_i σˣ_{i+1}
define K ≔ integrate out H₀ in (integrate out H₀ in H to O(λ³)) to O(λ³)
";
    let composed_series = CompileSession::from_source("test.weyl", series).check();
    assert!(
        !composed_series.has_errors(),
        "{:?}",
        composed_series.diagnostics
    );
    let high_order_series = series.replace("to O(λ³))", "to O(λ¹⁰))");
    let diagnostics = CompileSession::from_source("test.weyl", high_order_series)
        .check()
        .diagnostics;
    assert_eq!(diagnostics.len(), 1, "{diagnostics:?}");
    assert_eq!(diagnostics[0].code, DiagCode::E0412);
    assert!(
        diagnostics[0].message.contains("pCUT expansion")
            && diagnostics[0].message.contains("order 9 is outside 1 to 8"),
        "{diagnostics:?}"
    );
}

#[test]
fn an_expansion_read_as_an_operator_keeps_the_premises_of_the_next_one() {
    let twice = format!("{DIMERIZED}define K ≔ integrate out H₀ in (H_eff + H_eff) to O(λ³)\n");
    assert_eq!(codes(&twice), [DiagCode::E0412]);
}

#[test]
fn hubbard_dimer_runs_from_source_to_verdict() {
    let session = CompileSession::from_source("examples/hubbard_dimer_sw.weyl", HUBBARD);
    assert_eq!(session.format(), HUBBARD);
    let report = session
        .run_pipeline()
        .expect("the example compiles and runs");

    // SIR carries the cluster model; the derive graph has the SW node and its oracle.
    let model = report.sir.fermi[0].numeric().unwrap();
    assert_eq!(model.modes, ["c↑_1", "c↓_1", "c↑_2", "c↓_2"]);
    assert_eq!(model.order, 4);
    let passes: Vec<&str> = report
        .graph
        .nodes
        .iter()
        .map(|(_, n)| n.pass.as_str())
        .collect();
    assert_eq!(passes, ["hir.lower_sir", "sw.expand", "oracle.sw_spectrum"]);
    assert!(
        report
            .graph
            .nodes
            .iter()
            .all(|(_, n)| n.state == weyl_hir::NodeState::Done),
        "every node ran"
    );

    // Superexchange: at t² the Néel configuration |↑,↓⟩ gains −2t²/U, i.e. J = 4t²/U,
    // and at t⁴ the correction is +8 (from E = −4t² + 16t⁴ split over two states).
    let eff = report.effective[0].numeric().unwrap();
    assert_eq!((eff.name.as_str(), eff.order), ("H_eff", 4));
    let neel = |exponent: u8| -> Rational {
        let (_, terms) = eff
            .terms
            .iter()
            .find(|(e, _)| e == &vec![exponent])
            .unwrap();
        // c↑†_1 c↓†_2 c↑_1 c↓_2 = −n↑₁ n↓₂.
        let term = terms
            .iter()
            .find(|t| t.create == [0, 3] && t.annihilate == [0, 3])
            .unwrap();
        -term.coeff.re.clone()
    };
    assert_eq!(neel(2), Rational::from_i64(-2));
    assert_eq!(neel(4), Rational::from_i64(8));
    assert!(
        !eff.terms.iter().any(|(e, _)| e == &vec![3u8]),
        "odd orders vanish in the block"
    );

    // 𝒢 = ⟨P, S⟩ (site exchange, spin rotation by π about y) is a symmetry of H₀ and V,
    // so H_eff is written in the 𝒢-invariant operators it spans.
    let sym = model
        .symmetry
        .as_ref()
        .expect("the declared action is attached");
    assert_eq!(sym.generators.len(), 2);
    let reduced = eff.reduced.as_ref().expect("H_eff is reduced by 𝒢");
    assert_eq!(reduced.group_order, 8);
    // 𝒢 acts by signed permutations, so the expansion ran on orbit representatives.
    assert!(reduced.seed_peak.is_some_and(|p| p > 0));
    // Before expanding, the symmetry bounds the couplings on P₀ (no double occupancy,
    // 9 states). 𝒢 alone allows dim End_𝒢(P₀) = 13; with the spin rotations 𝒮, P₀ splits
    // into 2·0 ⊕ 2·½ ⊕ 1 and the part of 𝒢 commuting with spin acts on the multiplicity
    // spaces: 4 + 2 + 1 = 7. H_eff uses 3 of them there.
    assert_eq!(model.spin.as_ref().map(|s| s.doublets.len()), Some(2));
    let ground = reduced.ground_space.as_ref().expect("H₀ is diagonal");
    assert_eq!((ground.states, ground.allowed, ground.used), (9, 7, 3));
    assert_eq!(
        ground.spin.as_ref().map(|(_, m)| m.as_str()),
        Some("2·0 ⊕ 2·½ ⊕ 1")
    );
    let row = |exponent: u8| {
        &reduced
            .coefficients
            .iter()
            .find(|(e, _)| e == &vec![exponent])
            .unwrap()
            .1
    };
    // At t⁴ the block part is −4 times the t² part, invariant by invariant.
    let minus_four = Rational::from_i64(-4);
    assert_eq!(row(2).len(), 4);
    assert!(
        row(2)
            .iter()
            .zip(row(4))
            .all(|((k2, c2), (k4, c4))| k2 == k4 && &(c2 * &minus_four) == c4)
    );

    assert!(
        report
            .verdicts
            .iter()
            .any(|(name, v)| name == "oracle.sw_spectrum" && v.is_pass()),
        "{:?}",
        report.verdicts
    );
    // The type of H_eff states the remainder the pass left.
    let typed = &report.hir.types.named_types["H_eff"];
    assert_eq!(typed.err.to_string(), "O(t^5)");
}

#[test]
fn a_perturbation_odd_under_the_group_grades_the_expansion() {
    let session = CompileSession::from_source("examples/staggered_dimer_sw.weyl", STAGGERED);
    assert_eq!(session.format(), STAGGERED);
    assert!(
        !session
            .check()
            .diagnostics
            .iter()
            .any(|d| d.code == DiagCode::E0520),
        "a staggered potential odd under P still lets 𝒢 reduce H_eff"
    );
    let report = session
        .run_pipeline()
        .expect("the example compiles and runs");
    let model = report.sir.fermi[0].numeric().unwrap();
    assert!(model.symmetry.is_some() && model.spin.is_some());

    // V_δ is odd under the site swap P, so the order t^a δ^b transforms by χ(P) = (−1)^b
    // and lands in operators of that character.
    let eff = report.effective[0].numeric().unwrap();
    let reduced = eff.reduced.as_ref().expect("H_eff is reduced by 𝒢");
    assert!(
        reduced.seed_peak.is_some(),
        "the expansion ran on orbit representatives"
    );
    assert_eq!(reduced.labels.len(), reduced.basis.len());
    let odd = "χ(P)=−1, χ(S)=1";
    for (e, row) in &reduced.coefficients {
        let want = if e[1] % 2 == 1 { odd } else { "" };
        assert!(
            row.iter().all(|(k, _)| reduced.labels[*k] == want),
            "order {e:?} is in the wrong character"
        );
    }
    assert!(reduced.coefficients.iter().any(|(e, _)| e == &vec![2, 1]));

    // At half filling P₀ = singlet ⊕ triplet with P = +1, −1: no operator there commutes
    // with spin and is odd under P, so every odd order in δ vanishes on P₀.
    let ground = reduced.ground_space.as_ref().expect("H₀ is diagonal");
    assert_eq!((ground.states, ground.allowed, ground.used), (4, 2, 2));
    assert_eq!(ground.covariant.len(), 1);
    let c = &ground.covariant[0];
    assert_eq!((c.label.as_str(), c.allowed, c.used), (odd, 0, 0));
    assert_eq!(c.orders, [vec![0, 1], vec![2, 1]]);

    // The oracle compares traces weighted by the elements that fix δ as well as t.
    assert!(
        report
            .verdicts
            .iter()
            .any(|(name, v)| name == "oracle.sw_spectrum" && v.is_pass()),
        "{:?}",
        report.verdicts
    );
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
    assert_eq!(*run(2).effective[0].order(), 2);
    assert_eq!(*run(9).effective[0].order(), 4);
    let budget = weyl_mcp::SessionBudget {
        wall_minutes: 0,
        ..Default::default()
    };
    let errors = session
        .run_pipeline_with(&PlanOverrides::new(), budget)
        .unwrap_err();
    assert!(
        errors
            .iter()
            .any(|d| d.message.contains("deadline reached"))
    );
}

#[test]
fn several_parameters_and_incommensurate_scales() {
    let session = CompileSession::from_source("examples/two_orbital_sw.weyl", TWO_ORBITAL);
    let report = session
        .run_pipeline()
        .expect("the example compiles and runs");
    assert_exported_operator(&report);
    let eff = report.effective[0].numeric().unwrap();
    assert_eq!(eff.vars, ["t_a", "t_b", "t_ab"]);
    // Inter-orbital hopping pays ±U′ ± Δ: the spectrum is not equidistant.
    assert_eq!(
        eff.transfers[2],
        ["-11/3", "-7/3", "-2/3", "2/3", "7/3", "11/3"]
    );
    assert!(eff.terms.iter().any(|(e, _)| e == &vec![1u8, 0, 2]));
    assert!(
        report
            .verdicts
            .iter()
            .any(|(n, v)| n == "oracle.sw_spectrum" && v.is_pass())
    );
}

#[test]
fn the_oracle_rejects_a_tampered_effective_hamiltonian() {
    let session = CompileSession::from_source("hubbard.weyl", HUBBARD);
    let report = session.run_pipeline().unwrap();
    let (model, good) = (
        report.sir.fermi[0].numeric().unwrap(),
        report.effective[0].numeric().unwrap(),
    );
    let (verdict, coverage) = weyl_oracle::sw::check_sw_spectrum(model, good);
    assert!(verdict.is_pass());
    // The traces are also weighted by the elements of 𝒢 and by S⃗², irrep by irrep.
    assert_eq!(coverage.coverage.len(), coverage.blocks);
    assert!(
        coverage
            .coverage
            .iter()
            .all(|b| b.weights > 0 && b.spin_sectors > 0)
    );
    assert!(
        coverage
            .coverage
            .iter()
            .any(|b| b.spin_sectors == 2 && b.weights >= 4)
    );
    assert!(
        coverage
            .coverage
            .iter()
            .any(|b| b.spin_sectors == 1 && b.weights == 8)
    );

    // 1. One fourth-order coefficient off by one.
    let mut wrong = good.clone();
    let (_, terms) = wrong
        .terms
        .iter_mut()
        .find(|(e, _)| e == &vec![4u8])
        .unwrap();
    terms[0].coeff.re = &terms[0].coeff.re + &Rational::from_i64(1);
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
    wrong
        .terms
        .iter_mut()
        .find(|(e, _)| e == &vec![1u8])
        .unwrap()
        .1 = hop;
    match weyl_oracle::sw::check_sw_spectrum(model, &wrong).0 {
        Verdict::Fail(d) => assert!(
            d.message.contains("does not commute with H₀"),
            "{}",
            d.message
        ),
        other => panic!("expected a failure, got {other:?}"),
    }
}

#[test]
fn the_premises_of_the_expansion_are_checked_statically() {
    // A symbolic H₀ scale on a finite cluster is accepted (with real U so H₀ and V share units);
    // non-commuting symbolic H₀ parts are rejected statically.
    let symbolic = HUBBARD
        .replace("units  U = 1\n", "")
        .replace("given  U : energy", "given  U : real");
    assert_eq!(codes(&symbolic), Vec::<DiagCode>::new());
    let non_commuting_symbolic = "given Λ : dimer
given σ : qubit on vertices(Λ)
given U, Δ : real
given g : small parameter
define H₀ ≔ U σᶻ_1 + Δ σˣ_1
define H  ≔ H₀ + g σˣ_2
expand H_eff ≔ SW of H around H₀ to O(g³)
";
    assert!(
        codes(non_commuting_symbolic).contains(&DiagCode::E0412),
        "{:?}",
        codes(non_commuting_symbolic)
    );
    // No finite cluster.
    let infinite = HUBBARD.replace(
        "given  Λ : open chain of 2 sites",
        "given  Λ : square lattice on a cylinder (circumference L, height W)",
    );
    assert!(
        codes(&infinite).contains(&DiagCode::E0412),
        "{:?}",
        codes(&infinite)
    );
    // A perturbation that is not Hermitian.
    let lopsided = HUBBARD
        .replace("c↑†_i c↑_{i+1} + c↑†_{i+1} c↑_i +", "c↑†_i c↑_{i+1} +")
        .replace("claim  H : Hermitian\n", "");
    assert!(
        codes(&lopsided).contains(&DiagCode::E0301),
        "{:?}",
        codes(&lopsided)
    );
    // On a finite cluster a term quadratic in the small parameter is a perturbation too.
    let quadratic = HUBBARD.replace("define V  ≔ − t Σ_i", "define V  ≔ − t t Σ_i");
    assert_eq!(codes(&quadratic), Vec::<DiagCode>::new());
    // The unmodified program is clean.
    assert_eq!(codes(HUBBARD), Vec::<DiagCode>::new());
}

const BOSE_HUBBARD: &str = "model  Bose-Hubbard dimer

units  U = 1
given  Λ : open chain of 2 sites
given  a : boson on vertices(Λ)
given  U : energy
given  t : small parameter

define H₀ ≔ (1/2) U Σ_i a†_i a†_i a_i a_i
define V  ≔ − t (a†_1 a_2 + a†_2 a_1)
define H  ≔ H₀ + V

expand H_eff ≔ SW of H around H₀ to total order 2 in (t)
";

#[test]
fn an_occupation_dependent_energy_transfer_is_refused_before_expanding() {
    // The hop changes the on-site repulsion by U (n_2 − n_1 + 1): one transfer per
    // occupation, so the denominators are not numbers.
    let diagnostics = CompileSession::from_source("bose_hubbard.weyl", BOSE_HUBBARD)
        .check()
        .diagnostics;
    assert!(
        diagnostics
            .iter()
            .any(|d| d.code == DiagCode::E0412 && d.message.contains("boson occupation")),
        "{diagnostics:?}"
    );
    // The same hop around a harmonic H₀ transfers one energy per mode pair.
    let harmonic =
        BOSE_HUBBARD.replace("(1/2) U Σ_i a†_i a†_i a_i a_i", "U a†_1 a_1 + 3 U a†_2 a_2");
    assert_eq!(codes(&harmonic), Vec::<DiagCode>::new());
}

#[test]
fn a_term_limit_keeps_the_complete_orders_and_leaves_the_node_pending() {
    let session = CompileSession::from_source("phonon.weyl", PHONON);
    let run = |max_terms: Option<usize>| {
        let mut plan = PlanOverrides::new();
        if let Some(max) = max_terms {
            plan.insert("sw.expand".into(), serde_json::json!({ "max_terms": max }));
        }
        session.run_pipeline_with(&plan, weyl_mcp::SessionBudget::default())
    };
    let full = run(None).unwrap();
    let requested = *full.effective[0].order();
    let peak = |report: &weylc::PipelineReport| {
        report
            .telemetry
            .iter()
            .find(|r| r.node == "sw.expand")
            .expect("the expansion ran")
            .ir
            .terms_peak as usize
    };
    let mut plan = PlanOverrides::new();
    plan.insert(
        "sw.expand".into(),
        serde_json::json!({ "order": requested - 1 }),
    );
    let low = session
        .run_pipeline_with(&plan, weyl_mcp::SessionBudget::default())
        .unwrap();
    assert!(peak(&low) < peak(&full));

    let capped = run(Some(peak(&low))).unwrap();
    let effective = capped.effective[0].numeric().unwrap();
    assert!(
        (1..requested).contains(&effective.order),
        "{}",
        effective.order
    );
    for (e, terms) in &effective.terms {
        assert!(u32::from(e[0]) <= effective.order);
        let (_, reference) = full.effective[0]
            .numeric()
            .unwrap()
            .terms
            .iter()
            .find(|(f, _)| f == e)
            .expect("the order is part of the full expansion");
        assert_eq!(terms, reference);
    }
    let (_, node) = capped
        .graph
        .nodes
        .iter()
        .find(|(_, n)| n.pass.as_str() == "sw.expand")
        .unwrap();
    assert_eq!(node.state, weyl_hir::NodeState::Pending);
    assert_eq!(node.params["order"], requested);
    assert!(node.params.get("requested_order").is_none());
    assert_eq!(
        capped.reached_orders.get(&node.label).copied(),
        Some(effective.order)
    );
    let record = capped
        .telemetry
        .iter()
        .find(|r| r.node == "sw.expand")
        .unwrap();
    assert_eq!(record.status, "needs_more");
    assert!(
        record.hints.iter().any(|h| h.contains(&format!(
            "H_eff complete through order {} of {requested}",
            effective.order
        ))),
        "{:?}",
        record.hints
    );
    assert!(
        !capped
            .verdicts
            .iter()
            .any(|(_, v)| matches!(v, weyl_oracle::Verdict::Fail(_))),
        "{:?}",
        capped.verdicts
    );

    // A limit no order fits in is an error.
    let errors = run(Some(1)).unwrap_err();
    assert!(
        errors
            .iter()
            .any(|d| d.code == DiagCode::E0330
                && d.message.contains("before the first order completed")),
        "{errors:?}"
    );
}

#[test]
fn an_invariance_claim_is_decided_by_the_declared_action() {
    // A Zeeman field is odd under the spin rotation S: the claim must fail, naming S.
    let zeeman = HUBBARD
        .replace(
            "given  t : small parameter\n",
            "given  t : small parameter\ngiven  h : energy\n",
        )
        .replace(
            "define H  ≔ H₀ + V\n",
            "define Z  ≔ h Σ_i (c↑†_i c↑_i − c↓†_i c↓_i)\ndefine H  ≔ H₀ + V + Z\n",
        );
    let result = CompileSession::from_source("zeeman.weyl", &zeeman).check();
    let d = result
        .diagnostics
        .iter()
        .find(|d| d.code == DiagCode::E0520 && d.message.contains("not invariant"))
        .expect("the Zeeman term breaks 𝒢");
    assert!(
        d.message.contains("`S`") && !d.message.contains("`P`"),
        "{}",
        d.message
    );

    // Images that are not an automorphism of the fermion algebra are rejected.
    let bad = HUBBARD.replace(
        "S : (c↑_i, c↓_i) ↦ (c↓_i, − c↑_i)",
        "S : (c↑_i, c↓_i) ↦ (c↑_i, c↑_i)",
    );
    assert!(codes(&bad).contains(&DiagCode::E0342));
}

#[test]
fn spin_rotation_invariance_is_decided_by_commutators() {
    assert!(codes(HUBBARD).is_empty());
    // A Zeeman field along z is a rank-1 tensor: not invariant, and the expansion keeps
    // only the finite group.
    let zeeman = HUBBARD.replace(
        "define H₀ ≔ U Σ_i c↑†_i c↑_i c↓†_i c↓_i",
        "define H₀ ≔ U Σ_i c↑†_i c↑_i c↓†_i c↓_i + U Σ_i (c↑†_i c↑_i − c↓†_i c↓_i)",
    );
    let diags = CompileSession::from_source("test.weyl", &zeeman)
        .check()
        .diagnostics;
    assert!(
        diags.iter().any(|d| d.code == DiagCode::E0520
            && d.message.contains("spin rotations `𝒮`")
            && d.message.contains("rank ≤ 1 with ΔS^z = 0")),
        "{diags:?}"
    );
    // Spin rotations must name a doublet.
    let bad = HUBBARD.replace("spin rotations of (c↑, c↓)", "spin rotations of (c↑)");
    assert!(codes(&bad).contains(&DiagCode::E0520));
}

#[test]
fn a_square_cluster_expands_over_its_bonds_and_passes_both_oracles() {
    let session = CompileSession::from_source("hubbard_plaquette_sw.weyl", PLAQUETTE);
    let report = session
        .run_pipeline()
        .expect("the plaquette compiles and runs");
    let (model, effective) = (
        report.sir.fermi[0].numeric().unwrap(),
        report.effective[0].numeric().unwrap(),
    );
    // 2×2 open square: four sites, four nearest-neighbour bonds, two spins per site.
    assert_eq!(model.geometry.sites, 4);
    assert_eq!(model.geometry.bonds.len(), 4);
    assert_eq!(model.modes.len(), 8);
    assert!(
        report
            .verdicts
            .iter()
            .any(|(n, v)| n == "oracle.sw_spectrum" && v.is_pass()),
        "{:?}",
        report.verdicts
    );
    let (verdict, coverage) = weyl_oracle::sw::check_sw_footprint(model, effective);
    assert_eq!(verdict, Verdict::Pass, "{coverage:?}");
    assert!(coverage.monomials > 0 && coverage.footprints > 0);

    // A t² density correlation across all four sites: two bonds dressed by the on-site U
    // reach three sites at most, so no expansion produces it.
    let mut wrong = effective.clone();
    let site_mode = |s: u32| {
        model
            .geometry
            .fermion_site
            .iter()
            .position(|&x| x == s)
            .unwrap() as u32
    };
    let ms: Vec<u32> = (0..4).map(site_mode).collect();
    let mut far = model.perturbations[0].1[0].clone();
    far.coeff.re = Rational::from_i64(1);
    far.create = ms.clone();
    far.annihilate = ms.iter().rev().copied().collect();
    match wrong.terms.iter_mut().find(|(e, _)| e == &vec![2u8]) {
        Some((_, terms)) => terms.push(far),
        None => wrong.terms.push((vec![2], vec![far])),
    }
    match weyl_oracle::sw::check_sw_footprint(model, &wrong).0 {
        Verdict::Fail(d) => assert!(d.message.contains("no chain of 2"), "{}", d.message),
        other => panic!("expected a failure, got {other:?}"),
    }
}

#[test]
fn phonon_assisted_hopping_runs_with_boson_modes() {
    let source = PHONON.replace(
        "given  Λ :",
        "given  M : open chain of 4 sites\ngiven  b : boson on vertices(M)\ngiven  Λ :",
    );
    let session = CompileSession::from_source("phonon_dimer_sw.weyl", &source);
    for invalid in [
        source.replace("3 c†_2 c_2", "3 c†_2 c_2 + c†_3 c_3"),
        source.replace("3 c†_2 c_2", "3 c†_2 c_2 + a†_3 a_3"),
        source.replace("3 c†_2 c_2", "3 c†_2 c_2 + b†_1 b_1"),
    ] {
        assert!(codes(&invalid).contains(&DiagCode::E0412));
    }
    let report = session
        .run_pipeline()
        .expect("the phonon dimer compiles and runs");
    let (model, effective) = (
        report.sir.fermi[0].numeric().unwrap(),
        report.effective[0].numeric().unwrap(),
    );
    assert_eq!(model.modes.len(), 2);
    assert_eq!(model.bose_modes.len(), 2);
    // Every second-order process emits and reabsorbs a phonon.
    assert!(
        effective
            .terms
            .iter()
            .any(|(e, t)| e == &vec![2u8] && t.iter().any(|t| !t.bose.is_empty())),
        "{effective:?}"
    );
    assert!(
        report
            .verdicts
            .iter()
            .any(|(n, v)| n == "oracle.sw_spectrum" && v.is_pass()),
        "{:?}",
        report.verdicts
    );
    assert_eq!(
        weyl_oracle::sw::check_sw_footprint(model, effective).0,
        Verdict::Pass
    );
}

/// `⟨n_f, N| H_eff^{(k)} |n_f, N⟩` for the occupation-number state with fermion
/// occupations `occupied` (mode indices) and `quanta[b]` bosons in mode `b`.
fn diagonal_element(
    effective: &weyl_hir::EffectiveHamiltonian,
    order: u8,
    occupied: &[u32],
    quanta: &[u64],
) -> Rational {
    let mut total = Rational::zero();
    let Some((_, terms)) = effective.terms.iter().find(|(e, _)| e == &vec![order]) else {
        return total;
    };
    'term: for t in terms {
        // Fermion part: diagonal only when it annihilates what it creates, all occupied.
        let mut c = t.create.clone();
        let mut a = t.annihilate.clone();
        c.sort_unstable();
        a.sort_unstable();
        if c != a || c.iter().any(|m| !occupied.contains(m)) {
            continue;
        }
        // c†_{i1}…c†_{ik} c_{ik}…c_{i1} = n_{i1}…n_{ik}; other orders differ by the parity
        // of the permutation taking the reversed creators to the annihilators.
        let reversed: Vec<u32> = t.create.iter().rev().copied().collect();
        let positions: Vec<usize> = t
            .annihilate
            .iter()
            .map(|m| reversed.iter().position(|r| r == m).unwrap())
            .collect();
        let inversions = (0..positions.len())
            .flat_map(|i| (i + 1..positions.len()).map(move |j| (i, j)))
            .filter(|&(i, j)| positions[i] > positions[j])
            .count();
        let mut value = Rational::from_i64(if inversions % 2 == 0 { 1 } else { -1 });
        // Boson part: a†^k a^k |N⟩ = N!/(N−k)! |N⟩.
        for bp in &t.bose {
            if bp.create != bp.annihilate {
                continue 'term;
            }
            let n = quanta[bp.mode as usize];
            for j in 0..u64::from(bp.create) {
                if j >= n {
                    continue 'term;
                }
                value = &value * &Rational::from_i64((n - j) as i64);
            }
        }
        total = &total + &(&value * &t.coeff.re);
    }
    total
}

fn mode(names: &[smol_str::SmolStr], name: &str) -> u32 {
    names.iter().position(|n| n == name).unwrap() as u32
}

#[test]
fn jaynes_cummings_dispersive_shifts_match_the_closed_forms() {
    // Benchmark of Pymablock's Jaynes–Cummings tutorial, with the qubit as one particle on
    // two levels (|↓⟩ = c_1, |↑⟩ = c_2) and Δ = ω_q − ω_r = 2. In the block {|↑, N⟩,
    // |↓, N + 1⟩} the exact levels are ±√(Δ²/4 + g²(N + 1)) about their mean, so
    // |↑, N⟩ shifts by f(g²(N + 1)) and |↓, M⟩ by −f(g² M), with
    // f(x) = x/Δ − x²/Δ³ + 2x³/Δ⁵ − …: Pymablock's H̃₂, H̃₄ and the next order.
    let report = CompileSession::from_source("jaynes_cummings_sw.weyl", JAYNES_CUMMINGS)
        .run_pipeline()
        .expect("the Jaynes–Cummings example compiles and runs");
    let (model, effective) = (
        report.sir.fermi[0].numeric().unwrap(),
        report.effective[0].numeric().unwrap(),
    );
    assert!(
        report
            .verdicts
            .iter()
            .any(|(n, v)| n == "oracle.sw_spectrum" && v.is_pass()),
        "{:?}",
        report.verdicts
    );
    assert_eq!(
        weyl_oracle::sw::check_sw_footprint(model, effective).0,
        Verdict::Pass
    );
    let (down, up) = (mode(&model.modes, "c_1"), mode(&model.modes, "c_2"));
    let a = mode(&model.bose_modes, "a_1") as usize;
    let f = [(2u8, 1, 2), (4, -1, 8), (6, 1, 16)];
    for n in 0..5u64 {
        let mut quanta = vec![0; model.bose_modes.len()];
        quanta[a] = n;
        for &(k, sign, den) in &f {
            let power = u32::from(k / 2);
            let x_up = ((n + 1) as i64).pow(power);
            let x_down = (n as i64).pow(power);
            assert_eq!(
                diagonal_element(effective, k, &[up], &quanta),
                Rational::new_i64(sign * x_up, den).unwrap(),
                "|↑, {n}⟩ at g^{k}"
            );
            assert_eq!(
                diagonal_element(effective, k, &[down], &quanta),
                Rational::new_i64(-sign * x_down, den).unwrap(),
                "|↓, {n}⟩ at g^{k}"
            );
        }
    }
}

#[test]
fn rabi_bloch_siegert_shifts_match_second_order_perturbation_theory() {
    // SymPT's quantum Rabi benchmark, H = ω a†a + ω_z σ³ + g σ¹(a + a†), with ω = 1 and
    // ω_z = 2. Second order: |↑, N⟩ shifts by g²[(N + 1)/(2ω_z − ω) + N/(2ω_z + ω)],
    // |↓, N⟩ by −g²[(N + 1)/(2ω_z + ω) + N/(2ω_z − ω)]; their mean has the constant
    // g²ω/(4ω_z² − ω²) = −g²ω/(ω² − 4ω_z²) of SymPT's result.
    let report = CompileSession::from_source("rabi_sw.weyl", RABI)
        .run_pipeline()
        .expect("the Rabi example compiles and runs");
    let (model, effective) = (
        report.sir.fermi[0].numeric().unwrap(),
        report.effective[0].numeric().unwrap(),
    );
    assert!(
        report
            .verdicts
            .iter()
            .any(|(n, v)| n == "oracle.sw_spectrum" && v.is_pass()),
        "{:?}",
        report.verdicts
    );
    let (down, up) = (mode(&model.modes, "c_1"), mode(&model.modes, "c_2"));
    let a = mode(&model.bose_modes, "a_1") as usize;
    for n in 0..5i64 {
        let mut quanta = vec![0; model.bose_modes.len()];
        quanta[a] = n as u64;
        let up_shift = &Rational::new_i64(n + 1, 3).unwrap() + &Rational::new_i64(n, 5).unwrap();
        let down_shift =
            &Rational::new_i64(-(n + 1), 5).unwrap() + &Rational::new_i64(-n, 3).unwrap();
        assert_eq!(
            diagonal_element(effective, 2, &[up], &quanta),
            up_shift,
            "|↑, {n}⟩"
        );
        assert_eq!(
            diagonal_element(effective, 2, &[down], &quanta),
            down_shift,
            "|↓, {n}⟩"
        );
    }
    let mean = &(&diagonal_element(effective, 2, &[up], &[0, 0])
        + &diagonal_element(effective, 2, &[down], &[0, 0]))
        * &Rational::new_i64(1, 2).unwrap();
    assert_eq!(mean, Rational::new_i64(1, 15).unwrap());
}

/// `⟨bra| H_eff^{(k)} |ket⟩` between `Sᶻ` product states of spin-1/2 sites, bit `i` of a
/// state set for spin `i` up. Every ladder matrix element of spin 1/2 is 1.
fn spin_half_element(
    effective: &weyl_hir::EffectiveHamiltonian,
    order: u8,
    bra: u32,
    ket: u32,
) -> Rational {
    let mut total = Rational::zero();
    let Some((_, terms)) = effective.terms.iter().find(|(e, _)| e == &vec![order]) else {
        return total;
    };
    'term: for t in terms {
        assert!(t.coeff.im.is_zero() && t.create.is_empty() && t.bose.is_empty());
        let mut state = ket;
        for f in &t.spin {
            let m2 = if state >> f.spin & 1 == 1 { 1 } else { -1 };
            if m2 != f.m2 || !matches!(m2 + 2 * f.shift, -1 | 1) {
                continue 'term;
            }
            if f.shift != 0 {
                state ^= 1 << f.spin;
            }
        }
        if state == bra {
            total = &total + &t.coeff.re;
        }
    }
    total
}

#[test]
fn a_dimerized_heisenberg_chain_expands_around_exchange_coupled_dimers() {
    let report = CompileSession::from_source("heisenberg_dimer_sw.weyl", HEISENBERG)
        .run_pipeline()
        .expect("the dimerized Heisenberg chain compiles and runs");
    let (model, effective) = (
        report.sir.fermi[0].numeric().unwrap(),
        report.effective[0].numeric().unwrap(),
    );
    assert!(model.modes.is_empty() && model.bose_modes.is_empty());
    assert_eq!(model.spins.len(), 4);
    assert!(model.spins.iter().all(|s| s.two_s == 1));
    assert_eq!(effective.order, 4);
    // H₀ is not diagonal in the Sᶻ basis; the oracle diagonalises it modulo its primes.
    assert!(
        report
            .verdicts
            .iter()
            .any(|(n, v)| n == "oracle.sw_spectrum" && v.is_pass()),
        "{:?}",
        report.verdicts
    );
    // The polarised state is an exact eigenstate with energy J/2 + λ/4.
    let up = 0b1111;
    assert_eq!(
        spin_half_element(effective, 1, up, up),
        Rational::new_i64(1, 4).unwrap()
    );
    for order in 2..=4 {
        assert_eq!(
            spin_half_element(effective, order, up, up),
            Rational::zero()
        );
    }
    // On the product of dimer singlets the first order vanishes and the second is
    // −⟨(S₂·S₃)²⟩ / 2J = −3/32, the leading term of the dimer expansion.
    let singlets = [(0b0101u32, 1i64), (0b0110, -1), (0b1001, -1), (0b1010, 1)];
    let expectation = |order: u8| {
        let mut total = Rational::zero();
        for (bra, s) in singlets {
            for (ket, t) in singlets {
                let x = spin_half_element(effective, order, bra, ket);
                total = &total + &(&x * &Rational::new_i64(s * t, 4).unwrap());
            }
        }
        total
    };
    assert_eq!(expectation(1), Rational::zero());
    // A triplet hops between the dimers with amplitude −λ/4 at first order.
    let (left, right) = (
        [(0b1101u32, 1i64), (0b1110, -1)],
        [(0b0111u32, 1i64), (0b1011, -1)],
    );
    let mut hop = Rational::zero();
    for (bra, s) in left {
        for (ket, t) in right {
            let x = spin_half_element(effective, 1, bra, ket);
            hop = &hop + &(&x * &Rational::new_i64(s * t, 2).unwrap());
        }
    }
    assert_eq!(hop, Rational::new_i64(-1, 4).unwrap());
    assert_eq!(expectation(2), Rational::new_i64(-3, 32).unwrap());
}

#[test]
fn a_qubit_coupled_to_a_boson_reproduces_the_bloch_siegert_shifts() {
    // The quantum Rabi model of `rabi_sw.weyl` with the two-level system written as a
    // spin-1/2 field: H = ω a†a + ω_z σᶻ + g σˣ (a + a†), ω = 1, ω_z = 2.
    let source = RABI
        .replace("given  c : fermion on", "given  σ : spin-1/2 on")
        .replace("2 c†_2 c_2 − 2 c†_1 c_1", "2 σᶻ_1")
        .replace("(c†_2 c_1 + c†_1 c_2)", "σˣ_1");
    let report = CompileSession::from_source("rabi_qubit_sw.weyl", &source)
        .run_pipeline()
        .expect("the Rabi model with a qubit compiles and runs");
    let (model, effective) = (
        report.sir.fermi[0].numeric().unwrap(),
        report.effective[0].numeric().unwrap(),
    );
    assert!(model.modes.is_empty());
    assert!(
        report
            .verdicts
            .iter()
            .any(|(n, v)| n == "oracle.sw_spectrum" && v.is_pass()),
        "{:?}",
        report.verdicts
    );
    let a = mode(&model.bose_modes, "a_1");
    let shift = |up: bool, n: u64| {
        let mut total = Rational::zero();
        let (_, terms) = effective
            .terms
            .iter()
            .find(|(e, _)| e == &vec![2u8])
            .expect("a second order");
        'term: for t in terms {
            let mut value = t.coeff.re.clone();
            for f in &t.spin {
                let m2 = if f.spin == 0 && up { 1 } else { -1 };
                if f.shift != 0 || f.m2 != m2 {
                    continue 'term;
                }
            }
            for bp in &t.bose {
                if bp.create != bp.annihilate || bp.mode != a {
                    continue 'term;
                }
                for j in 0..u64::from(bp.create) {
                    if j >= n {
                        continue 'term;
                    }
                    value = &value * &Rational::from_i64((n - j) as i64);
                }
            }
            total = &total + &value;
        }
        total
    };
    for n in 0..5i64 {
        assert_eq!(
            shift(true, n as u64),
            &Rational::new_i64(n + 1, 3).unwrap() + &Rational::new_i64(n, 5).unwrap(),
            "|↑, {n}⟩"
        );
        assert_eq!(
            shift(false, n as u64),
            &Rational::new_i64(-(n + 1), 5).unwrap() + &Rational::new_i64(-n, 3).unwrap(),
            "|↓, {n}⟩"
        );
    }
}

const LATTICE_CHAIN: &str = "model  Hubbard chain

units  U = 1
given  Λ : periodic chain of L sites
given  c↑, c↓ : fermion on vertices(Λ)
given  U : energy
given  t : small parameter

define H₀ ≔ U Σ_i c↑†_i c↑_i c↓†_i c↓_i
define V  ≔ − t Σ_⟨i,j⟩ (c↑†_i c↑_j + c↑†_j c↑_i + c↓†_i c↓_j + c↓†_j c↓_i)
define H  ≔ H₀ + V

claim  H : Hermitian

expand H_eff ≔ SW of H around H₀ to O(t⁵)

compare H_eff with exact spectrum
";

/// A product of creators and annihilators, each list sorted, with the sign of sorting.
fn sorted_monomial(create: Vec<u32>, annihilate: Vec<u32>) -> (Vec<u32>, Vec<u32>, i64) {
    fn sort(mut modes: Vec<u32>) -> (Vec<u32>, i64) {
        let mut sign = 1;
        for i in 0..modes.len() {
            for j in 0..modes.len() - 1 - i {
                if modes[j] > modes[j + 1] {
                    modes.swap(j, j + 1);
                    sign = -sign;
                }
            }
        }
        (modes, sign)
    }
    let (create, a) = sort(create);
    let (annihilate, b) = sort(annihilate);
    (create, annihilate, a * b)
}

#[test]
fn assembly_budget_is_visible_in_the_lattice_verdict_and_coverage() {
    let source = "given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given g : small parameter
define H₀ ≔ Σ_i σᶻ_i
define H ≔ H₀ + g Σ_i σˣ_i
expand K ≔ SW of H around H₀ to total order 9 in (g)
compare K with exact spectrum
";
    let report = CompileSession::from_source("budget.weyl", source)
        .run_pipeline()
        .unwrap();
    assert!(report.verdicts.iter().any(|(name,v)| name=="oracle.sw_spectrum" &&
        matches!(v,Verdict::Inconclusive {cause:weyl_oracle::InconclusiveCause::ResourceLimit,reason} if reason.contains("lattice assembly"))),"{:?}",report.verdicts);
    let oracle = report
        .telemetry
        .iter()
        .filter_map(|r| r.oracle.as_ref())
        .find(|o| o.kind == "sw_spectrum")
        .unwrap();
    let rows = oracle.sectors.as_ref().unwrap()["coefficient_coverage"]
        .as_array()
        .unwrap();
    assert_eq!(rows.len(), 9);
    assert!(
        rows.iter().all(
            |row| row["embedding_counts"] == "inconclusive" && row["verdict"] == "inconclusive"
        )
    );
}

#[test]
fn lattice_assembly_checks_the_published_operator_independently() {
    let report = CompileSession::from_source("assembly.weyl", LATTICE_CHAIN.replace("t⁵", "t³"))
        .run_pipeline()
        .unwrap();
    let model = report.sir.fermi[0].numeric().unwrap();
    let cell = report.effective[0].numeric().unwrap();
    let check = |h: &weyl_hir::EffectiveHamiltonian| {
        weyl_oracle::sw::check_lattice_assembly(
            model,
            model.lattice.unwrap(),
            h,
            &report.sw_clusters[&cell.name],
            cell.order,
        )
    };
    assert_eq!(check(cell), Verdict::Pass);
    for mutation in 0..4 {
        let mut bad = cell.clone();
        let terms = &mut bad.terms.iter_mut().find(|(e, _)| e == &[2]).unwrap().1;
        match mutation {
            0 => terms[0].coeff = terms[0].coeff.scale(&Rational::from_i64(2)),
            1 => {
                terms.pop();
            }
            2 => {
                let t = terms.iter_mut().find(|t| t.create.len() >= 2).unwrap();
                t.coeff = -t.coeff.clone();
            }
            _ => bad.cell.as_mut().unwrap().fermion_at[0].0 += 3,
        }
        let Verdict::Fail(d) = check(&bad) else {
            panic!("missed mutation {mutation}")
        };
        assert_eq!(d.oracle, "sw_lattice_assembly");
        assert_eq!(d.first_bad_order, Some(if mutation == 3 { 1 } else { 2 }));
    }
}

#[test]
fn the_per_cell_expansion_of_a_chain_sums_to_the_expansion_of_a_ring() {
    use std::collections::BTreeMap;
    const N: i32 = 6;
    let report = CompileSession::from_source("chain.weyl", LATTICE_CHAIN)
        .run_pipeline()
        .expect("the lattice expansion runs");
    assert!(
        report
            .verdicts
            .iter()
            .any(|(n, v)| n == "oracle.sw_spectrum" && v.is_pass()),
        "{:?}",
        report.verdicts
    );
    let per_cell = report.effective[0].numeric().unwrap();
    let cell = per_cell.cell.as_ref().expect("a per-cell result");
    assert_eq!(per_cell.order, 4);
    let registered = report
        .budget
        .iter()
        .find(|b| b.targets.contains(&per_cell.name.to_string()))
        .and_then(|b| {
            b.entries
                .iter()
                .find(|e| e.detail.starts_with("linked clusters"))
        })
        .expect("the budget registers the clusters of the expansion");
    assert_eq!(registered.source, weyl_types::BudgetSource::FiniteCluster);
    assert_eq!(registered.standing, weyl_types::BudgetStanding::Bound(0.0));
    assert!(
        registered.detail.contains(&format!(
            "linked clusters: {} expanded, one for each class",
            report.sw_clusters[&per_cell.name].len()
        )),
        "{}",
        registered.detail
    );
    assert!(
        registered
            .detail
            .contains("at most 4 perturbation term(s) connect")
    );

    let ring_source = LATTICE_CHAIN
        .replace("periodic chain of L sites", "periodic chain of 6 sites")
        .replace("\ncompare H_eff with exact spectrum\n", "");
    let ring = CompileSession::from_source("ring.weyl", &ring_source)
        .run_pipeline()
        .expect("the ring expansion runs");
    let ring = ring.effective[0].numeric().unwrap();
    assert_eq!(ring.modes[..4], ["c↑_1", "c↓_1", "c↑_2", "c↓_2"]);

    type Key = (Vec<u8>, Vec<u32>, Vec<u32>);
    let mut summed: BTreeMap<Key, Rational> = BTreeMap::new();
    for (e, terms) in &per_cell.terms {
        for term in terms {
            assert!(term.coeff.im.is_zero());
            for shift in 0..N {
                let at = |m: &u32| {
                    let (x, _, _, k) = cell.fermion_at[*m as usize];
                    ((x + shift).rem_euclid(N) as u32) * 2 + k
                };
                let (create, annihilate, sign) = sorted_monomial(
                    term.create.iter().map(at).collect(),
                    term.annihilate.iter().map(at).collect(),
                );
                let c = summed
                    .entry((e.clone(), create, annihilate))
                    .or_insert_with(Rational::zero);
                *c = c.clone() + Rational::from_i64(sign) * term.coeff.re.clone();
            }
        }
    }
    summed.retain(|_, c| !c.is_zero());
    let mut direct: BTreeMap<Key, Rational> = BTreeMap::new();
    for (e, terms) in &ring.terms {
        for term in terms {
            let (create, annihilate, sign) =
                sorted_monomial(term.create.clone(), term.annihilate.clone());
            let c = direct
                .entry((e.clone(), create, annihilate))
                .or_insert_with(Rational::zero);
            *c = c.clone() + Rational::from_i64(sign) * term.coeff.re.clone();
        }
    }
    direct.retain(|_, c| !c.is_zero());
    assert!(!direct.is_empty());
    assert_eq!(summed.len(), direct.len());
    assert_eq!(summed, direct);
}

fn sw_clusters(report: &weylc::PipelineReport) -> Vec<serde_json::Value> {
    report
        .sw_cluster_plans
        .values()
        .next()
        .and_then(|v| v.as_array().cloned())
        .expect("the lattice expansion records its clusters")
}

#[test]
fn the_square_lattice_reproduces_macdonald_girvin_yoshioka() {
    let report = CompileSession::from_source("hubbard_square_sw.weyl", SQUARE)
        .run_pipeline()
        .expect("the square lattice expands");
    // H = Σ J_ij S_i·S_j + Σ_□ K [(S₁·S₂)(S₃·S₄) + (S₁·S₄)(S₂·S₃) − (S₁·S₃)(S₂·S₄)] with
    // J₁ = 4t²/U − 24t⁴/U³, J₂ = J₃ = 4t⁴/U³ and K = 80t⁴/U³.
    for (name, value) in [
        ("J1_t2", 4),
        ("J1_t4", -24),
        ("J2_t4", 4),
        ("J3_t4", 4),
        ("K_side", 80),
        ("K_diag", -80),
    ] {
        assert_eq!(
            report.observables[name],
            Rational::from_i64(value),
            "{name}"
        );
    }
    assert!(
        report
            .verdicts
            .iter()
            .any(|(n, v)| n == "oracle.sw_spectrum" && v.is_pass()),
        "{:?}",
        report.verdicts
    );
    let effective = report.effective[0].numeric().unwrap();
    assert!(effective.cell.as_ref().is_some_and(|c| c.planar));
    assert_eq!(effective.modes[0], "c↑[0,0]");

    // Site animals of up to five sites: 1 + 2 + 6 + 19 + 63 translation classes, of
    // which 1 + 1 + 2 + 5 + 12 represent the orbits of the point group of the square.
    let clusters = sw_clusters(&report);
    assert_eq!(clusters.len(), 91);
    let representatives = clusters
        .iter()
        .filter(|c| c.get("image_of").is_none())
        .count();
    assert_eq!(representatives, 21);
    assert_eq!(report.sw_clusters["H_eff"].len(), 20);

    let wrong = SQUARE.replace("claim K_side = 80", "claim K_side = 79");
    let errors = CompileSession::from_source("wrong.weyl", wrong)
        .run_pipeline()
        .unwrap_err();
    assert!(
        errors
            .iter()
            .any(|d| d.message.contains("computed 80, expected 79")),
        "{errors:?}"
    );
}

#[test]
fn the_triangular_lattice_reproduces_the_published_couplings() {
    let report = CompileSession::from_source("hubbard_triangular_sw.weyl", TRIANGULAR)
        .run_pipeline()
        .expect("the triangular lattice expands");
    // J₁ = 4t²/U − 28t⁴/U³, J₂ = J₃ = 4t⁴/U³ and K = 80t⁴/U³ on every rhombus; no
    // third-order coupling survives at half filling.
    for (name, value) in [
        ("J1_t2", 4),
        ("J1_t3", 0),
        ("J1_t4", -28),
        ("J2_t4", 4),
        ("J3_t4", 4),
        ("K_side", 80),
        ("K_diag", -80),
        ("χ_t3", 0),
    ] {
        assert_eq!(
            report.observables[name],
            Rational::from_i64(value),
            "{name}"
        );
    }
}

#[test]
fn a_lattice_expansion_does_not_depend_on_the_schedule_of_its_clusters() {
    let run = || {
        CompileSession::from_source("chain.weyl", LATTICE_CHAIN)
            .run_pipeline()
            .expect("the lattice expansion runs")
    };
    let (first, second) = (run(), run());
    assert_eq!(first.effective, second.effective);
    assert_eq!(sw_clusters(&first), sw_clusters(&second));
    // An open chain is its own mirror image: every cluster is a representative, and
    // the chain of 5 sites subtracts its 5 + 4 + 3 + 2 shorter chains.
    let clusters = sw_clusters(&first);
    assert_eq!(clusters.len(), 5);
    assert_eq!(clusters[4]["subtract"].as_array().unwrap().len(), 14);

    // A recorded plan replays only when it is the one the model enumerates.
    let session = CompileSession::from_source("chain.weyl", LATTICE_CHAIN);
    let replay = |recorded: serde_json::Value| {
        let mut plan = PlanOverrides::new();
        plan.insert(
            "sw.expand".into(),
            serde_json::json!({ "clusters": recorded }),
        );
        session.run_pipeline_with(&plan, weyl_mcp::SessionBudget::default())
    };
    assert_eq!(
        replay(clusters.clone().into()).unwrap().effective,
        first.effective
    );
    let mut tampered = clusters.clone();
    tampered[4]["subtract"].as_array_mut().unwrap().pop();
    let errors = replay(tampered.into()).unwrap_err();
    assert!(
        errors
            .iter()
            .any(|d| d.message.contains("recorded clusters are not the ones")),
        "{errors:?}"
    );

    // Exact diagonalization compares on a finite cluster.
    let numerical = LATTICE_CHAIN.replace(
        "compare H_eff with exact spectrum",
        "compare H_eff with exact diagonalization at t = 1/20",
    );
    let errors = CompileSession::from_source("ed.weyl", numerical)
        .run_pipeline()
        .unwrap_err();
    assert!(
        errors
            .iter()
            .any(|d| d.message.contains("per unit cell of a lattice")),
        "{errors:?}"
    );
}

#[test]
fn spin_coefficients_read_an_expansion_of_spins() {
    // To first order the inter-dimer exchange S₂·S₃ keeps its part that conserves the
    // number of triplets. With T = S₁ + S₂, D = S₁ − S₂ and T′, D′ on the other dimer,
    // S₂·S₃ = (T·T′ + T·D′ − D·T′ − D·D′)/4: T·T′ stays, T·D′ and D·T′ go, and D·D′
    // keeps the part exchanging a singlet with a triplet.
    let source = format!(
        "{}\n{}",
        HEISENBERG.replace("compare H_eff with exact spectrum", ""),
        "define A ≔ spin_exchange(H_eff, 2, 3, 1)
define B ≔ spin_exchange(H_eff, 1, 4, 1)
define C ≔ spin_exchange(H_eff, 1, 3, 1)
define R12 ≔ ring_exchange(H_eff, 1, 2, 3, 4, 1)
define R13 ≔ ring_exchange(H_eff, 1, 3, 2, 4, 1)
define R14 ≔ ring_exchange(H_eff, 1, 4, 2, 3, 1)
define X ≔ spin_chirality(H_eff, 1, 2, 3, 2)
claim A = 3/8
claim A = B
claim R13 + R14 = 0"
    );
    let report = CompileSession::from_source("dimer.weyl", source)
        .run_pipeline()
        .expect("the coefficients of a spin model are read");
    let eighths = |n: i64| Rational::new_i64(n, 8).unwrap();
    for (name, value) in [
        ("A", eighths(3)),
        ("B", eighths(3)),
        ("C", eighths(1)),
        ("R12", eighths(0)),
        ("R13", eighths(-4)),
        ("R14", eighths(4)),
        ("X", eighths(0)),
    ] {
        assert_eq!(report.observables[name], value, "{name}");
    }
}

fn series<'a>(report: &'a weylc::PipelineReport, name: &str) -> &'a [Rational] {
    let found = report
        .series
        .iter()
        .find(|s| s.name == name)
        .unwrap_or_else(|| panic!("no series `{name}`"));
    let weyl_tir::TirKernel::SeriesTable { coeffs, .. } = &found.kernel else {
        panic!("`{name}` is not a series table")
    };
    coeffs
}

/// Barnes, Riera and Tennant, Phys. Rev. B 59, 11384 (1999), Eqs. (28), (29) and (39),
/// with α = λ through fourth order: the ground-state energy per dimer (twice their energy
/// per spin), the coefficients of `ω(k) = Σ_l a_l cos(l k)` as hops `t[0] = a₀` and
/// `t[l] = a_l / 2` for each direction, and the gap `ω(0)`.
fn published_alternating_chain() -> Vec<(&'static str, Vec<Rational>)> {
    let q = |n: i64, d: i64| Rational::new_i64(n, d).unwrap();
    vec![
        (
            "e₀",
            vec![q(-3, 4), q(0, 1), q(-3, 32), q(-3, 128), q(-13, 2048)],
        ),
        (
            "ω.t[0]",
            vec![q(1, 1), q(0, 1), q(-1, 16), q(3, 64), q(23, 1024)],
        ),
        (
            "ω.t[1]",
            vec![q(0, 1), q(-1, 4), q(-1, 8), q(1, 64), q(5, 512)],
        ),
        (
            "ω.t[2]",
            vec![q(0, 1), q(0, 1), q(-1, 32), q(-1, 64), q(-15, 1024)],
        ),
        (
            "ω.t[3]",
            vec![q(0, 1), q(0, 1), q(0, 1), q(-1, 128), q(-1, 96)],
        ),
        (
            "ω.t[4]",
            vec![q(0, 1), q(0, 1), q(0, 1), q(0, 1), q(-5, 2048)],
        ),
        ("Δ", vec![q(1, 1), q(-1, 2), q(-3, 8), q(1, 32), q(-5, 384)]),
    ]
}

#[test]
fn the_alternating_chain_reproduces_the_published_triplet_dispersion() {
    let report = CompileSession::from_source("alternating.weyl", ALTERNATING.to_string())
        .run_pipeline()
        .expect("the alternating chain expands");
    for (name, expected) in published_alternating_chain() {
        if name == "ω.t[4]" {
            assert!(report.series.iter().all(|s| s.name != name));
            continue;
        }
        assert_eq!(series(&report, name), &expected[..4], "{name}");
    }
    let q = |n: i64, d: i64| Rational::new_i64(n, d).unwrap();
    assert_eq!(series(&report, "W"), [q(1, 1), q(1, 2), q(1, 8), q(0, 1)]);
    assert!(
        report
            .verdicts
            .iter()
            .any(|(name, v)| name == "oracle.sw_spectrum" && matches!(v, Verdict::Pass)),
        "{:?}",
        report.verdicts
    );
    let one_particle = report
        .sw_one_particle
        .values()
        .next()
        .expect("the lattice expansion records one-particle metadata");
    assert_eq!(one_particle["level_states"], 3);
    assert_eq!(one_particle["max_displacement"], 3);
    let coverage = report
        .telemetry
        .iter()
        .filter_map(|r| r.oracle.as_ref())
        .find(|o| o.kind == "sw_spectrum")
        .unwrap()
        .sectors
        .as_ref()
        .unwrap()["coefficient_coverage"]
        .as_array()
        .unwrap();
    assert_eq!(coverage.len(), 3);
    assert!(coverage.iter().all(|c| c["verdict"] == "pass"
        && c["embedding_counts"] == "pass"
        && c["truncated_at"] == 3));
}

/// Fourth order takes clusters of five dimers: about a quarter of an hour unoptimized.
#[test]
#[ignore = "expensive: run with --ignored, preferably --release"]
fn the_alternating_chain_reproduces_the_published_fourth_order() {
    let source = ALTERNATING.replace("total order 3", "total order 4");
    let report = CompileSession::from_source("alternating.weyl", source)
        .run_pipeline()
        .expect("the alternating chain expands");
    assert!(
        report
            .verdicts
            .iter()
            .any(|(name, v)| name == "oracle.sw_spectrum" && v.is_pass()),
        "{:?}",
        report.verdicts
    );
    for (name, expected) in published_alternating_chain() {
        assert_eq!(series(&report, name), expected, "{name}");
    }
}

#[test]
fn a_dispersion_is_refused_where_the_vacuum_is_not_a_product_of_cell_ground_states() {
    let fermions = format!(
        "{}\ndefine ω(k) ≔ one-particle dispersion of H_eff\n",
        LATTICE_CHAIN
            .replace("O(t⁵)", "O(t³)")
            .replace("compare H_eff with exact spectrum", "")
    );
    let diagnostics = CompileSession::from_source("chain.weyl", fermions)
        .run_pipeline()
        .expect_err("a half-filled Hubbard chain has no product vacuum");
    assert!(
        diagnostics
            .iter()
            .any(|d| d.code == DiagCode::E0412 && d.message.contains("`ω` of `H_eff`")),
        "{diagnostics:?}"
    );
}

#[test]
fn the_one_particle_series_agree_with_the_pcut_expansion() {
    // The two expansions share no code past the front end: the Schrieffer–Wolff one sums
    // operator weights of linked clusters, pCUT evaluates the vacuum and one-particle
    // blocks on strips. On the chain the gap is exactly 2h − 2J.
    for (name, example) in [
        (
            "chain.weyl",
            include_str!("../../../examples/ising_chain_pcut.weyl"),
        ),
        (
            "square.weyl",
            include_str!("../../../examples/ising_square_pcut.weyl"),
        ),
    ] {
        let at_order_four = |method: &str| {
            let source: String = example
                .lines()
                .filter(|line| !line.starts_with("estimate"))
                .map(|line| {
                    if line.starts_with("expand") {
                        format!("expand H_eff ≔ {method} of H around H₀ to total order 4 in (J)\n")
                    } else {
                        format!("{line}\n")
                    }
                })
                .collect();
            CompileSession::from_source(name, source)
                .run_pipeline()
                .unwrap_or_else(|d| panic!("{name} by {method}: {d:?}"))
        };
        let (sw, pcut) = (at_order_four("SW"), at_order_four("pCUT"));
        assert!(sw.series.len() >= 7, "{name}: {}", sw.series.len());
        assert_eq!(sw.series.len(), pcut.series.len(), "{name}");
        for expected in &pcut.series {
            assert_eq!(
                series(&sw, &expected.name),
                series(&pcut, &expected.name),
                "{name}: {}",
                expected.name
            );
        }
        if name == "chain.weyl" {
            let q = |n: i64| Rational::from_i64(n);
            assert_eq!(series(&sw, "Δ"), [q(2), q(-2), q(0), q(0), q(0)]);
        }
    }
}

fn passes_the_spectrum_oracle(report: &weylc::PipelineReport) -> bool {
    report
        .verdicts
        .iter()
        .any(|(name, v)| name == "oracle.sw_spectrum" && matches!(v, Verdict::Pass))
}

#[test]
fn fermions_expand_together_with_spins_bosons_and_spin_orbit_coupling() {
    // Kondo dimer: the exchange between a local spin and the electron on its site is the
    // unperturbed part, off-diagonal in the occupation basis of both.
    let kondo = CompileSession::from_source(
        "kondo.weyl",
        include_str!("../../../examples/kondo_dimer_sw.weyl").to_string(),
    )
    .run_pipeline()
    .expect("the Kondo dimer expands");
    assert!(passes_the_spectrum_oracle(&kondo), "{:?}", kondo.verdicts);
    assert_eq!(kondo.effective[0].modes().len(), 4);
    assert_eq!(kondo.effective[0].spins().len(), 2);

    let spin_orbit = CompileSession::from_source(
        "spin_orbit.weyl",
        include_str!("../../../examples/spin_orbit_dimer_sw.weyl").to_string(),
    )
    .run_pipeline()
    .expect("the spin-orbit dimer expands");
    assert!(
        passes_the_spectrum_oracle(&spin_orbit),
        "{:?}",
        spin_orbit.verdicts
    );
    assert_eq!(spin_orbit.effective[0].modes().len(), 8);

    // Holstein dimer, exactly solvable site by site (Lang–Firsov): the shift −g²N²/ω of
    // a site with N electrons is the polaron shift −g²/ω per electron and the attraction
    // −2g²/ω of a pair, and the hopping between phonon vacua is −t·exp(−g²/ω²).
    let holstein = CompileSession::from_source(
        "holstein.weyl",
        include_str!("../../../examples/holstein_dimer_sw.weyl").to_string(),
    )
    .run_pipeline()
    .expect("the Holstein dimer expands");
    assert!(
        passes_the_spectrum_oracle(&holstein),
        "{:?}",
        holstein.verdicts
    );
    let effective = holstein.effective[0].numeric().unwrap();
    assert_eq!(effective.vars, ["t", "g"]);
    let (up1, down1, up2) = (
        mode(&effective.modes, "c↑_1"),
        mode(&effective.modes, "c↓_1"),
        mode(&effective.modes, "c↑_2"),
    );
    let coefficient = |exponent: [u8; 2], create: &[u32], annihilate: &[u32]| {
        effective
            .terms
            .iter()
            .filter(|(e, _)| e == &exponent)
            .flat_map(|(_, terms)| terms)
            .find(|t| t.create == create && t.annihilate == annihilate && t.bose.is_empty())
            .map(|t| {
                assert!(t.coeff.im.is_zero());
                t.coeff.re.clone()
            })
            .unwrap_or_else(Rational::zero)
    };
    assert_eq!(coefficient([0, 2], &[up1], &[up1]), Rational::from_i64(-1));
    assert_eq!(
        coefficient([0, 2], &[up1, down1], &[up1, down1]),
        Rational::from_i64(2),
        "c↑†c↓†c↑c↓ = −n↑n↓"
    );
    assert_eq!(coefficient([1, 0], &[up1], &[up2]), Rational::from_i64(-1));
    assert_eq!(coefficient([1, 2], &[up1], &[up2]), Rational::from_i64(1));
    assert_eq!(coefficient([0, 1], &[up1], &[up1]), Rational::zero());
}

#[test]
fn an_index_named_i_used_as_a_factor_is_pointed_out() {
    let source = include_str!("../../../examples/kondo_dimer_sw.weyl").replace('j', "i");
    let diagnostics = CompileSession::from_source("kondo.weyl", source)
        .run_pipeline()
        .expect_err("with the index named `i` the exchange is not Hermitian");
    assert!(
        diagnostics.iter().any(|d| d.code == DiagCode::E0301
            && d.help
                .iter()
                .any(|h| h.contains("is the summation index, not the imaginary unit"))),
        "{diagnostics:?}"
    );
}

const ISING_WEIGHT: &str = "model  Transverse-field Ising chain: one-particle weight

units  h = 1
given  Λ : periodic chain of L sites
given  σ : spin-1/2 on vertices(Λ)
given  h : energy
given  J : small parameter

define H₀ ≔ − h Σ_i σᶻ_i
define V  ≔ − J Σ_i σˣ_i σˣ_{i+1}
define H  ≔ H₀ + V
define M  ≔ Σ_i σˣ_i

expand H_eff ≔ SW of H around H₀ to total order 6 in (J)

define I(k) ≔ one-particle weight of M in H_eff
define I₀   ≔ I(0)
define Iπ   ≔ I(π)
";

/// The one-particle weight of `σˣ` in the transverse-field Ising chain is
/// `(1 − λ²)^{1/4} / √(1 + λ² − 2λ cos k)` with `λ = J/h` (Hamer, Oitmaa and Zheng,
/// Phys. Rev. B 74, 174428). With `1/√(1 + λ² − 2λ cos k) = Σ_n λⁿ P_n(cos k)` and
/// `P_n(cos k) = Σ_j a_j a_{n−j} e^{i(n−2j)k}`, `a_j = C(2j, j)/4^j`, the coefficient of
/// `e^{imk}` at order `n` is `Σ_i b_i a_{(n−2i−m)/2} a_{(n−2i+m)/2}`, where
/// `(1 − λ²)^{1/4} = Σ_i b_i λ^{2i}`.
#[test]
fn the_ising_chain_reproduces_the_exact_one_particle_weight() {
    let q = |n: i64, d: i64| Rational::new_i64(n, d).unwrap();
    let order = 6usize;
    let mut a = vec![q(1, 1)];
    let mut b = vec![q(1, 1)];
    for j in 1..=order as i64 {
        a.push(&a[j as usize - 1] * &q(2 * j - 1, 2 * j));
        b.push(&b[j as usize - 1] * &q(4 * j - 5, 4 * j));
    }
    let exact = |m: usize| -> Vec<Rational> {
        (0..=order)
            .map(|n| {
                let mut total = q(0, 1);
                for (i, b_i) in b.iter().enumerate() {
                    if n >= 2 * i + m && (n - 2 * i - m).is_multiple_of(2) {
                        let low = (n - 2 * i - m) / 2;
                        total = &total + &(&(b_i * &a[low]) * &a[low + m]);
                    }
                }
                total
            })
            .collect()
    };
    let report = CompileSession::from_source("ising.weyl", ISING_WEIGHT.to_string())
        .run_pipeline()
        .expect("the Ising chain expands");
    let mut at_zero = vec![q(0, 1); order + 1];
    let mut at_pi = vec![q(0, 1); order + 1];
    for m in 0..=order {
        let expected = exact(m);
        assert_eq!(series(&report, &format!("I.w[{m}]")), expected, "w[{m}]");
        let directions = q(if m == 0 { 1 } else { 2 }, 1);
        let sign = q(if m % 2 == 0 { 1 } else { -1 }, 1);
        for (n, c) in expected.iter().enumerate() {
            at_zero[n] = &at_zero[n] + &(c * &directions);
            at_pi[n] = &at_pi[n] + &(&(c * &directions) * &sign);
        }
    }
    assert_eq!(series(&report, "I₀"), at_zero);
    assert_eq!(series(&report, "Iπ"), at_pi);
    assert_eq!(at_zero[4], q(21, 32));
}

#[test]
fn the_alternating_chain_weighs_the_triplet_and_not_the_total_spin() {
    // The staggered spin of a dimer excites its triplet with amplitude 1, and to first
    // order `I(k) = 1 + (λ/2) cos k`; the total spin commutes with `H` and excites nothing.
    let source = format!(
        "{}\ndefine A ≔ (1/2) Σ_i (σᶻ_i − τᶻ_i)\ndefine B ≔ (1/2) Σ_i (σᶻ_i + τᶻ_i)\ndefine I(k) ≔ one-particle weight of A in H_eff\ndefine N(k) ≔ one-particle weight of B in H_eff\n",
        ALTERNATING
            .replace("total order 3", "total order 2")
            .replace("compare H_eff with exact spectrum", "")
    );
    let report = CompileSession::from_source("alternating.weyl", source)
        .run_pipeline()
        .expect("the alternating chain expands");
    let q = |n: i64, d: i64| Rational::new_i64(n, d).unwrap();
    assert_eq!(series(&report, "I.w[0]"), [q(1, 1), q(0, 1), q(-5, 16)]);
    assert_eq!(series(&report, "I.w[1]"), [q(0, 1), q(1, 4), q(-1, 16)]);
    assert_eq!(series(&report, "I.w[2]"), [q(0, 1), q(0, 1), q(3, 32)]);
    assert_eq!(series(&report, "N.w[0]"), [q(0, 1), q(0, 1), q(0, 1)]);
    assert!(report.series.iter().all(|s| s.name != "N.w[1]"));
}

#[test]
fn the_cross_weights_of_the_two_spins_of_a_dimer_compose_the_staggered_and_total_weights() {
    // With `X` the weight of `Sσ` with `Sτ`, `P` and `Q` those of each spin: the staggered
    // spin weighs `P + Q − X(Δ) − X(−Δ)`, the total spin `P + Q + X(Δ) + X(−Δ) = 0`, and
    // exchanging the two observables reflects the displacement.
    let source = format!(
        "{}\ndefine A ≔ (1/2) Σ_i (σᶻ_i − τᶻ_i)\ndefine Sσ ≔ (1/2) Σ_i σᶻ_i\ndefine Sτ ≔ (1/2) Σ_i τᶻ_i\ndefine I(k) ≔ one-particle weight of A in H_eff\ndefine P(k) ≔ one-particle weight of Sσ in H_eff\ndefine Q(k) ≔ one-particle weight of Sτ in H_eff\ndefine X(k) ≔ one-particle weight of Sσ with Sτ in H_eff\ndefine Y(k) ≔ one-particle weight of Sτ with Sσ in H_eff\ndefine X₀ ≔ X(0)\ndefine Xπ ≔ X(π)\n",
        ALTERNATING
            .replace("total order 3", "total order 2")
            .replace("compare H_eff with exact spectrum", "")
    );
    let report = CompileSession::from_source("alternating.weyl", source)
        .run_pipeline()
        .expect("the alternating chain expands");
    let q = |n: i64, d: i64| Rational::new_i64(n, d).unwrap();
    let get = |name: String| {
        if report.series.iter().any(|s| s.name == name) {
            series(&report, &name).to_vec()
        } else {
            vec![q(0, 1); 3]
        }
    };
    assert_eq!(get("X.w[0]".into()), [q(-1, 4), q(0, 1), q(5, 64)]);
    assert_eq!(get("X.w[1]".into()), [q(0, 1), q(-1, 16), q(3, 64)]);
    assert_eq!(get("X.w[-1]".into()), [q(0, 1), q(-1, 16), q(-1, 64)]);
    assert_eq!(get("X₀".into()), [q(-1, 4), q(-1, 8), q(1, 16)]);
    assert_eq!(get("Xπ".into()), [q(-1, 4), q(1, 8), q(0, 1)]);
    for delta in -2i32..=2 {
        let forward = get(format!("X.w[{delta}]"));
        let backward = get(format!("X.w[{}]", -delta));
        assert_eq!(get(format!("Y.w[{}]", -delta)), forward, "Δ = {delta}");
        let own: Vec<Rational> = get(format!("P.w[{}]", delta.abs()))
            .iter()
            .zip(get(format!("Q.w[{}]", delta.abs())))
            .map(|(p, q)| p + &q)
            .collect();
        let cross: Vec<Rational> = forward.iter().zip(&backward).map(|(a, b)| a + b).collect();
        let staggered: Vec<Rational> = own.iter().zip(&cross).map(|(a, b)| a - b).collect();
        let total: Vec<Rational> = own.iter().zip(&cross).map(|(a, b)| a + b).collect();
        assert_eq!(
            get(format!("I.w[{}]", delta.abs())),
            staggered,
            "Δ = {delta}"
        );
        assert_eq!(total, vec![q(0, 1); 3], "Δ = {delta}");
    }
}

#[test]
fn a_twist_of_the_coupling_turns_the_amplitudes_and_the_weights_by_a_phase() {
    // A field leaves one state of the triplet lowest. Turning cell `j` by `jπ/2` about the
    // field takes the transverse exchange between the cells to the antisymmetric one, so
    // the hopping amplitudes and the weights of a transverse spin of the two chains
    // differ by `i^Δ`, and the weight at `k` is that of the other chain at `k − π/2`.
    let chain = |coupling: &str| {
        let source = format!(
            "model Twisted chain\nunits J = 1\ngiven Λ : periodic chain of L sites\ngiven σ, τ : spin-1/2 on vertices(Λ)\ngiven J : energy\ngiven λ : small parameter\ndefine H₀ ≔ (J/4) Σ_j (σˣ_j τˣ_j + σʸ_j τʸ_j + σᶻ_j τᶻ_j) + (J/8) Σ_j (σᶻ_j + τᶻ_j)\ndefine V ≔ (λ/4) Σ_j ({coupling})\ndefine H ≔ H₀ + V\ndefine B ≔ (1/2) Σ_j σˣ_j\nexpand H_eff ≔ SW of H around H₀ to total order 3 in (λ)\ndefine ω(k) ≔ one-particle dispersion of H_eff\ndefine P(k) ≔ one-particle weight of B in H_eff\ndefine P₀ ≔ P(0)\ndefine Pπ ≔ P(π)\n"
        );
        CompileSession::from_source("twisted.weyl", source)
            .run_pipeline()
            .expect("the chain expands")
    };
    let straight = chain("τˣ_j σˣ_{j+1} + τʸ_j σʸ_{j+1}");
    let twisted = chain("τˣ_j σʸ_{j+1} − τʸ_j σˣ_{j+1}");
    let q = |n: i64, d: i64| Rational::new_i64(n, d).unwrap();
    let get = |report: &weylc::PipelineReport, name: String| {
        if report.series.iter().any(|s| s.name == name) {
            series(report, &name).to_vec()
        } else {
            vec![q(0, 1); 4]
        }
    };
    let negated = |v: Vec<Rational>| v.iter().map(|c| -c.clone()).collect::<Vec<_>>();
    assert!(straight.series.iter().all(|s| !s.name.ends_with(".im")));
    assert_eq!(
        get(&straight, "ω.t[1]".into()),
        [q(0, 1), q(-1, 4), q(0, 1), q(3, 256)]
    );
    assert_eq!(
        get(&straight, "P.w[1]".into()),
        [q(0, 1), q(1, 32), q(0, 1), q(-1, 3072)]
    );
    for quantity in ["ω.t", "P.w"] {
        for delta in 0..=3 {
            let reference = get(&straight, format!("{quantity}[{delta}]"));
            let (re, im) = match delta % 4 {
                0 => (reference, vec![q(0, 1); 4]),
                1 => (vec![q(0, 1); 4], reference),
                2 => (negated(reference), vec![q(0, 1); 4]),
                _ => (vec![q(0, 1); 4], negated(reference)),
            };
            assert_eq!(
                get(&twisted, format!("{quantity}[{delta}]")),
                re,
                "Re {quantity}[{delta}]"
            );
            assert_eq!(
                get(&twisted, format!("{quantity}[{delta}].im")),
                im,
                "Im {quantity}[{delta}]"
            );
        }
    }
    let quarter = [q(1, 8), q(0, 1), q(-11, 256), q(0, 1)];
    assert_eq!(get(&twisted, "P₀".into()), quarter);
    assert_eq!(get(&twisted, "Pπ".into()), quarter);
    assert!(twisted.series.iter().all(|s| s.name != "P₀.im"));
}

#[test]
fn a_one_particle_weight_is_refused_where_it_is_not_defined() {
    let refused = |source: String, needle: &str| {
        let diagnostics = CompileSession::from_source("weight.weyl", source)
            .run_pipeline()
            .expect_err("the weight is refused");
        assert!(
            diagnostics
                .iter()
                .any(|d| d.code == DiagCode::E0412 && d.message.contains(needle)),
            "{needle}: {diagnostics:?}"
        );
    };
    refused(
        ISING_WEIGHT.replace("of M in H_eff", "of M in H"),
        "`H` is not one",
    );
    refused(
        ISING_WEIGHT.replace("of M in H_eff", "of Q in H_eff"),
        "`Q` is not a defined operator",
    );
    refused(
        ISING_WEIGHT.replace("periodic chain of L sites", "open chain of 2 sites"),
        "expanded on a finite cluster",
    );
    refused(
        ISING_WEIGHT.replace("define M  ≔ Σ_i σˣ_i", "define M  ≔ σˣ_1"),
        "the observable `M` is not invariant under the translations",
    );
}

/// Bond observables whose local part spans multiple `H₀` units (e.g. `σˣ_i σᶻ_{i+1}` and
/// `σˣ_i σˣ_{i+1}`) are carried into the effective frame via anchored clusters (including
/// disconnected `V`-components touching the bond) and agree with exact finite-ring SW.
#[test]
fn bond_operator_observable_weights_match_exact_ring() {
    use weyl_canonical::OperatorAlgebra as _;
    let q = |n, d| Rational::new_i64(n, d).unwrap();
    // Even-parity bond observable σˣ_i σˣ_{i+1} has identically zero one-particle weight.
    let even_src = ISING_WEIGHT
        .replace("to total order 6 in (J)", "to total order 3 in (J)")
        .replace("define M  ≔ Σ_i σˣ_i", "define M  ≔ Σ_i σˣ_i σˣ_{i+1}");
    let even = CompileSession::from_source("bond-even.weyl", even_src)
        .run_pipeline()
        .unwrap();
    for s in even.series.iter().filter(|s| s.name.starts_with("I")) {
        let weyl_tir::TirKernel::SeriesTable { coeffs, .. } = &s.kernel else {
            panic!()
        };
        assert!(
            coeffs.iter().all(Rational::is_zero),
            "even bond observable must have zero one-particle weight: {}: {:?}",
            s.name,
            coeffs
        );
    }

    // Odd-parity bond observable M = Σ_i σˣ_i σᶻ_{i+1} through order 3:
    // At O(J^0), σˣ_i σᶻ_{i+1} |0⟩ = |i⟩ (same as σˣ_i), so I(0) = I(π) = 1.
    // Compare exact linked-cluster I.w[Δ] against direct SW on a periodic 8-site ring.
    let odd_src = ISING_WEIGHT
        .replace("to total order 6 in (J)", "to total order 3 in (J)")
        .replace("define M  ≔ Σ_i σˣ_i", "define M  ≔ Σ_i σˣ_i σᶻ_{i+1}");
    let odd = CompileSession::from_source("bond-odd.weyl", odd_src)
        .run_pipeline()
        .unwrap();
    let get = |name: &str| -> Vec<Rational> {
        odd.series
            .iter()
            .find(|s| s.name == name)
            .map(|s| match &s.kernel {
                weyl_tir::TirKernel::SeriesTable { coeffs, .. } => coeffs.clone(),
                _ => panic!("{name}"),
            })
            .unwrap_or_else(|| vec![q(0, 1); 4])
    };
    assert_eq!(get("I.w[0]")[0], q(1, 1));

    // Direct 8-site periodic ring check using weyl-series::sw directly.
    let n = 8usize;
    let mut h0 = weyl_canonical::PauliPoly::zero();
    let mut v = weyl_canonical::PauliPoly::zero();
    for i in 0..n {
        h0 += weyl_canonical::PauliPoly::monomial(
            weyl_canonical::PauliWord::single(i as u32, weyl_canonical::PauliAxis::Z),
            weyl_canonical::CRational::from_i64(-1),
        );
        let (_, xx) = weyl_canonical::PauliWord::from_factors([
            (i as u32, weyl_canonical::PauliAxis::X),
            (((i + 1) % n) as u32, weyl_canonical::PauliAxis::X),
        ]);
        v += weyl_canonical::PauliPoly::monomial(xx, weyl_canonical::CRational::from_i64(-1));
    }
    let problem = weyl_series::sw::SwProblem {
        h0,
        perturbations: vec![(smol_str::SmolStr::new("J"), v.clone())],
        higher: Vec::new(),
    };
    let opts = weyl_series::sw::SwOptions {
        order: 3,
        ..weyl_series::sw::SwOptions::default()
    };
    let sw_ring = weyl_series::sw::schrieffer_wolff(&problem, &opts).unwrap();
    let (_, m0_word) = weyl_canonical::PauliWord::from_factors([
        (0u32, weyl_canonical::PauliAxis::X),
        (1u32, weyl_canonical::PauliAxis::Z),
    ]);
    let m0 = weyl_canonical::PauliPoly::monomial(m0_word, weyl_canonical::CRational::one());
    // Compute e^S m0 e^{-S} on the ring using BCH through order 3.
    let mut ad = vec![std::collections::BTreeMap::<u32, weyl_canonical::PauliPoly>::new(); 4];
    ad[0].insert(0, m0);
    let mut dressed = std::collections::BTreeMap::<u32, weyl_canonical::PauliPoly>::new();
    dressed.insert(0, ad[0][&0].clone());
    let inv_facts = [q(1, 1), q(1, 1), q(1, 2), q(1, 6)];
    for deg in 1..=3u32 {
        for k in 1..=deg as usize {
            let mut acc = weyl_canonical::PauliPoly::zero();
            for s_deg in 1..=deg {
                if let Some(s_op) = sw_ring.generator.get(&vec![s_deg as u8])
                    && let Some(prev) = ad[k - 1].get(&(deg - s_deg))
                {
                    acc += s_op.commutator(prev);
                }
            }
            if !acc.is_zero() {
                *dressed
                    .entry(deg)
                    .or_insert_with(weyl_canonical::PauliPoly::zero) +=
                    acc.scale(&weyl_canonical::CRational::real(inv_facts[k].clone()));
                ad[k].insert(deg, acc);
            }
        }
    }
    // Extract exact one-particle amplitude A_ring(r) = ⟨r| dressed(m0) |0⟩ where |0⟩ = |↑…↑⟩
    // and |r⟩ = σˣ_r |0⟩: a Pauli word contributes iff its X/Y support is exactly {r}.
    let mut amp = vec![vec![weyl_canonical::CRational::zero(); 4]; n];
    for (deg, poly) in &dressed {
        for (word, coeff) in poly.terms() {
            let mut flipped = None;
            let mut valid = true;
            let mut phase = weyl_canonical::CRational::one();
            for (site, axis) in word.entries() {
                match axis {
                    weyl_canonical::PauliAxis::Z => {}
                    weyl_canonical::PauliAxis::X => {
                        if flipped.is_some() {
                            valid = false;
                            break;
                        }
                        flipped = Some(site as usize);
                    }
                    weyl_canonical::PauliAxis::Y => {
                        if flipped.is_some() {
                            valid = false;
                            break;
                        }
                        flipped = Some(site as usize);
                        // Y |↑⟩ = i |↓⟩
                        phase = &phase * &weyl_canonical::CRational::i();
                    }
                }
            }
            if valid && let Some(r) = flipped {
                amp[r][*deg as usize] = &amp[r][*deg as usize] + &(coeff * &phase);
            }
        }
    }
    // Exact w_Δ = Σ_r A(r)* A((r + Δ) mod n)
    for delta in 0..=3usize {
        let mut expected = vec![q(0, 1); 4];
        for r in 0..n {
            let r2 = (r + delta) % n;
            for a in 0..=3 {
                for b in 0..=(3 - a) {
                    let prod = &amp[r][a].conj() * &amp[r2][b];
                    expected[a + b] = &expected[a + b] + &prod.re;
                }
            }
        }
        assert_eq!(
            get(&format!("I.w[{delta}]")),
            expected,
            "bond observable I.w[{delta}] mismatch vs exact 8-site ring SW"
        );
    }
}

#[test]
fn declared_chain_uses_only_physical_levels() {
    let q = |n, d| Rational::new_i64(n, d).unwrap();
    for (a, b, c, v, energy, gap) in [
        ("1", 2, 4, "Tˣ_i", q(-1, 1), Some((1, 2))),
        ("1", 2, 4, "Tˣ_i Tˣ_{i+1}", q(-1, 2), None),
        ("−1", 1, 2, "Tˣ_i", q(-1, 2), Some((2, 1))),
    ] {
        let source = format!("given Λ : periodic chain of L sites
given T : space basis (a,b,c) roots 4 statistics 1 grades (0,0,0) generators (z ((1,1,{a}),(2,2,{b}),(3,3,{c})) adjoint z, x ((1,2,1),(2,1,1)) adjoint x) on vertices(Λ)
given g : small parameter
define H₀ ≔ Σ_i Tᶻ_i
define V ≔ g Σ_i {v}
define H ≔ H₀ + V
expand H_eff ≔ SW of H around H₀ to total order 2 in (g)
define e₀ ≔ ⟨vac| H_eff |vac⟩ / L
define ω(k) ≔ one-particle dispersion of H_eff
define Δ ≔ ω(0)
compare H_eff with exact spectrum
");
        let report = CompileSession::from_source("chain.weyl", source)
            .run_pipeline()
            .unwrap();
        assert_eq!(
            series(&report, "e₀"),
            [q(if a == "1" { 1 } else { -1 }, 1), q(0, 1), energy]
        );
        let g = 1e-3;
        let pair = gap.is_none();
        if !pair {
            let sectors = report
                .telemetry
                .iter()
                .filter_map(|r| r.oracle.as_ref())
                .find(|o| o.kind == "sw_spectrum")
                .unwrap()
                .sectors
                .as_ref()
                .unwrap();
            let states: u64 = sectors["block_coverage"]
                .as_array()
                .unwrap()
                .iter()
                .map(|b| b["dimension"].as_u64().unwrap())
                .sum();
            assert_eq!(states, 3);
        }
        let mut matrix = vec![vec![0.0; 81]; 81];
        let levels = [
            if a == "1" { 1.0 } else { -1.0 },
            f64::from(b),
            f64::from(c),
        ];
        for (state, row) in matrix.iter_mut().enumerate() {
            for i in 0..4 {
                let place = 3usize.pow(i);
                let next = 3usize.pow((i + 1) % 4);
                let digit = state / place % 3;
                row[state] += levels[digit];
                if digit == 2 || (pair && state / next % 3 == 2) {
                    continue;
                }
                let mut image = state - digit * place + (1 - digit) * place;
                if pair {
                    let other = state / next % 3;
                    image = image - other * next + (1 - other) * next;
                }
                row[image] += g;
            }
        }
        let (spectrum, _, _) = weyl_oracle::ed::jacobi(matrix).unwrap();
        let evaluate = |name| {
            series(&report, name)
                .iter()
                .rev()
                .fold(0.0, |s, c| s * g + c.to_f64())
        };
        assert!((spectrum[0] / 4.0 - evaluate("e₀")).abs() < 1e-10);
        if let Some((e, x)) = gap {
            assert!((spectrum[1] - spectrum[0] - evaluate("Δ")).abs() < 1e-10);
            assert_eq!(series(&report, "Δ"), [q(e, 1), q(0, 1), q(x, 1)]);
        }
        assert!(
            report
                .verdicts
                .iter()
                .any(|(n, v)| n == "oracle.sw_spectrum" && matches!(v, Verdict::Pass)),
            "{:?}",
            report.verdicts
        );
    }
}

#[test]
fn declared_and_native_chain_series_agree() {
    let solve = |field: &str| {
        let src = format!(
            "given Λ : periodic chain of L sites
given T : {field} on vertices(Λ)
given g : small parameter
define H₀ ≔ − Σ_i Tᶻ_i
define H ≔ H₀ + g Σ_i Tˣ_i Tˣ_{{i+1}}
expand K ≔ SW of H around H₀ to O(g⁵)
define e₀ ≔ ⟨vac| K |vac⟩ / L
define ω(k) ≔ one-particle dispersion of K
define Δ ≔ ω(0)
"
        );
        let r = CompileSession::from_source("chain.weyl", src)
            .run_pipeline()
            .unwrap();
        (series(&r, "e₀").to_vec(), series(&r, "Δ").to_vec())
    };
    let matrix = solve(
        "space basis (up,down) roots 4 statistics 1 grades (0,0) generators (z ((1,1,1),(2,2,−1)) adjoint z, x ((1,2,1),(2,1,1)) adjoint x)",
    );
    assert_eq!(matrix, solve("qubit"));
    assert_eq!(matrix.0[4], Rational::new_i64(-1, 64).unwrap());
}

#[test]
fn truncated_boson_bose_hubbard_dimer_sw_passes_oracle_and_records_cutoff_in_error_tag() {
    // Untruncated Bose-Hubbard dimer is rejected with E0412 (unbounded energy transfer).
    // Declaring `with max occupation 2` bounds the Fock space to |0⟩,|1⟩,|2⟩ per site,
    // closes the exact rational SW Krylov recursion, passes the exact manifold spectrum
    // oracle, and records `BosonTruncation(a ≤ 2)` in both static error type and ErrorBudget.
    let src = "
units  U = 1
given  Λ : open chain of 2 sites
given  a : boson on vertices(Λ) with max occupation 2
given  U : energy
given  t : small parameter
define H₀ ≔ (U / 2) Σ_i a†_i a†_i a_i a_i
define V  ≔ − t (a†_1 a_2 + a†_2 a_1)
define H  ≔ H₀ + V
expand H_eff ≔ SW of H around H₀ to O(t³)
compare H_eff with exact spectrum
";
    let session = CompileSession::from_source("bose-hubbard-trunc.weyl", src);
    let report = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    assert_eq!(report.status(), "completed");
    assert_eq!(report.verification(), "pass", "{:?}", report.verdicts);
    let ty = &report.hir.types.named_types["H_eff"];
    assert!(
        ty.err.epi.sources.iter().any(|s| matches!(
            s,
            weyl_types::EpiSource::BosonTruncation { field, max_occupation: 2 } if field == "a"
        )),
        "expected BosonTruncation in static error tag: {:?}",
        ty.err
    );
    let budget = report
        .budget
        .iter()
        .find(|b| b.targets.iter().any(|t| t == "H_eff"))
        .expect("budget for H_eff");
    assert!(
        budget.entries.iter().any(|e| {
            e.source == weyl_types::BudgetSource::Truncation
                && e.detail.contains("boson occupation truncation a ≤ 2")
        }),
        "expected boson truncation in ErrorBudget: {:?}",
        budget.entries
    );
}

#[test]
fn structure_factor_syntax_matches_weights_and_composes_multi_observable_pairs() {
    let example = include_str!("../../../examples/sw_dispersion_symmetry.weyl");
    let session = CompileSession::from_source("sw_dispersion_symmetry.weyl", example);
    let report = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    assert_eq!(report.status(), "completed");
    let s0 = series(&report, "S0");
    let spi = series(&report, "Spi");
    // Transverse-field Ising chain σˣ structure factor: S(0) = 1 + J + J²/2 + ..., S(π) = 1 - J + J²/2 - ...
    assert_eq!(s0[0], Rational::from_i64(1));
    assert_eq!(s0[1], Rational::from_i64(1));
    assert_eq!(spi[0], Rational::from_i64(1));
    assert_eq!(spi[1], Rational::from_i64(-1));

    // Multi-observable structure factor S(q) = Σ_{α,β} w_{α,β}(q) for (σˣ, σˣ) equals 4 * w_{σˣ,σˣ}(q).
    let multi = format!(
        "{example}\n\
define S2(q) ≔ structure factor of (M, M) in H_eff
define S2_0  ≔ S2(0)
"
    );
    let rep2 = CompileSession::from_source("sf-multi.weyl", &multi)
        .run_pipeline()
        .unwrap();
    let s2_0 = series(&rep2, "S2_0");
    for k in 0..=4 {
        assert_eq!(s2_0[k], &Rational::from_i64(4) * &s0[k], "order {k}");
    }
}

const KANAMORI: &str = include_str!("../../../examples/kanamori_dimer_sw.weyl");

#[test]
fn kanamori_triplet_exchange_through_fourth_order() {
    use weylc::sw_exchange::Exchange;
    let report = CompileSession::from_source("kanamori.weyl", KANAMORI)
        .run_pipeline()
        .expect("Kanamori SW and exact coefficient claims");
    assert!(
        report
            .verdicts
            .iter()
            .any(|(name, v)| name == "oracle.sw_spectrum" && matches!(v, Verdict::Pass))
    );
    assert_eq!(report.observables["C0"], Rational::from_i64(2));
    assert_eq!(report.observables["B20"], Rational::zero());
    let Exchange::Resolved { terms, .. } = &report.spin_exchange["H_eff"] else {
        panic!("missing product of local triplets");
    };
    assert_eq!(terms.len(), 5);
    for (power, expected, denominator) in [
        ([2, 0], [-1, 1, 0], 5),
        ([0, 2], [-1, 1, 0], 5),
        ([4, 0], [-31, 12, 19], 500),
        ([0, 4], [-31, 12, 19], 500),
        ([2, 2], [106, -42, -64], 375),
    ] {
        let c = terms.iter().find(|c| c.exponent == power).unwrap();
        assert_eq!(
            [
                c.constant.clone(),
                c.bilinear.clone(),
                c.biquadratic.clone()
            ],
            expected.map(|n| Rational::new_i64(n, denominator).unwrap())
        );
    }
}

#[test]
fn triplet_queries_require_complete_doublets_and_in_range_powers() {
    for bad in [
        KANAMORI.replace("a↓, b↑, b↓)", "a↓, b↑)"),
        KANAMORI.replace("a↓, b↑, b↓)", "a↓, b↑, a↓)"),
        KANAMORI.replace("H_eff, 2, 2", "H_eff, 3, 2"),
        KANAMORI.replace("H_eff, 2, 2", "H_eff, 2"),
    ] {
        assert!(!codes(&bad).is_empty());
    }
}
const SPIN_CHAIN: &str = include_str!("../../../examples/spin_manifold_sw.weyl");
const SPIN_ORBITAL: &str = include_str!("../../../examples/spin_orbital_manifold.weyl");
const SPIN_SYMBOLIC: &str = include_str!("../../../examples/spin_symbolic_sw.weyl");
const HUND_SYMBOLIC: &str = include_str!("../../../examples/kanamori_symbolic_sw.weyl");

#[test]
fn spin_manifold_preserves_multiplicity_metric_and_moments() {
    let r = CompileSession::from_source("chain.weyl", SPIN_CHAIN)
        .run_pipeline()
        .unwrap();
    let m = &r.spin_manifolds["M"];
    assert_eq!((m.dimension, m.invariant_dimension), (8, 5));
    assert_eq!(m.basis[&1].len(), 2);
    assert_eq!(m.basis[&3].len(), 1);
    assert!(!m.error.trunc.is_exact());
    assert_eq!(r.observables["T2"], Rational::from_i64(-16));
    assert_eq!(r.observables["T4"], Rational::from_i64(80));
    let entry = |i, j| m.entry(1, i, j, &[2]).unwrap().eval(&[]).unwrap().re;
    assert!(!entry(0, 1).is_zero());
    assert_eq!(
        &m.metric[&1][0] * &entry(0, 1),
        &m.metric[&1][1] * &entry(1, 0)
    );
    assert!(m.entry(1, 0, 2, &[2]).is_err());
    assert!(m.moment(1, &[5]).is_err());
    assert!(m.dot(1, &[2]).is_err());
    assert_eq!(
        serde_json::to_value(&r).unwrap()["spin_manifolds"]["M"]["basis"]["1"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
}

#[test]
fn spin_manifold_keeps_orbitals_and_rejects_false_triplet_projection() {
    let r = CompileSession::from_source("orbitals.weyl", SPIN_ORBITAL)
        .run_pipeline()
        .unwrap();
    let m = &r.spin_manifolds["M"];
    assert_eq!((m.dimension, m.invariant_dimension), (8, 16));
    assert_eq!(r.observables["mixing"], Rational::from_i64(-1));
    assert_eq!(r.observables["T2"], Rational::from_i64(8));
    assert!(m.dot(1, &[1]).is_err());
    let bad = format!("{SPIN_ORBITAL}\ndefine bad ≔ spin_dot(M, 1, 1)\n");
    let d = CompileSession::from_source("bad.weyl", &bad)
        .run_pipeline()
        .unwrap_err();
    assert!(
        d.iter()
            .any(|d| d.message.contains("not an independent coupling")),
        "{d:?}"
    );
}

#[test]
fn spin_manifold_symbolic_claims_are_identities_not_samples() {
    let r = CompileSession::from_source("symbolic.weyl", SPIN_SYMBOLIC)
        .run_pipeline()
        .unwrap();
    let m = &r.spin_manifolds["M"];
    assert_eq!((m.dimension, m.invariant_dimension), (4, 2));
    assert_eq!(m.reference, [Rational::from_i64(3)]);
    assert_eq!(m.gaps.len(), 1);
    let t = &r.symbolic_observables["T4"].data;
    assert!(t.eval(&[Rational::zero()]).is_none());
    assert_eq!(
        t.eval(&[Rational::from_i64(2)]).unwrap().re,
        Rational::from_i64(4)
    );
    let bad = SPIN_SYMBOLIC.replace("J2 = 4/U", "J2 = 4/3");
    let d = CompileSession::from_source("sample.weyl", &bad)
        .run_pipeline()
        .unwrap_err();
    assert!(d.iter().any(|d| d.code == DiagCode::E0341), "{d:?}");
    let pole = SPIN_SYMBOLIC.replace("2, U, 3", "2, U, 0");
    let d = CompileSession::from_source("pole.weyl", &pole)
        .run_pipeline()
        .unwrap_err();
    assert!(
        d.iter()
            .any(|d| d.message.contains("pole") || d.message.contains("crossing")),
        "{d:?}"
    );
}

#[test]
fn spin_manifold_hund_scales_are_bound_by_name() {
    let r = CompileSession::from_source("hund.weyl", HUND_SYMBOLIC)
        .run_pipeline()
        .unwrap();
    let m = &r.spin_manifolds["M"];
    assert_eq!((m.dimension, m.invariant_dimension), (9, 3));
    assert_eq!(
        m.dot(1, &[2, 0]).unwrap().eval(&m.reference).unwrap().re,
        Rational::new_i64(1, 5).unwrap()
    );
    assert_eq!(
        r.symbolic_observables["J20"]
            .data
            .eval(&[Rational::from_i64(2), Rational::from_i64(5)])
            .unwrap()
            .re,
        Rational::new_i64(1, 7).unwrap()
    );
    for bad in ["J, 1, J, 4", "U, 4", "t_a, 1, U, 4"] {
        assert!(!codes(&HUND_SYMBOLIC.replace("J, 1, U, 4", bad)).is_empty());
    }
}

#[test]
fn single_doublet_spin_observables_reject_multi_orbital_models() {
    for extra in [
        "define J ≔ spin_exchange(H_eff, 1, 2, 2)",
        "define chi ≔ spin_chirality(H_eff, 1, 2, 3, 2)",
        "define R ≔ ring_exchange(H_eff, 1, 2, 3, 4, 2)",
        "define E0 ≔ sw_ground_energy(H_eff, 2)",
        "define N1 ≔ a↑†_1 a↑_1\ndefine N1_eff ≔ dress N1 in H_eff\ndefine val ≔ sw_expectation(N1_eff, H_eff, 2)",
        "compare H_eff with exact diagonalization at t = 1/10",
    ] {
        let source = format!("{SPIN_ORBITAL}\n{extra}\n");
        let err = CompileSession::from_source("multi_orbital_bad.weyl", &source)
            .run_pipeline()
            .unwrap_err();
        assert!(
            err.iter()
                .any(|d| d.message.contains("one declared spin doublet")
                    || d.message.contains("one spin doublet")),
            "expected multi-orbital rejection for `{extra}`, got {err:?}"
        );
    }
}

#[test]
fn symbolic_coefficient_exponent_overflow_is_rejected_cleanly() {
    let source = format!("{SPIN_SYMBOLIC}\ndefine A ≔ (((U³²)³²)³²)² J2\n");
    let err = CompileSession::from_source("sym_overflow.weyl", &source)
        .run_pipeline()
        .unwrap_err();
    assert!(
        err.iter()
            .any(|d| d.message.contains("degree exceeds the limit")),
        "{err:?}"
    );
}

#[test]
fn sw_remainder_certificate_stays_uncertified_as_total_under_model_omission() {
    let source = "
given Λ : open chain of 2 sites
given c↑, c↓ : fermion on vertices(Λ)
given U : real
given t : small parameter
given 𝒮 : spin rotations of (c↑, c↓)
given extra : omitted interaction \"next-neighbor\" at scale 1/5 on H_eff
define H₀ ≔ U Σ_i c↑†_i c↑_i c↓†_i c↓_i
define V  ≔ − t Σ_i (c↑†_i c↑_{i+1} + c↑†_{i+1} c↑_i + c↓†_i c↓_{i+1} + c↓†_{i+1} c↓_i)
define H  ≔ H₀ + V
claim H : invariant under 𝒮
expand H_eff ≔ SW of H around H₀ to O(t⁵)
compare H_eff with exact diagonalization at U = 5, t = 1/20
";
    let report = CompileSession::from_source("sw_omitted_cert.weyl", source)
        .run_pipeline()
        .unwrap();
    let spectral = report
        .budget
        .iter()
        .find(|b| b.targets.iter().any(|t| t.contains("H_eff spectrum")))
        .expect("scoped spectral budget");
    assert!(
        spectral.entries.iter().any(|e| {
            e.source == weyl_types::BudgetSource::Truncation
                && e.detail.contains("not Lean-verified")
                && matches!(e.standing, weyl_types::BudgetStanding::Diagnostic(_))
        }),
        "expected retained SW truncation estimate entry: {spectral:?}"
    );
    assert!(
        spectral.entries.iter().any(|e| {
            e.source == weyl_types::BudgetSource::ModelAssumption && e.detail.contains("extra")
        }),
        "expected model omission entry: {spectral:?}"
    );
    assert!(
        spectral.certified.is_none(),
        "total error must not be certified when unbounded model omission applies: {spectral:?}"
    );
}

#[test]
fn duplicate_symbolic_energy_assignment_in_ed_comparison_is_rejected() {
    let source = format!(
        "{SPIN_SYMBOLIC}\ncompare H_eff with exact diagonalization at U = 5, U = 0, t = 1/20\n"
    );
    let err = CompileSession::from_source("dup_ed.weyl", &source)
        .run_pipeline()
        .unwrap_err();
    assert!(
        err.iter()
            .any(|d| d.message.contains("duplicate assignment for `U`")),
        "{err:?}"
    );
}

#[test]
fn spin_manifold_preserves_sw_generator_poles_from_first_order() {
    let base = "
given Λ : open chain of 3 sites
given c↑, c↓ : fermion on vertices(Λ)
given U, Δ : real
given t : small parameter
given 𝒮 : spin rotations of (c↑, c↓)
define H₀ ≔ U (c↑†_1 c↑_1 + c↓†_1 c↓_1) + Δ (c↑†_2 c↑_2 + c↓†_2 c↓_2)
define V  ≔ − t (c↑†_1 c↑_2 + c↑†_2 c↑_1 + c↓†_1 c↓_2 + c↓†_2 c↓_1)
define H  ≔ H₀ + V
claim H : invariant under 𝒮
expand H_eff ≔ SW of H around H₀ to O(t²)
";
    // At (U = 1, Δ = 1), the 1st-order SW generator has a pole 1/(U − Δ) even though H_eff
    // has no t¹ terms; spin_manifold must reject the reference point as lying on an SW pole.
    let at_pole = format!("{base}define M ≔ spin_manifold(H_eff, 1, U, 1, Δ, 1)\n");
    let err = CompileSession::from_source("gen_pole.weyl", &at_pole)
        .run_pipeline()
        .unwrap_err();
    assert!(err.iter().any(|d| d.message.contains("SW pole")), "{err:?}");

    // Off the pole at (U = 2, Δ = 1), spin_manifold succeeds and records U − Δ in `nonzero`.
    let off_pole = format!("{base}define M ≔ spin_manifold(H_eff, 1, U, 2, Δ, 1)\n");
    let report = CompileSession::from_source("gen_pole_ok.weyl", &off_pole)
        .run_pipeline()
        .unwrap();
    let m = &report.spin_manifolds["M"];
    assert!(
        m.nonzero.iter().any(|f| f
            .eval(&[Rational::from_i64(1), Rational::from_i64(1)])
            .is_zero()),
        "expected U − Δ generator pole in manifold domain: {:?}",
        m.nonzero
    );
}

#[test]
fn projected_local_basis_resolves_orbital_and_spin_labels() {
    let source = format!(
        "{SPIN_ORBITAL}
define Xorb ≔ spin_orbital(H_eff, 1, 1, 0, 1)
define Xspin ≔ spin_orbital(H_eff, 1, 0, 1, 1)
define Yorb ≔ spin_orbital(H_eff, 2, 2, 0, 1)
claim Xorb = −1
claim Xspin = 0
claim Yorb = 0
"
    );
    let report = CompileSession::from_source("orbital.weyl", &source)
        .run_pipeline()
        .unwrap();
    assert_eq!(report.observables["Xorb"], Rational::from_i64(-1));
    for bad in ["1, 4, 0", "1, 1, 4", "1, 0, 0", "1, 1, 0, 1, 0, 1"] {
        assert!(!codes(&source.replace("1, 1, 0, 1)", &format!("{bad}, 1)"))).is_empty());
    }
}

#[test]
fn projected_honeycomb_exchange_retains_sublattices_and_translates() {
    let mut source = SQUARE
        .split("define J1_t2")
        .next()
        .unwrap()
        .replace("square lattice", "honeycomb lattice")
        .replace("O(t⁵)", "O(t³)");
    source.push_str(
        "
define Jab ≔ spin_exchange(H_eff, 0, 0, 1, 0, 0, 2, 2)
define Jba ≔ spin_exchange(H_eff, −2, 3, 2, −2, 3, 1, 2)
define Jaa ≔ spin_exchange(H_eff, 0, 0, 1, 0, 1, 1, 2)
define XX ≔ spin_orbital(H_eff, 0, 0, 1, 0, 1, 0, 0, 2, 0, 1, 2)
claim Jab = 4
claim Jba = Jab
claim Jaa = 0
claim XX = 1
",
    );
    let report = CompileSession::from_source("honeycomb.weyl", &source)
        .run_pipeline()
        .unwrap();
    assert_eq!(report.observables["Jab"], Rational::from_i64(4));
    assert!(!codes(&source.replace("0, 0, 2, 2)", "0, 0, 3, 2)")).is_empty());
}

#[test]
fn projected_exchange_reads_h0_at_order_zero() {
    let source = HEISENBERG
        .replace("total order 4", "total order 1")
        .replace(
            "compare H_eff with exact spectrum",
            "define J0 ≔ spin_exchange(H_eff, 1, 2, 0)\nclaim J0 = 1",
        );
    let report = CompileSession::from_source("h0.weyl", &source)
        .run_pipeline()
        .unwrap();
    assert_eq!(report.observables["J0"], Rational::one());
}

#[test]
fn projected_lattice_h0_uses_its_own_mode_layout_and_checks_isotropy_separately() {
    let mut source = ISING_WEIGHT
        .split("define I(k)")
        .next()
        .unwrap()
        .replace("total order 6", "total order 2");
    source.push_str("define Field ≔ spin_orbital(H_eff, −4, 0, 3, 0)\nclaim Field = −1\n");
    let report = CompileSession::from_source("field.weyl", &source)
        .run_pipeline()
        .unwrap();
    assert_eq!(report.observables["Field"], Rational::from_i64(-1));
    source.push_str("define Bond ≔ spin_exchange(H_eff, 0, 1, 0)\n");
    let errors = CompileSession::from_source("anisotropic.weyl", &source)
        .run_pipeline()
        .unwrap_err();
    assert!(
        errors
            .iter()
            .any(|d| d.message.contains("not rotation invariant")),
        "{errors:?}"
    );
}

#[test]
fn projected_coefficients_keep_distinct_monomials_of_the_same_degree() {
    let mut source = DIMERIZED
        .replace("given  λ :", "given  λ, μ :")
        .replace("W  ≔ (λ/4)", "W  ≔ (μ/2)")
        .replace("H  ≔ H₀ + V", "H  ≔ H₀ + V + W")
        .replace("total order 3 in (λ)", "total order 1 in (λ, μ)");
    source.push_str(
        "
define Ja ≔ spin_exchange(H_eff, 2, 3, 1, 0)
define Jb ≔ spin_exchange(H_eff, 2, 3, 0, 1)
define Xa ≔ spin_orbital(H_eff, 2, 0, 1, 3, 0, 1, 1, 0)
define Xb ≔ spin_orbital(H_eff, 2, 0, 1, 3, 0, 1, 0, 1)
claim Ja = 3/8
claim Jb = 3/4
claim Ja = 4 Xa
claim Jb = 4 Xb
",
    );
    let report = CompileSession::from_source("two_parameters.weyl", &source)
        .run_pipeline()
        .unwrap();
    assert_eq!(report.observables["Ja"], Rational::new_i64(3, 8).unwrap());
    assert!(!codes(&source.replace("2, 3, 1, 0)", "2, 3, 1, 1)")).is_empty());
}

#[test]
fn projected_spin_orbit_coupling_keeps_the_basis_without_certifying_a_symmetry() {
    let mut source = SPIN_ORBITAL
        .split("define M")
        .next()
        .unwrap()
        .replace("open chain of 2 sites", "periodic chain of L sites")
        .replace("claim  H : invariant under 𝒮", "")
        .replace("+ a↓†_i b↓_i + b↓†_i a↓_i", "− a↓†_i b↓_i − b↓†_i a↓_i");
    source.push_str("define XZ ≔ spin_orbital(H_eff, 7, 1, 3, 1)\nclaim XZ = −1\n");
    let report = CompileSession::from_source("anisotropic_orbitals.weyl", &source)
        .run_pipeline()
        .unwrap();
    assert_eq!(report.observables["XZ"], Rational::from_i64(-1));
    assert!(report.sir.fermi[0].numeric().unwrap().spin.is_none());
    let no_basis = source.replace("given  𝒮 : spin rotations of (a↑, a↓, b↑, b↓)", "");
    assert!(!codes(&no_basis).is_empty());
}

#[test]
fn symbolic_spin_rotations_check_each_local_density() {
    let src = include_str!("../../../examples/spin_orbital_manifold.weyl")
        .split("expand H_eff")
        .next()
        .unwrap()
        .replace("open chain of 2 sites", "periodic chain of L sites");
    assert!(codes(&src).is_empty(), "{:?}", codes(&src));
    let broken = src.replace(" + a↓†_i b↓_i + b↓†_i a↓_i", "");
    assert!(!codes(&broken).is_empty());
}

#[test]
fn noncommuting_cell_pcut_matches_exact_levels_order_by_order() {
    // X₂ is conserved. In its -1 sector H = -10 - 3 X₁ + (4 + g) Z₁.
    // The two lowest energies are -10 ± sqrt(25 + 8g + g²).
    let src = "given Λ : dimer
given σ : qubit on vertices(Λ)
given g : small parameter
define H₀ ≔ 3 σˣ_1 σˣ_2 + 4 σᶻ_1 + 10 σˣ_2
define H ≔ H₀ + g σᶻ_1
expand K ≔ pCUT of H around H₀ to O(g⁵)
compare K with exact spectrum
";
    let result = CompileSession::from_source("cell.weyl", src)
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{d:?}"));
    assert!(result.hir.operator_pcuts.contains("K"));
    assert_eq!(result.verification(), "pass");
    let effective = result.effective[0].numeric().unwrap();
    // Unnormalized eigenvectors at g = 0 in the |down>, |up> convention.
    let energy = |k, psi: [i64; 4]| {
        let mut e = Rational::zero();
        for (i, a) in psi.iter().enumerate() {
            for (j, b) in psi.iter().enumerate() {
                e = e + spin_half_element(effective, k, i as u32, j as u32)
                    * Rational::new_i64(a * b, 20).unwrap();
            }
        }
        e
    };
    for (k, num, den) in [(1, 4, 5), (2, 9, 250), (3, -18, 3125), (4, 99, 125000)] {
        let shift = Rational::new_i64(num, den).unwrap();
        let ground = energy(k, [3, 1, -3, -1]);
        let excited = energy(k, [1, -3, -1, 3]);
        assert_eq!(ground, -shift.clone());
        assert_eq!(excited - ground, &shift + &shift);
    }
}

#[test]
fn translated_noncommuting_units_support_intercell_transfers() {
    let src = "given Λ : periodic chain of L sites
given σ, τ : qubit on vertices(Λ)
given g : small parameter
define H₀ ≔ Σ_i (3 σˣ_i τˣ_i + 4 σᶻ_i + 10 τˣ_i)
define H ≔ H₀ + g Σ_i σᶻ_i σᶻ_{i+1}
expand K ≔ pCUT of H around H₀ to O(g³)
";
    let run = |s: &str| {
        CompileSession::from_source("rung.weyl", s)
            .run_pipeline()
            .unwrap_or_else(|d| panic!("{d:?}"))
    };
    let pcut = run(src);
    assert!(pcut.hir.operator_pcuts.contains("K"));
    let automatic = src.replace(
        "expand K ≔ pCUT of H around H₀",
        "define K ≔ integrate out H₀ in H",
    );
    let selected = CompileSession::from_source("automatic.weyl", automatic).check();
    assert!(
        selected.hir.operator_pcuts.contains("K"),
        "{:?}",
        selected.diagnostics
    );
    let sw = run(&src.replace("pCUT of", "SW of"));
    let terms = &pcut.effective[0].numeric().unwrap().terms;
    assert!(!terms.is_empty());
    assert_eq!(terms, &sw.effective[0].numeric().unwrap().terms);
    // {-12,-2,2,12} has primitive quantum 2 although its smallest gap is 4.
    let skipped = run(&src.replace("10 τˣ_i", "7 τˣ_i"));
    assert!(skipped.hir.operator_pcuts.contains("K"));
}

#[test]
fn unproved_noncommuting_units_recommend_and_dispatch_to_sw() {
    for h0 in [
        "Σ_i (σˣ_i τˣ_i + 4 σᶻ_i + 7 τˣ_i)",
        "Σ_i (σˣ_i τˣ_i + σᶻ_i)",
        "Σ_i (σˣ_i σˣ_{i+1} + σʸ_i σʸ_{i+1} + σᶻ_i σᶻ_{i+1})",
    ] {
        let source = format!(
            "given Λ : periodic chain of L sites
given σ, τ : qubit on vertices(Λ)
given g : small parameter
define H₀ ≔ {h0}
define H ≔ H₀ + g Σ_i σᶻ_i
"
        );
        let explicit = CompileSession::from_source(
            "reject.weyl",
            format!("{source}expand K ≔ pCUT of H around H₀ to O(g³)\n"),
        )
        .check();
        assert!(
            explicit.diagnostics.iter().any(|d| matches!(
                d.code,
                DiagCode::E0412 | DiagCode::E0413
            ) && d
                .help
                .as_deref()
                .is_some_and(|s| s.contains("SW"))),
            "{h0} {:?}",
            explicit.diagnostics
        );
        let implicit = CompileSession::from_source(
            "fallback.weyl",
            format!("{source}define K ≔ integrate out H₀ in H to O(g³)\n"),
        )
        .check();
        assert_eq!(
            implicit.hir.sw_models().count(),
            1,
            "{h0} {:?}",
            implicit.diagnostics
        );
    }
}

#[test]
fn pcut_degenerate_dimer_triplets_match_vacuum_and_dispersion() {
    let source = ALTERNATING
        .replace("SW of", "pCUT of")
        .replace("total order 3", "total order 2");
    let report = CompileSession::from_source("triplets.weyl", source)
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{d:?}"));
    assert!(report.hir.operator_pcuts.contains("H_eff"));
    for (name, expected) in published_alternating_chain() {
        if !matches!(name, "ω.t[3]" | "ω.t[4]") {
            assert_eq!(series(&report, name), &expected[..3], "{name}");
        }
    }
}

#[test]
fn static_structure_factor_matches_microscopic_hubbard_ed() {
    let source = format!(
        "{}\n{}",
        HUBBARD.replace("units  U = 1", "units U = 1 eV"),
        r#"
define A ≔ c↑†_1 c↑_1 − c↓†_1 c↓_1
define B ≔ c↑†_2 c↑_2 − c↓†_2 c↓_2
define Ap ≔ dress A in H_eff
define Bp ≔ dress B in H_eff
define Sp ≔ static_structure_factor(Ap, Bp, H_eff, 1, 2)
define Su ≔ static_structure_factor(Ap, Bp, H_eff, 0, 2)
define J2 ≔ spin_exchange(H_eff, 1, 2, 2)
claim Sp = −8
claim Su = 0
given D : data from "response.dat" with columns t, W ± s
given E : data from "energy.dat" with columns Y ± u in meV
compare Sp with W of D
compare J2 with Y of E
"#
    );
    let mut session = CompileSession::from_source("structure.weyl", &source);
    // Independent S_z=0 Fock basis (↑↓, ↓↑, double-left, double-right).
    let mut rows = String::new();
    for t in [0.01_f64, 0.005, 0.0025] {
        let (_, v, _) = weyl_oracle::ed::jacobi(vec![
            vec![0., 0., -t, -t],
            vec![0., 0., t, t],
            vec![-t, t, 1., 0.],
            vec![-t, t, 0., 1.],
        ])
        .unwrap();
        let sp = 2. * (v[0][0].powi(2) + v[1][0].powi(2));
        assert!((sp - (2. - 8. * t * t)).abs() < 100. * t.powi(4));
        rows.push_str(&format!("{t} {sp} {}\n", 100. * t.powi(4)));
    }
    session
        .data_files
        .insert("response.dat".into(), rows.into_bytes());
    session
        .data_files
        .insert("energy.dat".into(), b"4000 1\n".to_vec());
    let r = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    assert_eq!(r.data_comparisons.len(), 2, "{:?}", r.verdicts);
    assert!(r.data_comparisons.iter().all(|c| c.verdict == "consistent"));
    assert_eq!(r.data_comparisons[1].chi2_data, 0.);
    assert!(!r.data_comparisons[1].extrapolated);
    assert!(
        !weylc::budget::format_budget(&r.budget)
            .contains("extrapolation spread of the approximants")
    );
    assert!(!r.data_comparisons[1].diagnostic.contains("approximants"));
    assert!(
        r.budget
            .iter()
            .filter(|b| b.targets.iter().any(|t| t == "J2"))
            .flat_map(|b| &b.entries)
            .all(|e| !e.detail.contains("approximants"))
    );
    assert!(r.budget.iter().any(|b| b.targets.iter().any(|s| s == "Sp")
        && b.entries.iter().any(|e| e.detail.contains("ground-state"))));
    let mut mismatch =
        CompileSession::from_source("mismatch.weyl", source.replace("W ± s", "W ± s in meV"));
    mismatch.data_files = session.data_files.clone();
    let rejected = mismatch.run_pipeline().unwrap();
    assert!(rejected.verdicts.iter().any(|(_,v)|matches!(v,weyl_oracle::Verdict::Inconclusive{reason,..} if reason.contains("E0510"))));
    let bad = CompileSession::from_source("bad.weyl", source.replace("Ap, Bp", "Bp, Ap"));
    assert!(
        bad.check()
            .diagnostics
            .iter()
            .any(|d| d.message.contains("must act on site"))
    );
}
