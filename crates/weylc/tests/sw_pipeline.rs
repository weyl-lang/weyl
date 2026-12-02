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

fn assert_exported_operator(report: &weylc::PipelineReport) {
    use std::collections::BTreeMap;
    use weyl_tir::TirKernel;
    for effective in &report.effective {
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
            assert!(!err.trunc.generators.is_empty());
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
                        (term.re.clone(), term.im.clone()),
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

#[cfg(feature = "mlir")]
#[test]
fn sw_operator_coefficients_execute_as_native_kernels() {
    let report = CompileSession::from_source("hubbard.weyl", HUBBARD)
        .run_pipeline()
        .unwrap();
    assert_exported_operator(&report);
    let directory = std::env::temp_dir().join(format!("weyl-sw-native-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let output = directory.join("sw.so");
    let tools = weyl_mlir::aot::Toolchain::discover().unwrap();
    let names: Vec<_> = (0..report.tir_kernels.len())
        .map(|i| format!("coefficient_{i}"))
        .collect();
    let kernels: Vec<_> = names
        .iter()
        .zip(&report.tir_kernels)
        .map(|(n, k)| (n.as_str(), k))
        .collect();
    let artifact = weyl_mlir::artifact::compile(
        &tools,
        &kernels,
        &output,
        weyl_mlir::artifact::ArtifactKind::Shared,
        Default::default(),
    )
    .unwrap();
    // SAFETY: the binary and manifest were generated immediately above.
    let native =
        unsafe { weyl_ffi::native::NativeKernels::load(&output, &artifact.manifest) }.unwrap();
    for (index, kernel) in report.tir_kernels.iter().enumerate() {
        assert_eq!(&native.export(index).unwrap().kernel, kernel);
        for point in [0.125, -0.1] {
            assert_eq!(
                native.call(index, &[point]).unwrap()[0].to_bits(),
                kernel.eval_multi_series_f64(&[point]).unwrap().to_bits()
            );
        }
    }
    drop(native);
    std::fs::remove_dir_all(directory).unwrap();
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
    let source = format!("{HUBBARD}\ndefine J4 ≔ spin_exchange(H_eff, 1, 2, 4)\n");
    let session = CompileSession::from_source("exchange.weyl", &source);
    let mut plan = PlanOverrides::new();
    plan.insert("sw.expand".into(), serde_json::json!({"order": 2}));
    let errors = session
        .run_pipeline_with(&plan, weyl_mcp::SessionBudget::default())
        .unwrap_err();
    assert!(
        errors
            .iter()
            .any(|d| d.message.contains("below the requested coefficient order"))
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

#[test]
fn hubbard_dimer_runs_from_source_to_verdict() {
    let session = CompileSession::from_source("examples/hubbard_dimer_sw.weyl", HUBBARD);
    assert_eq!(session.format(), HUBBARD);
    let report = session
        .run_pipeline()
        .expect("the example compiles and runs");

    // SIR carries the cluster model; the derive graph has the SW node and its oracle.
    let model = &report.sir.fermi[0];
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
    let eff = &report.effective[0];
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
        -term.re.clone()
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
    let model = &report.sir.fermi[0];
    assert!(model.symmetry.is_some() && model.spin.is_some());

    // V_δ is odd under the site swap P, so the order t^a δ^b transforms by χ(P) = (−1)^b
    // and lands in operators of that character.
    let eff = &report.effective[0];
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
    assert_eq!(run(2).effective[0].order, 2);
    assert_eq!(run(9).effective[0].order, 4);
}

#[test]
fn several_parameters_and_incommensurate_scales() {
    let session = CompileSession::from_source("examples/two_orbital_sw.weyl", TWO_ORBITAL);
    let report = session
        .run_pipeline()
        .expect("the example compiles and runs");
    assert_exported_operator(&report);
    let eff = &report.effective[0];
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
    let (model, good) = (&report.sir.fermi[0], &report.effective[0]);
    let (verdict, coverage) = weyl_oracle::sw::check_sw_spectrum(model, good);
    assert!(verdict.is_pass());
    // The traces are also weighted by the elements of 𝒢 and by S⃗², irrep by irrep.
    assert!(coverage.weights > 8, "{coverage:?}");

    // 1. One fourth-order coefficient off by one.
    let mut wrong = good.clone();
    let (_, terms) = wrong
        .terms
        .iter_mut()
        .find(|(e, _)| e == &vec![4u8])
        .unwrap();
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
    // A symbolic H₀ scale: the energy denominators would not be numbers.
    let symbolic = HUBBARD.replace("units  U = 1\n", "");
    assert!(
        codes(&symbolic).contains(&DiagCode::E0412),
        "{:?}",
        codes(&symbolic)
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
    // A term quadratic in the small parameter does not belong in V.
    let quadratic = HUBBARD.replace("define V  ≔ − t Σ_i", "define V  ≔ − t t Σ_i");
    assert!(
        codes(&quadratic).contains(&DiagCode::E0412),
        "{:?}",
        codes(&quadratic)
    );
    // The unmodified program is clean.
    assert_eq!(codes(HUBBARD), Vec::<DiagCode>::new());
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
    assert!(codes(&bad).contains(&DiagCode::E0520));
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
