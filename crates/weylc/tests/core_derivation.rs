use weyl_core::{FormatStyle, format_term};
use weyl_egraph::core_rewrite::export_trace_to_lean;
use weyl_syntax::{DiagCode, FormatMode};
use weylc::{CompileSession, PipelineReport};

const FIBONACCI_SRC: &str = include_str!("../../../examples/core_fibonacci_derivation.weyl");
const SYMTFT_SRC: &str = include_str!("../../../examples/core_symtft_derivation.weyl");
const CLOSED_LOOP_SRC: &str = include_str!("../../../examples/symtft_closed_loop.weyl");

#[test]
fn benchmark1_fibonacci_string_diagram_egraph_derivation() {
    let session =
        CompileSession::from_source("examples/core_fibonacci_derivation.weyl", FIBONACCI_SRC);
    let checked = session.check();
    assert!(
        !checked.has_errors(),
        "diagnostics: {}",
        session.render_diagnostics(&checked.diagnostics)
    );

    // Bidirectional Unicode <-> ASCII lossless roundtrip check.
    let ascii = session.format_with_mode(FormatMode::Ascii);
    assert!(ascii.contains("->") && ascii.contains("~>") && ascii.contains(":="));
    let ascii_session = CompileSession::from_source("fib_ascii.weyl", &ascii);
    assert!(!ascii_session.check().has_errors());
    let back_unicode = ascii_session.format_with_mode(FormatMode::Unicode);
    assert!(back_unicode.contains("→") && back_unicode.contains("⇝") && back_unicode.contains("≔"));

    let report = session.run_pipeline().expect("Fibonacci pipeline runs");
    assert_eq!(report.core_derivations.len(), 4);
    // No oracle verdict and no obstruction: only the missing Lean check is left.
    assert_eq!(report.verification(), "inconclusive");

    let twisted = report
        .core_derivations
        .iter()
        .find(|d| d.name == "derive_twisted_theta")
        .expect("derive_twisted_theta");
    assert!(twisted.final_grade.is_exact());
    let twisted_str = format_term(&twisted.result, FormatStyle::Ascii);
    assert_eq!(twisted_str, "scale(R_tau, id(I))");

    let reidemeister = report
        .core_derivations
        .iter()
        .find(|d| d.name == "derive_reidemeister")
        .expect("derive_reidemeister");
    assert!(reidemeister.final_grade.is_exact());
    assert_eq!(
        format_term(&reidemeister.result, FormatStyle::Ascii),
        "scale(phi_inv, id(tau))"
    );

    let double_bubble = report
        .core_derivations
        .iter()
        .find(|d| d.name == "derive_double_bubble")
        .expect("derive_double_bubble");
    assert!(double_bubble.final_grade.is_exact());
    assert_eq!(
        format_term(&double_bubble.result, FormatStyle::Ascii),
        "scale(phi_inv*phi_inv, id(tau))"
    );

    let snake = report
        .core_derivations
        .iter()
        .find(|d| d.name == "derive_snake")
        .expect("derive_snake");
    assert!(snake.final_grade.is_exact());
    assert_eq!(format_term(&snake.result, FormatStyle::Ascii), "id(tau)");

    let proof = export_trace_to_lean(twisted);
    assert!(proof.contains("theorem WeylCore.Audit.") && proof.contains("#print axioms"));
    if weyl_lean::lean::LeanProject::discover()
        .unavailable()
        .is_none()
    {
        let verified = report.checked_by_lean().expect("kernel replay");
        for trace in &verified.core_derivations {
            assert!(trace.lean.is_complete(), "{}: {:?}", trace.name, trace.lean);
        }
        assert_eq!(verified.verification(), "pass");
    }
}

#[test]
fn benchmark2_symtft_condensation_duality_and_ising_realization() {
    let session = CompileSession::from_source("examples/core_symtft_derivation.weyl", SYMTFT_SRC);
    let checked = session.check();
    assert!(
        !checked.has_errors(),
        "diagnostics: {}",
        session.render_diagnostics(&checked.diagnostics)
    );
    assert!(checked.hir.core.theories.contains_key("SurfaceModel"));
    assert!(checked.hir.core.theories.contains_key("Z_Vec_Z2"));
    assert!(checked.hir.core.theories.contains_key("IsingLattice"));

    let report = session.run_pipeline().expect("SymTFT pipeline runs");
    assert_eq!(report.core_derivations.len(), 4);
    // Exact conclusions are proved in Lean only, and a run hands none of them over.
    assert_ne!(report.verification(), "pass");
    assert!(!report.symtft_analyses.is_empty());
    let checks = (report.core_derivations.iter().map(|d| &d.lean))
        .chain(report.symtft_analyses.iter().map(|a| &a.lean));
    for lean in checks {
        assert!(lean.proved.is_empty() && !lean.is_complete(), "{lean:?}");
    }

    let condense = report
        .core_derivations
        .iter()
        .find(|d| d.name == "condense_electric_line")
        .expect("condense_electric_line");
    assert!(condense.final_grade.is_exact());
    assert_eq!(format_term(&condense.result, FormatStyle::Ascii), "id(I)");

    let kw = report
        .core_derivations
        .iter()
        .find(|d| d.name == "kw_ising_duality")
        .expect("kw_ising_duality");
    assert!(kw.final_grade.is_exact());
    let kw_str = format_term(&kw.result, FormatStyle::Ascii);
    assert!(
        kw_str.contains("op_order")
            && kw_str.contains("op_disorder")
            && kw_str.contains("kw_duality"),
        "expected KW duality commutation result, got `{kw_str}`"
    );

    let kw_comm = report
        .core_derivations
        .iter()
        .find(|d| d.name == "kw_surface_commutator")
        .expect("kw_surface_commutator");
    assert!(kw_comm.final_grade.is_exact());
    assert_eq!(
        format_term(&kw_comm.result, FormatStyle::Ascii),
        "zero(Hilbert, Hilbert)"
    );

    let pauli = report
        .core_derivations
        .iter()
        .find(|d| d.name == "pauli_canonical_check")
        .expect("pauli_canonical_check");
    assert!(pauli.final_grade.is_exact());
    assert_eq!(format_term(&pauli.result, FormatStyle::Ascii), "id(Q)");

    // 4. Exact SymTFT verification via weyl-topo: D(Z2), D^omega(Z2) obstruction, and D(S3) 4 Lagrangian algebras.
    let find_sym = |name: &str| {
        report
            .symtft_analyses
            .iter()
            .find(|a| a.transform == name)
            .unwrap_or_else(|| panic!("missing SymTFT analysis `{name}`"))
    };
    let ce = find_sym("Condense_e");
    assert!(ce.admissible && ce.boundary_category == "Vec(Z2)" && ce.lagrangian_algebra_count == 2);
    let cm = find_sym("Condense_m");
    assert!(cm.admissible && cm.boundary_category == "Rep(Z2)" && cm.lagrangian_algebra_count == 2);
    let em = find_sym("EM_Auto");
    assert!(em.admissible && em.boundary_category.contains("Kramers-Wannier"));

    let ds_ok = find_sym("DS_Dirichlet");
    assert!(ds_ok.admissible && ds_ok.lagrangian_algebra_count == 1);
    let ds_obs = find_sym("DS_Anomalous_Neumann");
    assert!(!ds_obs.admissible && ds_obs.detail.contains("obstruction"));

    let s3_e = find_sym("S3_Electric");
    assert!(s3_e.admissible && s3_e.bulk_anyon_count == 8 && s3_e.lagrangian_algebra_count == 4);
    let s3_m = find_sym("S3_Magnetic");
    assert!(s3_m.admissible && s3_m.boundary_category == "Rep(S3)");
}

#[test]
fn surface_bridge_rejects_broken_z2_and_broken_self_duality_on_ising_hamiltonian() {
    let broken_both = SYMTFT_SRC.replace(
        "define H_Ising ≔ − Σ_i σᶻ_i σᶻ_{i+1} − Σ_i σˣ_i",
        "define H_Ising ≔ − Σ_i σᶻ_i σᶻ_{i+1} − 3 Σ_i σˣ_i − 5 Σ_i σᶻ_i",
    );
    assert_ne!(broken_both, SYMTFT_SRC);
    let session_both = CompileSession::from_source("broken_both.weyl", &broken_both);
    let checked_both = session_both.check();
    assert!(checked_both.has_errors());
    assert!(
        checked_both
            .diagnostics
            .iter()
            .any(|d| d.message.contains("C0307") && d.message.contains("z2_comm_ham")),
        "longitudinal field must fail z2_comm_ham: {:?}",
        checked_both.diagnostics
    );
    assert!(
        checked_both
            .diagnostics
            .iter()
            .any(|d| d.message.contains("C0307") && d.message.contains("kw_self_dual")),
        "broken self-duality must fail kw_self_dual: {:?}",
        checked_both.diagnostics
    );
    assert!(session_both.run_pipeline().is_err());

    let broken_duality_only = SYMTFT_SRC.replace(
        "define H_Ising ≔ − Σ_i σᶻ_i σᶻ_{i+1} − Σ_i σˣ_i",
        "define H_Ising ≔ − Σ_i σᶻ_i σᶻ_{i+1} − 3 Σ_i σˣ_i",
    );
    let checked_dual =
        CompileSession::from_source("broken_dual.weyl", &broken_duality_only).check();
    assert!(checked_dual.has_errors());
    assert!(
        !checked_dual
            .diagnostics
            .iter()
            .any(|d| d.message.contains("z2_comm_ham")),
        "Z2-symmetric off-critical Ising must still satisfy z2_comm_ham: {:?}",
        checked_dual.diagnostics
    );
    assert!(
        checked_dual
            .diagnostics
            .iter()
            .any(|d| d.message.contains("C0307") && d.message.contains("kw_self_dual")),
        "off-critical Ising must fail kw_self_dual: {:?}",
        checked_dual.diagnostics
    );

    let trivial_sym = SYMTFT_SRC.replace("define P_Z2    ≔ ∏_i σˣ_i", "define P_Z2    ≔ 1");
    let checked_triv = CompileSession::from_source("trivial_sym.weyl", &trivial_sym).check();
    assert!(
        checked_triv
            .diagnostics
            .iter()
            .any(|d| d.message.contains("C0307") && d.message.contains("z2_odd_spin")),
        "trivial identity symmetry must fail z2_odd_spin: {:?}",
        checked_triv.diagnostics
    );

    let non_herm_surface = "\
given Λ : open chain of 3 sites
given σ : qubit on vertices(Λ)
define H_bad ≔ i Σ_i σˣ_i

theory T {
    obj X
    gen h : X -> X Hermitian
}

realize R : T -> SurfaceModel {
    obj X => Hilbert
    gen h => H_bad
}
";
    let checked_nh = CompileSession::from_source("non_herm.weyl", non_herm_surface).check();
    assert!(
        checked_nh
            .diagnostics
            .iter()
            .any(|d| d.message.contains("C0303")),
        "anti-Hermitian surface operator must fail C0303: {:?}",
        checked_nh.diagnostics
    );

    let fermion_surface = "\
given Λ : dimer
given c : fermion on vertices(Λ)
define C1  ≔ c_1
define C1D ≔ c†_1

theory CAR {
    obj F
    gen a    : F -> F
    gen adag : F -> F
    rel car_id   : a ; adag + adag ; a = id(F)
    rel nilpot   : a ; a = zero(F, F)
}

realize CarBridge : CAR -> SurfaceModel {
    obj F => Hilbert
    gen a => C1
    gen adag => C1D
}
";
    let checked_car = CompileSession::from_source("car_bridge.weyl", fermion_surface).check();
    assert!(
        !checked_car.has_errors(),
        "CAR surface bridge must pass: {:?}",
        checked_car.diagnostics
    );
}

#[test]
fn core_rejects_ill_typed_rules_broken_realizations_and_propagates_assumed_grades() {
    // 1. Ill-typed rule rejected statically with E0201.
    let bad_rule = "\
theory T {
    obj A
    gen f : A * A -> A
    rule bad : f ~> id(A)
}
";
    let s1 = CompileSession::from_source("bad_rule.weyl", bad_rule);
    assert!(
        s1.check()
            .diagnostics
            .iter()
            .any(|d| d.code == DiagCode::E0201)
    );

    // 2. Broken realization violating functoriality or unitarity rejected statically.
    let bad_real = "\
theory S {
    obj A
    gen f : A -> A unitary
}
theory D {
    obj B
}
realize Bad : S -> D {
    obj A => B
    gen f => zero(B, B)
}
";
    let s2 = CompileSession::from_source("bad_real.weyl", bad_real);
    assert!(
        s2.check()
            .diagnostics
            .iter()
            .any(|d| d.code == DiagCode::E0201)
    );

    // 3. Fired `@ assumed` rule propagates epistemic tag into DerivationTrace (never promoted to exact).
    let assumed_src = "\
theory T {
    obj A
    gen f : A -> A
    rule hyp : f ; f ~> id(A) @ assumed \"mean-field-closure\"
    derive d from f ; f {
        saturate(hyp, limit = 8)
    }
}
";
    let s3 = CompileSession::from_source("assumed.weyl", assumed_src);
    let r3 = s3.run_pipeline().expect("assumed derivation executes");
    assert_eq!(r3.core_derivations.len(), 1);
    let trace = &r3.core_derivations[0];
    assert_eq!(format_term(&trace.result, FormatStyle::Ascii), "id(A)");
    assert!(!trace.final_grade.is_exact());
    assert!(trace.final_grade.to_string().contains("mean-field-closure"));
}

#[test]
fn core_identity_realization_preserves_unmentioned_generators_and_indices() {
    let session = CompileSession::from_source(
        "endomorphism.weyl",
        r#"
theory T {
    obj H
    gen f : H -> H Hermitian
    gen h : H -> H
    rel involution : f ; f = id(H)
}
realize Endo : T -> T {
    obj H => H
    gen h => id(H)
}
derive kept in T from f ; h { realize(Endo) }
theory P {
    obj Q
    gen X[i,j] : Q -> Q pauli(s, x)
    gen Z[i,j] : Q -> Q pauli(s, z)
}
realize Keep : P -> P {
    obj Q => Q
}
derive indexed in P from X[3,7] { realize(Keep) }
"#,
    );
    let report = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    let core = &report.hir.core;
    let (_, names) = weyl_lean::realize::lean_source(core).unwrap();
    assert!(
        names.iter().any(|n| n.ends_with("indexedRelations")),
        "{names:?}"
    );
    assert_eq!(
        names
            .iter()
            .filter(|n| n.ends_with(".functoriality"))
            .count(),
        2,
        "{names:?}"
    );
    assert!(!names.iter().any(|n| n.contains("MappedSubpresentation")));
    for trace in &report.core_derivations {
        if trace.name == "kept" {
            assert_eq!(format_term(&trace.result, FormatStyle::Ascii), "f");
        } else {
            assert_eq!(trace.result, trace.start);
        }
        let file = weyl_lean::derivation::export(core, trace).unwrap();
        assert!(file.contains("theorem functoriality"));
        assert!(!file.contains("MappedSubpresentation"));
    }
    if weyl_lean::lean::LeanProject::discover()
        .unavailable()
        .is_none()
    {
        let checked = report.checked_by_lean().unwrap();
        assert_eq!(
            checked.verification(),
            "pass",
            "{:?} {:?}",
            checked.realization_lean,
            checked.core_derivations
        );
    }
}

#[test]
fn core_identity_realization_retains_closed_loop_fusion_rules() {
    let session = CompileSession::from_source(
        "loops.weyl",
        r#"
theory T {
    obj H
    gen e : H -> H
    gen a : H -> H
    rel fusion : a ; a = e + a
}
realize Keep : T -> T { obj H => H }
"#,
    );
    let mut core = session.check().hir.core;
    let theory = core.theories.get_mut("T").unwrap();
    for (simple_index, name) in ["e", "a"].into_iter().enumerate() {
        theory.generators.get_mut(name).unwrap().algebra = Some(weyl_core::GenAlgebra::MpoLoop {
            category: weyl_types::FusionCat::Fibonacci,
            simple_index,
        });
    }
    let (_, names) = weyl_lean::realize::lean_source(&core).unwrap();
    for suffix in [".fusionRules", ".fusionLaw0", ".functoriality"] {
        assert!(names.iter().any(|n| n.ends_with(suffix)), "{names:?}");
    }
    let project = weyl_lean::lean::LeanProject::discover();
    if project.unavailable().is_none() {
        weyl_lean::realize::check_module(&project, &core).unwrap();
    }
    core.global_realizations[0]
        .gen_map
        .insert("a".into(), weyl_core::CoreTerm::generator("e", vec![]));
    assert!(weyl_lean::realize::lean_source(&core).is_err());
}

#[test]
fn core_identity_realization_requires_the_same_presentation_and_fixed_endpoints() {
    let session = CompileSession::from_source(
        "endpoints.weyl",
        r#"
theory A { obj Q, D gen f : Q -> Q }
theory B { obj Q gen f : Q -> Q }
realize Send : A -> B { obj Q => Q }
derive dropped in A from f { realize(Send) }
"#,
    );
    let errors = session.run_pipeline().unwrap_err();
    let diagnostics = session.render_diagnostics(&errors);
    assert!(
        diagnostics.contains("no image for generator"),
        "{diagnostics}"
    );
    let check = session.check();
    let core = &check.hir.core;
    let src = &core.theories["A"];
    let mut endo = core.realizations().next().unwrap().clone();
    endo.target_theory = src.name.clone();
    let mut different = src.clone();
    different.generators.get_mut("f").unwrap().hermitian = true;
    assert!(weyl_egraph::trace::realization_functor(src, &different, &endo, 0, None).is_err());
    endo.obj_map.insert("Q".into(), weyl_core::Obj::named("D"));
    assert!(weyl_core::check::check_realization(core, &endo).is_err());
    assert!(weyl_egraph::trace::realization_functor(src, src, &endo, 0, None).is_err());
}

#[test]
fn core_trace_binding_rejects_reflexive_replacement_and_grade_edits() {
    let session = CompileSession::from_source(
        "assumed.weyl",
        r#"
theory T {
    obj A
    gen f : A -> A
    rule hyp : f ; f ~> id(A) @ assumed "mean-field-closure"
    derive d from f ; f { saturate(hyp, limit = 8) }
}
"#,
    );
    let run = || session.run_pipeline().unwrap();
    let reject = |report: PipelineReport| {
        assert_eq!(report.verification(), "inconclusive");
        let errors = report.checked_by_lean().unwrap_err();
        assert!(
            errors
                .iter()
                .any(|d| d.code == DiagCode::E0372 && d.message.contains("Core derivations")),
            "{errors:?}"
        );
    };
    let unchanged = run().checked_by_lean().unwrap();
    assert_eq!(unchanged.verification(), "inconclusive");
    assert!(!unchanged.core_derivations[0].final_grade.is_exact());

    let mut forged = unchanged;
    let trace = &mut forged.core_derivations[0];
    // Every new link is a genuine reflexive equality, but it is not the run
    // of the declared rule. Replaying it must not erase the assumption.
    assert_ne!(trace.result, trace.start);
    trace.result = trace.start.clone();
    trace.final_grade = weyl_types::Err::exact();
    for step in &mut trace.steps {
        step.before = format_term(&trace.start, FormatStyle::Ascii);
        step.after = step.before.clone();
        step.result = Some(trace.start.clone());
        step.grade = weyl_types::Err::exact();
    }
    reject(forged);

    let mut final_only = run();
    final_only.core_derivations[0].final_grade = weyl_types::Err::exact();
    reject(final_only);
    let mut step_only = run();
    step_only.core_derivations[0].steps[0].grade = weyl_types::Err::exact();
    reject(step_only);
    let mut relabelled = run();
    relabelled.core_derivations[0].steps[0].detail.clear();
    reject(relabelled);
}

#[test]
fn core_trace_binding_allows_fresh_kernel_results_but_preserves_export_context() {
    let session = CompileSession::from_source(
        "unit.weyl",
        "theory T { obj A derive d from id(A) { normalize(monoidal) } }",
    );
    if weyl_lean::lean::LeanProject::discover()
        .unavailable()
        .is_some()
    {
        return;
    }
    let mut checked = session.run_pipeline().unwrap().checked_by_lean().unwrap();
    assert_eq!(checked.verification(), "pass");
    checked.core_derivations[0].lean = weyl_core::LeanCheck::unchecked(["replay"]);
    assert_eq!(checked.verification(), "inconclusive");
    let mut checked = checked.checked_by_lean().unwrap();
    assert_eq!(checked.verification(), "pass");
    checked.core_derivations[0].presentation = None;
    assert_eq!(checked.verification(), "inconclusive");
    assert!(checked.checked_by_lean().is_err());
}

#[test]
fn core_enforces_soundness_invariants_from_codex_audit() {
    // 1. Recursive `def` cycle rejected cleanly without stack overflow.
    let cyclic_def = "\
theory T {
    obj A
    def x := x
}
";
    assert!(
        CompileSession::from_source("cyc.weyl", cyclic_def)
            .check()
            .diagnostics
            .iter()
            .any(|d| d.code == DiagCode::E0201)
    );

    // 2. Non-endomorphism Hermitian generator rejected statically.
    let bad_herm = "\
theory T {
    obj A, B
    gen f : A -> B Hermitian
}
";
    assert!(
        CompileSession::from_source("herm.weyl", bad_herm)
            .check()
            .diagnostics
            .iter()
            .any(|d| d.code == DiagCode::E0201)
    );

    // 3. Zero denominator rejected at parse time.
    let zero_den = "\
theory T {
    obj A
    gen f : A -> A
    def bad := scale(1/0, f)
}
";
    assert!(
        CompileSession::from_source("zden.weyl", zero_den)
            .check()
            .has_errors()
    );

    // 4. `2 · f` scalar syntax and `sum(i in {0, 1}) g[i]` inside standalone derive parse cleanly.
    let scalar_and_sum = "\
theory T {
    obj A
    gen g[i] : A -> A
}
derive d in T from sum(i in {0, 1}) 2 · g[i] {
    normalize(monoidal)
}
";
    let s_sum = CompileSession::from_source("sum.weyl", scalar_and_sum);
    let r_sum = s_sum.run_pipeline().expect("sum + cdot parses and runs");
    let rendered = format_term(&r_sum.core_derivations[0].result, FormatStyle::Ascii);
    assert!(
        rendered.contains("g[0]") && rendered.contains("g[1]") && rendered.contains("scale(2"),
        "expected concrete indices g[0], g[1] scaled by 2, got `{rendered}`"
    );

    // 5. Obstructed SymTFT condensation `{1, e, m}`, `{1, s}` and unknown duality are rejected.
    let obstructed_run = "\
theory DS {
    carrier drinfeld_twisted(Z2, 1)
    obj 1, s, b
    gen line_s : s -> s
}
theory Bdy {
    obj 1
}
transform BadCond : DS -> Bdy = condense {1, s}
derive bad_d in DS from line_s {
    transform(BadCond)
}
";
    let err = CompileSession::from_source("obs.weyl", obstructed_run)
        .run_pipeline()
        .expect_err("obstructed condensation must fail execution");
    assert!(err.iter().any(|d| d.message.contains("obstructed")));

    // 6. `drinfeld_twisted(Z3, 2)` computes class 2 in H^3(Z3, U(1)) cleanly without panicking,
    // and `{1, e, m}` in D(Z2) and `dual MissingMap` are reported non-admissible.
    let sym_edge = "\
theory Z3T {
    carrier drinfeld_twisted(Z3, 2)
    obj 1, s
}
theory Z2B {
    carrier drinfeld(Z2)
    obj 1, e, m
}
theory B { obj 1 }
transform T1 : Z3T -> B = condense {1, s}
transform T2 : Z2B -> B = condense {1, e, m}
transform T3 : Z2B -> Z2B = dual MissingMap
";
    let r_edge = CompileSession::from_source("edge.weyl", sym_edge)
        .run_pipeline()
        .expect("analysis finishes without panic");
    for name in ["T1", "T2", "T3"] {
        let a = r_edge
            .symtft_analyses
            .iter()
            .find(|x| x.transform == name)
            .unwrap();
        assert!(!a.admissible, "{name} must NOT be admissible: {a:?}");
    }

    // 7. Round 2 soundness checks:
    //    - Symbolic linear sum multiplicity `(a·f + b·f) + (a·f + b·f)` -> `2*a·f + 2*b·f`
    //    - Full trace of zero `trace(I, zero(A, A))` -> `zero(I, I)`
    //    - Nested outer index substitution into inner domain `sum(i in {0, 1}) sum(j in {i}) g[j]`
    //    - Incomplete `{1, e}` in `D(Z3)` rejected (requires dim 3, not 2)
    //    - Out-of-range `drinfeld(S8)` rejected cleanly at parse time without panic
    //    - Duplicate transform names rejected statically
    let round2_calc = "\
theory Calc {
    obj A
    gen f : A -> A
    gen g[k] : A -> A
    derive mult from (scale(a, f) + scale(b, f)) + (scale(a, f) + scale(b, f)) {
        normalize(monoidal)
    }
    derive full_zero_trace from trace(I, zero(A, A)) {
        normalize(monoidal)
    }
    derive nested_sum from sum(i in {0, 1}) sum(j in {i}) g[j] {
        normalize(monoidal)
    }
    derive empty_sum from sum(i in {}) f {
        normalize(monoidal)
    }
}
";
    let r2 = CompileSession::from_source("r2.weyl", round2_calc)
        .run_pipeline()
        .expect("round 2 normalization checks execute");
    let find_d = |name: &str| {
        format_term(
            &r2.core_derivations
                .iter()
                .find(|d| d.name == name)
                .unwrap()
                .result,
            FormatStyle::Ascii,
        )
    };
    let mult_str = find_d("mult");
    assert!(
        mult_str.contains("2*a") && mult_str.contains("2*b"),
        "symbolic multiplicity must be preserved, got `{mult_str}`"
    );
    assert_eq!(find_d("full_zero_trace"), "zero(I, I)");
    let nested_str = find_d("nested_sum");
    assert!(
        nested_str.contains("g[0]") && nested_str.contains("g[1]"),
        "outer index must substitute into inner domain, got `{nested_str}`"
    );
    assert_eq!(find_d("empty_sum"), "zero(A, A)");

    // Incomplete Z3 condensation `{1, e}` (dim 2 != 3) must NOT be admissible.
    let z3_incomplete = "\
theory Z3Bulk { carrier drinfeld(Z3) obj 1, e }
theory Bdy { obj 1 }
transform Inc : Z3Bulk -> Bdy = condense {1, e}
";
    let r_z3 = CompileSession::from_source("z3_inc.weyl", z3_incomplete)
        .run_pipeline()
        .unwrap();
    assert!(!r_z3.symtft_analyses[0].admissible);

    // S8 rejected cleanly at parse time without panicking.
    let s8 = "theory BigS { carrier drinfeld(S8) obj 1 }\n";
    assert!(
        CompileSession::from_source("s8.weyl", s8)
            .check()
            .has_errors()
    );

    // Duplicate transform names rejected statically.
    let dup_tr = "\
theory B1 { carrier drinfeld(Z2) obj 1, e }
theory B2 { obj 1 }
transform T : B1 -> B2 = condense {1, e}
transform T : B1 -> B2 = condense {1, m}
";
    assert!(
        CompileSession::from_source("dup.weyl", dup_tr)
            .check()
            .diagnostics
            .iter()
            .any(|d| d.code == DiagCode::E0201)
    );

    // Round 3 checks: alias/duplicate condensation constituents `{e, electric}`, `{b, b}` rejected;
    // unresolved custom functor and realization-less gauge fail closed.
    let alias_cond = "\
theory Z2B { carrier drinfeld(Z2) obj 1, e }
theory DSB { carrier drinfeld_twisted(Z2, 1) obj 1, b }
theory B { obj 1 }
transform AliasE : Z2B -> B = condense {e, electric}
transform DupB : DSB -> B = condense {b, b}
";
    let r_alias = CompileSession::from_source("alias.weyl", alias_cond)
        .run_pipeline()
        .unwrap();
    for a in &r_alias.symtft_analyses {
        assert!(
            !a.admissible,
            "invalid algebra {} must be rejected",
            a.transform
        );
    }

    let missing_functor = "\
theory A { obj X gen f : X -> X }
transform BadF : A -> A = custom NonexistentRule
derive d in A from f { transform(BadF) }
";
    assert!(
        CompileSession::from_source("mf.weyl", missing_functor)
            .run_pipeline()
            .is_err()
    );
}

#[test]
fn realize_enforces_source_relation_preservation() {
    // Counterexample: source theory declares a;b = -b;a, realization maps both a and b to the
    // same Hermitian unitary generator x (which would derive id = -id, i.e. 1 = -1).
    let broken = "\
theory AntiComm {
    obj H
    gen a : H -> H Hermitian unitary
    gen b : H -> H Hermitian unitary
    rel anticomm : a ; b = scale(-1, b ; a)
}
theory SingleGen {
    obj H
    gen x : H -> H Hermitian unitary
}
realize BadCollapse : AntiComm -> SingleGen {
    obj H => H
    gen a => x
    gen b => x
}
";
    let bad_checked = CompileSession::from_source("bad_collapse.weyl", broken).check();
    assert!(
        bad_checked
            .diagnostics
            .iter()
            .any(|d| d.message.contains("C0307") && d.message.contains("anticomm")),
        "realization violating a;b = -b;a must be rejected with C0307, got {:?}",
        bad_checked.diagnostics
    );

    // Valid realization: target theory satisfies x;y = -y;x, so a => x, b => y preserves anticomm.
    let preserved = "\
theory AntiComm {
    obj H
    gen a : H -> H Hermitian unitary
    gen b : H -> H Hermitian unitary
    rel anticomm : a ; b = scale(-1, b ; a)
}
theory PauliPair {
    obj H
    gen x : H -> H Hermitian unitary
    gen y : H -> H Hermitian unitary
    rel xy_anticomm : x ; y = scale(-1, y ; x)
}
realize GoodEmbed : AntiComm -> PauliPair {
    obj H => H
    gen a => x
    gen b => y
}
";
    let good_checked = CompileSession::from_source("good_embed.weyl", preserved).check();
    assert!(
        !good_checked.has_errors(),
        "valid relation-preserving realization must pass, got {:?}",
        good_checked.diagnostics
    );
}

#[test]
fn hubbard_dimer_double_occupancy_and_frame_mixing_checks() {
    let example = include_str!("../../../examples/hubbard_dimer_double_occupancy.weyl");
    let session =
        CompileSession::from_source("examples/hubbard_dimer_double_occupancy.weyl", example);
    let checked = session.check();
    assert!(
        !checked.has_errors(),
        "Hubbard dimer double occupancy benchmark must check cleanly: {:?}",
        checked.diagnostics
    );
    let report = session
        .run_pipeline()
        .expect("Hubbard dimer double occupancy benchmark runs cleanly");
    assert_eq!(report.observables["d2_dressed"].to_string(), "4");
    assert_eq!(report.observables["d4_dressed"].to_string(), "-48");
    assert_eq!(report.observables["d2_sq"].to_string(), "4");
    assert_eq!(report.observables["e2_gs"].to_string(), "-4");
    assert_eq!(report.observables["e4_gs"].to_string(), "16");

    // Frame mixing rejections: bare H / D cannot be added, multiplied, commuted, or passed
    // into sw_expectation alongside H_eff without explicit `dress ... in H_eff`.
    let base = "\
units  U = 1
given  Λ : open chain of 2 sites
given  c↑, c↓ : fermion on vertices(Λ)
given  U : energy
given  t : small parameter
define H₀ ≔ U Σ_i c↑†_i c↑_i c↓†_i c↓_i
define V  ≔ − t Σ_i (c↑†_i c↑_{i+1} + c↑†_{i+1} c↑_i + c↓†_i c↓_{i+1} + c↓†_{i+1} c↓_i)
define H  ≔ H₀ + V
define D  ≔ Σ_i c↑†_i c↑_i c↓†_i c↓_i
expand H_eff ≔ SW of H around H₀ to O(t⁵)
expand H_eff2 ≔ SW of H around H₀ to O(t³)
define D_eff2 ≔ dress D in H_eff2
";
    for bad_line in [
        "define BadAdd ≔ H_eff + H\n",
        "define BadMul ≔ H_eff D\n",
        "define BadComm ≔ [H_eff, D]\n",
        "define BadExp ≔ sw_expectation(D, H_eff, 2)\n",
        "define BadCrossFrame ≔ sw_expectation(D_eff2, H_eff, 2)\n",
        "define BadTwoExp ≔ H_eff + H_eff2\n",
    ] {
        let src = format!("{base}{bad_line}");
        let res = CompileSession::from_source("bad_frame.weyl", &src).check();
        assert!(
            res.diagnostics.iter().any(|d| d.code == DiagCode::E0305),
            "expected E0305 frame mismatch for `{bad_line}`, got {:?}",
            res.diagnostics
        );
    }
}

#[test]
fn cascaded_expansion_substitution_detects_negative_power() {
    use smol_str::SmolStr;
    use std::collections::BTreeMap;
    use weyl_hir::TheoryMorphism;
    use weyl_types::{EpiKind, EpiMethod, EpiSource, Err, ScaleLaw, Trunc};

    let stage1 = Err {
        trunc: Trunc::box_trunc(&[("t", 5)]),
        epi: EpiKind::from_source(
            EpiSource::External("finite-cluster".into()),
            EpiMethod::ConservativeBound,
        ),
    };
    let stage2_trunc = Trunc::box_trunc(&[("eps2", 3)]);
    let sw = TheoryMorphism::SchriefferWolff {
        target: weyl_hir::ExprId::from_raw(0),
        around: weyl_hir::ExprId::from_raw(1),
        trunc: stage2_trunc.clone(),
        alt_trunc: None,
        sector: None,
    };
    // Stage 1 derived J ~ 4 t²/U; Stage 2 expands in eps2 = h / J => h · t^{-2}.
    let subs = vec![
        ScaleLaw {
            var: SmolStr::new("eps2"),
            exponents: BTreeMap::from([(SmolStr::new("h"), 1), (SmolStr::new("J"), -1)]),
        },
        ScaleLaw {
            var: SmolStr::new("J"),
            exponents: BTreeMap::from([(SmolStr::new("t"), 2)]),
        },
    ];
    let neg = sw
        .compose_with_substitution(&stage1, &stage2_trunc, &subs, &[])
        .expect_err("substituting J ~ t² into h/J must reject negative power t^{-2}");
    assert_eq!(neg.singular_var, "t");
    assert_eq!(neg.power, -2);

    // With explicit joint power counting h ~ t³ (so eps2 = h/J ~ t¹), composition succeeds
    // and preserves both Trunc (O(t³)) and EpiKind in the product structure.
    let joint = vec![ScaleLaw {
        var: SmolStr::new("h"),
        exponents: BTreeMap::from([(SmolStr::new("t"), 3)]),
    }];
    let composed = sw
        .compose_with_substitution(&stage1, &stage2_trunc, &subs, &joint)
        .expect("explicit joint scaling h ~ t³ resolves negative power");
    assert_eq!(composed.trunc, Trunc::box_trunc(&[("t", 3)]));
    assert_eq!(composed.epi, stage1.epi);
}

#[test]
fn double_semion_czx_anomaly_pullback_and_equivariant_anchors() {
    use smol_str::SmolStr;
    use std::collections::BTreeMap;
    use weyl_group::group::FinGroup;
    use weyl_hir::{
        DiagnosticEvidence, IrFieldTerm, OperatorAnchor, SupportClass, SymmetryGenKind,
        SymmetryHom, TheoryMorphism,
    };
    use weyl_types::{BudgetStanding, EpiKind, EpiMethod, EpiSource, Err, Herm, RatExp};

    let z2 = FinGroup::cyclic(2);
    let z4 = FinGroup::cyclic(4);
    let scaling_err = Err::epistemic(EpiKind::from_source(
        EpiSource::ScalingLimit,
        EpiMethod::ConservativeBound,
    ));

    // 1. CZX / Double Semion nontrivial ω ∈ H³(Z₂, U(1)) with φ = id : Z₂ → Z₂ (Exact premise).
    let pb_exact =
        weylc::anomaly::evaluate_anomaly_pullback(&z2, &z2, &[0, 1], &[1], 3, false, Err::exact())
            .expect("exact Z2 pullback");
    assert_eq!(pb_exact.uv_pullback_class, vec![1]);
    assert!(pb_exact.obstructs_uv_gapped_unique_gs());
    assert!(pb_exact.conclusion_grade().is_exact());

    // 2. Same nontrivial pullback under a ScalingLimit premise: conclusion inherits ScalingLimit!
    let pb_scaling = weylc::anomaly::evaluate_anomaly_pullback(
        &z2,
        &z2,
        &[0, 1],
        &[1],
        3,
        false,
        scaling_err.clone(),
    )
    .expect("scaling-limit Z2 pullback");
    assert!(pb_scaling.obstructs_uv_gapped_unique_gs());
    assert!(
        pb_scaling
            .conclusion_grade()
            .epi
            .sources
            .contains(&EpiSource::ScalingLimit)
    );

    // 3. Symmetry extension φ : Z₄ → Z₂ (x ↦ x mod 2) trivializes the CZX 3-cocycle: φ*ω = 0!
    let pb_triv = weylc::anomaly::evaluate_anomaly_pullback(
        &z4,
        &z2,
        &[0, 1, 0, 1],
        &[1],
        3,
        false,
        Err::exact(),
    )
    .expect("Z4 -> Z2 pullback");
    assert_eq!(pb_triv.uv_pullback_class, vec![0]);
    assert!(!pb_triv.obstructs_uv_gapped_unique_gs());

    // 4. Emergent IR Z₂ anomaly (φ : Z₂ → Z₂ trivial map x ↦ 0, emergent_in_ir = true)
    //    cannot constrain the full UV spectrum.
    let pb_emergent =
        weylc::anomaly::evaluate_anomaly_pullback(&z2, &z2, &[0, 0], &[1], 3, true, Err::exact())
            .expect("emergent IR pullback");
    assert_eq!(pb_emergent.uv_pullback_class, vec![0]);
    assert!(!pb_emergent.obstructs_uv_gapped_unique_gs());

    // 5. Equivariant anchors along φ (including lattice translation T_x mapping staggered
    //    magnetization to IR internal chiral Z₂), gauge-invariance gate, and Diagnostic fit.
    let hom = SymmetryHom {
        uv_group: SmolStr::new("Z2 x T_x x TimeRev"),
        ir_group: SmolStr::new("Z2_int x Z2_chiral x TimeRev"),
        uv_generators: BTreeMap::from([
            (SmolStr::new("g_Z2"), SymmetryGenKind::Internal),
            (
                SmolStr::new("T_x"),
                SymmetryGenKind::LatticeTranslation {
                    axis: SmolStr::new("x"),
                },
            ),
            (SmolStr::new("Theta"), SymmetryGenKind::AntiUnitary),
        ]),
        ir_generators: BTreeMap::from([
            (SmolStr::new("g_Z2"), SymmetryGenKind::Internal),
            (SmolStr::new("chiral"), SymmetryGenKind::Internal),
            (SmolStr::new("Theta"), SymmetryGenKind::AntiUnitary),
        ]),
        generator_images: BTreeMap::from([
            (SmolStr::new("g_Z2"), Some(SmolStr::new("g_Z2"))),
            (SmolStr::new("T_x"), Some(SmolStr::new("chiral"))),
            (SmolStr::new("Theta"), Some(SmolStr::new("Theta"))),
        ]),
        emergent_ir_generators: vec![SmolStr::new("U1_emergent")],
    };
    let morphism = TheoryMorphism::ScalingLimit {
        model: SmolStr::new("CZX_Boundary"),
        theorem: None,
    };

    // Staggered magnetization (-1)^i S_i^z (T_x = -1, g_Z2 = -1, Theta = -1) maps to a multi-term
    // IR expansion n^z + ∂_x² n^z: passes equivariant anchor veto!
    let staggered_anchor = OperatorAnchor {
        uv_name: SmolStr::new("N_z_staggered"),
        gauge_invariant: true,
        uv_charges: BTreeMap::from([
            (SmolStr::new("g_Z2"), -1),
            (SmolStr::new("T_x"), -1),
            (SmolStr::new("Theta"), -1),
        ]),
        support: SupportClass::Local,
        herm: Herm::Herm,
        ir_expansion: vec![
            IrFieldTerm {
                name: SmolStr::new("n_z"),
                ir_charges: BTreeMap::from([
                    (SmolStr::new("g_Z2"), -1),
                    (SmolStr::new("chiral"), -1),
                    (SmolStr::new("Theta"), -1),
                ]),
                support: SupportClass::Local,
                herm: Herm::Herm,
                scaling_dim: Some(RatExp::new(1, 2)),
            },
            IrFieldTerm {
                name: SmolStr::new("d2_n_z"),
                ir_charges: BTreeMap::from([
                    (SmolStr::new("g_Z2"), -1),
                    (SmolStr::new("chiral"), -1),
                    (SmolStr::new("Theta"), -1),
                ]),
                support: SupportClass::Local,
                herm: Herm::Herm,
                scaling_dim: Some(RatExp::new(5, 2)),
            },
        ],
    };
    assert!(
        morphism
            .validate_anchors(&hom, std::slice::from_ref(&staggered_anchor))
            .is_ok()
    );

    // Uniform magnetization (T_x = +1) anchored to staggered IR field n_z (chiral = -1) is vetoed.
    let mut bad_uniform = staggered_anchor.clone();
    bad_uniform.uv_name = SmolStr::new("M_z_uniform");
    bad_uniform.uv_charges.insert(SmolStr::new("T_x"), 1);
    let uniform_errs = morphism
        .validate_anchors(&hom, &[bad_uniform])
        .expect_err("uniform magnetization must fail T_x -> chiral equivariance");
    assert!(uniform_errs[0].contains("T_x"));

    // Non-gauge-invariant operator is rejected at the admission gate.
    let mut non_gauge = staggered_anchor;
    non_gauge.uv_name = SmolStr::new("bare_gauge_link");
    non_gauge.gauge_invariant = false;
    let gauge_errs = morphism
        .validate_anchors(&hom, &[non_gauge])
        .expect_err("non-gauge-invariant operator must be rejected at gate");
    assert!(gauge_errs[0].contains("gauge-invariant"));

    // Passing anchors + attaching numerical fit NEVER clears ScalingLimit; fit is Diagnostic only.
    let (grade, budget) = morphism.diagnostic_budget(
        &Err::exact(),
        false,
        &[DiagnosticEvidence {
            label: SmolStr::new("ED finite-size fit L=16"),
            residual: 2.5e-3,
        }],
    );
    assert!(grade.epi.sources.contains(&EpiSource::ScalingLimit));
    assert!(budget.iter().any(
        |b| matches!(b.standing, BudgetStanding::Diagnostic(r) if (r - 2.5e-3).abs() < 1e-12)
    ));
}

#[test]
fn codex_regressions_for_substitution_skolem_and_spin_doublet_guards() {
    use smol_str::SmolStr;
    use std::collections::BTreeMap;
    use weyl_hir::TheoryMorphism;
    use weyl_types::{Err, ScaleLaw, Trunc};

    let sw = TheoryMorphism::SchriefferWolff {
        target: weyl_hir::ExprId::from_raw(0),
        around: weyl_hir::ExprId::from_raw(1),
        trunc: Trunc::exact(),
        alt_trunc: None,
        sector: None,
    };

    // 1. Multivariate total_trunc must NOT be discarded during substitution.
    let total_stage1 = Err::perturbative(Trunc::total_trunc(&["t", "h"], 3));
    let kept = sw
        .compose_with_substitution(&total_stage1, &Trunc::exact(), &[], &[])
        .expect("exact stage2 keeps stage1 total_trunc");
    assert!(!kept.trunc.is_exact());
    assert_eq!(kept.trunc, Trunc::total_trunc(&["t", "h"], 3));

    // 2. Order-1 substituted parameter (eps = h/J, J ~ t², h ~ t² => eps ~ t^0) must be rejected.
    let subs_o1 = vec![
        ScaleLaw {
            var: SmolStr::new("eps"),
            exponents: BTreeMap::from([(SmolStr::new("h"), 1), (SmolStr::new("J"), -1)]),
        },
        ScaleLaw {
            var: SmolStr::new("J"),
            exponents: BTreeMap::from([(SmolStr::new("t"), 2)]),
        },
    ];
    let joint_o1 = vec![ScaleLaw {
        var: SmolStr::new("h"),
        exponents: BTreeMap::from([(SmolStr::new("t"), 2)]),
    }];
    let o1_err = sw
        .compose_with_substitution(
            &Err::perturbative(Trunc::box_trunc(&[("t", 5)])),
            &Trunc::box_trunc(&[("eps", 3)]),
            &subs_o1,
            &joint_o1,
        )
        .expect_err("order-1 substituted parameter must not be silently dropped");
    assert_eq!(o1_err.power, 0);

    // 3. Long substitution chain (>8 steps) ending in t^{-1} must still be caught, and cycles rejected.
    let mut long_chain = Vec::new();
    for k in 0..10 {
        let next = if k == 9 {
            BTreeMap::from([(SmolStr::new("t"), -1)])
        } else {
            BTreeMap::from([(SmolStr::new(format!("p{}", k + 1)), 1)])
        };
        long_chain.push(ScaleLaw {
            var: SmolStr::new(format!("p{k}")),
            exponents: next,
        });
    }
    let deep_err = sw
        .compose_with_substitution(
            &Err::perturbative(Trunc::box_trunc(&[("t", 4)])),
            &Trunc::box_trunc(&[("p0", 2)]),
            &long_chain,
            &[],
        )
        .expect_err("10-step chain ending in t^{-1} must still detect negative power");
    assert_eq!(deep_err.singular_var, "t");
    assert_eq!(deep_err.power, -1);

    let cycle = vec![
        ScaleLaw {
            var: SmolStr::new("a"),
            exponents: BTreeMap::from([(SmolStr::new("b"), 1)]),
        },
        ScaleLaw {
            var: SmolStr::new("b"),
            exponents: BTreeMap::from([(SmolStr::new("a"), 1)]),
        },
    ];
    assert!(
        sw.compose_with_substitution(
            &Err::perturbative(Trunc::box_trunc(&[("t", 4)])),
            &Trunc::box_trunc(&[("a", 2)]),
            &cycle,
            &[],
        )
        .is_err()
    );

    // 4. Quantified realization parameter `x` must NOT capture a Hermitian target generator `x`,
    //    and a law parameter `x` must shadow a theory `def x` instead of substituting `def x`.
    let skolem_capture = "\
theory Src {
    obj H
    rule all_herm(x : H -> H) : adj(x) ~> x @ exact
}
theory Dst {
    obj H
    gen x : H -> H Hermitian
}
realize BadSkolem : Src -> Dst {
    obj H => H
}
";
    let cap_res = CompileSession::from_source("skolem_capture.weyl", skolem_capture).check();
    assert!(
        cap_res
            .diagnostics
            .iter()
            .any(|d| d.message.contains("C0307")),
        "quantified parameter x must not inherit Hermiticity from target generator x: {:?}",
        cap_res.diagnostics
    );

    let shadow_def = "\
theory Src {
    obj H
    def x := id(H)
    rule all_id(x : H -> H) : x ~> id(H) @ exact
}
theory Dst {
    obj H
}
realize BadShadow : Src -> Dst {
    obj H => H
}
";
    let shadow_res = CompileSession::from_source("shadow_def.weyl", shadow_def).check();
    assert!(
        shadow_res
            .diagnostics
            .iter()
            .any(|d| d.message.contains("C0307")),
        "bound law parameter x must not expand to `def x := id(H)`: {:?}",
        shadow_res.diagnostics
    );

    // 5. Parameter-eliminating target rule `f ; z ~> f` must still compile its forward direction.
    let param_elim = "\
theory Src {
    obj H
    gen g : H -> H
    rule absorb(y : H -> H) : g ; y ~> g @ exact
}
theory Dst {
    obj H
    gen f : H -> H
    rule absorb(z : H -> H) : f ; z ~> f @ exact
}
realize GoodElim : Src -> Dst {
    obj H => H
    gen g => f
}
";
    let elim_res = CompileSession::from_source("param_elim.weyl", param_elim).check();
    assert!(
        !elim_res.has_errors(),
        "parameter-eliminating rule must discharge forward direction cleanly: {:?}",
        elim_res.diagnostics
    );

    // 6. Negative power of a stage-2 small parameter (`eps = t / h` with stage2 in `(eps, h)`)
    //    must be rejected rather than silently dropping `h^{-1}`.
    let stage2_neg = sw
        .compose_with_substitution(
            &Err::perturbative(Trunc::box_trunc(&[("t", 4)])),
            &Trunc::box_trunc(&[("eps", 2), ("h", 2)]),
            &[ScaleLaw {
                var: SmolStr::new("eps"),
                exponents: BTreeMap::from([(SmolStr::new("t"), 1), (SmolStr::new("h"), -1)]),
            }],
            &[],
        )
        .expect_err("eps = t/h with h a stage-2 small parameter must reject h^{-1}");
    assert_eq!(stage2_neg.singular_var, "h");
    assert_eq!(stage2_neg.power, -1);

    // 7. Omitting a UV generator (T_x) from an anchor must NOT bypass equivariance when the
    //    IR field is odd under φ(T_x).
    let hom = weyl_hir::SymmetryHom {
        uv_group: SmolStr::new("T_x"),
        ir_group: SmolStr::new("chiral"),
        uv_generators: BTreeMap::from([(
            SmolStr::new("T_x"),
            weyl_hir::SymmetryGenKind::LatticeTranslation {
                axis: SmolStr::new("x"),
            },
        )]),
        ir_generators: BTreeMap::from([(
            SmolStr::new("chiral"),
            weyl_hir::SymmetryGenKind::Internal,
        )]),
        generator_images: BTreeMap::from([(SmolStr::new("T_x"), Some(SmolStr::new("chiral")))]),
        emergent_ir_generators: vec![],
    };
    let omitted_anchor = weyl_hir::OperatorAnchor {
        uv_name: SmolStr::new("O_omitted_tx"),
        gauge_invariant: true,
        uv_charges: BTreeMap::new(),
        support: weyl_hir::SupportClass::Local,
        herm: weyl_types::Herm::Herm,
        ir_expansion: vec![weyl_hir::IrFieldTerm {
            name: SmolStr::new("n_z"),
            ir_charges: BTreeMap::from([(SmolStr::new("chiral"), -1)]),
            support: weyl_hir::SupportClass::Local,
            herm: weyl_types::Herm::Herm,
            scaling_dim: None,
        }],
    };
    let scaling = TheoryMorphism::ScalingLimit {
        model: SmolStr::new("M"),
        theorem: None,
    };
    assert!(
        scaling
            .validate_anchors(&hom, std::slice::from_ref(&omitted_anchor))
            .is_err(),
        "omitting T_x from uv_charges must not bypass φ(T_x) equivariance"
    );

    // 8. Spinless 4-site fermion chain (even mode count 4, 1 mode per site) must be rejected by
    //    sw_ground_energy rather than misinterpreted as 2 spin-doublet sites.
    let spinless = "\
units  U = 1
given  Λ : open chain of 4 sites
given  c : fermion on vertices(Λ)
given  U : energy
given  t : small parameter
define H₀ ≔ U (c†_1 c_1 + c†_2 c_2)
define V  ≔ − t (c†_1 c_2 + c†_2 c_1 + c†_2 c_3 + c†_3 c_2 + c†_3 c_4 + c†_4 c_3)
define H  ≔ H₀ + V
expand H_eff ≔ SW of H around H₀ to O(t³)
define e2 ≔ sw_ground_energy(H_eff, 2)
";
    let spinless_res = CompileSession::from_source("spinless.weyl", spinless).check();
    assert!(
        spinless_res.has_errors(),
        "4-site spinless fermion chain must not pass as 2 spin-doublet sites"
    );

    // 9. Target `def x := id(H)` referenced in `gen g => x` must NOT be captured by quantified
    //    source law parameter `x` (`rule all_eq(x : H -> H) : x ~> g`).
    let image_capture = "\
theory Src {
    obj H
    gen g : H -> H
    rule all_eq(x : H -> H) : x ~> g @ exact
}
theory Dst {
    obj H
    def x := id(H)
}
realize BadImgCapture : Src -> Dst {
    obj H => H
    gen g => x
}
";
    let img_cap_res = CompileSession::from_source("img_cap.weyl", image_capture).check();
    assert!(
        img_cap_res
            .diagnostics
            .iter()
            .any(|d| d.message.contains("C0307")),
        "generator image referencing target def x must not be captured by law param x: {:?}",
        img_cap_res.diagnostics
    );

    // 10. Stage-1 truncation `O(h²)` with joint scaling `h ~ t³` and stage-2 `O(t⁸)` must compose
    //     to `O(t⁶)` (applying joint scaling to both stages).
    let stage1_joint = sw
        .compose_with_substitution(
            &Err::perturbative(Trunc::box_trunc(&[("h", 2)])),
            &Trunc::box_trunc(&[("t", 8)]),
            &[],
            &[ScaleLaw {
                var: SmolStr::new("h"),
                exponents: BTreeMap::from([(SmolStr::new("t"), 3)]),
            }],
        )
        .expect("stage-1 joint scaling composes cleanly");
    assert_eq!(stage1_joint.trunc, Trunc::box_trunc(&[("t", 6)]));

    // 11. Homomorphism image naming an undeclared IR generator must be rejected.
    let bad_hom = weyl_hir::SymmetryHom {
        uv_group: SmolStr::new("T_x"),
        ir_group: SmolStr::new("chiral"),
        uv_generators: BTreeMap::from([(
            SmolStr::new("T_x"),
            weyl_hir::SymmetryGenKind::LatticeTranslation {
                axis: SmolStr::new("x"),
            },
        )]),
        ir_generators: BTreeMap::from([(
            SmolStr::new("chiral"),
            weyl_hir::SymmetryGenKind::Internal,
        )]),
        generator_images: BTreeMap::from([(SmolStr::new("T_x"), Some(SmolStr::new("chirl_typo")))]),
        emergent_ir_generators: vec![],
    };
    let neutral_anchor = weyl_hir::OperatorAnchor {
        uv_name: SmolStr::new("O_neutral"),
        gauge_invariant: true,
        uv_charges: BTreeMap::from([(SmolStr::new("T_x"), 1)]),
        support: weyl_hir::SupportClass::Local,
        herm: weyl_types::Herm::Herm,
        ir_expansion: vec![weyl_hir::IrFieldTerm {
            name: SmolStr::new("eps"),
            ir_charges: BTreeMap::from([(SmolStr::new("chiral"), -1)]),
            support: weyl_hir::SupportClass::Local,
            herm: weyl_types::Herm::Herm,
            scaling_dim: None,
        }],
    };
    assert!(
        scaling
            .validate_anchors(&bad_hom, std::slice::from_ref(&neutral_anchor))
            .is_err(),
        "undeclared IR generator in φ must be rejected"
    );

    // 12. Model whose vacuum has strictly lower H₀ energy than the one-fermion-per-site sector
    //     must be rejected by sw_ground_energy instead of returning an excited-sector energy.
    let excited_p0 = "\
units  U = 1
given  Λ : open chain of 1 site
given  c↑, c↓ : fermion on vertices(Λ)
given  U : energy
given  t : small parameter
given  𝒮 : spin rotations of (c↑, c↓)
define H₀ ≔ U (c↑†_1 c↑_1 + 2 c↓†_1 c↓_1)
define V  ≔ t (c↑†_1 c↓_1 + c↓†_1 c↑_1)
define H  ≔ H₀ + V
expand H_eff ≔ SW of H around H₀ to O(t³)
define e0 ≔ sw_ground_energy(H_eff, 0)
";
    assert!(
        CompileSession::from_source("excited_p0.weyl", excited_p0)
            .run_pipeline()
            .is_err(),
        "P₀ sector strictly above Fock vacuum energy must not be reported as ground state"
    );
}

#[test]
fn symtft_closed_loop_five_benchmark_categories_and_mpo_realizations() {
    let closed_loop_src = CLOSED_LOOP_SRC;
    let session = CompileSession::from_source("examples/symtft_closed_loop.weyl", closed_loop_src);
    let checked = session.check();
    assert!(
        !checked.has_errors(),
        "symtft_closed_loop.weyl check failed:\n{}",
        session.render_diagnostics(&checked.diagnostics)
    );
    let report = session.run_pipeline().unwrap_or_else(|d| {
        panic!(
            "symtft_closed_loop.weyl pipeline failed:\n{}",
            session.render_diagnostics(&d)
        )
    });

    let find = |name: &str| {
        report
            .symtft_analyses
            .iter()
            .find(|a| a.transform == name)
            .unwrap_or_else(|| panic!("missing SymTFT analysis `{name}`"))
    };

    // 1. D(Z2)
    let z2_e = find("Z2_Electric");
    assert!(z2_e.admissible && z2_e.boundary_category == "Vec(Z2)" && !z2_e.non_invertible);
    let z2_m = find("Z2_Magnetic");
    assert!(z2_m.admissible && z2_m.boundary_category == "Rep(Z2)" && !z2_m.non_invertible);
    let z2_em = find("Z2_EM");
    assert!(z2_em.admissible && z2_em.boundary_category.contains("Kramers-Wannier"));

    // 2. D^omega(Z2) (Double Semion)
    let ds_ok = find("DS_Dirichlet");
    assert!(
        ds_ok.admissible
            && ds_ok.boundary_category == "Vec_omega(Z2)"
            && ds_ok.lagrangian_algebra_count == 1
    );
    let ds_obs = find("DS_Obstructed");
    assert!(!ds_obs.admissible && ds_obs.detail.contains("obstruction"));
    let ds_no_em = find("DS_NoEM");
    assert!(!ds_no_em.admissible && ds_no_em.detail.contains("obstruction"));

    // 3. D(S3) (non-abelian condensation + non-invertible Rep(S3) + C <-> D autoequivalence)
    let s3_e = find("S3_Electric");
    assert!(
        s3_e.admissible
            && s3_e.boundary_category == "Vec(S3)"
            && s3_e.bulk_anyon_count == 8
            && s3_e.lagrangian_algebra_count == 4
            && !s3_e.non_invertible
    );
    let s3_m = find("S3_Magnetic");
    assert!(
        s3_m.admissible
            && s3_m.boundary_category == "Rep(S3)"
            && s3_m.non_invertible
            && s3_m.branching_map.iter().any(|b| b == "F -> 1 + σ")
    );
    let s3_f = find("S3_FermionObs");
    assert!(!s3_f.admissible);
    let s3_auto = find("S3_Auto");
    assert!(
        s3_auto.admissible && s3_auto.algebra.iter().any(|a| a == "C -> D"),
        "expected verified C <-> D autoequivalence, got {s3_auto:?}"
    );

    // 4. Z(Fibonacci) = Fib ⊠ Fib̄
    let fib_diag = find("Fib_Diag");
    assert!(
        fib_diag.admissible
            && fib_diag.boundary_category == "Fibonacci"
            && fib_diag.non_invertible
            && fib_diag.bulk_anyon_count == 4
            && fib_diag.lagrangian_algebra_count == 1
    );
    let fib_obs = find("Fib_ChiralObs");
    assert!(!fib_obs.admissible);

    // 5. Z(Ising) = Ising ⊠ Isinḡ
    let ising_diag = find("Ising_Diag");
    assert!(
        ising_diag.admissible
            && ising_diag.boundary_category == "Ising"
            && ising_diag.non_invertible
            && ising_diag.bulk_anyon_count == 9
            && ising_diag.lagrangian_algebra_count == 1
    );
    let ising_obs = find("Ising_FermObs");
    assert!(!ising_obs.admissible);

    // Verify Rep(S3) MPO derivation executed cleanly.
    let rep_deriv = report
        .core_derivations
        .iter()
        .find(|d| d.name == "rep_s3_mpo_transport")
        .expect("rep_s3_mpo_transport");
    assert!(rep_deriv.final_grade.is_exact());
    assert_eq!(
        format_term(&rep_deriv.result, FormatStyle::Ascii),
        "(O_sigma ; O_sigma)"
    );

    // End-to-end Fibonacci Levin-Wen string-net + MPO realization closed loop.
    let fib_levin_wen = "\
given  𝒞 : fusion category Fibonacci
given  Λ : honeycomb lattice on a torus (circumference 2, height 2)
given  q : StringNet<𝒞> on edges(Λ)
define H ≔ LevinWen(𝒞, Λ)
claim  H : Hermitian
claim  all terms of H commute
claim  dim ground space of H = 4

theory Bdy_Fib {
    obj 1, eta
    gen L_tau : eta -> eta Hermitian
    rel fib_fusion : L_tau ; L_tau = id(eta) + L_tau
}

realize Fib_MPO_Bridge : Bdy_Fib -> SurfaceModel {
    obj eta => Hilbert
    gen L_tau => O_tau
}
";
    let fib_s = CompileSession::from_source("fib_closed.weyl", fib_levin_wen);
    let fib_chk = fib_s.check();
    assert!(
        !fib_chk.has_errors(),
        "Fibonacci Levin-Wen + MPO bridge failed:\n{}",
        fib_s.render_diagnostics(&fib_chk.diagnostics)
    );
    let fib_rep = fib_s.run_pipeline().expect("Fibonacci Levin-Wen runs");
    assert_eq!(fib_rep.status(), "completed");

    // End-to-end Ising MPO realization closed loop.
    let ising_mpo = "\
given  𝒞 : fusion category Ising

theory Bdy_Ising {
    obj 1, eta
    gen L_sigma : eta -> eta Hermitian
    gen L_psi   : eta -> eta Hermitian unitary
    rel psi_sq    : L_psi ; L_psi = id(eta)
    rel sigma_psi : L_sigma ; L_psi = L_sigma
    rel psi_sigma : L_psi ; L_sigma = L_sigma
    rel sigma_sq  : L_sigma ; L_sigma = id(eta) + L_psi
}

realize Ising_MPO_Bridge : Bdy_Ising -> SurfaceModel {
    obj eta => Hilbert
    gen L_sigma => O_sigma
    gen L_psi => O_psi
}
";
    let ising_s = CompileSession::from_source("ising_closed.weyl", ising_mpo);
    let ising_chk = ising_s.check();
    assert!(
        !ising_chk.has_errors(),
        "Ising MPO bridge failed:\n{}",
        ising_s.render_diagnostics(&ising_chk.diagnostics)
    );
    assert!(ising_s.run_pipeline().is_ok());

    // Adversarial 1: False Fibonacci MPO fusion relation (L_tau^2 = 1) must fail C0307.
    let bad_fib_mpo = fib_levin_wen.replace(
        "rel fib_fusion : L_tau ; L_tau = id(eta) + L_tau",
        "rel fib_fusion : L_tau ; L_tau = id(eta)",
    );
    let bad_fib_chk = CompileSession::from_source("bad_fib_mpo.weyl", &bad_fib_mpo).check();
    assert!(
        bad_fib_chk
            .diagnostics
            .iter()
            .any(|d| d.message.contains("C0307")),
        "false Fibonacci MPO relation must be rejected with C0307: {:?}",
        bad_fib_chk.diagnostics
    );

    // Adversarial 2: False Ising MPO fusion relation (L_sigma^2 = 1 + L_sigma) must fail C0307.
    let bad_ising_mpo = ising_mpo.replace(
        "rel sigma_sq  : L_sigma ; L_sigma = id(eta) + L_psi",
        "rel sigma_sq  : L_sigma ; L_sigma = id(eta) + L_sigma",
    );
    let bad_ising_chk = CompileSession::from_source("bad_ising_mpo.weyl", &bad_ising_mpo).check();
    assert!(
        bad_ising_chk
            .diagnostics
            .iter()
            .any(|d| d.message.contains("C0307")),
        "false Ising MPO relation must be rejected with C0307: {:?}",
        bad_ising_chk.diagnostics
    );

    // Adversarial 3: False Rep(S3) MPO fusion relation (L_sigma^2 = 1 + L_eps) must fail C0307.
    let bad_rep_s3 = closed_loop_src.replace(
        "rel sigma_fusion   : L_sigma ; L_sigma = id(eta) + L_eps + L_sigma",
        "rel sigma_fusion   : L_sigma ; L_sigma = id(eta) + L_eps",
    );
    let bad_rep_chk = CompileSession::from_source("bad_rep_s3.weyl", &bad_rep_s3).check();
    assert!(
        bad_rep_chk
            .diagnostics
            .iter()
            .any(|d| d.message.contains("C0307")),
        "false Rep(S3) MPO relation must be rejected with C0307: {:?}",
        bad_rep_chk.diagnostics
    );

    // Adversarial 4: False numeric `@ exact` braided R-move rule in a `carrier fusion(Fibonacci)`
    // theory must be refuted directly by exact comb-basis morphism evaluation.
    let bad_fib_r = "\
theory BadFib {
    carrier fusion(Fibonacci)
    obj 1, tau
    gen v : tau * tau -> tau
    rule bogus_r : braid(tau, tau) ; v ~> scale(2, v) @ exact
}
";
    let bad_r_res = CompileSession::from_source("bad_fib_r.weyl", bad_fib_r).run_pipeline();
    assert!(
        bad_r_res.is_err(),
        "false numeric @ exact R-move rule in carrier fusion(Fibonacci) must be refuted"
    );

    // Adversarial 5: Condensation realization disagreeing with the Lagrangian algebra
    // (declaring condense {1, e} while mapping m => I) must be rejected as REALIZATION_MISMATCH.
    let bad_cond_realize = "\
theory Bulk { carrier drinfeld(Z2) obj 1, e, m, f }
theory Bdy  { obj 1, eta }
realize WrongMap : Bulk -> Bdy {
    obj e => eta
    obj m => I
}
transform T : Bulk -> Bdy = condense {1, e}
";
    let bad_cr_rep = CompileSession::from_source("bad_cr.weyl", bad_cond_realize)
        .run_pipeline()
        .unwrap();
    assert!(
        !bad_cr_rep.symtft_analyses[0].admissible
            && bad_cr_rep.symtft_analyses[0].boundary_category == "REALIZATION_MISMATCH",
        "realization contradicting condensed algebra must fail: {:?}",
        bad_cr_rep.symtft_analyses[0]
    );

    // Adversarial 6: Invalid D(S3) autoequivalence swapping B (boson, d=1) with E (fermion, d=3)
    // must be rejected on spin/S invariance.
    let bad_s3_swap = "\
theory Bulk { carrier drinfeld(S3) obj A, B, C, D, E, F, G, H }
realize BadSwap : Bulk -> Bulk {
    obj B => E
    obj E => B
}
transform T : Bulk -> Bulk = dual BadSwap
";
    let bad_swap_rep = CompileSession::from_source("bad_s3_swap.weyl", bad_s3_swap)
        .run_pipeline()
        .unwrap();
    assert!(
        !bad_swap_rep.symtft_analyses[0].admissible,
        "invalid D(S3) permutation B <-> E must be obstructed: {:?}",
        bad_swap_rep.symtft_analyses[0]
    );

    // Adversarial 7: Incomplete D(S3) electric algebra {A, B, C} (missing multiplicity 2*C)
    // must be obstructed (d_A = 4 != 6).
    let incomplete_s3 = "\
theory Bulk { carrier drinfeld(S3) obj A, B, C, D, E, F, G, H }
theory Bdy  { obj 1 }
transform T : Bulk -> Bdy = condense {A, B, C}
";
    let inc_s3_rep = CompileSession::from_source("inc_s3.weyl", incomplete_s3)
        .run_pipeline()
        .unwrap();
    assert!(
        !inc_s3_rep.symtft_analyses[0].admissible,
        "incomplete D(S3) algebra {{A, B, C}} (missing 2*C) must be obstructed: {:?}",
        inc_s3_rep.symtft_analyses[0]
    );
    assert_eq!(inc_s3_rep.status(), "obstructed");

    // Adversarial 8: Explicit duality mapping a non-trivial anyon to unit `I` or composite `e * m`
    // must be rejected as obstructed rather than silently dropped.
    for (label, rhs) in [("unit_collapse", "I"), ("composite_image", "e * m")] {
        let bad_dual = format!(
            "\
theory Bulk {{ carrier drinfeld(Z2) obj 1, e, m, f }}
realize BadDual : Bulk -> Bulk {{
    obj e => {rhs}
}}
transform T : Bulk -> Bulk = dual BadDual
"
        );
        let rep = CompileSession::from_source(format!("{label}.weyl"), &bad_dual)
            .run_pipeline()
            .unwrap();
        assert!(
            !rep.symtft_analyses[0].admissible,
            "explicit duality `{label}` (`obj e => {rhs}`) must be obstructed: {:?}",
            rep.symtft_analyses[0]
        );
        assert_eq!(rep.status(), "obstructed");
    }

    // Mixed exact + Core program must not mark `exact.pure == true` so CLI `run` executes Core.
    assert!(
        !fib_chk.exact.pure,
        "mixed exact + Core program must not be marked exact.pure"
    );

    // Adversarial 9: Multiple fusion categories declared together (Fibonacci before Ising)
    // must keep each MPO generator bound to its own fusion carrier (no cross-carrier
    // mis-evaluation or out-of-bounds panic on `adj(O_psi)`).
    let multi_cat_ok = "\
given C1 : fusion category Fibonacci
given C2 : fusion category Ising

theory Bdy_Ising_Only {
    obj eta
    gen L_sigma : eta -> eta Hermitian
    gen L_psi   : eta -> eta Hermitian unitary
    rel psi_adj   : adj(L_psi) = L_psi
    rel psi_sq    : L_psi ; L_psi = id(eta)
    rel sigma_sq  : L_sigma ; L_sigma = id(eta) + L_psi
}

realize Ising_In_Multi : Bdy_Ising_Only -> SurfaceModel {
    obj eta => Hilbert
    gen L_sigma => O_sigma
    gen L_psi => O_psi
}
";
    let multi_chk = CompileSession::from_source("multi_cat.weyl", multi_cat_ok).check();
    assert!(
        !multi_chk.has_errors(),
        "Ising MPO bridge with Fibonacci declared first must succeed:\n{}",
        CompileSession::from_source("multi_cat.weyl", multi_cat_ok)
            .render_diagnostics(&multi_chk.diagnostics)
    );

    // Adversarial 10: Non-self-dual pointed Z3 MPO loops `O_g1`, `O_g2` must NOT be Hermitian:
    // `adj(O_g1) = O_g1` must be rejected with C0307, while `adj(O_g1) = O_g2` must succeed.
    let z3_bad_herm = "\
given C : fusion category Vec(Z3)

theory Z3_Wrong {
    obj eta
    gen G1 : eta -> eta unitary
    rel bad_herm : adj(G1) = G1
}

realize Z3_Bad : Z3_Wrong -> SurfaceModel {
    obj eta => Hilbert
    gen G1 => O_g1
}
";
    let z3_bad_chk = CompileSession::from_source("z3_bad.weyl", z3_bad_herm).check();
    assert!(
        z3_bad_chk
            .diagnostics
            .iter()
            .any(|d| d.message.contains("C0307")),
        "adj(O_g1) = O_g1 in Vec(Z3) must be rejected with C0307: {:?}",
        z3_bad_chk.diagnostics
    );

    let z3_good = "\
given C : fusion category Vec(Z3)

theory Z3_Ok {
    obj eta
    gen G1 : eta -> eta unitary
    gen G2 : eta -> eta unitary
    rel adj_dual : adj(G1) = G2
    rel cube     : G1 ; G1 ; G1 = id(eta)
}

realize Z3_Good : Z3_Ok -> SurfaceModel {
    obj eta => Hilbert
    gen G1 => O_g1
    gen G2 => O_g2
}
";
    let z3_good_chk = CompileSession::from_source("z3_good.weyl", z3_good).check();
    assert!(
        !z3_good_chk.has_errors(),
        "valid Vec(Z3) adjoint relation adj(O_g1) = O_g2 must pass: {:?}",
        z3_good_chk.diagnostics
    );

    // Adversarial 11: Condensation realization consistency must normalize monoidal objects
    // (`I * I` = `I`), accepting `e => I * I` and rejecting confined `m => I * I`.
    let norm_unit_ok = "\
theory Bulk { carrier drinfeld(Z2) obj 1, e, m, f }
theory Bdy  { obj 1, eta }
realize OkMap : Bulk -> Bdy {
    obj e => I * I
    obj m => eta
}
transform T : Bulk -> Bdy = condense {1, e}
";
    let rep_ok = CompileSession::from_source("norm_ok.weyl", norm_unit_ok)
        .run_pipeline()
        .unwrap();
    assert!(
        rep_ok.symtft_analyses[0].admissible,
        "monoidal `e => I * I` must be accepted as 1 unit summand: {:?}",
        rep_ok.symtft_analyses[0]
    );

    let norm_unit_bad = "\
theory Bulk { carrier drinfeld(Z2) obj 1, e, m, f }
theory Bdy  { obj 1, eta }
realize BadMap : Bulk -> Bdy {
    obj e => I
    obj m => I * I
}
transform T : Bulk -> Bdy = condense {1, e}
";
    let rep_bad = CompileSession::from_source("norm_bad.weyl", norm_unit_bad)
        .run_pipeline()
        .unwrap();
    assert!(
        !rep_bad.symtft_analyses[0].admissible
            && rep_bad.symtft_analyses[0].boundary_category == "REALIZATION_MISMATCH",
        "confined `m => I * I` must be rejected as REALIZATION_MISMATCH: {:?}",
        rep_bad.symtft_analyses[0]
    );

    // Adversarial 12: Condensation on a fusion-category carrier (not a modular Drinfeld center)
    // must be rejected during execution.
    let fib_condense_exec = "\
theory Fib {
    carrier fusion(Fibonacci)
    obj 1, tau
}
theory Bdy { obj 1 }
transform BadC : Fib -> Bdy = condense {1, tau}
derive d in Fib from id(1) {
    transform(BadC)
}
";
    let fib_c_err = CompileSession::from_source("fib_c.weyl", fib_condense_exec)
        .run_pipeline()
        .expect_err("condense on fusion category carrier must fail execution");
    assert!(
        fib_c_err
            .iter()
            .any(|d| d.message.contains("fusion category")),
        "unexpected error: {fib_c_err:?}"
    );

    // Adversarial 13: Executing non-abelian condensation `condense {A, B, 2*C}` on D(S3)
    // without an explicit `realize` must fail rather than silently mapping `id(C)` -> `id(I)`.
    let s3_no_real = "\
theory S3Bulk {
    carrier drinfeld(S3)
    obj A, B, C, D, E, F, G, H
}
theory Bdy { obj 1 }
transform S3E : S3Bulk -> Bdy = condense {A, B, 2*C}
derive d in S3Bulk from id(C) {
    transform(S3E)
}
";
    let s3_err = CompileSession::from_source("s3_no_real.weyl", s3_no_real)
        .run_pipeline()
        .expect_err(
            "non-abelian condensation without realize must not silently drop multiplicities",
        );
    assert!(
        s3_err
            .iter()
            .any(|d| d.message.contains("explicit `realize`")),
        "unexpected error: {s3_err:?}"
    );

    // Adversarial 14: A named algebra is the algebra it names: `condense {A_Vec}` acts on
    // `id(e)` exactly as `condense {1, e}` does, and never leaves it uncondensed.
    for algebra in ["A_Vec", "1, e"] {
        let source = format!(
            "\
theory Bulk {{
    carrier drinfeld(Z2)
    obj 1, e, m, f
}}
theory Bdy {{ obj 1, e }}
transform T : Bulk -> Bdy = condense {{{algebra}}}
derive d in Bulk from id(e) {{
    transform(T)
}}
"
        );
        let report = CompileSession::from_source("alias_no_real.weyl", source)
            .run_pipeline()
            .unwrap_or_else(|e| panic!("condense {{{algebra}}} must execute: {e:?}"));
        assert_eq!(
            format_term(&report.core_derivations[0].result, FormatStyle::Ascii),
            "id(I)"
        );
    }

    // Adversarial 15: Identity `realize EM` on D(Z2) must be rejected by `analyze_core_module`
    // (consistent with `apply_core_transform` requiring a nontrivial involutive boundary swap).
    let id_em = "\
theory Bulk {
    carrier drinfeld(Z2)
    obj 1, e, m, f
}
realize EM : Bulk -> Bulk {
    obj e => e
    obj m => m
    obj f => f
}
transform Swap : Bulk -> Bulk = dual EM
";
    let id_em_rep = CompileSession::from_source("id_em.weyl", id_em)
        .run_pipeline()
        .unwrap();
    assert!(
        !id_em_rep.symtft_analyses[0].admissible,
        "identity EM realization must NOT be reported admissible: {:?}",
        id_em_rep.symtft_analyses[0]
    );
    assert_eq!(id_em_rep.status(), "obstructed");

    // Adversarial 16: Declaring a large pointed fusion category `Vec(Z32)` without MPO equations
    // must check quickly without allocating 32³ MPO sectors.
    let large_pointed = "given C : fusion category Vec(Z32)\n";
    let lp_chk = CompileSession::from_source("large_pointed.weyl", large_pointed).check();
    assert!(
        !lp_chk.has_errors(),
        "Vec(Z32) declaration without MPO equations must check cleanly: {:?}",
        lp_chk.diagnostics
    );

    // Adversarial 17: Separate electric and magnetic realizations sharing the same `(Bulk, Bdy)`
    // endpoints must each match their corresponding condensation, AND `condense {Dirichlet}` must
    // select the matching electric realization during execution.
    let dual_realizations = "\
theory Bulk {
    carrier drinfeld(Z2)
    obj 1, e, m, f
}
theory Bdy { obj 1, eta }
realize R_Elec : Bulk -> Bdy {
    obj e => I
    obj m => eta
}
realize R_Mag : Bulk -> Bdy {
    obj e => eta
    obj m => I
}
transform T_Elec : Bulk -> Bdy = condense {Dirichlet}
transform T_Mag  : Bulk -> Bdy = condense {Neumann}
derive d_elec in Bulk from id(e) {
    transform(T_Elec)
}
derive d_mag in Bulk from id(m) {
    transform(T_Mag)
}
";
    let dr_rep = CompileSession::from_source("dual_reals.weyl", dual_realizations)
        .run_pipeline()
        .unwrap();
    assert!(
        dr_rep.symtft_analyses.iter().all(|a| a.admissible),
        "separate electric & magnetic realizations on same endpoints must both pass: {:?}",
        dr_rep.symtft_analyses
    );
    assert_eq!(
        format_term(&dr_rep.core_derivations[0].result, FormatStyle::Ascii),
        "id(I)"
    );
    assert_eq!(
        format_term(&dr_rep.core_derivations[1].result, FormatStyle::Ascii),
        "id(I)"
    );

    // Adversarial 18: Mapping an indexed source generator `g[i]` to a 0-arity constant target
    // generator `c` must preserve arity (not append `[0]` and fail with C0106).
    let const_img_real = "\
theory Src {
    obj A
    gen g[i] : A -> A
}
theory Dst {
    obj B
    gen c : B -> B
}
realize Collapse : Src -> Dst {
    obj A => B
    gen g => c
}
derive d in Src from g[0] {
    realize(Collapse)
}
";
    let ci_rep = CompileSession::from_source("const_img.weyl", const_img_real)
        .run_pipeline()
        .unwrap();
    assert_eq!(
        format_term(&ci_rep.core_derivations[0].result, FormatStyle::Ascii),
        "c"
    );

    // Adversarial 19: When an earlier realization maps BOTH `e => I` and `m => I` (inconsistent
    // with `{1, e}`) and a second realization maps `e => I, m => eta`, execution MUST use the
    // verified second realization (so `id(m)` becomes `id(eta)`, NOT `id(I)`).
    let two_reals_first_bad = "\
theory Bulk {
    carrier drinfeld(Z2)
    obj 1, e, m, f
}
theory Bdy { obj 1, eta }
realize BadBoth : Bulk -> Bdy {
    obj e => I
    obj m => I
}
realize GoodElec : Bulk -> Bdy {
    obj e => I
    obj m => eta
}
transform T_E : Bulk -> Bdy = condense {1, e}
derive d_m in Bulk from id(m) {
    transform(T_E)
}
";
    let fb_rep = CompileSession::from_source("first_bad.weyl", two_reals_first_bad)
        .run_pipeline()
        .unwrap();
    assert_eq!(
        format_term(&fb_rep.core_derivations[0].result, FormatStyle::Ascii),
        "id(eta)"
    );

    // Adversarial 20: `drinfeld(V4)` resolves to Klein four-group `Z2 × Z2` (16 anyons,
    // non-cyclic so no misleading cyclic `e2` label), `drinfeld_twisted(Z2, 4294967296)` is
    // rejected at parse time on u32 overflow, and `double(Vec(Z32xZ32))` is bounded before OOM.
    let v4_src = "\
theory V4Bulk { carrier drinfeld(V4) obj 1 }
theory Bdy { obj 1 }
transform T_V4 : V4Bulk -> Bdy = condense {A_Vec}
";
    let v4_rep = CompileSession::from_source("v4.weyl", v4_src)
        .run_pipeline()
        .unwrap();
    assert!(
        v4_rep.symtft_analyses[0].admissible && v4_rep.symtft_analyses[0].bulk_anyon_count == 16,
        "drinfeld(V4) must verify cleanly with 16 anyons: {:?}",
        v4_rep.symtft_analyses[0]
    );
    let overflow_src = "theory Bad { carrier drinfeld_twisted(Z2, 4294967296) obj 1 }\n";
    assert!(
        CompileSession::from_source("overflow.weyl", overflow_src)
            .check()
            .has_errors(),
        "cohomology coordinate exceeding u32 must fail parsing"
    );
    let huge_double = "\
theory Huge { carrier double(Vec(Z32xZ32)) obj 1 }
theory Bdy { obj 1 }
transform T : Huge -> Bdy = condense {A_Vec}
";
    let huge_rep = CompileSession::from_source("huge.weyl", huge_double)
        .run_pipeline()
        .unwrap();
    assert!(
        !huge_rep.symtft_analyses[0].admissible
            && huge_rep.symtft_analyses[0].detail.contains("bounded"),
        "double(Vec(Z32xZ32)) must be rejected cleanly by size bound: {:?}",
        huge_rep.symtft_analyses[0]
    );

    // Adversarial 21: Realization omitting condensed object `e` (mapping only `m => eta`) on
    // `D(Z2)` electric condensation `{1, e}` must be rejected as `REALIZATION_MISMATCH`.
    let omitted_condensed = "\
theory Bulk {
    carrier drinfeld(Z2)
    obj 1, e, m, f
}
theory Bdy { obj 1, e, eta }
realize Incomplete : Bulk -> Bdy {
    obj m => eta
}
transform T_E : Bulk -> Bdy = condense {1, e}
";
    let omit_rep = CompileSession::from_source("omit_e.weyl", omitted_condensed)
        .run_pipeline()
        .unwrap();
    assert!(
        !omit_rep.symtft_analyses[0].admissible
            && omit_rep.symtft_analyses[0].boundary_category == "REALIZATION_MISMATCH"
            && omit_rep.symtft_analyses[0]
                .detail
                .contains("omits condensed"),
        "realization omitting condensed bulk object `e` must be rejected: {:?}",
        omit_rep.symtft_analyses[0]
    );

    // Adversarial 22: Surface lowering substitutes bound index `i` (not imaginary unit `i`) in
    // `Σ_i i σᶻ_i`, does not double bonds on a 2-site periodic chain, and checks huge chains fast.
    let bound_i_src = "\
given Λ : open chain of 3 sites
given σ : qubit on vertices(Λ)
define H ≔ Σ_i i σᶻ_i
";
    let bi_chk = CompileSession::from_source("bound_i.weyl", bound_i_src).check();
    let h_def = &bi_chk.hir.core.theories["SurfaceModel"].defs["H"];
    let h_str = format_term(h_def, FormatStyle::Ascii);
    assert!(
        h_str.contains("scale(2") && h_str.contains("scale(3") && !h_str.contains("scale(i"),
        "bound site index `i` must substitute concrete integers 1, 2, 3, not imaginary unit: `{h_str}`"
    );

    let huge_chain = "\
given Λ : periodic chain of 1000000 sites
given σ : qubit on vertices(Λ)
define H ≔ Σ_i σᶻ_i
";
    let hc_chk = CompileSession::from_source("huge_chain.weyl", huge_chain).check();
    assert!(!hc_chk.has_errors(), "{:?}", hc_chk.diagnostics);
}

fn outcome(source: &str) -> Result<Vec<String>, usize> {
    CompileSession::from_source("rename.weyl", source)
        .run_pipeline()
        .map(|report| {
            let derived = report
                .core_derivations
                .iter()
                .map(|d| format_term(&d.result, FormatStyle::Ascii));
            let verdicts = report
                .symtft_analyses
                .iter()
                .map(|a| format!("{} {}", a.admissible, a.boundary_category));
            derived.chain(verdicts).collect()
        })
        .map_err(|errors| errors.len())
}

/// DESIGN A.8.1: a name a program chooses decides nothing.
#[test]
fn core_semantics_do_not_depend_on_chosen_names() {
    // Without modular data nothing can be condensed, whatever the object is called.
    for name in ["e", "m", "x", "f", "A"] {
        let source = format!(
            "theory Bulk {{ obj 1, {name} }}\ntheory Bdy {{ obj 1 }}\n\
             transform C : Bulk -> Bdy = condense {{1, {name}}}\n\
             derive d in Bulk from id({name}) {{ transform(C) }}\n"
        );
        let errors = CompileSession::from_source("no_bulk.weyl", source)
            .run_pipeline()
            .expect_err("nothing establishes this condensation");
        assert!(
            errors
                .iter()
                .any(|d| d.message.contains("declares no bulk")),
            "{name}: {errors:?}"
        );
    }

    // A functor is a duality for what it does, not for what it is called.
    let dual = |name: &str, map: &str| {
        outcome(&format!(
            "theory Bulk {{ carrier drinfeld(Z2) obj 1, e, m, f }}\n\
             realize {name} : Bulk -> Bulk {{\n{map}}}\n\
             transform T : Bulk -> Bulk = dual {name}\n"
        ))
    };
    let (identity, swap) = ("obj e => e\nobj m => m\n", "obj e => m\nobj m => e\n");
    let (none, exchange) = (dual("phi", identity), dual("phi", swap));
    assert!(none.as_ref().unwrap()[0].starts_with("false"), "{none:?}");
    assert!(
        exchange.as_ref().unwrap()[0].contains("Kramers-Wannier"),
        "{exchange:?}"
    );
    for name in ["em", "EM", "kw", "gauging"] {
        assert_eq!(dual(name, identity), none, "{name}");
        assert_eq!(dual(name, swap), exchange, "{name}");
    }

    // A generator is a Pauli operator because it is declared to be one.
    let square = |name: &str, algebra: &str| {
        outcome(&format!(
            "theory T {{\n    obj Q\n    gen {name} : Q -> Q {algebra}\n    \
             derive d from {name} ; {name} {{ normalize(canonical) }}\n}}\n"
        ))
        .unwrap()
    };
    for name in ["sigma.x", "sigma_x", "P"] {
        assert_eq!(square(name, "pauli(s, x)"), ["id(Q)"]);
        assert_ne!(square(name, "Hermitian"), ["id(Q)"], "{name}");
    }
}

/// The same bulk written in different ways is the same bulk, and whether it is abelian is
/// read off its anyons.
#[test]
fn bulks_have_one_representation() {
    let condense = |carrier: &str| {
        outcome(&format!(
            "theory Bulk {{ carrier {carrier} obj 1 }}\ntheory Bdy {{ obj 1 }}\n\
             transform C : Bulk -> Bdy = condense {{A_Vec}}\n\
             derive d in Bulk from id(1) {{ transform(C) }}\n"
        ))
    };
    let klein = condense("drinfeld(Z2xZ2)");
    assert_eq!(klein.as_ref().unwrap()[0], "id(I)");
    for same in [
        "drinfeld(V4)",
        "double(Vec(V4))",
        "drinfeld_twisted(Z2xZ2, 0, 0, 0)",
    ] {
        assert_eq!(condense(same), klein, "{same}");
    }
    assert_eq!(
        condense("drinfeld(Z4)").unwrap()[0],
        condense("double(Vec(Z4))").unwrap()[0]
    );
    // The generators of D(S3) do not determine the images of its two-dimensional anyons.
    assert!(condense("drinfeld(S3)").is_err());
    assert_eq!(condense("double(Rep(S3))"), condense("drinfeld(S3)"));
}

#[test]
fn fusion_carrier_normalizes_loops_and_diagrams() {
    let loops = "\
given C : fusion category Vec(Z4)
derive cube in SurfaceModel from O_g1 ; O_g1 ; O_g1 { normalize(fusion) }
derive adjoint in SurfaceModel from adj(O_g1) ; O_g2 { normalize(fusion) }
";
    assert_eq!(outcome(loops).unwrap(), ["O_g3", "O_g1"]);
    let ising = "\
given C : fusion category Ising
derive square in SurfaceModel from O_sigma ; O_sigma { normalize(fusion) }
";
    let square = outcome(ising).unwrap();
    assert!(
        square[0].contains("id(Hilbert)") && square[0].contains("O_psi"),
        "{square:?}"
    );
    let diagram = "\
theory Ising {
    carrier fusion(Ising)
    obj 1, sigma, psi
    gen p : psi * psi -> I
    derive bubble from adj(p) ; p { normalize(fusion) }
}
";
    assert_eq!(outcome(diagram).unwrap(), ["id(I)"]);
    let unknown = "theory T { obj X derive d from id(X) { normalize(nope) } }\n";
    let checked = CompileSession::from_source("nope.weyl", unknown).check();
    assert!(
        checked
            .diagnostics
            .iter()
            .any(|d| d.message.contains("`monoidal`, `canonical`, `fusion`")),
        "{:?}",
        checked.diagnostics
    );
}

#[test]
fn lean_audits_the_five_bulks_and_distinguishes_proved_obstructions() {
    if let Some(reason) = weyl_lean::lean::LeanProject::discover().unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let obstructions = [
        "DS_Obstructed",
        "DS_NoEM",
        "S3_FermionObs",
        "Fib_ChiralObs",
        "Ising_FermObs",
    ];
    let positives = CLOSED_LOOP_SRC
        .lines()
        .filter(|line| {
            let mut words = line.split_whitespace();
            words.next() != Some("transform")
                || !words
                    .next()
                    .is_some_and(|name| obstructions.contains(&name))
        })
        .collect::<Vec<_>>()
        .join("\n");
    for (source, count, verdict) in [
        (CLOSED_LOOP_SRC, 14, "failed"),
        (positives.as_str(), 9, "pass"),
    ] {
        let session = CompileSession::from_source("examples/symtft_closed_loop.weyl", source);
        let report = session
            .run_pipeline()
            .and_then(PipelineReport::checked_by_lean)
            .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
        assert_eq!(report.symtft_analyses.len(), count);
        for analysis in &report.symtft_analyses {
            assert!(analysis.lean.is_complete(), "{analysis:?}");
            assert_eq!(
                !analysis.admissible,
                obstructions.contains(&analysis.transform.as_str()),
                "{analysis:?}"
            );
        }
        assert_eq!(report.core_derivations.len(), 1);
        let trace = &report.core_derivations[0];
        assert!(trace.lean.is_complete(), "{:?}", trace.lean);
        assert_eq!(
            report.verification(),
            verdict,
            "{:?}",
            report.realization_lean
        );
    }
}

#[test]
fn lean_evaluates_the_modular_data_behind_symtft_analyses() {
    if let Some(reason) = weyl_lean::lean::LeanProject::discover().unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    let source = "
theory Toric {
    carrier drinfeld(Z2)
    obj 1, e, m, f
}
theory Vec_Z2 {
    obj 1, g
}
transform Good : Toric -> Vec_Z2 := condense { 1, e }
transform Fermion : Toric -> Vec_Z2 := condense { 1, f }
transform Swap : Toric -> Toric := dual
theory Bare {
    obj 1, e
}
transform Unfounded : Bare -> Vec_Z2 := condense { 1, e }
";
    let session = CompileSession::from_source("symtft-lean.weyl", source);
    let report = session
        .run_pipeline()
        .and_then(PipelineReport::checked_by_lean)
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    let lean = |name: &str| {
        let found = report.symtft_analyses.iter().find(|a| a.transform == name);
        &found.unwrap().lean
    };
    for (name, statement) in [
        ("Good", "boundary fusion ring"),
        ("Fermion", "violate a Lagrangian condition"),
        ("Swap", "fixes S and T"),
    ] {
        let check = lean(name);
        assert!(
            check.proved.iter().any(|p| p.contains(statement)),
            "{name}: {check:?}"
        );
        assert!(check.is_complete(), "{name}: {check:?}");
        assert!(
            check
                .proved
                .iter()
                .any(|p| p.contains("categorical traces")),
            "{check:?}"
        );
    }
    for (name, statement) in [
        ("Good", "connected separable"),
        ("Good", "right modules over the subgroup algebra"),
        ("Fermion", "no Lagrangian algebra"),
        ("Swap", "a braided autoequivalence"),
        ("Swap", "transports the listed boundary algebra"),
    ] {
        let check = lean(name);
        assert!(
            check.proved.iter().any(|p| p.contains(statement)),
            "{name}: {check:?}"
        );
    }
    assert!(
        lean("Good")
            .proved
            .iter()
            .any(|s| s.contains("translation orbits"))
    );
    assert!(
        lean("Swap")
            .proved
            .iter()
            .any(|s| s.contains("braided tensor symmetry"))
    );
    assert!(lean("Unfounded").proved.is_empty());
    assert_ne!(report.verification(), "pass");

    // Data Weyl got wrong are refuted, not recorded.
    let mut forged = session.run_pipeline().unwrap();
    for (_, claim) in &mut forged.symtft_instances[0].claims {
        if let weyl_topo::condensation::ModularClaim::Lagrangian(algebra) = claim {
            algebra.multiplicities.reverse();
        }
    }
    let refused = forged.checked_by_lean().unwrap_err();
    assert!(
        refused[0].message.contains("Lean refutes"),
        "{:?}",
        refused[0]
    );
}

#[test]
fn a_cocycle_can_exchange_boundaries_beyond_the_duality_search_bound() {
    // A nontrivial group cocycle supplies the permutation directly at rank 64.
    let source = "\
theory Bulk { carrier double(Vec(Z2xZ2xZ2)) obj 1 }
transform T : Bulk -> Bulk = dual
";
    let report = CompileSession::from_source("cocycle-duality.weyl", source)
        .run_pipeline()
        .unwrap();
    let analysis = &report.symtft_analyses[0];
    assert_eq!(analysis.bulk_anyon_count, 64);
    assert!(analysis.admissible && !analysis.undetermined);
    let instance = &report.symtft_instances[0];
    let [(0, weyl_topo::condensation::ModularClaim::Symmetry(perm))] = instance.claims.as_slice()
    else {
        panic!("expected a symmetry witness for the declared duality");
    };
    let action = instance.category.boundary_action(perm);
    assert!(action.iter().enumerate().any(|(i, &j)| i != j));
    for (i, &j) in action.iter().enumerate() {
        assert_eq!(action.get(j), Some(&i), "boundary {i} did not return");
    }
    // The offline pipeline still needs a kernel proof of the lift and transport.
    assert!(!analysis.lean.is_complete());
    assert_eq!(report.verification(), "inconclusive");
}

#[test]
fn a_duality_beyond_the_search_is_undetermined() {
    // D(Q₈) has rank 22 and no boundary exchange from a group cocycle.
    let source = "\
theory Bulk { carrier double(Vec(Q8)) obj 1 }
transform T : Bulk -> Bulk = dual
";
    let report = CompileSession::from_source("skipped-search.weyl", source)
        .run_pipeline()
        .unwrap();
    let analysis = &report.symtft_analyses[0];
    assert_eq!(analysis.bulk_anyon_count, 22);
    assert!(
        analysis.undetermined && !analysis.admissible,
        "{analysis:?}"
    );
    assert!(analysis.detail.contains("bounded"), "{analysis:?}");
    assert_eq!(report.verification(), "inconclusive");
}

/// A source relation that writes a generator in mapped ones determines its image, through
/// adjoints and chains of definitions. Without such a relation the map stays partial and is
/// rejected as before, and a determined image must still satisfy the other relations.
#[test]
fn relations_determine_omitted_images() {
    let source = |relations: &str| {
        format!(
            "\
theory Src {{
    obj H
    gen a : H -> H
    gen b : H -> H
    gen c : H -> H
{relations}
}}
theory Dst {{
    obj H
    gen x : H -> H
    rel square : x ; x = id(H)
}}
realize R : Src -> Dst {{
    obj H => H
    gen a => x
}}
"
        )
    };
    let messages = |relations: &str| {
        CompileSession::from_source("determined.weyl", source(relations))
            .check()
            .diagnostics
            .into_iter()
            .map(|d| d.message)
            .collect::<Vec<_>>()
    };
    let chain = messages(
        "    rel adj_b : adj(b) = a ; a\n    rel def_c : c = b ; a\n    rel comm : b ; a = a ; b",
    );
    assert!(chain.iter().all(|m| !m.contains("C030")), "{chain:?}");
    let undetermined = messages("    rel comm : b ; a = a ; b");
    assert!(
        undetermined
            .iter()
            .any(|m| m.contains("C0307") && m.contains("unmapped source generator(s) b")),
        "{undetermined:?}"
    );
    // b = a is sent to x, so b ; b = b fails: x ; x = 1.
    let false_law = messages("    rel def_b : b = a\n    rel idem : b ; b = b");
    assert!(
        false_law
            .iter()
            .any(|m| m.contains("C0307") && m.contains("idem")),
        "{false_law:?}"
    );
}

/// Unitary compositions (`u ; b = t`), nonzero scalar factors (`scale(2, c) = t`), and
/// additive shifts (`d + u = t`) also uniquely determine omitted generator images, while
/// non-unitary compositions and zero scalars stay undetermined, and determined images must
/// still satisfy every other source relation.
#[test]
fn invertible_algebraic_relations_determine_omitted_images() {
    let check = |src_extra: &str| -> Vec<String> {
        let source = format!(
            "\
theory Src {{
    obj H
    gen u : H -> H unitary
    gen a : H -> H
    gen b : H -> H
    gen c : H -> H
    gen d : H -> H
{src_extra}
}}
theory Dst {{
    obj H
    gen x : H -> H unitary
    gen y : H -> H
}}
realize R : Src -> Dst {{
    obj H => H
    gen u => x
    gen a => y
}}
"
        );
        CompileSession::from_source("invertible.weyl", source)
            .check()
            .diagnostics
            .into_iter()
            .map(|d| d.message)
            .collect()
    };

    let ok = check(
        "    rel ub : u ; b = id(H)\n    rel sc : scale(2, c) = b\n    rel sh : d + u = id(H)",
    );
    assert!(ok.iter().all(|m| !m.contains("C030")), "{ok:?}");

    // Non-unitary composition `a ; b = id(H)` must NOT determine `b`.
    let non_unitary = check(
        "    rel ab : a ; b = id(H)\n    rel sc : scale(2, c) = u\n    rel sh : d + u = id(H)",
    );
    assert!(
        non_unitary
            .iter()
            .any(|m| m.contains("C0307") && m.contains("unmapped source generator(s) b")),
        "{non_unitary:?}"
    );

    // Zero scalar `scale(0, c) = zero(H, H)` must NOT determine `c`.
    let zero_scalar = check(
        "    rel ub : u ; b = id(H)\n    rel zc : scale(0, c) = zero(H, H)\n    rel sh : d + u = id(H)",
    );
    assert!(
        zero_scalar
            .iter()
            .any(|m| m.contains("C0307") && m.contains("unmapped source generator(s) c")),
        "{zero_scalar:?}"
    );

    // A determined image that violates another source law must still be rejected.
    let inconsistent = check(
        "    rel ub : u ; b = id(H)\n    rel sc : scale(2, c) = b\n    rel sh : d + u = id(H)\n    rel bad : c = b",
    );
    assert!(
        inconsistent
            .iter()
            .any(|m| m.contains("C0307") && m.contains("bad")),
        "{inconsistent:?}"
    );

    // Explicit involution (`a ; a = id(H)`) determines `b` from `a ; b = u`, and a
    // full-rank simultaneous linear system (`c + d = u`, `c + scale(-1, d) = a`)
    // uniquely solves both `c` and `d` via exact ℚ(i) RREF.
    let linear_and_inv = "\
theory Src {
    obj H
    gen u : H -> H unitary
    gen a : H -> H
    gen b : H -> H
    gen c : H -> H
    gen d : H -> H
    rel a_inv : a ; a = id(H)
    rel ab : a ; b = u
    rel sum_cd : c + d = u
    rel diff_cd : c + scale(-1, d) = a
}
theory Dst {
    obj H
    gen x : H -> H unitary
    gen y : H -> H
    rel y_inv : y ; y = id(H)
}
realize R : Src -> Dst {
    obj H => H
    gen u => x
    gen a => y
}
";
    let lin_diags: Vec<String> = CompileSession::from_source("linear_sys.weyl", linear_and_inv)
        .check()
        .diagnostics
        .into_iter()
        .map(|d| d.message)
        .collect();
    assert!(
        lin_diags.iter().all(|m| !m.contains("C030")),
        "{lin_diags:?}"
    );

    // A rank-deficient linear system (`c + d = u` alone) leaves `c` and `d` genuinely
    // underdetermined and must still be rejected with C0307.
    let rank_deficient = linear_and_inv.replace("    rel diff_cd : c + scale(-1, d) = a\n", "");
    let rd_diags: Vec<String> = CompileSession::from_source("rank_def.weyl", rank_deficient)
        .check()
        .diagnostics
        .into_iter()
        .map(|d| d.message)
        .collect();
    assert!(
        rd_diags
            .iter()
            .any(|m| m.contains("C0307") && m.contains("unmapped source generator(s)")),
        "{rd_diags:?}"
    );

    // A factor cancels when a law inverts it on the side away from the unknown:
    // `q ; p = id(K)` determines `b` from `p ; b = p ; w`, although `p ; q` is not
    // the identity. The inverse on the other side determines nothing.
    let one_sided = "\
theory Src {
    obj H
    obj K
    gen p : H -> K
    gen q : K -> H
    gen w : K -> K
    gen b : K -> K
    rel qp : q ; p = id(K)
    rel pb : p ; b = p ; w
}
theory Dst {
    obj H
    obj K
    gen i : H -> K
    gen r : K -> H
    gen v : K -> K
    rel ri : r ; i = id(K)
}
realize R : Src -> Dst {
    obj H => H
    obj K => K
    gen p => i
    gen q => r
    gen w => v
}
";
    let diags = |source: String| -> Vec<String> {
        CompileSession::from_source("one_sided.weyl", source)
            .check()
            .diagnostics
            .into_iter()
            .map(|d| d.message)
            .collect()
    };
    let cancelled = diags(one_sided.into());
    assert!(
        cancelled.iter().all(|m| !m.contains("C030")),
        "{cancelled:?}"
    );
    let wrong_side = diags(
        one_sided
            .replace("rel qp : q ; p = id(K)", "rel pq : p ; q = id(H)")
            .replace("rel ri : r ; i = id(K)", "rel ir : i ; r = id(H)"),
    );
    assert!(
        wrong_side
            .iter()
            .any(|m| m.contains("C0307") && m.contains("unmapped source generator(s) b")),
        "{wrong_side:?}"
    );

    // A law that cancels a composite as a whole serves when its factors have no
    // inverses of their own.
    let composite = diags(
        one_sided
            .replace(
                "    gen b : K -> K\n",
                "    gen b : K -> K\n    gen s : H -> H\n",
            )
            .replace("rel qp : q ; p = id(K)", "rel qsp : q ; (s ; p) = id(K)")
            .replace(
                "rel pb : p ; b = p ; w",
                "rel pb : (s ; p) ; b = (s ; p) ; w",
            )
            .replace(
                "    gen v : K -> K\n",
                "    gen v : K -> K\n    gen t : H -> H\n",
            )
            .replace("rel ri : r ; i = id(K)", "rel rti : r ; (t ; i) = id(K)")
            .replace("    gen p => i\n", "    gen p => i\n    gen s => t\n"),
    );
    assert!(
        composite.iter().all(|m| !m.contains("C030")),
        "{composite:?}"
    );

    // Exceeding the linear collector's recursion depth must discard the equation rather than
    // silently dropping the deep term (which would make a rank-deficient system look unique).
    let mut deep_c = "c".to_string();
    for _ in 0..33 {
        deep_c = format!("scale(1, {deep_c})");
    }
    let deep_rank_def = linear_and_inv.replace(
        "    rel diff_cd : c + scale(-1, d) = a\n",
        &format!("    rel deep_dup : {deep_c} + d = u\n"),
    );
    let deep_diags: Vec<String> = CompileSession::from_source("deep_rank_def.weyl", deep_rank_def)
        .check()
        .diagnostics
        .into_iter()
        .map(|d| d.message)
        .collect();
    assert!(
        deep_diags
            .iter()
            .any(|m| m.contains("C0307") && m.contains("unmapped source generator(s)")),
        "{deep_diags:?}"
    );
}
