use weyl_core::{FormatStyle, format_term};
use weyl_egraph::core_rewrite::export_trace_to_lean;
use weyl_syntax::{DiagCode, FormatMode};
use weylc::CompileSession;

const FIBONACCI_SRC: &str = include_str!("../../../examples/core_fibonacci_derivation.weyl");
const SYMTFT_SRC: &str = include_str!("../../../examples/core_symtft_derivation.weyl");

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

    let lean_sketch = export_trace_to_lean(twisted);
    assert!(lean_sketch.contains("WeylCore.Audit.Fibonacci"));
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
    assert_eq!(report.core_derivations.len(), 3);

    // 1. Electric line condensation collapses `line_e ; line_e` to trivial boundary vacuum `id(I)`.
    let condense = report
        .core_derivations
        .iter()
        .find(|d| d.name == "condense_electric_line")
        .expect("condense_electric_line");
    assert!(condense.final_grade.is_exact());
    assert_eq!(format_term(&condense.result, FormatStyle::Ascii), "id(I)");

    // 2. Kramers-Wannier duality + realization transports H_bdy onto self-dual Ising `ZZ + X`.
    let kw = report
        .core_derivations
        .iter()
        .find(|d| d.name == "kw_ising_duality")
        .expect("kw_ising_duality");
    assert!(kw.final_grade.is_exact());
    let kw_str = format_term(&kw.result, FormatStyle::Ascii);
    assert!(
        kw_str.contains("ZZ") && kw_str.contains("X"),
        "expected Ising lattice self-dual Hamiltonian, got `{kw_str}`"
    );

    // 3. Canonical Pauli carrier preserves declared object `Q` (not hardcoded `Hilbert`).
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
        weylc::symtft::evaluate_anomaly_pullback(&z2, &z2, &[0, 1], &[1], 3, false, Err::exact())
            .expect("exact Z2 pullback");
    assert_eq!(pb_exact.uv_pullback_class, vec![1]);
    assert!(pb_exact.obstructs_uv_gapped_unique_gs());
    assert!(pb_exact.conclusion_grade().is_exact());

    // 2. Same nontrivial pullback under a ScalingLimit premise: conclusion inherits ScalingLimit!
    let pb_scaling = weylc::symtft::evaluate_anomaly_pullback(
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
    let pb_triv = weylc::symtft::evaluate_anomaly_pullback(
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
        weylc::symtft::evaluate_anomaly_pullback(&z2, &z2, &[0, 0], &[1], 3, true, Err::exact())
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
