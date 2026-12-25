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
