use serde_json::{Value, json};
use weyl_hir::{ClaimKind, EffectiveHamiltonian, Item, hir::Property};
use weyl_mcp::{CompilerObligation, SessionBudget};
use weyl_syntax::{ClaimCause, ClaimFailure, DiagCode};
use weyl_types::Herm;
use weylc::{CompileSession, mcp::McpSession};

fn boundary() -> String {
    include_str!("../../../examples/toric_boundary.weyl")
        .split_once("claim  H")
        .unwrap()
        .0
        .replace(" − κ₁ Σ_i σᶻ_{d_i} − κ₂ Σ_i σᶻ_{h_i}", "")
}

fn combinations(mut exercise: impl FnMut(&str, &str, &str)) {
    exercise(&boundary(), "σˣ_l", "claim H conserves A_v");
    let mut lattices = [
        "open chain of 2 sites",
        "ring of 4 sites",
        "dimer",
        "trimer",
        "tetramer",
    ]
    .map(|name| (name.to_owned(), false))
    .to_vec();
    for cell in ["square", "honeycomb", "triangular"] {
        for surface in ["cylinder", "torus", "strip", "plane", "half-plane"] {
            lattices.push((format!("{cell} lattice on a {surface}"), true));
        }
        for shape in ["cluster", "cylinder", "torus", "strip"] {
            lattices.push((format!("{cell} {shape} of 2×2 sites"), false));
        }
    }
    for declaration in include_str!("../../../examples/geometries.weyl").lines() {
        let (_, geometry) = declaration.split_once(" : ").unwrap();
        lattices.push((geometry.to_owned(), false));
    }
    lattices.push(("graph vertices 4 edges ((1,2),(2,3),(3,1),(3,4)) hyperedges ((1,2,3)) faces ((1,2,3)) boundary (4)".into(),false));
    for (lattice, oriented) in lattices {
        exercise(
            &format!(
                "given Λ : {lattice}\ngiven σ : qubit on edges(Λ)\ngiven x : small parameter\ndefine A_v ≔ ∏_{{l ∋ v}} σˣ_l for v ∈ vertices(Λ)\ndefine H₀ ≔ − Σ_v A_v\ndefine V ≔ − x Σ_{{l ∈ edges(Λ)}} σˣ_l\ndefine H ≔ H₀ + V\n"
            ),
            "σˣ_l",
            "claim H conserves A_v",
        );
        for (field, generator, diagonal, perturbation) in [
            (
                "c : fermion on vertices(Λ)",
                "c_i",
                "c†_1 c_1",
                "c†_1 c_2 + c†_2 c_1",
            ),
            (
                "a : boson on vertices(Λ)",
                "a_i",
                "a†_1 a_1",
                "a†_1 a_2 + a†_2 a_1",
            ),
            (
                "γ : Majorana on vertices(Λ)",
                "γ_i",
                "i γ_1 γ_2",
                "i γ_1 γ_2",
            ),
            ("S : spin-1 on vertices(Λ)", "Sᶻ_i", "Sᶻ_1", "Sˣ_1"),
            (
                "χ : ℤ_3 parafermion on vertices(Λ)",
                "χ_i",
                "χ†_1 χ_2 + χ†_2 χ_1",
                "χ_1 + χ†_1",
            ),
            ("σ : qubit on vertices(Λ)", "σᶻ_i", "σᶻ_1", "σˣ_1"),
        ] {
            let model = format!(
                "given Λ : {lattice}\ngiven {field}\ngiven x : small parameter\ndefine H₀ ≔ {diagonal}\ndefine V ≔ x ({perturbation})\ndefine H ≔ H₀ + V\n"
            );
            exercise(&model, generator, "claim H : conserves H₀");
        }
        let orientation = if oriented { "oriented " } else { "" };
        let gauge = format!(
            "given Λ : {orientation}{lattice}\ngiven G : finite group = ℤ₂\ngiven q : Qudit<G> on edges(Λ)\ngiven x : small parameter\ndefine H₀ ≔ projector onto holonomy(∂p) = 1\ndefine V ≔ x H₀\ndefine H ≔ H₀ + V\n"
        );
        exercise(&gauge, "q_i", "claim H : conserves H₀");
    }
}

fn run(source: &str) -> Value {
    let mut session = McpSession::new(
        "model.weyl",
        "given x : small parameter\n",
        SessionBudget::default(),
    )
    .unwrap();
    session
        .call_tool("weyl.run", &json!({"source": source}))
        .unwrap()
}

fn rejection(report: &Value) -> Vec<CompilerObligation> {
    assert_eq!(report["status"], "failed", "{report}");
    let obligations: Vec<CompilerObligation> =
        serde_json::from_value(report["obligations"].clone()).unwrap();
    let diagnostics = report["diagnostics"].as_array().unwrap();
    assert!(
        !diagnostics.is_empty() && diagnostics.len() == obligations.len(),
        "{report}"
    );
    for (o, d) in obligations.iter().zip(diagnostics) {
        let code: DiagCode = serde_json::from_value(d["code"].clone()).unwrap();
        assert_eq!(o.summary.split_whitespace().next(), Some(code.as_str()));
        assert!(
            !o.kind.is_empty() && !o.needed_fact.is_empty() && !o.node.is_empty(),
            "{o:?}"
        );
    }
    obligations
}

#[test]
fn expansions_produce_results_or_obligations() {
    combinations(|model, _, _| {
        for method in ["SW", "pCUT"] {
            let source = format!(
                "{model}claim H : Hermitian\nexpand H_eff ≔ {method} of H around H₀ to O(x³)\n"
            );
            assert!(
                CompileSession::from_source("methods.weyl", &source)
                    .parse()
                    .diagnostics
                    .is_empty(),
                "{source}"
            );
            let report = run(&source);
            if report["status"] == "failed" {
                rejection(&report);
                continue;
            }
            assert_eq!(report["status"], "completed", "{source}{report}");
            if method == "SW"
                || report["effective"]
                    .as_array()
                    .is_some_and(|ops| !ops.is_empty())
            {
                let [h]: [EffectiveHamiltonian; 1] =
                    serde_json::from_value(report["effective"].clone()).unwrap();
                assert_eq!(h.name, "H_eff");
                assert_eq!(h.vars, ["x"]);
                assert_eq!(h.order, 2);
                assert!(h.terms.iter().all(
                    |(powers, terms)| matches!(powers.as_slice(), [1 | 2]) && !terms.is_empty()
                ));
            } else {
                let series = report["series"].as_array().unwrap();
                assert!(
                    series.iter().any(|s| s["source"] == "H_eff"
                        && s["series"].as_str().is_some_and(|v| v.ends_with("O(x^3)"))),
                    "{source}{report}"
                );
            }
        }
    });
}

#[test]
fn second_order_energy_shifts() {
    let dimer = "given Λ : dimer
given c : fermion on vertices(Λ)
given x : small parameter
define H₀ ≔ c†_1 c_1
define H ≔ H₀ + x (c†_1 c_2 + c†_2 c_1)
claim H : Hermitian
expand H_eff ≔ SW of H around H₀ to O(x³)
";
    let sw = run(dimer);
    let [h]: [EffectiveHamiltonian; 1] = serde_json::from_value(sw["effective"].clone()).unwrap();
    let [(power, terms)] = h.terms.as_slice() else {
        panic!("{h:?}")
    };
    assert_eq!(power, &[2]);
    assert_eq!(
        weyl_hir::sir::format_fermi_terms(terms, &h.modes, &h.bose_modes, &h.spins),
        "c†_1 c_1 − c†_2 c_2"
    );
    let source = dimer.replace("SW of", "pCUT of");
    let source = format!("{source}claim H_eff : Hermitian\ncompare H_eff with exact spectrum\n");
    let report = CompileSession::from_source("number-pcut.weyl", &source)
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{d:?}"));
    assert_eq!(report.verification(), "pass");
    assert!(
        report
            .graph
            .nodes
            .iter()
            .any(|(_, node)| node.pass == "pcut.operator")
    );
    assert_eq!(report.effective[0].numeric().unwrap().terms, h.terms);
    let pcut = run(&format!(
        "{}claim H : Hermitian\nexpand H_eff ≔ pCUT of H around H₀ to O(x³)\n",
        boundary()
    ));
    assert_eq!(pcut["series"][0]["series"], "(-1/4)·x^2 + O(x^3)", "{pcut}");
}

#[derive(Clone, Copy)]
enum Assertion {
    Hermitian,
    Local,
    Commutator,
    Symmetry,
    Conservation,
}

#[test]
fn claims_are_elaborated_or_rejected() {
    use Assertion::*;
    combinations(|model, generator, charge| {
        let symmetry = format!(
            "given 𝒢 : symmetry generated by P with P : {generator} ↦ {generator}\nclaim H : invariant under 𝒢"
        );
        for (assertion, claim) in [
            (Hermitian, "claim H : Hermitian"),
            (Local, "claim H : local"),
            (Commutator, "claim [H, H₀] = 0"),
            (Symmetry, symmetry.as_str()),
            (Conservation, charge),
        ] {
            let source = format!("{model}{claim}\n");
            let session = CompileSession::from_source("claims.weyl", &source);
            assert!(session.parse().diagnostics.is_empty(), "{source}");
            let checked = session.check();
            if checked.has_errors() {
                for d in checked.diagnostics.iter().filter(|d| d.is_error()) {
                    assert!(
                        !d.message.is_empty() && !d.labels.is_empty(),
                        "{source}{d:?}"
                    );
                    if let Some(failure) = d.claim {
                        assert!(
                            !matches!((assertion, failure), (Symmetry, ClaimFailure::Refuted(_))),
                            "identity must fix H: {source}{d:?}"
                        );
                    }
                }
                continue;
            }
            let hir = &checked.hir;
            let op = hir
                .interner
                .get_op(hir.types.named_types["H"].ty.as_op().unwrap());
            let clause = hir
                .items
                .values()
                .find_map(|item| match item {
                    Item::Claim(c) => c.clauses.first(),
                    _ => None,
                })
                .unwrap();
            match (assertion, clause) {
                (Hermitian, ClaimKind::Property { properties, .. }) => {
                    assert_eq!(properties, &[Property::Hermitian]);
                    assert_eq!(op.herm, Herm::Herm, "{source}");
                }
                (Local, ClaimKind::Property { properties, .. }) => {
                    assert_eq!(properties, &[Property::Local]);
                    assert!(
                        op.reps.parity.is_even() && op.supp.diameter() <= 4,
                        "{source}"
                    );
                }
                (
                    Commutator,
                    ClaimKind::Equation {
                        exprs: Some((lhs, rhs)),
                        ..
                    },
                ) => {
                    assert!(matches!(hir.exprs[*rhs], weyl_hir::Expr::Number(0)));
                    assert!(
                        hir.types.get_expr(*lhs).unwrap().ty.is_op_zero(),
                        "{source}"
                    );
                }
                (Symmetry, ClaimKind::Property { properties, .. }) => {
                    assert_eq!(properties, &[Property::InvariantUnder("𝒢".into())]);
                }
                (Conservation, ClaimKind::Conserves { charges, .. }) => {
                    assert!(!charges.is_empty());
                    for charge in charges {
                        let summary = hir
                            .conserved
                            .iter()
                            .find(|s| s.hamiltonian == "H" && s.family == *charge)
                            .unwrap();
                        assert!(
                            !summary.conserved_rows.is_empty()
                                && summary.broken_rows.is_empty()
                                && summary.undecided_rows.is_empty(),
                            "{source}"
                        );
                    }
                }
                _ => panic!("{source}{clause:?}"),
            }
        }
    });
}

#[test]
fn claim_failures_reach_the_caller_with_their_causes() {
    let boson = "given Λ : dimer\ngiven a : boson on vertices(Λ)\ndefine H ≔ a†_1 a_1\n";
    let fermion = boson.replace("boson", "fermion");
    let identity =
        "given 𝒢 : symmetry generated by P with P : a_i ↦ a_i\nclaim H : invariant under 𝒢\n";
    let reflection = identity.replace("↦ a_i", "↦ a_{3−i}");
    for (source, expected, kind) in [
        (
            format!("{boson}{identity}"),
            ClaimFailure::Undecided(ClaimCause::Unsupported),
            "unsupported",
        ),
        (
            format!("{fermion}{reflection}"),
            ClaimFailure::Refuted(DiagCode::E0520),
            "refuted",
        ),
        (
            format!("{}claim [H, H₀] = 0\n", boundary()),
            ClaimFailure::Undecided(ClaimCause::ExchangePhase),
            "undecided",
        ),
    ] {
        let report = run(&source);
        let obligations = rejection(&report);
        assert_eq!(obligations.len(), 1, "{report}");
        assert_eq!(
            report["diagnostics"][0]["claim"],
            json!(expected),
            "{source}"
        );
        assert_eq!(obligations[0].kind, kind);
    }
    let source = format!("{fermion}{identity}claim [H + a_1, H + a_1] = 0\n");
    let checked = CompileSession::from_source("claims.weyl", &source).check();
    assert!(!checked.has_errors(), "{:?}", checked.diagnostics);
    assert!(checked.hir.types.expr_types.iter().any(|(id, t)| matches!(
        checked.hir.exprs[*id],
        weyl_hir::Expr::Comm { .. }
    ) && t.ty.is_op_zero()));
}

#[test]
fn declared_spaces_expand_in_their_physical_subspaces() {
    for (basis, statistics, grades, generators, h0, v, state, shift) in [
        (
            "a,b,c",
            1,
            "0,0,0",
            "z ((2,2,1),(3,3,1)) adjoint z, x ((2,1,1),(3,2,1),(1,3,1)) adjoint y, y ((1,2,1),(2,3,1),(3,1,1)) adjoint x",
            "Tᶻ_1",
            "Tˣ_1 Tʸ_2 + Tʸ_1 Tˣ_2",
            0u32,
            -2,
        ),
        (
            "down,zero,up",
            1,
            "0,0,0",
            "z ((1,1,−1),(3,3,1)) adjoint z, x ((1,2,1),(2,1,1),(2,3,1),(3,2,1)) adjoint x",
            "Tᶻ_1 Tᶻ_1",
            "Tˣ_1",
            1,
            -2,
        ),
        (
            "empty,up,down",
            2,
            "0,1,1",
            "z ((2,2,1),(3,3,1)) adjoint z, x ((1,2,1)) adjoint y, y ((2,1,1)) adjoint x, a ((1,3,1)) adjoint b, b ((3,1,1)) adjoint a",
            "Tᶻ_1",
            "Tʸ_1 Tˣ_2 + Tʸ_2 Tˣ_1 + Tᵇ_1 Tᵃ_2 + Tᵇ_2 Tᵃ_1",
            4,
            -1,
        ),
        (
            "ground,left,right",
            1,
            "0,0,0",
            "z ((2,2,1),(3,3,1)) adjoint z, x ((1,2,1),(2,1,1),(1,3,1),(3,1,1)) adjoint x",
            "Tᶻ_1",
            "Tˣ_1",
            0,
            -2,
        ),
    ] {
        let source=format!("given Λ : dimer
given T : space basis ({basis}) roots 4 statistics {statistics} grades ({grades}) generators ({generators}) on vertices(Λ)
given g : small parameter
define H₀ ≔ {h0}
define H ≔ H₀ + g ({v})
claim H : Hermitian
define H_eff ≔ integrate out H₀ in H to O(g³)
");
        let report = run(&source);
        assert_eq!(report["status"], "completed", "{source}{report}");
        let [h]: [EffectiveHamiltonian; 1] =
            serde_json::from_value(report["effective"].clone()).unwrap();
        let diagonal = h
            .terms
            .iter()
            .filter(|(power, _)| power == &[2])
            .flat_map(|(_, terms)| terms)
            .filter(|t| {
                t.spin
                    .iter()
                    .all(|s| s.shift == 0 && (state >> s.spin) & 1 == 1)
            })
            .fold(weyl_num::Rational::zero(), |sum, t| &sum + &t.coeff.re);
        assert_eq!(diagonal, weyl_num::Rational::from_i64(shift), "{source}");
    }
}

#[test]
fn odd_fields_share_exchange_signs() {
    let space = "space basis (empty,full) roots 2 statistics 2 grades (0,1) generators (x ((1,2,1)) adjoint y, y ((2,1,1)) adjoint x) on vertices(Λ)";
    let model = format!(
        "given Λ : dimer\ngiven a : {space}\ngiven b : {space}\ngiven c : fermion on vertices(Λ)\n"
    );
    let hybrid = format!(
        "{model}given g : small parameter
define H₀ ≔ aʸ_1 aˣ_1
define H ≔ H₀ + g (aʸ_1 c_1 + c_1† aˣ_1)
claim H : Hermitian
define K ≔ integrate out H₀ in H to O(g³)
compare K with exact spectrum
"
    );
    let report = run(&hybrid);
    // Exact modular spectrum verification passes for the graded+fermion hybrid model,
    // while the auxiliary footprint criterion is unsupported for fermion-odd terms and
    // is preserved explicitly as inconclusive rather than silently collapsed to pass.
    let verifications = report["verifications"]
        .as_array()
        .expect("typed verifications");
    assert!(
        verifications.iter().any(|v| {
            v["oracle_name"] == "oracle.sw_spectrum" && v["outcome"]["verdict"] == "pass"
        }),
        "expected sw_spectrum pass: {report}"
    );
    assert!(
        verifications.iter().any(|v| {
            v["oracle_name"] == "oracle.sw_footprint"
                && v["outcome"]["verdict"] == "inconclusive"
                && v["outcome"]["cause"] == "unsupported"
        }),
        "expected sw_footprint unsupported inconclusive: {report}"
    );
    assert_eq!(report["status"], "inconclusive", "{report}");
    for rhs in ["bʸ_2", "bʸ_1", "c_2"] {
        for anti in [true, false] {
            let src = format!(
                "{model}claim [aˣ_1, {rhs}]{} = 0\n",
                if anti { "₊" } else { "" }
            );
            let check = CompileSession::from_source("exchange.weyl", &src).check();
            assert_eq!(!check.has_errors(), anti, "{src}{:?}", check.diagnostics);
        }
    }
}

#[test]
fn translated_involutions_select_sw() {
    for h0 in ["Σ_i σˣ_i σᶻ_{i+1}", "Σ_i σˣ_i + Σ_j σᶻ_j"] {
        let model = format!(
            "given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given g : small parameter
define H₀ ≔ − {h0}
define H ≔ H₀ + g Σ_i σᶻ_i
"
        );
        let check = CompileSession::from_source(
            "translated.weyl",
            format!("{model}expand K ≔ pCUT of H around H₀ to O(g³)\n"),
        )
        .check();
        assert!(
            check.diagnostics.iter().any(|d| d.code == DiagCode::E0413),
            "{:?}",
            check.diagnostics
        );
        let check = CompileSession::from_source(
            "translated.weyl",
            format!("{model}define K ≔ integrate out H₀ in H to O(g³)\n"),
        )
        .check();
        assert_eq!(check.hir.sw_models().count(), 1, "{:?}", check.diagnostics);
    }
}

#[test]
fn projected_hopping_on_bonds() {
    for lattice in [
        "dimer",
        "open chain of 3 sites",
        "periodic chain of L sites",
    ] {
        let source=format!("given Λ : {lattice}
given T : space basis (empty,up,down) roots 4 statistics 2 grades (0,1,1) generators (z ((2,2,1),(3,3,1)) adjoint z, x ((1,2,1)) adjoint y, y ((2,1,1)) adjoint x, a ((1,3,1)) adjoint b, b ((3,1,1)) adjoint a) on vertices(Λ)
given g : small parameter
define H₀ ≔ Σ_i Tᶻ_i
define H ≔ H₀ + g Σ_⟨i,j⟩ (Tʸ_i Tˣ_j + Tʸ_j Tˣ_i + Tᵇ_i Tᵃ_j + Tᵇ_j Tᵃ_i)
claim H : Hermitian
define H_eff ≔ integrate out H₀ in H to O(g³)
");
        let report = run(&source);
        assert_eq!(report["status"], "completed", "{lattice}{report}");
    }
}

#[test]
fn graph_actions_preserve_the_declared_boundary() {
    for (boundary, valid) in [("(1,3)", true), ("(1)", false)] {
        let source=format!("given Λ : graph vertices 3 edges ((1,2),(3,2)) hyperedges ((1,2,3)) boundary {boundary}
given c : fermion on vertices(Λ)
given 𝒢 : symmetry generated by P with P : (c_i) ↦ (c_{{4−i}})
define H ≔ Σ_i c†_i c_i
claim H : invariant under 𝒢
");
        let checked = CompileSession::from_source("graph.weyl", source).check();
        assert_eq!(!checked.has_errors(), valid, "{:?}", checked.diagnostics);
    }
}

/// R8 composability: an SW expansion referenced by downstream claims or nested expansions
/// is computed once during elaboration and reused verbatim (including its symmetry
/// reduction) by `sw.expand`, and adjacent derivation stages compose end-to-end.
#[test]
fn referenced_sw_expansion_is_shared_and_composes_end_to_end() {
    let hubbard = include_str!("../../../examples/hubbard_dimer_sw.weyl");
    let baseline = CompileSession::from_source("hubbard-base.weyl", hubbard)
        .run_pipeline()
        .unwrap();
    assert!(!baseline.elaboration.expansions.contains_key("H_eff"));

    let referenced_src = format!(
        "{hubbard}\n\
claim H_eff : Hermitian
claim H_eff : invariant under 𝒢
expand Same ≔ SW of H_eff around H₀ to O(t⁵)
define J2 ≔ spin_exchange(H_eff, 1, 2, 2)
define J2_same ≔ spin_exchange(Same, 1, 2, 2)
claim J2 = J2_same
claim J2 = 4
compare H_eff with exact diagonalization at t = 1/20
"
    );
    let referenced = CompileSession::from_source("hubbard-ref.weyl", &referenced_src)
        .run_pipeline()
        .unwrap();
    assert!(referenced.elaboration.expansions.contains_key("H_eff"));
    assert!(
        referenced.telemetry.iter().any(|t| {
            t.node == "sw.expand"
                && t.hints
                    .iter()
                    .any(|h| h.contains("reused SW expansion from elaboration cache"))
        }),
        "expected sw.expand to reuse elaboration cache: {:?}",
        referenced.telemetry
    );
    let h_eff = referenced
        .effective
        .iter()
        .find(|e| e.name() == "H_eff")
        .unwrap();
    assert_eq!(h_eff, &baseline.effective[0]);
    assert!(h_eff.reduced().is_some());
    assert_eq!(
        referenced.observables["J2"],
        weyl_num::Rational::from_i64(4)
    );
    assert!(referenced.spectral_errors[0].remainder_estimate.is_some());

    // Chained SW -> dressed perturbation -> nested SW -> symmetry/Hermitian claims -> spectrum oracle.
    let nested_src = "
given Λ : dimer
given c : fermion on vertices(Λ)
given x, y : small parameter
define H₀ ≔ c†_1 c_1
define W  ≔ c†_1 c_2 + c†_2 c_1
define H₁ ≔ H₀ + x W
expand E₁ ≔ SW of H₁ around H₀ to O(x³)
define W_eff ≔ dress W in E₁
define H₂ ≔ E₁ + y W_eff
expand E₂ ≔ SW of H₂ around H₀ to total order 2 in (x, y)
claim E₂ : Hermitian
compare E₂ with exact spectrum
";
    let nested = CompileSession::from_source("nested-sw.weyl", nested_src)
        .run_pipeline()
        .unwrap();
    assert_eq!(nested.status(), "completed");
    assert_eq!(nested.verification(), "pass");
    assert!(nested.elaboration.expansions.contains_key("E₁"));
    assert_eq!(nested.effective.len(), 2);

    // Lattice SW -> one-particle dispersion -> band edge -> data comparison.
    let sw_to_data = "
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given J : small parameter
define H₀ ≔ − Σ_i σᶻ_i
define H  ≔ H₀ − J Σ_i σˣ_i σˣ_{i+1}
expand H_eff ≔ SW of H around H₀ to O(J³)
define ω(k) ≔ one-particle dispersion of H_eff
define Δ    ≔ ω(0)
given D : data from \"gap.dat\" with columns J, Δ ± σ
compare Δ with Δ of D
";
    let mut session = CompileSession::from_source("sw-data.weyl", sw_to_data);
    session
        .data_files
        .insert("gap.dat".into(), b"0.1 1.8 0.01\n".to_vec());
    let report = session
        .run_pipeline()
        .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
    assert_eq!(report.status(), "completed");
    assert_eq!(report.verification(), "pass");
    assert_eq!(report.data_comparisons.len(), 1);
}

#[test]
fn elaboration_time_sw_failure_emits_structured_diagnostic_with_span() {
    let src = "
given Λ : dimer
given c : fermion on vertices(Λ)
given t : small parameter
define H₀ ≔ c†_1 c_1
define H  ≔ H₀ + t (c†_1 c_2 + c†_2 c_1)
expand TooHigh ≔ SW of H around H₀ to O(t²⁰²)
define H₂ ≔ TooHigh + H₀
expand Again ≔ SW of H₂ around H₀ to O(t³)
";
    let checked = CompileSession::from_source("sw-elab-fail.weyl", src).check();
    let diag = checked
        .diagnostics
        .iter()
        .find(|d| {
            d.code == weyl_syntax::DiagCode::E0412
                && d.message.contains("exceeds maximum supported order")
        })
        .unwrap_or_else(|| panic!("expected structured E0412, got: {:?}", checked.diagnostics));
    assert!(!diag.labels.is_empty(), "expected span label on {diag:?}");
    assert!(
        format!("{:?}", diag.reasoning).contains("T-SW"),
        "expected T-SW reasoning on {diag:?}"
    );
}

#[test]
fn parameterized_definitions_expand_hygienically_and_reject_recursion_and_bad_arity() {
    // Two-parameter hopping template reproduces the Hubbard dimer SW expansion exactly.
    let templated_hubbard = "
units  U = 1
given  Λ : open chain of 2 sites
given  c↑, c↓ : fermion on vertices(Λ)
given  U : energy
given  t : small parameter
given  𝒮 : spin rotations of (c↑, c↓)

define Hop(g, f) ≔ − g (f†_1 f_2 + f†_2 f_1)
define H₀ ≔ U Σ_i c↑†_i c↑_i c↓†_i c↓_i
define V  ≔ Hop(t, c↑) + Hop(t, c↓)
define H  ≔ H₀ + V
expand H_eff ≔ SW of H around H₀ to O(t⁵)
define J2 ≔ spin_exchange(H_eff, 1, 2, 2)
claim  J2 = 4
compare H_eff with exact spectrum
";
    let report = CompileSession::from_source("param-hubbard.weyl", templated_hubbard)
        .run_pipeline()
        .unwrap_or_else(|d| {
            let s = CompileSession::from_source("param-hubbard.weyl", templated_hubbard);
            panic!("{}", s.render_diagnostics(&d))
        });
    assert_eq!(report.status(), "completed");
    assert_eq!(report.verification(), "pass");
    assert_eq!(report.observables["J2"], weyl_num::Rational::from_i64(4));
    assert!(
        report
            .hir
            .constructs
            .iter()
            .any(|c| c.name == "V" && c.source.contains("Hop(t, c↑)")),
        "expected explain --expand provenance for V: {:?}",
        report.hir.constructs
    );

    // Lattice + coupling template feeds pCUT cleanly (including nested template calls).
    let templated_ising = "
units  h = 1
given  Λ : periodic chain of L sites
given  σ : qubit on vertices(Λ)
given  h : energy
given  J : small parameter

define Field(g, Lset) ≔ − g Σ_{i ∈ vertices(Lset)} σᶻ_i
define Ising(g, K, Lset) ≔ Field(g, Lset) − K Σ_i σˣ_i σˣ_{i+1}
define H₀ ≔ Field(h, Λ)
define H  ≔ Ising(h, J, Λ)
expand H_eff ≔ pCUT of H around H₀ to O(J⁵)
define e₀   ≔ ⟨vac| H_eff |vac⟩ / L
define ω(k) ≔ one-particle dispersion of H_eff
define Δ    ≔ ω(0)
";
    let ising = CompileSession::from_source("param-ising.weyl", templated_ising)
        .run_pipeline()
        .unwrap_or_else(|d| {
            let s = CompileSession::from_source("param-ising.weyl", templated_ising);
            panic!("{}", s.render_diagnostics(&d))
        });
    assert_eq!(ising.status(), "completed");
    let gap = ising
        .series
        .iter()
        .find(|s| s.name == "Δ")
        .expect("Δ series");
    let weyl_tir::TirKernel::SeriesTable { coeffs, .. } = &gap.kernel else {
        panic!("expected SeriesTable for Δ");
    };
    assert_eq!(coeffs[0], weyl_num::Rational::from_i64(2));
    assert_eq!(coeffs[1], weyl_num::Rational::from_i64(-2));

    // Direct recursion is rejected with E0101.
    let direct_rec = "
given Λ : dimer
given c : fermion on vertices(Λ)
given t : small parameter
define Loop(g, f) ≔ Loop(g, f) + g f†_1 f_2
define H ≔ Loop(t, c)
";
    let rec_diags = CompileSession::from_source("param-rec.weyl", direct_rec)
        .check()
        .diagnostics;
    assert!(
        rec_diags
            .iter()
            .any(|d| d.code == weyl_syntax::DiagCode::E0101 && d.message.contains("recursive")),
        "{rec_diags:?}"
    );

    // Mutual recursion is rejected with E0101.
    let mutual_rec = "
given Λ : dimer
given c : fermion on vertices(Λ)
given t : small parameter
define A(g, f) ≔ B(g, f)
define B(g, f) ≔ A(g, f)
define H ≔ A(t, c)
";
    let mut_diags = CompileSession::from_source("param-mutual.weyl", mutual_rec)
        .check()
        .diagnostics;
    assert!(
        mut_diags
            .iter()
            .any(|d| d.code == weyl_syntax::DiagCode::E0101 && d.message.contains("recursive")),
        "{mut_diags:?}"
    );

    // Wrong arity is rejected with E0101.
    let bad_arity = "
given Λ : dimer
given c : fermion on vertices(Λ)
given t : small parameter
define Hop(g, f) ≔ − g (f†_1 f_2 + f†_2 f_1)
define H ≔ Hop(t)
";
    let arity_diags = CompileSession::from_source("param-arity.weyl", bad_arity)
        .check()
        .diagnostics;
    assert!(
        arity_diags
            .iter()
            .any(|d| d.code == weyl_syntax::DiagCode::E0101 && d.message.contains("expects 2")),
        "{arity_diags:?}"
    );

    // Existing momentum-space functions (altermagnet) are untouched and still pass.
    let altermagnet = include_str!("../../../examples/altermagnet_selection.weyl");
    let alt = CompileSession::from_source("altermagnet.weyl", altermagnet).check();
    assert!(!alt.has_errors(), "{:?}", alt.diagnostics);

    // Embedded call preserves precedence: `2 Sum2(X, Y)` expands to `2 (X + Y)`, not `2 X + Y`.
    let prec_src = "
units  h = 1
given  Λ : periodic chain of L sites
given  σ : qubit on vertices(Λ)
given  h : energy
given  J : small parameter
define Sum2(a, b) ≔ a + b
define H₀ ≔ − h Σ_i σᶻ_i
define H  ≔ H₀ − J Sum2(Σ_i σˣ_i σˣ_{i+1}, Σ_i σˣ_i σˣ_{i+1})
expand H_eff ≔ pCUT of H around H₀ to O(J³)
define ω(k) ≔ one-particle dispersion of H_eff
define Δ    ≔ ω(0)
";
    let prec_rep = CompileSession::from_source("param-prec.weyl", prec_src)
        .run_pipeline()
        .unwrap_or_else(|d| {
            let s = CompileSession::from_source("param-prec.weyl", prec_src);
            panic!("{}", s.render_diagnostics(&d))
        });
    let prec_gap = prec_rep
        .series
        .iter()
        .find(|s| s.name == "Δ")
        .expect("Δ series");
    let weyl_tir::TirKernel::SeriesTable { coeffs, .. } = &prec_gap.kernel else {
        panic!("expected SeriesTable");
    };
    // Perturbation is -2 J Σ σˣ_i σˣ_{i+1}, so Δ = 2 - 4 J.
    assert_eq!(coeffs[1], weyl_num::Rational::from_i64(-4));

    // Capture-avoiding hygiene: caller index `i` is not captured by macro binder `Σ_{i ∈ ...}`.
    let hygiene_src = "
given Λ : open chain of 2 sites
given σ : qubit on vertices(Λ)
given J : small parameter
define Pair(j, Lset) ≔ Σ_{i ∈ vertices(Lset)} σˣ_i σˣ_j
define H ≔ − Σ_{i ∈ vertices(Λ)} Pair(i, Λ)
";
    let hyg = CompileSession::from_source("param-hygiene.weyl", hygiene_src).check();
    assert!(!hyg.has_errors(), "{:?}", hyg.diagnostics);
    assert!(
        hyg.hir
            .constructs
            .iter()
            .any(|c| c.name == "H" && c.expansion.contains("w0")),
        "expected capture-avoiding α-renaming in H: {:?}",
        hyg.hir.constructs
    );

    // Unused unary recursion is rejected with E0101.
    let unary_rec = "
given x : real number
define Loop(a) ≔ Loop(a) + 1
";
    let unary_diags = CompileSession::from_source("param-unary-rec.weyl", unary_rec)
        .check()
        .diagnostics;
    assert!(
        unary_diags
            .iter()
            .any(|d| d.code == weyl_syntax::DiagCode::E0101 && d.message.contains("recursive")),
        "{unary_diags:?}"
    );

    // Duplicate-parameter-only definition still emits E0101 (not silently dropped).
    let dup_param = "
given x : real number
define Bad(a, a) ≔ a
";
    let dup_diags = CompileSession::from_source("param-dup.weyl", dup_param)
        .check()
        .diagnostics;
    assert!(
        dup_diags
            .iter()
            .any(|d| d.code == weyl_syntax::DiagCode::E0101 && d.message.contains("twice")),
        "{dup_diags:?}"
    );

    // Deeply nested argument blowup is bounded and rejected with E0101.
    let mut nested = "x".to_string();
    for _ in 0..20 {
        nested = format!("Dup({nested}, x)");
    }
    let blowup =
        format!("given x : real number\ndefine Dup(a, b) ≔ a + a + b\ndefine H ≔ {nested}\n");
    let blowup_diags = CompileSession::from_source("param-blowup.weyl", &blowup)
        .check()
        .diagnostics;
    assert!(
        blowup_diags
            .iter()
            .any(|d| d.code == weyl_syntax::DiagCode::E0101),
        "{blowup_diags:?}"
    );
}

#[test]
fn projection_operators_verify_subspace_preservation_and_compose_with_sw() {
    // Heisenberg dimer conserves S_z: `project H to S_z = 0` succeeds and preserves Hermiticity.
    let ok_sz = "
units J = 1
given Λ : open chain of 2 sites
given σ : qubit on vertices(Λ)
given J : energy
define H ≔ (J / 4) (σˣ_1 σˣ_2 + σʸ_1 σʸ_2 + σᶻ_1 σᶻ_2)
define H_sz0 ≔ project H to S_z = 0
claim H_sz0 : Hermitian
";
    let checked = CompileSession::from_source("proj-sz-ok.weyl", ok_sz).check();
    assert!(!checked.has_errors(), "{:?}", checked.diagnostics);

    // Transverse field breaks S_z conservation: `project H to S_z = 0` is rejected with E0305.
    let bad_sz = "
given Λ : open chain of 2 sites
given σ : qubit on vertices(Λ)
define H ≔ σᶻ_1 σᶻ_2 + σˣ_1
define H_sz0 ≔ project H to S_z = 0
";
    let bad = CompileSession::from_source("proj-sz-bad.weyl", bad_sz).check();
    assert!(
        bad.diagnostics.iter().any(|d| {
            d.code == weyl_syntax::DiagCode::E0305
                && d.message
                    .contains("does not preserve the projected subspace")
                && format!("{:?}", d.reasoning).contains("T-Project")
        }),
        "{:?}",
        bad.diagnostics
    );

    // Hubbard dimer: raw hopping V does NOT preserve `no double occupancy`, whereas
    // the SW effective Hamiltonian H_eff DOES preserve `no double occupancy`!
    let hubbard = include_str!("../../../examples/hubbard_dimer_sw.weyl");
    let ok_nodocc = format!(
        "{hubbard}\n\
define H_tj ≔ project H_eff to no double occupancy
claim H_tj : Hermitian
"
    );
    let rep = CompileSession::from_source("proj-nodocc-ok.weyl", &ok_nodocc)
        .run_pipeline()
        .unwrap_or_else(|d| {
            let s = CompileSession::from_source("proj-nodocc-ok.weyl", &ok_nodocc);
            panic!("{}", s.render_diagnostics(&d))
        });
    assert_eq!(rep.status(), "completed");

    let bad_nodocc = format!(
        "{hubbard}\n\
define V_bad ≔ project V to no double occupancy
"
    );
    let bad_nd = CompileSession::from_source("proj-nodocc-bad.weyl", &bad_nodocc).check();
    assert!(
        bad_nd
            .diagnostics
            .iter()
            .any(|d| d.code == weyl_syntax::DiagCode::E0305),
        "{:?}",
        bad_nd.diagnostics
    );

    // Chained projections (`project A to S_z = 0` where `A = project H to N = 2`) resolve recursively.
    let chained_proj = format!(
        "{hubbard}\n\
define H_n2 ≔ project H_eff to N = 2
define H_n2_sz0 ≔ project H_n2 to S_z = 0
claim H_n2_sz0 : Hermitian
"
    );
    let chained_rep = CompileSession::from_source("proj-chain.weyl", &chained_proj).check();
    assert!(!chained_rep.has_errors(), "{:?}", chained_rep.diagnostics);

    // Truncated boson symbolic claim respects the cutoff: `[a_1, a†_1] = 1` is FALSE for max occupation 1!
    let false_ccr = "
given Λ : open chain of 2 sites
given a : boson on vertices(Λ) with max occupation 1
claim [a_1, a†_1] = 1
";
    let false_ccr_check = CompileSession::from_source("trunc-ccr-false.weyl", false_ccr).check();
    assert!(
        false_ccr_check.has_errors(),
        "expected [a_1, a†_1] = 1 to be rejected for max occupation 1"
    );

    // Invalid max occupation (0 or 65536) is rejected with E0412 rather than silently uncapped.
    for bad_cap in ["0", "65536"] {
        let bad_src = format!(
            "given Λ : open chain of 2 sites\ngiven a : boson on vertices(Λ) with max occupation {bad_cap}\n"
        );
        let c = CompileSession::from_source("bad-cap.weyl", &bad_src).check();
        assert!(
            c.diagnostics
                .iter()
                .any(|d| d.code == weyl_syntax::DiagCode::E0412),
            "expected E0412 for max occupation {bad_cap}: {:?}",
            c.diagnostics
        );
    }
}

#[test]
fn lattice_sw_and_pcut_results_compose_as_operators() {
    let lattice_sw_chain = "
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given J : small parameter
define H₀ ≔ − Σ_i σᶻ_i
define H  ≔ H₀ − J Σ_i σˣ_i σˣ_{i+1}
expand H_eff ≔ SW of H around H₀ to O(J³)
claim H_eff : Hermitian
expand H_eff2 ≔ SW of H_eff around H₀ to O(J³)
claim H_eff2 : Hermitian
define ω₁(k) ≔ one-particle dispersion of H_eff
define ω₂(k) ≔ one-particle dispersion of H_eff2
";
    let rep_sw = CompileSession::from_source("lat-sw-compose.weyl", lattice_sw_chain)
        .run_pipeline()
        .unwrap_or_else(|d| {
            let s = CompileSession::from_source("lat-sw-compose.weyl", lattice_sw_chain);
            panic!("{}", s.render_diagnostics(&d))
        });
    assert_eq!(rep_sw.status(), "completed");
    assert_eq!(rep_sw.effective.len(), 2);
    assert_eq!(
        rep_sw.effective[0].numeric().unwrap().terms,
        rep_sw.effective[1].numeric().unwrap().terms
    );

    let pcut_to_sw = "
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given J : small parameter
define H₀ ≔ − Σ_i σᶻ_i
define H  ≔ H₀ − J Σ_i σˣ_i σˣ_{i+1}
expand H_pcut ≔ pCUT of H around H₀ to O(J³)
claim H_pcut : Hermitian
expand H_next ≔ SW of H_pcut around H₀ to O(J³)
claim H_next : Hermitian
";
    let rep_pcut = CompileSession::from_source("pcut-compose.weyl", pcut_to_sw)
        .run_pipeline()
        .unwrap_or_else(|d| {
            let s = CompileSession::from_source("pcut-compose.weyl", pcut_to_sw);
            panic!("{}", s.render_diagnostics(&d))
        });
    assert_eq!(rep_pcut.status(), "completed");
    assert_eq!(rep_pcut.effective.len(), 1);
    assert_eq!(rep_pcut.effective[0].name(), "H_next");
    assert_eq!(
        rep_pcut.effective[0].numeric().unwrap().terms,
        rep_sw.effective[0].numeric().unwrap().terms
    );
}

/// A numeric mixed cluster with a finite space whose dimension is no power of two, so that
/// the model records a physical subspace.
fn rep_sw_numeric() -> weylc::PipelineReport {
    let source = "
given Λ : dimer
given T : space basis (empty,up,down) roots 4 statistics 2 grades (0,1,1) generators (z ((2,2,1),(3,3,1)) adjoint z, x ((1,2,1)) adjoint y, y ((2,1,1)) adjoint x) on vertices(Λ)
given g : small parameter
define H₀ ≔ Σ_i Tᶻ_i
define H ≔ H₀ + g Σ_⟨i,j⟩ (Tʸ_i Tˣ_j + Tʸ_j Tˣ_i)
expand H_eff ≔ SW of H around H₀ to O(g³)
";
    CompileSession::from_source("numeric-round-trip.weyl", source)
        .run_pipeline()
        .unwrap_or_else(|d| {
            let s = CompileSession::from_source("numeric-round-trip.weyl", source);
            panic!("{}", s.render_diagnostics(&d))
        })
}

fn symbolic(
    effective: &weyl_hir::sir::SwEffective,
) -> &weyl_hir::sir::Symbolic<weyl_hir::EffectiveHamiltonian<weyl_canonical::SymRatFunc>> {
    match effective {
        weyl_hir::sir::SwEffective::Symbolic(s) => s,
        weyl_hir::sir::SwEffective::Numeric(n) => panic!("`{}` has numeric energy scales", n.name),
    }
}

#[test]
fn symbolic_energy_denominators_and_multiscale_nested_sw() {
    let hubbard_sym = "
given Λ : open chain of 2 sites
given c↑, c↓ : fermion on vertices(Λ)
given U : real
given t : small parameter
given 𝒮 : spin rotations of (c↑, c↓)
define H₀ ≔ U Σ_i c↑†_i c↑_i c↓†_i c↓_i
define V  ≔ − t (c↑†_1 c↑_2 + c↑†_2 c↑_1 + c↓†_1 c↓_2 + c↓†_2 c↓_1)
define H  ≔ H₀ + V
expand H_eff ≔ SW of H around H₀ to O(t³)
claim H_eff : Hermitian
compare H_eff with exact spectrum
compare H_eff with exact diagonalization at U = 5, t = 1/20
";
    let rep_u = CompileSession::from_source("hubbard-sym-u.weyl", hubbard_sym)
        .run_pipeline()
        .unwrap_or_else(|d| {
            let s = CompileSession::from_source("hubbard-sym-u.weyl", hubbard_sym);
            panic!("{}", s.render_diagnostics(&d))
        });
    assert_eq!(rep_u.status(), "completed");
    assert_eq!(rep_u.verification(), "pass");
    assert_eq!(rep_u.effective.len(), 1);
    let eff_u = symbolic(&rep_u.effective[0]);
    assert_eq!(eff_u.h0_params, vec!["U"]);
    assert!(!eff_u.data.terms.is_empty());
    let order2_u = eff_u
        .data
        .terms
        .iter()
        .find(|(e, _)| *e == vec![2])
        .expect("order t^2 terms");
    assert!(
        order2_u
            .1
            .iter()
            .any(|t| t.coeff.format_with_vars(&eff_u.h0_params).contains("/U")),
        "expected 1/U symbolic denominator at order t^2, got {:?}",
        eff_u.data.terms
    );

    let two_scale = "
given Λ : open chain of 2 sites
given c↑, c↓ : fermion on vertices(Λ)
given U, Δ : real
given t : small parameter
define H₀ ≔ U c↑†_1 c↑_1 c↓†_1 c↓_1 + Δ (c↑†_2 c↑_2 + c↓†_2 c↓_2)
define V  ≔ − t (c↑†_1 c↑_2 + c↑†_2 c↑_1 + c↓†_1 c↓_2 + c↓†_2 c↓_1)
define H  ≔ H₀ + V
expand H_eff ≔ SW of H around H₀ to O(t³)
claim H_eff : Hermitian
compare H_eff with exact spectrum
";
    let rep_2 = CompileSession::from_source("two-scale-sw.weyl", two_scale)
        .run_pipeline()
        .unwrap_or_else(|d| {
            let s = CompileSession::from_source("two-scale-sw.weyl", two_scale);
            panic!("{}", s.render_diagnostics(&d))
        });
    assert_eq!(rep_2.status(), "completed");
    assert_eq!(rep_2.verification(), "pass");
    let eff_2 = symbolic(&rep_2.effective[0]);
    let order2_two = eff_2
        .data
        .terms
        .iter()
        .find(|(e, _)| *e == vec![2])
        .expect("order t^2 terms");
    let formatted: Vec<String> = order2_two
        .1
        .iter()
        .map(|t| t.coeff.format_with_vars(&eff_2.h0_params))
        .collect();
    assert!(
        formatted
            .iter()
            .any(|s| s.contains("U - Δ") || s.contains("U + -Δ")),
        "expected 1/(U - Δ) symbolic denominator, got {formatted:?}"
    );

    let non_commuting = "
given Λ : dimer
given σ : qubit on vertices(Λ)
given U, Δ : real
given g : small parameter
define H₀ ≔ U σᶻ_1 + Δ σˣ_1
define H  ≔ H₀ + g σˣ_2
expand H_eff ≔ SW of H around H₀ to O(g³)
";
    let nc = CompileSession::from_source("non-comm-sym-h0.weyl", non_commuting).check();
    assert!(
        nc.diagnostics
            .iter()
            .any(|d| d.code == weyl_syntax::DiagCode::E0412 && d.message.contains("commute")),
        "non-commuting symbolic H0 must be rejected with E0412: {:?}",
        nc.diagnostics
    );

    let heisenberg_sym_j = "
given Λ : open chain of 2 sites
given c↑, c↓ : fermion on vertices(Λ)
given J : real
given h : small parameter
define Sz₁ ≔ (c↑†_1 c↑_1 − c↓†_1 c↓_1) / 2
define Sz₂ ≔ (c↑†_2 c↑_2 − c↓†_2 c↓_2) / 2
define H₀ ≔ J (Sz₁ Sz₂ + (c↑†_1 c↓_1 c↓†_2 c↑_2 + c↓†_1 c↑_1 c↑†_2 c↓_2) / 2)
define H  ≔ H₀ + h (Sz₁ − Sz₂)
expand H_eff ≔ SW of H around H₀ to O(h³)
claim H_eff : Hermitian
compare H_eff with exact spectrum
";
    let rep_j = CompileSession::from_source("heisenberg-sym-j.weyl", heisenberg_sym_j)
        .run_pipeline()
        .unwrap_or_else(|d| {
            let s = CompileSession::from_source("heisenberg-sym-j.weyl", heisenberg_sym_j);
            panic!("{}", s.render_diagnostics(&d))
        });
    assert_eq!(rep_j.status(), "completed");
    assert_eq!(rep_j.verification(), "pass");
    let eff_j = symbolic(&rep_j.effective[0]);
    let order2_j = eff_j
        .data
        .terms
        .iter()
        .find(|(e, _)| *e == vec![2])
        .expect("order h^2 terms");
    assert!(
        order2_j
            .1
            .iter()
            .any(|t| t.coeff.format_with_vars(&eff_j.h0_params).contains("/J")),
        "expected 1/J symbolic denominator, got {:?}",
        order2_j.1
    );

    let nested_sym = "
given Λ : open chain of 2 sites
given c↑, c↓ : fermion on vertices(Λ)
given U : real
given t, h : small parameter
define H₀ ≔ U Σ_i c↑†_i c↑_i c↓†_i c↓_i
define V  ≔ − t (c↑†_1 c↑_2 + c↑†_2 c↑_1 + c↓†_1 c↓_2 + c↓†_2 c↓_1)
define H₁ ≔ H₀ + V
expand E₁ ≔ SW of H₁ around H₀ to O(t³)
define W  ≔ c↑†_1 c↑_2 + c↑†_2 c↑_1 + c↓†_1 c↓_2 + c↓†_2 c↓_1
define W_eff ≔ dress W in E₁
define H₂ ≔ E₁ + h W_eff
expand E₂ ≔ SW of H₂ around H₀ to total order 2 in (t, h)
claim E₂ : Hermitian
compare E₂ with exact spectrum
";
    let rep_ms = CompileSession::from_source("nested-sym-sw.weyl", nested_sym)
        .run_pipeline()
        .unwrap_or_else(|d| {
            let s = CompileSession::from_source("nested-sym-sw.weyl", nested_sym);
            panic!("{}", s.render_diagnostics(&d))
        });
    assert_eq!(rep_ms.status(), "completed");
    assert_eq!(rep_ms.verification(), "pass");
    let e2 = symbolic(rep_ms.effective.iter().find(|e| e.name() == "E₂").unwrap());
    assert_eq!(e2.h0_params, vec!["U"]);
    assert!(
        e2.data
            .terms
            .iter()
            .flat_map(|(_, ts)| ts.iter())
            .any(|t| t.coeff.format_with_vars(&e2.h0_params).contains("/U")),
        "expected nested symbolic SW to preserve 1/U denominators, got {:?}",
        e2.data.terms
    );

    // Report containing symbolic SymRatFunc terms must serialize cleanly to JSON.
    let rep_json = serde_json::to_value(&rep_u).expect("symbolic SW report serializes to JSON");
    assert!(
        !rep_json["effective"][0]["terms"]
            .as_array()
            .unwrap()
            .is_empty()
    );

    // Models and results of either field survive a round trip through JSON.
    assert!(
        rep_sw_numeric().sir.fermi[0]
            .numeric()
            .is_ok_and(|m| !m.physical.is_empty())
    );
    for report in [&rep_u, &rep_sw_numeric()] {
        for model in &report.sir.fermi {
            let text = serde_json::to_string(model).unwrap();
            let back: weyl_hir::sir::SwModel = serde_json::from_str(&text).unwrap();
            assert_eq!(&back, model);
        }
        for effective in &report.effective {
            let text = serde_json::to_string(effective).unwrap();
            let back: weyl_hir::sir::SwEffective = serde_json::from_str(&text).unwrap();
            assert_eq!(&back, effective);
        }
    }

    // Two ED comparisons at DIFFERENT symbolic H0 scales (U = 5 vs U = 10) must NOT compute
    // an observed remainder-order slope across different Hamiltonians.
    let two_u_ed = "
given Λ : open chain of 2 sites
given c↑, c↓ : fermion on vertices(Λ)
given U : real
given t : small parameter
given 𝒮 : spin rotations of (c↑, c↓)
define H₀ ≔ U Σ_i c↑†_i c↑_i c↓†_i c↓_i
define V  ≔ − t (c↑†_1 c↑_2 + c↑†_2 c↑_1 + c↓†_1 c↓_2 + c↓†_2 c↓_1)
define H  ≔ H₀ + V
expand H_eff ≔ SW of H around H₀ to O(t³)
compare H_eff with exact diagonalization at U = 5, t = 1/10
compare H_eff with exact diagonalization at U = 10, t = 1/20
";
    let rep_two_u = CompileSession::from_source("two-u-ed.weyl", two_u_ed)
        .run_pipeline()
        .unwrap();
    assert_eq!(rep_two_u.spectral_errors.len(), 2);
    assert!(
        rep_two_u.spectral_errors[1].observed_order.is_none(),
        "ED comparisons at distinct U values must not compute a cross-U observed order: {:?}",
        rep_two_u.spectral_errors
    );

    // Exact diagonalization against a symbolic-H0 SW expansion must require explicit H0 scales.
    let missing_u_ed = "
given Λ : open chain of 2 sites
given c↑, c↓ : fermion on vertices(Λ)
given U : real
given t : small parameter
define H₀ ≔ U Σ_i c↑†_i c↑_i c↓†_i c↓_i
define V  ≔ − t (c↑†_1 c↑_2 + c↑†_2 c↑_1 + c↓†_1 c↓_2 + c↓†_2 c↓_1)
define H  ≔ H₀ + V
expand H_eff ≔ SW of H around H₀ to O(t³)
compare H_eff with exact diagonalization at t = 1/20
";
    let err_ed = CompileSession::from_source("missing-u-ed.weyl", missing_u_ed)
        .run_pipeline()
        .expect_err("ED without explicit U must fail");
    assert!(
        err_ed
            .iter()
            .any(|d| d.code == weyl_syntax::DiagCode::E0412),
        "expected E0412 for missing symbolic H0 scale in ED: {err_ed:?}"
    );

    // Scalar SW observable `spin exchange` must reject symbolic-H0 expansions cleanly instead of returning 0.
    let sym_spin_ex = "
given Λ : open chain of 2 sites
given c↑, c↓ : fermion on vertices(Λ)
given U : real
given t : small parameter
define H₀ ≔ U Σ_i c↑†_i c↑_i c↓†_i c↓_i
define V  ≔ − t (c↑†_1 c↑_2 + c↑†_2 c↑_1 + c↓†_1 c↓_2 + c↓†_2 c↓_1)
define H  ≔ H₀ + V
expand H_eff ≔ SW of H around H₀ to O(t³)
define J_ex ≔ spin exchange of H_eff on (1, 2)
";
    let chk_ex = CompileSession::from_source("sym-spin-ex.weyl", sym_spin_ex).check();
    assert!(
        chk_ex.has_errors(),
        "spin exchange on symbolic-H0 SW must be rejected cleanly"
    );
}

#[test]
fn referenced_lattice_sw_reuses_clusters_and_effective_operator() {
    let source = "
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given J : small parameter
define H₀ ≔ − Σ_i σᶻ_i
define H  ≔ H₀ − J Σ_i σˣ_i σˣ_{i+1}
expand H_eff ≔ SW of H around H₀ to O(J³)
";
    let baseline = CompileSession::from_source("lat-base.weyl", source)
        .run_pipeline()
        .unwrap();
    assert!(!baseline.elaboration.expansions.contains_key("H_eff"));
    let referenced_src =
        format!("{source}claim H_eff : Hermitian\nexpand Again ≔ SW of H_eff around H₀ to O(J³)\n");
    let session = CompileSession::from_source("lat-ref.weyl", &referenced_src);
    let referenced = session.run_pipeline().unwrap();
    let other = CompileSession::from_source("lat-other.weyl", &referenced_src).check();
    let weyl_hir::ElaboratedExpansion::Lattice(first) =
        &referenced.elaboration.expansions["H_eff"].1
    else {
        panic!("missing lattice artifact")
    };
    let weyl_hir::ElaboratedExpansion::Lattice(second) = &other.artifacts.expansions["H_eff"].1
    else {
        panic!("missing independent lattice artifact")
    };
    assert!(!std::sync::Arc::ptr_eq(first, second));
    assert_eq!(first.clusters, referenced.sw_clusters["H_eff"]);
    assert_eq!(first.plan, second.plan);
    let mut overrides = weylc::PlanOverrides::new();
    overrides.insert(
        "sw.expand".into(),
        serde_json::json!({"max_terms": weyl_series::sw::SwOptions::default().max_terms}),
    );
    let limited = session
        .run_pipeline_with(&overrides, Default::default())
        .unwrap();
    assert!(
        !limited
            .telemetry
            .iter()
            .flat_map(|t| &t.hints)
            .any(|h| h.contains("reused lattice SW"))
    );
    overrides.insert("sw.expand".into(), serde_json::json!({"clusters": []}));
    let errors = session
        .run_pipeline_with(&overrides, Default::default())
        .unwrap_err();
    assert!(
        errors
            .iter()
            .any(|d| d.message.contains("recorded clusters"))
    );
    assert!(
        referenced.telemetry.iter().any(|t| t.node == "sw.expand"
            && t.hints
                .iter()
                .any(|h| h == "reused lattice SW expansion from elaboration cache")),
        "{:?}",
        referenced.telemetry
    );
    assert_eq!(referenced.effective[0], baseline.effective[0]);
    assert!(!baseline.sw_clusters["H_eff"].is_empty());
    assert_eq!(
        referenced.sw_clusters["H_eff"],
        baseline.sw_clusters["H_eff"]
    );
    let plan = |r: &weylc::PipelineReport| {
        r.sw_cluster_plans
            .get("H_eff")
            .cloned()
            .unwrap_or(serde_json::Value::Null)
    };
    assert!(!plan(&baseline).is_null());
    assert_eq!(plan(&referenced), plan(&baseline));
}
