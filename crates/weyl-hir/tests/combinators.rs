//! High-level constructions: expansion, model types, theorem 6.

use weyl_hir::{ElaborateResult, TheoryMorphism, elaborate, query};
use weyl_syntax::{DiagCode, FileId, parse};

const EXAMPLE: &str = include_str!("../../../examples/toric_gauge_combinators.weyl");

fn run(src: &str) -> ElaborateResult {
    let parsed = parse(src, FileId(0));
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    elaborate(&parsed.syntax(), FileId(0))
}

fn codes(res: &ElaborateResult) -> Vec<DiagCode> {
    res.diagnostics.iter().map(|d| d.code).collect()
}

const HEADER: &str = "\
given  Λ  : square lattice on a cylinder (circumference L, height W)
given  ∂Λ : boundary of Λ at y = 0 with dangling edges d_i
given  ∂top : smooth termination of Λ at y = W
given  J  : positive integer
given  x, κ₁, κ₂ : small parameter
define bulk ≔ gauge ℤ₂ in (J · paramagnet on vertices(Λ)) with flux energy J
";

#[test]
fn the_example_expands_to_the_benchmark_and_every_refinement_is_verified() {
    let res = run(EXAMPLE);
    assert!(res.diagnostics.is_empty(), "{:#?}", res.diagnostics);
    let m = &res.module;
    let expanded = m.expanded_source.as_deref().unwrap();
    eprintln!("{expanded}");

    // The constructions expand to the hand-written core terms.
    assert!(expanded.contains("define bulk ≔ − J Σ_v A_v − J Σ_p B_p"));
    assert!(expanded.contains("define R ≔ Σ_i P_i"));
    assert!(expanded.contains("define S ≔ Σ_i σˣ_{d_i}"));
    assert!(expanded.contains("given  σ : qubit on edges(Λ)"));
    assert!(
        expanded.contains("topological order D(ℤ₂) with e ↔ A_v = −1, m ↔ B_p = −1 or P_i = −1")
    );
    // Lines without a construction are copied verbatim.
    assert!(expanded.contains("define H₀ ≔ bulk − R\n"));

    // Model types carry what the verbose version had to declare by hand.
    let ty = |name: &str| &m.models.iter().find(|i| i.name == name).unwrap().ty;
    assert!(m.models.iter().all(|i| i.admissible));
    assert_eq!(ty("bulk").topo.as_ref().unwrap().theory, "D(ℤ₂)");
    assert!(ty("bulk").topo.as_ref().unwrap().fixed_point.is_empty());
    assert_eq!(ty("bulk").symmetry.as_deref(), Some("ℤ₂^(1)"));
    assert_eq!(
        ty("R").condensates,
        vec![("∂Λ".into(), vec!["1".into(), "e".into()])]
    );
    assert_eq!(
        ty("S").condensates,
        vec![("∂Λ".into(), vec!["1".into(), "m".into()])]
    );
    assert_eq!(ty("H₀").condensates, ty("R").condensates);
    // Away from the fixed point the type claims the phase only where the extra terms vanish.
    assert_eq!(
        ty("H").topo.as_ref().unwrap().fixed_point,
        vec!["x = 0", "κ₁ = 0", "κ₂ = 0"]
    );

    // T-Bdy re-derived each refinement from the expansion with the centralizer solver.
    let verified = |ham: &str, anyon: &str| {
        m.verified_condensates
            .iter()
            .any(|(h, b, l)| h == ham && b == "∂Λ" && l.iter().any(|a| a == anyon))
    };
    assert!(verified("Hfix1", "e"), "{:?}", m.verified_condensates);
    assert!(verified("Hfix2", "m"), "{:?}", m.verified_condensates);
    assert!(verified("H₀", "e"));
    assert!(verified("H", "e"));
    // Only the model's own Hamiltonian refines later charge checks.
    assert_eq!(
        m.condensates,
        vec![("∂Λ".into(), vec!["1".into(), "e".into()])]
    );

    // Topological orders are computed, not declared.
    assert_eq!(m.topo_defs.len(), 1);
    assert_eq!(m.topo_defs[0].anyons.len(), 4);
    assert_eq!(m.constructs.len(), 6);
}

#[test]
fn both_spellings_lower_to_the_same_symbolic_model() {
    let verbose = include_str!("../../../examples/toric_boundary.weyl");
    let (a, _) = weyl_hir::lower_to_sir(&run(EXAMPLE).module);
    let (b, _) = weyl_hir::lower_to_sir(&run(verbose).module);
    let key = |m: &weyl_hir::SirModel| {
        let mut terms: Vec<String> = m
            .terms
            .iter()
            .map(|t| {
                format!(
                    "{:?} {:?} {} {}",
                    t.local.factors, t.coeff.terms, t.orbit.region_class.0, t.tags.is_unperturbed
                )
            })
            .collect();
        terms.sort();
        terms
    };
    assert_eq!(key(&a), key(&b));
}

#[test]
fn false_identities_are_refuted_by_normal_form() {
    // The dual of the boundary chain is not the chain itself away from x = 1.
    let src = format!(
        "{HEADER}define R ≔ boundary terms of bulk at ∂Λ condensing {{1, e}}
define S ≔ boundary terms of bulk at ∂Λ condensing {{1, m}}
claim  dual of (R + x S) under KW(∂Λ) = R + x S
"
    );
    let res = run(&src);
    assert_eq!(codes(&res), vec![DiagCode::E0340], "{:#?}", res.diagnostics);
    assert!(
        res.diagnostics[0]
            .reasoning
            .iter()
            .any(|r| r.rule == "ClaimEq")
    );

    // A wrong coefficient in the hand-written version is caught.
    let src = format!(
        "{HEADER}define R ≔ boundary terms of bulk at ∂Λ condensing {{1, e}}
define H₀ ≔ bulk − R
define H_wrong ≔ − J Σ_v A_v − 2 J Σ_p B_p − Σ_i P_i
claim  H₀ = H_wrong
"
    );
    let res = run(&src);
    assert_eq!(codes(&res), vec![DiagCode::E0340], "{:#?}", res.diagnostics);
    // The error points into the user's source, not into the expansion.
    let label = &res.diagnostics[0].labels[0];
    assert!(src[label.span.start as usize..label.span.end as usize].contains("H₀ = H_wrong"));
}

#[test]
fn premises_of_the_rules_are_enforced() {
    let reject = |tail: &str, code: DiagCode, needle: &str| {
        let res = run(&format!("{HEADER}{tail}\n"));
        assert!(
            res.diagnostics
                .iter()
                .any(|d| d.code == code && d.message.contains(needle)),
            "expected {code:?} containing `{needle}` for `{tail}`, got {:#?}",
            res.diagnostics
        );
    };
    // BoundaryTerms: the algebra must be Lagrangian.
    reject(
        "define F ≔ boundary terms of bulk at ∂Λ condensing {1, f}",
        DiagCode::E0360,
        "Lagrangian",
    );
    reject(
        "define F ≔ boundary terms of bulk at ∂Λ condensing {1}",
        DiagCode::E0360,
        "Lagrangian",
    );
    // … on a declared boundary, with a realisation that is determined.
    reject(
        "define F ≔ boundary terms of bulk at ∂Ω condensing {1, e}",
        DiagCode::E0101,
        "not a declared boundary",
    );
    reject(
        "define F ≔ boundary terms of bulk at ∂top condensing {1, e}",
        DiagCode::E0101,
        "candidates",
    );
    // Gauge: only an on-site ℤ₂ symmetry of a matter model.
    reject(
        "define G ≔ gauge ℤ₃ in (paramagnet on vertices(Λ))",
        DiagCode::E0101,
        "oriented square lattice",
    );
    reject("define G ≔ gauge ℤ₂ in bulk", DiagCode::E0101, "ℤ₂");
    reject(
        "define G ≔ gauge ℤ₂ in (paramagnet on vertices(Ω))",
        DiagCode::E0101,
        "unknown lattice",
    );
    // Stack: a tensor product needs independent degrees of freedom.
    reject(
        "define T ≔ stack(bulk, bulk)",
        DiagCode::E0101,
        "share the degrees of freedom",
    );
    // Dual: every term must lie in the bond algebra of the duality.
    reject(
        "define K ≔ dual of bulk under KW(∂Λ)",
        DiagCode::E0101,
        "outside the bond algebra",
    );
    reject(
        "define K ≔ dual of bulk under EM(Λ)",
        DiagCode::E0101,
        "self-dual",
    );
    // Condense: the algebra must be condensable.
    reject(
        "define 𝒯 ≔ condense {1, f} in D(ℤ₂)",
        DiagCode::E0360,
        "not a condensable algebra",
    );
    reject(
        "define 𝒯 ≔ condense {1, e₁e₂} in D(ℤ₂) ⊠ D(ℤ₂)\nclaim 𝒯 = D(ℤ₄)",
        DiagCode::E0340,
        "different topological orders",
    );
    // Couple: the coupling must be Hermitian (checked on the expansion by T-Ham).
    let res = run(&format!(
        "{HEADER}given σ : qubit on edges(Λ)\ndefine C ≔ couple bulk by (σˣ_{{d_i}} σᶻ_{{d_i}})\n"
    ));
    assert!(
        !res.diagnostics.is_empty(),
        "a non-Hermitian coupling must be rejected"
    );
}

#[test]
fn couple_integrate_and_smooth_boundaries_expand() {
    let res = run(&format!(
        "{HEADER}given σ : qubit on edges(Λ)
define V ≔ − x Σ_i σˣ_{{d_i}}
define C ≔ couple bulk by V
define T ≔ boundary terms of bulk at ∂top condensing {{1, m}}
define R ≔ boundary terms of bulk at ∂Λ condensing {{1, e}}
define H₀ ≔ bulk − R
define H ≔ H₀ + V
define K ≔ integrate out H₀ in H to O(x⁴)
"
    ));
    assert!(res.diagnostics.is_empty(), "{:#?}", res.diagnostics);
    let expanded = res.module.expanded_source.as_deref().unwrap();
    eprintln!("{expanded}");
    assert!(expanded.contains("define C ≔ − J Σ_v A_v − J Σ_p B_p + V"));
    assert!(expanded.contains("claim  V : Hermitian, local"));
    assert!(expanded.contains("expand K ≔ pCUT of H around H₀ to O(x⁴)"));
    let c = &res.module.models.iter().find(|i| i.name == "C").unwrap().ty;
    assert_eq!(c.topo.as_ref().unwrap().fixed_point, vec!["V = 0"]);
    assert!(c.symmetry.is_none());
    // The smooth termination condenses m with no extra terms; T-Bdy confirms it.
    assert!(
        res.module
            .verified_condensates
            .iter()
            .any(|(_, b, l)| b == "∂top" && l.iter().any(|a| a == "m"))
    );
}

#[test]
fn gauge_of_named_matter_and_boundary_duality_keep_their_sources() {
    let src = HEADER.replace(
        "gauge ℤ₂ in (J · paramagnet on vertices(Λ))",
        "J · paramagnet on vertices(Λ)\ndefine Gauged ≔ gauge ℤ₂ in bulk",
    );
    let res = run(&format!(
        "{src}define Chain ≔ boundary terms of Gauged at ∂Λ condensing {{1, e}}\ndefine Image ≔ dual of Chain under KW(∂Λ)"
    ));
    assert!(res.diagnostics.is_empty(), "{:#?}", res.diagnostics);
    let hir = &res.module;
    assert!(
        matches!(query::theory_morphism(hir, "Gauged"), Some(TheoryMorphism::Gauge { group, model }) if group == "ℤ₂" && model == "bulk")
    );
    assert!(
        matches!(query::theory_morphism(hir, "Image"), Some(TheoryMorphism::Dual { model, duality }) if model == "Chain" && duality == "KW(∂Λ)")
    );
    for name in ["Gauged", "Image"] {
        assert!(hir.types.named_types[name].err.is_exact());
    }
}

#[test]
fn electric_magnetic_duality_exchanges_stars_and_plaquettes_on_a_torus() {
    let torus = "\
given  Λ : square lattice on a torus (L by L)
given  J, K : positive integer
define TC ≔ gauge ℤ₂ in (J · paramagnet on vertices(Λ)) with flux energy K
define TC_dual ≔ dual of TC under EM(Λ)
";
    // Stars and plaquettes trade places, each keeping the other's coupling.
    let res = run(&format!(
        "{torus}define TC_swapped ≔ − K Σ_v A_v − J Σ_p B_p\nclaim TC_dual = TC_swapped\n"
    ));
    assert!(res.diagnostics.is_empty(), "{:#?}", res.diagnostics);
    let expanded = res.module.expanded_source.as_deref().unwrap();
    assert!(
        expanded.contains("define TC_dual ≔ − J Σ_p B_p − K Σ_v A_v"),
        "{expanded}"
    );
    assert!(matches!(query::theory_morphism(&res.module, "TC"),
        Some(TheoryMorphism::Gauge { group, model }) if group == "ℤ₂" && model.contains("paramagnet")));
    assert!(matches!(query::theory_morphism(&res.module, "TC_dual"),
        Some(TheoryMorphism::Dual { model, duality }) if model == "TC" && duality == "EM(Λ)"));
    assert!(res.module.types.named_types["TC"].err.is_exact());
    assert!(res.module.types.named_types["TC_dual"].err.is_exact());
    let dual = &res
        .module
        .models
        .iter()
        .find(|i| i.name == "TC_dual")
        .unwrap()
        .ty;
    assert_eq!(dual.topo.as_ref().unwrap().theory, "D(ℤ₂)");

    // The model is self-dual only at J = K.
    let res = run(&format!("{torus}claim TC_dual = TC\n"));
    assert_eq!(codes(&res), vec![DiagCode::E0340], "{:#?}", res.diagnostics);
    let equal = torus.replace("with flux energy K", "with flux energy J");
    let res = run(&format!("{equal}claim TC_dual = TC\n"));
    assert!(res.diagnostics.is_empty(), "{:#?}", res.diagnostics);
}

#[test]
fn dual_of_a_bond_algebra_operator_is_an_operator_without_a_phase() {
    // `Dual-Op`: the boundary chain `R + x S` is an element of the bond algebra of KW(∂Λ),
    // not a model; its dual is an operator and claims no fixed-point topological order.
    let src = format!(
        "{HEADER}define R ≔ boundary terms of bulk at ∂Λ condensing {{1, e}}
define S ≔ boundary terms of bulk at ∂Λ condensing {{1, m}}
define D ≔ dual of (R + x S) under KW(∂Λ)
claim  D = S + x R
define D₂ ≔ dual of D under KW(∂Λ)
claim  D₂ = R + x S
define D₃ ≔ dual of (2 D − R) under KW(∂Λ)
claim  D₃ = 2 R + 2 x S − S
"
    );
    let res = run(&src);
    assert!(res.diagnostics.is_empty(), "{:#?}", res.diagnostics);
    let hir = &res.module;
    let expanded = hir.expanded_source.as_deref().unwrap();
    assert!(
        expanded.contains("define D ≔ Σ_i σˣ_{d_i} + x Σ_i P_i"),
        "{expanded}"
    );
    for name in ["D", "D₂", "D₃"] {
        // Not registered as a model: no `Model[…]` type, no topological order, no fixed point.
        assert!(
            hir.models.iter().all(|m| m.name != name),
            "{name} typed as a model"
        );
        assert!(hir.types.named_types[name].err.is_exact());
    }
    assert!(hir.models.iter().all(|i| i.admissible));
    assert!(matches!(query::theory_morphism(hir, "D₂"),
        Some(TheoryMorphism::Dual { model, duality }) if model == "D" && duality == "KW(∂Λ)"));

    // The self-dual claim is decided by ClaimEq on the operator.
    let wrong = src.replace("claim  D = S + x R", "claim  D = R + x S");
    let res = run(&wrong);
    assert_eq!(codes(&res), vec![DiagCode::E0340], "{:#?}", res.diagnostics);

    // A bulk term is outside the boundary chain's bond algebra in either reading.
    let res = run(&format!(
        "{HEADER}define R ≔ boundary terms of bulk at ∂Λ condensing {{1, e}}
define K ≔ dual of (R + bulk) under KW(∂Λ)
"
    ));
    assert!(
        res.diagnostics
            .iter()
            .any(|d| d.message.contains("outside the bond algebra")),
        "{:#?}",
        res.diagnostics
    );
}

const CHAIN: &str = "\
given  Λ  : square lattice on a cylinder (circumference L, height W)
given  ∂Λ : boundary of Λ at y = 0 with dangling edges d_i
given  σ  : qubit on edges(Λ)
given  x  : small parameter
define P_i ≔ σᶻ_{d_i} σᶻ_{h_i} σᶻ_{d_{i+1}}      for i ∈ cells(∂Λ)
";

#[test]
fn a_user_declared_duality_is_checked_to_be_a_bond_algebra_isomorphism() {
    // `Duality(𝔅 → 𝔅′)`: the generators and their images are given; the expander checks
    // that the map preserves the adjoint, commutation and the local relations, and the
    // dual of an operator in the algebra is an operator (`Dual-Op`).
    let src = format!(
        "{CHAIN}define K ≔ duality P_i ↦ σˣ_{{d_{{i+1}}}}, σˣ_{{d_i}} ↦ P_i for i ∈ cells(∂Λ)
define H ≔ Σ_i P_i + x Σ_i σˣ_{{d_i}}
define Hd ≔ dual of H under K
claim  Hd = Σ_i σˣ_{{d_i}} + x Σ_i P_i
define Hdd ≔ dual of (2 Hd − Σ_i P_i) under K
claim  Hdd = 2 Σ_i P_i + 2 x Σ_i σˣ_{{d_i}} − Σ_i σˣ_{{d_i}}
"
    );
    let res = run(&src);
    assert!(res.diagnostics.is_empty(), "{:#?}", res.diagnostics);
    let hir = &res.module;
    for name in ["Hd", "Hdd"] {
        assert!(
            hir.models.iter().all(|m| m.name != name),
            "{name} typed as a model"
        );
    }
    assert!(hir.models.iter().all(|i| i.admissible));

    // A wrong claim about the image is refuted by normal form.
    let wrong = src.replace(
        "claim  Hd = Σ_i σˣ_{d_i} + x Σ_i P_i",
        "claim  Hd = Σ_i P_i + x Σ_i σˣ_{d_i}",
    );
    assert_eq!(codes(&run(&wrong)), vec![DiagCode::E0340]);

    let rejects = |decl: &str, needle: &str| {
        let res = run(&format!("{CHAIN}{decl}\n"));
        assert!(
            res.diagnostics.iter().any(|d| d.message.contains(needle)),
            "{decl}: {:#?}",
            res.diagnostics
        );
    };
    // `P_i` and `σˣ_{d_{i-1}}` commute, their images `σˣ_{d_{i-1}}` and `P_i` do not.
    rejects(
        "define B ≔ duality P_i ↦ σˣ_{d_i}, σˣ_{d_i} ↦ P_i for i ∈ cells(∂Λ)",
        "does not preserve multiplication",
    );
    // `σˣ σᶻ` is anti-Hermitian.
    rejects(
        "define B ≔ duality P_i ↦ σˣ_{d_{i+1}} σᶻ_{d_{i+1}}, σˣ_{d_i} ↦ P_i for i ∈ cells(∂Λ)",
        "does not preserve the adjoint",
    );
    rejects(
        "define B ≔ duality P_i ↦ σˣ_{d_{i+1}} + σᶻ_{d_i}, σˣ_{d_i} ↦ P_i for i ∈ cells(∂Λ)",
        "single Pauli string",
    );
    rejects(
        "define B ≔ duality P_i ↦ σˣ_{d_{i+1}}, σˣ_{d_i} ↦ P_i",
        "index domain",
    );
    rejects(
        "define B ≔ duality P_i ↦ σˣ_{d_{i+1}}, σˣ_{d_i} ↦ P_i for i ∈ cells(∂Λ)
define Hd ≔ dual of (Σ_i P_i + x Σ_i σᶻ_{h_i}) under B",
        "outside the bond algebra",
    );
}

#[test]
fn finite_double_constructions_and_mode_elimination() {
    let res = run(
        "model finite group boundary\ngiven G : finite group = S₃\ngiven K : subgroup of G\ngiven Λ : oriented square lattice on a half-plane, ∂Λ : boundary of Λ at y = 0\ndefine matter ≔ paramagnet on vertices(Λ)\ndefine bulk ≔ gauge G in matter\ndefine pair ≔ stack(bulk, bulk)\ndefine A ≔ 𝒜(K)\ndefine R ≔ boundary terms of bulk at ∂Λ condensing A\ndefine H ≔ bulk − R\nclaim all terms of H commute\n",
    );
    assert!(res.diagnostics.is_empty(), "{:?}", res.diagnostics);
    assert_eq!(res.module.modular_orders["pair"].rank(), 64);
    let gauge = res.module.gauge.unwrap();
    assert_eq!(gauge.constructions.len(), 2);
    assert!(gauge.claims.iter().all(|(_, r)| r.verified.len() == 1));

    let res = run(
        "model stacked doubles\ndefine C ≔ D(S₃)\ndefine Pair ≔ stack(C, C)\ndefine Vacuum ≔ condense 𝒜(S₃) in C\n",
    );
    assert!(res.diagnostics.is_empty(), "{:?}", res.diagnostics);
    let pair = &res.module.modular_orders["Pair"];
    assert_eq!(pair.rank(), 64);
    assert_eq!(pair.fusion(0, 9, 9), 1);
    assert_eq!(res.module.modular_orders["Vacuum"].rank(), 1);

    let source = include_str!("../../../examples/phonon_dimer_sw.weyl").replace(
        "expand H_eff ≔ SW of H around H₀",
        "define H_eff ≔ integrate out H₀ in H",
    );
    let res = run(&source);
    assert!(res.diagnostics.is_empty(), "{:?}", res.diagnostics);
    assert_eq!(res.module.sw_models.len(), 1);
}
