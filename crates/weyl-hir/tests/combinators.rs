//! High-level constructions: expansion, model types, theorem 6.

use weyl_hir::{ElaborateResult, TheoryMorphism, elaborate, query};
use weyl_syntax::{DiagCode, FileId, parse};
use weyl_types::{
    BoundaryCondensate,
    FixedPointCondition::{CouplingZero, ParameterZero},
    ModelAlgebra,
    ModelGroup::Z2,
    ModelOrder::{Condensed, Deligne, Double},
    ModelSymmetry::{OnSite, OneForm},
};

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
    assert_eq!(ty("bulk").topo.as_ref().unwrap().theory, Double(Z2));
    assert!(ty("bulk").topo.as_ref().unwrap().fixed_point.is_empty());
    assert_eq!(ty("bulk").symmetry, Some(OneForm(Z2)));
    assert_eq!(ty("bulk").algebra, ModelAlgebra::EdgeQudit(Z2));
    assert_eq!(
        ty("R").condensates,
        vec![BoundaryCondensate {
            boundary: "∂Λ".into(),
            anyons: vec!["1".into(), "e".into()]
        }]
    );
    assert_eq!(
        ty("S").condensates,
        vec![BoundaryCondensate {
            boundary: "∂Λ".into(),
            anyons: vec!["1".into(), "m".into()]
        }]
    );
    assert_eq!(ty("H₀").condensates, ty("R").condensates);
    // Away from the fixed point the type claims the phase only where the extra terms vanish.
    assert_eq!(
        ty("H").topo.as_ref().unwrap().fixed_point,
        ["x", "κ₁", "κ₂"].map(|name| ParameterZero(name.into()))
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
    assert_eq!(codes(&res), vec![DiagCode::E0341], "{:#?}", res.diagnostics);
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
    assert_eq!(codes(&res), vec![DiagCode::E0341], "{:#?}", res.diagnostics);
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
        DiagCode::E0341,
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
    let nested = run(&format!(
        "{HEADER}given σ : qubit on edges(Λ)
define V ≔ − x Σ_i σˣ_{{d_i}}
define R ≔ boundary terms of bulk at ∂Λ condensing {{1, e}}
define H₀ ≔ bulk − R
define K ≔ integrate out H₀ in (couple H₀ by V) to O(x⁴)
"
    ));
    assert!(nested.diagnostics.is_empty(), "{:#?}", nested.diagnostics);
    let expanded = nested.module.expanded_source.as_deref().unwrap();
    assert!(
        expanded.contains(
            "expand K ≔ pCUT of (− J Σ_v A_v − J Σ_p B_p − Σ_i P_i + V) around H₀ to O(x⁴)"
        ),
        "{expanded}"
    );
    let c = &res.module.models.iter().find(|i| i.name == "C").unwrap().ty;
    assert_eq!(
        c.topo.as_ref().unwrap().fixed_point,
        vec![CouplingZero("V".into())]
    );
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
    assert_eq!(dual.topo.as_ref().unwrap().theory, Double(Z2));

    // The model is self-dual only at J = K.
    let res = run(&format!("{torus}claim TC_dual = TC\n"));
    assert_eq!(codes(&res), vec![DiagCode::E0341], "{:#?}", res.diagnostics);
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
    assert_eq!(codes(&res), vec![DiagCode::E0341], "{:#?}", res.diagnostics);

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
    assert_eq!(codes(&run(&wrong)), vec![DiagCode::E0341]);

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
        "model finite group boundary\ngiven G : finite group = S₃\ngiven K : subgroup of G\ngiven Λ : oriented square lattice on a half-plane, ∂Λ : boundary of Λ at y = 0\ndefine matter ≔ paramagnet on vertices(Λ)\ndefine bulk ≔ gauge G in matter\ndefine pair ≔ stack(D(G), D(G))\ndefine A ≔ 𝒜(K)\ndefine R ≔ boundary terms of bulk at ∂Λ condensing A\ndefine H ≔ bulk − R\nclaim all terms of H commute\n",
    );
    assert!(res.diagnostics.is_empty(), "{:?}", res.diagnostics);
    assert_eq!(res.module.modular_orders["pair"].rank(), 64);
    let gauge = res.module.gauge().unwrap();
    let group = weyl_types::ModelGroup::Named {
        symbol: "G".into(),
        instance: Some("S₃".into()),
    };
    let bulk = &gauge.model_types["bulk"];
    assert_eq!(
        bulk.symmetry,
        Some(weyl_types::ModelSymmetry::Rep(group.clone()))
    );
    assert_eq!(bulk.topo.as_ref().unwrap().theory, Double(group));
    assert_eq!(gauge.constructions.len(), 2);
    assert!(gauge.claims.iter().all(|(_, r)| r.verified.len() == 1));

    // Stack: two models on the edge field of one lattice are not independent, in this
    // family as among the Hamiltonian ones.
    let shared = run(
        "model finite group boundary\ngiven G : finite group = S₃\ngiven Λ : oriented square lattice on a half-plane, ∂Λ : boundary of Λ at y = 0\ndefine matter ≔ paramagnet on vertices(Λ)\ndefine bulk ≔ gauge G in matter\ndefine pair ≔ stack(bulk, bulk)\n",
    );
    assert!(
        shared.diagnostics.iter().any(
            |d| d.code == DiagCode::E0101 && d.message.contains("share the degrees of freedom")
        ),
        "{:?}",
        shared.diagnostics
    );

    // A field and a statement only a Hamiltonian program reads are each refused by every
    // exact family, not left out.
    for (program, field, statement) in [
        (
            "given G : finite group = S₃\ngiven Λ : oriented square lattice on a half-plane, ∂Λ : boundary of Λ at y = 0\ndefine matter ≔ paramagnet on vertices(Λ)\ndefine bulk ≔ gauge G in matter\n".to_string(),
            DiagCode::E0101,
            DiagCode::E0002,
        ),
        (
            "define ω ≔ generator 1 of H³(ℤ₂, U(1))\ndefine M ≔ SPT(ℤ₂,ω)\n".to_string(),
            DiagCode::E0350,
            DiagCode::E0350,
        ),
        (
            include_str!("../../../examples/fibonacci_string_net.weyl").to_string(),
            DiagCode::E0370,
            DiagCode::E0370,
        ),
        (
            include_str!("../../../examples/string_net_peps_mpo.weyl").to_string(),
            DiagCode::E0373,
            DiagCode::E0373,
        ),
    ] {
        let alone = run(&program);
        assert!(alone.diagnostics.is_empty(), "{:?}", alone.diagnostics);
        for (line, code) in [
            ("given cc : fermion on vertices(Ω)", field),
            ("expand K ≔ SW of H around H₀", statement),
        ] {
            let mixed = run(&format!("{program}\n{line}\n"));
            assert!(
                mixed.diagnostics.iter().any(|d| d.code == code),
                "{line}: {:?}",
                mixed.diagnostics
            );
        }
    }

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
    assert_eq!(res.module.sw_models().count(), 1);

    // Automatic integration keeps the SW generator when pCUT transition
    // templates are unavailable. Explicit operator pCUT can additionally
    // certify the ladder H₀ = 3 n₂, whose number operator is not an involution.
    let single = "model single mode\ngiven Λ : open chain of 2 sites\n\
                  given c : fermion on vertices(Λ)\ngiven g : small parameter\n\
                  define H₀ ≔ 3 c†_2 c_2\ndefine V ≔ g (c†_1 c_2 + c†_2 c_1)\n\
                  define H ≔ H₀ + V\n";
    let res = run(&format!(
        "{single}define K ≔ integrate out H₀ in H to O(g³)\n"
    ));
    assert!(res.diagnostics.is_empty(), "{:?}", res.diagnostics);
    assert_eq!(res.module.sw_models().count(), 1);
    let res = run(&format!(
        "{single}expand K ≔ pCUT of H around H₀ to O(g³)\n"
    ));
    assert!(res.diagnostics.is_empty(), "{:?}", res.diagnostics);
    assert!(res.module.operator_pcuts.contains("K"));

    for (h0, accept) in [
        ("c†_1 c_1 + 2 c†_2 c_2", true),
        ("3 c†_1 c_1 c†_2 c_2", true),
        ("c†_1 c_1 + 2 c†_1 c_1 c†_2 c_2", false),
        ("c†_1 c_1 + 3 c†_2 c_2", false),
        ("2 c†_1 c_1 + 3 c†_2 c_2", false),
    ] {
        let source = single.replace("3 c†_2 c_2", h0);
        let res = run(&format!(
            "{source}expand K ≔ pCUT of H around H₀ to O(g³)\n"
        ));
        assert_eq!(
            res.module.operator_pcuts.contains("K"),
            accept,
            "{h0}: {:?}",
            res.diagnostics
        );
        if accept {
            assert!(res.diagnostics.is_empty(), "{:?}", res.diagnostics);
        } else {
            assert!(
                res.diagnostics.iter().any(|d| d.code == DiagCode::E0412
                    && d.help.as_deref().is_some_and(|help| help.contains("SW"))),
                "{:?}",
                res.diagnostics
            );
        }
    }

    let source = include_str!("../../../examples/heisenberg_dimer_sw.weyl").replace(
        "expand H_eff ≔ SW of H around H₀ to total order 4 in (λ)",
        "define H_eff ≔ integrate out H₀ in H to O(λ⁴)",
    );
    let res = run(&source);
    assert!(res.diagnostics.is_empty(), "{:?}", res.diagnostics);
    assert_eq!(res.module.sw_models().count(), 1);
    let expanded = res.module.expanded_source.as_deref().unwrap();
    assert!(
        expanded.contains("expand H_eff ≔ SW of H around H₀ to O(λ⁴)"),
        "{expanded}"
    );
}

#[test]
fn nested_constructions_infer_the_outer_type() {
    let header = "given Λ : square lattice on a torus (L by L)
given J : positive integer
given x : small parameter
given σ : qubit on edges(Λ)
define P ≔ paramagnet on vertices(Λ)
define B ≔ gauge ℤ₂ in (J · P) with flux energy J
define V ≔ x B
define W ≔ x (condense {1, e} in B)
";
    let constructors = ["stack", "couple", "gauge", "condense", "dual"];
    for inner in constructors {
        for outer in constructors {
            let base = if outer == "gauge" { "stack(B, P)" } else { "B" };
            let operand = match inner {
                "stack" => "stack(B, P)".to_string(),
                "couple" => format!("couple ({base}) by V"),
                "gauge" if outer == "gauge" => "gauge ℤ₂ in stack(P, P)".into(),
                "gauge" => "gauge ℤ₂ in P".into(),
                "condense" if outer == "condense" => {
                    "condense {1, e₁} in (gauge ℤ₂ in stack(B, P))".into()
                }
                "condense" => format!("condense {{1, e}} in ({base})"),
                "dual" => format!("dual of ({base}) under EM(Λ)"),
                _ => unreachable!(),
            };
            let expression = match outer {
                "stack" => format!("stack(({operand}), P)"),
                "couple" if inner == "condense" => format!("couple ({operand}) by W"),
                "couple" => format!("couple ({operand}) by V"),
                "gauge" => format!("gauge ℤ₂ in ({operand})"),
                "condense" if inner == "condense" => format!("condense {{1, m₂}} in ({operand})"),
                "condense" => format!("condense {{1, e}} in ({operand})"),
                "dual" => format!("dual of ({operand}) under EM(Λ)"),
                _ => unreachable!(),
            };
            let source = format!("{header}define T ≔ {expression}\n");
            let result = run(&source);
            assert!(
                result.diagnostics.is_empty(),
                "{source}{:?}",
                result.diagnostics
            );
            let model = result
                .module
                .models
                .iter()
                .find(|m| m.name == "T")
                .unwrap_or_else(|| panic!("{source}"));
            assert!(model.admissible, "{source}");
            let condensed = inner == "condense" || outer == "condense";
            let mut symmetry = if condensed { OnSite(Z2) } else { OneForm(Z2) };
            let mut order = if condensed {
                Condensed {
                    parent: Box::new(Double(Z2)),
                    algebra: vec!["1".into(), "e".into()],
                }
            } else {
                Double(Z2)
            };
            if outer == "condense" && inner == "condense" {
                symmetry = OnSite(Z2).product(OnSite(Z2));
                order = Deligne(Box::new(Double(Z2)), Box::new(Double(Z2)));
                for charge in ["e₁", "m₂"] {
                    order = Condensed {
                        parent: Box::new(order),
                        algebra: vec!["1".into(), charge.into()],
                    };
                }
                let expanded = result.module.expanded_source.as_deref().unwrap();
                assert!(
                    expanded.contains("σ1ˣ_l") && expanded.contains("σᶻ_l"),
                    "{expanded}"
                );
            } else if outer == "gauge" {
                symmetry = symmetry.product(OneForm(Z2));
                order = Deligne(Box::new(order), Box::new(Double(Z2)));
                let ambient = query::theory_of(&result.module);
                let anyon = |name| ambient.inner().anyon_by_name(name).unwrap();
                use weyl_group::AnyonTheory;
                assert!(ambient.mutual(anyon("e₁"), anyon("m₂")).is_one());
                assert!(!ambient.mutual(anyon("e₂"), anyon("m₂")).is_one());
            } else {
                for _ in 0..(usize::from(inner == "stack") + usize::from(outer == "stack")) {
                    symmetry = symmetry.product(OnSite(Z2));
                }
            }
            let topo = model.ty.topo.as_ref().unwrap();
            assert_eq!(topo.theory, order, "{source}");
            let rank = if condensed { 1 } else { 4 } * if outer == "gauge" { 4 } else { 1 };
            assert_eq!(
                topo.theory.abelian_theory().unwrap().dim(),
                rank,
                "{source}"
            );
            assert_eq!(model.ty.symmetry, Some(symmetry), "{source}");
            let conditions = if inner == "couple" || outer == "couple" {
                vec![CouplingZero(
                    if inner == "condense" { "W" } else { "V" }.into(),
                )]
            } else {
                vec![]
            };
            assert_eq!(topo.fixed_point, conditions, "{source}");
        }
    }
}

#[test]
fn direct_integration_checks_the_original_operand_nodes() {
    let src = "given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given x : small parameter
define Ref ≔ − Σ_i σᶻ_i
define Full ≔ Ref − x Σ_i σˣ_i σˣ_{i+1}
define Result ≔ integrate out Ref in Full to O(x³)
";
    let result = run(src);
    assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
    let hir = &result.module;
    let expansion = hir
        .items
        .iter()
        .find_map(|(_, i)| match i {
            weyl_hir::Item::Expand(e) => Some(e),
            _ => None,
        })
        .unwrap();
    for (id, text) in [(expansion.target, "Full"), (expansion.around, "Ref")] {
        let span = hir.spans.exprs[&id];
        assert_eq!(src[span.start as usize..span.end as usize].trim(), text);
    }
    assert!(
        hir.expanded_source
            .as_ref()
            .unwrap()
            .contains("pCUT of Full around Ref")
    );
}

#[test]
fn generated_families_and_couplings_keep_source_locations() {
    let source = format!(
        "{HEADER}given σ : qubit on edges(Λ)\ndefine C ≔ couple bulk by (σˣ_{{d_i}} σᶻ_{{d_i}})\n"
    );
    let checked = run(&source);
    let hir = &checked.module;
    let origin = |span: weyl_syntax::Span| source[span.range()].trim();
    for name in ["A", "B"] {
        let body = query::define_body(hir, name).unwrap();
        assert!(matches!(hir.exprs[body], weyl_hir::Expr::Prod { .. }));
        assert!(origin(hir.spans.exprs[&body]).starts_with("gauge ℤ₂"));
    }
    assert!(
        checked
            .diagnostics
            .iter()
            .flat_map(|d| &d.labels)
            .any(|l| origin(l.span) == "(σˣ_{d_i} σᶻ_{d_i})"),
        "{:#?}",
        checked.diagnostics
    );
    assert!(
        hir.spans
            .items
            .values()
            .chain(hir.spans.exprs.values())
            .all(|s| s.file == FileId(0) && s.end as usize <= source.len())
    );
}

#[test]
fn nested_integrations_use_distinct_original_operands() {
    let src = "given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given x : small parameter
define Ref ≔ − Σ_i σᶻ_i
define Full ≔ Ref − x Σ_i σˣ_i σˣ_{i+1}
define Heff ≔ Ref
define K ≔ integrate out Ref in (integrate out Ref in Full to O(x³)) to O(x³)
";
    let result = run(src);
    let hir = &result.module;
    let expansions = hir
        .items
        .iter()
        .filter_map(|(id, item)| match item {
            weyl_hir::Item::Expand(e) => Some((id, e)),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(expansions.len(), 2, "{:?}", result.diagnostics);
    let [(inner_id, inner), (_, outer)] = expansions[..] else {
        unreachable!()
    };
    assert_ne!(inner.name, "Heff");
    assert_eq!(
        src[hir.spans.items[&inner_id].range()].trim(),
        "integrate out Ref in Full to O(x³)"
    );
    let text = |id| src[hir.spans.exprs[&id].range()].trim();
    assert_eq!(text(inner.target), "Full");
    assert_eq!(text(inner.around), "Ref");
    assert_eq!(text(outer.around), "Ref");
    assert!(hir.spans.exprs[&outer.around].start < hir.spans.exprs[&inner.around].start);
    assert!(
        matches!(&hir.exprs[outer.target],weyl_hir::Expr::Ref{item:Some(id),..} if *id==inner_id)
    );
}
