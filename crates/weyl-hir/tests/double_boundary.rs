use weyl_hir::{ExactSystemKind, SirSystem, elaborate, lower_to_sir};
use weyl_syntax::{DiagCode, FileId, parse};

#[test]
fn concrete() {
    for src in [
        include_str!("../../../examples/ds3_boundary_pcut.weyl"),
        include_str!("../../../examples/ds3_rough_boundary_pcut.weyl"),
    ] {
        let parsed = parse(src, FileId(0));
        let result = elaborate(&parsed.syntax(), FileId(0));
        assert!(
            result.module.is_double_cylinder(),
            "{:?}",
            result.diagnostics
        );
    }
}

#[test]
fn parameters_are_bound_and_malformed_specs_fail() {
    let src = include_str!("../../../examples/ds3_boundary_pcut.weyl");
    let check = |src: &str| {
        let p = parse(src, FileId(0));
        let result = elaborate(&p.syntax(), FileId(0));
        p.diagnostics.is_empty()
            && result.diagnostics.is_empty()
            && result.module.is_double_cylinder()
    };
    assert!(check(
        &src.replace("H_eff", "Reduced")
            .replace("H₀", "Bare")
            .replace("κ", "b")
    ));
    for (from, to) in [
        ("S₃, 2", "S₃, 0"),
        ("ℤ₂", "ℤ₄"),
        ("x, κ)", "x, x)"),
        ("W = 1", "W = 2"),
        ("ω(0)", "ω(1)"),
    ] {
        assert!(!check(&src.replace(from, to)), "{to}");
    }
}

#[test]
fn each_surface_program_selects_expected_bundle_and_sir_systems() {
    for (source, expected) in [
        (
            include_str!("../../../examples/ising_chain_pcut.weyl"),
            "Hamiltonian",
        ),
        (
            include_str!("../../../examples/ds3_boundary_pcut.weyl"),
            "DoubleCylinder",
        ),
        (
            include_str!("../../../examples/quantum_double_boundary.weyl"),
            "Gauge",
        ),
        (
            include_str!("../../../examples/double_semion_czx.weyl"),
            "Cohomology",
        ),
        (
            include_str!("../../../examples/string_net_peps_mpo.weyl"),
            "Tensor",
        ),
        (
            include_str!("../../../examples/fibonacci_string_net.weyl"),
            "StringNet",
        ),
    ] {
        let file = FileId(0);
        let result = elaborate(&parse(source, file).syntax(), file);
        let m = &result.module;
        let actual = if m.is_double_cylinder() {
            "DoubleCylinder"
        } else if m.gauge().is_some() {
            "Gauge"
        } else if m.cohomology().is_some() {
            "Cohomology"
        } else if m.tensor().is_some() {
            "Tensor"
        } else if m.string_net().is_some() {
            "StringNet"
        } else {
            "Hamiltonian"
        };
        assert_eq!(actual, expected, "{:?}", result.diagnostics);

        let (sir, graph) = lower_to_sir(m);
        assert!(sir.geometry.lattice.is_some(), "{expected}: missing geometry.lattice");
        assert!(sir.lattice().is_some(), "{expected}: missing SirModel::lattice()");
        match expected {
            "Hamiltonian" => {
                assert!(
                    sir.systems
                        .iter()
                        .any(|s| matches!(s, SirSystem::PauliLattice))
                        && !sir.terms.is_empty()
                );
            }
            "DoubleCylinder" => {
                assert!(sir.cylinder().is_some());
                assert!(
                    sir.systems
                        .iter()
                        .any(|s| matches!(s, SirSystem::QuantumDoubleCylinder(_)))
                );
            }
            "Gauge" => {
                assert!(
                    sir.exact_systems()
                        .any(|(k, _)| k == ExactSystemKind::Gauge)
                );
                assert!(
                    graph
                        .nodes
                        .iter()
                        .any(|(_, n)| n.pass == "exact.certify" && n.label == "exact.gauge")
                );
            }
            "Cohomology" => {
                assert!(
                    sir.exact_systems()
                        .any(|(k, _)| k == ExactSystemKind::Cohomology)
                );
                assert!(
                    graph
                        .nodes
                        .iter()
                        .any(|(_, n)| n.pass == "exact.certify" && n.label == "exact.cohomology")
                );
            }
            "Tensor" => {
                assert!(
                    sir.exact_systems()
                        .any(|(k, _)| k == ExactSystemKind::Tensor)
                );
                assert!(
                    graph
                        .nodes
                        .iter()
                        .any(|(_, n)| n.pass == "exact.certify" && n.label == "exact.tensor")
                );
            }
            "StringNet" => {
                assert!(
                    sir.exact_systems()
                        .any(|(k, _)| k == ExactSystemKind::StringNet)
                );
                assert!(
                    graph
                        .nodes
                        .iter()
                        .any(|(_, n)| n.pass == "exact.certify" && n.label == "exact.string_net")
                );
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn weyl_models_read_composes_multiple_exact_models_without_e0002() {
    let source = "\
model Composed exact models
given Λ : honeycomb lattice on a torus (circumference 2, height 2)
define ω ≔ generator 1 of H³(ℤ₂, U(1))
define A, O ≔ StringNetPEPS(Fibonacci)
";
    let file = FileId(0);
    let parsed = parse(source, file);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);

    let declared = weyl_hir::elaborate::declarations(&parsed.syntax(), file);
    let input = declared.module.declarations();
    let mut steps = weyl_models::steps::ModelSteps::default();
    let exact = weyl_models::read(&input, &mut steps);
    assert!(exact.tensor.is_some(), "expected tensor model selected");
    assert!(
        exact.cohomology.is_some(),
        "expected cohomology model selected"
    );
    assert!(exact.has_active());

    let elaborated = elaborate(&parsed.syntax(), file);
    assert!(
        !elaborated
            .diagnostics
            .iter()
            .any(|d| d.code == DiagCode::E0002 && d.message.contains("multiple exact models")),
        "unexpected E0002 mutual exclusion: {:?}",
        elaborated.diagnostics
    );
    assert!(elaborated.module.tensor().is_some());
    assert!(elaborated.module.cohomology().is_some());

    let (sir, graph) = lower_to_sir(&elaborated.module);
    let kinds: Vec<_> = sir.exact_systems().map(|(k, _)| k).collect();
    assert!(kinds.contains(&ExactSystemKind::Tensor), "{kinds:?}");
    assert!(kinds.contains(&ExactSystemKind::Cohomology), "{kinds:?}");
    assert!(
        graph
            .nodes
            .iter()
            .any(|(_, n)| n.pass == "exact.certify" && n.label == "exact.tensor")
    );
    assert!(
        graph
            .nodes
            .iter()
            .any(|(_, n)| n.pass == "exact.certify" && n.label == "exact.cohomology")
    );
}

#[test]
fn core_theory_appears_in_sir_systems_and_derive_graph() {
    let source = "\
theory Monoid {
    obj A
    gen f : A → A
    derive id_left from id(A) ; f {
        normalize(monoidal)
        extract(min_size)
    }
}
";
    let file = FileId(0);
    let parsed = parse(source, file);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    let elaborated = elaborate(&parsed.syntax(), file);
    assert!(
        elaborated.diagnostics.is_empty(),
        "{:?}",
        elaborated.diagnostics
    );
    let (sir, graph) = lower_to_sir(&elaborated.module);
    assert!(sir.geometry.lattice.is_some());
    assert!(sir.systems.iter().any(|s| matches!(
        s,
        SirSystem::CoreTheory {
            name,
            generators: 1,
            rules: 0,
            derives: 1,
        } if name == "Monoid"
    )));
    let core_nodes: Vec<_> = graph
        .nodes
        .iter()
        .filter(|(_, n)| n.pass == "core.derive")
        .map(|(_, n)| n)
        .collect();
    assert_eq!(
        core_nodes.len(),
        1,
        "theory-local derive must not be duplicated in DeriveGraph: {core_nodes:?}"
    );
    assert_eq!(core_nodes[0].label, "Monoid::id_left");
    assert_eq!(
        core_nodes[0].params,
        serde_json::json!({ "theory": "Monoid", "derive": "id_left" })
    );
}

#[test]
fn double_cylinder_lowers_unified_graph_with_lattice() {
    let source = include_str!("../../../examples/ds3_boundary_pcut.weyl");
    let file = FileId(0);
    let parsed = parse(source, file);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    let elaborated = elaborate(&parsed.syntax(), file);
    assert!(
        elaborated.diagnostics.is_empty(),
        "{:?}",
        elaborated.diagnostics
    );
    let (sir, graph) = lower_to_sir(&elaborated.module);
    assert!(sir.lattice().is_some());
    assert!(sir.cylinder().is_some());
    let passes: Vec<&str> = graph.nodes.iter().map(|(_, n)| n.pass.as_str()).collect();
    assert_eq!(
        passes.iter().filter(|&&p| p == "pcut.double").count(),
        1,
        "{passes:?}"
    );
    assert_eq!(
        passes.iter().filter(|&&p| p == "series.dlog_pade").count(),
        1,
        "{passes:?}"
    );
    assert_eq!(
        passes.iter().filter(|&&p| p == "oracle.double").count(),
        1,
        "{passes:?}"
    );
    assert_eq!(
        passes.iter().filter(|&&p| p == "cluster.eval").count(),
        0,
        "{passes:?}"
    );
    assert_eq!(
        passes.iter().filter(|&&p| p == "oracle.ed").count(),
        0,
        "{passes:?}"
    );
}

#[test]
fn exact_model_and_hamiltonian_coexist_in_one_program() {
    let source = "\
model Coexisting cohomology and Ising chain
units h = 1
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given h : energy
given J : small parameter
define ω ≔ generator 1 of H³(ℤ₂, U(1))
define H₀ ≔ − h Σ_i σᶻ_i
define V  ≔ − J Σ_i σˣ_i σˣ_{i+1}
define H  ≔ H₀ + V
expand H_eff ≔ pCUT of H around H₀ to total order 4 in (J)
";
    let file = FileId(0);
    let parsed = parse(source, file);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    let elaborated = elaborate(&parsed.syntax(), file);
    assert!(
        !elaborated.diagnostics.iter().any(|d| d.is_error()),
        "{:?}",
        elaborated.diagnostics
    );
    assert!(elaborated.module.cohomology().is_some());
    let (sir, graph) = lower_to_sir(&elaborated.module);
    assert!(
        sir.systems
            .iter()
            .any(|s| matches!(s, SirSystem::PauliLattice))
            && !sir.terms.is_empty(),
        "expected PauliLattice subsystem: {:?}",
        sir.systems
    );
    assert!(
        sir.exact_systems()
            .any(|(k, _)| k == ExactSystemKind::Cohomology),
        "expected Cohomology subsystem: {:?}",
        sir.systems
    );
    assert!(
        graph
            .nodes
            .iter()
            .any(|(_, n)| n.pass == "exact.certify" && n.label == "exact.cohomology")
    );
    assert!(
        graph
            .nodes
            .iter()
            .any(|(_, n)| n.pass == "cluster.eval" && n.label == "H_eff")
    );
}
