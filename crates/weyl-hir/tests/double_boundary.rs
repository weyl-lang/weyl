use weyl_hir::elaborate;
use weyl_syntax::{FileId, parse};
#[test]
fn concrete() {
    for src in [
        include_str!("../../../examples/ds3_boundary_pcut.weyl"),
        include_str!("../../../examples/ds3_rough_boundary_pcut.weyl"),
    ] {
        let parsed = parse(src, FileId(0));
        let result = elaborate(&parsed.syntax(), FileId(0));
        assert!(
            matches!(
                result.module.family,
                weyl_hir::ModelFamily::DoubleCylinder(_)
            ),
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
            && matches!(
                result.module.family,
                weyl_hir::ModelFamily::DoubleCylinder(_)
            )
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
fn each_surface_program_selects_one_family() {
    use weyl_hir::ModelFamily::*;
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
        let actual = match result.module.family {
            Hamiltonian => "Hamiltonian",
            DoubleCylinder(_) => "DoubleCylinder",
            Gauge(_) => "Gauge",
            Cohomology(_) => "Cohomology",
            Tensor(_) => "Tensor",
            StringNet(_) => "StringNet",
        };
        assert_eq!(actual, expected, "{:?}", result.diagnostics);
    }
}
