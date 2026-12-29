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
            result.module.double_boundary.is_some(),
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
            && result.module.double_boundary.is_some()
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
        ("total order 6", "total order 7"),
        ("W = 1", "W = 2"),
        ("ω(0)", "ω(1)"),
    ] {
        assert!(!check(&src.replace(from, to)), "{to}");
    }
}
