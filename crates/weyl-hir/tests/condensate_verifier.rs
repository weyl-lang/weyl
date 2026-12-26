use weyl_hir::{Host, elaborate_with_host};
use weyl_syntax::{DiagCode, FileId, parse};

#[test]
fn enumerated_boundary_candidates_cannot_override_the_kernel() {
    let source = include_str!("../../../examples/toric_boundary.weyl");
    let parsed = parse(source, FileId(0));
    let host = Host {
        verify_condensate: Some(|_, _| Err("certificate rejected".into())),
        ..Host::default()
    };
    let result = elaborate_with_host(&parsed.syntax(), FileId(0), host);
    assert!(result.module.verified_condensates.is_empty());
    assert!(result.module.condensates.is_empty());
    assert_eq!(
        result
            .diagnostics
            .iter()
            .filter(|d| d.code == DiagCode::E0360 && d.message == "certificate rejected")
            .count(),
        2,
        "{:?}",
        result.diagnostics
    );
}
