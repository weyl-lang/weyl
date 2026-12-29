use weyl_hir::{Host, IncrementalDb, KernelOutcome, elaborate_with_host};
use weyl_syntax::{DiagCode, FileId, parse};

#[test]
fn enumerated_boundary_candidates_cannot_override_the_kernel() {
    let source = include_str!("../../../examples/toric_boundary.weyl");
    let parsed = parse(source, FileId(0));
    let host = Host {
        verify_condensate: Some(|_, _| KernelOutcome::Refuted("certificate rejected".into())),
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

#[test]
fn unavailable_kernel_retries_and_still_checks_the_subgroup() {
    let source = include_str!("../../../examples/toric_boundary.weyl");
    let mut db = IncrementalDb::new();
    db.set_host(
        Host {
            verify_condensate: Some(|_, _| KernelOutcome::NotRun("timeout".into())),
            ..Host::default()
        },
        "test",
    );
    let file = FileId(0);
    db.set_source(file, source);
    for _ in 0..2 {
        let result = db.elaborate_file(file);
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert!(result.has_transient_host_result);
        assert_eq!(
            result.artifacts.open_lean_obligations,
            vec![
                ("∂Λ".into(), "timeout".into()),
                ("∂top".into(), "timeout".into())
            ]
        );
    }
    assert_eq!(db.stats().elaborate_runs, 2);
    db.set_source(file, source.replace("{1, e}", "{1, e, m}"));
    let invalid = db.elaborate_file(file);
    assert!(invalid.has_transient_host_result);
    assert!(
        invalid
            .diagnostics
            .iter()
            .any(|d| d.code == DiagCode::E0360)
    );
}
