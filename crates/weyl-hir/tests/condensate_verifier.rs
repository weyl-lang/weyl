use weyl_hir::{Host, IncrementalDb, KernelOutcome, elaborate_with_host};
use weyl_syntax::{DiagCode, FileId, parse};

#[test]
fn macro_expansion_keeps_item_diagnostics_on_original_statement() {
    let mut db = IncrementalDb::new();
    let file = FileId(1);
    for body in ["x + x", "x + x + x + x + x"] {
        let source =
            format!("define F(x) ≔ {body}\ndefine A ≔ F(1)\ndefine B ≔ F(1,2)\ndefine C ≔ 1\n");
        db.set_source(file, source.clone());
        let elab = db.elaborate_file(file);
        for name in ["A", "B", "C"] {
            let at = source.find(&format!("define {name} ≔")).unwrap() as u32;
            let id = *elab
                .module
                .spans
                .items
                .iter()
                .find(|(_, span)| span.start == at)
                .unwrap()
                .0;
            let diagnostics = db.check_item(file, id);
            assert_eq!(
                diagnostics.iter().any(|d| d.is_error()),
                name == "B",
                "{name}: {diagnostics:?}, all {:?} spans {:?}",
                elab.diagnostics,
                elab.module.spans.items
            );
        }
    }
}

#[test]
fn retry_without_an_edit_invalidates_the_previous_item_verdict() {
    use std::sync::atomic::{AtomicU8, Ordering};
    static MODE: AtomicU8 = AtomicU8::new(0);
    let source = include_str!("../../../examples/toric_boundary.weyl");
    let mut db = IncrementalDb::new();
    let file = FileId(0);
    db.set_host(
        Host {
            verify_condensate: Some(|_, _| match MODE.load(Ordering::Relaxed) {
                0 => KernelOutcome::Proved,
                1 => KernelOutcome::NotRun("timeout".into()),
                _ => KernelOutcome::Refuted("certificate rejected".into()),
            }),
            ..Host::default()
        },
        "stable",
    );
    db.set_source(file, source);
    let first = db.elaborate_file(file);
    let at = source.find("∂Λ condenses").unwrap() as u32;
    let item = *first
        .module
        .spans
        .items
        .iter()
        .find(|(_, s)| s.start <= at && at < s.end)
        .unwrap()
        .0;
    assert!(db.check_item(file, item).is_empty());
    MODE.store(1, Ordering::Relaxed);
    db.set_source(file, source.replace("κ₂ = 0", "κ₂ = 1"));
    assert!(db.elaborate_file(file).has_transient_host_result);
    MODE.store(2, Ordering::Relaxed);
    assert!(
        db.check_item(file, item)
            .iter()
            .any(|d| d.code == DiagCode::E0360)
    );
}

#[test]
fn indexed_families_keep_their_arity_in_a_mixed_file() {
    let source = format!(
        "{}\ntheory Extra {{\n obj U\n}}\n",
        include_str!("../../../examples/toric_boundary.weyl")
    );
    let file = FileId(0);
    let result = elaborate_with_host(&parse(&source, file).syntax(), file, Host::default());
    assert!(
        !result.diagnostics.iter().any(|d| d.is_error()),
        "{:?}",
        result.diagnostics
    );
}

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
