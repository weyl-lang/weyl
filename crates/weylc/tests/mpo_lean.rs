use weyl_lean::{
    fusion_trace::trace_source,
    lean::{LeanProject, audit_error},
};
use weylc::CompileSession;

#[test]
fn mpo_kernel_checks_the_actual_sector_matrices() {
    let project = LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        eprintln!("skipped: {reason}");
        return;
    }
    for (category, generator) in [("Fibonacci", "O_tau"), ("Vec(S3)", "O_g1")] {
        let input = format!(
            "given C : fusion category {category}\nderive sq in SurfaceModel from adj({generator}) ; {generator} {{ normalize(fusion) }}\n"
        );
        let session = CompileSession::from_source("mpo.weyl", &input);
        let report = session
            .run_pipeline()
            .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
        let trace = &report.core_derivations[0];
        let (source, names) =
            trace_source(&report.hir.core.theories[&trace.theory], trace).unwrap();
        assert!(names.iter().any(|s| s == "physicalSectors"));
        assert!(names.iter().any(|s| s == "physicalEquality0"));
        let output = project.verified(&source, &names, &[]).unwrap();
        assert_eq!(audit_error(&output, &names, &[]), None, "{category}");
        if category == "Fibonacci" {
            // Change a vacuum matrix unit, leaving the abstract multiplication table intact.
            let forged = source.replacen("⟨[0, 0, 0],[0, 0, 0],", "⟨[0, 0, 0],[1, 1, 1],", 1);
            assert_ne!(forged, source);
            let output = project.verified(&forged, &names, &[]).unwrap();
            assert!(audit_error(&output, &names, &[]).is_some());
            assert!(output.axioms_of("fusionRules").is_some());
        }
    }
}
