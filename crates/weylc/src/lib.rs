//! Weyl compiler driver library (`weylc`).
//!
//! Exposes [`CompileSession`], [`Pass`], [`PassCx`], and [`HeuristicScheduler`]
//! for both the thin CLI entrypoint and integration tests.

#[cfg(feature = "mlir")]
pub mod aot;
#[cfg(any(feature = "jit", feature = "mlir"))]
pub mod calibrate;
pub mod cohomology_model;
pub mod control;
pub mod diagrams;
pub mod driver;
#[cfg(feature = "mlir")]
pub mod evolve;
pub mod exact;
pub mod gauge_model;
#[cfg(feature = "tilelang")]
pub mod gpu;
pub mod ibp;
pub mod lean_tools;
pub mod mcp;
pub mod neural;
pub mod pass;
pub mod sched_eval;
pub mod string_net_model;
pub mod sw_observables;
pub mod sw_pass;
pub mod tensor_model;

pub use driver::{CheckOutput, CompileSession, PipelineReport, PlanOverrides};
pub use pass::{
    ClusterEvalParams, ClusterEvalPass, DlogPadeParams, DlogPadePass, EdOracleParams, EdOraclePass,
    Estimate, FallbackParams, FreeFermionOraclePass, HeuristicScheduler, IntegerPoint, NamedSeries,
    OracleParams, Pass, PassCx, PassDescriptor, PassOutcome, PcutCoeffsParams, PcutCoeffsPass,
    SeriesKind, UncertaintyGateParams, parse_threshold,
};

#[cfg(test)]
mod tests {
    use weyl_syntax::DiagCode;

    use super::*;

    const TORIC_BENCHMARK: &str = include_str!("../../../examples/toric_boundary.weyl");

    #[test]
    fn pauli_rewrites_are_verified_without_an_expansion() {
        let model = TORIC_BENCHMARK
            .split_once("expand H_eff")
            .unwrap()
            .0
            .replace("− x Σ_i σˣ_{d_i}", "− x Σ_i σˣ_{d_i} − x Σ_i σˣ_{d_i}");
        let session = CompileSession::from_source("pauli.weyl", &model);
        let (raw, _) = session.lower_sir().unwrap();
        let report = session.run_pipeline().unwrap();
        let proof = &report.rewrites["model"];
        assert!(proof.verified);
        assert!(weyl_egraph::model_cost(&report.sir) < weyl_egraph::model_cost(&raw));
        weyl_egraph::verify_sir_equivalence(&raw, &report.sir, proof).unwrap();
    }

    #[test]
    fn full_pipeline_runs_cleanly_on_toric_benchmark() {
        let session = CompileSession::from_source("examples/toric_boundary.weyl", TORIC_BENCHMARK);
        assert_eq!(session.format(), TORIC_BENCHMARK);

        // Orders 6 and 5 on a ring of 8 cells keep this routine test quick; the run at the
        // orders and size the source asks for is the nightly test in `tests/ed_oracle.rs`.
        let mut plan = PlanOverrides::new();
        plan.insert(
            "cluster.eval".into(),
            serde_json::json!({ "order": 6, "alt_order": 5 }),
        );
        plan.insert(
            "oracle.ed".into(),
            serde_json::json!({ "size_l": 8, "order": 5 }),
        );
        let report = session
            .run_pipeline_with(&plan, weyl_mcp::SessionBudget::default())
            .expect("benchmark should compile and run cleanly");
        assert!(!report.sir.terms.is_empty());
        assert!(!report.tir_kernels.is_empty());
        assert!(
            report
                .verdicts
                .iter()
                .any(|(name, v)| name == "oracle.free_fermion" && v.is_pass()),
            "free-fermion oracle should pass on Stage A series, got {:?}",
            report.verdicts
        );
        assert!(
            report
                .verdicts
                .iter()
                .any(|(name, v)| name == "oracle.ed" && v.is_pass()),
            "ED oracle should pass on Stage B series, got {:?}",
            report.verdicts
        );
        assert!(!report.telemetry.is_empty());

        let explanation = session.explain().unwrap();
        assert!(explanation.contains("H_eff"));
        assert!(explanation.contains("O(x^15)"));
    }

    #[test]
    fn illegal_models_emit_structured_e0301_and_e0412() {
        let bad_herm = r#"
model bad_herm
given Λ : square lattice on a cylinder (circumference L, height W)
given ∂Λ : boundary of Λ at y = 0 with dangling edges d_i
given σ : qubit on edges(Λ)
given x : small parameter
define H ≔ − x Σ_i σˣ_{d_i} σᶻ_{d_i}
claim H : Hermitian, local
"#;
        let s1 = CompileSession::from_source("bad_herm.weyl", bad_herm);
        let c1 = s1.check();
        assert!(c1.diagnostics.iter().any(|d| d.code == DiagCode::E0301));
        let rendered = s1.render_diagnostics(&c1.diagnostics);
        assert!(rendered.contains("error[E0301]"));

        let bad_pcut = r#"
model bad_pcut
given Λ : square lattice on a cylinder (circumference L, height W)
given ∂Λ : boundary of Λ at y = 0 with dangling edges d_i
given σ : qubit on edges(Λ)
given J : real number
given x : small parameter
define A_v ≔ ∏_{l ∋ v} σˣ_l for v ∈ vertices(Λ)
define H₀ ≔ − J Σ_v A_v
define H ≔ H₀
expand H_eff ≔ pCUT of H around H₀ to O(x¹⁵)
"#;
        let s2 = CompileSession::from_source("bad_pcut.weyl", bad_pcut);
        let c2 = s2.check();
        assert!(c2.diagnostics.iter().any(|d| d.code == DiagCode::E0412));
    }

    #[test]
    fn scheduler_exposes_valid_pass_json_schemas() {
        let sched = HeuristicScheduler::new();
        let passes = sched.available_passes();
        assert!(passes.len() >= 5);
        for p in passes {
            assert!(!p.name.is_empty());
            assert!(p.params_schema.is_object());
        }
    }
}

#[cfg(any(feature = "mlir", feature = "tilelang"))]
pub fn seeded(mut seed: u64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|_| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 56) as f64 - 128.) / 128.
        })
        .collect()
}

#[cfg(any(feature = "mlir", feature = "tilelang"))]
fn strict_agreement(actual: &[f64], expected: &[f64]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(a, b)| a.is_finite() && b.is_finite() && a.to_bits() == b.to_bits())
}
