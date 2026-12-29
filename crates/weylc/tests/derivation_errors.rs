use weyl_tir::TirKernel;
use weyl_types::EpiSource;
use weylc::CompileSession;

const CHAIN: &str = "
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given J : small parameter
define H₀ ≔ − Σ_i σᶻ_i
define H ≔ H₀ − J Σ_i σˣ_i σˣ_{i+1}
";

#[test]
fn nested_sw_cannot_recover_missing_input_coefficients() {
    let program = format!(
        "{CHAIN}
expand E₁ ≔ SW of H around H₀ to O(J³)
expand E₂ ≔ SW of E₁ around H₀ to O(J⁵)
define ω(k) ≔ one-particle dispersion of E₂
define Δ ≔ ω(0)
"
    );
    let report = CompileSession::from_source("nested.weyl", &program)
        .run_pipeline()
        .unwrap();
    let inherited = &report.hir.types.named_types["E₁"].err;
    assert_eq!(inherited.trunc.minimum_degree(), Some(3));
    assert_eq!(&report.hir.types.named_types["E₂"].err, inherited);
    let (_, node) = report
        .graph
        .nodes
        .iter()
        .find(|(_, n)| n.label == "E₂")
        .unwrap();
    assert_eq!(&node.out_err, inherited);
    let output = report.effective.iter().find(|e| e.name() == "E₂").unwrap();
    assert_eq!(*output.order(), 2);
    let gap = report.series.iter().find(|s| s.name == "Δ").unwrap();
    let TirKernel::SeriesTable { coeffs, err, .. } = &gap.kernel else {
        panic!()
    };
    assert_eq!(err, inherited);
    assert_eq!(coeffs.len(), 3);
}

#[test]
fn pcut_model_omissions_survive_cluster_evaluation_and_extrapolation() {
    let program = format!(
        r#"{CHAIN}
given interchain : omitted interaction "weak coupling" at scale 1/5
expand E ≔ pCUT of H around H₀ to O(J⁵)
define e₀ ≔ ⟨vac| E |vac⟩ / L
define ω(k) ≔ one-particle dispersion of E
define Δ ≔ ω(0)
estimate (x_c, zν) from Δ by dlog-Padé in J
"#
    );
    let report = CompileSession::from_source("omission.weyl", &program)
        .run_pipeline()
        .unwrap();
    let inherited = &report.hir.types.named_types["E"].err;
    assert!(
        inherited
            .epi
            .sources
            .iter()
            .any(|s| matches!(s, EpiSource::ModelOmission(_)))
    );
    let (_, node) = report
        .graph
        .nodes
        .iter()
        .find(|(_, n)| n.label == "E")
        .unwrap();
    assert_eq!(&node.out_err, inherited);
    for name in ["e₀", "Δ"] {
        let series = report.series.iter().find(|s| s.name == name).unwrap();
        let TirKernel::SeriesTable { err, .. } = &series.kernel else {
            panic!()
        };
        assert_eq!(err, inherited);
    }
    assert_eq!(report.estimates.len(), 2);
    for estimate in &report.estimates {
        assert!(inherited.epi.leq(&estimate.err.epi));
    }
}

#[test]
fn pcut_fixed_point_uses_runtime_order_and_keeps_assumptions_on_each_coefficient() {
    let program = r#"
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given J, g : small parameter
given interchain : omitted interaction "weak coupling" at scale 1/5
define H₀ ≔ − Σ_i σᶻ_i
define H ≔ H₀ − J Σ_i σˣ_i σˣ_{i+1} − g Σ_i σʸ_i σʸ_{i+1}
expand E ≔ pCUT of H around H₀ to O(J⁵) at g = 1/100
define e₀ ≔ ⟨vac| E |vac⟩ / L
"#;
    let mut plan = weylc::PlanOverrides::new();
    plan.insert("cluster.eval".into(), serde_json::json!({"order_limit": 2}));
    let report = CompileSession::from_source("fixed.weyl", program)
        .run_pipeline_with(&plan, Default::default())
        .unwrap();
    let density = report.series.iter().find(|s| s.name == "e₀").unwrap();
    let slice = density.slice.as_ref().unwrap();
    assert_eq!(slice.coefficient_errors.len(), 3);
    for (i, err) in slice.coefficient_errors.iter().enumerate() {
        assert_eq!(err.trunc.minimum_degree(), Some(3 - i as u32));
        assert!(
            err.epi
                .sources
                .iter()
                .any(|s| matches!(s, EpiSource::ModelOmission(_)))
        );
        assert_eq!(err.epi.sources.len(), 2);
    }
}

#[test]
fn cascaded_sw_records_input_truncation_order_for_fixed_scale() {
    let source = "
given Λ : open chain of 3 sites
given c : fermion on vertices(Λ)
given t, h : small parameter
define H₀ ≔ c†_1 c_1
define H ≔ H₀ + t (c†_1 c_2 + c†_2 c_1)
expand Fast ≔ SW of H around H₀ to O(t⁵)
define W ≔ c†_2 c_3 + c†_3 c_2 − t (c†_1 c_3 + c†_3 c_1)
define Dressed ≔ dress W in Fast
define Low ≔ Fast + h Dressed
expand Slow ≔ SW of Low around Fast to O(h²)
";
    let checked = CompileSession::from_source("cascaded_trunc.weyl", source).check();
    assert!(!checked.has_errors(), "{:?}", checked.diagnostics);
    let slow_err = &checked.hir.types.named_types["Slow"].err;
    assert_eq!(slow_err.trunc, weyl_types::Trunc::box_trunc(&[("h", 2)]));
    assert!(
        slow_err.epi.sources.contains(&EpiSource::TruncationAt {
            var: smol_str::SmolStr::new("t"),
            order: 5,
        }),
        "expected TruncationAt(t, 5) from input truncation, got {:?}",
        slow_err.epi.sources
    );
}
