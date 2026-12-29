//! Runtime threshold gates and their fallbacks.

use weyl_syntax::DiagCode;
use weylc::{CompileSession, PlanOverrides};

const TORIC: &str = include_str!("../../../examples/toric_boundary.weyl");

fn run(
    extra: &str,
    fallback: serde_json::Value,
) -> Result<weylc::PipelineReport, Vec<weyl_syntax::Diagnostic>> {
    let (stage_a, _) = TORIC
        .split_once("compare H_eff through total order")
        .unwrap();
    let source = format!("{stage_a}\n{extra}\n");
    let mut plan = PlanOverrides::new();
    // Stage A only, to order 4: the gate logic is what is under test.
    plan.insert(
        "cluster.eval".into(),
        serde_json::json!({ "order": 4, "alt_order": 0 }),
    );
    plan.insert("gate.fallback".into(), fallback);
    CompileSession::from_source("gated.weyl", source)
        .run_pipeline_with(&plan, weyl_mcp::SessionBudget::default())
}

#[test]
fn thresholds_parse_in_every_written_form() {
    let threshold = |written: &str| {
        let source = format!("{TORIC}\nrequire uncertainty of x_c < {written}\n");
        let session = CompileSession::from_source("gated.weyl", source);
        let (_, graph) = session.lower_sir().ok()?;
        graph
            .nodes
            .iter()
            .find(|(_, node)| node.pass == "gate.uncertainty")
            .and_then(|(_, node)| node.params["threshold"].as_f64())
    };
    assert_eq!(threshold("10⁻³"), Some(1e-3));
    assert_eq!(threshold("10^-3"), Some(1e-3));
    assert_eq!(threshold("1e-3"), Some(1e-3));
    assert_eq!(threshold("0.001"), Some(0.001));
    assert_eq!(threshold("5·10⁻⁴"), Some(5e-4));
    assert_eq!(threshold("2 × 10^2"), Some(200.0));
    assert_eq!(threshold("10"), Some(10.0));
    assert_eq!(threshold("0"), Some(0.0));
    assert_eq!(threshold("small"), None);
    assert_eq!(threshold(""), None);
}

#[test]
fn zero_spread_estimate_does_not_satisfy_a_threshold() {
    // Stage A through order 4: one approximant, spread 0, agreed rational value 1. Family
    // agreement is not an error bound, so the gate does not hold.
    let diags = run("require uncertainty of x_c < 10⁻³", serde_json::json!({})).unwrap_err();
    assert_eq!(diags[0].code, DiagCode::E0331);
    let message = &diags[0].message;
    assert!(message.contains("is not satisfied"), "{message}");
    assert!(message.contains("no certified error bound"), "{message}");
    assert!(message.contains("not an error bound"), "{message}");
    assert!(message.contains("spread 0.000e0"), "{message}");
    assert!(message.contains("1 distinct approximant"), "{message}");
    assert!(diags[0].notes.is_empty());
}

#[test]
fn zero_spread_estimate_runs_the_fallback_and_then_fails() {
    // Formerly the gate passed with `measured = 0` and the fallback was not run.
    let diags = run(
        "require uncertainty of x_c < 10⁻³ otherwise expand to higher order",
        serde_json::json!({ "step": 1, "max_rounds": 1 }),
    )
    .unwrap_err();
    assert_eq!(diags[0].code, DiagCode::E0331);
    assert!(
        diags[0].message.contains("not an error bound"),
        "{}",
        diags[0].message
    );
    let note = diags[0].notes.join("\n");
    assert!(note.contains("ran 1 time(s)"), "{note}");
    assert_eq!(note.matches("spread ").count(), 2, "{note}");
}

#[test]
fn truncated_series_cannot_certify_an_absurd_threshold() {
    // PROBLEMS.md entry 1: the toric example cut to O(x³) used to satisfy 10⁻³⁰⁰.
    let source = format!("{TORIC}\nrequire uncertainty of x_c < 10⁻³⁰⁰\n");
    let mut plan = PlanOverrides::new();
    plan.insert(
        "cluster.eval".into(),
        serde_json::json!({ "order": 2, "alt_order": 0 }),
    );
    let diags = CompileSession::from_source("absurd.weyl", source)
        .run_pipeline_with(&plan, weyl_mcp::SessionBudget::default())
        .unwrap_err();
    assert_eq!(diags[0].code, DiagCode::E0331);
    assert!(
        diags[0].message.contains("not an error bound"),
        "{}",
        diags[0].message
    );
}

#[test]
fn violated_gate_without_fallback_is_a_hard_error() {
    // An uncertainty is never below zero, so this gate cannot hold.
    let diags = run("require uncertainty of x_c < 0", serde_json::json!({})).unwrap_err();
    assert_eq!(diags[0].code, DiagCode::E0331);
    assert!(
        diags[0].message.contains("is not satisfied"),
        "{}",
        diags[0].message
    );
    assert!(diags[0].notes.is_empty());
}

#[test]
fn violated_gate_runs_its_fallback_until_the_round_limit() {
    let diags = run(
        "require uncertainty of x_c < 0 otherwise expand to higher order",
        serde_json::json!({ "step": 1, "max_rounds": 2 }),
    )
    .unwrap_err();
    assert_eq!(diags[0].code, DiagCode::E0331);
    let note = diags[0].notes.join("\n");
    assert!(note.contains("ran 2 time(s)"), "{note}");
    // Three measurements: before the fallback and after each of its two rounds.
    assert_eq!(note.matches("spread ").count(), 3, "{note}");
}

#[test]
fn unknown_fallback_action_is_reported_not_skipped() {
    let diags = run(
        "require uncertainty of x_c < 0 otherwise switch to the exact solver",
        serde_json::json!({}),
    )
    .unwrap_err();
    assert_eq!(diags[0].code, DiagCode::E0331);
    assert!(
        diags[0].message.contains("no executor"),
        "{}",
        diags[0].message
    );
}

#[test]
fn comparison_without_an_oracle_stays_undecided() {
    let source = format!("{TORIC}\ncompare H_eff with quantum Monte Carlo at β = 20\n");
    let mut plan = PlanOverrides::new();
    plan.insert(
        "cluster.eval".into(),
        serde_json::json!({ "order": 4, "alt_order": 0 }),
    );
    let report = CompileSession::from_source("qmc.weyl", source)
        .run_pipeline_with(&plan, weyl_mcp::SessionBudget::default())
        .unwrap();
    let (_, verdict) = report
        .verdicts
        .iter()
        .find(|(name, _)| name == "oracle.check")
        .expect("the comparison was scheduled");
    assert_eq!(report.status(), "inconclusive");
    assert!(
        matches!(verdict, weyl_oracle::Verdict::Inconclusive { reason,.. } if reason.contains("no oracle"))
    );
}

#[test]
fn fallback_orders_reuse_completed_clusters_and_publish_the_direct_series() {
    use std::time::{Duration, Instant};
    use weylc::{ClusterEvalPass, Pass, PassCx, PassOutcome};

    let hir = CompileSession::from_source("toric.weyl", TORIC).check().hir;
    let (sir, graph) = weyl_hir::lower_to_sir(&hir);
    let (_, node) = graph
        .nodes
        .iter()
        .find(|(_, n)| n.pass == ClusterEvalPass::NAME)
        .unwrap();
    let fresh = || PassCx::new(hir.clone(), sir.clone(), Default::default());
    let mut resumed = fresh();
    let mut elapsed = [Duration::ZERO; 2];
    let mut clusters = [0; 2];
    for order in 4..=8 {
        let alt_order = order - 4;
        let mut direct = fresh();
        let params =
            serde_json::from_value(serde_json::json!({ "order": order, "alt_order": alt_order }))
                .unwrap();
        resumed.artifacts.series.clear();
        resumed.artifacts.tir_kernels.clear();
        for (i, cx) in [&mut resumed, &mut direct].into_iter().enumerate() {
            let t = Instant::now();
            let result = ClusterEvalPass.run(&mut node.clone(), cx, &params);
            elapsed[i] += t.elapsed();
            let PassOutcome::Done { telemetry } = result else {
                panic!("{result:?}")
            };
            clusters[i] += telemetry.ir.clusters;
        }
        assert_eq!(resumed.series, direct.series);
        if matches!(order, 6 | 8) {
            eprintln!(
                "cluster.eval 4..={order}: continued {:?} ({} clusters), direct {:?} ({} clusters)",
                elapsed[0], clusters[0], elapsed[1], clusters[1]
            );
        }
    }
    assert!(clusters[0] < clusters[1]);
}

#[test]
fn higher_order_gate_rejudges_ed_without_repeating_eigensolves() {
    use weylc::{HeuristicScheduler, PassCx};
    let source =
        format!("{TORIC}\nrequire uncertainty of x_c < 0 otherwise expand to higher order");
    let hir = CompileSession::from_source("gate.weyl", source).check().hir;
    let (sir, mut graph) = weyl_hir::lower_to_sir(&hir);
    let nodes: Vec<_> = graph.nodes.iter().map(|(id, _)| id).collect();
    for id in nodes {
        let node = &mut graph.nodes[id];
        match node.pass.as_str() {
            "cluster.eval" => {
                node.params["order"] = 4.into();
                node.params["alt_order"] = 0.into();
            }
            "oracle.ed" => node.params["size_l"] = 6.into(),
            "gate.fallback" => {
                node.params["step"] = 1.into();
                node.params["max_rounds"] = 2.into();
            }
            _ => {}
        }
    }
    let mut cx = PassCx::new(hir, sir, Default::default());
    let diagnostics = HeuristicScheduler::new()
        .run_all(&mut graph, &mut cx)
        .unwrap_err();
    assert_eq!(diagnostics[0].code, DiagCode::E0331);
    let rounds: Vec<_> = cx
        .telemetry
        .iter()
        .filter(|r| r.node == "oracle.ed")
        .collect();
    assert_eq!(rounds.len(), 3);
    let work = |i: usize| rounds[i].oracle.as_ref().unwrap().ed_work.as_ref().unwrap();
    let solves = work(1)["spectrum"]["solves"].as_u64().unwrap();
    assert!(solves > 0);
    assert_eq!(work(2)["spectrum"]["solves"], 0);
    assert_eq!(work(2)["spectrum"]["energy_hits"], solves);
    assert_eq!(work(2)["control_runs"], 0);
    assert_eq!(work(2)["control_hits"], work(1)["control_runs"]);
    for i in [1, 2] {
        eprintln!("round {i}: {} ms, {}", rounds[i].timing_ms.wall_ms, work(i));
        let comparisons = rounds[i]
            .oracle
            .as_ref()
            .unwrap()
            .comparisons
            .as_ref()
            .unwrap();
        assert!(
            comparisons
                .as_array()
                .unwrap()
                .iter()
                .all(|c| c["known_order"] == i)
        );
    }
}

#[test]
fn fallback_raises_only_the_gated_expansion_and_preserves_independent_results() {
    use weylc::{HeuristicScheduler, PassCx};
    let source = "
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given J : small parameter
define H₀ ≔ − Σ_i σᶻ_i
define H  ≔ H₀ − J Σ_i σˣ_i σˣ_{i+1}
expand A ≔ SW of H around H₀ to O(J⁶)
define ω(k) ≔ one-particle dispersion of A
define Δ ≔ ω(0)
expand B ≔ pCUT of H around H₀ to O(J⁶)
define v(k) ≔ one-particle dispersion of B
define D ≔ v(0)
estimate (x_c, zν) from Δ by dlog-Padé in J
require uncertainty of x_c < 0 otherwise expand to higher order
";
    let session = CompileSession::from_source("fallback.weyl", source);
    let checked = session.check();
    assert!(
        checked.diagnostics.is_empty(),
        "{}",
        session.render_diagnostics(&checked.diagnostics)
    );
    let (sir, mut graph) = weyl_hir::lower_to_sir(&checked.hir);
    let mut cx = PassCx::new(checked.hir, sir, Default::default());
    let nodes: Vec<_> = graph.nodes.iter().map(|(id, _)| id).collect();
    for id in nodes {
        let node = &mut graph.nodes[id];
        match node.pass.as_str() {
            "sw.expand" | "cluster.eval" => node.params["order"] = 4.into(),
            "gate.fallback" => {
                // Overshoot the source ceiling. The retry must stop at order 5.
                node.params["step"] = 10.into();
                node.params["max_rounds"] = 1.into();
            }
            _ => {}
        }
    }
    // Simulate outputs that the next attempt will no longer publish. Overwriting
    // the usual cluster key alone would conceal a missing invalidation.
    let owner = |pass: &str| graph.nodes.iter().find(|(_, n)| n.pass == pass).unwrap().0;
    let sw = owner("sw.expand");
    let independent = owner("cluster.eval");
    for (id, key) in [(sw, "obsolete"), (independent, "independent")] {
        cx.artifacts
            .sw_clusters
            .insert_owned(Some(id), key.into(), vec![]);
        cx.artifacts
            .observables
            .insert_owned(Some(id), key.into(), weyl_num::Rational::zero());
    }
    let diagnostics = HeuristicScheduler::new()
        .run_all(&mut graph, &mut cx)
        .unwrap_err();
    assert_eq!(diagnostics[0].code, DiagCode::E0331, "{diagnostics:?}");
    assert!(
        diagnostics[0].notes.join(" ").contains("ran 1 time(s)"),
        "{diagnostics:?}"
    );
    let attempts = |pass: &str| cx.telemetry.iter().filter(|t| t.node == pass).count();
    assert_eq!(attempts("sw.expand"), 2);
    assert_eq!(attempts("cluster.eval"), 1);
    assert_eq!(attempts("series.dlog_pade"), 2);
    assert!(!cx.sw_clusters.contains_key("obsolete"));
    assert!(!cx.observables.contains_key("obsolete"));
    assert!(cx.sw_clusters.contains_key("independent"));
    assert!(cx.observables.contains_key("independent"));
    assert!(cx.sw_clusters.contains_key("A"));
    assert_eq!(cx.effective.len(), 1);
    assert_eq!(*cx.effective[0].order(), 5);
    assert_eq!(cx.estimates.len(), 2);
    for (name, order) in [("Δ", 5), ("D", 4)] {
        let rows: Vec<_> = cx.series.iter().filter(|s| s.name == name).collect();
        assert_eq!(rows.len(), 1, "{name}");
        let weyl_tir::TirKernel::SeriesTable { coeffs, .. } = &rows[0].kernel else {
            panic!("missing series for {name}");
        };
        assert_eq!(coeffs.len(), order + 1, "{name}");
    }
    // The retried pass must stamp the fresh cluster table too.
    cx.artifacts
        .invalidate(&std::collections::BTreeSet::from([sw]));
    assert!(!cx.sw_clusters.contains_key("A"));
}

const CHAIN: &str = "
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given J : small parameter
define H₀ ≔ − Σ_i σᶻ_i
define H  ≔ H₀ − J Σ_i σˣ_i σˣ_{i+1}
expand A ≔ SW of H around H₀ to O(J⁵)
";

#[test]
fn nested_operator_waits_for_the_order_used_during_elaboration() {
    for method in ["SW", "pCUT"] {
        let source = format!("{CHAIN}expand B ≔ {method} of A around H₀ to O(J⁵)\n");
        let session = CompileSession::from_source("nested.weyl", source);
        let mut plan = PlanOverrides::new();
        plan.insert("sw.expand".into(), serde_json::json!({"order": 2}));
        let report = session
            .run_pipeline_with(&plan, Default::default())
            .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
        assert_eq!(report.effective.len(), 1);
        assert_eq!(report.effective[0].name(), "A");
        assert_eq!(*report.effective[0].order(), 2);
        assert!(report.telemetry.iter().any(|r| {
            r.status == "needs_more"
                && r.hints
                    .iter()
                    .any(|hint| hint.contains("declared operator `A`"))
        }));
        let full = session
            .run_pipeline()
            .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
        assert_eq!(full.effective.len(), 2);
        assert_eq!(full.effective[1].name(), "B");
        assert_eq!(
            full.effective[0].numeric().unwrap().terms,
            full.effective[1].numeric().unwrap().terms,
            "{method} must preserve the already diagonal blocks through degree four"
        );
    }
}

#[test]
fn an_exact_gap_certificate_belongs_to_its_microscopic_expansion() {
    for (target, certified) in [("H", true), ("K", false), ("A", false)] {
        let source = format!(
            "{CHAIN}
define K ≔ H₀ − 2 J Σ_i σˣ_i σˣ_{{i+1}}
expand B ≔ SW of {target} around H₀ to O(J⁵)
define ω(k) ≔ one-particle dispersion of B
define Δ ≔ ω(0)
estimate (x_c, zν) from Δ by dlog-Padé in J
"
        );
        let session = CompileSession::from_source("branch.weyl", source);
        let report = session
            .run_pipeline()
            .unwrap_or_else(|d| panic!("{}", session.render_diagnostics(&d)));
        assert_eq!(report.estimates.len(), 2, "{target}");
        for estimate in &report.estimates {
            assert_eq!(
                estimate.certified_bound.is_some(),
                certified,
                "{target}: {estimate:?}"
            );
        }
    }
}
