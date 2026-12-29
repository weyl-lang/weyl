//! Regression tests for expansion attempts, cache reuse, and runtime gates.
use serde_json::{Value, json};
use weylc::{
    CompileSession,
    mcp::{McpSession, replay_evidence},
};

const PHONON: &str = include_str!("../../../examples/phonon_dimer_sw.weyl");

fn submit(session: &mut McpSession, target: &str, params: Value) {
    submit_step(session, target, "sw.expand", params)
}

fn submit_step(session: &mut McpSession, target: &str, pass: &str, params: Value) {
    let plan = if params.is_null() {
        vec![]
    } else {
        vec![json!({"node":pass, "params":params})]
    };
    let action = json!({"schema":"weyl.action/v1", "kind":"schedule.submit", "graph":session.graph_id(), "targets":[target], "plan":plan, "budget":{}});
    session.call_tool("weyl.schedule.submit", &action).unwrap();
}

#[test]
fn oracle_recomputes_after_a_lower_order_expansion() {
    let mut session = McpSession::new("sw.weyl", PHONON, Default::default()).unwrap();
    submit(&mut session, "sw.expand", json!({"order":1}));
    submit(&mut session, "oracle.sw_spectrum", Value::Null);
    let second = &session.runs()[1];
    assert!(second.telemetry.iter().any(|t| t.node == "sw.expand"));
    assert_eq!(
        second
            .telemetry
            .iter()
            .find(|t| t.node == "oracle.sw_spectrum")
            .unwrap()
            .inferred_order,
        Some(2)
    );
}

#[test]
fn lower_order_success_does_not_resolve_a_stopped_expansion() {
    let mut session = McpSession::new("sw.weyl", PHONON, Default::default()).unwrap();
    submit(&mut session, "sw.expand", json!({"order":1}));
    let cap = session.runs()[0].telemetry[0].ir.terms_peak;
    submit(&mut session, "sw.expand", json!({"max_terms":cap}));
    assert_eq!(session.runs()[1].result["status"], "pending");
    submit(&mut session, "sw.expand", json!({"order":1}));
    submit(&mut session, "sw.expand", json!({"order":2}));
    let log = session
        .call_tool("weyl.workspace", &json!({"operation":"log"}))
        .unwrap();
    let (_, evidence) = replay_evidence(log["jsonl"].as_str().unwrap().as_bytes(), None).unwrap();
    let obligations = &evidence["obligations"];
    assert_eq!(obligations["pending"], json!([]));
    assert_eq!(obligations["resolved"][0]["resolved_by"], "r-000004");
}

#[test]
fn a_cheaper_operator_pcut_cannot_discharge_a_blocked_full_request() {
    let source = include_str!("../../../examples/chained_operator.weyl");
    let mut session = McpSession::new("chain.weyl", source, Default::default()).unwrap();
    submit(&mut session, "Second", json!({"order": 1}));
    assert_eq!(session.runs()[0].result["status"], "pending");
    submit_step(&mut session, "Second", "pcut.operator", json!({"order": 1}));
    assert_eq!(session.runs()[1].result["status"], "completed");
    submit(&mut session, "Second", Value::Null);
    let log = session
        .call_tool("weyl.workspace", &json!({"operation":"log"}))
        .unwrap();
    let (_, evidence) = replay_evidence(log["jsonl"].as_str().unwrap().as_bytes(), None).unwrap();
    let resolved = &evidence["obligations"]["resolved"][0];
    assert_eq!(resolved["obligation"]["node"], "pcut.operator");
    assert_eq!(resolved["resolved_by"], "r-000003");
}

#[test]
fn microscopic_pcut_must_reach_the_order_consumed_by_sw() {
    let source = include_str!("../../../examples/chained_operator.weyl")
        .replace("SW of H ", "pCUT of H ")
        .replace("pCUT of First", "SW of First");
    let mut session = McpSession::new("micro.weyl", &source, Default::default()).unwrap();
    for order in [1, 2] {
        submit_step(
            &mut session,
            "Second",
            "cluster.eval",
            json!({"order": order}),
        );
        let run = session.runs().last().unwrap();
        let eval = run
            .telemetry
            .iter()
            .find(|t| t.node == "cluster.eval")
            .unwrap();
        assert_eq!(eval.expansion_scope.as_ref().unwrap()["order"], order);
        assert_eq!(
            run.result["status"],
            if order == 1 { "pending" } else { "completed" }
        );
    }
}

#[test]
fn multivariate_series_satisfies_a_total_order_gate() {
    let source = "
given Λ : open chain of L sites
given σ : qubit on vertices(Λ)
given J, g : small parameter
define H₀ ≔ − Σ_i σᶻ_i
define H  ≔ H₀ − J Σ_i σˣ_i σˣ_{i+1} − g Σ_i σʸ_i σʸ_{i+1}
expand K ≔ pCUT of H around H₀ to total order 2 in (J, g)
define e₀ ≔ ⟨vac| K |vac⟩ / L
require e₀ known to total order 2 in (J, g)
";
    let report = CompileSession::from_source("xy.weyl", source)
        .run_pipeline()
        .unwrap();
    assert_eq!(report.status(), "completed", "{:?}", report.telemetry);

    // Another slice of the same series stops one order earlier. The gate
    // must use the common prefix, regardless of the order of the rows.
    let mut cx = weylc::PassCx::new(report.hir, report.sir, Default::default());
    cx.artifacts.series = report.artifacts.series;
    let mut weak = cx.series.iter().find(|s| s.name == "e₀").unwrap().clone();
    let weyl_tir::TirKernel::MultiSeriesTable { err, .. } = &mut weak.kernel else {
        panic!()
    };
    err.trunc = weyl_types::Trunc::total_trunc(&["J", "g"], 2);
    cx.artifacts.series.push_owned(None, weak);
    let mut graph = report.graph;
    weylc::HeuristicScheduler::new()
        .run_all(&mut graph, &mut cx)
        .unwrap();
    assert!(
        cx.telemetry
            .iter()
            .any(|t| t.node == "gate.truncation" && t.status == "needs_more")
    );
}

#[test]
fn only_the_last_attempt_of_each_node_can_be_pending() {
    let mut report = CompileSession::from_source("sw.weyl", PHONON)
        .run_pipeline()
        .unwrap();
    let mut earlier = report.telemetry[0].clone();
    earlier.status = "needs_more".into();
    report.telemetry.insert(0, earlier);
    assert_eq!(report.status(), "completed");
    report.telemetry[1].status = "needs_more".into();
    assert_eq!(report.pending().count(), 1);
}

#[test]
fn third_expansion_accepts_a_complete_operator_with_inherited_box_error() {
    let source = "
given Λ : open chain of 2 sites
given c : fermion on vertices(Λ)
given t, h : small parameter
define H₀ ≔ c†_1 c_1
define T ≔ c†_1 c_2 + c†_2 c_1
define H ≔ H₀ + t T
expand Fast ≔ SW of H around H₀ to O(t³)
define W ≔ dress T in Fast
define Low ≔ Fast + h W
expand Slow ≔ pCUT of Low around H₀ to total order 3 in (t, h)
expand Third ≔ SW of Slow around H₀ to total order 2 in (t, h)
";
    let session = CompileSession::from_source("third.weyl", source);
    let hir = session.check().hir;
    let (sir, mut graph) = weyl_hir::lower_to_sir(&hir);
    let mut cx = weylc::PassCx::new(hir, sir, Default::default());
    let scheduler = weylc::HeuristicScheduler::new();
    scheduler
        .run_selected(&mut graph, &mut cx, &["Slow".into()])
        .unwrap();
    let id = graph
        .nodes
        .iter()
        .find(|(_, n)| n.label == "Slow")
        .unwrap()
        .0;
    // Model a resumed graph whose inherited t and h errors are kept as a
    // box. Its operator has already reached the full elaborated order.
    graph.nodes[id].out_err.trunc = weyl_types::Trunc::box_trunc(&[("t", 3), ("h", 3)]);
    assert_eq!(graph.nodes[id].out_err.trunc.total_order(), None);
    scheduler.run_all(&mut graph, &mut cx).unwrap();
    assert_eq!(cx.effective.len(), 3);
    assert!(cx.telemetry.iter().all(|t| t.status != "needs_more"));
}

#[test]
fn reused_derived_gap_does_not_acquire_a_microscopic_certificate() {
    let source = format!(
        "{}\nestimate (x_c, zν) from Δ by dlog-Padé in J\ncompare x_c with quantum Monte Carlo at β = 20\n",
        include_str!("../../../examples/chained_operator.weyl").replace("O(J³)", "O(J⁵)")
    );
    let mut session = McpSession::new("derived.weyl", &source, Default::default()).unwrap();
    submit(&mut session, "pcut.operator", Value::Null);
    submit(&mut session, "compare_x_c", Value::Null);
    let compared = &session.runs()[1];
    assert!(!compared.telemetry.iter().any(|t| t.node == "pcut.operator"));
    let estimates = compared.result["estimates"].as_array().unwrap();
    assert!(!estimates.is_empty());
    assert!(estimates.iter().all(|e| e["certified_bound"].is_null()));
}

#[test]
fn a_cheaper_cluster_eval_cannot_discharge_a_stopped_higher_order_request() {
    let source = "
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given J : small parameter
define H₀ ≔ − Σ_i σᶻ_i
define H ≔ H₀ − J Σ_i σˣ_i σˣ_{i+1}
expand H_eff ≔ pCUT of H around H₀ to O(J⁷)
define e₀ ≔ ⟨vac| H_eff |vac⟩ / L
";
    let mut session = McpSession::new("pcut.weyl", source, Default::default()).unwrap();
    submit_step(
        &mut session,
        "cluster.eval",
        "cluster.eval",
        json!({"order": 6, "deadline_ms": 0}),
    );
    assert_eq!(session.runs()[0].result["status"], "pending");
    submit_step(
        &mut session,
        "cluster.eval",
        "cluster.eval",
        json!({"order": 2}),
    );
    assert_eq!(session.runs()[1].result["status"], "completed");
    submit_step(
        &mut session,
        "cluster.eval",
        "cluster.eval",
        json!({"order": 6}),
    );
    assert_eq!(session.runs()[2].result["status"], "completed");
    let log = session
        .call_tool("weyl.workspace", &json!({"operation":"log"}))
        .unwrap();
    let (_, evidence) = replay_evidence(log["jsonl"].as_str().unwrap().as_bytes(), None).unwrap();
    let obligations = &evidence["obligations"];
    assert_eq!(obligations["pending"], json!([]));
    assert_eq!(obligations["resolved"].as_array().unwrap().len(), 1);
    assert_eq!(
        obligations["resolved"][0]["obligation"]["node"],
        "cluster.eval"
    );
    assert_eq!(obligations["resolved"][0]["resolved_by"], "r-000003");
}
