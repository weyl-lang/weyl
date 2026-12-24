//! The scheduler evaluation and the action format.

use serde_json::json;
use weyl_mcp::{PlannedStep, SessionBudget};
use weylc::mcp::McpSession;
use weylc::pass::HeuristicScheduler;
use weylc::sched_eval::{
    HeuristicPolicy, Policy, RandomPolicy, RecordedPolicy, Target, evaluate, render,
};

const TORIC: &str = include_str!("../../../examples/toric_boundary.weyl");

fn step(node: &str, params: serde_json::Value) -> PlannedStep {
    PlannedStep {
        node: node.to_string(),
        params,
    }
}

/// Iron law 1 as a regression test: the heuristic, two random schedulers and a recorded
/// "LLM" session all work on the same task. They differ in time and in how often the
/// oracles turn them away; what they publish is identical.
#[test]
fn every_scheduler_publishes_the_same_results() {
    let target = Target {
        order: 6,
        alt_order: 4,
        size_l: 6,
    };
    // What an LLM session might have submitted: an over-eager first plan on a ring too
    // short for the residual protocol, then the target with more primes and shards.
    let recorded = RecordedPolicy::new(
        "recorded-llm",
        vec![
            vec![
                step("cluster.eval", json!({ "order": 6, "alt_order": 4 })),
                step("oracle.ed", json!({ "size_l": 3, "order": 4 })),
            ],
            vec![
                step(
                    "cluster.eval",
                    json!({ "order": 6, "alt_order": 4, "primes": 6, "shard": "by_cluster_length" }),
                ),
                step("oracle.ed", json!({ "size_l": 7, "order": 4 })),
            ],
        ],
    );
    let mut policies: Vec<Box<dyn Policy>> = vec![
        Box::new(HeuristicPolicy::default()),
        Box::new(RandomPolicy::new(1, 16)),
        Box::new(RandomPolicy::new(2, 16)),
        Box::new(recorded),
    ];
    let budget = SessionBudget {
        max_actions: 64,
        ..SessionBudget::default()
    };
    let eval = evaluate("toric_boundary.weyl", TORIC, target, &mut policies, &budget).unwrap();
    eprintln!("{}", render(&eval));
    assert!(eval.consistent(), "{:?}", eval.conflicts);

    let heuristic = &eval.reports[0];
    assert!(heuristic.reached, "{heuristic:?}");
    assert_eq!(heuristic.oracle_rejections, 0, "{heuristic:?}");
    let reference = heuristic.target_sha256.clone().unwrap();
    for report in &eval.reports {
        assert!(report.reached, "{report:?}");
        assert_eq!(
            report.target_sha256.as_deref(),
            Some(reference.as_str()),
            "{}",
            report.policy
        );
        assert_eq!(report.refused, 0, "{report:?}");
    }
    // The recorded session's first plan was rejected by the oracle, not published.
    let recorded = &eval.reports[3];
    assert_eq!(
        (recorded.plans, recorded.oracle_rejections),
        (2, 1),
        "{recorded:?}"
    );
    assert!(!recorded.attempts[0].published);
    // The random schedulers did take other routes.
    let random_plans: u32 = eval.reports[1..3].iter().map(|r| r.plans).sum();
    assert!(random_plans > 2, "{:?}", &eval.reports[1..3]);
}

/// The reference example action, parameter for parameter.
#[test]
fn the_design_action_is_a_valid_plan() {
    let scheduler = HeuristicScheduler::new();
    for (node, params) in [
        (
            "pcut.coeffs",
            json!({ "max_order": 12, "n_set": [-2, 0, 2], "energy_quantum": 2 }),
        ),
        (
            "cluster.eval",
            json!({ "order": 12, "primes": 4, "shard": "by_cluster_length", "mem_gb": 64 }),
        ),
        ("oracle.free_fermion", json!({ "order": 12 })),
    ] {
        scheduler
            .validate_step(node, &params)
            .unwrap_or_else(|e| panic!("{node}: {e}"));
    }
    assert!(
        scheduler
            .validate_step("cluster.eval", &json!({ "shard": "by_colour" }))
            .is_err()
    );
    assert!(
        scheduler
            .validate_step("cluster.eval", &json!({ "coefficients": [1, 2] }))
            .is_err()
    );
    let listed = scheduler.available_passes();
    for pass in ["compare.data", "compare.models", "infer.least_squares"] {
        assert!(listed.iter().any(|d| d.name == pass), "{pass}");
        scheduler.validate_step(pass, &json!({})).unwrap();
        for param in ["file", "column", "sigmas"] {
            let refused = scheduler
                .validate_step(pass, &json!({ param: null }))
                .unwrap_err();
            assert!(refused.contains(param), "{refused}");
        }
    }
    scheduler
        .validate_step("gate.uncertainty", &json!({}))
        .unwrap();
    for params in [
        json!({ "threshold": 1.0 }),
        json!({ "target": "x_c" }),
        json!({ "on_violation": "fallback" }),
    ] {
        assert!(
            scheduler
                .validate_step("gate.uncertainty", &params)
                .is_err(),
            "{params}"
        );
    }
}

fn submit(session: &mut McpSession, plan: serde_json::Value) -> serde_json::Value {
    let action = serde_json::from_value(json!({
        "schema": "weyl.action/v1",
        "kind": "schedule.submit",
        "graph": session.graph_id(),
        "plan": plan,
        "rationale": "order 10 passed; push to 12 before attempting Stage B",
        "budget": { "cpu_hours": 0.1, "wall_minutes": 3 }
    }))
    .unwrap();
    session.submit(action).unwrap().result.clone()
}

#[test]
fn partial_ed_coverage_is_independent_of_cluster_scheduling() {
    let mut session =
        McpSession::new("toric_boundary.weyl", TORIC, SessionBudget::default()).unwrap();
    let mut run = |params| {
        let result = submit(
            &mut session,
            json!([
                {"node":"cluster.eval","params":params},
                {"node":"oracle.ed","params":{"size_l":6}}
            ]),
        );
        assert_eq!(result["status"], "inconclusive");
        let verdicts = result["verdicts"].as_array().unwrap();
        let verdict = |name: &str| verdicts.iter().find(|v| v["oracle"] == name).unwrap();
        assert_eq!(verdict("oracle.free_fermion")["verdict"], "pass");
        let ed = verdict("oracle.ed");
        assert_eq!(ed["verdict"], "inconclusive");
        let reason = ed["reason"].as_str().unwrap();
        assert!(
            reason.contains("order 10") && reason.contains("order 4"),
            "{reason}"
        );
        result
    };
    let linked = run(json!({"order":8,"alt_order":4}));
    let sharded =
        run(json!({"order":8,"alt_order":4,"primes":6,"shard":"by_cluster_length","threads":3}));
    for key in ["series", "estimates"] {
        assert!(!linked[key].as_array().unwrap().is_empty());
        assert_eq!(linked[key], sharded[key]);
    }
}

/// The same action at an order the routine suite affords, run end to end.
#[test]
fn the_design_action_runs_and_its_statements_about_the_model_are_checked() {
    let budget = SessionBudget {
        max_mem_gb: 16,
        ..SessionBudget::default()
    };
    let mut session = McpSession::new("toric_boundary.weyl", TORIC, budget).unwrap();
    let plan = |n_set: serde_json::Value, eps: u32, mem_gb: u32| {
        json!([
            { "node": "pcut.coeffs", "params": { "max_order": 6, "n_set": n_set, "energy_quantum": eps } },
            { "node": "cluster.eval", "params": { "order": 6, "alt_order": 0, "primes": 5, "shard": "by_cluster_length", "mem_gb": mem_gb } },
            { "node": "oracle.free_fermion", "params": { "order": 5 } }
        ])
    };
    let result = submit(&mut session, plan(json!([-2, 0, 2]), 2, 8));
    assert_eq!(result["status"], "inconclusive", "{result}");
    let ff = result["verdicts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["oracle"] == "oracle.free_fermion")
        .unwrap_or_else(|| panic!("{result}"));
    assert_eq!(ff["verdict"], "pass");
    // The shards went through the term-stream kernel.
    let telemetry = session.runs().last().unwrap().telemetry.clone();
    let eval = telemetry.iter().find(|r| r.node == "cluster.eval").unwrap();
    assert_eq!(eval.ir.layer, "KIR");
    assert!(eval.ir.clusters > 2, "{:?}", eval.ir);

    // A plan cannot talk the kernel into another selection rule or energy quantum …
    for (n_set, eps, needle) in [
        (json!([-1, 0, 1]), 2, "selection rule"),
        (json!([2, 0, -2]), 4, "energy quantum"),
    ] {
        let result = submit(&mut session, plan(n_set, eps, 8));
        assert_eq!(result["status"], "failed", "{result}");
        assert!(result.to_string().contains(needle), "{result}");
    }
    // … or into more memory than the session has.
    let result = submit(&mut session, plan(json!([-2, 0, 2]), 2, 64));
    assert_eq!(result["status"], "failed", "{result}");
    assert!(result.to_string().contains("64 GB"), "{result}");
}
