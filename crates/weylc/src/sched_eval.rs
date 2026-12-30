//! Scheduler evaluation: the regression test for the rule that a scheduler can change cost,
//! never results.
//!
//! The same task — publish the series of a program through target orders, accepted by
//! every oracle — is given to several scheduling policies: the heuristic without an LLM,
//! a random scheduler, and the actions recorded from an LLM session. Each policy drives
//! its own sandbox session through `weyl.schedule.submit`, exactly as an LLM would. The
//! evaluation compares the wall-clock time to the target and the number of oracle
//! rejections, and it checks the invariant: whatever a policy decided, every result the
//! oracles accepted at the same orders is the same document. A scheduler can make a run
//! slow or fruitless; it cannot make it publish something else.

use std::collections::BTreeMap;
use std::io::BufRead;
use std::time::Instant;

use serde::Serialize;
use serde_json::{Value, json};
use weyl_mcp::{
    ACTION_SCHEMA, ActionBudget, ActionEnvelope, ActionKind, PlannedStep, SessionBudget,
};
use weyl_num::DetRng;
use weyl_syntax::sha256_hex;

use crate::mcp::McpSession;

/// What every policy is asked to reach.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Target {
    /// Order of the single-variable expansion.
    pub order: u32,
    /// Total order of the multi-parameter expansion.
    pub alt_order: u32,
    /// Ring length the heuristic uses for the final exact-diagonalization comparison.
    pub size_l: u32,
}

/// Actual orders of each expansion, keyed by its source label.
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct Orders {
    pub expansions: BTreeMap<String, ExpansionOrders>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct ExpansionOrders {
    pub order: Option<u32>,
    pub alt_order: Option<u32>,
}

impl Orders {
    fn of(
        graph: &weyl_hir::DeriveGraph,
        cluster_metadata: &BTreeMap<smol_str::SmolStr, Value>,
        reached_orders: &BTreeMap<smol_str::SmolStr, u32>,
    ) -> Self {
        let order = |v: &Value| v.as_u64().and_then(|n| u32::try_from(n).ok());
        // Include every fixed-parameter run and both particle sectors.
        let table_order = |table: &Value| {
            table["runs"]
                .as_array()?
                .iter()
                .flat_map(|run| {
                    [
                        order(&run["vacuum_reached_order"]),
                        order(&run["one_particle_reached_order"]),
                    ]
                })
                .flatten()
                .min()
        };
        let mut expansions = BTreeMap::new();
        for (_, node) in graph.nodes.iter() {
            let p = &node.params;
            let orders = match node.pass.as_str() {
                "cluster.eval" => {
                    let meta = cluster_metadata.get(&node.label);
                    ExpansionOrders {
                        order: [
                            meta.and_then(|m| order(&m["reached_order"])),
                            meta.and_then(|m| order(&m["one_particle"]["reached_order"])),
                            meta.and_then(|m| table_order(&m["primary_table"])),
                            reached_orders.get(&node.label).copied(),
                        ]
                        .into_iter()
                        .flatten()
                        .min(),
                        alt_order: if p["alt_trunc"].is_null() {
                            None
                        } else {
                            Some(
                                meta.and_then(|m| table_order(&m["multi_parameter"]))
                                    .unwrap_or(0),
                            )
                        },
                    }
                }
                "pcut.double" => ExpansionOrders {
                    order: order(&p["pure_order"]),
                    alt_order: order(&p["total_order"]),
                },
                "sw.expand" | "pcut.operator" => ExpansionOrders {
                    order: reached_orders
                        .get(&node.label)
                        .copied()
                        .or_else(|| order(&p["order"])),
                    alt_order: None,
                },
                _ => continue,
            };
            expansions.insert(node.label.to_string(), orders);
        }
        Self { expansions }
    }

    fn meets(&self, target: &Target) -> bool {
        !self.expansions.is_empty()
            && self.expansions.values().all(|e| {
                e.order == Some(target.order)
                    && e.alt_order.is_none_or(|alt| alt == target.alt_order)
            })
    }
}

/// One submitted plan and what became of it.
#[derive(Debug, Clone, Serialize)]
pub struct Attempt {
    pub orders: Orders,
    /// The session ran the plan (it was not refused).
    pub accepted: bool,
    /// The run completed and every oracle passed: its result is published.
    pub published: bool,
    /// SHA-256 of the published document, when published.
    pub published_sha256: Option<String>,
    pub wall_ms: u64,
}

/// A scheduling policy: given the target and what happened so far, the next plan.
pub trait Policy {
    fn name(&self) -> String;
    /// `None` gives up.
    fn next(
        &mut self,
        graph: &weyl_hir::DeriveGraph,
        target: &Target,
        history: &[Attempt],
    ) -> Option<Vec<PlannedStep>>;
}

/// Translate the policy's choices only for methods in this derivation.
/// Fixed passes run with their declared parameters.
fn plan(graph: &weyl_hir::DeriveGraph, cluster: Value, ed: Value) -> Vec<PlannedStep> {
    let mut passes = std::collections::BTreeSet::new();
    graph
        .nodes
        .iter()
        .filter_map(|(_, node)| {
            let name = node.pass.as_str();
            if !passes.insert(name) {
                return None;
            }
            let params = match name {
                "cluster.eval" => cluster.clone(),
                "oracle.ed" => ed.clone(),
                "sw.expand" | "pcut.operator" | "oracle.sw_spectrum" => {
                    json!({"order": cluster["order"]})
                }
                _ => return None,
            };
            Some(step(name, params))
        })
        .collect()
}

fn step(node: &str, params: Value) -> PlannedStep {
    PlannedStep {
        node: node.to_string(),
        params,
    }
}

/// The scheduler without an LLM: raise the order in steps of four, compare each rung on
/// the smallest ring the residual protocol accepts, and on a rejection retry once on a
/// longer ring before giving up.
#[derive(Debug, Default)]
pub struct HeuristicPolicy {
    rung: u32,
    retried: bool,
}

impl HeuristicPolicy {
    fn rungs(target: &Target) -> Vec<(u32, u32, u32)> {
        let mut out = Vec::new();
        let mut k = target.order.min(4);
        while k < target.order {
            let alt = target.alt_order.min((k / 2).max(2));
            out.push((k, alt, (alt + 2).max(4)));
            k += 4;
        }
        out.push((target.order, target.alt_order, target.size_l));
        out
    }
}

impl Policy for HeuristicPolicy {
    fn name(&self) -> String {
        "heuristic".to_string()
    }

    fn next(
        &mut self,
        graph: &weyl_hir::DeriveGraph,
        target: &Target,
        history: &[Attempt],
    ) -> Option<Vec<PlannedStep>> {
        let rungs = Self::rungs(target);
        let mut bump = 0;
        if let Some(last) = history.last() {
            if last.published {
                self.rung += 1;
                self.retried = false;
            } else if !self.retried {
                self.retried = true;
                bump = 2;
            } else {
                return None;
            }
        }
        let &(order, alt_order, size_l) = rungs.get(self.rung as usize)?;
        Some(plan(
            graph,
            json!({ "order": order, "alt_order": alt_order }),
            json!({ "order": alt_order, "size_l": size_l.saturating_add(bump) }),
        ))
    }
}

/// A scheduler that decides everything at random: orders in any sequence, primes, shards,
/// threads and ring sizes. One plan in three asks for the target orders, so it gets there.
#[derive(Debug)]
pub struct RandomPolicy {
    seed: u64,
    rng: DetRng,
    max_plans: u32,
}

impl RandomPolicy {
    pub fn new(seed: u64, max_plans: u32) -> Self {
        Self {
            seed,
            rng: DetRng::from_u64(seed),
            max_plans,
        }
    }
}

impl Policy for RandomPolicy {
    fn name(&self) -> String {
        format!("random:{}", self.seed)
    }

    fn next(
        &mut self,
        graph: &weyl_hir::DeriveGraph,
        target: &Target,
        history: &[Attempt],
    ) -> Option<Vec<PlannedStep>> {
        if history.len() as u32 >= self.max_plans {
            return None;
        }
        let rng = &mut self.rng;
        let (order, alt_order) = if rng.gen_range(3) == 0 {
            (target.order, target.alt_order)
        } else {
            (
                1 + rng.gen_range(u64::from(target.order)) as u32,
                rng.gen_range(u64::from(target.alt_order) + 1) as u32,
            )
        };
        let shard = ["linked", "by_cluster_length"][rng.gen_range(2) as usize];
        let threads = [1, 2, 4, 8][rng.gen_range(4) as usize];
        let primes = 4 + rng.gen_range(5);
        let size_l = 3 + rng.gen_range(u64::from(target.size_l)) as u32;
        Some(plan(
            graph,
            json!({
                "order": order, "alt_order": alt_order,
                "primes": primes, "shard": shard, "threads": threads,
            }),
            json!({ "order": alt_order, "size_l": size_l }),
        ))
    }
}

/// The plans of a recorded session, in order: what an LLM scheduler submitted.
#[derive(Debug)]
pub struct RecordedPolicy {
    name: String,
    plans: std::vec::IntoIter<Vec<PlannedStep>>,
}

impl RecordedPolicy {
    pub fn new(name: impl Into<String>, plans: Vec<Vec<PlannedStep>>) -> Self {
        Self {
            name: name.into(),
            plans: plans.into_iter(),
        }
    }

    /// The `schedule.submit` actions of a replay log (`weylc mcp --log`).
    pub fn from_log(name: impl Into<String>, log: impl BufRead) -> Result<Self, String> {
        let (_, entries) = weyl_mcp::replay::read_log(log)?;
        let plans = entries
            .into_iter()
            .filter(|e| e.action.kind == ActionKind::ScheduleSubmit)
            .map(|e| e.action.plan)
            .collect();
        Ok(Self::new(name, plans))
    }
}

impl Policy for RecordedPolicy {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn next(
        &mut self,
        _: &weyl_hir::DeriveGraph,
        _: &Target,
        _: &[Attempt],
    ) -> Option<Vec<PlannedStep>> {
        self.plans.next()
    }
}

/// How one policy fared.
#[derive(Debug, Clone, Serialize)]
pub struct PolicyReport {
    pub policy: String,
    /// The target orders were published.
    pub reached: bool,
    /// Wall-clock time until the target was published, or until the policy stopped.
    pub wall_ms: u64,
    pub plans: u32,
    pub refused: u32,
    /// Runs the oracles did not accept (failed or inconclusive).
    pub oracle_rejections: u32,
    pub attempts: Vec<Attempt>,
    /// SHA-256 of the document published at the target orders.
    pub target_sha256: Option<String>,
}

/// Compare all published artifacts. Run identifiers, verification details and
/// node bookkeeping describe the execution rather than its products.
fn published_document(result: &Value) -> Option<Value> {
    let completed = result["status"] == "completed";
    let verdicts = result["verdicts"].as_array()?;
    let passed = !verdicts.is_empty() && verdicts.iter().all(|v| v["verdict"] == "pass");
    let pending = result["pending"].as_array().is_some_and(|p| !p.is_empty());
    if !completed || !passed || pending {
        return None;
    }
    let mut doc = result.as_object()?.clone();
    for key in ["run_id", "status", "nodes", "verdicts", "pending"] {
        doc.remove(key);
    }
    Some(Value::Object(doc))
}

/// Run one policy in a fresh session until it publishes the target or stops.
pub fn run_policy(
    source_name: &str,
    source: &str,
    target: &Target,
    policy: &mut dyn Policy,
    budget: &SessionBudget,
) -> Result<(PolicyReport, BTreeMap<Orders, Value>), String> {
    let mut session = McpSession::new(source_name, source, budget.clone())
        .map_err(|e| format!("the program does not check: {e:?}"))?;
    let graph = session.graph_id().to_string();
    let t0 = Instant::now();
    let mut report = PolicyReport {
        policy: policy.name(),
        reached: false,
        wall_ms: 0,
        plans: 0,
        refused: 0,
        oracle_rejections: 0,
        attempts: Vec::new(),
        target_sha256: None,
    };
    let mut published: BTreeMap<Orders, Value> = BTreeMap::new();
    while let Some(plan) = policy.next(session.latest_graph(), target, &report.attempts) {
        let action = ActionEnvelope {
            targets: Vec::new(),
            schema: ACTION_SCHEMA.to_string(),
            kind: ActionKind::ScheduleSubmit,
            graph: graph.clone(),
            plan,
            rationale: Some(format!("scheduler evaluation: {}", report.policy)),
            budget: ActionBudget::default(),
        };
        report.plans += 1;
        let started = Instant::now();
        let mut attempt = Attempt {
            orders: Orders::default(),
            accepted: false,
            published: false,
            published_sha256: None,
            wall_ms: 0,
        };
        match session.submit(action) {
            Err(_) => report.refused += 1,
            Ok(run) => {
                attempt.accepted = true;
                if let Some(graph) = &run.graph {
                    attempt.orders =
                        Orders::of(graph, &run.cluster_metadata, &run.reached_orders);
                }
                let orders = &attempt.orders;
                match published_document(&run.result) {
                    Some(doc) => {
                        let hash = sha256_hex(doc.to_string().as_bytes());
                        attempt.published = true;
                        attempt.published_sha256 = Some(hash.clone());
                        // A policy that publishes the same orders twice must publish the
                        // same thing; the cross-policy comparison sees the first.
                        if let Some(earlier) = published.get(orders)
                            && *earlier != doc
                        {
                            return Err(format!(
                                "policy `{}` published two different results for {orders:?}",
                                report.policy
                            ));
                        }
                        published.entry(orders.clone()).or_insert(doc);
                        if orders.meets(target) {
                            report.reached = true;
                            report.target_sha256 = Some(hash);
                        }
                    }
                    None => report.oracle_rejections += 1,
                }
            }
        }
        attempt.wall_ms = started.elapsed().as_millis() as u64;
        report.attempts.push(attempt);
        if report.reached {
            break;
        }
    }
    report.wall_ms = t0.elapsed().as_millis() as u64;
    Ok((report, published))
}

/// The comparison of several policies on one task.
#[derive(Debug, Clone, Serialize)]
pub struct Evaluation {
    pub target: Target,
    pub reports: Vec<PolicyReport>,
    /// Published results that differ between policies at the same orders. Any entry is a
    /// violation of the rule that scheduling never changes results.
    pub conflicts: Vec<String>,
}

impl Evaluation {
    /// A cross-policy comparison requires two policies and full target coverage.
    pub fn consistent(&self) -> bool {
        self.reports.len() >= 2
            && self.reports.iter().all(|r| r.reached)
            && self.conflicts.is_empty()
    }
}

/// Run every policy on the task and compare what they published.
pub fn evaluate(
    source_name: &str,
    source: &str,
    target: Target,
    policies: &mut [Box<dyn Policy>],
    budget: &SessionBudget,
) -> Result<Evaluation, String> {
    let mut reports = Vec::new();
    let mut conflicts = Vec::new();
    // Per orders: the first policy that published them, and its document.
    let mut reference: BTreeMap<Orders, (String, Value)> = BTreeMap::new();
    for policy in policies.iter_mut() {
        let (report, published) =
            run_policy(source_name, source, &target, policy.as_mut(), budget)?;
        for (orders, doc) in published {
            match reference.get(&orders) {
                Some((first, expected)) if *expected != doc => conflicts.push(format!(
                    "`{}` and `{first}` published different results at {orders:?}",
                    report.policy
                )),
                Some(_) => {}
                None => {
                    reference.insert(orders, (report.policy.clone(), doc));
                }
            }
        }
        reports.push(report);
    }
    Ok(Evaluation {
        target,
        reports,
        conflicts,
    })
}

/// A table of the evaluation for the terminal.
pub fn render(eval: &Evaluation) -> String {
    let mut out = format!(
        "target: order {}, total order {}, ED on L = {}\n{:<16} {:>8} {:>10} {:>6} {:>8} {:>10}  published at target\n",
        eval.target.order,
        eval.target.alt_order,
        eval.target.size_l,
        "policy",
        "reached",
        "wall (s)",
        "plans",
        "refused",
        "rejected"
    );
    for r in &eval.reports {
        out.push_str(&format!(
            "{:<16} {:>8} {:>10.1} {:>6} {:>8} {:>10}  {}\n",
            r.policy,
            if r.reached { "yes" } else { "no" },
            r.wall_ms as f64 / 1000.0,
            r.plans,
            r.refused,
            r.oracle_rejections,
            r.target_sha256.as_deref().map_or("-", |h| &h[..16]),
        ));
    }
    if eval.consistent() {
        out.push_str(
            "published results: identical wherever two policies published the same orders\n",
        );
    } else {
        let reached = eval.reports.iter().filter(|r| r.reached).count();
        if reached < 2 || reached != eval.reports.len() {
            out.push_str(&format!("insufficient coverage: {reached}/{} policies reached the target (at least two required)\n", eval.reports.len()));
        }
        for c in &eval.conflicts {
            out.push_str(&format!("CONFLICT: {c}\n"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_changed_observable_changes_the_comparison_document() {
        let mut run = json!({"status":"completed","verdicts":[{"verdict":"pass"}],
            "series":[],"estimates":[],"observables":{"J": 2}});
        let first = published_document(&run).unwrap();
        run["observables"]["J"] = json!(4);
        assert_ne!(first, published_document(&run).unwrap());
        run["verdicts"] = json!([]);
        assert!(published_document(&run).is_none());
    }

    #[test]
    fn refusing_every_plan_cannot_prove_consistency() {
        let source = include_str!("../../../examples/chained_operator.weyl");
        let mut policies: Vec<Box<dyn Policy>> = vec![Box::new(RecordedPolicy::new(
            "invalid target",
            vec![vec![step("missing.pass", json!({}))]],
        ))];
        let eval = evaluate(
            "chained.weyl",
            source,
            Target {
                order: 2,
                alt_order: 2,
                size_l: 4,
            },
            &mut policies,
            &SessionBudget::default(),
        )
        .unwrap();
        assert_eq!(eval.reports[0].plans, 1);
        assert_eq!(eval.reports[0].refused, eval.reports[0].plans);
        assert!(!eval.consistent());
        assert!(render(&eval).contains("insufficient coverage"));
    }

    #[test]
    fn orders_record_each_branch_after_execution() {
        let source = include_str!("../../../examples/combined_series.weyl")
            .split_once("given D")
            .unwrap()
            .0;
        let report = crate::CompileSession::from_source("combined.weyl", source)
            .run_pipeline()
            .unwrap();
        let orders = Orders::of(
            &report.graph,
            &report.artifacts.cluster_metadata,
            &report.artifacts.reached_orders,
        );
        assert_eq!(orders.expansions["First"].order, Some(4));
        assert_eq!(orders.expansions["Other"].order, Some(5));
    }
}
