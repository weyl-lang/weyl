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
use weyl_mcp::sha256::sha256_hex;
use weyl_mcp::{
    ACTION_SCHEMA, ActionBudget, ActionEnvelope, ActionKind, PlannedStep, SessionBudget,
};
use weyl_num::DetRng;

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

/// The orders a plan asks `cluster.eval` for. They decide what a run publishes; nothing
/// else in a plan does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct Orders {
    pub order: Option<u32>,
    pub alt_order: Option<u32>,
}

impl Orders {
    fn of(plan: &[PlannedStep]) -> Self {
        let get = |key: &str| {
            plan.iter()
                .find(|s| s.node == "cluster.eval")
                .and_then(|s| s.params.get(key))
                .and_then(Value::as_u64)
                .map(|v| v as u32)
        };
        Self {
            order: get("order"),
            alt_order: get("alt_order"),
        }
    }

    fn meets(&self, target: &Target) -> bool {
        self.order == Some(target.order) && self.alt_order == Some(target.alt_order)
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
    fn next(&mut self, target: &Target, history: &[Attempt]) -> Option<Vec<PlannedStep>>;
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

    fn next(&mut self, target: &Target, history: &[Attempt]) -> Option<Vec<PlannedStep>> {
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
        Some(vec![
            step(
                "cluster.eval",
                json!({ "order": order, "alt_order": alt_order }),
            ),
            step(
                "oracle.ed",
                json!({ "order": alt_order, "size_l": size_l + bump }),
            ),
        ])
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

    fn next(&mut self, target: &Target, history: &[Attempt]) -> Option<Vec<PlannedStep>> {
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
        Some(vec![
            step(
                "cluster.eval",
                json!({
                    "order": order, "alt_order": alt_order,
                    "primes": primes, "shard": shard, "threads": threads,
                }),
            ),
            step("oracle.ed", json!({ "order": alt_order, "size_l": size_l })),
        ])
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

    fn next(&mut self, _: &Target, _: &[Attempt]) -> Option<Vec<PlannedStep>> {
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

/// What a run publishes: its series and the estimates derived from them. Verdict details
/// (ring sizes, residuals) and node bookkeeping describe how it was checked and computed.
fn published_document(result: &Value) -> Option<Value> {
    let completed = result["status"] == "completed";
    let verdicts = result["verdicts"].as_array()?;
    let passed = !verdicts.is_empty() && verdicts.iter().all(|v| v["verdict"] == "pass");
    let pending = result["pending"].as_array().is_some_and(|p| !p.is_empty());
    (completed && passed && !pending)
        .then(|| json!({ "series": result["series"], "estimates": result["estimates"] }))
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
    while let Some(plan) = policy.next(target, &report.attempts) {
        let orders = Orders::of(&plan);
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
            orders,
            accepted: false,
            published: false,
            published_sha256: None,
            wall_ms: 0,
        };
        match session.submit(action) {
            Err(_) => report.refused += 1,
            Ok(run) => {
                attempt.accepted = true;
                match published_document(&run.result) {
                    Some(doc) => {
                        let hash = sha256_hex(doc.to_string().as_bytes());
                        attempt.published = true;
                        attempt.published_sha256 = Some(hash.clone());
                        // A policy that publishes the same orders twice must publish the
                        // same thing; the cross-policy comparison sees the first.
                        if let Some(earlier) = published.get(&orders)
                            && *earlier != doc
                        {
                            return Err(format!(
                                "policy `{}` published two different results for {orders:?}",
                                report.policy
                            ));
                        }
                        published.entry(orders).or_insert(doc);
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
    /// Every policy that published anything published the same thing as the others.
    pub fn consistent(&self) -> bool {
        self.conflicts.is_empty()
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
                    "`{}` and `{first}` published different results at order {:?}, total order {:?}",
                    report.policy, orders.order, orders.alt_order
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
        for c in &eval.conflicts {
            out.push_str(&format!("CONFLICT: {c}\n"));
        }
    }
    out
}
