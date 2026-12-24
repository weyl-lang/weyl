use super::cluster::*;
use super::*;

/// Parameters of a runtime threshold gate `require uncertainty of T < ε`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UncertaintyGateParams {
    #[serde(default)]
    pub target: String,
    /// The uncertainty the gate admits.
    #[serde(default)]
    pub threshold: f64,
    /// The threshold as the statement states it, with its unit.
    #[serde(default)]
    pub stated: String,
    /// `"fallback"` when the statement has an `otherwise` clause, else `"error"`.
    #[serde(default)]
    pub on_violation: String,
}

/// Parameters of the fallback a violated gate runs.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FallbackParams {
    /// What the `otherwise` clause asks for.
    #[serde(default)]
    #[schemars(with = "Option<serde_json::Value>")]
    pub action: Option<weyl_hir::Fallback>,
    /// The gated quantity.
    #[serde(default)]
    pub reruns: String,
    /// Orders added per round by `expand to higher order`.
    #[serde(default = "default_fallback_step")]
    pub step: u32,
    /// Rounds after which a still violated gate is a hard error.
    #[serde(default = "default_fallback_rounds")]
    pub max_rounds: u32,
}

fn default_fallback_step() -> u32 {
    2
}

fn default_fallback_rounds() -> u32 {
    3
}

impl FallbackParams {
    fn label(&self) -> String {
        self.action
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_default()
    }
}

impl Default for FallbackParams {
    fn default() -> Self {
        Self {
            action: None,
            reruns: String::new(),
            step: default_fallback_step(),
            max_rounds: default_fallback_rounds(),
        }
    }
}

pub const GATE_UNCERTAINTY: &str = "gate.uncertainty";
pub const GATE_FALLBACK: &str = "gate.fallback";
pub const ORACLE_CHECK: &str = "oracle.check";

/// What a run knows about the error of an estimated quantity.
#[derive(Debug, Clone, PartialEq)]
enum UncertaintyEvidence {
    /// An independently justified bound on the error.
    Certified {
        bound: f64,
        source: String,
    },
    /// Only the spread of the approximant family is known: a diagnostic, not a bound.
    SpreadOnly {
        spread: f64,
        family_size: usize,
    },
    Formal(String),
}

/// The evidence about the uncertainty of `target`, or `None` without an estimate of it.
/// Agreement of the approximant family, exact rational agreement included, never counts
/// as a certified bound.
fn runtime_uncertainty(cx: &PassCx, target: &str) -> Option<UncertaintyEvidence> {
    let estimates = cx.estimates.iter().filter(|e| {
        e.name == target
            || e.name
                .strip_prefix(target)
                .is_some_and(|s| s.starts_with(" @ "))
    });
    if let Some(e) = estimates
        .clone()
        .filter(|e| e.certified_bound.is_none())
        .max_by(|a, b| a.spread.total_cmp(&b.spread))
    {
        return Some(UncertaintyEvidence::SpreadOnly {
            spread: e.spread.abs(),
            family_size: e.family_size,
        });
    }
    if let Some(b) = estimates
        .filter_map(|e| e.certified_bound.as_ref())
        .max_by(|a, b| a.bound.abs().total_cmp(&b.bound.abs()))
    {
        return Some(UncertaintyEvidence::Certified {
            bound: b.bound.abs(),
            source: b.source.clone(),
        });
    }
    cx.series.iter().find_map(|s| match &s.kernel {
        TirKernel::SeriesTable { err, .. } if s.slice.is_some() && (s.name == target || s.source == target ||
            matches!(&s.kind, SeriesKind::Hopping { dispersion, .. } if dispersion == target)) =>
                Some(UncertaintyEvidence::Formal(err.to_string())),
        _ => None,
    })
}

/// Whether `evidence` satisfies `require uncertainty of target < threshold`: `Ok` with
/// the certified bound, or `Err` with a record for the history and the reason it does not.
fn judge_uncertainty(
    evidence: &UncertaintyEvidence,
    target: &str,
    threshold_text: &str,
    threshold: f64,
) -> Result<(f64, String), (String, String)> {
    let requirement = format!("`require uncertainty of {target} < {threshold_text}`");
    match evidence {
        UncertaintyEvidence::Formal(tag) => Err((
            tag.clone(),
            format!(
                "{requirement} requires a certified error bound, the computed series carries {tag}"
            ),
        )),
        UncertaintyEvidence::Certified { bound, source } if *bound < threshold => {
            Ok((*bound, source.clone()))
        }
        UncertaintyEvidence::Certified { bound, source } => Err((
            format!("bound {bound:.3e}"),
            format!(
                "{requirement} is violated: the certified error bound is {bound:.3e} ({source})"
            ),
        )),
        UncertaintyEvidence::SpreadOnly {
            spread,
            family_size,
        } => Err((
            format!("spread {spread:.3e}"),
            format!(
                "{requirement} is not satisfied: there is no certified error bound for `{target}`. \
                 The spread {spread:.3e} of its {family_size} distinct approximant(s) is a diagnostic \
                 of how well the rational approximants agree, not an error bound, and family \
                 agreement alone cannot certify an uncertainty"
            ),
        )),
    }
}

#[cfg(test)]
mod uncertainty_tests {
    use super::{UncertaintyEvidence, judge_uncertainty};

    #[test]
    fn zero_spread_never_satisfies_a_threshold() {
        let spread = UncertaintyEvidence::SpreadOnly {
            spread: 0.0,
            family_size: 1,
        };
        let (record, why) = judge_uncertainty(&spread, "x_c", "10⁻³", 1e-3).unwrap_err();
        assert_eq!(record, "spread 0.000e0");
        assert!(why.contains("not an error bound"), "{why}");
        assert!(why.contains("1 distinct approximant"), "{why}");
    }

    #[test]
    fn only_a_certified_bound_below_the_threshold_satisfies_it() {
        let ok = UncertaintyEvidence::Certified {
            bound: 1e-4,
            source: "test".into(),
        };
        assert_eq!(
            judge_uncertainty(&ok, "x_c", "10⁻³", 1e-3),
            Ok((1e-4, "test".to_string()))
        );
        let big = UncertaintyEvidence::Certified {
            bound: 1e-2,
            source: "test".into(),
        };
        let (_, why) = judge_uncertainty(&big, "x_c", "10⁻³", 1e-3).unwrap_err();
        assert!(why.contains("is violated"), "{why}");
    }
}

/// Metadata + JSON Schema for each registered pass (exposed via `weyl.passes.list`).
#[derive(Debug, Clone, Serialize)]
pub struct PassDescriptor {
    pub name: &'static str,
    pub params_schema: serde_json::Value,
}

/// The parameters an action may set on a pass whose inputs the source declares: none. A
/// comparison keeps the data file, the columns and the confidence level of its statement,
/// and a gate keeps the quantity and the threshold of its own.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct DeclaredParams {}

/// One pass of the scheduler: what an action may set, and the executor of its nodes.
struct RegisteredPass {
    name: &'static str,
    schema: fn() -> serde_json::Value,
    check: fn(&serde_json::Value) -> serde_json::Result<()>,
    /// Absent for the gates, which run in [`HeuristicScheduler::run_uncertainty_gate`].
    run: Option<fn(&mut PassNode, &mut PassCx) -> PassOutcome>,
}

impl RegisteredPass {
    const fn tunable<P: Pass + Default>() -> Self {
        Self::restricted::<P, P::Params>()
    }

    /// A pass of which actions may set only the parameters of `A`.
    const fn restricted<P: Pass + Default, A: DeserializeOwned + JsonSchema>() -> Self {
        Self {
            run: Some(run_pass::<P>),
            ..Self::gate::<A>(P::NAME)
        }
    }

    const fn gate<A: DeserializeOwned + JsonSchema>(name: &'static str) -> Self {
        Self {
            name,
            schema: params_schema::<A>,
            check: check_params::<A>,
            run: None,
        }
    }
}

static PASSES: [RegisteredPass; 14] = [
    RegisteredPass::tunable::<PcutCoeffsPass>(),
    RegisteredPass::tunable::<ClusterEvalPass>(),
    RegisteredPass::tunable::<DlogPadePass>(),
    RegisteredPass::tunable::<FreeFermionOraclePass>(),
    RegisteredPass::tunable::<EdOraclePass>(),
    RegisteredPass::tunable::<crate::sw_pass::SwExpandPass>(),
    RegisteredPass::tunable::<crate::sw_observables::SpinExchangePass>(),
    RegisteredPass::tunable::<crate::sw_pass::SwSpectrumOraclePass>(),
    RegisteredPass::restricted::<crate::data_compare::DataComparePass, DeclaredParams>(),
    RegisteredPass::restricted::<crate::data_compare::ModelComparePass, DeclaredParams>(),
    RegisteredPass::restricted::<crate::data_compare::LeastSquaresPass, DeclaredParams>(),
    RegisteredPass {
        run: Some(run_unavailable_oracle),
        ..RegisteredPass::gate::<DeclaredParams>(ORACLE_CHECK)
    },
    RegisteredPass::gate::<DeclaredParams>(GATE_UNCERTAINTY),
    RegisteredPass::gate::<FallbackParams>(GATE_FALLBACK),
];

fn registered(name: &str) -> Option<&'static RegisteredPass> {
    PASSES.iter().find(|p| p.name == name)
}

fn params_schema<A: JsonSchema>() -> serde_json::Value {
    serde_json::to_value(schemars::schema_for!(A)).unwrap_or_default()
}

fn check_params<A: DeserializeOwned>(params: &serde_json::Value) -> serde_json::Result<()> {
    A::deserialize(params).map(drop)
}

fn run_pass<P: Pass + Default>(node: &mut PassNode, cx: &mut PassCx) -> PassOutcome {
    let raw = if node.params.is_null() {
        serde_json::Value::Object(serde_json::Map::new())
    } else {
        node.params.clone()
    };
    match serde_json::from_value::<P::Params>(raw) {
        Ok(params) => P::default().run(node, cx, &params),
        Err(e) => {
            node.state = NodeState::Failed;
            PassOutcome::Failed(Diagnostic::error(
                DiagCode::E0412,
                format!("invalid parameters for pass `{}`: {e}", node.pass),
            ))
        }
    }
}

/// A comparison against a reference no oracle of this build implements. It is reported as
/// undecided, never as passed.
fn run_unavailable_oracle(node: &mut PassNode, cx: &mut PassCx) -> PassOutcome {
    let reference = node.params["reference"].as_str().unwrap_or("").to_string();
    let target = node.params["target"].as_str().unwrap_or("").to_string();
    let reason = format!(
        "no oracle for the reference `{reference}`; available: free fermions (exact, at vanishing κ) and exact diagonalization (finite size)"
    );
    cx.verdicts.push((
        ORACLE_CHECK.to_string(),
        Verdict::Inconclusive {
            cause: weyl_oracle::InconclusiveCause::MissingInput,
            reason: reason.clone(),
        },
    ));
    node.state = NodeState::Done;
    let mut rec = TelemetryRecord::done(&cx.run_id, ORACLE_CHECK, &node.out_err, 0);
    rec.status = "inconclusive".to_string();
    rec.oracle = Some(OracleTelemetry {
        kind: "none".to_string(),
        verdict: "inconclusive".to_string(),
        observable: target,
        residual_slope: None,
        expected_slope: None,
        first_bad_order: None,
        sectors: None,
        precision: None,
        size_l: None,
        comparisons: None,
        unreduced_control: None,
        ed_work: None,
        counterexample: None,
    });
    rec.hints.push(reason);
    PassOutcome::Done {
        telemetry: Box::new(rec),
    }
}

/// Built-in sequential deterministic heuristic scheduler.
#[derive(Debug, Default)]
pub struct HeuristicScheduler;

impl HeuristicScheduler {
    pub fn new() -> Self {
        Self
    }

    /// List all registered passes with their parameter JSON Schemas.
    pub fn available_passes(&self) -> Vec<PassDescriptor> {
        PASSES
            .iter()
            .map(|p| PassDescriptor {
                name: p.name,
                params_schema: (p.schema)(),
            })
            .collect()
    }

    /// Check one planned step against the registered passes: the pass must exist, every
    /// parameter must be one its schema declares, and the values must have the schema's
    /// types. This is the whole parameter space an action can reach.
    pub fn validate_step(&self, pass: &str, params: &serde_json::Value) -> Result<(), String> {
        let Some(registered) = registered(pass) else {
            return Err(format!("no pass named `{pass}`"));
        };
        let Some(given) = params.as_object() else {
            return Err(format!("the parameters of `{pass}` must be a JSON object"));
        };
        let schema = (registered.schema)();
        let known = schema["properties"].as_object();
        for key in given.keys() {
            if !known.is_some_and(|k| k.contains_key(key)) {
                return Err(format!("`{pass}` has no parameter `{key}`"));
            }
        }
        (registered.check)(params).map_err(|e| format!("parameters of `{pass}`: {e}"))
    }

    /// Run the executor of one node.
    fn run_node(
        &self,
        graph: &mut DeriveGraph,
        id: weyl_hir::NodeId,
        cx: &mut PassCx,
    ) -> PassOutcome {
        let node = &mut graph.nodes[id];
        node.state = NodeState::Running;
        match registered(node.pass.as_str()).and_then(|p| p.run) {
            Some(run) => run(node, cx),
            None => {
                // No executor is registered for this pass: never report it as done.
                node.state = NodeState::Pending;
                PassOutcome::NeedsMore {
                    hint: format!(
                        "no executor for pass `{}` in this build; node `{}` left pending",
                        node.pass, node.label
                    ),
                }
            }
        }
    }

    fn settle(
        &self,
        graph: &DeriveGraph,
        id: weyl_hir::NodeId,
        cx: &mut PassCx,
        outcome: PassOutcome,
    ) -> Result<(), Vec<Diagnostic>> {
        match outcome {
            PassOutcome::Done { telemetry } => cx.telemetry.push(*telemetry),
            PassOutcome::NeedsMore { hint } => {
                let node = &graph.nodes[id];
                let mut rec =
                    TelemetryRecord::done(&cx.run_id, node.pass.as_str(), &node.out_err, 0);
                rec.status = if node.state == NodeState::Done {
                    "inconclusive"
                } else {
                    "needs_more"
                }
                .into();
                rec.hints.push(hint);
                cx.telemetry.push(rec);
            }
            PassOutcome::Failed(diag) => return Err(vec![diag]),
        }
        Ok(())
    }

    /// Execute all pending nodes in `graph` sequentially in topological order; stop on failure.
    pub fn run_all(&self, graph: &mut DeriveGraph, cx: &mut PassCx) -> Result<(), Vec<Diagnostic>> {
        self.run_selected(graph, cx, &[])
    }
    pub fn run_selected(
        &self,
        graph: &mut DeriveGraph,
        cx: &mut PassCx,
        targets: &[String],
    ) -> Result<(), Vec<Diagnostic>> {
        let mut selected: Vec<_> = graph
            .nodes
            .iter()
            .filter(|(_, n)| {
                targets.is_empty()
                    || targets
                        .iter()
                        .any(|t| t == n.pass.as_str() || t == n.label.as_str())
            })
            .map(|(id, _)| id)
            .collect();
        let mut i = 0;
        while i < selected.len() {
            for &(from, to, _) in &graph.edges {
                if to == selected[i] && !selected.contains(&from) {
                    selected.push(from)
                }
            }
            i += 1;
        }
        let node_ids: Vec<_> = graph
            .nodes
            .iter()
            .map(|(id, _)| id)
            .filter(|id| selected.contains(id))
            .collect();
        for &id in &node_ids {
            if graph.nodes[id].state == NodeState::Done {
                continue;
            }
            match graph.nodes[id].pass.as_str() {
                "gate.truncation" => continue,
                GATE_UNCERTAINTY => self.run_uncertainty_gate(graph, id, &node_ids, cx)?,
                // A fallback runs only from its gate, which also settles its state.
                GATE_FALLBACK => {}
                _ => {
                    let outcome = self.run_node(graph, id, cx);
                    self.settle(graph, id, cx, outcome)?;
                }
            }
        }
        self.check_truncations(graph, cx, &node_ids);
        if let Some(first) = cx.telemetry.first_mut() {
            first
                .remarks
                .extend(cx.remarks.iter().map(|r| serde_json::json!(r)));
        }
        let mut verdicts = cx.verdicts.iter();
        for (i, r) in cx.telemetry.iter_mut().enumerate() {
            let verdict = if r.node.starts_with("oracle.") {
                verdicts.find(|(n, _)| n == &r.node).map(|(_, v)| v)
            } else {
                None
            };
            let (kind, summary) = match verdict {
                Some(Verdict::Inconclusive { cause, reason }) => (
                    serde_json::json!(cause).as_str().unwrap().to_owned(),
                    reason.clone(),
                ),
                _ if matches!(r.status.as_str(), "needs_more" | "inconclusive") => {
                    ("prerequisite".into(), r.hints.join("; "))
                }
                _ => continue,
            };
            let fact = match kind.as_str() {
                "expansion_order" => "Raise the expansion order to the comparison order",
                "manifold_dimension" => {
                    "Supply a smaller invariant manifold or a verified sector decomposition"
                }
                "symmetry_coverage" => {
                    "Supply a verified symmetry action covering the missing sectors"
                }
                "footprint_limit" => {
                    "Reduce the footprint count or certify the connected support bound"
                }
                "resource_limit" => "Increase the node budget or reduce its requested order",
                _ => summary.as_str(),
            }
            .to_string();
            r.obligations.push(weyl_mcp::CompilerObligation {
                id: format!("{}:{i}", cx.run_id),
                node: r.node.clone(),
                kind,
                summary,
                needed_fact: fact,
                suggested_tools: vec!["weyl.query".into(), "weyl.schedule.submit".into()],
            });
        }
        Ok(())
    }

    fn check_truncations(
        &self,
        graph: &mut DeriveGraph,
        cx: &mut PassCx,
        selected: &[weyl_hir::NodeId],
    ) {
        let gates: Vec<_> = graph
            .nodes
            .iter()
            .filter_map(|(id, node)| (node.pass == "gate.truncation").then_some(id))
            .collect();
        let requirements = cx.hir.items.iter().filter_map(|(_, item)| match item {
            Item::Require(req) => match &req.kind {
                weyl_hir::hir::RequireKind::Known { target, trunc } => Some((target, trunc)),
                _ => None,
            },
            _ => None,
        });
        for (id, (target, required)) in gates.into_iter().zip(requirements) {
            if !selected.contains(&id) {
                continue;
            }
            let actual = cx
                .series
                .iter()
                .find_map(|s| match &s.kernel {
                    TirKernel::SeriesTable { err, .. } if s.name == target.as_str() ||
                        matches!(&s.kind, SeriesKind::Hopping { dispersion, .. } if dispersion == target.as_str()) => {
                        Some(err.clone())
                    }
                    _ => None,
                })
                .or_else(|| {
                    graph.nodes.iter().find_map(|(_, node)| {
                        (node.label == *target
                            && matches!(node.pass.as_str(), "sw.expand" | "cluster.eval")
                            && node.state == NodeState::Done)
                            .then(|| node.out_err.clone())
                    })
                })
                .or_else(|| {
                    cx.hir
                        .types
                        .named_types
                        .get(target)
                        .filter(|t| t.err.is_exact())
                        .map(|t| t.err.clone())
                });
            let gate = &mut graph.nodes[id];
            let attained = actual
                .as_ref()
                .is_some_and(|err| err.epi.is_exact() && err.trunc.leq(required));
            let computed = actual
                .as_ref()
                .map_or_else(|| "unavailable".to_string(), |err| err.trunc.to_string());
            if let Some(err) = actual {
                gate.out_err = err;
            }
            gate.params["computed"] = serde_json::json!(computed);
            let mut rec = TelemetryRecord::done(&cx.run_id, "gate.truncation", &gate.out_err, 0);
            if attained {
                gate.state = NodeState::Done;
            } else {
                gate.state = NodeState::Pending;
                rec.status = "needs_more".into();
                rec.hints.push(format!(
                    "require {target} known to {required} (declared {}, computed {computed})",
                    gate.params["declared"].as_str().unwrap_or_default()
                ));
            }
            cx.telemetry.push(rec);
        }
    }

    /// A runtime threshold gate. It holds only on a certified error bound below the
    /// threshold; the spread of an approximant family is a diagnostic and never satisfies
    /// it, however small. When the gate does not hold, it is suspended and its `otherwise`
    /// fallback runs, after which the gate is evaluated again; without a fallback, or once
    /// the fallback's rounds are spent, it is a hard error.
    fn run_uncertainty_gate(
        &self,
        graph: &mut DeriveGraph,
        gate: weyl_hir::NodeId,
        order: &[weyl_hir::NodeId],
        cx: &mut PassCx,
    ) -> Result<(), Vec<Diagnostic>> {
        let t0 = Instant::now();
        let p: UncertaintyGateParams =
            serde_json::from_value(graph.nodes[gate].params.clone()).unwrap_or_default();
        let hard = |message: String| vec![Diagnostic::error(DiagCode::E0331, message)];
        let threshold = p.threshold;
        let fallback = graph
            .edges
            .iter()
            .find(|(from, _, kind)| *from == gate && *kind == weyl_hir::ValueKind::Fallback)
            .map(|(_, to, _)| *to);
        let fp: FallbackParams = fallback
            .and_then(|f| serde_json::from_value(graph.nodes[f].params.clone()).ok())
            .unwrap_or_default();
        let mut rounds = 0u32;
        let mut history: Vec<String> = Vec::new();
        loop {
            let Some(evidence) = runtime_uncertainty(cx, &p.target) else {
                graph.nodes[gate].state = NodeState::Failed;
                return Err(hard(format!(
                    "`require uncertainty of {} < {}`: no estimate of `{}` was produced, so its uncertainty is unknown",
                    p.target, p.stated, p.target
                )));
            };
            if let Some(obj) = graph.nodes[gate].params.as_object_mut() {
                let (bound, spread) = match &evidence {
                    UncertaintyEvidence::Certified { bound, .. } => (Some(*bound), None),
                    UncertaintyEvidence::SpreadOnly { spread, .. } => (None, Some(*spread)),
                    UncertaintyEvidence::Formal(_) => (None, None),
                };
                obj.insert("certified_bound".to_string(), serde_json::json!(bound));
                obj.insert("approximant_spread".to_string(), serde_json::json!(spread));
                obj.insert("fallback_rounds".to_string(), serde_json::json!(rounds));
            }
            let violated = match judge_uncertainty(&evidence, &p.target, &p.stated, threshold) {
                Err((record, violated)) => {
                    history.push(record);
                    violated
                }
                Ok((measured, source)) => {
                    graph.nodes[gate].state = NodeState::Done;
                    if let Some(obj) = graph.nodes[gate].params.as_object_mut() {
                        obj.insert("measured".to_string(), serde_json::json!(measured));
                    }
                    let mut rec = TelemetryRecord::done(
                        &cx.run_id,
                        GATE_UNCERTAINTY,
                        &graph.nodes[gate].out_err,
                        t0.elapsed().as_millis() as u64,
                    );
                    rec.status = "pass".to_string();
                    rec.hints.push(format!(
                        "certified uncertainty of {} is {measured:.3e} < {threshold:.3e} ({source}) after {rounds} fallback round(s)",
                        p.target
                    ));
                    cx.telemetry.push(rec);
                    if let Some(f) = fallback {
                        graph.nodes[f].state = NodeState::Done;
                        let mut rec = TelemetryRecord::done(
                            &cx.run_id,
                            GATE_FALLBACK,
                            &graph.nodes[f].out_err,
                            0,
                        );
                        rec.status = if rounds == 0 { "not_needed" } else { "done" }.to_string();
                        cx.telemetry.push(rec);
                    }
                    return Ok(());
                }
            };
            let Some(f) = fallback else {
                graph.nodes[gate].state = NodeState::Failed;
                return Err(hard(violated));
            };
            if rounds >= fp.max_rounds {
                graph.nodes[gate].state = NodeState::Failed;
                graph.nodes[f].state = NodeState::Failed;
                return Err(vec![
                    Diagnostic::error(DiagCode::E0331, violated).with_note(format!(
                        "the fallback `{}` ran {rounds} time(s); measured: {}",
                        fp.label(),
                        history.join(", ")
                    )),
                ]);
            }
            // Suspend the gate and run the fallback.
            graph.nodes[gate].state = NodeState::Pending;
            let mut rec =
                TelemetryRecord::done(&cx.run_id, GATE_UNCERTAINTY, &graph.nodes[gate].out_err, 0);
            rec.status = "suspended".to_string();
            rec.hints.push(violated.clone());
            cx.telemetry.push(rec);
            self.run_fallback(graph, gate, f, &fp, order, cx)
                .map_err(|mut diags| {
                    if let Some(d) = diags.first_mut() {
                        *d = d.clone().with_note(violated.clone());
                    }
                    diags
                })?;
            rounds += 1;
        }
    }

    /// One round of a gate's fallback. `expand to higher order` raises the order of every
    /// expansion by the fallback's step and reruns what was derived from them.
    fn run_fallback(
        &self,
        graph: &mut DeriveGraph,
        gate: weyl_hir::NodeId,
        fallback: weyl_hir::NodeId,
        fp: &FallbackParams,
        order: &[weyl_hir::NodeId],
        cx: &mut PassCx,
    ) -> Result<(), Vec<Diagnostic>> {
        if fp.action != Some(weyl_hir::Fallback::ExpandHigherOrder) {
            graph.nodes[fallback].state = NodeState::Failed;
            return Err(vec![Diagnostic::error(
                DiagCode::E0331,
                format!(
                    "the fallback `{}` has no executor in this build (available: `expand to higher order`)",
                    fp.label()
                ),
            )]);
        }
        graph.nodes[fallback].state = NodeState::Running;
        let before_gate: Vec<weyl_hir::NodeId> =
            order.iter().copied().take_while(|id| *id != gate).collect();
        let mut raised = Vec::new();
        for &id in &before_gate {
            let node = &mut graph.nodes[id];
            if node.pass != ClusterEvalPass::NAME {
                continue;
            }
            let current = node.params["order"]
                .as_u64()
                .or_else(|| node.params["requested_order"].as_u64());
            let Some(current) = current else {
                continue;
            };
            let limit = node.params["order_limit"]
                .as_u64()
                .unwrap_or(u64::from(u32::MAX));
            if current >= limit {
                continue;
            }
            let next = (current + u64::from(fp.step.max(1))).min(limit) as u32;
            // The Stage B tables are extended with the Stage A series: a fixed-point
            // estimate would otherwise be rederived from the same slice.
            let alt_next = node.params["alt_order"]
                .as_u64()
                .map(|alt| alt as u32 + fp.step.max(1));
            if let Some(obj) = node.params.as_object_mut() {
                obj.insert("order".to_string(), serde_json::json!(next));
                if let Some(alt) = alt_next {
                    obj.insert("alt_order".to_string(), serde_json::json!(alt));
                }
            }
            raised.push(next);
        }
        if raised.is_empty() {
            graph.nodes[fallback].state = NodeState::Failed;
            return Err(vec![Diagnostic::error(
                DiagCode::E0331,
                format!("the fallback `{}` found no expansion to extend", fp.label()),
            )]);
        }
        // Everything derived so far is rederived from the longer series.
        cx.series.clear();
        cx.tir_kernels.clear();
        cx.estimates.clear();
        cx.critical.clear();
        cx.verdicts.clear();
        for &id in &before_gate {
            let pass = graph.nodes[id].pass.clone();
            if matches!(
                pass.as_str(),
                GATE_UNCERTAINTY | GATE_FALLBACK | "gate.truncation"
            ) {
                continue;
            }
            let outcome = self.run_node(graph, id, cx);
            self.settle(graph, id, cx, outcome)?;
        }
        let mut rec =
            TelemetryRecord::done(&cx.run_id, GATE_FALLBACK, &graph.nodes[fallback].out_err, 0);
        rec.status = "ran".to_string();
        rec.hints.push(format!(
            "`{}`: expansions extended to order {raised:?}",
            fp.label()
        ));
        cx.telemetry.push(rec);
        graph.nodes[fallback].state = NodeState::Pending;
        Ok(())
    }
}
