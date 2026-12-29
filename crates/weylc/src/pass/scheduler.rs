use super::cluster::*;
use super::*;
use weyl_hir::NodeId;

/// The passes append results to shared output tables. Track their producers so a
/// fallback can replace just the invalidated rows, even for tables whose rows
/// have no source label (e.g. kernels or verdicts from two uses of one oracle).
/// Telemetry is a history of attempts and caches are reusable across rounds.
macro_rules! publications {
    ($($field:ident),+ $(,)?) => {
        #[derive(Default, Debug)]
        pub(crate) struct Publications {
            // Input parameters before executors append reports or overwrite
            // requested orders with reached orders.
            expansion_inputs: BTreeMap<NodeId, serde_json::Value>,
            $($field: Vec<Option<NodeId>>,)+
        }

        impl PassCx {
            fn mark_outputs(&mut self, owner: Option<NodeId>) {
                $(self.publications.$field.resize(self.$field.len(), owner);)+
            }

            fn invalidate_outputs(&mut self, stale: &BTreeSet<NodeId>) {
                // A fallback changed the plan. Do not reuse the original snapshot.
                self.publications.expansion_inputs.clear();
                $({
                    let owners = &mut self.publications.$field;
                    let keep = |owner: &Option<NodeId>| !owner.is_some_and(|id| stale.contains(&id));
                    let mut rows = owners.iter();
                    self.$field.retain(|_| rows.next().is_none_or(keep));
                    owners.retain(keep);
                })+
            }
        }
    };
}

publications!(
    series,
    tir_kernels,
    effective,
    estimates,
    critical,
    verdicts,
    spectral_errors,
    data_comparisons,
    inferences,
    model_comparisons,
);

impl PassCx {
    fn prepare_expansions(
        &mut self,
        graph: &mut DeriveGraph,
        selected: &BTreeSet<NodeId>,
        previous: Option<&crate::driver::PipelineReport>,
    ) {
        self.derived_expansions = graph
            .edges
            .iter()
            .filter_map(|&(_, to, kind)| {
                let node = &graph.nodes[to];
                (kind == weyl_hir::ValueKind::EffectiveOp
                    && matches!(
                        node.pass.as_str(),
                        "sw.expand" | "pcut.operator" | "cluster.eval"
                    ))
                .then(|| node.label.clone())
            })
            .collect();

        // The output tables form a single snapshot. A partial match could
        // leak an unrelated result or reuse a dependent of a stale producer.
        let inputs = &mut self.publications.expansion_inputs;
        *inputs = selected
            .iter()
            .filter_map(|&id| {
                let node = &graph.nodes[id];
                matches!(
                    node.pass.as_str(),
                    "pcut.coeffs"
                        | "cluster.eval"
                        | "sw.expand"
                        | "pcut.operator"
                        | "series.combine"
                )
                .then(|| (id, node.params.clone()))
            })
            .collect();
        let Some(last) = previous else { return };
        if inputs.is_empty()
            || *inputs != last.publications.expansion_inputs
            || inputs
                .keys()
                .any(|&id| last.graph.nodes[id].state != NodeState::Done)
        {
            return;
        }
        for &id in inputs.keys() {
            graph.nodes[id] = last.graph.nodes[id].clone();
        }
        self.series.clone_from(&last.series);
        for series in &mut self.series {
            series.coefficient_coverage.clear();
        }
        self.tir_kernels.clone_from(&last.tir_kernels);
        self.effective.clone_from(&last.effective);
        self.spin_manifolds.clone_from(&last.spin_manifolds);
        self.spin_exchange.clone_from(&last.spin_exchange);
        self.sw_clusters.clone_from(&last.sw_clusters);
        self.publications
            .series
            .clone_from(&last.publications.series);
        self.publications
            .tir_kernels
            .clone_from(&last.publications.tir_kernels);
        self.publications
            .effective
            .clone_from(&last.publications.effective);
    }

    pub(crate) fn remove_operator(&mut self, name: &str) {
        // Direct executor calls can replace an existing operator too. Keep
        // the row ownership aligned for later scheduler invalidations.
        fn retain_owned<T>(
            rows: &mut Vec<T>,
            owners: &mut Vec<Option<NodeId>>,
            keep: impl Fn(&T) -> bool,
        ) {
            let mut i = 0;
            let mut kept = 0;
            rows.retain(|row| {
                let retained = keep(row);
                if retained && i < owners.len() {
                    owners[kept] = owners[i];
                    kept += 1;
                }
                i += 1;
                retained
            });
            owners.truncate(kept);
        }
        retain_owned(&mut self.effective, &mut self.publications.effective, |e| {
            e.name() != name
        });
        retain_owned(
            &mut self.tir_kernels,
            &mut self.publications.tir_kernels,
            |k| !matches!(k, TirKernel::OperatorSeries { operator, .. } if operator.source == name),
        );
    }
}

/// Include the transitive inputs, preserving the topological order when the
/// caller subsequently filters the graph's nodes.
fn dependencies(graph: &DeriveGraph, roots: impl IntoIterator<Item = NodeId>) -> BTreeSet<NodeId> {
    let mut selected = BTreeSet::new();
    let mut stack: Vec<_> = roots.into_iter().collect();
    while let Some(id) = stack.pop() {
        if selected.insert(id) {
            stack.extend(
                graph
                    .edges
                    .iter()
                    .filter_map(|&(from, to, _)| (to == id).then_some(from)),
            );
        }
    }
    selected
}

/// Both the source truncation and any tighter plan limit are hard ceilings.
fn raise_order(node: &mut PassNode, hir: &HirModule, step: u32) -> bool {
    let sw = matches!(node.pass.as_str(), "sw.expand" | "pcut.operator");
    if !sw && node.pass != ClusterEvalPass::NAME {
        return false;
    }
    let Some(exp) = hir.items.iter().find_map(|(_, item)| match item {
        Item::Expand(e) if e.name == node.label => Some(e),
        _ => None,
    }) else {
        return false;
    };
    let mut limit = node.params["order_limit"].as_u64().unwrap_or(u64::MAX);
    if sw && let Some(model) = hir.operator_model(&node.label) {
        limit = limit.min(u64::from(*model.order()));
    }
    let mut changed = false;
    for (key, trunc) in [
        ("order", Some(&exp.primary_trunc)),
        ("alt_order", exp.alt_trunc.as_ref()),
    ] {
        let Some(max) = trunc
            .and_then(Trunc::total_order)
            .and_then(|n| n.checked_sub(1))
        else {
            continue;
        };
        let Some(current) = node.params[key].as_u64().or_else(|| {
            (key == "order")
                .then(|| node.params["requested_order"].as_u64())
                .flatten()
        }) else {
            continue;
        };
        let next = current
            .saturating_add(u64::from(step.max(1)))
            .min(limit)
            .min(u64::from(max));
        if next > current {
            node.params[key] = next.into();
            changed = true;
        }
    }
    if sw && changed {
        // A lattice plan is a replay certificate for precisely one order.
        if let Some(params) = node.params.as_object_mut() {
            params.remove("clusters");
        }
    }
    changed
}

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
    /// Unbounded model idealizations (omitted interactions or boson truncations) leave
    /// total uncertainty unbounded even if the idealized model carries a certificate.
    UnboundedIdealization {
        omissions: Vec<String>,
        idealized_bound: Option<(f64, String)>,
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
    let estimates: Vec<&crate::pass::Estimate> = cx
        .estimates
        .iter()
        .filter(|e| {
            e.name == target
                || e.name
                    .strip_prefix(target)
                    .is_some_and(|s| s.starts_with(" @ "))
        })
        .collect();
    let mut idealizations = cx.hir.idealizations_of(target);
    for e in &estimates {
        for source in &e.err.epi.sources {
            if source.idealizes_model() && !idealizations.contains(source) {
                idealizations.push(source.clone());
            }
        }
    }
    if let Some(e) = estimates
        .iter()
        .copied()
        .filter(|e| e.certified_bound.is_none())
        .max_by(|a, b| a.spread.total_cmp(&b.spread))
    {
        if !idealizations.is_empty() {
            return Some(UncertaintyEvidence::UnboundedIdealization {
                omissions: idealizations
                    .iter()
                    .map(|s| s.budget_entry().detail)
                    .collect(),
                idealized_bound: None,
            });
        }
        return Some(UncertaintyEvidence::SpreadOnly {
            spread: e.spread.abs(),
            family_size: e.family_size,
        });
    }
    if let Some(b) = estimates
        .iter()
        .filter_map(|e| e.certified_bound.as_ref())
        .max_by(|a, b| a.bound.abs().total_cmp(&b.bound.abs()))
    {
        if !idealizations.is_empty() {
            return Some(UncertaintyEvidence::UnboundedIdealization {
                omissions: idealizations
                    .iter()
                    .map(|s| s.budget_entry().detail)
                    .collect(),
                idealized_bound: Some((b.bound.abs(), b.source.clone())),
            });
        }
        return Some(UncertaintyEvidence::Certified {
            bound: b.bound.abs(),
            source: b.source.clone(),
        });
    }
    cx.series.iter().find_map(|s| match &s.kernel {
        TirKernel::SeriesTable { err, .. } if s.slice.is_some() && (s.name == target || s.source == target ||
            matches!(&s.kind, SeriesKind::Hopping { dispersion, .. } | SeriesKind::MatrixHopping { dispersion, .. } if dispersion == target)) =>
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
        UncertaintyEvidence::UnboundedIdealization {
            omissions,
            idealized_bound,
        } => {
            let detail = omissions.join("; ");
            let note = idealized_bound
                .as_ref()
                .map(|(bound, source)| {
                    format!(
                        " (the certificate {bound:.3e} from {source} bounds only the idealized model)"
                    )
                })
                .unwrap_or_default();
            Err((
                format!("unbounded model idealization ({detail})"),
                format!(
                    "{requirement} is not satisfied: `{target}` is subject to unbounded model \
                     idealization(s) ({detail}){note}"
                ),
            ))
        }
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

static PASSES: [RegisteredPass; 18] = [
    RegisteredPass::tunable::<PcutCoeffsPass>(),
    RegisteredPass::tunable::<ClusterEvalPass>(),
    RegisteredPass::restricted::<combine::CombinePass, DeclaredParams>(),
    RegisteredPass::tunable::<DlogPadePass>(),
    RegisteredPass::tunable::<FreeFermionOraclePass>(),
    RegisteredPass::tunable::<EdOraclePass>(),
    RegisteredPass::tunable::<crate::sw_pass::SwExpandPass>(),
    RegisteredPass::tunable::<crate::sw_pass::PcutOperatorPass>(),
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
    RegisteredPass::tunable::<double::Expand>(),
    RegisteredPass::tunable::<double::Compare>(),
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
        // Nested models were elaborated from the full, declared operator.
        // A cheaper schedule must not publish that snapshot when its producer
        // only ran to a lower order or stopped on a resource limit.
        let nested = matches!(
            graph.nodes[id].pass.as_str(),
            "sw.expand" | "pcut.operator" | "cluster.eval"
        );
        for &(from, to, kind) in &graph.edges {
            if to != id || kind != weyl_hir::ValueKind::EffectiveOp || !nested {
                continue;
            }
            let source = &graph.nodes[from];
            // A third expansion may already inherit a tighter limit from
            // the first. Use the order of the elaborated operator itself.
            let Some(model) = cx.hir.operator_model(&source.label) else {
                continue;
            };
            let required = *model.order();
            // Inherited errors may be a box with no single total order. A
            // microscopic pCUT publishes tables and records its reached order
            // on the node. SW and nested pCUT publish the operator itself.
            let complete = if source.pass == "cluster.eval" {
                source.params["reached_order"]
                    .as_u64()
                    .is_some_and(|n| n >= u64::from(required))
            } else {
                cx.effective
                    .iter()
                    .any(|op| op.name() == &source.label && *op.order() >= required)
            };
            if source.state != NodeState::Done || !complete {
                let hint = format!(
                    "`{}` requires the declared operator `{}` through order {required}; upstream state {:?}, remainder {}",
                    graph.nodes[id].label, source.label, source.state, source.out_err.trunc
                );
                graph.nodes[id].state = NodeState::Pending;
                return PassOutcome::NeedsMore { hint };
            }
        }
        let node = &mut graph.nodes[id];
        node.state = NodeState::Running;
        let outcome = match registered(node.pass.as_str()).and_then(|p| p.run) {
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
        };
        cx.mark_outputs(Some(id));
        outcome
    }

    /// Associate a verdict with its attempt before a fallback can replace it.
    fn record_attempt(cx: &mut PassCx, id: NodeId, mut record: TelemetryRecord) {
        let i = cx.telemetry.len();
        record.graph_node = Some(id.into_raw());
        cx.telemetry.push(record);
        let r = &mut cx.telemetry[i];
        let verdict = match cx.publications.verdicts.last() {
            Some(Some(owner)) if *owner == id => cx.verdicts.last().map(|(_, v)| v),
            _ => None,
        };
        let (kind, summary) = match verdict {
            Some(Verdict::Inconclusive { cause, reason }) => (
                serde_json::json!(cause).as_str().unwrap().to_owned(),
                reason.clone(),
            ),
            _ if matches!(r.status.as_str(), "needs_more" | "inconclusive") => {
                ("prerequisite".into(), r.hints.join("; "))
            }
            _ => return,
        };
        let fact = match kind.as_str() {
            "expansion_order" => "Raise the expansion order to the comparison order",
            "manifold_dimension" => {
                "Supply a smaller invariant manifold or a verified sector decomposition"
            }
            "symmetry_coverage" => "Supply a verified symmetry action covering the missing sectors",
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

    fn settle(
        &self,
        graph: &DeriveGraph,
        id: weyl_hir::NodeId,
        cx: &mut PassCx,
        outcome: PassOutcome,
    ) -> Result<(), Vec<Diagnostic>> {
        let mut record = match outcome {
            PassOutcome::Done { telemetry } => *telemetry,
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
                rec
            }
            PassOutcome::Failed(diag) => return Err(vec![diag]),
        };
        let node = &graph.nodes[id];
        // Snapshot each request before a fallback can change this graph node.
        // A stopped SW executor writes the reached order into "order".
        let params = &node.params;
        record.expansion_scope = match node.pass.as_str() {
            "sw.expand" | "pcut.operator" => Some(serde_json::json!({
                "order": params.get("requested_order").unwrap_or(&params["order"]),
            })),
            "cluster.eval" => Some(serde_json::json!({
                "order": params.get("requested_order").unwrap_or(&params["order"]),
                "alt_order": params["alt_order"],
                "order_limit": params["order_limit"],
                "integer_values": params["integer_values"],
            })),
            "pcut.coeffs" => Some(serde_json::json!({"max_order": params["max_order"]})),
            _ => None,
        };
        // An explicit order remains the obligation even if the expansion fell short.
        if node.pass == "oracle.sw_spectrum"
            && node.params["order"].is_null()
            && let Some(target) = node.params["target"].as_str()
        {
            record.inferred_order = cx
                .effective
                .iter()
                .find(|e| e.name().as_str() == target)
                .map(|e| *e.order());
        }
        Self::record_attempt(cx, id, record);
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
        self.run_reusing(graph, cx, targets, None)
    }

    pub(crate) fn run_reusing(
        &self,
        graph: &mut DeriveGraph,
        cx: &mut PassCx,
        targets: &[String],
        previous: Option<&crate::driver::PipelineReport>,
    ) -> Result<(), Vec<Diagnostic>> {
        cx.mark_outputs(None);
        let roots = graph
            .nodes
            .iter()
            .filter(|(_, n)| {
                targets.is_empty()
                    || targets
                        .iter()
                        .any(|t| t == n.pass.as_str() || t == n.label.as_str())
            })
            .map(|(id, _)| id);
        let selected = dependencies(graph, roots);
        let reuse = !targets.is_empty()
            && targets
                .iter()
                .all(|t| t.starts_with("oracle.") || t.starts_with("compare_"));
        for &key in &selected {
            let node = &mut graph.nodes[key];
            if matches!(
                node.pass.as_str(),
                "cluster.eval" | "sw.expand" | "pcut.operator"
            ) && let Some(start) = cx.hir.items.iter().find_map(|(_, item)| match item {
                Item::Expand(e) if e.name == node.label => e.start_order,
                _ => None,
            }) {
                node.params["order"] = start
                    .min(
                        node.params["order_limit"]
                            .as_u64()
                            .unwrap_or(u32::MAX as u64) as u32,
                    )
                    .into();
            }
        }
        cx.prepare_expansions(graph, &selected, previous.filter(|_| reuse));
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
        self.refine_data(graph, cx, &node_ids)?;
        self.check_truncations(graph, cx, &node_ids);
        if let Some(first) = cx.telemetry.first_mut() {
            first
                .remarks
                .extend(cx.remarks.iter().map(|r| serde_json::json!(r)));
        }
        Ok(())
    }

    fn refine_data(
        &self,
        graph: &mut DeriveGraph,
        cx: &mut PassCx,
        order: &[NodeId],
    ) -> Result<(), Vec<Diagnostic>> {
        use crate::budget::{Action, Idealizations, next_steps};
        let enabled: BTreeSet<_> = cx
            .hir
            .items
            .iter()
            .filter_map(|(_, item)| match item {
                Item::Expand(e) if e.start_order.is_some() => Some(e.name.clone()),
                _ => None,
            })
            .collect();
        if enabled.is_empty() {
            return Ok(());
        }
        let ideals = Idealizations::of(&cx.hir).with_spin_waves(cx);
        for round in 1..=64 {
            let mut stale = BTreeSet::new();
            // Resolve each action against its publishing node, including repeated comparisons.
            for &id in order {
                let slice = |owners: &[Option<NodeId>]| owners.iter().position(|o| *o == Some(id));
                let data = slice(&cx.publications.data_comparisons)
                    .map_or(&[][..], |i| &cx.data_comparisons[i..=i]);
                let fits =
                    slice(&cx.publications.inferences).map_or(&[][..], |i| &cx.inferences[i..=i]);
                let models = slice(&cx.publications.model_comparisons)
                    .map_or(&[][..], |i| &cx.model_comparisons[i..=i]);
                for step in next_steps(&cx.series, &cx.estimates, data, fits, models, &ideals) {
                    let deps = dependencies(graph, [id]);
                    let changed = match &step.action {
                        Action::RaiseOrder { expansion, .. }
                            if enabled.contains(expansion.as_str()) =>
                        {
                            order.iter().copied().find(|j| {
                                deps.contains(j)
                                    && graph.nodes[*j].label == expansion.as_str()
                                    && raise_order(&mut graph.nodes[*j], &cx.hir, 1)
                            })
                        }
                        Action::UseRetainedOrders { from, to }
                            if deps
                                .iter()
                                .any(|j| enabled.contains(&graph.nodes[*j].label)) =>
                        {
                            let params = &mut graph.nodes[id].params;
                            let candidate = models.first().map_or(0, |m| {
                                let a = &m.candidates[m.ranking.leader];
                                let b = &m.candidates[m.ranking.closest];
                                if a.largest_diagnostic >= b.largest_diagnostic {
                                    m.ranking.leader
                                } else {
                                    m.ranking.closest
                                }
                            });
                            let level = match candidate {
                                0 => &mut params["order"],
                                1 => &mut params["rival_order"],
                                i => &mut params["extra"][i - 2][1],
                            };
                            if level.as_u64() == Some(u64::from(*from)) && from < to {
                                *level = (from + 1).into();
                                Some(id)
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    if let Some(j) = changed {
                        stale.insert(j);
                        let mut rec = TelemetryRecord::done(
                            &cx.run_id,
                            "scheduler.next_steps",
                            &graph.nodes[j].out_err,
                            0,
                        );
                        rec.graph_node = Some(j.into_raw());
                        rec.hints.push(format!(
                            "round {round}: {step}, applied order {}",
                            match step.action {
                                Action::UseRetainedOrders { from, .. } => u64::from(from + 1),
                                _ => graph.nodes[j].params["order"].as_u64().unwrap_or_default(),
                            }
                        ));
                        cx.telemetry.push(rec);
                        break;
                    }
                }
                if !stale.is_empty() {
                    break;
                }
            }
            if stale.is_empty() {
                break;
            }
            for &id in order {
                if graph
                    .edges
                    .iter()
                    .any(|&(a, b, _)| b == id && stale.contains(&a))
                {
                    stale.insert(id);
                }
            }
            cx.invalidate_outputs(&stale);
            for &id in order {
                if !stale.contains(&id) {
                    continue;
                }
                match graph.nodes[id].pass.as_str() {
                    GATE_UNCERTAINTY => self.run_uncertainty_gate(graph, id, order, cx)?,
                    GATE_FALLBACK | "gate.truncation" => {}
                    _ => {
                        let outcome = self.run_node(graph, id, cx);
                        self.settle(graph, id, cx, outcome)?;
                    }
                }
            }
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
        let requirements: Vec<_> = cx
            .hir
            .items
            .iter()
            .filter_map(|(_, item)| match item {
                Item::Require(req) => match &req.kind {
                    weyl_hir::hir::RequireKind::Known { target, trunc } => {
                        Some((target.clone(), trunc.clone()))
                    }
                    _ => None,
                },
                _ => None,
            })
            .collect();
        for (id, (target, required)) in gates.into_iter().zip(&requirements) {
            if !selected.contains(&id) {
                continue;
            }
            let actual = cx
                .series
                .iter()
                .filter(|s| {
                    s.name == target.as_str() || matches!(&s.kind,
                        SeriesKind::Hopping { dispersion, .. } | SeriesKind::InterbandHopping { dispersion, .. } | SeriesKind::MatrixHopping { dispersion, .. }
                            if dispersion == target.as_str())
                })
                .filter_map(|s| match &s.kernel {
                    TirKernel::SeriesTable { err, .. } | TirKernel::MultiSeriesTable { err, .. } => Some(err.clone()),
                    _ => None,
                })
                .reduce(|a, b| Err { trunc: a.trunc.join(&b.trunc), epi: a.epi.join(&b.epi) })
                .or_else(|| {
                    graph.nodes.iter().find_map(|(_, node)| {
                        (node.label == *target
                            && matches!(node.pass.as_str(), "sw.expand" | "pcut.operator" | "cluster.eval")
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
            Self::record_attempt(cx, id, rec);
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
                    UncertaintyEvidence::UnboundedIdealization { .. }
                    | UncertaintyEvidence::Formal(_) => (None, None),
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

    /// Raise only expansions feeding the gate, then refresh their consumers,
    /// including any earlier comparisons of those same expansions.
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
        let inputs = dependencies(graph, [gate]);
        let mut stale = BTreeSet::new();
        let mut raised = Vec::new();
        for &id in &before_gate {
            let node = &mut graph.nodes[id];
            if inputs.contains(&id) && raise_order(node, &cx.hir, fp.step) {
                stale.insert(id);
                let mut summary = format!("{}: order {}", node.label, node.params["order"]);
                if let Some(alt) = node.params["alt_order"].as_u64() {
                    summary.push_str(&format!(", alternate {alt}"));
                }
                raised.push(summary);
            }
        }
        if raised.is_empty() {
            graph.nodes[fallback].state = NodeState::Failed;
            return Err(vec![Diagnostic::error(
                DiagCode::E0331,
                format!("the fallback `{}` found no expansion to extend", fp.label()),
            )]);
        }
        // Walk forward in topological order. An independent expansion may
        // appear anywhere in the source, including between the gate's inputs.
        for &id in &before_gate {
            if graph
                .edges
                .iter()
                .any(|&(from, to, _)| to == id && stale.contains(&from))
            {
                stale.insert(id);
            }
        }
        cx.invalidate_outputs(&stale);
        for &id in &before_gate {
            if !stale.contains(&id)
                || matches!(
                    graph.nodes[id].pass.as_str(),
                    GATE_UNCERTAINTY | GATE_FALLBACK | "gate.truncation"
                )
            {
                continue;
            }
            let outcome = self.run_node(graph, id, cx);
            self.settle(graph, id, cx, outcome)?;
        }
        let mut rec =
            TelemetryRecord::done(&cx.run_id, GATE_FALLBACK, &graph.nodes[fallback].out_err, 0);
        rec.status = "ran".to_string();
        rec.hints.push(format!(
            "`{}`: expansions extended ({})",
            fp.label(),
            raised.join(", ")
        ));
        cx.telemetry.push(rec);
        graph.nodes[fallback].state = NodeState::Pending;
        Ok(())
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
