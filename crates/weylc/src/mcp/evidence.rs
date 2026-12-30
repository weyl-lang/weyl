use super::*;
use crate::driver::CheckOutput;
use std::collections::BTreeMap;
use weyl_hir::hir::{ClaimKind, Item};
use weyl_mcp::CompilerObligation;

pub(super) fn claims(output: &CheckOutput) -> Vec<Value> {
    let mut claims = Vec::new();
    for (id, item) in output.hir.items.iter() {
        let Item::Claim(decl) = item else { continue };
        let span = output.hir.spans.items.get(&id);
        let diagnostics: Vec<_> = output
            .diagnostics
            .iter()
            .filter(|d| {
                d.labels.iter().any(|l| {
                    l.primary
                        && span.is_some_and(|s| s.start <= l.span.start && l.span.start < s.end)
                })
            })
            .collect();
        for clause in &decl.clauses {
            let status = if diagnostics.iter().any(|d| d.is_error()) {
                "failed"
            } else if !diagnostics.is_empty() {
                "diagnostic"
            } else if matches!(clause, ClaimKind::Equation { .. }) {
                "declared"
            } else {
                "type_checked"
            };
            claims.push(json!({"item":id.into_raw(),"clause":clause,"status":status,"diagnostics":diagnostics.iter().map(|d|&d.message).collect::<Vec<_>>()}));
        }
    }
    for (theorem, _) in &output.exact.theorems {
        for claim in &theorem.claims {
            claims.push(json!({"theorem":theorem.name,"claim":claim.name,"status":"declared"}));
        }
    }
    claims
}

#[derive(Default)]
pub(super) struct Evidence {
    source: String,
    result_format: ResultFormat,
    claims: Vec<Value>,
    runs: Vec<Value>,
    pending: BTreeMap<(String, Option<u32>, String), Vec<CompilerObligation>>,
    resolved: Vec<Value>,
}

impl Evidence {
    pub(super) fn begin(&mut self, header: &ReplayHeader, checked: &CheckOutput) {
        self.source = header.source_sha256.clone();
        self.result_format = header.result_format;
        self.claims = claims(checked);
    }
    pub(super) fn record(&mut self, entry: &ReplayEntry, run: &RunRecord) {
        for t in &run.telemetry {
            // A pending oracle may have no observable yet. Conversely, two
            // comparisons of the same observable can ask different questions.
            // A plan can ask the same node to compare a different target,
            // sector, data file or order. A weaker test cannot close the
            // original obligation. Extra execution time changes no claim.
            let mut scope = t
                .expansion_scope
                .as_ref()
                .map(ToString::to_string)
                .unwrap_or_default();
            if (t.node.starts_with("oracle.")
                || t.node.starts_with("compare.")
                || t.node.starts_with("infer."))
                && let (Some(id), Some(graph)) = (t.graph_node, &run.graph)
                && let Some(params) = graph.nodes[weyl_hir::NodeId::from_raw(id)]
                    .params
                    .as_object()
            {
                // Omit runtime reports added by the executor.
                let inputs = params
                    .iter()
                    .filter(|(key, _)| {
                        !matches!(
                            key.as_str(),
                            "compared"
                                | "comparisons"
                                | "unreduced_control"
                                | "sha256"
                                | "max_wall_ms"
                        )
                    })
                    .collect::<BTreeMap<_, _>>();
                let mut inputs = json!(inputs);
                if let Some(order) = t.inferred_order {
                    inputs["order"] = json!(order);
                }
                scope = inputs.to_string();
            }
            let key = (t.node.clone(), t.graph_node, scope);
            if !t.obligations.is_empty() {
                self.pending
                    .entry(key)
                    .or_default()
                    .extend(t.obligations.iter().cloned());
            } else if t.graph_node.is_some()
                && matches!(t.status.as_str(), "done" | "pass")
                && t.oracle.as_ref().is_none_or(|o| o.verdict == "pass")
                && let Some(prior) = self.pending.remove(&key)
            {
                self.resolved.extend(
                    prior.into_iter().map(
                        |obligation| json!({"obligation":obligation,"resolved_by":run.run_id}),
                    ),
                );
            }
        }
        let plan = (entry.action.kind == ActionKind::ScheduleSubmit)
            .then(|| json!({"targets":entry.action.targets,"plan":entry.action.plan}));
        let plan_hash = plan.map(|p| sha256_hex(p.to_string().as_bytes()));
        let verdicts = run
            .result
            .get("verdicts")
            .cloned()
            .unwrap_or_else(|| json!([]));
        let verifications = run
            .result
            .get("verifications")
            .cloned()
            .unwrap_or_else(|| json!([]));
        let verification = run
            .result
            .get("verification")
            .cloned()
            .unwrap_or(Value::Null);
        let proof = if entry.action.kind == ActionKind::LeanTool {
            Some(&run.result)
        } else {
            None
        };
        let mut record = json!({
            "run_id": run.run_id,
            "status": run.result["status"],
            "verification": verification,
            "result_sha256": run.result_sha256,
            "selected_plan_sha256": plan_hash,
            "oracle_verdicts": verdicts,
            "verifications": verifications,
            "proof": proof,
        });
        let files = data_files(&run.result);
        if !files.is_empty() {
            record["data_files"] = json!(files);
        }
        if let Some(trace) = run.result.get("prediction_trace") {
            record["prediction_trace"] = trace.clone();
        }
        self.runs.push(record);
    }
    pub(super) fn finish(self, bytes: &[u8]) -> Value {
        json!({"schema":"weyl.evidence","result_format":self.result_format,"compiler_version":env!("CARGO_PKG_VERSION"),"source_sha256":self.source,"replay_sha256":sha256_hex(bytes),"claims":self.claims,"runs":self.runs,"obligations":{"resolved":self.resolved,"pending":self.pending.into_values().flatten().collect::<Vec<_>>()}})
    }
}

/// The data files the statements of a result document read, each with its SHA-256:
/// those of the statements, of their correlations and of the estimates they use.
fn data_files(result: &Value) -> BTreeMap<String, String> {
    fn collect(value: &Value, files: &mut BTreeMap<String, String>) {
        match value {
            Value::Object(fields) => {
                if let (Some(file), Some(sha256)) = (
                    fields.get("file").and_then(Value::as_str),
                    fields.get("sha256").and_then(Value::as_str),
                ) {
                    files.insert(file.to_string(), sha256.to_string());
                }
                fields.values().for_each(|v| collect(v, files));
            }
            Value::Array(items) => items.iter().for_each(|v| collect(v, files)),
            _ => {}
        }
    }
    let mut files = BTreeMap::new();
    for key in ["data_comparisons", "model_comparisons", "inferences"] {
        collect(&result[key], &mut files);
    }
    files
}
