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
    claims: Vec<Value>,
    runs: Vec<Value>,
    pending: BTreeMap<(String, String), Vec<CompilerObligation>>,
    resolved: Vec<Value>,
}

impl Evidence {
    pub(super) fn begin(&mut self, header: &ReplayHeader, checked: &CheckOutput) {
        self.source = header.source_sha256.clone();
        self.claims = claims(checked);
    }
    pub(super) fn record(&mut self, entry: &ReplayEntry, run: &RunRecord) {
        for t in &run.telemetry {
            let subject = t
                .oracle
                .as_ref()
                .map(|o| o.observable.clone())
                .unwrap_or_default();
            let key = (t.node.clone(), subject);
            if !t.obligations.is_empty() {
                self.pending
                    .entry(key)
                    .or_default()
                    .extend(t.obligations.iter().cloned());
            } else if t.status == "done"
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
        let proof = if entry.action.kind == ActionKind::LeanTool {
            Some(&run.result)
        } else {
            None
        };
        let mut record = json!({"run_id":run.run_id,"status":run.result["status"],"result_sha256":run.result_sha256,"selected_plan_sha256":plan_hash,"oracle_verdicts":verdicts,"proof":proof});
        let files = data_files(&run.result);
        if !files.is_empty() {
            record["data_files"] = json!(files);
        }
        self.runs.push(record);
    }
    pub(super) fn finish(self, bytes: &[u8]) -> Value {
        json!({"schema":"weyl.evidence","compiler_version":env!("CARGO_PKG_VERSION"),"source_sha256":self.source,"replay_sha256":sha256_hex(bytes),"claims":self.claims,"runs":self.runs,"obligations":{"resolved":self.resolved,"pending":self.pending.into_values().flatten().collect::<Vec<_>>()}})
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
