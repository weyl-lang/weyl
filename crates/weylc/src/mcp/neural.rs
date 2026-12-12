//! Neural scheduling preserves the input policy and the provenance of every result.

use super::*;
use crate::neural::NeuralPlan;
use weyl_hir::NodeState;
use weyl_neural_rt::{BatchEvaluation, Provenance, SampleResult, Tally};
use weyl_types::ErrLattice;

impl McpSession {
    pub(super) fn submit_neural(
        &mut self,
        action: ActionEnvelope,
        budget: SessionBudget,
    ) -> Result<&RunRecord, Refusal> {
        if action.plan.len() != 1 || action.plan[0].node != "neural.evaluate" {
            return Err(Refusal(
                "a neural session accepts one neural.evaluate step per action".into(),
            ));
        }
        HeuristicScheduler::new()
            .validate_step("neural.evaluate", &action.plan[0].params)
            .map_err(Refusal)?;
        let params: NeuralPlan = serde_json::from_value(action.plan[0].params.clone())
            .map_err(|error| Refusal(error.to_string()))?;
        let job = self.neural.as_ref().expect("neural session");
        let mut indices: Vec<_> = if params.indices.is_empty() {
            (0..job.configurations.len()).collect()
        } else {
            params.indices
        };
        if indices
            .iter()
            .any(|index| *index >= job.configurations.len())
        {
            return Err(Refusal("neural configuration index is out of range".into()));
        }
        let started = (Instant::now(), process_cpu_ms());
        let deadline = started
            .0
            .checked_add(std::time::Duration::from_millis(budget.wall_ms()));
        let runtime = &job.runtime;
        let run_id = self.next_run_id();
        let mut grade = runtime.grade();
        let mut tally = Tally::default();
        let mut results = Vec::new();
        let mut memory_peak = resident_bytes().unwrap_or(0);
        let mut limits = || -> Result<(), String> {
            if deadline.is_some_and(|limit| Instant::now() >= limit) {
                return Err("neural action exhausted its wall-time budget".into());
            }
            if let (Some(before), Some(after)) = (started.1, process_cpu_ms())
                && after.saturating_sub(before) as f64 >= budget.cpu_hours * 3_600_000.
            {
                return Err("neural action exhausted its CPU budget".into());
            }
            if let Some(bytes) = resident_bytes() {
                memory_peak = memory_peak.max(bytes);
                if bytes > (u64::from(budget.max_mem_gb) << 30) {
                    return Err("neural action exhausted its resident-memory budget".into());
                }
            }
            Ok(())
        };
        for index in &indices {
            let evaluation = match limits() {
                Ok(()) => {
                    let result = runtime.evaluate_until(&job.configurations[*index], deadline);
                    limits().map(|()| result)
                }
                Err(error) => Err(error),
            };
            let evaluation = match evaluation {
                Ok(result) => result.map_err(|error| error.to_string()),
                Err(error) => {
                    tally.rejected += 1;
                    results.push(SampleResult::Rejected { error });
                    break;
                }
            };
            match evaluation {
                Ok(evaluation) => {
                    match evaluation.provenance {
                        Provenance::Neural => tally.neural += 1,
                        Provenance::Fallback { .. } => tally.fallback += 1,
                    }
                    grade = grade.join(&evaluation.err);
                    results.push(SampleResult::Accepted {
                        evaluation: Box::new(evaluation),
                    });
                }
                Err(error) => {
                    tally.rejected += 1;
                    results.push(SampleResult::Rejected { error });
                }
            }
        }
        let unprocessed = indices.len() - results.len();
        indices.truncate(results.len());
        let failed = tally.rejected > 0;
        let batch = BatchEvaluation { results, tally };
        let mut telemetry = TelemetryRecord::done(
            &run_id,
            "neural.evaluate",
            &grade,
            started.0.elapsed().as_millis() as u64,
        );
        telemetry.ir.layer = "neural".into();
        telemetry.ir.bytes_peak = memory_peak;
        if failed {
            telemetry.status = "failed".into();
        }
        telemetry.hints.push(format!(
            "{} neural, {} reference, {} rejected",
            tally.neural, tally.fallback, tally.rejected
        ));
        let mut graph = self.base_graph.clone();
        let nodes: Vec<_> = graph.nodes.iter().map(|(id, _)| id).collect();
        for id in nodes {
            graph.nodes[id].state = if failed {
                NodeState::Failed
            } else {
                NodeState::Done
            };
            graph.nodes[id].out_err = grade.clone();
            graph.nodes[id].params = json!({ "indices": indices });
        }
        let mut result = json!({ "run_id": run_id, "status": if failed { "failed" } else { "ok" },
            "indices": indices, "neural": batch, "kernels": [] });
        if unprocessed > 0 {
            result["unprocessed"] = json!(unprocessed);
        }
        self.record(action, None, result, vec![telemetry], Some(graph), started)
    }
}
