//! Scheduling exact IBP inputs without exposing a coefficient mutation tool.

use super::*;
use crate::ibp::{IbpPlan, IbpSearch};
use weyl_hir::NodeState;
use weyl_types::Err as ErrorGrade;

impl McpSession {
    pub(super) fn submit_ibp(
        &mut self,
        action: ActionEnvelope,
        saved: Option<Value>,
        budget: SessionBudget,
    ) -> Result<&RunRecord, Refusal> {
        let scheduler = HeuristicScheduler::new();
        if action.plan.is_empty()
            || action.plan.len() > 2
            || !matches!(action.plan[0].node.as_str(), "ibp.reduce" | "ibp.optimize")
        {
            return Err(Refusal("an IBP schedule starts with ibp.reduce or ibp.optimize, optionally followed by aot.optimize".into()));
        }
        for step in &action.plan {
            scheduler
                .validate_step(&step.node, &step.params)
                .map_err(Refusal)?;
        }
        if action
            .plan
            .get(1)
            .is_some_and(|step| step.node != "aot.optimize")
        {
            return Err(Refusal("only aot.optimize may follow IBP reduction".into()));
        }
        #[cfg(feature = "mlir")]
        let native: Option<crate::aot::NativeSchedule> = action
            .plan
            .get(1)
            .map(|step| serde_json::from_value(step.params.clone()))
            .transpose()
            .map_err(|error| Refusal(error.to_string()))?;
        #[cfg(feature = "mlir")]
        if let Some(params) = &native {
            let resources = params.search.resources;
            if u64::from(params.search.wall_seconds) > budget.wall_minutes.saturating_mul(60)
                || f64::from(resources.cpu_seconds) > budget.cpu_hours * 3600.
                || resources.memory_bytes > (u64::from(budget.max_mem_gb) << 30)
                || resources.disk_bytes
                    > (u64::from(budget.max_disk_gb) << 30).saturating_sub(self.disk_bytes_used())
            {
                return Err(Refusal(
                    "native search exceeds the IBP action's remaining resources".into(),
                ));
            }
        }
        let started = (Instant::now(), process_cpu_ms());
        let run_id = self.next_run_id();
        let mut checked = None;
        let mut control = || -> Result<(), String> {
            let now = Instant::now();
            if checked
                .is_some_and(|last| now.duration_since(last) < std::time::Duration::from_millis(5))
            {
                return Ok(());
            }
            checked = Some(now);
            if started.0.elapsed().as_millis()
                >= u128::from(budget.wall_minutes.saturating_mul(60_000))
            {
                return Err("IBP action exhausted its wall-time budget".into());
            }
            if let (Some(before), Some(after)) = (started.1, process_cpu_ms())
                && after.saturating_sub(before) as f64 >= budget.cpu_hours * 3_600_000.
            {
                return Err("IBP action exhausted its CPU budget".into());
            }
            if resident_bytes().is_some_and(|bytes| bytes > (u64::from(budget.max_mem_gb) << 30)) {
                return Err("IBP action exhausted its resident-memory budget".into());
            }
            Ok(())
        };
        let system = self.ibp.as_ref().expect("IBP session");
        let outcome = (|| -> anyhow::Result<_> {
            if let Some(plan) = saved.as_ref().and_then(|value| value.get("ibp_plan")) {
                let plan: IbpPlan = serde_json::from_value(plan.clone())?;
                let reduction = plan.reduce_controlled(system, &mut control)?;
                let telemetry = json!({ "replayed": true, "statistics": reduction.statistics });
                return Ok((plan, reduction, telemetry));
            }
            let step = &action.plan[0];
            if step.node == "ibp.optimize" {
                let request: IbpSearch = serde_json::from_value(step.params.clone())?;
                let result = crate::ibp::search_controlled(system, &request, &mut control)?;
                let telemetry = json!({ "selected_candidate": result.selected_candidate,
                    "measurements": result.measurements, "failures": result.failures,
                    "charged_operations": result.charged_operations });
                Ok((result.selected, result.reduction, telemetry))
            } else {
                let plan: IbpPlan = serde_json::from_value(step.params.clone())?;
                let reduction = plan.reduce_controlled(system, &mut control)?;
                let telemetry = json!({ "statistics": reduction.statistics });
                Ok((plan, reduction, telemetry))
            }
        })();
        let mut graph = self.base_graph.clone();
        let nodes: Vec<_> = graph.nodes.iter().map(|(id, _)| id).collect();
        let mut telemetry = TelemetryRecord::done(
            &run_id,
            &action.plan[0].node,
            &ErrorGrade::exact(),
            started.0.elapsed().as_millis() as u64,
        );
        telemetry.ir.layer = "TIR".into();
        match outcome {
            Err(error) => {
                for id in nodes {
                    graph.nodes[id].state = NodeState::Failed;
                }
                telemetry.status = "failed".into();
                telemetry.hints.push(error.to_string());
                self.record(
                    action,
                    None,
                    json!({ "run_id": run_id, "status": "failed", "error": error.to_string() }),
                    vec![telemetry],
                    Some(graph),
                    started,
                )
            }
            Ok((selected, reduction, report)) => {
                for id in nodes {
                    graph.nodes[id].state = NodeState::Done;
                    graph.nodes[id].pass = action.plan[0].node.as_str().into();
                    graph.nodes[id].params = json!(selected);
                }
                telemetry.ir.terms_peak = reduction.statistics.peak_nonzeros as u64;
                let kernels = vec![reduction.kernel.clone()];
                let result = json!({ "run_id": run_id, "status": "ok", "ibp": reduction,
                    "selected_ibp_plan": selected, "kernels": numerical_kernels(&kernels) });
                let accepted = json!({ "ibp_plan": selected });
                self.ibp_reports.insert(run_id.clone(), report);
                #[cfg(feature = "mlir")]
                let (result, accepted) = if let Some(mut params) = native {
                    let mut result = result;
                    let mut accepted = accepted;
                    let remaining = Duration::from_secs(budget.wall_minutes.saturating_mul(60))
                        .saturating_sub(started.0.elapsed());
                    let used = process_cpu_ms()
                        .zip(started.1)
                        .map_or(0, |(after, before)| after.saturating_sub(before));
                    let seconds =
                        ((budget.cpu_hours * 3_600_000.) as u64).saturating_sub(used) / 1000;
                    params.search.resources.cpu_seconds = params
                        .search
                        .resources
                        .cpu_seconds
                        .min(seconds.min(u64::from(u32::MAX)) as u32);
                    params.search.resources.disk_bytes = params.search.resources.disk_bytes.min(
                        (u64::from(budget.max_disk_gb) << 30)
                            .saturating_sub(self.disk_bytes_used()),
                    );
                    let recorded = saved.as_ref().and_then(|value| value.get("aot")).cloned();
                    let native_result = self
                        .run_native(&run_id, &kernels, &params, recorded, remaining)
                        .unwrap_or_else(|error| json!({ "error": error.to_string() }));
                    if native_result.get("error").is_some() {
                        result["status"] = json!("failed");
                    }
                    result["aot"] = native_result.clone();
                    accepted["aot"] = native_result;
                    (result, accepted)
                } else {
                    (result, accepted)
                };
                self.record(
                    action,
                    Some(accepted),
                    result,
                    vec![telemetry],
                    Some(graph),
                    started,
                )
            }
        }
    }
}
