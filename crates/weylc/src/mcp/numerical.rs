//! Native scheduling for exported numerical workloads.
use super::*;
use weyl_tir::TirKernel;
use weyl_types::{Err, ErrLattice};

pub(super) fn grade(kernels: &[TirKernel]) -> Err {
    kernels.iter().fold(Err::exact(), |grade, kernel| {
        let error = match kernel {
            TirKernel::Tensor(program) => program.err.clone(),
            TirKernel::AffineMap(map) => map.err.clone(),
            TirKernel::SeriesTable { err, .. }
            | TirKernel::MultiSeriesTable { err, .. }
            | TirKernel::OperatorSeries { err, .. } => err.clone(),
            TirKernel::MatVec { .. } => Err::exact(),
        };
        grade.join(&error)
    })
}

impl McpSession {
    #[cfg(not(feature = "mlir"))]
    pub(super) fn submit_numerical(
        &mut self,
        _action: ActionEnvelope,
        _saved: Option<Value>,
        _budget: SessionBudget,
    ) -> Result<&RunRecord, Refusal> {
        Err(Refusal(
            "numerical scheduling requires the mlir feature".into(),
        ))
    }

    #[cfg(feature = "mlir")]
    pub(super) fn submit_numerical(
        &mut self,
        action: ActionEnvelope,
        saved: Option<Value>,
        budget: SessionBudget,
    ) -> Result<&RunRecord, Refusal> {
        let (replan, step) = match action.plan.as_slice() {
            [s] if s.node == "aot.optimize" => (None, s),
            [r, s] if r.node == "tensor.replan" && s.node == "aot.optimize" => (Some(r), s),
            _ => {
                return Err(Refusal(
                    "expected optional tensor.replan then aot.optimize".into(),
                ));
            }
        };
        HeuristicScheduler::new()
            .validate_step(&step.node, &step.params)
            .map_err(Refusal)?;
        let mut params: crate::aot::NativeSchedule =
            serde_json::from_value(step.params.clone()).map_err(|e| Refusal(e.to_string()))?;
        let mut records = Vec::new();
        let run_id = self.next_run_id();
        if let Some(r) = replan {
            let planning = Instant::now();
            let plan: weyl_tir::tensor::TensorPlan =
                serde_json::from_value(r.params.clone()).map_err(|e| Refusal(e.to_string()))?;
            let [index] = params.kernels.as_slice() else {
                return Err(Refusal("select one tensor".into()));
            };
            let Some(TirKernel::Tensor(t)) = self.numerical.as_ref().and_then(|k| k.get(*index))
            else {
                return Err(Refusal("select a tensor kernel".into()));
            };
            let (program, chosen) = plan.resolve(t).map_err(Refusal)?;
            let mut record = TelemetryRecord::done(
                &run_id,
                "tensor.replan",
                &program.err,
                planning.elapsed().as_millis() as u64,
            );
            record.ir.layer = "TIR".into();
            record
                .remarks
                .push(json!({"kernel":index,"tensor_steps":program.steps,"step_schedules":chosen}));
            records.push(record);
            if plan.tensor_steps.is_none() && plan.step_schedules.is_none() {
                params.search.machine_profile = Some(plan.machine_profile);
            } else {
                params.search.machine_profile = None;
                if params.search.candidates.is_empty() {
                    params.search.candidates.push(Default::default());
                }
                for option in &mut params.search.candidates {
                    option.lowering.tensor_plan = Some(plan.clone());
                }
            }
        }
        params
            .search
            .validate()
            .map_err(|e| Refusal(e.to_string()))?;
        let resources = params.search.resources;
        if u64::from(params.search.wall_seconds) > (budget.wall_ms() / 1000)
            || f64::from(resources.cpu_seconds) > budget.cpu_hours * 3600.
            || resources.memory_bytes > (u64::from(budget.max_mem_gb) << 30)
            || resources.disk_bytes
                > (u64::from(budget.max_disk_gb) << 30).saturating_sub(self.disk_bytes_used())
        {
            return Err(Refusal(
                "native search exceeds the action's remaining resources".into(),
            ));
        }
        let started = (Instant::now(), process_cpu_ms());
        let kernels = self.numerical.as_ref().expect("numerical session").clone();
        let remaining = Duration::from_millis(budget.wall_ms());
        let native = match self.run_native(&run_id, &kernels, &params, saved, remaining) {
            Ok(result) => result,
            Err(error) => json!({"error":error.to_string()}),
        };
        let failed = native.get("error").is_some();
        let mut graph = self.base_graph.clone();
        let ids: Vec<_> = graph.nodes.iter().map(|(id, _)| id).collect();
        for id in ids {
            graph.nodes[id].state = if failed {
                weyl_hir::NodeState::Failed
            } else {
                weyl_hir::NodeState::Done
            };
            graph.nodes[id].params = step.params.clone();
        }
        let mut telemetry = TelemetryRecord::done(
            &run_id,
            "aot.optimize",
            &grade(&kernels),
            started.0.elapsed().as_millis() as u64,
        );
        telemetry.ir.layer = "TIR".into();
        if failed {
            telemetry.status = "failed".into();
        }
        records.push(telemetry);
        let result = json!({"run_id":run_id,"status":if failed {"failed"} else {"completed"},"kernels":numerical_kernels(&kernels),"aot":native,"nodes":nodes_json(&graph)});
        self.record(action, Some(native), result, records, Some(graph), started)
    }
}
