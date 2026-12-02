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
        if action.plan.len() != 1 || action.plan[0].node != "aot.optimize" {
            return Err(Refusal(
                "exported kernels accept one aot.optimize step per action".into(),
            ));
        }
        HeuristicScheduler::new()
            .validate_step("aot.optimize", &action.plan[0].params)
            .map_err(Refusal)?;
        let params: crate::aot::NativeSchedule =
            serde_json::from_value(action.plan[0].params.clone())
                .map_err(|e| Refusal(e.to_string()))?;
        params
            .search
            .validate()
            .map_err(|e| Refusal(e.to_string()))?;
        let resources = params.search.resources;
        if u64::from(params.search.wall_seconds) > budget.wall_minutes.saturating_mul(60)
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
        let run_id = self.next_run_id();
        let remaining = Duration::from_secs(budget.wall_minutes.saturating_mul(60));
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
            graph.nodes[id].params = action.plan[0].params.clone();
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
        let result = json!({"run_id":run_id,"status":if failed {"failed"} else {"completed"},"kernels":numerical_kernels(&kernels),"aot":native,"nodes":nodes_json(&graph)});
        self.record(
            action,
            Some(native),
            result,
            vec![telemetry],
            Some(graph),
            started,
        )
    }
}
