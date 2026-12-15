use super::*;
use anyhow::{Context, Result, ensure};
use weyl_mcp::{QueryRequest, QueryResponse};
use weyl_tir::{TirKernel, tensor::TensorPlan};

#[cfg(feature = "tilelang")]
#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(tag = "backend", rename_all = "lowercase")]
enum DevicePlan {
    Tilelang {
        kernel: usize,
        #[serde(flatten)]
        request: weyl_tir::gpu::GpuRequest,
    },
}

#[cfg(feature = "tilelang")]
fn explain_gpu(kernel: usize, a: &weyl_tir::gpu::GpuArtifact) -> Value {
    json!({
        "kernel":kernel,"backend":"tilelang","profile":a.plan.profile,
        "device_bytes":a.layout.elements*8,"arenas":a.layout.arenas,"peers":a.plan.peers,
        "intermediate_bytes":a.layout.elements.saturating_sub(a.layout.input_len+a.layout.output_len)*8,
        "shared_bytes_per_block":a.launches.iter().map(|l|l.dynamic_shared_bytes).max(),
        "launches":a.launches,"precision":a.plan.precision,"selected":a.plan.schedules,
        "error_grade":a.plan.output_error(),"constraints":"Strict fixes contraction order, bounded policies require equivalent trees, explicit precision, independent FP64 reference","max_abs_error":a.plan.precision.limit()
    })
}

impl McpSession {
    #[cfg(feature = "tilelang")]
    pub(super) fn device_plan(
        &self,
        params: Value,
        saved: Option<Value>,
        preview: bool,
    ) -> Result<(usize, weyl_tir::gpu::GpuArtifact)> {
        let DevicePlan::Tilelang { kernel, request } = serde_json::from_value(params)?;
        let Some(TirKernel::Tensor(t)) = self.numerical.as_ref().and_then(|all| all.get(kernel))
        else {
            anyhow::bail!("select a tensor kernel")
        };
        if preview {
            bound(t, &request.tensor_plan)?;
        }
        let t = t.clone();
        let resolve = move || {
            if let Some(saved) = saved {
                let artifact: weyl_tir::gpu::GpuArtifact = serde_json::from_value(saved)?;
                ensure!(
                    artifact.plan.source() == &t,
                    "replay requires the selected tensor"
                );
                let plan = weyl_tilelang::schedule::resolve(
                    &t,
                    &request,
                    artifact.plan.profile.clone(),
                    artifact.plan.peers.clone(),
                )?;
                return Ok((
                    kernel,
                    weyl_tilelang::lowering::replay(&weyl_tir::gpu::GpuArtifact {
                        plan,
                        ..artifact
                    })?,
                ));
            }
            let profile = weyl_ffi::gpu::GpuContext::device_profile(request.target, request.device)
                .map_err(anyhow::Error::msg)?;
            let peers = weyl_ffi::gpu::GpuContext::peer_profiles(request.target, &request.peers)
                .map_err(anyhow::Error::msg)?;
            let plan = weyl_tilelang::schedule::resolve(&t, &request, profile, peers)?;
            Ok((kernel, weyl_tilelang::lowering::lower(plan)?))
        };
        if preview {
            self.bounded(resolve)
        } else {
            resolve()
        }
    }

    fn bounded<T: Send + 'static>(
        &self,
        task: impl FnOnce() -> Result<T> + Send + 'static,
    ) -> Result<T> {
        use std::sync::atomic::Ordering;
        let busy = self.query_busy.clone();
        ensure!(!busy.swap(true, Ordering::AcqRel), "query worker busy");
        let (send, recv) = std::sync::mpsc::sync_channel(1);
        std::thread::spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(task))
                .unwrap_or_else(|_| Err(anyhow::anyhow!("query failed")));
            busy.store(false, Ordering::Release);
            let _ = send.send(result);
        });
        recv.recv_timeout(std::time::Duration::from_millis(150))
            .context("query time limit")?
    }
    pub(super) fn pass_kernels(&self, args: &Value) -> Result<Vec<&TirKernel>, String> {
        let all = self
            .numerical
            .as_deref()
            .or_else(|| self.previous.as_ref().map(|r| r.tir_kernels.as_slice()))
            .unwrap_or_default();
        let Some(indices) = args.get("kernels") else {
            return Ok(all.iter().collect());
        };
        let indices: Vec<usize> =
            serde_json::from_value(indices.clone()).map_err(|e| e.to_string())?;
        if indices.is_empty() {
            return Err("select at least one kernel".into());
        }
        indices
            .into_iter()
            .map(|i| all.get(i).ok_or_else(|| format!("unknown kernel {i}")))
            .collect()
    }
    pub(super) fn trim_pass(&self, d: &mut crate::pass::PassDescriptor, selection: &[&TirKernel]) {
        #[cfg(feature = "tilelang")]
        if d.name == "tensor.replan" {
            #[derive(schemars::JsonSchema)]
            #[serde(untagged)]
            #[allow(dead_code)]
            enum Replan {
                Device(DevicePlan),
                Host(TensorPlan),
            }
            d.params_schema = json!(schemars::schema_for!(Replan));
        }
        if d.name != "aot.optimize" {
            return;
        }
        let matvec = selection
            .iter()
            .any(|k| matches!(k, TirKernel::MatVec { .. }));
        let tensor = selection.iter().any(|k| matches!(k, TirKernel::Tensor(_)));
        let Some(defs) = d.params_schema["definitions"].as_object_mut() else {
            return;
        };
        defs.remove("KernelPolicy");
        if let Some(o) = defs["CompileOptions"]["properties"].as_object_mut() {
            o.remove("policy");
        }
        if let Some(o) = defs["OptimizeParams"]["properties"].as_object_mut() {
            o.remove("policy_targets");
        }
        if !matvec {
            for key in ["MatVecOrder", "PermutationStorage"] {
                defs.remove(key);
            }
        }
        if selection.len() != 1 || !tensor {
            if let Some(o) = defs["OptimizeParams"]["properties"].as_object_mut() {
                o.remove("machine_profile");
            }
        }
        if !tensor {
            for key in [
                "MachineProfile",
                "TensorPlan",
                "StepSchedule",
                "Contraction",
                "Tensor",
                "Tile",
            ] {
                defs.remove(key);
            }
        }
        if let Some(lower) = defs.get_mut("LoweringOptions") {
            if !matvec {
                lower.as_object_mut().unwrap().remove("description");
            }
            if let Some(props) = lower["properties"].as_object_mut() {
                if !matvec {
                    props.remove("matvec_order");
                    props.remove("permutation");
                }
                if !tensor {
                    props.remove("tensor_plan");
                }
            }
        }
        if let Some(plan) = defs.get_mut("CompileOptions") {
            if !matvec && !tensor {
                plan["properties"]
                    .as_object_mut()
                    .unwrap()
                    .remove("lowering");
            } else if let Some(props) = plan["properties"]["lowering"].as_object_mut() {
                props.remove("default");
            }
        }
    }
    pub(super) fn query(&self, args: &Value) -> Result<Value, String> {
        let start = Instant::now();
        let cpu = process_cpu_ms();
        let result = self.answer(args);
        let exhausted = start.elapsed().as_millis() > 250
            || cpu
                .zip(process_cpu_ms())
                .is_some_and(|(a, b)| b.saturating_sub(a) > 150);
        let response = if exhausted {
            QueryResponse::Refused {
                code: "query_budget".into(),
                reason: "query budget exceeded".into(),
            }
        } else {
            result.unwrap_or_else(|e| QueryResponse::Refused {
                code: if matches!(
                    e.to_string().as_str(),
                    "query time limit" | "query worker busy"
                ) {
                    "query_budget"
                } else {
                    "invalid_request"
                }
                .into(),
                reason: e.to_string(),
            })
        };
        serde_json::to_value(response).map_err(|e| e.to_string())
    }
    fn answer(&self, args: &Value) -> Result<QueryResponse> {
        ensure!(args.to_string().len() <= 524288, "query too large");
        let request: QueryRequest = serde_json::from_value(args.clone())?;
        Ok(match request {
            QueryRequest::RewriteCheck { candidate } => {
                ensure!(
                    self.numerical.is_none() && self.neural.is_none() && self.ibp.is_none(),
                    "SIR required"
                );
                let cost = weyl_egraph::model_cost;
                ensure!(cost(&self.sir) <= 8192, "rewrite exceeds query budget");
                let rule = self.rewrite_rule(&candidate).map_err(anyhow::Error::msg)?;
                let source = self.sir.clone();
                self.bounded(move || {
                    let (model, check) = Self::check_rewrite(
                        &source,
                        &candidate,
                        rule.as_ref(),
                        Some(8192 - cost(&source)),
                    )
                    .map_err(anyhow::Error::msg)?;
                    Ok(QueryResponse::RewriteCheck {
                        accepted: check.is_ok(),
                        counterexample: check.as_ref().err().map(|e| json!(e.counterexample())),
                        model_cost_delta: cost(&model) as i64 - cost(&source) as i64,
                        rules: if let Some(rule) = rule {
                            json!([rule])
                        } else {
                            check.as_ref().map(|p| json!(p.steps)).unwrap_or(json!([]))
                        },
                        remarks: check
                            .as_ref()
                            .map(|p| json!(p.remarks))
                            .unwrap_or(json!([])),
                    })
                })?
            }
            QueryRequest::PlanPreview { node, mut params } => {
                if params.is_null() {
                    params = json!({})
                }
                let estimate = self.preview(&node, params)?;
                QueryResponse::PlanPreview { node, estimate }
            }
            QueryRequest::ExplainDecision { .. } | QueryRequest::ListObligations { .. } => {
                let run = if args["run_id"].is_string() {
                    self.find_run(args).map_err(anyhow::Error::msg)?
                } else {
                    self.runs.last()
                };
                let run_id = run.map(|r| r.run_id.clone());
                let records = run.map_or(&[][..], |r| r.telemetry.as_slice());
                let obligations = records.iter().flat_map(|r| r.obligations.clone()).collect();
                if let QueryRequest::ExplainDecision { top_k, .. } = request {
                    #[cfg(feature = "tilelang")]
                    if let Some(result) = run.map(|r| &r.result).filter(|r| r.get("gpu").is_some())
                    {
                        let a = serde_json::from_value(result["gpu"].clone())?;
                        let kernel = serde_json::from_value(result["kernel"].clone())?;
                        return Ok(QueryResponse::ExplainDecision {
                            run_id,
                            remarks: records.iter().flat_map(|r| r.remarks.clone()).collect(),
                            schedules: vec![explain_gpu(kernel, &a)],
                            obligations,
                        });
                    }
                    let mut jobs = Vec::new();
                    let plan = run
                        .and_then(|r| r.result.pointer("/aot/selected/lowering/tensor_plan"))
                        .filter(|v| !v.is_null())
                        .map(|v| serde_json::from_value::<TensorPlan>(v.clone()))
                        .transpose()?
                        .unwrap_or_default();
                    let kernels = self.numerical.as_deref().unwrap_or_default();
                    ensure!(kernels.len() <= 32, "too many kernels");
                    for (index, k) in kernels.iter().enumerate() {
                        if let TirKernel::Tensor(t) = k {
                            let position = run
                                .and_then(|r| r.result.pointer("/aot/kernels"))
                                .and_then(Value::as_array)
                                .and_then(|v| v.iter().position(|k| k == index));
                            let plan = if let Some(pos) = position {
                                run.and_then(|r| {
                                    r.result
                                        .pointer(&format!(
                                            "/aot/selected/policy/{pos}/lowering/tensor_plan"
                                        ))
                                        .or_else(|| {
                                            r.result.pointer(&format!(
                                                "/aot/selected/tensor_plans/{pos}"
                                            ))
                                        })
                                })
                                .filter(|v| !v.is_null())
                                .map(|v| serde_json::from_value(v.clone()))
                                .transpose()?
                                .unwrap_or_else(|| plan.clone())
                            } else {
                                TensorPlan::default()
                            };
                            bound(t, &plan)?;
                            jobs.push((index, t.clone(), plan));
                        }
                    }
                    let schedules = self.bounded(move || {
                        let start = Instant::now();
                        let mut schedules = Vec::new();
                        for (index, t, plan) in jobs {
                            ensure!(start.elapsed().as_millis() < 150, "query time limit");
                            let (p, chosen) = plan.resolve(&t).map_err(anyhow::Error::msg)?;
                            let candidates = p
                                .explain_schedule(&plan.machine_profile, top_k.unwrap_or(3).min(16))
                                .map_err(anyhow::Error::msg)?;
                            schedules.push(
                                json!({"kernel":index,"selected":chosen,"candidates":candidates}),
                            );
                        }
                        Ok(schedules)
                    })?;
                    QueryResponse::ExplainDecision {
                        run_id,
                        remarks: records.iter().flat_map(|r| r.remarks.clone()).collect(),
                        schedules,
                        obligations,
                    }
                } else {
                    QueryResponse::ListObligations {
                        run_id,
                        obligations,
                    }
                }
            }
        })
    }
    fn preview(&self, node: &str, params: Value) -> Result<Value> {
        let scheduler = HeuristicScheduler::new();
        if node != "tensor.replan" {
            scheduler
                .validate_step(node, &params)
                .map_err(anyhow::Error::msg)?;
        }
        let mut merged = self
            .base_graph
            .nodes
            .iter()
            .find(|(_, n)| n.pass == node)
            .map(|(_, n)| n.params.clone())
            .unwrap_or(json!({}));
        if let Some(o) = merged.as_object_mut() {
            o.extend(
                params
                    .as_object()
                    .context("parameters must be an object")?
                    .clone(),
            )
        }
        match node {
            "cluster.eval" => {
                ensure!(
                    self.base_graph.nodes.iter().any(|(_, n)| n.pass == node),
                    "no cluster node"
                );
                let p: crate::pass::ClusterEvalParams = serde_json::from_value(merged)?;
                let declared = self
                    .base_graph
                    .nodes
                    .iter()
                    .find(|(_, n)| n.pass == node)
                    .and_then(|(_, n)| n.out_err.trunc.total_order())
                    .and_then(|n| n.checked_sub(1));
                if let (Some(req), Some(max)) = (p.order, declared) {
                    ensure!(req <= max, "requested order exceeds declared order {max}");
                }
                let order = p
                    .order
                    .or(declared)
                    .or(p.order_limit)
                    .context("specify cluster order")?
                    .min(p.order_limit.unwrap_or(u32::MAX));
                ensure!(
                    order > 0 && p.threads != Some(0) && p.mem_gb != Some(0),
                    "positive order, memory and thread count required"
                );
                let sites = self
                    .sir
                    .terms
                    .iter()
                    .map(|t| t.local.factors.len())
                    .max()
                    .unwrap_or(0);
                Ok(
                    json!({"order":order,"templates":self.sir.terms.len(),"cluster_sites_upper_bound":sites.saturating_mul(order as usize),"word_upper_bound":(self.sir.terms.len() as u64).saturating_pow(order)}),
                )
            }
            "oracle.ed" => {
                ensure!(
                    self.base_graph.nodes.iter().any(|(_, n)| n.pass == node),
                    "no ED node"
                );
                let p: crate::pass::EdOracleParams = serde_json::from_value(merged)?;
                let l = p
                    .size_l
                    .or_else(|| crate::pass::number_after(&p.raw, "L"))
                    .context("missing size_l")?;
                let w = p
                    .height_w
                    .or_else(|| crate::pass::number_after(&p.raw, "W"))
                    .context("missing height_w")?;
                ensure!(
                    l > 0
                        && w > 0
                        && matches!(p.precision.as_deref(), None | Some("f64" | "double-double"))
                        && p.order != Some(0),
                    "invalid ED size, order or precision"
                );
                let bits = (2 * u64::from(w) + 2).saturating_mul(l.into());
                ensure!(bits <= 1023, "ED estimate out of range");
                let dim = 2f64.powi(bits as i32);
                let dimension = if bits < 64 {
                    json!(1u64 << bits)
                } else {
                    json!(format!("2^{bits}"))
                };
                Ok(
                    json!({"qubits":bits,"hilbert_dimension":dimension,"estimated_ms":dim*self.sir.terms.len().max(1) as f64*0.001,"assumption":"unreduced, 100 matvecs at 10 ns per term and state"}),
                )
            }
            "ibp.reduce" => {
                let sys = self.ibp.as_ref().context("IBP input required")?;
                let p: crate::ibp::IbpPlan = serde_json::from_value(params)?;
                ensure!(
                    p.pivot_weights.is_none() || p.pivot_order.is_empty(),
                    "choose pivot weights or an explicit order"
                );
                if !p.pivot_order.is_empty() {
                    let mut order = p.pivot_order.iter().collect::<Vec<_>>();
                    order.sort_unstable();
                    let mut expected = sys.integrals.iter().collect::<Vec<_>>();
                    expected.sort_unstable();
                    ensure!(order == expected, "pivot_order must permute all integrals");
                }
                let nnz = sys.relations.iter().map(|r| r.len()).sum::<usize>();
                ensure!(
                    p.max_nonzeros >= nnz && p.max_operations > 0 && p.max_coefficient_bits > 0,
                    "invalid elimination limits"
                );
                let order = match p.pivot_weights {
                    Some(weights) => weights.order(sys),
                    None if p.pivot_order.is_empty() => sys.integrals.clone(),
                    None => p.pivot_order,
                };
                Ok(json!({
                    "rows":sys.relations.len(),"columns":sys.integrals.len(),"nonzeros":nnz,
                    "dense_operations":sys.relations.len().saturating_mul(sys.integrals.len().saturating_pow(2)),
                    "pivot_order":order
                }))
            }
            "tensor.replan" => {
                #[cfg(feature = "tilelang")]
                if params.get("backend").is_some() {
                    let (kernel, a) = self.device_plan(params, None, true)?;
                    return Ok(explain_gpu(kernel, &a));
                }
                let plan: TensorPlan = serde_json::from_value(params)?;
                let mut jobs = Vec::new();
                for k in self.numerical.iter().flatten() {
                    if let TirKernel::Tensor(t) = k {
                        ensure!(jobs.len() < 32, "too many kernels");
                        bound(t, &plan)?;
                        jobs.push(t.clone());
                    }
                }
                ensure!(!jobs.is_empty(), "tensor input required");
                self.bounded(move||{
                    let start=Instant::now();
                    let mut estimates=Vec::new();
                    for t in jobs {
                        ensure!(start.elapsed().as_millis()<150,"query time limit");
                        let (p,s)=plan.resolve(&t).map_err(anyhow::Error::msg)?;
                        estimates.push(json!({"cost":s.iter().map(|s|s.cost).fold(0u128,u128::saturating_add),"scratch_len":p.scratch_len().unwrap(),"step_schedules":s}));
                    }
                    Ok(json!(estimates))
                })
            }
            #[cfg(feature = "mlir")]
            "aot.optimize" => {
                let plan: crate::aot::NativeSchedule = serde_json::from_value(params)?;
                let all = self
                    .numerical
                    .as_ref()
                    .or_else(|| self.previous.as_ref().map(|r| &r.tir_kernels))
                    .context("export kernels first")?;
                ensure!(plan.kernels.len() <= 32, "too many kernels");
                let mut kernels = Vec::new();
                let names: Vec<_> = plan.kernels.iter().map(|i| format!("kernel_{i}")).collect();
                for (i, name) in plan.kernels.iter().zip(&names) {
                    let kernel = all.get(*i).context("invalid kernel")?;
                    let n = crate::aot::input_size(kernel)?;
                    ensure!(n <= 1_000_000, "kernel exceeds preview budget");
                    ensure!(
                        plan.search.workloads.iter().any(|w| w.kernel == *i),
                        "missing workload"
                    );
                    for w in plan.search.workloads.iter().filter(|w| w.kernel == *i) {
                        ensure!(
                            w.seed.is_some() || w.input.len() == n,
                            "workload length mismatch"
                        );
                    }
                    if let TirKernel::MatVec { terms, .. } = kernel {
                        ensure!(
                            terms.len().saturating_mul(n) <= 250000,
                            "matvec exceeds preview budget"
                        );
                    }
                    match kernel {
                        TirKernel::AffineMap(m) => ensure!(
                            m.rows.len() + m.rows.iter().map(|r| r.len()).sum::<usize>() <= 2048,
                            "map exceeds preview budget"
                        ),
                        TirKernel::SeriesTable { coeffs, .. } => {
                            ensure!(coeffs.len() <= 2048, "series exceeds preview budget")
                        }
                        TirKernel::MultiSeriesTable { terms, .. }
                        | TirKernel::OperatorSeries { terms, .. } => ensure!(
                            terms.len().saturating_mul(n) <= 2048,
                            "series exceeds preview budget"
                        ),
                        _ => {}
                    }
                    kernels.push((name.clone(), kernel.clone()));
                }
                ensure!(
                    plan.search
                        .workloads
                        .iter()
                        .all(|w| plan.kernels.contains(&w.kernel)),
                    "workload outside selection"
                );
                self.bounded(move || {
                    let mut estimates = Vec::new();
                    let kernels: Vec<_> = kernels.iter().map(|(n, k)| (n.as_str(), k)).collect();
                    crate::aot::machine_tensor(&kernels, &plan.search)?;
                    let candidates = if plan.search.candidates.is_empty() {
                        if kernels
                            .iter()
                            .any(|(_, k)| matches!(k, TirKernel::MatVec { .. }))
                        {
                            crate::aot::grid()
                        } else {
                            vec![Default::default()]
                        }
                    } else {
                        plan.search.candidates
                    };
                    let start = Instant::now();
                    for option in candidates {
                        ensure!(start.elapsed().as_millis() < 100, "preview budget exceeded");
                        let mut lowerings = option.lowerings(&kernels)?;
                        if let Some(profile) = &plan.search.machine_profile {
                            lowerings[0].tensor_plan = Some(TensorPlan {
                                machine_profile: profile.clone(),
                                ..Default::default()
                            });
                        }
                        for ((_, k), lowering) in kernels.iter().zip(&lowerings) {
                            if let TirKernel::Tensor(t) = k {
                                bound(t, &lowering.tensor_plan.clone().unwrap_or_default())?;
                            }
                        }
                        let m = weyl_mlir::lower::lower_each(&kernels, &lowerings)?;
                        estimates.push(weyl_mlir::artifact::resources(&m, &kernels));
                    }
                    Ok(json!({"resources":estimates}))
                })
            }
            _ => anyhow::bail!("unsupported preview"),
        }
    }
}
fn bound(t: &weyl_tir::tensor::TensorProgram, plan: &TensorPlan) -> Result<()> {
    let p = &plan.machine_profile;
    p.validate().map_err(anyhow::Error::msg)?;
    ensure!(
        plan.tensor_steps
            .as_ref()
            .is_none_or(|v| v.len() == t.steps.len()),
        "wrong step count"
    );
    ensure!(
        t.steps.len() <= 16
            && t.axes.len() <= 32
            && p.lane_tiles.len() * p.row_tiles.len() * t.axes.len().pow(2) * t.steps.len()
                <= 100000,
        "schedule exceeds query budget"
    );
    Ok(())
}
