use super::*;
use anyhow::{Context, Result, ensure};
use weyl_mcp::{QueryRequest, QueryResponse};
impl McpSession {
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
                if let QueryRequest::ExplainDecision { .. } = request {
                    QueryResponse::ExplainDecision {
                        run_id,
                        remarks: records.iter().flat_map(|r| r.remarks.clone()).collect(),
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
        scheduler
            .validate_step(node, &params)
            .map_err(anyhow::Error::msg)?;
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
                let l = p.size_l.context("missing size_l")?;
                let w = p.height_w.context("missing height_w")?;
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
            _ => anyhow::bail!("unsupported preview"),
        }
    }
}
