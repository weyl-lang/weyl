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
        let mut candidates = self
            .base_graph
            .nodes
            .iter()
            .filter(|(_, n)| n.label == node || n.pass == node);
        let (_, selected) = candidates.next().context("unknown preview node")?;
        ensure!(
            candidates.next().is_none(),
            "ambiguous node `{node}`; specify a unique graph label"
        );
        let pass = selected.pass.as_str();
        HeuristicScheduler::new()
            .validate_step(pass, &params)
            .map_err(anyhow::Error::msg)?;
        let mut merged = selected.params.clone();
        if let Some(o) = merged.as_object_mut() {
            o.extend(
                params
                    .as_object()
                    .context("parameters must be an object")?
                    .clone(),
            )
        }
        match pass {
            "series.dlog_pade" => Ok(merged),
            "pcut.double" => {
                if let (Some(cylinder), Some(obj)) =
                    (self.sir.cylinder(), merged.as_object_mut())
                {
                    let colours = cylinder.group.order as usize / cylinder.subgroup.len();
                    let pure = obj["pure_order"].as_u64().unwrap_or(0);
                    let total = obj["total_order"].as_u64().unwrap_or(0);
                    obj.insert("group".into(), json!(cylinder.group.name));
                    obj.insert("subgroup".into(), json!(cylinder.subgroup));
                    obj.insert("bulk_gap".into(), json!(cylinder.bulk_gap));
                    obj.insert("coset_dimension".into(), json!(colours));
                    obj.insert(
                        "pinned_dimension".into(),
                        json!(cylinder.group.order as usize - colours),
                    );
                    obj.insert(
                        "rings".into(),
                        json!([[pure + 1, pure + 2], [total + 1, total + 2]]),
                    );
                }
                Ok(merged)
            }
            "oracle.double" => {
                if let (Some(cylinder), Some(obj)) =
                    (self.sir.cylinder(), merged.as_object_mut())
                {
                    let pure = obj["pure_order"].as_u64().unwrap_or(0);
                    let circumference = obj["circumference"].as_u64().unwrap_or(0) as u32;
                    obj.insert(
                        "hilbert_dimension".into(),
                        json!(cylinder.group.order.pow(2 * circumference)),
                    );
                    obj.insert("potts_length".into(), json!(pure + 1));
                }
                Ok(merged)
            }
            "sw.expand" | "pcut.operator" => {
                let declared = selected.params["order"]
                    .as_u64()
                    .context("missing expansion order")?;
                let order = merged["order"]
                    .as_u64()
                    .unwrap_or(declared)
                    .max(1)
                    .min(declared);
                Ok(
                    json!({"order":order, "declared_order":declared, "modes":selected.params["modes"], "max_terms":merged["max_terms"]}),
                )
            }
            "series.combine" => {
                let inputs = selected.params["inputs"]
                    .as_object()
                    .context("missing series inputs")?;
                Ok(json!({"input_count":inputs.len(), "inputs":inputs.keys().collect::<Vec<_>>()}))
            }
            "cluster.eval" => {
                let p: crate::pass::ClusterEvalParams = serde_json::from_value(merged)?;
                let &(declared, alternate) = self
                    .cluster_orders
                    .get(selected.label.as_str())
                    .context("missing total-order declaration")?;
                let limit = p.order_limit.unwrap_or(u32::MAX);
                let requested = p.order.unwrap_or(declared);
                ensure!(
                    requested <= declared,
                    "requested order exceeds declared order {declared}"
                );
                let order = requested.min(limit);
                let alt_order = if let Some(max) = alternate {
                    let requested = p.alt_order.unwrap_or(max);
                    ensure!(
                        requested <= max,
                        "requested alternate order exceeds declared alternate order {max}"
                    );
                    Some(requested.min(limit))
                } else {
                    None
                };
                let peak = order.max(alt_order.unwrap_or(0));
                ensure!(
                    order > 0 && p.threads != Some(0) && p.mem_gb != Some(0),
                    "positive order, memory and thread count required"
                );
                // Only the first expansion uses the session's (possibly rewritten) SIR.
                let primary = self
                    .base_graph
                    .nodes
                    .iter()
                    .find(|(_, n)| {
                        matches!(
                            n.pass.as_str(),
                            "cluster.eval" | "sw.expand" | "pcut.operator"
                        )
                    })
                    .is_some_and(|(_, n)| n.label == selected.label);
                let other;
                let sir = if primary {
                    &self.sir
                } else {
                    let name = selected.label.clone();
                    let source = self.source.clone();
                    let file = self.source_name.clone();
                    other = self.bounded(move || {
                        let checked = CompileSession::from_source(file, source).check();
                        Ok(weyl_hir::lower_sir_for_expand(&checked.hir, &name))
                    })?;
                    &other
                };
                let sites = sir
                    .terms
                    .iter()
                    .map(|t| t.local.factors.len())
                    .max()
                    .unwrap_or(0);
                let mut estimate = json!({
                    "order": order,
                    "declared_order": declared,
                    "templates": sir.terms.len(),
                    "cluster_sites_upper_bound": sites.saturating_mul(peak as usize),
                    "word_upper_bound": (sir.terms.len() as u64).saturating_pow(peak),
                });
                if let Some(alt) = alt_order {
                    estimate["alt_order"] = json!(alt);
                    estimate["declared_alt_order"] = json!(alternate);
                }
                Ok(estimate)
            }
            "oracle.ed" => {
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
            // Every registered pass exposes its validated effective parameters.
            _ => Ok(merged),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_checks_both_orders_before_applying_the_limit() {
        let source = include_str!("../../../../examples/toric_boundary.weyl");
        let session = McpSession::new("toric.weyl", source, SessionBudget::default()).unwrap();
        let plan = session
            .preview("H_eff", json!({"order": 2, "order_limit": 4}))
            .unwrap();
        assert_eq!(plan["order"], 2);
        assert_eq!(plan["alt_order"], 4);
        assert_eq!(plan["declared_alt_order"], 10);
        let primary = session
            .preview("cluster.eval", json!({"order": 4, "alt_order": 0}))
            .unwrap();
        assert_eq!(plan["word_upper_bound"], primary["word_upper_bound"]);
        assert_eq!(
            plan["cluster_sites_upper_bound"],
            primary["cluster_sites_upper_bound"]
        );
        assert!(
            session
                .preview("H_eff", json!({"alt_order": 11, "order_limit": 4}))
                .is_err()
        );
    }

    #[test]
    fn preview_uses_the_selected_operator_order() {
        let source = include_str!("../../../../examples/chained_operator.weyl");
        let session = McpSession::new("chain.weyl", source, SessionBudget::default()).unwrap();
        for (label, pass) in [("First", "sw.expand"), ("Second", "pcut.operator")] {
            assert_eq!(
                session.preview(label, json!({})).unwrap()["declared_order"],
                2
            );
            assert_eq!(
                session.preview(pass, json!({"order": 1})).unwrap()["order"],
                1
            );
        }
    }

    #[test]
    fn preview_resolves_graph_labels_and_rejects_ambiguous_methods() {
        let source = include_str!("../../../../examples/combined_series.weyl")
            .split_once("given D")
            .unwrap()
            .0
            .replace("SW of", "pCUT of");
        let session = McpSession::new("preview.weyl", &source, SessionBudget::default()).unwrap();
        assert!(
            session
                .preview("cluster.eval", json!({}))
                .unwrap_err()
                .to_string()
                .contains("ambiguous")
        );
        assert_eq!(session.preview("First", json!({})).unwrap()["order"], 4);
        assert_eq!(session.preview("Other", json!({})).unwrap()["order"], 5);
        assert_eq!(session.preview("Sum", json!({})).unwrap()["input_count"], 2);
    }
}
