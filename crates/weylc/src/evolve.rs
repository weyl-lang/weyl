use crate::{
    CompileSession, aot,
    ibp::{IbpPlan, PivotWeights},
    mcp::McpSession,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};
use weyl_egraph::{SirRewriter, egraph::SATURATION_RULES};
use weyl_mcp::SessionBudget;
use weyl_tir::{
    TirKernel,
    tensor::{MachineProfile, MpoApply},
};

fn elapsed(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e9
}
fn median(mut samples: [f64; 3]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[1]
}

fn measure<T>(mut run: impl FnMut() -> Result<T>) -> Result<(f64, T)> {
    let mut times = [0.; 3];
    let mut last = None;
    for time in &mut times {
        let start = Instant::now();
        let result = run()?;
        *time = elapsed(start);
        last = Some(result);
    }
    Ok((median(times), last.unwrap()))
}

struct Trials {
    start: Instant,
    samples: Vec<Value>,
    best: f64,
    selected: Value,
}
impl Trials {
    fn new() -> Self {
        Self {
            start: Instant::now(),
            samples: vec![],
            best: f64::INFINITY,
            selected: Value::Null,
        }
    }
    fn record(&mut self, mode: &str, plan: Value, ns: f64, verified: bool) {
        if verified && ns < self.best {
            self.best = ns;
            self.selected = plan.clone();
        }
        self.samples.push(json!({"mode":mode,"plan":plan,"execution_ns":ns,"verified":verified,"wall_ms":elapsed(self.start)/1e6}));
    }
    fn report(self, online_ns: f64) -> Value {
        let mut comparison = Vec::new();
        let mut previous = 0.;
        let reference = self.samples[0]["execution_ns"].as_f64().unwrap();
        for mode in ["default", "heuristic", "grid", "query"] {
            let group: Vec<_> = self.samples.iter().filter(|v| v["mode"] == mode).collect();
            if group.is_empty() {
                continue;
            }
            let passed: Vec<_> = group.iter().filter(|v| v["verified"] == true).collect();
            let best = passed
                .iter()
                .filter_map(|v| v["execution_ns"].as_f64())
                .min_by(f64::total_cmp);
            let end = group.last().unwrap()["wall_ms"].as_f64().unwrap();
            comparison.push(json!({"mode":mode,"attempts":group.len(),"pass_rate":passed.len() as f64/group.len() as f64,"wall_ms":end-previous,"speedup":best.map(|t|reference/t)}));
            previous = end;
        }
        json!({"comparison":comparison,"offline_ms":previous,"online_ms":online_ns/1e6,"execution_ns":self.best,"attempts":self.samples,"published_bytes_equal":true})
    }
}
fn query(session: &mut McpSession, args: Value) -> Result<Value> {
    let result = session
        .call_tool("weyl.query", &args)
        .map_err(anyhow::Error::msg)?;
    ensure!(result["kind"] != "refused", "{result}");
    Ok(result)
}
fn ibp(source: Value, output: &Path) -> Result<Value> {
    let system = crate::ibp::system_from_json(source.clone())?;
    let mut trials = Trials::new();
    let default = IbpPlan::default();
    let (ns, base) = measure(|| default.reduce(&system))?;
    let published = serde_json::to_vec(&base.kernel)?;
    trials.record("default", json!(default), ns, true);
    let mut session = McpSession::new(
        "ibp.json",
        &serde_json::to_string(&source)?,
        SessionBudget::default(),
    )
    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let mut favored = 1usize;
    for (index, weight) in [0, 1, 4, 16, 64, 2, 8].into_iter().enumerate() {
        let mode = match index {
            0 => "heuristic",
            1..=4 => "grid",
            _ => "query",
        };
        let weight = if mode == "query" {
            favored.saturating_mul(weight)
        } else {
            weight
        };
        let mut plan = IbpPlan {
            pivot_weights: Some(PivotWeights {
                incidence: weight as u64,
                complexity: 16,
            }),
            minimum_fill: index % 2 == 0,
            ..Default::default()
        };
        if mode == "query" {
            let preview = query(
                &mut session,
                json!({"kind":"plan_preview","node":"ibp.reduce","params":plan}),
            )?;
            plan.pivot_order = serde_json::from_value(preview["estimate"]["pivot_order"].clone())?;
            plan.pivot_weights = None;
        }
        match measure(|| plan.reduce(&system)) {
            Ok((ns, reduced)) => {
                let valid = serde_json::to_vec(&reduced.kernel)? == published;
                if valid && ns < trials.best {
                    favored = weight.max(1);
                }
                trials.record(mode, json!(plan), ns, valid)
            }
            Err(_) => trials.record(mode, json!(plan), 0., false),
        }
    }
    let action = json!({"schema":"weyl.action","kind":"schedule.submit","graph":session.graph_id(),"budget":{},"plan":[{"node":"ibp.reduce","params":trials.selected}]});
    let result = session
        .call_tool("weyl.schedule.submit", &action)
        .map_err(anyhow::Error::msg)?;
    ensure!(
        result["result"]["status"] == "ok",
        "IBP publication failed: {result}"
    );
    let bytes = serde_json::to_vec(&result["result"])?;
    let log = session
        .call_tool("weyl.workspace", &json!({"operation":"log"}))
        .map_err(anyhow::Error::msg)?;
    let log = log["jsonl"].as_str().context("missing replay log")?;
    let start = Instant::now();
    let runs = crate::mcp::replay(log.as_bytes()).map_err(anyhow::Error::msg)?;
    let replayed = serde_json::to_vec(&runs.last().context("empty IBP replay")?.result)?;
    let online = elapsed(start);
    ensure!(bytes == replayed, "IBP publication changed");
    std::fs::write(output, serde_json::to_vec_pretty(&trials.selected)?)?;
    let mut report = trials.report(online);
    report["online_operation"] = json!("ibp_replay");
    report["publication_bytes"] = json!(bytes.len());
    Ok(report)
}
fn symbolic(file: &Path, output: &Path) -> Result<Value> {
    let compiler = CompileSession::from_file(file)?;
    let (model, _) = compiler.lower_sir().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let mut session = McpSession::new(
        "model.weyl",
        compiler.source_text(),
        SessionBudget::default(),
    )
    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let mut trials = Trials::new();
    let mut published = None;
    let mut priority: Vec<String> = SATURATION_RULES.iter().map(|s| s.to_string()).collect();
    let mut feedback = std::collections::BTreeMap::<String, i64>::new();
    for i in 0..8 {
        let mode = match i {
            0 => "default",
            1 => "heuristic",
            2..=5 => "grid",
            _ => "query",
        };
        match i {
            1 => priority.sort_by_key(|s| !s.contains("flatten")),
            2..=5 => priority.rotate_left(2),
            6.. => {
                priority = serde_json::from_value(trials.selected.clone())?;
                priority.sort_by_key(|s| std::cmp::Reverse(feedback.get(s).copied().unwrap_or(0)));
                if i == 7 {
                    priority.swap(0, 1);
                }
            }
            _ => {}
        }
        let rewriter = SirRewriter {
            priority: priority.clone(),
            ..Default::default()
        };
        let (ns, (candidate, proof)) = measure(|| Ok(rewriter.simplify(&model)))?;
        let bytes = serde_json::to_vec(&candidate)?;
        let mut valid = proof.verified && bytes == *published.get_or_insert_with(|| bytes.clone());
        if mode == "query" {
            let verdict = query(
                &mut session,
                json!({"kind":"rewrite_check","candidate":candidate}),
            )?;
            valid &= verdict["accepted"] == true;
        }
        if ns <= trials.best && valid {
            for step in &proof.steps {
                *feedback.entry(step.rule.clone()).or_default() += 1
            }
            for note in proof.remarks {
                *feedback.entry(note.rule).or_default() -= 1
            }
        }
        trials.record(mode, json!(priority), ns, valid);
    }
    let build = |session: &CompileSession| -> Result<Vec<u8>> {
        let report = session
            .run_pipeline()
            .map_err(|d| anyhow::anyhow!("{}", session.render_diagnostics(&d)))?;
        ensure!(
            report.status() == "completed",
            "symbolic build {}",
            report.status()
        );
        Ok(serde_json::to_vec(&(
            &report.tir_kernels,
            &report.series,
            &report.estimates,
            &report.critical,
            &report.effective,
            &report.observables,
        ))?)
    };
    let expected = build(&compiler)?;
    let selected = serde_json::to_vec_pretty(&trials.selected)?;
    let start = Instant::now();
    let mut online_session = CompileSession::from_file(file)?;
    online_session.rule_priority = serde_json::from_slice(&selected)?;
    let bytes = build(&online_session)?;
    let online = elapsed(start);
    ensure!(bytes == expected, "symbolic publication changed");
    std::fs::write(output, selected)?;
    let mut report = trials.report(online);
    report["online_operation"] = json!("symbolic_build");
    report["publication_bytes"] = json!(bytes.len());
    Ok(report)
}
fn numerical(kernel: TirKernel, output: &Path, profile: MachineProfile) -> Result<Value> {
    let exe = std::env::current_exe()?;
    let tools = weyl_mlir::aot::Toolchain::discover()?;
    let kernels = [("weyl_kernel_0", &kernel)];
    let dir = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let scratch = tempfile::Builder::new().prefix("explore").tempdir_in(dir)?;
    let mut session = McpSession::new(
        "numerical.json",
        &serde_json::to_string(&[&kernel])?,
        SessionBudget::default(),
    )
    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let mut trials = Trials::new();
    let mut best = None;
    for mode in ["default", "heuristic", "grid", "query"] {
        let mut params = aot::OptimizeParams {
            policy_targets: vec![],
            disable_refinement: mode != "query",
            machine_profile: None,
            candidates: vec![Default::default()],
            workloads: vec![aot::Workload {
                kernel: 0,
                input: vec![],
                seed: Some(42),
            }],
            objective: aot::Objective::ExecutionTime,
            repetitions: 12,
            wall_seconds: 60,
            resources: Default::default(),
        };
        match &kernel {
            TirKernel::Tensor(t) => {
                if mode == "heuristic" {
                    params.candidates[0].lowering.tensor_plan =
                        Some(weyl_tir::tensor::TensorPlan {
                            machine_profile: profile.clone(),
                            ..Default::default()
                        });
                }
                if mode == "grid" {
                    params.machine_profile = Some(profile.clone());
                }
                if mode == "query" {
                    let estimate = query(
                        &mut session,
                        json!({"kind":"plan_preview","node":"tensor.replan","params":{"machine_profile":profile}}),
                    )?;
                    let previous: weyl_mlir::artifact::CompileOptions =
                        serde_json::from_value(trials.selected.clone())?;
                    let mut proposal = previous.lowering.tensor_plan.unwrap_or_default();
                    if let Some(steps) = &proposal.tensor_steps
                        && steps == &t.steps
                    {
                        proposal.step_schedules = Some(serde_json::from_value(
                            estimate["estimate"][0]["step_schedules"].clone(),
                        )?);
                    }
                    params.candidates[0].lowering.tensor_plan = Some(proposal);
                    params.candidates[0].loops = weyl_mlir::artifact::LoopOptions::Unroll;
                }
            }
            TirKernel::MatVec { basis, .. } => {
                if mode == "grid" {
                    params.candidates = aot::grid();
                }
                if mode == "heuristic" && basis.dim() > 512 {
                    params.candidates[0].lowering.permutation =
                        weyl_mlir::lower::PermutationStorage::Compute;
                }
                if mode == "query" {
                    params.candidates = aot::grid();
                    let preview = query(
                        &mut session,
                        json!({"kind":"plan_preview","node":"aot.optimize","params":{"kernels":[0],"search":params}}),
                    )?;
                    let (i, _) = preview["estimate"]["resources"]
                        .as_array()
                        .context("missing resources")?
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, v)| v["constant_bytes"].as_u64())
                        .unwrap();
                    params.candidates = vec![params.candidates[i].clone()];
                }
            }
            _ => anyhow::bail!("expected tensor or matvec"),
        }
        let path = scratch.path().join(format!("{mode}.so"));
        let report = aot::isolated_search(&exe, &tools, &kernels, &path, &params)?;
        for m in report.measurements {
            if m.execution_ns < trials.best {
                best = Some(path.clone())
            }
            trials.record(mode, json!(m.plan), m.execution_ns, true);
        }
        for error in report.failures {
            trials.record(mode, json!({"error":error}), 0., false);
        }
    }
    let replay = scratch.path().join("replay.so");
    let start = Instant::now();
    aot::isolated_compile(
        &exe,
        &tools,
        &kernels,
        &replay,
        serde_json::from_value(trials.selected.clone())?,
        Default::default(),
        60000,
    )?;
    let online = elapsed(start);
    let bytes = std::fs::read(replay)?;
    ensure!(
        std::fs::read(best.context("no best artifact")?)? == bytes,
        "native publication changed"
    );
    std::fs::write(output, serde_json::to_vec_pretty(&trials.selected)?)?;
    let mut report = trials.report(online);
    report["online_operation"] = json!("native_compile");
    report["publication_bytes"] = json!(bytes.len());
    Ok(report)
}
pub fn explore(file: &Path, output: &Path, machine: Option<&Path>) -> Result<Value> {
    if file.extension().is_some_and(|s| s == "weyl") {
        return symbolic(file, output);
    }
    let value: Value = serde_json::from_slice(&std::fs::read(file)?)?;
    if value.get("relations").is_some() || value.get("propagators").is_some() {
        return ibp(value, output);
    }
    let profile = machine
        .map(|p| -> Result<MachineProfile> { Ok(serde_json::from_slice(&std::fs::read(p)?)?) })
        .transpose()?
        .unwrap_or_default();
    let kernel = if value.is_array() {
        let [k]: [TirKernel; 1] = serde_json::from_value(value)?;
        k
    } else {
        TirKernel::Tensor(
            serde_json::from_value::<MpoApply>(value)?
                .program()
                .map_err(anyhow::Error::msg)?,
        )
    };
    numerical(kernel, output, profile)
}
