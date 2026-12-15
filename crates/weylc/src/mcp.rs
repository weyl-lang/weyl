//! The LLM sandbox (`weylc mcp`).
//!
//! An [`McpSession`] manages a workspace and its active compiler state. A client can
//! read statistics, submit schedules within the passes' parameter schemas, and propose
//! SIR rewrites that take effect only after the trusted equivalence check. There is no
//! tool that writes a term or a coefficient. Every action is validated and budget-checked
//! before it reaches the Pass Manager, and every accepted action is appended to the
//! replay log, from which [`replay`] reproduces the run without a client.
//!
//! [`serve`] speaks the Model Context Protocol over a line-delimited JSON-RPC stream.

use std::io::{BufRead, Write};
#[cfg(feature = "mlir")]
use std::time::Duration;
use std::time::Instant;

use serde_json::{Value, json};
use weyl_hir::{DeriveGraph, SirModel};
use weyl_mcp::replay::{ReplayEntry, ReplayHeader, ReplayWriter, input_hash, read_log};
use weyl_mcp::sha256::sha256_hex;
use weyl_mcp::{
    ACTION_SCHEMA, ActionBudget, ActionEnvelope, ActionHandler, ActionKind, PlannedStep,
    SessionBudget, TelemetryRecord,
};
use weyl_oracle::Verdict;
use weyl_syntax::{DiagCode, Diagnostic};

use crate::driver::{CompileSession, PipelineReport, PlanOverrides};
use crate::pass::{HeuristicScheduler, coefficient_cache_dir};

mod evidence;
mod ibp;
mod neural;
mod numerical;
mod query;
mod workspace;
use evidence::claims;

/// One accepted action and what it produced.
#[derive(Debug, Clone)]
pub struct RunRecord {
    pub run_id: String,
    pub kind: ActionKind,
    pub telemetry: Vec<TelemetryRecord>,
    /// The canonical result document: everything the run determined, and nothing that
    /// depends on the clock.
    pub result: Value,
    pub result_sha256: String,
    pub graph: Option<DeriveGraph>,
}

/// Why an action was refused. Refused actions are not logged and cost nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal(pub String);

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

struct NeuralSession {
    runtime: weyl_neural_rt::Runtime,
    configurations: Vec<weyl_neural_rt::Configuration>,
    summary: Value,
}

pub struct McpSession {
    files: std::collections::BTreeMap<String, McpSession>,
    entries: Vec<ReplayEntry>,
    compile: CompileSession,
    previous: Option<PipelineReport>,
    query_busy: std::sync::Arc<std::sync::atomic::AtomicBool>,
    source: String,
    ibp: Option<weyl_tir::ibp::IbpSystem>,
    neural: Option<NeuralSession>,
    numerical: Option<Vec<weyl_tir::TirKernel>>,
    ibp_reports: std::collections::BTreeMap<String, Value>,
    source_name: String,
    source_sha256: String,
    graph_id: String,
    budget: SessionBudget,
    actions_used: u32,
    wall_ms_used: u64,
    cpu_ms_used: u64,
    runs: Vec<RunRecord>,
    /// The templates in force: the lowered ones, or an accepted rewrite of them.
    sir: SirModel,
    base_graph: DeriveGraph,
    rewrites_accepted: u32,
    rules: std::collections::BTreeMap<String, weyl_egraph::SirRule>,
    log: Option<ReplayWriter<Box<dyn Write + Send>>>,
    /// Proof sessions of the Lean backend.
    lean: crate::lean_tools::LeanTools,
    #[cfg(feature = "mlir")]
    native_reports: std::collections::BTreeMap<String, Value>,
    /// Where this session's native artifacts live; created on first use and removed,
    /// with every artifact in it, when the session ends.
    #[cfg(feature = "mlir")]
    native_dir: Option<weyl_mlir::artifact::Scratch>,
}

/// CPU time of this process so far, in milliseconds (user + system).
/// CPU charged to the session so far: this process's own user and system time plus
/// that of every child it has reaped (compiler toolchain runs and the supervised
/// native worker, together with the descendants they reaped).
///
/// Child time is counted on purpose, since that work is done for the session. It is
/// attributed per run by differencing around each run, which is exact because every
/// child a run starts is reaped before the run returns: `Toolchain::execute` waits for
/// its tool, and the worker supervisor kills and waits for its process group. No
/// child outlives the run that started it, so no charge lands on a later run.
fn process_cpu_ms() -> Option<u64> {
    #[cfg(unix)]
    {
        fn used(who: libc::c_int) -> Option<u64> {
            // SAFETY: rusage is plain integers, for which all-zero bytes are valid.
            let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
            // SAFETY: getrusage writes only into the struct passed to it.
            if unsafe { libc::getrusage(who, &mut usage) } != 0 {
                return None;
            }
            let ms =
                |t: libc::timeval| (t.tv_sec as u64).saturating_mul(1000) + t.tv_usec as u64 / 1000;
            Some(ms(usage.ru_utime).saturating_add(ms(usage.ru_stime)))
        }
        Some(used(libc::RUSAGE_SELF)?.saturating_add(used(libc::RUSAGE_CHILDREN)?))
    }
    #[cfg(not(unix))]
    None
}

fn resident_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let pages = std::fs::read_to_string("/proc/self/statm")
            .ok()?
            .split_whitespace()
            .nth(1)?
            .parse::<u64>()
            .ok()?;
        // SAFETY: sysconf reads a constant without touching Rust-managed memory.
        let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        (size > 0).then(|| pages.saturating_mul(size as u64))
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn dir_bytes(path: &std::path::Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(path) else {
        return 0;
    };
    entries
        .flatten()
        .map(|e| match e.metadata() {
            Ok(m) if m.is_dir() => dir_bytes(&e.path()),
            Ok(m) => m.len(),
            Err(_) => 0,
        })
        .sum()
}

fn unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn verdict_json(v: &Verdict) -> Value {
    match v {
        Verdict::Pass => json!({ "verdict": "pass" }),
        Verdict::Fail(d) => {
            let mut doc = json!({
                "verdict": "fail",
                "observable": d.observable,
                "message": d.message,
                "residual_slope": d.residual_slope,
                "expected_slope": d.expected_slope,
                "first_bad_order": d.first_bad_order,
            });
            if let Some(ce) = &d.counterexample {
                doc["counterexample"] = json!(ce);
            }
            doc
        }
        Verdict::Inconclusive { reason, .. } => {
            json!({ "verdict": "inconclusive", "reason": reason })
        }
    }
}

fn nodes_json(graph: &DeriveGraph) -> Vec<Value> {
    graph
        .nodes
        .iter()
        .map(|(_, n)| {
            json!({
                "label": n.label,
                "pass": n.pass,
                "state": n.state,
                "err": n.out_err.to_string(),
            })
        })
        .collect()
}

fn numerical_kernels(kernels: &[weyl_tir::TirKernel]) -> Vec<Value> {
    use weyl_tir::TirKernel;
    kernels.iter().enumerate().map(|(index, kernel)| {
        let mut value = match kernel {
            TirKernel::Tensor(program) => json!({ "kind": "tensor", "program": program, "input_len": program.input_len().ok(), "output_len": program.output_len().ok() }),
            TirKernel::AffineMap(map) => json!({
                "kind": "affine_map", "name": map.name,
                "input_len": map.inputs.len(), "output_len": map.outputs.len(),
                "inputs": map.inputs, "outputs": map.outputs, "error": map.err.to_string(), "sdp": map.sdp,
                "nonzeros": map.rows.iter().map(|r| r.len()).sum::<usize>(),
            }),
            TirKernel::MatVec { basis, terms, precision } => json!({
                "kind": "matvec",
                "input_len": basis.dim() * kernel.matvec_planes().unwrap_or(1),
                "output_len": basis.dim() * kernel.matvec_planes().unwrap_or(1),
                "planes": kernel.matvec_planes(),
                "terms": terms.len(), "precision": format!("{precision:?}"), "sector": basis.label,
            }),
            TirKernel::SeriesTable { var, coeffs, err } => json!({
                "kind": "series", "input_len": 1, "output_len": 1,
                "coefficients": coeffs.len(), "variables": [var], "error": err.to_string(),
            }),
            TirKernel::MultiSeriesTable { vars, terms, err } => json!({
                "kind": "multi_series", "input_len": vars.len(), "output_len": 1,
                "terms": terms.len(), "variables": vars, "error": err.to_string(),
            }),
            TirKernel::OperatorSeries { operator, vars, terms, err } => json!({
                "kind": "operator_series", "input_len": vars.len(), "output_len": 1,
                "terms": terms.len(), "variables": vars, "error": err.to_string(),
                "operator": operator,
            }),
        };
        value["index"] = json!(index);
        value["symbol"] = json!(format!("weyl_kernel_{index}"));
        value
    }).collect()
}

/// The canonical result of a pipeline run.
fn result_document(run_id: &str, outcome: &Result<PipelineReport, Vec<Diagnostic>>) -> Value {
    match outcome {
        Ok(report) => {
            let mut doc = json!({
                "run_id": run_id,
                "status": report.status(),
                "nodes": nodes_json(&report.graph),
                "kernels": numerical_kernels(&report.tir_kernels),
                "series": report.series.iter().map(|s| {
                    let mut series = json!({
                        "name": s.name,
                        "source": s.source,
                        "at": s.fixed,
                        "series": s.kernel.format_series(),
                    });
                    if let Some(slice) = &s.slice {
                        series["slice"] = json!(slice);
                    }
                    series
                }).collect::<Vec<_>>(),
                "estimates": report.estimates.iter().map(|e| json!({
                    "name": e.name,
                    "agreed_rational": e.agreed_rational.as_ref().map(ToString::to_string),
                    "certified_bound": e.certified_bound.as_ref().map(|b| json!({ "bound": b.bound, "source": b.source })),
                    "value": e.value,
                    "spread": e.spread,
                    "family_size": e.family_size,
                    "method": e.method,
                    "err": e.err.to_string(),
                })).collect::<Vec<_>>(),
                "verdicts": report.verdicts.iter().map(|(oracle, v)| {
                    let mut doc = verdict_json(v);
                    doc["oracle"] = json!(oracle);
                    doc
                }).collect::<Vec<_>>(),
                "pending": report.pending()
                    .map(|r| json!({ "node": r.node, "hints": r.hints }))
                    .collect::<Vec<_>>(),
            });
            // Absent rather than empty, so that sessions recorded before fixed-point
            // estimates existed replay byte for byte.
            if !report.critical.is_empty() {
                doc["critical_slices"] = json!(report.critical.iter().map(|c| {
                let mut doc = json!({
                    "point": c.point,
                    "source": c.source,
                    "var": c.var,
                    "at": c.at.iter().map(|(n, v)| json!([n, v.to_string()])).collect::<Vec<_>>(),
                    "coefficients": c.coeffs.iter().map(ToString::to_string).collect::<Vec<_>>(),
                    "slice_err": c.err.to_string(),
                    "estimate_err": c.estimate_err.to_string(),
                    "stage_a_orders": c.stage_a_orders,
                });
                match &c.outcome {
                    Ok(est) => {
                        doc["x_c"] = json!(est.x_c);
                        doc["x_c_spread"] = json!(est.x_c_spread);
                        doc["z_nu"] = json!(est.z_nu);
                        doc["z_nu_spread"] = json!(est.z_nu_spread);
                        doc["family"] = json!(est.family);
                        doc["rejected"] = json!(est.rejected);
                    }
                    Err(why) => doc["error"] = json!(why),
                }
                doc
            }).collect::<Vec<_>>());
            }
            doc
        }
        Err(diags) => json!({
            "run_id": run_id,
            "status": "failed",
            "diagnostics": diags.iter().map(|d| json!({
                "code": format!("{:?}", d.code),
                "message": d.message,
                "notes": d.notes,
            })).collect::<Vec<_>>(),
        }),
    }
}

impl McpSession {
    /// Start a session on a program. The program must type-check.
    pub fn new(
        source_name: &str,
        source: &str,
        budget: SessionBudget,
    ) -> Result<Self, Vec<Diagnostic>> {
        let bad_input = |message: String| vec![Diagnostic::error(DiagCode::E0002, message)];
        let numerical = if source.trim_start().starts_with('[') {
            let kernels: Vec<weyl_tir::TirKernel> = serde_json::from_str(source)
                .map_err(|error| bad_input(format!("TIR input: {error}")))?;
            if kernels.is_empty() {
                return Err(bad_input("TIR input has no kernels".into()));
            }
            for kernel in &kernels {
                kernel.validate_numerical_shape().map_err(bad_input)?;
            }
            Some(kernels)
        } else {
            None
        };
        let (ibp, neural) = if source.trim_start().starts_with('{') {
            let value: Value = serde_json::from_str(source)
                .map_err(|error| bad_input(format!("numerical input: {error}")))?;
            if let Some(job) = value.get("neural") {
                if value.as_object().is_none_or(|object| object.len() != 1) {
                    return Err(bad_input(
                        "a neural input contains only its `neural` workload".into(),
                    ));
                }
                let mut job: crate::neural::NeuralJob = serde_json::from_value(job.clone())
                    .map_err(|error| bad_input(format!("neural input: {error}")))?;
                if let Some(gates) = job.gates.take() {
                    job.apply_weyl_gates(&gates)
                        .map_err(|error| bad_input(error.to_string()))?;
                }
                let summary = job.summary();
                let runtime = job
                    .runtime
                    .build()
                    .map_err(|error| bad_input(error.to_string()))?;
                (
                    None,
                    Some(NeuralSession {
                        runtime,
                        configurations: job.configurations,
                        summary,
                    }),
                )
            } else {
                let system = crate::ibp::system_from_json(value)
                    .map_err(|error| bad_input(format!("IBP input: {error:#}")))?;
                (Some(system), None)
            }
        } else {
            (None, None)
        };
        let compile = CompileSession::from_source(
            source_name,
            if ibp.is_some() || neural.is_some() || numerical.is_some() {
                "model Numerical workload\n"
            } else {
                source
            },
        );
        let (sir, mut base_graph) = compile.lower_sir()?;
        if let Some(system) = &ibp {
            base_graph = DeriveGraph::default();
            base_graph.add_node(weyl_hir::PassNode {
                pass: "ibp.reduce".into(),
                label: system.name.as_str().into(),
                params: json!({}),
                out_err: weyl_types::Err::exact(),
                state: Default::default(),
            });
        }
        if let Some(job) = &neural {
            base_graph = DeriveGraph::default();
            base_graph.add_node(weyl_hir::PassNode {
                pass: "neural.evaluate".into(),
                label: job.runtime.committee.name().into(),
                params: json!({}),
                out_err: job.runtime.grade(),
                state: Default::default(),
            });
        }
        if let Some(kernels) = &numerical {
            base_graph = DeriveGraph::default();
            base_graph.add_node(weyl_hir::PassNode {
                pass: "aot.optimize".into(),
                label: "native kernels".into(),
                params: json!({}),
                out_err: numerical::grade(kernels),
                state: Default::default(),
            });
        }
        let source_sha256 = sha256_hex(source.as_bytes());
        let stem = std::path::Path::new(source_name)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("program");
        Ok(Self {
            files: Default::default(),
            entries: Vec::new(),
            graph_id: format!("{stem}@{}", &source_sha256[..6]),
            compile,
            previous: None,
            query_busy: Default::default(),
            source: source.to_string(),
            ibp,
            neural,
            numerical,
            ibp_reports: Default::default(),
            source_name: source_name.to_string(),
            source_sha256,
            budget,
            actions_used: 0,
            wall_ms_used: 0,
            cpu_ms_used: 0,
            runs: Vec::new(),
            sir,
            base_graph,
            rewrites_accepted: 0,
            rules: Default::default(),
            log: None,
            lean: crate::lean_tools::LeanTools::from_weyl_source(source),
            #[cfg(feature = "mlir")]
            native_reports: std::collections::BTreeMap::new(),
            #[cfg(feature = "mlir")]
            native_dir: None,
        })
    }

    /// Append every accepted action to `out` from now on.
    pub fn log_to(&mut self, out: Box<dyn Write + Send>) -> std::io::Result<()> {
        let header = ReplayHeader::new(&self.source_name, &self.source, self.budget.clone());
        self.log = Some(ReplayWriter::start(out, &header)?);
        Ok(())
    }

    pub fn graph_id(&self) -> &str {
        &self.graph_id
    }

    pub fn runs(&self) -> &[RunRecord] {
        &self.runs
    }

    fn wall_ms_left(&self) -> u64 {
        self.budget
            .wall_minutes
            .saturating_mul(60_000)
            .saturating_sub(self.wall_ms_used)
    }

    fn cpu_ms_left(&self) -> u64 {
        ((self.budget.cpu_hours * 3_600_000.0) as u64).saturating_sub(self.cpu_ms_used)
    }

    fn disk_bytes_used(&self) -> u64 {
        #[cfg(feature = "mlir")]
        let native: u64 = self
            .files
            .values()
            .chain([self])
            .flat_map(|s| s.native_reports.values())
            .filter_map(|r| {
                std::path::Path::new(r["artifact"].as_str()?)
                    .parent()
                    .map(dir_bytes)
            })
            .sum();
        #[cfg(not(feature = "mlir"))]
        let native = 0;
        coefficient_cache_dir()
            .map_or(0, |d| dir_bytes(&d))
            .saturating_add(native)
    }

    pub fn budget_status(&self) -> Value {
        json!({
            "cpu_hours": { "limit": self.budget.cpu_hours, "left": self.cpu_ms_left() as f64 / 3_600_000.0 },
            "wall_minutes": { "limit": self.budget.wall_minutes, "left": self.wall_ms_left() as f64 / 60_000.0 },
            "memory_gb": { "limit": self.budget.max_mem_gb },
            "disk_gb": {
                "limit": self.budget.max_disk_gb,
                "used": self.disk_bytes_used() as f64 / (1u64 << 30) as f64,
            },
            "actions": { "limit": self.budget.max_actions, "left": self.budget.max_actions - self.actions_used },
        })
    }

    /// The checks every action passes before anything runs: schema, graph identity, and
    /// the session's remaining budget. Returns the budget the action will run under.
    fn admit(&self, action: &ActionEnvelope) -> Result<SessionBudget, Refusal> {
        action.validate().map_err(Refusal)?;
        if action.graph != self.graph_id {
            return Err(Refusal(format!(
                "the action addresses graph `{}`, this session holds `{}`",
                action.graph, self.graph_id
            )));
        }
        if self.actions_used >= self.budget.max_actions {
            return Err(Refusal(format!(
                "the session's {} actions are used up",
                self.budget.max_actions
            )));
        }
        let wall_left = self.wall_ms_left();
        let wall = action
            .budget
            .wall_minutes
            .map_or(wall_left, |m| m.saturating_mul(60_000));
        if wall > wall_left {
            return Err(Refusal(format!(
                "the action asks for {wall} wall-clock milliseconds; {wall_left} are left"
            )));
        }
        let cpu_left_ms = self.cpu_ms_left();
        let cpu_left = cpu_left_ms as f64 / 3_600_000.0;
        let cpu = action.budget.cpu_hours.unwrap_or(cpu_left);
        if cpu > cpu_left {
            return Err(Refusal(format!(
                "the action asks for {cpu} CPU hours; {cpu_left:.6} are left ({cpu_left_ms} ms)"
            )));
        }
        let mem = action.budget.max_mem_gb.unwrap_or(self.budget.max_mem_gb);
        if mem > self.budget.max_mem_gb {
            return Err(Refusal(format!(
                "the action asks for {mem} GB of memory; the session allows {}",
                self.budget.max_mem_gb
            )));
        }
        if self.disk_bytes_used() >> 30 >= u64::from(self.budget.max_disk_gb) {
            return Err(Refusal(format!(
                "the session's {} GB of disk are used up",
                self.budget.max_disk_gb
            )));
        }
        if wall == 0 || cpu <= 0.0 {
            return Err(Refusal("no wall-clock or CPU time is left".to_string()));
        }
        Ok(SessionBudget {
            cpu_hours: cpu,
            wall_minutes: wall.div_ceil(60_000),
            action_wall_ms: Some(wall),
            max_mem_gb: mem,
            max_actions: self.budget.max_actions - self.actions_used,
            max_disk_gb: self.budget.max_disk_gb,
        })
    }

    /// Book an accepted action: budget, log, run list.
    fn record(
        &mut self,
        action: ActionEnvelope,
        candidate: Option<Value>,
        result: Value,
        telemetry: Vec<TelemetryRecord>,
        graph: Option<DeriveGraph>,
        started: (Instant, Option<u64>),
    ) -> Result<&RunRecord, Refusal> {
        let run_id = result["run_id"].as_str().unwrap_or_default().to_string();
        let result_sha256 = sha256_hex(result.to_string().as_bytes());
        let previous = self
            .runs
            .last()
            .map_or(String::new(), |r| r.result_sha256.clone());
        let (candidate, selected_plan) = if action.kind == ActionKind::ScheduleSubmit {
            (None, candidate)
        } else {
            (candidate, None)
        };
        let entry = ReplayEntry {
            selected_plan: selected_plan.clone(),
            seq: self.runs.len() as u64 + 1,
            unix_ms: unix_ms(),
            input_sha256: input_hash(
                &self.source_sha256,
                &previous,
                &action,
                candidate.as_ref().or(selected_plan.as_ref()),
            ),
            action: action.clone(),
            candidate,
            run_id: run_id.clone(),
            result_sha256: result_sha256.clone(),
        };
        if let Some(log) = &mut self.log {
            log.append(&entry)
                .map_err(|e| Refusal(format!("the replay log could not be written: {e}")))?;
        }
        self.entries.push(entry);
        let wall = started.0.elapsed().as_millis() as u64;
        self.wall_ms_used += wall;
        // Without a CPU clock, charge every core for the whole wall time.
        self.cpu_ms_used += match (started.1, process_cpu_ms()) {
            (Some(before), Some(after)) => after.saturating_sub(before),
            _ => wall * std::thread::available_parallelism().map_or(1, |n| n.get() as u64),
        };
        self.actions_used += 1;
        self.runs.push(RunRecord {
            run_id,
            kind: action.kind,
            telemetry,
            result,
            result_sha256,
            graph,
        });
        Ok(self.runs.last().expect("just pushed"))
    }

    fn next_run_id(&self) -> String {
        format!("r-{:06}", self.runs.len() + 1)
    }

    /// `weyl.schedule.submit`: validate a plan, run it, and return its record.
    pub fn submit(&mut self, action: ActionEnvelope) -> Result<&RunRecord, Refusal> {
        self.submit_saved(action, None)
    }

    fn submit_saved(
        &mut self,
        action: ActionEnvelope,
        saved: Option<Value>,
    ) -> Result<&RunRecord, Refusal> {
        #[cfg(not(feature = "mlir"))]
        let _ = &saved;
        if action.kind != ActionKind::ScheduleSubmit {
            return Err(Refusal("not a schedule.submit action".to_string()));
        }
        let budget = self.admit(&action)?;
        if self.numerical.is_some() {
            #[cfg(feature = "tilelang")]
            if let [step] = action.plan.as_slice()
                && step.node == "tensor.replan"
                && step.params.get("backend").is_some()
            {
                let started = (Instant::now(), process_cpu_ms());
                let replaying = saved.is_some();
                let (kernel, a) = self
                    .device_plan(step.params.clone(), saved, false)
                    .map_err(|e| Refusal(e.to_string()))?;
                if a.layout.elements as u64 * 8 > u64::from(budget.max_mem_gb) << 30 {
                    return Err(Refusal("GPU workspace exceeds action memory budget".into()));
                }
                let report = if replaying {
                    None
                } else {
                    let deadline = started.0 + std::time::Duration::from_millis(budget.wall_ms());
                    Some(
                        crate::gpu::run_selected(
                            a.clone(),
                            deadline,
                            (budget.max_mem_gb as usize) << 30,
                        )
                        .map_err(|e| Refusal(e.to_string()))?,
                    )
                };
                let run_id = self.next_run_id();
                let mut telemetry = TelemetryRecord::done(
                    &run_id,
                    "tensor.replan",
                    &a.plan.output_error(),
                    started.0.elapsed().as_millis() as u64,
                );
                telemetry.ir.layer = "TIR".into();
                telemetry.remarks.push(json!({"kernel":kernel,"device_bytes":a.layout.elements*8,"launches":a.launches,"step_schedules":a.plan.schedules}));
                if let Some(report) = report {
                    telemetry.remarks.push(json!({"gpu_report":report}));
                }
                let result = json!({"run_id":run_id,"status":"completed","kernel":kernel,"gpu":a});
                return self.record(
                    action,
                    Some(json!(a)),
                    result,
                    vec![telemetry],
                    None,
                    started,
                );
            }
            return self.submit_numerical(action, saved, budget);
        }
        if self.neural.is_some() {
            return self.submit_neural(action, budget);
        }
        if self.ibp.is_some() {
            return self.submit_ibp(action, saved, budget);
        }
        let scheduler = HeuristicScheduler::new();
        let mut overrides = PlanOverrides::new();
        #[cfg(feature = "mlir")]
        let mut native = None;
        for step in &action.plan {
            scheduler
                .validate_step(&step.node, &step.params)
                .map_err(Refusal)?;
            #[cfg(feature = "mlir")]
            if step.node == "aot.optimize" {
                if native.is_some()
                    || action
                        .plan
                        .last()
                        .is_none_or(|last| last.node != "aot.optimize")
                {
                    return Err(Refusal(
                        "aot.optimize must appear once, as the final step".into(),
                    ));
                }
                let params: crate::aot::NativeSchedule =
                    serde_json::from_value(step.params.clone())
                        .map_err(|e| Refusal(e.to_string()))?;
                if u64::from(params.search.wall_seconds) > (budget.wall_ms() / 1000) {
                    return Err(Refusal(
                        "native search exceeds the action's wall-time budget".into(),
                    ));
                }
                let requested = params.search.resources;
                if f64::from(requested.cpu_seconds) > budget.cpu_hours * 3600.0
                    || requested.memory_bytes > (u64::from(budget.max_mem_gb) << 30)
                    || requested.disk_bytes
                        > (u64::from(budget.max_disk_gb) << 30)
                            .saturating_sub(self.disk_bytes_used())
                {
                    return Err(Refusal(
                        "native resource request exceeds the action or session budget".into(),
                    ));
                }
                native = Some(params);
                continue;
            }
            if !self
                .base_graph
                .nodes
                .iter()
                .any(|(_, n)| n.pass == step.node.as_str())
            {
                return Err(Refusal(format!(
                    "the derivation graph has no `{}` node",
                    step.node
                )));
            }
            if overrides
                .insert(step.node.clone(), step.params.clone())
                .is_some()
            {
                return Err(Refusal(format!(
                    "the plan lists `{}` more than once",
                    step.node
                )));
            }
        }
        let started = (Instant::now(), process_cpu_ms());
        let run_id = self.next_run_id();
        for target in &action.targets {
            if !self
                .base_graph
                .nodes
                .iter()
                .any(|(_, n)| n.pass == target.as_str() || n.label == target.as_str())
            {
                return Err(Refusal(format!("unknown target {target}")));
            }
        }
        let outcome = self.compile.run_targets(
            &run_id,
            &overrides,
            budget.clone(),
            Some(&self.sir),
            &action.targets,
            self.previous.as_ref(),
        );
        let result = result_document(&run_id, &outcome);
        #[cfg(feature = "mlir")]
        let (result, saved_native) = if let (Some(mut params), Ok(report)) = (native, &outcome) {
            let mut result = result;
            let remaining =
                Duration::from_millis(budget.wall_ms()).saturating_sub(started.0.elapsed());
            let cpu_ms = match (started.1, process_cpu_ms()) {
                (Some(before), Some(after)) => after.saturating_sub(before),
                _ => {
                    started.0.elapsed().as_millis() as u64
                        * std::thread::available_parallelism().map_or(1, |n| n.get() as u64)
                }
            };
            let cpu_left = ((budget.cpu_hours * 3_600_000.0) as u64).saturating_sub(cpu_ms) / 1000;
            params.search.resources.cpu_seconds = params
                .search
                .resources
                .cpu_seconds
                .min(cpu_left.min(u64::from(u32::MAX)) as u32);
            params.search.resources.disk_bytes =
                params.search.resources.disk_bytes.min(
                    (u64::from(budget.max_disk_gb) << 30).saturating_sub(self.disk_bytes_used()),
                );
            let native_result =
                self.run_native(&run_id, &report.tir_kernels, &params, saved, remaining);
            let native_result = match native_result {
                Ok(value) => value,
                Err(e) => json!({ "error": e.to_string() }),
            };
            if native_result.get("error").is_some() {
                result["status"] = json!("failed");
            }
            result["aot"] = native_result.clone();
            (result, Some(native_result))
        } else {
            (result, None)
        };
        #[cfg(not(feature = "mlir"))]
        let saved_native = None;
        let (telemetry, graph) = match outcome {
            Ok(mut report) => {
                let data = (
                    std::mem::take(&mut report.telemetry),
                    Some(report.graph.clone()),
                );
                self.previous = Some(report);
                data
            }
            Err(_) => (Vec::new(), None),
        };
        self.record(action, saved_native, result, telemetry, graph, started)
    }

    #[cfg(feature = "mlir")]
    fn run_native(
        &mut self,
        run_id: &str,
        kernels: &[weyl_tir::TirKernel],
        params: &crate::aot::NativeSchedule,
        saved: Option<Value>,
        remaining: Duration,
    ) -> anyhow::Result<Value> {
        use weyl_mlir::artifact::{CompileOptions, Scratch};
        let mut exported = std::collections::BTreeSet::new();
        if let Some(i) = params.kernels.iter().find(|i| !exported.insert(**i)) {
            anyhow::bail!("kernel {i} is exported more than once");
        }
        let names: Vec<_> = params
            .kernels
            .iter()
            .map(|i| format!("weyl_kernel_{i}"))
            .collect();
        let selected: Vec<_> = params
            .kernels
            .iter()
            .zip(&names)
            .map(|(i, name)| {
                kernels
                    .get(*i)
                    .map(|k| (name.as_str(), k))
                    .ok_or_else(|| anyhow::anyhow!("no kernel {i}"))
            })
            .collect::<anyhow::Result<_>>()?;
        // Workloads name TIR kernels, as `kernels` does; the search addresses the
        // exported artifact, whose entry points are numbered by position in `kernels`.
        let mut search = params.search.clone();
        for workload in &mut search.workloads {
            workload.kernel = params
                .kernels
                .iter()
                .position(|i| *i == workload.kernel)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "a workload names kernel {}, which `kernels` does not export",
                        workload.kernel
                    )
                })?;
        }
        if self.native_dir.is_none() {
            self.native_dir = Some(Scratch::with_prefix(&std::env::temp_dir(), "weyl-native")?);
        }
        let root = self.native_dir.as_ref().expect("just created").path();
        // Reported artifacts stay until the session ends with the session directory.
        let dir = Scratch::with_prefix(root, "run")?.keep();
        let output = dir.join("kernels.so");
        let mut tools = weyl_mlir::aot::Toolchain::discover()?;
        tools.deadline = Some(Instant::now() + remaining);
        if let Some(saved) = saved {
            if saved.get("error").is_some() {
                return Ok(saved);
            }
            let options: CompileOptions = serde_json::from_value(saved["selected"].clone())?;
            let usage = crate::aot::isolated_compile(
                &std::env::current_exe()?,
                &tools,
                &selected,
                &output,
                options.clone(),
                params.search.resources,
                remaining.as_millis().min(u128::from(u64::MAX)) as u64,
            )?;
            self.native_reports.insert(
                run_id.into(),
                json!({ "artifact": output, "replayed": true, "selected": options, "usage": usage }),
            );
            return Ok(saved);
        }
        if self.numerical.is_some()
            && let Some(selected) = self.runs.iter().rev().find_map(|r| {
                let native = &r.result["aot"];
                (native["kernels"] == json!(params.kernels))
                    .then(|| native.get("selected"))
                    .flatten()
            })
        {
            std::fs::write(
                dir.join("kernels.so.plan.json"),
                serde_json::to_vec(selected)?,
            )?;
        }
        let report = crate::aot::isolated_search(
            &std::env::current_exe()?,
            &tools,
            &selected,
            &output,
            &search,
        )?;
        std::fs::write(
            dir.join("kernels.so.plan.json"),
            serde_json::to_vec_pretty(&report.selected)?,
        )?;
        let result = json!({ "selected": report.selected, "kernels": params.kernels });
        self.native_reports.insert(
            run_id.into(),
            json!({ "artifact": output, "search": report }),
        );
        Ok(result)
    }

    fn rewrite_rule(&self, candidate: &Value) -> Result<Option<weyl_egraph::SirRule>, String> {
        if let Some(raw) = candidate.get("rule") {
            serde_json::from_value(raw.clone())
                .map(Some)
                .map_err(|e| e.to_string())
        } else if let Some(name) = candidate["apply_rule"].as_str() {
            self.rules
                .get(name)
                .cloned()
                .map(Some)
                .ok_or_else(|| "unknown rewrite rule".into())
        } else {
            Ok(None)
        }
    }

    fn check_rewrite(
        source: &SirModel,
        candidate: &Value,
        rule: Option<&weyl_egraph::SirRule>,
        budget: Option<usize>,
    ) -> Result<
        (
            SirModel,
            Result<weyl_egraph::EquivalenceProof, weyl_egraph::RewriteRejection>,
        ),
        String,
    > {
        let rewriter = weyl_egraph::SirRewriter::new();
        let model = if let Some(rule) = rule {
            rule.instantiate(source)?
        } else if candidate["simplify"] == true {
            let (model, proof) = rewriter.simplify(source);
            if !proof.verified {
                return Err("simplification failed verification".into());
            }
            return Ok((model, Ok(proof)));
        } else {
            serde_json::from_value(candidate.clone())
                .map_err(|e| format!("the candidate is not a SIR model: {e}"))?
        };
        if budget.is_some_and(|n| weyl_egraph::model_cost(&model) > n) {
            return Err("rewrite exceeds query budget".into());
        }
        let check = if budget.is_none() && rule.is_some_and(|r| r.lean) {
            weyl_lean::prove_sir_rewrite(source, &model)
        } else {
            rewriter.accept_candidate(source, &model)
        };
        Ok((model, check))
    }
    /// `weyl.rewrite.propose`: the candidate replaces the session's templates only if the
    /// trusted checker finds it identical to them in normal form. A rejected proposal is
    /// still an accepted action (it is logged and counted); it changes nothing.
    pub fn propose_rewrite(
        &mut self,
        action: ActionEnvelope,
        candidate: Value,
    ) -> Result<&RunRecord, Refusal> {
        if action.kind != ActionKind::RewritePropose {
            return Err(Refusal("not a rewrite.propose action".to_string()));
        }
        if self.ibp.is_some() || self.neural.is_some() || self.numerical.is_some() {
            return Err(Refusal(
                "symbolic SIR rewrites do not apply to a numerical workload input".into(),
            ));
        }
        self.admit(&action)?;
        let started = (Instant::now(), process_cpu_ms());
        let rule = self.rewrite_rule(&candidate).map_err(Refusal)?;
        let (model, check) =
            Self::check_rewrite(&self.sir, &candidate, rule.as_ref(), None).map_err(Refusal)?;
        let run_id = self.next_run_id();
        let result = match check {
            Ok(proof) => {
                let before = self.sir.terms.len();
                let mut rule = rule;
                if rule.is_none()
                    && model.duality == self.sir.duality
                    && weyl_egraph::model_cost(&model) < weyl_egraph::model_cost(&self.sir)
                {
                    rule = Some(weyl_egraph::SirRule {
                        name: run_id.clone(),
                        pattern: self.sir.terms.clone(),
                        replacement: model.terms.clone(),
                        duality: None,
                        conserved_axis: None,
                        lean: false,
                    });
                }
                if let Some(r) = &rule {
                    self.rules.insert(r.name.clone(), r.clone());
                }
                self.sir = model;
                self.previous = None;
                self.rewrites_accepted += 1;
                json!({
                    "run_id": run_id,
                    "status": "accepted",
                    "check": if rule.as_ref().is_some_and(|r|r.lean){"lean-pauli"}else{"normal-form"},
                    "rules": proof.rules_applied(),"certificate":proof,"learned_rule":rule,
                    "templates_before": before,
                    "templates_after": self.sir.terms.len(),
                })
            }
            Err(rejection) => json!({
                "run_id": run_id,
                "status": "rejected",
                "reason": rejection.to_string(),
                "counterexample": rejection.counterexample(),
            }),
        };
        let mut telemetry = TelemetryRecord::done(
            &run_id,
            "rewrite.propose",
            &weyl_types::Err::exact(),
            started.0.elapsed().as_millis() as u64,
        );
        if let Some(notes) = result
            .pointer("/certificate/remarks")
            .and_then(Value::as_array)
        {
            telemetry.remarks.extend(notes.iter().cloned());
        }
        telemetry.status = result["status"].as_str().unwrap().into();
        if let Some(steps) = result["certificate"]["steps"].as_array() {
            telemetry.remarks.extend(steps.iter().cloned());
        } else if result["status"] == "rejected" {
            telemetry
                .remarks
                .push(json!({"reason":result["reason"],"counterexample":result["counterexample"]}));
        }
        self.record(
            action,
            Some(candidate),
            result,
            vec![telemetry],
            None,
            started,
        )
    }

    /// Execute one Lean proof-search tool under the session's budget and append it
    /// to the replay log so `weylc replay` can reproduce proof-search sessions too.
    fn call_lean_tool(&mut self, tool: &str, args: &Value) -> Result<&RunRecord, Refusal> {
        let action = ActionEnvelope {
            targets: Vec::new(),
            schema: ACTION_SCHEMA.to_string(),
            kind: ActionKind::LeanTool,
            graph: self.graph_id.clone(),
            plan: vec![PlannedStep {
                node: tool.to_string(),
                params: args.clone(),
            }],
            rationale: None,
            budget: ActionBudget::default(),
        };
        self.admit(&action)?;
        let started = (Instant::now(), process_cpu_ms());
        let run_id = self.next_run_id();
        let doc = self.lean.call(tool, args).map_err(Refusal)?;
        let recorded = json!({
            "run_id": run_id,
            "tool": tool,
            "result": doc,
        });
        self.record(action, None, recorded, Vec::new(), None, started)
    }

    fn latest_graph(&self) -> &DeriveGraph {
        self.runs
            .iter()
            .rev()
            .find_map(|r| r.graph.as_ref())
            .unwrap_or(&self.base_graph)
    }

    fn find_run(&self, args: &Value) -> Result<Option<&RunRecord>, String> {
        match args.get("run_id").and_then(Value::as_str) {
            Some(id) => self
                .runs
                .iter()
                .find(|r| r.run_id == id)
                .map(Some)
                .ok_or_else(|| format!("no run `{id}` in this session")),
            None => Ok(self
                .runs
                .iter()
                .rev()
                .find(|r| r.kind == ActionKind::ScheduleSubmit)),
        }
    }

    /// Answer one tool call. `Err` is a refusal or a malformed request; nothing ran.
    pub fn call_tool(&mut self, name: &str, args: &Value) -> Result<Value, String> {
        match name {
            "weyl.workspace" => self.workspace(args),
            "weyl.check" | "weyl.run" | "weyl.diagram" | "weyl.theorem" | "weyl.replay" => {
                self.standalone(name, args)
            }
            "weyl.graph.inspect" => {
                let graph = self.latest_graph();
                let labels: Vec<&str> = graph.nodes.iter().map(|(_, n)| n.label.as_str()).collect();
                let index_of = |id| graph.nodes.iter().position(|(i, _)| i == id);
                let mut doc = json!({
                    "graph": self.graph_id,
                    "nodes": nodes_json(graph),
                    "edges": graph.edges.iter().filter_map(|(a, b, kind)| {
                        Some(json!({ "from": labels[index_of(*a)?], "to": labels[index_of(*b)?], "kind": kind }))
                    }).collect::<Vec<_>>(),
                    "verdicts": self.find_run(&Value::Null)?.map(|r| r.result["verdicts"].clone()),
                    "rewrites_accepted": self.rewrites_accepted,"rule_library":self.rules,
                });
                if args.get("templates").and_then(Value::as_bool) == Some(true) {
                    doc["sir"] = serde_json::to_value(&self.sir).map_err(|e| e.to_string())?;
                }
                if let Some(kernels) = &self.numerical {
                    doc["kernels"] = json!(numerical_kernels(kernels));
                }
                if let Some(system) = &self.ibp {
                    doc["ibp"] = json!(system);
                }
                if let Some(job) = &self.neural {
                    doc["neural"] = job.summary.clone();
                }
                Ok(doc)
            }
            "weyl.ir.stats" => {
                let node = args.get("node").and_then(Value::as_str);
                let run = self.find_run(args)?;
                let records: Vec<Value> = run
                    .map(|r| r.telemetry.as_slice())
                    .unwrap_or_default()
                    .iter()
                    .filter(|r| node.is_none_or(|n| r.node == n))
                    .map(|r| json!({ "node": r.node, "status": r.status, "ir": r.ir, "timing_ms": r.timing_ms }))
                    .collect();
                Ok(json!({
                    "run_id": run.map(|r| r.run_id.clone()),
                    "sir": {
                        "templates": self.sir.terms.len(),
                        "cost": weyl_egraph::model_cost(&self.sir),
                    },
                    "nodes": records,
                    "kernels": run.map(|r| r.result["kernels"].clone()).or_else(|| self.numerical.as_ref().map(|k| json!(numerical_kernels(k)))),
                    "neural": self.neural.as_ref().map(|job| &job.summary),
                    "ibp": self.ibp.as_ref().map(|system| json!({
                        "integrals": system.integrals, "relations": system.relations.len(),
                        "nonzeros": system.relations.iter().map(|r| r.len()).sum::<usize>(),
                        "point": system.point,
                    })),
                }))
            }
            // MCP `structuredContent` must be a JSON object, so the list is wrapped.
            "weyl.query" => self.query(args),
            "weyl.passes.list" => {
                let selection = self.pass_kernels(args)?;
                Ok(json!({ "passes":
                    HeuristicScheduler::new()
                        .available_passes()
                        .into_iter()
                        .filter(|d| if self.numerical.is_some() {
                            d.name == "aot.optimize"||d.name=="tensor.replan"&&selection.iter().any(|k|matches!(k,weyl_tir::TirKernel::Tensor(_)))
                        } else if self.neural.is_some() {
                            d.name == "neural.evaluate"
                        } else if self.ibp.is_some() {
                            matches!(d.name, "ibp.reduce" | "ibp.optimize" | "aot.optimize")
                        } else {
                            !d.name.starts_with("ibp.") && d.name != "neural.evaluate"&&d.name!="tensor.replan"
                        })
                        .map(|mut d| {self.trim_pass(&mut d,&selection);json!({ "name": d.name, "params_schema": d.params_schema })})
                        .collect::<Vec<_>>()
                }))
            }
            "weyl.schedule.submit" => {
                let action: ActionEnvelope = serde_json::from_value(args.clone())
                    .map_err(|e| format!("not a {ACTION_SCHEMA} action: {e}"))?;
                let run = self.submit(action).map_err(|r| r.0)?;
                Ok(json!({ "run_id": run.run_id, "result": run.result }))
            }
            "weyl.run.telemetry" => {
                let run = self
                    .find_run(args)?
                    .ok_or_else(|| "no run has been submitted yet".to_string())?;
                let mut value = json!({ "run_id": run.run_id, "records": run.telemetry });
                if let Some(report) = run
                    .telemetry
                    .iter()
                    .flat_map(|r| &r.remarks)
                    .find_map(|v| v.get("gpu_report"))
                {
                    value["gpu"] = report.clone();
                }
                if let Some(batch) = run.result.get("neural") {
                    value["neural"] = batch.clone();
                }
                if let Some(report) = self.ibp_reports.get(&run.run_id) {
                    value["ibp"] = report.clone();
                }
                #[cfg(feature = "mlir")]
                if let Some(native) = self.native_reports.get(&run.run_id) {
                    value["aot"] = native.clone();
                }
                Ok(value)
            }
            "weyl.rewrite.propose" => {
                let mut envelope = args.clone();
                let candidate = envelope
                    .as_object_mut()
                    .and_then(|o| o.remove("candidate"))
                    .ok_or_else(|| {
                        "a rewrite proposal needs a `candidate` SIR model".to_string()
                    })?;
                let action: ActionEnvelope = serde_json::from_value(envelope)
                    .map_err(|e| format!("not a {ACTION_SCHEMA} action: {e}"))?;
                let run = self.propose_rewrite(action, candidate).map_err(|r| r.0)?;
                Ok(json!({ "run_id": run.run_id, "result": run.result }))
            }
            "weyl.budget.status" => Ok(self.budget_status()),
            lean if crate::lean_tools::LEAN_TOOLS.contains(&lean) => {
                let run = self.call_lean_tool(lean, args).map_err(|r| r.0)?;
                Ok(run.result["result"].clone())
            }
            other => Err(format!("no tool named `{other}`")),
        }
    }
}

impl ActionHandler for McpSession {
    fn inspect_graph(&self) -> &DeriveGraph {
        self.latest_graph()
    }

    fn submit_action(
        &mut self,
        action: ActionEnvelope,
    ) -> Result<Vec<TelemetryRecord>, Diagnostic> {
        self.submit(action)
            .map(|run| run.telemetry.clone())
            .map_err(|refusal| {
                Diagnostic::error(DiagCode::E0330, format!("action refused: {refusal}"))
            })
    }
}

/// The sandbox tools with the JSON Schemas of their arguments.
pub fn tool_descriptors() -> Vec<Value> {
    let action = serde_json::to_value(schemars::schema_for!(ActionEnvelope)).unwrap_or_default();
    let mut proposal = action.clone();
    proposal["properties"]["candidate"] = json!({
        "description": "SIR model, {simplify:true}, {rule:{name,pattern?,replacement?,duality?,conserved_axis?,lean?}} or {apply_rule:name}. Template substitution precedes global hadamard duality. Conserved axes refer to the resulting basis. Set lean to true for a Lean proof on submission.",
        "type": "object"
    });
    if let Some(required) = proposal["required"].as_array_mut() {
        required.push(json!("candidate"));
    }
    let run_filter = json!({
        "type": "object",
        "properties": {
            "run_id": { "type": "string", "description": "Default: the latest run." },
            "node": { "type": "string", "description": "A pass name; default: all nodes." }
        }
    });
    let mut query_schema =
        serde_json::to_value(schemars::schema_for!(weyl_mcp::QueryRequest)).unwrap();
    query_schema["type"] = json!("object");
    let tool = |name: &str, description: &str, schema: Value| json!({ "name": name, "description": description, "inputSchema": schema });
    vec![
 json!({"name":"weyl.query","description":"Read-only rewrite checks, static plan estimates, decision explanations and obligations.","annotations":{"readOnlyHint":true},"inputSchema":query_schema,"outputSchema":schemars::schema_for!(weyl_mcp::QueryResponse)}),
        tool(
            "weyl.graph.inspect",
            "Read the derivation graph: nodes, states, error tags and oracle verdicts. With `templates: true`, also the SIR model in force.",
            json!({ "type": "object", "properties": { "templates": { "type": "boolean" } } }),
        ),
        tool(
            "weyl.ir.stats",
            "Read SIR/KIR statistics of a node: term counts, peak memory, spill volume, cluster count.",
            run_filter.clone(),
        ),
        tool(
            "weyl.passes.list",
            "List pass parameter schemas for the selected kernel indices.",
            json!({ "type": "object", "properties": {"kernels":{"type":"array","minItems":1,"uniqueItems":true,"items":{"type":"integer","minimum":0}}} }),
        ),
        tool(
            "weyl.schedule.submit",
            "Submit a schedule (passes with parameters) as a `weyl.action/v1` envelope. Use targets to run pass names or node labels and their dependencies. Omit targets to execute the graph. Unspecified parameters use source defaults.",
            action,
        ),
        tool(
            "weyl.run.telemetry",
            "Read the telemetry records of a run.",
            run_filter,
        ),
        tool(
            "weyl.rewrite.propose",
            "Submit a SIR rewrite for exact normal-form or Lean verification and store a verified named rule.",
            proposal,
        ),
        tool(
            "weyl.budget.status",
            "Read the remaining CPU time, wall-clock time, memory, disk and action quota.",
            json!({ "type": "object", "properties": {} }),
        ),
    ]
    .into_iter()
    .chain(workspace::descriptors())
    .chain(crate::lean_tools::tool_descriptors())
    .collect()
}

impl weyl_mcp::server::McpBackend for McpSession {
    fn server_config(&self) -> weyl_mcp::server::rmcp::model::ServerConfig {
        weyl_mcp::server::server_config(
            "weylc",
            env!("CARGO_PKG_VERSION"),
            Some(format!(
                "Weyl compiler sandbox for graph `{}`. Tools read statistics, submit schedules and propose rewrites; none writes a term or a coefficient.",
                self.graph_id()
            )),
        )
    }

    fn list_tools(&self) -> Vec<weyl_mcp::server::rmcp::model::Tool> {
        tool_descriptors()
            .into_iter()
            .map(|tool| serde_json::from_value(tool).expect("valid tool descriptor"))
            .collect()
    }

    fn call_tool(&mut self, name: &str, arguments: &Value) -> Result<Value, String> {
        McpSession::call_tool(self, name, arguments)
    }
}

/// Serve the session over an async `(read, write)` stream pair using `weyl-mcp`'s
/// `rmcp` + `tokio` JSON-RPC 2.0 server until the peer closes the stream.
pub async fn serve_async_rw<R, W>(
    session: McpSession,
    read: R,
    write: W,
) -> Result<(), weyl_mcp::server::ServerError>
where
    R: tokio::io::AsyncRead + Send + Unpin + 'static,
    W: tokio::io::AsyncWrite + Send + Unpin + 'static,
{
    weyl_mcp::server::serve_async_rw(session, read, write).await
}

/// Serve the session over stdio using `weyl-mcp`'s `rmcp` + `tokio` JSON-RPC 2.0 server.
pub async fn serve_stdio(session: McpSession) -> Result<(), weyl_mcp::server::ServerError> {
    weyl_mcp::server::serve_stdio(session).await
}

const PROTOCOL_VERSION: &str = "2025-06-18";

/// One JSON-RPC message in, at most one out (notifications get no reply).
///
/// Synchronous helper retained for direct unit tests; the live server transport
/// uses [`serve_stdio`] / [`serve_async_rw`] backed by `rmcp` and `tokio`.
pub fn handle_request(session: &mut McpSession, request: &Value) -> Option<Value> {
    let id = request.get("id").cloned();
    let method = request.get("method").and_then(Value::as_str).unwrap_or("");
    let params = request.get("params").cloned().unwrap_or(Value::Null);
    let outcome: Result<Value, (i64, String)> = match method {
        "initialize" => Ok(json!({
            "protocolVersion": params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or(PROTOCOL_VERSION),
            "capabilities": { "tools": { "listChanged": false } },
            "serverInfo": { "name": "weylc", "version": env!("CARGO_PKG_VERSION") },
            "instructions": format!(
                "Weyl compiler sandbox for graph `{}`. Tools read statistics, submit schedules and propose rewrites; none writes a term or a coefficient.",
                session.graph_id()
            ),
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": tool_descriptors() })),
        "tools/call" => {
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            // A refused or failed call is a tool result with `isError`, not a protocol error.
            Ok(match session.call_tool(name, &args) {
                Ok(doc) => json!({
                    "content": [{ "type": "text", "text": doc.to_string() }],
                    "structuredContent": doc,
                    "isError": false,
                }),
                Err(message) => json!({
                    "content": [{ "type": "text", "text": message }],
                    "isError": true,
                }),
            })
        }
        m if m.starts_with("notifications/") => return None,
        other => Err((-32601, format!("method `{other}` not found"))),
    };
    // A request without an id is a notification: it gets no reply.
    let id = id?;
    Some(match outcome {
        Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
        Err((code, message)) => {
            json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
        }
    })
}

/// What a replay found for one logged action.
#[derive(Debug, Clone, PartialEq)]
pub struct Replayed {
    pub seq: u64,
    pub run_id: String,
    pub result: Value,
    pub matches: bool,
}

/// Re-execute a replay log without a client (`weylc replay`). Every action
/// goes through the same validation as when it was first accepted, and its result document
/// must hash to the logged value.
pub fn replay(log: impl BufRead) -> Result<Vec<Replayed>, String> {
    replay_inner(log, None, None)
}

pub fn replay_evidence(
    bytes: &[u8],
    budget: Option<SessionBudget>,
) -> Result<(Vec<Replayed>, Value), String> {
    let mut evidence = evidence::Evidence::default();
    let runs = replay_inner(bytes, Some(&mut evidence), budget)?;
    if runs.iter().any(|r| !r.matches) {
        return Err("replayed results diverged".into());
    }
    Ok((runs, evidence.finish(bytes)))
}

fn replay_inner(
    log: impl BufRead,
    mut evidence: Option<&mut evidence::Evidence>,
    limit: Option<SessionBudget>,
) -> Result<Vec<Replayed>, String> {
    let (header, entries) = read_log(log)?;
    if limit.is_some() {
        workspace::client_source(&header.source)?;
    }
    let mut session = McpSession::new(
        &header.source_name,
        &header.source,
        header.session_budget.clone(),
    )
    .map_err(|diags| {
        format!(
            "the logged program does not compile: {}",
            diags
                .iter()
                .map(|d| d.message.clone())
                .collect::<Vec<_>>()
                .join("; ")
        )
    })?;
    // The log records what was spent the first time; a replay may be slower or faster, so
    // time is not rationed again. Actions and memory are.
    if let Some(cap) = limit {
        session.budget.wall_minutes = cap.wall_ms().div_ceil(60_000);
        session.budget.cpu_hours = cap.cpu_hours;
        session.budget.max_mem_gb = session.budget.max_mem_gb.min(cap.max_mem_gb);
        session.budget.max_disk_gb = session.budget.max_disk_gb.min(cap.max_disk_gb);
        session.budget.max_actions = session.budget.max_actions.min(cap.max_actions);
        if entries.len() > session.budget.max_actions as usize {
            return Err("replay exceeds remaining actions".into());
        }
    } else {
        session.budget.wall_minutes = u64::MAX / 120_000;
        session.budget.cpu_hours = f64::MAX / 1e9;
    }
    if let Some(e) = evidence.as_deref_mut() {
        e.begin(&header, &session.compile.check());
    }
    let mut out = Vec::<Replayed>::new();
    let mut previous = String::new();
    for entry in entries {
        let expected_input = input_hash(
            &header.source_sha256,
            &previous,
            &entry.action,
            entry.candidate.as_ref().or(entry.selected_plan.as_ref()),
        );
        if expected_input != entry.input_sha256 {
            if let Some(prior) = out.last().filter(|r| !r.matches) {
                return Err(format!(
                    "entry {}: the replayed result differs from the log and changes the input to entry {}",
                    prior.seq, entry.seq
                ));
            }
            return Err(format!(
                "entry {}: the input hash does not match the log's history",
                entry.seq
            ));
        }
        let run = match (&entry.action.kind, entry.candidate.clone()) {
            (ActionKind::ScheduleSubmit, _) => {
                session.submit_saved(entry.action.clone(), entry.selected_plan.clone())
            }
            (ActionKind::RewritePropose, Some(candidate)) => {
                session.propose_rewrite(entry.action.clone(), candidate)
            }
            (ActionKind::RewritePropose, None) => {
                return Err(format!(
                    "entry {}: a rewrite proposal without its candidate",
                    entry.seq
                ));
            }
            (ActionKind::LeanTool, _) => {
                let step = entry.action.plan.first().ok_or_else(|| {
                    format!("entry {}: a lean.tool entry without a tool step", entry.seq)
                })?;
                session.call_lean_tool(&step.node, &step.params)
            }
        }
        .map_err(|refusal| format!("entry {}: refused on replay: {refusal}", entry.seq))?;
        if let Some(e) = evidence.as_deref_mut() {
            e.record(&entry, run);
        }
        previous.clone_from(&run.result_sha256);
        out.push(Replayed {
            seq: entry.seq,
            run_id: run.run_id.clone(),
            result: run.result.clone(),
            matches: run.result_sha256 == entry.result_sha256 && run.run_id == entry.run_id,
        });
    }
    Ok(out)
}

#[cfg(all(test, unix))]
mod cpu_tests {
    /// A reaped child's CPU is charged in full once it has been waited for, so a run
    /// that waits for its tools sees their time in its own before/after difference.
    #[test]
    fn reaped_child_cpu_is_charged_to_the_session() {
        let before = super::process_cpu_ms().unwrap();
        let status = std::process::Command::new("sh")
            .args(["-c", "i=0; while [ $i -lt 300000 ]; do i=$((i+1)); done"])
            .status()
            .unwrap();
        assert!(status.success());
        let after = super::process_cpu_ms().unwrap();
        assert!(after >= before + 20, "{before} -> {after}");
    }
}
