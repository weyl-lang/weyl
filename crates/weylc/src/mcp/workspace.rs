use super::*;
use std::collections::BTreeMap;
use weyl_lean::prove::{PortfolioPolicy, ProofBudget, RecordedPolicy, TacticPolicy};

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
enum Workspace {
    List,
    Load {
        files: BTreeMap<String, String>,
        active: Option<String>,
        #[serde(default)]
        data_files: BTreeMap<String, String>,
    },
    Select {
        name: String,
    },
    Log,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct Program {
    source: String,
    name: Option<String>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct Run {
    source: String,
    name: Option<String>,
    #[serde(default)]
    overrides: PlanOverrides,
    #[serde(default)]
    targets: Vec<String>,
    #[serde(default)]
    data_files: BTreeMap<String, String>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct Diagram {
    source: String,
    max_states: Option<usize>,
    slack: Option<usize>,
    #[serde(default)]
    insertions: bool,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct Theorem {
    name: Option<String>,
    max_steps: Option<u32>,
    #[serde(default)]
    portfolio: bool,
    compare: Option<Vec<String>>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct Replay {
    jsonl: String,
}

pub(super) fn descriptors() -> Vec<Value> {
    fn tool<T: schemars::JsonSchema>(name: &str, description: &str) -> Value {
        let mut schema = json!(schemars::schema_for!(T));
        schema["type"] = json!("object");
        json!({"name":name,"description":description,"inputSchema":schema})
    }
    vec![
        tool::<Workspace>(
            "weyl.workspace",
            "Load named source texts, select the active input, list documents or retrieve the active replay log. Files share one session budget.",
        ),
        tool::<Program>(
            "weyl.check",
            "Check source text and return diagnostics and declarations.",
        ),
        tool::<Run>(
            "weyl.run",
            "Run a supplied program with optional pass overrides and targets.",
        ),
        tool::<Diagram>(
            "weyl.diagram",
            "Use Lean to derive and check the statements in a supplied diagram theory.",
        ),
        tool::<Theorem>(
            "weyl.theorem",
            "List theorems or check a library theorem using Lean.",
        ),
        tool::<Replay>(
            "weyl.replay",
            "Replay a supplied JSONL log and return canonical results and deterministic evidence.",
        ),
    ]
}

fn parse<T: serde::de::DeserializeOwned>(args: &Value) -> Result<T, String> {
    serde_json::from_value(args.clone()).map_err(|e| e.to_string())
}

pub(super) fn bundle_data_files(
    files: &BTreeMap<String, String>,
) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let mut out = BTreeMap::new();
    for (name, content) in files {
        let key = crate::data_compare::normalize_data_path(name)?;
        if out.contains_key(&key) {
            return Err(format!(
                "conflicting data file entries normalize to `{key}`"
            ));
        }
        out.insert(key, content.as_bytes().to_vec());
    }
    Ok(out)
}

pub(super) fn export_data_files(files: &BTreeMap<String, Vec<u8>>) -> BTreeMap<String, String> {
    files
        .iter()
        .filter_map(|(k, v)| Some((k.clone(), String::from_utf8(v.clone()).ok()?)))
        .collect()
}

impl McpSession {
    fn select(&mut self, name: String) -> Result<(), String> {
        if self.source_name == name {
            return Ok(());
        }
        let mut next = self
            .files
            .remove(&name)
            .ok_or_else(|| format!("unknown input {name}"))?;
        next.actions_used = self.actions_used;
        next.cpu_ms_used = self.cpu_ms_used;
        next.wall_ms_used = self.wall_ms_used;
        next.query_busy = self.query_busy.clone();
        next.files = std::mem::take(&mut self.files);
        let prior = std::mem::replace(self, next);
        self.files.insert(prior.source_name.clone(), prior);
        Ok(())
    }

    /// Add the program at `path` to the workspace, under the path as its name. Its data
    /// sets are read from the files below its own directory. Only the host that starts the
    /// session calls this: a program a client loads reads no files.
    pub fn load_file(&mut self, path: &std::path::Path) -> Result<(), String> {
        let name = path.to_string_lossy().into_owned();
        if name.is_empty() || name == self.source_name || self.files.contains_key(&name) {
            return Err(format!("empty or duplicate input name {name}"));
        }
        let source = std::fs::read_to_string(path).map_err(|e| format!("{name}: {e}"))?;
        let mut session = Self::new(&name, &source, self.budget.clone())
            .map_err(|d| CompileSession::from_source(&name, &source).render_diagnostics(&d))?;
        session.read_data_from(path.parent().map(Into::into).unwrap_or_default());
        self.files.insert(name, session);
        Ok(())
    }

    pub(super) fn workspace(&mut self, args: &Value) -> Result<Value, String> {
        match parse(args)? {
            Workspace::List => {}
            Workspace::Select { name } => self.select(name)?,
            Workspace::Load {
                files,
                active,
                data_files,
            } => {
                if let Some(name) = &active
                    && !files.contains_key(name)
                    && !self.files.contains_key(name)
                    && name != &self.source_name
                {
                    return Err(format!("unknown input {name}"));
                }
                let bundled = bundle_data_files(&data_files)?;
                if !bundled.is_empty() && files.is_empty() {
                    if !self.runs.is_empty() || self.log.is_some() {
                        return Err(format!(
                            "cannot modify data_files of `{}` after actions or logging have started",
                            self.source_name
                        ));
                    }
                    for existing in self.files.values() {
                        if !existing.runs.is_empty() || existing.log.is_some() {
                            return Err(format!(
                                "cannot modify data_files of `{}` after actions or logging have started",
                                existing.source_name
                            ));
                        }
                    }
                }
                let mut pending = BTreeMap::new();
                for (name, source) in files {
                    if name.is_empty() || name == self.source_name || self.files.contains_key(&name)
                    {
                        return Err(format!("empty or duplicate input name {name}"));
                    }
                    let mut session =
                        Self::new(&name, &source, self.budget.clone()).map_err(|d| {
                            CompileSession::from_source(&name, &source).render_diagnostics(&d)
                        })?;
                    session.compile.data_files = self.compile.data_files.clone();
                    session.compile.data_files.extend(bundled.clone());
                    pending.insert(name, session);
                }
                if !bundled.is_empty() {
                    if self.runs.is_empty() && self.log.is_none() {
                        self.compile.data_files.extend(bundled.clone());
                    }
                    for existing in self.files.values_mut() {
                        if existing.runs.is_empty() && existing.log.is_none() {
                            existing.compile.data_files.extend(bundled.clone());
                        }
                    }
                }
                self.files.extend(pending);
                if let Some(name) = active {
                    self.select(name)?
                }
            }
            Workspace::Log => {
                let header =
                    ReplayHeader::new(&self.source_name, &self.source, self.budget.clone())
                        .with_data_files(export_data_files(&self.compile.data_files));
                let mut bytes = vec![];
                {
                    let mut writer =
                        ReplayWriter::start(&mut bytes, &header).map_err(|e| e.to_string())?;
                    for entry in &self.entries {
                        writer.append(entry).map_err(|e| e.to_string())?;
                    }
                }
                return Ok(json!({"jsonl":String::from_utf8(bytes).map_err(|e|e.to_string())?}));
            }
        }
        let files: BTreeMap<_, _> = self
            .files
            .values()
            .chain([&*self])
            .map(|s| {
                (
                    &s.source_name,
                    json!({"graph":s.graph_id,"runs":s.runs.len()}),
                )
            })
            .collect();
        Ok(json!({"active":self.source_name,"files":files}))
    }

    pub(super) fn standalone(&mut self, name: &str, args: &Value) -> Result<Value, String> {
        if self.actions_used >= self.budget.max_actions
            || self.wall_ms_left() == 0
            || self.cpu_ms_left() == 0
        {
            return Err("session budget exhausted".into());
        }
        let start = Instant::now();
        let cpu = process_cpu_ms();
        let mut budget = self.budget.clone();
        budget.action_wall_ms = Some(self.wall_ms_left());
        budget.cpu_hours = self.cpu_ms_left() as f64 / 3_600_000.;
        budget.max_actions -= self.actions_used;
        let result = execute(name, args, budget);
        self.wall_ms_used += start.elapsed().as_millis() as u64;
        self.cpu_ms_used += cpu
            .zip(process_cpu_ms())
            .map_or(start.elapsed().as_millis() as u64, |(a, b)| {
                b.saturating_sub(a)
            });
        self.actions_used += 1;
        result
    }
}

fn execute(name: &str, args: &Value, budget: SessionBudget) -> Result<Value, String> {
    match name {
        "weyl.check" => {
            let Program { source, name } = parse(args)?;
            let compiler =
                CompileSession::from_source(name.as_deref().unwrap_or("input.weyl"), &source);
            let output = compiler.check();
            Ok(
                json!({"ok":!output.has_errors(),"diagnostics":compiler.render_diagnostics(&output.diagnostics),"claims":claims(&output)}),
            )
        }
        "weyl.run" => {
            let Run {
                source,
                name,
                overrides,
                targets,
                data_files,
            } = parse(args)?;
            let mut compiler =
                CompileSession::from_source(name.as_deref().unwrap_or("input.weyl"), &source);
            compiler.data_files = bundle_data_files(&data_files)?;
            let checked = compiler.check();
            if checked.has_errors() {
                return Ok(result_document(
                    "standalone",
                    &Err((checked.diagnostics, None)),
                    ResultFormat::V2,
                ));
            }
            let (_, graph) = weyl_hir::lower_to_sir(&checked.hir);
            for (pass, params) in &overrides {
                HeuristicScheduler::new().validate_step(pass, params)?;
            }
            for name in targets.iter().chain(overrides.keys()) {
                if !graph.nodes.iter().any(|(_, n)| {
                    name == n.pass.as_str() || (targets.contains(name) && name == n.label.as_str())
                }) {
                    return Err(format!("unknown pass or target {name}"));
                }
            }
            let verified = compiler.run_verified(
                checked,
                crate::driver::VerifiedRunOptions {
                    run_id: "standalone",
                    overrides: &overrides,
                    budget,
                    sir: None,
                    targets: &targets,
                    previous: None,
                    verify_lean: true,
                },
            );
            let mut diagnostics = verified.frontend_diagnostics;
            if let Some(report) = &verified.exact {
                diagnostics.extend(report.diagnostics.iter().cloned());
            }
            let mut doc = result_document("standalone", &verified.pipeline, ResultFormat::V2);
            if let Err((errors, _)) = &verified.pipeline {
                diagnostics.extend(errors.iter().cloned());
            }
            doc["diagnostics"] = json!(diagnostics);
            doc["verification"] = json!(verified.verification.as_str());
            if !verified.verifications.is_empty() && doc.get("verifications").is_none() {
                doc["verifications"] = json!(verified.verifications);
            }
            if let Some(report) = verified.exact {
                doc["exact"] = json!({
                    "ok": report.ok(),
                    "output": report.output(),
                    "lean": report.lean(),
                    "verification": verified.exact_verification.as_str(),
                });
                if verified.exact_verification == weyl_types::verdict::VerificationStatus::Fail {
                    doc["status"] = json!("failed");
                }
            }
            match verified.pipeline {
                Ok(report) => {
                    let obligations: Vec<_> = report
                        .telemetry
                        .iter()
                        .flat_map(|r| &r.obligations)
                        .collect();
                    if !obligations.is_empty() {
                        doc["obligations"] = json!(obligations);
                    }
                    doc["telemetry"] = json!(report.telemetry);
                }
                Err((_, Some(partial))) => {
                    doc["telemetry"] = json!(partial.telemetry);
                }
                Err((_, None)) => {}
            }
            Ok(doc)
        }
        "weyl.diagram" => {
            let d: Diagram = parse(args)?;
            let mut limits = weyl_lean::string_diagram::SearchLimits::default();
            limits.max_states = d.max_states.unwrap_or(limits.max_states);
            limits.slack = d.slack.unwrap_or(limits.slack);
            limits.insertions = d.insertions;
            let report = crate::diagrams::run(
                &d.source,
                &crate::diagrams::DiagramOptions { limits, emit: None },
            )?;
            Ok(json!({"ok":report.success(),"report":crate::diagrams::render(&report)}))
        }
        "weyl.theorem" => {
            use weyl_lean::{ClaimStatus, TheoremStatus, library};
            let t: Theorem = parse(args)?;
            let Some(name) = t.name else {
                return Ok(
                    json!({"theorems":library::all().into_iter().map(|t|t.name.clone()).collect::<Vec<_>>()}),
                );
            };
            let theorem = library::find(&name).ok_or("unknown theorem")?;
            let mut policy = |claim: &str| -> Box<dyn TacticPolicy> {
                if t.portfolio {
                    Box::new(PortfolioPolicy::default())
                } else {
                    Box::new(RecordedPolicy::new(
                        library::recorded_tactics(&name, claim).unwrap_or_default(),
                    ))
                }
            };
            let compare = t
                .compare
                .as_ref()
                .map(|v| v.iter().map(String::as_str).collect::<Vec<_>>());
            let proof_budget = ProofBudget {
                max_steps: t.max_steps.unwrap_or(64),
                max_seconds: budget.wall_ms().div_ceil(1000).min(600),
            };
            let status = weyl_lean::check_theorem(
                &weyl_lean::lean::LeanProject::discover(),
                &theorem,
                proof_budget,
                compare.as_deref(),
                &mut policy,
            )?;
            let proved = status.is_proved();
            Ok(match status {
                TheoremStatus::Refuted(c) => json!({"proved":false,"counterexample":c.to_string()}),
                TheoremStatus::TranslationMismatch(c) => {
                    json!({"proved":false,"claim":c.claim,"group":c.group,"disagreement":c.disagreement})
                }
                TheoremStatus::Checked(items) => {
                    json!({"proved":proved,"claims":items.into_iter().map(|(name,status)|match status{
                    ClaimStatus::Proved(p)|ClaimStatus::Unproved(p)=>json!({"name":name,"outcome":p.outcome}),
                    ClaimStatus::Assumed{cite}=>json!({"name":name,"assumed":cite})
                }).collect::<Vec<_>>()})
                }
            })
        }
        "weyl.replay" => {
            let Replay { jsonl } = parse(args)?;
            let (runs, evidence) = replay_evidence(jsonl.as_bytes(), Some(budget))?;
            Ok(
                json!({"results":runs.into_iter().map(|r|r.result).collect::<Vec<_>>(),"evidence":evidence}),
            )
        }
        _ => Err(format!("unknown tool {name}")),
    }
}
