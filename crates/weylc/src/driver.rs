//! Staged compiler session driver (`CompileSession`) exposing:
//! `parse()` → `check()` → `lower_sir()` → `run_pipeline()`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use anyhow::{Context, Result};
use weyl_hir::{
    DeriveGraph, HirModule, IncrementalDb, SirModel, elaborate_with_host, lower_to_sir,
};
use weyl_mcp::{CompilerObligation, SessionBudget, TelemetryRecord};
use weyl_oracle::{InconclusiveCause, Verdict};
use weyl_syntax::{Diagnostic, FileId, FormatMode, Parse, SourceMap, format_cst_with_mode, parse};
use weyl_tir::TirKernel;

use crate::pass::{CriticalSlice, Estimate, HeuristicScheduler, NamedSeries, PassCx};

pub(crate) fn rejection_obligations(
    run_id: &str,
    diagnostics: &[Diagnostic],
) -> Vec<CompilerObligation> {
    use weyl_syntax::DiagCode;
    diagnostics
        .iter()
        .filter(|d| d.is_error())
        .enumerate()
        .map(|(i, d)| {
            let rule = d
                .reasoning
                .last()
                .map_or(d.code.rule(), |step| step.rule.as_str());
            let kind = match (d.claim, d.code) {
                (Some(failure), _) => failure.obligation_kind().to_owned(),
                (_, DiagCode::E0330) if rule == "T-SW" => {
                    serde_json::json!(InconclusiveCause::ResourceLimit)
                        .as_str()
                        .unwrap()
                        .to_owned()
                }
                _ => "prerequisite".to_owned(),
            };
            CompilerObligation {
                id: format!("{run_id}:{}:{i}", d.code.as_str()),
                node: rule.into(),
                kind,
                summary: format!("{} {}", d.code.as_str(), d.message),
                needed_fact: d.help.as_deref().unwrap_or(&d.message).to_owned(),
                suggested_tools: vec!["weyl.query".into()],
            }
        })
        .collect()
}

/// Lean source checking `theorem` against the convergence proposition of the lattice
/// family `model`. Both are names relative to `WeylLib`: a family `P.F` is the declaration
/// `WeylLib.P.F` in module `WeylLib.P`, and a theorem name is looked up from the family's
/// namespace (a qualified theorem `Q.T` also imports `WeylLib.Q`). Only quoted name
/// components are interpolated; anything else is rejected.
fn scaling_check_source(model: &str, theorem: &str) -> Option<String> {
    fn components(name: &str) -> Option<Vec<String>> {
        name.split('.')
            .map(|part| {
                (!part.is_empty() && part.chars().all(|c| c.is_alphanumeric() || c == '_'))
                    .then(|| format!("«{part}»"))
            })
            .collect()
    }
    let module_of = |parts: &[String]| format!("WeylLib.{}", parts[..parts.len() - 1].join("."));
    let model = components(model)?;
    let theorem = components(theorem)?;
    // A family must name its module; a bare name has nowhere to be imported from.
    if model.len() < 2 {
        return None;
    }
    let mut imports = vec!["WeylLib.Scaling".to_string(), module_of(&model)];
    if theorem.len() > 1 {
        imports.push(module_of(&theorem));
    }
    imports.dedup();
    let mut source: String = imports.iter().map(|m| format!("import {m}\n")).collect();
    let _ = write!(
        source,
        "set_option autoImplicit false\nopen {namespace} in\n\
         theorem {SCALING_CHECK} : WeylLib.ScalingFamily.Converges WeylLib.{model} := {theorem}\n\
         #print axioms {SCALING_CHECK}\n",
        namespace = module_of(&model),
        model = model.join("."),
        theorem = theorem.join("."),
    );
    Some(source)
}

const SCALING_CHECK: &str = "weyl_checked_scaling_limit";

/// Kernel-check a `scaling_limit … by theorem` citation, admitting only standard axioms.
fn verify_scaling(model: &str, theorem: &str) -> bool {
    let Some(source) = scaling_check_source(model, theorem) else {
        return false;
    };
    let names = [SCALING_CHECK.to_string()];
    weyl_lean::lean::LeanProject::discover()
        .verified(&source, &names, &[])
        .is_ok_and(|output| weyl_lean::lean::audited(&output, &names, &[]))
}

/// What the compiler answers for the elaborator.
const HOST: weyl_hir::Host = weyl_hir::Host {
    verify_condensate: Some(weyl_lean::modular::lagrangian),
    verify_scaling,
    expand: crate::sw_pass::effective_hamiltonian,
    prove_core_equiv: weyl_egraph::core_rewrite::prove_exact_equiv_in_theory,
};

/// Revision of everything [`verify_scaling`] depends on besides the Weyl source.
fn scaling_proof_revision() -> String {
    weyl_lean::lean::LeanProject::discover()
        .library_revision()
        .unwrap_or_default()
}

fn declared_parameter_spreads(hir: &HirModule) -> BTreeMap<smol_str::SmolStr, smol_str::SmolStr> {
    let mut out = BTreeMap::new();
    for (_, item) in hir.items.iter() {
        let weyl_hir::Item::Given(g) = item else {
            continue;
        };
        let spread = match &g.identity {
            weyl_hir::GivenIdentity::SmallParameter(Some(s)) => s,
            weyl_hir::GivenIdentity::Physical {
                uncertainty: Some(u),
                ..
            } => &u.spread,
            _ => continue,
        };
        for name in &g.names {
            out.insert(name.clone(), spread.clone());
        }
    }
    out
}

/// Output of the frontend type-checking stage (`CompileSession::check`).
#[derive(Debug, Clone)]
pub struct CheckOutput {
    pub hir: HirModule,
    pub diagnostics: Vec<Diagnostic>,
    /// The exact-layer statements (`solve`, `theorem`) after static checking.
    pub exact: crate::exact::ExactProgram,
}

impl CheckOutput {
    pub fn has_errors(&self) -> bool {
        self.diagnostics.iter().any(Diagnostic::is_error)
    }
}

/// Output of executing the full M0 compilation & scheduling pipeline.
#[derive(Debug, serde::Serialize)]
pub struct PipelineReport {
    #[serde(skip)]
    pub hir: HirModule,
    #[serde(skip)]
    pub sir: SirModel,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub rewrites: BTreeMap<smol_str::SmolStr, weyl_egraph::EquivalenceProof>,
    #[serde(skip)]
    pub graph: DeriveGraph,
    #[serde(skip)]
    pub tir_kernels: Vec<TirKernel>,
    /// Every computed series under the name the program gave it.
    pub series: Vec<NamedSeries>,
    /// Extrapolated numbers with their measured spread.
    pub estimates: Vec<Estimate>,
    /// Stage B critical analyses at fixed `J` and small parameters, failed ones included.
    pub critical: Vec<CriticalSlice>,
    pub verdicts: Vec<(String, Verdict)>,
    pub telemetry: Vec<TelemetryRecord>,
    /// Effective Hamiltonians of the program's Schrieffer–Wolff expansions.
    pub effective: Vec<weyl_hir::EffectiveHamiltonian>,
    /// The finite clusters behind each lattice expansion, which the SW oracles check.
    #[serde(skip)]
    pub sw_clusters:
        BTreeMap<smol_str::SmolStr, Vec<(weyl_hir::FermiSwModel, weyl_hir::EffectiveHamiltonian)>>,
    pub observables: BTreeMap<String, weyl_num::Rational>,
    pub spectral_errors: Vec<weyl_oracle::sw::SpectralError>,
    /// Every comparison of a prediction with a data set that was carried out.
    pub data_comparisons: Vec<crate::data_compare::DataComparison>,
    pub inferences: Vec<crate::data_compare::Inference>,
    pub model_comparisons: Vec<crate::data_compare::ModelComparison>,
    /// Executed Core Weyl programmable derivation traces.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub core_derivations: Vec<weyl_core::DerivationTrace>,
    /// Exact SymTFT condensation & duality analyses.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub symtft_analyses: Vec<crate::symtft::SymTftAnalysis>,
    /// What the built-in scheduler would do about each verdict the data left undecided.
    pub next_steps: Vec<crate::budget::NextStep>,
    /// The sources of error of every result that is not exact.
    pub budget: Vec<crate::budget::ErrorBudget>,
}

impl PipelineReport {
    pub fn pending(&self) -> impl Iterator<Item = &TelemetryRecord> {
        self.telemetry.iter().filter(|r| r.status == "needs_more")
    }

    pub fn status(&self) -> &'static str {
        if self.pending().next().is_some() {
            "pending"
        } else if self.verdicts.iter().any(|(_, v)| !v.is_pass()) {
            "inconclusive"
        } else {
            "completed"
        }
    }

    pub fn verification(&self) -> &'static str {
        if self.verdicts.is_empty() {
            "not_requested"
        } else if self.verdicts.iter().all(|(_, v)| v.is_pass()) {
            "pass"
        } else {
            "inconclusive"
        }
    }
}

/// Pass parameters that replace the defaults of every derive-graph node running that pass,
/// keyed by pass name (`"cluster.eval" → {"order": 8}`). This is the whole parameter space
/// a schedule may touch.
pub type PlanOverrides = BTreeMap<String, serde_json::Value>;

/// Stateful compiler session for one source file.
#[derive(Debug, Clone)]
pub struct CompileSession {
    pub rule_priority: Vec<String>,
    pub sources: SourceMap,
    pub file_id: FileId,
    /// The directory of the source when it was read from a file: where its data sets are.
    pub data_root: Option<std::path::PathBuf>,
    /// Inline workspace-bundled data files keyed by normalized relative path.
    pub data_files: BTreeMap<String, Vec<u8>>,
}

impl CompileSession {
    pub fn from_source(name: impl Into<String>, src: impl Into<String>) -> Self {
        let mut sources = SourceMap::new();
        let file_id = sources.add_file(name, src);
        Self {
            sources,
            file_id,
            rule_priority: vec![],
            data_root: None,
            data_files: BTreeMap::new(),
        }
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let src = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read `{}`", path.display()))?;
        let mut session = Self::from_source(path.display().to_string(), src);
        session.data_root = Some(path.parent().map(Path::to_path_buf).unwrap_or_default());
        Ok(session)
    }

    pub fn source_text(&self) -> &str {
        &self.sources.get(self.file_id).unwrap().text
    }

    /// Stage 1: lossless CST parse.
    pub fn parse(&self) -> Parse {
        parse(self.source_text(), self.file_id)
    }

    /// Canonical Unicode lossless formatting (`weylc fmt`).
    pub fn format(&self) -> String {
        self.format_with_mode(FormatMode::Unicode)
    }

    /// Bidirectional lossless formatting (`weylc fmt` / `weylc fmt --ascii`).
    pub fn format_with_mode(&self, mode: FormatMode) -> String {
        let parsed = self.parse();
        format_cst_with_mode(&parsed.syntax(), mode)
    }

    /// Stage 2: two-pass CST → HIR elaboration and physical type checking.
    pub fn check(&self) -> CheckOutput {
        let parsed = self.parse();
        let elab = elaborate_with_host(&parsed.syntax(), self.file_id, HOST);
        self.finish_check(&parsed, elab.module, elab.diagnostics)
    }

    /// [`Self::check`] through a cross-edit [`IncrementalDb`]: the source is fed to `db`,
    /// whose parse and elaboration memos are reused when the edit leaves them valid (see
    /// `IncrementalDb` for the structure/layout cutoff rules). The output is identical to
    /// `check()`; this is what `weylc check --watch` runs on every save.
    pub fn check_incremental(&self, db: &mut IncrementalDb) -> CheckOutput {
        db.set_source(self.file_id, self.source_text());
        let parsed = db.parse_file(self.file_id);
        // Scaling citations are checked against the Lean library, an input of its own.
        db.set_host(HOST, scaling_proof_revision());
        let elab = db.elaborate_file(self.file_id);
        self.finish_check(&parsed, elab.module.clone(), elab.diagnostics.clone())
    }

    fn finish_check(
        &self,
        parsed: &Parse,
        module: HirModule,
        elab_diagnostics: Vec<Diagnostic>,
    ) -> CheckOutput {
        let mut diagnostics = parsed.diagnostics.clone();
        let declared = weyl_hir::elaborate::declarations(&parsed.syntax(), self.file_id).module;
        let mut exact = crate::exact::analyze_module(&declared, &module);
        diagnostics.extend(elab_diagnostics);
        diagnostics.extend(exact.diagnostics.iter().cloned());
        exact
            .diagnostics
            .extend(exact.gauge.diagnostics.iter().cloned());
        diagnostics.extend(crate::sw_observables::check(&module));
        CheckOutput {
            hir: module,
            diagnostics,
            exact,
        }
    }

    /// Replace the session's source text (same file id), e.g. after an editor save.
    pub fn set_source_text(&mut self, text: impl Into<String>) {
        let name = self.sources.get(self.file_id).unwrap().name.clone();
        let mut sources = SourceMap::new();
        let file_id = sources.add_file(name, text);
        self.sources = sources;
        self.file_id = file_id;
    }

    /// Stage 3: lower typed HIR to `(SirModel, DeriveGraph)`.
    pub fn lower_sir(&self) -> Result<(SirModel, DeriveGraph), Vec<Diagnostic>> {
        let checked = self.check();
        if checked.has_errors() {
            return Err(checked.diagnostics);
        }
        Ok(lower_to_sir(&checked.hir))
    }

    /// Physicist-facing type & error-grade summary (`weylc explain`).
    pub fn explain(&self) -> Result<String, Vec<Diagnostic>> {
        self.explain_with(false)
    }

    /// `weylc explain [--expand]`: inferred types, and with `expand` the microscopic terms
    /// every high-level construction stands for. The source is not rewritten.
    pub fn explain_with(&self, expand: bool) -> Result<String, Vec<Diagnostic>> {
        let checked = self.check();
        if checked.has_errors() {
            return Err(checked.diagnostics);
        }
        let mut out = String::new();
        let exact = &checked.exact;
        if exact.tensor.active
            || exact.cohomology.active
            || exact.string_net.active
            || checked.hir.gauge.is_some()
        {
            out.push_str("Unverified model data from Rust. Run `weylc run` for Lean checks.\n");
            out.push_str(&crate::tensor_model::render(&exact.tensor));
            out.push_str(&weyl_models::cohomology_model::render(&exact.cohomology));
            out.push_str(&crate::string_net_model::render(&exact.string_net));
            if let Some(gauge) = &checked.hir.gauge {
                out.push_str(&weyl_models::gauge_model::render(gauge));
                if expand {
                    for c in &gauge.constructions {
                        let _ = writeln!(
                            out,
                            "{}
{}",
                            c.source, c.expansion
                        );
                    }
                }
            }
            return Ok(out);
        }
        let max_w = checked
            .hir
            .types
            .named_types
            .keys()
            .map(|k| k.chars().count())
            .max()
            .unwrap_or(4);
        for (name, typed) in &checked.hir.types.named_types {
            let pad = " ".repeat(max_w.saturating_sub(name.chars().count()));
            // A definition built from constructions carries the richer `Model[…]` type.
            let shown = match checked.hir.models.iter().find(|m| m.name == *name) {
                Some(info) => weyl_types::Typed::new(
                    weyl_types::Ty::model(info.ty.clone()),
                    typed.err.clone(),
                )
                .explain(&checked.hir.interner),
                None => typed.explain(&checked.hir.interner),
            };
            let _ = writeln!(out, "{name}{pad} : {shown}");
        }
        for topo in &checked.hir.topo_defs {
            let anyons: Vec<&str> = topo.anyons.iter().map(|a| a.as_str()).collect();
            let _ = writeln!(
                out,
                "{} : topological order {} with anyons {{{}}}",
                topo.name,
                topo.description,
                anyons.join(", ")
            );
        }
        if !checked.hir.core.theories.is_empty() {
            let _ = writeln!(out, "\n-- core theories");
            for (tname, theory) in &checked.hir.core.theories {
                let _ = writeln!(
                    out,
                    "theory {tname}: {} object(s), {} generator(s), {} rule(s), {} derive(s)",
                    theory.objects.len(),
                    theory.generators.len(),
                    theory.rules.len(),
                    theory.derives.len()
                );
            }
            for real in &checked.hir.core.global_realizations {
                let _ = writeln!(
                    out,
                    "realize {} : {} -> {} ({} object map(s), {} generator map(s))",
                    real.name,
                    real.source_theory,
                    real.target_theory,
                    real.obj_map.len(),
                    real.gen_map.len()
                );
            }
        }
        let mut sources: Vec<(Vec<weyl_types::BudgetEntry>, Vec<&str>)> = Vec::new();
        for (name, typed) in &checked.hir.types.named_types {
            let entries = typed.err.budget();
            if entries.is_empty() {
                continue;
            }
            match sources.iter_mut().find(|(e, _)| *e == entries) {
                Some((_, names)) => names.push(name.as_str()),
                None => sources.push((entries, vec![name.as_str()])),
            }
        }
        if !sources.is_empty() {
            let _ = writeln!(out, "\n-- sources of error");
            for (entries, names) in &sources {
                let _ = writeln!(out, "{}:", names.join(", "));
                for e in entries {
                    let _ = writeln!(out, "  {e}");
                }
            }
        }
        if expand {
            if checked.hir.constructs.is_empty() {
                let _ = writeln!(
                    out,
                    "\n-- no high-level constructions: the source is already in core terms"
                );
            } else {
                let _ = writeln!(out, "\n-- constructions and the core terms they stand for");
                for c in &checked.hir.constructs {
                    let _ = writeln!(out, "{}:\n    {}\n  ⇒ {}", c.name, c.source, c.expansion);
                }
                if let Some(src) = &checked.hir.expanded_source {
                    let _ = writeln!(
                        out,
                        "\n-- expanded core program (checked by the core rules; the source is unchanged)"
                    );
                    out.push_str(src);
                    if !src.ends_with('\n') {
                        out.push('\n');
                    }
                }
            }
        }
        Ok(out)
    }

    /// Stage 4: execute the full compilation + scheduling + oracle pipeline (`weylc run`).
    pub fn run_pipeline(&self) -> Result<PipelineReport, Vec<Diagnostic>> {
        self.run_pipeline_with(&PlanOverrides::new(), SessionBudget::default())
    }

    /// [`CompileSession::run_pipeline`] with pass parameters and a session budget chosen by
    /// the caller. Overrides can only move within each pass's parameter schema; they change
    /// how far and how fast the pipeline runs, never a coefficient.
    pub fn run_pipeline_with(
        &self,
        overrides: &PlanOverrides,
        budget: SessionBudget,
    ) -> Result<PipelineReport, Vec<Diagnostic>> {
        self.run_pipeline_as("r-000001", overrides, budget, None)
    }

    /// The pipeline as one run of a session: `run_id` labels its telemetry, and
    /// `sir` replaces the lowered templates by a rewrite the trusted checker has accepted
    /// as the same operator. (The ED oracle lowers its own copy from the HIR regardless.)
    pub fn run_pipeline_as(
        &self,
        run_id: &str,
        overrides: &PlanOverrides,
        budget: SessionBudget,
        sir: Option<&SirModel>,
    ) -> Result<PipelineReport, Vec<Diagnostic>> {
        self.run_targets(run_id, overrides, budget, sir, &[], None)
    }
    pub(crate) fn run_targets(
        &self,
        run_id: &str,
        overrides: &PlanOverrides,
        budget: SessionBudget,
        sir: Option<&SirModel>,
        targets: &[String],
        previous: Option<&PipelineReport>,
    ) -> Result<PipelineReport, Vec<Diagnostic>> {
        let checked = self.check();
        if checked.has_errors() {
            return Err(checked.diagnostics);
        }
        let (lowered, mut graph) = lower_to_sir(&checked.hir);
        let sir = sir.cloned().unwrap_or(lowered);
        let ids: Vec<_> = graph.nodes.iter().map(|(id, _)| id).collect();
        for id in ids {
            let node = &mut graph.nodes[id];
            if let Some(serde_json::Value::Object(extra)) = overrides.get(node.pass.as_str())
                && let Some(params) = node.params.as_object_mut()
            {
                for (k, v) in extra {
                    params.insert(k.clone(), v.clone());
                }
            }
        }
        let mut cx = PassCx::with_priority(checked.hir, sir, budget, &self.rule_priority);
        cx.run_id = run_id.to_string();
        cx.data_root = self.data_root.clone();
        cx.data_files = self.data_files.clone();
        let scheduler = HeuristicScheduler::new();
        if let Some(last) = previous
            && !targets.is_empty()
            && targets
                .iter()
                .all(|t| t.starts_with("oracle.") || t.starts_with("compare_"))
            && (!last.series.is_empty() || !last.effective.is_empty())
            && overrides.keys().all(|k| k.starts_with("oracle."))
        {
            for (id, n) in last.graph.nodes.iter() {
                if matches!(
                    n.pass.as_str(),
                    "pcut.coeffs" | "cluster.eval" | "sw.expand"
                ) {
                    graph.nodes[id] = n.clone();
                }
            }
            cx.series = last.series.clone();
            for series in &mut cx.series {
                series.coefficient_coverage.clear();
            }
            cx.tir_kernels = last.tir_kernels.clone();
            cx.effective = last.effective.clone();
            cx.sw_clusters = last.sw_clusters.clone();
        }
        scheduler.run_selected(&mut graph, &mut cx, targets)?;

        let declared_spreads = declared_parameter_spreads(&cx.hir);
        let mut boson_truncations: BTreeMap<smol_str::SmolStr, Vec<(String, u16)>> =
            BTreeMap::new();
        for model in &cx.hir.sw_models {
            let mut seen = std::collections::BTreeSet::new();
            let mut list = Vec::new();
            for (mode_name, &cap) in model.bose_modes.iter().zip(&model.bose_max_occ) {
                if cap > 0 {
                    let field = mode_name
                        .rsplit_once('_')
                        .map_or(mode_name.as_str(), |(f, _)| f)
                        .to_string();
                    if seen.insert((field.clone(), cap)) {
                        list.push((field, cap));
                    }
                }
            }
            if !list.is_empty() {
                boson_truncations.insert(model.name.clone(), list);
            }
        }
        let budget = crate::budget::error_budget(&crate::budget::BudgetInputs {
            effective: &cx.effective,
            series: &cx.series,
            estimates: &cx.estimates,
            spectral_errors: &cx.spectral_errors,
            data_comparisons: &cx.data_comparisons,
            inferences: &cx.inferences,
            model_comparisons: &cx.model_comparisons,
            clusters: &cx.sw_clusters,
            declared_spreads: &declared_spreads,
            boson_truncations: &boson_truncations,
        });
        let next_steps = crate::budget::next_steps(
            &cx.series,
            &cx.estimates,
            &cx.data_comparisons,
            &cx.inferences,
            &cx.model_comparisons,
        );
        for series in &mut cx.series {
            if series.coefficient_coverage.is_empty() {
                series.mark_coverage(None);
            }
        }
        let symtft_analyses = crate::symtft::analyze_core_module(&cx.hir.core);
        let transform_gate: BTreeMap<smol_str::SmolStr, Result<(), String>> = symtft_analyses
            .iter()
            .map(|a| {
                let verdict = if a.admissible {
                    Ok(())
                } else {
                    Err(a.detail.clone())
                };
                (smol_str::SmolStr::from(a.transform.as_str()), verdict)
            })
            .collect();
        let mut core_derivations = Vec::with_capacity(cx.hir.core.global_derives.len());
        for derive in &cx.hir.core.global_derives {
            match weyl_egraph::core_rewrite::execute_derive_with_gate(
                &cx.hir.core,
                derive,
                &transform_gate,
            ) {
                Ok(trace) => core_derivations.push(trace),
                Err(msg) => {
                    return Err(vec![Diagnostic::error(
                        weyl_syntax::DiagCode::E0201,
                        format!("core derivation `{}` failed: {msg}", derive.name),
                    )]);
                }
            }
        }
        Ok(PipelineReport {
            budget,
            next_steps,
            hir: cx.hir,
            sir: cx.sir,
            rewrites: cx.rewrites,
            graph,
            tir_kernels: cx.tir_kernels,
            series: cx.series,
            estimates: cx.estimates,
            critical: cx.critical,
            verdicts: cx.verdicts,
            telemetry: cx.telemetry,
            effective: cx.effective,
            sw_clusters: cx.sw_clusters,
            observables: cx.observables,
            spectral_errors: cx.spectral_errors,
            data_comparisons: cx.data_comparisons,
            inferences: cx.inferences,
            model_comparisons: cx.model_comparisons,
            core_derivations,
            symtft_analyses,
        })
    }

    /// Render a list of diagnostics to human-readable terminal text.
    pub fn render_diagnostics(&self, diags: &[Diagnostic]) -> String {
        diags
            .iter()
            .map(|d| d.render(&self.sources))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Render a list of diagnostics to a structured JSON array string.
    pub fn render_diagnostics_json(&self, diags: &[Diagnostic]) -> String {
        let arr: Vec<serde_json::Value> = diags.iter().map(|d| d.to_json(&self.sources)).collect();
        serde_json::to_string_pretty(&arr).unwrap_or_else(|_| "[]".to_string())
    }
}

#[cfg(test)]
mod incremental_tests {
    use super::*;

    const SRC: &str = include_str!("../../../examples/toric_boundary.weyl");

    /// `check_incremental` agrees with `check` on every revision, and a comment-only edit
    /// is answered by early cutoff.
    #[test]
    fn incremental_check_matches_batch_check() {
        let mut db = IncrementalDb::new();
        let mut session = CompileSession::from_source("toric_boundary.weyl", SRC);
        let render = |s: &CompileSession, out: &CheckOutput| {
            (
                format!("{:?}", out.hir),
                s.render_diagnostics_json(&out.diagnostics),
            )
        };
        let first = session.check_incremental(&mut db);
        assert_eq!(render(&session, &first), render(&session, &session.check()));

        session.set_source_text(format!("-- a note\n{SRC}"));
        let second = session.check_incremental(&mut db);
        assert_eq!(
            render(&session, &second),
            render(&session, &session.check())
        );
        assert_eq!(db.stats().early_cutoffs, 1);

        session.set_source_text(SRC.replace("claim", "claim  "));
        let third = session.check_incremental(&mut db);
        assert_eq!(render(&session, &third), render(&session, &session.check()));
    }
}

#[cfg(test)]
mod tests {
    use super::scaling_check_source;

    #[test]
    fn scaling_check_imports_the_family_module_and_states_its_convergence() {
        let source = scaling_check_source("Critical.Ising", "IsingLimit").unwrap();
        assert_eq!(
            source,
            "import WeylLib.Scaling\nimport WeylLib.«Critical»\n\
             set_option autoImplicit false\nopen WeylLib.«Critical» in\n\
             theorem weyl_checked_scaling_limit : WeylLib.ScalingFamily.Converges \
             WeylLib.«Critical».«Ising» := «IsingLimit»\n\
             #print axioms weyl_checked_scaling_limit\n"
        );
        let cross = scaling_check_source("Critical.Ising", "Proofs.Ising.limit").unwrap();
        assert!(cross.contains("import WeylLib.«Proofs».«Ising»\n"));
        // Unqualified families and anything outside the name alphabet are not checkable.
        for (model, theorem) in [
            ("Ising", "IsingLimit"),
            ("Critical.Ising", "sorry := by"),
            ("Critical.Ising»", "T"),
            ("Critical..Ising", "T"),
        ] {
            assert_eq!(scaling_check_source(model, theorem), None);
        }
    }
}
