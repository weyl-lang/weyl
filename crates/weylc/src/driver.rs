//! Staged compiler session driver (`CompileSession`) exposing:
//! `parse()` → `check()` → `lower_sir()` → `run_pipeline()`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use anyhow::{Context, Result};
use weyl_hir::{DeriveGraph, HirModule, IncrementalDb, SirModel, elaborate, lower_to_sir};
use weyl_mcp::{SessionBudget, TelemetryRecord};
use weyl_oracle::Verdict;
use weyl_syntax::{Diagnostic, FileId, Parse, SourceMap, format_cst, parse};
use weyl_tir::TirKernel;

use crate::pass::{Estimate, HeuristicScheduler, NamedSeries, PassCx};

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
#[derive(Debug)]
pub struct PipelineReport {
    pub hir: HirModule,
    pub sir: SirModel,
    pub graph: DeriveGraph,
    pub tir_kernels: Vec<TirKernel>,
    /// Every computed series under the name the program gave it.
    pub series: Vec<NamedSeries>,
    /// Extrapolated numbers with their measured spread.
    pub estimates: Vec<Estimate>,
    pub verdicts: Vec<(String, Verdict)>,
    pub telemetry: Vec<TelemetryRecord>,
    /// Effective Hamiltonians of the program's Schrieffer–Wolff expansions.
    pub effective: Vec<weyl_hir::EffectiveHamiltonian>,
    pub observables: BTreeMap<String, weyl_num::Rational>,
    pub spectral_errors: Vec<weyl_oracle::sw::SpectralError>,
}

/// Pass parameters that replace the defaults of every derive-graph node running that pass,
/// keyed by pass name (`"cluster.eval" → {"order": 8}`). This is the whole parameter space
/// a schedule may touch.
pub type PlanOverrides = BTreeMap<String, serde_json::Value>;

/// Stateful compiler session for one source file.
#[derive(Debug, Clone)]
pub struct CompileSession {
    pub sources: SourceMap,
    pub file_id: FileId,
}

impl CompileSession {
    pub fn from_source(name: impl Into<String>, src: impl Into<String>) -> Self {
        let mut sources = SourceMap::new();
        let file_id = sources.add_file(name, src);
        Self { sources, file_id }
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let src = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read `{}`", path.display()))?;
        Ok(Self::from_source(path.display().to_string(), src))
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
        let parsed = self.parse();
        format_cst(&parsed.syntax())
    }

    /// Stage 2: two-pass CST → HIR elaboration and physical type checking.
    pub fn check(&self) -> CheckOutput {
        let parsed = self.parse();
        let elab = elaborate(&parsed.syntax(), self.file_id);
        self.finish_check(&parsed, elab.module, elab.diagnostics)
    }

    /// [`Self::check`] through a cross-edit [`IncrementalDb`]: the source is fed to `db`,
    /// whose parse and elaboration memos are reused when the edit leaves them valid (see
    /// `IncrementalDb` for the structure/layout cutoff rules). The output is identical to
    /// `check()`; this is what `weylc check --watch` runs on every save.
    pub fn check_incremental(&self, db: &mut IncrementalDb) -> CheckOutput {
        db.set_source(self.file_id, self.source_text());
        let parsed = db.parse_file(self.file_id);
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
        let exact = crate::exact::analyze(&parsed.syntax(), self.file_id);
        // A lattice model over a group parameter lives on `Qudit<G>`; the Pauli front
        // end has nothing to say about it, and `gauge_model` reads every statement.
        if !exact.gauge.active
            && !exact.string_net.active
            && !exact.cohomology.active
            && !exact.tensor.active
        {
            diagnostics.extend(elab_diagnostics);
        }
        diagnostics.extend(exact.diagnostics.iter().cloned());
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
        if checked.exact.tensor.active {
            return Ok(crate::tensor_model::render(&checked.exact.tensor));
        }
        if checked.exact.cohomology.active {
            return Ok(crate::cohomology_model::render(&checked.exact.cohomology));
        }
        if checked.exact.string_net.active {
            return Ok(crate::string_net_model::render(&checked.exact.string_net));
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
                Some(info) => weyl_types::Typed::exact(weyl_types::Ty::model(info.ty.clone()))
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
        let mut cx = PassCx::new(checked.hir, sir, budget);
        cx.run_id = run_id.to_string();
        let scheduler = HeuristicScheduler::new();
        scheduler.run_all(&mut graph, &mut cx)?;

        Ok(PipelineReport {
            hir: cx.hir,
            sir: cx.sir,
            graph,
            tir_kernels: cx.tir_kernels,
            series: cx.series,
            estimates: cx.estimates,
            verdicts: cx.verdicts,
            telemetry: cx.telemetry,
            effective: cx.effective,
            observables: cx.observables,
            spectral_errors: cx.spectral_errors,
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
