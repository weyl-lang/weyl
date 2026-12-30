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

use crate::pass::{HeuristicScheduler, PassCx};

/// Both the pipeline and Lean export must use the host's exact same carriers and transforms.
pub(crate) fn execute_core(
    core: &weyl_core::CoreModule,
    findings: &weyl_symtft::SymTftFindings,
) -> Result<Vec<weyl_core::DerivationTrace>, String> {
    let host = weyl_egraph::core_rewrite::DeriveHost {
        verdicts: &findings.verdicts,
        prover: &prove_core_equiv,
        carriers: weyl_symtft::CARRIERS,
    };
    core.global_derives
        .iter()
        .map(|derive| {
            weyl_egraph::core_rewrite::execute_derive_with_host(core, derive, &host)
                .map_err(|msg| format!("core derivation `{}` failed: {msg}", derive.name))
        })
        .collect()
}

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
fn verify_scaling(model: &str, theorem: &str) -> weyl_hir::KernelOutcome {
    use weyl_hir::KernelOutcome;
    let Some(source) = scaling_check_source(model, theorem) else {
        return KernelOutcome::NotRun("invalid scaling citation".into());
    };
    let project = weyl_lean::lean::LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        return KernelOutcome::NotRun(reason);
    }
    let names = [SCALING_CHECK.to_string()];
    let output = match project.verified(&source, &names, &[]) {
        Ok(output) => output,
        Err(reason) => return KernelOutcome::NotRun(reason),
    };
    scaling_outcome(&source, &output, &names)
}

fn scaling_outcome(
    source: &str,
    output: &weyl_lean::lean::LeanOutput,
    names: &[String],
) -> weyl_hir::KernelOutcome {
    use weyl_hir::KernelOutcome;
    let Some(reason) = weyl_lean::lean::audit_error(output, names, &[]) else {
        return KernelOutcome::Proved;
    };
    // A failed import, missing report or resource limit says nothing about the citation.
    if output.errors().any(|error| {
        let text = error.text.to_ascii_lowercase();
        [
            "timeout",
            "heartbeats",
            "recursion",
            "memory",
            "stack",
            "interrupt",
            "killed",
        ]
        .iter()
        .any(|term| text.contains(term))
    }) {
        return KernelOutcome::NotRun(reason);
    }
    let rejected = if let Some(error) = output.errors().next() {
        let text = error.text.to_ascii_lowercase();
        error
            .line
            .checked_sub(1)
            .and_then(|index| source.lines().nth(index as usize))
            .is_some_and(|line| line.starts_with("theorem "))
            && [
                "type mismatch",
                "unknown identifier",
                "unknown constant",
                "unsolved goals",
                "failed to synthesize",
                "proof mismatch",
            ]
            .iter()
            .any(|term| text.contains(term))
    } else {
        output.success
            && output
                .axioms_of(SCALING_CHECK)
                .is_some_and(|axioms| !weyl_lean::lean::foreign_axioms(&axioms, &[]).is_empty())
    };
    if rejected {
        KernelOutcome::Refuted(reason)
    } else {
        KernelOutcome::NotRun(reason)
    }
}

/// Decide a Core equation in the theory's fusion category if it has one, and by equality
/// saturation otherwise.
fn prove_core_equiv(
    theory: &weyl_core::CoreTheory,
    params: &[(smol_str::SmolStr, weyl_core::Obj)],
    lhs: &weyl_core::CoreTerm,
    rhs: &weyl_core::CoreTerm,
) -> bool {
    weyl_symtft::prove_exact_equiv(
        theory,
        params,
        lhs,
        rhs,
        weyl_egraph::core_rewrite::prove_exact_equiv_in_theory,
    )
}

/// What the compiler answers for the elaborator.
const HOST: weyl_hir::Host = weyl_hir::Host {
    verify_condensate: Some(|theory, labels| {
        use weyl_hir::KernelOutcome;
        use weyl_lean::modular::{Failure, lagrangian_status};
        match lagrangian_status(theory, labels) {
            Ok(()) => KernelOutcome::Proved,
            Err(Failure::Refuted(reason)) => KernelOutcome::Refuted(reason),
            Err(Failure::NotRun(reason)) => KernelOutcome::NotRun(reason),
        }
    }),
    verify_scaling: Some(verify_scaling),
    expand: crate::sw_pass::effective_hamiltonian,
    prove_core_equiv,
    core_carriers: weyl_symtft::CARRIERS,
    mpo_loops: weyl_symtft::mpo_loops,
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
    pub artifacts: weyl_hir::ElaborationArtifacts,
    pub hir: HirModule,
    pub diagnostics: Vec<Diagnostic>,
    /// The exact-layer statements (`solve`, `theorem`) after static checking.
    pub exact: crate::exact::ExactProgram,
    /// Share the same candidates between diagnostics, derivations and kernel replay.
    symtft: weyl_symtft::SymTftFindings,
    symtft_subjects: Option<String>,
    pub(crate) routes: weyl_lean::derivation::Routes,
}

fn has_symtft(core: &weyl_core::CoreModule) -> bool {
    use weyl_core::TransformKind;
    core.global_transforms.iter().any(|t| {
        matches!(
            t.kind,
            TransformKind::Condense { .. } | TransformKind::Dual { .. }
        )
    })
}

impl CheckOutput {
    /// Exact evidence cannot discharge claims left open by elaboration.
    pub fn exact_verification(&self, report: &crate::exact::ExactReport) -> &'static str {
        let elaboration = if self.artifacts.open_lean_obligations.is_empty()
            && self.artifacts.undecided_claims.is_empty()
        {
            "not_requested"
        } else {
            "inconclusive"
        };
        combined_verification(report.verification(), elaboration)
    }

    pub fn has_errors(&self) -> bool {
        self.diagnostics.iter().any(Diagnostic::is_error)
    }

    /// The frontend result is editable. Never export or execute cached
    /// transform candidates against a changed Core presentation.
    pub(crate) fn checked_symtft(&self) -> Result<&weyl_symtft::SymTftFindings, String> {
        if self.symtft.reports.is_empty() && !has_symtft(&self.hir.core) {
            return Ok(&self.symtft);
        }
        if !self.symtft_subjects.as_ref().is_some_and(|s| {
            fingerprint(&(&self.hir.core, &self.symtft.reports)).as_ref() == Some(s)
        }) {
            return Err("Core transforms changed after analysis; recheck the edited model".into());
        }
        Ok(&self.symtft)
    }
}

/// Output of executing the full M0 compilation & scheduling pipeline.
#[derive(Debug, serde::Serialize)]
pub struct PipelineReport {
    #[serde(skip)]
    pub elaboration: weyl_hir::ElaborationArtifacts,
    #[serde(skip)]
    pub hir: HirModule,
    #[serde(skip)]
    pub sir: SirModel,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub rewrites: BTreeMap<smol_str::SmolStr, weyl_egraph::EquivalenceProof>,
    #[serde(skip)]
    pub graph: DeriveGraph,
    #[serde(flatten)]
    pub artifacts: crate::pass::Artifacts,
    pub telemetry: Vec<TelemetryRecord>,
    /// Executed Core Weyl programmable derivation traces.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub core_derivations: Vec<weyl_core::DerivationTrace>,
    /// Kernel checks of declared realization laws and diagram functoriality.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub realization_lean: Option<weyl_core::LeanCheck>,
    /// Closed relations and exact rewrite rules of declared fusion theories.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fusion_laws_lean: Option<weyl_core::LeanCheck>,
    /// SymTFT condensation and duality analyses.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub symtft_analyses: Vec<weyl_symtft::SymTftAnalysis>,
    /// The modular data the analyses rest on, for [`PipelineReport::checked_by_lean`].
    #[serde(skip)]
    pub symtft_instances: Vec<weyl_symtft::ModularInstance>,
    /// The exact realization chosen for each transform while executing the trace.
    #[serde(skip)]
    routes: weyl_lean::derivation::Routes,
    /// Bind editable display fields to the actual candidates and the latest
    /// kernel judgments. Offline serialization does not contain proof authority.
    #[serde(skip)]
    core_evidence: Option<Box<CoreEvidence>>,
    /// What the built-in scheduler would do about each verdict the data left undecided.
    pub next_steps: Vec<crate::budget::NextStep>,
    /// The sources of error of every result that is not exact.
    pub budget: Vec<crate::budget::ErrorBudget>,
}

/// Bind each claim to the original transform and the shared immutable
/// modular table. Retain fingerprints of large Core terms, not a second
/// module or a copy of each derivation. No candidate search occurs here.
#[derive(Debug)]
struct CoreEvidence {
    subjects: Option<String>,
    trace_inputs: Option<String>,
    instances: Vec<weyl_symtft::ModularInstance>,
    accepted: Option<String>,
}

fn fingerprint(value: &impl serde::Serialize) -> Option<String> {
    serde_json::to_vec(value)
        .ok()
        .map(|bytes| weyl_syntax::sha256_hex(&bytes))
}

impl CoreEvidence {
    fn matches(&self, report: &PipelineReport) -> bool {
        self.accepted
            .as_ref()
            .is_some_and(|accepted| report.judgment_fingerprint().as_ref() == Some(accepted))
            && self.instances.len() == report.symtft_instances.len()
            && self
                .instances
                .iter()
                .zip(&report.symtft_instances)
                .all(|(a, b)| {
                    std::sync::Arc::ptr_eq(&a.category, &b.category) && a.claims == b.claims
                })
    }
}

impl std::ops::Deref for PipelineReport {
    type Target = crate::pass::Artifacts;
    fn deref(&self) -> &Self::Target {
        &self.artifacts
    }
}

impl PipelineReport {
    fn has_core_claims(&self) -> bool {
        !self.core_derivations.is_empty()
            || !self.symtft_analyses.is_empty()
            || !self.symtft_instances.is_empty()
            || self.realization_lean.is_some()
            || self.fusion_laws_lean.is_some()
    }

    fn subjects_fingerprint(&self) -> Option<String> {
        fingerprint(&(&self.hir.core, &self.symtft_analyses))
    }

    /// Bind the exact run, including the presentation used by standalone
    /// export (skipped by DerivationTrace's ordinary JSON representation).
    /// Only the Lean result may be replaced on an independent replay.
    fn trace_inputs(&self) -> impl serde::Serialize + '_ {
        self.core_derivations
            .iter()
            .map(|trace| {
                let weyl_core::DerivationTrace {
                    name,
                    theory,
                    start,
                    result,
                    final_grade,
                    steps,
                    presentation,
                    lean: _,
                } = trace;
                (
                    name,
                    theory,
                    start,
                    result,
                    final_grade,
                    steps,
                    presentation,
                )
            })
            .collect::<Vec<_>>()
    }

    fn judgment_fingerprint(&self) -> Option<String> {
        fingerprint(&(
            &self.hir.core,
            self.trace_inputs(),
            self.core_derivations
                .iter()
                .map(|d| &d.lean)
                .collect::<Vec<_>>(),
            &self.symtft_analyses,
            &self.realization_lean,
            &self.fusion_laws_lean,
        ))
    }

    pub fn pending(&self) -> impl Iterator<Item = &TelemetryRecord> {
        self.pending_attempts(false)
    }

    pub(crate) fn pending_attempts(&self, legacy: bool) -> impl Iterator<Item = &TelemetryRecord> {
        // Preserve attempt order and legacy hashes. For current reports, only
        // a node's final attempt can leave it waiting after a fallback.
        let mut last = BTreeMap::new();
        if !legacy {
            for (i, record) in self.telemetry.iter().enumerate() {
                if let Some(id) = record.graph_node {
                    last.insert(id, i);
                }
            }
        }
        self.telemetry.iter().enumerate().filter_map(move |(i, r)| {
            (r.status == "needs_more"
                && r.graph_node
                    .is_none_or(|id| last.get(&id).is_none_or(|&j| j == i)))
            .then_some(r)
        })
    }

    fn comparison_failed(&self) -> bool {
        self.verdicts
            .iter()
            .any(|(_, v)| matches!(v, Verdict::Fail(_)))
    }

    pub fn status(&self) -> &'static str {
        if self.comparison_failed() {
            return "failed";
        }
        self.status_for_attempts(false)
    }

    /// Older logs kept all pending attempts and treated comparison failures as inconclusive.
    pub(crate) fn status_for_attempts(&self, legacy: bool) -> &'static str {
        if self.pending_attempts(legacy).next().is_some() {
            "pending"
        } else if self.obstructed() {
            "obstructed"
        } else if self.symtft_analyses.iter().any(|a| a.undetermined)
            || self.verdicts.iter().any(|(_, v)| !v.is_pass())
        {
            "inconclusive"
        } else {
            "completed"
        }
    }

    fn obstructed(&self) -> bool {
        let mut analyses = self.symtft_analyses.iter();
        analyses.any(|a| !a.admissible && !a.undetermined)
    }

    /// Hand the Core proofs and the instance data behind the SymTFT analyses to the Lean kernel and record what it
    /// accepted. A run does not do this by itself: its record has to replay without Lean.
    pub fn checked_by_lean(mut self) -> Result<Self, Vec<Diagnostic>> {
        use weyl_lean::modular::{Failure, check_claims};
        let project = weyl_lean::lean::LeanProject::discover();
        let core = &self.hir.core;
        let error =
            |message: String| vec![Diagnostic::error(weyl_syntax::DiagCode::E0372, message)];
        // A repeat audit must never inherit a success, even when a
        // transform has no certificate or Lean is unavailable.
        for report in &mut self.symtft_analyses {
            report.lean = weyl_symtft::SymTftAnalysis::pending_check();
        }
        let original = self.core_evidence.as_deref();
        let instances = original.map_or(&[][..], |e| e.instances.as_slice());
        let same_subjects = original
            .and_then(|e| e.subjects.as_ref())
            .is_some_and(|s| self.subjects_fingerprint().as_ref() == Some(s));
        if instances.len() != self.symtft_instances.len()
            || (!same_subjects
                && (!self.routes.is_empty()
                    || !self.symtft_analyses.is_empty()
                    || has_symtft(core)))
        {
            return Err(error(
                "SymTFT analysis no longer matches the declared transforms".into(),
            ));
        }
        let same_traces = original.map_or(self.core_derivations.is_empty(), |e| {
            e.trace_inputs.as_ref().is_some_and(|expected| {
                fingerprint(&self.trace_inputs()).as_ref() == Some(expected)
            })
        });
        if !same_traces
            || self
                .core_derivations
                .iter()
                .map(|d| (&d.theory, &d.name))
                .ne(core.global_derives.iter().map(|d| (&d.theory, &d.name)))
        {
            return Err(error(
                "Core derivations no longer match the declared proofs".into(),
            ));
        }
        if !self.core_derivations.is_empty() {
            let checks = self
                .routes
                .check_all(&project, core, &self.core_derivations)
                .map_err(error)?;
            if checks.len() != self.core_derivations.len() {
                return Err(error("missing Lean derivation result".into()));
            }
            for (trace, check) in self.core_derivations.iter_mut().zip(checks) {
                trace.lean = check;
            }
        }
        self.realization_lean = weyl_lean::realize::audit_module(&project, core).map_err(error)?;
        self.fusion_laws_lean = weyl_lean::fusion_trace::check_laws(&project, core);
        for (instance, expected) in self.symtft_instances.iter().zip(instances) {
            if !std::sync::Arc::ptr_eq(&instance.category, &expected.category)
                || instance
                    .claims
                    .iter()
                    .map(|(i, _)| i)
                    .ne(expected.claims.iter().map(|(i, _)| i))
            {
                return Err(error(
                    "SymTFT certificate refers to a different bulk or transform".into(),
                ));
            }
            let claims = instance.claims.iter().map(|(_, c)| c).collect::<Vec<_>>();
            let checks = match check_claims(&project, &instance.category, &claims) {
                Ok(checks) => checks,
                Err(Failure::NotRun(reason)) => vec![
                    weyl_core::LeanCheck::unchecked([format!(
                        "the kernel evaluation did not run: {reason}"
                    )]);
                    claims.len()
                ],
                Err(Failure::Refuted(reason)) => {
                    return Err(error(format!(
                        "Lean refutes the SymTFT data of {}: {reason}",
                        instance.category.name
                    )));
                }
            };
            // Let the kernel refute malformed multiplicities first. A true
            // theorem about a different algebra or permutation still cannot
            // certify this transform.
            if instance.claims != expected.claims {
                return Err(error(
                    "SymTFT certificate does not match the declared transform".into(),
                ));
            }
            if checks.len() != claims.len() {
                return Err(error("missing SymTFT certificate result".into()));
            }
            for ((index, _), check) in instance.claims.iter().zip(checks) {
                let Some(report) = self.symtft_analyses.get_mut(*index) else {
                    return Err(error(
                        "SymTFT certificate has no corresponding transform".into(),
                    ));
                };
                report.lean = check;
            }
        }
        // Replaying an edited Core module can still yield useful failures.
        // It cannot establish the original compilation's verdict.
        let accepted = same_subjects.then(|| self.judgment_fingerprint()).flatten();
        if let Some(evidence) = self.core_evidence.as_mut() {
            evidence.accepted = accepted;
        }
        Ok(self)
    }

    /// How far independent checks support the results. Exact conclusions of the core calculus
    /// and of SymTFT stay inconclusive until Lean has checked them.
    pub fn verification(&self) -> &'static str {
        if self.comparison_failed() {
            return "failed";
        }
        if self.core_evidence.as_ref().map_or_else(
            || {
                let core = &self.hir.core;
                self.has_core_claims()
                    || !core.global_derives.is_empty()
                    || has_symtft(core)
                    || weyl_lean::realize::has_obligations(core)
                    || weyl_lean::fusion_trace::pending_laws(core).is_some()
            },
            |e| !e.matches(self),
        ) || self.symtft_analyses.iter().any(|r| r.undetermined)
        {
            return "inconclusive";
        }
        let derived = self.core_derivations.iter().map(|d| &d.lean);
        let analysed = self.symtft_analyses.iter().map(|a| &a.lean);
        let mut checks = derived
            .chain(analysed)
            .chain(&self.realization_lean)
            .chain(&self.fusion_laws_lean)
            .peekable();
        let requested = checks.peek().is_some() || !self.verdicts.is_empty();
        let unproved = checks.any(|lean| !lean.is_complete());
        if unproved
            || !self.elaboration.open_lean_obligations.is_empty()
            || !self.elaboration.undecided_claims.is_empty()
        {
            "inconclusive"
        } else if self.obstructed() {
            "failed"
        } else if self.verdicts.iter().any(|(_, v)| !v.is_pass()) {
            "inconclusive"
        } else if !requested {
            "not_requested"
        } else {
            "pass"
        }
    }
}

/// Combine independent verification results without discarding an open obligation.
pub fn combined_verification(exact: &str, pipeline: &str) -> &'static str {
    match (exact, pipeline) {
        ("failed", _) | (_, "failed") => "failed",
        ("not_requested", "not_requested") => "not_requested",
        ("pass", "pass" | "not_requested") | ("not_requested", "pass") => "pass",
        _ => "inconclusive",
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
        self.finish_check(&parsed, elab)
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
        self.finish_check(&parsed, (*elab).clone())
    }

    fn finish_check(&self, parsed: &Parse, elab: weyl_hir::ElaborateResult) -> CheckOutput {
        let weyl_hir::ElaborateResult {
            module,
            mut artifacts,
            diagnostics: elab_diagnostics,
            ..
        } = elab;
        let mut diagnostics = parsed.diagnostics.clone();
        let declared = weyl_hir::elaborate::declarations(&parsed.syntax(), self.file_id).module;
        let mut exact = crate::exact::analyze_module(&declared, &module);
        diagnostics.extend(elab_diagnostics);
        for transform in &module.core.global_transforms {
            if let weyl_core::TransformKind::Dual {
                realization: Some(name),
            } = &transform.kind
                && module.core.realizations().any(|r| {
                    r.name == *name
                        && r.source_theory == transform.input_theory
                        && r.target_theory == transform.output_theory
                        && !r.gen_map.is_empty()
                })
            {
                artifacts.open_lean_obligations.push((transform.name.to_string().into(),format!(
                    "the generator images of {name} still need to be identified with the categorical lift"
                )));
            }
        }
        for (target, reason) in &artifacts.refuted_scaling {
            diagnostics.push(Diagnostic::error(
                weyl_syntax::DiagCode::E0520,
                format!("Lean rejected scaling theorem `{target}`: {reason}"),
            ));
        }
        for (target, reason) in &artifacts.open_lean_obligations {
            diagnostics.push(Diagnostic::warning(
                weyl_syntax::DiagCode::E0520,
                format!("Lean verification did not run for `{target}`: {reason}"),
            ));
        }
        diagnostics.extend(exact.diagnostics.iter().cloned());
        exact
            .diagnostics
            .extend(exact.gauge.diagnostics.iter().cloned());
        diagnostics.extend(crate::sw_observables::check(&module));
        if let weyl_hir::ModelFamily::DoubleCylinder(m) = &module.family {
            let supported =
                weyl_series::quantum_double::supports(&m.group, &m.subgroup, m.j, m.pure, m.total)
                    .and_then(|()| match m.compare {
                        Some(l) => weyl_oracle::quantum_double::supports(
                            &m.group,
                            &m.subgroup,
                            m.j,
                            m.pure,
                            m.total,
                            l,
                        ),
                        None => Ok(()),
                    });
            if let Err(reason) = supported {
                let mut diagnostic = Diagnostic::error(weyl_syntax::DiagCode::E0412, reason);
                if let Some(span) = module.items.iter().find_map(|(id, item)| match item {
                    weyl_hir::Item::Expand(_) => module.spans.items.get(&id),
                    _ => None,
                }) {
                    diagnostic = diagnostic.with_primary_label(*span, "double cylinder expansion");
                }
                diagnostics.push(diagnostic);
            }
        }
        let mut symtft = weyl_symtft::SymTftFindings::default();
        let mut routes = weyl_lean::derivation::Routes::default();
        if !diagnostics.iter().any(|d| d.is_error()) {
            for msg in weyl_symtft::verify_fusion_theories(&module.core) {
                diagnostics.push(Diagnostic::error(weyl_syntax::DiagCode::E0201, msg));
            }
            (symtft, routes) = weyl_lean::derivation::Routes::analyze(&module.core);
            for analysis in &symtft.reports {
                if !analysis.admissible {
                    diagnostics.push(Diagnostic::warning(
                        weyl_syntax::DiagCode::E0520,
                        format!(
                            "SymTFT transform `{}` ({} -> {}) is {}: {}",
                            analysis.transform,
                            analysis.bulk_theory,
                            analysis.target_theory,
                            if analysis.undetermined {
                                "undetermined"
                            } else {
                                "obstructed"
                            },
                            analysis.detail
                        ),
                    ));
                }
            }
        }
        CheckOutput {
            symtft_subjects: (!symtft.reports.is_empty())
                .then(|| fingerprint(&(&module.core, &symtft.reports)))
                .flatten(),
            hir: module,
            artifacts,
            routes,
            symtft,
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
        use weyl_hir::ModelFamily;
        let rendered = match &checked.hir.family {
            ModelFamily::Tensor(_) => exact
                .tensor
                .active
                .then(|| crate::tensor_model::render(&exact.tensor)),
            ModelFamily::Cohomology(_) => exact
                .cohomology
                .active
                .then(|| weyl_models::cohomology_model::render(&exact.cohomology)),
            ModelFamily::StringNet(_) => exact
                .string_net
                .active
                .then(|| crate::string_net_model::render(&exact.string_net)),
            ModelFamily::Gauge(gauge) if !gauge.active => None,
            ModelFamily::Gauge(gauge) => {
                let mut text = weyl_models::gauge_model::render(gauge);
                if expand {
                    for c in &gauge.constructions {
                        let _ = writeln!(text, "{}\n{}", c.source, c.expansion);
                    }
                }
                Some(text)
            }
            ModelFamily::Hamiltonian | ModelFamily::DoubleCylinder(_) => None,
        };
        if let Some(rendered) = rendered {
            out.push_str("Unverified model data from Rust. Run `weylc run` for Lean checks.\n");
            out.push_str(&rendered);
            if exact.pure {
                return Ok(out);
            }
            if !checked.hir.core.theories.is_empty() {
                let _ = writeln!(out, "\n-- core theories");
                for (tname, theory) in &checked.hir.core.theories {
                    let carrier = theory
                        .carrier
                        .as_ref()
                        .map(|c| format!(", carrier {c}"))
                        .unwrap_or_default();
                    let _ = writeln!(
                        out,
                        "theory {tname}: {} object(s), {} generator(s), {} rule(s), {} derive(s){carrier}",
                        theory.objects.len(),
                        theory.generators.len(),
                        theory.rules.len(),
                        theory.derives.len()
                    );
                }
                for tr in &checked.hir.core.global_transforms {
                    let _ = writeln!(
                        out,
                        "transform {} : {} -> {} ({:?})",
                        tr.name, tr.input_theory, tr.output_theory, tr.kind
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
    /// as the same operator. `oracle.double` reads the shared `sir.cylinder`.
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
        self.run_checked_targets(
            self.check(),
            run_id,
            overrides,
            budget,
            sir,
            (targets, previous),
        )
    }

    /// Continue from this session's frontend result without elaborating a second time.
    pub fn run_checked_with(
        &self,
        checked: CheckOutput,
        overrides: &PlanOverrides,
        budget: SessionBudget,
    ) -> Result<PipelineReport, Vec<Diagnostic>> {
        self.run_checked_targets(checked, "r-000001", overrides, budget, None, (&[], None))
    }

    pub(crate) fn run_checked_targets(
        &self,
        checked: CheckOutput,
        run_id: &str,
        overrides: &PlanOverrides,
        budget: SessionBudget,
        sir: Option<&SirModel>,
        (targets, previous): (&[String], Option<&PipelineReport>),
    ) -> Result<PipelineReport, Vec<Diagnostic>> {
        if checked.has_errors() {
            return Err(checked.diagnostics);
        }
        checked
            .checked_symtft()
            .map_err(|message| vec![Diagnostic::error(weyl_syntax::DiagCode::E0372, message)])?;
        let (lowered, mut graph) = lower_to_sir(&checked.hir);
        let scheduler = HeuristicScheduler::new();
        for (pass, params) in overrides {
            scheduler.validate_step(pass, params).map_err(|message| {
                vec![Diagnostic::error(weyl_syntax::DiagCode::E0412, message)]
            })?;
        }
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
        cx.elaboration = checked.artifacts;
        cx.run_id = run_id.to_string();
        cx.data_root = self.data_root.clone();
        cx.data_files = self.data_files.clone();
        scheduler.run_reusing(&mut graph, &mut cx, targets, previous)?;

        let declared_spreads = declared_parameter_spreads(&cx.hir);
        let idealizations = crate::budget::Idealizations::of(&cx.hir).with_spin_waves(&cx);
        let mut budget = crate::budget::error_budget(&crate::budget::BudgetInputs {
            graph: &graph,
            effective: &cx.effective,
            series: &cx.series,
            estimates: &cx.estimates,
            spectral_errors: &cx.spectral_errors,
            data_comparisons: &cx.data_comparisons,
            inferences: &cx.inferences,
            model_comparisons: &cx.model_comparisons,
            clusters: &cx.sw_clusters,
            declared_spreads: &declared_spreads,
            idealizations: &idealizations,
        });
        for (name, err) in &cx.mapping_errors {
            let mut entries = err.budget();
            idealizations.enter(name, &mut entries);
            budget.push(crate::budget::ErrorBudget {
                targets: vec![name.clone()],
                entries,
                certified: None,
            });
        }
        let next_steps = crate::budget::next_steps(
            &cx.series,
            &cx.estimates,
            &cx.data_comparisons,
            &cx.inferences,
            &cx.model_comparisons,
            &idealizations,
        );
        for series in &mut cx.artifacts.series {
            if series.coefficient_coverage.is_empty() {
                series.mark_coverage(None);
            }
        }
        let symtft = checked.symtft;
        let core_derivations = execute_core(&cx.hir.core, &symtft)
            .map_err(|message| vec![Diagnostic::error(weyl_syntax::DiagCode::E0201, message)])?;
        let mut report = PipelineReport {
            core_evidence: None,
            budget,
            next_steps,
            realization_lean: weyl_lean::realize::has_obligations(&cx.hir.core).then(|| {
                weyl_core::LeanCheck::unchecked([
                    "preservation of relations and generator attributes, and descent of diagram maps",
                ])
            }),
            fusion_laws_lean: weyl_lean::fusion_trace::pending_laws(&cx.hir.core),
            hir: cx.hir,
            elaboration: cx.elaboration,
            sir: cx.sir,
            rewrites: cx.rewrites,
            graph,
            artifacts: cx.artifacts,
            telemetry: cx.telemetry,
            core_derivations,
            symtft_analyses: symtft.reports,
            symtft_instances: symtft.instances,
            routes: checked.routes,
        };
        if report.has_core_claims() {
            let trace_inputs = fingerprint(&report.trace_inputs());
            report.core_evidence = Some(Box::new(CoreEvidence {
                subjects: checked
                    .symtft_subjects
                    .or_else(|| report.subjects_fingerprint()),
                trace_inputs,
                instances: report.symtft_instances.clone(),
                accepted: None,
            }));
        }
        Ok(report)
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

    #[test]
    fn open_lean_obligation_warns_without_rejecting_the_program() {
        let session = CompileSession::from_source(
            "open.weyl",
            "given M : lattice model from Critical.Ising\ndefine C ≔ scaling_limit of M by theorem IsingLimit\n",
        );
        let parsed = session.parse();
        let host = weyl_hir::Host {
            verify_scaling: Some(|_, _| weyl_hir::KernelOutcome::NotRun("no lake".into())),
            ..HOST
        };
        let elab = elaborate_with_host(&parsed.syntax(), session.file_id, host);
        let checked = session.finish_check(&parsed, elab);
        assert!(!checked.has_errors());
        assert_eq!(checked.artifacts.open_lean_obligations.len(), 1);
        assert!(
            checked
                .diagnostics
                .iter()
                .any(|d| d.code == weyl_syntax::DiagCode::E0520
                    && d.message == "Lean verification did not run for `IsingLimit`: no lake")
        );
    }

    #[test]
    fn refuted_scaling_rejects_the_program() {
        let session = CompileSession::from_source(
            "refuted.weyl",
            "given M : lattice model from Critical.Ising\ndefine C ≔ scaling_limit of M by theorem IsingLimit\n",
        );
        let parsed = session.parse();
        let host = weyl_hir::Host {
            verify_scaling: Some(|_, _| weyl_hir::KernelOutcome::Refuted("type mismatch".into())),
            ..HOST
        };
        let elab = elaborate_with_host(&parsed.syntax(), session.file_id, host);
        let checked = session.finish_check(&parsed, elab);
        assert!(checked.diagnostics.iter().any(|d| d.is_error()
            && d.code == weyl_syntax::DiagCode::E0520
            && d.message == "Lean rejected scaling theorem `IsingLimit`: type mismatch"));
    }

    #[test]
    fn scaling_only_refutes_proof_errors_on_the_theorem_line() {
        use weyl_hir::KernelOutcome;
        use weyl_lean::lean::{LeanMessage, LeanOutput, Severity};
        let classify = |line, text: &str| {
            scaling_outcome(
                "import M\ntheorem t : T := p",
                &LeanOutput {
                    success: false,
                    messages: vec![LeanMessage {
                        line,
                        text: text.into(),
                        severity: Severity::Error,
                    }],
                },
                &[SCALING_CHECK.into()],
            )
        };
        for resource in [
            "Timeout",
            "HEARTBEATS",
            "Recursion",
            "Memory",
            "Stack",
            "Interrupt",
            "Killed",
        ] {
            assert!(matches!(
                classify(2, &format!("type mismatch: {resource}")),
                KernelOutcome::NotRun(_)
            ));
        }
        assert!(matches!(
            classify(1, "type mismatch"),
            KernelOutcome::NotRun(_)
        ));
        assert!(matches!(
            classify(2, "type mismatch"),
            KernelOutcome::Refuted(_)
        ));
    }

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

#[test]
fn pipeline_report_json_contract() {
    let report = CompileSession::from_source("empty.weyl", "")
        .run_pipeline()
        .unwrap();
    assert_eq!(
        serde_json::to_value(report).unwrap(),
        serde_json::json!({
            "series": [], "estimates": [], "critical": [], "verdicts": [], "telemetry": [],
            "effective": [], "observables": {}, "spectral_errors": [], "data_comparisons": [],
            "inferences": [], "model_comparisons": [], "next_steps": [], "budget": []
        })
    );
}
