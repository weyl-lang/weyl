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

/// Execute exact fallback work (full or statement-only) while consistently
/// propagating budget exhaustion into `cx.exact_report`, `cx.artifacts`, and `cx.telemetry`.
fn run_exact_fallback(
    cx: &mut PassCx,
    exact_prog: &crate::exact::ExactProgram,
    has_exact_nodes: bool,
    verify_exact_lean: bool,
) {
    let needs_full_fallback = !has_exact_nodes && cx.exact_report.is_none();
    let needs_stmt_fallback = has_exact_nodes
        && (!exact_prog.solves.is_empty() || !exact_prog.theorems.is_empty());
    if !needs_full_fallback && !needs_stmt_fallback {
        return;
    }
    let t0 = std::time::Instant::now();
    let (extra, pre_expired) = if cx
        .deadline
        .is_some_and(|d| std::time::Instant::now() >= d)
    {
        let subject = if needs_full_fallback {
            "exact"
        } else {
            "exact.statements"
        };
        (
            crate::exact::ExactReport::budget_exhausted(
                subject,
                "session budget deadline exceeded before exact fallback execution",
            ),
            true,
        )
    } else if needs_full_fallback {
        (
            crate::exact::execute_with_deadline(exact_prog, verify_exact_lean, cx.deadline),
            false,
        )
    } else {
        (
            crate::exact::execute_statements_with_deadline(
                exact_prog,
                verify_exact_lean,
                cx.deadline,
            ),
            false,
        )
    };
    let extra_records = extra.verification_records();
    cx.artifacts.extend_verifications(extra_records.clone());
    if pre_expired || !extra.budget_exceeded.is_empty() {
        let mut rec = TelemetryRecord::done(
            &cx.run_id,
            crate::pass::EXACT_CERTIFY,
            &weyl_types::Err::exact(),
            t0.elapsed().as_millis() as u64,
        );
        rec.ir.layer = "SIR".into();
        rec.status = "inconclusive".to_string();
        let budget_records: Vec<_> = extra_records
            .into_iter()
            .filter(|r| r.oracle_name == "exact.budget")
            .collect();
        let observable = budget_records
            .iter()
            .map(|r| r.subject.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        rec.oracle = Some(weyl_mcp::OracleTelemetry {
            kind: "exact.budget".to_string(),
            verdict: "inconclusive".to_string(),
            observable,
            residual_slope: None,
            expected_slope: None,
            first_bad_order: None,
            sectors: None,
            precision: None,
            size_l: None,
            comparisons: None,
            unreduced_control: None,
            ed_work: None,
            counterexample: None,
        });
        rec.verifications = budget_records;
        rec.hints.extend(
            extra
                .budget_exceeded
                .iter()
                .map(|(_, reason)| reason.clone()),
        );
        cx.telemetry.push(rec);
    }
    match &mut cx.exact_report {
        Some(acc) => acc.merge(extra),
        None => cx.exact_report = Some(extra),
    }
}

/// Execute only a single declared Core derivation matching `(theory, name)`.
pub(crate) fn execute_single_core_derive(
    core: &weyl_core::CoreModule,
    findings: &weyl_symtft::SymTftFindings,
    theory: Option<&str>,
    name: &str,
) -> Result<weyl_core::DerivationTrace, String> {
    let derive = core
        .global_derives
        .iter()
        .find(|d| d.name.as_str() == name && theory.is_none_or(|th| d.theory.as_str() == th))
        .ok_or_else(|| match theory {
            Some(th) if !th.is_empty() => format!("core derivation `{th}::{name}` not found"),
            _ => format!("core derivation `{name}` not found"),
        })?;
    let host = weyl_egraph::core_rewrite::DeriveHost {
        verdicts: &findings.verdicts,
        prover: &prove_core_equiv,
        carriers: weyl_symtft::CARRIERS,
    };
    weyl_egraph::core_rewrite::execute_derive_with_host(core, derive, &host)
        .map_err(|msg| format!("core derivation `{}` failed: {msg}", derive.name))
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
    pub(crate) original_sir: SirModel,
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
    /// Whether Lean discovery reported unavailable during `checked_by_lean`.
    #[serde(skip)]
    lean_unavailable: bool,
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
    expected_derives: Vec<(smol_str::SmolStr, smol_str::SmolStr)>,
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
            && report
                .core_derivations
                .iter()
                .map(|d| (&d.theory, &d.name))
                .eq(self.expected_derives.iter().map(|(th, name)| (th, name)))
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

    fn is_runtime_oracle_verifier(kind: weyl_types::verdict::VerifierKind) -> bool {
        use weyl_types::verdict::VerifierKind;
        !matches!(
            kind,
            VerifierKind::LeanTheorem
                | VerifierKind::LeanExactCert
                | VerifierKind::LeanCore
                | VerifierKind::LeanElaboration
        )
    }

    fn comparison_failed(&self) -> bool {
        self.artifacts
            .verifications
            .iter()
            .any(|r| Self::is_runtime_oracle_verifier(r.verifier) && r.outcome.is_fail())
            || (self.artifacts.verifications.is_empty()
                && self
                    .verdicts
                    .iter()
                    .any(|(_, v)| matches!(v, Verdict::Fail(_))))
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
            || self.artifacts.verifications.iter().any(|r| {
                (Self::is_runtime_oracle_verifier(r.verifier) && !r.outcome.is_pass())
                    || matches!(
                        r.outcome,
                        weyl_types::verdict::VerdictOutcome::Inconclusive {
                            cause: weyl_types::verdict::InconclusiveCause::ResourceLimit,
                            ..
                        }
                    )
            })
            || (self.artifacts.verifications.is_empty()
                && self.verdicts.iter().any(|(_, v)| !v.is_pass()))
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

    fn fail_lean(
        &mut self,
        subject: impl Into<String>,
        verifier: weyl_types::verdict::VerifierKind,
        oracle_name: impl Into<String>,
        kind: weyl_types::verdict::FailureKind,
        message: String,
    ) -> Vec<Diagnostic> {
        self.record_elaboration_verifications();
        self.refresh_core_verifications();
        self.artifacts.push_verification(
            weyl_types::verdict::VerificationRecord::fail(
                subject,
                verifier,
                oracle_name,
                kind,
                message.clone(),
            ),
        );
        vec![Diagnostic::error(weyl_syntax::DiagCode::E0372, message)]
    }

    /// Hand Core proofs, SymTFT instance data, and eligible small-cluster SW expansions to
    /// the Lean kernel in place, preserving all prior numerical oracle records and any
    /// already-computed Lean verification records even when Lean rejects a claim.
    pub fn check_by_lean(&mut self) -> Result<(), Vec<Diagnostic>> {
        use weyl_lean::modular::{Failure, check_claims};
        use weyl_types::verdict::{
            FailureKind, InconclusiveCause, VerificationRecord, VerifierKind,
        };
        let project = weyl_lean::lean::LeanProject::discover();
        self.lean_unavailable = project.unavailable().is_some();
        // A repeat audit must never inherit a success, even when a
        // transform has no certificate or Lean is unavailable.
        for report in &mut self.symtft_analyses {
            report.lean = weyl_symtft::SymTftAnalysis::pending_check();
        }
        let expected_instances: Vec<weyl_symtft::ModularInstance> = self
            .core_evidence
            .as_deref()
            .map_or_else(Vec::new, |e| e.instances.clone());
        let same_subjects = self
            .core_evidence
            .as_deref()
            .and_then(|e| e.subjects.as_ref())
            .is_some_and(|s| self.subjects_fingerprint().as_ref() == Some(s));
        if expected_instances.len() != self.symtft_instances.len()
            || (!same_subjects
                && (!self.routes.is_empty()
                    || !self.symtft_analyses.is_empty()
                    || has_symtft(&self.hir.core)))
        {
            return Err(self.fail_lean(
                "symtft",
                VerifierKind::LeanCore,
                "lean.symtft",
                FailureKind::ContractViolated,
                "SymTFT analysis no longer matches the declared transforms".into(),
            ));
        }
        let same_traces = self
            .core_evidence
            .as_deref()
            .map_or(self.core_derivations.is_empty(), |e| {
                e.trace_inputs.as_ref().is_some_and(|expected| {
                    fingerprint(&self.trace_inputs()).as_ref() == Some(expected)
                })
            });
        let derives_match = match self.core_evidence.as_deref() {
            Some(evidence) => self
                .core_derivations
                .iter()
                .map(|d| (&d.theory, &d.name))
                .eq(evidence.expected_derives.iter().map(|(th, name)| (th, name))),
            None => self
                .core_derivations
                .iter()
                .map(|d| (&d.theory, &d.name))
                .eq(self
                    .hir
                    .core
                    .global_derives
                    .iter()
                    .map(|d| (&d.theory, &d.name))),
        };
        if !same_traces || !derives_match {
            return Err(self.fail_lean(
                "core_derivations",
                VerifierKind::LeanCore,
                "lean.core",
                FailureKind::ContractViolated,
                "Core derivations no longer match the declared proofs".into(),
            ));
        }
        if !self.core_derivations.is_empty() {
            let checks = match self
                .routes
                .check_all(&project, &self.hir.core, &self.core_derivations)
            {
                Ok(checks) => checks,
                Err(msg) => {
                    return Err(self.fail_lean(
                        "core_derivations",
                        VerifierKind::LeanCore,
                        "lean.core",
                        FailureKind::LeanRejected,
                        msg,
                    ));
                }
            };
            if checks.len() != self.core_derivations.len() {
                return Err(self.fail_lean(
                    "core_derivations",
                    VerifierKind::LeanCore,
                    "lean.core",
                    FailureKind::ContractViolated,
                    "missing Lean derivation result".into(),
                ));
            }
            for (trace, check) in self.core_derivations.iter_mut().zip(checks) {
                trace.lean = check;
            }
        }
        self.realization_lean = match weyl_lean::realize::audit_module(&project, &self.hir.core) {
            Ok(check) => check,
            Err(msg) => {
                return Err(self.fail_lean(
                    "realization_lean",
                    VerifierKind::LeanCore,
                    "lean.realize",
                    FailureKind::LeanRejected,
                    msg,
                ));
            }
        };
        self.fusion_laws_lean = weyl_lean::fusion_trace::check_laws(&project, &self.hir.core);
        for idx in 0..self.symtft_instances.len() {
            let expected = &expected_instances[idx];
            let instance_cat = std::sync::Arc::clone(&self.symtft_instances[idx].category);
            let instance_claims = self.symtft_instances[idx].claims.clone();
            if !std::sync::Arc::ptr_eq(&instance_cat, &expected.category)
                || instance_claims
                    .iter()
                    .map(|(i, _)| i)
                    .ne(expected.claims.iter().map(|(i, _)| i))
            {
                return Err(self.fail_lean(
                    instance_cat.name.clone(),
                    VerifierKind::LeanCore,
                    "lean.symtft",
                    FailureKind::ContractViolated,
                    "SymTFT certificate refers to a different bulk or transform".into(),
                ));
            }
            let claims = instance_claims.iter().map(|(_, c)| c).collect::<Vec<_>>();
            let checks = match check_claims(&project, &instance_cat, &claims) {
                Ok(checks) => checks,
                Err(Failure::NotRun(reason)) => vec![
                    weyl_core::LeanCheck::unchecked([format!(
                        "the kernel evaluation did not run: {reason}"
                    )]);
                    claims.len()
                ],
                Err(Failure::Refuted(reason)) => {
                    return Err(self.fail_lean(
                        instance_cat.name.clone(),
                        VerifierKind::LeanCore,
                        "lean.symtft",
                        FailureKind::LeanRejected,
                        format!(
                            "Lean refutes the SymTFT data of {}: {reason}",
                            instance_cat.name
                        ),
                    ));
                }
            };
            // Let the kernel refute malformed multiplicities first. A true
            // theorem about a different algebra or permutation still cannot
            // certify this transform.
            if instance_claims != expected.claims {
                return Err(self.fail_lean(
                    instance_cat.name.clone(),
                    VerifierKind::LeanCore,
                    "lean.symtft",
                    FailureKind::ContractViolated,
                    "SymTFT certificate does not match the declared transform".into(),
                ));
            }
            if checks.len() != claims.len() {
                return Err(self.fail_lean(
                    instance_cat.name.clone(),
                    VerifierKind::LeanCore,
                    "lean.symtft",
                    FailureKind::ContractViolated,
                    "missing SymTFT certificate result".into(),
                ));
            }
            for ((index, _), check) in instance_claims.iter().zip(checks) {
                let Some(report) = self.symtft_analyses.get_mut(*index) else {
                    return Err(self.fail_lean(
                        instance_cat.name.clone(),
                        VerifierKind::LeanCore,
                        "lean.symtft",
                        FailureKind::ContractViolated,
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
        self.record_elaboration_verifications();
        self.refresh_core_verifications();

        // P1.16: Production Lean algebraic certification for eligible small-cluster
        // finite numeric rational single-parameter SW expansions (`dim <= 8`).
        self.artifacts
            .verifications
            .retain_owned(|_, r| r.oracle_name != "lean.sw_cert");
        let mut sw_records = Vec::new();
        let mut sw_rejection: Option<(String, String)> = None;
        for eff in &self.artifacts.effective {
            let Some(model) = self
                .original_sir
                .fermi
                .iter()
                .find(|m| m.name() == eff.name())
            else {
                continue;
            };
            let gen_series = self.artifacts.sw_generators.get(eff.name().as_str());
            match crate::sw_pass::certify_sw_in_lean(&project, model, eff, gen_series) {
                crate::sw_pass::SwLeanOutcome::OutsideDomain => {}
                crate::sw_pass::SwLeanOutcome::Verified { coverage, notes } => {
                    sw_records.push(
                        VerificationRecord::pass(
                            eff.name().to_string(),
                            VerifierKind::LeanExactCert,
                            "lean.sw_cert",
                        )
                        .with_coverage(coverage)
                        .with_notes(notes),
                    );
                }
                crate::sw_pass::SwLeanOutcome::Unavailable(reason) => {
                    sw_records.push(VerificationRecord::inconclusive(
                        eff.name().to_string(),
                        VerifierKind::LeanExactCert,
                        "lean.sw_cert",
                        InconclusiveCause::LeanUnavailable,
                        reason,
                    ));
                }
                crate::sw_pass::SwLeanOutcome::Rejected(reason) => {
                    sw_records.push(VerificationRecord::fail(
                        eff.name().to_string(),
                        VerifierKind::LeanExactCert,
                        "lean.sw_cert",
                        FailureKind::LeanRejected,
                        reason.clone(),
                    ));
                    if sw_rejection.is_none() {
                        sw_rejection = Some((eff.name().to_string(), reason));
                    }
                }
            }
        }
        self.artifacts.extend_verifications(sw_records);
        if let Some((name, reason)) = sw_rejection {
            return Err(vec![Diagnostic::error(
                weyl_syntax::DiagCode::E0372,
                format!("Lean rejected SW algebraic certificate for `{name}`: {reason}"),
            )]);
        }
        Ok(())
    }

    /// Hand the Core proofs and the instance data behind the SymTFT analyses to the Lean kernel and record what it
    /// accepted. A run does not do this by itself: its record has to replay without Lean.
    pub fn checked_by_lean(mut self) -> Result<Self, Vec<Diagnostic>> {
        self.check_by_lean()?;
        Ok(self)
    }

    fn record_elaboration_verifications(&mut self) {
        use weyl_types::verdict::{InconclusiveCause, VerificationRecord, VerifierKind};
        self.artifacts
            .verifications
            .retain_owned(|_, r| r.verifier != VerifierKind::LeanElaboration);
        let lean_cause = if self.lean_unavailable {
            InconclusiveCause::LeanUnavailable
        } else {
            InconclusiveCause::OpenObligation
        };
        for (target, reason) in &self.elaboration.open_lean_obligations {
            self.artifacts.push_verification(VerificationRecord::inconclusive(
                target.to_string(),
                VerifierKind::LeanElaboration,
                "elaboration.lean",
                lean_cause,
                reason.clone(),
            ));
        }
        for (index, (_, reason)) in self.elaboration.undecided_claims.iter().enumerate() {
            self.artifacts.push_verification(VerificationRecord::inconclusive(
                format!("claim#{index}"),
                VerifierKind::LeanElaboration,
                "elaboration.claim",
                InconclusiveCause::OpenObligation,
                reason.clone(),
            ));
        }
    }

    fn refresh_core_verifications(&mut self) {
        use weyl_types::verdict::{
            FailureKind, InconclusiveCause, VerificationRecord, VerifierKind,
        };
        let lean_cause = if self.lean_unavailable {
            InconclusiveCause::LeanUnavailable
        } else {
            InconclusiveCause::OpenObligation
        };
        let lean_record = |subject: String, oracle_name: &str, check: &weyl_core::LeanCheck| {
            if check.is_complete() {
                VerificationRecord::pass(subject, VerifierKind::LeanCore, oracle_name)
                    .with_notes(check.proved.clone())
            } else {
                let reason = if check.open.is_empty() {
                    "Lean verification did not complete".to_string()
                } else {
                    check.open.join("; ")
                };
                VerificationRecord::inconclusive(
                    subject,
                    VerifierKind::LeanCore,
                    oracle_name,
                    lean_cause,
                    reason,
                )
                .with_notes(check.proved.clone())
            }
        };
        self.artifacts
            .verifications
            .retain_owned(|_, r| r.verifier != VerifierKind::LeanCore);
        for trace in &self.core_derivations {
            self.artifacts.push_verification(lean_record(
                format!("{}.{}", trace.theory, trace.name),
                "lean.core",
                &trace.lean,
            ));
        }
        if let Some(check) = &self.realization_lean {
            self.artifacts.push_verification(lean_record(
                "realization_lean".to_string(),
                "lean.realize",
                check,
            ));
        }
        if let Some(check) = &self.fusion_laws_lean {
            self.artifacts.push_verification(lean_record(
                "fusion_laws_lean".to_string(),
                "lean.fusion_laws",
                check,
            ));
        }
        for analysis in &self.symtft_analyses {
            let coverage = format!(
                "{} -> {} ({})",
                analysis.bulk_theory, analysis.target_theory, analysis.kind
            );
            let record = if !analysis.lean.is_complete() {
                let reason = if analysis.lean.open.is_empty() {
                    "SymTFT Lean check did not complete".to_string()
                } else {
                    analysis.lean.open.join("; ")
                };
                VerificationRecord::inconclusive(
                    analysis.transform.clone(),
                    VerifierKind::LeanCore,
                    "lean.symtft",
                    lean_cause,
                    reason,
                )
            } else if analysis.undetermined {
                VerificationRecord::inconclusive(
                    analysis.transform.clone(),
                    VerifierKind::LeanCore,
                    "lean.symtft",
                    InconclusiveCause::OpenObligation,
                    analysis.detail.clone(),
                )
            } else if !analysis.admissible {
                VerificationRecord::fail(
                    analysis.transform.clone(),
                    VerifierKind::LeanCore,
                    "lean.symtft",
                    FailureKind::LeanRejected,
                    analysis.detail.clone(),
                )
            } else {
                VerificationRecord::pass(
                    analysis.transform.clone(),
                    VerifierKind::LeanCore,
                    "lean.symtft",
                )
            };
            self.artifacts.push_verification(
                record
                    .with_coverage(coverage)
                    .with_notes(analysis.lean.proved.clone()),
            );
        }
    }

    /// Typed overall verification standing with [`Artifacts::verifications`] as the
    /// single authoritative source, guarded by Core/SymTFT tamper detection.
    pub fn verification_status(&self) -> weyl_types::verdict::VerificationStatus {
        use weyl_types::verdict::VerificationStatus;
        let mut status = VerificationStatus::summarize(&self.artifacts.verifications);
        if self.artifacts.verifications.is_empty() {
            for (_, v) in &self.verdicts {
                status = status.combine(match v {
                    Verdict::Pass => VerificationStatus::Pass,
                    Verdict::Fail(_) => VerificationStatus::Fail,
                    Verdict::Inconclusive { .. } => VerificationStatus::Inconclusive,
                });
            }
        }
        if status == VerificationStatus::Fail {
            return VerificationStatus::Fail;
        }
        let core_tampered = self.core_evidence.as_ref().map_or_else(
            || {
                let core = &self.hir.core;
                self.has_core_claims()
                    || !core.global_derives.is_empty()
                    || has_symtft(core)
                    || weyl_lean::realize::has_obligations(core)
                    || weyl_lean::fusion_trace::pending_laws(core).is_some()
            },
            |e| !e.matches(self),
        );
        if core_tampered
            || self.symtft_analyses.iter().any(|r| r.undetermined)
            || !self.elaboration.open_lean_obligations.is_empty()
            || !self.elaboration.undecided_claims.is_empty()
        {
            return VerificationStatus::Inconclusive;
        }
        status
    }

    /// How far independent checks support the results. Exact conclusions of the core calculus
    /// and of SymTFT stay inconclusive until Lean has checked them.
    pub fn verification(&self) -> &'static str {
        self.verification_status().as_str()
    }
}

/// Combine independent verification results without discarding an open obligation.
pub fn combined_verification(exact: &str, pipeline: &str) -> &'static str {
    use weyl_types::verdict::VerificationStatus;
    let parse = |s: &str| {
        VerificationStatus::try_from_status_str(s).unwrap_or(VerificationStatus::Inconclusive)
    };
    parse(exact).combine(parse(pipeline)).as_str()
}

/// Options controlling [`CompileSession::run_verified`].
pub struct VerifiedRunOptions<'a> {
    pub run_id: &'a str,
    pub overrides: &'a PlanOverrides,
    pub budget: SessionBudget,
    pub sir: Option<&'a SirModel>,
    pub targets: &'a [String],
    pub previous: Option<&'a PipelineReport>,
    pub verify_lean: bool,
}

struct TargetRunResult {
    exact: Option<crate::exact::ExactReport>,
    pipeline: Result<PipelineReport, (Vec<Diagnostic>, Option<Box<PipelineReport>>)>,
}

/// Unified result of running exact certification, pipeline scheduling, Core derivation,
/// and Lean verification through one authoritative path.
#[derive(Debug)]
pub struct VerifiedRun {
    pub frontend_diagnostics: Vec<Diagnostic>,
    pub frontend_ok: bool,
    pub exact_pure: bool,
    pub exact: Option<crate::exact::ExactReport>,
    pub exact_verification: weyl_types::verdict::VerificationStatus,
    pub pipeline: Result<PipelineReport, (Vec<Diagnostic>, Option<Box<PipelineReport>>)>,
    pub verification: weyl_types::verdict::VerificationStatus,
    pub verifications: Vec<weyl_types::verdict::VerificationRecord>,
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
        let mut exact = if module.expanded_source.is_some() {
            let declared = weyl_hir::elaborate::declarations(&parsed.syntax(), self.file_id).module;
            crate::exact::analyze_module(&declared, &module)
        } else {
            crate::exact::analyze_module(&module, &module)
        };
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
        if let Some(gauge) = module.gauge() {
            exact.diagnostics.extend(gauge.diagnostics.iter().cloned());
        }
        diagnostics.extend(crate::sw_observables::check(&module));
        if let Some(m) = module.double_cylinder() {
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
        if exact.has_models() {
            out.push_str("Unverified model data from Rust. Run `weylc run` for Lean checks.\n");
            if let Some(tensor) = exact.tensor() {
                out.push_str(&crate::tensor_model::render(tensor));
            }
            if let Some(cohomology) = exact.cohomology() {
                out.push_str(&weyl_models::cohomology_model::render(cohomology));
            }
            if let Some(net) = exact.string_net() {
                out.push_str(&crate::string_net_model::render(net));
            }
            if let Some(gauge) = exact.gauge() {
                out.push_str(&weyl_models::gauge_model::render(gauge));
                if expand {
                    for c in &gauge.constructions {
                        let _ = writeln!(out, "{}\n{}", c.source, c.expansion);
                    }
                }
            }
            if exact.pure {
                return Ok(out);
            }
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
    /// as the same operator. `oracle.double` reads the unmutated `original_sir.cylinder()`.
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

    /// Unified authoritative execution entrypoint for CLI (`weylc run`) and MCP
    /// (`weyl.run`, `weyl.schedule.submit`): executes exact certification, pipeline
    /// scheduling, Core derivation, and optional Lean verification once, publishing
    /// every [`weyl_types::verdict::VerificationRecord`] into a single authoritative list
    /// and preserving partial reports/telemetry/verifications on pass failure.
    pub fn run_verified(&self, checked: CheckOutput, opts: VerifiedRunOptions<'_>) -> VerifiedRun {
        use weyl_types::verdict::VerificationStatus;
        let frontend_diagnostics = checked.diagnostics.clone();
        let frontend_ok = !checked.has_errors();
        let exact_pure = checked.exact.pure && !checked.exact.is_empty();
        let has_open_elaboration = !checked.artifacts.open_lean_obligations.is_empty()
            || !checked.artifacts.undecided_claims.is_empty();
        if !frontend_ok {
            return VerifiedRun {
                frontend_diagnostics,
                frontend_ok: false,
                exact_pure: false,
                exact: None,
                exact_verification: VerificationStatus::NotRequested,
                pipeline: Err((checked.diagnostics, None)),
                verification: VerificationStatus::Fail,
                verifications: Vec::new(),
            };
        }
        let TargetRunResult {
            exact,
            mut pipeline,
        } = self.run_checked_targets_inner(
            checked,
            opts.run_id,
            opts.overrides,
            opts.budget,
            opts.sir,
            (opts.targets, opts.previous),
            true,
            opts.verify_lean,
        );
        if opts.verify_lean {
            pipeline = match pipeline {
                Ok(mut report) => match report.check_by_lean() {
                    Ok(()) => Ok(report),
                    Err(diags) => Err((diags, Some(Box::new(report)))),
                },
                Err(err) => Err(err),
            };
        }
        let exact_verification = match &exact {
            Some(report) => {
                let exact_status = VerificationStatus::try_from_status_str(report.verification())
                    .unwrap_or(VerificationStatus::Inconclusive);
                let elab = if has_open_elaboration {
                    VerificationStatus::Inconclusive
                } else {
                    VerificationStatus::NotRequested
                };
                exact_status.combine(elab)
            }
            None => VerificationStatus::NotRequested,
        };
        let verifications = match &pipeline {
            Ok(report) => report.artifacts.verifications.as_slice().to_vec(),
            Err((_, Some(partial))) => partial.artifacts.verifications.as_slice().to_vec(),
            Err((_, None)) => exact
                .as_ref()
                .map_or_else(Vec::new, crate::exact::ExactReport::verification_records),
        };
        let pipeline_status = match &pipeline {
            Ok(report) => report.verification_status(),
            Err(_) => VerificationStatus::Fail,
        };
        let verification = exact_verification.combine(pipeline_status);
        VerifiedRun {
            frontend_diagnostics,
            frontend_ok: true,
            exact_pure,
            exact,
            exact_verification,
            pipeline,
            verification,
            verifications,
        }
    }

    /// Execute the pipeline preserving any partial [`PipelineReport`] (including
    /// `artifacts.verifications`, `verdicts`, `telemetry`, and counterexamples) on failure.
    pub fn run_checked_targets_preserving(
        &self,
        checked: CheckOutput,
        run_id: &str,
        overrides: &PlanOverrides,
        budget: SessionBudget,
        sir: Option<&SirModel>,
        (targets, previous): (&[String], Option<&PipelineReport>),
    ) -> Result<PipelineReport, (Vec<Diagnostic>, Option<Box<PipelineReport>>)> {
        self.run_checked_targets_inner(
            checked,
            run_id,
            overrides,
            budget,
            sir,
            (targets, previous),
            false,
            false,
        )
        .pipeline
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
        self.run_checked_targets_preserving(
            checked,
            run_id,
            overrides,
            budget,
            sir,
            (targets, previous),
        )
        .map_err(|(diags, _)| diags)
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble_report(
        cx: PassCx,
        graph: DeriveGraph,
        budget: Vec<crate::budget::ErrorBudget>,
        next_steps: Vec<crate::budget::NextStep>,
        core_derivations: Vec<weyl_core::DerivationTrace>,
        symtft: weyl_symtft::SymTftFindings,
        symtft_subjects: Option<String>,
        routes: weyl_lean::derivation::Routes,
        core_scoped_excluded: bool,
    ) -> PipelineReport {
        let crate::pass::PassCxOutputs {
            hir,
            original_sir,
            elaboration,
            sir,
            rewrites,
            artifacts,
            telemetry,
        } = cx.into_outputs();
        let mut report = PipelineReport {
            core_evidence: None,
            lean_unavailable: false,
            budget,
            next_steps,
            realization_lean: weyl_lean::realize::has_obligations(&hir.core).then(|| {
                weyl_core::LeanCheck::unchecked([
                    "preservation of relations and generator attributes, and descent of diagram maps",
                ])
            }),
            fusion_laws_lean: weyl_lean::fusion_trace::pending_laws(&hir.core),
            hir,
            original_sir,
            elaboration,
            sir,
            rewrites,
            graph,
            artifacts,
            telemetry,
            core_derivations,
            symtft_analyses: symtft.reports,
            symtft_instances: symtft.instances,
            routes,
        };
        if report.has_core_claims() || core_scoped_excluded {
            let trace_inputs = fingerprint(&report.trace_inputs());
            let expected_derives = report
                .core_derivations
                .iter()
                .map(|d| (d.theory.clone(), d.name.clone()))
                .collect();
            let accepted = (core_scoped_excluded && !report.has_core_claims())
                .then(|| report.judgment_fingerprint())
                .flatten();
            report.core_evidence = Some(Box::new(CoreEvidence {
                subjects: symtft_subjects.or_else(|| report.subjects_fingerprint()),
                trace_inputs,
                expected_derives,
                instances: report.symtft_instances.clone(),
                accepted,
            }));
        }
        report.record_elaboration_verifications();
        report.refresh_core_verifications();
        report
    }

    #[allow(clippy::too_many_arguments)]
    fn run_checked_targets_inner(
        &self,
        checked: CheckOutput,
        run_id: &str,
        overrides: &PlanOverrides,
        budget: SessionBudget,
        sir: Option<&SirModel>,
        (targets, previous): (&[String], Option<&PipelineReport>),
        run_exact: bool,
        verify_exact_lean: bool,
    ) -> TargetRunResult {
        if checked.has_errors() {
            return TargetRunResult {
                exact: None,
                pipeline: Err((checked.diagnostics, None)),
            };
        }
        if let Err(message) = checked.checked_symtft() {
            return TargetRunResult {
                exact: None,
                pipeline: Err((
                    vec![Diagnostic::error(weyl_syntax::DiagCode::E0372, message)],
                    None,
                )),
            };
        }
        let (lowered, mut graph) = lower_to_sir(&checked.hir);
        let scheduler = HeuristicScheduler::new();
        for (pass, params) in overrides {
            if let Err(message) = scheduler.validate_step(pass, params) {
                return TargetRunResult {
                    exact: None,
                    pipeline: Err((
                        vec![Diagnostic::error(weyl_syntax::DiagCode::E0412, message)],
                        None,
                    )),
                };
            }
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
        let has_exact_nodes = graph
            .nodes
            .iter()
            .any(|(_, n)| n.pass == crate::pass::EXACT_CERTIFY);
        let has_core_nodes = graph
            .nodes
            .iter()
            .any(|(_, n)| n.pass == crate::pass::CORE_DERIVE);
        let exact_prog = checked.exact;
        let symtft_subjects = checked.symtft_subjects;
        let routes = checked.routes;
        let mut cx = PassCx::with_priority(checked.hir, sir, budget, &self.rule_priority);
        cx.elaboration = checked.artifacts;
        cx.run_id = run_id.to_string();
        cx.data_root = self.data_root.clone();
        cx.data_files = self.data_files.clone();
        cx.exact_program = (!exact_prog.is_empty()).then_some(exact_prog.clone());
        cx.exact_with_lean = verify_exact_lean;
        cx.symtft = Some(checked.symtft);

        let sched_result = scheduler.run_reusing(&mut graph, &mut cx, targets, previous);
        let symtft = cx.symtft.take().unwrap_or_default();
        // Fallback exact execution only runs when scheduling succeeded, no explicit target
        // filter excluded exact nodes, and the exact work was not already covered by graph nodes.
        if run_exact && sched_result.is_ok() && targets.is_empty() && !exact_prog.is_empty() {
            run_exact_fallback(&mut cx, &exact_prog, has_exact_nodes, verify_exact_lean);
        }
        let exact_report = cx.exact_report.take();

        let declared_spreads = declared_parameter_spreads(cx.hir());
        let idealizations = crate::budget::Idealizations::of(cx.hir()).with_spin_waves(&cx);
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
        if let Err(diags) = sched_result {
            let core_derivations = cx.core_derivations.take().unwrap_or_default();
            let partial = Self::assemble_report(
                cx,
                graph,
                budget,
                next_steps,
                core_derivations,
                symtft,
                symtft_subjects,
                routes,
                false,
            );
            return TargetRunResult {
                exact: exact_report,
                pipeline: Err((diags, Some(Box::new(partial)))),
            };
        }
        let core_derivations = match cx.core_derivations.take() {
            Some(traces) => traces,
            None if !targets.is_empty() || has_core_nodes => Vec::new(),
            None if cx.hir().core.global_derives.is_empty() => Vec::new(),
            None => match execute_core(&cx.hir().core, &symtft) {
                Ok(traces) => traces,
                Err(message) => {
                    let partial = Self::assemble_report(
                        cx,
                        graph,
                        budget,
                        next_steps,
                        Vec::new(),
                        symtft,
                        symtft_subjects,
                        routes,
                        false,
                    );
                    return TargetRunResult {
                        exact: exact_report,
                        pipeline: Err((
                            vec![Diagnostic::error(weyl_syntax::DiagCode::E0201, message)],
                            Some(Box::new(partial)),
                        )),
                    };
                }
            },
        };
        let core_scoped_excluded = !targets.is_empty()
            && core_derivations.is_empty()
            && !cx.hir().core.global_derives.is_empty();
        let report = Self::assemble_report(
            cx,
            graph,
            budget,
            next_steps,
            core_derivations,
            symtft,
            symtft_subjects,
            routes,
            core_scoped_excluded,
        );
        TargetRunResult {
            exact: exact_report,
            pipeline: Ok(report),
        }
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

#[test]
fn lean_rejection_preserves_prior_oracle_verifications_and_telemetry() {
    use weyl_types::verdict::VerifierKind;

    let src = include_str!("../../../examples/hubbard_dimer_sw.weyl").replace("O(t⁵)", "O(t³)");
    let mut report = CompileSession::from_source("hubbard_reject.weyl", src)
        .run_pipeline()
        .expect("numerical pipeline should pass");
    assert!(
        report
            .verifications
            .iter()
            .any(|r| r.verifier == VerifierKind::SwSpectrum && r.outcome.is_pass())
    );
    assert!(
        report
            .verifications
            .iter()
            .any(|r| r.verifier == VerifierKind::SwFootprint && r.outcome.is_pass())
    );
    let telemetry_before = report.telemetry.len();
    assert!(telemetry_before > 0);

    // Inject a mismatched Core derivation so `check_by_lean` rejects in place.
    report.core_derivations.push(weyl_core::DerivationTrace {
        name: "forged".into(),
        theory: "T".into(),
        start: weyl_core::CoreTerm::Var("x".into()),
        result: weyl_core::CoreTerm::Var("x".into()),
        final_grade: weyl_types::Err::exact(),
        steps: Vec::new(),
        presentation: None,
        lean: weyl_core::LeanCheck::unchecked(["forged"]),
    });
    let diags = report
        .check_by_lean()
        .expect_err("check_by_lean must reject mismatched Core derivation");
    assert!(!diags.is_empty());
    assert!(
        report
            .verifications
            .iter()
            .any(|r| r.verifier == VerifierKind::SwSpectrum && r.outcome.is_pass()),
        "prior SwSpectrum record must be preserved: {:?}",
        report.verifications
    );
    assert!(
        report
            .verifications
            .iter()
            .any(|r| r.verifier == VerifierKind::SwFootprint && r.outcome.is_pass()),
        "prior SwFootprint record must be preserved: {:?}",
        report.verifications
    );
    assert!(
        report
            .verifications
            .iter()
            .any(|r| r.verifier == VerifierKind::LeanCore && r.outcome.is_fail()),
        "Lean rejection must be recorded: {:?}",
        report.verifications
    );
    assert_eq!(report.telemetry.len(), telemetry_before);
}

#[test]
fn target_selection_for_numerical_pass_skips_unrelated_core_derivation() {
    let mut src = include_str!("../../../examples/hubbard_dimer_sw.weyl").replace("O(t⁵)", "O(t³)");
    src.push_str(
        "\ntheory T {\n    obj X\n    derive unit from id(X) { normalize(monoidal) }\n}\n",
    );
    let session = CompileSession::from_source("mixed_numerical_target.weyl", src);
    let mut report = session
        .run_targets(
            "r-num-only",
            &PlanOverrides::default(),
            SessionBudget::default(),
            None,
            &["H_eff".to_string()],
            None,
        )
        .expect("target-scoped numerical run should succeed");
    assert!(
        !report.effective.is_empty(),
        "selected numerical target `H_eff` should execute"
    );
    assert!(
        report.core_derivations.is_empty(),
        "unrelated Core derivation must not execute when only `H_eff` is targeted: {:?}",
        report.core_derivations
    );
    assert!(
        !report
            .telemetry
            .iter()
            .any(|t| t.node == crate::pass::CORE_DERIVE),
        "no core.derive node should run for numerical-only target selection"
    );
    report
        .check_by_lean()
        .expect("check_by_lean should not fail on unselected Core derivations");
}

#[test]
fn target_selection_for_single_core_derivation_scopes_execution_and_lean_check() {
    let src = r#"
theory Src {
    obj X
    derive first from id(X) { normalize(monoidal) }
    derive second from id(X) ; id(X) { normalize(monoidal) }
}
"#;
    let session = CompileSession::from_source("two_derives.weyl", src);
    let mut report = session
        .run_targets(
            "r-core-one",
            &PlanOverrides::default(),
            SessionBudget::default(),
            None,
            &["Src::first".to_string()],
            None,
        )
        .expect("single Core derivation target run should succeed");
    assert_eq!(report.core_derivations.len(), 1);
    assert_eq!(report.core_derivations[0].theory.as_str(), "Src");
    assert_eq!(report.core_derivations[0].name.as_str(), "first");
    report
        .check_by_lean()
        .expect("check_by_lean should verify only the selected Core derivation scope");
    assert_eq!(report.core_derivations.len(), 1);
    assert_eq!(report.core_derivations[0].name.as_str(), "first");

    // Dropping the executed derivation still invalidates the report on replay.
    report.core_derivations.clear();
    assert!(report.check_by_lean().is_err());
}

#[test]
fn pure_statement_fallback_exhaustion_reports_inconclusive_exact_and_pipeline_status() {
    use weyl_types::verdict::{
        InconclusiveCause, VerdictOutcome, VerificationStatus, VerifierKind,
    };
    let src = include_str!("../../../examples/ribbon_composition.weyl");
    let session = CompileSession::from_source("ribbon_composition.weyl", src);
    let checked = session.check();
    assert!(!checked.has_errors(), "{:?}", checked.diagnostics);
    let mut budget = SessionBudget::default();
    budget.wall_minutes = 0;
    let verified = session.run_verified(
        checked,
        VerifiedRunOptions {
            run_id: "r-pure-stmt-budget",
            overrides: &PlanOverrides::default(),
            budget,
            sir: None,
            targets: &[],
            previous: None,
            verify_lean: true,
        },
    );
    assert!(verified.exact_pure);
    let exact = verified
        .exact
        .as_ref()
        .expect("pre-fallback budget exhaustion must still populate ExactReport");
    assert!(!exact.budget_exceeded.is_empty());
    assert!(exact.solved.is_empty());
    assert_eq!(exact.verification(), "inconclusive");
    assert_eq!(
        verified.exact_verification,
        VerificationStatus::Inconclusive
    );
    assert_eq!(verified.verification, VerificationStatus::Inconclusive);
    assert!(
        verified.verifications.iter().any(|r| {
            r.verifier == VerifierKind::LeanExactCert
                && r.oracle_name == "exact.budget"
                && matches!(
                    r.outcome,
                    VerdictOutcome::Inconclusive {
                        cause: InconclusiveCause::ResourceLimit,
                        ..
                    }
                )
        }),
        "expected typed exact.budget ResourceLimit record: {:?}",
        verified.verifications
    );
    assert!(
        !verified.verifications.iter().any(|r| r.outcome.is_pass()),
        "expired pure-statement fallback must emit zero Pass records: {:?}",
        verified.verifications
    );
    let report = verified
        .pipeline
        .as_ref()
        .expect("budget exhaustion should preserve pipeline report");
    assert_eq!(report.status(), "inconclusive");
    assert_eq!(report.verification_status(), VerificationStatus::Inconclusive);
    assert!(
        report.telemetry.iter().any(|t| {
            t.node == crate::pass::EXACT_CERTIFY
                && t.status == "inconclusive"
                && t.oracle.as_ref().is_some_and(|o| {
                    o.kind == "exact.budget"
                        && o.verdict == "inconclusive"
                        && o.observable == "exact"
                })
                && t.verifications.iter().any(|r| {
                    r.verifier == VerifierKind::LeanExactCert
                        && r.oracle_name == "exact.budget"
                        && r.subject == "exact"
                        && matches!(
                            r.outcome,
                            VerdictOutcome::Inconclusive {
                                cause: InconclusiveCause::ResourceLimit,
                                ..
                            }
                        )
                })
                && t.hints.iter().any(|h| h.contains("budget"))
        }),
        "expected typed exact.budget ResourceLimit fallback telemetry: {:?}",
        report.telemetry
    );
}

#[test]
fn statement_fallback_exhaustion_after_model_cert_preserves_proved_claims_and_marks_inconclusive() {
    use weyl_types::verdict::{
        InconclusiveCause, VerdictOutcome, VerificationStatus, VerifierKind,
    };
    // Gauge model (produces an EXACT_CERTIFY graph node) plus a standalone `solve for` statement
    // (handled by statement fallback after scheduled model certification completes).
    let base = include_str!("../../../examples/quantum_double_boundary.weyl")
        .replace("for G = S₃, K ∈ subgroups(S₃)", "for G = ℤ₂, K ∈ subgroups(ℤ₂)")
        .split("theorem for all")
        .next()
        .unwrap()
        .to_string();
    let src = format!(
        "{base}\ngiven p : unknown coefficients of Ribbon(G)\nsolve for p such that p p = p for G = ℤ₂\n"
    );
    let session = CompileSession::from_source("gauge_plus_solve.weyl", src);
    let checked = session.check();
    assert!(!checked.has_errors(), "{:?}", checked.diagnostics);
    let (sir, mut graph) = lower_to_sir(&checked.hir);
    let has_exact_nodes = graph
        .nodes
        .iter()
        .any(|(_, n)| n.pass == crate::pass::EXACT_CERTIFY);
    assert!(has_exact_nodes, "expected scheduled exact.certify node");
    assert!(!checked.exact.solves.is_empty());

    let exact_prog = checked.exact.clone();
    let mut cx = PassCx::with_priority(checked.hir, sir, SessionBudget::default(), &[]);
    cx.elaboration = checked.artifacts;
    cx.run_id = "r-model-then-stmt-budget".into();
    cx.exact_program = Some(exact_prog.clone());
    cx.exact_with_lean = true;
    cx.symtft = Some(checked.symtft);
    cx.deadline = None;

    let scheduler = HeuristicScheduler::new();
    scheduler
        .run_reusing(&mut graph, &mut cx, &[], None)
        .expect("scheduled gauge model certification should succeed");
    let proved_before = cx
        .exact_report
        .as_ref()
        .expect("scheduled exact node should produce ExactReport")
        .lean()
        .proved
        .clone();
    assert!(
        !proved_before.is_empty(),
        "scheduled gauge model certification should record proved claims"
    );
    assert_eq!(
        cx.exact_report.as_ref().unwrap().verification(),
        "pass",
        "model-only ExactReport should start as pass before statement fallback expires"
    );

    // Expire the deadline right before statement fallback runs.
    cx.deadline = Some(std::time::Instant::now());
    run_exact_fallback(&mut cx, &exact_prog, has_exact_nodes, true);

    let exact_after = cx
        .exact_report
        .take()
        .expect("merged ExactReport must exist after fallback exhaustion");
    assert!(
        proved_before
            .iter()
            .all(|claim| exact_after.lean().proved.contains(claim)),
        "previously verified claims must be preserved: before={proved_before:?}, after={:?}",
        exact_after.lean().proved
    );
    assert!(!exact_after.budget_exceeded.is_empty());
    assert!(exact_after.solved.is_empty());
    assert_eq!(
        exact_after.verification(),
        "inconclusive",
        "exact verification must become inconclusive when statement fallback expires"
    );
    let exact_verification =
        VerificationStatus::try_from_status_str(exact_after.verification()).unwrap();
    assert_eq!(exact_verification, VerificationStatus::Inconclusive);

    let symtft = cx.symtft.take().unwrap_or_default();
    let report = CompileSession::assemble_report(
        cx,
        graph,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        symtft,
        checked.symtft_subjects,
        checked.routes,
        false,
    );
    assert_eq!(report.verification_status(), VerificationStatus::Inconclusive);
    assert_eq!(report.status(), "inconclusive");
    assert!(
        report
            .artifacts
            .verifications
            .iter()
            .any(|r| r.outcome.is_pass()),
        "previously verified Pass records must be preserved in artifacts: {:?}",
        report.artifacts.verifications
    );
    assert!(
        report.artifacts.verifications.iter().any(|r| {
            r.verifier == VerifierKind::LeanExactCert
                && r.oracle_name == "exact.budget"
                && matches!(
                    r.outcome,
                    VerdictOutcome::Inconclusive {
                        cause: InconclusiveCause::ResourceLimit,
                        ..
                    }
                )
        }),
        "expected typed exact.budget ResourceLimit record in artifacts: {:?}",
        report.artifacts.verifications
    );
    assert!(
        report.telemetry.iter().any(|t| {
            t.node == crate::pass::EXACT_CERTIFY
                && t.status == "inconclusive"
                && t.oracle.as_ref().is_some_and(|o| {
                    o.kind == "exact.budget"
                        && o.verdict == "inconclusive"
                        && o.observable == "exact.statements"
                })
                && t.verifications.iter().any(|r| {
                    r.verifier == VerifierKind::LeanExactCert
                        && r.oracle_name == "exact.budget"
                        && r.subject == "exact.statements"
                        && matches!(
                            r.outcome,
                            VerdictOutcome::Inconclusive {
                                cause: InconclusiveCause::ResourceLimit,
                                ..
                            }
                        )
                })
                && t.hints.iter().any(|h| h.contains("budget"))
        }),
        "expected typed exact.budget ResourceLimit fallback telemetry: {:?}",
        report.telemetry
    );
}
