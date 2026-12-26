//! Kernel replay of Core derivations. A successful batch costs one Lean invocation.
//! If one proof fails, split the batch to retain the other kernel judgments.
mod transport;

use crate::lean::{LeanProject, audit_error};
use weyl_core::{
    CoreDerive, CoreModule, CoreTheory, DerivationTrace, DeriveStep, LeanCheck, TransformVerdicts,
};
use weyl_egraph::{
    core_rewrite::derivation_start,
    trace::{PRELUDE, theorem},
};

/// Opaque receipt for the routes computed by the SymTFT analyzer. The
/// driver can reuse its search for replay and export without accepting an
/// editable map from a different module as evidence of a transform.
#[derive(Clone, Debug, Default)]
pub struct Routes {
    verdicts: TransformVerdicts,
    module: Option<String>,
}

fn fingerprint(module: &CoreModule) -> Option<String> {
    serde_json::to_vec(module)
        .ok()
        .map(|b| weyl_syntax::sha256_hex(&b))
}

impl Routes {
    pub fn analyze(module: &CoreModule) -> (weyl_symtft::SymTftFindings, Self) {
        let findings = weyl_symtft::analyze_core_module(module);
        let routes = Self {
            verdicts: findings.verdicts.clone(),
            module: (!findings.verdicts.is_empty())
                .then(|| fingerprint(module))
                .flatten(),
        };
        (findings, routes)
    }

    pub fn is_empty(&self) -> bool {
        self.verdicts.is_empty()
    }

    fn for_module(&self, module: &CoreModule) -> Result<&TransformVerdicts, String> {
        if !self.is_empty()
            && !self
                .module
                .as_ref()
                .is_some_and(|expected| fingerprint(module).as_ref() == Some(expected))
        {
            return Err("SymTFT routes refer to another module".into());
        }
        Ok(&self.verdicts)
    }

    pub fn check_all(
        &self,
        project: &LeanProject,
        module: &CoreModule,
        traces: &[DerivationTrace],
    ) -> Result<Vec<LeanCheck>, String> {
        replay(project, module, traces, self.for_module(module)?)
    }

    pub fn export(&self, module: &CoreModule, trace: &DerivationTrace) -> Result<String, String> {
        export_routed(module, trace, self.for_module(module)?)
    }
}

/// Compatibility entry points accept editable maps. Independently bind each
/// requested route to its declaration, dropping mismatches so they stay open.
fn validated(module: &CoreModule, requested: &TransformVerdicts) -> TransformVerdicts {
    if requested.is_empty() {
        return TransformVerdicts::new();
    }
    let mut routes = weyl_symtft::analyze_core_module(module).verdicts;
    routes.retain(|name, route| requested.get(name) == Some(route));
    routes
}

pub(crate) struct Job {
    pub(crate) index: usize,
    pub(crate) body: String,
    pub(crate) name: String,
}

fn validate<'a>(
    module: &'a CoreModule,
    trace: &DerivationTrace,
) -> Result<(&'a CoreTheory, &'a CoreDerive), String> {
    let th = module
        .theories
        .get(&trace.theory)
        .ok_or_else(|| format!("unknown theory {}", trace.theory))?;
    let mut declarations = module
        .global_derives
        .iter()
        .chain(&th.derives)
        .filter(|d| d.name == trace.name && d.theory == trace.theory);
    let derive = declarations
        .next()
        .ok_or_else(|| format!("unknown derivation {}", trace.name))?;
    if declarations.any(|other| other != derive) {
        return Err(format!("ambiguous derivation {}", trace.name));
    }
    if trace.start != derivation_start(th, derive)? || trace.steps.len() != derive.steps.len() {
        return Err("trace does not match the declared start or number of steps".into());
    }
    for (op, step) in derive.steps.iter().zip(&trace.steps) {
        let expected = match op {
            DeriveStep::Apply(_) => "apply",
            DeriveStep::Saturate { .. } => "saturate",
            DeriveStep::Normalize { carrier } => {
                if step.detail != format!("carrier={carrier}") {
                    return Err(format!("wrong carrier at step {}", step.step_index));
                }
                "normalize"
            }
            DeriveStep::Extract { metric } => {
                if !step.detail.starts_with(&format!("metric={metric:?}; ")) {
                    return Err(format!("wrong metric at step {}", step.step_index));
                }
                "extract"
            }
            DeriveStep::Transform { .. } => {
                if !matches!(step.op.as_str(), "realize" | "transform") {
                    return Err("expected a transport step".into());
                }
                continue;
            }
        };
        if step.op != expected {
            return Err(format!("expected {expected} at step {}", step.step_index));
        }
    }
    Ok((th, derive))
}

pub(crate) fn certify(
    project: &LeanProject,
    jobs: &[Job],
    checks: &mut [LeanCheck],
) -> Result<(), String> {
    if jobs.is_empty() {
        return Ok(());
    }
    let mut source = PRELUDE.to_owned();
    for job in jobs {
        source.push_str(&job.body);
    }
    let names = jobs.iter().map(|j| j.name.clone()).collect::<Vec<_>>();
    let output = project.verified(&source, &names, &[])?;
    if let Some(error) = audit_error(&output, &names, &[]) {
        if let [job] = jobs {
            checks[job.index] = LeanCheck::unchecked([format!(
                "Lean could not prove the diagram equality: {error}"
            )]);
        } else {
            let (left, right) = jobs.split_at(jobs.len() / 2);
            certify(project, left, checks)?;
            certify(project, right, checks)?;
        }
    } else {
        for job in jobs {
            checks[job.index] = LeanCheck {
                proved: vec!["every step from the normalized start under the declared equations and diagram laws".into()],
                open: vec![],
            };
        }
    }
    Ok(())
}

/// Self-contained proof attempt for a declared trace, including substitution
/// into other theories. Unsupported obligations remain explicit comments.
pub fn export(module: &CoreModule, trace: &DerivationTrace) -> Result<String, String> {
    export_with_verdicts(module, trace, &TransformVerdicts::new())
}

pub fn export_with_verdicts(
    module: &CoreModule,
    trace: &DerivationTrace,
    verdicts: &TransformVerdicts,
) -> Result<String, String> {
    export_routed(module, trace, &validated(module, verdicts))
}

fn export_routed(
    module: &CoreModule,
    trace: &DerivationTrace,
    verdicts: &TransformVerdicts,
) -> Result<String, String> {
    let (th, derive) = validate(module, trace)?;
    let source = if has_transport(derive) {
        transport::export(module, derive, trace, verdicts)
    } else if let Some(proof) = carrier_source(th, trace, &derive.steps) {
        proof.map(|p| p.0)
    } else {
        theorem(th, trace, 0).map(|(body, _)| format!("{PRELUDE}\n{body}"))
    };
    Ok(source.unwrap_or_else(|reason| format!("-- Open: {reason:?}\n")))
}

fn has_transport(derive: &CoreDerive) -> bool {
    derive
        .steps
        .iter()
        .any(|s| matches!(s, DeriveStep::Transform { .. }))
}

type Certificate = (String, Vec<String>);

/// Concrete normalizers use their own target algebra. The exporter and
/// checker always consume the same source, including after a transport.
fn carrier_source(
    th: &CoreTheory,
    trace: &DerivationTrace,
    steps: &[DeriveStep],
) -> Option<Result<Certificate, String>> {
    let has = |name: &str| {
        steps
            .iter()
            .any(|s| matches!(s,DeriveStep::Normalize {carrier} if carrier==name))
    };
    match (has("canonical"), has("fusion")) {
        (true, true) => Some(Err(
            "combining canonical and fusion normalization requires an algebra comparison".into(),
        )),
        (_, true) => Some(crate::fusion_trace::trace_source(th, trace)),
        (true, _) => Some(weyl_egraph::operator::trace_source(th, trace)),
        _ => None,
    }
}

pub fn check_all(
    project: &LeanProject,
    module: &CoreModule,
    traces: &[DerivationTrace],
) -> Result<Vec<LeanCheck>, String> {
    check_all_with_verdicts(project, module, traces, &TransformVerdicts::new())
}

pub fn check_all_with_verdicts(
    project: &LeanProject,
    module: &CoreModule,
    traces: &[DerivationTrace],
    verdicts: &TransformVerdicts,
) -> Result<Vec<LeanCheck>, String> {
    replay(project, module, traces, &validated(module, verdicts))
}

fn replay(
    project: &LeanProject,
    module: &CoreModule,
    traces: &[DerivationTrace],
    verdicts: &TransformVerdicts,
) -> Result<Vec<LeanCheck>, String> {
    let mut checks = Vec::new();
    let mut jobs = Vec::new();
    for (i, trace) in traces.iter().enumerate() {
        let check = validate(module, trace).and_then(|(th, derive)| {
            if has_transport(derive) {
                return transport::check(project, module, derive, trace, verdicts);
            }
            if let Some(proof) = carrier_source(th, trace, &derive.steps) {
                let (source, names) = proof?;
                project
                    .certify(&source, &names)
                    .map_err(|e| format!("Lean could not prove operator equality: {e}"))?;
                return Ok(LeanCheck {
                    proved: names,
                    open: vec![],
                });
            }
            let (body, name) = theorem(th, trace, i)?;
            jobs.push(Job {
                index: i,
                body,
                name,
            });
            Ok(LeanCheck::unchecked(["diagram equality"]))
        });
        checks.push(check.unwrap_or_else(|reason| LeanCheck::unchecked([reason])));
    }
    certify(project, &jobs, &mut checks)?;
    Ok(checks)
}
