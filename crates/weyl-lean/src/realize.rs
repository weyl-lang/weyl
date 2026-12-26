//! Kernel replay for every declared realization, whether or not a derive uses it.

use crate::lean::LeanProject;
use std::fmt::Write;
use weyl_core::check::is_mpo_realization;
use weyl_core::{CoreModule, LeanCheck};
use weyl_egraph::operator;

/// Even an unconstrained diagram signature has a typed descent obligation.
pub fn has_obligations(module: &CoreModule) -> bool {
    module.realizations().next().is_some()
}

/// A presentation can have several realizations using different fusion
/// categories. Each one has a separate algebra and a separate axiom audit.
fn concrete_source(
    module: &CoreModule,
    open: &mut Vec<String>,
) -> Result<(String, Vec<String>), String> {
    let (mut source, mut names) = if operator::has_obligations(module) {
        operator::standalone(module, open)?
    } else {
        (
            format!("import Std\n{}", weyl_egraph::trace::PRELUDE),
            Vec::new(),
        )
    };
    for (i, r) in module
        .realizations()
        .filter(|r| is_mpo_realization(module, r))
        .enumerate()
    {
        let (mut file, mut proofs) = crate::fusion_trace::realization_source(module, r)
            .map_err(|e| format!("realize `{}`: {e}", r.name))?;
        match weyl_egraph::trace::realization_functor(
            &module.theories[&r.source_theory],
            &module.theories[&r.target_theory],
            r,
            i,
            Some((weyl_egraph::trace::Endomorphisms::Fusion, &proofs)),
        ) {
            Ok((body, name)) => {
                file.push_str(&body);
                proofs.push(name);
            }
            Err(e) => open.push(format!("realize {}: {e}", r.name)),
        }
        let body = file
            .strip_prefix("import Std\n")
            .ok_or("invalid MPO proof prelude")?;
        writeln!(
            source,
            "namespace MPO{i}\nopen WeylCore\n{body}\nend MPO{i}"
        )
        .unwrap();
        names.extend(proofs.into_iter().map(|n| format!("MPO{i}.{n}")));
    }
    Ok((source, names))
}

/// Compile the diagram maps separately so that an unsupported one does
/// not discard unrelated equation proofs.
fn diagrams(module: &CoreModule) -> impl Iterator<Item = (&str, Result<(String, String), String>)> {
    module
        .realizations()
        .filter(|r| !operator::is_operator_realization(module, r) && !is_mpo_realization(module, r))
        .enumerate()
        .map(|(i, r)| {
            let compile = || {
                let src = module
                    .theories
                    .get(&r.source_theory)
                    .ok_or("missing source theory")?;
                let dst = module
                    .theories
                    .get(&r.target_theory)
                    .ok_or("missing target theory")?;
                weyl_egraph::trace::realization_functor(src, dst, r, i, None)
            };
            (r.name.as_str(), compile())
        })
}

/// Standalone Lean export. Unsupported maps remain explicit in the file.
pub fn lean_source(module: &CoreModule) -> Result<(String, Vec<String>), String> {
    let mut open = vec![];
    let (mut source, mut names) = concrete_source(module, &mut open)?;
    for obligation in open {
        writeln!(source, "-- Open: {obligation:?}").unwrap();
    }
    for (label, proof) in diagrams(module) {
        match proof {
            Ok((body, name)) => {
                source.push_str(&body);
                names.push(name);
            }
            Err(reason) => writeln!(source, "-- Open realization {label:?}: {reason:?}").unwrap(),
        }
    }
    Ok((source, names))
}

/// Operators retain the existing mandatory check. Diagrammatic maps can
/// require proof search, and report unresolved obligations individually.
pub fn audit_module(
    project: &LeanProject,
    module: &CoreModule,
) -> Result<Option<LeanCheck>, String> {
    if !has_obligations(module) {
        return Ok(None);
    }
    let mut open = vec![];
    let (source, names) = concrete_source(module, &mut open)?;
    if !names.is_empty() {
        project.certify(&source, &names).map_err(|e| {
            format!("Lean could not certify realize Pauli/Majorana/CAR or MPO relations: {e}")
        })?;
    }
    let mut check = LeanCheck {
        proved: names,
        open,
    };
    let mut batch = vec![];
    let mut labels = vec![];
    for (label, proof) in diagrams(module) {
        match proof {
            Ok((body, name)) => {
                labels.push(label);
                batch.push(crate::derivation::Job {
                    index: batch.len(),
                    body,
                    name,
                });
            }
            Err(e) => check.open.push(format!("realize {label}: {e}")),
        }
    }
    let mut checks = vec![LeanCheck::unchecked(["strict functoriality"]); batch.len()];
    crate::derivation::certify(project, &batch, &mut checks)?;
    for ((label, job), result) in labels.into_iter().zip(batch).zip(checks) {
        if result.is_complete() {
            check.proved.push(job.name);
        } else {
            check.open.extend(
                result
                    .open
                    .into_iter()
                    .map(|e| format!("realize {label}: {e}")),
            );
        }
    }
    Ok(Some(check))
}

/// Strict API: a partial proof is never returned as full success.
pub fn check_module(project: &LeanProject, module: &CoreModule) -> Result<Vec<String>, String> {
    match audit_module(project, module)? {
        None => Ok(vec![]),
        Some(check) if check.is_complete() => Ok(check.proved),
        Some(check) => Err(format!(
            "incomplete realization checks: {}",
            check.open.join("; ")
        )),
    }
}
