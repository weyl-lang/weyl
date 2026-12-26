//! `weylc diagram`: the pipeline for a theory of string diagrams.
//!
//! For every statement `lhs = rhs` of the theory:
//!
//! 1. **Instances first.** Every interpretation given in the file is checked to be a
//!    model (all rules hold in it, exactly, over `Q(ζ_n)`), and both sides are evaluated
//!    in it. A model in which they differ refutes the statement; no proof is sought.
//! 2. **Derivation.** A chain of exchanges and rule applications is searched for and
//!    then replayed step by step.

use std::fmt::Write as _;
use std::path::PathBuf;

use weyl_lean::diagram::{check_proof, export_proof};
use weyl_lean::lean::LeanProject;
use weyl_lean::string_diagram::{
    Origin, Proof, SearchLimits, Step, Theory, certified_theory, search,
};

/// What became of one statement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// The two sides differ in a model of the rules.
    Refuted { instance: String },
    /// The chain was checked by Lean's kernel; the axioms it rests on.
    Proved {
        steps: usize,
        rules: Vec<String>,
        axioms: Vec<String>,
    },
    /// A chain was found and replayed, but Lean did not accept its export.
    LeanRejected { steps: usize, error: String },
    /// No chain within the bounds.
    Open { why: String },
}

#[derive(Debug, Clone)]
pub struct DiagramOptions {
    pub limits: SearchLimits,
    /// Write the Lean files here.
    pub emit: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct DiagramReport {
    pub theory: Theory,
    /// For every instance: the rules it violates (empty for a model).
    pub models: Vec<(String, Vec<String>)>,
    /// For every statement: its verdict, the proof if there is one, and the instances
    /// in which both sides were found equal.
    pub statements: Vec<(String, Verdict, Option<Proof>, Vec<String>)>,
}

impl DiagramReport {
    /// Whether nothing was refuted or rejected and every statement has a chain.
    pub fn success(&self) -> bool {
        self.statements
            .iter()
            .all(|(_, v, _, _)| matches!(v, Verdict::Proved { .. }))
    }
}

/// Run the pipeline on the text of a theory.
pub fn run(text: &str, options: &DiagramOptions) -> Result<DiagramReport, String> {
    run_with_exports(text, options.limits, |file, source| {
        let Some(dir) = &options.emit else {
            return Ok(());
        };
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let path = dir.join(file);
        std::fs::write(&path, source).map_err(|e| format!("{}: {e}", path.display()))
    })
}

/// Send each generated module to a sink before checking those exact bytes.
/// The sink receives the suggested file name and Lean source, even if Lean
/// subsequently rejects the proof.
pub fn run_with_exports(
    text: &str,
    limits: SearchLimits,
    mut emit: impl FnMut(&str, &str) -> Result<(), String>,
) -> Result<DiagramReport, String> {
    let theory = certified_theory(text)?;
    let signature = &theory.signature;
    let mut models = Vec::new();
    for instance in &theory.instances {
        let violated = instance
            .violated(signature, &theory.rules)
            .map_err(|e| format!("instance {}: {e}", instance.name))?;
        models.push((instance.name.clone(), violated));
    }
    let mut statements = Vec::new();
    let project = LeanProject::discover();
    for theorem in &theory.theorems {
        let mut agree = Vec::new();
        let mut refuted = None;
        for (instance, (_, violated)) in theory.instances.iter().zip(&models) {
            if !violated.is_empty() {
                continue;
            }
            let lhs = instance
                .evaluate(signature, &theorem.lhs)
                .map_err(|e| format!("{}: {e}", theorem.name))?;
            let rhs = instance
                .evaluate(signature, &theorem.rhs)
                .map_err(|e| format!("{}: {e}", theorem.name))?;
            if lhs == rhs {
                agree.push(instance.name.clone());
            } else {
                refuted = Some(instance.name.clone());
                break;
            }
        }
        if let Some(instance) = refuted {
            statements.push((
                theorem.name.clone(),
                Verdict::Refuted { instance },
                None,
                agree,
            ));
            continue;
        }
        // `by r1, r2` restricts the axioms; the laws of the braiding stay available.
        let allowed: Option<Vec<usize>> = (!theorem.using.is_empty()).then(|| {
            (0..theory.rules.len())
                .filter(|i| {
                    !matches!(theory.rules[*i].origin, Origin::Axiom)
                        || theorem.using.contains(&theory.rules[*i].name)
                })
                .collect()
        });
        let Some(proof) = search(
            signature,
            &theory.rules,
            allowed.as_deref(),
            &theorem.lhs,
            &theorem.rhs,
            limits,
        )?
        else {
            statements.push((
                theorem.name.clone(),
                Verdict::Open {
                    why: "no derivation within the search bounds".into(),
                },
                None,
                agree,
            ));
            continue;
        };
        let steps = proof.steps.len();
        let mut rules: Vec<String> = proof
            .steps
            .iter()
            .filter_map(|s| match s {
                Step::Rule { rule, .. } => Some(theory.rules[*rule].name.clone()),
                Step::Exchange { .. } => None,
            })
            .collect();
        rules.sort();
        rules.dedup();
        let export = export_proof(signature, &theory.rules, &theorem.name, &proof)?;
        emit(&format!("{}.lean", export.theorem), &export.source)?;
        let verdict = match check_proof(&project, &export) {
            Err(error) => Verdict::LeanRejected { steps, error },
            Ok(axioms) => Verdict::Proved {
                steps,
                rules,
                axioms,
            },
        };
        statements.push((theorem.name.clone(), verdict, Some(proof), agree));
    }
    Ok(DiagramReport {
        theory,
        models,
        statements,
    })
}

/// The report as text.
pub fn render(report: &DiagramReport) -> String {
    let mut out = String::new();
    let theory = &report.theory;
    let axioms = theory
        .rules
        .iter()
        .filter(|r| matches!(r.origin, Origin::Axiom))
        .count();
    let _ = writeln!(
        out,
        "theory {}: {} object(s), {} generator(s), {} rule(s){}",
        theory.name,
        theory.signature.objects.len(),
        theory.signature.generators.len(),
        axioms,
        if theory.signature.braided {
            format!(
                ", braided ({} laws of the braiding)",
                theory.rules.len() - axioms
            )
        } else {
            String::new()
        }
    );
    for (name, violated) in &report.models {
        if violated.is_empty() {
            let _ = writeln!(out, "instance {name}: a model (every rule holds exactly)");
        } else {
            let _ = writeln!(
                out,
                "instance {name}: NOT a model, it violates {}; not used",
                violated.join(", ")
            );
        }
    }
    for (name, verdict, proof, agree) in &report.statements {
        let checked = if agree.is_empty() {
            String::new()
        } else {
            format!("; holds in {}", agree.join(", "))
        };
        match verdict {
            Verdict::Refuted { instance } => {
                let _ = writeln!(
                    out,
                    "theorem {name}: REFUTED: the two sides differ in the model {instance}"
                );
            }
            Verdict::Proved {
                steps,
                rules,
                axioms,
            } => {
                let _ = writeln!(
                    out,
                    "theorem {name}: PROVED for every {}monoidal category: {steps} step(s) using {}, checked by Lean (axioms: {}){checked}",
                    if theory.signature.braided {
                        "braided "
                    } else {
                        ""
                    },
                    list(rules),
                    if axioms.is_empty() {
                        "none".to_string()
                    } else {
                        axioms.join(", ")
                    }
                );
            }
            Verdict::LeanRejected { steps, error } => {
                let _ = writeln!(
                    out,
                    "theorem {name}: a derivation of {steps} step(s) replays, but Lean REJECTED its export: {error}"
                );
            }
            Verdict::Open { why } => {
                let _ = writeln!(out, "theorem {name}: open: {why}{checked}");
            }
        }
        if let Some(proof) = proof
            && let Ok((chain, _)) = proof.replay(&theory.signature, &theory.rules)
        {
            for (i, diagram) in chain.iter().enumerate() {
                let how = match i.checked_sub(1).map(|k| proof.steps[k]) {
                    None => String::new(),
                    Some(Step::Exchange { .. }) => "   [exchange]".to_string(),
                    Some(Step::Rule { rule, reversed, .. }) => format!(
                        "   [{}{}]",
                        if reversed { "← " } else { "" },
                        theory.rules[rule].name
                    ),
                };
                let _ = writeln!(
                    out,
                    "    {} {}{how}",
                    if i == 0 { " " } else { "=" },
                    theory.signature.show(diagram)
                );
            }
        }
    }
    out
}

fn list(rules: &[String]) -> String {
    if rules.is_empty() {
        "the interchange law alone".to_string()
    } else {
        rules.join(", ")
    }
}
