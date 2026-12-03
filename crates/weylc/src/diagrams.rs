//! `weylc diagram`: the pipeline for a theory of string diagrams.
//!
//! For every statement `lhs = rhs` of the theory:
//!
//! 1. **Instances first.** Every interpretation given in the file is checked to be a
//!    model (all rules hold in it, exactly, over `Q(ζ_n)`), and both sides are evaluated
//!    in it. A model in which they differ refutes the statement; no proof is sought.
//! 2. **Derivation.** A chain of exchanges and rule applications is searched for and
//!    then replayed step by step.
//! 3. **Lean.** On request the chain is exported as a theorem about an arbitrary
//!    (braided) monoidal category and Lean's kernel checks it. Only then is the
//!    statement reported as proved in general; a replayed chain alone is reported as
//!    a derivation.

use std::fmt::Write as _;
use std::path::PathBuf;

use weyl_egraph::diagram::{
    Origin, Proof, SearchFailure, SearchLimits, Step, Theory, parse_theory, search, search_egraph,
};
use weyl_lean::diagram::{check_proof, export_proof};
use weyl_lean::lean::LeanProject;

/// What became of one statement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// The two sides differ in a model of the rules.
    Refuted { instance: String },
    /// A chain was found and replayed; Lean was not asked.
    Derived { steps: usize, rules: Vec<String> },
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
    /// Check the chains with Lean.
    pub lean: bool,
    /// Write the Lean files here.
    pub emit: Option<PathBuf>,
    /// Use the union-find saturation search ([`search_egraph`]) instead of the
    /// bidirectional breadth-first one.
    pub egraph: bool,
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
            .all(|(_, v, _, _)| matches!(v, Verdict::Derived { .. } | Verdict::Proved { .. }))
    }
}

/// Run the pipeline on the text of a theory.
pub fn run(text: &str, options: &DiagramOptions) -> Result<DiagramReport, String> {
    let theory = parse_theory(text)?;
    let signature = &theory.signature;
    let mut models = Vec::new();
    for instance in &theory.instances {
        let violated = instance
            .violated(signature, &theory.rules)
            .map_err(|e| format!("instance {}: {e}", instance.name))?;
        models.push((instance.name.clone(), violated));
    }
    let project = options.lean.then(LeanProject::discover);
    if let Some(why) = project.as_ref().and_then(LeanProject::unavailable) {
        return Err(format!("Lean was requested but is not available: {why}"));
    }
    let mut statements = Vec::new();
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
        let engine = if options.egraph {
            search_egraph
        } else {
            search
        };
        let found = engine(
            signature,
            &theory.rules,
            allowed.as_deref(),
            &theorem.lhs,
            &theorem.rhs,
            options.limits,
        );
        let proof = match found {
            Ok(proof) => proof,
            Err(failure) => {
                let why = match failure {
                    SearchFailure::Exhausted { states } => format!(
                        "no derivation within the bounds ({states} diagrams, all that are reachable)"
                    ),
                    SearchFailure::Budget { states } => {
                        format!("no derivation among the first {states} diagrams")
                    }
                    SearchFailure::Boundary => {
                        "the two sides have different boundaries".to_string()
                    }
                    SearchFailure::Unverified { error } => {
                        format!("a chain was found but did not replay: {error}")
                    }
                };
                statements.push((theorem.name.clone(), Verdict::Open { why }, None, agree));
                continue;
            }
        };
        proof
            .proves(signature, &theory.rules, &theorem.rhs)
            .map_err(|e| {
                format!(
                    "{}: the derivation found does not replay: {e}",
                    theorem.name
                )
            })?;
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
        let mut verdict = Verdict::Derived {
            steps,
            rules: rules.clone(),
        };
        if options.lean || options.emit.is_some() {
            let export = export_proof(signature, &theory.rules, &theorem.name, &proof)?;
            if let Some(dir) = &options.emit {
                std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
                let path = dir.join(format!("{}.lean", export.theorem));
                std::fs::write(&path, &export.source)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
            }
            if let Some(project) = &project {
                verdict = match check_proof(project, &export) {
                    Ok(axioms) => Verdict::Proved {
                        steps,
                        rules,
                        axioms,
                    },
                    Err(error) => Verdict::LeanRejected { steps, error },
                };
            }
        }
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
            Verdict::Derived { steps, rules } => {
                let _ = writeln!(
                    out,
                    "theorem {name}: derived in {steps} step(s) using {}; replayed, not checked by Lean{checked}",
                    list(rules)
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
