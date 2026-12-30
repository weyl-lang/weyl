use super::{ExactProgram, ExactResults};
use weyl_lean::{eval, library};
use weyl_syntax::{DiagCode, Diagnostic};

/// The status of a theorem about lattice operators after the theorem pipeline.
#[derive(Debug, Clone)]
pub enum OperatorStatus {
    /// A finite instance refutes the statement.
    Refuted(String),
    /// The instances could not be evaluated.
    Failed(String),
    /// No counterexample; the statement was not sent to Lean (`--no-lean`).
    NotSent,
    /// No counterexample, but the statement has no Lean translation.
    NotTranslated(String),
    /// Lean and the Weyl kernel disagree about the translated statement on an instance:
    /// the translation is wrong, and nothing was proved.
    TranslationMismatch(String),
    Checked {
        compared: Vec<String>,
        proof: Box<weyl_lean::prove::ProofReport>,
    },
}

fn proof_budget(deadline: Option<std::time::Instant>) -> weyl_lean::prove::ProofBudget {
    let mut budget = weyl_lean::prove::ProofBudget::default();
    if let Some(end) = deadline {
        let remaining_secs = end
            .saturating_duration_since(std::time::Instant::now())
            .as_secs();
        budget.max_seconds = budget.max_seconds.min(remaining_secs);
    }
    budget
}

/// Send an operator theorem through falsification, translation, the two-sided instance
/// check and the proof search.
fn check_operator_theorem(
    gauge: &crate::gauge_model::GaugeProgram,
    theorem: &crate::gauge_model::OpTheorem,
    lean: bool,
    project: &weyl_lean::lean::LeanProject,
    deadline: Option<std::time::Instant>,
) -> OperatorStatus {
    use weyl_lean::prove::{
        Outcome, PortfolioPolicy, RecordedPolicy, Sandbox, TacticPolicy, search,
    };
    match gauge.falsify(theorem) {
        Ok(Some(counterexample)) => return OperatorStatus::Refuted(counterexample),
        Ok(None) => {}
        Err(reason) => return OperatorStatus::Failed(reason),
    }
    if !lean {
        return OperatorStatus::NotSent;
    }
    let statement = match gauge.lean_statement(theorem) {
        Ok(statement) => statement,
        Err(reason) => return OperatorStatus::NotTranslated(reason),
    };
    let mut jobs = Vec::new();
    let mut instances = Vec::new();
    for name in &theorem.falsify {
        let Some(group) = library::instance(name) else {
            continue;
        };
        match gauge.lean_instance_source(theorem, &group) {
            Err(reason) => return OperatorStatus::NotTranslated(reason),
            Ok((mut source, names)) => {
                for n in &names {
                    source.push_str(&format!("#print axioms {n}\n"));
                }
                instances.push(name);
                jobs.push((source, names));
            }
        }
    }
    let outputs = match weyl_lean::prove::verify_batch(project, &jobs) {
        Ok(outputs) => outputs,
        Err(reason) => return OperatorStatus::Failed(reason),
    };
    let mut compared = Vec::new();
    for ((name, (_, names)), output) in instances.into_iter().zip(jobs).zip(outputs) {
        if let Some(reason) = weyl_lean::lean::audit_error(&output, &names, &[]) {
            return OperatorStatus::TranslationMismatch(format!("on {name}: {reason}"));
        }
        compared.push(format!("{name} ({} cases)", names.len()));
    }
    // Recorded proofs first, then the general portfolio; the first the kernel accepts.
    let mut policies: Vec<Box<dyn TacticPolicy>> = gauge
        .recorded_proofs(theorem)
        .into_iter()
        .map(|script| Box::new(RecordedPolicy::new(script)) as Box<dyn TacticPolicy>)
        .collect();
    policies.push(Box::new(PortfolioPolicy::default()));
    let mut last = None;
    for mut policy in policies {
        let mut sandbox = Sandbox::new(
            project,
            &theorem.name,
            statement.clone(),
            proof_budget(deadline),
        );
        match search(&mut sandbox, policy.as_mut()) {
            Ok(report) => {
                let proved = matches!(report.outcome, Outcome::Proved { .. });
                last = Some(report);
                if proved {
                    break;
                }
            }
            Err(reason) => return OperatorStatus::Failed(reason),
        }
    }
    OperatorStatus::Checked {
        compared,
        proof: Box::new(last.expect("the portfolio always runs")),
    }
}

pub(super) fn run(
    program: &ExactProgram,
    lean: bool,
    deadline: Option<std::time::Instant>,
    report: &mut ExactResults,
) {
    let project = weyl_lean::lean::LeanProject::discover();
    if let Some(gauge) = program.gauge() {
        for theorem in &gauge.theorems {
            let found = check_operator_theorem(gauge, theorem, lean, &project, deadline);
            if let OperatorStatus::Refuted(counterexample) = &found {
                report.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0303,
                        format!(
                            "theorem `{}` is false: `{}` fails on {counterexample}",
                            theorem.name, theorem.text
                        ),
                    )
                    .with_primary_label(theorem.span, "refuted by a finite instance"),
                );
            }
            report.operator_theorems.push((theorem.name.clone(), found));
        }
    }
    for (theorem, _) in &program.theorems {
        let status = if lean {
            weyl_lean::check_theorem(
                &project,
                theorem,
                proof_budget(deadline),
                None,
                &mut |claim: &str| -> Box<dyn weyl_lean::prove::TacticPolicy> {
                    // A recorded proof of the same statement, if the library has one;
                    // otherwise the portfolio searches.
                    let recorded = theorem
                        .claims
                        .iter()
                        .find(|c| c.name == claim)
                        .and_then(|c| weyl_lean::translate::translate_claim(theorem, c).ok())
                        .and_then(|t| library::recorded_for(&t.statement));
                    match recorded {
                        Some(script) => Box::new(weyl_lean::prove::RecordedPolicy::new(script)),
                        None => Box::new(weyl_lean::prove::PortfolioPolicy::default()),
                    }
                },
            )
        } else {
            match eval::falsify(theorem) {
                Ok(found) => match found.counterexample {
                    Some(c) => Ok(weyl_lean::TheoremStatus::Refuted(c)),
                    None => Err("not sent to Lean (falsify found no counterexample)".to_string()),
                },
                Err(e) => Err(e),
            }
        };
        report.theorems.push((theorem.name.clone(), status));
    }
}
