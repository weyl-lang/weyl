use std::path::PathBuf;
use std::process::ExitCode;

pub fn theorem(
    name: Option<String>,
    policy: String,
    compare: Vec<String>,
    max_steps: u32,
    log_dir: Option<PathBuf>,
) -> anyhow::Result<ExitCode> {
    use weyl_lean::prove::{Outcome, PortfolioPolicy, ProofBudget, RecordedPolicy, TacticPolicy};
    use weyl_lean::{ClaimStatus, TheoremStatus, library, translate};

    let Some(name) = name else {
        for theorem in library::all() {
            println!("{theorem}");
        }
        return Ok(ExitCode::SUCCESS);
    };
    let theorem =
        library::find(&name).ok_or_else(|| anyhow::anyhow!("no theorem named `{name}`"))?;
    print!("{theorem}");
    for claim in &theorem.claims {
        let translation =
            translate::translate_claim(&theorem, claim).map_err(|e| anyhow::anyhow!(e))?;
        println!(
            "\nclaim `{}` in Lean:\n{}",
            claim.name,
            translation.statement.signature()
        );
        for (weyl, lean) in &translation.table {
            println!("    {weyl:<44} ↦ {lean}");
        }
    }
    let project = weyl_lean::lean::LeanProject::discover();
    let budget = ProofBudget {
        max_steps,
        ..ProofBudget::default()
    };
    let theorem_name = theorem.name.clone();
    let mut policy_for = |claim: &str| -> Box<dyn TacticPolicy> {
        match policy.as_str() {
            "portfolio" => Box::new(PortfolioPolicy::default()),
            _ => Box::new(RecordedPolicy::new(
                library::recorded_tactics(&theorem_name, claim).unwrap_or_default(),
            )),
        }
    };
    let compare_refs: Vec<&str> = compare.iter().map(String::as_str).collect();
    let compare_on = (!compare_refs.is_empty()).then_some(compare_refs.as_slice());
    let status = weyl_lean::check_theorem(&project, &theorem, budget, compare_on, &mut policy_for)
        .map_err(|e| anyhow::anyhow!(e))?;
    println!();
    match &status {
        TheoremStatus::Refuted(counterexample) => println!("refuted: {counterexample}"),
        TheoremStatus::TranslationMismatch(c) => println!(
            "translation mismatch on {} (claim `{}`): {}",
            c.group,
            c.claim,
            c.disagreement.as_deref().unwrap_or("")
        ),
        TheoremStatus::Checked(claims) => {
            println!("falsify: no counterexample; Lean agrees with the kernel on the instances");
            for (claim, status) in claims {
                match status {
                    ClaimStatus::Proved(report) => {
                        let Outcome::Proved { axioms, .. } = &report.outcome else {
                            unreachable!()
                        };
                        println!(
                            "  {claim}: proved by Lean's kernel ({} tactics, axioms: {})",
                            report.tactics.len(),
                            axioms.join(", ")
                        );
                    }
                    ClaimStatus::Unproved(report) => match &report.outcome {
                        Outcome::Open { goals } => {
                            println!("  {claim}: NOT proved; remaining goals:\n{goals}")
                        }
                        Outcome::Rejected { reason } => {
                            println!("  {claim}: NOT proved; rejected: {reason}")
                        }
                        Outcome::Proved { .. } => unreachable!(),
                    },
                    ClaimStatus::Assumed { cite } => {
                        println!("  {claim}: ASSUMED by citation \"{cite}\" (unproved hypothesis)")
                    }
                }
                if let (Some(dir), ClaimStatus::Proved(report) | ClaimStatus::Unproved(report)) =
                    (&log_dir, status)
                {
                    std::fs::create_dir_all(dir)?;
                    std::fs::write(
                        dir.join(format!("{}.{claim}.jsonl", theorem.name)),
                        report.log.to_jsonl(),
                    )?;
                }
            }
        }
    }
    Ok(if status.is_proved() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

pub fn diagram(
    file: PathBuf,
    emit_lean: Option<PathBuf>,
    max_states: usize,
    slack: usize,
    insertions: bool,
) -> anyhow::Result<ExitCode> {
    let text = std::fs::read_to_string(&file)?;
    let options = weylc::diagrams::DiagramOptions {
        limits: weyl_lean::string_diagram::SearchLimits {
            max_states,
            slack,
            insertions,
        },
        emit: emit_lean,
    };
    let report = weylc::diagrams::run(&text, &options)
        .map_err(|e| anyhow::anyhow!("{}: {e}", file.display()))?;
    print!("{}", weylc::diagrams::render(&report));
    Ok(if report.success() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

#[allow(clippy::too_many_arguments)]
pub fn sched_eval(
    file: PathBuf,
    order: u32,
    alt_order: u32,
    size_l: u32,
    seeds: Vec<u64>,
    log: Vec<PathBuf>,
    max_plans: u32,
    wall_minutes: Option<u64>,
    json: bool,
) -> anyhow::Result<ExitCode> {
    use weylc::sched_eval::{
        HeuristicPolicy, Policy, RandomPolicy, RecordedPolicy, Target, evaluate, render,
    };
    let source = std::fs::read_to_string(&file)?;
    let mut policies: Vec<Box<dyn Policy>> = vec![Box::new(HeuristicPolicy::default())];
    for seed in seeds {
        policies.push(Box::new(RandomPolicy::new(seed, max_plans)));
    }
    for path in &log {
        let reader = std::io::BufReader::new(std::fs::File::open(path)?);
        let name = format!("log:{}", path.display());
        policies.push(Box::new(
            RecordedPolicy::from_log(name, reader).map_err(|e| anyhow::anyhow!(e))?,
        ));
    }
    let mut budget = weyl_mcp::SessionBudget::default();
    if let Some(m) = wall_minutes {
        budget.wall_minutes = m;
    }
    budget.max_actions = budget.max_actions.max(max_plans);
    let target = Target {
        order,
        alt_order,
        size_l,
    };
    let eval = evaluate(
        &file.to_string_lossy(),
        &source,
        target,
        &mut policies,
        &budget,
    )
    .map_err(|e| anyhow::anyhow!(e))?;
    if json {
        println!("{}", serde_json::to_string_pretty(&eval)?);
    } else {
        print!("{}", render(&eval));
    }
    Ok(if eval.consistent() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}
