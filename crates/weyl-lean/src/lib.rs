//! The Lean 4 theorem backend.
//!
//! A `theorem` declaration goes through four stages, in this order:
//!
//! 1. [`eval::falsify`] — the Weyl kernel evaluates every claim exactly on the listed
//!    finite instances. A counterexample ends the pipeline: nothing is sent to Lean.
//! 2. [`translate::translate_claim`] — each claim becomes a Lean statement in `WeylLib`,
//!    with a correspondence table for review.
//! 3. [`compare_instances`] — the two-sided check of the translation: on the instances,
//!    Lean's kernel decides the translated statement and must agree with the Weyl kernel
//!    case by case.
//! 4. [`prove::search`] — tactics are proposed inside the sandbox, and only
//!    [`prove::Sandbox::check`] turns them into a proof: a fresh Lean process, the whole
//!    file, the axioms audited.
//!
//! A proposer's output never becomes a conclusion; only a proof Lean's kernel accepted
//! does. Finite instances and general statements stay apart: stage 1 never promotes
//! "true on these groups" to "true".

pub mod diagram;
pub mod eval;
pub mod ir;
pub mod lean;
pub mod library;
pub mod parse;
pub mod prove;
pub mod translate;

use ir::{ProofSource, Theorem};
use lean::LeanProject;
use prove::{Outcome, ProofBudget, ProofReport, Sandbox, TacticPolicy};

/// The Lean side of one instance comparison.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstanceComparison {
    pub group: String,
    pub claim: String,
    /// How many cases the Weyl kernel found true and false.
    pub holds: usize,
    pub fails: usize,
    /// Cases Lean was not asked about: a cocycle with values outside `ℚ`.
    pub skipped: usize,
    /// `None` when Lean's kernel agreed on every case.
    pub disagreement: Option<String>,
}

/// Stage 3: on every `falsify` instance, have Lean decide the translated claim and
/// compare with the Weyl kernel. `groups` limits the instances (all when `None`).
pub fn compare_instances(
    project: &LeanProject,
    theorem: &Theorem,
    groups: Option<&[&str]>,
) -> Result<Vec<InstanceComparison>, String> {
    let mut out = Vec::new();
    let mut jobs = Vec::new();
    for name in &theorem.falsify {
        if groups.is_some_and(|g| !g.contains(&name.as_str())) {
            continue;
        }
        let group = library::instance(name)
            .ok_or_else(|| format!("`{name}` is not a known finite group"))?;
        for claim in &theorem.claims {
            let cases = eval::evaluate_claim(theorem, claim, &group)?;
            let (mut source, names) = translate::instance_source(theorem, claim, &group, &cases)?;
            for n in &names {
                source.push_str(&format!("#print axioms {n}\n"));
            }
            jobs.push((source, names));
            out.push(InstanceComparison {
                group: name.clone(),
                claim: claim.name.clone(),
                holds: cases.iter().filter(|c| c.holds).count(),
                fails: cases.iter().filter(|c| !c.holds).count(),
                skipped: cases
                    .iter()
                    .filter(|c| !translate::instance_decidable(c))
                    .count(),
                disagreement: None,
            });
        }
    }
    for ((comparison, (_, names)), output) in out
        .iter_mut()
        .zip(&jobs)
        .zip(prove::verify_batch(project, &jobs)?)
    {
        comparison.disagreement = output.first_error().or_else(|| {
            if !output.success {
                return Some("Lean exited unsuccessfully".into());
            }
            names.iter().find_map(|n| {
                let foreign = output
                    .axioms_of(n)
                    .map(|a| lean::foreign_axioms(&a, &[]))
                    .unwrap_or_else(|| vec!["(no axiom report)".into()]);
                (!foreign.is_empty()).then(|| format!("{n} depends on {}", foreign.join(", ")))
            })
        });
    }
    Ok(out)
}

/// The status of one claim after the pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClaimStatus {
    /// Proved, with the axioms the proof rests on.
    Proved(ProofReport),
    /// Not proved: the remaining goals are in the report's outcome.
    Unproved(ProofReport),
    /// Assumed by citation; recorded as an unproved hypothesis.
    Assumed { cite: String },
}

/// The outcome of the whole pipeline for a theorem.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TheoremStatus {
    /// `falsify` found a counterexample; nothing was sent to Lean.
    Refuted(eval::Counterexample),
    /// Lean and the Weyl kernel disagree on an instance: the translation is wrong.
    TranslationMismatch(InstanceComparison),
    /// Each claim with its status, in order.
    Checked(Vec<(String, ClaimStatus)>),
}

impl TheoremStatus {
    /// Whether every claim was proved by Lean's kernel.
    pub fn is_proved(&self) -> bool {
        matches!(self, Self::Checked(claims) if claims.iter().all(|(_, s)| matches!(s, ClaimStatus::Proved(_))))
    }
}

/// Run the pipeline. `policy_for` supplies a proposer for each claim; `compare_on` limits
/// the instances used for the translation check (all of the `falsify` list when `None`).
pub fn check_theorem(
    project: &LeanProject,
    theorem: &Theorem,
    budget: ProofBudget,
    compare_on: Option<&[&str]>,
    policy_for: &mut dyn FnMut(&str) -> Box<dyn TacticPolicy>,
) -> Result<TheoremStatus, String> {
    theorem.validate()?;
    if let Some(counterexample) = eval::falsify(theorem)?.counterexample {
        return Ok(TheoremStatus::Refuted(counterexample));
    }
    if let Some(reason) = project.unavailable() {
        return Err(format!("Lean is not available: {reason}"));
    }
    for comparison in compare_instances(project, theorem, compare_on)? {
        if comparison.disagreement.is_some() {
            return Ok(TheoremStatus::TranslationMismatch(comparison));
        }
    }
    let mut claims = Vec::new();
    for claim in &theorem.claims {
        let status = match &theorem.proof {
            ProofSource::Axiom { cite } => ClaimStatus::Assumed { cite: cite.clone() },
            ProofSource::LeanFile { path } => {
                let source = std::fs::read_to_string(path)
                    .map_err(|e| format!("failed to read external Lean proof `{path}`: {e}"))?;
                let translation = translate::translate_claim(theorem, claim)?;
                let mut sandbox =
                    Sandbox::new(project, &theorem.name, translation.statement, budget);
                let outcome = match sandbox.apply_tactic(&source)? {
                    prove::GoalState::Error(reason) => Outcome::Rejected {
                        reason: format!("{path}: {reason}"),
                    },
                    prove::GoalState::Open(goals) => Outcome::Open { goals },
                    prove::GoalState::Closed => sandbox.check()?,
                };
                let report = prove::ProofReport {
                    policy: format!("lean-file:{path}"),
                    outcome: outcome.clone(),
                    tactics: vec![source],
                    log: sandbox.log().clone(),
                };
                if matches!(outcome, Outcome::Proved { .. }) {
                    ClaimStatus::Proved(report)
                } else {
                    ClaimStatus::Unproved(report)
                }
            }
            ProofSource::Auto { minutes } => {
                let translation = translate::translate_claim(theorem, claim)?;
                let budget = ProofBudget {
                    max_seconds: budget.max_seconds.min(u64::from(*minutes) * 60),
                    ..budget
                };
                let mut sandbox =
                    Sandbox::new(project, &theorem.name, translation.statement, budget);
                let mut policy = policy_for(&claim.name);
                let report = prove::search(&mut sandbox, policy.as_mut())?;
                if matches!(report.outcome, Outcome::Proved { .. }) {
                    ClaimStatus::Proved(report)
                } else {
                    ClaimStatus::Unproved(report)
                }
            }
        };
        claims.push((claim.name.clone(), status));
    }
    Ok(TheoremStatus::Checked(claims))
}

pub fn prove_sir_rewrite(
    before: &weyl_egraph::SirModel,
    after: &weyl_egraph::SirModel,
) -> Result<weyl_egraph::EquivalenceProof, weyl_egraph::RewriteRejection> {
    use weyl_egraph::{EquivalenceProof, RewriteRejection, proof};
    let goals = proof::lean_obligations(before, after)?;
    verify_products_and_sums(goals).map_err(RewriteRejection::LeanProof)?;
    let mut certificate = EquivalenceProof::proposal(before, after, proof::RULE_LEAN);
    certificate.verified = true;
    Ok(certificate)
}

fn verify_products_and_sums(goals: weyl_egraph::proof::LeanObligations) -> Result<(), String> {
    let mut source = String::from(
        r#"import Mathlib.Tactic.NormNum

def weylAxis : Nat → Nat × Nat × Nat
  | 1 => (1, 0, 0)
  | 2 => (1, 1, 1)
  | 3 => (0, 1, 0)
  | _ => (0, 0, 0)

def weylMul (a : Nat × Nat × Nat) (axis : Nat) : Nat × Nat × Nat :=
  let (x,z,k) := a
  let (u,v,l) := weylAxis axis
  ((x + u) % 2, (z + v) % 2, (k + l + 2*z*u) % 4)

def weylProduct (hadamard : Bool) (sites : List (List Nat)) : List (Nat × Nat) × Nat :=
  let words := sites.map fun w =>
    let (x,z,k) := w.foldl weylMul (0,0,0)
    if hadamard then (z,x,(k + 2*x*z) % 4) else (x,z,k)
  (words.map (fun w => (w.1,w.2.1)), (words.map (fun w => w.2.2)).sum % 4)

def weylExpected (axes : List Nat) (phase : Nat) : List (Nat × Nat) × Nat :=
  let words := axes.map weylAxis
  (words.map (fun w => (w.1,w.2.1)), ((words.map (fun w => w.2.2)).sum + phase) % 4)

"#,
    );
    let mut names = Vec::new();
    for (i, p) in goals.products.iter().enumerate() {
        let name = format!("weyl_product_{i}");
        source.push_str(&format!("theorem {name} : weylProduct {} {:?} = weylExpected {:?} {} := by decide\n#print axioms {name}\n",p.hadamard,p.sites,p.axes,p.phase));
        names.push(name);
    }
    for (i, row) in goals.sums.iter().enumerate() {
        let name = format!("weyl_coefficient_{i}");
        let expression = row
            .iter()
            .map(|q| format!("(({} : ℚ) / {})", q.numer(), q.denom()))
            .collect::<Vec<_>>()
            .join(" + ");
        source.push_str(&format!(
            "theorem {name} : {expression} = 0 := by norm_num\n#print axioms {name}\n"
        ));
        names.push(name);
    }
    if names.is_empty() {
        return Err("empty Pauli certificate".into());
    }
    let output = lean::LeanProject::discover().verified(&source, &names, &[])?;
    if !lean::audited(&output, &names, &[]) {
        return Err(output
            .first_error()
            .unwrap_or_else(|| "Lean certificate rejected".into()));
    }
    Ok(())
}
