//! The proof-search sandbox.
//!
//! A proof is a sequence of tactics. Whoever proposes them (an LLM, a recorded script,
//! the built-in portfolio) can only do four things, the four sandbox tools:
//!
//! * `lean_goal_state` — the goals that remain after the tactics accepted so far;
//! * `lean_apply_tactic` — try one more tactic; it is kept only if Lean accepts it;
//! * `lean_search_lemma` — names and types of library constants matching a query;
//! * `lean_check` — the final verdict: Lean re-checks the whole file from scratch and the
//!   axioms it rests on are audited.
//!
//! Nothing a proposer says becomes a result: only [`Sandbox::check`] returning
//! [`Outcome::Proved`] does. When the budget runs out the remaining goals are handed
//! back. Every call is appended to a hash-chained log ([`ProofLog`]) that can be replayed.

use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use weyl_mcp::sha256::sha256_hex;

use crate::lean::{LeanProject, Severity, forbidden_word, foreign_axioms};
use crate::translate::LeanStatement;

pub const LOG_SCHEMA: &str = "weyl.lean-replay";

/// Limits on one proof attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProofBudget {
    /// Tactic applications (accepted or not).
    pub max_steps: u32,
    pub max_seconds: u64,
}

impl Default for ProofBudget {
    fn default() -> Self {
        Self {
            max_steps: 64,
            max_seconds: 600,
        }
    }
}

/// What Lean says about the proof so far.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GoalState {
    /// No goals remain.
    Closed,
    /// The remaining goals, as Lean prints them.
    Open(String),
    /// The tactics do not elaborate.
    Error(String),
}

/// The final verdict on a claim.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Outcome {
    /// Lean's kernel accepted the proof; `axioms` is everything it rests on.
    Proved {
        axioms: Vec<String>,
        source_sha256: String,
    },
    /// The budget ran out or the proposer gave up; these goals remain.
    Open { goals: String },
    /// The proof was refused: an error, a forbidden word, or a foreign axiom.
    Rejected { reason: String },
}

/// The first line of a proof log.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogHeader {
    pub schema: String,
    pub theorem: String,
    pub statement: String,
    pub statement_sha256: String,
    pub lean_toolchain: String,
    pub mathlib_rev: String,
    pub budget: ProofBudget,
}

/// One sandbox call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogEntry {
    pub seq: u64,
    /// `lean_goal_state`, `lean_apply_tactic`, `lean_search_lemma` or `lean_check`.
    pub tool: String,
    pub input: String,
    /// Hash of the statement hash, the previous result hash, the tool and its input.
    pub input_sha256: String,
    pub result_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofLog {
    pub header: LogHeader,
    pub entries: Vec<LogEntry>,
}

impl ProofLog {
    /// One JSON document per line.
    pub fn to_jsonl(&self) -> String {
        let mut out = serde_json::to_string(&self.header).expect("plain data");
        out.push('\n');
        for e in &self.entries {
            out.push_str(&serde_json::to_string(e).expect("plain data"));
            out.push('\n');
        }
        out
    }

    pub fn from_jsonl(text: &str) -> Result<Self, String> {
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let header: LogHeader = serde_json::from_str(lines.next().ok_or("empty proof log")?)
            .map_err(|e| format!("proof log header: {e}"))?;
        if header.schema != LOG_SCHEMA {
            return Err(format!("unsupported proof log schema `{}`", header.schema));
        }
        if sha256_hex(header.statement.as_bytes()) != header.statement_sha256 {
            return Err("the statement in the log does not match its recorded hash".to_string());
        }
        let entries = lines
            .enumerate()
            .map(|(i, l)| serde_json::from_str(l).map_err(|e| format!("proof log entry {i}: {e}")))
            .collect::<Result<Vec<LogEntry>, String>>()?;
        Ok(Self { header, entries })
    }

    /// The accepted tactics, in order: those `lean_apply_tactic` calls whose result was
    /// not an error are not distinguishable from the hashes alone, so replay re-applies
    /// every call and compares.
    pub fn calls(&self) -> impl Iterator<Item = (&str, &str)> {
        self.entries
            .iter()
            .map(|e| (e.tool.as_str(), e.input.as_str()))
    }
}

/// A proof attempt on one statement.
pub struct Sandbox {
    project: LeanProject,
    theorem: String,
    statement: LeanStatement,
    /// Citations the theorem declared as axioms.
    cited: Vec<String>,
    tactics: Vec<String>,
    budget: ProofBudget,
    steps: u32,
    started: Instant,
    log: ProofLog,
}

impl Sandbox {
    pub fn new(
        project: &LeanProject,
        theorem: &str,
        statement: LeanStatement,
        budget: ProofBudget,
    ) -> Self {
        let text = statement.signature();
        let (lean_toolchain, mathlib_rev) = project.versions();
        Self {
            project: project.clone(),
            theorem: theorem.to_string(),
            cited: Vec::new(),
            tactics: Vec::new(),
            budget,
            steps: 0,
            started: Instant::now(),
            log: ProofLog {
                header: LogHeader {
                    schema: LOG_SCHEMA.to_string(),
                    theorem: theorem.to_string(),
                    statement_sha256: sha256_hex(text.as_bytes()),
                    statement: text,
                    lean_toolchain,
                    mathlib_rev,
                    budget,
                },
                entries: Vec::new(),
            },
            statement,
        }
    }

    pub fn theorem(&self) -> &str {
        &self.theorem
    }

    pub fn statement(&self) -> &LeanStatement {
        &self.statement
    }

    pub fn tactics(&self) -> &[String] {
        &self.tactics
    }

    pub fn log(&self) -> &ProofLog {
        &self.log
    }

    pub fn exhausted(&self) -> bool {
        self.steps >= self.budget.max_steps
            || self.started.elapsed() >= Duration::from_secs(self.budget.max_seconds)
    }

    fn record<T: Serialize>(&mut self, tool: &str, input: &str, result: &T) {
        let previous = self
            .log
            .entries
            .last()
            .map_or("", |e| e.result_sha256.as_str());
        let chained = serde_json::json!({
            "statement": self.log.header.statement_sha256,
            "previous": previous,
            "tool": tool,
            "input": input,
        });
        let entry = LogEntry {
            seq: self.log.entries.len() as u64,
            tool: tool.to_string(),
            input: input.to_string(),
            input_sha256: sha256_hex(chained.to_string().as_bytes()),
            result_sha256: sha256_hex(
                serde_json::to_string(result)
                    .expect("plain data")
                    .as_bytes(),
            ),
        };
        self.log.entries.push(entry);
    }

    fn header(&self) -> &'static str {
        "import WeylLib\nopen WeylLib\n\n"
    }

    fn script(&self, tactics: &[String]) -> String {
        let mut body = String::new();
        for t in tactics {
            for (i, line) in t.lines().enumerate() {
                body.push_str(if i == 0 { "  " } else { "    " });
                body.push_str(line);
                body.push('\n');
            }
        }
        body
    }

    fn state_after(&self, tactics: &[String]) -> Result<GoalState, String> {
        // `done` succeeds exactly when nothing remains; otherwise print the goals. The
        // `sorry` only ends this probe file (every goal of it; a tactic may leave
        // several); it never reaches `check`.
        let source = format!(
            "{}{} := by\n{}  first | done | (trace_state; all_goals sorry)\n",
            self.header(),
            self.statement.signature(),
            self.script(tactics)
        );
        let output = self.project.run(&source)?;
        if let Some(error) = output.first_error() {
            return Ok(GoalState::Error(error));
        }
        let goals: Vec<&str> = output
            .messages
            .iter()
            .filter(|m| m.severity == Severity::Info)
            .map(|m| m.text.trim())
            .filter(|t| !t.is_empty())
            .collect();
        Ok(if goals.is_empty() {
            GoalState::Closed
        } else {
            GoalState::Open(goals.join("\n\n"))
        })
    }

    /// Tool `lean_goal_state`.
    pub fn goal_state(&mut self) -> Result<GoalState, String> {
        let state = self.state_after(&self.tactics)?;
        self.record("lean_goal_state", "", &state);
        Ok(state)
    }

    /// Tool `lean_apply_tactic`: the tactic is kept only if Lean accepts it.
    pub fn apply_tactic(&mut self, tactic: &str) -> Result<GoalState, String> {
        let state = if let Some(word) = forbidden_word(tactic) {
            GoalState::Error(format!("`{word}` is not allowed in a proof"))
        } else if self.exhausted() {
            GoalState::Error("the proof budget is exhausted".to_string())
        } else {
            self.steps += 1;
            let mut candidate = self.tactics.clone();
            candidate.push(tactic.to_string());
            let state = self.state_after(&candidate)?;
            if !matches!(state, GoalState::Error(_)) {
                self.tactics = candidate;
            }
            state
        };
        self.record("lean_apply_tactic", tactic, &state);
        Ok(state)
    }

    /// Tool `lean_search_lemma`: constants whose name contains every word of the query,
    /// with their types. At most `limit` results.
    pub fn search_lemma(&mut self, query: &str, limit: usize) -> Result<Vec<String>, String> {
        let words: Vec<String> = query
            .split_whitespace()
            .filter(|w| {
                w.chars()
                    .all(|c| c.is_alphanumeric() || c == '_' || c == '.')
            })
            .map(|w| format!("\"{}\"", w.to_lowercase()))
            .collect();
        let found = if words.is_empty() {
            Vec::new()
        } else {
            let source = format!(
                "{}open Lean Elab Command in\nrun_cmd do\n  let env ← getEnv\n  let words : List String := [{}]\n  \
                 let hits := env.constants.fold (init := (#[] : Array Name)) fun acc n _ =>\n    \
                 if !n.isInternal && words.all (fun w => (n.toString.toLower.splitOn w).length > 1) then acc.push n else acc\n  \
                 let sorted := hits.qsort (fun a b => a.toString.length < b.toString.length || (a.toString.length == b.toString.length && a.toString < b.toString))\n  \
                 for n in sorted.toList.take {} do\n    if let some info := env.find? n then\n      \
                 logInfo m!\"LEMMA {{n}} : {{info.type}}\"\n",
                self.header(),
                words.join(", "),
                limit
            );
            let output = self.project.run(&source)?;
            if let Some(error) = output.first_error() {
                return Err(format!("lemma search failed: {error}"));
            }
            output
                .messages
                .iter()
                .filter_map(|m| m.text.strip_prefix("LEMMA "))
                .map(|t| t.split_whitespace().collect::<Vec<_>>().join(" "))
                .collect()
        };
        self.record("lean_search_lemma", query, &found);
        Ok(found)
    }

    /// The complete file `check` submits: the statement with its proof and the axiom report.
    pub fn final_source(&self) -> String {
        format!(
            "{}{} := by\n{}\n#print axioms {}\n",
            self.header(),
            self.statement.signature(),
            self.script(&self.tactics),
            self.statement.name
        )
    }

    /// Tool `lean_check`: re-check the whole file in a fresh Lean process and audit the
    /// axioms.
    pub fn check(&mut self) -> Result<Outcome, String> {
        let source = self.final_source();
        let outcome = if self.tactics.is_empty() {
            match self.state_after(&[])? {
                GoalState::Open(goals) => Outcome::Open { goals },
                GoalState::Closed => Outcome::Rejected {
                    reason: "an empty proof".to_string(),
                },
                GoalState::Error(e) => Outcome::Rejected {
                    reason: format!("the statement does not elaborate: {e}"),
                },
            }
        } else if let Some(word) = forbidden_word(&self.script(&self.tactics)) {
            Outcome::Rejected {
                reason: format!("`{word}` is not allowed in a proof"),
            }
        } else {
            let output = self.project.run(&source)?;
            if let Some(error) = output.first_error() {
                // Unsolved goals are an open proof, anything else a refusal.
                match self.state_after(&self.tactics)? {
                    GoalState::Open(goals) => Outcome::Open { goals },
                    _ => Outcome::Rejected { reason: error },
                }
            } else {
                match output.axioms_of(&self.statement.name) {
                    None => Outcome::Rejected {
                        reason: "Lean did not report the axioms of the proof".to_string(),
                    },
                    Some(axioms) => {
                        let foreign = foreign_axioms(&axioms, &self.cited);
                        if foreign.is_empty() {
                            Outcome::Proved {
                                axioms,
                                source_sha256: sha256_hex(source.as_bytes()),
                            }
                        } else {
                            Outcome::Rejected {
                                reason: format!("the proof depends on {}", foreign.join(", ")),
                            }
                        }
                    }
                }
            }
        };
        self.record("lean_check", "", &outcome);
        Ok(outcome)
    }
}

/// Something that proposes tactics. It sees the goals and nothing else.
pub trait TacticPolicy {
    fn name(&self) -> String;
    /// The next tactic to try, or `None` to give up.
    fn propose(&mut self, goals: &str, rejected: &[String]) -> Option<String>;
}

/// Replays a fixed script: a recorded proof, or the recorded proposals of an LLM.
pub struct RecordedPolicy {
    script: std::vec::IntoIter<String>,
}

impl RecordedPolicy {
    pub fn new(script: Vec<String>) -> Self {
        Self {
            script: script.into_iter(),
        }
    }
}

impl TacticPolicy for RecordedPolicy {
    fn name(&self) -> String {
        "recorded".to_string()
    }

    fn propose(&mut self, _goals: &str, _rejected: &[String]) -> Option<String> {
        self.script.next()
    }
}

/// Proof search without a model: a fixed portfolio of closing tactics, each tried on the
/// current goals until one is accepted.
#[derive(Default)]
pub struct PortfolioPolicy {
    tried: usize,
}

const PORTFOLIO: [&str; 9] = [
    "rfl",
    "simp",
    "decide",
    "group",
    "aesop",
    "simp_all",
    "ext <;> simp",
    "intros; simp_all",
    "omega",
];

impl TacticPolicy for PortfolioPolicy {
    fn name(&self) -> String {
        "portfolio".to_string()
    }

    fn propose(&mut self, _goals: &str, _rejected: &[String]) -> Option<String> {
        let next = PORTFOLIO.get(self.tried)?;
        self.tried += 1;
        Some(next.to_string())
    }
}

/// The result of driving a policy to the end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofReport {
    pub policy: String,
    pub outcome: Outcome,
    pub tactics: Vec<String>,
    pub log: ProofLog,
}

/// Let `policy` propose tactics until the goals are closed, it gives up, or the budget is
/// spent; then ask Lean for the verdict.
pub fn search(sandbox: &mut Sandbox, policy: &mut dyn TacticPolicy) -> Result<ProofReport, String> {
    let mut state = sandbox.goal_state()?;
    let mut rejected: Vec<String> = Vec::new();
    while let GoalState::Open(goals) = &state {
        if sandbox.exhausted() {
            break;
        }
        let Some(tactic) = policy.propose(goals, &rejected) else {
            break;
        };
        match sandbox.apply_tactic(&tactic)? {
            GoalState::Error(_) => rejected.push(tactic),
            next => {
                rejected.clear();
                state = next;
            }
        }
    }
    let outcome = sandbox.check()?;
    Ok(ProofReport {
        policy: policy.name(),
        outcome,
        tactics: sandbox.tactics().to_vec(),
        log: sandbox.log().clone(),
    })
}

/// Re-run a logged session and require every result to hash to what was recorded.
pub fn replay(
    project: &LeanProject,
    log: &ProofLog,
    statement: LeanStatement,
) -> Result<Outcome, String> {
    if statement.signature() != log.header.statement {
        return Err("the log was recorded for a different statement".to_string());
    }
    let (toolchain, rev) = project.versions();
    if (toolchain.as_str(), rev.as_str())
        != (
            log.header.lean_toolchain.as_str(),
            log.header.mathlib_rev.as_str(),
        )
    {
        return Err(format!(
            "the log was recorded with {} / Mathlib {}, this project pins {toolchain} / {rev}",
            log.header.lean_toolchain, log.header.mathlib_rev
        ));
    }
    let mut sandbox = Sandbox::new(project, &log.header.theorem, statement, log.header.budget);
    let mut last = None;
    for (tool, input) in log.calls() {
        match tool {
            "lean_goal_state" => {
                sandbox.goal_state()?;
            }
            "lean_apply_tactic" => {
                sandbox.apply_tactic(input)?;
            }
            "lean_search_lemma" => {
                sandbox.search_lemma(input, 20)?;
            }
            "lean_check" => last = Some(sandbox.check()?),
            other => return Err(format!("unknown tool `{other}` in the log")),
        }
    }
    for (old, new) in log.entries.iter().zip(&sandbox.log().entries) {
        if old != new {
            return Err(format!(
                "entry {} ({}) does not reproduce",
                old.seq, old.tool
            ));
        }
    }
    last.ok_or_else(|| "the log has no final check".to_string())
}
