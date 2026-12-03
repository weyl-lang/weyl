//! The Lean proof-search tools of the sandbox protocol:
//! `lean_goal_state`, `lean_apply_tactic`, `lean_search_lemma` and `lean_check`.
//!
//! A proof session is opened on a claim of a theorem the first time a tool names it. The
//! `falsify` clause runs first: a refuted theorem gets no session. The caller can read
//! goals, try tactics and search the library; a claim counts as proved only when
//! `lean_check` says so, after Lean re-checked the whole file and its axioms.

use std::collections::BTreeMap;

use serde_json::{Value, json};
use weyl_lean::eval::falsify;
use weyl_lean::lean::LeanProject;
use weyl_lean::prove::{GoalState, Outcome, ProofBudget, Sandbox};
use weyl_lean::{library, translate};

pub const LEAN_TOOLS: [&str; 4] = [
    "lean_goal_state",
    "lean_apply_tactic",
    "lean_search_lemma",
    "lean_check",
];

/// The open proof sessions of an MCP session.
#[derive(Default)]
pub struct LeanTools {
    project: Option<LeanProject>,
    sessions: BTreeMap<(String, String), Sandbox>,
    /// Theorems declared in the current `.weyl` file (checked before the built-in library).
    file_theorems: BTreeMap<String, weyl_lean::ir::Theorem>,
    budget: ProofBudget,
}

fn state_json(state: &GoalState) -> Value {
    match state {
        GoalState::Closed => json!({ "status": "closed", "goals": "" }),
        GoalState::Open(goals) => json!({ "status": "open", "goals": goals }),
        GoalState::Error(error) => json!({ "status": "error", "error": error }),
    }
}

fn outcome_json(outcome: &Outcome) -> Value {
    match outcome {
        Outcome::Proved {
            axioms,
            source_sha256,
        } => {
            json!({ "status": "proved", "axioms": axioms, "source_sha256": source_sha256 })
        }
        Outcome::Open { goals } => json!({ "status": "open", "goals": goals }),
        Outcome::Rejected { reason } => json!({ "status": "rejected", "reason": reason }),
    }
}

impl LeanTools {
    pub fn with_budget(budget: ProofBudget) -> Self {
        Self {
            budget,
            ..Self::default()
        }
    }

    /// Construct [`LeanTools`] pre-populated with any `theorem` declarations found in
    /// the given `.weyl` source text.
    pub fn from_weyl_source(src: &str) -> Self {
        let mut tools = Self::default();
        tools.load_weyl_source(src);
        tools
    }

    /// Register a single parsed theorem declaration from a `.weyl` file.
    pub fn register_theorem(&mut self, theorem: weyl_lean::ir::Theorem) {
        self.file_theorems.insert(theorem.name.clone(), theorem);
    }

    /// Extract and parse every `theorem ...` block from a `.weyl` source string.
    /// Returns the number of theorems loaded.
    pub fn load_weyl_source(&mut self, src: &str) -> usize {
        let mut loaded = 0usize;
        let lines: Vec<&str> = src.lines().collect();
        let mut i = 0;
        while i < lines.len() {
            let trimmed = lines[i].trim_start();
            if trimmed.starts_with("theorem ") {
                let start = i;
                i += 1;
                while i < lines.len() {
                    let next = lines[i];
                    if !next.trim().is_empty() && !next.starts_with(' ') && !next.starts_with('\t')
                    {
                        break;
                    }
                    i += 1;
                }
                let block = lines[start..i].join("\n");
                if let Ok(thm) = weyl_lean::parse::parse_theorem(&block, "weyl_theorem") {
                    self.register_theorem(thm);
                    loaded += 1;
                }
            } else {
                i += 1;
            }
        }
        loaded
    }

    /// Look up a theorem by name: checks the current `.weyl` file first, then the built-in library.
    pub fn lookup_theorem(&self, name: &str) -> Option<weyl_lean::ir::Theorem> {
        self.file_theorems
            .get(name)
            .cloned()
            .or_else(|| library::find(name))
    }

    fn session(&mut self, args: &Value) -> Result<&mut Sandbox, String> {
        if let Some(src) = args.get("source").and_then(Value::as_str) {
            self.load_weyl_source(src);
        } else if let Some(path) = args.get("file").and_then(Value::as_str) {
            let src = std::fs::read_to_string(path)
                .map_err(|e| format!("failed to read `{path}`: {e}"))?;
            self.load_weyl_source(&src);
        }
        let name = |key: &str| {
            args.get(key)
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| format!("missing string argument `{key}`"))
        };
        let key = (name("theorem")?, name("claim")?);
        if !self.sessions.contains_key(&key) {
            let theorem = self
                .lookup_theorem(&key.0)
                .ok_or_else(|| format!("no theorem named `{}`", key.0))?;
            let claim = theorem
                .claims
                .iter()
                .find(|c| c.name == key.1)
                .ok_or_else(|| format!("theorem `{}` has no claim `{}`", key.0, key.1))?;
            // Falsify first: no proof search on a refuted statement.
            if let Some(counterexample) = falsify(&theorem)?.counterexample {
                return Err(format!("refuted before any proof search: {counterexample}"));
            }
            let project = self
                .project
                .get_or_insert_with(LeanProject::discover)
                .clone();
            if let Some(reason) = project.unavailable() {
                return Err(format!("Lean is not available: {reason}"));
            }
            let statement = translate::translate_claim(&theorem, claim)?.statement;
            self.sessions.insert(
                key.clone(),
                Sandbox::new(&project, &theorem.name, statement, self.budget),
            );
        }
        Ok(self.sessions.get_mut(&key).expect("inserted above"))
    }

    /// Answer one of [`LEAN_TOOLS`].
    pub fn call(&mut self, tool: &str, args: &Value) -> Result<Value, String> {
        let text = |key: &str| {
            args.get(key)
                .and_then(Value::as_str)
                .ok_or_else(|| format!("missing string argument `{key}`"))
        };
        let sandbox = self.session(args)?;
        let mut doc = match tool {
            "lean_goal_state" => state_json(&sandbox.goal_state()?),
            "lean_apply_tactic" => state_json(&sandbox.apply_tactic(text("tactic")?)?),
            "lean_search_lemma" => {
                let limit = args
                    .get("limit")
                    .and_then(Value::as_u64)
                    .unwrap_or(20)
                    .min(100) as usize;
                json!({ "lemmas": sandbox.search_lemma(text("query")?, limit)? })
            }
            "lean_check" => outcome_json(&sandbox.check()?),
            other => return Err(format!("no tool named `{other}`")),
        };
        doc["statement"] = json!(sandbox.statement().signature());
        doc["tactics"] = json!(sandbox.tactics());
        doc["budget_exhausted"] = json!(sandbox.exhausted());
        Ok(doc)
    }

    /// The log of a session, one JSON document per line.
    pub fn log(&self, theorem: &str, claim: &str) -> Option<String> {
        self.sessions
            .get(&(theorem.to_string(), claim.to_string()))
            .map(|s| s.log().to_jsonl())
    }
}

/// Descriptors of the four tools, for `tools/list`.
pub fn tool_descriptors() -> Vec<Value> {
    let target = |extra: Value| {
        let mut properties = json!({
            "theorem": { "type": "string", "description": "A theorem name." },
            "claim": { "type": "string", "description": "One of its claims." }
        });
        let mut required = vec![json!("theorem"), json!("claim")];
        if let Some(map) = extra.as_object() {
            for (k, v) in map {
                properties[k] = v.clone();
                if k != "limit" {
                    required.push(json!(k));
                }
            }
        }
        json!({ "type": "object", "properties": properties, "required": required })
    };
    let tool = |name: &str, description: &str, schema: Value| json!({ "name": name, "description": description, "inputSchema": schema });
    vec![
        tool(
            "lean_goal_state",
            "Read the goals that remain for a claim after the tactics accepted so far.",
            target(json!({})),
        ),
        tool(
            "lean_apply_tactic",
            "Try one more tactic. It is kept only if Lean accepts it; `sorry`, `native_decide` and new axioms are refused.",
            target(json!({ "tactic": { "type": "string" } })),
        ),
        tool(
            "lean_search_lemma",
            "Search the library for constants whose name contains every word of the query; returns names with types.",
            target(json!({ "query": { "type": "string" }, "limit": { "type": "integer" } })),
        ),
        tool(
            "lean_check",
            "Ask for the verdict: Lean re-checks the whole proof in a fresh process and its axioms are audited. Only `proved` makes the claim a theorem.",
            target(json!({})),
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_theorems_from_weyl_source_before_builtin_library() {
        let src = r#"
model demo
theorem custom_s4:
  for all G : finite group
  claim for all g, h ∈ G: S[S[S[S[F[g, h]]]]] = F[g, h]
  by lean "proofs/CustomS4.lean"
"#;
        let tools = LeanTools::from_weyl_source(src);
        let thm = tools
            .lookup_theorem("custom_s4")
            .expect("custom theorem from .weyl file should be found");
        assert_eq!(thm.name, "custom_s4");
        assert_eq!(
            thm.proof,
            weyl_lean::ir::ProofSource::LeanFile {
                path: "proofs/CustomS4.lean".to_string()
            }
        );
    }
}
