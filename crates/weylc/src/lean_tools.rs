//! The Lean proof-search tools of the sandbox protocol:
//! `lean_goal_state`, `lean_apply_tactic`, `lean_search_lemma` and `lean_check`, and the
//! check of a pCUT selection rule, `lean_selection_rule`.
//!
//! A proof session is opened on a claim of a theorem the first time a tool names it. The
//! `falsify` clause runs first: a refuted theorem gets no session. The caller can read
//! goals, try tactics and search the library; a claim counts as proved only when
//! `lean_check` says so, after Lean re-checked the whole file and its axioms.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::{Value, json};
use weyl_lean::eval::falsify;
use weyl_lean::ir::Theorem;
use weyl_lean::lean::LeanProject;
use weyl_lean::prove::{GoalState, Outcome, ProofBudget, Sandbox};
use weyl_lean::{library, translate};

pub const LEAN_TOOLS: [&str; 4] = [
    "lean_goal_state",
    "lean_apply_tactic",
    "lean_search_lemma",
    "lean_check",
];

/// The tool that has Lean check the selection rule of a pCUT expansion.
pub const SELECTION_RULE_TOOL: &str = "lean_selection_rule";

/// Have Lean check the selection rule of the pCUT expansion `name` of a program, or of
/// its first pCUT expansion: on the strip the rule is read off, every perturbation word,
/// in every variable of the expansion's truncations, splits into parts of definite energy
/// transfer with respect to `H₀`, and the transfers cover the `ΔQ` the coefficient tables
/// are built for. Positive-integer parameters that
/// the expansion does not fix stay symbolic in the Lean statements: the weights of `H₀`
/// are affine in them, and the decomposition is proved for every value. Every change of
/// `H₀` a perturbation operator of the strip causes, `a + Σ_i b_i·parameter_i`
/// (`energy_changes`, as lists `[a, b_1, …]`), must then be twice a transfer as a function
/// of the parameters.
pub fn selection_rule(
    project: &LeanProject,
    hir: &weyl_hir::HirModule,
    primary: &weyl_hir::SirModel,
    name: Option<&str>,
) -> Result<Value, String> {
    let mut expansions = hir.items.iter().filter_map(|(_, item)| match item {
        weyl_hir::Item::Expand(e) => Some(e),
        _ => None,
    });
    let first = expansions.next();
    let is_pcut = |e: &&weyl_hir::hir::ExpandDecl| {
        e.method == weyl_hir::hir::ExpansionMethod::Pcut && name.is_none_or(|n| e.name == n)
    };
    let expansion = first
        .filter(is_pcut)
        .or_else(|| expansions.find(is_pcut))
        .ok_or_else(|| match name {
            Some(n) => format!("no pCUT expansion named `{n}`"),
            None => "the program has no pCUT expansion".to_string(),
        })?;
    let model = if first.is_some_and(|e| e.name == expansion.name) {
        primary.clone()
    } else {
        weyl_hir::lower_sir_for_expand(hir, &expansion.name)
    };
    let model = weyl_egraph::physical_model(model);
    let mut vars = expansion.primary_trunc.vars.vars.clone();
    for var in expansion.alt_trunc.iter().flat_map(|t| &t.vars.vars) {
        if !vars.contains(var) {
            vars.push(var.clone());
        }
    }
    let mut zeroed = Vec::new();
    let mut integers = Vec::new();
    for (_, item) in hir.items.iter() {
        let weyl_hir::Item::Given(g) = item else {
            continue;
        };
        match g.identity {
            weyl_hir::hir::GivenIdentity::SmallParameter(_) => {
                zeroed.extend(g.names.iter().filter(|n| !vars.contains(n)).cloned());
            }
            weyl_hir::hir::GivenIdentity::PositiveInteger => {
                integers.extend(g.names.iter().cloned());
            }
            _ => {}
        }
    }
    let roles = weyl_series::cluster::ParamRoles {
        zeroed,
        vars,
        integers,
        fixed: (!expansion.integers.is_empty()).then(|| expansion.integers.clone()),
    };
    let (strip, weights) = weyl_series::cluster::selection_weights(&model, &hir.lattice, &roles)
        .map_err(|e| e.to_string())?;
    let parameters: &[smol_str::SmolStr] = if roles.fixed.is_some() {
        &[]
    } else {
        &roles.integers
    };
    let affine: Vec<(i64, Vec<i64>)> = weights
        .into_iter()
        .map(|w| (w.constant, w.linear))
        .collect();
    let delta_q = weyl_series::cluster::delta_q_values(&model, &hir.lattice, &roles)
        .map_err(|e| e.to_string())?;
    let epsilon_0 = weyl_series::cluster::energy_quantum(&model, &hir.lattice, &roles)
        .map_err(|e| e.to_string())?;

    let mut words = std::collections::BTreeSet::new();
    let mut instances = Vec::new();
    let mut transfers = std::collections::BTreeSet::new();
    for op in &strip.v {
        if !words.insert(op.word.clone()) {
            continue;
        }
        let mut instance =
            weyl_lean::stabilizer::SelectionRuleInstance::new(strip.n_qubits, &strip.h0, &op.word)?;
        if !parameters.is_empty() {
            instance = instance.with_affine_weights(affine.clone())?;
        }
        transfers.extend(instance.transfers());
        instances.push((format!("selection_rule_{}", instances.len()), instance));
    }
    let uncovered: Vec<i32> = delta_q
        .iter()
        .copied()
        .filter(|&q| !transfers.contains(&(i128::from(q) * i128::from(epsilon_0) / 2)))
        .collect();
    if epsilon_0 % 2 != 0 || !uncovered.is_empty() {
        return Err(format!(
            "the transfers of the strip do not cover ΔQ ∈ {uncovered:?} at ε₀ = {epsilon_0}"
        ));
    }
    let family = if parameters.is_empty() {
        Value::Null
    } else {
        let changes = weyl_series::cluster::affine_energy_changes(&model, &hir.lattice, &roles)
            .map_err(|e| e.to_string())?;
        let affine_transfers: std::collections::BTreeSet<(i128, Vec<i128>)> = instances
            .iter()
            .flat_map(|(_, instance)| instance.affine_transfers())
            .collect();
        let half = |v: i64| (v % 2 == 0).then(|| i128::from(v / 2));
        if let Some(missing) = changes.iter().find(|change| {
            let halved = half(change.constant).zip(
                change
                    .linear
                    .iter()
                    .map(|&b| half(b))
                    .collect::<Option<Vec<_>>>(),
            );
            !halved.is_some_and(|form| affine_transfers.contains(&form))
        }) {
            let written = parameters
                .iter()
                .zip(&missing.linear)
                .map(|(p, b)| format!(" + {b}·{p}"))
                .collect::<String>();
            return Err(format!(
                "the transfers of the strip do not cover the energy change {}{written}",
                missing.constant
            ));
        }
        json!(
            changes
                .iter()
                .map(|change| {
                    std::iter::once(change.constant)
                        .chain(change.linear.iter().copied())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        )
    };
    if let Some(reason) = project.unavailable() {
        return Err(format!("Lean is not available: {reason}"));
    }
    let source = weyl_lean::stabilizer::lean_file(&instances);
    let mut doc = match weyl_lean::stabilizer::check_all(project, &instances) {
        Ok(()) => json!({ "status": "proved" }),
        Err(reason) => json!({ "status": "rejected", "reason": reason }),
    };
    doc["expansion"] = json!(expansion.name);
    doc["theorem"] = json!("WeylLib.SchriefferWolff.exists_hasEnergyTransfer_hermitianPauli");
    doc["n_qubits"] = json!(strip.n_qubits);
    doc["h0_terms"] = json!(strip.h0.len());
    doc["instances"] = json!(instances.len());
    doc["variables"] = json!(roles.vars);
    doc["for_every_value_of"] = json!(parameters);
    doc["energy_changes"] = family;
    doc["delta_q_at"] = json!(
        parameters
            .iter()
            .map(|p| (p.to_string(), 1))
            .collect::<BTreeMap<String, i64>>()
    );
    doc["delta_q"] = json!(delta_q);
    doc["epsilon_0"] = json!(epsilon_0);
    doc["transfers"] = json!(transfers.iter().map(|t| t.to_string()).collect::<Vec<_>>());
    doc["source_sha256"] = json!(weyl_syntax::sha256_hex(source.as_bytes()));
    Ok(doc)
}

/// The open proof sessions of an MCP session.
#[derive(Clone, Default)]
pub struct LeanTools {
    project: Option<LeanProject>,
    sessions: BTreeMap<(String, String), Arc<Sandbox>>,
    /// Theorems declared in the current `.weyl` file (checked before the built-in library).
    file_theorems: BTreeMap<String, Result<Theorem, String>>,
    load_error: Option<String>,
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
    /// Construct [`LeanTools`] pre-populated with any `theorem` declarations found in
    /// the given `.weyl` source text.
    pub fn from_weyl_source(src: &str) -> Self {
        let mut tools = Self::default();
        tools.load_weyl_source(src);
        tools
    }

    /// Register a single parsed theorem declaration from a `.weyl` file.
    pub fn register_theorem(&mut self, theorem: Theorem) {
        let name = theorem.name.clone();
        let entry = Ok(theorem);
        if self.file_theorems.get(&name) != Some(&entry) {
            self.sessions.retain(|(t, _), _| t != &name);
        }
        self.file_theorems.insert(name, entry);
        self.load_error = None;
    }

    fn failed_load(&mut self, reason: String) {
        self.sessions.clear();
        self.file_theorems.clear();
        self.load_error = Some(reason);
    }

    /// Replace the current source, keeping proof state only for unchanged declarations.
    /// Invalid local declarations still shadow library entries. Return the number
    /// of ribbon theorems loaded. Tool calls report any errors for their target.
    pub fn load_weyl_source(&mut self, src: &str) -> usize {
        let file = weyl_syntax::FileId(0);
        let parsed = weyl_syntax::parse(src, file);
        let declarations = weyl_hir::elaborate::declarations(&parsed.syntax(), file);
        if let Some(error) = parsed
            .diagnostics
            .iter()
            .chain(&declarations.diagnostics)
            .find(|d| d.is_error())
        {
            self.failed_load(format!("cannot load theorem source: {}", error.message));
            return 0;
        }
        let mut next = BTreeMap::new();
        for (item, _) in declarations.module.statements() {
            let weyl_hir::Item::Theorem(decl) = item else {
                continue;
            };
            let name = decl.name.as_deref().unwrap_or("weyl_theorem");
            let lowered = crate::exact::lower::theorem(decl, name, |param| {
                crate::exact::theorem_parameter(&declarations.module, param)
            })
            .map_err(|e| format!("cannot load theorem `{name}`: {e}"));
            if next.insert(name.to_owned(), lowered).is_some() {
                next.insert(name.to_owned(), Err(format!("duplicate theorem `{name}`")));
            }
        }
        // Compare the entire IR, including hypotheses, parameter kinds and falsification
        // instances. A claim number alone survives edits to its mathematical meaning.
        self.sessions
            .retain(|(name, _), _| self.file_theorems.get(name) == next.get(name));
        self.file_theorems = next;
        self.load_error = None;
        self.file_theorems.values().filter(|t| t.is_ok()).count()
    }

    fn resolve_theorem(&self, name: &str) -> Result<Theorem, String> {
        if let Some(error) = &self.load_error {
            return Err(error.clone());
        }
        if let Some(local) = self.file_theorems.get(name) {
            return local.clone();
        }
        library::find(name).ok_or_else(|| format!("no theorem named `{name}`"))
    }

    /// Look up a theorem by name: checks the current `.weyl` file first, then the built-in library.
    pub fn lookup_theorem(&self, name: &str) -> Option<Theorem> {
        self.resolve_theorem(name).ok()
    }

    fn session(&mut self, args: &Value) -> Result<&mut Sandbox, String> {
        if args.get("file").is_some() {
            return Err("Lean tools do not read host files; supply Weyl text in `source`".into());
        }
        if let Some(source) = args.get("source") {
            self.load_weyl_source(source.as_str().ok_or("expected a string `source`")?);
        }
        let name = |key: &str| {
            args.get(key)
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| format!("missing string argument `{key}`"))
        };
        let key = (name("theorem")?, name("claim")?);
        if !self.sessions.contains_key(&key) {
            let theorem = self.resolve_theorem(&key.0)?;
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
                Arc::new(Sandbox::new(
                    &project,
                    &theorem.name,
                    statement,
                    self.budget,
                )),
            );
        }
        Ok(Arc::make_mut(
            self.sessions.get_mut(&key).expect("inserted above"),
        ))
    }

    /// Answer one of [`LEAN_TOOLS`].
    pub fn call(&mut self, tool: &str, args: &Value) -> Result<Value, String> {
        let (result, next) = self.prepare_call(tool, args)?;
        *self = next;
        Ok(result)
    }

    /// Stage the source and proof state until the caller has recorded the action.
    pub(crate) fn prepare_call(&self, tool: &str, args: &Value) -> Result<(Value, Self), String> {
        let mut next = self.clone();
        let text = |key: &str| {
            args.get(key)
                .and_then(Value::as_str)
                .ok_or_else(|| format!("missing string argument `{key}`"))
        };
        let sandbox = next.session(args)?;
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
        Ok((doc, next))
    }

    /// The log of a session, one JSON document per line.
    pub fn log(&self, theorem: &str, claim: &str) -> Option<String> {
        self.sessions
            .get(&(theorem.to_string(), claim.to_string()))
            .map(|s| s.log().to_jsonl())
    }
}

/// Descriptors of the tools, for `tools/list`.
pub fn tool_descriptors() -> Vec<Value> {
    let target = |extra: Value| {
        let mut properties = json!({
            "theorem": { "type": "string", "description": "A theorem name." },
            "claim": { "type": "string", "description": "One of its claims." },
            "source": { "type": "string", "description": "Replace the current theorem source with this Weyl text on success." }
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
        tool(
            SELECTION_RULE_TOOL,
            "Have Lean check the selection rule of a pCUT expansion: every perturbation word of the strip splits into parts of definite energy transfer with respect to H₀, and the transfers cover the ΔQ of the coefficient tables.",
            json!({
                "type": "object",
                "properties": {
                    "expansion": { "type": "string", "description": "Default: the first pCUT expansion." }
                }
            }),
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    const CUSTOM: &str = r#"
model demo
theorem custom_s4:
  for all G : finite group
  claim for all g, h ∈ G: S[S[S[S[F[g, h]]]]] = F[g, h]
  by lean "proofs/CustomS4.lean"
"#;

    #[test]
    fn loads_theorems_from_weyl_source_before_builtin_library() {
        let tools = LeanTools::from_weyl_source(CUSTOM);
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

    // Seed the real sandbox without requiring Lean to be installed.
    fn with_session() -> LeanTools {
        let mut tools = LeanTools::from_weyl_source(CUSTOM);
        let theorem = tools.lookup_theorem("custom_s4").unwrap();
        let claim = &theorem.claims[0];
        let statement = translate::translate_claim(&theorem, claim)
            .unwrap()
            .statement;
        let sandbox = Sandbox::new(
            &LeanProject::discover(),
            &theorem.name,
            statement,
            tools.budget,
        );
        tools
            .sessions
            .insert((theorem.name, claim.name.clone()), Arc::new(sandbox));
        tools
    }

    #[test]
    fn proof_session_is_bound_to_the_complete_theorem() {
        let mut tools = with_session();
        assert_eq!(tools.load_weyl_source(&format!("\n{CUSTOM}")), 1);
        assert!(tools.log("custom_s4", "claim1").is_some());
        assert_eq!(
            tools.load_weyl_source(&CUSTOM.replace("= F[g, h]", "= F[h, g]")),
            1
        );
        assert!(tools.log("custom_s4", "claim1").is_none());

        let mut tools = with_session();
        let mut theorem = tools.lookup_theorem("custom_s4").unwrap();
        tools.register_theorem(theorem.clone());
        assert!(tools.log("custom_s4", "claim1").is_some());
        theorem.falsify.push("S₃".into());
        tools.register_theorem(theorem);
        assert!(tools.log("custom_s4", "claim1").is_none());
    }

    #[test]
    fn implicit_parameter_kinds_follow_the_current_source() {
        let source = "given G : finite group
given K : subgroup of G
theorem scoped:
  for all G, K : A[K] = A[K]
";
        let mut tools = LeanTools::from_weyl_source(source);
        let theorem = tools.resolve_theorem("scoped").unwrap();
        assert_eq!(
            theorem.params[1].kind,
            weyl_lean::ir::Kind::SubgroupOf("G".into())
        );
        tools.load_weyl_source(&source.replace("subgroup of G", "finite group"));
        assert!(tools.resolve_theorem("scoped").is_err());
    }

    #[test]
    fn editing_a_claim_reruns_falsification_before_lean_check() {
        let mut tools = with_session();
        let args = json!({
            "theorem": "custom_s4",
            "claim": "claim1",
            "source": "model demo
theorem custom_s4:
  for all G : finite group
  claim for all g, h ∈ G: F[g, h] = F[h, g]
  prove automatically within 2 h
  falsify on G ∈ {S₃}
",
        });
        let error = tools.call("lean_check", &args).unwrap_err();
        assert!(error.contains("refuted before any proof search"), "{error}");
        assert!(tools.log("custom_s4", "claim1").is_some());
        assert!(
            tools
                .lookup_theorem("custom_s4")
                .unwrap()
                .falsify
                .is_empty()
        );
    }

    #[test]
    fn refused_source_changes_preserve_the_previous_session() {
        for input in [
            json!({"source": "model empty"}),
            json!({"source": CUSTOM.replace("= F[g, h]", "= F[unbound, g]")}),
            json!({"file": ""}),
            json!({"source": 42}),
        ] {
            let mut tools = with_session();
            let target = json!({"theorem": "custom_s4", "claim": "claim1"});
            let mut args = target.clone();
            args.as_object_mut()
                .unwrap()
                .extend(input.as_object().unwrap().clone());
            let before = tools.log("custom_s4", "claim1").unwrap();
            let theorem = tools.lookup_theorem("custom_s4").unwrap();
            assert!(tools.call("lean_check", &args).is_err());
            assert_eq!(tools.log("custom_s4", "claim1"), Some(before));
            assert_eq!(tools.lookup_theorem("custom_s4"), Some(theorem));
        }
    }
}
