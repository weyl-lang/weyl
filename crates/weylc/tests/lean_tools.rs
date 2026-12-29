//! The Lean proof-search tools through the MCP session.

use serde_json::json;
use weyl_mcp::SessionBudget;
use weylc::lean_tools::LEAN_TOOLS;
use weylc::mcp::{McpSession, handle_request, tool_descriptors};

const TORIC: &str = include_str!("../../../examples/toric_boundary.weyl");

fn session() -> McpSession {
    McpSession::new("toric_boundary.weyl", TORIC, SessionBudget::default()).unwrap()
}

fn lean_available() -> bool {
    match weyl_lean::lean::LeanProject::discover().unavailable() {
        None => true,
        Some(reason) => {
            eprintln!("skipped: {reason}");
            false
        }
    }
}

#[test]
fn the_four_tools_are_listed_with_schemas() {
    let tools = tool_descriptors();
    for name in LEAN_TOOLS {
        let tool = tools
            .iter()
            .find(|t| t["name"] == name)
            .unwrap_or_else(|| panic!("{name} is not listed"));
        assert!(tool["inputSchema"]["properties"].get("file").is_none());
        let required = tool["inputSchema"]["required"].as_array().unwrap();
        assert!(
            required.contains(&json!("theorem")) && required.contains(&json!("claim")),
            "{name}"
        );
    }
    let tactic = tools
        .iter()
        .find(|t| t["name"] == "lean_apply_tactic")
        .unwrap();
    assert!(
        tactic["inputSchema"]["required"]
            .as_array()
            .unwrap()
            .contains(&json!("tactic"))
    );
}

#[test]
fn lean_tools_reject_host_paths_without_recording_an_action() {
    let mut s = session();
    for tool in LEAN_TOOLS
        .into_iter()
        .chain([weylc::lean_tools::SELECTION_RULE_TOOL])
    {
        let args = json!({"file":"model.weyl", "theorem":"custom", "claim":"claim1"});
        let error = s.call_tool(tool, &args).unwrap_err();
        assert!(error.contains("do not read host files"), "{tool}: {error}");
    }
    assert!(s.runs().is_empty());
}

#[test]
fn refused_lean_source_is_invisible_to_the_next_action() {
    let mut s = session();
    let mut args = json!({
        "theorem": "temporary",
        "claim": "claim1",
        "source": "model demo
theorem temporary:
  for all G : finite group
  claim for all g, h ∈ G: F[g, h] = F[h, g]
  prove automatically within 2 h
  falsify on G ∈ {S₃}
"
    });
    let error = s.call_tool("lean_check", &args).unwrap_err();
    assert!(error.contains("refuted before any proof search"), "{error}");
    args.as_object_mut().unwrap().remove("source");
    let error = s.call_tool("lean_check", &args).unwrap_err();
    assert!(error.contains("no theorem named"), "{error}");
    assert!(s.runs().is_empty());
}

#[test]
fn malformed_and_refuted_requests_are_refused_without_lean() {
    let mut s = session();
    let target = json!({ "theorem": "modular_relations", "claim": "st_cubed" });
    assert!(
        s.call_tool("lean_goal_state", &json!({}))
            .unwrap_err()
            .contains("missing string argument `theorem`")
    );
    assert!(
        s.call_tool(
            "lean_goal_state",
            &json!({ "theorem": "nope", "claim": "x" })
        )
        .unwrap_err()
        .contains("no theorem named")
    );
    assert!(
        s.call_tool(
            "lean_goal_state",
            &json!({ "theorem": "modular_relations", "claim": "nope" })
        )
        .unwrap_err()
        .contains("has no claim")
    );
    // A statement with a counterexample gets no proof session at all.
    let refuted = json!({ "theorem": "modular_relations_everywhere", "claim": "st_cubed" });
    let err = s.call_tool("lean_goal_state", &refuted).unwrap_err();
    assert!(
        err.contains("refuted before any proof search") && err.contains("S₃"),
        "{err}"
    );
    let _ = target;
}

#[test]
fn editing_a_proved_claim_in_the_same_session_cannot_reuse_the_proof() {
    if !lean_available() {
        return;
    }
    let mut s = session();
    let source = "model demo
theorem edited:
  for all G : finite group
  claim for all g, h ∈ G: F[g, h] = F[g, h]
  prove automatically within 2 h
  falsify on G ∈ {S₃}
";
    let mut args = json!({"theorem":"edited", "claim":"claim1", "source":source, "tactic":"rfl"});
    let applied = s.call_tool("lean_apply_tactic", &args).unwrap();
    assert_eq!(applied["status"], "closed", "{applied}");
    args.as_object_mut().unwrap().remove("tactic");
    let checked = s.call_tool("lean_check", &args).unwrap();
    assert_eq!(checked["status"], "proved", "{checked}");
    args["source"] = json!(source.replace("= F[g, h]", "= F[h, g]"));
    let error = s.call_tool("lean_check", &args).unwrap_err();
    assert!(error.contains("refuted before any proof search"), "{error}");
}

#[test]
fn a_proof_is_found_through_the_tools_and_only_check_makes_it_a_theorem() {
    if !lean_available() {
        return;
    }
    let mut s = session();
    let target = |extra: serde_json::Value| {
        let mut args = json!({ "theorem": "modular_relations", "claim": "st_cubed" });
        for (k, v) in extra.as_object().unwrap() {
            args[k] = v.clone();
        }
        args
    };
    let state = s.call_tool("lean_goal_state", &target(json!({}))).unwrap();
    assert_eq!(state["status"], "open");
    assert!(
        state["goals"]
            .as_str()
            .unwrap()
            .contains("hyp0 : g * h = h * g")
    );
    assert!(
        state["statement"]
            .as_str()
            .unwrap()
            .starts_with("theorem modular_relations_st_cubed")
    );

    // Cheating is refused and leaves no trace in the proof.
    let cheat = s
        .call_tool("lean_apply_tactic", &target(json!({ "tactic": "sorry" })))
        .unwrap();
    assert_eq!(cheat["status"], "error");
    assert_eq!(cheat["tactics"], json!([]));
    // Nothing proved yet.
    assert_eq!(
        s.call_tool("lean_check", &target(json!({}))).unwrap()["status"],
        "open"
    );

    let hits = s
        .call_tool(
            "lean_search_lemma",
            &target(json!({ "query": "label_ST_cubed", "limit": 5 })),
        )
        .unwrap();
    let lemmas = hits["lemmas"].as_array().unwrap();
    assert!(
        lemmas
            .iter()
            .any(|l| l.as_str().unwrap().starts_with("WeylLib.label_ST_cubed :")),
        "{lemmas:?}"
    );

    let applied = s
        .call_tool(
            "lean_apply_tactic",
            &target(json!({ "tactic": "exact label_ST_cubed g h hyp0" })),
        )
        .unwrap();
    assert_eq!(applied["status"], "closed");
    let verdict = s.call_tool("lean_check", &target(json!({}))).unwrap();
    assert_eq!(verdict["status"], "proved");
    let axioms: Vec<&str> = verdict["axioms"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a.as_str().unwrap())
        .collect();
    assert!(
        axioms
            .iter()
            .all(|a| weyl_lean::lean::STANDARD_AXIOMS.contains(a)),
        "{axioms:?}"
    );

    // The same through JSON-RPC.
    let request = json!({
        "jsonrpc": "2.0", "id": 7, "method": "tools/call",
        "params": { "name": "lean_goal_state", "arguments": target(json!({})) }
    });
    let reply = handle_request(&mut s, &request).unwrap();
    assert_eq!(reply["id"], 7);
    assert!(reply["result"].to_string().contains("closed"), "{reply}");
}

#[test]
fn lean_checks_pauli_products_and_hadamard_duality() {
    if !lean_available() {
        return;
    }
    let mut s = session();
    let graph = s.graph_id().to_owned();
    let inspect = |s: &mut McpSession| {
        s.call_tool("weyl.graph.inspect", &json!({"templates":true}))
            .unwrap()
    };
    let source: weyl_egraph::SirModel =
        serde_json::from_value(inspect(&mut s)["sir"].clone()).unwrap();
    let submit = |s: &mut McpSession, rule| {
        s.call_tool("weyl.rewrite.propose",&json!({"schema":"weyl.action/v1","kind":"rewrite.propose","graph":graph,"budget":{},"candidate":{"rule":rule}})).unwrap()["result"].clone()
    };
    let t = source
        .terms
        .iter()
        .find(|t| !t.tags.is_unperturbed && !t.local.factors.is_empty())
        .unwrap();
    let mut replacement = t.clone();
    use weyl_canonical::PauliAxis::{X, Y};
    for axis in [X, Y, X, Y] {
        let mut f = t.local.factors[0].clone();
        f.axis = axis;
        replacement.local.factors.push(f);
    }
    let rule = json!({"name":"wrong-sign","lean":true,"pattern":[t],"replacement":[replacement]});
    let rejected = submit(&mut s, rule);
    assert_eq!(
        rejected["counterexample"]["kind"], "lean_proof",
        "{rejected}"
    );
    for (_, q) in &mut replacement.coeff.terms {
        *q = -q.clone();
    }
    let accepted = submit(
        &mut s,
        json!({"name":"dual","lean":true,"duality":"hadamard","pattern":[t],"replacement":[replacement]}),
    );
    assert_eq!(
        accepted["rules"],
        json!(["lean-pauli", "hadamard-duality"]),
        "{accepted}"
    );
    let state = inspect(&mut s);
    assert!(state["rule_library"].get("wrong-sign").is_none());
    let dual: weyl_egraph::SirModel = serde_json::from_value(state["sir"].clone()).unwrap();
    assert_eq!(dual.duality, Some(weyl_egraph::Duality::Hadamard));
    assert!(
        weyl_egraph::SirRewriter::new()
            .accept_candidate(&source, &dual)
            .is_ok()
    );
}

const ISING: &str = include_str!("../../../examples/ising_chain_pcut.weyl");

#[test]
fn the_selection_rule_tool_is_listed_and_refuses_programs_without_pcut() {
    let tools = tool_descriptors();
    assert!(
        tools
            .iter()
            .any(|t| t["name"] == weylc::lean_tools::SELECTION_RULE_TOOL)
    );
    let mut s = McpSession::new(
        "heisenberg_dimer_sw.weyl",
        include_str!("../../../examples/heisenberg_dimer_sw.weyl"),
        SessionBudget::default(),
    )
    .unwrap();
    let err = s.call_tool("lean_selection_rule", &json!({})).unwrap_err();
    assert!(err.contains("the program has no pCUT expansion"), "{err}");
    let mut s = McpSession::new("ising_chain_pcut.weyl", ISING, SessionBudget::default()).unwrap();
    let err = s
        .call_tool("lean_selection_rule", &json!({ "expansion": "nope" }))
        .unwrap_err();
    assert!(err.contains("no pCUT expansion named `nope`"), "{err}");
}

#[test]
fn lean_checks_the_selection_rule_of_the_ising_chain() {
    if !lean_available() {
        return;
    }
    let mut s = McpSession::new("ising_chain_pcut.weyl", ISING, SessionBudget::default()).unwrap();
    let doc = s.call_tool("lean_selection_rule", &json!({})).unwrap();
    assert_eq!(doc["status"], "proved", "{doc}");
    assert_eq!(doc["expansion"], "H_eff");
    assert_eq!(doc["delta_q"], json!([-2, 0, 2]));
    assert_eq!(doc["epsilon_0"], 2);
    assert_eq!(doc["transfers"], json!(["-2", "0", "2"]));
    assert_eq!(doc["instances"], 5);

    let log = s
        .call_tool("weyl.workspace", &json!({ "operation": "log" }))
        .unwrap();
    let (runs, evidence) =
        weylc::mcp::replay_evidence(log["jsonl"].as_str().unwrap().as_bytes(), None).unwrap();
    assert!(runs.iter().all(|r| r.matches));
    assert_eq!(evidence["runs"][0]["proof"]["result"], doc, "{evidence}");
}

#[test]
fn lean_checks_the_selection_rule_of_the_toric_boundary_for_every_coupling() {
    if !lean_available() {
        return;
    }
    let mut s = session();
    let doc = s.call_tool("lean_selection_rule", &json!({})).unwrap();
    assert_eq!(doc["status"], "proved", "{doc}");
    assert_eq!(doc["for_every_value_of"], json!(["J"]));
    assert_eq!(doc["n_qubits"], 40);
    assert_eq!(doc["variables"], json!(["x", "κ₁", "κ₂"]));
    assert_eq!(doc["instances"], 12);
    assert_eq!(doc["delta_q"], json!([-2, -1, 0, 1, 2]));
    let changes = doc["energy_changes"].as_array().unwrap();
    assert!(changes.contains(&json!([0, 2])), "{doc}");
}

#[test]
fn lean_checks_the_selection_rule_for_every_value_of_two_couplings() {
    if !lean_available() {
        return;
    }
    let source = TORIC
        .replace(
            "given  J  : positive integer",
            "given  J, K : positive integer",
        )
        .replace("− Σ_i P_i", "− K Σ_i P_i");
    assert_ne!(source, TORIC);
    let mut s = McpSession::new("toric_two.weyl", &source, SessionBudget::default()).unwrap();
    let doc = s.call_tool("lean_selection_rule", &json!({})).unwrap();
    assert_eq!(doc["status"], "proved", "{doc}");
    assert_eq!(doc["for_every_value_of"], json!(["J", "K"]));
    let changes = doc["energy_changes"].as_array().unwrap();
    assert!(changes.iter().all(|c| c.as_array().unwrap().len() == 3));
    assert!(changes.iter().all(|c| c[0] == 0), "{doc}");
    assert!(changes.contains(&json!([0, 2, 0])), "{doc}");
    assert!(changes.contains(&json!([0, 0, 4])), "{doc}");
}

#[test]
fn lean_elaborates_exact_model_data() {
    let project = weyl_lean::lean::LeanProject::discover();
    for file in [
        "fibonacci_string_net",
        "string_net_peps_mpo",
        "double_semion_czx",
        "quantum_double_boundary",
    ] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("../../examples/{file}.weyl"));
        let checked = weylc::CompileSession::from_file(&path).unwrap().check();
        let source = weylc::model_data::lean(&checked)
            .unwrap_or_else(|e| panic!("{file}: {e} {:?}", checked.diagnostics));
        let mut imports = std::collections::BTreeSet::new();
        for line in source.lines().filter(|s| s.starts_with("import ")) {
            assert!(imports.insert(line), "{file}: duplicate {line}");
        }
        match file {
            "string_net_peps_mpo" => {
                assert!(imports.contains("import WeylLib.RibbonCheck"));
                assert!(imports.contains("import WeylLib.Ribbon"));
                assert!(!imports.contains("import WeylLib.TwistedBoundaryTrace"));
            }
            "double_semion_czx" => {
                assert!(source.contains("def exponents"));
                assert!(imports.contains("import WeylLib.Ribbon"));
            }
            "quantum_double_boundary" => {
                assert!(imports.contains("import WeylLib.GaugeCylinder"));
                assert!(source.contains("namespace GaugeProof"));
                assert!(source.contains("def statement"));
                assert!(source.contains("open WeylLib"));
            }
            "fibonacci_string_net" => assert!(source.contains("def dimensions")),
            _ => unreachable!(),
        }
        if lean_available() {
            let out = project.run(&source).unwrap();
            assert!(out.success, "{file}: {:?}", out.first_error());
        }
    }
}

#[test]
fn core_export_keeps_each_proof_in_its_own_namespace() {
    let source = format!(
        "{}\n{}",
        include_str!("../../../examples/core_fibonacci_derivation.weyl"),
        "theory Bulk { carrier drinfeld(Z2) obj 1, e, m, f }
         theory Boundary { obj 1, g }
         transform Electric : Bulk -> Boundary := condense { 1, e }
         transform EM : Bulk -> Bulk := dual"
    );
    let checked = weylc::CompileSession::from_source("mixed.weyl", source).check();
    let file = weylc::model_data::lean(&checked)
        .unwrap_or_else(|e| panic!("{e}: {:?}", checked.diagnostics));
    assert_eq!(file.matches("theorem WeylCore.Audit.derive").count(), 4);
    assert!(file.contains("theorem cyclicDouble"));
    assert!(file.contains("theorem transportAlgebras"));
    assert!(file.contains("Plane.splits"));
    if lean_available() {
        let output = weyl_lean::lean::LeanProject::discover().run(&file).unwrap();
        assert!(output.success, "{:?}", output.first_error());
        for i in 0..4 {
            assert!(
                output
                    .axioms_of(&format!("WeylModel.Trace{i}.WeylCore.Audit.derive0"))
                    .is_some()
            );
        }
    }
}
