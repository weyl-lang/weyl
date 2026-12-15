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
        s.call_tool("weyl.rewrite.propose",&json!({"schema":"weyl.action","kind":"rewrite.propose","graph":graph,"budget":{},"candidate":{"rule":rule}})).unwrap()["result"].clone()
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
