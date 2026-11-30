//! The LLM sandbox: tool surface, validation, budget, rewrite gate, and
//! byte-identical replay.

use std::io::Write;
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use weyl_mcp::SessionBudget;
use weylc::mcp::{McpSession, handle_request, replay, serve, tool_descriptors};

const TORIC: &str = include_str!("../../../examples/toric_boundary.weyl");

/// A log sink the test can read back.
#[derive(Clone, Default)]
struct Shared(Arc<Mutex<Vec<u8>>>);

impl Write for Shared {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn session() -> McpSession {
    McpSession::new("toric_boundary.weyl", TORIC, SessionBudget::default()).unwrap()
}

/// A quick schedule: Stage A to order 4, Stage B to total order 2, ED on a ring of 4.
fn quick_plan(graph: &str) -> Value {
    json!({
        "schema": "weyl.action",
        "kind": "schedule.submit",
        "graph": graph,
        "plan": [
            { "node": "cluster.eval", "params": { "order": 4, "alt_order": 2 } },
            { "node": "oracle.ed", "params": { "size_l": 4 } }
        ],
        "rationale": "smoke run",
        "budget": { "wall_minutes": 5 }
    })
}

fn call(session: &mut McpSession, id: u32, name: &str, args: Value) -> Value {
    let request = json!({
        "jsonrpc": "2.0", "id": id, "method": "tools/call",
        "params": { "name": name, "arguments": args }
    });
    handle_request(session, &request).expect("a request gets a reply")["result"].clone()
}

#[test]
fn the_tool_surface_is_the_listed_tools_and_none_writes_coefficients() {
    // The seven sandbox tools, then the four proof-search tools.
    let names: Vec<String> = tool_descriptors()
        .iter()
        .map(|t| t["name"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(
        names,
        [
            "weyl.graph.inspect",
            "weyl.ir.stats",
            "weyl.passes.list",
            "weyl.schedule.submit",
            "weyl.run.telemetry",
            "weyl.rewrite.propose",
            "weyl.budget.status",
            "lean_goal_state",
            "lean_apply_tactic",
            "lean_search_lemma",
            "lean_check",
        ]
    );
    for t in tool_descriptors() {
        assert_eq!(t["inputSchema"]["type"], "object", "{}", t["name"]);
    }
    let mut s = session();
    assert!(s.call_tool("weyl.kir.write", &json!({})).is_err());
    assert!(s.call_tool("weyl.coeff.set", &json!({})).is_err());
}

#[test]
fn stdio_transport_speaks_json_rpc() {
    let mut s = session();
    let input = [
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": { "protocolVersion": "2025-06-18", "capabilities": {},
                            "clientInfo": { "name": "test", "version": "0" } } }),
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
        json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": { "name": "weyl.passes.list", "arguments": {} } }),
        json!({ "jsonrpc": "2.0", "id": 4, "method": "no/such" }),
    ]
    .iter()
    .map(|v| format!("{v}\n"))
    .collect::<String>()
        + "not json\n";
    let mut out = Vec::new();
    serve(&mut s, input.as_bytes(), &mut out).unwrap();
    let replies: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    // The notification gets no reply.
    assert_eq!(replies.len(), 5);
    assert_eq!(replies[0]["result"]["serverInfo"]["name"], "weylc");
    assert_eq!(replies[0]["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(replies[1]["result"]["tools"].as_array().unwrap().len(), 11);
    let passes = &replies[2]["result"]["structuredContent"];
    let names: Vec<&str> = passes
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["name"].as_str().unwrap())
        .collect();
    assert!(
        names.contains(&"cluster.eval") && names.contains(&"oracle.ed"),
        "{names:?}"
    );
    assert!(passes[0]["params_schema"]["properties"].is_object());
    assert_eq!(replies[3]["error"]["code"], -32601);
    assert_eq!(replies[4]["error"]["code"], -32700);
}

#[test]
fn invalid_actions_are_refused_before_anything_runs() {
    let mut s = session();
    let graph = s.graph_id().to_string();
    let refused = |s: &mut McpSession, action: Value| -> String {
        let reply = call(s, 1, "weyl.schedule.submit", action);
        assert_eq!(reply["isError"], true, "{reply}");
        reply["content"][0]["text"].as_str().unwrap().to_string()
    };
    let with = |patch: &dyn Fn(&mut Value)| {
        let mut a = quick_plan(&graph);
        patch(&mut a);
        a
    };

    assert!(refused(&mut s, with(&|a| a["schema"] = json!("weyl.unknown"))).contains("schema"));
    assert!(refused(&mut s, with(&|a| a["graph"] = json!("other@000000"))).contains("graph"));
    assert!(
        refused(&mut s, with(&|a| a["plan"][0]["node"] = json!("kir.patch"))).contains("no pass")
    );
    assert!(
        refused(
            &mut s,
            with(&|a| a["plan"][0]["params"] = json!({ "coefficient": 1 }))
        )
        .contains("no parameter `coefficient`")
    );
    assert!(
        refused(
            &mut s,
            with(&|a| a["plan"][0]["params"] = json!({ "order": "twelve" }))
        )
        .contains("parameters of `cluster.eval`")
    );
    assert!(refused(&mut s, with(&|a| a["plan"] = json!([]))).contains("at least one"));
    assert!(
        refused(
            &mut s,
            with(&|a| a["budget"] = json!({ "wall_minutes": 10_000 }))
        )
        .contains("wall-clock")
    );
    assert!(
        refused(
            &mut s,
            with(&|a| a["budget"] = json!({ "max_mem_gb": 4096 }))
        )
        .contains("memory")
    );
    assert!(refused(&mut s, with(&|a| a["budget"] = json!({ "gpu_hours": 1 }))).contains("action"));

    // Nothing was accepted: no run, no action spent.
    assert!(s.runs().is_empty());
    let status = s.call_tool("weyl.budget.status", &json!({})).unwrap();
    assert_eq!(status["actions"]["left"], 64);
    assert!(s.call_tool("weyl.run.telemetry", &json!({})).is_err());
}

#[test]
fn action_quota_is_enforced() {
    let budget = SessionBudget {
        max_actions: 1,
        ..SessionBudget::default()
    };
    let mut s = McpSession::new("toric_boundary.weyl", TORIC, budget).unwrap();
    let graph = s.graph_id().to_string();
    // A rejected rewrite still spends the action.
    let mut proposal = json!({
        "schema": "weyl.action", "kind": "rewrite.propose", "graph": graph,
        "budget": {}, "candidate": { "not": "a model" }
    });
    let reply = call(&mut s, 1, "weyl.rewrite.propose", proposal.clone());
    assert_eq!(
        reply["isError"], true,
        "malformed candidates are refused outright"
    );
    let sir = s
        .call_tool("weyl.graph.inspect", &json!({ "templates": true }))
        .unwrap()["sir"]
        .clone();
    proposal["candidate"] = sir;
    let reply = call(&mut s, 2, "weyl.rewrite.propose", proposal.clone());
    assert_eq!(reply["isError"], false, "{reply}");
    let reply = call(&mut s, 3, "weyl.rewrite.propose", proposal);
    assert_eq!(reply["isError"], true);
    assert!(
        reply["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("used up")
    );
}

#[test]
fn rewrites_take_effect_only_when_proved_equivalent() {
    let mut s = session();
    let graph = s.graph_id().to_string();
    let sir = s
        .call_tool("weyl.graph.inspect", &json!({ "templates": true }))
        .unwrap()["sir"]
        .clone();
    let propose = |s: &mut McpSession, candidate: Value| -> Value {
        let reply = call(
            s,
            1,
            "weyl.rewrite.propose",
            json!({
                "schema": "weyl.action", "kind": "rewrite.propose", "graph": graph,
                "budget": {}, "candidate": candidate
            }),
        );
        assert_eq!(reply["isError"], false, "{reply}");
        reply["structuredContent"]["result"].clone()
    };

    // The same templates in another order are the same operator.
    let mut reordered = sir.clone();
    reordered["terms"].as_array_mut().unwrap().reverse();
    assert_eq!(propose(&mut s, reordered.clone())["status"], "accepted");
    let now = s
        .call_tool("weyl.graph.inspect", &json!({ "templates": true }))
        .unwrap();
    assert_eq!(now["sir"], reordered);
    assert_eq!(now["rewrites_accepted"], 1);

    // Dropping a template changes the operator: rejected, and nothing changes.
    let mut dropped = reordered.clone();
    dropped["terms"].as_array_mut().unwrap().pop();
    let result = propose(&mut s, dropped);
    assert_eq!(result["status"], "rejected", "{result}");
    let after = s
        .call_tool("weyl.graph.inspect", &json!({ "templates": true }))
        .unwrap();
    assert_eq!(after["sir"], reordered);
    assert_eq!(after["rewrites_accepted"], 1);
}

#[test]
fn accepted_actions_replay_byte_for_byte() {
    let log = Shared::default();
    let mut s = session();
    s.log_to(Box::new(log.clone())).unwrap();
    let graph = s.graph_id().to_string();

    // A refused action leaves no trace in the log.
    let mut bad = quick_plan(&graph);
    bad["plan"][0]["node"] = json!("kir.patch");
    assert_eq!(
        call(&mut s, 1, "weyl.schedule.submit", bad)["isError"],
        true
    );

    let first = call(&mut s, 2, "weyl.schedule.submit", quick_plan(&graph));
    assert_eq!(first["isError"], false, "{first}");
    let result = &first["structuredContent"]["result"];
    assert_eq!(result["run_id"], "r-000001");
    assert_eq!(result["status"], "completed", "{result}");
    let verdicts = result["verdicts"].as_array().unwrap();
    assert!(
        verdicts
            .iter()
            .any(|v| v["oracle"] == "oracle.free_fermion" && v["verdict"] == "pass")
    );
    assert!(
        verdicts
            .iter()
            .any(|v| v["oracle"] == "oracle.ed" && v["verdict"] == "pass"),
        "{verdicts:?}"
    );

    // Reads see the run.
    let telemetry = s
        .call_tool("weyl.run.telemetry", &json!({ "run_id": "r-000001" }))
        .unwrap();
    let records = telemetry["records"].as_array().unwrap();
    let ed = records.iter().find(|r| r["node"] == "oracle.ed").unwrap();
    assert_eq!(ed["schema"], "weyl.telemetry");
    assert_eq!(ed["oracle"]["size_L"], 4);
    assert_eq!(ed["oracle"]["precision"], "double-double");
    assert!(ed["timing_ms"]["wall"].is_u64());
    let stats = s
        .call_tool("weyl.ir.stats", &json!({ "node": "cluster.eval" }))
        .unwrap();
    assert_eq!(stats["nodes"][0]["ir"]["layer"], "KIR");
    let graph_doc = s.call_tool("weyl.graph.inspect", &json!({})).unwrap();
    assert!(
        graph_doc["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n["state"] == "Done")
    );
    let status = s.call_tool("weyl.budget.status", &json!({})).unwrap();
    assert_eq!(status["actions"]["left"], 63);

    // A second action with other parameters, then a rewrite.
    let mut second = quick_plan(&graph);
    second["plan"][0]["params"]["order"] = json!(6);
    assert_eq!(
        call(&mut s, 3, "weyl.schedule.submit", second)["isError"],
        false
    );
    let mut sir = s
        .call_tool("weyl.graph.inspect", &json!({ "templates": true }))
        .unwrap()["sir"]
        .clone();
    sir["terms"].as_array_mut().unwrap().reverse();
    let rewrite = json!({
        "schema": "weyl.action", "kind": "rewrite.propose", "graph": graph,
        "budget": {}, "candidate": sir
    });
    assert_eq!(
        call(&mut s, 4, "weyl.rewrite.propose", rewrite)["isError"],
        false
    );
    assert_eq!(
        call(&mut s, 5, "weyl.schedule.submit", quick_plan(&graph))["isError"],
        false
    );

    let original: Vec<String> = s.runs().iter().map(|r| r.result.to_string()).collect();
    assert_eq!(original.len(), 4);
    // The rewritten model yields the same physics as the first run, under a new run id.
    assert_eq!(
        original[3].replace("r-000004", "r-000001"),
        original[0],
        "an equivalent rewrite must not change any result"
    );

    let text = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
    assert_eq!(text.lines().count(), 5, "header and four accepted actions");
    let replayed = replay(text.as_bytes()).unwrap();
    assert!(replayed.iter().all(|r| r.matches));
    let again: Vec<String> = replayed.iter().map(|r| r.result.to_string()).collect();
    assert_eq!(again, original, "replay output must be byte-identical");

    // A log whose recorded result differs is reported; one whose history was edited is
    // refused.
    let first_hash = s.runs()[0].result_sha256.clone();
    let forged = text.replace(&first_hash, &"0".repeat(64));
    let checked = replay(forged.as_bytes()).unwrap();
    assert!(!checked[0].matches && checked[1..].iter().all(|r| r.matches));
    let edited = text.replace("\"order\":6", "\"order\":5");
    assert!(replay(edited.as_bytes()).is_err());
}
