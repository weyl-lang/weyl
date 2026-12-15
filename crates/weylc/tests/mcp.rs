//! The LLM sandbox: tool surface, validation, budget, rewrite gate, and
//! byte-identical replay.

use std::io::Write;
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use weyl_mcp::SessionBudget;
use weylc::mcp::{McpSession, handle_request, replay, serve_async_rw, tool_descriptors};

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

#[test]
fn neural_session_keeps_policy_fixed_and_replays_evaluator_provenance() {
    let mut runtime: Value =
        serde_json::from_str(include_str!("../../../examples/neural_runtime.json")).unwrap();
    runtime["fallback"]["args"] = json!([std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/neural_morse.py")
        .to_string_lossy()]);
    let configurations: Value =
        serde_json::from_str(include_str!("../../../examples/neural_configurations.json")).unwrap();
    let source =
        json!({ "neural": { "runtime": runtime, "configurations": configurations } }).to_string();
    let mut session = McpSession::new(
        "neural.json",
        &source,
        SessionBudget {
            wall_minutes: 1,
            ..SessionBudget::default()
        },
    )
    .unwrap();
    let log = Shared::default();
    session.log_to(Box::new(log.clone())).unwrap();
    let graph = session.call_tool("weyl.graph.inspect", &json!({})).unwrap();
    assert_eq!(graph["neural"]["model"], "radial-demo");
    let passes = session.call_tool("weyl.passes.list", &json!({})).unwrap();
    assert_eq!(passes["passes"].as_array().unwrap().len(), 1);
    assert_eq!(passes["passes"][0]["name"], "neural.evaluate");
    let mut action = json!({ "schema": "weyl.action", "kind": "schedule.submit", "graph": session.graph_id(),
        "budget": { "wall_minutes": 1 }, "plan": [{ "node": "neural.evaluate", "params": { "indices": [1,0], "gate": {} } }] });
    assert!(
        session
            .call_tool("weyl.schedule.submit", &action)
            .unwrap_err()
            .contains("gate")
    );
    action["plan"][0]["params"]
        .as_object_mut()
        .unwrap()
        .remove("gate");
    let response = session.call_tool("weyl.schedule.submit", &action).unwrap();
    assert_eq!(response["result"]["status"], "ok");
    assert_eq!(response["result"]["indices"], json!([1, 0]));
    assert_eq!(
        response["result"]["neural"]["tally"],
        json!({ "neural": 1, "fallback": 1, "rejected": 0 })
    );
    for sample in response["result"]["neural"]["results"].as_array().unwrap() {
        let grade: weyl_types::Err =
            serde_json::from_value(sample["evaluation"]["err"].clone()).unwrap();
        assert!(!grade.is_exact());
    }
    let telemetry = session
        .call_tool(
            "weyl.run.telemetry",
            &json!({ "run_id": response["run_id"] }),
        )
        .unwrap();
    assert_eq!(
        telemetry["neural"]["results"][0]["evaluation"]["provenance"]["Fallback"]["name"],
        "morse-reference"
    );
    // A sub-minute remainder can still run another action with the default budget.
    action["budget"] = json!({});
    action["plan"][0]["params"]["indices"] = json!([0]);
    assert_eq!(
        session.call_tool("weyl.schedule.submit", &action).unwrap()["result"]["status"],
        "ok"
    );
    let replayed = replay(log.0.lock().unwrap().as_slice()).unwrap();
    assert_eq!(replayed[0].result, response["result"]);
}

#[test]
fn ibp_session_selects_a_pivot_plan_and_replays_the_fixed_input() {
    let source = include_str!("../../../examples/tadpole_ibp.json");
    let search: Value =
        serde_json::from_str(include_str!("../../../examples/tadpole_ibp_search.json")).unwrap();
    let mut session =
        McpSession::new("tadpole_ibp.json", source, SessionBudget::default()).unwrap();
    let log = Shared::default();
    session.log_to(Box::new(log.clone())).unwrap();
    let graph = session.call_tool("weyl.graph.inspect", &json!({})).unwrap();
    assert_eq!(graph["ibp"]["integrals"], json!(["I1", "I2", "I3", "I4"]));
    let preview = session
        .call_tool(
            "weyl.query",
            &json!({"kind":"plan_preview","node":"ibp.reduce","params":{
                "pivot_weights":{"incidence":1,"complexity":0}
            }}),
        )
        .unwrap();
    assert_eq!(
        preview["estimate"]["pivot_order"],
        json!(["I4", "I1", "I2", "I3"])
    );
    let passes = session.call_tool("weyl.passes.list", &json!({})).unwrap();
    assert!(
        passes["passes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p["name"] == "ibp.optimize")
    );
    let mut action = json!({
        "schema": "weyl.action", "kind": "schedule.submit", "graph": session.graph_id(), "budget": {},
        "plan": [{"node": "ibp.optimize", "params": search}],
    });
    action["plan"][0]["params"]["relations"] = json!([]);
    assert!(
        session
            .call_tool("weyl.schedule.submit", &action)
            .unwrap_err()
            .contains("relations")
    );
    action["plan"][0]["params"]
        .as_object_mut()
        .unwrap()
        .remove("relations");
    let response = session.call_tool("weyl.schedule.submit", &action).unwrap();
    assert_eq!(response["result"]["status"], "ok");
    assert_eq!(response["result"]["ibp"]["masters"], json!(["I1"]));
    let telemetry = session
        .call_tool("weyl.run.telemetry", &json!({"run_id": response["run_id"]}))
        .unwrap();
    assert_eq!(
        telemetry["ibp"]["measurements"].as_array().unwrap().len(),
        2
    );
    let bytes = log.0.lock().unwrap().clone();
    let header: Value =
        serde_json::from_slice(bytes.split(|b| *b == b'\n').next().unwrap()).unwrap();
    assert_eq!(header["source"], source);
    let replayed = replay(bytes.as_slice()).unwrap();
    assert_eq!(replayed.len(), 1);
    assert_eq!(replayed[0].result, response["result"]);
}

/// A quick schedule: Stage A to order 4, Stage B to total order 2, ED on a ring of 4.
fn quick_plan(graph: &str) -> Value {
    json!({
        "schema": "weyl.action",
        "kind": "schedule.submit",
        "graph": graph,
        "plan": [
            { "node": "cluster.eval", "params": { "order": 4, "alt_order": 2 } },
            { "node": "oracle.ed", "params": { "size_l": 4, "order": 2 } }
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
    let names: Vec<String> = tool_descriptors()
        .iter()
        .map(|t| t["name"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(
        names,
        [
            "weyl.query",
            "weyl.graph.inspect",
            "weyl.ir.stats",
            "weyl.passes.list",
            "weyl.schedule.submit",
            "weyl.run.telemetry",
            "weyl.rewrite.propose",
            "weyl.budget.status",
            "weyl.workspace",
            "weyl.check",
            "weyl.run",
            "weyl.diagram",
            "weyl.theorem",
            "weyl.replay",
            "lean_goal_state",
            "lean_apply_tactic",
            "lean_search_lemma",
            "lean_check",
        ]
    );
    for t in tool_descriptors() {
        assert_eq!(t["inputSchema"]["type"], "object", "{}", t["name"]);
    }
    let submit_tool = tool_descriptors()
        .into_iter()
        .find(|t| t["name"] == "weyl.schedule.submit")
        .unwrap();
    assert_eq!(
        submit_tool["inputSchema"]["properties"]["schema"]["enum"],
        json!(["weyl.action/v1", "weyl.action"])
    );
    assert!(
        submit_tool["description"]
            .as_str()
            .unwrap()
            .contains("source defaults")
    );
    let mut s = session();
    assert!(s.call_tool("weyl.kir.write", &json!({})).is_err());
    assert!(s.call_tool("weyl.coeff.set", &json!({})).is_err());
}

#[tokio::test]
async fn stdio_transport_speaks_json_rpc() {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    let s = session();
    let (mut writer, server_read) = tokio::io::duplex(64 * 1024);
    let (server_write, server_to_client) = tokio::io::duplex(64 * 1024);
    let mut reader = BufReader::new(server_to_client);

    let server = tokio::spawn(async move { serve_async_rw(s, server_read, server_write).await });

    async fn send(w: &mut tokio::io::DuplexStream, v: Value) {
        let mut line = serde_json::to_string(&v).unwrap();
        line.push('\n');
        w.write_all(line.as_bytes()).await.unwrap();
        w.flush().await.unwrap();
    }
    async fn recv(r: &mut BufReader<tokio::io::DuplexStream>) -> Value {
        let mut line = String::new();
        let n = r.read_line(&mut line).await.unwrap();
        assert!(n > 0, "unexpected EOF");
        serde_json::from_str::<Value>(&line).unwrap()
    }

    send(
        &mut writer,
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": { "protocolVersion": "2025-06-18", "capabilities": {},
                            "clientInfo": { "name": "test", "version": "0" } } }),
    )
    .await;
    let init = recv(&mut reader).await;
    assert_eq!(init["result"]["serverInfo"]["name"], "weylc");
    assert_eq!(init["result"]["protocolVersion"], "2025-06-18");

    send(
        &mut writer,
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
    )
    .await;

    send(
        &mut writer,
        json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
    )
    .await;
    let listed = recv(&mut reader).await;
    assert_eq!(listed["result"]["tools"].as_array().unwrap().len(), 18);

    send(
        &mut writer,
        json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": { "name": "weyl.passes.list", "arguments": {} } }),
    )
    .await;
    let called = recv(&mut reader).await;
    let passes = &called["result"]["structuredContent"]["passes"];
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

    send(
        &mut writer,
        json!({ "jsonrpc": "2.0", "id": 4, "method": "no/such" }),
    )
    .await;
    let missing = recv(&mut reader).await;
    assert_eq!(missing["error"]["code"], -32601);

    // A line that is not JSON gets a JSON-RPC Parse error and the session goes on.
    writer.write_all(b"not json\n").await.unwrap();
    writer.flush().await.unwrap();
    let parse = recv(&mut reader).await;
    assert_eq!(parse["error"]["code"], -32700, "{parse}");
    assert!(parse["id"].is_null());
    send(
        &mut writer,
        json!({ "jsonrpc": "2.0", "id": 5, "method": "ping" }),
    )
    .await;
    let pong = recv(&mut reader).await;
    assert_eq!(pong["id"], 5);
    assert!(pong["result"].is_object());

    drop(writer);
    server.await.unwrap().unwrap();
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
    let cpu_err = refused(
        &mut s,
        with(&|a| a["budget"] = json!({ "cpu_hours": 1.0001 })),
    );
    assert!(
        cpu_err.contains("CPU hours") && cpu_err.contains("ms)"),
        "{cpu_err}"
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

    // Dropping a template changes the operator: rejected with an exact counterexample,
    // and nothing changes.
    let mut dropped = reordered.clone();
    dropped["terms"].as_array_mut().unwrap().pop();
    let result = propose(&mut s, dropped);
    assert_eq!(result["status"], "rejected", "{result}");
    let ce = &result["counterexample"];
    assert_eq!(ce["kind"], "normal_form_mismatch", "{result}");
    assert!(
        ce["word"].is_string() && !ce["word"].as_str().unwrap().is_empty(),
        "{ce}"
    );
    assert_eq!(ce["got_real"], "0", "{ce}");
    assert_ne!(ce["expected_real"], "0", "{ce}");
    assert_ne!(ce["delta_real"], "0", "{ce}");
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
    assert_eq!(ed["schema"], "weyl.telemetry/v1");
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

#[test]
fn lean_tools_respect_session_budget_without_invoking_lean() {
    let budget = SessionBudget {
        max_actions: 0,
        ..SessionBudget::default()
    };
    let mut s = McpSession::new("toric_boundary.weyl", TORIC, budget).unwrap();
    let err = s
        .call_tool(
            "lean_goal_state",
            &json!({ "theorem": "ssb_boundary", "claim": "idempotent" }),
        )
        .unwrap_err();
    assert!(
        err.contains("used up"),
        "expected budget refusal before Lean runs, got: {err}"
    );
}

#[test]
fn queries_leave_replay_and_subgraph_execution_unchanged() {
    let mut queried = session();
    let mut direct = session();
    let log = Shared::default();
    queried.log_to(Box::new(log.clone())).unwrap();
    let bytes = log.0.lock().unwrap().clone();
    let sir = queried
        .call_tool("weyl.graph.inspect", &json!({"templates":true}))
        .unwrap()["sir"]
        .clone();
    let check = queried
        .call_tool(
            "weyl.query",
            &json!({"kind":"rewrite_check","candidate":sir}),
        )
        .unwrap();
    assert_eq!(check["accepted"], true, "{check}");
    let (_, proof) =
        weyl_egraph::SirRewriter::new().simplify(&serde_json::from_value(sir).unwrap());
    let checked = queried
        .call_tool(
            "weyl.query",
            &json!({"kind":"rewrite_check","candidate":{"simplify":true}}),
        )
        .unwrap();
    assert_eq!(checked["rules"], json!(proof.steps), "{checked}");
    assert_eq!(checked["remarks"], json!(proof.remarks));
    let preview = queried
        .call_tool(
            "weyl.query",
            &json!({"kind":"plan_preview","node":"oracle.ed","params":{"size_l":4,"height_w":2}}),
        )
        .unwrap();
    assert_eq!(
        preview["estimate"]["hilbert_dimension"],
        1 << 24,
        "{preview}"
    );
    assert_eq!(*log.0.lock().unwrap(), bytes);
    let plan = json!({"schema":"weyl.action","kind":"schedule.submit","graph":queried.graph_id(),"targets":["pcut.coeffs"],"plan":[{"node":"pcut.coeffs","params":{"max_order":2}}],"budget":{}});
    for s in [&mut queried, &mut direct] {
        s.call_tool("weyl.schedule.submit", &plan).unwrap();
    }
    let run = &queried.runs()[0];
    assert_eq!(run.result_sha256, direct.runs()[0].result_sha256);
    assert!(run.telemetry.iter().all(|r| r.node == "pcut.coeffs"));
    assert!(replay(log.0.lock().unwrap().as_slice()).unwrap()[0].matches);
}

#[test]
fn workspace_keeps_logs_and_runs_per_input_and_replays_statelessly() {
    let mut s = session();
    let initial = s.graph_id().to_owned();
    let plan = json!({"schema":"weyl.action","kind":"schedule.submit","graph":initial,"targets":["pcut.coeffs"],"plan":[{"node":"pcut.coeffs","params":{"max_order":2}}],"budget":{}});
    s.call_tool("weyl.schedule.submit", &plan).unwrap();
    let log = s
        .call_tool("weyl.workspace", &json!({"operation":"log"}))
        .unwrap();
    let other=s.call_tool("weyl.workspace",&json!({"operation":"load","files":{"another.weyl":"model Another\n"},"active":"another.weyl"})).unwrap();
    assert_eq!(other["files"]["toric_boundary.weyl"]["runs"], 1);
    assert!(s.runs().is_empty());
    let stateless = s.call_tool("weyl.replay", &log).unwrap();
    let (_, doc) =
        weylc::mcp::replay_evidence(log["jsonl"].as_str().unwrap().as_bytes(), None).unwrap();
    assert_eq!(stateless["evidence"], doc);
    assert!(doc["runs"][0]["selected_plan_sha256"].is_string());
    assert_eq!(
        s.call_tool("weyl.check", &json!({"source":TORIC})).unwrap()["ok"],
        true
    );
    assert!(s.runs().is_empty());
    s.call_tool(
        "weyl.workspace",
        &json!({"operation":"select","name":"toric_boundary.weyl"}),
    )
    .unwrap();
    assert_eq!(s.graph_id(), initial);
    assert_eq!(s.runs()[0].result, stateless["results"][0]);
}

#[cfg(feature = "mlir")]
#[test]
fn queries_follow_selected_kernels() {
    use weyl_tir::{SectorBasis, TirKernel, tensor::MpoApply};
    let tensor = MpoApply {
        left_bond: 1,
        right_bond: 1,
        physical: 2,
        mpo_left: 1,
        mpo_right: 1,
    }
    .program()
    .unwrap();
    let kernels = [
        TirKernel::MatVec {
            basis: SectorBasis::full(1),
            terms: vec![],
            precision: Default::default(),
        },
        TirKernel::Tensor(tensor),
    ];
    let mut s = McpSession::new(
        "mixed.json",
        &serde_json::to_string(&kernels).unwrap(),
        SessionBudget::default(),
    )
    .unwrap();
    let passes = s
        .call_tool("weyl.passes.list", &json!({"kernels":[1]}))
        .unwrap()
        .to_string();
    assert!(
        passes.contains("tensor_plan")
            && !passes.contains("matvec_order")
            && !passes.contains("permutation")
    );
    let preview=s.call_tool("weyl.query",&json!({"kind":"plan_preview","node":"aot.optimize","params":{"kernels":[0,1],"search":{"machine_profile":weyl_tir::tensor::MachineProfile::default(),"workloads":[{"kernel":0,"seed":1},{"kernel":1,"seed":2}],"objective":"execution_time","repetitions":10,"wall_seconds":30}}})).unwrap();
    assert_eq!(
        preview["reason"], "machine search requires one tensor kernel",
        "{preview}"
    );
    let plan = s
        .call_tool(
            "weyl.query",
            &json!({"kind":"plan_preview","node":"tensor.replan","params":{}}),
        )
        .unwrap();
    let explain = s
        .call_tool("weyl.query", &json!({"kind":"explain_decision"}))
        .unwrap();
    assert!(plan["estimate"][0]["step_schedules"].is_array(), "{plan}");
    assert_eq!(
        plan["estimate"][0]["step_schedules"], explain["schedules"][0]["selected"],
        "{explain}"
    );
}
