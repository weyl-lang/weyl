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
fn standalone_exact_evidence_cannot_hide_an_undecided_claim() {
    let source = concat!(
        include_str!("../../../examples/ising_chain_pcut.weyl"),
        "
claim x_c ≈ 1 within 3σ
theorem identity:
  for all G : finite group
  claim for all g, h ∈ G: F[g, h] = F[g, h]
  prove automatically within 1 min
"
    );
    let doc = session()
        .call_tool("weyl.run", &json!({"source":source}))
        .unwrap();
    assert_eq!(doc["exact"]["verification"], "inconclusive", "{doc}");
    assert_eq!(doc["verification"], "inconclusive", "{doc}");
    assert!(
        doc["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .any(|d| d["code"] == "E0341"),
        "{doc}"
    );
}

#[test]
fn standalone_run_cannot_override_a_declared_gate() {
    let mut s = session();
    let result = s.call_tool(
        "weyl.run",
        &json!({
            "source":format!("{TORIC}\nrequire uncertainty of x_c < 0\n"),
            "overrides":{"gate.uncertainty":{"threshold":1000.0}}
        }),
    );
    assert!(result.unwrap_err().to_string().contains("gate.uncertainty"));
}

#[test]
fn graph_inspection_reports_check_warnings() {
    let source = "theory DS {
    carrier drinfeld_twisted(Z2, 1)
    obj 1, s, b
}
theory Bdy {
    obj 1
}
transform BadCond : DS -> Bdy = condense {1, s}
";
    let mut session = McpSession::new("bad.weyl", source, SessionBudget::default()).unwrap();
    let graph = session.call_tool("weyl.graph.inspect", &json!({})).unwrap();
    assert_eq!(graph["warnings"][0]["code"], "E0520");
    assert!(
        graph["warnings"][0]["message"]
            .as_str()
            .unwrap()
            .contains("BadCond")
    );
}

fn quick_plan(graph: &str) -> Value {
    json!({
        "schema": "weyl.action/v1",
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
            "lean_selection_rule",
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
        json!(["weyl.action/v1"])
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
    assert_eq!(listed["result"]["tools"].as_array().unwrap().len(), 19);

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
        "schema": "weyl.action/v1", "kind": "rewrite.propose", "graph": graph,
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
                "schema": "weyl.action/v1", "kind": "rewrite.propose", "graph": graph,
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
        "schema": "weyl.action/v1", "kind": "rewrite.propose", "graph": graph,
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
    let plan = json!({"schema":"weyl.action/v1","kind":"schedule.submit","graph":queried.graph_id(),"targets":["pcut.coeffs"],"plan":[{"node":"pcut.coeffs","params":{"max_order":2}}],"budget":{}});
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
    let plan = json!({"schema":"weyl.action/v1","kind":"schedule.submit","graph":initial,"targets":["pcut.coeffs"],"plan":[{"node":"pcut.coeffs","params":{"max_order":2}}],"budget":{}});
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

const ISING_GAP: &str = include_str!("fixtures/ising/original/added.weyl");
const GAP_ROWS: &str = include_str!("fixtures/ising/original/gap.dat");

#[test]
fn a_session_reads_declared_data_and_a_replay_checks_the_same_bytes() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ising");
    let dir = fixtures.join("original");
    let changed_dir = fixtures.join("changed");
    let rows = |shift: f64| -> String {
        [0.1f64, 0.2, 0.3]
            .iter()
            .map(|j| format!("{j} {} 0.002\n", 2.0 * (1.0 - j) + shift))
            .collect()
    };
    assert_eq!(GAP_ROWS, rows(0.0));
    assert_eq!(include_str!("fixtures/ising/changed/gap.dat"), rows(1e-9));
    let source = ISING_GAP;
    let action = |graph: &str| {
        json!({
            "schema": "weyl.action/v1", "kind": "schedule.submit", "graph": graph,
            "plan": [{ "node": "pcut.coeffs", "params": {} }],
            "rationale": "compare with the data", "budget": { "wall_minutes": 5 }
        })
    };

    let mut without = McpSession::new("ising.weyl", source, SessionBudget::default()).unwrap();
    let graph = without.graph_id().to_string();
    let undecided = call(&mut without, 1, "weyl.schedule.submit", action(&graph));
    assert_eq!(undecided["isError"], false, "{undecided}");
    assert!(
        undecided["structuredContent"]["result"]["data_comparisons"].is_null(),
        "{undecided}"
    );

    let log = Shared::default();
    let mut session = McpSession::new("ising.weyl", source, SessionBudget::default()).unwrap();
    session.read_data_from(dir.clone());
    session.log_to(Box::new(log.clone())).unwrap();
    let compared = call(&mut session, 1, "weyl.schedule.submit", action(&graph));
    assert_eq!(compared["isError"], false, "{compared}");
    let comparison = &compared["structuredContent"]["result"]["data_comparisons"][0];
    assert_eq!(comparison["verdict"], "consistent", "{compared}");
    assert_eq!(comparison["sha256"].as_str().unwrap().len(), 64);
    assert_eq!(
        comparison["sha256"],
        weyl_syntax::sha256_hex(GAP_ROWS.as_bytes())
    );

    let bytes = log.0.lock().unwrap().clone();
    let same = weylc::mcp::replay_with_data(&bytes[..], &dir).unwrap();
    assert!(!same.is_empty());
    assert!(same.iter().all(|r| r.matches));
    assert!(replay(&bytes[..]).unwrap().iter().all(|r| !r.matches));
    let (_, evidence) = weylc::mcp::replay_evidence_with_data(&bytes, &dir).unwrap();
    assert_eq!(
        evidence["runs"][0]["data_files"]["gap.dat"], comparison["sha256"],
        "{evidence}"
    );
    assert!(weylc::mcp::replay_evidence(&bytes, None).is_err());
    let changed = weylc::mcp::replay_with_data(&bytes[..], &changed_dir).unwrap();
    assert!(!changed.is_empty());
    assert!(changed.iter().all(|r| !r.matches));

    // A program the client loads reads no files, whatever the session itself may read; a
    // file the host adds reads its data from its own directory.
    let mut workspace =
        McpSession::new("empty.weyl", "model Empty\n", SessionBudget::default()).unwrap();
    workspace.read_data_from(changed_dir);
    workspace
        .call_tool(
            "weyl.workspace",
            &json!({"operation":"load","files":{"loaded.weyl":source},"active":"loaded.weyl"}),
        )
        .unwrap();
    let graph = workspace.graph_id().to_string();
    let loaded = call(&mut workspace, 1, "weyl.schedule.submit", action(&graph));
    assert_eq!(loaded["isError"], false, "{loaded}");
    assert!(
        loaded["structuredContent"]["result"]["data_comparisons"].is_null(),
        "{loaded}"
    );
    let added = dir.join("added.weyl");
    workspace.load_file(&added).unwrap();
    let name = added.to_string_lossy();
    workspace
        .call_tool("weyl.workspace", &json!({"operation":"select","name":name}))
        .unwrap();
    let graph = workspace.graph_id().to_string();
    let read = call(&mut workspace, 2, "weyl.schedule.submit", action(&graph));
    assert_eq!(read["isError"], false, "{read}");
    assert_eq!(
        read["structuredContent"]["result"]["data_comparisons"][0]["verdict"], "consistent",
        "{read}"
    );
    assert_eq!(
        read["structuredContent"]["result"]["data_comparisons"][0]["sha256"],
        comparison["sha256"]
    );
}

#[test]
fn workspace_bundled_data_files_run_and_replay_without_filesystem() {
    let rows = GAP_ROWS;
    let source = ISING_GAP.replace("\"gap.dat\"", "\"sub/gap.dat\"");

    // Standalone weyl.run with in-memory data_files (no filesystem directory).
    let mut s = McpSession::new("empty.weyl", "model Empty\n", SessionBudget::default()).unwrap();
    let standalone = s
        .call_tool(
            "weyl.run",
            &json!({
                "source": source,
                "name": "bundled.weyl",
                "data_files": { "./sub/gap.dat": rows }
            }),
        )
        .unwrap();
    assert_eq!(
        standalone["data_comparisons"][0]["verdict"], "consistent",
        "{standalone}"
    );
    assert_eq!(
        standalone["data_comparisons"][0]["sha256"]
            .as_str()
            .unwrap()
            .len(),
        64
    );

    // Path traversal outside workspace is rejected.
    assert!(
        s.call_tool(
            "weyl.run",
            &json!({
                "source": source,
                "data_files": { "../escape.dat": "0.1 1.8 0.01\n" }
            }),
        )
        .is_err()
    );

    // Workspace load with bundled data_files + schedule.submit + self-contained replay.
    s.call_tool(
        "weyl.workspace",
        &json!({
            "operation": "load",
            "files": { "ising_bundled.weyl": source },
            "active": "ising_bundled.weyl",
            "data_files": { "sub/gap.dat": rows }
        }),
    )
    .unwrap();
    let graph = s.graph_id().to_string();
    let reply = call(
        &mut s,
        1,
        "weyl.schedule.submit",
        json!({
            "schema": "weyl.action/v1",
            "kind": "schedule.submit",
            "graph": graph,
            "plan": [{ "node": "pcut.coeffs", "params": {} }],
            "rationale": "bundled data comparison",
            "budget": { "wall_minutes": 5 }
        }),
    );
    assert_eq!(reply["isError"], false, "{reply}");
    assert_eq!(
        reply["structuredContent"]["result"]["data_comparisons"][0]["verdict"], "consistent",
        "{reply}"
    );
    let log = s
        .call_tool("weyl.workspace", &json!({ "operation": "log" }))
        .unwrap();
    let jsonl = log["jsonl"].as_str().unwrap();
    let replayed = replay(jsonl.as_bytes()).unwrap();
    assert!(!replayed.is_empty());
    assert!(replayed.iter().all(|r| r.matches), "{replayed:?}");

    // Conflicting normalized data_files keys are rejected.
    assert!(
        s.call_tool(
            "weyl.run",
            &json!({
                "source": source,
                "data_files": {
                    "./sub/gap.dat": rows,
                    "sub/gap.dat": "0.1 9.9 0.01\n"
                }
            }),
        )
        .is_err()
    );

    // Mutating data_files after actions have been recorded on a session is refused so the
    // replay log remains consistent with recorded actions.
    assert!(
        s.call_tool(
            "weyl.workspace",
            &json!({
                "operation": "load",
                "files": {},
                "data_files": { "sub/gap.dat": "0.1 9.9 0.01\n" }
            }),
        )
        .is_err()
    );
}

const HUBBARD: &str = include_str!("../../../examples/hubbard_dimer_sw.weyl");

#[test]
fn sw_replay_binds_observables_and_ed_errors_and_reads_legacy_logs() {
    let source = format!(
        "{HUBBARD}\ndefine J2 ≔ spin_exchange(H_eff, 1, 2, 2)\ncompare H_eff with exact diagonalization at t = 1/20\n"
    );
    let mut s = McpSession::new("sw.weyl", &source, SessionBudget::default()).unwrap();
    let log = Shared::default();
    s.log_to(Box::new(log.clone())).unwrap();
    let action = json!({"schema":"weyl.action/v1","kind":"schedule.submit","graph":s.graph_id(),"plan":[{"node":"sw.expand","params":{"order":4}}],"budget":{}});
    s.call_tool("weyl.schedule.submit", &action).unwrap();
    let bytes = log.0.lock().unwrap();
    let (runs, doc) = weylc::mcp::replay_evidence(&bytes, None).unwrap();
    assert_eq!(doc["result_format"], "v2");
    let mut result = runs[0].result.clone();
    assert_eq!(
        result["observables"]["J2"],
        json!(weyl_num::Rational::from_i64(4))
    );
    assert_eq!(result["spectral_errors"][0]["levels"], 4);

    // Recreate the pre-v2 document. Its digest cannot stand in for a current one.
    assert!(
        result
            .as_object_mut()
            .unwrap()
            .remove("effective")
            .is_some()
    );
    result.as_object_mut().unwrap().remove("observables");
    result.as_object_mut().unwrap().remove("spectral_errors");
    let mut lines = std::str::from_utf8(&bytes).unwrap().lines();
    let mut header: Value = serde_json::from_str(lines.next().unwrap()).unwrap();
    let mut entry: Value = serde_json::from_str(lines.next().unwrap()).unwrap();
    entry["result_sha256"] = json!(weyl_syntax::sha256_hex(result.to_string().as_bytes()));
    let reduced = format!("{header}\n{entry}\n");
    assert!(weylc::mcp::replay_evidence(reduced.as_bytes(), None).is_err());
    header.as_object_mut().unwrap().remove("result_format");
    let legacy = format!("{header}\n{entry}\n");
    let (_, evidence) = weylc::mcp::replay_evidence(legacy.as_bytes(), None).unwrap();
    assert_eq!(evidence["result_format"], "legacy");
}

#[test]
fn sw_replay_resolves_only_the_successful_graph_nodes() {
    let source = format!(
        "{}\nrequire H_eff known to O(t⁵)\nrequire H_eff known to O(t³)\n",
        HUBBARD.replace("compare H_eff with", "compare H_eff through order 4 with")
    );
    let mut s = McpSession::new("sw.weyl", &source, SessionBudget::default()).unwrap();
    let log = Shared::default();
    s.log_to(Box::new(log.clone())).unwrap();
    for (order, weaker) in [(2, false), (2, true), (4, false)] {
        let mut action = json!({"schema":"weyl.action/v1","kind":"schedule.submit","graph":s.graph_id(),"plan":[{"node":"sw.expand","params":{"order":order}}],"budget":{}});
        if weaker {
            action["plan"]
                .as_array_mut()
                .unwrap()
                .push(json!({"node":"oracle.sw_spectrum","params":{"order":2}}));
        }
        s.call_tool("weyl.schedule.submit", &action).unwrap();
        let (_, evidence) = weylc::mcp::replay_evidence(&log.0.lock().unwrap(), None).unwrap();
        let obligations = &evidence["obligations"];
        let pending = obligations["pending"].as_array().unwrap();
        let resolved = obligations["resolved"].as_array().unwrap();
        if order == 2 {
            assert_eq!(pending.len(), if weaker { 3 } else { 2 }, "{evidence}");
            assert!(resolved.is_empty());
        } else {
            assert!(pending.is_empty(), "{evidence}");
            assert_eq!(resolved.len(), 3);
            assert!(resolved.iter().all(|r| r["resolved_by"] == "r-000003"));
        }
    }
}

#[test]
fn sw_oracle_reuses_projected_spin_results() {
    let source = include_str!("../../../examples/kanamori_dimer_sw.weyl")
        .split_once("define C0")
        .unwrap()
        .0
        .replace("total order 4", "total order 2");
    let mut s = McpSession::new("sw.weyl", &source, SessionBudget::default()).unwrap();
    for target in ["sw.expand", "oracle.sw_spectrum"] {
        let action = json!({"schema":"weyl.action/v1","kind":"schedule.submit","graph":s.graph_id(),"targets":[target],"plan":[],"budget":{}});
        s.call_tool("weyl.schedule.submit", &action).unwrap();
    }
    let [expanded, cached] = s.runs() else {
        panic!()
    };
    assert!(!cached.telemetry.iter().any(|t| t.node == "sw.expand"));
    for field in ["spin_manifolds", "spin_exchange"] {
        assert!(expanded.result[field].is_object(), "{field}");
        assert_eq!(cached.result[field], expanded.result[field], "{field}");
    }
}

#[test]
fn sw_replay_matches_inferred_order_to_the_requested_comparison() {
    let mut s = McpSession::new("sw.weyl", HUBBARD, SessionBudget::default()).unwrap();
    let log = Shared::default();
    s.log_to(Box::new(log.clone())).unwrap();
    // Only the first attempt requests order four explicitly. The other two
    // inherit their comparison order from the scheduled expansion.
    for (order, explicit) in [(2, true), (2, false), (4, false)] {
        let mut plan = vec![json!({"node":"sw.expand","params":{"order":order}})];
        if explicit {
            plan.push(json!({"node":"oracle.sw_spectrum","params":{"order":4}}));
        }
        let action = json!({"schema":"weyl.action/v1","kind":"schedule.submit","graph":s.graph_id(),"plan":plan,"budget":{}});
        s.call_tool("weyl.schedule.submit", &action).unwrap();
    }
    let (_, evidence) = weylc::mcp::replay_evidence(&log.0.lock().unwrap(), None).unwrap();
    let obligations = &evidence["obligations"];
    assert_eq!(obligations["pending"], json!([]));
    let resolved = obligations["resolved"].as_array().unwrap();
    assert_eq!(resolved.len(), 1);
    assert_eq!(resolved[0]["resolved_by"], "r-000003");
}

fn prediction_log(name: &str, src: &str, files: Value) -> String {
    let mut s = session();
    s.call_tool(
        "weyl.workspace",
        &json!({"operation":"load","files":{(name):src},"active":name,"data_files":files}),
    )
    .unwrap();
    let graph = s.graph_id().to_string();
    let reply = call(
        &mut s,
        1,
        "weyl.schedule.submit",
        json!({
        "schema":"weyl.action/v1","kind":"schedule.submit","graph":graph,
        "plan":[{"node":"pcut.coeffs","params":{}}],"rationale":"prediction audit","budget":{"wall_minutes":5}
        }),
    );
    assert_eq!(reply["isError"], false, "{reply}");
    s.call_tool("weyl.workspace", &json!({"operation":"log"}))
        .unwrap()["jsonl"]
        .as_str()
        .unwrap()
        .into()
}

#[test]
fn independent_programs_compare_only_verified_identical_data() {
    use weylc::data_compare::compare_runs;
    let model = include_str!("../../../examples/ising_chain_pcut.weyl");
    let source = |fixed: &str| {
        format!(
            "{model}\ngiven D : data from \"x.dat\" with columns E ± s\ncompare Δ with E of D at J = {fixed}\n"
        )
    };
    let files = json!({"x.dat":"1.6 0.001\n"});
    let a = prediction_log("first.weyl", &source("1/5"), files.clone());
    let b = prediction_log("second.weyl", &source("1/4"), files.clone());
    let compare = |b: &str| compare_runs(&[(a.as_bytes(), None, "Δ"), (b.as_bytes(), None, "Δ")]);
    let r = compare(&b).unwrap();
    assert_eq!(r.ranking.winner, Some(0));
    assert_ne!(r.programs[0].1, r.programs[1].1);
    for (src, data) in [
        (source("1/4"), json!({"x.dat":"1.5 0.001\n"})),
        (
            source("1/4")
                .replace("h = 1", "h = 1 meV")
                .replace("E ± s", "E ± s in meV"),
            files.clone(),
        ),
        (
            source("1/4").replace("E ± s", "E ± s with correlations from \"m.dat\""),
            json!({"x.dat":"1.6 0.001\n","m.dat":"1\n"}),
        ),
    ] {
        let changed = prediction_log("different.weyl", &src, data);
        assert!(compare(&changed).unwrap_err().contains("mismatch"));
    }
}

#[test]
fn automatic_orders_and_external_fit_replay_with_provenance() {
    let model = include_str!("../../../examples/ising_chain_pcut.weyl")
        .split("estimate (")
        .next()
        .unwrap()
        .replace(
            "total order 8 in (J)",
            "total order 6 in (J) starting at order 1",
        );
    let source = format!(
        r#"{model}
given D : data from "x.dat" with columns k, E ± s
given M : data from "m.dat" with columns Y ± u
compare ω with E of D at J = 1/5
estimate J from Δ through order 1 with Y of M by least squares backend python_gls seed 17 samples 128
"#
    );
    let rows = format!("1 {} 0.001\n", 2. * (1.04 - 0.4 * 1f64.cos()).sqrt());
    let log = prediction_log(
        "trace.weyl",
        &source,
        json!({"x.dat":rows,"m.dat":"1.6 0.1\n1.61 0.1\n"}),
    );
    let (runs, evidence) = weylc::mcp::replay_evidence(log.as_bytes(), None).unwrap();
    let trace = &evidence["runs"][0]["prediction_trace"];
    assert!(!trace["steps"].as_array().unwrap().is_empty());
    assert_eq!(
        trace["backends"][0]["ExternalInference"],
        json!({"backend":"python_gls","seed":17,"samples":128})
    );
    assert_eq!(
        runs[0].result["data_comparisons"][0]["verdict"],
        "consistent"
    );
    assert!(log.lines().nth(1).unwrap().contains("python_gls"));
}

#[test]
fn schedule_submit_preserves_verdict_cause_kind_and_runs_exact_verification() {
    // 1. Inconclusive cause preserved in verdict_json and typed verifications.
    let mut missing = McpSession::new("ising.weyl", ISING_GAP, SessionBudget::default()).unwrap();
    let graph = missing.graph_id().to_string();
    let reply = call(
        &mut missing,
        1,
        "weyl.schedule.submit",
        json!({
            "schema": "weyl.action/v1",
            "kind": "schedule.submit",
            "graph": graph,
            "plan": [{ "node": "pcut.coeffs", "params": {} }],
            "budget": { "wall_minutes": 5 }
        }),
    );
    assert_eq!(reply["isError"], false, "{reply}");
    let res = &reply["structuredContent"]["result"];
    let cmp = res["verdicts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["oracle"] == "compare.data")
        .unwrap();
    assert_eq!(cmp["verdict"], "inconclusive");
    assert_eq!(cmp["cause"], "missing_input");
    assert!(cmp["reason"].is_string());
    assert_eq!(res["verification"], "inconclusive");

    // 2. Data exclusion sets FailureKind::DataExcluded in both verdicts and verifications.
    let mut excluded = McpSession::new("empty.weyl", "model Empty\n", SessionBudget::default()).unwrap();
    excluded
        .call_tool(
            "weyl.workspace",
            &json!({
                "operation": "load",
                "files": { "ising_excl.weyl": ISING_GAP },
                "active": "ising_excl.weyl",
                "data_files": { "gap.dat": "0.1 9.0 0.002\n0.2 9.0 0.002\n0.3 9.0 0.002\n" }
            }),
        )
        .unwrap();
    let graph = excluded.graph_id().to_string();
    let reply = call(
        &mut excluded,
        2,
        "weyl.schedule.submit",
        json!({
            "schema": "weyl.action/v1",
            "kind": "schedule.submit",
            "graph": graph,
            "plan": [{ "node": "pcut.coeffs", "params": {} }],
            "budget": { "wall_minutes": 5 }
        }),
    );
    assert_eq!(reply["isError"], false, "{reply}");
    let res = &reply["structuredContent"]["result"];
    let cmp = res["verdicts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["oracle"] == "compare.data")
        .unwrap();
    assert_eq!(cmp["verdict"], "fail");
    assert_eq!(cmp["kind"], "data_excluded");
    assert_eq!(res["verification"], "failed");
    assert!(res["verifications"].as_array().unwrap().iter().any(|r| {
        r["verifier"] == "data_compare" && r["outcome"]["kind"] == "data_excluded"
    }));

    // 3. schedule.submit executes exact layer and unifies its verification status.
    let with_exact = format!(
        "{}\ntheorem assumed:\n  for all G : finite group\n  claim for all g, h ∈ G: S[S[S[S[F[g, h]]]]] = F[g, h]\n  by axiom cite(\"Kitaev 2003\")\n",
        include_str!("../../../examples/ising_chain_pcut.weyl")
    );
    let mut exact_session =
        McpSession::new("with_exact.weyl", &with_exact, SessionBudget::default()).unwrap();
    let graph = exact_session.graph_id().to_string();
    let reply = call(
        &mut exact_session,
        3,
        "weyl.schedule.submit",
        json!({
            "schema": "weyl.action/v1",
            "kind": "schedule.submit",
            "graph": graph,
            "plan": [{ "node": "pcut.coeffs", "params": {} }],
            "budget": { "wall_minutes": 5 }
        }),
    );
    assert_eq!(reply["isError"], false, "{reply}");
    let res = &reply["structuredContent"]["result"];
    assert_eq!(res["exact"]["verification"], "inconclusive", "{res}");
    assert_eq!(res["verification"], "inconclusive", "{res}");
    assert!(res["verifications"].as_array().unwrap().iter().any(|r| {
        r["verifier"] == "lean_exact_cert" && r["outcome"]["verdict"] == "inconclusive"
    }));
}

#[test]
fn schedule_submit_preserves_verifications_telemetry_and_counterexample_on_oracle_failure() {
    let wrong_ising = "model Wrong coupling Ising chain
units h = 1
given Λ : periodic chain of L sites
given σ : qubit on vertices(Λ)
given h : energy
given J : small parameter
define H₀ ≔ − h Σ_i σᶻ_i
define V  ≔ − 2 J Σ_i σˣ_i σˣ_{i+1}
define H  ≔ H₀ + V
claim H : Hermitian
expand H_eff ≔ pCUT of H around H₀ to total order 4 in (J)
define e₀ ≔ ⟨vac| H_eff |vac⟩ / L
compare H_eff with free fermions
";
    let mut s = McpSession::new("wrong_ising.weyl", wrong_ising, SessionBudget::default()).unwrap();
    let graph = s.graph_id().to_string();
    let reply = call(
        &mut s,
        1,
        "weyl.schedule.submit",
        json!({
            "schema": "weyl.action/v1",
            "kind": "schedule.submit",
            "graph": graph,
            "plan": [{ "node": "cluster.eval", "params": { "order": 4 } }],
            "budget": { "wall_minutes": 5 }
        }),
    );
    assert_eq!(reply["isError"], false, "{reply}");
    let res = &reply["structuredContent"]["result"];
    assert_eq!(res["status"], "failed", "{res}");
    assert_eq!(res["verification"], "failed", "{res}");
    let verifications = res["verifications"]
        .as_array()
        .expect("verifications preserved on oracle failure");
    assert!(
        verifications.iter().any(|r| {
            r["verifier"] == "free_fermion"
                && r["outcome"]["verdict"] == "fail"
                && r["outcome"]["counterexample"]["kind"] == "coefficient_mismatch"
        }),
        "expected free_fermion failure record with counterexample: {res}"
    );
    assert_eq!(
        res["counterexample"]["kind"], "coefficient_mismatch",
        "{res}"
    );
    assert_eq!(res["counterexample"]["order"], 2, "{res}");
    let run = s.runs().last().expect("recorded failed run");
    assert!(
        !run.telemetry.is_empty(),
        "telemetry must be preserved on PassOutcome::Failed"
    );
    assert!(
        run.telemetry.iter().any(|t| {
            t.node == "oracle.free_fermion"
                && t.oracle
                    .as_ref()
                    .and_then(|o| o.counterexample.as_ref())
                    .is_some()
        }),
        "expected oracle.free_fermion telemetry with counterexample: {:?}",
        run.telemetry
    );
}
