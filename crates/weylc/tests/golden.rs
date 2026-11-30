//! Determinism tests: golden outputs are stored as canonical text with
//! their hash, and every stored session log is replayed; a result that differs from the
//! log by one byte fails.
//!
//! `tests/golden/<name>.jsonl` is a replay log (`weylc mcp --log` format),
//! `<name>.results.txt` the canonical result document of each of its actions, one per
//! line, and `<name>.sha256` the hash of that text. Logs under `tests/golden/nightly/` are
//! replayed by the ignored test. `WEYL_UPDATE_GOLDEN=1 cargo test -p weylc --test golden`
//! records the routine session again (add `-- --ignored` for the nightly one); do that
//! only for a change that is meant to alter results, and review the diff of the text.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use weyl_mcp::SessionBudget;
use weyl_mcp::sha256::sha256_hex;
use weylc::mcp::{McpSession, replay};

const TORIC: &str = include_str!("../../../examples/toric_boundary.weyl");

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

fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("golden")
}

fn updating() -> bool {
    std::env::var_os("WEYL_UPDATE_GOLDEN").is_some()
}

/// Run `plans` in a fresh logged session and store log, results and hash under `stem`.
fn record(stem: &Path, budget: SessionBudget, plans: &[Value]) {
    let sink = Shared::default();
    let mut session = McpSession::new("toric_boundary.weyl", TORIC, budget).unwrap();
    session.log_to(Box::new(sink.clone())).unwrap();
    let mut results = String::new();
    for plan in plans {
        let action = serde_json::from_value(json!({
            "schema": "weyl.action",
            "kind": "schedule.submit",
            "graph": session.graph_id(),
            "plan": plan,
            "rationale": "golden session",
            "budget": {}
        }))
        .unwrap();
        let run = session.submit(action).unwrap();
        results.push_str(&run.result.to_string());
        results.push('\n');
    }
    drop(session);
    std::fs::create_dir_all(stem.parent().unwrap()).unwrap();
    std::fs::write(stem.with_extension("jsonl"), &*sink.0.lock().unwrap()).unwrap();
    std::fs::write(
        stem.with_extension("sha256"),
        sha256_hex(results.as_bytes()) + "\n",
    )
    .unwrap();
    std::fs::write(stem.with_extension("results.txt"), results).unwrap();
}

/// Replay the log at `stem` and compare with the stored text and hash. Returns the
/// result documents.
fn check(stem: &Path) -> Vec<Value> {
    let log = std::fs::File::open(stem.with_extension("jsonl"))
        .unwrap_or_else(|e| panic!("{}: {e}", stem.display()));
    let replayed = replay(std::io::BufReader::new(log)).unwrap();
    assert!(!replayed.is_empty());
    let mut text = String::new();
    for r in &replayed {
        assert!(
            r.matches,
            "{}: action {} did not reproduce its logged hash",
            stem.display(),
            r.seq
        );
        text.push_str(&r.result.to_string());
        text.push('\n');
    }
    let golden = std::fs::read_to_string(stem.with_extension("results.txt")).unwrap();
    assert_eq!(
        text,
        golden,
        "{}: results differ from the golden text",
        stem.display()
    );
    let hash = std::fs::read_to_string(stem.with_extension("sha256")).unwrap();
    assert_eq!(
        sha256_hex(text.as_bytes()),
        hash.trim(),
        "{}",
        stem.display()
    );
    replayed.into_iter().map(|r| r.result).collect()
}

/// The routine golden session: the same orders under two schedules, and a plan the kernel
/// turns down.
fn routine_plans() -> Vec<Value> {
    vec![
        json!([
            { "node": "cluster.eval", "params": { "order": 8, "alt_order": 4 } },
            { "node": "oracle.ed", "params": { "size_l": 6 } }
        ]),
        json!([
            { "node": "cluster.eval", "params": {
                "order": 8, "alt_order": 4, "primes": 6, "shard": "by_cluster_length", "threads": 3
            } },
            { "node": "oracle.ed", "params": { "size_l": 6 } }
        ]),
        json!([
            { "node": "pcut.coeffs", "params": { "max_order": 4, "n_set": [-1, 0, 1] } }
        ]),
    ]
}

#[test]
fn golden_session_replays_byte_for_byte() {
    let stem = golden_dir().join("toric_boundary");
    if updating() {
        record(&stem, SessionBudget::default(), &routine_plans());
    }
    // A golden log of another program version proves nothing about this one.
    let log = std::fs::read_to_string(stem.with_extension("jsonl")).unwrap();
    let header: Value = serde_json::from_str(log.lines().next().unwrap()).unwrap();
    assert_eq!(
        header["source"], TORIC,
        "examples/toric_boundary.weyl changed; record the golden session again"
    );

    let results = check(&stem);
    assert_eq!(results.len(), 3);
    // Both schedules were accepted by both oracles and published the same series.
    for r in &results[..2] {
        assert_eq!(r["status"], "completed");
        let verdicts = r["verdicts"].as_array().unwrap();
        assert_eq!(verdicts.len(), 2, "{verdicts:?}");
        assert!(
            verdicts.iter().all(|v| v["verdict"] == "pass"),
            "{verdicts:?}"
        );
    }
    assert_eq!(results[0]["series"], results[1]["series"]);
    assert_eq!(results[0]["estimates"], results[1]["estimates"]);
    assert_eq!(results[2]["status"], "failed");
}

#[test]
fn a_golden_text_edited_by_hand_is_detected() {
    // The hash file pins the text: a coefficient changed in the stored results without a
    // new recording does not go unnoticed even if the log were edited to match.
    let stem = golden_dir().join("toric_boundary");
    let golden = std::fs::read_to_string(stem.with_extension("results.txt")).unwrap();
    let hash = std::fs::read_to_string(stem.with_extension("sha256")).unwrap();
    assert_eq!(sha256_hex(golden.as_bytes()), hash.trim());
    let tampered = golden.replacen("-1/64", "-1/65", 1);
    assert_ne!(
        tampered, golden,
        "the golden text has the Stage A coefficient −1/64"
    );
    assert_ne!(sha256_hex(tampered.as_bytes()), hash.trim());
}

/// Every nightly log: the benchmark as written (Stage A to O(x¹⁵), Stage B to total order
/// 10, ED on L = 12), replayed and compared.
#[test]
#[ignore = "nightly: replays the full benchmark, about 25 minutes"]
fn nightly_logs_replay_byte_for_byte() {
    let dir = golden_dir().join("nightly");
    if updating() {
        let budget = SessionBudget {
            wall_minutes: 120,
            cpu_hours: 32.0,
            ..SessionBudget::default()
        };
        // A plan that overrides nothing: every node runs as the program states it.
        let as_written = json!([{ "node": "cluster.eval", "params": {} }]);
        record(&dir.join("toric_boundary.full"), budget, &[as_written]);
    }
    let mut logs: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "jsonl"))
        .collect();
    logs.sort();
    assert!(!logs.is_empty(), "no nightly logs in {}", dir.display());
    for log in logs {
        let results = check(&log.with_extension(""));
        for r in &results {
            assert_eq!(r["status"], "completed", "{}", log.display());
        }
    }
}
