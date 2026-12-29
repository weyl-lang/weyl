//! The append-only replay log.
//!
//! Every accepted action is written with a timestamp, the hash of its input and the hash
//! of its result. The log carries the source text, so `weylc replay <log>` needs nothing
//! else to reproduce the run without an LLM. Timestamps and timings are records, not
//! inputs: the result of an action is a function of the source, the session state before
//! it, and the action.

use std::collections::BTreeMap;
use std::io::{BufRead, Write};

use serde::{Deserialize, Serialize};

use crate::{ActionEnvelope, SessionBudget};
use weyl_syntax::sha256_hex;

pub const REPLAY_SCHEMA: &str = "weyl.replay";

/// Shape of the canonical result hashed by the writer. Older logs do not
/// bind SW observables, projected models or spectral errors.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResultFormat {
    #[default]
    Legacy,
    V2,
}

/// First line of a log: what the session was started on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayHeader {
    pub schema: String,
    #[serde(default)]
    pub result_format: ResultFormat,
    pub source_name: String,
    pub source: String,
    pub source_sha256: String,
    pub session_budget: SessionBudget,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub data_files: BTreeMap<String, String>,
}

impl ReplayHeader {
    pub fn new(source_name: &str, source: &str, session_budget: SessionBudget) -> Self {
        Self {
            schema: REPLAY_SCHEMA.to_string(),
            result_format: ResultFormat::V2,
            source_name: source_name.to_string(),
            source: source.to_string(),
            source_sha256: sha256_hex(source.as_bytes()),
            session_budget,
            data_files: BTreeMap::new(),
        }
    }

    pub fn with_data_files(mut self, data_files: BTreeMap<String, String>) -> Self {
        self.data_files = data_files;
        self
    }
}

/// One accepted action.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayEntry {
    /// Deterministic order decisions and external numerical provenance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prediction_trace: Option<serde_json::Value>,
    pub seq: u64,
    /// Milliseconds since the Unix epoch when the action was accepted.
    pub unix_ms: u64,
    /// Hash of the source hash, the previous entry's result hash, and the action.
    pub input_sha256: String,
    pub action: ActionEnvelope,
    /// For `rewrite.propose`: the proposed SIR model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate: Option<serde_json::Value>,
    pub run_id: String,
    /// Hash of the action's canonical result document.
    pub result_sha256: String,
}

/// The input hash of an action: it chains the source and everything accepted before it.
pub fn input_hash(
    source_sha256: &str,
    previous_result_sha256: &str,
    action: &ActionEnvelope,
    candidate: Option<&serde_json::Value>,
) -> String {
    let doc = serde_json::json!({
        "source": source_sha256,
        "previous": previous_result_sha256,
        "action": action,
        "candidate": candidate,
    });
    sha256_hex(doc.to_string().as_bytes())
}

/// Writes a log, one JSON document per line, flushing after each.
pub struct ReplayWriter<W: Write> {
    out: W,
}

impl<W: Write> ReplayWriter<W> {
    pub fn start(mut out: W, header: &ReplayHeader) -> std::io::Result<Self> {
        writeln!(out, "{}", serde_json::to_string(header)?)?;
        out.flush()?;
        Ok(Self { out })
    }

    pub fn append(&mut self, entry: &ReplayEntry) -> std::io::Result<()> {
        writeln!(self.out, "{}", serde_json::to_string(entry)?)?;
        self.out.flush()
    }
}

/// Read a whole log.
pub fn read_log(input: impl BufRead) -> Result<(ReplayHeader, Vec<ReplayEntry>), String> {
    let mut lines = input.lines();
    let first = lines
        .next()
        .ok_or("empty replay log")?
        .map_err(|e| e.to_string())?;
    let header: ReplayHeader =
        serde_json::from_str(&first).map_err(|e| format!("replay log header: {e}"))?;
    if header.schema != REPLAY_SCHEMA {
        return Err(format!(
            "unsupported replay schema `{}`, expected `{REPLAY_SCHEMA}`",
            header.schema
        ));
    }
    if sha256_hex(header.source.as_bytes()) != header.source_sha256 {
        return Err("the source text in the log does not match its recorded hash".to_string());
    }
    let mut entries = Vec::new();
    for (n, line) in lines.enumerate() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let entry: ReplayEntry = serde_json::from_str(&line)
            .map_err(|e| format!("replay log entry on line {}: {e}", n + 2))?;
        if entry.seq != entries.len() as u64 + 1 {
            return Err(format!(
                "replay log entry on line {} has sequence number {}, expected {}",
                n + 2,
                entry.seq,
                entries.len() + 1
            ));
        }
        entries.push(entry);
    }
    Ok((header, entries))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ACTION_SCHEMA, ActionBudget, ActionKind};

    fn action() -> ActionEnvelope {
        ActionEnvelope {
            targets: Vec::new(),
            schema: ACTION_SCHEMA.into(),
            kind: ActionKind::ScheduleSubmit,
            graph: "g@000000".into(),
            plan: vec![],
            rationale: None,
            budget: ActionBudget::default(),
        }
    }

    #[test]
    fn log_round_trips_and_checks_its_integrity() {
        let header = ReplayHeader::new("a.weyl", "model X\n", SessionBudget::default());
        let mut buf = Vec::new();
        let mut w = ReplayWriter::start(&mut buf, &header).unwrap();
        let entry = ReplayEntry {
            prediction_trace: None,
            seq: 1,
            unix_ms: 7,
            input_sha256: input_hash(&header.source_sha256, "", &action(), None),
            action: action(),
            candidate: None,
            run_id: "r-000001".into(),
            result_sha256: "00".into(),
        };
        w.append(&entry).unwrap();
        let (h, entries) = read_log(buf.as_slice()).unwrap();
        assert_eq!(h, header);
        assert_eq!(entries, vec![entry.clone()]);

        // A tampered source or a gap in the sequence is refused.
        let text = String::from_utf8(buf).unwrap();
        assert!(read_log(text.replace("model X", "model Y").as_bytes()).is_err());
        assert!(read_log(text.replace("\"seq\":1", "\"seq\":2").as_bytes()).is_err());
    }

    #[test]
    fn input_hash_chains_the_history() {
        let a = input_hash("s", "", &action(), None);
        assert_ne!(a, input_hash("s", "previous", &action(), None));
        assert_ne!(a, input_hash("t", "", &action(), None));
        assert_eq!(a, input_hash("s", "", &action(), None));
    }
}
