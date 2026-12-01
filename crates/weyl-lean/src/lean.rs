//! Running Lean.
//!
//! The Lean kernel is the only judge of a proof. Every check starts a fresh `lean`
//! process on a whole file inside the pinned project (`lean/` in the repository: fixed
//! Lean toolchain, fixed Mathlib commit), and a proof is accepted only if the file
//! elaborates without errors **and** `#print axioms` reports nothing beyond Lean's three
//! standard axioms and the citations the theorem declared. `sorry` and `native_decide`
//! are refused twice: textually before Lean runs, and through the axioms they leave
//! behind (`sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

/// The axioms every Lean development may use.
pub const STANDARD_AXIOMS: [&str; 3] = ["propext", "Classical.choice", "Quot.sound"];

/// Words that may not occur in a proof or a tactic.
const FORBIDDEN: [&str; 9] = [
    "sorry",
    "admit",
    "native_decide",
    "ofReduceBool",
    "trustCompiler",
    "implemented_by",
    "unsafe",
    "axiom",
    "stop",
];

/// The forbidden word a piece of Lean text contains, if any.
pub fn forbidden_word(text: &str) -> Option<&'static str> {
    let is_ident = |c: char| c.is_alphanumeric() || c == '_' || c == '\'';
    FORBIDDEN.into_iter().find(|word| {
        text.match_indices(word).any(|(at, _)| {
            let before = text[..at].chars().next_back().is_none_or(|c| !is_ident(c));
            let after = text[at + word.len()..]
                .chars()
                .next()
                .is_none_or(|c| !is_ident(c));
            before && after
        })
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
    Info,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeanMessage {
    pub severity: Severity,
    /// 1-based line in the checked file; 0 for output without a position.
    pub line: u32,
    pub text: String,
}

/// What one run of Lean printed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeanOutput {
    pub success: bool,
    pub messages: Vec<LeanMessage>,
}

impl LeanOutput {
    pub fn errors(&self) -> impl Iterator<Item = &LeanMessage> {
        self.messages
            .iter()
            .filter(|m| m.severity == Severity::Error)
    }

    pub fn infos(&self) -> impl Iterator<Item = &LeanMessage> {
        self.messages
            .iter()
            .filter(|m| m.severity == Severity::Info)
    }

    /// The first error, shortened to its first lines.
    pub fn first_error(&self) -> Option<String> {
        self.errors().next().map(|m| {
            let head: Vec<&str> = m.text.lines().take(12).collect();
            format!("line {}: {}", m.line, head.join("\n"))
        })
    }

    /// The axioms `#print axioms name` reported: `Some(vec![])` for none, `None` if the
    /// report is missing.
    pub fn axioms_of(&self, name: &str) -> Option<Vec<String>> {
        let none = format!("'{name}' does not depend on any axioms");
        let some = format!("'{name}' depends on axioms: [");
        for m in self.infos() {
            let flat = m.text.replace('\n', " ");
            if flat.contains(&none) {
                return Some(Vec::new());
            }
            if let Some(at) = flat.find(&some) {
                let rest = &flat[at + some.len()..];
                let list = &rest[..rest.find(']')?];
                return Some(
                    list.split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect(),
                );
            }
        }
        None
    }
}

/// The pinned Lean project.
#[derive(Debug, Clone)]
pub struct LeanProject {
    dir: PathBuf,
}

static COUNTER: AtomicU64 = AtomicU64::new(0);

impl LeanProject {
    /// The project at `WEYL_LEAN_DIR`; else `lean/` beside the `bin/` that holds the
    /// running executable (the layout of a release archive); else `lean/` of the
    /// repository this crate was built from.
    pub fn discover() -> Self {
        let installed = || {
            let exe = std::env::current_exe().ok()?.canonicalize().ok()?;
            let dir = exe.parent()?.parent()?.join("lean");
            dir.join("lakefile.toml").is_file().then_some(dir)
        };
        let dir = std::env::var_os("WEYL_LEAN_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(installed)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../lean"));
        Self { dir }
    }

    pub fn at(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Why Lean cannot be used here, if it cannot: no `lake`, no project, or Mathlib and
    /// `WeylLib` not built (`lake exe cache get && lake build` in the project).
    pub fn unavailable(&self) -> Option<String> {
        if !self.dir.join("lakefile.toml").is_file() {
            return Some(format!("no Lean project at {}", self.dir.display()));
        }
        if !self
            .dir
            .join(".lake/packages/mathlib/.lake/build/lib")
            .is_dir()
        {
            return Some(format!(
                "Mathlib is not built: run `lake exe cache get` in {}",
                self.dir.display()
            ));
        }
        if !self
            .dir
            .join(".lake/build/lib/lean/WeylLib.olean")
            .is_file()
        {
            return Some(format!(
                "WeylLib is not built: run `lake build` in {}",
                self.dir.display()
            ));
        }
        match Command::new("lake").arg("--version").output() {
            Ok(out) if out.status.success() => None,
            _ => Some("`lake` is not on the PATH".to_string()),
        }
    }

    /// The Lean toolchain and the Mathlib commit the project pins.
    pub fn versions(&self) -> (String, String) {
        let toolchain =
            std::fs::read_to_string(self.dir.join("lean-toolchain")).unwrap_or_default();
        let lakefile = std::fs::read_to_string(self.dir.join("lakefile.toml")).unwrap_or_default();
        let rev = lakefile
            .lines()
            .find_map(|l| l.trim().strip_prefix("rev = "))
            .unwrap_or_default()
            .trim_matches('"')
            .to_string();
        (toolchain.trim().to_string(), rev)
    }

    /// Elaborate `source` as a file of its own in a fresh Lean process.
    pub fn run(&self, source: &str) -> Result<LeanOutput, String> {
        let generated = self.dir.join("Generated");
        std::fs::create_dir_all(&generated).map_err(|e| e.to_string())?;
        let stem = format!(
            "Check_{}_{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        );
        let relative = format!("Generated/{stem}.lean");
        let path = self.dir.join(&relative);
        std::fs::write(&path, source).map_err(|e| e.to_string())?;
        let output = Command::new("lake")
            .args(["env", "lean", &relative])
            .current_dir(&self.dir)
            .output();
        let _ = std::fs::remove_file(&path);
        let output = output.map_err(|e| format!("could not start `lake`: {e}"))?;
        let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
        text.push_str(&String::from_utf8_lossy(&output.stderr));
        Ok(LeanOutput {
            success: output.status.success(),
            messages: parse_messages(&text, &relative),
        })
    }
}

/// Split Lean's output into messages. Errors and warnings start with
/// `file:line:col: severity`; anything else is informational output (`#print axioms`,
/// `trace_state`), which continues until the next positioned line.
fn parse_messages(text: &str, file: &str) -> Vec<LeanMessage> {
    let prefix = format!("{file}:");
    let mut messages: Vec<LeanMessage> = Vec::new();
    for line in text.lines() {
        let positioned = line.strip_prefix(&prefix).and_then(|rest| {
            let mut parts = rest.splitn(3, ':');
            let line_no: u32 = parts.next()?.parse().ok()?;
            let _col: u32 = parts.next()?.parse().ok()?;
            let body = parts.next()?.trim_start();
            let (severity, body) = if let Some(b) = body.strip_prefix("error") {
                (Severity::Error, b)
            } else if let Some(b) = body.strip_prefix("warning") {
                (Severity::Warning, b)
            } else {
                (Severity::Info, body.strip_prefix("info")?)
            };
            // `error(lean.someKind): text` or `error: text`.
            let body = match body.strip_prefix('(') {
                Some(tagged) => tagged.split_once("):").map_or(tagged, |(_, b)| b),
                None => body.strip_prefix(':').unwrap_or(body),
            };
            Some((severity, line_no, body.trim_start().to_string()))
        });
        match positioned {
            Some((severity, line, text)) => messages.push(LeanMessage {
                severity,
                line,
                text,
            }),
            None => match messages.last_mut() {
                // Unpositioned output after a positioned message of another kind starts
                // a new informational message only if it does not look like a continuation.
                Some(last)
                    if last.severity != Severity::Info
                        && (line.starts_with(' ')
                            || line.is_empty()
                            || !line.starts_with('\'')) =>
                {
                    last.text.push('\n');
                    last.text.push_str(line);
                }
                Some(last)
                    if last.severity == Severity::Info
                        && last.line == 0
                        && !line.starts_with('\'') =>
                {
                    last.text.push('\n');
                    last.text.push_str(line);
                }
                _ => messages.push(LeanMessage {
                    severity: Severity::Info,
                    line: 0,
                    text: line.to_string(),
                }),
            },
        }
    }
    messages
}

/// Axioms outside the standard three and the given citations.
pub fn foreign_axioms(axioms: &[String], cited: &[String]) -> Vec<String> {
    axioms
        .iter()
        .filter(|a| !STANDARD_AXIOMS.contains(&a.as_str()) && !cited.contains(a))
        .cloned()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forbidden_words_are_whole_words() {
        assert_eq!(forbidden_word("exact foo"), None);
        assert_eq!(forbidden_word("simp; sorry"), Some("sorry"));
        assert_eq!(forbidden_word("native_decide"), Some("native_decide"));
        assert_eq!(forbidden_word("decide +kernel"), None);
        assert_eq!(forbidden_word("exact sorry_free_lemma"), None);
        assert_eq!(forbidden_word("exact Classical.axiomOfChoice"), None);
        assert_eq!(forbidden_word("axiom cheat : False"), Some("axiom"));
        assert_eq!(forbidden_word("(by admit)"), Some("admit"));
    }

    #[test]
    fn output_is_split_into_messages() {
        let text = "Generated/X.lean:4:27: error(lean.synthInstanceFailed): failed to synthesize\n  DecidablePred fun x => x ∈ ⊤\n\nHint: something\nGenerated/X.lean:9:0: warning: declaration uses 'sorry'\n'foo' depends on axioms: [propext,\n Classical.choice]\n'bar' does not depend on any axioms\nGenerated/X.lean:12:2: error: unsolved goals\n⊢ 1 = 2\n";
        let messages = parse_messages(text, "Generated/X.lean");
        let out = LeanOutput {
            success: false,
            messages,
        };
        assert_eq!(out.errors().count(), 2);
        assert!(
            out.first_error()
                .unwrap()
                .starts_with("line 4: failed to synthesize")
        );
        assert_eq!(
            out.axioms_of("foo"),
            Some(vec!["propext".to_string(), "Classical.choice".to_string()])
        );
        assert_eq!(out.axioms_of("bar"), Some(Vec::new()));
        assert_eq!(out.axioms_of("baz"), None);
        assert!(out.errors().nth(1).unwrap().text.contains("⊢ 1 = 2"));
        assert_eq!(
            foreign_axioms(
                &[
                    "propext".to_string(),
                    "sorryAx".to_string(),
                    "cited".to_string()
                ],
                &["cited".to_string()]
            ),
            ["sorryAx"]
        );
    }
}
