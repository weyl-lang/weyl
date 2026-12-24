//! Running Lean.
//!
//! The Lean kernel is the only judge of a proof. Uncached checks start a fresh `lean`
//! process on a whole file inside the pinned project (`lean/` in the repository: fixed
//! Lean toolchain, fixed Mathlib commit), and a proof is accepted only if the file
//! elaborates without errors **and** `#print axioms` reports nothing beyond Lean's three
//! standard axioms and the citations the theorem declared. `sorry` and `native_decide`
//! are refused twice: textually before Lean runs, and through the axioms they leave
//! behind (`sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`).
//!
//! Audited successes and goal reads have separate content-addressed caches. Set
//! `WEYL_LEAN_CACHE` to choose the directory (default `.lake/weyl-proof-cache`), or
//! `WEYL_LEAN_NO_CACHE=1` to disable it. Keys cover the checked file, the toolchain,
//! lakefile and manifest, every `WeylLib` source and the built `.olean` hashes; every
//! entry read is re-audited. Whoever can write the cache directory can still forge an
//! entry, so it belongs to the trusted base like the `.lake` build it sits in.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use weyl_syntax::sha256_hex;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Severity {
    Error,
    Warning,
    Info,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeanMessage {
    pub severity: Severity,
    /// 1-based line in the checked file; 0 for output without a position.
    pub line: u32,
    pub text: String,
}

/// What one run of Lean printed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
        self.infos()
            .filter_map(axiom_report)
            .filter(|(n, _)| *n == name)
            .last()
            .map(|(_, axioms)| axioms)
    }
}

fn axiom_report(message: &LeanMessage) -> Option<(&str, Vec<String>)> {
    let report = message.text.trim().strip_prefix('\'')?;
    if let Some(name) = report.strip_suffix("' does not depend on any axioms") {
        return Some((name, Vec::new()));
    }
    let (name, list) = report.split_once("' depends on axioms: [")?;
    let axioms = list
        .strip_suffix(']')?
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    Some((name, axioms))
}

/// Cached `lake env` resolution so subsequent Lean checks invoke `lean` directly
/// without spawning `lake` to re-parse `lakefile.toml` and `lake-manifest.json`.
#[derive(Debug, Clone)]
struct LeanEnv {
    lean_bin: PathBuf,
    lean_path: String,
    lean_src_path: Option<String>,
}

/// The pinned Lean project.
#[derive(Debug, Clone)]
pub struct LeanProject {
    dir: PathBuf,
    // One-use results distributed from a batch to its ordinary reporting paths.
    batch_results: Arc<Mutex<BTreeMap<String, LeanOutput>>>,
    // Lazily resolved `lean` binary and `LEAN_PATH` / `LEAN_SRC_PATH` from `lake env`.
    lean_env: Arc<Mutex<Option<Option<LeanEnv>>>>,
}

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
        Self::at(dir)
    }

    pub fn at(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            batch_results: Arc::default(),
            lean_env: Arc::default(),
        }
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

    /// Everything a check depends on besides the checked file: the toolchain, the
    /// lakefile and lake manifest (which pin Mathlib), every library source, and the
    /// built library `.olean`s Lean actually loads (through lake's content hashes).
    /// A source edit without a rebuild, or a rebuild without an edit, both change it.
    fn library_fingerprint(&self) -> Option<Vec<(String, Vec<u8>)>> {
        fn walk(dir: &Path, keep: &dyn Fn(&Path) -> bool, out: &mut Vec<PathBuf>) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            for path in entries.filter_map(Result::ok).map(|e| e.path()) {
                if path.is_dir() {
                    walk(&path, keep, out);
                } else if keep(&path) {
                    out.push(path);
                }
            }
        }
        let has_extension =
            |ext: &'static str| move |p: &Path| p.extension().is_some_and(|e| e == ext);
        let build = self.dir.join(".lake/build/lib/lean");
        let mut files = Vec::new();
        walk(
            &self.dir.join("WeylLib"),
            &has_extension("lean"),
            &mut files,
        );
        walk(&build.join("WeylLib"), &has_extension("hash"), &mut files);
        files.extend(
            ["lakefile.toml", "lake-manifest.json", "WeylLib.lean"]
                .map(|f| self.dir.join(f))
                .into_iter()
                .chain([build.join("WeylLib.olean.hash")])
                .filter(|p| p.is_file()),
        );
        files.sort();
        let mut inputs = vec![(
            "lean-toolchain".to_string(),
            std::fs::read(self.dir.join("lean-toolchain")).ok()?,
        )];
        for path in files {
            let name = path
                .strip_prefix(&self.dir)
                .ok()?
                .to_string_lossy()
                .into_owned();
            inputs.push((name, std::fs::read(&path).ok()?));
        }
        Some(inputs)
    }

    /// Fingerprint scoped to the transitive `WeylLib.*` import closure of `source`.
    ///
    /// If `source` explicitly imports specific `WeylLib.<Mod>` modules (and not the
    /// umbrella `WeylLib`), only those modules and their transitive `WeylLib` dependencies
    /// are hashed alongside the toolchain and Lake manifests, so editing unrelated modules
    /// (e.g. `WeylLib/Scaling.lean` or `WeylLib/Metatheory.lean`) does not invalidate the
    /// cache. When `source` imports the umbrella `WeylLib` or has no `WeylLib.*` imports,
    /// falls back to the full [`Self::library_fingerprint`].
    fn library_fingerprint_for(&self, source: &str) -> Option<Vec<(String, Vec<u8>)>> {
        let roots = direct_weyl_imports(source);
        if roots.is_empty() || roots.iter().any(|m| m == "WeylLib") {
            return self.library_fingerprint();
        }
        let mut closure = std::collections::BTreeSet::new();
        let mut queue: std::collections::VecDeque<String> = roots.into_iter().collect();
        while let Some(module) = queue.pop_front() {
            if module == "WeylLib" {
                return self.library_fingerprint();
            }
            if !closure.insert(module.clone()) {
                continue;
            }
            let rel_lean = module.replace('.', "/") + ".lean";
            let lean_path = self.dir.join(&rel_lean);
            if let Ok(text) = std::fs::read_to_string(&lean_path) {
                for dep in direct_weyl_imports(&text) {
                    if !closure.contains(&dep) {
                        queue.push_back(dep);
                    }
                }
            }
        }
        let build = self.dir.join(".lake/build/lib/lean");
        let mut files: Vec<PathBuf> = ["lakefile.toml", "lake-manifest.json"]
            .map(|f| self.dir.join(f))
            .into_iter()
            .filter(|p| p.is_file())
            .collect();
        for module in &closure {
            let rel = module.replace('.', "/");
            let lean_file = self.dir.join(format!("{rel}.lean"));
            if lean_file.is_file() {
                files.push(lean_file);
            }
            let hash_file = build.join(format!("{rel}.olean.hash"));
            if hash_file.is_file() {
                files.push(hash_file);
            }
        }
        files.sort();
        files.dedup();
        let mut inputs = vec![(
            "lean-toolchain".to_string(),
            std::fs::read(self.dir.join("lean-toolchain")).ok()?,
        )];
        for path in files {
            let name = path
                .strip_prefix(&self.dir)
                .ok()?
                .to_string_lossy()
                .into_owned();
            inputs.push((name, std::fs::read(&path).ok()?));
        }
        Some(inputs)
    }

    /// Digest of [`Self::library_fingerprint`]: it changes exactly when a check of the
    /// same source may change its result. `None` when the library is not installed.
    pub fn library_revision(&self) -> Option<String> {
        Some(sha256_hex(
            &serde_json::to_vec(&self.library_fingerprint()?).ok()?,
        ))
    }

    fn cache_key(&self, source: &str, mode: &str) -> Option<String> {
        let inputs = (self.library_fingerprint_for(source)?, source, mode);
        Some(sha256_hex(&serde_json::to_vec(&inputs).ok()?))
    }

    fn cache_path(&self, key: &str) -> Option<PathBuf> {
        if std::env::var_os("WEYL_LEAN_NO_CACHE").is_some_and(|v| v == "1") {
            return None;
        }
        let root = std::env::var_os("WEYL_LEAN_CACHE")
            .map(PathBuf::from)
            .unwrap_or_else(|| self.dir.join(".lake/weyl-proof-cache"));
        Some(root.join(format!("{key}.json")))
    }

    /// A stored result under `key`, if it still passes `accept`. One-use batch results
    /// come first; the disk cache is re-audited on every read, so an entry is only ever
    /// a shortcut to a result the same audit would accept.
    fn recall(&self, key: &str, accept: &dyn Fn(&LeanOutput) -> bool) -> Option<LeanOutput> {
        let remembered = self.batch_results.lock().ok()?.remove(key);
        remembered
            .or_else(|| {
                let bytes = std::fs::read(self.cache_path(key)?).ok()?;
                serde_json::from_slice(&bytes).ok()
            })
            .filter(|out| clean(out) && accept(out))
    }

    /// Write through a process-unique temporary file and an atomic rename, so that
    /// concurrent checks never observe a partial entry.
    fn store(&self, key: &str, output: &LeanOutput) {
        let Some(path) = self.cache_path(key) else {
            return;
        };
        let Ok(bytes) = serde_json::to_vec(output) else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent)
                .and_then(|_| tempfile::NamedTempFile::new_in(parent))
                .and_then(|mut file| {
                    file.write_all(&bytes)?;
                    file.persist(&path).map_err(|e| e.error)
                });
        }
    }

    fn proof_mode(names: &[String], cited: &[String]) -> String {
        serde_json::to_string(&("proof", names, cited)).expect("plain data")
    }

    /// An audited result for `source` from the batch or disk cache, without running Lean.
    pub(crate) fn recall_verified(&self, source: &str, names: &[String]) -> Option<LeanOutput> {
        let key = self.cache_key(source, &Self::proof_mode(names, &[]))?;
        self.recall(&key, &|out| audited(out, names, &[]))
    }

    /// Hand a result checked as part of a batch to later checks of `source` alone. It is
    /// kept only if it passes the same audit as a direct check.
    pub(crate) fn remember_verified(&self, source: &str, names: &[String], output: &LeanOutput) {
        if !audited(output, names, &[]) {
            return;
        }
        let Some(key) = self.cache_key(source, &Self::proof_mode(names, &[])) else {
            return;
        };
        if let Ok(mut results) = self.batch_results.lock() {
            results.insert(key.clone(), output.clone());
        }
        self.store(&key, output);
    }

    fn cached_run_with(
        &self,
        source: &str,
        mode: &str,
        accept: impl Fn(&LeanOutput) -> bool,
        run: impl FnOnce() -> Result<LeanOutput, String>,
    ) -> Result<LeanOutput, String> {
        let key = self.cache_key(source, mode);
        if let Some(output) = key.as_deref().and_then(|k| self.recall(k, &accept)) {
            return Ok(output);
        }
        let output = run()?;
        if let Some(key) = key.filter(|_| clean(&output) && accept(&output)) {
            self.store(&key, &output);
        }
        Ok(output)
    }

    /// Goal reads, cached separately from kernel-verified final proofs.
    pub fn goals(&self, source: &str) -> Result<LeanOutput, String> {
        self.cached_run_with(source, "goals", |_| true, || self.run(source))
    }

    /// Check `source` and audit `names`; only a successful check whose every name has a
    /// complete axiom report within the standard axioms and `cited` is cached.
    pub fn verified(
        &self,
        source: &str,
        names: &[String],
        cited: &[String],
    ) -> Result<LeanOutput, String> {
        self.cached_run_with(
            source,
            &Self::proof_mode(names, cited),
            |out| audited(out, names, cited),
            || self.run(source),
        )
    }

    pub(crate) fn certify(&self, source: &str, names: &[String]) -> Result<(), String> {
        let output = self.verified(source, names, &[])?;
        match audit_error(&output, names, &[]) {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Resolve `lean` binary and `LEAN_PATH` / `LEAN_SRC_PATH` from `lake env` once and
    /// cache them for subsequent invocations.
    fn resolve_lean_env(&self) -> Option<LeanEnv> {
        if let Ok(guard) = self.lean_env.lock()
            && let Some(cached) = guard.as_ref()
        {
            return cached.clone();
        }
        let resolved = Command::new("lake")
            .args([
                "env",
                "sh",
                "-c",
                "printf '%s\\n%s\\n%s\\n' \"$(command -v lean)\" \"$LEAN_PATH\" \"$LEAN_SRC_PATH\"",
            ])
            .current_dir(&self.dir)
            .output()
            .ok()
            .filter(|out| out.status.success())
            .and_then(|out| {
                let text = String::from_utf8_lossy(&out.stdout);
                let mut lines = text.lines();
                let bin = lines.next()?.trim();
                let lean_path = lines.next()?.trim();
                let lean_src_path = lines
                    .next()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned);
                if bin.is_empty() || lean_path.is_empty() {
                    return None;
                }
                Some(LeanEnv {
                    lean_bin: PathBuf::from(bin),
                    lean_path: lean_path.to_string(),
                    lean_src_path,
                })
            });
        if let Ok(mut guard) = self.lean_env.lock() {
            *guard = Some(resolved.clone());
        }
        resolved
    }

    /// Elaborate `source` as a file of its own in a fresh Lean process, invoking `lean`
    /// directly with the cached `LEAN_PATH` when available (falling back to `lake env lean`).
    pub fn run(&self, source: &str) -> Result<LeanOutput, String> {
        let generated = self.dir.join("Generated");
        std::fs::create_dir_all(&generated).map_err(|e| e.to_string())?;
        let mut file = tempfile::Builder::new()
            .prefix("Check_")
            .suffix(".lean")
            .tempfile_in(&generated)
            .map_err(|e| e.to_string())?;
        file.write_all(source.as_bytes())
            .map_err(|e| e.to_string())?;
        let name = file
            .path()
            .file_name()
            .expect("generated Lean file")
            .to_string_lossy();
        let relative = format!("Generated/{name}");
        let output = if let Some(env) = self.resolve_lean_env() {
            let mut cmd = Command::new(&env.lean_bin);
            cmd.arg(&relative)
                .env("LEAN_PATH", &env.lean_path)
                .current_dir(&self.dir);
            if let Some(src_path) = &env.lean_src_path {
                cmd.env("LEAN_SRC_PATH", src_path);
            }
            cmd.output()
        } else {
            Command::new("lake")
                .args(["env", "lean", &relative])
                .current_dir(&self.dir)
                .output()
        };
        let output = output.map_err(|e| format!("could not start `lean`/`lake`: {e}"))?;
        let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
        text.push_str(&String::from_utf8_lossy(&output.stderr));
        Ok(LeanOutput {
            success: output.status.success(),
            messages: parse_messages(&text, &relative),
        })
    }
}

/// Extract direct `WeylLib` / `WeylLib.<Sub>` module names from `import` lines in `source`.
fn direct_weyl_imports(source: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in source.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("import ") else {
            continue;
        };
        let module = rest.split_whitespace().next().unwrap_or("");
        if module == "WeylLib" || module.starts_with("WeylLib.") {
            out.push(module.to_string());
        }
    }
    out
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

pub(crate) fn decide(source: &mut String, names: &mut Vec<String>, name: String, goal: &str) {
    use std::fmt::Write;
    writeln!(
        source,
        "theorem {name} : {goal} = true := by decide +kernel\n#print axioms {name}"
    )
    .unwrap();
    names.push(name);
}

/// Lean finished without errors.
fn clean(output: &LeanOutput) -> bool {
    output.success && output.errors().next().is_none()
}

/// Lean finished without errors and every name in a nonempty list has an axiom report
/// within the standard axioms and `cited`.
pub fn audited(output: &LeanOutput, names: &[String], cited: &[String]) -> bool {
    audit_error(output, names, cited).is_none()
}

pub fn audit_error(output: &LeanOutput, names: &[String], cited: &[String]) -> Option<String> {
    if !clean(output) {
        return Some(
            output
                .first_error()
                .unwrap_or_else(|| "Lean exited unsuccessfully".into()),
        );
    }
    if names.is_empty() {
        return Some("empty Lean certificate".into());
    }
    let reports: BTreeMap<_, _> = output.infos().filter_map(axiom_report).collect();
    names.iter().find_map(|n| {
        let Some(axioms) = reports.get(n.as_str()) else {
            return Some(format!("missing axiom report for {n}"));
        };
        let foreign = foreign_axioms(axioms, cited);
        (!foreign.is_empty()).then(|| format!("{n} depends on {}", foreign.join(", ")))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsuccessful_and_unaudited_outputs_are_never_saved() {
        let scratch = tempfile::tempdir().unwrap();
        let dir = scratch.path();
        std::fs::create_dir_all(dir.join("WeylLib")).unwrap();
        std::fs::write(dir.join("lean-toolchain"), "test").unwrap();
        let project = LeanProject::at(dir);
        for (success, report) in [
            (false, "'x' does not depend on any axioms"),
            (true, ""),
            (true, "'x' depends on axioms: [sorryAx]"),
        ] {
            let calls = std::cell::Cell::new(0);
            for _ in 0..2 {
                project
                    .cached_run_with(
                        "invalid",
                        "test",
                        |out| {
                            out.axioms_of("x")
                                .is_some_and(|a| foreign_axioms(&a, &[]).is_empty())
                        },
                        || {
                            calls.set(calls.get() + 1);
                            Ok(LeanOutput {
                                success,
                                messages: vec![LeanMessage {
                                    severity: Severity::Info,
                                    line: 0,
                                    text: report.into(),
                                }],
                            })
                        },
                    )
                    .unwrap();
            }
            assert_eq!(calls.get(), 2);
        }
    }

    #[test]
    fn cache_fingerprint_ignores_unimported_modules() {
        let scratch = tempfile::tempdir().unwrap();
        let dir = scratch.path();
        std::fs::create_dir_all(dir.join("WeylLib")).unwrap();
        std::fs::write(dir.join("lean-toolchain"), "test-toolchain").unwrap();
        std::fs::write(dir.join("WeylLib/Dep.lean"), "-- dep").unwrap();
        std::fs::write(dir.join("WeylLib/Target.lean"), "import WeylLib.Dep\n").unwrap();
        std::fs::write(dir.join("WeylLib/Unrelated.lean"), "-- v1").unwrap();

        let project = LeanProject::at(dir);
        let src = "import WeylLib.Target\ntheorem t : True := .intro\n";
        let key_before = project.cache_key(src, "goals").unwrap();

        // Editing an unrelated module must NOT invalidate the cache key.
        std::fs::write(dir.join("WeylLib/Unrelated.lean"), "-- v2 changed").unwrap();
        let key_after_unrelated = project.cache_key(src, "goals").unwrap();
        assert_eq!(key_before, key_after_unrelated);

        // Editing a transitive dependency MUST invalidate the cache key.
        std::fs::write(dir.join("WeylLib/Dep.lean"), "-- dep changed").unwrap();
        let key_after_dep = project.cache_key(src, "goals").unwrap();
        assert_ne!(key_before, key_after_dep);
    }

    #[test]
    fn cached_output_skips_runner_and_invalidates_on_source_and_library_changes() {
        let scratch = tempfile::tempdir().unwrap();
        let dir = scratch.path();
        std::fs::create_dir_all(dir.join("WeylLib")).unwrap();
        std::fs::write(dir.join("lean-toolchain"), "test-toolchain").unwrap();
        std::fs::write(dir.join("WeylLib/Test.lean"), "-- original").unwrap();
        let project = LeanProject::at(dir);
        let calls = std::cell::Cell::new(0);
        let expected = LeanOutput {
            success: true,
            messages: vec![LeanMessage {
                severity: Severity::Info,
                line: 0,
                text: "'test' does not depend on any axioms".into(),
            }],
        };
        let run = |source: &str| {
            project
                .cached_run_with(
                    source,
                    "unit-proof",
                    |o| {
                        o.axioms_of("test")
                            .is_some_and(|a| foreign_axioms(&a, &[]).is_empty())
                    },
                    || {
                        calls.set(calls.get() + 1);
                        Ok(expected.clone())
                    },
                )
                .unwrap()
        };
        assert_eq!(run("theorem test : True := .intro"), expected);
        assert_eq!(run("theorem test : True := .intro"), expected);
        assert_eq!(calls.get(), 1);
        run("theorem test : True := by trivial");
        assert_eq!(calls.get(), 2);
        std::fs::write(dir.join("WeylLib/Test.lean"), "-- changed").unwrap();
        run("theorem test : True := by trivial");
        assert_eq!(calls.get(), 3);
        std::fs::write(dir.join("lean-toolchain"), "changed-toolchain").unwrap();
        run("theorem test : True := by trivial");
        assert_eq!(calls.get(), 4);
        // Pins and built artifacts count, including nested library modules.
        let olean = dir.join(".lake/build/lib/lean/WeylLib/Sub");
        std::fs::create_dir_all(&olean).unwrap();
        std::fs::create_dir_all(dir.join("WeylLib/Sub")).unwrap();
        for (i, (path, text)) in [
            (dir.join("lakefile.toml"), "rev = \"a\""),
            (dir.join("lake-manifest.json"), "{}"),
            (dir.join("WeylLib.lean"), "import WeylLib.Test"),
            (dir.join("WeylLib/Sub/Deep.lean"), "-- deep"),
            (olean.join("Deep.olean.hash"), "1234"),
        ]
        .into_iter()
        .enumerate()
        {
            std::fs::write(path, text).unwrap();
            run("theorem test : True := by trivial");
            assert_eq!(calls.get(), 5 + i);
        }
    }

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
