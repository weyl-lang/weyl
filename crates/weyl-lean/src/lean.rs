//! Running Lean.
//!
//! The Lean kernel is the only judge of a proof. Uncached checks start a fresh `lean`
//! process on a complete module over stdin in the pinned project (`lean/` in the repository: fixed
//! Lean toolchain, fixed Mathlib commit), and a proof is accepted only if the file
//! elaborates without errors **and** `#print axioms` reports nothing beyond Lean's three
//! standard axioms and the citations the theorem declared. `sorry` and `native_decide`
//! are refused twice: textually before Lean runs, and through the axioms they leave
//! behind (`sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`).
//!
//! One run is limited to `WEYL_LEAN_TIMEOUT` seconds of wall-clock time (default 1800,
//! `0` disables the limit); a run that exceeds it is killed and reported as an error.
//!
//! Audited successes and goal reads have separate content-addressed caches. Set
//! `WEYL_LEAN_CACHE` to choose the directory (default `.lake/weyl-proof-cache`), or
//! `WEYL_LEAN_NO_CACHE=1` to disable it. Keys cover the checked file, the toolchain,
//! lakefile and manifest, imported `WeylLib` sources and built `.olean` hashes. Every
//! entry read is re-audited. Whoever can write the cache directory can still forge an
//! entry, so it belongs to the trusted base like the `.lake` build it sits in.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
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

/// Only standalone certificates may use the toolchain without resolving Lake
/// dependencies. A multiline or public second import also needs the project.
fn std_only(source: &str) -> bool {
    source
        .strip_prefix("import Std\n")
        .is_some_and(|body| !body.contains("import"))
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
        match Command::new("lake")
            .current_dir(&self.dir)
            .arg("--version")
            .output()
        {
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
        self.fingerprint_files(files)
    }

    /// Fingerprint scoped to the transitive `WeylLib.*` import closure of `source`.
    ///
    /// If `source` explicitly imports specific `WeylLib.<Mod>` modules (and not the
    /// umbrella `WeylLib`), only those modules and their transitive `WeylLib` dependencies
    /// are hashed alongside the toolchain and Lake manifests, so editing unrelated modules
    /// (e.g. `WeylLib/Scaling.lean` or `WeylLib/Metatheory.lean`) does not invalidate the
    /// cache. A self-contained Std certificate depends only on its source, the toolchain
    /// and the Lake configuration. Use the full [`Self::library_fingerprint`] for the
    /// umbrella import and unrecognized headers.
    fn library_fingerprint_for(&self, source: &str) -> Option<Vec<(String, Vec<u8>)>> {
        let Some(roots) = direct_weyl_imports(source) else {
            return self.library_fingerprint();
        };
        if roots.is_empty() && !std_only(source) || roots.iter().any(|m| m == "WeylLib") {
            return self.library_fingerprint();
        }
        let mut sources = BTreeMap::new();
        let mut queue = roots;
        while let Some(module) = queue.pop() {
            if module == "WeylLib" {
                return self.library_fingerprint();
            }
            let rel = module.replace('.', "/");
            if sources.contains_key(&rel) {
                continue;
            }
            let text = std::fs::read_to_string(self.dir.join(format!("{rel}.lean"))).ok()?;
            let Some(deps) = direct_weyl_imports(&text) else {
                return self.library_fingerprint();
            };
            queue.extend(deps);
            // Hash the bytes from which the imports were read. Reopening a
            // changed source could record a key for the wrong import closure.
            sources.insert(rel, text.into_bytes());
        }
        let build = self.dir.join(".lake/build/lib/lean");
        let mut files: Vec<PathBuf> = ["lakefile.toml", "lake-manifest.json"]
            .map(|f| self.dir.join(f))
            .into_iter()
            .filter(|p| p.is_file())
            .collect();
        for rel in sources.keys() {
            let hash_file = build.join(format!("{rel}.olean.hash"));
            if hash_file.is_file() {
                files.push(hash_file);
            }
        }
        let mut inputs = self.fingerprint_files(files)?;
        inputs.extend(
            sources
                .into_iter()
                .map(|(rel, bytes)| (format!("{rel}.lean"), bytes)),
        );
        inputs[1..].sort_by(|a, b| Path::new(&a.0).cmp(Path::new(&b.0)));
        Some(inputs)
    }

    fn fingerprint_files(&self, mut files: Vec<PathBuf>) -> Option<Vec<(String, Vec<u8>)>> {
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
        Some(cache_digest(
            &self.library_fingerprint_for(source)?,
            source,
            mode,
        ))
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
                let mut file = std::fs::File::open(self.cache_path(key)?).ok()?;
                file.lock_shared().ok()?;
                let mut bytes = Vec::new();
                file.read_to_end(&mut bytes).ok()?;
                serde_json::from_slice(&bytes).ok()
            })
            .filter(|out| clean(out) && accept(out))
    }

    /// Serialize writes to the content-addressed entry itself. Readers take a
    /// shared lock, then decode and re-audit the entire entry. An incomplete
    /// entry left by an interrupted writer is a miss and can be repaired.
    fn store(&self, key: &str, output: &LeanOutput) {
        let Some(path) = self.cache_path(key) else {
            return;
        };
        let Ok(bytes) = serde_json::to_vec(output) else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent)
                .and_then(|_| {
                    std::fs::File::options()
                        .create(true)
                        .write(true)
                        .truncate(false)
                        .open(&path)
                })
                .and_then(|mut file| {
                    file.lock()?;
                    file.set_len(0)?;
                    file.write_all(&bytes)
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

    /// Check a generated file and reject missing axiom reports or any
    /// dependencies outside the standard Lean axioms.
    pub fn certify(&self, source: &str, names: &[String]) -> Result<(), String> {
        self.certified_output(source, names).map(drop)
    }

    /// Return the audited messages for callers that also report the dependencies.
    pub(crate) fn certified_output(
        &self,
        source: &str,
        names: &[String],
    ) -> Result<LeanOutput, String> {
        let output = self.verified(source, names, &[])?;
        match audit_error(&output, names, &[]) {
            Some(error) => Err(error),
            None => Ok(output),
        }
    }

    /// Resolve `lean` binary and `LEAN_PATH` / `LEAN_SRC_PATH` from `lake env` once and
    /// cache them for subsequent invocations. An unusable environment falls
    /// back to `lake env lean`. Timeouts and I/O errors are never cached.
    fn resolve_lean_env(
        &self,
        deadline: Option<Instant>,
        timed_out: impl Fn() -> String,
    ) -> Result<Option<LeanEnv>, String> {
        if let Ok(guard) = self.lean_env.lock()
            && let Some(cached) = guard.as_ref()
        {
            return Ok(cached.clone());
        }
        let mut child = Command::new("lake")
            .args([
                "env",
                "sh",
                "-c",
                "printf '%s\\n%s\\n%s\\n' \"$(command -v lean)\" \"$LEAN_PATH\" \"$LEAN_SRC_PATH\"",
            ])
            .current_dir(&self.dir)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("could not start `lake env`: {e}"))?;
        let bytes = drain(child.stdout.take().expect("piped stdout"));
        let status = wait_until(&mut child, deadline)
            .map_err(|e| format!("could not wait for `lake env`: {e}"))?
            .ok_or_else(&timed_out)?;
        let bytes = receive(&bytes, deadline, timed_out)?
            .map_err(|e| format!("could not read `lake env` output: {e}"))?;
        let resolved = status
            .success()
            .then(|| String::from_utf8_lossy(&bytes))
            .and_then(|text| {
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
        Ok(resolved)
    }

    /// Elaborate one module via stdin, including in a read-only project.
    /// Feed the source while draining both output pipes so declarations and
    /// diagnostics larger than the OS pipe buffer cannot deadlock each other.
    pub fn run(&self, source: &str) -> Result<LeanOutput, String> {
        self.run_within(source, time_limit())
    }

    /// The limit covers the whole run: resolving the toolchain, the check and reading
    /// its output. A kernel check that outlives it is killed with its descendants, so
    /// the claim stays an open obligation instead of blocking the compiler.
    fn run_within(&self, source: &str, limit: Option<Duration>) -> Result<LeanOutput, String> {
        let deadline = limit.map(|l| Instant::now() + l);
        let timed_out = || {
            format!(
                "Lean exceeded the time limit of {} s (WEYL_LEAN_TIMEOUT)",
                limit.map_or(0, |l| l.as_secs())
            )
        };
        let mut cmd = if std_only(source) {
            // Elan reads lean-toolchain in self.dir. Keep the Std search path
            // independent of an enclosing Lake workspace and its local modules.
            let mut cmd = Command::new("lean");
            cmd.env_remove("LEAN_PATH").env_remove("LEAN_SRC_PATH");
            cmd
        } else if let Some(env) = self.resolve_lean_env(deadline, timed_out)? {
            let mut cmd = Command::new(&env.lean_bin);
            cmd.env("LEAN_PATH", &env.lean_path);
            if let Some(src_path) = &env.lean_src_path {
                cmd.env("LEAN_SRC_PATH", src_path);
            }
            cmd
        } else {
            let mut cmd = Command::new("lake");
            cmd.args(["env", "lean"]);
            cmd
        };
        let mut child = cmd
            .arg("--stdin")
            .current_dir(&self.dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("could not start `lean`/`lake`: {e}"))?;
        // The pipe threads are detached: a descendant that survives the kill and keeps
        // a pipe open must not hold up the report.
        let mut input = child.stdin.take().expect("piped stdin");
        let text = source.to_owned();
        let (send, sent) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = send.send(input.write_all(text.as_bytes()));
        });
        let out = drain(child.stdout.take().expect("piped stdout"));
        let err = drain(child.stderr.take().expect("piped stderr"));
        let status = wait_until(&mut child, deadline)
            .map_err(|e| format!("could not wait for Lean: {e}"))?
            .ok_or_else(timed_out)?;
        let out = receive(&out, deadline, timed_out)?;
        let err = receive(&err, deadline, timed_out)?;
        let sent = receive(&sent, deadline, timed_out)?;
        let stdout = out.map_err(|e| format!("could not read Lean output: {e}"))?;
        let stderr = err.map_err(|e| format!("could not read Lean output: {e}"))?;
        if status.success() {
            sent.map_err(|e| format!("could not send complete source to Lean: {e}"))?;
        }
        let mut text = String::from_utf8_lossy(&stdout).into_owned();
        text.push_str(&String::from_utf8_lossy(&stderr));
        Ok(LeanOutput {
            success: status.success(),
            messages: parse_messages(&text, "<stdin>"),
        })
    }
}

/// Read a pipe to its end on a detached thread.
fn drain(mut pipe: impl Read + Send + 'static) -> Receiver<std::io::Result<Vec<u8>>> {
    let (send, result) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = send.send(pipe.read_to_end(&mut bytes).map(|_| bytes));
    });
    result
}

/// The value a detached thread sends, unless `deadline` passes first.
fn receive<T>(
    from: &Receiver<T>,
    deadline: Option<Instant>,
    timed_out: impl FnOnce() -> String,
) -> Result<T, String> {
    use std::sync::mpsc::RecvTimeoutError;
    let disconnected = || "Lean pipe worker disconnected".to_owned();
    match deadline {
        Some(at) => from
            .recv_timeout(at.saturating_duration_since(Instant::now()))
            .map_err(|error| match error {
                RecvTimeoutError::Timeout => timed_out(),
                RecvTimeoutError::Disconnected => disconnected(),
            }),
        None => from.recv().map_err(|_| disconnected()),
    }
}

/// The exit status of `child`, or `None` once `deadline` has passed and the child is
/// killed together with its descendants.
fn wait_until(child: &mut Child, deadline: Option<Instant>) -> std::io::Result<Option<ExitStatus>> {
    let mut pause = Duration::from_millis(1);
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(Some(status));
        }
        if deadline.is_some_and(|at| Instant::now() >= at) {
            let below = descendants(child.id());
            let _ = child.kill();
            let _ = child.wait();
            if !below.is_empty() {
                let _ = Command::new("kill")
                    .arg("-KILL")
                    .args(below.iter().map(u32::to_string))
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
            return Ok(None);
        }
        std::thread::sleep(pause);
        pause = (pause * 2).min(Duration::from_millis(50));
    }
}

/// Processes started below `pid`, as far as `/proc` lists them: `lake env lean` runs
/// Lean as a child of Lake, which the kill of Lake alone would leave running.
fn descendants(pid: u32) -> Vec<u32> {
    let mut found = Vec::new();
    let mut queue = vec![pid];
    while let Some(parent) = queue.pop() {
        let Ok(tasks) = std::fs::read_dir(format!("/proc/{parent}/task")) else {
            continue;
        };
        for task in tasks.flatten() {
            let Ok(children) = std::fs::read_to_string(task.path().join("children")) else {
                continue;
            };
            for child in children.split_whitespace().filter_map(|c| c.parse().ok()) {
                if !found.contains(&child) {
                    found.push(child);
                    queue.push(child);
                }
            }
        }
    }
    found
}

/// Wall-clock limit of one Lean run: `WEYL_LEAN_TIMEOUT` seconds (default 1800), `0` for
/// no limit. A run that exceeds it is an error, so its claims stay open obligations.
fn time_limit() -> Option<Duration> {
    let seconds = std::env::var("WEYL_LEAN_TIMEOUT")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(1800);
    (seconds > 0).then(|| Duration::from_secs(seconds))
}

fn cache_digest(inputs: &[(String, Vec<u8>)], source: &str, mode: &str) -> String {
    sha256_hex(&serde_json::to_vec(&(inputs, source, mode)).expect("plain data"))
}

/// Accept the single-module imports emitted by Weyl, including quoted names
/// in scaling citations. A more complex header needs the full fingerprint.
fn direct_weyl_imports(source: &str) -> Option<Vec<String>> {
    let mut out = Vec::new();
    for line in source.lines() {
        let line = line.split_once("--").map_or(line, |(s, _)| s);
        let mut words = line
            .split_whitespace()
            .skip_while(|w| matches!(*w, "public" | "meta"));
        if words.next() != Some("import") {
            if line.split_whitespace().any(|w| w == "import") {
                return None;
            }
            continue;
        }
        let module = words.find(|w| !matches!(*w, "all" | "meta"))?;
        if words.next().is_some() {
            return None;
        }
        let mut parts = Vec::new();
        for part in module.split('.') {
            let part = part
                .strip_prefix('«')
                .and_then(|p| p.strip_suffix('»'))
                .unwrap_or(part);
            if part.is_empty() || !part.chars().all(|c| c.is_alphanumeric() || c == '_') {
                return None;
            }
            parts.push(part);
        }
        if parts.first() == Some(&"WeylLib") {
            out.push(parts.join("."));
        }
    }
    Some(out)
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

pub(crate) use weyl_egraph::trace::decide;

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
        let project = repository();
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
    fn cache_fingerprint_covers_exactly_the_imported_library() {
        let project = repository();
        let src = "import WeylLib.DoubleAlgebraCertificate\ntheorem t : True := .intro\n";
        let inputs = project.library_fingerprint_for(src).unwrap();
        let has = |path| inputs.iter().any(|(name, _)| name == path);
        assert!(has("WeylLib/DoubleAlgebraCertificate.lean"));
        assert!(has("WeylLib/DoubleAlgebra.lean"));
        assert!(has("WeylLib/DoubleBoundary.lean"));
        assert!(!has("WeylLib/Scaling.lean"));
        let hash = ".lake/build/lib/lean/WeylLib/DoubleBoundary.olean.hash";
        assert_eq!(has(hash), project.dir().join(hash).is_file());
        assert_changes_key(&inputs, src, "WeylLib/DoubleBoundary.lean");
        if has(hash) {
            assert_changes_key(&inputs, src, hash);
        }

        let all = project.library_fingerprint().unwrap();
        for src in [
            "import WeylLib\n",
            "import Std\nimport\n  WeylLib.DoubleBoundary\n",
            "import WeylLib.DoubleAlgebra\nimport\n  WeylLib.Scaling\n",
            "import WeylLib.DoubleAlgebra WeylLib.Scaling\n",
        ] {
            assert_eq!(project.library_fingerprint_for(src).unwrap(), all);
        }
        assert_eq!(
            project.library_fingerprint_for("import WeylLib.«Scaling»\n"),
            project.library_fingerprint_for("import WeylLib.Scaling\n")
        );
        assert!(
            project
                .library_fingerprint_for("import WeylLib.MissingForTest\n")
                .is_none()
        );
        let public = "import Std\npublic import WeylLib.DoubleBoundary\n";
        assert!(
            project
                .library_fingerprint_for(public)
                .unwrap()
                .iter()
                .any(|(name, _)| name == "WeylLib/DoubleBoundary.lean")
        );
    }

    fn repository() -> LeanProject {
        LeanProject::at(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../lean"))
    }

    // Inspect the real dependency list, changing only our in-memory copy.
    fn assert_changes_key(inputs: &[(String, Vec<u8>)], src: &str, dependency: &str) {
        let mut changed = inputs.to_vec();
        let (_, data) = changed
            .iter_mut()
            .find(|(name, _)| name == dependency)
            .unwrap();
        data.push(b'!');
        assert_ne!(
            cache_digest(inputs, src, "proof"),
            cache_digest(&changed, src, "proof")
        );
    }

    #[test]
    fn standalone_certificates_track_std_and_their_own_source() {
        let project = repository();
        let src = "import Std\ntheorem t : True := .intro\n";
        assert!(std_only(src));
        assert!(!std_only("import Std\npublic import WeylLib.Boundary\n"));
        assert!(!std_only("import Std\nimport\n  Mathlib\n"));
        let inputs = project.library_fingerprint_for(src).unwrap();
        assert!(inputs.iter().all(|(name, _)| !name.contains("WeylLib")));
        for name in ["lean-toolchain", "lakefile.toml", "lake-manifest.json"] {
            assert_changes_key(&inputs, src, name);
        }
        let key = project.cache_key(src, "proof");
        assert_ne!(key, project.cache_key(src, "goals"));
        assert_ne!(
            key,
            project.cache_key(&format!("{src}#print axioms t\n"), "proof")
        );
    }

    #[test]
    fn cached_output_skips_runner_and_rechecks_the_audit() {
        let project = LeanProject::discover();
        if let Some(reason) = project.unavailable() {
            eprintln!("skipped: {reason}");
            return;
        }
        let source = "import Std\ntheorem t : True := .intro\n#print axioms t\n";
        let names = ["t".to_string()];
        project.certify(source, &names).unwrap();
        let mode = LeanProject::proof_mode(&names, &[]);
        let key = project.cache_key(source, &mode).unwrap();
        let Some(path) = project.cache_path(&key) else {
            assert!(project.recall_verified(source, &names).is_none());
            return;
        };
        assert!(path.is_file());
        let out = project
            .cached_run_with(
                source,
                &mode,
                |out| audited(out, &names, &[]),
                || panic!("a verified proof should be reusable"),
            )
            .unwrap();
        assert_eq!(out.axioms_of("t"), Some(Vec::new()));
        assert!(project.recall(&key, &|_| false).is_none());
        assert!(
            project
                .recall_verified(source, &["unknown".into()])
                .is_none()
        );
        assert!(
            project
                .recall_verified(&format!("{source}#check t\n"), &names)
                .is_none()
        );
    }

    #[test]
    fn stdin_reports_positions_and_reaches_the_final_declaration() {
        let project = LeanProject::discover();
        if let Some(reason) = project.unavailable() {
            eprintln!("skipped: {reason}");
            return;
        }
        let source = format!(
            "import Std\n-- {}\ntheorem t : True := .intro\n#print axioms t\ntheorem bad : False := .intro\n",
            "x".repeat(256 * 1024)
        );
        let output = project.run(&source).unwrap();
        assert!(!output.success);
        assert_eq!(output.errors().next().unwrap().line, 5);
        assert_eq!(output.axioms_of("t"), Some(Vec::new()));
    }

    #[test]
    fn lean_environment_io_errors_are_not_timeouts() {
        let project = LeanProject::at(Path::new(file!()).join("not-a-directory"));
        let err = project.run("import WeylLib.DoubleSymbols").unwrap_err();
        assert!(err.contains("could not start `lake env`"), "{err}");
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let timeout = || "timeout".to_owned();
        assert_eq!(
            receive(&rx, Some(Instant::now()), timeout).unwrap_err(),
            "timeout"
        );
        drop(tx);
        assert!(
            receive(&rx, Some(Instant::now()), timeout)
                .unwrap_err()
                .contains("disconnected")
        );
    }

    #[test]
    fn a_run_past_the_time_limit_is_killed_and_reported() {
        let project = LeanProject::discover();
        if let Some(reason) = project.unavailable() {
            eprintln!("skipped: {reason}");
            return;
        }
        let source = "partial def spin (n : Nat) : Nat := spin (n + 1)\n#eval spin 0\n";
        let started = Instant::now();
        let error = project
            .run_within(source, Some(Duration::from_secs(2)))
            .unwrap_err();
        assert!(error.contains("WEYL_LEAN_TIMEOUT"), "{error}");
        assert!(started.elapsed() < Duration::from_secs(60));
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
        let text = "<stdin>:4:27: error(lean.synthInstanceFailed): failed to synthesize\n  DecidablePred fun x => x ∈ ⊤\n\nHint: something\n<stdin>:9:0: warning: declaration uses 'sorry'\n'foo' depends on axioms: [propext,\n Classical.choice]\n'bar' does not depend on any axioms\n<stdin>:12:2: error: unsolved goals\n⊢ 1 = 2\n";
        let messages = parse_messages(text, "<stdin>");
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
