mod syntax_policy;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::process::Command;

use anyhow::{Context, Result, bail};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct Metadata {
    packages: Vec<Package>,
    workspace_members: Vec<String>,
    target_directory: std::path::PathBuf,
}

#[derive(Debug, Deserialize)]
struct Package {
    manifest_path: std::path::PathBuf,
    id: String,
    name: String,
    dependencies: Vec<Dependency>,
    targets: Vec<Target>,
}

#[derive(Debug, Deserialize)]
struct Dependency {
    name: String,
    kind: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Target {
    kind: Vec<String>,
}

/// 7-layer architecture (strictly acyclic DAG).
fn crate_layer(name: &str) -> Option<u8> {
    match name {
        // Layer 0 · Atomic foundation (zero internal dependencies)
        "weyl-num" | "weyl-syntax" => Some(0),
        // Layer 1 · Algebraic & topological primitives
        "weyl-canonical" | "weyl-group" | "weyl-topo" => Some(1),
        // Layer 2 · Type system, representation layer & error lattice
        "weyl-types" | "weyl-rep" => Some(2),
        // Layer 3 · Frontend IR (Core + HIR + SIR)
        "weyl-core" | "weyl-hir" | "weyl-models" | "weyl-sir" => Some(3),
        // Layer 4 · Symbolic middle-end
        "weyl-cas" | "weyl-series" | "weyl-egraph" | "weyl-symtft" => Some(4),
        // Layer 5 · Numerical backend & independent oracle
        "weyl-tir" | "weyl-oracle" | "weyl-ffi" => Some(5),
        // Layer 6 · Orchestration & CLI driver
        "weyl-mcp" | "weyl-lean" | "weylc" => Some(6),
        _ => None,
    }
}

/// Explicit intra-layer partial order edges (from -> to) allowed within the same layer.
fn intra_layer_allowed(from: &str, to: &str) -> bool {
    matches!(
        (from, to),
        ("weyl-group", "weyl-canonical")
            | ("weyl-topo", "weyl-canonical")
            | ("weyl-hir", "weyl-models")
            | ("weyl-hir", "weyl-core")
            | ("weyl-hir" | "weyl-models", "weyl-sir")
            | ("weyl-topo", "weyl-group")
            | ("weyl-series", "weyl-cas")
            | ("weyl-oracle", "weyl-tir")
            | ("weyl-ffi", "weyl-tir")
            | ("weylc", "weyl-mcp")
            | ("weylc", "weyl-lean")
    )
}

fn grammar_table(write: bool) -> Result<()> {
    use std::fmt::Write;
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../DESIGN.md");
    let design = match std::fs::read_to_string(&path) {
        Err(error) if !write && error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        result => result?,
    };
    let (_, appendix) = design.split_once("### B.2 ").context("missing B.2")?;
    let (_, table) = appendix
        .split_once("**产生式表**")
        .context("missing phrase table")?;
    let (_, body) = table.split_once('\n').context("missing table body")?;
    let (rows, _) = body.split_once("### B.3 ").context("missing B.3")?;
    let mut generated = String::from("\n");
    for (keyword, productions) in weyl_syntax::phrase::grammar() {
        writeln!(generated, "- `{keyword}`")?;
        for p in productions {
            writeln!(generated, "  - `{:?}`：`{}`", p.kind, p.form)?;
        }
    }
    generated.push('\n');
    if write {
        let start = design.len() - body.len();
        let end = start + rows.len();
        let mut updated = design;
        updated.replace_range(start..end, &generated);
        std::fs::write(path, updated)?;
    } else {
        let entries = |s: &str| {
            s.split('`')
                .skip(1)
                .step_by(2)
                .map(str::to_owned)
                .collect::<Vec<_>>()
        };
        if entries(rows) != entries(&generated) {
            bail!(
                "DESIGN.md B.2 differs from phrase::grammar(). Run cargo run -p xtask -- write-grammar"
            );
        }
    }
    Ok(())
}

fn cargo_metadata(tree: &std::path::Path) -> Result<Metadata> {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let output = Command::new(cargo)
        .current_dir(tree)
        .args(["metadata", "--no-deps", "--format-version", "1"])
        .output()
        .context("failed to execute `cargo metadata`")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("`cargo metadata` failed: {stderr}");
    }

    serde_json::from_slice(&output.stdout).context("failed to parse cargo metadata JSON")
}

fn forbidden_hir_path(name: &str, source: &str) -> Result<bool> {
    if matches!(name, "weyl-sir" | "weyl-hir" | "weyl-models") || !source.contains("weyl_sir") {
        return Ok(false);
    }
    let file = syn::parse_file(source).context("parsing Rust source for HIR confinement check")?;
    let mut visitor = HirPathVisitor::default();
    syn::visit::Visit::visit_file(&mut visitor, &file);
    Ok(visitor.found)
}

#[derive(Default)]
struct HirPathVisitor {
    aliases: BTreeSet<String>,
    found: bool,
}

impl HirPathVisitor {
    fn is_sir_root(&self, ident: &str) -> bool {
        ident == "weyl_sir" || self.aliases.contains(ident)
    }

    fn visit_use_tree(&mut self, tree: &syn::UseTree, in_sir: bool) {
        if self.found {
            return;
        }
        match tree {
            syn::UseTree::Path(path) => {
                let seg = path.ident.to_string();
                if in_sir && seg == "hir" {
                    self.found = true;
                    return;
                }
                let next_in_sir = !in_sir && self.is_sir_root(&seg);
                self.visit_use_tree(&path.tree, next_in_sir);
            }
            syn::UseTree::Name(name) => {
                if in_sir && name.ident == "hir" {
                    self.found = true;
                }
            }
            syn::UseTree::Rename(rename) => {
                let ident = rename.ident.to_string();
                if in_sir {
                    if ident == "hir" {
                        self.found = true;
                    } else if ident == "self" {
                        self.aliases.insert(rename.rename.to_string());
                    }
                } else if self.is_sir_root(&ident) {
                    self.aliases.insert(rename.rename.to_string());
                }
            }
            syn::UseTree::Glob(_) => {
                if in_sir {
                    self.found = true;
                }
            }
            syn::UseTree::Group(group) => {
                for item in &group.items {
                    self.visit_use_tree(item, in_sir);
                }
            }
        }
    }
}

impl<'ast> syn::visit::Visit<'ast> for HirPathVisitor {
    fn visit_item_extern_crate(&mut self, item: &'ast syn::ItemExternCrate) {
        if item.ident == "weyl_sir"
            && let Some((_, alias)) = &item.rename
        {
            self.aliases.insert(alias.to_string());
        }
    }

    fn visit_item_use(&mut self, item: &'ast syn::ItemUse) {
        self.visit_use_tree(&item.tree, false);
    }

    fn visit_path(&mut self, path: &'ast syn::Path) {
        let mut segments = path.segments.iter();
        if let (Some(first), Some(second)) = (segments.next(), segments.next())
            && self.is_sir_root(&first.ident.to_string())
            && second.ident == "hir"
        {
            self.found = true;
        }
        syn::visit::visit_path(self, path);
    }

    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        let text: String = mac.tokens.to_string().split_whitespace().collect();
        if text.contains("weyl_sir::hir") || text.contains("weyl_sir::{") && text.contains("hir") {
            self.found = true;
        }
        syn::visit::visit_macro(self, mac);
    }
}

#[test]
fn hir_declarations_are_private_to_frontend_crates() {
    for name in ["weyl-sir", "weyl-hir", "weyl-models"] {
        assert!(!forbidden_hir_path(name, "use weyl_sir::hir::Item;").unwrap());
    }
    for name in ["weylc", "weyl-symtft", "weyl-mcp"] {
        assert!(forbidden_hir_path(name, "use weyl_sir :: hir::Item;").unwrap());
        assert!(forbidden_hir_path(name, "use weyl_sir::{plan::DeriveGraph, hir::Item};").unwrap());
        assert!(forbidden_hir_path(name, "use ::weyl_sir::{hir::{self, Item}};").unwrap());
        assert!(forbidden_hir_path(name, "use weyl_sir::*;").unwrap());
        assert!(forbidden_hir_path(name, "use weyl_sir as sir; use sir::hir::Item;").unwrap());
        assert!(
            forbidden_hir_path(
                name,
                "extern crate weyl_sir as sir; fn f(_: sir::hir::Item) {}"
            )
            .unwrap()
        );
        assert!(forbidden_hir_path(name, "fn f(_: weyl_sir::hir::Item) {}").unwrap());
        assert!(
            !forbidden_hir_path(
                name,
                "// weyl_sir::hir in a comment\nuse weyl_sir::plan::DeriveGraph;\nconst S: &str = \"weyl_sir::hir\";"
            )
            .unwrap()
        );
    }
}

fn check_layers() -> Result<()> {
    grammar_table(false)?;
    let meta = cargo_metadata(&std::env::current_dir()?)?;

    let member_ids: BTreeSet<&str> = meta.workspace_members.iter().map(String::as_str).collect();
    let workspace_pkgs: Vec<&Package> = meta
        .packages
        .iter()
        .filter(|p| member_ids.contains(p.id.as_str()))
        .collect();

    let compiler_names: BTreeSet<&str> = workspace_pkgs
        .iter()
        .map(|p| p.name.as_str())
        .filter(|name| *name != "xtask")
        .collect();

    let mut violations = Vec::new();
    for pkg in &workspace_pkgs {
        if pkg.name != "weyl-syntax" {
            syntax_policy::check(pkg.manifest_path.parent().unwrap(), &mut violations)?;
        }
    }

    // 1. Verify every compiler crate is assigned a layer
    for name in &compiler_names {
        if crate_layer(name).is_none() {
            violations.push(format!("unclassified workspace crate `{name}`"));
        }
    }

    // 2. Verify `weylc` is the ONLY compiler crate with a binary target
    for pkg in &workspace_pkgs {
        if pkg.name == "xtask" {
            continue;
        }
        let has_bin = pkg
            .targets
            .iter()
            .any(|t| t.kind.iter().any(|k| k == "bin"));
        if has_bin && pkg.name != "weylc" {
            violations.push(format!(
                "crate `{}` has a binary target, but only `weylc` may produce a binary",
                pkg.name
            ));
        }
        if pkg.name == "weylc" {
            let has_lib = pkg
                .targets
                .iter()
                .any(|t| t.kind.iter().any(|k| k == "lib"));
            if !has_lib || !has_bin {
                violations.push(
                    "crate `weylc` must expose both a `lib` target and a `bin` target".to_string(),
                );
            }
        }
    }

    // Build internal dependency graph (normal + build deps; dev-deps tracked separately
    // so oracle isolation is checked on test dependencies too).
    let mut adj: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    let mut dev_adj: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for name in &compiler_names {
        adj.insert(*name, BTreeSet::new());
        dev_adj.insert(*name, BTreeSet::new());
    }

    for pkg in &workspace_pkgs {
        if pkg.name == "xtask" {
            continue;
        }
        let Some(from_layer) = crate_layer(&pkg.name) else {
            continue;
        };
        for dep in &pkg.dependencies {
            if !compiler_names.contains(dep.name.as_str()) {
                continue;
            }
            let is_dev = dep.kind.as_deref() == Some("dev");
            if is_dev {
                dev_adj
                    .entry(pkg.name.as_str())
                    .or_default()
                    .insert(dep.name.as_str());
                continue;
            }
            adj.entry(pkg.name.as_str())
                .or_default()
                .insert(dep.name.as_str());

            let Some(to_layer) = crate_layer(&dep.name) else {
                continue;
            };
            if to_layer > from_layer {
                violations.push(format!(
                    "upward layer dependency: `{}` (L{from_layer}) -> `{}` (L{to_layer})",
                    pkg.name, dep.name
                ));
            } else if to_layer == from_layer && !intra_layer_allowed(&pkg.name, &dep.name) {
                violations.push(format!(
                    "disallowed intra-layer dependency: `{}` (L{from_layer}) -> `{}` (L{to_layer})",
                    pkg.name, dep.name
                ));
            }
        }
    }

    // 3. Verify strict acyclicity via Kahn's algorithm
    let mut in_degree: BTreeMap<&str, usize> =
        compiler_names.iter().map(|n| (*n, 0usize)).collect();
    for deps in adj.values() {
        for d in deps {
            *in_degree.entry(*d).or_insert(0) += 1;
        }
    }
    let mut queue: VecDeque<&str> = in_degree
        .iter()
        .filter_map(|(k, &v)| (v == 0).then_some(*k))
        .collect();
    let mut visited = 0usize;
    while let Some(u) = queue.pop_front() {
        visited += 1;
        if let Some(deps) = adj.get(u) {
            for &v in deps {
                let deg = in_degree.get_mut(v).unwrap();
                *deg -= 1;
                if *deg == 0 {
                    queue.push_back(v);
                }
            }
        }
    }
    if visited != compiler_names.len() {
        violations.push("cycle detected in internal crate dependency graph".to_string());
    }

    // 4. Verify oracle isolation: `weyl-oracle` must not depend (directly, transitively,
    //    or via dev-dependencies) on derivation crates (`weyl-series`, `weyl-cas`,
    //    `weyl-egraph`, `weyl-symtft`, `weyl-topo`). (Invariant 3: verification isolated
    //    from derivation.)
    for root in ["weyl-oracle", "weyl-series", "weyl-egraph", "weyl-mcp"] {
        let mut reachable = BTreeSet::new();
        let mut stack = vec![root];
        while let Some(curr) = stack.pop() {
            let direct = adj.get(curr).into_iter().flatten();
            let dev = if curr == root && matches!(root, "weyl-oracle" | "weyl-mcp") {
                dev_adj.get(curr).into_iter().flatten().collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            for &dep in direct.chain(dev) {
                if reachable.insert(dep) {
                    stack.push(dep);
                }
            }
        }
        for dep in reachable {
            if (root == "weyl-mcp" && dep == "weyl-hir")
                || (root != "weyl-mcp" && dep == "weyl-topo")
                || (root == "weyl-oracle"
                    && matches!(
                        dep,
                        "weyl-series" | "weyl-cas" | "weyl-egraph" | "weyl-symtft"
                    ))
            {
                violations.push(format!(
                    "isolation violation: `{root}` transitively depends on `{dep}`"
                ));
            }
        }
    }

    // 5. Declarations are recognised in `weyl-hir` and flow to `weylc` as HIR:
    //    `weylc` executes and renders them and never reads a syntax tree itself.
    for pkg in &workspace_pkgs {
        if !compiler_names.contains(pkg.name.as_str()) {
            continue;
        }
        let src = pkg.manifest_path.parent().unwrap().join("src");
        let mut stack = vec![src.clone()];
        while let Some(dir) = stack.pop() {
            let entries = std::fs::read_dir(&dir)
                .with_context(|| format!("reading source directory {}", dir.display()))?;
            for entry in entries {
                let path = entry?.path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    let text = std::fs::read_to_string(&path)
                        .with_context(|| format!("reading {}", path.display()))?;
                    if forbidden_hir_path(&pkg.name, &text)
                        .with_context(|| format!("checking {}", path.display()))?
                    {
                        violations.push(format!(
                            "`{}` names `weyl_sir::hir` in {}",
                            pkg.name,
                            path.display()
                        ));
                    }
                    if pkg.name != "weylc" {
                        continue;
                    }
                    for syntax in ["SyntaxNode", "SyntaxKind", "SyntaxToken"] {
                        if text.contains(syntax) {
                            violations.push(format!(
                            "`weylc` reads syntax trees: {} names `{syntax}`; declarations are recognised in `weyl-hir`",
                            path.strip_prefix(&src).unwrap_or(&path).display()
                        ));
                        }
                    }
                }
            }
        }
    }
    // 6. The approximate-derivation path (Schrieffer–Wolff, pCUT, linked clusters, the
    //    oracle and the back ends) builds on `weyl-group`; the topological-order data
    //    generators of `weyl-topo` are named only by the crates that read those models.
    for (&from, deps) in &adj {
        if deps.contains(&"weyl-topo")
            && !matches!(from, "weyl-models" | "weyl-symtft" | "weyl-lean" | "weylc")
        {
            violations.push(format!(
                "`{from}` depends on `weyl-topo`; the groups, characters and stabilizer formalism it needs are in `weyl-group`"
            ));
        }
    }

    if !violations.is_empty() {
        eprintln!("Layer check FAILED ({} violation(s)):", violations.len());
        for v in &violations {
            eprintln!("  - {v}");
        }
        bail!("workspace layer constraints violated");
    }

    println!(
        "Layer check PASSED: {} compiler crates verified across 7 strict layers (weylc sole bin, weyl-oracle isolated from weyl-cas/weyl-series, weylc reads HIR only, weyl_sir::hir confined to weyl-sir/weyl-hir/weyl-models, weyl-mcp independent of weyl-hir, weyl-topo isolated from weyl-series/weyl-oracle/weyl-egraph).",
        compiler_names.len()
    );
    Ok(())
}

/// Slowdown against the baseline that blocks a merge.
const BENCH_TOLERANCE: f64 = 0.10;
const BENCH_BASELINE: &str = "benches/baseline.json";

/// One benchmark's median and its confidence interval, in nanoseconds.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
struct BenchEstimate {
    median: f64,
    lower: f64,
    upper: f64,
}

/// Median (with confidence interval) of every benchmark criterion has results for.
fn read_bench_estimates(
    dir: &std::path::Path,
) -> Result<std::collections::BTreeMap<String, BenchEstimate>> {
    let mut out = std::collections::BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let entries = std::fs::read_dir(&d)
            .with_context(|| format!("reading benchmark directory {}", d.display()))?;
        for entry in entries {
            let path = entry?.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.ends_with("new/estimates.json") {
                let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
                let field = |key: &str| -> Result<f64> {
                    v["median"]
                        .pointer(key)
                        .and_then(serde_json::Value::as_f64)
                        .with_context(|| format!("no median{key} in {}", path.display()))
                };
                let median = field("/point_estimate")?;
                let lower = field("/confidence_interval/lower_bound").unwrap_or(median);
                let upper = field("/confidence_interval/upper_bound").unwrap_or(median);
                let id = path
                    .parent()
                    .and_then(|p| p.parent())
                    .and_then(|p| p.strip_prefix(dir).ok())
                    .context("benchmark path")?;
                out.insert(
                    id.to_string_lossy().replace('\\', "/"),
                    BenchEstimate {
                        median,
                        lower,
                        upper,
                    },
                );
            }
        }
    }
    Ok(out)
}

/// Both worktrees use the invoking workspace's Cargo target and its lock.
/// Only the reference may have a different default, e.g. on a fresh CI runner.
fn bench_command(
    tree: &std::path::Path,
    criterion_dir: &std::path::Path,
    shared_target: Option<&std::path::Path>,
) -> Command {
    let mut command = Command::new(env!("CARGO"));
    command
        .current_dir(tree)
        .env("CRITERION_HOME", criterion_dir)
        .args(["bench", "--locked", "-p", "weylc", "--bench", "kernel"]);
    if let Some(target) = shared_target {
        command.arg("--target-dir").arg(target);
    }
    command
}

fn run_benches(
    tree: &std::path::Path,
    criterion_dir: std::path::PathBuf,
    shared_target: Option<&std::path::Path>,
) -> Result<std::collections::BTreeMap<String, BenchEstimate>> {
    // An existing directory could hide a benchmark missing from this round.
    std::fs::create_dir(&criterion_dir)
        .with_context(|| format!("creating Criterion output {}", criterion_dir.display()))?;
    let status = bench_command(tree, &criterion_dir, shared_target)
        .status()
        .context("running cargo bench")?;
    if !status.success() {
        bail!("cargo bench failed in {}", tree.display());
    }
    let measured = read_bench_estimates(&criterion_dir)?;
    if measured.is_empty() {
        bail!(
            "cargo bench produced no results under {}",
            criterion_dir.display()
        );
    }
    Ok(measured)
}

/// The slowdown that is certain at criterion's confidence level: the fastest the new
/// code plausibly is over the slowest the old code plausibly is. Noise widens both
/// intervals and so shrinks this, instead of producing a spurious regression.
fn certain_slowdown(base: BenchEstimate, now: BenchEstimate) -> f64 {
    now.lower.max(0.0) / base.upper.max(f64::MIN_POSITIVE) - 1.0
}

/// The baseline file stores medians only (ns); old entries are plain numbers.
fn read_baseline_file(
    path: &std::path::Path,
) -> Result<std::collections::BTreeMap<String, BenchEstimate>> {
    let raw: std::collections::BTreeMap<String, serde_json::Value> =
        serde_json::from_str(&std::fs::read_to_string(path).with_context(|| {
            format!(
                "no baseline at {}; record one with `cargo run -p xtask -- bench-gate --update`",
                path.display()
            )
        })?)?;
    raw.into_iter()
        .map(|(id, v)| {
            let est = match v {
                serde_json::Value::Number(n) => {
                    let m = n.as_f64().context("baseline median")?;
                    BenchEstimate {
                        median: m,
                        lower: m,
                        upper: m,
                    }
                }
                other => serde_json::from_value(other)?,
            };
            Ok((id, est))
        })
        .collect()
}

/// Where the gate takes its reference numbers from.
enum BenchReference {
    /// The checked-in `benches/baseline.json` (meaningful only on the machine that
    /// recorded it).
    File,
    /// The same benchmarks built from this git ref and run on this machine just before
    /// the current tree: an A/B comparison that shared CI runners cannot skew.
    GitRef(String),
}

/// Compare one benchmark pair, printing every measurement and returning regressions by id.
fn compare_benches(
    baseline: &std::collections::BTreeMap<String, BenchEstimate>,
    measured: &std::collections::BTreeMap<String, BenchEstimate>,
    strict: bool,
) -> std::collections::BTreeMap<String, String> {
    let mut failures = std::collections::BTreeMap::new();
    for (id, &base) in baseline {
        match measured.get(id) {
            None if strict => {
                failures.insert(
                    id.clone(),
                    format!("`{id}` is in the baseline but was not measured"),
                );
            }
            None => println!("{id}: removed since the reference"),
            Some(&now) => {
                let change = now.median / base.median - 1.0;
                let certain = certain_slowdown(base, now);
                println!(
                    "{id}: {:.3} ms, reference {:.3} ms ({:+.1} %, certain {:+.1} %)",
                    now.median / 1e6,
                    base.median / 1e6,
                    change * 100.0,
                    certain * 100.0
                );
                if certain > BENCH_TOLERANCE {
                    failures.insert(
                        id.clone(),
                        format!(
                            "`{id}` is at least {:.1} % slower than its reference",
                            certain * 100.0
                        ),
                    );
                }
            }
        }
    }
    for id in measured.keys().filter(|id| !baseline.contains_key(*id)) {
        if strict {
            failures.insert(
                id.clone(),
                format!("`{id}` has no baseline entry (rerun with --update)"),
            );
        } else {
            println!("{id}: new, not gated");
        }
    }
    failures
}

/// A failure that survives both measurement orders is a regression rather than drift between
/// the two sequential benchmark runs. Different failures in the two rounds are both transient.
fn persistent_failures(
    first: &std::collections::BTreeMap<String, String>,
    reverse: &std::collections::BTreeMap<String, String>,
) -> Vec<String> {
    first
        .iter()
        .filter_map(|(id, first)| {
            reverse
                .get(id)
                .map(|reverse| format!("{first}\n    reverse-order confirmation: {reverse}"))
        })
        .collect()
}

fn print_bench_pass(count: usize) {
    println!(
        "Bench gate PASSED: {count} benchmarks within {:.0} % of the reference.",
        BENCH_TOLERANCE * 100.0
    );
}

fn bench_gate_git_ref(
    root: &std::path::Path,
    target: &std::path::Path,
    results: &std::path::Path,
    git_ref: &str,
) -> Result<()> {
    let tree = results.join("reference-tree");
    let git = |args: &[&str]| -> Result<()> {
        let status = std::process::Command::new("git")
            .current_dir(root)
            .args(args)
            .status()
            .context("running git")?;
        if !status.success() {
            bail!("git {} failed", args.join(" "));
        }
        Ok(())
    };
    git(&[
        "worktree",
        "add",
        "--detach",
        &tree.to_string_lossy(),
        git_ref,
    ])?;
    let result = (|| -> Result<()> {
        let shared = (cargo_metadata(&tree)?.target_directory != target).then_some(target);
        println!("Benchmarking reference {git_ref} ...");
        let baseline = run_benches(&tree, results.join("reference"), shared)?;
        println!("Benchmarking the current tree ...");
        let measured = run_benches(root, results.join("current"), None)?;
        let first = compare_benches(&baseline, &measured, false);
        println!("Repeating in reverse order (current, then reference) ...");
        let reverse_measured = run_benches(root, results.join("current-reverse"), None)?;
        let reverse_baseline = run_benches(&tree, results.join("reference-reverse"), shared)?;
        let reverse = compare_benches(&reverse_baseline, &reverse_measured, false);
        let persistent = persistent_failures(&first, &reverse);
        if persistent.is_empty() {
            println!(
                "Bench gate PASSED: no candidate regression reproduced in both measurement orders."
            );
            return Ok(());
        }
        bail!(
            "Bench gate FAILED in both measurement orders:\n  {}",
            persistent.join("\n  ")
        )
    })();
    let cleanup = git(&["worktree", "remove", "--force", &tree.to_string_lossy()]);
    result.and(cleanup)
}

/// Run the tracked benchmarks and compare them with a reference; `--update` writes the
/// baseline file instead. A benchmark whose certain slowdown (see [`certain_slowdown`])
/// exceeds 10 % fails the gate. Against the baseline file, a baseline entry no benchmark
/// produced fails too; against a git ref, benchmarks the ref does not have are reported
/// as new and not gated. Git-ref regressions must reproduce in both measurement orders.
fn bench_gate(update: bool, reference: BenchReference) -> Result<()> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .context("workspace root")?
        .to_path_buf();
    let target = cargo_metadata(&root)?.target_directory;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let reports = target.join("criterion").join("bench-gate");
    std::fs::create_dir_all(&reports)?;
    let results = reports.join(format!("{stamp}-{}", std::process::id()));
    std::fs::create_dir(&results)?;
    println!("Criterion reports in {}", results.display());
    let baseline_path = root.join(BENCH_BASELINE);

    let (baseline, strict) = match reference {
        BenchReference::File if update => (Default::default(), true),
        BenchReference::File => (read_baseline_file(&baseline_path)?, true),
        BenchReference::GitRef(git_ref) => {
            return bench_gate_git_ref(&root, &target, &results, &git_ref);
        }
    };

    println!("Benchmarking the current tree ...");
    let measured = run_benches(&root, results.join("current"), None)?;
    if update {
        std::fs::create_dir_all(baseline_path.parent().context("baseline directory")?)?;
        let medians: std::collections::BTreeMap<&String, f64> =
            measured.iter().map(|(k, v)| (k, v.median)).collect();
        std::fs::write(
            &baseline_path,
            serde_json::to_string_pretty(&medians)? + "\n",
        )?;
        println!(
            "Wrote {} ({} benchmarks).",
            baseline_path.display(),
            measured.len()
        );
        return Ok(());
    }

    let failures = compare_benches(&baseline, &measured, strict);
    if !failures.is_empty() {
        bail!(
            "Bench gate FAILED:\n  {}",
            failures.into_values().collect::<Vec<_>>().join("\n  ")
        );
    }
    print_bench_pass(baseline.len());
    Ok(())
}

fn nightly_replay(weylc: &str, program: &str, log: &str) -> Result<()> {
    use serde_json::{Value, json};
    use std::io::{BufRead, BufReader, Write};
    use std::process::Stdio;

    let mut child = Command::new(weylc)
        .args(["mcp", program, "--log", log])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to spawn `{weylc} mcp {program} --log {log}`"))?;

    let mut stdin = child.stdin.take().context("child stdin not piped")?;
    let stdout = child.stdout.take().context("child stdout not piped")?;
    let mut lines = BufReader::new(stdout).lines();

    let send = |stdin: &mut std::process::ChildStdin, msg: &Value| -> Result<()> {
        serde_json::to_writer(&mut *stdin, msg)?;
        stdin.write_all(b"\n")?;
        stdin.flush()?;
        Ok(())
    };

    let recv = |lines: &mut std::io::Lines<BufReader<std::process::ChildStdout>>,
                want_id: u64|
     -> Result<Value> {
        for line in lines.by_ref() {
            let line = line?;
            let reply: Value = serde_json::from_str(&line)?;
            if reply.get("id").and_then(Value::as_u64) == Some(want_id) {
                if let Some(error) = reply.get("error") {
                    bail!("request {want_id} failed: {error}");
                }
                return reply
                    .get("result")
                    .cloned()
                    .with_context(|| format!("request {want_id} missing result"));
            }
        }
        bail!("server closed before answering request {want_id}");
    };

    let call = |stdin: &mut std::process::ChildStdin,
                lines: &mut std::io::Lines<BufReader<std::process::ChildStdout>>,
                rid: u64,
                name: &str,
                arguments: Value|
     -> Result<Value> {
        send(
            stdin,
            &json!({
                "jsonrpc": "2.0",
                "id": rid,
                "method": "tools/call",
                "params": { "name": name, "arguments": arguments }
            }),
        )?;
        let result = recv(lines, rid)?;
        if result.get("isError").and_then(Value::as_bool) == Some(true) {
            bail!("{name} refused: {:?}", result.get("content"));
        }
        result
            .get("structuredContent")
            .cloned()
            .with_context(|| format!("{name} missing structuredContent"))
    };

    let session = (|| -> Result<Value> {
        send(
            &mut stdin,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": { "name": "nightly-replay", "version": "0" }
                }
            }),
        )?;
        recv(&mut lines, 1)?;
        send(
            &mut stdin,
            &json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        )?;

        let graph = call(&mut stdin, &mut lines, 2, "weyl.graph.inspect", json!({}))?
            .get("graph")
            .cloned()
            .context("weyl.graph.inspect missing graph")?;
        let submitted = call(
            &mut stdin,
            &mut lines,
            3,
            "weyl.schedule.submit",
            json!({
                "schema": "weyl.action/v1",
                "kind": "schedule.submit",
                "graph": graph,
                "plan": [
                    { "node": "cluster.eval", "params": { "order": 4, "alt_order": 2 } },
                    { "node": "oracle.ed", "params": { "size_l": 4, "order": 2 } }
                ],
                "rationale": "nightly replay",
                "budget": { "wall_minutes": 5 }
            }),
        )?;
        let result = submitted
            .get("result")
            .cloned()
            .context("weyl.schedule.submit missing result")?;
        let run_id = submitted
            .get("run_id")
            .cloned()
            .context("weyl.schedule.submit missing run_id")?;
        call(
            &mut stdin,
            &mut lines,
            4,
            "weyl.run.telemetry",
            json!({ "run_id": run_id }),
        )?;
        Ok(result)
    })();

    drop(stdin);
    let status = child.wait()?;
    let result = session?;
    if result.get("status").and_then(Value::as_str) != Some("completed") {
        bail!("nightly schedule did not complete: {result}");
    }
    if !status.success() {
        bail!("weylc mcp exited with status {status}");
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    const USAGE: &str = "check-layers | write-grammar | bench-gate [--update | --against <git-ref>] | nightly-replay <weylc> <program> <log>";
    match args.next().as_deref() {
        Some("check-layers") => check_layers(),
        Some("write-grammar") => grammar_table(true),
        Some("bench-gate") => match args.next().as_deref() {
            None => bench_gate(false, BenchReference::File),
            Some("--update") => bench_gate(true, BenchReference::File),
            Some("--against") => {
                let git_ref = args
                    .next()
                    .with_context(|| format!("--against needs a git ref. Usage: {USAGE}"))?;
                bench_gate(false, BenchReference::GitRef(git_ref))
            }
            Some(other) => bail!("unknown bench-gate option `{other}`. Usage: {USAGE}"),
        },
        Some("nightly-replay") => {
            let weylc = args
                .next()
                .with_context(|| format!("nightly-replay needs <weylc>. Usage: {USAGE}"))?;
            let program = args
                .next()
                .with_context(|| format!("nightly-replay needs <program>. Usage: {USAGE}"))?;
            let log = args
                .next()
                .with_context(|| format!("nightly-replay needs <log>. Usage: {USAGE}"))?;
            if let Some(extra) = args.next() {
                bail!("unexpected nightly-replay argument `{extra}`. Usage: {USAGE}");
            }
            nightly_replay(&weylc, &program, &log)
        }
        Some(other) => bail!("unknown xtask subcommand `{other}`. Available: {USAGE}"),
        None => bail!("missing xtask subcommand. Usage: cargo run -p xtask -- <{USAGE}>"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benchmark_commands_share_builds_and_separate_measurements() {
        use std::ffi::OsStr;
        use std::path::Path;

        let tree = Path::new("workspace");
        let shared = Path::new("shared");
        let reports = shared.join("criterion").join("bench-gate");
        for (round, target) in [("current", None), ("reference", Some(shared))] {
            let output = reports.join(round);
            let command = bench_command(tree, &output, target);
            assert_eq!(
                command.get_envs().collect::<Vec<_>>(),
                [(OsStr::new("CRITERION_HOME"), Some(output.as_os_str()))]
            );
            let mut args = command.get_args();
            assert_eq!(args.next(), Some(OsStr::new("bench")));
            let mut expected = vec!["--locked", "-p", "weylc", "--bench", "kernel"];
            if target.is_some() {
                expected.extend(["--target-dir", "shared"]);
            }
            assert!(args.eq(expected));
        }
    }

    #[test]
    fn noisy_intervals_do_not_fail_but_clear_slowdowns_do() {
        let base = BenchEstimate {
            median: 100.0,
            lower: 95.0,
            upper: 105.0,
        };
        // Median 15 % slower but the intervals overlap widely: not certain.
        let noisy = BenchEstimate {
            median: 115.0,
            lower: 100.0,
            upper: 140.0,
        };
        assert!(certain_slowdown(base, noisy) <= BENCH_TOLERANCE);
        // Clearly slower: even the fastest new run is 20 % over the slowest old one.
        let slow = BenchEstimate {
            median: 130.0,
            lower: 126.0,
            upper: 134.0,
        };
        assert!(certain_slowdown(base, slow) > BENCH_TOLERANCE);
    }

    #[test]
    fn only_regressions_reproduced_in_reverse_order_remain_failures() {
        let first = std::collections::BTreeMap::from([
            ("merge".to_string(), "first merge failure".to_string()),
            ("pcut".to_string(), "first pcut failure".to_string()),
        ]);
        let reverse = std::collections::BTreeMap::from([
            ("merge".to_string(), "reverse merge failure".to_string()),
            ("lanczos".to_string(), "reverse lanczos failure".to_string()),
        ]);
        assert_eq!(
            persistent_failures(&first, &reverse),
            vec![
                "first merge failure\n    reverse-order confirmation: reverse merge failure"
                    .to_string()
            ]
        );
    }
}
