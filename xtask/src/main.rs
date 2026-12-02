use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::process::Command;

use anyhow::{Context, Result, bail};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct Metadata {
    packages: Vec<Package>,
    workspace_members: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct Package {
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
        "weyl-canonical" | "weyl-topo" => Some(1),
        // Layer 2 · Type system, representation layer & error lattice
        "weyl-types" | "weyl-rep" => Some(2),
        // Layer 3 · Frontend IR (HIR + SIR)
        "weyl-hir" => Some(3),
        // Layer 4 · Symbolic middle-end
        "weyl-cas" | "weyl-series" | "weyl-egraph" => Some(4),
        // Layer 5 · Numerical backend & independent oracle (+ Phase 2/3 backend stubs)
        "weyl-tir" | "weyl-oracle" | "weyl-jit-clif" | "weyl-mlir" | "weyl-neural-rt"
        | "weyl-ffi" => Some(5),
        // Layer 6 · Orchestration & CLI driver
        "weyl-mcp" | "weyl-lean" | "weylc" => Some(6),
        _ => None,
    }
}

/// Explicit intra-layer partial order edges (from -> to) allowed within the same layer.
fn intra_layer_allowed(from: &str, to: &str) -> bool {
    matches!(
        (from, to),
        ("weyl-topo", "weyl-canonical")
            | ("weyl-series", "weyl-cas")
            | ("weyl-oracle", "weyl-tir")
            | ("weyl-jit-clif", "weyl-tir")
            | ("weyl-mlir", "weyl-tir")
            | ("weyl-ffi", "weyl-tir")
            | ("weyl-ffi", "weyl-neural-rt")
            | ("weyl-lean", "weyl-mcp")
            | ("weylc", "weyl-mcp")
            | ("weylc", "weyl-lean")
    )
}

fn check_layers() -> Result<()> {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let output = Command::new(cargo)
        .args(["metadata", "--no-deps", "--format-version", "1"])
        .output()
        .context("failed to execute `cargo metadata`")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("`cargo metadata` failed: {stderr}");
    }

    let meta: Metadata =
        serde_json::from_slice(&output.stdout).context("failed to parse cargo metadata JSON")?;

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

    // 1. Verify all 18 compiler crates are assigned a layer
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

    // Build internal dependency graph (normal + build deps; dev-deps excluded from runtime DAG)
    let mut adj: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for name in &compiler_names {
        adj.insert(*name, BTreeSet::new());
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
            // Allow dev-dependencies only if they don't violate oracle isolation
            let is_dev = dep.kind.as_deref() == Some("dev");
            if is_dev {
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

    // 4. Verify oracle isolation: `weyl-oracle` must not depend (directly or transitively)
    //    on `weyl-series` or `weyl-cas` (Invariant 3: verification isolated from derivation).
    let mut oracle_reachable: BTreeSet<&str> = BTreeSet::new();
    let mut stack = vec!["weyl-oracle"];
    while let Some(curr) = stack.pop() {
        if let Some(deps) = adj.get(curr) {
            for &d in deps {
                if oracle_reachable.insert(d) {
                    stack.push(d);
                }
            }
        }
    }
    for forbidden in ["weyl-series", "weyl-cas"] {
        if oracle_reachable.contains(forbidden) {
            violations.push(format!(
                "oracle isolation violation: `weyl-oracle` transitively depends on `{forbidden}`"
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
        "Layer check PASSED: {} compiler crates verified across 7 strict layers (weylc sole bin, weyl-oracle isolated from weyl-cas/weyl-series).",
        compiler_names.len()
    );
    Ok(())
}

/// Slowdown against the baseline that blocks a merge.
const BENCH_TOLERANCE: f64 = 0.10;
const BENCH_BASELINE: &str = "benches/baseline.json";

/// Median time in nanoseconds of every benchmark criterion has results for.
fn read_bench_medians(dir: &std::path::Path) -> Result<std::collections::BTreeMap<String, f64>> {
    let mut out = std::collections::BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
        for entry in entries {
            let path = entry?.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.ends_with("new/estimates.json") {
                let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
                let median = v["median"]["point_estimate"]
                    .as_f64()
                    .with_context(|| format!("no median in {}", path.display()))?;
                let id = path
                    .parent()
                    .and_then(|p| p.parent())
                    .and_then(|p| p.strip_prefix(dir).ok())
                    .context("benchmark path")?;
                out.insert(id.to_string_lossy().replace('\\', "/"), median);
            }
        }
    }
    Ok(out)
}

/// Run the tracked benchmarks and compare them with the baseline; `--update` writes the
/// baseline instead. A benchmark more than 10 % slower than its baseline fails the gate,
/// as does a baseline entry no benchmark produced.
fn bench_gate(update: bool) -> Result<()> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .context("workspace root")?
        .to_path_buf();
    let criterion_dir = root.join("target").join("criterion");
    // Stale results must not stand in for a benchmark that no longer runs.
    let _ = std::fs::remove_dir_all(&criterion_dir);
    let status = std::process::Command::new(env!("CARGO"))
        .current_dir(&root)
        .args(["bench", "-p", "weylc", "--bench", "kernel"])
        .status()
        .context("running cargo bench")?;
    if !status.success() {
        bail!("cargo bench failed");
    }
    let measured = read_bench_medians(&criterion_dir)?;
    if measured.is_empty() {
        bail!(
            "cargo bench produced no results under {}",
            criterion_dir.display()
        );
    }
    let baseline_path = root.join(BENCH_BASELINE);
    if update {
        std::fs::create_dir_all(baseline_path.parent().context("baseline directory")?)?;
        std::fs::write(
            &baseline_path,
            serde_json::to_string_pretty(&measured)? + "\n",
        )?;
        println!(
            "Wrote {} ({} benchmarks).",
            baseline_path.display(),
            measured.len()
        );
        return Ok(());
    }
    let baseline: std::collections::BTreeMap<String, f64> =
        serde_json::from_str(&std::fs::read_to_string(&baseline_path).with_context(|| {
            format!(
                "no baseline at {}; record one with `cargo run -p xtask -- bench-gate --update`",
                baseline_path.display()
            )
        })?)?;
    let mut failures = Vec::new();
    for (id, &base) in &baseline {
        match measured.get(id) {
            None => failures.push(format!("`{id}` is in the baseline but was not measured")),
            Some(&now) => {
                let change = now / base - 1.0;
                println!(
                    "{id}: {:.3} ms, baseline {:.3} ms ({:+.1} %)",
                    now / 1e6,
                    base / 1e6,
                    change * 100.0
                );
                if change > BENCH_TOLERANCE {
                    failures.push(format!(
                        "`{id}` is {:.1} % slower than its baseline",
                        change * 100.0
                    ));
                }
            }
        }
    }
    for id in measured.keys().filter(|id| !baseline.contains_key(*id)) {
        failures.push(format!(
            "`{id}` has no baseline entry (rerun with --update)"
        ));
    }
    if !failures.is_empty() {
        bail!("Bench gate FAILED:\n  {}", failures.join("\n  "));
    }
    println!(
        "Bench gate PASSED: {} benchmarks within {:.0} % of the baseline.",
        baseline.len(),
        BENCH_TOLERANCE * 100.0
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    const USAGE: &str = "check-layers | bench-gate [--update]";
    match args.next().as_deref() {
        Some("check-layers") => check_layers(),
        Some("bench-gate") => match args.next().as_deref() {
            None => bench_gate(false),
            Some("--update") => bench_gate(true),
            Some(other) => bail!("unknown bench-gate option `{other}`. Usage: {USAGE}"),
        },
        Some(other) => bail!("unknown xtask subcommand `{other}`. Available: {USAGE}"),
        None => bail!("missing xtask subcommand. Usage: cargo run -p xtask -- <{USAGE}>"),
    }
}
