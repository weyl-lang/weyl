//! DESIGN.md A.8.1: the elaborator never branches on the spelling of a user
//! identifier. Semantics come from declarations (`claim … : Hermitian`, field
//! declarations, `for` clauses), so renaming `H`, `ρ`, `k` or a summation index
//! cannot change what a program means.
//!
//! This is a static check over the non-test source of every crate between the syntax and
//! the driver that meets user names: a string literal that looks like an identifier must not be compared with a
//! name, matched against one, nor used to look a name up, unless it is part of the
//! language's own vocabulary.

use std::path::{Path, PathBuf};

/// Words the language itself defines: the imaginary unit, constants, built-in
/// functions, keywords inside phrases, and library labels (lattice edge sublattices,
/// anyon labels of the library's D(ℤ₂)).
const VOCABULARY: &[&str] = &[
    "i", "π", "pi", "cos", "sin", "exp", "sw", "or", "of", "in", "to", "by", "per", "tag", "label",
    "sum", "site", "0", "1", "e", "m", "h", "u", "d",
];

/// Words that only a `match` arm or a comparison in `weyl-types` and `weylc` meets: the
/// library's groups, the twist of a double, point-group operations, momenta, units and functions.
/// Charges, reference states and dlog-Padé outputs must resolve through the prelude.
const LIBRARY: &[&str] = &[
    "ω", "Z2", "Z₂", "ℤ₂", "ℤ_2", "ℤ", "z", "x", "y", "X", "Y", "Z", "Γ", "G", "Gamma", "½",
    "sites", "edges", "cells", "gauge", "dual", "stack", "local", "exact", "E", "P", "I", "C3z",
    "3z", "C6z", "6z", "C2z", "2z", "C2x", "2x", "C2p", "C2y", "2y", "C4z", "4z", "C2xy", "C3",
    "C3111", "mx", "my", "mz", "mxy", "Ts", "Tr", "ℏ", "eV", "meV", "μeV", "µeV", "ueV", "K",
    "THz", "GHz", "rad", "deg", "rlu", "hbar", "h_bar", "c", "q_e", "k_B", "kB", "k_b", "log",
    "tan", "sinh", "cosh",
];

/// Words only `weylc` meets: the library's gates and modular data, and the host
/// interface's backends, modes, verdicts and JSON keys.
const HOST: &[&str] = &[
    "alt", "S", "T", "F", "H", "CNOT", "query", "grid", "ok", "pass", "fail", "done", "weyl",
    "ping", "limit", "order", "file", "error", "rule", "node", "id", "name", "f64", "none",
];

/// Words the rewrite engine writes and reads back itself: Pauli letters of a serialized proof
/// factor, the periodic axis lowering assigns, and the label of a duality step.
const ENGINE: &[&str] = &["X", "Y", "Z", "x", "dual"];

/// The one group whose representation category has built-in symbols.
const CATEGORIES: &[&str] = &["S3"];

/// Functions whose string argument is a user-level name.
const LOOKUPS: &[&str] = &[
    "ham_terms(",
    "define_body(",
    "define_poly(",
    "symbols.get(",
    "named_types.get(",
    "band_structures.get(",
    "real_space_hoppings.get(",
    "indexed_fermions.get(",
    ".get(",
    ".contains_key(",
    ".contains(",
    ".remove(",
];

fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            sources(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// String literals on a line with their byte offsets (escapes are not needed here).
fn literals(line: &str) -> Vec<(usize, usize, &str)> {
    let mut out = Vec::new();
    let mut open = None;
    for (at, c) in line.char_indices() {
        if c == '"' {
            match open.take() {
                None => open = Some(at),
                Some(start) => out.push((start, at + 1, &line[start + 1..at])),
            }
        }
    }
    out
}

fn identifier_like(text: &str) -> bool {
    !text.is_empty()
        && text.chars().count() <= 5
        && text
            .chars()
            .all(|c| c.is_alphanumeric() || "₀₁₂₃₄₅₆₇₈₉ᶻˣʸ′_∂".contains(c))
}

fn violations(source: &str, vocabulary: &[&[&str]]) -> Vec<(usize, String)> {
    let code = source.split("#[cfg(test)]").next().unwrap_or(source);
    let mut out = Vec::new();
    for (n, line) in code.lines().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("//") {
            continue;
        }
        for (start, end, text) in literals(line) {
            if !identifier_like(text) || vocabulary.iter().any(|words| words.contains(&text)) {
                continue;
            }
            let before = line[..start].trim_end();
            let after = line[end..].trim_start();
            let compared = before.ends_with("==")
                || before.ends_with("!=")
                || after.starts_with("==")
                || after.starts_with("!=");
            let looked_up = LOOKUPS.iter().any(|f| {
                before
                    .rfind(f)
                    .is_some_and(|at| !line[at + f.len()..start].contains(')'))
            });
            let matched = after.starts_with("=>")
                || after.starts_with('|')
                || before.ends_with('|')
                || before.contains("matches!(");
            if compared || looked_up || matched {
                out.push((n + 1, line.trim().to_owned()));
                break;
            }
        }
    }
    out
}

#[test]
fn elaborator_never_branches_on_identifier_spelling() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut found = Vec::new();
    for (name, vocabulary) in [
        ("weyl-hir", &[VOCABULARY, LIBRARY][..]),
        ("weyl-sir", &[VOCABULARY, LIBRARY][..]),
        ("weyl-models", &[VOCABULARY, LIBRARY][..]),
        ("weyl-types", &[VOCABULARY, LIBRARY][..]),
        ("weyl-core", &[VOCABULARY][..]),
        ("weyl-egraph", &[VOCABULARY, ENGINE][..]),
        ("weyl-symtft", &[VOCABULARY, CATEGORIES][..]),
        ("weylc", &[VOCABULARY, LIBRARY, HOST][..]),
    ] {
        let mut files = Vec::new();
        sources(&crates.join(name).join("src"), &mut files);
        files.sort();
        for path in files {
            let source = std::fs::read_to_string(&path).unwrap();
            for (line, text) in violations(&source, vocabulary) {
                found.push(format!("{}:{line}: {text}", path.display()));
            }
        }
    }
    assert!(
        found.is_empty(),
        "user identifiers spelled out in the elaborator:\n{}",
        found.join("\n")
    );
}

#[test]
fn the_check_catches_spelled_identifiers() {
    for bad in [
        r#"let h0 = query::ham_terms(hir, "H₀");"#,
        r#"if name == "H" {"#,
        r#"if matches!(name, "x_c" | "zν") {"#,
        r#""N" => false,"#,
        r#"if name == "Sᶻ" {"#,
        r#"if matches!(state, "vac" | "GS" | "Ω") {"#,
        r#"if "ρ" != state {"#,
        r#"self.module.symbols.get("Λ")"#,
        r#"if let Some(&node) = produced_by.get("H_eff") {"#,
        r#""H₀" => unperturbed(hir),"#,
        r#""H₁" | "K" => true,"#,
        r#"if matches!(name.as_str(), "ρ") {"#,
    ] {
        assert_eq!(violations(bad, &[VOCABULARY, LIBRARY]).len(), 1, "{bad}");
    }
    for fine in [
        r#"if name == "i" && self.module.symbols.get("i").is_none() {"#,
        r#"let s = format!("{name} == H");"#,
        r#"let x = "electric current";"#,
    ] {
        assert!(
            violations(fine, &[VOCABULARY, LIBRARY]).is_empty(),
            "{fine}"
        );
    }
}
