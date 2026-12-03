//! DESIGN.md A.8.1: the elaborator never branches on the spelling of a user
//! identifier. Semantics come from declarations (`claim … : Hermitian`, field
//! declarations, `for` clauses), so renaming `H`, `ρ`, `k` or a summation index
//! cannot change what a program means.
//!
//! This is a static check over the non-test source of `weyl-hir`: a string literal
//! that looks like an identifier must not be compared with a name, nor used to look
//! a name up, unless it is part of the language's own vocabulary.

use std::path::{Path, PathBuf};

/// Words the language itself defines: the imaginary unit, constants, built-in
/// functions, keywords inside phrases, and library labels (lattice edge sublattices,
/// anyon labels of the library's D(ℤ₂)).
const VOCABULARY: &[&str] = &[
    "i", "π", "pi", "cos", "sin", "exp", "sw", "or", "of", "in", "to", "by", "per", "tag", "label",
    "sum", "site", "0", "1", "e", "m", "h", "u", "d",
];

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
        && text.chars().count() <= 4
        && text
            .chars()
            .all(|c| c.is_alphanumeric() || "₀₁₂₃₄₅₆₇₈₉ᶻˣʸ′_∂".contains(c))
}

fn violations(source: &str) -> Vec<(usize, String)> {
    let code = source.split("#[cfg(test)]").next().unwrap_or(source);
    let mut out = Vec::new();
    for (n, line) in code.lines().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("//") {
            continue;
        }
        for (start, end, text) in literals(line) {
            if !identifier_like(text) || VOCABULARY.contains(&text) {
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
            if compared || looked_up {
                out.push((n + 1, line.trim().to_owned()));
            }
        }
    }
    out
}

#[test]
fn elaborator_never_branches_on_identifier_spelling() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    sources(&root, &mut files);
    files.sort();
    let found: Vec<String> = files
        .iter()
        .flat_map(|path| {
            let source = std::fs::read_to_string(path).unwrap();
            violations(&source)
                .into_iter()
                .map(move |(line, text)| format!("{}:{line}: {text}", path.display()))
        })
        .collect();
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
        r#"if "ρ" != state {"#,
        r#"self.module.symbols.get("Λ")"#,
    ] {
        assert_eq!(violations(bad).len(), 1, "{bad}");
    }
    for fine in [
        r#"if name == "i" && self.module.symbols.get("i").is_none() {"#,
        r#"let s = format!("{name} == H");"#,
        r#"let x = "electric current";"#,
    ] {
        assert!(violations(fine).is_empty(), "{fine}");
    }
}
