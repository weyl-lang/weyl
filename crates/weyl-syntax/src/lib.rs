//! Frontend foundation for the Weyl compiler:
//! source mapping, structured diagnostics, lossless lexer, lossless CST,
//! recursive descent parser, and canonical Unicode formatter.

pub mod ast;
pub mod cst;
pub mod diag;
pub mod fmt;
mod given;
pub mod lexer;
pub mod parser;
pub mod phrase;
mod sha256;
pub mod span;
mod statement;
pub mod token;

pub use cst::{
    GreenElement, GreenNode, GreenNodeBuilder, GreenToken, SyntaxElement, SyntaxKind, SyntaxNode,
    SyntaxToken,
};
pub use diag::{
    ClaimCause, ClaimDecision, ClaimFailure, DiagCode, DiagLabel, Diagnostic, ReasoningStep,
    Severity,
};
pub use fmt::{FormatMode, format_cst, format_cst_with_mode};
pub use lexer::{LexToken, lex};
pub use parser::{Parse, parse};
pub use sha256::sha256_hex;
pub use span::{FileId, LineCol, SourceFile, SourceMap, Span};
pub use token::{TokenForm, TokenKind, decode_subscript, decode_superscript};

#[cfg(test)]
mod tests {
    use super::*;

    const TORIC_BENCHMARK: &str = include_str!("../../../examples/toric_boundary.weyl");

    #[test]
    fn lossless_roundtrip_on_toric_benchmark() {
        let mut sm = SourceMap::new();
        let fid = sm.add_file("examples/toric_boundary.weyl", TORIC_BENCHMARK);
        let parsed = parse(TORIC_BENCHMARK, fid);
        assert!(
            parsed.is_ok(),
            "benchmark should parse cleanly, got diagnostics: {:?}",
            parsed.diagnostics
        );
        let root = parsed.syntax();
        assert_eq!(root.text(), TORIC_BENCHMARK);
    }

    #[test]
    fn every_example_parses_and_survives_formatting() {
        let examples = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
        let mut failures = Vec::new();
        let mut seen = 0;
        for entry in std::fs::read_dir(examples).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|e| e != "weyl") {
                continue;
            }
            seen += 1;
            let source = std::fs::read_to_string(&path).unwrap();
            let parsed = parse(&source, FileId(0));
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            for d in &parsed.diagnostics {
                let line = d
                    .labels
                    .first()
                    .map(|l| source[..l.span.start as usize].lines().count())
                    .unwrap_or(0);
                failures.push(format!("{name}:{line}: {} {:?}", d.message, d.help));
            }
            if parsed.syntax().text() != source {
                failures.push(format!("{name}: the tree does not spell the source"));
            }
            for stmt in parsed.syntax().children() {
                let read = match stmt.kind() {
                    SyntaxKind::DefineStmt => ast::statement::definition(&stmt).is_some(),
                    SyntaxKind::ClaimStmt => {
                        let clauses = ast::claim::clauses(&stmt);
                        !clauses.is_empty() && clauses.iter().all(|c| c.claim.is_some())
                    }
                    _ => true,
                };
                if !read {
                    failures.push(format!("{name}: not read: `{}`", stmt.trimmed_text()));
                }
            }
            let formatted = format_cst(&parsed.syntax());
            let reparsed = parse(&formatted, FileId(0));
            for d in &reparsed.diagnostics {
                let at = d.labels.first().map_or(0, |l| l.span.start as usize);
                let line = formatted[at..].lines().next().unwrap_or_default();
                failures.push(format!("{name}: formatted, {} at `{line}`", d.message));
            }
            let again = format_cst(&reparsed.syntax());
            if let Some((once, twice)) = formatted.lines().zip(again.lines()).find(|(a, b)| a != b)
            {
                failures.push(format!(
                    "{name}: formatting is not stable: `{once}` becomes `{twice}`"
                ));
            }
        }
        assert!(seen > 0);
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    #[test]
    fn formatter_is_idempotent_on_toric_benchmark() {
        let fid = FileId(0);
        let parsed = parse(TORIC_BENCHMARK, fid);
        let formatted = format_cst(&parsed.syntax());
        assert_eq!(formatted, TORIC_BENCHMARK);

        let reparsed = parse(&formatted, fid);
        assert_eq!(format_cst(&reparsed.syntax()), formatted);
    }

    #[test]
    fn formatter_normalizes_ascii_fallbacks_without_reordering() {
        let src = "define A_v:=\\prod_{l \\ni v} σˣ_l for v \\in vertices(Λ)\nclaim [P_i, σˣ_{d_i}]_+ = 0\n";
        let fid = FileId(0);
        let parsed = parse(src, fid);
        assert_eq!(parsed.syntax().text(), src);
        let formatted = format_cst(&parsed.syntax());
        assert!(formatted.contains("≔"));
        assert!(formatted.contains("∏"));
        assert!(formatted.contains("∋"));
        assert!(formatted.contains("∈"));
        assert!(formatted.contains("]₊"));
        // Idempotent second pass
        let reparsed = parse(&formatted, fid);
        assert_eq!(format_cst(&reparsed.syntax()), formatted);
    }

    #[test]
    fn parser_recovers_from_malformed_line_and_stays_lossless() {
        let src = "model test\n??? garbage tokens here\ngiven J : positive integer\n";
        let fid = FileId(0);
        let parsed = parse(src, fid);
        assert!(!parsed.is_ok());
        assert_eq!(parsed.syntax().text(), src);
        let children = parsed.syntax().children();
        assert!(children.iter().any(|n| n.kind() == SyntaxKind::ModelStmt));
        assert!(children.iter().any(|n| n.kind() == SyntaxKind::ErrorStmt));
        assert!(children.iter().any(|n| n.kind() == SyntaxKind::GivenStmt));
    }

    #[test]
    fn sourcemap_line_col_and_diagnostic_rendering() {
        let mut sm = SourceMap::new();
        let src = "model demo\ngiven J : real number\n";
        let fid = sm.add_file("demo.weyl", src);
        let start = src.find("real number").unwrap() as u32;
        let span = Span::new(fid, start, start + "real number".len() as u32);
        let (s, e) = sm.line_col(span).unwrap();
        assert_eq!(s, LineCol { line: 2, col: 11 });
        assert_eq!(e, LineCol { line: 2, col: 22 });

        let diag = Diagnostic::error(
            DiagCode::E0412,
            "pCUT requires a provably equidistant unperturbed spectrum",
        )
        .with_primary_label(span, "J is a continuous symbol")
        .with_reasoning("T-Pcut", Some(span), "no common energy quantum exists")
        .with_help("write `given J : positive integer`");

        let rendered = diag.render(&sm);
        assert!(rendered.contains("error[E0412]"));
        assert!(rendered.contains("demo.weyl:2:11"));
        assert!(rendered.contains("= help: write `given J : positive integer`"));

        let json_val = diag.to_json(&sm);
        assert_eq!(json_val["code"], "E0412");
        assert_eq!(json_val["rule"], "T-Pcut");
    }
}

#[cfg(test)]
mod combinator_tests {
    use super::*;

    fn combinators(src: &str) -> Vec<String> {
        let parsed = parse(src, FileId(0));
        assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
        assert_eq!(parsed.syntax().text(), src, "parser must stay lossless");
        fn walk(node: &SyntaxNode, out: &mut Vec<String>) {
            if node.kind() == SyntaxKind::CombinatorExpr {
                out.push(node.trimmed_text());
            }
            for child in node.children() {
                walk(&child, out);
            }
        }
        let mut out = Vec::new();
        walk(&parsed.syntax(), &mut out);
        out
    }

    #[test]
    fn every_high_level_construction_parses_to_a_combinator_node() {
        let src = "\
define bulk ≔ gauge ℤ₂ in (J · paramagnet on vertices(Λ)) with flux energy J
define R ≔ boundary terms of bulk at ∂Λ condensing {1, e}
define T ≔ stack(M₁, M₂) + V
define U ≔ couple M₁, M₂ by V
define 𝒟 ≔ condense {1, e₁e₂} in D(ℤ₂) ⊠ D(ℤ₂)
define K ≔ integrate out H₀ in H to O(x⁴)
claim dual of (R + x S) under KW(∂Λ) = S + x R
";
        let found = combinators(src);
        assert_eq!(
            found,
            vec![
                "gauge ℤ₂ in (J · paramagnet on vertices(Λ)) with flux energy J",
                "paramagnet on vertices(Λ)",
                "boundary terms of bulk at ∂Λ condensing {1, e}",
                "stack(M₁, M₂)",
                "couple M₁, M₂ by V",
                "condense {1, e₁e₂} in D(ℤ₂) ⊠ D(ℤ₂)",
                "integrate out H₀ in H to O(x⁴)",
                "dual of (R + x S) under KW(∂Λ)",
            ]
        );
    }

    #[test]
    fn head_words_stay_ordinary_identifiers_elsewhere() {
        assert!(combinators("define gauge ≔ x + 1\ndefine y ≔ gauge + dual\n").is_empty());
    }

    #[test]
    fn pipe_norm_does_not_swallow_the_rest_of_the_line() {
        // `|G|` is a norm: the `= 1` stays a claim clause instead of being
        // absorbed into the braket, and the sum after `1/|G|` stays outside.
        let src = "claim |G| = 1\ndefine A_v ≔ 1/|G| Σ_{g ∈ G} A_v^g\n";
        let parsed = parse(src, FileId(0));
        assert!(parsed.is_ok(), "diagnostics: {:?}", parsed.diagnostics);

        fn find(node: &SyntaxNode, kind: SyntaxKind, out: &mut Vec<SyntaxNode>) {
            if node.kind() == kind {
                out.push(node.clone());
            }
            for child in node.children() {
                find(&child, kind, out);
            }
        }
        let mut brakets = Vec::new();
        find(&parsed.syntax(), SyntaxKind::BraketExpr, &mut brakets);
        assert_eq!(brakets.len(), 2);
        assert_eq!(brakets[0].text(), "|G|");
        assert_eq!(brakets[1].text(), "|G|");

        let claim = parsed
            .syntax()
            .children()
            .into_iter()
            .find(|n| n.kind() == SyntaxKind::ClaimStmt)
            .expect("claim statement");
        assert!(
            claim
                .children()
                .iter()
                .any(|n| n.kind() == SyntaxKind::RelationClaim),
            "the `= 1` clause must survive outside the braket: {claim:?}"
        );
    }
}
