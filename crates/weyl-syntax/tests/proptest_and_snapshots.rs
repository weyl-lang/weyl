//! Property tests (`proptest`) and diagnostic snapshot tests (`insta`) for `weyl-syntax`.

use proptest::prelude::*;
use weyl_syntax::{DiagCode, Diagnostic, FileId, SourceMap, Span, lex, parse};

proptest! {
    #[test]
    fn lex_covers_every_byte_without_gaps(src in "\\PC{0,256}") {
        let tokens = lex(&src);
        let mut cursor = 0usize;
        let mut rebuilt = String::with_capacity(src.len());
        for tok in &tokens {
            prop_assert_eq!(tok.start, cursor);
            let end = cursor + tok.text.len();
            prop_assert!(end <= src.len());
            prop_assert_eq!(tok.text, &src[cursor..end]);
            rebuilt.push_str(tok.text);
            cursor = end;
        }
        prop_assert_eq!(cursor, src.len());
        prop_assert_eq!(rebuilt, src);
    }

    #[test]
    fn parse_is_lossless_on_arbitrary_utf8(src in "\\PC{0,256}") {
        let parsed = parse(&src, FileId(0));
        prop_assert_eq!(parsed.syntax().text(), src);
    }

    #[test]
    fn parse_is_lossless_on_weyl_token_soup(
        parts in prop::collection::vec(
            prop_oneof![
                Just("model ".to_string()),
                Just("given ".to_string()),
                Just("define ".to_string()),
                Just("claim ".to_string()),
                Just("expand ".to_string()),
                Just("require ".to_string()),
                Just("≔ ".to_string()),
                Just("σˣ_{i} ".to_string()),
                Just("σᶻ_{j} ".to_string()),
                Just(" + ".to_string()),
                Just(" - ".to_string()),
                Just("[".to_string()),
                Just("]".to_string()),
                Just("(".to_string()),
                Just(")".to_string()),
                Just("\n".to_string()),
                Just("-- comment\n".to_string()),
                "[a-zA-Z_][a-zA-Z0-9_]{0,6}",
                "[0-9]{1,4}",
            ],
            0..40,
        )
    ) {
        let src = parts.concat();
        let parsed = parse(&src, FileId(0));
        prop_assert_eq!(parsed.syntax().text(), src);
    }
}

#[test]
fn snapshot_diagnostic_render() {
    let mut sources = SourceMap::new();
    let src = "model demo\ngiven J : energy\ngiven a : length\ndefine bad ≔ J + a\n";
    let file = sources.add_file("demo.weyl", src);
    let offset = src.find("J + a").unwrap() as u32;
    let diag = Diagnostic::error(
        DiagCode::E0510,
        "physical dimension mismatch in addition: energy vs length",
    )
    .with_primary_label(
        Span::new(file, offset, offset + 5),
        "incompatible physical dimensions",
    )
    .with_help("check units or declare a natural-unit relation");

    insta::assert_snapshot!("diagnostic_render_e0510", diag.render(&sources));
}
