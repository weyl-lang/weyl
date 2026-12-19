#![no_main]

use libfuzzer_sys::fuzz_target;
use weyl_syntax::phrase::grammar;
use weyl_syntax::{FileId, Severity, SyntaxKind, SyntaxNode, lex, parse};

fn holds(node: &SyntaxNode, kind: SyntaxKind) -> bool {
    node.kind() == kind || node.children().iter().any(|child| holds(child, kind))
}

fuzz_target!(|data: &[u8]| {
    let [table, production, cut, rest @ ..] = data else {
        return;
    };
    let Ok(noise) = std::str::from_utf8(rest) else {
        return;
    };
    let grammar = grammar();
    let (keyword, productions) = grammar[usize::from(*table) % grammar.len()];
    let production = &productions[usize::from(*production) % productions.len()];
    // The canonical form of a production, cut where the input says and continued by it.
    let cut = (0..=usize::from(*cut) % (production.form.len() + 1))
        .rev()
        .find(|&at| production.form.is_char_boundary(at))
        .unwrap_or(0);
    let phrase = format!("{}{noise}", &production.form[..cut]);
    if lex(&phrase).iter().all(|token| token.kind.is_trivia()) {
        return;
    }
    let src = match keyword {
        "given" => format!("given X : {phrase}\n"),
        "theorem" => format!("theorem t:\n  {phrase}\n"),
        keyword => format!("{keyword} {phrase}\n"),
    };
    let parsed = parse(&src, FileId(0));
    assert_eq!(parsed.syntax().text(), src);
    // A phrase is one of the productions of its statement, or a reported error.
    let refused = parsed
        .diagnostics
        .iter()
        .any(|d| d.severity == Severity::Error);
    let recognized = productions
        .iter()
        .any(|p| holds(&parsed.syntax(), p.kind));
    assert!(recognized || refused, "accepted outside the grammar:\n{src}");
});
