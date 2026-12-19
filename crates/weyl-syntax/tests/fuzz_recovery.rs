//! Parser and formatter stress test: on random bytes, random token soup and
//! mutated programs the parser never panics and never loses a byte, and formatting a legal
//! program is idempotent.

use weyl_syntax::phrase::grammar;
use weyl_syntax::{FileId, Severity, SyntaxKind, SyntaxNode, format_cst, lex, parse};

const EXAMPLES: [&str; 2] = [
    include_str!("../../../examples/toric_boundary.weyl"),
    include_str!("../../../examples/toric_gauge_combinators.weyl"),
];

/// Deterministic xorshift generator, local so the syntax layer needs no other crate.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

const VOCABULARY: &[&str] = &[
    "model",
    "units",
    "given",
    "define",
    "claim",
    "check",
    "require",
    "expand",
    "solve",
    "estimate",
    "compare",
    "theorem",
    "for",
    "in",
    "on",
    "with",
    "around",
    "to",
    "by",
    "at",
    "of",
    "from",
    "and",
    "or",
    "otherwise",
    "under",
    "condenses",
    "conserves",
    "gauge",
    "stack",
    "couple",
    "condense",
    "boundary",
    "terms",
    "dual",
    "duality",
    "↦",
    "integrate",
    "out",
    "paramagnet",
    "condensing",
    "flux",
    "energy",
    "≔",
    ":=",
    ":",
    "=",
    "≈",
    "+",
    "-",
    "−",
    "·",
    "*",
    "/",
    "⊗",
    "⊠",
    "⊕",
    "▷",
    "Σ",
    "∏",
    "∈",
    "∋",
    "∂",
    "↔",
    "(",
    ")",
    "[",
    "]",
    "{",
    "}",
    "⟨",
    "⟩",
    "|",
    ",",
    ".",
    "_",
    "^",
    "†",
    "₊",
    "σˣ",
    "σᶻ",
    "σʸ",
    "_{d_i}",
    "_{i+1}",
    "x¹⁵",
    "κ₁",
    "H₀",
    "A_v",
    "ℤ₂",
    "D(ℤ₂)",
    "𝒞",
    "Λ",
    "∂Λ",
    "0",
    "1",
    "42",
    "6.7",
    "½",
    "\"text\"",
    "\"unterminated",
    "--",
    "-- comment",
    " ",
    "  ",
    "\t",
    "\n",
    "\n\n",
    "\r\n",
    "\u{0}",
    "\u{7}",
    "§",
    "🙂",
    "\u{feff}",
];

/// The invariants every input must satisfy; returns whether the input parsed without errors.
fn exercise(src: &str) -> bool {
    let parsed = parse(src, FileId(0));
    let tree = parsed.syntax();
    assert_eq!(tree.text(), src, "the syntax tree lost or changed bytes");
    // Formatting must cope with trees that contain error nodes.
    let formatted = format_cst(&tree);
    let reparsed = parse(&formatted, FileId(0));
    assert_eq!(reparsed.syntax().text(), formatted);
    for d in &parsed.diagnostics {
        for label in &d.labels {
            assert!(label.span.start <= label.span.end);
            assert!(
                label.span.end as usize <= src.len(),
                "diagnostic outside the source"
            );
        }
    }
    if parsed.diagnostics.is_empty() {
        // A legal program stays legal, and formatting it again changes nothing.
        assert!(
            reparsed.diagnostics.is_empty(),
            "formatting broke a legal program:\n{src}"
        );
        assert_eq!(
            format_cst(&reparsed.syntax()),
            formatted,
            "formatting is not idempotent for:\n{src}"
        );
        true
    } else {
        false
    }
}

#[test]
fn examples_are_legal_and_format_idempotently() {
    let examples = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples");
    let mut seen = 0;
    for entry in std::fs::read_dir(examples).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "weyl") {
            let src = std::fs::read_to_string(&path).unwrap();
            assert!(exercise(&src), "{} does not parse", path.display());
            seen += 1;
        }
    }
    assert!(seen >= EXAMPLES.len());
}

#[test]
fn random_bytes_never_panic_and_never_lose_input() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for _ in 0..600 {
        let len = rng.below(200);
        let bytes: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
        exercise(&String::from_utf8_lossy(&bytes));
        // ASCII-heavy noise reaches deeper into the grammar than raw bytes do.
        let ascii: String = (0..len)
            .map(|_| (b' ' + (rng.next() % 95) as u8) as char)
            .collect();
        exercise(&ascii);
    }
}

#[test]
fn random_token_sequences_never_panic_and_never_lose_input() {
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    let mut legal = 0usize;
    for _ in 0..1500 {
        let len = 1 + rng.below(40);
        let mut src = String::new();
        for _ in 0..len {
            src.push_str(VOCABULARY[rng.below(VOCABULARY.len())]);
            if rng.below(3) != 0 {
                src.push(' ');
            }
        }
        if exercise(&src) {
            legal += 1;
        }
    }
    // Some of the soup is well-formed, so the idempotence branch is exercised too.
    assert!(legal > 0);
}

#[test]
fn mutated_programs_recover_without_losing_input() {
    let mut rng = Rng(0xA076_1D64_78BD_642F);
    let mut legal = 0usize;
    for round in 0..800 {
        let base = EXAMPLES[round % EXAMPLES.len()];
        let chars: Vec<char> = base.chars().collect();
        let mut out: Vec<char> = chars.clone();
        for _ in 0..1 + rng.below(4) {
            if out.is_empty() {
                break;
            }
            let at = rng.below(out.len());
            match rng.below(5) {
                // Delete a span.
                0 => {
                    let end = (at + 1 + rng.below(12)).min(out.len());
                    out.drain(at..end);
                }
                // Duplicate a span.
                1 => {
                    let end = (at + 1 + rng.below(12)).min(out.len());
                    let copy: Vec<char> = out[at..end].to_vec();
                    out.splice(at..at, copy);
                }
                // Insert a token from the vocabulary.
                2 => {
                    let tok: Vec<char> = VOCABULARY[rng.below(VOCABULARY.len())].chars().collect();
                    out.splice(at..at, tok);
                }
                // Swap two characters.
                3 => {
                    let other = rng.below(out.len());
                    out.swap(at, other);
                }
                // Truncate.
                _ => out.truncate(at),
            }
        }
        let src: String = out.into_iter().collect();
        if let Ok(dir) = std::env::var("WEYL_FUZZ_TRACE") {
            let _ = std::fs::write(format!("{dir}/last_input.weyl"), &src);
        }
        if exercise(&src) {
            legal += 1;
        }
    }
    assert!(
        legal > 0,
        "some mutations (e.g. inside comments) keep the program legal"
    );
}

fn holds(node: &SyntaxNode, kind: SyntaxKind) -> bool {
    node.kind() == kind || node.children().iter().any(|child| holds(child, kind))
}

#[test]
fn a_phrase_is_a_production_or_a_reported_error() {
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    for (keyword, productions) in grammar() {
        for production in productions {
            for _ in 0..200 {
                let cut = (0..=rng.below(production.form.len() + 1))
                    .rev()
                    .find(|&at| production.form.is_char_boundary(at))
                    .unwrap_or(0);
                let noise: Vec<&str> = (0..rng.below(6))
                    .map(|_| VOCABULARY[rng.below(VOCABULARY.len())])
                    .collect();
                let phrase = format!("{} {}", &production.form[..cut], noise.join(" "));
                if lex(&phrase).iter().all(|token| token.kind.is_trivia()) {
                    continue;
                }
                let src = match keyword {
                    "given" => format!("given X : {phrase}\n"),
                    "theorem" => format!("theorem t:\n  {phrase}\n"),
                    keyword => format!("{keyword} {phrase}\n"),
                };
                let parsed = parse(&src, FileId(0));
                assert_eq!(parsed.syntax().text(), src);
                let refused = parsed
                    .diagnostics
                    .iter()
                    .any(|d| d.severity == Severity::Error);
                let recognized = productions.iter().any(|p| holds(&parsed.syntax(), p.kind));
                assert!(
                    recognized || refused,
                    "accepted outside the grammar:\n{src}"
                );
            }
        }
    }
}
