//! Lossless bidirectional formatter (`weylc fmt` / `weylc fmt --ascii`).
//!
//! The formatter:
//! - In Unicode mode (default), converts ASCII fallback operators (`:=`, `~>`, `->`, `\sum`,
//!   `\prod`, `]_+`, `\dagger`, etc.) to canonical Unicode symbols.
//! - In ASCII mode (`--ascii`), converts Unicode operators (`≔`, `⇝`, `→`, `Σ`, `∏`, `]₊`,
//!   `†`, `−`, etc.) to unambiguous ASCII spellings.
//! - Normalizes line endings, tabs, and trailing whitespace without rearranging,
//!   expanding, or destroying intentional column alignment.

use crate::cst::{SyntaxKind, SyntaxNode, SyntaxToken};
use crate::token::{TokenForm, TokenKind};

/// Target lexical representation for bidirectional formatting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FormatMode {
    #[default]
    Unicode,
    Ascii,
}

/// Format a parsed CST into canonical Unicode Weyl source text.
///
/// Idempotent: `format_cst(&parse(&format_cst(root), f).syntax()) == format_cst(root)`.
pub fn format_cst(root: &SyntaxNode) -> String {
    format_cst_with_mode(root, FormatMode::Unicode)
}

/// Format a parsed CST into either canonical Unicode or unambiguous ASCII source text.
pub fn format_cst_with_mode(root: &SyntaxNode, mode: FormatMode) -> String {
    let tokens = root.descendants_tokens();
    if tokens.is_empty() {
        return String::new();
    }

    let label_hyphens: Vec<u32> = root
        .descendants()
        .iter()
        .filter(|node| node.kind() == SyntaxKind::SpinLabel)
        .flat_map(SyntaxNode::descendants_tokens)
        .filter(|tok| tok.kind() == TokenKind::Minus)
        .map(|tok| tok.offset())
        .collect();
    let mut out = String::with_capacity(root.text_len() as usize + 16);
    let mut brace_depth = 0usize;

    for i in 0..tokens.len() {
        let tok = &tokens[i];
        let prev = i.checked_sub(1).and_then(|idx| tokens.get(idx));
        let next = tokens.get(i + 1);

        match tok.kind() {
            TokenKind::LBrace => {
                brace_depth += 1;
                out.push('{');
            }
            TokenKind::RBrace => {
                brace_depth = brace_depth.saturating_sub(1);
                out.push('}');
            }
            TokenKind::Newline => {
                // Strip trailing horizontal spaces before newline.
                while out.ends_with(' ') {
                    out.pop();
                }
                out.push('\n');
            }
            TokenKind::Whitespace => {
                // If followed immediately by newline or EOF, drop trailing whitespace.
                if matches!(next.map(SyntaxToken::kind), Some(TokenKind::Newline) | None) {
                    continue;
                }
                // Replace tabs with 4 spaces while preserving intentional column alignment spaces.
                for ch in tok.text().chars() {
                    if ch == '\t' {
                        out.push_str("    ");
                    } else {
                        out.push(' ');
                    }
                }
            }
            TokenKind::Minus => match mode {
                FormatMode::Ascii => out.push('-'),
                FormatMode::Unicode if tok.form() == TokenForm::AsciiFallback => {
                    // Keep ASCII `-` inside hyphenated prose/identifiers like `dlog-Padé`,
                    // `one-particle`, `double-double`, and in a label such as `spin-1`.
                    // Convert standalone math minus to canonical `−`.
                    let is_hyphenated_word = matches!(
                        (prev.map(SyntaxToken::kind), next.map(SyntaxToken::kind)),
                        (Some(TokenKind::Ident), Some(TokenKind::Ident))
                    ) || label_hyphens.contains(&tok.offset());
                    if is_hyphenated_word {
                        out.push('-');
                    } else {
                        emit_binary_spaced(&mut out, "−", prev, next, brace_depth, false);
                    }
                }
                FormatMode::Unicode => out.push_str(tok.text()),
            },
            kind => match mode {
                FormatMode::Unicode => {
                    if let Some(canon) = kind.canonical_symbol() {
                        let is_spaced_op = matches!(
                            kind,
                            TokenKind::ColonEq
                                | TokenKind::ElemOf
                                | TokenKind::NotElemOf
                                | TokenKind::Contains
                                | TokenKind::BiArrow
                                | TokenKind::Arrow
                                | TokenKind::Mapsto
                                | TokenKind::RewriteArrow
                                | TokenKind::BiRewriteArrow
                                | TokenKind::FatArrow
                                | TokenKind::Approx
                        );
                        if is_spaced_op && tok.form() == TokenForm::AsciiFallback {
                            emit_binary_spaced(&mut out, canon, prev, next, brace_depth, true);
                        } else {
                            out.push_str(canon);
                        }
                    } else {
                        out.push_str(tok.text());
                    }
                }
                FormatMode::Ascii => {
                    if let Some(ascii) = kind.ascii_symbol() {
                        let needs_sep = ascii.starts_with('\\')
                            && next.is_some_and(|n| {
                                matches!(
                                    n.kind(),
                                    TokenKind::Ident
                                        | TokenKind::KwFor
                                        | TokenKind::KwIn
                                        | TokenKind::KwOn
                                        | TokenKind::KwOf
                                        | TokenKind::KwTo
                                        | TokenKind::KwBy
                                        | TokenKind::KwAt
                                        | TokenKind::KwFrom
                                        | TokenKind::KwAnd
                                        | TokenKind::KwOr
                                        | TokenKind::KwWhere
                                        | TokenKind::KwWith
                                )
                            });
                        out.push_str(ascii);
                        if needs_sep {
                            out.push(' ');
                        }
                    } else {
                        out.push_str(tok.text());
                    }
                }
            },
        }
    }

    // Trim trailing spaces at EOF.
    while out.ends_with(' ') {
        out.pop();
    }
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

fn emit_binary_spaced(
    out: &mut String,
    sym: &str,
    prev: Option<&SyntaxToken>,
    next: Option<&SyntaxToken>,
    brace_depth: usize,
    force_space_after: bool,
) {
    let need_space_before = brace_depth == 0
        && prev.is_some_and(|p| {
            !p.kind().is_trivia()
                && !matches!(
                    p.kind(),
                    TokenKind::LParen | TokenKind::LBracket | TokenKind::LBrace
                )
        });
    if need_space_before && !out.ends_with(' ') && !out.ends_with('\n') {
        out.push(' ');
    }
    out.push_str(sym);
    let need_space_after =
        force_space_after && brace_depth == 0 && next.is_some_and(|n| !n.kind().is_trivia());
    if need_space_after {
        out.push(' ');
    }
}
