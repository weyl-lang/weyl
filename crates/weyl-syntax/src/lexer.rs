//! Lossless lexer preserving all whitespace, newlines, `--` line comments,
//! and whether each symbol was written in canonical Unicode or ASCII fallback.

use crate::token::{TokenForm, TokenKind, subscript_char_to_ascii, superscript_char_to_ascii};

/// A single lossless lexical token referencing a byte slice of the original source.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct LexToken<'a> {
    pub kind: TokenKind,
    pub form: TokenForm,
    pub start: usize,
    pub text: &'a str,
}

impl<'a> LexToken<'a> {
    pub const fn end(&self) -> usize {
        self.start + self.text.len()
    }
}

fn is_weyl_ident_start(c: char) -> bool {
    // Allow standard Unicode identifiers plus ∂ (partial/boundary), ℏ, mathematical
    // alphanumeric symbols (e.g., 𝒞, ℤ, 𝒢, 𝒯, 𝒫), arrows like ↑/↓, and ⊥ (as in `C₂⊥`).
    if c == 'Σ' || c == '∏' {
        return false;
    }
    if superscript_char_to_ascii(c).is_some() || subscript_char_to_ascii(c).is_some() {
        return false;
    }
    unicode_ident::is_xid_start(c)
        || matches!(c, '∂' | 'ℏ' | '↑' | '↓' | '⊥' | '±')
        || ('\u{2100}'..='\u{214F}').contains(&c)
        || ('\u{1D400}'..='\u{1D7FF}').contains(&c)
}

fn is_weyl_ident_continue(c: char) -> bool {
    if c == '_' || c == 'Σ' || c == '∏' {
        // Keep `_` separate so subscript syntax (`A_v`, `d_i`, `H_eff`) is parsed uniformly.
        return false;
    }
    if c == '·' {
        // The product sign is `XID_Continue`; `S·S` is a product of two names.
        return false;
    }
    if superscript_char_to_ascii(c).is_some() || subscript_char_to_ascii(c).is_some() {
        return false;
    }
    unicode_ident::is_xid_continue(c)
        || matches!(c, '∂' | '′' | 'ℏ' | '↑' | '↓' | '⊥' | '±')
        || ('\u{2100}'..='\u{214F}').contains(&c)
        || ('\u{1D400}'..='\u{1D7FF}').contains(&c)
}

/// Tokenize `src` losslessly so that concatenating all token texts equals `src`.
pub fn lex(src: &str) -> Vec<LexToken<'_>> {
    let mut tokens = Vec::new();
    let bytes = src.as_bytes();
    let len = src.len();
    let mut pos = 0usize;

    while pos < len {
        let rest = &src[pos..];
        let start = pos;
        let first = rest.chars().next().unwrap();

        // 1. Newlines (\r\n or \n)
        if first == '\n' {
            pos += 1;
            tokens.push(LexToken {
                kind: TokenKind::Newline,
                form: TokenForm::Canonical,
                start,
                text: &src[start..pos],
            });
            continue;
        }
        if first == '\r' {
            pos += if bytes.get(pos + 1) == Some(&b'\n') {
                2
            } else {
                1
            };
            tokens.push(LexToken {
                kind: TokenKind::Newline,
                form: TokenForm::AsciiFallback,
                start,
                text: &src[start..pos],
            });
            continue;
        }

        // 2. Horizontal whitespace
        if first.is_whitespace() {
            let mut has_tab = false;
            while pos < len {
                let c = src[pos..].chars().next().unwrap();
                if c == '\n' || c == '\r' || !c.is_whitespace() {
                    break;
                }
                if c == '\t' {
                    has_tab = true;
                }
                pos += c.len_utf8();
            }
            tokens.push(LexToken {
                kind: TokenKind::Whitespace,
                form: if has_tab {
                    TokenForm::AsciiFallback
                } else {
                    TokenForm::Canonical
                },
                start,
                text: &src[start..pos],
            });
            continue;
        }

        // 3. Line comment: `-- ...` until newline
        if rest.starts_with("--") {
            pos += 2;
            while pos < len {
                let c = src[pos..].chars().next().unwrap();
                if c == '\n' || c == '\r' {
                    break;
                }
                pos += c.len_utf8();
            }
            tokens.push(LexToken {
                kind: TokenKind::Comment,
                form: TokenForm::Canonical,
                start,
                text: &src[start..pos],
            });
            continue;
        }

        // 4. String literals
        if first == '"' {
            pos += 1;
            let mut closed = false;
            while pos < len {
                let c = src[pos..].chars().next().unwrap();
                pos += c.len_utf8();
                if c == '\\' && pos < len {
                    let next = src[pos..].chars().next().unwrap();
                    pos += next.len_utf8();
                } else if c == '"' {
                    closed = true;
                    break;
                }
            }
            tokens.push(LexToken {
                kind: if closed {
                    TokenKind::StringLit
                } else {
                    TokenKind::Unknown
                },
                form: TokenForm::Canonical,
                start,
                text: &src[start..pos],
            });
            continue;
        }

        // 5. LaTeX-style ASCII fallbacks (`\sum`, `\prod`, `\dagger`, `\otimes`, etc.)
        if first == '\\' {
            let mut end = pos + 1;
            while end < len {
                let c = src[end..].chars().next().unwrap();
                if c.is_ascii_alphabetic() {
                    end += 1;
                } else {
                    break;
                }
            }
            let cmd = &src[pos..end];
            let kind = match cmd {
                "\\sum" => Some(TokenKind::Sum),
                "\\prod" => Some(TokenKind::Prod),
                "\\dagger" => Some(TokenKind::Dagger),
                "\\otimes" => Some(TokenKind::Tensor),
                "\\oplus" => Some(TokenKind::DirectSum),
                "\\boxtimes" => Some(TokenKind::BoxTimes),
                "\\triangleright" => Some(TokenKind::Act),
                "\\in" => Some(TokenKind::ElemOf),
                "\\notin" => Some(TokenKind::NotElemOf),
                "\\ni" => Some(TokenKind::Contains),
                "\\leftrightarrow" => Some(TokenKind::BiArrow),
                "\\to" | "\\rightarrow" => Some(TokenKind::Arrow),
                "\\mapsto" => Some(TokenKind::Mapsto),
                "\\leadsto" => Some(TokenKind::RewriteArrow),
                "\\Rightarrow" => Some(TokenKind::FatArrow),
                "\\approx" => Some(TokenKind::Approx),
                "\\cdot" => Some(TokenKind::Cdot),
                "\\le" | "\\leq" => Some(TokenKind::Le),
                "\\ge" | "\\geq" => Some(TokenKind::Ge),
                _ => None,
            };
            if let Some(kind) = kind {
                pos = end;
                tokens.push(LexToken {
                    kind,
                    form: TokenForm::AsciiFallback,
                    start,
                    text: &src[start..pos],
                });
                continue;
            }
        }

        // 6. Multi-character operators & delimiters
        let multi: Option<(usize, TokenKind, TokenForm)> = if rest.starts_with("]₊") {
            Some(("]₊".len(), TokenKind::RBracketPlus, TokenForm::Canonical))
        } else if rest.starts_with("]_+") {
            Some((3, TokenKind::RBracketPlus, TokenForm::AsciiFallback))
        } else if rest.starts_with(":=") {
            Some((2, TokenKind::ColonEq, TokenForm::AsciiFallback))
        } else if rest.starts_with("<~>") {
            Some((3, TokenKind::BiRewriteArrow, TokenForm::AsciiFallback))
        } else if rest.starts_with("<->") {
            Some((3, TokenKind::BiArrow, TokenForm::AsciiFallback))
        } else if rest.starts_with("|->") {
            Some((3, TokenKind::Mapsto, TokenForm::AsciiFallback))
        } else if rest.starts_with("->") {
            Some((2, TokenKind::Arrow, TokenForm::AsciiFallback))
        } else if rest.starts_with("~>") {
            Some((2, TokenKind::RewriteArrow, TokenForm::AsciiFallback))
        } else if rest.starts_with("=>") {
            Some((2, TokenKind::FatArrow, TokenForm::AsciiFallback))
        } else if rest.starts_with("~=") {
            Some((2, TokenKind::Approx, TokenForm::AsciiFallback))
        } else if rest.starts_with("<=") {
            Some((2, TokenKind::Le, TokenForm::AsciiFallback))
        } else if rest.starts_with(">=") {
            Some((2, TokenKind::Ge, TokenForm::AsciiFallback))
        } else {
            None
        };

        if let Some((advance, kind, form)) = multi {
            pos += advance;
            tokens.push(LexToken {
                kind,
                form,
                start,
                text: &src[start..pos],
            });
            continue;
        }

        // 7. Single-character operators and delimiters
        let single: Option<(TokenKind, TokenForm)> = match first {
            '≔' => Some((TokenKind::ColonEq, TokenForm::Canonical)),
            'Σ' => Some((TokenKind::Sum, TokenForm::Canonical)),
            '∏' => Some((TokenKind::Prod, TokenForm::Canonical)),
            '†' => Some((TokenKind::Dagger, TokenForm::Canonical)),
            '⊗' => Some((TokenKind::Tensor, TokenForm::Canonical)),
            '⊕' => Some((TokenKind::DirectSum, TokenForm::Canonical)),
            '⊠' => Some((TokenKind::BoxTimes, TokenForm::Canonical)),
            '▷' => Some((TokenKind::Act, TokenForm::Canonical)),
            '⟨' => Some((TokenKind::LAngle, TokenForm::Canonical)),
            '⟩' => Some((TokenKind::RAngle, TokenForm::Canonical)),
            '[' => Some((TokenKind::LBracket, TokenForm::Canonical)),
            ']' => Some((TokenKind::RBracket, TokenForm::Canonical)),
            '(' => Some((TokenKind::LParen, TokenForm::Canonical)),
            ')' => Some((TokenKind::RParen, TokenForm::Canonical)),
            '{' => Some((TokenKind::LBrace, TokenForm::Canonical)),
            '}' => Some((TokenKind::RBrace, TokenForm::Canonical)),
            '|' => Some((TokenKind::Pipe, TokenForm::Canonical)),
            '‖' => Some((TokenKind::DoublePipe, TokenForm::Canonical)),
            ':' => Some((TokenKind::Colon, TokenForm::Canonical)),
            ',' => Some((TokenKind::Comma, TokenForm::Canonical)),
            ';' => Some((TokenKind::Semicolon, TokenForm::Canonical)),
            '⨟' => Some((TokenKind::DiagComp, TokenForm::Canonical)),
            '⇝' => Some((TokenKind::RewriteArrow, TokenForm::Canonical)),
            '↭' => Some((TokenKind::BiRewriteArrow, TokenForm::Canonical)),
            '⇒' => Some((TokenKind::FatArrow, TokenForm::Canonical)),
            '@' => Some((TokenKind::AtSign, TokenForm::Canonical)),
            '≁' => Some((TokenKind::NotSimilar, TokenForm::Canonical)),
            '.' => Some((TokenKind::Dot, TokenForm::Canonical)),
            '=' => Some((TokenKind::Eq, TokenForm::Canonical)),
            '≈' => Some((TokenKind::Approx, TokenForm::Canonical)),
            '~' => Some((TokenKind::Cohomologous, TokenForm::Canonical)),
            '×' => Some((TokenKind::Cross, TokenForm::Canonical)),
            '+' => Some((TokenKind::Plus, TokenForm::Canonical)),
            '−' => Some((TokenKind::Minus, TokenForm::Canonical)),
            '-' => Some((TokenKind::Minus, TokenForm::AsciiFallback)),
            '*' => Some((TokenKind::Star, TokenForm::Canonical)),
            '·' => Some((TokenKind::Cdot, TokenForm::Canonical)),
            '/' => Some((TokenKind::Slash, TokenForm::Canonical)),
            '<' => Some((TokenKind::Lt, TokenForm::Canonical)),
            '>' => Some((TokenKind::Gt, TokenForm::Canonical)),
            '≤' => Some((TokenKind::Le, TokenForm::Canonical)),
            '≥' => Some((TokenKind::Ge, TokenForm::Canonical)),
            '∈' => Some((TokenKind::ElemOf, TokenForm::Canonical)),
            '∉' => Some((TokenKind::NotElemOf, TokenForm::Canonical)),
            '∋' => Some((TokenKind::Contains, TokenForm::Canonical)),
            '↔' => Some((TokenKind::BiArrow, TokenForm::Canonical)),
            '→' => Some((TokenKind::Arrow, TokenForm::Canonical)),
            '↦' => Some((TokenKind::Mapsto, TokenForm::Canonical)),
            '^' => Some((TokenKind::Caret, TokenForm::Canonical)),
            '_' => Some((TokenKind::Underscore, TokenForm::Canonical)),
            _ => None,
        };

        if let Some((kind, form)) = single {
            pos += first.len_utf8();
            tokens.push(LexToken {
                kind,
                form,
                start,
                text: &src[start..pos],
            });
            continue;
        }

        // 8. Unicode superscript run
        if superscript_char_to_ascii(first).is_some() {
            while pos < len {
                let c = src[pos..].chars().next().unwrap();
                if superscript_char_to_ascii(c).is_some() {
                    pos += c.len_utf8();
                } else {
                    break;
                }
            }
            tokens.push(LexToken {
                kind: TokenKind::Superscript,
                form: TokenForm::Canonical,
                start,
                text: &src[start..pos],
            });
            continue;
        }

        // 9. Unicode subscript run
        if subscript_char_to_ascii(first).is_some() {
            while pos < len {
                let c = src[pos..].chars().next().unwrap();
                if subscript_char_to_ascii(c).is_some() {
                    pos += c.len_utf8();
                } else {
                    break;
                }
            }
            tokens.push(LexToken {
                kind: TokenKind::Subscript,
                form: TokenForm::Canonical,
                start,
                text: &src[start..pos],
            });
            continue;
        }

        // 10. Numbers (integer or decimal like `6.7` or `1.2`)
        if first.is_ascii_digit() {
            while pos < len && bytes[pos].is_ascii_digit() {
                pos += 1;
            }
            if pos + 1 < len && bytes[pos] == b'.' && bytes[pos + 1].is_ascii_digit() {
                pos += 1;
                while pos < len && bytes[pos].is_ascii_digit() {
                    pos += 1;
                }
            }
            tokens.push(LexToken {
                kind: TokenKind::Number,
                form: TokenForm::Canonical,
                start,
                text: &src[start..pos],
            });
            continue;
        }

        // 10b. Vulgar fractions (`spin-½`, `spin-³⁄₂` is spelled with digits) are numbers, and
        // so is `∞`, the limit point of a positive-integer parameter (`at J = ∞`).
        if matches!(first, '∞' | '½' | '⅓' | '⅔' | '¼' | '¾' | '⅕' | '⅙' | '⅛') {
            pos += first.len_utf8();
            tokens.push(LexToken {
                kind: TokenKind::Number,
                form: TokenForm::Canonical,
                start,
                text: &src[start..pos],
            });
            continue;
        }

        // 11. Identifiers & keywords
        if is_weyl_ident_start(first) {
            // Proper name of the group-cohomology fixed point in the surface grammar.
            if let Some(name) = ["Levin–Gu", "Levin-Gu"]
                .into_iter()
                .find(|name| src[start..].starts_with(name))
            {
                pos += name.len();
            } else {
                pos += first.len_utf8();
            }
            while pos < len {
                let c = src[pos..].chars().next().unwrap();
                if is_weyl_ident_continue(c) {
                    pos += c.len_utf8();
                } else {
                    break;
                }
            }
            let text = &src[start..pos];
            let kind = TokenKind::from_keyword(text);
            tokens.push(LexToken {
                kind,
                form: TokenForm::Canonical,
                start,
                text,
            });
            continue;
        }

        // 12. Fallback unknown character (never drops bytes)
        pos += first.len_utf8();
        tokens.push(LexToken {
            kind: TokenKind::Unknown,
            form: TokenForm::Canonical,
            start,
            text: &src[start..pos],
        });
    }

    tokens
}
