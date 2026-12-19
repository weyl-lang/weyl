//! Phrase productions.
//!
//! A phrase is the controlled wording after a statement keyword (`square lattice on a
//! torus (circumference L, height W)`, `pCUT of H around H₀ to O(x¹⁵)`). Each phrase has
//! one production: a [`SyntaxKind`], the canonical form shown in diagnostics, and a
//! recognizer over the significant tokens of the statement. A recognizer records the
//! nodes it would build as [`Event`]s, so that alternatives can be tried without touching
//! the tree; the parser replays the events of the production that matched.

use crate::cst::SyntaxKind;
use crate::lexer::LexToken;
use crate::token::TokenKind;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Event {
    Open(SyntaxKind),
    Close,
    Token,
    /// An expression over this many significant tokens, parsed by the expression grammar.
    Expr(usize),
}

/// One phrase production.
pub struct Production {
    pub kind: SyntaxKind,
    /// The canonical written form, with slots in capitals.
    pub form: &'static str,
    pub(crate) parse: fn(&mut Phrase<'_, '_>) -> bool,
}

/// The whole phrase grammar: each statement keyword with the productions of the phrase
/// written after it. `given` phrases follow `given NAME :`, `claim` phrases are the
/// clauses joined by `and`, `theorem` phrases are the clauses of a theorem.
pub fn grammar() -> [(&'static str, &'static [Production]); 11] {
    use crate::statement::{
        CHECK, CLAIM, COMPARE, DEFINE, ESTIMATE, EXPAND, REQUIRE, SOLVE, THEOREM, UNITS,
    };
    [
        ("units", UNITS),
        ("given", crate::given::GIVEN),
        ("define", DEFINE),
        ("claim", CLAIM),
        ("expand", EXPAND),
        ("estimate", ESTIMATE),
        ("compare", COMPARE),
        ("require", REQUIRE),
        ("solve", SOLVE),
        ("check", CHECK),
        ("theorem", THEOREM),
    ]
}

/// Where a phrase has to end for its production to match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum End {
    /// At the end of the statement.
    Statement,
    /// At the end of the statement or before `, NAME :`, the next declaration.
    Declaration,
    /// At the end of the statement or before `and`, the next clause.
    Clause,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Mark {
    at: usize,
    events: usize,
}

/// A cursor over the significant tokens of one statement.
pub(crate) struct Phrase<'t, 'a> {
    tokens: &'t [LexToken<'a>],
    significant: &'t [usize],
    at: usize,
    events: Vec<Event>,
    furthest: usize,
}

pub(crate) struct Match {
    pub kind: SyntaxKind,
    pub events: Vec<Event>,
    /// How many significant tokens the production took.
    pub taken: usize,
}

pub(crate) struct Mismatch {
    /// How many significant tokens the closest production accepted.
    pub accepted: usize,
    pub nearest: &'static str,
}

/// Match one production of `table` against the tokens at `significant`.
pub(crate) fn recognize(
    tokens: &[LexToken<'_>],
    significant: &[usize],
    table: &'static [Production],
    end: End,
) -> Result<Match, Mismatch> {
    let mut nearest: Option<(Mismatch, bool)> = None;
    for production in table {
        let mut phrase = Phrase {
            tokens,
            significant,
            at: 0,
            events: Vec::new(),
            furthest: 0,
        };
        let complete = (production.parse)(&mut phrase);
        let matched = complete
            && match end {
                End::Statement => phrase.at_end(),
                End::Declaration => phrase.at_declaration_end(),
                End::Clause => phrase.at_clause_end(),
            };
        if matched {
            return Ok(Match {
                kind: production.kind,
                taken: phrase.at,
                events: phrase.events,
            });
        }
        if nearest
            .as_ref()
            .is_none_or(|(best, whole)| (phrase.furthest, complete) > (best.accepted, *whole))
        {
            nearest = Some((
                Mismatch {
                    accepted: phrase.furthest,
                    nearest: production.form,
                },
                complete,
            ));
        }
    }
    Err(nearest.map_or(
        Mismatch {
            accepted: 0,
            nearest: "",
        },
        |(mismatch, _)| Mismatch {
            nearest: if mismatch.accepted == 0 {
                ""
            } else {
                mismatch.nearest
            },
            ..mismatch
        },
    ))
}

impl<'a> Phrase<'_, 'a> {
    fn token(&self, ahead: usize) -> Option<&LexToken<'a>> {
        self.significant
            .get(self.at + ahead)
            .map(|&index| &self.tokens[index])
    }

    pub(crate) fn at_end(&self) -> bool {
        self.at >= self.significant.len()
    }

    pub(crate) fn kind(&self) -> Option<TokenKind> {
        self.nth_kind(0)
    }

    pub(crate) fn nth_kind(&self, ahead: usize) -> Option<TokenKind> {
        self.token(ahead).map(|t| t.kind)
    }

    pub(crate) fn text(&self) -> &'a str {
        self.nth_text(0)
    }

    pub(crate) fn nth_text(&self, ahead: usize) -> &'a str {
        self.token(ahead).map_or("", |t| t.text)
    }

    pub(crate) fn is(&self, kind: TokenKind) -> bool {
        self.kind() == Some(kind)
    }

    pub(crate) fn is_word(&self, word: &str) -> bool {
        self.nth_is_word(0, word)
    }

    pub(crate) fn nth_is_word(&self, ahead: usize, word: &str) -> bool {
        self.token(ahead).is_some_and(|t| is_word(t, word))
    }

    pub(crate) fn is_one_of(&self, words: &[&str]) -> bool {
        words.iter().any(|w| self.is_word(w))
    }

    /// Whether the current token follows the previous one with nothing in between.
    pub(crate) fn adjacent(&self) -> bool {
        self.nth_adjacent(0)
    }

    pub(crate) fn nth_adjacent(&self, ahead: usize) -> bool {
        let at = self.at + ahead;
        at > 0
            && at < self.significant.len()
            && self.significant[at] == self.significant[at - 1] + 1
    }

    pub(crate) fn bump(&mut self) {
        debug_assert!(!self.at_end());
        self.events.push(Event::Token);
        self.at += 1;
        self.furthest = self.furthest.max(self.at);
    }

    pub(crate) fn eat(&mut self, kind: TokenKind) -> bool {
        let found = self.is(kind);
        if found {
            self.bump();
        }
        found
    }

    pub(crate) fn word(&mut self, word: &str) -> bool {
        let found = self.is_word(word);
        if found {
            self.bump();
        }
        found
    }

    /// Consume all of `words` in order, or nothing.
    pub(crate) fn words(&mut self, words: &[&str]) -> bool {
        let found = words
            .iter()
            .enumerate()
            .all(|(ahead, word)| self.nth_is_word(ahead, word));
        if found {
            for _ in words {
                self.bump();
            }
        }
        found
    }

    pub(crate) fn one_of(&mut self, words: &[&str]) -> bool {
        let found = self.is_one_of(words);
        if found {
            self.bump();
        }
        found
    }

    pub(crate) fn mark(&self) -> Mark {
        Mark {
            at: self.at,
            events: self.events.len(),
        }
    }

    pub(crate) fn reset(&mut self, mark: Mark) {
        self.at = mark.at;
        self.events.truncate(mark.events);
    }

    /// Recognize `body` as a node of `kind`; nothing is consumed when it fails.
    pub(crate) fn node(&mut self, kind: SyntaxKind, body: impl FnOnce(&mut Self) -> bool) -> bool {
        let mark = self.mark();
        self.events.push(Event::Open(kind));
        if body(self) {
            self.events.push(Event::Close);
            true
        } else {
            self.reset(mark);
            false
        }
    }

    /// Recognize `body` if it is there; nothing is consumed when it is not.
    pub(crate) fn optional(&mut self, body: impl FnOnce(&mut Self) -> bool) {
        let mark = self.mark();
        if !body(self) {
            self.reset(mark);
        }
    }

    /// Recognize `body`, or consume nothing and fail.
    pub(crate) fn attempt(&mut self, body: impl FnOnce(&mut Self) -> bool) -> bool {
        let mark = self.mark();
        let matched = body(self);
        if !matched {
            self.reset(mark);
        }
        matched
    }

    /// Whether the cursor is at the end of the statement or before `, NAME :`.
    pub(crate) fn at_declaration_end(&self) -> bool {
        self.at_end() || self.at_next_declaration()
    }

    pub(crate) fn at_next_declaration(&self) -> bool {
        if !self.is(TokenKind::Comma) {
            return false;
        }
        let mut probe = Phrase {
            tokens: self.tokens,
            significant: self.significant,
            at: self.at + 1,
            events: Vec::new(),
            furthest: 0,
        };
        probe.name() && probe.is(TokenKind::Colon)
    }

    /// Whether the cursor is at the end of the statement or before `[,] and`.
    pub(crate) fn at_clause_end(&self) -> bool {
        self.at_end()
            || self.is(TokenKind::KwAnd)
            || (self.is(TokenKind::Comma) && self.nth_kind(1) == Some(TokenKind::KwAnd))
    }

    /// A comma that continues a list rather than ending the clause.
    pub(crate) fn clause_comma(&mut self) -> bool {
        !self.at_clause_end() && self.eat(TokenKind::Comma)
    }

    /// Consume tokens up to the end of the clause; at least one.
    pub(crate) fn rest_of_clause(&mut self) -> bool {
        let start = self.at;
        while !self.at_clause_end() {
            self.bump();
        }
        self.at > start
    }

    /// A comma that continues a list rather than starting the next declaration.
    pub(crate) fn list_comma(&mut self) -> bool {
        !self.at_next_declaration() && self.eat(TokenKind::Comma)
    }

    /// An expression: the tokens up to the first one outside brackets where `stop` holds,
    /// or to the end of the statement. At least one token.
    pub(crate) fn expr_until(&mut self, stop: impl Fn(&Self) -> bool) -> bool {
        let start = self.at;
        let mut depth = 0usize;
        while !self.at_end() {
            match self.kind() {
                Some(TokenKind::LParen | TokenKind::LBracket | TokenKind::LBrace) => depth += 1,
                Some(
                    TokenKind::RParen
                    | TokenKind::RBracket
                    | TokenKind::RBracketPlus
                    | TokenKind::RBrace,
                ) => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                }
                _ if depth == 0 && self.at > start && stop(self) => break,
                _ => {}
            }
            self.at += 1;
        }
        let taken = self.at - start;
        if taken == 0 || depth != 0 {
            self.at = start;
            return false;
        }
        self.furthest = self.furthest.max(self.at);
        self.events.push(Event::Open(SyntaxKind::Operand));
        self.events.push(Event::Expr(taken));
        self.events.push(Event::Close);
        true
    }

    /// An expression up to one of `kinds` outside brackets.
    pub(crate) fn expr_before(&mut self, kinds: &[TokenKind]) -> bool {
        self.expr_until(|p| p.kind().is_some_and(|kind| kinds.contains(&kind)))
    }

    /// A variable: a name with its subscripts, without a power (`x`, `κ₁`, `t_ab`).
    pub(crate) fn variable(&mut self) -> bool {
        if !self.is(TokenKind::Ident) {
            return false;
        }
        self.node(SyntaxKind::NameRef, |p| {
            p.bump();
            loop {
                if !p.adjacent() {
                    break;
                }
                match p.kind() {
                    Some(TokenKind::Subscript) => p.bump(),
                    Some(TokenKind::Underscore) => {
                        let subscript = p.attempt(|p| {
                            p.bump();
                            p.adjacent()
                                && (p.eat(TokenKind::Ident)
                                    || p.eat(TokenKind::Number)
                                    || p.balanced())
                        });
                        if !subscript {
                            break;
                        }
                    }
                    _ => break,
                }
            }
            true
        })
    }

    /// A signed whole number, a fraction, a decimal or `∞`.
    pub(crate) fn value(&mut self) -> bool {
        self.rational()
    }

    /// `( … )`, `[ … ]` or `{ … }` with everything inside, brackets balanced.
    pub(crate) fn balanced(&mut self) -> bool {
        let close = match self.kind() {
            Some(TokenKind::LParen) => TokenKind::RParen,
            Some(TokenKind::LBracket) => TokenKind::RBracket,
            Some(TokenKind::LBrace) => TokenKind::RBrace,
            _ => return false,
        };
        self.attempt(|p| {
            p.bump();
            while !p.at_end() && !p.is(close) {
                let nested = matches!(
                    p.kind(),
                    Some(TokenKind::LParen | TokenKind::LBracket | TokenKind::LBrace)
                );
                if nested {
                    if !p.balanced() {
                        return false;
                    }
                } else {
                    p.bump();
                }
            }
            p.eat(close)
        })
    }

    /// A script attached to the previous token: `₁`, `ˣ`, `_i`, `_{3−i}`, `^top`, `^{a b}`.
    fn script(&mut self) -> bool {
        if !self.adjacent() {
            return false;
        }
        match self.kind() {
            Some(TokenKind::Subscript | TokenKind::Superscript) => {
                self.bump();
                true
            }
            Some(TokenKind::Underscore | TokenKind::Caret) => self.attempt(|p| {
                p.bump();
                if !p.adjacent() {
                    return false;
                }
                match p.kind() {
                    Some(TokenKind::Ident | TokenKind::Number) => {
                        p.bump();
                        true
                    }
                    Some(TokenKind::LBrace) => p.balanced(),
                    _ => false,
                }
            }),
            _ => false,
        }
    }

    /// A name with its scripts: `Λ`, `∂Λ`, `d_i`, `κ₁`, `c↑_{3−i}`, `W_e^top`.
    pub(crate) fn name(&mut self) -> bool {
        if !self.is(TokenKind::Ident) {
            return false;
        }
        self.node(SyntaxKind::NameRef, |p| {
            p.bump();
            while p.script() {}
            true
        })
    }

    /// A whole number.
    pub(crate) fn integer(&mut self) -> bool {
        let found = self.is(TokenKind::Number) && self.text().bytes().all(|b| b.is_ascii_digit());
        if found {
            self.node(SyntaxKind::NumberLit, |p| {
                p.bump();
                true
            });
        }
        found
    }

    /// A size: a whole number or a named parameter.
    pub(crate) fn extent(&mut self) -> bool {
        self.integer() || self.name()
    }

    /// `[−] N [/ M]`, a vulgar fraction or a decimal.
    pub(crate) fn rational(&mut self) -> bool {
        self.node(SyntaxKind::NumberLit, |p| {
            let _ = p.eat(TokenKind::Minus) || p.eat(TokenKind::Plus);
            if !p.eat(TokenKind::Number) {
                return false;
            }
            p.optional(|p| p.eat(TokenKind::Slash) && p.eat(TokenKind::Number));
            true
        })
    }
}

fn is_word(token: &LexToken<'_>, word: &str) -> bool {
    (token.kind == TokenKind::Ident || token.kind.is_aux_keyword() || token.kind.is_stmt_keyword())
        && token.text.eq_ignore_ascii_case(word)
}
