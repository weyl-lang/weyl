//! Hand-written recursive descent parser with line-level error recovery
//! producing a lossless Concrete Syntax Tree (CST).

use crate::cst::{GreenNode, GreenNodeBuilder, SyntaxKind, SyntaxNode};
use crate::diag::{DiagCode, Diagnostic};
use crate::lexer::{LexToken, lex};
use crate::span::{FileId, Span};
use crate::token::{TokenForm, TokenKind};

/// Output of parsing a Weyl source file.
#[derive(Debug, Clone)]
pub struct Parse {
    green: std::sync::Arc<GreenNode>,
    pub diagnostics: Vec<Diagnostic>,
}

impl Parse {
    pub fn syntax(&self) -> SyntaxNode {
        SyntaxNode::new_root(std::sync::Arc::clone(&self.green))
    }

    pub fn is_ok(&self) -> bool {
        self.diagnostics.iter().all(|d| !d.is_error())
    }
}

/// Parse a Weyl source string into a lossless CST and syntax diagnostics.
pub fn parse(src: &str, file: FileId) -> Parse {
    let tokens = lex(src);
    let mut parser = Parser {
        file,
        tokens,
        pos: 0,
        builder: GreenNodeBuilder::new(),
        diagnostics: Vec::new(),
        combinator_depth: 0,
        expr_depth: 0,
        braket_operator_depth: 0,
    };
    parser.parse_source_file();
    let green = parser.builder.finish();
    Parse {
        green,
        diagnostics: parser.diagnostics,
    }
}

struct Parser<'a> {
    file: FileId,
    tokens: Vec<LexToken<'a>>,
    pos: usize,
    builder: GreenNodeBuilder,
    diagnostics: Vec<Diagnostic>,
    /// Nesting depth of high-level constructions being parsed.
    combinator_depth: u32,
    /// Nesting depth of parenthesized expressions.
    expr_depth: usize,
    /// Nesting depth of `⟨bra| op |ket⟩` operator slots, where `|` closes the operand.
    braket_operator_depth: u32,
}

impl<'a> Parser<'a> {
    fn at_eof(&self) -> bool {
        self.pos >= self.tokens.len()
    }

    /// Raw token kind at current cursor (including trivia).
    fn raw_kind(&self) -> Option<TokenKind> {
        self.tokens.get(self.pos).map(|t| t.kind)
    }

    /// Next non-trivia token index at or after `self.pos`.
    fn next_non_trivia_index(&self, from: usize) -> Option<usize> {
        let mut i = from;
        while i < self.tokens.len() {
            if !self.tokens[i].kind.is_trivia() {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    /// Peek kind of next non-trivia token.
    fn peek_kind(&self) -> Option<TokenKind> {
        self.next_non_trivia_index(self.pos)
            .map(|i| self.tokens[i].kind)
    }

    /// Peek kind of next non-trivia token on the SAME line (does not cross a newline).
    fn peek_same_line_kind(&self) -> Option<TokenKind> {
        let mut i = self.pos;
        while i < self.tokens.len() {
            match self.tokens[i].kind {
                TokenKind::Whitespace | TokenKind::Comment => i += 1,
                TokenKind::Newline => return None,
                k => return Some(k),
            }
        }
        None
    }

    /// Index and kind of the first non-trivia token at or after `from` on the current line.
    fn same_line_token_from(&self, from: usize) -> Option<(usize, TokenKind)> {
        let mut i = from;
        while i < self.tokens.len() {
            match self.tokens[i].kind {
                TokenKind::Whitespace | TokenKind::Comment => i += 1,
                TokenKind::Newline => return None,
                k => return Some((i, k)),
            }
        }
        None
    }

    /// The `|` and `⟩` at or after `from` on the line that could close a `|` opened just
    /// before it. Bracketed groups and `⟨…⟩` spans keep the ones inside them, and a closing
    /// bracket of an enclosing group ends the scan.
    fn closers_from(&self, from: usize) -> Vec<(usize, TokenKind)> {
        let mut out = Vec::new();
        let (mut brackets, mut angles) = (0usize, 0usize);
        for (i, tok) in self.tokens.iter().enumerate().skip(from) {
            match tok.kind {
                TokenKind::Newline => break,
                TokenKind::LParen | TokenKind::LBracket | TokenKind::LBrace => brackets += 1,
                TokenKind::RParen
                | TokenKind::RBracket
                | TokenKind::RBracketPlus
                | TokenKind::RBrace => {
                    if brackets == 0 {
                        break;
                    }
                    brackets -= 1;
                }
                TokenKind::LAngle if brackets == 0 => angles += 1,
                TokenKind::RAngle if brackets == 0 && angles > 0 => angles -= 1,
                TokenKind::RAngle if brackets == 0 => out.push((i, TokenKind::RAngle)),
                TokenKind::Pipe if brackets == 0 && angles == 0 => {
                    out.push((i, TokenKind::Pipe));
                }
                _ => {}
            }
        }
        out
    }

    /// Whether the `|` at `at`, following an operand, opens a ket `|ψ⟩` or a norm `|x|`
    /// as a further factor. It does not when nothing closes it, when it would enclose
    /// nothing (`x | |x| < 1`), or when the bars do not pair up: a norm takes two and a ket
    /// one with its `⟩`, so an odd one out is a separator, and it is the first
    /// (`x | 2 |x| < 1`). In the operator slot of a matrix element the last `|` before the
    /// `⟩` closes the slot, so only an odd number of three or more leaves a pair for a norm
    /// (`⟨a| 2 |x| |b⟩`).
    fn pipe_opens_factor(&self, at: usize) -> bool {
        let closers = self.closers_from(at + 1);
        let Some(&(first, _)) = closers.first() else {
            return false;
        };
        let encloses = self.tokens[at + 1..first]
            .iter()
            .any(|t| !matches!(t.kind, TokenKind::Whitespace | TokenKind::Comment));
        if !encloses {
            return false;
        }
        let count = |closers: &[(usize, TokenKind)], kind| {
            closers.iter().filter(|(_, k)| *k == kind).count()
        };
        if self.braket_operator_depth == 0 {
            let pipes = 1 + count(&closers, TokenKind::Pipe);
            let kets = count(&closers, TokenKind::RAngle);
            return pipes >= kets && (pipes - kets) % 2 == 0;
        }
        let Some(slot_end) = closers.iter().position(|(_, k)| *k == TokenKind::RAngle) else {
            return false;
        };
        let pipes = 1 + count(&closers[..slot_end], TokenKind::Pipe);
        pipes >= 3 && pipes % 2 == 1
    }

    fn is_bare_definition_at(&self, at: usize) -> bool {
        self.tokens
            .get(at)
            .is_some_and(|t| t.kind == TokenKind::Ident)
            && self
                .tokens
                .iter()
                .skip(at + 1)
                .find(|t| t.kind != TokenKind::Whitespace)
                .is_some_and(|t| t.kind == TokenKind::ColonEq)
    }

    /// Check whether advancing across trivia reaches a NEW top-level statement boundary.
    ///
    /// A statement boundary occurs at EOF, or after a newline when the next non-trivia token
    /// is a statement-leading keyword or bare definition, or after a blank line.
    fn at_stmt_boundary(&self) -> bool {
        let mut i = self.pos;
        let mut newlines = 0usize;
        while i < self.tokens.len() {
            match self.tokens[i].kind {
                TokenKind::Whitespace | TokenKind::Comment => i += 1,
                TokenKind::Newline => {
                    newlines += 1;
                    i += 1;
                }
                k => {
                    if newlines >= 2 {
                        return true;
                    }
                    if newlines >= 1 && (k.is_stmt_keyword() || self.is_bare_definition_at(i)) {
                        return true;
                    }
                    return false;
                }
            }
        }
        true
    }

    /// True if there is NO trivia immediately at `self.pos` (used for tight postfix scripts).
    /// Reports a superscript, subscript, `^`, `_` or `†` right after an expression that
    /// did not take it in: a statement may end in words (`pulls through A_ds`), but a
    /// script there continues the expression, which would otherwise be dropped unchecked.
    fn reject_dangling_script(&mut self, statement: &str) {
        let dangling = matches!(
            self.peek_same_line_kind(),
            Some(
                TokenKind::Superscript
                    | TokenKind::Subscript
                    | TokenKind::Caret
                    | TokenKind::Underscore
                    | TokenKind::Dagger
            )
        );
        if dangling {
            self.eat_inline_trivia();
            self.error_at_current(
                DiagCode::E0002,
                format!(
                    "unexpected script after the {statement}'s expression: it does not attach to it"
                ),
            );
        }
    }

    fn has_no_leading_trivia(&self) -> bool {
        matches!(self.raw_kind(), Some(k) if !k.is_trivia())
    }

    /// Consume horizontal whitespace and comments on the current line (NOT newlines).
    fn eat_inline_trivia(&mut self) {
        while let Some(k) = self.raw_kind() {
            if matches!(k, TokenKind::Whitespace | TokenKind::Comment) {
                self.bump();
            } else {
                break;
            }
        }
    }

    /// Consume all trivia (whitespace, comments, newlines).
    fn eat_all_trivia(&mut self) {
        while let Some(k) = self.raw_kind() {
            if k.is_trivia() {
                self.bump();
            } else {
                break;
            }
        }
    }

    /// Consume trivia only if it does NOT cross a statement boundary.
    fn eat_stmt_trivia(&mut self) {
        if self.at_stmt_boundary() {
            self.eat_inline_trivia();
        } else {
            self.eat_all_trivia();
        }
    }

    fn bump(&mut self) {
        let tok = self.tokens[self.pos];
        if tok.kind == TokenKind::Unknown {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0001,
                    format!("unrecognised character `{}`", tok.text.escape_default()),
                )
                .with_primary_label(self.current_span(), "not part of the Weyl alphabet"),
            );
        }
        self.bump_verbatim();
    }

    fn bump_verbatim(&mut self) {
        let tok = self.tokens[self.pos];
        self.builder.token(tok.kind, tok.text, tok.form);
        self.pos += 1;
    }

    fn current_span(&self) -> Span {
        if let Some(tok) = self.tokens.get(self.pos) {
            Span::new(self.file, tok.start as u32, tok.end() as u32)
        } else if let Some(last) = self.tokens.last() {
            Span::new(self.file, last.end() as u32, last.end() as u32)
        } else {
            Span::new(self.file, 0, 0)
        }
    }

    fn error_at_current(&mut self, code: DiagCode, message: impl Into<String>) {
        let span = self.current_span();
        self.diagnostics
            .push(Diagnostic::error(code, message).with_primary_label(span, "here"));
    }

    fn parse_source_file(&mut self) {
        self.builder.start_node(SyntaxKind::SourceFile);
        while !self.at_eof() {
            self.eat_all_trivia();
            if self.at_eof() {
                break;
            }
            match self.raw_kind() {
                Some(TokenKind::KwModel) => self.parse_model_stmt(),
                Some(TokenKind::KwUnits) => self.parse_simple_stmt(SyntaxKind::UnitsStmt),
                Some(TokenKind::KwGiven) => self.parse_given_stmt(),
                Some(TokenKind::KwDefine) => self.parse_define_stmt(),
                Some(TokenKind::Ident) if self.is_bare_definition_at(self.pos) => {
                    self.parse_define_stmt()
                }
                Some(TokenKind::KwClaim) => self.parse_claim_stmt(),
                Some(TokenKind::KwCheck) => self.parse_simple_stmt(SyntaxKind::CheckStmt),
                Some(TokenKind::KwRequire) => self.parse_simple_stmt(SyntaxKind::RequireStmt),
                Some(TokenKind::KwExpand) => self.parse_expand_stmt(),
                Some(TokenKind::KwSolve) => self.parse_simple_stmt(SyntaxKind::SolveStmt),
                Some(TokenKind::KwEstimate) => self.parse_estimate_stmt(),
                Some(TokenKind::KwCompare) => self.parse_compare_stmt(),
                Some(TokenKind::KwTheorem) => self.parse_block_stmt(SyntaxKind::TheoremStmt),
                Some(_) => self.parse_error_stmt(),
                None => break,
            }
        }
        self.eat_all_trivia();
        self.builder.finish_node();
    }

    fn parse_error_stmt(&mut self) {
        let tok_text = self.tokens.get(self.pos).map(|t| t.text).unwrap_or("<eof>");
        self.error_at_current(
            DiagCode::E0002,
            format!("expected a top-level statement keyword, found `{tok_text}`"),
        );
        self.builder.start_node(SyntaxKind::ErrorStmt);
        // Line-level recovery: consume until next newline followed by a statement keyword or EOF.
        while !self.at_eof() {
            if self.raw_kind() == Some(TokenKind::Newline)
                && self
                    .next_non_trivia_index(self.pos + 1)
                    .is_some_and(|i| self.tokens[i].kind.is_stmt_keyword())
            {
                break;
            }
            self.bump();
        }
        self.builder.finish_node();
    }

    fn parse_model_stmt(&mut self) {
        self.builder.start_node(SyntaxKind::ModelStmt);
        self.bump(); // `model`
        while !self.at_eof() && !self.at_stmt_boundary() {
            if self.raw_kind() == Some(TokenKind::Newline) {
                break;
            }
            self.bump_verbatim(); // A model title is free-form prose.
        }
        self.eat_inline_trivia();
        self.builder.finish_node();
    }

    /// Whether the cursor is at the end of an indented block: a blank line, or a
    /// statement keyword in the first column of a new line.
    fn at_block_end(&self) -> bool {
        let mut i = self.pos;
        let mut newlines = 0usize;
        let mut indented = false;
        while i < self.tokens.len() {
            match self.tokens[i].kind {
                TokenKind::Whitespace => {
                    indented = newlines > 0;
                    i += 1;
                }
                TokenKind::Comment => i += 1,
                TokenKind::Newline => {
                    newlines += 1;
                    indented = false;
                    i += 1;
                }
                k => {
                    return newlines >= 2
                        || (newlines >= 1
                            && !indented
                            && (k.is_stmt_keyword() || self.is_bare_definition_at(i)));
                }
            }
        }
        true
    }

    /// A statement with an indented body (`theorem`). Its lines may
    /// begin with statement keywords such as `define` and `claim`; the statement ends at
    /// a blank line or at a keyword in the first column.
    fn parse_block_stmt(&mut self, kind: SyntaxKind) {
        self.builder.start_node(kind);
        self.bump(); // leading keyword
        while !self.at_eof() && !self.at_block_end() {
            self.bump();
        }
        self.eat_inline_trivia();
        self.builder.finish_node();
    }

    fn parse_simple_stmt(&mut self, kind: SyntaxKind) {
        self.builder.start_node(kind);
        self.bump(); // leading keyword
        while !self.at_eof() && !self.at_stmt_boundary() {
            self.eat_stmt_trivia();
            if self.at_stmt_boundary() {
                break;
            }
            self.bump();
        }
        self.eat_inline_trivia();
        self.builder.finish_node();
    }

    /// `given <names> : <type-desc> [with <mappings>]`
    fn parse_given_stmt(&mut self) {
        self.builder.start_node(SyntaxKind::GivenStmt);
        self.bump(); // `given`
        self.eat_stmt_trivia();

        // Parse declared name list up to `:`
        self.builder.start_node(SyntaxKind::NameList);
        while !self.at_eof() && !self.at_stmt_boundary() {
            self.eat_stmt_trivia();
            if self.at_stmt_boundary() {
                break;
            }
            match self.raw_kind() {
                Some(TokenKind::Colon) => break,
                Some(TokenKind::Comma) => self.bump(),
                Some(_) => self.parse_postfix_atom(),
                None => break,
            }
        }
        self.builder.finish_node();

        self.eat_stmt_trivia();
        if self.raw_kind() == Some(TokenKind::Colon) {
            self.bump();
        } else {
            self.error_at_current(DiagCode::E0002, "expected `:` in `given` declaration");
        }

        // Parse type description until `with` (at start of clause) or statement boundary.
        // Note: `with` inside `boundary of Λ at y = 0 with dangling edges d_i` is part of the
        // type description unless preceded by a newline or followed by `↔`.
        self.builder.start_node(SyntaxKind::TypeDesc);
        while !self.at_eof() && !self.at_stmt_boundary() {
            if self.is_top_level_with_clause() {
                break;
            }
            self.eat_stmt_trivia();
            if self.at_stmt_boundary() || self.is_top_level_with_clause() {
                break;
            }
            self.bump();
        }
        self.builder.finish_node();

        self.eat_stmt_trivia();
        if self.raw_kind() == Some(TokenKind::KwWith) {
            self.builder.start_node(SyntaxKind::WithClause);
            self.bump(); // `with`
            while !self.at_eof() && !self.at_stmt_boundary() {
                self.eat_stmt_trivia();
                if self.at_stmt_boundary() {
                    break;
                }
                self.bump();
            }
            self.builder.finish_node();
        }

        self.eat_inline_trivia();
        self.builder.finish_node();
    }

    fn is_top_level_with_clause(&self) -> bool {
        // Look ahead past trivia: if we crossed a newline and see `with`, or if `with`
        // is followed by a mapping containing `↔` on this line.
        let mut i = self.pos;
        let mut saw_newline = false;
        while i < self.tokens.len() && self.tokens[i].kind.is_trivia() {
            if self.tokens[i].kind == TokenKind::Newline {
                saw_newline = true;
            }
            i += 1;
        }
        if i >= self.tokens.len() || self.tokens[i].kind != TokenKind::KwWith {
            return false;
        }
        if saw_newline {
            return true;
        }
        // Check if `↔` appears before newline
        let mut j = i + 1;
        while j < self.tokens.len() && self.tokens[j].kind != TokenKind::Newline {
            if self.tokens[j].kind == TokenKind::BiArrow {
                return true;
            }
            j += 1;
        }
        false
    }

    fn at_bridge(&self) -> bool {
        let tokens = &self.tokens[self.pos..];
        let head = match tokens {
            [a, b, c, ..]
                if b.text == "_"
                    && matches!(
                        (a.text, c.text),
                        ("moment", "cone") | ("scaling", "limit") | ("inverse", "fourier")
                    ) =>
            {
                3
            }
            [a, ..] if matches!(a.text, "response" | "fourier") => 1,
            _ => return false,
        };
        self.next_non_trivia_index(self.pos + head)
            .is_some_and(|i| self.tokens[i].kind == TokenKind::KwOf)
    }

    /// `moment_cone of H in sector S`, `response of J to F in ρ`, or
    /// `scaling_limit of M [by theorem T]`. The keywords separate the operands, and each
    /// operand is a node of its own: an expression, or the Lean name after `theorem`.
    fn parse_bridge_expr(&mut self) {
        self.builder.start_node(SyntaxKind::BridgeExpr);
        // Head words (`moment _ cone`, `response`); `at_bridge` saw `of` after them.
        while !self.at_eof() && self.raw_kind() != Some(TokenKind::KwOf) {
            self.bump();
        }
        let mut previous = None;
        loop {
            self.eat_stmt_trivia();
            if self.at_eof() || self.at_stmt_boundary() {
                break;
            }
            let kind = self.raw_kind();
            match kind {
                Some(TokenKind::KwOf | TokenKind::KwTo | TokenKind::KwIn | TokenKind::KwBy) => {
                    self.bump();
                }
                Some(TokenKind::Ident)
                    if previous == Some(TokenKind::KwIn)
                        && self.tokens[self.pos].text == "sector" =>
                {
                    self.bump();
                }
                Some(TokenKind::KwTheorem) => {
                    self.bump();
                    self.eat_inline_trivia();
                    self.builder.start_node(SyntaxKind::BridgeOperand);
                    while !self.at_eof()
                        && !self.at_stmt_boundary()
                        && !matches!(
                            self.raw_kind(),
                            Some(TokenKind::Whitespace | TokenKind::Newline | TokenKind::Comment)
                        )
                    {
                        self.bump();
                    }
                    self.builder.finish_node();
                }
                _ => {
                    self.builder.start_node(SyntaxKind::BridgeOperand);
                    let before = self.pos;
                    self.parse_expr();
                    if self.pos == before {
                        self.bump();
                    }
                    self.builder.finish_node();
                }
            }
            previous = kind;
        }
        self.builder.finish_node();
    }

    /// `define <lhs> ≔ <rhs> [for <binder> ∈ <domain>]`
    fn parse_define_stmt(&mut self) {
        self.builder.start_node(SyntaxKind::DefineStmt);
        if self.raw_kind() == Some(TokenKind::KwDefine) {
            self.bump(); // optional `define`
        }
        self.eat_stmt_trivia();

        // LHS: PostfixAtom optionally followed by `(args)` like `ω(k)`
        if !self.at_eof() && !self.at_stmt_boundary() && self.raw_kind() != Some(TokenKind::ColonEq)
        {
            self.parse_postfix_atom();
            if self.raw_kind() == Some(TokenKind::LParen) {
                self.parse_paren_expr();
            }
        }

        self.eat_stmt_trivia();
        // Multiple bindings, e.g. `define A, O ≔ StringNetPEPS(𝒞)`.
        while self.raw_kind() == Some(TokenKind::Comma) {
            self.bump();
            self.eat_stmt_trivia();
            if self.at_eof()
                || self.at_stmt_boundary()
                || self.raw_kind() == Some(TokenKind::ColonEq)
            {
                self.error_at_current(DiagCode::E0002, "expected a binding after comma");
                break;
            }
            self.parse_postfix_atom();
            self.eat_stmt_trivia();
        }
        if self.raw_kind() == Some(TokenKind::ColonEq) {
            self.bump();
        } else {
            self.error_at_current(DiagCode::E0002, "expected `≔` (or `:=`) in `define`");
        }

        self.eat_stmt_trivia();
        if self.at_bridge() {
            self.parse_bridge_expr();
        } else if !self.at_eof()
            && !self.at_stmt_boundary()
            && self.raw_kind() != Some(TokenKind::KwFor)
        {
            self.parse_expr();
            self.reject_dangling_script("definition");
            // Handle trailing phrase like `one-particle dispersion of H_eff`
            while !self.at_eof() && !self.at_stmt_boundary() {
                let next = self.peek_kind();
                if matches!(next, Some(TokenKind::KwFor) | None) {
                    break;
                }
                self.eat_stmt_trivia();
                if self.at_stmt_boundary() || self.raw_kind() == Some(TokenKind::KwFor) {
                    break;
                }
                if self.raw_kind() == Some(TokenKind::KwOf) {
                    self.builder.start_node(SyntaxKind::Clause);
                    self.bump();
                    self.eat_stmt_trivia();
                    if !self.at_stmt_boundary() {
                        self.parse_expr();
                    }
                    self.builder.finish_node();
                } else {
                    self.bump();
                }
            }
        } else {
            self.error_at_current(DiagCode::E0002, "expected an expression after `≔`");
        }

        self.eat_stmt_trivia();
        if self.raw_kind() == Some(TokenKind::KwFor) {
            self.builder.start_node(SyntaxKind::ForClause);
            self.bump(); // `for`
            while !self.at_eof() && !self.at_stmt_boundary() {
                self.eat_stmt_trivia();
                if self.at_stmt_boundary() {
                    break;
                }
                self.bump();
            }
            self.builder.finish_node();
        }

        self.eat_inline_trivia();
        self.builder.finish_node();
    }

    /// `claim ...`
    fn parse_claim_stmt(&mut self) {
        self.builder.start_node(SyntaxKind::ClaimStmt);
        self.bump(); // `claim`
        self.eat_stmt_trivia();

        if !self.at_eof() && !self.at_stmt_boundary() {
            self.parse_claim_clause();
            while !self.at_eof() && !self.at_stmt_boundary() {
                self.eat_stmt_trivia();
                if self.at_stmt_boundary() {
                    break;
                }
                if self.raw_kind() == Some(TokenKind::KwAnd) {
                    self.bump();
                    self.eat_stmt_trivia();
                    self.parse_claim_clause();
                } else if self.raw_kind() == Some(TokenKind::KwAt) {
                    self.builder.start_node(SyntaxKind::AtClause);
                    self.bump();
                    while !self.at_eof() && !self.at_stmt_boundary() {
                        self.eat_stmt_trivia();
                        if self.at_stmt_boundary() {
                            break;
                        }
                        self.bump();
                    }
                    self.builder.finish_node();
                } else {
                    self.bump();
                }
            }
        } else {
            self.error_at_current(DiagCode::E0002, "expected an expression after `≔`");
        }

        self.eat_inline_trivia();
        self.builder.finish_node();
    }

    // A bare charge after "and" extends the list. An equation or property starts
    // a separate claim clause, as in "conserves N and H : Hermitian".
    fn next_is_charge(&self) -> bool {
        let Some(and) = self.next_non_trivia_index(self.pos) else {
            return false;
        };
        let Some(name) = self.next_non_trivia_index(and + 1) else {
            return false;
        };
        if self.tokens[name].kind != TokenKind::Ident {
            return false;
        }
        let mut next = name + 1;
        while self
            .tokens
            .get(next)
            .is_some_and(|t| matches!(t.kind, TokenKind::Superscript | TokenKind::Subscript))
        {
            next += 1;
        }
        if self
            .tokens
            .get(next)
            .is_some_and(|t| t.kind == TokenKind::Underscore)
            && self
                .tokens
                .get(next + 1)
                .is_some_and(|t| t.kind == TokenKind::Ident)
        {
            next += 2;
        }
        self.next_non_trivia_index(next).is_none_or(|i| {
            let kind = self.tokens[i].kind;
            kind.is_stmt_keyword()
                || matches!(kind, TokenKind::Comma | TokenKind::KwAnd | TokenKind::KwAt)
        })
    }

    fn parse_conserves_clause(&mut self) {
        self.builder.start_node(SyntaxKind::ConservesClause);
        self.bump();
        while !self.at_eof() && !self.at_stmt_boundary() {
            self.eat_stmt_trivia();
            if self.at_stmt_boundary()
                || matches!(self.raw_kind(), Some(TokenKind::KwAt) | None)
                || self.raw_kind() == Some(TokenKind::KwAnd) && !self.next_is_charge()
            {
                break;
            }
            match self.raw_kind() {
                Some(TokenKind::Ident) => self.parse_postfix_atom(),
                _ => self.bump(),
            }
        }
        self.builder.finish_node();
    }

    fn parse_claim_clause(&mut self) {
        if self.at_eof() || self.at_stmt_boundary() {
            return;
        }
        self.parse_expr();
        self.reject_dangling_script("claim");
        self.eat_stmt_trivia();
        match self.raw_kind() {
            Some(TokenKind::Colon) => {
                // `claim H : Hermitian, local`
                self.builder.start_node(SyntaxKind::TypeDesc);
                self.bump(); // `:`
                while !self.at_eof() && !self.at_stmt_boundary() {
                    let next = self.peek_kind();
                    if matches!(next, Some(TokenKind::KwAnd | TokenKind::KwAt) | None) {
                        break;
                    }
                    self.eat_stmt_trivia();
                    if self.at_stmt_boundary() {
                        break;
                    }
                    if next == Some(TokenKind::KwConserves) {
                        self.parse_conserves_clause();
                        break;
                    }
                    self.bump();
                }
                self.builder.finish_node();
            }
            Some(TokenKind::KwCondenses) => {
                // `claim ∂Λ condenses {1, e} at ...`
                self.builder.start_node(SyntaxKind::CondenseClause);
                self.bump(); // `condenses`
                self.eat_stmt_trivia();
                if !self.at_eof() && !self.at_stmt_boundary() {
                    self.parse_expr();
                }
                self.builder.finish_node();
            }
            Some(TokenKind::KwConserves) => self.parse_conserves_clause(),
            Some(TokenKind::Eq | TokenKind::Approx | TokenKind::Cohomologous) => {
                // `claim [A_v, B_p] = 0`
                self.builder.start_node(SyntaxKind::Clause);
                self.bump();
                self.eat_stmt_trivia();
                if !self.at_eof() && !self.at_stmt_boundary() {
                    self.parse_expr();
                    self.reject_dangling_script("claim");
                }
                self.builder.finish_node();
            }
            _ => {}
        }
    }

    /// `expand H_eff ≔ pCUT of H around H₀ to ... in the sector ...`
    fn parse_expand_stmt(&mut self) {
        self.builder.start_node(SyntaxKind::ExpandStmt);
        self.bump(); // `expand`
        self.eat_stmt_trivia();

        if !self.at_eof() && !self.at_stmt_boundary() && self.raw_kind() != Some(TokenKind::ColonEq)
        {
            self.parse_postfix_atom();
        }
        self.eat_stmt_trivia();
        if self.raw_kind() == Some(TokenKind::ColonEq) {
            self.bump();
        } else {
            self.error_at_current(DiagCode::E0002, "expected `≔` (or `:=`) in `expand`");
        }

        // Method in `SW of H`, or target in `H around … by SW`.
        self.eat_stmt_trivia();
        if !self.at_eof() && !self.at_stmt_boundary() && self.raw_kind() != Some(TokenKind::KwOf) {
            self.parse_postfix_atom();
        }

        let suffix_method = self.peek_kind() == Some(TokenKind::KwAround);

        // Structured clauses: `of <expr>`, `around <expr>`, `to ...`, `in ...`
        while !self.at_eof() && !self.at_stmt_boundary() {
            self.eat_stmt_trivia();
            if self.at_stmt_boundary() {
                break;
            }
            match self.raw_kind() {
                Some(k)
                    if matches!(k, TokenKind::KwOf | TokenKind::KwAround)
                        || (suffix_method && k == TokenKind::KwBy) =>
                {
                    self.builder.start_node(SyntaxKind::Clause);
                    self.bump();
                    self.eat_stmt_trivia();
                    if !self.at_eof() && !self.at_stmt_boundary() {
                        self.parse_expr();
                    }
                    self.builder.finish_node();
                }
                Some(TokenKind::KwTo) => {
                    self.builder.start_node(SyntaxKind::ExpandSpec);
                    self.bump();
                    while !self.at_eof() && !self.at_stmt_boundary() {
                        let next = self.peek_kind();
                        if matches!(next, Some(TokenKind::KwIn) | None) {
                            // `in (x, κ₁, κ₂)` is inside `to total order ...`, whereas `in the sector` starts SectorClause!
                            if self.is_sector_clause_ahead() {
                                break;
                            }
                        }
                        if next == Some(TokenKind::KwTo)
                            || (suffix_method && next == Some(TokenKind::KwBy))
                        {
                            break;
                        }
                        self.eat_stmt_trivia();
                        if self.at_stmt_boundary() {
                            break;
                        }
                        self.bump();
                    }
                    self.builder.finish_node();
                }
                Some(TokenKind::KwIn) => {
                    self.builder.start_node(SyntaxKind::SectorClause);
                    self.bump();
                    while !self.at_stmt_boundary() {
                        self.eat_stmt_trivia();
                        if self.at_stmt_boundary()
                            || (suffix_method && self.raw_kind() == Some(TokenKind::KwBy))
                        {
                            break;
                        }
                        self.bump();
                    }
                    self.builder.finish_node();
                }
                _ => self.bump(),
            }
        }

        self.eat_inline_trivia();
        self.builder.finish_node();
    }

    fn is_sector_clause_ahead(&self) -> bool {
        let Some(i) = self.next_non_trivia_index(self.pos) else {
            return false;
        };
        if self.tokens[i].kind != TokenKind::KwIn {
            return false;
        }
        let Some(j) = self.next_non_trivia_index(i + 1) else {
            return false;
        };
        let text = self.tokens[j].text;
        text == "the" || text == "sector"
    }

    /// `estimate (x_c, zν) from Δ by dlog-Padé in x`
    fn parse_estimate_stmt(&mut self) {
        self.builder.start_node(SyntaxKind::EstimateStmt);
        self.bump(); // `estimate`
        while !self.at_eof() && !self.at_stmt_boundary() {
            self.eat_stmt_trivia();
            if self.at_stmt_boundary() {
                break;
            }
            if self.raw_kind() == Some(TokenKind::LParen) {
                self.parse_paren_expr();
            } else {
                self.bump();
            }
        }
        self.eat_inline_trivia();
        self.builder.finish_node();
    }

    /// `compare H_eff ... with ...`
    fn parse_compare_stmt(&mut self) {
        self.builder.start_node(SyntaxKind::CompareStmt);
        self.bump(); // `compare`
        while !self.at_eof() && !self.at_stmt_boundary() {
            self.eat_stmt_trivia();
            if self.at_stmt_boundary() {
                break;
            }
            self.bump();
        }
        self.eat_inline_trivia();
        self.builder.finish_node();
    }

    // =========================================================================
    // Expression grammar
    // =========================================================================

    fn parse_expr(&mut self) {
        self.parse_additive_expr();
    }

    /// Additive precedence: `+`, `−` / `-`, `⊕`
    fn parse_additive_expr(&mut self) {
        let cp = self.builder.checkpoint();
        self.parse_mul_expr();
        while let Some(TokenKind::Plus | TokenKind::Minus | TokenKind::DirectSum) =
            self.peek_same_line_kind()
        {
            self.builder.start_node_at(cp, SyntaxKind::BinaryExpr);
            self.eat_inline_trivia();
            self.bump(); // operator
            self.eat_inline_trivia();
            let before = self.pos;
            self.parse_mul_expr();
            if self.pos == before {
                self.error_at_current(DiagCode::E0002, "expected an operand after binary operator");
            }
            self.builder.finish_node();
        }
    }

    /// Explicit multiplicative / tensor / group-action precedence: `/`, `*`, `·`, `⊗`, `⊠`, `▷`
    fn parse_mul_expr(&mut self) {
        let cp = self.builder.checkpoint();
        let lhs_start = self.pos;
        self.parse_unary_or_bigop();
        let had_lhs = self.pos > lhs_start;
        while let Some(
            TokenKind::Slash
            | TokenKind::Cross
            | TokenKind::Star
            | TokenKind::Cdot
            | TokenKind::Tensor
            | TokenKind::BoxTimes
            | TokenKind::Act,
        ) = self.peek_same_line_kind()
        {
            if !had_lhs {
                self.error_at_current(
                    DiagCode::E0002,
                    "expected an operand before binary operator",
                );
            }
            self.builder.start_node_at(cp, SyntaxKind::BinaryExpr);
            self.eat_inline_trivia();
            self.bump();
            self.eat_inline_trivia();
            let before = self.pos;
            self.parse_unary_or_bigop();
            if self.pos == before {
                self.error_at_current(DiagCode::E0002, "expected an operand after binary operator");
            }
            self.builder.finish_node();
        }
    }

    /// Unary prefix (`−`, `-`, `+`), big operators (`Σ`, `∏`), or juxtaposition.
    fn parse_unary_or_bigop(&mut self) {
        let mut prefix_count = 0usize;
        while matches!(self.raw_kind(), Some(TokenKind::Minus | TokenKind::Plus)) {
            self.builder.start_node(SyntaxKind::UnaryExpr);
            self.bump();
            self.eat_inline_trivia();
            prefix_count += 1;
        }
        let body_start = self.pos;
        match self.raw_kind() {
            Some(TokenKind::Sum) => self.parse_big_op(SyntaxKind::SumExpr),
            Some(TokenKind::Prod) => self.parse_big_op(SyntaxKind::ProdExpr),
            _ => match self.combinator_head() {
                Some(head) => self.parse_combinator_expr(head),
                None => self.parse_juxtapose_expr(),
            },
        }
        if prefix_count > 0 && self.pos == body_start {
            self.error_at_current(DiagCode::E0002, "expected an operand after unary operator");
        }
        for _ in 0..prefix_count {
            self.builder.finish_node();
        }
    }

    fn ident_text_at(&self, idx: usize) -> Option<&'a str> {
        self.tokens
            .get(idx)
            .filter(|t| t.kind == TokenKind::Ident)
            .map(|t| t.text)
    }

    /// The construction starting at the cursor, if any. The head words are contextual: they
    /// are ordinary identifiers unless followed by the token that makes them a construction.
    fn combinator_head(&self) -> Option<&'static str> {
        let word = self.ident_text_at(self.pos)?;
        let next = self.next_non_trivia_index(self.pos + 1);
        let next_kind = next.map(|i| self.tokens[i].kind);
        let next_word = next.and_then(|i| self.ident_text_at(i));
        let starts_operand = matches!(
            next_kind,
            Some(TokenKind::Ident | TokenKind::LParen | TokenKind::LBrace | TokenKind::Number)
        );
        match word {
            "stack" if next_kind == Some(TokenKind::LParen) => Some("stack"),
            "couple" if starts_operand => Some("couple"),
            "gauge" if starts_operand => Some("gauge"),
            "condense" if starts_operand => Some("condense"),
            "boundary" if next_word == Some("terms") => Some("boundary"),
            "dual" if next_kind == Some(TokenKind::KwOf) => Some("dual"),
            "duality" if starts_operand => Some("duality"),
            "integrate" if next_word == Some("out") => Some("integrate"),
            "paramagnet" if next_kind == Some(TokenKind::KwOn) => Some("paramagnet"),
            _ => None,
        }
    }

    /// Words that separate the operands of a construction.
    fn is_combinator_word(text: &str) -> bool {
        matches!(text, "terms" | "out" | "condensing" | "flux" | "energy")
    }

    /// `head operand (separator operand)*`, all on one line. Operands are parsed at
    /// multiplicative precedence, so `condense A in 𝒞₁ ⊠ 𝒞₂` takes the whole product.
    fn parse_combinator_expr(&mut self, head: &'static str) {
        const MAX_EXPR_DEPTH: usize = 256;
        self.builder.start_node(SyntaxKind::CombinatorExpr);
        self.bump(); // head word
        if self.expr_depth >= MAX_EXPR_DEPTH {
            self.error_at_current(DiagCode::E0002, "expression nesting exceeds parser limit");
            while !self.at_eof() && self.raw_kind() != Some(TokenKind::Newline) {
                self.bump();
            }
            self.builder.finish_node();
            return;
        }
        self.expr_depth += 1;
        self.combinator_depth += 1;
        while let Some(next) = self.peek_same_line_kind() {
            let next_idx = self.next_non_trivia_index(self.pos);
            let word = next_idx.and_then(|i| self.ident_text_at(i));
            let separator = match (head, next) {
                ("couple", TokenKind::Comma | TokenKind::KwBy) => true,
                ("gauge", TokenKind::KwIn | TokenKind::KwWith) => true,
                ("condense", TokenKind::KwIn) => true,
                ("boundary", TokenKind::KwOf | TokenKind::KwAt) => true,
                ("dual", TokenKind::KwOf | TokenKind::KwUnder) => true,
                ("duality", TokenKind::Mapsto | TokenKind::Comma) => true,
                ("integrate", TokenKind::KwIn | TokenKind::KwTo) => true,
                ("paramagnet", TokenKind::KwOn) => true,
                ("gauge", TokenKind::Ident) => matches!(word, Some("flux" | "energy")),
                ("boundary", TokenKind::Ident) => matches!(word, Some("terms" | "condensing")),
                ("integrate", TokenKind::Ident) => word == Some("out"),
                _ => false,
            };
            if separator {
                self.eat_inline_trivia();
                self.bump();
                continue;
            }
            let operand = matches!(
                next,
                TokenKind::Ident | TokenKind::Number | TokenKind::LParen | TokenKind::LBrace
            );
            if !operand {
                break;
            }
            self.eat_inline_trivia();
            let before = self.pos;
            self.parse_mul_expr();
            if self.pos == before {
                break;
            }
        }
        self.combinator_depth -= 1;
        self.expr_depth -= 1;
        self.builder.finish_node();
    }

    /// `Σ_{...} body` or `∏_{...} body` (binds tighter than `+`/`−`, looser than juxtaposition).
    fn parse_big_op(&mut self, kind: SyntaxKind) {
        const MAX_EXPR_DEPTH: usize = 256;
        self.builder.start_node(kind);
        self.bump(); // `Σ` or `∏`
        // Optional subscript domain immediately following (e.g. `_v`, `_{l ∋ v}`, `_{v ∈ V}`)
        if self.raw_kind() == Some(TokenKind::Underscore) {
            self.parse_subscript_arg();
        } else if self.raw_kind() == Some(TokenKind::Subscript) {
            self.builder.start_node(SyntaxKind::SubscriptArg);
            self.bump();
            self.builder.finish_node();
        }
        self.eat_inline_trivia();
        if self.expr_depth >= MAX_EXPR_DEPTH {
            self.error_at_current(DiagCode::E0002, "expression nesting exceeds parser limit");
            while !self.at_eof() && self.raw_kind() != Some(TokenKind::Newline) {
                self.bump();
            }
            self.builder.finish_node();
            return;
        }
        self.expr_depth += 1;
        if self.can_start_primary_same_line()
            || matches!(
                self.raw_kind(),
                Some(TokenKind::Sum | TokenKind::Prod | TokenKind::Minus | TokenKind::Plus)
            )
        {
            self.parse_unary_or_bigop();
        }
        self.expr_depth -= 1;
        self.builder.finish_node();
    }

    /// Juxtaposition of adjacent atoms/factors (`J A_v B_p`, `σᶻ_{d_i} σᶻ_{h_i}`, `J Σ_v A_v`, `ω(k)`).
    fn parse_juxtapose_expr(&mut self) {
        let cp = self.builder.checkpoint();
        if !self.can_start_primary_here() {
            return;
        }
        self.parse_juxtapose_atom();
        let mut count = 1usize;

        loop {
            let next = self.same_line_token_from(self.pos);
            let can_continue = match next {
                Some((
                    _,
                    TokenKind::Ident
                    | TokenKind::Number
                    | TokenKind::LParen
                    | TokenKind::LBracket
                    | TokenKind::LAngle
                    | TokenKind::LBrace
                    | TokenKind::Sum
                    | TokenKind::Prod,
                )) => true,
                // `α |0⟩`, `H |ψ⟩`, `2 |x|`: a `|` opens a ket or a norm, unless it is a
                // separator or the `|` closing the operator slot of a matrix element
                // `⟨a| op |b⟩`.
                Some((i, TokenKind::Pipe)) => self.pipe_opens_factor(i),
                _ => false,
            };
            if !can_continue {
                break;
            }
            // Inside a construction, its separator words end the operand.
            if self.combinator_depth > 0
                && self
                    .next_non_trivia_index(self.pos)
                    .and_then(|i| self.ident_text_at(i))
                    .is_some_and(Self::is_combinator_word)
            {
                break;
            }
            if count == 1 {
                self.builder.start_node_at(cp, SyntaxKind::JuxtaposeExpr);
            }
            self.eat_inline_trivia();
            match self.raw_kind() {
                Some(TokenKind::Sum) => self.parse_big_op(SyntaxKind::SumExpr),
                Some(TokenKind::Prod) => self.parse_big_op(SyntaxKind::ProdExpr),
                _ => self.parse_juxtapose_atom(),
            }
            count += 1;
        }

        if count > 1 {
            self.builder.finish_node();
        }
    }

    /// One juxtaposition factor. A numeric fraction `p/q` is a single factor, so `1/2 x`
    /// is `(1/2) x` rather than `1 / (2 x)`.
    fn parse_juxtapose_atom(&mut self) {
        let cp = self.builder.checkpoint();
        let is_number = self.raw_kind() == Some(TokenKind::Number);
        self.parse_primary();
        if !is_number {
            return;
        }
        let Some((slash, TokenKind::Slash)) = self.same_line_token_from(self.pos) else {
            return;
        };
        if !matches!(
            self.same_line_token_from(slash + 1),
            Some((_, TokenKind::Number))
        ) {
            return;
        }
        self.builder.start_node_at(cp, SyntaxKind::BinaryExpr);
        self.eat_inline_trivia();
        self.bump(); // `/`
        self.eat_inline_trivia();
        self.parse_primary();
        self.builder.finish_node();
    }

    fn can_start_primary_here(&self) -> bool {
        matches!(
            self.raw_kind(),
            Some(
                TokenKind::Ident
                    | TokenKind::Number
                    | TokenKind::StringLit
                    | TokenKind::LParen
                    | TokenKind::LBracket
                    | TokenKind::LBrace
                    | TokenKind::LAngle
                    | TokenKind::Pipe
            )
        )
    }

    fn can_start_primary_same_line(&self) -> bool {
        matches!(
            self.peek_same_line_kind(),
            Some(
                TokenKind::Ident
                    | TokenKind::Number
                    | TokenKind::StringLit
                    | TokenKind::LParen
                    | TokenKind::LBracket
                    | TokenKind::LBrace
                    | TokenKind::LAngle
                    | TokenKind::Pipe
            )
        )
    }

    /// Parse a bracketed group. Its delimiters enclose every `|` inside, so a group in a
    /// `⟨bra| op |ket⟩` operator slot reads kets and norms as at top level.
    fn parse_delimited(&mut self, group: fn(&mut Self)) {
        let outer = std::mem::take(&mut self.braket_operator_depth);
        group(self);
        self.braket_operator_depth = outer;
    }

    fn parse_primary(&mut self) {
        match self.raw_kind() {
            Some(TokenKind::LParen) => {
                let cp = self.builder.checkpoint();
                self.parse_delimited(Self::parse_paren_expr);
                self.parse_postfix_scripts(cp, false);
            }
            Some(TokenKind::LBrace) => self.parse_delimited(Self::parse_set_literal),
            Some(TokenKind::LBracket) => self.parse_delimited(Self::parse_comm_expr),
            Some(TokenKind::LAngle | TokenKind::Pipe) => self.parse_braket_expr(),
            Some(TokenKind::StringLit) => {
                self.builder.start_node(SyntaxKind::StringLit);
                self.bump();
                self.builder.finish_node();
            }
            Some(TokenKind::Ident | TokenKind::Number) => self.parse_postfix_atom(),
            _ => {}
        }
    }

    /// Parse an identifier or number plus any immediately attached postfix scripts
    /// (`σˣ_l`, `x¹⁵`, `A_v`, `H₀`, `c†_{kσ}`, `W_e^top`), left undisambiguated for HIR.
    fn parse_postfix_atom(&mut self) {
        let cp = self.builder.checkpoint();
        match self.raw_kind() {
            Some(TokenKind::Number) => {
                self.builder.start_node(SyntaxKind::NumberLit);
                self.bump();
                self.builder.finish_node();
            }
            Some(_) => {
                self.builder.start_node(SyntaxKind::NameRef);
                self.bump();
                self.builder.finish_node();
            }
            None => return,
        }

        self.parse_postfix_scripts(cp, true);
    }

    /// The postfix scripts attached to the primary that began at `cp`, which become a
    /// `PostfixAtom` around it: superscripts, `^…` (also after spaces on the line, as in
    /// `Sˣ_1 ^ 2`) and `†`, and for a name (`subscripts`) its subscripts. A parenthesized
    /// primary takes powers and daggers only: `(A B)²`, `(A B)†`.
    fn parse_postfix_scripts(&mut self, cp: crate::cst::Checkpoint, subscripts: bool) {
        let mut has_postfix = false;
        loop {
            if !self.has_no_leading_trivia() {
                if self.peek_same_line_kind() != Some(TokenKind::Caret) {
                    break;
                }
                self.eat_inline_trivia();
            }
            let kind = self.raw_kind();
            let attaches = match kind {
                Some(TokenKind::Superscript | TokenKind::Dagger | TokenKind::Caret) => true,
                Some(TokenKind::Subscript | TokenKind::Underscore) => subscripts,
                _ => false,
            };
            if !attaches {
                break;
            }
            if !has_postfix {
                self.builder.start_node_at(cp, SyntaxKind::PostfixAtom);
                has_postfix = true;
            }
            match kind {
                Some(TokenKind::Superscript) => {
                    self.builder.start_node(SyntaxKind::SuperscriptArg);
                    self.bump();
                    self.builder.finish_node();
                }
                Some(TokenKind::Subscript) => {
                    self.builder.start_node(SyntaxKind::SubscriptArg);
                    self.bump();
                    self.builder.finish_node();
                }
                Some(TokenKind::Caret) => self.parse_superscript_arg(),
                Some(TokenKind::Underscore) => self.parse_subscript_arg(),
                _ => self.bump(), // `†`
            }
        }
        if has_postfix {
            self.builder.finish_node();
        }
    }

    fn parse_subscript_arg(&mut self) {
        self.builder.start_node(SyntaxKind::SubscriptArg);
        self.bump(); // `_`
        match self.raw_kind() {
            Some(TokenKind::LBrace) => self.parse_braced_script_body(),
            Some(TokenKind::LAngle) => self.parse_angle_script_body(),
            Some(TokenKind::Ident | TokenKind::Number) => self.bump(),
            _ => {}
        }
        self.builder.finish_node();
    }

    fn parse_superscript_arg(&mut self) {
        self.builder.start_node(SyntaxKind::SuperscriptArg);
        self.bump(); // `^`
        // `Sˣ_1 ^ 2`: the script may follow spaces on the line.
        if matches!(
            self.peek_same_line_kind(),
            Some(TokenKind::LBrace | TokenKind::Ident | TokenKind::Number | TokenKind::Dagger)
        ) {
            self.eat_inline_trivia();
        }
        match self.raw_kind() {
            Some(TokenKind::LBrace) => self.parse_braced_script_body(),
            Some(TokenKind::Ident | TokenKind::Number | TokenKind::Dagger) => self.bump(),
            _ => {}
        }
        self.builder.finish_node();
    }

    fn parse_braced_script_body(&mut self) {
        self.bump(); // `{`
        let mut depth = 1usize;
        while !self.at_eof() && depth > 0 {
            match self.raw_kind() {
                Some(TokenKind::LBrace) => {
                    depth += 1;
                    self.bump();
                }
                Some(TokenKind::RBrace) => {
                    depth -= 1;
                    self.bump();
                }
                Some(TokenKind::Newline) => break,
                Some(_) => self.bump(),
                None => break,
            }
        }
        if depth > 0 {
            self.error_at_current(DiagCode::E0003, "unclosed `{` in script");
        }
    }

    fn parse_angle_script_body(&mut self) {
        self.bump(); // `⟨`
        let mut closed = false;
        while !self.at_eof() {
            match self.raw_kind() {
                Some(TokenKind::RAngle) => {
                    self.bump();
                    closed = true;
                    break;
                }
                Some(TokenKind::Newline) | None => break,
                Some(_) => self.bump(),
            }
        }
        if !closed {
            self.error_at_current(DiagCode::E0003, "unclosed `⟨` in script");
        }
    }

    fn parse_paren_expr(&mut self) {
        const MAX_EXPR_DEPTH: usize = 256;
        self.builder.start_node(SyntaxKind::ParenExpr);
        self.bump(); // `(`
        self.eat_inline_trivia();
        if self.expr_depth >= MAX_EXPR_DEPTH {
            self.error_at_current(DiagCode::E0002, "expression nesting exceeds parser limit");
            let mut depth = 1usize;
            while !self.at_eof() && depth > 0 {
                match self.raw_kind() {
                    Some(TokenKind::LParen) => {
                        depth += 1;
                        self.bump();
                    }
                    Some(TokenKind::RParen) => {
                        depth -= 1;
                        self.bump();
                    }
                    Some(TokenKind::Newline) => break,
                    _ => self.bump(),
                }
            }
            self.builder.finish_node();
            return;
        }
        self.expr_depth += 1;
        if self.raw_kind() != Some(TokenKind::RParen) {
            self.parse_expr();
            while !self.at_eof() {
                self.eat_inline_trivia();
                match self.raw_kind() {
                    Some(TokenKind::RParen) => break,
                    Some(TokenKind::Comma) => {
                        self.bump();
                        self.eat_inline_trivia();
                        self.parse_expr();
                    }
                    Some(TokenKind::Newline) => break,
                    Some(_) => self.bump(),
                    None => break,
                }
            }
        }
        self.expr_depth -= 1;
        if self.raw_kind() == Some(TokenKind::RParen) {
            self.bump();
        } else {
            self.error_at_current(DiagCode::E0003, "unclosed `(`");
        }
        self.builder.finish_node();
    }

    fn parse_set_literal(&mut self) {
        const MAX_EXPR_DEPTH: usize = 256;
        self.builder.start_node(SyntaxKind::SetLiteral);
        self.bump(); // `{`
        if self.expr_depth >= MAX_EXPR_DEPTH {
            self.error_at_current(DiagCode::E0002, "expression nesting exceeds parser limit");
            let mut depth = 1usize;
            while !self.at_eof() && depth > 0 {
                match self.raw_kind() {
                    Some(TokenKind::LBrace) => {
                        depth += 1;
                        self.bump();
                    }
                    Some(TokenKind::RBrace) => {
                        depth -= 1;
                        self.bump();
                    }
                    Some(TokenKind::Newline) => break,
                    _ => self.bump(),
                }
            }
            self.builder.finish_node();
            return;
        }
        self.expr_depth += 1;
        let mut has_element = false;
        while !self.at_eof() {
            self.eat_inline_trivia();
            match self.raw_kind() {
                Some(TokenKind::RBrace) => break,
                Some(TokenKind::Comma) => self.bump(),
                Some(TokenKind::Newline) => break,
                // `{ x | |x| < 1 }`: after an element, a `|` that opens no ket or norm
                // separates it from the condition.
                Some(TokenKind::Pipe) if has_element && !self.pipe_opens_factor(self.pos) => {
                    self.bump();
                }
                Some(_) => {
                    // A token no expression starts with is kept as is, so the loop advances.
                    let before = self.pos;
                    self.parse_expr();
                    if self.pos == before {
                        self.bump();
                    }
                    has_element = true;
                }
                None => break,
            }
        }
        self.expr_depth -= 1;
        if self.raw_kind() == Some(TokenKind::RBrace) {
            self.bump();
        } else {
            self.error_at_current(DiagCode::E0003, "unclosed `{`");
        }
        self.builder.finish_node();
    }

    /// `[A, B]` or `[A, B]₊`
    fn parse_comm_expr(&mut self) {
        const MAX_EXPR_DEPTH: usize = 256;
        self.builder.start_node(SyntaxKind::CommExpr);
        self.bump(); // `[`
        self.eat_inline_trivia();
        if self.expr_depth >= MAX_EXPR_DEPTH {
            self.error_at_current(DiagCode::E0002, "expression nesting exceeds parser limit");
            let mut depth = 1usize;
            while !self.at_eof() && depth > 0 {
                match self.raw_kind() {
                    Some(TokenKind::LBracket) => {
                        depth += 1;
                        self.bump();
                    }
                    Some(TokenKind::RBracket | TokenKind::RBracketPlus) => {
                        depth -= 1;
                        self.bump();
                    }
                    Some(TokenKind::Newline) => break,
                    _ => self.bump(),
                }
            }
            self.builder.finish_node();
            return;
        }
        self.expr_depth += 1;
        if !matches!(
            self.raw_kind(),
            Some(TokenKind::RBracket | TokenKind::RBracketPlus | TokenKind::Comma)
        ) {
            self.parse_expr();
        }
        self.eat_inline_trivia();
        if self.raw_kind() == Some(TokenKind::Comma) {
            self.bump();
            self.eat_inline_trivia();
            if !matches!(
                self.raw_kind(),
                Some(TokenKind::RBracket | TokenKind::RBracketPlus)
            ) {
                self.parse_expr();
            }
        }
        self.expr_depth -= 1;
        self.eat_inline_trivia();
        match self.raw_kind() {
            Some(TokenKind::RBracket | TokenKind::RBracketPlus) => self.bump(),
            _ => self.error_at_current(DiagCode::E0003, "unclosed `[` in commutator"),
        }
        self.builder.finish_node();
    }

    /// `⟨vac| H_eff |vac⟩`, `⟨φ|`, or `|ψ⟩`
    fn parse_braket_expr(&mut self) {
        const MAX_EXPR_DEPTH: usize = 256;
        self.builder.start_node(SyntaxKind::BraketExpr);
        if self.expr_depth >= MAX_EXPR_DEPTH {
            self.error_at_current(DiagCode::E0002, "expression nesting exceeds parser limit");
            while !self.at_eof() && self.raw_kind() != Some(TokenKind::Newline) {
                self.bump();
            }
            self.builder.finish_node();
            return;
        }
        self.expr_depth += 1;
        self.parse_braket_body();
        self.expr_depth -= 1;
        self.builder.finish_node();
    }

    fn parse_braket_body(&mut self) {
        if self.raw_kind() == Some(TokenKind::LAngle) {
            self.bump(); // `⟨`
            if self.first_closer_on_line() == Some(TokenKind::RAngle) {
                self.eat_inline_trivia();
                self.parse_expr();
                self.eat_inline_trivia();
                if self.raw_kind() == Some(TokenKind::RAngle) {
                    self.bump();
                } else {
                    self.error_at_current(DiagCode::E0003, "expected ⟩ after expectation value");
                }
                return;
            }
            // Bra label up to `|` or `⟩`
            while !self.at_eof() {
                match self.raw_kind() {
                    Some(TokenKind::Pipe | TokenKind::RAngle | TokenKind::Newline) => break,
                    Some(_) => self.bump(),
                    None => break,
                }
            }
            if self.raw_kind() == Some(TokenKind::Pipe) {
                self.bump(); // first `|`
                // Look ahead on same line for a closing `⟩` (matrix element `⟨bra| op |ket⟩` or overlap `⟨bra|ket⟩`)
                if self.has_token_before_newline(TokenKind::RAngle) {
                    self.eat_inline_trivia();
                    // Parse operator expression until second `|` or `⟩`; a leading `|` is
                    // that second `|` unless it opens a norm (`⟨a| |x| |b⟩`).
                    self.braket_operator_depth += 1;
                    let has_operator = match self.raw_kind() {
                        Some(TokenKind::RAngle) => false,
                        Some(TokenKind::Pipe) => self.pipe_opens_factor(self.pos),
                        _ => true,
                    };
                    if has_operator {
                        self.parse_expr();
                    }
                    self.braket_operator_depth -= 1;
                    self.eat_inline_trivia();
                    if self.raw_kind() == Some(TokenKind::Pipe) {
                        self.bump(); // second `|`
                        while !self.at_eof() {
                            match self.raw_kind() {
                                Some(TokenKind::RAngle | TokenKind::Newline) => break,
                                Some(_) => self.bump(),
                                None => break,
                            }
                        }
                    }
                    if self.raw_kind() == Some(TokenKind::RAngle) {
                        self.bump();
                    }
                }
            } else if self.raw_kind() == Some(TokenKind::RAngle) {
                self.bump();
            }
        } else if self.raw_kind() == Some(TokenKind::Pipe) {
            self.bump(); // `|`
            // Distinguish a ket `|ψ⟩` from a norm/absolute value `|x|`: the
            // closer that comes first on this line decides.  Previously a
            // `|x|` form consumed the rest of the line, swallowing e.g. the
            // `= 1` of `claim |G| = 1`.
            if self.first_closer_on_line() == Some(TokenKind::Pipe) {
                while !self.at_eof() {
                    match self.raw_kind() {
                        Some(TokenKind::Pipe) => {
                            self.bump();
                            break;
                        }
                        Some(TokenKind::Newline) => break,
                        Some(_) => self.bump(),
                        None => break,
                    }
                }
            } else {
                while !self.at_eof() {
                    match self.raw_kind() {
                        Some(TokenKind::RAngle | TokenKind::Newline) => break,
                        Some(_) => self.bump(),
                        None => break,
                    }
                }
                if self.raw_kind() == Some(TokenKind::RAngle) {
                    self.bump();
                }
            }
        }
    }

    /// The first of `|` or `⟩` occurring before the next newline, if any.
    fn first_closer_on_line(&self) -> Option<TokenKind> {
        let mut i = self.pos;
        while i < self.tokens.len() {
            match self.tokens[i].kind {
                TokenKind::Pipe => return Some(TokenKind::Pipe),
                TokenKind::RAngle => return Some(TokenKind::RAngle),
                TokenKind::Newline => return None,
                _ => i += 1,
            }
        }
        None
    }

    fn has_token_before_newline(&self, target: TokenKind) -> bool {
        let mut i = self.pos;
        while i < self.tokens.len() {
            let k = self.tokens[i].kind;
            if k == target {
                return true;
            }
            if k == TokenKind::Newline {
                return false;
            }
            i += 1;
        }
        false
    }
}

/// Helper to check whether a token was written with an ASCII fallback.
pub fn is_ascii_fallback(form: TokenForm) -> bool {
    form == TokenForm::AsciiFallback
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every node of `kind` in the tree, with its trimmed text.
    fn nodes(src: &str, kind: SyntaxKind) -> Vec<String> {
        let parsed = parse(src, FileId(0));
        let mut out = Vec::new();
        let mut stack = vec![parsed.syntax()];
        while let Some(n) = stack.pop() {
            if n.kind() == kind {
                out.push(n.trimmed_text());
            }
            stack.extend(n.children());
        }
        out
    }

    #[test]
    fn a_numeric_fraction_is_one_juxtaposition_factor() {
        let src = "define H ≔ 1/2 σᶻ_i\n";
        assert_eq!(nodes(src, SyntaxKind::JuxtaposeExpr), ["1/2 σᶻ_i"]);
        assert_eq!(nodes(src, SyntaxKind::BinaryExpr), ["1/2"]);
        // A non-numeric quotient keeps its ordinary precedence.
        assert_eq!(
            nodes("define H ≔ J/2 x\n", SyntaxKind::BinaryExpr),
            ["J/2 x"]
        );
    }

    #[test]
    fn juxtaposition_continues_into_kets_and_norms() {
        let juxt = nodes("define ψ ≔ α |0⟩ + β |1⟩\n", SyntaxKind::JuxtaposeExpr);
        assert_eq!(juxt.len(), 2, "{juxt:?}");
        assert!(juxt.iter().any(|j| j == "α |0⟩") && juxt.iter().any(|j| j == "β |1⟩"));
        assert_eq!(
            nodes("claim H |ψ⟩ = 0\n", SyntaxKind::JuxtaposeExpr),
            ["H |ψ⟩"]
        );
        assert_eq!(
            nodes("define n ≔ 2 |x|\n", SyntaxKind::JuxtaposeExpr),
            ["2 |x|"]
        );
        // The `|` closing a matrix element's operator slot is not a new factor.
        let braket = nodes("define e ≔ ⟨a| H |b⟩\n", SyntaxKind::BraketExpr);
        assert_eq!(braket, ["⟨a| H |b⟩"]);
        // A parenthesized group in the operator slot reads its own kets and norms.
        let grouped = "define e ≔ ⟨a| (2 |x|) |b⟩\n";
        assert_eq!(nodes(grouped, SyntaxKind::JuxtaposeExpr), ["2 |x|"]);
        let brakets = nodes(grouped, SyntaxKind::BraketExpr);
        assert_eq!(brakets, ["⟨a| (2 |x|) |b⟩", "|x|"]);
        let grouped = "define e ≔ ⟨a| (H |ψ⟩) |b⟩\n";
        assert_eq!(nodes(grouped, SyntaxKind::JuxtaposeExpr), ["H |ψ⟩"]);
        // Unparenthesized, the last `|` before the `⟩` closes the slot and the pair before
        // it is a norm.
        let bare = "define e ≔ ⟨a| 2 |x| |b⟩\n";
        assert_eq!(nodes(bare, SyntaxKind::JuxtaposeExpr), ["2 |x|"]);
        assert_eq!(
            nodes(bare, SyntaxKind::BraketExpr),
            ["⟨a| 2 |x| |b⟩", "|x|"]
        );
        let leading = "define e ≔ ⟨a| |x| |b⟩\n";
        assert_eq!(
            nodes(leading, SyntaxKind::BraketExpr),
            ["⟨a| |x| |b⟩", "|x|"]
        );
    }

    #[test]
    fn a_separator_bar_is_not_a_juxtaposed_factor() {
        // The `|` after the element encloses nothing: it separates, and `|x|` is the norm.
        let set = "define A ≔ { x | |x| < 1 }\n";
        assert!(nodes(set, SyntaxKind::JuxtaposeExpr).is_empty());
        assert_eq!(nodes(set, SyntaxKind::BraketExpr), ["|x|"]);
        assert_eq!(nodes(set, SyntaxKind::SetLiteral), ["{ x | |x| < 1 }"]);
        // The bars of the matrix element belong to it, and nothing closes the separator.
        let set = "define A ≔ { ψ | ⟨ψ| H |ψ⟩ = 0 }\n";
        assert!(nodes(set, SyntaxKind::JuxtaposeExpr).is_empty());
        assert_eq!(nodes(set, SyntaxKind::BraketExpr), ["⟨ψ| H |ψ⟩"]);
        // Three bars do not pair up: the first is the separator, the other two a norm.
        let set = "define A ≔ { x | 2 |x| < 1 }\n";
        assert_eq!(nodes(set, SyntaxKind::JuxtaposeExpr), ["2 |x|"]);
        assert_eq!(nodes(set, SyntaxKind::BraketExpr), ["|x|"]);
        let set = "define A ≔ { |x| | x |0⟩ }\n";
        assert_eq!(nodes(set, SyntaxKind::JuxtaposeExpr), ["x |0⟩"]);
        // Kets as elements are still kets.
        let set = "define B ≔ { |0⟩, α |1⟩ }\n";
        let mut kets = nodes(set, SyntaxKind::BraketExpr);
        kets.sort();
        assert_eq!(kets, ["|0⟩", "|1⟩"]);
        assert_eq!(nodes(set, SyntaxKind::JuxtaposeExpr), ["α |1⟩"]);
    }

    #[test]
    fn nested_brakets_respect_the_depth_limit() {
        let src = format!("define x ≔ {}⟩\n", "⟨".repeat(4096));
        let parsed = parse(&src, FileId(0));
        assert_eq!(parsed.syntax().text(), src);
    }
}
