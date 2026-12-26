//! Typed AST for Core Weyl declarations (`theory`, `rule`, `transform`, `derive`, `realize`).
//!
//! All Core syntax recognition lives here inside `weyl-syntax` so downstream crates
//! consume structured ASTs directly without inspecting raw token text.

use smol_str::SmolStr;

use crate::cst::{SyntaxKind, SyntaxNode, SyntaxToken};
use crate::diag::{DiagCode, Diagnostic};
use crate::span::{FileId, Span};
use crate::token::TokenKind;

/// Top-level Core declaration parsed from a CST statement node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreItemAst {
    Theory(CoreTheoryAst),
    Rule(CoreRuleAst),
    Transform(CoreTransformAst),
    Derive(CoreDeriveAst),
    Realize(CoreRealizeAst),
}

/// A fusion category as written: `Fibonacci`, `Vec(G)`, `Rep(G)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreCategoryAst {
    pub head: SmolStr,
    pub group: Option<SmolStr>,
}

/// The carrier clause of a theory as written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreCarrierAst {
    /// `drinfeld(G)` (no cocycle) or `drinfeld_twisted(G, k₁, …)`.
    Drinfeld { group: SmolStr, cocycle: Vec<u32> },
    /// `double(C)`.
    Double(CoreCategoryAst),
    /// `fusion(C)`.
    Fusion(CoreCategoryAst),
}

/// One summand `k * a` of a condensation algebra. A lone name may also be the name of an
/// algebra; which it is depends on the bulk, not on the spelling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreSummandAst {
    pub multiplicity: u32,
    pub name: SmolStr,
}

/// The operator algebra a generator is declared to belong to: `pauli(σ, x)`,
/// `majorana(γ)`, `fermion(c)`, `fermion(c, dag)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreGenAlgebraAst {
    Pauli { family: SmolStr, axis: CoreAxisAst },
    Majorana { family: SmolStr },
    Fermion { family: SmolStr, dagger: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreAxisAst {
    X,
    Y,
    Z,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreTheoryAst {
    pub name: SmolStr,
    pub extends: Vec<SmolStr>,
    pub carrier: Option<CoreCarrierAst>,
    pub objects: Vec<SmolStr>,
    pub generators: Vec<CoreGenDeclAst>,
    pub relations: Vec<CoreRelDeclAst>,
    pub defs: Vec<CoreDefDeclAst>,
    pub rules: Vec<CoreRuleAst>,
    pub transforms: Vec<CoreTransformAst>,
    pub derives: Vec<CoreDeriveAst>,
    pub realizations: Vec<CoreRealizeAst>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreGenDeclAst {
    pub name: SmolStr,
    pub index_params: Vec<SmolStr>,
    pub dom: CoreObjAst,
    pub cod: CoreObjAst,
    pub hermitian: bool,
    pub unitary: bool,
    pub algebra: Option<CoreGenAlgebraAst>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreRelDeclAst {
    pub name: SmolStr,
    pub lhs: CoreTermAst,
    pub rhs: CoreTermAst,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreDefDeclAst {
    pub name: SmolStr,
    pub body: CoreTermAst,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreSoundnessAst {
    Exact,
    Assumed(SmolStr),
    Approx(SmolStr),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreRuleAst {
    pub name: SmolStr,
    pub theory: Option<SmolStr>,
    pub params: Vec<(SmolStr, CoreObjAst)>,
    pub lhs: CoreTermAst,
    pub rhs: CoreTermAst,
    pub bidirectional: bool,
    pub soundness: CoreSoundnessAst,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreTransformKindAst {
    Condense {
        algebra: Vec<CoreSummandAst>,
    },
    /// `dual F` along the declared functor `F`; a bare `dual` is the boundary-exchanging
    /// autoequivalence of the bulk.
    Dual {
        map_name: Option<SmolStr>,
    },
    Gauge {
        group_name: SmolStr,
    },
    Realize {
        realization_name: SmolStr,
    },
    Custom {
        name: SmolStr,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreTransformAst {
    pub name: SmolStr,
    pub source_theory: SmolStr,
    pub target_theory: SmolStr,
    pub kind: CoreTransformKindAst,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreCostMetricAst {
    AstSize,
    MinCrossings,
    MinTerms,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreDeriveStepAst {
    Apply {
        rule: SmolStr,
    },
    Saturate {
        rules: Vec<SmolStr>,
        all_rules: bool,
        node_limit: usize,
        iter_limit: usize,
    },
    Normalize {
        carrier: SmolStr,
    },
    Transform {
        name: SmolStr,
    },
    Realize {
        name: SmolStr,
    },
    Extract {
        metric: CoreCostMetricAst,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreDeriveAst {
    pub name: SmolStr,
    pub theory: Option<SmolStr>,
    pub start: CoreTermAst,
    pub steps: Vec<CoreDeriveStepAst>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreRealizeAst {
    pub name: SmolStr,
    pub source_theory: SmolStr,
    pub target_theory: SmolStr,
    pub obj_map: Vec<(SmolStr, CoreObjAst)>,
    pub gen_map: Vec<(SmolStr, CoreTermAst)>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreObjAst {
    Unit,
    Named(SmolStr),
    Tensor(Box<CoreObjAst>, Box<CoreObjAst>),
    DirectSum(Box<CoreObjAst>, Box<CoreObjAst>),
    Dual(Box<CoreObjAst>),
    Hom(Box<CoreObjAst>, Box<CoreObjAst>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreCoeffAst {
    Int(i64),
    Frac(i64, i64),
    ImagUnit,
    Sym(SmolStr),
    Conj(Box<CoreCoeffAst>),
    Neg(Box<CoreCoeffAst>),
    Mul(Box<CoreCoeffAst>, Box<CoreCoeffAst>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreIndexArgAst {
    Name(SmolStr),
    Int(i64),
    Shift { base: SmolStr, delta: i64 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreIndexDomainAst {
    Named(SmolStr),
    Range { start: i64, end: i64 },
    Elements(Vec<CoreIndexArgAst>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreTermAst {
    Ident {
        name: SmolStr,
        indices: Vec<CoreIndexArgAst>,
    },
    Lam {
        param: SmolStr,
        param_ty: CoreObjAst,
        body: Box<CoreTermAst>,
    },
    App {
        func: Box<CoreTermAst>,
        arg: Box<CoreTermAst>,
    },
    Id(CoreObjAst),
    Zero {
        dom: CoreObjAst,
        cod: CoreObjAst,
    },
    Comp(Box<CoreTermAst>, Box<CoreTermAst>),
    Tensor(Box<CoreTermAst>, Box<CoreTermAst>),
    Scale {
        coeff: CoreCoeffAst,
        body: Box<CoreTermAst>,
    },
    Add(Box<CoreTermAst>, Box<CoreTermAst>),
    Sub(Box<CoreTermAst>, Box<CoreTermAst>),
    Neg(Box<CoreTermAst>),
    Adj(Box<CoreTermAst>),
    Braid {
        left: CoreObjAst,
        right: CoreObjAst,
        inverse: bool,
    },
    Eval(CoreObjAst),
    Coeval(CoreObjAst),
    Trace {
        traced: CoreObjAst,
        body: Box<CoreTermAst>,
    },
    Sum {
        binder: SmolStr,
        domain: CoreIndexDomainAst,
        body: Box<CoreTermAst>,
    },
    Prod {
        binder: SmolStr,
        domain: CoreIndexDomainAst,
        body: Box<CoreTermAst>,
    },
}

/// Extract all Core declarations from a parsed `SourceFile` CST, collecting syntax diagnostics.
pub fn read_core_items(root: &SyntaxNode, file: FileId) -> (Vec<CoreItemAst>, Vec<Diagnostic>) {
    let mut items = Vec::new();
    let mut diags = Vec::new();
    for child in root.children() {
        match child.kind() {
            SyntaxKind::TheoryStmt
            | SyntaxKind::RuleStmt
            | SyntaxKind::TransformStmt
            | SyntaxKind::DeriveStmt
            | SyntaxKind::RealizeStmt => match parse_core_stmt(&child, file) {
                Ok(item) => items.push(item),
                Err(diag) => diags.push(diag),
            },
            _ => {}
        }
    }
    (items, diags)
}

/// Validate Core statements in `root` and append any syntax diagnostics to `diagnostics`.
pub fn validate_core_syntax(root: &SyntaxNode, file: FileId, diagnostics: &mut Vec<Diagnostic>) {
    let (_, diags) = read_core_items(root, file);
    diagnostics.extend(diags);
}

fn parse_core_stmt(node: &SyntaxNode, file: FileId) -> Result<CoreItemAst, Diagnostic> {
    let all_tokens = node.descendants_tokens();
    let mut c = Cursor::new(&all_tokens, file, node.span(file));
    c.skip_all_trivia();
    match node.kind() {
        SyntaxKind::TheoryStmt => Ok(CoreItemAst::Theory(c.parse_theory()?)),
        SyntaxKind::RuleStmt => Ok(CoreItemAst::Rule(c.parse_rule(true)?)),
        SyntaxKind::TransformStmt => Ok(CoreItemAst::Transform(c.parse_transform()?)),
        SyntaxKind::DeriveStmt => Ok(CoreItemAst::Derive(c.parse_derive(true)?)),
        SyntaxKind::RealizeStmt => Ok(CoreItemAst::Realize(c.parse_realize()?)),
        other => Err(c.err(format!("unexpected core statement node `{other:?}`"))),
    }
}

struct Cursor<'a> {
    tokens: &'a [SyntaxToken],
    pos: usize,
    file: FileId,
    fallback_span: Span,
}

impl<'a> Cursor<'a> {
    fn new(tokens: &'a [SyntaxToken], file: FileId, fallback_span: Span) -> Self {
        Self {
            tokens,
            pos: 0,
            file,
            fallback_span,
        }
    }

    fn span(&self) -> Span {
        if let Some(tok) = self.tokens.get(self.pos) {
            tok.span(self.file)
        } else if let Some(last) = self.tokens.last() {
            last.span(self.file)
        } else {
            self.fallback_span
        }
    }

    fn err(&self, message: impl Into<String>) -> Diagnostic {
        Diagnostic::error(DiagCode::E0002, message).with_primary_label(self.span(), "here")
    }

    fn skip_inline_trivia(&mut self) {
        while let Some(tok) = self.tokens.get(self.pos) {
            if matches!(tok.kind(), TokenKind::Whitespace | TokenKind::Comment) {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn skip_all_trivia(&mut self) {
        while let Some(tok) = self.tokens.get(self.pos) {
            if tok.kind().is_trivia() {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<&'a SyntaxToken> {
        let mut i = self.pos;
        while let Some(tok) = self.tokens.get(i) {
            if matches!(tok.kind(), TokenKind::Whitespace | TokenKind::Comment) {
                i += 1;
            } else {
                return Some(tok);
            }
        }
        None
    }

    fn peek_kind(&self) -> Option<TokenKind> {
        self.peek().map(SyntaxToken::kind)
    }

    fn peek_text(&self) -> Option<&'a str> {
        self.peek().map(SyntaxToken::text)
    }

    fn at_line_end_or_rbrace(&self) -> bool {
        matches!(
            self.peek_kind(),
            None | Some(TokenKind::Newline | TokenKind::RBrace)
        )
    }

    fn bump(&mut self) -> Option<&'a SyntaxToken> {
        self.skip_inline_trivia();
        let tok = self.tokens.get(self.pos)?;
        self.pos += 1;
        Some(tok)
    }

    fn eat(&mut self, kind: TokenKind) -> bool {
        if self.peek_kind() == Some(kind) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn eat_word(&mut self, word: &str) -> bool {
        if let Some(tok) = self.peek()
            && is_ident_like(tok.kind())
            && tok.text() == word
        {
            self.bump();
            true
        } else {
            false
        }
    }

    /// Eat a built-in call head like `id`, `adj`, `scale`, `braid`, `braid_inv`, `eval`,
    /// `coeval`, `trace`, `zero` ONLY when not part of a longer `_`-joined identifier.
    fn eat_builtin_head(&mut self, head: &str) -> bool {
        let saved = self.pos;
        if let Ok(name) = self.parse_name()
            && name.as_str() == head
            && matches!(
                self.peek_kind(),
                Some(TokenKind::LParen | TokenKind::LBracket)
            )
        {
            return true;
        }
        self.pos = saved;
        false
    }

    fn expect(&mut self, kind: TokenKind, what: &str) -> Result<&'a SyntaxToken, Diagnostic> {
        if self.peek_kind() == Some(kind) {
            Ok(self.bump().unwrap())
        } else {
            let found = self.peek_text().unwrap_or("<eof>");
            Err(self.err(format!("expected {what}, found `{found}`")))
        }
    }

    fn expect_non_trivia(
        &mut self,
        kind: TokenKind,
        what: &str,
    ) -> Result<&'a SyntaxToken, Diagnostic> {
        self.skip_all_trivia();
        self.expect(kind, what)
    }

    /// Parse a potentially subscripted/dotted name like `tau`, `phi_inv`, `Z_Vec_Z2`, `sigma.x`.
    fn parse_name(&mut self) -> Result<SmolStr, Diagnostic> {
        self.skip_inline_trivia();
        let Some(first) = self.tokens.get(self.pos) else {
            return Err(self.err("expected identifier, found `<eof>`"));
        };
        let is_compound_kw = first.kind().is_stmt_keyword()
            && self
                .tokens
                .get(self.pos + 1)
                .is_some_and(|t| t.kind() == TokenKind::Underscore);
        if !is_ident_like(first.kind()) && !is_compound_kw {
            return Err(self.err(format!("expected identifier, found `{}`", first.text())));
        }
        let mut out = String::from(first.text());
        self.pos += 1;
        while let Some(tok) = self.tokens.get(self.pos) {
            match tok.kind() {
                TokenKind::Underscore => {
                    out.push('_');
                    self.pos += 1;
                    if let Some(next) = self.tokens.get(self.pos)
                        && (is_ident_like(next.kind())
                            || next.kind().is_stmt_keyword()
                            || next.kind() == TokenKind::Number)
                    {
                        out.push_str(next.text());
                        self.pos += 1;
                    }
                }
                TokenKind::Subscript => {
                    out.push('_');
                    out.push_str(&crate::token::decode_subscript(tok.text()));
                    self.pos += 1;
                }
                TokenKind::Dot => {
                    if let Some(next) = self.tokens.get(self.pos + 1)
                        && is_ident_like(next.kind())
                    {
                        out.push('_');
                        out.push_str(next.text());
                        self.pos += 2;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        Ok(SmolStr::from(out))
    }

    /// One summand of a condensation algebra: `e`, `2C`, `2*C`, `(1, 1)`, `2*(tau, tau_bar)`.
    fn parse_condense_item(&mut self) -> Result<CoreSummandAst, Diagnostic> {
        if self.peek_kind() == Some(TokenKind::Number) {
            let saved = self.pos;
            let count = self.parse_i64()?;
            let starred = self.eat(TokenKind::Star);
            if starred || matches!(self.peek_kind(), Some(TokenKind::Ident | TokenKind::LParen)) {
                let multiplicity = u32::try_from(count)
                    .ok()
                    .filter(|k| *k > 0)
                    .ok_or_else(|| self.err("a multiplicity must be a positive integer"))?;
                let name = self.parse_anyon_name()?;
                return Ok(CoreSummandAst { multiplicity, name });
            }
            // A bare number is an anyon label (`1`), not a multiplicity.
            self.pos = saved;
        }
        Ok(CoreSummandAst {
            multiplicity: 1,
            name: self.parse_anyon_name()?,
        })
    }

    /// An anyon label: `e`, `1`, or a pair `(a, b)` of a doubled category.
    fn parse_anyon_name(&mut self) -> Result<SmolStr, Diagnostic> {
        if !self.eat(TokenKind::LParen) {
            return self.parse_obj_name();
        }
        let a = self.parse_obj_name()?;
        self.expect(TokenKind::Comma, "`,`")?;
        let b = self.parse_obj_name()?;
        self.expect(TokenKind::RParen, "`)`")?;
        Ok(SmolStr::new(format!("({a},{b})")))
    }

    fn parse_obj_name(&mut self) -> Result<SmolStr, Diagnostic> {
        self.skip_inline_trivia();
        if self.peek_kind() == Some(TokenKind::Number) {
            let tok = self.bump().unwrap();
            return Ok(SmolStr::from(tok.text()));
        }
        self.parse_name()
    }

    fn parse_string_lit(&mut self) -> Result<SmolStr, Diagnostic> {
        let tok = self.expect(TokenKind::StringLit, "string literal")?;
        let raw = tok.text();
        let inner = raw
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(raw);
        Ok(SmolStr::from(inner))
    }

    fn parse_i64(&mut self) -> Result<i64, Diagnostic> {
        let neg = self.eat(TokenKind::Minus);
        let tok = self.expect(TokenKind::Number, "integer")?;
        let val: i64 = tok
            .text()
            .parse()
            .map_err(|_| self.err(format!("invalid integer `{}`", tok.text())))?;
        Ok(if neg { -val } else { val })
    }

    fn parse_theory(&mut self) -> Result<CoreTheoryAst, Diagnostic> {
        let span = self.fallback_span;
        self.expect(TokenKind::KwTheory, "`theory`")?;
        let name = self.parse_name()?;
        let mut extends = Vec::new();
        if self.eat_word("extends") {
            extends.push(self.parse_name()?);
            while self.eat(TokenKind::Comma) {
                extends.push(self.parse_name()?);
            }
        }
        self.expect_non_trivia(TokenKind::LBrace, "`{`")?;

        let mut theory = CoreTheoryAst {
            name,
            extends,
            carrier: None,
            objects: Vec::new(),
            generators: Vec::new(),
            relations: Vec::new(),
            defs: Vec::new(),
            rules: Vec::new(),
            transforms: Vec::new(),
            derives: Vec::new(),
            realizations: Vec::new(),
            span,
        };

        loop {
            self.skip_all_trivia();
            match self.peek_kind() {
                Some(TokenKind::RBrace) => {
                    self.bump();
                    break;
                }
                None => return Err(self.err("unterminated `theory` block; expected `}`")),
                Some(TokenKind::KwRule) => {
                    let mut rule = self.parse_rule(false)?;
                    if rule.theory.is_none() {
                        rule.theory = Some(theory.name.clone());
                    }
                    theory.rules.push(rule);
                }
                Some(TokenKind::KwTransform) => {
                    theory.transforms.push(self.parse_transform()?);
                }
                Some(TokenKind::KwDerive) => {
                    let mut derive = self.parse_derive(false)?;
                    if derive.theory.is_none() {
                        derive.theory = Some(theory.name.clone());
                    }
                    theory.derives.push(derive);
                }
                Some(TokenKind::KwRealize) => {
                    theory.realizations.push(self.parse_realize()?);
                }
                Some(_) => {
                    if self.eat_word("carrier") {
                        theory.carrier = Some(self.parse_carrier()?);
                    } else if self.eat_word("obj") {
                        theory.objects.push(self.parse_obj_name()?);
                        while self.eat(TokenKind::Comma) {
                            theory.objects.push(self.parse_obj_name()?);
                        }
                    } else if self.eat_word("gen") {
                        theory.generators.push(self.parse_gen_decl()?);
                    } else if self.eat_word("rel") {
                        theory.relations.push(self.parse_rel_decl()?);
                    } else if self.eat_word("def") {
                        theory.defs.push(self.parse_def_decl()?);
                    } else {
                        let found = self.peek_text().unwrap_or("<eof>");
                        return Err(self.err(format!(
                            "expected `obj`, `gen`, `rel`, `def`, `rule`, `transform`, `derive`, or `realize` inside `theory`, found `{found}`"
                        )));
                    }
                }
            }
            self.skip_inline_trivia();
            let _ = self.eat(TokenKind::Newline);
        }

        self.skip_all_trivia();
        if self.peek().is_some() {
            return Err(self.err("unexpected trailing tokens after `theory` block"));
        }
        Ok(theory)
    }

    fn parse_category(&mut self) -> Result<CoreCategoryAst, Diagnostic> {
        let head = self.parse_name()?;
        let group = if self.eat(TokenKind::LParen) {
            let group = self.parse_name()?;
            self.expect(TokenKind::RParen, "`)`")?;
            Some(group)
        } else {
            None
        };
        // Short spellings of the two library categories that have one.
        Ok(match (head.as_str(), group) {
            ("Fib", None) => CoreCategoryAst {
                head: SmolStr::new("Fibonacci"),
                group: None,
            },
            ("RepS3" | "Rep_S3", None) => CoreCategoryAst {
                head: SmolStr::new("Rep"),
                group: Some(SmolStr::new("S3")),
            },
            (_, group) => CoreCategoryAst { head, group },
        })
    }

    fn parse_carrier(&mut self) -> Result<CoreCarrierAst, Diagnostic> {
        let twisted = self.eat_builtin_head("drinfeld_twisted");
        if twisted || self.eat_builtin_head("drinfeld") {
            self.expect(TokenKind::LParen, "`(`")?;
            let group = self.parse_name()?;
            let mut cocycle = Vec::new();
            if twisted {
                self.expect(TokenKind::Comma, "`,`")?;
                loop {
                    let coordinate = self.parse_i64()?;
                    cocycle.push(u32::try_from(coordinate).map_err(|_| {
                        self.err(
                            "cohomology class coordinate must fit in a non-negative 32-bit integer",
                        )
                    })?);
                    if !self.eat(TokenKind::Comma) {
                        break;
                    }
                }
            }
            self.expect(TokenKind::RParen, "`)`")?;
            return Ok(CoreCarrierAst::Drinfeld { group, cocycle });
        }
        let double = self.eat_builtin_head("double");
        if double || self.eat_builtin_head("fusion") {
            self.expect(TokenKind::LParen, "`(`")?;
            let category = self.parse_category()?;
            self.expect(TokenKind::RParen, "`)`")?;
            return Ok(if double {
                CoreCarrierAst::Double(category)
            } else {
                CoreCarrierAst::Fusion(category)
            });
        }
        let found = self.peek_text().unwrap_or("<eof>");
        Err(self.err(format!(
            "expected `drinfeld(Group)`, `drinfeld_twisted(Group, k)`, `double(Category)`, or `fusion(Category)`, found `{found}`"
        )))
    }

    /// The algebra annotation of a generator, if one follows.
    fn parse_gen_algebra(&mut self) -> Result<Option<CoreGenAlgebraAst>, Diagnostic> {
        let algebra = if self.eat_builtin_head("pauli") {
            self.expect(TokenKind::LParen, "`(`")?;
            let family = self.parse_name()?;
            self.expect(TokenKind::Comma, "`,`")?;
            let axis = if self.eat_word("x") {
                CoreAxisAst::X
            } else if self.eat_word("y") {
                CoreAxisAst::Y
            } else if self.eat_word("z") {
                CoreAxisAst::Z
            } else {
                return Err(self.err("expected the Pauli axis `x`, `y`, or `z`"));
            };
            CoreGenAlgebraAst::Pauli { family, axis }
        } else if self.eat_builtin_head("majorana") {
            self.expect(TokenKind::LParen, "`(`")?;
            CoreGenAlgebraAst::Majorana {
                family: self.parse_name()?,
            }
        } else if self.eat_builtin_head("fermion") {
            self.expect(TokenKind::LParen, "`(`")?;
            let family = self.parse_name()?;
            let dagger = self.eat(TokenKind::Comma);
            if dagger && !self.eat_word("dag") {
                return Err(self.err("expected `dag` for a creation operator"));
            }
            CoreGenAlgebraAst::Fermion { family, dagger }
        } else {
            return Ok(None);
        };
        self.expect(TokenKind::RParen, "`)`")?;
        Ok(Some(algebra))
    }

    fn parse_gen_decl(&mut self) -> Result<CoreGenDeclAst, Diagnostic> {
        let span = self.span();
        let name = self.parse_name()?;
        let mut index_params = Vec::new();
        if self.eat(TokenKind::LParen) || self.eat(TokenKind::LBracket) {
            let close = if self.tokens[self.pos - 1].kind() == TokenKind::LParen {
                TokenKind::RParen
            } else {
                TokenKind::RBracket
            };
            if self.peek_kind() != Some(close) {
                index_params.push(self.parse_name()?);
                while self.eat(TokenKind::Comma) {
                    index_params.push(self.parse_name()?);
                }
            }
            self.expect(close, "closing delimiter")?;
        }
        self.expect(TokenKind::Colon, "`:`")?;
        let dom = self.parse_obj_no_arrow()?;
        self.expect(TokenKind::Arrow, "`->` or `→`")?;
        let cod = self.parse_obj_no_arrow()?;
        let mut hermitian = false;
        let mut unitary = false;
        let mut algebra = None;
        loop {
            if self.eat_word("Hermitian") || self.eat_word("hermitian") {
                hermitian = true;
            } else if self.eat_word("unitary") || self.eat_word("Unitary") {
                unitary = true;
            } else if algebra.is_none() {
                algebra = self.parse_gen_algebra()?;
                if algebra.is_none() {
                    break;
                }
            } else {
                break;
            }
        }
        Ok(CoreGenDeclAst {
            name,
            index_params,
            dom,
            cod,
            hermitian,
            unitary,
            algebra,
            span,
        })
    }

    fn parse_rel_decl(&mut self) -> Result<CoreRelDeclAst, Diagnostic> {
        let span = self.span();
        let name = self.parse_name()?;
        self.expect(TokenKind::Colon, "`:`")?;
        let lhs = self.parse_term()?;
        self.expect(TokenKind::Eq, "`=`")?;
        let rhs = self.parse_term()?;
        Ok(CoreRelDeclAst {
            name,
            lhs,
            rhs,
            span,
        })
    }

    fn parse_def_decl(&mut self) -> Result<CoreDefDeclAst, Diagnostic> {
        let span = self.span();
        let name = self.parse_name()?;
        if !self.eat(TokenKind::ColonEq) {
            self.expect(TokenKind::Eq, "`:=` or `≔`")?;
        }
        let body = self.parse_term()?;
        Ok(CoreDefDeclAst { name, body, span })
    }

    fn parse_rule(&mut self, standalone: bool) -> Result<CoreRuleAst, Diagnostic> {
        let span = self.span();
        self.expect(TokenKind::KwRule, "`rule`")?;
        let name = self.parse_name()?;
        let theory = if self.eat(TokenKind::KwIn) {
            Some(self.parse_name()?)
        } else {
            None
        };
        let mut params = Vec::new();
        if self.eat(TokenKind::LParen) {
            if self.peek_kind() != Some(TokenKind::RParen) {
                loop {
                    let pname = self.parse_name()?;
                    self.expect(TokenKind::Colon, "`:`")?;
                    let pty = self.parse_obj()?;
                    params.push((pname, pty));
                    if !self.eat(TokenKind::Comma) {
                        break;
                    }
                }
            }
            self.expect(TokenKind::RParen, "`)`")?;
        }
        self.expect(TokenKind::Colon, "`:`")?;
        let lhs = self.parse_term()?;
        let bidirectional = if self.eat(TokenKind::BiRewriteArrow) {
            true
        } else if self.eat(TokenKind::RewriteArrow) {
            false
        } else {
            let found = self.peek_text().unwrap_or("<eof>");
            return Err(self.err(format!(
                "expected `~>` (`⇝`) or `<~>` (`↭`) in `rule`, found `{found}`"
            )));
        };
        let rhs = self.parse_term()?;
        let soundness = if self.eat(TokenKind::AtSign) {
            if self.eat_word("exact") {
                CoreSoundnessAst::Exact
            } else if self.eat_word("assumed") {
                let label = if self.peek_kind() == Some(TokenKind::StringLit) {
                    self.parse_string_lit()?
                } else {
                    self.parse_name()?
                };
                CoreSoundnessAst::Assumed(label)
            } else if self.eat_word("approx") {
                let label = if self.peek_kind() == Some(TokenKind::StringLit) {
                    self.parse_string_lit()?
                } else {
                    self.parse_name()?
                };
                CoreSoundnessAst::Approx(label)
            } else {
                let found = self.peek_text().unwrap_or("<eof>");
                return Err(self.err(format!(
                    "expected `exact`, `assumed`, or `approx` after `@`, found `{found}`"
                )));
            }
        } else {
            CoreSoundnessAst::Exact
        };
        if standalone {
            self.skip_all_trivia();
            if self.peek().is_some() {
                return Err(self.err("unexpected trailing tokens after `rule`"));
            }
        }
        Ok(CoreRuleAst {
            name,
            theory,
            params,
            lhs,
            rhs,
            bidirectional,
            soundness,
            span,
        })
    }

    fn parse_transform(&mut self) -> Result<CoreTransformAst, Diagnostic> {
        let span = self.span();
        self.expect(TokenKind::KwTransform, "`transform`")?;
        let name = self.parse_name()?;
        self.expect(TokenKind::Colon, "`:`")?;
        let source_theory = self.parse_name()?;
        self.expect(TokenKind::Arrow, "`->` or `→`")?;
        let target_theory = self.parse_name()?;
        let _ = self.eat(TokenKind::Eq) || self.eat(TokenKind::ColonEq);
        let kind = if self.eat_word("condense") {
            let mut algebra = Vec::new();
            if self.eat(TokenKind::LBrace) {
                if self.peek_kind() != Some(TokenKind::RBrace) {
                    algebra.push(self.parse_condense_item()?);
                    while self.eat(TokenKind::Comma) || self.eat(TokenKind::Plus) {
                        algebra.push(self.parse_condense_item()?);
                    }
                }
                self.expect(TokenKind::RBrace, "`}`")?;
            } else {
                algebra.push(self.parse_condense_item()?);
            }
            CoreTransformKindAst::Condense { algebra }
        } else if self.eat_word("dual") {
            CoreTransformKindAst::Dual {
                map_name: if self.at_line_end_or_rbrace() {
                    None
                } else {
                    Some(self.parse_name()?)
                },
            }
        } else if self.eat_word("gauge") {
            CoreTransformKindAst::Gauge {
                group_name: self.parse_name()?,
            }
        } else if self.eat(TokenKind::KwRealize) {
            CoreTransformKindAst::Realize {
                realization_name: self.parse_name()?,
            }
        } else {
            let _ = self.eat_word("custom");
            CoreTransformKindAst::Custom {
                name: self.parse_name()?,
            }
        };
        Ok(CoreTransformAst {
            name,
            source_theory,
            target_theory,
            kind,
            span,
        })
    }

    fn parse_derive(&mut self, standalone: bool) -> Result<CoreDeriveAst, Diagnostic> {
        let span = self.span();
        self.expect(TokenKind::KwDerive, "`derive`")?;
        let name = self.parse_name()?;
        let theory = if self.eat(TokenKind::KwIn) {
            Some(self.parse_name()?)
        } else {
            None
        };
        self.expect(TokenKind::KwFrom, "`from`")?;
        let start = self.parse_term()?;
        self.expect_non_trivia(TokenKind::LBrace, "`{`")?;
        let mut steps = Vec::new();
        loop {
            self.skip_all_trivia();
            match self.peek_kind() {
                Some(TokenKind::RBrace) => {
                    self.bump();
                    break;
                }
                None => return Err(self.err("unterminated `derive` block; expected `}`")),
                _ => {
                    steps.push(self.parse_derive_step()?);
                    self.skip_inline_trivia();
                    let _ = self.eat(TokenKind::Semicolon);
                    let _ = self.eat(TokenKind::Newline);
                }
            }
        }
        if standalone {
            self.skip_all_trivia();
            if self.peek().is_some() {
                return Err(self.err("unexpected trailing tokens after `derive`"));
            }
        }
        Ok(CoreDeriveAst {
            name,
            theory,
            start,
            steps,
            span,
        })
    }

    fn parse_derive_step(&mut self) -> Result<CoreDeriveStepAst, Diagnostic> {
        if self.eat_word("apply") {
            self.expect(TokenKind::LParen, "`(`")?;
            let rule = self.parse_name()?;
            self.expect(TokenKind::RParen, "`)`")?;
            return Ok(CoreDeriveStepAst::Apply { rule });
        }
        if self.eat_word("saturate") {
            self.expect(TokenKind::LParen, "`(`")?;
            let mut rules = Vec::new();
            let mut all_rules = false;
            let mut node_limit = 4_000usize;
            let mut iter_limit = 20usize;
            if self.peek_kind() != Some(TokenKind::RParen) {
                loop {
                    if self.eat(TokenKind::Star) {
                        all_rules = true;
                    } else if self.eat_word("limit") || self.eat_word("iters") {
                        self.expect(TokenKind::Eq, "`=`")?;
                        iter_limit = self.parse_i64()?.max(1) as usize;
                    } else if self.eat_word("nodes") {
                        self.expect(TokenKind::Eq, "`=`")?;
                        node_limit = self.parse_i64()?.max(16) as usize;
                    } else {
                        rules.push(self.parse_name()?);
                    }
                    if !self.eat(TokenKind::Comma) {
                        break;
                    }
                }
            }
            self.expect(TokenKind::RParen, "`)`")?;
            return Ok(CoreDeriveStepAst::Saturate {
                rules,
                all_rules,
                node_limit,
                iter_limit,
            });
        }
        if self.eat_word("normalize") {
            let carrier = if self.eat(TokenKind::LParen) {
                let c = if self.peek_kind() == Some(TokenKind::RParen) {
                    SmolStr::new("monoidal")
                } else {
                    self.parse_name()?
                };
                self.expect(TokenKind::RParen, "`)`")?;
                c
            } else {
                SmolStr::new("monoidal")
            };
            return Ok(CoreDeriveStepAst::Normalize { carrier });
        }
        if self.eat(TokenKind::KwTransform) {
            self.expect(TokenKind::LParen, "`(`")?;
            let name = self.parse_name()?;
            self.expect(TokenKind::RParen, "`)`")?;
            return Ok(CoreDeriveStepAst::Transform { name });
        }
        if self.eat(TokenKind::KwRealize) {
            self.expect(TokenKind::LParen, "`(`")?;
            let name = self.parse_name()?;
            self.expect(TokenKind::RParen, "`)`")?;
            return Ok(CoreDeriveStepAst::Realize { name });
        }
        if self.eat_word("extract") {
            let metric = if self.eat(TokenKind::LParen) {
                let m = if self.peek_kind() == Some(TokenKind::RParen) {
                    CoreCostMetricAst::AstSize
                } else {
                    let word = self.parse_name()?;
                    match word.as_str() {
                        "min_size" | "ast_size" | "size" => CoreCostMetricAst::AstSize,
                        "min_crossings" | "crossings" => CoreCostMetricAst::MinCrossings,
                        "min_terms" | "terms" => CoreCostMetricAst::MinTerms,
                        other => {
                            return Err(self.err(format!(
                                "unknown extraction metric `{other}` (expected `min_size`, `min_crossings`, or `min_terms`)"
                            )));
                        }
                    }
                };
                self.expect(TokenKind::RParen, "`)`")?;
                m
            } else {
                CoreCostMetricAst::AstSize
            };
            return Ok(CoreDeriveStepAst::Extract { metric });
        }
        let found = self.peek_text().unwrap_or("<eof>");
        Err(self.err(format!(
            "expected derivation step (`apply`, `saturate`, `normalize`, `transform`, `realize`, or `extract`), found `{found}`"
        )))
    }

    fn parse_realize(&mut self) -> Result<CoreRealizeAst, Diagnostic> {
        let span = self.span();
        self.expect(TokenKind::KwRealize, "`realize`")?;
        let name = self.parse_name()?;
        self.expect(TokenKind::Colon, "`:`")?;
        let source_theory = self.parse_name()?;
        self.expect(TokenKind::Arrow, "`->` or `→`")?;
        let target_theory = self.parse_name()?;
        self.expect_non_trivia(TokenKind::LBrace, "`{`")?;
        let mut obj_map = Vec::new();
        let mut gen_map = Vec::new();
        loop {
            self.skip_all_trivia();
            match self.peek_kind() {
                Some(TokenKind::RBrace) => {
                    self.bump();
                    break;
                }
                None => return Err(self.err("unterminated `realize` block; expected `}`")),
                _ => {
                    if self.eat_word("obj") {
                        let src_obj = self.parse_obj_name()?;
                        if !self.eat(TokenKind::FatArrow) {
                            self.expect(TokenKind::Mapsto, "`=>` or `↦`")?;
                        }
                        let dst_obj = self.parse_obj()?;
                        obj_map.push((src_obj, dst_obj));
                    } else if self.eat_word("gen") {
                        let src_gen = self.parse_name()?;
                        if !self.eat(TokenKind::FatArrow) {
                            self.expect(TokenKind::Mapsto, "`=>` or `↦`")?;
                        }
                        let dst_term = self.parse_term()?;
                        gen_map.push((src_gen, dst_term));
                    } else {
                        let found = self.peek_text().unwrap_or("<eof>");
                        return Err(self.err(format!(
                            "expected `obj` or `gen` mapping inside `realize`, found `{found}`"
                        )));
                    }
                    self.skip_inline_trivia();
                    let _ = self.eat(TokenKind::Newline);
                }
            }
        }
        Ok(CoreRealizeAst {
            name,
            source_theory,
            target_theory,
            obj_map,
            gen_map,
            span,
        })
    }

    // --- Object parser ---

    fn parse_obj(&mut self) -> Result<CoreObjAst, Diagnostic> {
        let lhs = self.parse_obj_no_arrow()?;
        if self.eat(TokenKind::Arrow) {
            let rhs = self.parse_obj()?;
            Ok(CoreObjAst::Hom(Box::new(lhs), Box::new(rhs)))
        } else {
            Ok(lhs)
        }
    }

    fn parse_obj_no_arrow(&mut self) -> Result<CoreObjAst, Diagnostic> {
        let mut lhs = self.parse_obj_tensor()?;
        while self.eat(TokenKind::Plus) || self.eat(TokenKind::DirectSum) {
            let rhs = self.parse_obj_tensor()?;
            lhs = CoreObjAst::DirectSum(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_obj_tensor(&mut self) -> Result<CoreObjAst, Diagnostic> {
        let mut lhs = self.parse_obj_atom()?;
        while self.eat(TokenKind::Star) || self.eat(TokenKind::Tensor) {
            let rhs = self.parse_obj_atom()?;
            lhs = CoreObjAst::Tensor(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_obj_atom(&mut self) -> Result<CoreObjAst, Diagnostic> {
        if self.eat(TokenKind::LParen) {
            let inner = self.parse_obj()?;
            self.expect(TokenKind::RParen, "`)`")?;
            return Ok(inner);
        }
        if self.eat_builtin_head("Hom") {
            self.expect(TokenKind::LParen, "`(`")?;
            let dom = self.parse_obj()?;
            self.expect(TokenKind::Comma, "`,`")?;
            let cod = self.parse_obj()?;
            self.expect(TokenKind::RParen, "`)`")?;
            return Ok(CoreObjAst::Hom(Box::new(dom), Box::new(cod)));
        }
        if self.eat_builtin_head("End") {
            self.expect(TokenKind::LParen, "`(`")?;
            let a = self.parse_obj()?;
            self.expect(TokenKind::RParen, "`)`")?;
            return Ok(CoreObjAst::Hom(Box::new(a.clone()), Box::new(a)));
        }
        if self.eat_builtin_head("dual") {
            self.expect(TokenKind::LParen, "`(`")?;
            let a = self.parse_obj()?;
            self.expect(TokenKind::RParen, "`)`")?;
            return Ok(CoreObjAst::Dual(Box::new(a)));
        }
        let name = self.parse_obj_name()?;
        if name == "I" || name == "1" {
            Ok(CoreObjAst::Unit)
        } else {
            Ok(CoreObjAst::Named(name))
        }
    }

    // --- Coefficient parser ---

    fn parse_coeff(&mut self) -> Result<CoreCoeffAst, Diagnostic> {
        let mut lhs = self.parse_coeff_unary()?;
        while self.eat(TokenKind::Star) {
            let rhs = self.parse_coeff_unary()?;
            lhs = CoreCoeffAst::Mul(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_coeff_unary(&mut self) -> Result<CoreCoeffAst, Diagnostic> {
        if self.eat(TokenKind::Minus) {
            return Ok(CoreCoeffAst::Neg(Box::new(self.parse_coeff_unary()?)));
        }
        if self.eat_builtin_head("conj") {
            self.expect(TokenKind::LParen, "`(`")?;
            let inner = self.parse_coeff()?;
            self.expect(TokenKind::RParen, "`)`")?;
            return Ok(CoreCoeffAst::Conj(Box::new(inner)));
        }
        if self.eat(TokenKind::LParen) {
            let inner = self.parse_coeff()?;
            self.expect(TokenKind::RParen, "`)`")?;
            return Ok(inner);
        }
        if self.peek_kind() == Some(TokenKind::Number) {
            let n = self.parse_i64()?;
            if self.eat(TokenKind::Slash) {
                let d = self.parse_i64()?;
                if d == 0 {
                    return Err(self.err("zero denominator in rational coefficient"));
                }
                return Ok(CoreCoeffAst::Frac(n, d));
            }
            return Ok(CoreCoeffAst::Int(n));
        }
        if self.eat_word("im") || self.eat_word("i") {
            return Ok(CoreCoeffAst::ImagUnit);
        }
        let sym = self.parse_name()?;
        Ok(CoreCoeffAst::Sym(sym))
    }

    // --- Term parser ---

    fn parse_term(&mut self) -> Result<CoreTermAst, Diagnostic> {
        if self.eat_word("fn") || self.eat_word("λ") {
            self.expect(TokenKind::LParen, "`(`")?;
            let param = self.parse_name()?;
            self.expect(TokenKind::Colon, "`:`")?;
            let param_ty = self.parse_obj()?;
            self.expect(TokenKind::RParen, "`)`")?;
            self.expect(TokenKind::FatArrow, "`=>` or `⇒`")?;
            let body = self.parse_term()?;
            return Ok(CoreTermAst::Lam {
                param,
                param_ty,
                body: Box::new(body),
            });
        }
        if self.eat_word("sum") || self.eat(TokenKind::Sum) {
            return self.parse_indexed_op(true);
        }
        if self.eat_word("prod") || self.eat(TokenKind::Prod) {
            return self.parse_indexed_op(false);
        }
        self.parse_term_add()
    }

    fn parse_indexed_op(&mut self, is_sum: bool) -> Result<CoreTermAst, Diagnostic> {
        self.expect(TokenKind::LParen, "`(`")?;
        let binder = self.parse_name()?;
        if !self.eat(TokenKind::KwIn) {
            self.expect(TokenKind::ElemOf, "`in` or `∈`")?;
        }
        let domain = self.parse_index_domain()?;
        self.expect(TokenKind::RParen, "`)`")?;
        let body = self.parse_term()?;
        Ok(if is_sum {
            CoreTermAst::Sum {
                binder,
                domain,
                body: Box::new(body),
            }
        } else {
            CoreTermAst::Prod {
                binder,
                domain,
                body: Box::new(body),
            }
        })
    }

    fn parse_index_domain(&mut self) -> Result<CoreIndexDomainAst, Diagnostic> {
        if self.eat(TokenKind::LBrace) {
            let mut elems = Vec::new();
            if self.peek_kind() != Some(TokenKind::RBrace) {
                elems.push(self.parse_index_arg()?);
                while self.eat(TokenKind::Comma) {
                    elems.push(self.parse_index_arg()?);
                }
            }
            self.expect(TokenKind::RBrace, "`}`")?;
            return Ok(CoreIndexDomainAst::Elements(elems));
        }
        if self.peek_kind() == Some(TokenKind::Number) {
            let start = self.parse_i64()?;
            self.expect(TokenKind::Dot, "`..`")?;
            self.expect(TokenKind::Dot, "`..`")?;
            let end = self.parse_i64()?;
            return Ok(CoreIndexDomainAst::Range { start, end });
        }
        Ok(CoreIndexDomainAst::Named(self.parse_name()?))
    }

    fn parse_term_add(&mut self) -> Result<CoreTermAst, Diagnostic> {
        let mut lhs = self.parse_term_comp()?;
        loop {
            if self.eat(TokenKind::Plus) {
                let rhs = self.parse_term_comp()?;
                lhs = CoreTermAst::Add(Box::new(lhs), Box::new(rhs));
            } else if self.eat(TokenKind::Minus) {
                let rhs = self.parse_term_comp()?;
                lhs = CoreTermAst::Sub(Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_term_comp(&mut self) -> Result<CoreTermAst, Diagnostic> {
        let mut lhs = self.parse_term_tensor()?;
        while self.eat(TokenKind::Semicolon) || self.eat(TokenKind::DiagComp) {
            if self.at_line_end_or_rbrace() {
                break;
            }
            let rhs = self.parse_term_tensor()?;
            lhs = CoreTermAst::Comp(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_term_tensor(&mut self) -> Result<CoreTermAst, Diagnostic> {
        let mut lhs = self.parse_term_scale()?;
        while self.eat(TokenKind::Star) || self.eat(TokenKind::Tensor) {
            let rhs = self.parse_term_scale()?;
            lhs = CoreTermAst::Tensor(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_term_scale(&mut self) -> Result<CoreTermAst, Diagnostic> {
        // Speculatively check `<coeff> · <term>` (unambiguous scalar multiplication)
        // or literal numeric `<num>[/<den>] · <term>` / `im · <term>`.
        let saved = self.pos;
        if let Ok(coeff) = self.parse_coeff()
            && self.eat(TokenKind::Cdot)
        {
            let body = self.parse_term_unary()?;
            return Ok(CoreTermAst::Scale {
                coeff,
                body: Box::new(body),
            });
        }
        self.pos = saved;
        self.parse_term_unary()
    }

    fn parse_term_unary(&mut self) -> Result<CoreTermAst, Diagnostic> {
        if self.eat(TokenKind::Minus) {
            let body = self.parse_term_unary()?;
            return Ok(CoreTermAst::Neg(Box::new(body)));
        }
        self.parse_term_postfix()
    }

    fn parse_term_postfix(&mut self) -> Result<CoreTermAst, Diagnostic> {
        let mut expr = self.parse_term_atom()?;
        loop {
            if self.eat(TokenKind::Dagger) {
                expr = CoreTermAst::Adj(Box::new(expr));
            } else if self.eat(TokenKind::LParen) {
                let arg = self.parse_term()?;
                self.expect(TokenKind::RParen, "`)`")?;
                expr = CoreTermAst::App {
                    func: Box::new(expr),
                    arg: Box::new(arg),
                };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_term_atom(&mut self) -> Result<CoreTermAst, Diagnostic> {
        if self.eat(TokenKind::LParen) {
            let inner = self.parse_term()?;
            self.expect(TokenKind::RParen, "`)`")?;
            return Ok(inner);
        }
        if self.eat_builtin_head("id") {
            self.expect(TokenKind::LParen, "`(`")?;
            let obj = self.parse_obj()?;
            self.expect(TokenKind::RParen, "`)`")?;
            return Ok(CoreTermAst::Id(obj));
        }
        if self.eat_builtin_head("zero") {
            self.expect(TokenKind::LParen, "`(`")?;
            let dom = self.parse_obj()?;
            self.expect(TokenKind::Comma, "`,`")?;
            let cod = self.parse_obj()?;
            self.expect(TokenKind::RParen, "`)`")?;
            return Ok(CoreTermAst::Zero { dom, cod });
        }
        if self.eat_builtin_head("adj") {
            self.expect(TokenKind::LParen, "`(`")?;
            let body = self.parse_term()?;
            self.expect(TokenKind::RParen, "`)`")?;
            return Ok(CoreTermAst::Adj(Box::new(body)));
        }
        if self.eat_builtin_head("scale") {
            self.expect(TokenKind::LParen, "`(`")?;
            let coeff = self.parse_coeff()?;
            self.expect(TokenKind::Comma, "`,`")?;
            let body = self.parse_term()?;
            self.expect(TokenKind::RParen, "`)`")?;
            return Ok(CoreTermAst::Scale {
                coeff,
                body: Box::new(body),
            });
        }
        let braid_inv = self.eat_builtin_head("braid_inv");
        if braid_inv || self.eat_builtin_head("braid") {
            let close = if self.eat(TokenKind::LParen) {
                TokenKind::RParen
            } else {
                self.expect(TokenKind::LBracket, "`(` or `[`")?;
                TokenKind::RBracket
            };
            let left = self.parse_obj()?;
            self.expect(TokenKind::Comma, "`,`")?;
            let right = self.parse_obj()?;
            self.expect(close, "closing delimiter")?;
            return Ok(CoreTermAst::Braid {
                left,
                right,
                inverse: braid_inv,
            });
        }
        if self.eat_builtin_head("eval") {
            self.expect(TokenKind::LParen, "`(`")?;
            let obj = self.parse_obj()?;
            self.expect(TokenKind::RParen, "`)`")?;
            return Ok(CoreTermAst::Eval(obj));
        }
        if self.eat_builtin_head("coeval") {
            self.expect(TokenKind::LParen, "`(`")?;
            let obj = self.parse_obj()?;
            self.expect(TokenKind::RParen, "`)`")?;
            return Ok(CoreTermAst::Coeval(obj));
        }
        if self.eat_builtin_head("trace") {
            self.expect(TokenKind::LParen, "`(`")?;
            let traced = self.parse_obj()?;
            self.expect(TokenKind::Comma, "`,`")?;
            let body = self.parse_term()?;
            self.expect(TokenKind::RParen, "`)`")?;
            return Ok(CoreTermAst::Trace {
                traced,
                body: Box::new(body),
            });
        }
        let name = self.parse_name()?;
        let mut indices = Vec::new();
        if self.eat(TokenKind::LBracket) {
            if self.peek_kind() != Some(TokenKind::RBracket) {
                indices.push(self.parse_index_arg()?);
                while self.eat(TokenKind::Comma) {
                    indices.push(self.parse_index_arg()?);
                }
            }
            self.expect(TokenKind::RBracket, "`]`")?;
        }
        Ok(CoreTermAst::Ident { name, indices })
    }

    fn parse_index_arg(&mut self) -> Result<CoreIndexArgAst, Diagnostic> {
        if self.peek_kind() == Some(TokenKind::Number)
            || (self.peek_kind() == Some(TokenKind::Minus)
                && self
                    .tokens
                    .get(self.pos + 1)
                    .is_some_and(|t| t.kind() == TokenKind::Number))
        {
            return Ok(CoreIndexArgAst::Int(self.parse_i64()?));
        }
        let base = self.parse_name()?;
        if self.eat(TokenKind::Plus) {
            let delta = self.parse_i64()?;
            return Ok(CoreIndexArgAst::Shift { base, delta });
        }
        if self.eat(TokenKind::Minus) {
            let delta = self.parse_i64()?;
            return Ok(CoreIndexArgAst::Shift {
                base,
                delta: -delta,
            });
        }
        Ok(CoreIndexArgAst::Name(base))
    }
}

fn is_ident_like(kind: TokenKind) -> bool {
    kind == TokenKind::Ident || kind.is_aux_keyword()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FormatMode, format_cst_with_mode, parse};

    #[test]
    fn parses_ascii_and_unicode_core_theories_rules_derives_and_realizations() {
        let ascii_src = "\
theory Fibonacci {
    obj 1, tau
    gen v : tau * tau -> tau
    gen cap : tau * tau -> I
    def bubble := adj(v) ; v
    rule bubble_eval : adj(v) ; v ~> scale(phi_inv, id(tau)) @ exact
    rule f_assumed : (v * id(tau)) ; v <~> (id(tau) * v) ; v @ assumed \"F-matrix\"
    derive simplify from (adj(v) ; v) ; id(tau) {
        saturate(bubble_eval, limit = 16, nodes = 500)
        normalize(monoidal)
        extract(min_size)
    }
}

realize IsingBridge : Fibonacci -> Lattice {
    obj tau => Q
    gen v => M
}
";
        let parsed = parse(ascii_src, FileId(0));
        assert!(parsed.is_ok(), "diagnostics: {:?}", parsed.diagnostics);
        assert_eq!(parsed.syntax().text(), ascii_src);
        let (items, diags) = read_core_items(&parsed.syntax(), FileId(0));
        assert!(diags.is_empty(), "{diags:?}");
        assert_eq!(items.len(), 2);

        // Bidirectional Unicode <-> ASCII formatting round-trips losslessly through the parser.
        let unicode = format_cst_with_mode(&parsed.syntax(), FormatMode::Unicode);
        assert!(unicode.contains("→"));
        assert!(unicode.contains("≔"));
        assert!(unicode.contains("⇝"));
        assert!(unicode.contains("↭"));
        assert!(unicode.contains("⇒"));
        let reparsed_unicode = parse(&unicode, FileId(0));
        assert!(
            reparsed_unicode.is_ok(),
            "unicode diagnostics: {:?}",
            reparsed_unicode.diagnostics
        );
        let back_ascii = format_cst_with_mode(&reparsed_unicode.syntax(), FormatMode::Ascii);
        assert!(back_ascii.contains("->"));
        assert!(back_ascii.contains(":="));
        assert!(back_ascii.contains("~>"));
        assert!(back_ascii.contains("<~>"));
        assert!(back_ascii.contains("=>"));
        let reparsed_ascii = parse(&back_ascii, FileId(0));
        assert!(
            reparsed_ascii.is_ok(),
            "ascii diagnostics: {:?}",
            reparsed_ascii.diagnostics
        );
        let (items_u, _) = read_core_items(&reparsed_unicode.syntax(), FileId(0));
        let (items_a, _) = read_core_items(&reparsed_ascii.syntax(), FileId(0));
        assert_eq!(items.len(), items_u.len());
        assert_eq!(items.len(), items_a.len());
    }

    #[test]
    fn parses_ascii_dotted_indexed_generators_and_binders() {
        let src = "\
theory SpinChain {
    obj Q
    gen sigma.x[i] : Q -> Q Hermitian unitary
    gen sigma.z[i] : Q -> Q pauli(σ, z)
    def H := sum(i in 0..4) (sigma.x[i] + sigma.z[i] ; sigma.z[i+1])
    def apply_twice := fn (f : End(Q)) => f ; f
}
";
        let parsed = parse(src, FileId(0));
        assert!(parsed.is_ok(), "diagnostics: {:?}", parsed.diagnostics);
        let (items, diags) = read_core_items(&parsed.syntax(), FileId(0));
        assert!(diags.is_empty(), "{diags:?}");
        let CoreItemAst::Theory(t) = &items[0] else {
            panic!("expected Theory");
        };
        assert_eq!(t.generators[0].name, "sigma_x");
        assert!(t.generators[0].hermitian && t.generators[0].unitary);
        assert_eq!(t.generators[0].algebra, None);
        assert_eq!(
            t.generators[1].algebra,
            Some(CoreGenAlgebraAst::Pauli {
                family: SmolStr::new("σ"),
                axis: CoreAxisAst::Z,
            })
        );
        assert_eq!(t.defs.len(), 2);
    }
}
