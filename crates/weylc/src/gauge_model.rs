//! Lattice models on `Qudit<G>` for a finite group `G` given as a parameter.
//!
//! A program that declares `given G : finite group` and a basis of `ℂ[G]` on the edges of
//! an oriented lattice defines its operators from ket-bras, products over the edges at a
//! vertex, group averages and holonomy projectors. This module reads those definitions,
//! and checks the program's claims in the two ways the design keeps apart:
//!
//! * **by rule**, for every `G` at once, where a typing rule applies (a group average of a
//!   representation is a projector; a sum of distinct `|k⟩⟨k|` is a projector);
//! * **on finite instances** named by a `check … for G = S₃, K ∈ subgroups(S₃)` statement,
//!   where the kernel builds the operators in the normal form `L^h δ_k` and computes.
//!
//! A claim that only an instance check supports is reported as such; it is never promoted
//! to a statement about all groups. General statements are `theorem`s.

use std::cell::Cell as Flag;
use std::collections::BTreeSet;

use weyl_lean::ir::GroupTerm;
use weyl_lean::library;
use weyl_num::{Cyclotomic, Rational};
use weyl_syntax::{DiagCode, Diagnostic, FileId, Span, SyntaxKind, SyntaxNode};
use weyl_topo::gauge::GaugeLattice;
use weyl_topo::{Cocycle, FinGroup, QuantumDouble, QuditOp};

// ---------------------------------------------------------------------------------------
// Syntax
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
    Ident(String),
    Num(u64),
    Under,
    Caret,
    Bar,
    LAngle,
    RAngle,
    Sigma,
    Pi,
    LBrace,
    RBrace,
    LParen,
    RParen,
    LBracket,
    RBracket,
    In,
    NotIn,
    Minus,
    Plus,
    Slash,
    Comma,
    Eq,
    Inverse,
    MapsTo,
    Colon,
}

fn tokenize(text: &str) -> Result<Vec<Tok>, String> {
    let chars: Vec<char> = text.chars().collect();
    let start = |c: char| c.is_alphabetic() && c != 'Σ';
    let rest = |c: char| {
        (c.is_alphanumeric() && c != 'Σ')
            || ('₀'..='₉').contains(&c)
            || matches!(c, '₊' | '₋' | '′' | '\'')
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let single = match c {
            '_' => Some(Tok::Under),
            '^' => Some(Tok::Caret),
            '|' => Some(Tok::Bar),
            '⟨' => Some(Tok::LAngle),
            '⟩' => Some(Tok::RAngle),
            'Σ' | '∑' => Some(Tok::Sigma),
            '∏' | 'Π' => Some(Tok::Pi),
            '{' => Some(Tok::LBrace),
            '}' => Some(Tok::RBrace),
            '(' => Some(Tok::LParen),
            ')' => Some(Tok::RParen),
            '[' => Some(Tok::LBracket),
            ']' => Some(Tok::RBracket),
            '∈' => Some(Tok::In),
            '∉' => Some(Tok::NotIn),
            '−' | '-' => Some(Tok::Minus),
            '+' => Some(Tok::Plus),
            '/' => Some(Tok::Slash),
            ',' => Some(Tok::Comma),
            '=' => Some(Tok::Eq),
            '↦' => Some(Tok::MapsTo),
            ':' => Some(Tok::Colon),
            _ => None,
        };
        if let Some(tok) = single {
            out.push(tok);
            i += 1;
        } else if c.is_whitespace() || c == '·' {
            i += 1;
        } else if c == '⁻' && chars.get(i + 1) == Some(&'¹') {
            out.push(Tok::Inverse);
            i += 2;
        } else if c.is_ascii_digit() {
            let from = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            let digits: String = chars[from..i].iter().collect();
            out.push(Tok::Num(
                digits
                    .parse()
                    .map_err(|_| "a number is too large".to_string())?,
            ));
        } else if start(c) || (c == '∂' && chars.get(i + 1).copied().is_some_and(start)) {
            let from = i;
            i += 1;
            while i < chars.len() && rest(chars[i]) {
                i += 1;
            }
            out.push(Tok::Ident(chars[from..i].iter().collect()));
        } else {
            return Err(format!("unexpected character `{c}`"));
        }
    }
    Ok(out)
}

/// The kind of cell a family is indexed by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellKind {
    Vertex,
    Edge,
    Plaquette,
}

impl CellKind {
    fn noun(self) -> &'static str {
        match self {
            Self::Vertex => "vertex",
            Self::Edge => "edge",
            Self::Plaquette => "plaquette",
        }
    }
}

/// What a superscript says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Sup {
    /// A declared group or subgroup: part of the name (`A_v^K`).
    Label(String),
    /// A group element: the argument of a family (`A_v^g`).
    Arg(GroupTerm),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Binder {
    /// `g ∈ G`, `k ∈ K`.
    Element { var: String, domain: String },
    /// `v ∈ ∂Λ`, `v ∉ ∂Λ`, or a bare cell variable.
    Cell {
        var: String,
        on_boundary: Option<bool>,
    },
}

/// An operator expression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expr {
    Num(u64),
    /// `1/|N|`.
    InvCard(String),
    /// `|a⟩⟨b|` on the edge the expression is applied to.
    KetBra(GroupTerm, GroupTerm),
    Ref {
        base: String,
        sup: Option<Sup>,
        sub: Option<String>,
    },
    Sum {
        binders: Vec<Binder>,
        body: Box<Expr>,
    },
    /// `∏_{l out of v}` or `∏_{l into v}`.
    Prod {
        var: String,
        outgoing: bool,
        of: String,
        body: Box<Expr>,
    },
    Mul(Vec<Expr>),
    /// Terms with their signs (`true` for minus).
    Add(Vec<(bool, Expr)>),
    /// `projector onto holonomy(∂p) = 1`.
    Holonomy(String),
    Commutator(Box<Expr>, Box<Expr>),
}

/// The declared names an expression may refer to.
#[derive(Debug, Clone, Default)]
pub struct Names {
    pub group: String,
    pub subgroups: Vec<String>,
    pub lattice: Option<String>,
    pub boundary: Option<String>,
}

impl Names {
    fn is_domain(&self, name: &str) -> bool {
        name == self.group || self.subgroups.iter().any(|s| s == name)
    }
}

struct Parser<'a> {
    toks: &'a [Tok],
    pos: usize,
    names: &'a Names,
}

impl Parser<'_> {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn eat(&mut self, tok: &Tok) -> bool {
        let hit = self.peek() == Some(tok);
        self.pos += usize::from(hit);
        hit
    }

    fn expect(&mut self, tok: Tok, what: &str) -> Result<(), String> {
        if self.eat(&tok) {
            Ok(())
        } else {
            Err(format!("expected {what}"))
        }
    }

    fn ident(&mut self, what: &str) -> Result<String, String> {
        match self.peek() {
            Some(Tok::Ident(name)) => {
                let name = name.clone();
                self.pos += 1;
                Ok(name)
            }
            _ => Err(format!("expected {what}")),
        }
    }

    fn word(&mut self, word: &str) -> bool {
        let hit = matches!(self.peek(), Some(Tok::Ident(w)) if w == word);
        self.pos += usize::from(hit);
        hit
    }

    fn group_atom(&mut self) -> Result<GroupTerm, String> {
        let mut atom = match self.peek().cloned() {
            Some(Tok::Num(1)) => {
                self.pos += 1;
                GroupTerm::One
            }
            Some(Tok::Ident(name)) => {
                self.pos += 1;
                GroupTerm::Var(name)
            }
            Some(Tok::LParen) => {
                self.pos += 1;
                let inner = self.group_product()?;
                self.expect(Tok::RParen, "`)`")?;
                inner
            }
            // A braced superscript: `A_v^{g h}`.
            Some(Tok::LBrace) => {
                self.pos += 1;
                let inner = self.group_product()?;
                self.expect(Tok::RBrace, "`}`")?;
                inner
            }
            _ => return Err("expected a group element".to_string()),
        };
        while self.eat(&Tok::Inverse) {
            atom = atom.inv();
        }
        Ok(atom)
    }

    fn group_product(&mut self) -> Result<GroupTerm, String> {
        let mut product = self.group_atom()?;
        while matches!(self.peek(), Some(Tok::Num(1) | Tok::Ident(_) | Tok::LParen)) {
            product = product.times(self.group_atom()?);
        }
        Ok(product)
    }

    /// A name with its decorations: `L₊^g_l`, `A_v^K`, `B_p`, `H`.
    fn reference(&mut self) -> Result<Expr, String> {
        let base = self.ident("a name")?;
        let (mut sup, mut sub) = (None, None);
        loop {
            if self.eat(&Tok::Under) {
                if sub.is_some() {
                    return Err(format!("`{base}` has two subscripts"));
                }
                sub = Some(self.ident("a cell index after `_`")?);
            } else if self.eat(&Tok::Caret) {
                if sup.is_some() {
                    return Err(format!("`{base}` has two superscripts"));
                }
                sup = Some(match self.peek().cloned() {
                    Some(Tok::Ident(name)) if self.names.is_domain(&name) => {
                        self.pos += 1;
                        Sup::Label(name)
                    }
                    _ => Sup::Arg(self.group_atom()?),
                });
            } else {
                break;
            }
        }
        Ok(Expr::Ref { base, sup, sub })
    }

    fn binders(&mut self) -> Result<Vec<Binder>, String> {
        if !self.eat(&Tok::LBrace) {
            // `Σ_p`
            return Ok(vec![Binder::Cell {
                var: self.ident("a summation variable")?,
                on_boundary: None,
            }]);
        }
        let mut out = Vec::new();
        loop {
            let mut vars = vec![self.ident("a summation variable")?];
            while self.eat(&Tok::Comma) {
                vars.push(self.ident("a summation variable")?);
            }
            let inside = if self.eat(&Tok::In) {
                Some(true)
            } else if self.eat(&Tok::NotIn) {
                Some(false)
            } else {
                None
            };
            match inside {
                None => out.extend(vars.into_iter().map(|var| Binder::Cell {
                    var,
                    on_boundary: None,
                })),
                Some(inside) => {
                    let domain = self.ident("what the sum runs over")?;
                    if self.names.is_domain(&domain) {
                        if !inside {
                            return Err(format!(
                                "a sum over the complement of `{domain}` is not supported"
                            ));
                        }
                        out.extend(vars.into_iter().map(|var| Binder::Element {
                            var,
                            domain: domain.clone(),
                        }));
                    } else if self.names.boundary.as_deref() == Some(domain.as_str()) {
                        out.extend(vars.into_iter().map(|var| Binder::Cell {
                            var,
                            on_boundary: Some(inside),
                        }));
                    } else if self.names.lattice.as_deref() == Some(domain.as_str()) && inside {
                        out.extend(vars.into_iter().map(|var| Binder::Cell {
                            var,
                            on_boundary: None,
                        }));
                    } else {
                        return Err(format!(
                            "`{domain}` is not a declared group, subgroup, lattice or boundary"
                        ));
                    }
                }
            }
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        self.expect(Tok::RBrace, "`}`")?;
        Ok(out)
    }

    fn starts_factor(&self) -> bool {
        match self.peek() {
            Some(Tok::Ident(w)) => !matches!(w.as_str(), "for" | "and"),
            Some(Tok::Num(_) | Tok::Bar | Tok::Sigma | Tok::Pi | Tok::LParen | Tok::LBracket) => {
                true
            }
            _ => false,
        }
    }

    fn factor(&mut self) -> Result<Expr, String> {
        match self.peek().cloned() {
            Some(Tok::Num(k)) => {
                self.pos += 1;
                if k == 1 && self.eat(&Tok::Slash) {
                    self.expect(Tok::Bar, "`|` in `1/|G|`")?;
                    let name = self.ident("a group or subgroup")?;
                    if !self.names.is_domain(&name) {
                        return Err(format!(
                            "`{name}` in `1/|{name}|` is not a declared group or subgroup"
                        ));
                    }
                    self.expect(Tok::Bar, "`|`")?;
                    return Ok(Expr::InvCard(name));
                }
                Ok(Expr::Num(k))
            }
            Some(Tok::Bar) => {
                self.pos += 1;
                let ket = self.group_product()?;
                self.expect(Tok::RAngle, "`⟩`")?;
                self.expect(Tok::LAngle, "`⟨` (a ket needs its bra)")?;
                let bra = self.group_product()?;
                self.expect(Tok::Bar, "`|`")?;
                Ok(Expr::KetBra(ket, bra))
            }
            Some(Tok::Sigma) => {
                self.pos += 1;
                self.expect(Tok::Under, "`_` after `Σ`")?;
                let binders = self.binders()?;
                let body = self.term()?;
                Ok(Expr::Sum {
                    binders,
                    body: Box::new(body),
                })
            }
            Some(Tok::Pi) => {
                self.pos += 1;
                self.expect(Tok::Under, "`_` after `∏`")?;
                self.expect(Tok::LBrace, "`{`")?;
                let var = self.ident("an edge variable")?;
                let outgoing = if self.word("out") {
                    if !self.word("of") {
                        return Err("expected `out of`".to_string());
                    }
                    true
                } else if self.word("into") {
                    false
                } else {
                    return Err("a product runs over `l out of v` or `l into v`".to_string());
                };
                let of = self.ident("a vertex")?;
                self.expect(Tok::RBrace, "`}`")?;
                let body = self.factor()?;
                Ok(Expr::Prod {
                    var,
                    outgoing,
                    of,
                    body: Box::new(body),
                })
            }
            Some(Tok::LParen) => {
                self.pos += 1;
                let inner = self.expr()?;
                self.expect(Tok::RParen, "`)`")?;
                Ok(inner)
            }
            Some(Tok::LBracket) => {
                self.pos += 1;
                let a = self.expr()?;
                self.expect(Tok::Comma, "`,` in a commutator")?;
                let b = self.expr()?;
                self.expect(Tok::RBracket, "`]`")?;
                Ok(Expr::Commutator(Box::new(a), Box::new(b)))
            }
            Some(Tok::Ident(w)) if w == "projector" => {
                self.pos += 1;
                let shape = self.word("onto") && self.word("holonomy");
                if !shape {
                    return Err("expected `projector onto holonomy(∂p) = 1`".to_string());
                }
                self.expect(Tok::LParen, "`(`")?;
                let around = self.ident("`∂p`")?;
                let plaquette = around
                    .strip_prefix('∂')
                    .ok_or_else(|| {
                        "the holonomy is taken around a plaquette: `holonomy(∂p)`".to_string()
                    })?
                    .to_string();
                self.expect(Tok::RParen, "`)`")?;
                self.expect(Tok::Eq, "`= 1`")?;
                self.expect(
                    Tok::Num(1),
                    "`1` (only the trivial holonomy has a projector here)",
                )?;
                Ok(Expr::Holonomy(plaquette))
            }
            Some(Tok::Ident(_)) => self.reference(),
            _ => Err("expected an operator".to_string()),
        }
    }

    fn term(&mut self) -> Result<Expr, String> {
        let mut factors = vec![self.factor()?];
        while self.starts_factor() {
            factors.push(self.factor()?);
        }
        Ok(if factors.len() == 1 {
            factors.pop().expect("one factor")
        } else {
            Expr::Mul(factors)
        })
    }

    fn expr(&mut self) -> Result<Expr, String> {
        let mut negative = self.eat(&Tok::Minus);
        if !negative {
            self.eat(&Tok::Plus);
        }
        let mut items = Vec::new();
        loop {
            items.push((negative, self.term()?));
            if self.eat(&Tok::Minus) {
                negative = true;
            } else if self.eat(&Tok::Plus) {
                negative = false;
            } else {
                break;
            }
        }
        Ok(if items.len() == 1 && !items[0].0 {
            items.pop().expect("one term").1
        } else {
            Expr::Add(items)
        })
    }
}

fn parse_all<T>(
    toks: &[Tok],
    names: &Names,
    f: impl FnOnce(&mut Parser<'_>) -> Result<T, String>,
) -> Result<T, String> {
    let mut parser = Parser {
        toks,
        pos: 0,
        names,
    };
    let value = f(&mut parser)?;
    if parser.pos != toks.len() {
        return Err("unexpected trailing input".to_string());
    }
    Ok(value)
}

/// Parse an operator expression.
pub fn parse_expr(text: &str, names: &Names) -> Result<Expr, String> {
    parse_all(&tokenize(text)?, names, |p| p.expr())
}

// ---------------------------------------------------------------------------------------
// The program
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DefSup {
    None,
    /// `L₊^g`: a family over group elements.
    Param(String),
    /// `A_v^K`: the name carries a declared subgroup.
    Label(String),
}

#[derive(Debug, Clone)]
pub struct Def {
    pub base: String,
    pub sup: DefSup,
    /// The cell index and its kind; `None` for single-edge operators and for totals.
    pub cell: Option<(String, CellKind)>,
    /// Whether the family exists on the boundary only (`for v ∈ vertices(∂Λ)`).
    pub boundary_only: bool,
    pub body: Expr,
    pub span: Span,
}

impl Def {
    /// The name as written in the definition.
    pub fn head(&self) -> String {
        let mut out = self.base.clone();
        if let Some((var, _)) = &self.cell {
            out.push('_');
            out.push_str(var);
        }
        match &self.sup {
            DefSup::None => {}
            DefSup::Param(p) | DefSup::Label(p) => {
                out.push('^');
                out.push_str(p);
            }
        }
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Property {
    Unitary,
    Projector,
    Hermitian,
}

#[derive(Debug, Clone)]
pub enum Claim {
    Property {
        target: usize,
        property: Property,
    },
    /// `g ↦ A_v^g : representation of G`.
    Representation {
        target: usize,
    },
    /// `all terms of H commute`.
    TermsCommute {
        hamiltonian: usize,
    },
    /// `∂Λ condenses 𝒜(K) : Lagrangian algebra of 𝒞`.
    Condenses {
        subgroup: String,
    },
    /// `dim ground space on a cylinder with boundaries K, K′ = Σ_a n_a(K) n_a(K′)`.
    CylinderDimension {
        hamiltonian: usize,
    },
}

/// How a claim is supported.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Basis {
    /// A typing rule: holds for every group, given the premises.
    Rule { rule: String, premises: Vec<usize> },
    /// No general rule applies; only the finite instances below support it.
    InstancesOnly,
}

#[derive(Debug, Clone)]
pub struct ClaimReport {
    pub text: String,
    pub basis: Basis,
    /// The instances the kernel verified the claim on.
    pub verified: Vec<String>,
    pub failure: Option<String>,
    pub span: Span,
}

/// `theorem for all G, K : lhs = rhs` between operators.
#[derive(Debug, Clone)]
pub struct OpTheorem {
    pub name: String,
    pub lhs: Expr,
    /// `None` for `= 0`.
    pub rhs: Option<Expr>,
    pub falsify: Vec<String>,
    pub text: String,
    pub span: Span,
}

#[derive(Debug, Clone, Default)]
pub struct GaugeProgram {
    pub names: Names,
    /// Whether a basis of `ℂ[G]` on the edges is declared.
    pub has_dof: bool,
    /// The declared topological order `(name, group)`.
    pub topo: Option<(String, String)>,
    pub defs: Vec<Def>,
    pub claims: Vec<(Claim, ClaimReport)>,
    /// The groups named by `check all claims for G = …`.
    pub instances: Vec<String>,
    pub theorems: Vec<OpTheorem>,
    /// Whether the program has a lattice model over the group parameter, which this
    /// module reads in place of the Pauli front end.
    pub active: bool,
    pub diagnostics: Vec<Diagnostic>,
}

impl GaugeProgram {
    /// Whether the program has a lattice model at all.
    pub fn is_empty(&self) -> bool {
        self.defs.is_empty() && self.claims.is_empty() && self.theorems.is_empty()
    }

    fn find(&self, base: &str, sup: &Option<Sup>) -> Option<usize> {
        self.defs.iter().position(|d| {
            d.base == base
                && match (&d.sup, sup) {
                    (DefSup::None, None) => true,
                    (DefSup::Param(_), Some(Sup::Arg(_))) => true,
                    (DefSup::Label(a), Some(Sup::Label(b))) => a == b,
                    _ => false,
                }
        })
    }

    /// The kind of cell `var` stands for in `expr`, from how it is used.
    fn cell_kind(&self, var: &str, expr: &Expr) -> Option<CellKind> {
        match expr {
            Expr::Num(_) | Expr::InvCard(_) | Expr::KetBra(..) => None,
            Expr::Holonomy(p) => (p == var).then_some(CellKind::Plaquette),
            Expr::Ref { base, sup, sub } => {
                if sub.as_deref() != Some(var) {
                    return None;
                }
                let def = &self.defs[self.find(base, sup)?];
                Some(def.cell.as_ref().map_or(CellKind::Edge, |(_, kind)| *kind))
            }
            Expr::Sum { body, .. } => self.cell_kind(var, body),
            Expr::Prod {
                var: edge,
                of,
                body,
                ..
            } => {
                if of == var {
                    Some(CellKind::Vertex)
                } else if edge == var {
                    Some(CellKind::Edge)
                } else {
                    self.cell_kind(var, body)
                }
            }
            Expr::Mul(items) => items.iter().find_map(|e| self.cell_kind(var, e)),
            Expr::Add(items) => items.iter().find_map(|(_, e)| self.cell_kind(var, e)),
            Expr::Commutator(a, b) => self.cell_kind(var, a).or_else(|| self.cell_kind(var, b)),
        }
    }

    /// Check that every name in `expr` is bound and every reference fits its definition.
    fn resolve(
        &self,
        expr: &Expr,
        elems: &mut Vec<String>,
        cells: &mut Vec<(String, CellKind)>,
        on_edge: bool,
    ) -> Result<(), String> {
        fn group_vars(t: &GroupTerm, out: &mut Vec<String>) {
            match t {
                GroupTerm::Var(v) => out.push(v.clone()),
                GroupTerm::One => {}
                GroupTerm::Mul(a, b) => {
                    group_vars(a, out);
                    group_vars(b, out);
                }
                GroupTerm::Inv(a) => group_vars(a, out),
            }
        }
        let check_group = |t: &GroupTerm, elems: &[String]| -> Result<(), String> {
            let mut vars = Vec::new();
            group_vars(t, &mut vars);
            match vars.iter().find(|v| !elems.contains(v)) {
                Some(v) => Err(format!("`{v}` is not a group element in scope")),
                None => Ok(()),
            }
        };
        match expr {
            Expr::Num(_) | Expr::InvCard(_) => Ok(()),
            Expr::KetBra(a, b) => {
                if !on_edge {
                    return Err(
                        "a ket-bra acts on one edge; apply it to an edge, as in `T^k_l`"
                            .to_string(),
                    );
                }
                check_group(a, elems)?;
                check_group(b, elems)
            }
            Expr::Holonomy(p) => match cells.iter().rev().find(|(v, _)| v == p) {
                Some((_, CellKind::Plaquette)) => Ok(()),
                Some((_, kind)) => Err(format!(
                    "`{p}` is a {}, and a holonomy goes around a plaquette",
                    kind.noun()
                )),
                None => Err(format!("`{p}` is not a plaquette in scope")),
            },
            Expr::Ref { base, sup, sub } => {
                let index = self.find(base, sup).ok_or_else(|| {
                    let mut name = base.clone();
                    match sup {
                        Some(Sup::Label(l)) => name.push_str(&format!("^{l}")),
                        Some(Sup::Arg(_)) => name.push_str("^g"),
                        None => {}
                    }
                    format!("`{name}` is not defined")
                })?;
                let def = &self.defs[index];
                if let Some(Sup::Arg(arg)) = sup {
                    check_group(arg, elems)?;
                }
                match (&def.cell, sub) {
                    (Some((_, kind)), Some(var)) => {
                        match cells.iter().rev().find(|(v, _)| v == var) {
                            Some((_, bound)) if bound == kind => Ok(()),
                            Some((_, bound)) => Err(format!(
                                "`{}` is indexed by a {}, but `{var}` is a {}",
                                def.head(),
                                kind.noun(),
                                bound.noun()
                            )),
                            None => Err(format!("`{var}` is not a cell in scope")),
                        }
                    }
                    (Some((_, kind)), None) => {
                        Err(format!("`{}` needs a {} index", def.head(), kind.noun()))
                    }
                    (None, Some(var)) => match cells.iter().rev().find(|(v, _)| v == var) {
                        Some((_, CellKind::Edge)) => Ok(()),
                        Some((_, bound)) => Err(format!(
                            "`{}` acts on an edge, but `{var}` is a {}",
                            def.head(),
                            bound.noun()
                        )),
                        None => Err(format!("`{var}` is not an edge in scope")),
                    },
                    (None, None) => {
                        if self.acts_on_edge(&def.body) && !on_edge {
                            Err(format!(
                                "`{}` acts on one edge; write which, as in `{}_l`",
                                def.head(),
                                def.head()
                            ))
                        } else {
                            Ok(())
                        }
                    }
                }
            }
            Expr::Sum { binders, body } => {
                let (n_elems, n_cells) = (elems.len(), cells.len());
                for binder in binders {
                    match binder {
                        Binder::Element { var, .. } => elems.push(var.clone()),
                        Binder::Cell { var, .. } => {
                            let kind = self.cell_kind(var, body).ok_or_else(|| {
                                format!(
                                    "cannot tell what kind of cell `{var}` is: it indexes nothing"
                                )
                            })?;
                            cells.push((var.clone(), kind));
                        }
                    }
                }
                let result = self.resolve(body, elems, cells, on_edge);
                elems.truncate(n_elems);
                cells.truncate(n_cells);
                result
            }
            Expr::Prod { var, of, body, .. } => {
                match cells.iter().rev().find(|(v, _)| v == of) {
                    Some((_, CellKind::Vertex)) => {}
                    Some((_, kind)) => {
                        return Err(format!(
                            "`{of}` is a {}, and edges go out of a vertex",
                            kind.noun()
                        ));
                    }
                    None => return Err(format!("`{of}` is not a vertex in scope")),
                }
                cells.push((var.clone(), CellKind::Edge));
                let result = self.resolve(body, elems, cells, on_edge);
                cells.pop();
                result
            }
            Expr::Mul(items) => items
                .iter()
                .try_for_each(|e| self.resolve(e, elems, cells, on_edge)),
            Expr::Add(items) => items
                .iter()
                .try_for_each(|(_, e)| self.resolve(e, elems, cells, on_edge)),
            Expr::Commutator(a, b) => {
                self.resolve(a, elems, cells, on_edge)?;
                self.resolve(b, elems, cells, on_edge)
            }
        }
    }

    /// Whether an expression contains a bare ket-bra, and so needs an edge to act on.
    fn acts_on_edge(&self, expr: &Expr) -> bool {
        match expr {
            Expr::KetBra(..) => true,
            Expr::Num(_) | Expr::InvCard(_) | Expr::Holonomy(_) => false,
            Expr::Ref { base, sup, sub } => {
                sub.is_none()
                    && self.find(base, sup).is_some_and(|i| {
                        self.defs[i].cell.is_none() && self.acts_on_edge(&self.defs[i].body)
                    })
            }
            Expr::Sum { body, .. } | Expr::Prod { body, .. } => self.acts_on_edge(body),
            Expr::Mul(items) => items.iter().any(|e| self.acts_on_edge(e)),
            Expr::Add(items) => items.iter().any(|(_, e)| self.acts_on_edge(e)),
            Expr::Commutator(a, b) => self.acts_on_edge(a) || self.acts_on_edge(b),
        }
    }
}

// ---------------------------------------------------------------------------------------
// Evaluation on a finite instance
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Cell {
    Vertex(u32),
    Edge(u32),
    Plaquette(u32),
}

/// The subgroup each subgroup parameter stands for, as sorted elements.
pub type Assignment = Vec<(String, Vec<u32>)>;

/// A finite group, a finite lattice and a choice of the subgroup parameters.
struct Instance<'a> {
    program: &'a GaugeProgram,
    group: &'a FinGroup,
    n: u32,
    lattice: &'a GaugeLattice,
    /// For each boundary component of the lattice: the subgroup parameters there, if it
    /// is a boundary of the model. A component without is a cut through the bulk, and
    /// vertices on it carry no terms.
    components: Vec<Option<Assignment>>,
    /// Set when an evaluation looked a subgroup up.
    used_subgroup: Flag<bool>,
}

#[derive(Clone, Default)]
struct Env {
    elems: Vec<(String, u32)>,
    cells: Vec<(String, Cell)>,
    /// The edge a bare ket-bra acts on.
    edge: Option<u32>,
    /// The boundary component whose subgroup parameters are in force.
    component: usize,
}

impl Instance<'_> {
    fn component_of(&self, cell: Cell) -> Option<usize> {
        match cell {
            Cell::Vertex(v) => self.lattice.vertex_boundary[v as usize],
            Cell::Edge(e) => self.lattice.edge_boundary[e as usize],
            Cell::Plaquette(_) => None,
        }
    }

    /// Whether a cell is on a boundary of the model.
    fn on_boundary(&self, cell: Cell) -> bool {
        self.component_of(cell)
            .is_some_and(|b| self.components[b].is_some())
    }

    /// Whether a cell is on a cut: its neighbourhood is not all there.
    fn on_cut(&self, cell: Cell) -> bool {
        self.component_of(cell)
            .is_some_and(|b| self.components[b].is_none())
    }

    /// The cells of a kind a family is defined on.
    fn cells(&self, kind: CellKind, on_boundary: Option<bool>) -> Vec<Cell> {
        let all: Vec<Cell> = match kind {
            CellKind::Vertex => (0..self.lattice.n_vertices as u32)
                .map(Cell::Vertex)
                .collect(),
            CellKind::Edge => (0..self.lattice.edges.len() as u32)
                .map(Cell::Edge)
                .collect(),
            CellKind::Plaquette => (0..self.lattice.plaquettes.len() as u32)
                .map(Cell::Plaquette)
                .collect(),
        };
        all.into_iter()
            .filter(|c| !(matches!(c, Cell::Vertex(_)) && self.on_cut(*c)))
            .filter(|c| on_boundary.is_none_or(|want| self.on_boundary(*c) == want))
            .collect()
    }

    fn domain(&self, name: &str, env: &Env) -> Result<Vec<u32>, String> {
        if name == self.program.names.group {
            return Ok((0..self.group.order).collect());
        }
        self.used_subgroup.set(true);
        let assignment = self.components[env.component]
            .as_ref()
            .or_else(|| self.components.iter().flatten().next())
            .ok_or_else(|| format!("no boundary gives `{name}` a value"))?;
        assignment
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, elements)| elements.clone())
            .ok_or_else(|| format!("`{name}` has no value in this instance"))
    }

    fn element(&self, t: &GroupTerm, env: &Env) -> Result<u32, String> {
        Ok(match t {
            GroupTerm::One => 0,
            GroupTerm::Var(v) => {
                env.elems
                    .iter()
                    .rev()
                    .find(|(n, _)| n == v)
                    .ok_or_else(|| format!("`{v}` is not a group element in scope"))?
                    .1
            }
            GroupTerm::Mul(a, b) => self
                .group
                .multiply(self.element(a, env)?, self.element(b, env)?),
            GroupTerm::Inv(a) => self.group.inverse(self.element(a, env)?),
        })
    }

    fn cell(&self, var: &str, env: &Env) -> Result<Cell, String> {
        env.cells
            .iter()
            .rev()
            .find(|(n, _)| n == var)
            .map(|(_, c)| *c)
            .ok_or_else(|| format!("`{var}` is not a cell in scope"))
    }

    fn scalar(&self, value: Rational) -> QuditOp {
        QuditOp::identity(self.n).scale(&Cyclotomic::from_rational(self.n, value))
    }

    /// The operator a definition stands for at a cell and a group element.
    fn apply(
        &self,
        index: usize,
        cell: Option<Cell>,
        arg: Option<u32>,
        outer: &Env,
    ) -> Result<QuditOp, String> {
        let def = &self.program.defs[index];
        let mut env = Env {
            component: outer.component,
            ..Env::default()
        };
        if let (DefSup::Param(p), Some(g)) = (&def.sup, arg) {
            env.elems.push((p.clone(), g));
        }
        match (&def.cell, cell) {
            (Some((var, _)), Some(c)) => {
                if self.on_cut(c) && matches!(c, Cell::Vertex(_)) {
                    return Err(format!(
                        "`{}` is evaluated at a vertex outside the lattice",
                        def.head()
                    ));
                }
                if def.boundary_only && !self.on_boundary(c) {
                    return Err(format!(
                        "`{}` is defined on the boundary only, and is used at a {} in the bulk",
                        def.head(),
                        match c {
                            Cell::Vertex(_) => "vertex",
                            Cell::Edge(_) => "edge",
                            Cell::Plaquette(_) => "plaquette",
                        }
                    ));
                }
                if let Some(b) = self
                    .component_of(c)
                    .filter(|b| self.components[*b].is_some())
                {
                    env.component = b;
                }
                env.cells.push((var.clone(), c));
            }
            (None, Some(Cell::Edge(e))) => {
                if let Some(b) =
                    self.lattice.edge_boundary[e as usize].filter(|b| self.components[*b].is_some())
                {
                    env.component = b;
                }
                env.edge = Some(e);
            }
            (None, None) => env.edge = outer.edge,
            _ => {
                return Err(format!(
                    "`{}` is applied to the wrong kind of cell",
                    def.head()
                ));
            }
        }
        self.eval(&def.body, &mut env)
    }

    fn eval(&self, expr: &Expr, env: &mut Env) -> Result<QuditOp, String> {
        let g = self.group;
        Ok(match expr {
            Expr::Num(k) => self.scalar(Rational::from_u64(*k)),
            Expr::InvCard(name) => {
                let size = self.domain(name, env)?.len() as i64;
                self.scalar(Rational::new_i64(1, size).map_err(|e| e.to_string())?)
            }
            Expr::KetBra(a, b) => {
                let edge = env.edge.ok_or("a ket-bra is not applied to an edge")?;
                let (a, b) = (self.element(a, env)?, self.element(b, env)?);
                // |a⟩⟨b| = L^{a b⁻¹} δ_b.
                QuditOp::left(g, self.n, edge, g.multiply(a, g.inverse(b)))
                    .mul(g, &QuditOp::delta(self.n, edge, b))
            }
            Expr::Holonomy(p) => match self.cell(p, env)? {
                Cell::Plaquette(p) => self.lattice.plaquette_term(g, self.n, p as usize),
                _ => return Err(format!("`{p}` is not a plaquette")),
            },
            Expr::Ref { base, sup, sub } => {
                let index = self
                    .program
                    .find(base, sup)
                    .ok_or_else(|| format!("`{base}` is not defined"))?;
                let arg = match sup {
                    Some(Sup::Arg(t)) => Some(self.element(t, env)?),
                    _ => None,
                };
                let cell = sub.as_ref().map(|var| self.cell(var, env)).transpose()?;
                self.apply(index, cell, arg, env)?
            }
            Expr::Sum { binders, body } => {
                let mut total = QuditOp::zero(self.n);
                self.for_each(binders, body, env, &mut |inst, env| {
                    total = total.add(g, &inst.eval(body, env)?);
                    Ok(())
                })?;
                total
            }
            Expr::Prod {
                var,
                outgoing,
                of,
                body,
            } => {
                let Cell::Vertex(v) = self.cell(of, env)? else {
                    return Err(format!("`{of}` is not a vertex"));
                };
                let mut product = QuditOp::identity(self.n);
                for (e, (from, to)) in self.lattice.edges.iter().enumerate() {
                    if (if *outgoing { *from } else { *to }) == v {
                        env.cells.push((var.clone(), Cell::Edge(e as u32)));
                        let factor = self.eval(body, env);
                        env.cells.pop();
                        product = product.mul(g, &factor?);
                    }
                }
                product
            }
            Expr::Mul(items) => {
                let mut product = QuditOp::identity(self.n);
                for item in items {
                    product = product.mul(g, &self.eval(item, env)?);
                }
                product
            }
            Expr::Add(items) => {
                let mut total = QuditOp::zero(self.n);
                for (negative, item) in items {
                    let value = self.eval(item, env)?;
                    total = if *negative {
                        total.sub(g, &value)
                    } else {
                        total.add(g, &value)
                    };
                }
                total
            }
            Expr::Commutator(a, b) => {
                let (a, b) = (self.eval(a, env)?, self.eval(b, env)?);
                // Operators on disjoint sets of edges commute; no product is needed.
                if a.sites().iter().all(|site| !b.sites().contains(site)) {
                    QuditOp::zero(a.order())
                } else {
                    a.commutator(g, &b)
                }
            }
        })
    }

    /// Run `f` for every assignment of the binders.
    fn for_each(
        &self,
        binders: &[Binder],
        body: &Expr,
        env: &mut Env,
        f: &mut dyn FnMut(&Self, &mut Env) -> Result<(), String>,
    ) -> Result<(), String> {
        let Some((first, rest)) = binders.split_first() else {
            return f(self, env);
        };
        match first {
            Binder::Element { var, domain } => {
                for x in self.domain(domain, env)? {
                    env.elems.push((var.clone(), x));
                    let result = self.for_each(rest, body, env, f);
                    env.elems.pop();
                    result?;
                }
            }
            Binder::Cell { var, on_boundary } => {
                let kind = self
                    .program
                    .cell_kind(var, body)
                    .ok_or_else(|| format!("cannot tell what kind of cell `{var}` is"))?;
                for cell in self.cells(kind, *on_boundary) {
                    env.cells.push((var.clone(), cell));
                    let result = self.for_each(rest, body, env, f);
                    env.cells.pop();
                    result?;
                }
            }
        }
        Ok(())
    }

    /// The cells a definition is evaluated on.
    fn cells_of(&self, def: &Def) -> Vec<Option<Cell>> {
        match &def.cell {
            Some((_, kind)) => self
                .cells(*kind, def.boundary_only.then_some(true))
                .into_iter()
                .map(Some)
                .collect(),
            // A single-edge operator is the same on every edge; one is enough.
            None if self.program.acts_on_edge(&def.body) => vec![Some(Cell::Edge(0))],
            None => vec![None],
        }
    }

    fn arguments(&self, def: &Def) -> Vec<Option<u32>> {
        match def.sup {
            DefSup::Param(_) => (0..self.group.order).map(Some).collect(),
            _ => vec![None],
        }
    }

    /// The terms of a Hamiltonian: every summand of its outermost sums over cells, with a
    /// label, its sign, and the cell it sits on.
    fn terms(
        &self,
        expr: &Expr,
        negative: bool,
        env: &mut Env,
        out: &mut Vec<Term>,
    ) -> Result<(), String> {
        match expr {
            Expr::Add(items) => {
                for (minus, item) in items {
                    self.terms(item, negative ^ *minus, env, out)?;
                }
                Ok(())
            }
            Expr::Sum { binders, body }
                if binders.iter().all(|b| matches!(b, Binder::Cell { .. })) =>
            {
                let mut inner: Result<(), String> = Ok(());
                self.for_each(binders, body, env, &mut |inst, env| {
                    inner = inst.terms(body, negative, env, out);
                    inner.clone()
                })
            }
            Expr::Ref {
                base,
                sup: None,
                sub: None,
            } if self
                .program
                .find(base, &None)
                .is_some_and(|i| self.program.defs[i].cell.is_none()) =>
            {
                // A Hamiltonian written as a sum of named parts.
                let index = self.program.find(base, &None).expect("just found");
                self.terms(&self.program.defs[index].body.clone(), negative, env, out)
            }
            other => {
                self.used_subgroup.set(false);
                let op = self.eval(other, env)?;
                let cell = env.cells.last().map(|(_, c)| *c);
                let label = match (other, cell) {
                    (Expr::Ref { base, sup, .. }, Some(c)) => {
                        let name = self
                            .program
                            .find(base, sup)
                            .map_or(base.clone(), |i| self.program.defs[i].head());
                        format!("{name} at {c:?}")
                    }
                    _ => format!("term {}", out.len() + 1),
                };
                out.push(Term {
                    label,
                    negative,
                    cell,
                    op,
                    depends_on_subgroup: self.used_subgroup.get(),
                });
                Ok(())
            }
        }
    }
}

struct Term {
    label: String,
    negative: bool,
    cell: Option<Cell>,
    op: QuditOp,
    depends_on_subgroup: bool,
}

fn overlap(a: &QuditOp, b: &QuditOp) -> bool {
    a.sites().iter().any(|s| b.sites().contains(s))
}

fn subgroup_name(elements: &[u32]) -> String {
    format!("{elements:?}")
}

// ---------------------------------------------------------------------------------------
// Checking claims
// ---------------------------------------------------------------------------------------

/// The window of the half-plane the local claims are checked on: three columns around
/// and three rows up, so that every pair of overlapping terms of a nearest-neighbour
/// model occurs. Ring 0 is the boundary; ring 3 is a cut.
const WINDOW: (u32, u32) = (3, 3);

impl GaugeProgram {
    /// The typing rule that supports a claim for every group, if one applies.
    fn rule_for(&self, claim: &Claim) -> Basis {
        let Claim::Property {
            target,
            property: Property::Projector,
        } = claim
        else {
            return Basis::InstancesOnly;
        };
        let def = &self.defs[*target];
        let single = |body: &Expr| -> Option<Basis> {
            match body {
                Expr::Holonomy(_) => Some(Basis::Rule {
                    rule: "a projector onto a set of configurations, by construction".to_string(),
                    premises: Vec::new(),
                }),
                // 1/|N| Σ_{g ∈ N} R^g with g ↦ R^g a representation.
                Expr::Mul(items) => match items.as_slice() {
                    [Expr::InvCard(n), Expr::Sum { binders, body }] => {
                        match (binders.as_slice(), body.as_ref()) {
                            (
                                [Binder::Element { var, domain }],
                                Expr::Ref {
                                    base,
                                    sup: Some(Sup::Arg(GroupTerm::Var(arg))),
                                    ..
                                },
                            ) if domain == n && arg == var => {
                                let family = self.find(base, &Some(Sup::Arg(GroupTerm::One)))?;
                                let premise = self.claims.iter().position(
                                    |(c, _)| matches!(c, Claim::Representation { target } if *target == family),
                                )?;
                                let unitary = self.claims.iter().position(|(c, _)| {
                                    matches!(c, Claim::Property { target, property: Property::Unitary } if *target == family)
                                })?;
                                Some(Basis::Rule {
                                    rule: format!(
                                        "the average of the unitary representation `{}` over `{n}` is a Hermitian projector",
                                        self.defs[family].head()
                                    ),
                                    premises: vec![premise, unitary],
                                })
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                },
                // Σ_{k ∈ N} T^k with T^h = |h⟩⟨h|.
                Expr::Sum { binders, body } => {
                    match (binders.as_slice(), body.as_ref()) {
                        (
                            [Binder::Element { var, .. }],
                            Expr::Ref {
                                base,
                                sup: Some(Sup::Arg(GroupTerm::Var(arg))),
                                ..
                            },
                        ) if arg == var => {
                            let family =
                                &self.defs[self.find(base, &Some(Sup::Arg(GroupTerm::One)))?];
                            let DefSup::Param(p) = &family.sup else {
                                return None;
                            };
                            let diagonal = matches!(
                                &family.body,
                                Expr::KetBra(GroupTerm::Var(a), GroupTerm::Var(b)) if a == p && b == p
                            );
                            diagonal.then(|| Basis::Rule {
                            rule: format!("a sum of the orthogonal projectors `{}` over distinct elements", family.head()),
                            premises: Vec::new(),
                        })
                        }
                        _ => None,
                    }
                }
                _ => None,
            }
        };
        single(&def.body).unwrap_or(Basis::InstancesOnly)
    }

    /// Every assignment of the declared subgroups on a group.
    fn assignments(&self, group: &FinGroup) -> Vec<Assignment> {
        let all = group.subgroups();
        let mut out: Vec<Assignment> = vec![Vec::new()];
        for name in &self.names.subgroups {
            out = out
                .into_iter()
                .flat_map(|prefix| {
                    all.iter().map(move |s| {
                        let mut next = prefix.clone();
                        next.push((name.clone(), s.clone()));
                        next
                    })
                })
                .collect();
        }
        out
    }

    /// The assignments a theorem has to be checked on: every subgroup for a parameter
    /// its statement mentions, a single one for a parameter it does not depend on.
    fn assignments_for(&self, theorem: &OpTheorem, group: &FinGroup) -> Vec<Assignment> {
        let mut mentioned = Vec::new();
        self.subgroups_in(&theorem.lhs, &mut mentioned);
        if let Some(rhs) = &theorem.rhs {
            self.subgroups_in(rhs, &mut mentioned);
        }
        let mut seen: Vec<Assignment> = Vec::new();
        for assignment in self.assignments(group) {
            let same = |other: &Assignment| {
                assignment
                    .iter()
                    .zip(other)
                    .all(|((name, a), (_, b))| !mentioned.contains(name) || a == b)
            };
            if !seen.iter().any(same) {
                seen.push(assignment);
            }
        }
        seen
    }

    fn describe(group: &str, assignment: &[(String, Vec<u32>)]) -> String {
        let mut out = group.to_string();
        for (name, elements) in assignment {
            out.push_str(&format!(", {name} = {}", subgroup_name(elements)));
        }
        out
    }

    /// Check one local claim on one instance. `Ok(true)` if the check looked at a
    /// subgroup parameter, so that other choices of it need their own check.
    fn check_local(
        &self,
        claim: &Claim,
        inst: &Instance<'_>,
        done: &mut BTreeSet<(String, String)>,
    ) -> Result<bool, String> {
        let g = inst.group;
        inst.used_subgroup.set(false);
        match claim {
            Claim::Property { target, property } => {
                let def = &self.defs[*target];
                for cell in inst.cells_of(def) {
                    for arg in inst.arguments(def) {
                        let op = inst.apply(*target, cell, arg, &Env::default())?;
                        let holds = match property {
                            Property::Unitary => op.is_unitary(g),
                            Property::Projector => op.is_projector(g) && op.is_hermitian(g),
                            Property::Hermitian => op.is_hermitian(g),
                        };
                        if !holds {
                            return Err(format!(
                                "`{}` is not {} (at {cell:?}{})",
                                def.head(),
                                match property {
                                    Property::Unitary => "unitary",
                                    Property::Projector => "a projector",
                                    Property::Hermitian => "hermitian",
                                },
                                arg.map_or(String::new(), |x| format!(", group element {x}"))
                            ));
                        }
                    }
                }
            }
            Claim::Representation { target } => {
                let def = &self.defs[*target];
                for cell in inst.cells_of(def) {
                    let ops: Vec<QuditOp> = (0..g.order)
                        .map(|x| inst.apply(*target, cell, Some(x), &Env::default()))
                        .collect::<Result<_, _>>()?;
                    if ops[0] != QuditOp::identity(inst.n) {
                        return Err(format!(
                            "`{}` at the identity is not the identity operator",
                            def.head()
                        ));
                    }
                    for x in 0..g.order {
                        for y in 0..g.order {
                            if ops[x as usize].mul(g, &ops[y as usize])
                                != ops[g.multiply(x, y) as usize]
                            {
                                return Err(format!(
                                    "`{}` is not multiplicative: elements {x} and {y} at {cell:?}",
                                    def.head()
                                ));
                            }
                        }
                    }
                }
            }
            Claim::TermsCommute { hamiltonian } => {
                let mut terms = Vec::new();
                inst.terms(
                    &self.defs[*hamiltonian].body,
                    false,
                    &mut Env::default(),
                    &mut terms,
                )?;
                let mut any_dependent = false;
                for (i, a) in terms.iter().enumerate() {
                    any_dependent |= a.depends_on_subgroup;
                    for b in &terms[i + 1..] {
                        if !overlap(&a.op, &b.op) {
                            continue;
                        }
                        let independent = !a.depends_on_subgroup && !b.depends_on_subgroup;
                        let key = (a.label.clone(), b.label.clone());
                        if independent && done.contains(&key) {
                            continue;
                        }
                        if !a.op.commutes_with(g, &b.op) {
                            return Err(format!("{} and {} do not commute", a.label, b.label));
                        }
                        if independent {
                            done.insert(key);
                        }
                    }
                }
                inst.used_subgroup.set(any_dependent);
            }
            Claim::Condenses { .. } | Claim::CylinderDimension { .. } => {
                unreachable!("not a local claim")
            }
        }
        Ok(inst.used_subgroup.get())
    }

    /// The subgroup the microscopic boundary terms realize: the elements the edge terms
    /// allow, and the gauge transformations the vertex terms contain.
    fn microscopic_boundary(&self, inst: &Instance<'_>) -> Result<Vec<u32>, String> {
        let g = inst.group;
        let hamiltonian = self
            .defs
            .iter()
            .position(|d| d.base == "H" && d.cell.is_none())
            .ok_or("the program defines no Hamiltonian `H`")?;
        let family = self
            .claims
            .iter()
            .find_map(|(c, _)| match c {
                Claim::Representation { target } => Some(*target),
                _ => None,
            })
            .ok_or("no family is claimed to be a representation of the group, so the gauge transformations are not identified")?;
        let mut terms = Vec::new();
        inst.terms(
            &self.defs[hamiltonian].body,
            false,
            &mut Env::default(),
            &mut terms,
        )?;
        let minus_one = Cyclotomic::from_rational(inst.n, Rational::from_i64(-1));
        let mut net_by_cell: std::collections::BTreeMap<Cell, QuditOp> =
            std::collections::BTreeMap::new();
        for t in &terms {
            let Some(cell) = t.cell else { continue };
            if !inst.on_boundary(cell) {
                continue;
            }
            let signed = if t.negative {
                t.op.scale(&minus_one)
            } else {
                t.op.clone()
            };
            net_by_cell
                .entry(cell)
                .and_modify(|acc| *acc = acc.add(g, &signed))
                .or_insert(signed);
        }
        net_by_cell.retain(|_, op| !op.is_zero());
        let (vertex_cell, vertex_op) = net_by_cell
            .iter()
            .find(|(c, _)| matches!(c, Cell::Vertex(_)))
            .ok_or("the Hamiltonian has no nonzero vertex term on the boundary")?;
        let (&Cell::Edge(e), edge_op) = net_by_cell
            .iter()
            .find(|(c, _)| matches!(c, Cell::Edge(_)))
            .ok_or("the Hamiltonian has no nonzero edge term on the boundary")?
        else {
            unreachable!("filtered")
        };
        let allowed: Vec<u32> = (0..g.order)
            .filter(|k| !edge_op.mul(g, &QuditOp::delta(inst.n, e, *k)).is_zero())
            .collect();
        let mut gauged = Vec::new();
        for x in 0..g.order {
            let transformation =
                inst.apply(family, Some(*vertex_cell), Some(x), &Env::default())?;
            if transformation.mul(g, vertex_op) == *vertex_op {
                gauged.push(x);
            }
        }
        if allowed != gauged {
            return Err(format!(
                "the boundary edge terms allow the elements {allowed:?}, but the boundary vertex terms contain the gauge transformations {gauged:?}: the two do not describe one subgroup"
            ));
        }
        Ok(gauged)
    }

    /// Run every instance check and record the outcome on the claims.
    pub fn verify(&mut self) {
        let bases: Vec<Basis> = self.claims.iter().map(|(c, _)| self.rule_for(c)).collect();
        for ((_, report), basis) in self.claims.iter_mut().zip(bases) {
            report.basis = basis;
        }
        if self.claims.is_empty() || self.instances.is_empty() {
            return;
        }
        let window = GaugeLattice::cylinder(WINDOW.0, WINDOW.1);
        let smallest = GaugeLattice::cylinder(1, 1);
        let mut outcomes: Vec<(Vec<String>, Option<String>)> =
            vec![(Vec::new(), None); self.claims.len()];
        for name in self.instances.clone() {
            let Some(group) = library::instance(&name) else {
                continue;
            };
            let n = group.exponent();
            let assignments = self.assignments(&group);
            let mut double: Option<Result<QuantumDouble, String>> = None;
            let multiplicities = |double: &mut Option<Result<QuantumDouble, String>>,
                                  subgroup: &[u32]|
             -> Result<Vec<u32>, String> {
                let d = double.get_or_insert_with(|| QuantumDouble::new(group.clone()));
                let d = d.as_ref().map_err(Clone::clone)?;
                d.multiplicities(subgroup, &Cocycle::trivial(subgroup.len() as u32))
            };
            for (index, (claim, _)) in self.claims.iter().enumerate() {
                if outcomes[index].1.is_some() {
                    continue;
                }
                let mut done = BTreeSet::new();
                let mut result: Result<(), String> = Ok(());
                let mut independent = false;
                for assignment in &assignments {
                    let label = Self::describe(&name, assignment);
                    let inst = Instance {
                        program: self,
                        group: &group,
                        n,
                        lattice: &window,
                        components: vec![Some(assignment.clone()), None],
                        used_subgroup: Flag::new(false),
                    };
                    let step: Result<(), String> = match claim {
                        Claim::Property { .. }
                        | Claim::Representation { .. }
                        | Claim::TermsCommute { .. } => {
                            if independent {
                                Ok(())
                            } else {
                                self.check_local(claim, &inst, &mut done)
                                    .map(|dependent| independent = !dependent)
                            }
                        }
                        Claim::Condenses { subgroup } => (|| {
                            let declared = assignment
                                .iter()
                                .find(|(n, _)| n == subgroup)
                                .map(|(_, e)| e.clone())
                                .ok_or_else(|| {
                                    format!("`{subgroup}` is not a declared subgroup")
                                })?;
                            let wanted = multiplicities(&mut double, &declared)?;
                            let d = double
                                .as_ref()
                                .expect("computed")
                                .as_ref()
                                .map_err(Clone::clone)?;
                            // E0372: 𝒜 must be a Lagrangian algebra object of the fusion ring
                            // (unit once, self-dual, A ⊂ A ⊗ A, dim A = |G|), have trivial
                            // twists and be S-invariant, and be one of the enumerated ones.
                            let ring = weyl_rep::FusionRing::quantum_double(d)?;
                            ring.check_lagrangian(&ring.object(&wanted))
                                .map_err(|e| format!("E0372:{e}"))?;
                            d.check_modular_invariant(&wanted)
                                .map_err(|e| format!("E0372:{e}"))?;
                            let enumerated = d.lagrangian_algebras()?;
                            if !enumerated.iter().any(|a| a.multiplicities == wanted) {
                                return Err(format!(
                                    "E0372:𝒜({subgroup}) is not among the {} Lagrangian algebras built from (H, ω)",
                                    enumerated.len()
                                ));
                            }
                            // E0373: the microscopic terms must realize it.
                            let realized = self
                                .microscopic_boundary(&inst)
                                .map_err(|e| format!("E0373:{e}"))?;
                            let found = multiplicities(&mut double, &realized)?;
                            if found != wanted {
                                return Err(format!(
                                    "E0373:the boundary terms realize the subgroup {}, whose algebra has multiplicities {found:?}; the declared 𝒜({subgroup}) has {wanted:?}",
                                    subgroup_name(&realized)
                                ));
                            }
                            Ok(())
                        })(),
                        Claim::CylinderDimension { hamiltonian } => (|| {
                            let Some((first, _)) = assignment.first() else {
                                return Err(
                                    "the boundaries of the cylinder need a declared subgroup"
                                        .to_string(),
                                );
                            };
                            let k = &assignment[0].1;
                            for other in group.subgroups() {
                                let mut top = assignment.clone();
                                top[0] = (first.clone(), other.clone());
                                let cylinder = Instance {
                                    program: self,
                                    group: &group,
                                    n,
                                    lattice: &smallest,
                                    components: vec![Some(assignment.clone()), Some(top)],
                                    used_subgroup: Flag::new(false),
                                };
                                let mut terms = Vec::new();
                                cylinder.terms(
                                    &self.defs[*hamiltonian].body,
                                    false,
                                    &mut Env::default(),
                                    &mut terms,
                                )?;
                                let mut product = QuditOp::identity(n);
                                for (i, term) in terms.iter().enumerate() {
                                    if !term.negative || !term.op.is_projector(&group) {
                                        return Err(format!(
                                            "the ground space is computed for H = −Σ of commuting projectors, and {} is not such a term",
                                            term.label
                                        ));
                                    }
                                    if terms[i + 1..]
                                        .iter()
                                        .any(|t| !term.op.commutes_with(&group, &t.op))
                                    {
                                        return Err(format!(
                                            "{} does not commute with the other terms on the cylinder",
                                            term.label
                                        ));
                                    }
                                    product = product.mul(&group, &term.op);
                                }
                                let sites: Vec<u32> = (0..smallest.edges.len() as u32).collect();
                                let trace = product.trace(&group, &sites);
                                let dimension = trace
                                    .as_rational()
                                    .filter(Rational::is_integer)
                                    .ok_or_else(|| format!("the trace of the ground-space projector is {trace}, not an integer"))?
                                    .to_string();
                                let (a, b) = (
                                    multiplicities(&mut double, k)?,
                                    multiplicities(&mut double, &other)?,
                                );
                                let predicted: u64 = a
                                    .iter()
                                    .zip(&b)
                                    .map(|(x, y)| u64::from(*x) * u64::from(*y))
                                    .sum();
                                // A second count that does not use the operators: gauge
                                // orbits of flat configurations.
                                let orbits = smallest
                                    .ground_state_degeneracy(&group, &[k.clone(), other.clone()]);
                                if dimension != predicted.to_string() || orbits as u64 != predicted
                                {
                                    return Err(format!(
                                        "with boundaries {} and {}: the operators give dimension {dimension}, the gauge orbits {orbits}, and Σ_a n_a n_a′ = {predicted}",
                                        subgroup_name(k),
                                        subgroup_name(&other)
                                    ));
                                }
                            }
                            Ok(())
                        })(),
                    };
                    if let Err(reason) = step {
                        result = Err(format!("on {label}: {reason}"));
                        break;
                    }
                }
                match result {
                    Ok(()) => outcomes[index].0.push(format!(
                        "{name}{}",
                        if assignments.len() > 1 && !independent {
                            format!(" (all {} choices of the subgroup)", assignments.len())
                        } else {
                            String::new()
                        }
                    )),
                    Err(reason) => outcomes[index].1 = Some(reason),
                }
            }
        }
        for ((_, report), (verified, failure)) in self.claims.iter_mut().zip(outcomes) {
            report.verified = verified;
            if let Some(reason) = failure {
                let (code, message) = match reason.split_once("E0372:") {
                    Some((head, tail)) => (DiagCode::E0372, format!("{head}{tail}")),
                    None => match reason.split_once("E0373:") {
                        Some((head, tail)) => (DiagCode::E0373, format!("{head}{tail}")),
                        None => (DiagCode::E0303, reason.clone()),
                    },
                };
                self.diagnostics.push(
                    Diagnostic::error(code, format!("claim `{}` fails {message}", report.text))
                        .with_primary_label(report.span, "this claim"),
                );
                report.failure = Some(message);
            }
        }
    }

    /// The free cells and group elements of a theorem's statement.
    fn free_of(&self, theorem: &OpTheorem) -> (Vec<(String, CellKind, bool)>, Vec<String>) {
        let mut cells: Vec<(String, CellKind, bool)> = Vec::new();
        let mut elems: Vec<String> = Vec::new();
        self.free(&theorem.lhs, &mut cells, &mut elems);
        if let Some(rhs) = &theorem.rhs {
            self.free(rhs, &mut cells, &mut elems);
        }
        (cells, elems)
    }

    /// The statement of a theorem on every assignment of its free cells and elements.
    fn cases(
        &self,
        theorem: &OpTheorem,
        inst: &Instance<'_>,
        assignment: &[(String, Vec<u32>)],
    ) -> Result<Vec<OpCase>, String> {
        let (cells, elems) = self.free_of(theorem);
        let domains: Vec<Vec<Cell>> = cells
            .iter()
            .map(|(_, kind, boundary)| inst.cells(*kind, boundary.then_some(true)))
            .collect();
        let sizes: Vec<usize> = domains
            .iter()
            .map(Vec::len)
            .chain(elems.iter().map(|_| inst.group.order as usize))
            .collect();
        let mut out = Vec::new();
        if sizes.contains(&0) {
            return Ok(out);
        }
        let mut choice = vec![0usize; sizes.len()];
        'all: loop {
            let mut env = Env::default();
            for (i, (var, _, _)) in cells.iter().enumerate() {
                env.cells.push((var.clone(), domains[i][choice[i]]));
            }
            for (i, var) in elems.iter().enumerate() {
                env.elems
                    .push((var.clone(), choice[cells.len() + i] as u32));
            }
            let lhs = inst.eval(&theorem.lhs, &mut env)?;
            let holds = match &theorem.rhs {
                None => lhs.is_zero(),
                Some(rhs) => lhs == inst.eval(rhs, &mut env)?,
            };
            out.push(OpCase {
                assignment: assignment.to_vec(),
                cells: env.cells.clone(),
                elems: env.elems.clone(),
                holds,
            });
            for (i, c) in choice.iter_mut().enumerate() {
                *c += 1;
                if *c < sizes[i] {
                    continue 'all;
                }
                *c = 0;
            }
            break;
        }
        Ok(out)
    }

    /// Search the instances of an operator theorem for a counterexample.
    pub fn falsify(&self, theorem: &OpTheorem) -> Result<Option<String>, String> {
        let window = GaugeLattice::cylinder(WINDOW.0, WINDOW.1);
        for name in &theorem.falsify {
            let group = library::instance(name)
                .ok_or_else(|| format!("`{name}` is not a known finite group"))?;
            let n = group.exponent();
            for assignment in self.assignments_for(theorem, &group) {
                let inst = Instance {
                    program: self,
                    group: &group,
                    n,
                    lattice: &window,
                    components: vec![Some(assignment.clone()), None],
                    used_subgroup: Flag::new(false),
                };
                if let Some(case) = self
                    .cases(theorem, &inst, &assignment)?
                    .into_iter()
                    .find(|c| !c.holds)
                {
                    return Ok(Some(format!(
                        "{} with {}",
                        Self::describe(name, &assignment),
                        case.describe()
                    )));
                }
            }
        }
        Ok(None)
    }

    /// The free cell indices (with whether a boundary-only family uses them) and free
    /// group elements of an expression.
    fn free(
        &self,
        expr: &Expr,
        cells: &mut Vec<(String, CellKind, bool)>,
        elems: &mut Vec<String>,
    ) {
        fn vars(t: &GroupTerm, out: &mut Vec<String>) {
            match t {
                GroupTerm::Var(v) => {
                    if !out.contains(v) {
                        out.push(v.clone());
                    }
                }
                GroupTerm::One => {}
                GroupTerm::Mul(a, b) => {
                    vars(a, out);
                    vars(b, out);
                }
                GroupTerm::Inv(a) => vars(a, out),
            }
        }
        match expr {
            Expr::Ref { base, sup, sub } => {
                if let Some(Sup::Arg(t)) = sup {
                    vars(t, elems);
                }
                let Some(def) = self.find(base, sup).map(|i| &self.defs[i]) else {
                    return;
                };
                if let Some(var) = sub {
                    let kind = def.cell.as_ref().map_or(CellKind::Edge, |(_, k)| *k);
                    match cells.iter_mut().find(|(v, _, _)| v == var) {
                        Some(entry) => entry.2 |= def.boundary_only,
                        None => cells.push((var.clone(), kind, def.boundary_only)),
                    }
                }
            }
            Expr::Mul(items) => items.iter().for_each(|e| self.free(e, cells, elems)),
            Expr::Add(items) => items.iter().for_each(|(_, e)| self.free(e, cells, elems)),
            Expr::Commutator(a, b) => {
                self.free(a, cells, elems);
                self.free(b, cells, elems);
            }
            // Closed forms inside a theorem statement bind their own variables.
            Expr::Sum { .. }
            | Expr::Prod { .. }
            | Expr::Num(_)
            | Expr::InvCard(_)
            | Expr::KetBra(..)
            | Expr::Holonomy(_) => {}
        }
    }
}

// ---------------------------------------------------------------------------------------
// Reading the program
// ---------------------------------------------------------------------------------------

fn squash(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn strip_comment(text: &str) -> String {
    text.lines()
        .map(|l| l.split("--").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Whether a `theorem` statement is about lattice operators of this program: its
/// quantifier lists declared names without kinds (`for all G, K : …`).
pub fn inherited_quantifier(
    text: &str,
    declared: &[String],
) -> Option<(Option<String>, Vec<String>, String)> {
    let body = squash(&strip_comment(text));
    let body = body.strip_prefix("theorem")?.trim();
    let (name, rest) = match body.split_once("for all ") {
        Some((head, rest)) => {
            let head = head.trim().trim_end_matches(':').trim();
            ((!head.is_empty()).then(|| head.to_string()), rest)
        }
        None => return None,
    };
    let (names, statement) = rest.split_once(':')?;
    let names: Vec<String> = names.split(',').map(|n| n.trim().to_string()).collect();
    if names.is_empty() || names.iter().any(|n| !declared.contains(n)) {
        return None;
    }
    // `for all G : finite group, …` gives the kinds itself.
    let statement = statement.trim();
    if ["finite group", "subgroup of ", "2-cocycle"]
        .iter()
        .any(|kind| statement.starts_with(kind))
    {
        return None;
    }
    Some((name, names, statement.trim().to_string()))
}

/// Read the lattice model of a program whose group is a parameter.
pub fn analyze(
    root: &SyntaxNode,
    file: FileId,
    groups: &[String],
    subgroups: &[(String, String)],
) -> GaugeProgram {
    let mut program = GaugeProgram::default();
    let Some(group) = groups.first() else {
        return program;
    };
    program.names.group = group.clone();
    program.names.subgroups = subgroups
        .iter()
        .filter(|(_, of)| of == group)
        .map(|(n, _)| n.clone())
        .collect();
    let error = |code: DiagCode, span: Span, message: String| {
        Diagnostic::error(code, message).with_primary_label(span, "here")
    };
    let statements = root.children();

    // Declarations.
    let mut unknown_kinds: Vec<(Span, String, String)> = Vec::new();
    for stmt in &statements {
        if stmt.kind() != SyntaxKind::GivenStmt {
            continue;
        }
        let span = stmt.span(file);
        let text = squash(&strip_comment(&stmt.trimmed_text()));
        let Some(rest) = text.strip_prefix("given ") else {
            continue;
        };
        // `given Λ : oriented square lattice on a half-plane, ∂Λ : boundary of Λ at y = 0`
        for part in rest.split(", ") {
            let Some((name, kind)) = part.split_once(" : ") else {
                continue;
            };
            let (name, kind) = (name.trim(), kind.trim());
            if kind.contains("lattice") {
                if !kind.split_whitespace().any(|w| w == "oriented") {
                    program.diagnostics.push(
                        error(
                            DiagCode::E0370,
                            span,
                            format!("the lattice `{name}` carries `Qudit<{group}>` on its edges and needs an orientation"),
                        )
                        .with_help(format!("write `given {name} : oriented square lattice …`"))
                        .with_note("for a non-abelian group, reversing an edge inverts its label"),
                    );
                }
                program.names.lattice = Some(name.to_string());
            } else if let Some(of) = kind.strip_prefix("boundary of ") {
                let lattice = of.split_whitespace().next().unwrap_or("");
                if program.names.lattice.as_deref() != Some(lattice) {
                    program.diagnostics.push(error(
                        DiagCode::E0101,
                        span,
                        format!("`{lattice}` is not a declared lattice"),
                    ));
                }
                program.names.boundary = Some(name.to_string());
            } else if let Some(algebra) = kind.strip_prefix("basis of ") {
                // `|g⟩ : basis of ℂ[G] on edges(Λ) for g ∈ G`
                let declared = algebra
                    .split_once('[')
                    .and_then(|(_, r)| r.split_once(']'))
                    .map(|(g, _)| g.trim());
                if declared != Some(group.as_str()) {
                    program.diagnostics.push(
                        error(
                            DiagCode::E0370,
                            span,
                            format!(
                                "`{}` in the edge space is not a declared finite group",
                                declared.unwrap_or(algebra)
                            ),
                        )
                        .with_help(format!(
                            "write `given {} : finite group`",
                            declared.unwrap_or("G")
                        )),
                    );
                }
                program.has_dof = true;
            } else if let Some(space) = kind.strip_prefix("Qudit<") {
                let declared = space.split('>').next().unwrap_or("").trim();
                if declared != group {
                    program.diagnostics.push(
                        error(
                            DiagCode::E0370,
                            span,
                            format!(
                                "`{declared}` in `Qudit<{declared}>` is not a declared finite group"
                            ),
                        )
                        .with_help(format!("write `given {declared} : finite group`")),
                    );
                }
                program.has_dof = true;
            } else if let Some(order) = kind.strip_prefix("topological order ") {
                let of = order
                    .trim()
                    .strip_prefix("D(")
                    .and_then(|g| g.strip_suffix(')'))
                    .map(str::trim);
                match of {
                    Some(g) if g == group => program.topo = Some((name.to_string(), g.to_string())),
                    _ => program.diagnostics.push(error(
                        DiagCode::E0101,
                        span,
                        format!(
                            "`{}` is not the quantum double `D({group})` of the declared group",
                            order.trim()
                        ),
                    )),
                }
            } else if kind != "finite group"
                && !kind.starts_with("subgroup of ")
                && !kind.starts_with("unknown coefficients of ")
            {
                unknown_kinds.push((span, name.to_string(), kind.to_string()));
            }
        }
    }

    // Definitions, in order: a definition may use the ones before it.
    for stmt in &statements {
        if stmt.kind() != SyntaxKind::DefineStmt {
            continue;
        }
        let span = stmt.span(file);
        let text = squash(&strip_comment(&stmt.trimmed_text()));
        let Some(rest) = text.strip_prefix("define ") else {
            continue;
        };
        let Some((head, body)) = rest.split_once('≔').or_else(|| rest.split_once(":=")) else {
            program.diagnostics.push(error(
                DiagCode::E0002,
                span,
                "expected `define NAME ≔ operator`".to_string(),
            ));
            continue;
        };
        // `… for v ∈ vertices(∂Λ)`
        let (body, restriction) = match body.rsplit_once(" for ") {
            Some((b, r)) if r.contains('∈') => (b, Some(r.trim())),
            _ => (body, None),
        };
        let parsed = (|| -> Result<Def, String> {
            let head_expr = parse_all(&tokenize(head)?, &program.names, |p| p.reference())?;
            let Expr::Ref { base, sup, sub } = head_expr else {
                unreachable!("a reference")
            };
            let sup = match sup {
                None => DefSup::None,
                Some(Sup::Label(l)) => DefSup::Label(l),
                Some(Sup::Arg(GroupTerm::Var(p))) => DefSup::Param(p),
                Some(Sup::Arg(_)) => {
                    return Err("the superscript of a definition is a name".to_string());
                }
            };
            let body = parse_expr(body, &program.names)?;
            let mut boundary_only = false;
            let mut cell = None;
            if let Some(restriction) = restriction {
                let (var, set) = restriction
                    .split_once('∈')
                    .ok_or("expected `for v ∈ vertices(∂Λ)`")?;
                let (var, set) = (var.trim(), set.trim());
                if sub.as_deref() != Some(var) {
                    return Err(format!(
                        "`for {var} ∈ …` restricts an index the definition does not have"
                    ));
                }
                let (kind, of) = set.split_once('(').and_then(|(k, r)| Some((k.trim(), r.strip_suffix(')')?.trim()))).ok_or_else(
                    || format!("`{set}` is not a set of cells: write `vertices(…)`, `edges(…)` or `plaquettes(…)`"),
                )?;
                let kind = match kind {
                    "vertices" => CellKind::Vertex,
                    "edges" => CellKind::Edge,
                    "plaquettes" => CellKind::Plaquette,
                    other => return Err(format!("`{other}` is not a kind of cell")),
                };
                if program.names.boundary.as_deref() == Some(of) {
                    boundary_only = true;
                } else if program.names.lattice.as_deref() != Some(of) {
                    return Err(format!("`{of}` is not a declared lattice or boundary"));
                }
                cell = Some((var.to_string(), kind));
            } else if let Some(var) = &sub {
                let kind = program.cell_kind(var, &body).ok_or_else(|| {
                    format!(
                        "cannot tell what kind of cell `{var}` is; add `for {var} ∈ vertices(…)`"
                    )
                })?;
                cell = Some((var.clone(), kind));
            }
            let def = Def {
                base,
                sup,
                cell,
                boundary_only,
                body,
                span,
            };
            let mut elems: Vec<String> = match &def.sup {
                DefSup::Param(p) => vec![p.clone()],
                _ => Vec::new(),
            };
            let mut cells: Vec<(String, CellKind)> = def.cell.iter().cloned().collect();
            // A definition without a cell index may be a single-edge operator.
            program.resolve(&def.body, &mut elems, &mut cells, def.cell.is_none())?;
            Ok(def)
        })();
        match parsed {
            Ok(def) => {
                if program.defs.iter().any(|d| {
                    d.base == def.base
                        && (d.sup == def.sup
                            || matches!((&d.sup, &def.sup), (DefSup::Param(_), DefSup::Param(_))))
                }) {
                    program.diagnostics.push(error(
                        DiagCode::E0101,
                        span,
                        format!("`{}` is defined twice", def.head()),
                    ));
                } else {
                    program.defs.push(def);
                }
            }
            Err(reason) => program.diagnostics.push(error(
                DiagCode::E0101,
                span,
                format!("in `define {}`: {reason}", head.trim()),
            )),
        }
    }
    if !program.defs.is_empty() && !program.has_dof {
        program.diagnostics.push(
            Diagnostic::error(
                DiagCode::E0370,
                format!("the operators act on `Qudit<{group}>`, but no edge space is declared"),
            )
            .with_primary_label(program.defs[0].span, "first operator")
            .with_help(format!(
                "write `given |g⟩ : basis of ℂ[{group}] on edges(Λ) for g ∈ {group}`"
            )),
        );
    }

    // A program with a lattice model over a group parameter is read by this module
    // alone, so everything in it has to be understood here.
    program.active = program.has_dof || program.names.lattice.is_some() || !program.defs.is_empty();
    if program.active {
        for (span, name, kind) in unknown_kinds {
            program.diagnostics.push(error(
                DiagCode::E0101,
                span,
                format!("`{name} : {kind}` is not a kind a model over the group parameter `{group}` uses"),
            ));
        }
        for stmt in &statements {
            let what = match stmt.kind() {
                SyntaxKind::ExpandStmt => "expand",
                SyntaxKind::EstimateStmt => "estimate",
                SyntaxKind::CompareStmt => "compare",
                SyntaxKind::RequireStmt => "require",
                _ => continue,
            };
            program.diagnostics.push(error(
                DiagCode::E0002,
                stmt.span(file),
                format!("`{what}` is not available in a model over the group parameter `{group}`"),
            ));
        }
    }

    // Claims and checks.
    for stmt in &statements {
        let span = stmt.span(file);
        let text = squash(&strip_comment(&stmt.trimmed_text()));
        match stmt.kind() {
            SyntaxKind::ClaimStmt if program.active => {
                let Some(rest) = text.strip_prefix("claim ") else {
                    continue;
                };
                for part in rest.split(" and ") {
                    let part = part.trim().trim_end_matches(',').trim();
                    if part.is_empty() {
                        continue;
                    }
                    match program.parse_claim(part) {
                        Ok(claims) => {
                            for claim in claims {
                                // A claim about several operators is one claim for each.
                                let text = match &claim {
                                    Claim::Property { target, property } => format!(
                                        "{} : {}",
                                        program.defs[*target].head(),
                                        match property {
                                            Property::Unitary => "unitary",
                                            Property::Projector => "projector",
                                            Property::Hermitian => "hermitian",
                                        }
                                    ),
                                    _ => part.to_string(),
                                };
                                program.claims.push((
                                    claim,
                                    ClaimReport {
                                        text,
                                        basis: Basis::InstancesOnly,
                                        verified: Vec::new(),
                                        failure: None,
                                        span,
                                    },
                                ));
                            }
                        }
                        Err((code, reason)) => program.diagnostics.push(error(
                            code,
                            span,
                            format!("in claim `{part}`: {reason}"),
                        )),
                    }
                }
            }
            SyntaxKind::CheckStmt if program.active => {
                let Some(rest) = text.strip_prefix("check ") else {
                    continue;
                };
                let Some(spec) = rest.strip_prefix("all claims for ") else {
                    program.diagnostics.push(error(
                        DiagCode::E0002,
                        span,
                        "in a model over a group parameter, write `check all claims for G = S₃`"
                            .to_string(),
                    ));
                    continue;
                };
                let mut found = false;
                for clause in spec.split(", ") {
                    let clause = clause.trim();
                    if let Some(name) = clause.strip_prefix(&format!("{group} = ")) {
                        program.instances.push(name.trim().to_string());
                        found = true;
                    } else if let Some(list) = clause.strip_prefix(&format!("{group} ∈ ")) {
                        let inside = list.trim().trim_start_matches('{').trim_end_matches('}');
                        program.instances.extend(
                            inside
                                .split(',')
                                .map(|n| n.trim().to_string())
                                .filter(|n| !n.is_empty()),
                        );
                        found = true;
                    } else if program
                        .names
                        .subgroups
                        .iter()
                        .any(|k| clause.starts_with(&format!("{k} ∈ subgroups(")))
                    {
                        // Every subgroup is checked; nothing to narrow.
                    } else if !clause.is_empty()
                        && !clause.starts_with('}')
                        && !clause.contains('}')
                    {
                        program.diagnostics.push(error(
                            DiagCode::E0002,
                            span,
                            format!("`{clause}` does not name an instance"),
                        ));
                    }
                }
                if !found {
                    program.diagnostics.push(error(
                        DiagCode::E0002,
                        span,
                        format!("the check names no instance of `{group}`"),
                    ));
                }
                if let Some(bad) = program
                    .instances
                    .iter()
                    .find(|n| library::instance(n).is_none())
                {
                    program.diagnostics.push(error(
                        DiagCode::E0002,
                        span,
                        format!("`{bad}` is not a known finite group"),
                    ));
                    program.instances.retain(|n| library::instance(n).is_some());
                }
            }
            SyntaxKind::TheoremStmt if program.active => {
                let mut declared = vec![group.clone()];
                declared.extend(program.names.subgroups.iter().cloned());
                let raw = strip_comment(&stmt.trimmed_text());
                let Some((name, _, _)) = inherited_quantifier(&raw, &declared) else {
                    continue;
                };
                // The statement runs to the `falsify` clause.
                let body = squash(&raw);
                let statement = body.split_once(':').map_or("", |(_, r)| r);
                let statement = match name {
                    // `theorem name: for all G, K : statement`
                    Some(_) => statement.split_once(':').map_or("", |(_, r)| r),
                    None => statement,
                };
                let (statement, falsify) = match statement.split_once(" falsify on ") {
                    Some((s, f)) => (s.trim(), Some(f.trim())),
                    None => (statement.trim(), None),
                };
                let Some((lhs, rhs)) = statement.rsplit_once('=') else {
                    continue;
                };
                let parsed = (|| -> Result<OpTheorem, String> {
                    let lhs = parse_expr(lhs, &program.names)?;
                    let rhs = match rhs.trim() {
                        "0" => None,
                        other => Some(parse_expr(other, &program.names)?),
                    };
                    let mut cells = Vec::new();
                    let mut elems = Vec::new();
                    program.free(&lhs, &mut cells, &mut elems);
                    if let Some(rhs) = &rhs {
                        program.free(rhs, &mut cells, &mut elems);
                    }
                    let mut scope: Vec<(String, CellKind)> =
                        cells.iter().map(|(v, k, _)| (v.clone(), *k)).collect();
                    program.resolve(&lhs, &mut elems.clone(), &mut scope, false)?;
                    if let Some(rhs) = &rhs {
                        program.resolve(rhs, &mut elems.clone(), &mut scope, false)?;
                    }
                    let falsify = match falsify {
                        None => Vec::new(),
                        Some(f) => {
                            let inside = f
                                .strip_prefix(&format!("{group} ∈ "))
                                .map(|l| l.trim().trim_start_matches('{').trim_end_matches('}'))
                                .ok_or_else(|| format!("expected `falsify on {group} ∈ {{…}}`"))?;
                            inside
                                .split(',')
                                .map(|n| n.trim().to_string())
                                .filter(|n| !n.is_empty())
                                .collect()
                        }
                    };
                    if let Some(bad) = falsify.iter().find(|n| library::instance(n).is_none()) {
                        return Err(format!("`{bad}` is not a known finite group"));
                    }
                    Ok(OpTheorem {
                        name: name
                            .clone()
                            .unwrap_or_else(|| format!("theorem_{}", program.theorems.len() + 1)),
                        lhs,
                        rhs,
                        falsify,
                        text: statement.to_string(),
                        span,
                    })
                })();
                // A statement that is not about lattice operators is left to the ribbon
                // theorem reader.
                if let Ok(theorem) = parsed {
                    program.theorems.push(theorem);
                }
            }
            _ => {}
        }
    }
    program.verify();
    program
}

impl GaugeProgram {
    fn family(&self, text: &str) -> Result<usize, (DiagCode, String)> {
        let expr = parse_all(
            &tokenize(text).map_err(|e| (DiagCode::E0002, e))?,
            &self.names,
            |p| p.reference(),
        )
        .map_err(|e| (DiagCode::E0002, e))?;
        let Expr::Ref { base, sup, .. } = &expr else {
            unreachable!("a reference")
        };
        self.find(base, sup)
            .ok_or_else(|| (DiagCode::E0101, format!("`{}` is not defined", text.trim())))
    }

    fn parse_claim(&self, part: &str) -> Result<Vec<Claim>, (DiagCode, String)> {
        let hamiltonian = |name: &str| -> Result<usize, (DiagCode, String)> {
            self.defs
                .iter()
                .position(|d| d.base == name && d.sup == DefSup::None && d.cell.is_none())
                .ok_or_else(|| {
                    (
                        DiagCode::E0101,
                        format!("`{name}` is not a defined Hamiltonian"),
                    )
                })
        };
        if let Some(rest) = part.strip_prefix("all terms of ") {
            let name = rest.strip_suffix(" commute").ok_or((
                DiagCode::E0002,
                "expected `all terms of H commute`".to_string(),
            ))?;
            return Ok(vec![Claim::TermsCommute {
                hamiltonian: hamiltonian(name.trim())?,
            }]);
        }
        if part.starts_with("dim ground space on a cylinder with boundaries ") {
            let (shape, formula) = part.split_once('=').ok_or((
                DiagCode::E0002,
                "expected `= Σ_a n_a(K) n_a(K′)`".to_string(),
            ))?;
            let names: Vec<&str> = shape
                .trim_start_matches("dim ground space on a cylinder with boundaries ")
                .split(',')
                .map(str::trim)
                .collect();
            let [a, b] = names.as_slice() else {
                return Err((DiagCode::E0002, "a cylinder has two boundaries".to_string()));
            };
            if !self.names.subgroups.iter().any(|k| k == a) {
                return Err((DiagCode::E0372, format!("`{a}` is not a declared subgroup")));
            }
            let expected = format!("Σ_a n_a({a}) n_a({b})");
            if squash(formula) != expected {
                return Err((
                    DiagCode::E0002,
                    format!(
                        "the dimension is compared with `{expected}`, the pairing of the two boundary algebras"
                    ),
                ));
            }
            return Ok(vec![Claim::CylinderDimension {
                hamiltonian: hamiltonian("H")?,
            }]);
        }
        if let Some((boundary, rest)) = part.split_once(" condenses ") {
            if self.names.boundary.as_deref() != Some(boundary.trim()) {
                return Err((
                    DiagCode::E0101,
                    format!("`{}` is not a declared boundary", boundary.trim()),
                ));
            }
            let (algebra, kind) = rest.split_once(':').ok_or((
                DiagCode::E0002,
                "expected `: Lagrangian algebra of 𝒞`".to_string(),
            ))?;
            let subgroup = algebra
                .trim()
                .strip_prefix("𝒜(")
                .and_then(|s| s.strip_suffix(')'))
                .ok_or((
                    DiagCode::E0002,
                    "the condensed algebra is written `𝒜(K)` for a subgroup `K`".to_string(),
                ))?
                .trim();
            if !self.names.subgroups.iter().any(|k| k == subgroup) {
                return Err((
                    DiagCode::E0372,
                    format!(
                        "`{subgroup}` is not a declared subgroup, so `𝒜({subgroup})` is not one of the algebras built from (H, ω)"
                    ),
                ));
            }
            let of = kind.trim().strip_prefix("Lagrangian algebra of ").ok_or((
                DiagCode::E0002,
                "expected `Lagrangian algebra of 𝒞`".to_string(),
            ))?;
            match &self.topo {
                Some((name, _)) if name == of.trim() => {}
                _ => {
                    return Err((
                        DiagCode::E0101,
                        format!("`{}` is not a declared topological order", of.trim()),
                    ));
                }
            }
            return Ok(vec![Claim::Condenses {
                subgroup: subgroup.to_string(),
            }]);
        }
        let (targets, kind) = part
            .rsplit_once(" : ")
            .ok_or((DiagCode::E0002, "expected `NAME : property`".to_string()))?;
        let kind = kind.trim();
        if let Some(of) = kind.strip_prefix("representation of ") {
            if of.trim() != self.names.group {
                return Err((
                    DiagCode::E0101,
                    format!("`{}` is not the declared group", of.trim()),
                ));
            }
            let (var, family) = targets.split_once('↦').ok_or((
                DiagCode::E0002,
                "expected `g ↦ A_v^g : representation of G`".to_string(),
            ))?;
            let target = self.family(family)?;
            match &self.defs[target].sup {
                DefSup::Param(_) => {}
                _ => {
                    return Err((
                        DiagCode::E0101,
                        format!("`{}` does not depend on `{}`", family.trim(), var.trim()),
                    ));
                }
            }
            return Ok(vec![Claim::Representation { target }]);
        }
        let property = match kind {
            "unitary" => Property::Unitary,
            "projector" => Property::Projector,
            "hermitian" => Property::Hermitian,
            other => {
                return Err((
                    DiagCode::E0002,
                    format!(
                        "`{other}` is not a property of operators (unitary, projector, hermitian)"
                    ),
                ));
            }
        };
        targets
            .split(',')
            .map(|t| {
                Ok(Claim::Property {
                    target: self.family(t)?,
                    property,
                })
            })
            .collect()
    }
}

/// One assignment of the free variables of an operator theorem, with the kernel's verdict.
#[derive(Debug, Clone)]
pub struct OpCase {
    pub assignment: Assignment,
    cells: Vec<(String, Cell)>,
    elems: Vec<(String, u32)>,
    pub holds: bool,
}

impl OpCase {
    fn describe(&self) -> String {
        self.cells
            .iter()
            .map(|(v, c)| format!("{v} = {c:?}"))
            .chain(self.elems.iter().map(|(v, x)| format!("{v} = element {x}")))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

// ---------------------------------------------------------------------------------------
// Translation to Lean
// ---------------------------------------------------------------------------------------

/// The Lean names an operator expression is written with.
struct LeanNames<'a> {
    group: &'a str,
    field: &'a str,
    lattice: &'a str,
    /// The type of an edge, for the matrix type.
    edges: &'a str,
    vertices: &'a str,
    plaquettes: &'a str,
    subgroup: &'a dyn Fn(&str) -> String,
}

#[derive(Clone, Default)]
struct LeanEnv {
    elems: Vec<(String, String)>,
    cells: Vec<(String, String)>,
    edge: Option<String>,
}

impl GaugeProgram {
    fn lean_group(
        &self,
        t: &GroupTerm,
        env: &LeanEnv,
        names: &LeanNames<'_>,
    ) -> Result<String, String> {
        Ok(match t {
            GroupTerm::One => format!("(1 : {})", names.group),
            GroupTerm::Var(v) => env
                .elems
                .iter()
                .rev()
                .find(|(n, _)| n == v)
                .ok_or_else(|| format!("`{v}` is not a group element in scope"))?
                .1
                .clone(),
            GroupTerm::Mul(a, b) => format!(
                "({} * {})",
                self.lean_group(a, env, names)?,
                self.lean_group(b, env, names)?
            ),
            GroupTerm::Inv(a) => format!("({})⁻¹", self.lean_group(a, env, names)?),
        })
    }

    /// The Lean term of an operator expression: a matrix indexed by configurations.
    /// Definitions are unfolded, and bound variables get fresh names.
    fn lean_expr(
        &self,
        expr: &Expr,
        env: &mut LeanEnv,
        names: &LeanNames<'_>,
        fresh: &mut u32,
    ) -> Result<String, String> {
        let matrix = format!(
            "Matrix ({e} → {g}) ({e} → {g}) {f}",
            e = names.edges,
            g = names.group,
            f = names.field
        );
        let card = |name: &str| {
            if name == self.names.group {
                format!("(Fintype.card {} : {})⁻¹", names.group, names.field)
            } else {
                format!(
                    "(Fintype.card {} : {})⁻¹",
                    (names.subgroup)(name),
                    names.field
                )
            }
        };
        let mut next = |prefix: &str| {
            *fresh += 1;
            format!("{prefix}{fresh}")
        };
        Ok(match expr {
            Expr::Num(k) => format!("(({k} : {}) • (1 : {matrix}))", names.field),
            Expr::InvCard(name) => format!("({} • (1 : {matrix}))", card(name)),
            Expr::KetBra(a, b) => {
                let edge = env
                    .edge
                    .clone()
                    .ok_or("a ket-bra is not applied to an edge")?;
                format!(
                    "Gauge.ketbra (R := {}) {edge} {} {}",
                    names.field,
                    self.lean_group(a, env, names)?,
                    self.lean_group(b, env, names)?
                )
            }
            Expr::Holonomy(p) => {
                let cell = env
                    .cells
                    .iter()
                    .rev()
                    .find(|(n, _)| n == p)
                    .ok_or_else(|| format!("`{p}` is not a plaquette in scope"))?;
                format!(
                    "Gauge.holProj (R := {}) (G := {}) {} {}",
                    names.field, names.group, names.lattice, cell.1
                )
            }
            Expr::Ref { base, sup, sub } => {
                let def = &self.defs[self
                    .find(base, sup)
                    .ok_or_else(|| format!("`{base}` is not defined"))?];
                let mut inner = LeanEnv::default();
                if let (DefSup::Param(p), Some(Sup::Arg(t))) = (&def.sup, sup) {
                    inner
                        .elems
                        .push((p.clone(), self.lean_group(t, env, names)?));
                }
                let cell = sub
                    .as_ref()
                    .map(|var| {
                        env.cells
                            .iter()
                            .rev()
                            .find(|(n, _)| n == var)
                            .map(|(_, lean)| lean.clone())
                            .ok_or_else(|| format!("`{var}` is not a cell in scope"))
                    })
                    .transpose()?;
                match (&def.cell, cell) {
                    (Some((var, _)), Some(c)) => inner.cells.push((var.clone(), c)),
                    (None, Some(c)) => inner.edge = Some(c),
                    (None, None) => inner.edge = env.edge.clone(),
                    (Some(_), None) => return Err(format!("`{}` needs a cell index", def.head())),
                }
                format!("({})", self.lean_expr(&def.body, &mut inner, names, fresh)?)
            }
            Expr::Sum { binders, body } => {
                let (n_elems, n_cells) = (env.elems.len(), env.cells.len());
                let mut open = String::new();
                let mut close: Vec<String> = Vec::new();
                for binder in binders {
                    match binder {
                        Binder::Element { var, domain } => {
                            let x = next("x");
                            if *domain == self.names.group {
                                open.push_str(&format!("(∑ {x} : {}, ", names.group));
                                close.push(")".to_string());
                            } else {
                                open.push_str(&format!(
                                    "(∑ {x} : {}, if {x} ∈ {} then ",
                                    names.group,
                                    (names.subgroup)(domain)
                                ));
                                close.push(" else 0)".to_string());
                            }
                            env.elems.push((var.clone(), x));
                        }
                        Binder::Cell { var, on_boundary } => {
                            let kind = self.cell_kind(var, body).ok_or_else(|| {
                                format!("cannot tell what kind of cell `{var}` is")
                            })?;
                            let (ty, set) = match kind {
                                CellKind::Vertex => (names.vertices, Some("bdyV")),
                                CellKind::Edge => (names.edges, Some("bdyE")),
                                CellKind::Plaquette => (names.plaquettes, None),
                            };
                            let c = next("c");
                            match (on_boundary, set) {
                                (None, _) => {
                                    open.push_str(&format!("(Gauge.sumAll fun {c} : {ty} => "))
                                }
                                (Some(on), Some(set)) => open.push_str(&format!(
                                    "(Gauge.{} {}.{set} fun {c} : {ty} => ",
                                    if *on { "sumOn" } else { "sumOff" },
                                    names.lattice
                                )),
                                (Some(_), None) => {
                                    return Err(
                                        "a plaquette is not on or off the boundary".to_string()
                                    );
                                }
                            }
                            close.push(")".to_string());
                            env.cells.push((var.clone(), c));
                        }
                    }
                }
                let inner = self.lean_expr(body, env, names, fresh);
                env.elems.truncate(n_elems);
                env.cells.truncate(n_cells);
                format!(
                    "{open}{}{}",
                    inner?,
                    close.iter().rev().map(String::as_str).collect::<String>()
                )
            }
            Expr::Prod {
                var,
                outgoing,
                of,
                body,
            } => {
                let vertex = env
                    .cells
                    .iter()
                    .rev()
                    .find(|(n, _)| n == of)
                    .map(|(_, lean)| lean.clone())
                    .ok_or_else(|| format!("`{of}` is not a vertex in scope"))?;
                let e = next("e");
                env.cells.push((var.clone(), e.clone()));
                let inner = self.lean_expr(body, env, names, fresh);
                env.cells.pop();
                format!(
                    "(Gauge.{} {} {vertex} fun {e} => {})",
                    if *outgoing { "prodOut" } else { "prodInto" },
                    names.lattice,
                    inner?
                )
            }
            Expr::Mul(items) => {
                // Scalars in front become a scalar multiple of the product of the rest.
                let mut scalars = Vec::new();
                let mut factors = Vec::new();
                for item in items {
                    match item {
                        Expr::InvCard(name) if factors.is_empty() => scalars.push(card(name)),
                        Expr::Num(k) if factors.is_empty() => {
                            scalars.push(format!("({k} : {})", names.field))
                        }
                        other => factors.push(self.lean_expr(other, env, names, fresh)?),
                    }
                }
                let product = if factors.is_empty() {
                    format!("(1 : {matrix})")
                } else {
                    factors.join(" * ")
                };
                if scalars.is_empty() {
                    format!("({product})")
                } else {
                    format!("(({}) • ({product}))", scalars.join(" * "))
                }
            }
            Expr::Add(items) => {
                let mut out = String::from("(");
                for (i, (negative, item)) in items.iter().enumerate() {
                    let term = self.lean_expr(item, env, names, fresh)?;
                    match (i, negative) {
                        (0, false) => out.push_str(&term),
                        (0, true) => out.push_str(&format!("-{term}")),
                        (_, false) => out.push_str(&format!(" + {term}")),
                        (_, true) => out.push_str(&format!(" - {term}")),
                    }
                }
                out.push(')');
                out
            }
            Expr::Commutator(a, b) => {
                let (a, b) = (
                    self.lean_expr(a, env, names, fresh)?,
                    self.lean_expr(b, env, names, fresh)?,
                );
                format!("({a} * {b} - {b} * {a})")
            }
        })
    }

    /// Whether an expression, with its definitions unfolded, sums over cells of the lattice.
    fn has_cell_sum(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Ref { base, sup, .. } => self
                .find(base, sup)
                .is_some_and(|i| self.has_cell_sum(&self.defs[i].body)),
            Expr::Sum { binders, body } => {
                binders.iter().any(|b| matches!(b, Binder::Cell { .. })) || self.has_cell_sum(body)
            }
            Expr::Prod { body, .. } => self.has_cell_sum(body),
            Expr::Mul(items) => items.iter().any(|e| self.has_cell_sum(e)),
            Expr::Add(items) => items.iter().any(|(_, e)| self.has_cell_sum(e)),
            Expr::Commutator(a, b) => self.has_cell_sum(a) || self.has_cell_sum(b),
            Expr::Num(_) | Expr::InvCard(_) | Expr::KetBra(..) | Expr::Holonomy(_) => false,
        }
    }

    /// The Lean hypothesis `Lattice.WellFormed`, computed here: no edge twice at a
    /// vertex, one source and one target per edge, and every plaquette path closed as
    /// seen from every vertex.
    pub fn well_formed(lattice: &GaugeLattice) -> bool {
        let n = lattice.edges.len() as u32;
        // `out`/`into` are derived from `(from, to)`, so they list an edge once and an
        // edge has one source and one target; what remains is the range and the paths.
        if lattice
            .edges
            .iter()
            .any(|(a, b)| *a as usize >= lattice.n_vertices || *b as usize >= lattice.n_vertices)
        {
            return false;
        }
        lattice.plaquettes.iter().all(|path| {
            path.iter().all(|(e, _)| *e < n)
                && (0..path.len()).all(|i| {
                    let (e, forward) = path[i];
                    let (e2, forward2) = path[(i + 1) % path.len()];
                    let end = if forward {
                        lattice.edges[e as usize].1
                    } else {
                        lattice.edges[e as usize].0
                    };
                    let start = if forward2 {
                        lattice.edges[e2 as usize].0
                    } else {
                        lattice.edges[e2 as usize].1
                    };
                    end == start
                })
        })
    }

    /// Whether the Lean statement of a theorem assumes `Lattice.WellFormed`.
    fn assumes_well_formed(&self, theorem: &OpTheorem) -> bool {
        let (cells, elems) = self.free_of(theorem);
        let vertices = cells
            .iter()
            .filter(|(_, kind, _)| *kind == CellKind::Vertex)
            .count();
        let sums = self.has_cell_sum(&theorem.lhs)
            || theorem.rhs.as_ref().is_some_and(|r| self.has_cell_sum(r));
        cells
            .iter()
            .any(|(_, kind, _)| *kind == CellKind::Plaquette)
            || vertices >= 2
            || !elems.is_empty()
            || sums
    }

    /// The subgroup parameters an expression mentions.
    fn subgroups_in(&self, expr: &Expr, out: &mut Vec<String>) {
        let mut note = |name: &String| {
            if *name != self.names.group && !out.contains(name) {
                out.push(name.clone());
            }
        };
        match expr {
            Expr::InvCard(name) => note(name),
            Expr::Ref { base, sup, .. } => {
                if let Some(Sup::Label(l)) = sup {
                    note(l);
                }
                if let Some(i) = self.find(base, sup) {
                    self.subgroups_in(&self.defs[i].body, out);
                }
            }
            Expr::Sum { binders, body } => {
                for binder in binders {
                    if let Binder::Element { domain, .. } = binder {
                        note(domain);
                    }
                }
                self.subgroups_in(body, out);
            }
            Expr::Prod { body, .. } => self.subgroups_in(body, out),
            Expr::Mul(items) => items.iter().for_each(|e| self.subgroups_in(e, out)),
            Expr::Add(items) => items.iter().for_each(|(_, e)| self.subgroups_in(e, out)),
            Expr::Commutator(a, b) => {
                self.subgroups_in(a, out);
                self.subgroups_in(b, out);
            }
            Expr::Num(_) | Expr::KetBra(..) | Expr::Holonomy(_) => {}
        }
    }

    /// The Lean statement of an operator theorem, for every group, subgroup and lattice.
    pub fn lean_statement(
        &self,
        theorem: &OpTheorem,
    ) -> Result<weyl_lean::translate::LeanStatement, String> {
        let group = self.names.group.as_str();
        let lattice = self.names.lattice.as_deref().unwrap_or("Λ");
        for reserved in ["R", "V", "E", "P"] {
            if group == reserved
                || lattice == reserved
                || self.names.subgroups.iter().any(|s| s == reserved)
            {
                return Err(format!(
                    "the name `{reserved}` is used by the Lean translation; rename the parameter"
                ));
            }
        }
        let (cells, elems) = self.free_of(theorem);
        let sums = self.has_cell_sum(&theorem.lhs)
            || theorem.rhs.as_ref().is_some_and(|r| self.has_cell_sum(r));
        let well_formed = self.assumes_well_formed(theorem);
        if well_formed && !Self::well_formed(&GaugeLattice::cylinder(WINDOW.0, WINDOW.1)) {
            return Err("the lattice the kernel computes on does not satisfy the hypothesis the Lean statement would assume".to_string());
        }
        let mut subgroups = Vec::new();
        self.subgroups_in(&theorem.lhs, &mut subgroups);
        if let Some(rhs) = &theorem.rhs {
            self.subgroups_in(rhs, &mut subgroups);
        }
        let mut binders = format!(
            "{{{group} : Type*}} [Group {group}] [Fintype {group}] [DecidableEq {group}] {{R : Type*}} [Field R]\n    \
             {{V E P : Type*}} [Fintype E] [DecidableEq E]{} ({lattice} : Gauge.Lattice V E P)",
            if sums { " [Fintype V] [Fintype P]" } else { "" }
        );
        if sums {
            binders.push_str(&format!(
                " [DecidablePred (· ∈ {lattice}.bdyV)] [DecidablePred (· ∈ {lattice}.bdyE)]"
            ));
        }
        if well_formed {
            binders.push_str(&format!(" (h{lattice} : {lattice}.WellFormed)"));
        }
        for k in &subgroups {
            binders.push_str(&format!(
                "\n    ({k} : Subgroup {group}) [DecidablePred (· ∈ {k})]"
            ));
        }
        let mut env = LeanEnv::default();
        for (var, kind, boundary) in &cells {
            let (ty, set) = match kind {
                CellKind::Vertex => ("V", "bdyV"),
                CellKind::Edge => ("E", "bdyE"),
                CellKind::Plaquette => ("P", "bdyE"),
            };
            binders.push_str(&format!(" ({var} : {ty})"));
            if *boundary {
                binders.push_str(&format!(" (_h{var} : {var} ∈ {lattice}.{set})"));
            }
            env.cells.push((var.clone(), var.clone()));
        }
        for var in &elems {
            binders.push_str(&format!(" ({var} : {group})"));
            env.elems.push((var.clone(), var.clone()));
        }
        let subgroup = |name: &str| name.to_string();
        let names = LeanNames {
            group,
            field: "R",
            lattice,
            edges: "E",
            vertices: "V",
            plaquettes: "P",
            subgroup: &subgroup,
        };
        let mut fresh = 0;
        let lhs = self.lean_expr(&theorem.lhs, &mut env, &names, &mut fresh)?;
        let prop = match &theorem.rhs {
            None => format!("{lhs} = 0"),
            Some(rhs) => format!(
                "{lhs} = {}",
                self.lean_expr(rhs, &mut env, &names, &mut fresh)?
            ),
        };
        let name: String = theorem
            .name
            .chars()
            .map(|c| {
                if c.is_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        Ok(weyl_lean::translate::LeanStatement {
            name,
            binders,
            prop,
        })
    }

    /// The lattices small enough for Lean to evaluate a statement on by `decide`: the
    /// smallest cylinder for a group of order 2, one vertex with a loop up to order 8.
    fn decidable_lattice(group: &FinGroup) -> Option<GaugeLattice> {
        match group.order {
            0..=2 => Some(GaugeLattice::cylinder(1, 1)),
            3..=8 => Some(GaugeLattice {
                n_vertices: 1,
                edges: vec![(0, 0)],
                plaquettes: vec![vec![(0, true)]],
                vertex_boundary: vec![Some(0)],
                edge_boundary: vec![Some(0)],
            }),
            _ => None,
        }
    }

    /// A Lean file that decides the translated statement of a theorem on a small lattice
    /// over `group`, one theorem per case, each asserting what the Weyl kernel found
    /// there. Returns the source with the names of its theorems, or `None` if the group
    /// is too large for Lean to evaluate the statement.
    pub fn lean_instance_source(
        &self,
        theorem: &OpTheorem,
        group: &FinGroup,
    ) -> Result<Option<(String, Vec<String>)>, String> {
        let Some(lattice) = Self::decidable_lattice(group) else {
            return Ok(None);
        };
        let n = group.exponent();
        let components = lattice
            .vertex_boundary
            .iter()
            .flatten()
            .max()
            .map_or(0, |b| b + 1);
        let mut cases = Vec::new();
        for assignment in self.assignments_for(theorem, group) {
            let inst = Instance {
                program: self,
                group,
                n,
                lattice: &lattice,
                components: vec![Some(assignment.clone()); components],
                used_subgroup: Flag::new(false),
            };
            cases.extend(self.cases(theorem, &inst, &assignment)?);
        }
        let (n_vertices, n_edges, n_plaquettes) = (
            lattice.n_vertices,
            lattice.edges.len(),
            lattice.plaquettes.len(),
        );
        let bools = |flags: &[Option<usize>]| {
            flags
                .iter()
                .map(|b| if b.is_some() { "true" } else { "false" })
                .collect::<Vec<_>>()
                .join(", ")
        };
        let paths: Vec<String> = lattice
            .plaquettes
            .iter()
            .map(|path| {
                format!(
                    "[{}]",
                    path.iter()
                        .map(|(e, f)| format!("(({e} : Fin {n_edges}), {f})"))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })
            .collect();
        let list = |pick: &dyn Fn(&(u32, u32)) -> u32| -> String {
            let per_vertex: Vec<String> = (0..n_vertices as u32)
                .map(|v| {
                    let edges: Vec<String> = lattice
                        .edges
                        .iter()
                        .enumerate()
                        .filter(|(_, e)| pick(e) == v)
                        .map(|(i, _)| i.to_string())
                        .collect();
                    format!("[{}]", edges.join(", "))
                })
                .collect();
            format!("![{}]", per_vertex.join(", "))
        };
        let mut out = String::from("namespace WeylInstance\n\n");
        out.push_str(&weyl_lean::translate::group_source(group));
        out.push_str(&format!(
            "\ndef bdyVTab : Fin {n_vertices} → Bool := ![{}]\n\ndef bdyETab : Fin {n_edges} → Bool := ![{}]\n\
             \n/-- The lattice the two sides are compared on. -/\n\
             def lat : Gauge.Lattice (Fin {n_vertices}) (Fin {n_edges}) (Fin {n_plaquettes}) where\n  out := {}\n  into := {}\n  \
             bdy := ![{}]\n  bdyV := {{v | bdyVTab v = true}}\n  bdyE := {{e | bdyETab e = true}}\n\n\
             instance : DecidablePred (· ∈ lat.bdyV) := fun v => inferInstanceAs (Decidable (bdyVTab v = true))\n\n\
             instance : DecidablePred (· ∈ lat.bdyE) := fun e => inferInstanceAs (Decidable (bdyETab e = true))\n\n\
             /-- The lattice satisfies what the general statement assumes. -/\n\
             theorem lat_wf : lat.WellFormed := ⟨by decide +kernel, by decide +kernel, by decide +kernel⟩\n",
            bools(&lattice.vertex_boundary),
            bools(&lattice.edge_boundary),
            list(&|e| e.0),
            list(&|e| e.1),
            paths.join(", "),
        ));
        if !Self::well_formed(&lattice) {
            return Err("the comparison lattice is not well formed".to_string());
        }
        let mut defined: Vec<Vec<u32>> = Vec::new();
        for case in &cases {
            for (_, elements) in &case.assignment {
                if defined.contains(elements) {
                    continue;
                }
                let i = defined.len();
                let order = group.order;
                let table: Vec<&str> = (0..order)
                    .map(|g| {
                        if elements.binary_search(&g).is_ok() {
                            "true"
                        } else {
                            "false"
                        }
                    })
                    .collect();
                out.push_str(&format!(
                    "\n/-- The subgroup with elements {elements:?}. -/\n\
                     def inSub{i} : Fin {order} → Bool := ![{table}]\n\n\
                     def sub{i} : Subgroup Elem where\n  carrier := {{x | inSub{i} x.val = true}}\n  \
                     mul_mem' := by decide +kernel\n  one_mem' := by decide +kernel\n  inv_mem' := by decide +kernel\n\n\
                     instance : DecidablePred (· ∈ sub{i}) :=\n  fun x => inferInstanceAs (Decidable (inSub{i} x.val = true))\n",
                    table = table.join(", "),
                ));
                defined.push(elements.clone());
            }
        }
        let edges = format!("Fin {n_edges}");
        let vertices = format!("Fin {n_vertices}");
        let plaquettes = format!("Fin {n_plaquettes}");
        let mut names_out = Vec::new();
        for (i, case) in cases.iter().enumerate() {
            let subgroup = |name: &str| {
                let elements = &case
                    .assignment
                    .iter()
                    .find(|(n, _)| n == name)
                    .expect("assigned")
                    .1;
                format!(
                    "sub{}",
                    defined
                        .iter()
                        .position(|d| d == elements)
                        .expect("defined above")
                )
            };
            let names = LeanNames {
                group: "Elem",
                field: "ℚ",
                lattice: "lat",
                edges: &edges,
                vertices: &vertices,
                plaquettes: &plaquettes,
                subgroup: &subgroup,
            };
            let mut env = LeanEnv::default();
            for (var, cell) in &case.cells {
                let literal = match cell {
                    Cell::Vertex(v) => format!("({v} : Fin {n_vertices})"),
                    Cell::Edge(e) => format!("({e} : Fin {n_edges})"),
                    Cell::Plaquette(p) => format!("({p} : Fin {n_plaquettes})"),
                };
                env.cells.push((var.clone(), literal));
            }
            for (var, x) in &case.elems {
                env.elems.push((var.clone(), format!("(⟨{x}⟩ : Elem)")));
            }
            let mut fresh = 0;
            let lhs = self.lean_expr(&theorem.lhs, &mut env, &names, &mut fresh)?;
            let rhs = match &theorem.rhs {
                None => format!("(0 : Matrix ({edges} → Elem) ({edges} → Elem) ℚ)"),
                Some(rhs) => self.lean_expr(rhs, &mut env, &names, &mut fresh)?,
            };
            let statement = format!("∀ c c' : {edges} → Elem, {lhs} c' c = {rhs} c' c");
            let asserted = if case.holds {
                statement
            } else {
                format!("¬ ({statement})")
            };
            let name = format!("case{i}");
            out.push_str(&format!(
                "\ntheorem {name} :\n    {asserted} := by\n  decide +kernel\n"
            ));
            names_out.push(format!("WeylInstance.{name}"));
        }
        out.push_str("\nend WeylInstance\n");
        Ok(Some((weyl_lean::translate::header(&out) + &out, names_out)))
    }

    /// How a term of the Hamiltonian is built, for choosing a proof to propose.
    fn term_shape(&self, expr: &Expr) -> Option<TermShape> {
        let Expr::Ref {
            base,
            sup,
            sub: Some(cell),
        } = expr
        else {
            return None;
        };
        let def = &self.defs[self.find(base, sup)?];
        let kind = def.cell.as_ref().map_or(CellKind::Edge, |(_, kind)| *kind);
        Some(match (kind, sup) {
            (CellKind::Plaquette, None) => TermShape::Holonomy(cell.clone()),
            (CellKind::Vertex, None) => TermShape::Vertex(cell.clone(), None),
            (CellKind::Vertex, Some(Sup::Label(k))) => {
                TermShape::Vertex(cell.clone(), Some(k.clone()))
            }
            (CellKind::Edge, Some(Sup::Label(k))) => TermShape::Diagonal(cell.clone(), k.clone()),
            _ => return None,
        })
    }

    /// Proofs to try before a general search. A recorded proof is a proposal like any
    /// other: Lean's kernel decides whether it proves the statement.
    pub fn recorded_proofs(&self, theorem: &OpTheorem) -> Vec<Vec<String>> {
        let mut out = Vec::new();
        let lattice = self.names.lattice.as_deref().unwrap_or("Λ");
        // [boundary vertex term, boundary edge term] = 0: the gauge transformations of
        // a subgroup preserve "the label of the edge is in the subgroup".
        if let (Expr::Commutator(a, b), None) = (&theorem.lhs, &theorem.rhs)
            && let (
                Expr::Ref {
                    sup: Some(Sup::Label(k)),
                    sub: Some(v),
                    ..
                },
                Expr::Ref { sub: Some(l), .. },
            ) = (a.as_ref(), b.as_ref())
        {
            out.push(vec![
                "rw [sub_eq_zero]".to_string(),
                "refine Commute.smul_left (Commute.sum_left _ _ _ fun x _ => ?_) _".to_string(),
                format!("by_cases hx : x ∈ {k} <;> simp only [hx, ↓reduceIte]"),
                format!(
                    "exact (Gauge.commute_prodOut {lattice} {v} _ _ fun e => Gauge.left_commute_diag {k} hx e {l}).mul_left (Gauge.commute_prodInto {lattice} {v} _ _ fun e => Gauge.right_commute_diag {k} hx e {l})"
                ),
                "exact Commute.zero_left _".to_string(),
            ]);
        }
        // Two terms of the Hamiltonian commute: peel the group averages off both sides
        // and close with the lemma for the pair underneath.
        if let (Expr::Commutator(a, b), None) = (&theorem.lhs, &theorem.rhs)
            && let (Some(left), Some(right)) = (self.term_shape(a), self.term_shape(b))
        {
            // The element a vertex term is averaged over, and the proof that it lies in
            // the subgroup when the average is over one.
            let peel_left = |k: &Option<String>, inner: String| match k {
                None => format!("Commute.smul_left (Commute.sum_left _ _ _ fun x _ => {inner}) _"),
                Some(k) => format!(
                    "Commute.smul_left (Gauge.commute_sum_mem_left {k} _ _ fun x hx => {inner}) _"
                ),
            };
            let peel_right = |k: &Option<String>, inner: String| match k {
                None => {
                    format!("Commute.smul_right (Commute.sum_right _ _ _ fun y _ => {inner}) _")
                }
                Some(k) => format!(
                    "Commute.smul_right (Gauge.commute_sum_mem_right {k} _ _ fun y hy => {inner}) _"
                ),
            };
            let wf = format!("h{lattice}");
            let mut steps = vec!["rw [sub_eq_zero]".to_string()];
            let term = match (&left, &right) {
                (TermShape::Holonomy(p), TermShape::Holonomy(q)) => {
                    Some(format!("Gauge.holProj_commute {lattice} {p} {q}"))
                }
                (TermShape::Holonomy(p), TermShape::Diagonal(l, k)) => {
                    Some(format!("Gauge.holProj_commute_diag {lattice} {p} {k} {l}"))
                }
                (TermShape::Diagonal(l, k), TermShape::Holonomy(p)) => Some(format!(
                    "(Gauge.holProj_commute_diag {lattice} {p} {k} {l}).symm"
                )),
                (TermShape::Diagonal(l, k), TermShape::Diagonal(m, k2)) => {
                    Some(format!("Gauge.diag_commute_diag {k} {k2} {l} {m}"))
                }
                (TermShape::Vertex(v, k), TermShape::Holonomy(p)) => Some(peel_left(
                    k,
                    format!(
                        "Gauge.vertexOp_commute_holProj {lattice} ({wf}.simple {v}) ({wf}.closed {v} {p}) x"
                    ),
                )),
                (TermShape::Holonomy(p), TermShape::Vertex(v, k)) => Some(peel_right(
                    k,
                    format!(
                        "(Gauge.vertexOp_commute_holProj {lattice} ({wf}.simple {v}) ({wf}.closed {v} {p}) y).symm"
                    ),
                )),
                (TermShape::Vertex(v, Some(k)), TermShape::Diagonal(l, k2)) if k == k2 => {
                    Some(peel_left(
                        &Some(k.clone()),
                        format!("Gauge.vertexOp_commute_diag_mem {lattice} {k} {v} {l} hx"),
                    ))
                }
                (TermShape::Diagonal(l, k2), TermShape::Vertex(v, Some(k))) if k == k2 => {
                    Some(peel_right(
                        &Some(k.clone()),
                        format!("(Gauge.vertexOp_commute_diag_mem {lattice} {k} {v} {l} hy).symm"),
                    ))
                }
                (TermShape::Vertex(v, k), TermShape::Vertex(w, k2)) if v != w => {
                    // At the same vertex the two terms are the same operator when they
                    // average over the same group; otherwise the vertices are apart.
                    steps.push(format!("by_cases hvw : {v} = {w}"));
                    steps.push("subst hvw".to_string());
                    steps.push("rfl".to_string());
                    Some(peel_left(
                        k,
                        peel_right(
                            k2,
                            format!(
                                "Gauge.vertexOp_commute {lattice} ({wf}.apart {v} {w} hvw) x y"
                            ),
                        ),
                    ))
                }
                _ => None,
            };
            if let Some(term) = term {
                steps.push(format!("exact {term}"));
                out.push(steps);
            }
        }
        // g ↦ A_v^g is multiplicative.
        if let (Expr::Mul(items), Some(Expr::Ref { .. })) = (&theorem.lhs, &theorem.rhs)
            && let [
                Expr::Ref {
                    sup: Some(Sup::Arg(g)),
                    sub: Some(v),
                    ..
                },
                Expr::Ref {
                    sup: Some(Sup::Arg(h)),
                    sub: Some(w),
                    ..
                },
            ] = items.as_slice()
            && v == w
            && let (GroupTerm::Var(g), GroupTerm::Var(h)) = (g, h)
        {
            out.push(vec![format!(
                "exact Gauge.vertexOp_mul {lattice} (h{lattice}.simple {v}) {g} {h}"
            )]);
        }
        out
    }
}

/// The shape of a term of the Hamiltonian: the projector onto trivial holonomy around a
/// plaquette, a vertex term averaged over the group or a subgroup, or "the label of an
/// edge is in a subgroup".
enum TermShape {
    Holonomy(String),
    Vertex(String, Option<String>),
    Diagonal(String, String),
}

/// A readable account of the claims.
pub fn render(program: &GaugeProgram) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    for (index, (_, report)) in program.claims.iter().enumerate() {
        let _ = writeln!(out, "claim {}: {}", index + 1, report.text);
        match &report.basis {
            Basis::Rule { rule, premises } => {
                let _ = write!(out, "  for every {}: {rule}", program.names.group);
                if !premises.is_empty() {
                    let list: Vec<String> = premises
                        .iter()
                        .map(|p| format!("claim {}", p + 1))
                        .collect();
                    let _ = write!(out, " (given {})", list.join(", "));
                }
                let _ = writeln!(out);
            }
            Basis::InstancesOnly => {
                let _ = writeln!(
                    out,
                    "  for every {}: not established here; a general statement needs a theorem",
                    program.names.group
                );
            }
        }
        match (&report.failure, report.verified.is_empty()) {
            (Some(reason), _) => {
                let _ = writeln!(out, "  FAILS {reason}");
            }
            (None, false) => {
                let _ = writeln!(out, "  computed exactly on: {}", report.verified.join("; "));
            }
            (None, true) => {
                let _ = writeln!(
                    out,
                    "  not computed on any instance (no `check all claims for …`)"
                );
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names() -> Names {
        Names {
            group: "G".to_string(),
            subgroups: vec!["K".to_string()],
            lattice: Some("Λ".to_string()),
            boundary: Some("∂Λ".to_string()),
        }
    }

    #[test]
    fn expressions_parse() {
        let n = names();
        assert_eq!(
            parse_expr("Σ_{h ∈ G} |g h⟩⟨h|", &n).unwrap(),
            Expr::Sum {
                binders: vec![Binder::Element {
                    var: "h".into(),
                    domain: "G".into()
                }],
                body: Box::new(Expr::KetBra(
                    GroupTerm::var("g").times(GroupTerm::var("h")),
                    GroupTerm::var("h")
                )),
            }
        );
        let Expr::Mul(items) =
            parse_expr("∏_{l out of v} L₊^g_l · ∏_{l into v} L₋^g_l", &n).unwrap()
        else {
            panic!("a product of two products")
        };
        assert!(matches!(&items[0], Expr::Prod { outgoing: true, of, .. } if of == "v"));
        assert!(matches!(
            &items[1],
            Expr::Prod {
                outgoing: false,
                ..
            }
        ));
        assert_eq!(
            parse_expr("A_v^K", &n).unwrap(),
            Expr::Ref {
                base: "A".into(),
                sup: Some(Sup::Label("K".into())),
                sub: Some("v".into())
            }
        );
        let Expr::Add(terms) =
            parse_expr("− Σ_{v ∉ ∂Λ} A_v − Σ_p B_p − Σ_{l ∈ ∂Λ} T_l^K", &n).unwrap()
        else {
            panic!("a sum of terms")
        };
        assert_eq!(terms.len(), 3);
        assert!(terms.iter().all(|(negative, _)| *negative));
        assert_eq!(
            parse_expr("projector onto holonomy(∂p) = 1", &n).unwrap(),
            Expr::Holonomy("p".into())
        );
        assert!(matches!(
            parse_expr("[A_v^K, T_l^K]", &n).unwrap(),
            Expr::Commutator(..)
        ));
        assert!(parse_expr("|g⟩", &n).is_err());
        assert!(parse_expr("Σ_{h ∈ M} |h⟩⟨h|", &n).is_err());
    }

    #[test]
    fn ket_bras_are_the_shift_operators() {
        // Σ_h |g h⟩⟨h| is left multiplication and Σ_h |h g⁻¹⟩⟨h| right multiplication,
        // as the kernel's gauge transformations use them.
        let group = FinGroup::symmetric(3);
        let n = group.exponent();
        let program = GaugeProgram {
            names: names(),
            ..GaugeProgram::default()
        };
        let lattice = GaugeLattice::cylinder(1, 1);
        let inst = Instance {
            program: &program,
            group: &group,
            n,
            lattice: &lattice,
            components: vec![None, None],
            used_subgroup: Flag::new(false),
        };
        let left = parse_expr("Σ_{h ∈ G} |g h⟩⟨h|", &program.names).unwrap();
        let right = parse_expr("Σ_{h ∈ G} |h g⁻¹⟩⟨h|", &program.names).unwrap();
        for x in 0..group.order {
            let mut env = Env {
                elems: vec![("g".to_string(), x)],
                edge: Some(2),
                ..Env::default()
            };
            assert_eq!(
                inst.eval(&left, &mut env).unwrap(),
                QuditOp::left(&group, n, 2, x)
            );
            assert_eq!(
                inst.eval(&right, &mut env).unwrap(),
                QuditOp::right(&group, n, 2, x)
            );
        }
    }
}
