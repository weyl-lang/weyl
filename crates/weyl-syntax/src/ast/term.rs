//! The term tree: what an expression node says, without resolving any name.
//!
//! Every model family reads its formulas from this one tree, so a formula has the same
//! structure wherever it is written.

use serde::{Deserialize, Serialize};
use smol_str::SmolStr;

use crate::cst::{SyntaxElement, SyntaxKind, SyntaxNode, SyntaxToken};
use crate::token::{TokenKind, decode_subscript, decode_superscript};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Operator {
    Add,
    Subtract,
    DirectSum,
    Divide,
    Cross,
    Star,
    Dot,
    Tensor,
    BoxTimes,
    Act,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Relation {
    In,
    NotIn,
    Contains,
    Equal,
    Less,
    Greater,
    AtMost,
    AtLeast,
    MapsTo,
    Arrow,
    Typed,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Script {
    Sub(Vec<Term>),
    Sup(Vec<Term>),
    Dagger,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Term {
    /// A number as written: `2`, `0.5`.
    Number(SmolStr),
    /// A string literal without its quotes.
    Text(SmolStr),
    /// A name with the subscript digits and signs written into it: `K`, `h₁`, `L₊`, `∂Λ`.
    Name(SmolStr),
    /// A token that is not an expression where it stands: `of`, `into`, `†`.
    Word(SmolStr),
    /// `A_v^K`, `g⁻¹`, `(A B)²`.
    Scripted {
        base: Box<Term>,
        scripts: Vec<Script>,
    },
    /// A name directly followed by its arguments: `F[g, h]`, `alt_μ(a, b)`.
    Apply {
        head: Box<Term>,
        square: bool,
        args: Vec<Term>,
    },
    /// Factors written side by side.
    Product(Vec<Term>),
    Binary {
        operator: Operator,
        lhs: Box<Term>,
        rhs: Box<Term>,
    },
    Negate(Box<Term>),
    /// `Σ_{h₁, h₂ ∈ K} body`, `∏_{l out of v} body`.
    Big {
        product: bool,
        binders: Vec<Term>,
        body: Option<Box<Term>>,
    },
    /// `[A, B]`, `[A, B]₊`, or an argument list on its own.
    Bracket {
        args: Vec<Term>,
        anti: bool,
    },
    Paren(Vec<Term>),
    Set(Vec<Term>),
    /// `|K|`.
    Norm(Vec<Term>),
    /// `|a⟩`, `⟨b|`, `⟨a|b⟩`, `⟨a| op |b⟩`, `⟨op⟩`.
    Braket {
        bra: Option<Vec<Term>>,
        operator: Option<Box<Term>>,
        ket: Option<Vec<Term>>,
    },
    /// `h₂ ∈ K`, `a ↦ S[a]` inside a script, an argument list or a set.
    Relation {
        relation: Relation,
        lhs: Box<Term>,
        rhs: Box<Term>,
    },
    /// A construction written in words, the words and operands in the order written:
    /// `dual of H under KW(∂Λ)`, `moment_cone of H in sector S`.
    Construction(Vec<Term>),
    /// A node the expression grammar could not read.
    Unreadable,
}

fn list(f: &mut std::fmt::Formatter<'_>, terms: &[Term], separator: &str) -> std::fmt::Result {
    for (at, term) in terms.iter().enumerate() {
        if at > 0 {
            f.write_str(separator)?;
        }
        write!(f, "{term}")?;
    }
    Ok(())
}

fn script_text(f: &mut std::fmt::Formatter<'_>, sign: char, entries: &[Term]) -> std::fmt::Result {
    match entries {
        [Term::Name(_) | Term::Number(_)] => {
            write!(f, "{sign}")?;
            list(f, entries, ", ")
        }
        _ => {
            write!(f, "{sign}{{")?;
            list(f, entries, ", ")?;
            f.write_str("}")
        }
    }
}

impl std::fmt::Display for Operator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Add => "+",
            Self::Subtract => "−",
            Self::DirectSum => "⊕",
            Self::Divide => "/",
            Self::Cross => "×",
            Self::Star => "*",
            Self::Dot => "·",
            Self::Tensor => "⊗",
            Self::BoxTimes => "⊠",
            Self::Act => "▷",
        })
    }
}

impl std::fmt::Display for Relation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::In => "∈",
            Self::NotIn => "∉",
            Self::Contains => "∋",
            Self::Equal => "=",
            Self::Less => "<",
            Self::Greater => ">",
            Self::AtMost => "≤",
            Self::AtLeast => "≥",
            Self::MapsTo => "↦",
            Self::Arrow => "→",
            Self::Typed => ":",
        })
    }
}

/// The term on one line, in one spelling whatever spelling it was written in.
impl std::fmt::Display for Term {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Number(text) | Self::Name(text) | Self::Word(text) => f.write_str(text),
            Self::Text(text) => write!(f, "\"{text}\""),
            Self::Scripted { base, scripts } => {
                write!(f, "{base}")?;
                for script in scripts {
                    match script {
                        Script::Sub(entries) => script_text(f, '_', entries)?,
                        Script::Sup(entries) => script_text(f, '^', entries)?,
                        Script::Dagger => f.write_str("†")?,
                    }
                }
                Ok(())
            }
            Self::Apply { head, square, args } => {
                write!(f, "{head}{}", if *square { '[' } else { '(' })?;
                list(f, args, ", ")?;
                write!(f, "{}", if *square { ']' } else { ')' })
            }
            Self::Product(factors) | Self::Construction(factors) => list(f, factors, " "),
            Self::Binary { operator, lhs, rhs } => write!(f, "{lhs} {operator} {rhs}"),
            Self::Negate(inner) => write!(f, "−{inner}"),
            Self::Big {
                product,
                binders,
                body,
            } => {
                f.write_str(if *product { "∏" } else { "Σ" })?;
                if !binders.is_empty() {
                    f.write_str("_{")?;
                    list(f, binders, ", ")?;
                    f.write_str("}")?;
                }
                match body {
                    Some(body) => write!(f, " {body}"),
                    None => Ok(()),
                }
            }
            Self::Bracket { args, anti } => {
                f.write_str("[")?;
                list(f, args, ", ")?;
                f.write_str(if *anti { "]₊" } else { "]" })
            }
            Self::Paren(inner) => {
                f.write_str("(")?;
                list(f, inner, ", ")?;
                f.write_str(")")
            }
            Self::Set(inner) => {
                f.write_str("{")?;
                list(f, inner, ", ")?;
                f.write_str("}")
            }
            Self::Norm(inner) => {
                f.write_str("|")?;
                list(f, inner, ", ")?;
                f.write_str("|")
            }
            Self::Braket { bra, operator, ket } => {
                match bra {
                    Some(bra) => {
                        f.write_str("⟨")?;
                        list(f, bra, ", ")?;
                        f.write_str("|")?;
                    }
                    None if ket.is_some() => f.write_str("|")?,
                    None => f.write_str("⟨")?,
                }
                if let Some(operator) = operator {
                    write!(f, "{operator}")?;
                    if bra.is_some() && ket.is_some() {
                        f.write_str("|")?;
                    }
                }
                match ket {
                    Some(ket) => {
                        list(f, ket, ", ")?;
                        f.write_str("⟩")
                    }
                    None if bra.is_none() => f.write_str("⟩"),
                    None => Ok(()),
                }
            }
            Self::Relation { relation, lhs, rhs } => write!(f, "{lhs} {relation} {rhs}"),
            Self::Unreadable => f.write_str("…"),
        }
    }
}

/// The variables of one `∈` of a binder list, with what they range over.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Binder<'t> {
    pub variables: Vec<&'t Term>,
    pub range: Option<(Relation, &'t Term)>,
}

impl Term {
    pub fn name(&self) -> Option<&str> {
        match self {
            Self::Name(name) => Some(name),
            _ => None,
        }
    }

    pub fn is_name(&self, name: &str) -> bool {
        self.name() == Some(name)
    }

    pub fn is_word(&self, word: &str) -> bool {
        matches!(self, Self::Word(w) | Self::Name(w) if w == word)
    }

    /// A whole number.
    pub fn integer(&self) -> Option<u64> {
        match self {
            Self::Number(digits) => digits.parse().ok(),
            _ => None,
        }
    }

    /// The terms written directly inside this one.
    pub fn parts(&self) -> Vec<&Term> {
        match self {
            Self::Number(_) | Self::Text(_) | Self::Name(_) | Self::Word(_) | Self::Unreadable => {
                Vec::new()
            }
            Self::Scripted { base, scripts: s } => {
                let mut parts = vec![base.as_ref()];
                for script in s {
                    if let Script::Sub(entries) | Script::Sup(entries) = script {
                        parts.extend(entries);
                    }
                }
                parts
            }
            Self::Apply { head, args, .. } => std::iter::once(head.as_ref()).chain(args).collect(),
            Self::Product(terms)
            | Self::Paren(terms)
            | Self::Set(terms)
            | Self::Norm(terms)
            | Self::Construction(terms)
            | Self::Bracket { args: terms, .. } => terms.iter().collect(),
            Self::Binary { lhs, rhs, .. } | Self::Relation { lhs, rhs, .. } => {
                vec![lhs.as_ref(), rhs.as_ref()]
            }
            Self::Negate(inner) => vec![inner.as_ref()],
            Self::Big { binders, body, .. } => binders.iter().chain(body.as_deref()).collect(),
            Self::Braket { bra, operator, ket } => bra
                .iter()
                .flatten()
                .chain(operator.as_deref())
                .chain(ket.iter().flatten())
                .collect(),
        }
    }

    /// Whether this term or one written inside it satisfies `found`.
    pub fn contains(&self, found: &impl Fn(&Term) -> bool) -> bool {
        found(self) || self.parts().into_iter().any(|part| part.contains(found))
    }

    /// The factors of a product; a term that is no product is its own single factor.
    pub fn factors(&self) -> &[Term] {
        match self {
            Self::Product(factors) => factors,
            other => std::slice::from_ref(other),
        }
    }

    /// The term inside redundant parentheses.
    pub fn unparenthesized(&self) -> &Term {
        match self {
            Self::Paren(inner) if inner.len() == 1 => inner[0].unparenthesized(),
            other => other,
        }
    }

    /// The term as one word, without the spaces its display puts between parts: `3−i`.
    pub fn spelled(&self) -> String {
        self.to_string().split_whitespace().collect()
    }

    /// `E_σ` → (`E`, [`σ`]): a name carrying exactly one subscript.
    pub fn subscripted(&self) -> Option<(&str, &[Term])> {
        match self {
            Self::Scripted { base, scripts } => match (base.as_ref(), scripts.as_slice()) {
                (Self::Name(name), [Script::Sub(entries)]) => Some((name, entries)),
                _ => None,
            },
            _ => None,
        }
    }

    /// The name a written term is built on: `c` of `c_{kσ}`, `σ` of `σᶻ_i`.
    pub fn base_name(&self) -> Option<&str> {
        match self {
            Self::Name(name) => Some(name),
            Self::Scripted { base, .. } => base.base_name(),
            _ => None,
        }
    }

    /// `∂p` → `p`: the region a boundary name is the boundary of.
    pub fn boundary_of(&self) -> Option<&str> {
        self.name()?
            .strip_prefix('∂')
            .filter(|rest| !rest.is_empty())
    }

    /// A number literal as a reduced fraction: `0.5` → (1, 2), `3` → (3, 1), `¾` → (3, 4).
    pub fn decimal(&self) -> Option<(i64, i64)> {
        let Self::Number(digits) = self else {
            return None;
        };
        if let Some(fraction) = vulgar_fraction(digits) {
            return Some(fraction);
        }
        let mut numerator: i128 = 0;
        let mut denominator: i128 = 1;
        let mut fraction = false;
        for c in digits.chars() {
            match c {
                '.' if !fraction => fraction = true,
                '0'..='9' => {
                    numerator = numerator
                        .checked_mul(10)?
                        .checked_add(i128::from(c as u8 - b'0'))?;
                    if fraction {
                        denominator = denominator.checked_mul(10)?;
                    }
                }
                _ => return None,
            }
        }
        let (mut a, mut b) = (numerator, denominator);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        let divisor = a.max(1);
        Some((
            i64::try_from(numerator / divisor).ok()?,
            i64::try_from(denominator / divisor).ok()?,
        ))
    }

    /// `h₁, h₂ ∈ K, v`: the variables grouped by the relation that closes each group.
    pub fn binders(entries: &[Term]) -> Vec<Binder<'_>> {
        let mut out = Vec::new();
        let mut pending: Vec<&Term> = Vec::new();
        for entry in entries {
            match entry {
                Self::Relation { relation, lhs, rhs } => {
                    pending.push(lhs);
                    out.push(Binder {
                        variables: std::mem::take(&mut pending),
                        range: Some((*relation, rhs)),
                    });
                }
                other => pending.push(other),
            }
        }
        out.extend(pending.into_iter().map(|variable| Binder {
            variables: vec![variable],
            range: None,
        }));
        out
    }
}

/// The value of a one-character vulgar fraction: `½` → (1, 2).
fn vulgar_fraction(s: &str) -> Option<(i64, i64)> {
    match s.trim() {
        "½" => Some((1, 2)),
        "⅓" => Some((1, 3)),
        "⅔" => Some((2, 3)),
        "¼" => Some((1, 4)),
        "¾" => Some((3, 4)),
        "⅕" => Some((1, 5)),
        "⅖" => Some((2, 5)),
        "⅗" => Some((3, 5)),
        "⅘" => Some((4, 5)),
        "⅙" => Some((1, 6)),
        "⅚" => Some((5, 6)),
        "⅐" => Some((1, 7)),
        "⅛" => Some((1, 8)),
        "⅜" => Some((3, 8)),
        "⅝" => Some((5, 8)),
        "⅞" => Some((7, 8)),
        "⅑" => Some((1, 9)),
        "⅒" => Some((1, 10)),
        _ => None,
    }
}

fn relation(kind: TokenKind) -> Option<Relation> {
    Some(match kind {
        TokenKind::ElemOf | TokenKind::KwIn => Relation::In,
        TokenKind::NotElemOf => Relation::NotIn,
        TokenKind::Contains => Relation::Contains,
        TokenKind::Eq => Relation::Equal,
        TokenKind::Lt => Relation::Less,
        TokenKind::Gt => Relation::Greater,
        TokenKind::Le => Relation::AtMost,
        TokenKind::Ge => Relation::AtLeast,
        TokenKind::Mapsto => Relation::MapsTo,
        TokenKind::Arrow => Relation::Arrow,
        TokenKind::Colon => Relation::Typed,
        _ => return None,
    })
}

/// The operator a token writes between two operands.
pub fn operator(kind: TokenKind) -> Option<Operator> {
    Some(match kind {
        TokenKind::Plus => Operator::Add,
        TokenKind::Minus => Operator::Subtract,
        TokenKind::DirectSum => Operator::DirectSum,
        TokenKind::Slash => Operator::Divide,
        TokenKind::Cross => Operator::Cross,
        TokenKind::Star => Operator::Star,
        TokenKind::Cdot => Operator::Dot,
        TokenKind::Tensor => Operator::Tensor,
        TokenKind::BoxTimes => Operator::BoxTimes,
        TokenKind::Act => Operator::Act,
        _ => return None,
    })
}

fn product(factors: Vec<Term>) -> Term {
    let mut factors: Vec<Term> = factors
        .into_iter()
        .flat_map(|factor| match factor {
            Term::Product(inner) => inner,
            other => vec![other],
        })
        .collect();
    if factors.len() == 1 {
        factors.remove(0)
    } else {
        Term::Product(factors)
    }
}

/// The decoded text of a Unicode script run as a term: `¹⁵` is a number, `⁻¹` a negated
/// number, `ˣ` a name.
fn decoded(text: &str) -> Term {
    if let Some(digits) = text.strip_prefix('-')
        && !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
    {
        return Term::Negate(Box::new(Term::Number(digits.into())));
    }
    if !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()) {
        Term::Number(text.into())
    } else if text.chars().all(char::is_alphanumeric) {
        Term::Name(text.into())
    } else {
        Term::Word(text.into())
    }
}

fn atom(token: &SyntaxToken) -> Term {
    match token.kind() {
        TokenKind::Ident => Term::Name(token.text().into()),
        TokenKind::Number => Term::Number(token.text().into()),
        TokenKind::StringLit => Term::Text(token.text().trim_matches('"').into()),
        TokenKind::Subscript => decoded(&decode_subscript(token.text())),
        TokenKind::Superscript => decoded(&decode_superscript(token.text())),
        _ => Term::Word(token.text().into()),
    }
}

/// The terms of a run of elements: nodes are read as expressions, plain tokens as atoms,
/// with a subscript run folded into the name before it, a superscript run attached to
/// the atom before it and a parenthesized run grouped.
fn pieces(elements: &[SyntaxElement]) -> Vec<Term> {
    let mut out: Vec<Term> = Vec::new();
    let mut at = 0;
    let mut adjacent = false;
    while at < elements.len() {
        let element = &elements[at];
        at += 1;
        if element.is_trivia() {
            adjacent = false;
            continue;
        }
        let piece = match element {
            SyntaxElement::Node(node) => term(node),
            SyntaxElement::Token(token) => match token.kind() {
                TokenKind::Subscript if adjacent => {
                    if let Some(Term::Name(name)) = out.last_mut() {
                        *name = SmolStr::new(format!("{name}{}", token.text()));
                        continue;
                    }
                    atom(token)
                }
                TokenKind::Superscript | TokenKind::Dagger if adjacent && !out.is_empty() => {
                    let script = if token.kind() == TokenKind::Dagger {
                        Script::Dagger
                    } else {
                        Script::Sup(vec![atom(token)])
                    };
                    let base = out.pop().expect("checked above");
                    out.push(match base {
                        Term::Scripted { base, mut scripts } => {
                            scripts.push(script);
                            Term::Scripted { base, scripts }
                        }
                        base => Term::Scripted {
                            base: Box::new(base),
                            scripts: vec![script],
                        },
                    });
                    continue;
                }
                TokenKind::LParen => {
                    let mut depth = 1usize;
                    let from = at;
                    while at < elements.len() && depth > 0 {
                        match elements[at].kind().as_token() {
                            Some(TokenKind::LParen) => depth += 1,
                            Some(TokenKind::RParen) => depth -= 1,
                            _ => {}
                        }
                        at += 1;
                    }
                    let inner = &elements[from..at.saturating_sub(usize::from(depth == 0))];
                    Term::Paren(entries(inner))
                }
                _ => atom(token),
            },
        };
        out.push(piece);
        adjacent = true;
    }
    out
}

/// One entry of a list: `lhs RELATION rhs`, or a run of pieces.
fn entry(elements: &[SyntaxElement]) -> Term {
    let split = elements.iter().position(|e| match e {
        SyntaxElement::Token(token) => relation(token.kind()).is_some(),
        SyntaxElement::Node(_) => false,
    });
    match split {
        Some(at) if at > 0 => Term::Relation {
            relation: relation(elements[at].kind().as_token().expect("a token"))
                .expect("checked above"),
            lhs: Box::new(product(pieces(&elements[..at]))),
            rhs: Box::new(entry(&elements[at + 1..])),
        },
        _ => product(pieces(elements)),
    }
}

/// The term a run of elements says: `lhs RELATION rhs`, or its pieces side by side.
pub fn phrase(elements: &[SyntaxElement]) -> Term {
    entry(elements)
}

/// The comma-separated entries of a script, an argument list or a set.
fn entries(elements: &[SyntaxElement]) -> Vec<Term> {
    elements
        .split(|e| e.kind() == SyntaxKind::Token(TokenKind::Comma))
        .filter(|run| run.iter().any(|e| !e.is_trivia()))
        .map(entry)
        .collect()
}

/// The elements between the delimiters of a node.
fn inside(node: &SyntaxNode, open: &[TokenKind], close: &[TokenKind]) -> Vec<SyntaxElement> {
    let mut elements = node.children_with_tokens();
    while elements.last().is_some_and(SyntaxElement::is_trivia) {
        elements.pop();
    }
    if elements
        .last()
        .and_then(|e| e.kind().as_token())
        .is_some_and(|k| close.contains(&k))
    {
        elements.pop();
    }
    let skip = elements
        .iter()
        .position(|e| !e.is_trivia())
        .filter(|&at| {
            elements[at]
                .kind()
                .as_token()
                .is_some_and(|k| open.contains(&k))
        })
        .map_or(0, |at| at + 1);
    elements.split_off(skip)
}

/// The entries of a `_…` or `^…` script node.
pub fn script(node: &SyntaxNode) -> Vec<Term> {
    let elements = node.children_with_tokens();
    let body: Vec<SyntaxElement> = elements
        .into_iter()
        .skip_while(|e| {
            e.is_trivia()
                || matches!(
                    e.kind().as_token(),
                    Some(TokenKind::Underscore | TokenKind::Caret)
                )
        })
        .collect();
    match body.first().and_then(|e| e.kind().as_token()) {
        Some(TokenKind::LBrace) => {
            let end = body.len()
                - usize::from(
                    body.last().and_then(|e| e.kind().as_token()) == Some(TokenKind::RBrace),
                );
            entries(&body[1..end])
        }
        _ => entries(&body),
    }
}

/// A spelling read with the expression grammar: `c_{kσ}` is `c` with subscript `kσ`.
pub fn read(text: &str) -> Term {
    crate::parser::parse_expression(text)
        .children()
        .first()
        .map_or(Term::Unreadable, term)
}

/// A spelling read with the expression grammar whose last script is a subscript: the
/// spelling before it and its entries. `σᵉ_xx` → (`σᵉ`, [`xx`]).
pub fn last_subscript(text: &str) -> Option<(String, Vec<Term>)> {
    let root = crate::parser::parse_expression(text);
    let atom = root.children().into_iter().next()?;
    if atom.kind() != SyntaxKind::PostfixAtom {
        return None;
    }
    let elements = atom.significant_children();
    let (last, before) = elements.split_last()?;
    let SyntaxElement::Node(script_node) = last else {
        return None;
    };
    if script_node.kind() != SyntaxKind::SubscriptArg || before.is_empty() {
        return None;
    }
    let base = before
        .iter()
        .map(|element| match element {
            SyntaxElement::Node(node) => node.trimmed_text(),
            SyntaxElement::Token(token) => token.text().to_string(),
        })
        .collect();
    Some((base, script(script_node)))
}

/// The comma-separated entries a spelling lists, read with the expression grammar:
/// `k+q,σ` is [`k+q`, `σ`].
pub fn read_entries(text: &str) -> Vec<Term> {
    match read(&format!("{{{text}}}")) {
        Term::Set(entries) => entries,
        other => vec![other],
    }
}

fn scripted(node: &SyntaxNode) -> Term {
    let mut base: Option<Term> = None;
    let mut scripts = Vec::new();
    for element in node.significant_children() {
        match element {
            SyntaxElement::Token(token) if token.kind() == TokenKind::Dagger => {
                scripts.push(Script::Dagger);
            }
            SyntaxElement::Token(_) => {}
            SyntaxElement::Node(child) => match child.kind() {
                SyntaxKind::SubscriptArg => {
                    let run = child
                        .significant_children()
                        .first()
                        .and_then(|e| e.as_token().cloned())
                        .filter(|t| t.kind() == TokenKind::Subscript);
                    match (&mut base, run) {
                        (Some(Term::Name(name)), Some(run)) if scripts.is_empty() => {
                            *name = SmolStr::new(format!("{name}{}", run.text()));
                        }
                        _ => scripts.push(Script::Sub(script(&child))),
                    }
                }
                SyntaxKind::SuperscriptArg => {
                    let body = script(&child);
                    if body.len() == 1 && body[0].is_word("†") {
                        scripts.push(Script::Dagger);
                    } else {
                        scripts.push(Script::Sup(body));
                    }
                }
                _ => base = Some(term(&child)),
            },
        }
    }
    let base = base.unwrap_or(Term::Unreadable);
    if scripts.is_empty() {
        base
    } else {
        Term::Scripted {
            base: Box::new(base),
            scripts,
        }
    }
}

fn juxtaposed(node: &SyntaxNode) -> Term {
    let mut factors: Vec<Term> = Vec::new();
    let mut adjacent = false;
    for element in node.children_with_tokens() {
        let SyntaxElement::Node(child) = element else {
            adjacent = false;
            continue;
        };
        let read = term(&child);
        let applies = adjacent
            && matches!(child.kind(), SyntaxKind::CommExpr | SyntaxKind::ParenExpr)
            && matches!(factors.last(), Some(Term::Name(_) | Term::Scripted { .. }));
        if applies {
            let head = factors.pop().expect("checked above");
            let (square, args) = match read {
                Term::Bracket { args, .. } => (true, args),
                Term::Paren(args) => (false, args),
                other => (false, vec![other]),
            };
            factors.push(Term::Apply {
                head: Box::new(head),
                square,
                args,
            });
        } else {
            factors.push(read);
        }
        adjacent = true;
    }
    product(factors)
}

fn braket(node: &SyntaxNode) -> Term {
    let elements: Vec<SyntaxElement> = node.significant_children();
    let kind = |at: usize| elements.get(at).and_then(|e| e.kind().as_token());
    let last = elements.len().saturating_sub(1);
    let label = |run: &[SyntaxElement]| pieces(run);
    if kind(0) == Some(TokenKind::Pipe) {
        let inner = &elements[1..last.max(1)];
        return match kind(last) {
            Some(TokenKind::Pipe) if last > 0 => Term::Norm(label(inner)),
            Some(TokenKind::RAngle) => Term::Braket {
                bra: None,
                operator: None,
                ket: Some(label(inner)),
            },
            _ => Term::Unreadable,
        };
    }
    if kind(0) != Some(TokenKind::LAngle) {
        return Term::Unreadable;
    }
    let bars: Vec<usize> = (1..elements.len())
        .filter(|&at| kind(at) == Some(TokenKind::Pipe))
        .collect();
    let closed = kind(last) == Some(TokenKind::RAngle);
    match (bars.as_slice(), closed) {
        ([], true) => Term::Braket {
            bra: None,
            operator: Some(Box::new(product(pieces(&elements[1..last])))),
            ket: None,
        },
        ([bar], false) if *bar == last => Term::Braket {
            bra: Some(label(&elements[1..last])),
            operator: None,
            ket: None,
        },
        ([bar], true) => Term::Braket {
            bra: Some(label(&elements[1..*bar])),
            operator: None,
            ket: Some(label(&elements[bar + 1..last])),
        },
        ([first, .., second], true) => Term::Braket {
            bra: Some(label(&elements[1..*first])),
            operator: Some(Box::new(product(pieces(&elements[first + 1..*second])))),
            ket: Some(label(&elements[second + 1..last])),
        },
        _ => Term::Unreadable,
    }
}

/// The term an expression node says.
pub fn term(node: &SyntaxNode) -> Term {
    match node.kind() {
        SyntaxKind::Operand => {
            let children = node.children();
            match children.as_slice() {
                [only] => term(only),
                _ => Term::Unreadable,
            }
        }
        SyntaxKind::NumberLit => Term::Number(super::spelled(node)),
        SyntaxKind::StringLit => Term::Text(node.trimmed_text().trim_matches('"').into()),
        SyntaxKind::NameRef => product(pieces(&node.children_with_tokens())),
        SyntaxKind::PostfixAtom => scripted(node),
        SyntaxKind::JuxtaposeExpr => juxtaposed(node),
        SyntaxKind::UnaryExpr => {
            let negative = node
                .significant_children()
                .first()
                .is_some_and(|e| e.kind() == SyntaxKind::Token(TokenKind::Minus));
            let Some(inner) = node.children().first().map(term) else {
                return node
                    .significant_children()
                    .first()
                    .and_then(SyntaxElement::as_token)
                    .map_or(Term::Unreadable, |sign| Term::Word(sign.text().into()));
            };
            if negative {
                Term::Negate(Box::new(inner))
            } else {
                inner
            }
        }
        SyntaxKind::BinaryExpr => {
            let children = node.children();
            let sign = node
                .significant_children()
                .iter()
                .filter_map(|e| e.as_token().map(SyntaxToken::kind))
                .find_map(operator);
            match (children.as_slice(), sign) {
                ([lhs, rhs], Some(operator)) => Term::Binary {
                    operator,
                    lhs: Box::new(term(lhs)),
                    rhs: Box::new(term(rhs)),
                },
                _ => Term::Unreadable,
            }
        }
        SyntaxKind::SumExpr | SyntaxKind::ProdExpr => {
            let mut binders = Vec::new();
            let mut body = None;
            for child in node.children() {
                if child.kind() == SyntaxKind::SubscriptArg && body.is_none() {
                    binders = script(&child);
                } else {
                    body = Some(Box::new(term(&child)));
                }
            }
            Term::Big {
                product: node.kind() == SyntaxKind::ProdExpr,
                binders,
                body,
            }
        }
        SyntaxKind::CommExpr => Term::Bracket {
            args: node.children().iter().map(term).collect(),
            anti: node
                .significant_children()
                .last()
                .is_some_and(|e| e.kind() == SyntaxKind::Token(TokenKind::RBracketPlus)),
        },
        SyntaxKind::ParenExpr => Term::Paren(entries(&inside(
            node,
            &[TokenKind::LParen],
            &[TokenKind::RParen],
        ))),
        SyntaxKind::SetLiteral => Term::Set(entries(&inside(
            node,
            &[TokenKind::LBrace],
            &[TokenKind::RBrace],
        ))),
        SyntaxKind::BraketExpr => braket(node),
        SyntaxKind::CombinatorExpr | SyntaxKind::BridgeExpr => Term::Construction(
            node.significant_children()
                .iter()
                .map(|element| match element {
                    SyntaxElement::Token(word) => Term::Word(word.text().into()),
                    SyntaxElement::Node(operand) if operand.kind() == SyntaxKind::BridgeOperand => {
                        match operand.children().as_slice() {
                            [only] => term(only),
                            _ => Term::Name(super::spelled(operand)),
                        }
                    }
                    SyntaxElement::Node(operand) => term(operand),
                })
                .collect(),
        ),
        _ => Term::Unreadable,
    }
}

#[cfg(test)]
mod tests {
    use super::{Operator, Relation, Script, Term};
    use crate::ast::statement::{Clause, theorem};
    use crate::span::FileId;

    fn read(source: &str) -> Term {
        let source = format!("theorem t:\n  define X ≔ {source}\n");
        let parsed = crate::parse(&source, FileId(0));
        assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
        let theorem = theorem(&parsed.syntax().children().remove(0)).unwrap();
        match theorem.clauses.into_iter().next() {
            Some(Clause::Definition { value, .. }) => value,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_product_sign_separates_names() {
        assert_eq!(
            read("i·a"),
            Term::Binary {
                operator: Operator::Dot,
                lhs: Box::new(name("i")),
                rhs: Box::new(name("a")),
            }
        );
    }

    fn name(text: &str) -> Term {
        Term::Name(text.into())
    }

    fn label(args: &[Term]) -> Term {
        Term::Apply {
            head: Box::new(name("F")),
            square: true,
            args: args.to_vec(),
        }
    }

    #[test]
    fn a_normalised_sum_keeps_its_binders_and_body() {
        let Term::Binary {
            operator: Operator::Divide,
            lhs,
            rhs,
        } = read("1/|H| Σ_{h₁, h₂ ∈ H} F[h₁, h₂]")
        else {
            panic!("not a quotient");
        };
        assert_eq!(*lhs, Term::Number("1".into()));
        let [
            Term::Norm(of),
            Term::Big {
                product: false,
                binders,
                body,
            },
        ] = rhs.factors()
        else {
            panic!("{rhs:?}");
        };
        assert_eq!(of.as_slice(), [name("H")]);
        let bound = Term::binders(binders);
        let [binder] = bound.as_slice() else {
            panic!("{binders:?}");
        };
        assert_eq!(binder.variables, [&name("h₁"), &name("h₂")]);
        assert_eq!(binder.range, Some((Relation::In, &name("H"))));
        assert_eq!(body.as_deref(), Some(&label(&[name("h₁"), name("h₂")])));
    }

    #[test]
    fn binders_with_their_own_ranges_stay_apart() {
        let Term::Apply { args, .. } = read("ground[Σ_{x ∈ K,y ∈ G} F[x,y]]") else {
            panic!("not an application");
        };
        let [Term::Big { binders, .. }] = args.as_slice() else {
            panic!("{args:?}");
        };
        let ranges: Vec<_> = Term::binders(binders)
            .iter()
            .map(|b| (b.variables.clone(), b.range))
            .collect();
        assert_eq!(
            ranges,
            [
                (vec![&name("x")], Some((Relation::In, &name("K")))),
                (vec![&name("y")], Some((Relation::In, &name("G")))),
            ]
        );
    }

    #[test]
    fn scripts_applications_and_brackets_are_told_apart() {
        let scripted = |base: &str, sub: &str, sup: &str| Term::Scripted {
            base: Box::new(name(base)),
            scripts: vec![Script::Sub(vec![name(sub)]), Script::Sup(vec![name(sup)])],
        };
        assert_eq!(read("A_v^K"), scripted("A", "v", "K"));
        assert_eq!(
            read("[A_v^K, T_l^K]"),
            Term::Bracket {
                args: vec![scripted("A", "v", "K"), scripted("T", "l", "K")],
                anti: false,
            }
        );
        assert_eq!(
            read("g⁻¹ h"),
            Term::Product(vec![
                Term::Scripted {
                    base: Box::new(name("g")),
                    scripts: vec![Script::Sup(vec![Term::Negate(Box::new(Term::Number(
                        "1".into()
                    )))])],
                },
                name("h"),
            ])
        );
        assert_eq!(
            read("alt_μ(a, b) F[g h, k]"),
            Term::Product(vec![
                Term::Apply {
                    head: Box::new(Term::Scripted {
                        base: Box::new(name("alt")),
                        scripts: vec![Script::Sub(vec![name("μ")])],
                    }),
                    square: false,
                    args: vec![name("a"), name("b")],
                },
                label(&[Term::Product(vec![name("g"), name("h")]), name("k")]),
            ])
        );
        assert_eq!(
            read("−S[a]"),
            Term::Negate(Box::new(Term::Apply {
                head: Box::new(name("S")),
                square: true,
                args: vec![name("a")],
            }))
        );
        assert_eq!(
            read("|a⟩⟨b|"),
            Term::Product(vec![
                Term::Braket {
                    bra: None,
                    operator: None,
                    ket: Some(vec![name("a")]),
                },
                Term::Braket {
                    bra: Some(vec![name("b")]),
                    operator: None,
                    ket: None,
                },
            ])
        );
    }

    #[test]
    fn a_product_over_words_is_one_flat_binder() {
        let Term::Big {
            product: true,
            binders,
            ..
        } = read("∏_{l out of v} T_l")
        else {
            panic!("not a product");
        };
        assert_eq!(
            binders,
            [Term::Product(vec![
                name("l"),
                name("out"),
                Term::Word("of".into()),
                name("v"),
            ])]
        );
    }
}

#[cfg(test)]
mod reading {
    use super::*;

    #[test]
    fn spellings_read_as_terms() {
        let field = read("c_{kσ}");
        let (base, sub) = field.subscripted().unwrap();
        assert_eq!((base, sub), ("c", &[Term::Name("kσ".into())][..]));
        assert_eq!(read("E_↑").subscripted().unwrap().0, "E");
        assert!(matches!(
            read("3−i"),
            Term::Binary {
                operator: Operator::Subtract,
                ..
            }
        ));
        assert!(matches!(
            read("sites(Λ)"),
            Term::Apply { square: false, .. }
        ));
        assert_eq!(read("∂p").boundary_of(), Some("p"));
        assert_eq!(read("0.25").decimal(), Some((1, 4)));
        assert_eq!(read("6").decimal(), Some((6, 1)));
        assert_eq!(read("σᶻ_i").base_name(), Some("σ"));
        assert_eq!(read("¾").decimal(), Some((3, 4)));
    }
}
