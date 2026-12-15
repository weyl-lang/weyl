//! The surface syntax of exact statements: theorem
//! declarations, and the ribbon-algebra terms and equations shared with `solve`.
//!
//! ```text
//! theorem ssb_boundary:
//!   for all G : finite group,  H : subgroup of G
//!   define A ≔ 1/|H| Σ_{h₁, h₂ ∈ H} F[h₁, h₂]
//!   define Ω ≔ 1/|G| Σ_{h ∈ G} F[1, h]
//!   claim  A A = A
//!   claim  S[A] = A   and   T[A] = A
//!   prove automatically within 2 h
//!   falsify on G ∈ {S₃, D₄, Q₈, A₄}
//! ```

use crate::ir::{Claim, GroupTerm, Kind, Param, ProofSource, Prop, SumTerm, Term, Theorem};

/// Why a text is not an exact statement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub message: String,
    /// The name that is not bound, when that is the problem.
    pub unbound: Option<String>,
    /// A parameter was given something that is not a kind.
    pub not_a_kind: bool,
}

impl ParseError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            unbound: None,
            not_a_kind: false,
        }
    }

    fn unbound(name: &str, what: &str) -> Self {
        Self {
            message: format!("`{name}` is not {what}"),
            unbound: Some(name.to_string()),
            not_a_kind: false,
        }
    }
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
    Ident(String),
    Number(u64),
    Text(String),
    LBracket,
    RBracket,
    LParen,
    RParen,
    LBrace,
    RBrace,
    Comma,
    Colon,
    Eq,
    Inverse,
    Slash,
    Bar,
    Sigma,
    Underscore,
    In,
    Define,
}

fn tokenize(text: &str) -> Result<Vec<Tok>, ParseError> {
    let chars: Vec<char> = text.chars().collect();
    let ident_start = |c: char| c.is_alphabetic() && c != 'Σ' && c != '∑';
    let ident_rest = |c: char| {
        c.is_alphanumeric() && c != 'Σ' || ('₀'..='₉').contains(&c) || c == '\'' || c == '′'
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let single = match c {
            '[' => Some(Tok::LBracket),
            ']' => Some(Tok::RBracket),
            '(' => Some(Tok::LParen),
            ')' => Some(Tok::RParen),
            '{' => Some(Tok::LBrace),
            '}' => Some(Tok::RBrace),
            ',' => Some(Tok::Comma),
            '=' => Some(Tok::Eq),
            '/' => Some(Tok::Slash),
            '|' => Some(Tok::Bar),
            'Σ' | '∑' => Some(Tok::Sigma),
            '_' => Some(Tok::Underscore),
            '∈' => Some(Tok::In),
            '≔' => Some(Tok::Define),
            '·' | '*' => {
                // An explicit product sign is the same as juxtaposition.
                i += 1;
                continue;
            }
            _ => None,
        };
        if let Some(tok) = single {
            out.push(tok);
            i += 1;
        } else if c.is_whitespace() {
            i += 1;
        } else if c == ':' {
            if chars.get(i + 1) == Some(&'=') {
                out.push(Tok::Define);
                i += 2;
            } else {
                out.push(Tok::Colon);
                i += 1;
            }
        } else if c == '⁻' && chars.get(i + 1) == Some(&'¹') {
            out.push(Tok::Inverse);
            i += 2;
        } else if c == '"' {
            let end = chars[i + 1..]
                .iter()
                .position(|c| *c == '"')
                .ok_or_else(|| ParseError::new("unterminated string"))?;
            out.push(Tok::Text(chars[i + 1..i + 1 + end].iter().collect()));
            i += end + 2;
        } else if c.is_ascii_digit() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            let digits: String = chars[start..i].iter().collect();
            out.push(Tok::Number(
                digits
                    .parse()
                    .map_err(|_| ParseError::new("a number is too large"))?,
            ));
        } else if ident_start(c) {
            let start = i;
            i += 1;
            while i < chars.len() && ident_rest(chars[i]) {
                i += 1;
            }
            out.push(Tok::Ident(chars[start..i].iter().collect()));
        } else {
            return Err(ParseError::new(format!("unexpected character `{c}`")));
        }
    }
    Ok(out)
}

/// What names mean while a term is parsed.
#[derive(Debug, Clone, Default)]
pub struct Scope {
    pub group: String,
    pub subgroups: Vec<String>,
    /// Quantified group elements.
    pub elements: Vec<String>,
    /// Names introduced by `define`, with their terms.
    pub defines: Vec<(String, Term)>,
    /// Unknown elements (in `solve` statements).
    pub unknowns: Vec<String>,
    /// Cocycle parameters.
    pub cocycles: Vec<String>,
}

struct Parser<'a> {
    toks: &'a [Tok],
    pos: usize,
    scope: &'a Scope,
    bound: Vec<(String, String)>,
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

    fn expect(&mut self, tok: Tok, what: &str) -> Result<(), ParseError> {
        if self.eat(&tok) {
            Ok(())
        } else {
            Err(ParseError::new(format!("expected {what}")))
        }
    }

    fn ident(&mut self, what: &str) -> Result<String, ParseError> {
        match self.peek() {
            Some(Tok::Ident(name)) => {
                let name = name.clone();
                self.pos += 1;
                Ok(name)
            }
            _ => Err(ParseError::new(format!("expected {what}"))),
        }
    }

    fn is_element(&self, name: &str) -> bool {
        self.scope.elements.iter().any(|e| e == name) || self.bound.iter().any(|(b, _)| b == name)
    }

    fn is_domain(&self, name: &str) -> bool {
        name == self.scope.group || self.scope.subgroups.iter().any(|s| s == name)
    }

    fn group_atom(&mut self) -> Result<GroupTerm, ParseError> {
        let mut atom = match self.peek().cloned() {
            Some(Tok::Number(1)) => {
                self.pos += 1;
                GroupTerm::One
            }
            Some(Tok::Ident(name)) => {
                if !self.is_element(&name) {
                    return Err(ParseError::unbound(&name, "a group element in scope"));
                }
                self.pos += 1;
                GroupTerm::Var(name)
            }
            Some(Tok::LParen) => {
                self.pos += 1;
                let inner = self.group_product()?;
                self.expect(Tok::RParen, "`)`")?;
                inner
            }
            _ => return Err(ParseError::new("expected a group element")),
        };
        while self.eat(&Tok::Inverse) {
            atom = atom.inv();
        }
        Ok(atom)
    }

    fn group_product(&mut self) -> Result<GroupTerm, ParseError> {
        let mut product = self.group_atom()?;
        while matches!(
            self.peek(),
            Some(Tok::Number(1) | Tok::Ident(_) | Tok::LParen)
        ) {
            product = product.times(self.group_atom()?);
        }
        Ok(product)
    }

    fn sum(&mut self, inv_card: Option<String>) -> Result<Term, ParseError> {
        self.expect(Tok::Sigma, "`Σ`")?;
        self.expect(Tok::Underscore, "`_{…}` after `Σ`")?;
        self.expect(Tok::LBrace, "`{`")?;
        let mut binders: Vec<(String, String)> = Vec::new();
        loop {
            let mut vars = vec![self.ident("a summation variable")?];
            while self.eat(&Tok::Comma) {
                vars.push(self.ident("a summation variable")?);
            }
            self.expect(Tok::In, "`∈`")?;
            let domain = self.ident("a group or subgroup")?;
            if !self.is_domain(&domain) {
                return Err(ParseError::unbound(
                    &domain,
                    "a group or subgroup parameter",
                ));
            }
            binders.extend(vars.into_iter().map(|v| (v, domain.clone())));
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        self.expect(Tok::RBrace, "`}`")?;
        let depth = self.bound.len();
        self.bound.extend(binders.iter().cloned());
        let body = (|| {
            // `alt_μ(h₁, h₂)` in front of the basis element.
            let mut alt = None;
            if matches!(self.peek(), Some(Tok::Ident(w)) if w == "alt")
                && self.toks.get(self.pos + 1) == Some(&Tok::Underscore)
            {
                self.pos += 2;
                let mu = self.ident("a cocycle after `alt_`")?;
                if !self.scope.cocycles.contains(&mu) {
                    return Err(ParseError::unbound(&mu, "a cocycle parameter"));
                }
                self.expect(Tok::LParen, "`(`")?;
                let a = self.group_product()?;
                self.expect(Tok::Comma, "`,` in `alt_μ(a, b)`")?;
                let b = self.group_product()?;
                self.expect(Tok::RParen, "`)`")?;
                alt = Some((mu, a, b));
            }
            Ok((alt, self.factor()?))
        })();
        self.bound.truncate(depth);
        let (alt, body) = body?;
        match body {
            Term::Label(g, h) => Ok(Term::Sum(Box::new(SumTerm {
                inv_card,
                binders,
                alt,
                g,
                h,
            }))),
            other => Err(ParseError::new(format!(
                "a sum runs over basis elements `F[g, h]`, not `{other}`"
            ))),
        }
    }

    fn factor(&mut self) -> Result<Term, ParseError> {
        match self.peek().cloned() {
            Some(Tok::Sigma) => self.sum(None),
            Some(Tok::Number(1)) => {
                // 1/|N| Σ …
                self.pos += 1;
                self.expect(
                    Tok::Slash,
                    "`/` (a term cannot start with a number other than `1/|…|`)",
                )?;
                self.expect(Tok::Bar, "`|`")?;
                let name = self.ident("a group or subgroup")?;
                if !self.is_domain(&name) {
                    return Err(ParseError::unbound(&name, "a group or subgroup parameter"));
                }
                self.expect(Tok::Bar, "`|`")?;
                self.sum(Some(name))
            }
            Some(Tok::LParen) => {
                self.pos += 1;
                let inner = self.product()?;
                self.expect(Tok::RParen, "`)`")?;
                Ok(inner)
            }
            Some(Tok::Ident(name)) => {
                self.pos += 1;
                let defined = self.scope.defines.iter().rev().find(|(n, _)| *n == name);
                let bracket = self.peek() == Some(&Tok::LBracket);
                match (name.as_str(), bracket, defined) {
                    (_, false, Some((_, term))) => Ok(term.clone()),
                    ("ground", true, _) if !self.scope.unknowns.is_empty() => {
                        self.pos += 1;
                        let inner = self.product()?;
                        self.expect(Tok::RBracket, "`]`")?;
                        Ok(Term::Ground(Box::new(inner)))
                    }
                    ("S" | "T", true, _) => {
                        self.pos += 1;
                        let inner = self.product()?;
                        self.expect(Tok::RBracket, "`]`")?;
                        Ok(if name == "S" { inner.s() } else { inner.t() })
                    }
                    ("F", true, _) => {
                        self.pos += 1;
                        let g = self.group_product()?;
                        self.expect(Tok::Comma, "`,` in `F[g, h]`")?;
                        let h = self.group_product()?;
                        self.expect(Tok::RBracket, "`]`")?;
                        Ok(Term::Label(g, h))
                    }
                    ("A", true, None) => {
                        self.pos += 1;
                        let subgroup = self.ident("a subgroup")?;
                        if !self.scope.subgroups.contains(&subgroup) {
                            return Err(ParseError::unbound(&subgroup, "a subgroup parameter"));
                        }
                        self.expect(Tok::RBracket, "`]`")?;
                        Ok(Term::Boundary(subgroup))
                    }
                    _ if self.scope.unknowns.contains(&name) => Ok(Term::Unknown(name)),
                    ("Ω", _, None) => Ok(Term::Vacuum),
                    _ => Err(ParseError::unbound(&name, "a defined ribbon element")),
                }
            }
            _ => Err(ParseError::new("expected a ribbon term")),
        }
    }

    fn product(&mut self) -> Result<Term, ParseError> {
        let mut product = self.factor()?;
        while matches!(
            self.peek(),
            Some(Tok::Ident(_) | Tok::LParen | Tok::Sigma | Tok::Number(1))
        ) {
            product = product.times(self.factor()?);
        }
        Ok(product)
    }
}

fn parse_with<T>(
    toks: &[Tok],
    scope: &Scope,
    f: impl FnOnce(&mut Parser<'_>) -> Result<T, ParseError>,
) -> Result<T, ParseError> {
    let mut parser = Parser {
        toks,
        pos: 0,
        scope,
        bound: Vec::new(),
    };
    let value = f(&mut parser)?;
    if parser.pos != toks.len() {
        return Err(ParseError::new("unexpected trailing input"));
    }
    Ok(value)
}

fn equation(toks: &[Tok], scope: &Scope) -> Result<Prop, ParseError> {
    let mut depth = 0i32;
    let at = toks
        .iter()
        .position(|t| {
            match t {
                Tok::LBracket | Tok::LParen | Tok::LBrace => depth += 1,
                Tok::RBracket | Tok::RParen | Tok::RBrace => depth -= 1,
                _ => {}
            }
            depth == 0 && *t == Tok::Eq
        })
        .ok_or_else(|| ParseError::new("expected an equation `… = …`"))?;
    let (lhs, rhs) = (&toks[..at], &toks[at + 1..]);
    // An equation between group elements, if both sides are; otherwise between ribbon terms.
    let group = |side: &[Tok]| parse_with(side, scope, |p| p.group_product());
    if let (Ok(a), Ok(b)) = (group(lhs), group(rhs)) {
        return Ok(Prop::GroupEq(a, b));
    }
    let ribbon = |side: &[Tok]| parse_with(side, scope, |p| p.product());
    let (a, b) = (ribbon(lhs)?, ribbon(rhs)?);
    if a.sort() != b.sort() {
        return Err(ParseError::new(
            "an equation between a basis label and an algebra element",
        ));
    }
    a.sort().map_err(ParseError::new)?;
    Ok(Prop::Eq(a, b))
}

/// Parse an equation between ribbon terms or between group elements.
pub fn parse_equation(text: &str, scope: &Scope) -> Result<Prop, ParseError> {
    equation(&tokenize(text)?, scope)
}

/// Parse a ribbon term.
pub fn parse_term(text: &str, scope: &Scope) -> Result<Term, ParseError> {
    parse_with(&tokenize(text)?, scope, |p| p.product())
}

fn split_on_word<'a>(toks: &'a [Tok], word: &str) -> Vec<&'a [Tok]> {
    toks.split(|t| matches!(t, Tok::Ident(w) if w == word))
        .collect()
}

fn split_top_level_commas(toks: &[Tok]) -> Vec<&[Tok]> {
    let mut depth = 0i32;
    toks.split(|t| {
        match t {
            Tok::LBracket | Tok::LParen | Tok::LBrace => depth += 1,
            Tok::RBracket | Tok::RParen | Tok::RBrace => depth -= 1,
            _ => {}
        }
        depth == 0 && *t == Tok::Comma
    })
    .collect()
}

/// Split a list of equations at top-level commas and the word `and`.
pub fn parse_equations(text: &str, scope: &Scope) -> Result<Vec<Prop>, ParseError> {
    let toks = tokenize(text)?;
    let mut out = Vec::new();
    for part in split_top_level_commas(&toks) {
        for piece in split_on_word(part, "and") {
            if !piece.is_empty() {
                out.push(equation(piece, scope)?);
            }
        }
    }
    Ok(out)
}

const CLAUSES: [&str; 6] = ["for all", "define", "claim", "prove", "by", "falsify"];

fn duration_minutes(toks: &[Tok]) -> Result<u32, ParseError> {
    match toks {
        [Tok::Number(n), Tok::Ident(unit)] => {
            let per = match unit.as_str() {
                "h" | "hour" | "hours" => 60,
                "min" | "minute" | "minutes" => 1,
                _ => {
                    return Err(ParseError::new(format!(
                        "`{unit}` is not a unit of time (h, min)"
                    )));
                }
            };
            u32::try_from(n * per)
                .map_err(|_| ParseError::new("a proof budget that long is not representable"))
        }
        _ => Err(ParseError::new("expected a duration such as `2 h`")),
    }
}

/// Parse a theorem declaration. `default_name` names a theorem written without one.
pub fn parse_theorem(text: &str, default_name: &str) -> Result<Theorem, ParseError> {
    let text = text.trim();
    let body = text
        .strip_prefix("theorem")
        .ok_or_else(|| ParseError::new("a theorem starts with `theorem`"))?;
    // Comments run from `--` to the end of the line.
    let lines: Vec<&str> = body
        .lines()
        .map(|l| l.split("--").next().unwrap_or("").trim())
        .collect();
    // The header: `NAME:` on the first line, or nothing.
    let first = lines.first().copied().unwrap_or("");
    let (name, rest_of_first) = match first.split_once(':') {
        Some((head, tail))
            if !head.trim().is_empty()
                && head.split_whitespace().count() == 1
                && !head.contains("for") =>
        {
            (head.trim().to_string(), tail.trim())
        }
        _ => (default_name.to_string(), first),
    };
    // Group the lines into clauses.
    let mut clauses: Vec<(&str, String)> = Vec::new();
    for line in std::iter::once(rest_of_first).chain(lines.iter().skip(1).copied()) {
        if line.is_empty() {
            continue;
        }
        match CLAUSES
            .iter()
            .find(|c| line.starts_with(**c) && !line[c.len()..].starts_with(char::is_alphanumeric))
        {
            Some(clause) => clauses.push((clause, line[clause.len()..].trim().to_string())),
            None => match clauses.last_mut() {
                Some((_, text)) => {
                    text.push(' ');
                    text.push_str(line);
                }
                None => {
                    return Err(ParseError::new(format!(
                        "expected `for all …`, found `{line}`"
                    )));
                }
            },
        }
    }

    let mut theorem = Theorem {
        name,
        params: Vec::new(),
        claims: Vec::new(),
        proof: ProofSource::Auto { minutes: 60 },
        falsify: Vec::new(),
    };
    let mut scope = Scope::default();
    let mut proof_given = false;
    for (clause, text) in clauses {
        if clause != "for all" && scope.group.is_empty() {
            return Err(ParseError::new(
                "a theorem needs `for all G : finite group` before anything else",
            ));
        }
        match clause {
            "for all" => {
                if !theorem.params.is_empty() {
                    return Err(ParseError::new("a theorem has one `for all` clause"));
                }
                for part in text.split(',') {
                    let (param, kind) = part.split_once(':').ok_or_else(|| ParseError {
                        message: format!(
                            "`{}` does not say what it ranges over; write `G : finite group`",
                            part.trim()
                        ),
                        unbound: None,
                        not_a_kind: true,
                    })?;
                    let param = param.trim().to_string();
                    let kind_text = kind.split_whitespace().collect::<Vec<_>>().join(" ");
                    let kind = if kind_text == "finite group" {
                        scope.group = param.clone();
                        Kind::FiniteGroup
                    } else if let Some(of) = kind_text.strip_prefix("subgroup of ") {
                        scope.subgroups.push(param.clone());
                        Kind::SubgroupOf(of.trim().to_string())
                    } else if let Some(of) = kind_text.strip_prefix("abelian subgroup of ") {
                        scope.subgroups.push(param.clone());
                        Kind::AbelianSubgroupOf(of.trim().to_string())
                    } else if let Some(on) = kind_text
                        .strip_prefix("2-cocycle on ")
                        .and_then(|r| r.strip_suffix(" valued in U(1)"))
                    {
                        scope.cocycles.push(param.clone());
                        Kind::Cocycle(on.trim().to_string())
                    } else if kind_text == "fusion category" {
                        Kind::FusionCategory
                    } else if kind_text == "Topo" || kind_text == "modular tensor category" {
                        Kind::Topo
                    } else if let Some(of) = kind_text
                        .strip_prefix("LagAlg in ")
                        .or_else(|| kind_text.strip_prefix("Lagrangian algebra in "))
                    {
                        Kind::LagAlg(of.trim().to_string())
                    } else {
                        return Err(ParseError {
                            message: format!(
                                "`{kind_text}` is not a kind a theorem can quantify over (finite group, subgroup of G, abelian subgroup of G, 2-cocycle on H valued in U(1), fusion category, Topo, LagAlg in C)"
                            ),
                            unbound: None,
                            not_a_kind: true,
                        });
                    };
                    theorem.params.push(Param { name: param, kind });
                }
            }
            "define" => {
                let toks = tokenize(&text)?;
                let (Some(Tok::Ident(name)), Some(Tok::Define)) = (toks.first(), toks.get(1))
                else {
                    return Err(ParseError::new("expected `define NAME ≔ term`"));
                };
                let term = parse_with(&toks[2..], &scope, |p| p.product())?;
                scope.defines.push((name.clone(), term));
            }
            "claim" => {
                let toks = tokenize(&text)?;
                let mut inner = scope.clone();
                let mut hypotheses = Vec::new();
                let mut rest: &[Tok] = &toks;
                if matches!(toks.as_slice(), [Tok::Ident(a), Tok::Ident(b), ..] if a == "for" && b == "all")
                {
                    let colon = toks.iter().position(|t| *t == Tok::Colon).ok_or_else(|| {
                        ParseError::new("expected `:` after the quantifier of a claim")
                    })?;
                    let prefix = &toks[2..colon];
                    let with = prefix
                        .iter()
                        .position(|t| matches!(t, Tok::Ident(w) if w == "with"))
                        .unwrap_or(prefix.len());
                    let quantifier = &prefix[..with];
                    let at = quantifier
                        .iter()
                        .position(|t| *t == Tok::In)
                        .ok_or_else(|| ParseError::new("expected `for all g, h ∈ G`"))?;
                    for t in &quantifier[..at] {
                        match t {
                            Tok::Ident(v) => inner.elements.push(v.clone()),
                            Tok::Comma => {}
                            _ => return Err(ParseError::new("expected element names before `∈`")),
                        }
                    }
                    match &quantifier[at + 1..] {
                        [Tok::Ident(g)] if *g == scope.group => {}
                        _ => {
                            return Err(ParseError::new(format!(
                                "claims quantify over elements of `{}`",
                                scope.group
                            )));
                        }
                    }
                    if with < prefix.len() {
                        for piece in split_on_word(&prefix[with + 1..], "and") {
                            hypotheses.push(equation(piece, &inner)?);
                        }
                    }
                    rest = &toks[colon + 1..];
                }
                for piece in split_on_word(rest, "and") {
                    let conclusion = equation(piece, &inner)?;
                    theorem.claims.push(Claim {
                        name: format!("claim{}", theorem.claims.len() + 1),
                        elements: inner.elements.clone(),
                        hypotheses: hypotheses.clone(),
                        conclusion,
                    });
                }
            }
            "prove" | "by" => {
                if proof_given {
                    return Err(ParseError::new("a theorem has one proof clause"));
                }
                proof_given = true;
                let toks = tokenize(&text)?;
                let word = |i: usize, w: &str| matches!(toks.get(i), Some(Tok::Ident(x)) if x == w);
                theorem.proof = if clause == "prove" && word(0, "automatically") {
                    match toks.len() {
                        1 => ProofSource::Auto { minutes: 60 },
                        _ if word(1, "within") => ProofSource::Auto {
                            minutes: duration_minutes(&toks[2..])?,
                        },
                        _ => {
                            return Err(ParseError::new(
                                "expected `prove automatically within <duration>`",
                            ));
                        }
                    }
                } else if clause == "by" && word(0, "axiom") && word(1, "cite") {
                    match &toks[2..] {
                        [Tok::LParen, Tok::Text(cite), Tok::RParen] => {
                            ProofSource::Axiom { cite: cite.clone() }
                        }
                        _ => return Err(ParseError::new("expected `by axiom cite(\"…\")`")),
                    }
                } else if clause == "by" && word(0, "lean") {
                    match &toks[1..] {
                        [Tok::Text(path)] => ProofSource::LeanFile { path: path.clone() },
                        _ => return Err(ParseError::new("expected `by lean \"path/Foo.lean\"`")),
                    }
                } else {
                    return Err(ParseError::new(
                        "expected `prove automatically within <duration>`, `by axiom cite(\"…\")`, or `by lean \"path/Foo.lean\"`",
                    ));
                };
            }
            "falsify" => {
                // Instance names may contain `×`; the clause is read as text.
                let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
                let inside = flat
                    .strip_prefix(&format!("on {} ∈ {{", scope.group))
                    .and_then(|rest| rest.strip_suffix('}'))
                    .ok_or_else(|| {
                        ParseError::new(format!("expected `falsify on {} ∈ {{…}}`", scope.group))
                    })?;
                theorem.falsify = inside
                    .split(',')
                    .map(|n| n.trim().to_string())
                    .filter(|n| !n.is_empty())
                    .collect();
            }
            _ => unreachable!("only listed clauses are collected"),
        }
    }
    if theorem.params.is_empty() {
        return Err(ParseError::new(
            "a theorem needs `for all G : finite group`",
        ));
    }
    theorem.validate().map_err(ParseError::new)?;
    Ok(theorem)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library;

    const SSB: &str = "theorem ssb_boundary:
  for all G : finite group,  H : subgroup of G
  define A ≔ 1/|H| Σ_{h₁, h₂ ∈ H} F[h₁, h₂]        -- F[g, h] 是 Ribbon(G) 的基
  define Ω ≔ 1/|G| Σ_{h ∈ G} F[1, h]
  claim  A A = A
  claim  A Ω = Ω
  claim  S[A] = A   and   T[A] = A
  prove automatically within 2 h
  falsify on G ∈ {S₃, D₄, Q₈, A₄}";

    #[test]
    fn the_design_example_parses() {
        let theorem = parse_theorem(SSB, "unnamed").unwrap();
        assert_eq!(theorem.name, "ssb_boundary");
        assert_eq!(theorem.params.len(), 2);
        assert_eq!(theorem.claims.len(), 4);
        assert_eq!(theorem.proof, ProofSource::Auto { minutes: 120 });
        assert_eq!(theorem.falsify, ["S₃", "D₄", "Q₈", "A₄"]);
        // The definitions are substituted: the claims speak about the sums as written.
        let text = theorem.claims[0].conclusion.to_string();
        assert_eq!(
            text,
            "1/|H| Σ_{h₁, h₂ ∈ H} F[h₁, h₂] 1/|H| Σ_{h₁, h₂ ∈ H} F[h₁, h₂] = 1/|H| Σ_{h₁, h₂ ∈ H} F[h₁, h₂]"
        );
        assert!(
            theorem.claims[1]
                .conclusion
                .to_string()
                .ends_with("= 1/|G| Σ_{h ∈ G} F[1, h]")
        );
        assert!(
            theorem.claims[3]
                .conclusion
                .to_string()
                .starts_with("T[1/|H| Σ")
        );
    }

    #[test]
    fn printed_theorems_parse_back() {
        for theorem in library::all() {
            let text = theorem.to_string();
            let parsed = parse_theorem(&text, "unnamed")
                .unwrap_or_else(|e| panic!("{}: {e}\n{text}", theorem.name));
            assert_eq!(parsed.params, theorem.params);
            assert_eq!(parsed.falsify, theorem.falsify);
            assert_eq!(parsed.proof, theorem.proof);
            let props = |t: &Theorem| -> Vec<(Vec<Prop>, Prop)> {
                t.claims
                    .iter()
                    .map(|c| (c.hypotheses.clone(), c.conclusion.clone()))
                    .collect()
            };
            assert_eq!(props(&parsed), props(&theorem), "{}", theorem.name);
        }
    }

    #[test]
    fn group_terms_and_scopes() {
        let scope = Scope {
            group: "G".to_string(),
            elements: vec!["g".to_string(), "h".to_string()],
            ..Scope::default()
        };
        assert_eq!(
            parse_equation("g h = h g", &scope).unwrap(),
            Prop::GroupEq(
                GroupTerm::var("g").times(GroupTerm::var("h")),
                GroupTerm::var("h").times(GroupTerm::var("g"))
            )
        );
        assert_eq!(
            parse_term("S[T[F[g⁻¹, (g h)⁻¹ 1]]]", &scope)
                .unwrap()
                .to_string(),
            "S[T[F[g⁻¹, (g h)⁻¹ 1]]]"
        );
        // An unbound name is reported as such.
        let err = parse_equation("S[F[g, k]] = F[g, h]", &scope).unwrap_err();
        assert_eq!(err.unbound.as_deref(), Some("k"));
        assert!(parse_equation("F[g, h] = g", &scope).is_err());
        assert!(parse_term("F[g, h", &scope).is_err());
        // Unknowns are terms only where the scope declares them.
        assert_eq!(
            parse_term("a", &scope).unwrap_err().unbound.as_deref(),
            Some("a")
        );
        let solving = Scope {
            unknowns: vec!["a".to_string()],
            ..scope.clone()
        };
        let props = parse_equations("a a = a,  a Ω = Ω, S[a] = a and T[a] = a", &solving).unwrap();
        assert_eq!(props.len(), 4);
        assert_eq!(
            props[1],
            Prop::Eq(Term::Unknown("a".into()).times(Term::Vacuum), Term::Vacuum)
        );
    }

    #[test]
    fn malformed_theorems_are_refused_with_a_reason() {
        let cases = [
            (
                "theorem t:\n  claim S[F[g, h]] = F[g, h]",
                "needs `for all G : finite group`",
            ),
            (
                "theorem t:\n  for all G = S₃\n  claim A = A",
                "does not say what it ranges over",
            ),
            (
                "theorem t:\n  for all G : finite group, x : small parameter\n  claim A = A",
                "not a kind",
            ),
            (
                "theorem t:\n  for all G : finite group\n  claim  A[H] = Ω",
                "`H` is not a subgroup parameter",
            ),
            (
                "theorem t:\n  for all G : finite group\n  prove automatically within 2 parsecs",
                "not a unit of time",
            ),
            ("theorem t:\n  for all G : finite group", "claims nothing"),
            (
                "theorem t:\n  for all G : finite group\n  define A ≔ Σ_{h ∈ K} F[h, h]\n  claim A = A",
                "`K` is not a group or subgroup",
            ),
            (
                "theorem t:\n  for all G : finite group\n  claim for all g ∈ G: F[g, g] = Ω",
                "between a basis label and an algebra element",
            ),
        ];
        for (text, reason) in cases {
            let err = parse_theorem(text, "t").unwrap_err();
            assert!(err.message.contains(reason), "{text}\n→ {}", err.message);
        }
        assert!(
            parse_theorem("theorem t:\n  for all G = S₃\n  claim A = A", "t")
                .unwrap_err()
                .not_a_kind
        );
        // Axioms by citation, and a theorem without a name.
        let cited = parse_theorem(
            "theorem for all G : finite group\n  claim for all g, h ∈ G: S[S[S[S[F[g, h]]]]] = F[g, h]\n  by axiom cite(\"Kitaev 2003\")",
            "line_12",
        )
        .unwrap();
        assert_eq!(cited.name, "line_12");
        assert_eq!(
            cited.proof,
            ProofSource::Axiom {
                cite: "Kitaev 2003".to_string()
            }
        );

        // External handwritten Lean proof + fusion category / Topo / LagAlg kinds.
        let ext = parse_theorem(
            "theorem topo_bdy:\n  for all G : finite group, F : fusion category, C : Topo, A : LagAlg in C\n  claim for all g, h ∈ G: S[S[S[S[F[g, h]]]]] = F[g, h]\n  by lean \"proofs/TopoBdy.lean\"",
            "fallback",
        )
        .unwrap();
        assert_eq!(ext.name, "topo_bdy");
        assert_eq!(
            ext.proof,
            ProofSource::LeanFile {
                path: "proofs/TopoBdy.lean".to_string()
            }
        );
        assert!(ext.params.iter().any(|p| p.kind == Kind::FusionCategory));
        assert!(ext.params.iter().any(|p| p.kind == Kind::Topo));
        assert!(
            ext.params
                .iter()
                .any(|p| p.kind == Kind::LagAlg("C".to_string()))
        );

        let translated = crate::translate::translate_claim(&ext, &ext.claims[0]).unwrap();
        let sig = translated.statement.signature();
        assert!(sig.contains("WeylLib.Topo.FusionCategory F"));
        assert!(sig.contains("WeylLib.Topo.ModularCategory C"));
        assert!(sig.contains("WeylLib.Topo.LagrangianAlgebra C"));
    }
}
