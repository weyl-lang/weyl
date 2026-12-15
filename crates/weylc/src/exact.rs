//! Exact-layer statements of a program: `unknown`
//! declarations, `solve for … such that …`, and `theorem`.
//!
//! [`analyze`] is the static half and runs as part of `check`. It applies T-Solve:
//!
//! * the group of `Ribbon(G)` must be declared (`E0370`);
//! * a `solve` equation may contain exact quantities only, and an unknown may occur
//!   nowhere but in `solve` (`E0374`);
//! * with `modulo K` or `modulo ⟨…⟩`, every equation set must be invariant under the action,
//!   checked by bounded exhaustion on the statement's instances (`E0375`).
//!
//! [`execute`] is the dynamic half and runs as part of `run`: it solves on each instance,
//! sorts the solutions into orbits, reports continuous families (`W0376`), and sends
//! theorems through the Lean pipeline.

use std::collections::BTreeMap;

use weyl_lean::ir::{Prop, Term, Theorem};
use weyl_lean::parse::{ParseError, Scope, parse_equations, parse_theorem};
use weyl_lean::{eval, library};
use weyl_num::solve::decompose::LinearAction;
use weyl_num::solve::{Component, GroebnerLimits, Poly, PrimeEngine, solve};
use weyl_num::{Cyclotomic, Rational};
use weyl_syntax::{DiagCode, Diagnostic, FileId, Span, SyntaxKind, SyntaxNode};
use weyl_topo::boundary::boundary_candidates;
use weyl_topo::{FinGroup, RibbonElement, RibbonProduct};

/// A `solve` statement after static checking.
#[derive(Debug, Clone)]
pub struct SolveStmt {
    pub unknown: String,
    pub product: RibbonProduct,
    pub group: String,
    pub equations: Vec<Prop>,
    /// `modulo K` or `modulo ⟨…⟩`: the finite group acting on the solutions.
    pub modulo: Option<Modulo>,
    /// The finite groups to solve on.
    pub instances: Vec<String>,
    pub span: Span,
}

/// The action named by a `modulo` clause.
///
/// `modulo K` acts by conjugation with the elements of the group or of a subgroup
/// parameter `K`. `modulo ⟨g₁, …, g_r⟩` acts by the finite linear group the generators
/// generate on the coefficients of the unknown; a generator is a group or subgroup name
/// (conjugation by its elements) or a linear map `a ↦ c·t` of the unknown `a`, where `t`
/// is a ribbon term linear in `a` (`S[a]`, `T[a]`, `a A[K]`, …) and the optional scalar
/// `c` is a root of unity (`ζₙ`, `ζₙ^k`, `i`, `−`).
#[derive(Debug, Clone)]
pub struct Modulo {
    /// The clause as written, after `modulo`.
    pub text: String,
    /// Whether the clause is the bare `modulo K`: then the acting elements are the
    /// elements of `K`, one each, rather than the distinct transformations.
    pub bare: bool,
    pub generators: Vec<Generator>,
}

impl std::fmt::Display for Modulo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)
    }
}

/// One generator of a `modulo` action.
#[derive(Debug, Clone)]
pub enum Generator {
    /// Conjugation by every element of the group or of a subgroup parameter.
    Conjugation(String),
    /// `a ↦ e^{2πi·num/den} · image`, `image` a ribbon term linear in the unknown.
    Linear {
        num: i64,
        den: u32,
        image: Term,
        text: String,
    },
}

/// The largest finite group a `modulo ⟨…⟩` clause may generate.
const MAX_ACTION: usize = 1024;

/// The largest `n` of the field `Q(ζ_n)` a statement is solved over. Checked before any
/// field element is built: `Φ_n` alone takes `n + 1` coefficients.
const MAX_FIELD: u32 = 1024;

/// The exact-layer content of a program.
#[derive(Debug, Clone, Default)]
pub struct ExactProgram {
    /// Declared `finite group` parameters.
    pub groups: Vec<String>,
    /// Declared subgroups with their groups.
    pub subgroups: Vec<(String, String)>,
    /// Declared unknowns with the group of their ribbon algebra.
    pub unknowns: Vec<(String, String, RibbonProduct)>,
    pub solves: Vec<SolveStmt>,
    pub theorems: Vec<(Theorem, Span)>,
    /// The lattice model over the group parameter, if the program has one.
    pub gauge: crate::gauge_model::GaugeProgram,
    pub tensor: crate::tensor_model::TensorProgram,
    pub string_net: crate::string_net_model::StringNetProgram,
    pub cohomology: crate::cohomology_model::CohomologyProgram,
    /// Whether the program has no perturbative part (`expand`, `estimate`, `compare`).
    pub pure: bool,
    pub diagnostics: Vec<Diagnostic>,
}

impl ExactProgram {
    pub fn is_empty(&self) -> bool {
        self.solves.is_empty()
            && self.theorems.is_empty()
            && !self.gauge.active
            && !self.tensor.active
            && !self.string_net.active
            && !self.cohomology.active
    }
}

fn squash(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Whether `name` occurs in `text` as a whole identifier.
fn mentions(text: &str, name: &str) -> bool {
    let is_ident =
        |c: char| c.is_alphanumeric() || c == '_' || ('₀'..='₉').contains(&c) || c == '\'';
    text.match_indices(name).any(|(at, _)| {
        let before = text[..at].chars().next_back().is_none_or(|c| !is_ident(c));
        let after = text[at + name.len()..]
            .chars()
            .next()
            .is_none_or(|c| !is_ident(c));
        before && after
    })
}

/// `for G = S₃` or `for G ∈ {S₃, D₄}` at the end of a statement.
fn instances_of(text: &str, group: &str) -> Option<(usize, Vec<String>)> {
    for (pattern, braces) in [
        (format!("for {group} ∈"), true),
        (format!("for {group} ="), false),
    ] {
        if let Some(at) = text.rfind(&pattern) {
            let rest = text[at + pattern.len()..].trim();
            let names: Vec<String> = if braces {
                let inside = rest.strip_prefix('{')?.split('}').next()?;
                inside
                    .split(',')
                    .map(|n| n.trim().to_string())
                    .filter(|n| !n.is_empty())
                    .collect()
            } else {
                // Up to the next comma: `for G = S₃, K ∈ subgroups(S₃)`.
                vec![rest.split(',').next()?.trim().to_string()]
            };
            return Some((at, names));
        }
    }
    None
}

/// A theorem whose quantifier names declared parameters without kinds
/// (`for all G, K : statement`), rewritten with the kinds of their declarations.
fn with_kinds(raw: &str, declared: &[String], program: &ExactProgram) -> String {
    let Some((name, names, statement)) = crate::gauge_model::inherited_quantifier(raw, declared)
    else {
        return raw.to_string();
    };
    let kinded: Vec<String> = names
        .iter()
        .map(|n| match program.subgroups.iter().find(|(s, _)| s == n) {
            Some((_, of)) => format!("{n} : subgroup of {of}"),
            None => format!("{n} : finite group"),
        })
        .collect();
    let (claim, falsify) = match statement.split_once(" falsify on ") {
        Some((c, f)) => (c.to_string(), format!("\n  falsify on {f}")),
        None => (statement, String::new()),
    };
    let header = name.map_or_else(|| "theorem".to_string(), |n| format!("theorem {n}:"));
    format!(
        "{header}\n  for all {}\n  claim {claim}{falsify}",
        kinded.join(", ")
    )
}

/// The static analysis of the exact-layer statements of a parsed program.
pub fn analyze(root: &SyntaxNode, file: FileId) -> ExactProgram {
    let gauge = weyl_hir::gauge_model::elaborate(root, file);
    let mut program = analyze_with_gauge(
        root,
        file,
        crate::gauge_model::GaugeProgram(std::sync::Arc::new(gauge)),
        crate::cohomology_model::analyze(root, file),
    );
    program
        .diagnostics
        .extend(program.gauge.diagnostics.iter().cloned());
    program
}

pub(crate) fn analyze_with_gauge(
    root: &SyntaxNode,
    file: FileId,
    gauge: crate::gauge_model::GaugeProgram,
    cohomology: crate::cohomology_model::CohomologyProgram,
) -> ExactProgram {
    let tensor = crate::tensor_model::analyze(root, file);
    if tensor.active {
        return ExactProgram {
            diagnostics: tensor.diagnostics.clone(),
            tensor,
            pure: true,
            ..Default::default()
        };
    }
    if cohomology.active {
        return ExactProgram {
            diagnostics: cohomology.diagnostics.clone(),
            cohomology,
            pure: true,
            ..Default::default()
        };
    }
    let string_net = crate::string_net_model::analyze(root, file);
    if string_net.active {
        return ExactProgram {
            diagnostics: string_net.diagnostics.clone(),
            string_net,
            pure: true,
            ..Default::default()
        };
    }
    let mut out = ExactProgram {
        pure: true,
        ..ExactProgram::default()
    };
    let error = |code: DiagCode, span: Span, message: String| {
        Diagnostic::error(code, message).with_primary_label(span, "here")
    };
    let statements = root.children();
    // Every other declared name: a quantity that is not exact-layer data.
    let mut other_names: Vec<String> = Vec::new();
    let mut check_instances: Vec<(String, Vec<String>)> = Vec::new();

    // Declarations first, so that statements may come in any order.
    for stmt in &statements {
        let text = squash(&stmt.trimmed_text());
        let span = stmt.span(file);
        match stmt.kind() {
            SyntaxKind::GivenStmt => {
                let Some((names, kind)) =
                    text.strip_prefix("given").and_then(|t| t.split_once(':'))
                else {
                    continue;
                };
                let names: Vec<String> = names
                    .split(',')
                    .map(|n| n.trim().to_string())
                    .filter(|n| !n.is_empty())
                    .collect();
                let kind = kind.trim();
                if kind.split_once('=').map_or(kind, |(ty, _)| ty.trim()) == "finite group" {
                    out.groups.extend(names);
                } else if let Some(of) = kind.strip_prefix("subgroup of ") {
                    out.subgroups
                        .extend(names.into_iter().map(|n| (n, of.trim().to_string())));
                } else if let Some(algebra) = kind.strip_prefix("unknown coefficients of ") {
                    let parsed = algebra
                        .trim()
                        .strip_prefix("Ribbon(")
                        .and_then(|g| g.strip_suffix(')'))
                        .and_then(|args| {
                            let (group, rule) = args.split_once(',').unwrap_or((args, "fixed"));
                            let product = match rule.trim() {
                                "fixed" => RibbonProduct::Fixed,
                                "endpoint" => RibbonProduct::Endpoint,
                                _ => return None,
                            };
                            (!group.trim().is_empty()).then_some((group.trim(), product))
                        });
                    if let Some((group, product)) = parsed {
                        for name in names {
                            if out.unknowns.iter().any(|(n, _, _)| *n == name) {
                                out.diagnostics.push(error(
                                    DiagCode::E0374,
                                    span,
                                    format!("duplicate ribbon unknown `{name}`"),
                                ));
                            } else {
                                out.unknowns.push((name, group.to_string(), product));
                            }
                        }
                    } else {
                        out.diagnostics.push(error(DiagCode::E0374, span,
                            format!("expected Ribbon(G), Ribbon(G, fixed) or Ribbon(G, endpoint), got `{algebra}`")));
                    }
                } else {
                    other_names.extend(names);
                }
            }
            SyntaxKind::DefineStmt => {
                if let Some(name) = text
                    .strip_prefix("define")
                    .and_then(|t| t.split(['≔', '(', '[', ':']).next())
                {
                    other_names.push(name.trim().to_string());
                }
            }
            SyntaxKind::CheckStmt => {
                for group in &out.groups {
                    if let Some((_, names)) = instances_of(&text, group) {
                        check_instances.push((group.clone(), names));
                    }
                }
            }
            SyntaxKind::ExpandStmt | SyntaxKind::EstimateStmt | SyntaxKind::CompareStmt => {
                out.pure = false
            }
            _ => {}
        }
    }
    // `Ribbon(G)` needs a declared group.
    for (name, group, _) in &out.unknowns {
        if !out.groups.contains(group) {
            let span = statements
                .iter()
                .find(|s| s.kind() == SyntaxKind::GivenStmt && mentions(&s.trimmed_text(), name))
                .map_or_else(|| root.span(file), |s| s.span(file));
            out.diagnostics.push(
                error(
                    DiagCode::E0370,
                    span,
                    format!("`{group}` in `Ribbon({group})` is not a declared finite group"),
                )
                .with_help(format!("write `given {group} : finite group`")),
            );
        }
    }

    out.gauge = gauge;
    if out.gauge.active {
        out.pure = true;
    }
    let mut declared: Vec<String> = out.groups.clone();
    declared.extend(out.subgroups.iter().map(|(n, _)| n.clone()));

    let explain = |e: &ParseError, other: &[String], span: Span, what: &str| -> Diagnostic {
        match &e.unbound {
            Some(name) if other.contains(name) => error(
                DiagCode::E0374,
                span,
                format!("`{name}` is not an exact quantity and cannot enter {what}"),
            )
            .with_note(
                "only group elements, subgroups, ribbon elements and unknowns are exact here",
            ),
            _ if e.not_a_kind => error(DiagCode::E0101, span, e.message.clone()),
            _ => error(DiagCode::E0002, span, format!("in {what}: {}", e.message)),
        }
    };

    for (index, stmt) in statements.iter().enumerate() {
        let raw = stmt.trimmed_text();
        let text = squash(&raw);
        let span = stmt.span(file);
        match stmt.kind() {
            // A statement about the lattice operators is the lattice model's.
            SyntaxKind::TheoremStmt if out.gauge.theorems.iter().any(|t| t.span == span) => {}
            SyntaxKind::TheoremStmt => match parse_theorem(
                &with_kinds(&raw, &declared, &out),
                &format!("theorem_{}", index + 1),
            ) {
                Ok(theorem) => {
                    let unknown_instance = theorem
                        .falsify
                        .iter()
                        .find(|n| library::instance(n).is_none());
                    match unknown_instance {
                        Some(name) => out.diagnostics.push(error(
                            DiagCode::E0002,
                            span,
                            format!("`{name}` in the `falsify` clause is not a known finite group"),
                        )),
                        None => out.theorems.push((theorem, span)),
                    }
                }
                Err(e) => out
                    .diagnostics
                    .push(explain(&e, &other_names, span, "a theorem")),
            },
            SyntaxKind::SolveStmt => {
                let Some(rest) = text.strip_prefix("solve for ") else {
                    out.diagnostics.push(error(
                        DiagCode::E0002,
                        span,
                        "expected `solve for <unknown> such that <equations>`".to_string(),
                    ));
                    continue;
                };
                let Some((unknown, body)) = rest.split_once(" such that ") else {
                    out.diagnostics.push(error(
                        DiagCode::E0002,
                        span,
                        "expected `such that` after the unknown".to_string(),
                    ));
                    continue;
                };
                let unknown = unknown.trim().to_string();
                let Some((_, group, product)) =
                    out.unknowns.iter().find(|(n, _, _)| *n == unknown).cloned()
                else {
                    out.diagnostics.push(
                        error(
                            DiagCode::E0374,
                            span,
                            format!("`{unknown}` is not declared as an unknown"),
                        )
                        .with_help(format!(
                            "write `given {unknown} : unknown coefficients of Ribbon(G)`"
                        )),
                    );
                    continue;
                };
                if !out.groups.contains(&group) {
                    continue; // already reported as E0370
                }
                let (mut body, mut instances) = (body.to_string(), Vec::new());
                if let Some((at, names)) = instances_of(&body, &group) {
                    body.truncate(at);
                    instances = names;
                } else if let Some((_, names)) = check_instances.iter().find(|(g, _)| *g == group) {
                    instances = names.clone();
                }
                let mut modulo_text = None;
                if let Some((equations, by)) = body.clone().split_once(" modulo ") {
                    modulo_text = Some(by.trim().to_string());
                    body = equations.to_string();
                }
                let scope = Scope {
                    group: group.clone(),
                    subgroups: out
                        .subgroups
                        .iter()
                        .filter(|(_, g)| *g == group)
                        .map(|(n, _)| n.clone())
                        .collect(),
                    unknowns: vec![unknown.clone()],
                    ..Scope::default()
                };
                let equations = match parse_equations(&body, &scope) {
                    Ok(equations) if !equations.is_empty() => equations,
                    Ok(_) => {
                        out.diagnostics.push(error(
                            DiagCode::E0002,
                            span,
                            "a `solve` statement needs at least one equation".to_string(),
                        ));
                        continue;
                    }
                    Err(e) => {
                        out.diagnostics
                            .push(explain(&e, &other_names, span, "a `solve` equation"));
                        continue;
                    }
                };
                if equations.iter().any(|p| matches!(p, Prop::GroupEq(..))) {
                    out.diagnostics.push(error(
                        DiagCode::E0002,
                        span,
                        "`solve` equations are between ribbon elements".to_string(),
                    ));
                    continue;
                }
                let modulo = match modulo_text.map(|t| parse_modulo(&t, &unknown, &scope)) {
                    None => None,
                    Some(Ok(m)) => Some(m),
                    Some(Err(message)) => {
                        out.diagnostics.push(error(DiagCode::E0375, span, message));
                        continue;
                    }
                };
                if let Some(bad) = instances.iter().find(|n| library::instance(n).is_none()) {
                    out.diagnostics.push(error(
                        DiagCode::E0002,
                        span,
                        format!("`{bad}` is not a known finite group"),
                    ));
                    continue;
                }
                let stmt = SolveStmt {
                    unknown,
                    product,
                    group,
                    equations,
                    modulo,
                    instances,
                    span,
                };
                // T-Solve: invariance under the `modulo` group, by bounded exhaustion.
                if stmt.modulo.is_some() {
                    for name in &stmt.instances {
                        let instance = library::instance(name).expect("checked above");
                        if instance.order > 12 {
                            continue;
                        }
                        if let Err(reason) = check_invariance(&stmt, &out.subgroups, &instance) {
                            out.diagnostics.push(
                                error(DiagCode::E0375, span, format!("on {name}: {reason}"))
                                    .with_note("the solution set would not be a union of orbits"),
                            );
                            break;
                        }
                    }
                }
                out.solves.push(stmt);
            }
            SyntaxKind::GivenStmt | SyntaxKind::ModelStmt | SyntaxKind::CheckStmt => {}
            _ if out.gauge.active => {}
            _ => {
                // An unknown may occur in `solve` statements only.
                for (name, _, _) in &out.unknowns {
                    if mentions(&text, name) {
                        out.diagnostics.push(error(
                            DiagCode::E0374,
                            span,
                            format!("the unknown `{name}` may only occur in the equations of a `solve` statement"),
                        ));
                    }
                }
            }
        }
    }
    out
}

/// An element of the ribbon algebra whose coefficients are polynomials in the unknowns.
type PolyRibbon = BTreeMap<(u32, u32), Poly>;

struct Symbolic<'a> {
    stmt: &'a SolveStmt,
    group: &'a FinGroup,
    n: u32,
    subgroups: &'a [(String, Vec<u32>)],
}

impl Symbolic<'_> {
    fn vars(&self) -> usize {
        (self.group.order * self.group.order) as usize
    }

    fn add(&self, into: &mut PolyRibbon, key: (u32, u32), p: &Poly) {
        let sum = match into.get(&key) {
            Some(old) => old.add(p),
            None => p.clone(),
        };
        if sum.is_zero() {
            into.remove(&key);
        } else {
            into.insert(key, sum);
        }
    }

    /// A closed element as constant polynomials over `Q(ζ_n)`, `n` possibly larger than
    /// the field the element was computed in (a `modulo` generator's root of unity).
    fn constant(&self, element: &RibbonElement) -> Result<PolyRibbon, String> {
        element
            .terms()
            .map(|(g, h, c)| {
                let c = if c.order() == self.n {
                    c.clone()
                } else {
                    c.embed(self.n)
                        .or_else(|| c.restrict(self.n))
                        .ok_or_else(|| format!("a coefficient does not lie in Q(ζ_{})", self.n))?
                };
                Ok(((g, h), Poly::constant(self.n, self.vars(), c)))
            })
            .collect()
    }

    fn term(&self, t: &Term) -> Result<PolyRibbon, String> {
        let order = self.group.order;
        Ok(match t {
            Term::Unknown(_) => (0..order * order)
                .map(|i| {
                    (
                        (i / order, i % order),
                        Poly::var(self.n, self.vars(), i as usize),
                    )
                })
                .collect(),
            Term::Label(..) => {
                return Err(format!(
                    "`{t}` is a basis label; write a sum of basis elements"
                ));
            }
            Term::Boundary(_) | Term::Vacuum | Term::Sum(_) => self.constant(
                &eval::closed_element(t, self.group, &self.stmt.group, self.subgroups)?,
            )?,
            Term::S(a) => self
                .term(a)?
                .into_iter()
                .map(|((g, h), p)| ((h, self.group.inverse(g)), p))
                .collect(),
            Term::T(a) => self
                .term(a)?
                .into_iter()
                .map(|((g, h), p)| ((g, self.group.multiply(g, h)), p))
                .collect(),
            Term::Ground(a) => {
                let weight = Cyclotomic::from_rational(
                    self.n,
                    Rational::new_i64(1, i64::from(order)).expect("group is nonempty"),
                );
                let mut out = PolyRibbon::new();
                for ((g, h), p) in self.term(a)? {
                    if self.group.commute(g, h) {
                        let scaled = p.scale(&weight);
                        for x in 0..order {
                            self.add(
                                &mut out,
                                (self.group.conjugate(g, x), self.group.conjugate(h, x)),
                                &scaled,
                            );
                        }
                    }
                }
                out
            }
            Term::Mul(a, b) => {
                let (a, b) = (self.term(a)?, self.term(b)?);
                let mut out = PolyRibbon::new();
                for ((g, h), p) in &a {
                    let source = self.stmt.product.source(self.group, *g, *h);
                    for ((_, h2), q) in b.range((source, 0)..=(source, u32::MAX)) {
                        self.add(&mut out, (*g, self.group.multiply(*h, *h2)), &p.mul(q));
                    }
                }
                out
            }
        })
    }

    /// The polynomial equations of the statement: one for every basis element of every
    /// equation, zero ones dropped.
    fn equations(&self) -> Result<Vec<Poly>, String> {
        let mut out = Vec::new();
        for prop in &self.stmt.equations {
            let Prop::Eq(lhs, rhs) = prop else {
                unreachable!("checked in `analyze`")
            };
            let mut difference = self.term(lhs)?;
            for (key, p) in self.term(rhs)? {
                let minus = p.scale(&Cyclotomic::from_i64(self.n, -1));
                self.add(&mut difference, key, &minus);
            }
            out.extend(difference.into_values());
        }
        Ok(out)
    }
}

/// Parse the clause after `modulo`: a group or subgroup name, or `⟨g₁, …, g_r⟩`.
fn parse_modulo(text: &str, unknown: &str, scope: &Scope) -> Result<Modulo, String> {
    let named = |name: &str| -> Result<Generator, String> {
        if name == scope.group || scope.subgroups.iter().any(|s| s == name) {
            Ok(Generator::Conjugation(name.to_string()))
        } else {
            Err(format!(
                "`{name}` in `modulo {text}` is neither `{}` nor a declared subgroup of it",
                scope.group
            ))
        }
    };
    let Some(inner) = text
        .strip_prefix('⟨')
        .and_then(|rest| rest.strip_suffix('⟩'))
    else {
        return Ok(Modulo {
            text: text.to_string(),
            bare: true,
            generators: vec![named(text)?],
        });
    };
    // Split on the commas outside brackets.
    let (mut parts, mut depth, mut start) = (Vec::new(), 0i32, 0);
    for (at, c) in inner.char_indices() {
        match c {
            '(' | '[' | '{' | '⟨' => depth += 1,
            ')' | ']' | '}' | '⟩' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(&inner[start..at]);
                start = at + 1;
            }
            _ => {}
        }
    }
    parts.push(&inner[start..]);
    let mut generators = Vec::new();
    for part in parts.iter().map(|p| p.trim()) {
        if part.is_empty() {
            return Err(format!("an empty generator in `modulo {text}`"));
        }
        let Some((lhs, rhs)) = part.split_once('↦') else {
            generators.push(named(part)?);
            continue;
        };
        if lhs.trim() != unknown {
            return Err(format!(
                "the generator `{part}` must map the unknown: write `{unknown} ↦ …`"
            ));
        }
        let (num, den, rest) =
            scalar_prefix(rhs.trim()).map_err(|e| format!("in the generator `{part}`: {e}"))?;
        let image = weyl_lean::parse::parse_term(rest, scope)
            .map_err(|e| format!("in the generator `{part}`: {e}"))?;
        generators.push(Generator::Linear {
            num,
            den,
            image,
            text: part.to_string(),
        });
    }
    Ok(Modulo {
        text: text.to_string(),
        bare: false,
        generators,
    })
}

/// The root of unity `e^{2πi·num/den}` a generator's image starts with (`−`, `i`, `ζₙ`,
/// `ζₙ^k`, `ζₙᵏ`, or a product of those, each followed by `·`, `*` or a space), reduced,
/// and the rest of the image. `(0, 1, text)` when there is none. The reduced order may not
/// exceed [`MAX_FIELD`].
fn scalar_prefix(text: &str) -> Result<(i64, u32, &str), String> {
    let unreadable = || "cannot read the root of unity".to_string();
    /// Leading digits from `set` (the ten digit characters in order), as a number.
    fn digits<'t>(text: &'t str, set: &str) -> (Option<u32>, &'t str) {
        let (mut out, mut end) = (None::<u32>, 0);
        for (at, c) in text.char_indices() {
            let Some(d) = set.chars().position(|s| s == c) else {
                break;
            };
            out = out
                .unwrap_or(0)
                .checked_mul(10)
                .and_then(|v| v.checked_add(d as u32));
            if out.is_none() {
                return (None, text);
            }
            end = at + c.len_utf8();
        }
        (out, &text[end..])
    }
    fn ascii(text: &str) -> (Option<u32>, &str) {
        digits(text, "0123456789")
    }
    let (mut num, mut den, mut rest) = (0i64, 1u32, text);
    loop {
        let (factor, after) = if let Some(after) = rest.strip_prefix(['−', '-']) {
            ((1, 2), after)
        } else if let Some(after) = rest.strip_prefix('ζ') {
            let (n, after) = match after.strip_prefix('_') {
                Some(a) => ascii(a),
                None => digits(after, "₀₁₂₃₄₅₆₇₈₉"),
            };
            let n = n.filter(|&n| n > 0).ok_or_else(unreadable)?;
            let (k, after) = match after.strip_prefix('^') {
                Some(a) => {
                    let (sign, a) = match a.strip_prefix(['−', '-']) {
                        Some(a) => (-1, a),
                        None => (1, a),
                    };
                    let (k, a) = ascii(a);
                    (sign * i64::from(k.ok_or_else(unreadable)?), a)
                }
                None => match digits(after, "⁰¹²³⁴⁵⁶⁷⁸⁹") {
                    (Some(k), a) => (i64::from(k), a),
                    (None, a) => (1, a),
                },
            };
            ((k, n), after)
        } else if let Some(after) = rest.strip_prefix('i')
            && after.starts_with(['·', '*', ' '])
        {
            ((1, 4), after)
        } else {
            break;
        };
        // `ζ₄·a`, `ζ₄ · a` and `ζ₄ a` alike.
        let after = after.trim_start();
        let rest_after = after.strip_prefix(['·', '*']).unwrap_or(after).trim_start();
        // num/den + k/m, reduced modulo 1.
        let (k, m) = factor;
        let l = u64::from(den / gcd(den, m)) * u64::from(m);
        let l = u32::try_from(l)
            .ok()
            .filter(|&l| l <= MAX_FIELD)
            .ok_or_else(|| {
                format!("roots of unity of order above {MAX_FIELD} are not supported")
            })?;
        let total = (num * i64::from(l / den) + k * i64::from(l / m)).rem_euclid(i64::from(l));
        let g = gcd(total.unsigned_abs() as u32, l).max(1);
        (num, den) = (total / i64::from(g), l / g);
        if total == 0 {
            (num, den) = (0, 1);
        }
        rest = rest_after;
    }
    Ok((num, den, rest))
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The field `Q(ζ_n)` a statement is solved over on `group`: the exponent of the group,
/// enlarged by the roots of unity of the `modulo` generators, at most [`MAX_FIELD`].
fn field(stmt: &SolveStmt, group: &FinGroup) -> Result<u32, String> {
    let too_large = || {
        format!(
            "solving over Q(ζ_n) with n above {MAX_FIELD} is not supported (the group \
             exponent and the roots of unity of `modulo` take their lcm)"
        )
    };
    let mut n = group.exponent();
    if n > MAX_FIELD {
        return Err(too_large());
    }
    for generator in stmt.modulo.iter().flat_map(|m| &m.generators) {
        if let Generator::Linear { den, .. } = generator {
            n = u32::try_from(u64::from(n / gcd(n, *den)) * u64::from(*den))
                .ok()
                .filter(|&l| l <= MAX_FIELD)
                .ok_or_else(too_large)?;
        }
    }
    Ok(n)
}

/// A matrix on the unknowns, row by row: row `i` is the image of `x_i` as a sparse
/// combination `Σ c_j x_j`, sorted by `j`, with no zero entries.
type Sparse = Vec<Vec<(usize, Cyclotomic)>>;

fn identity(n: u32, vars: usize) -> Sparse {
    (0..vars).map(|i| vec![(i, Cyclotomic::one(n))]).collect()
}

/// `a · b`: substituting `b` into `a`, the action of `b` after `a` on a polynomial.
fn compose(a: &Sparse, b: &Sparse, n: u32) -> Sparse {
    a.iter()
        .map(|row| {
            let mut out: BTreeMap<usize, Cyclotomic> = BTreeMap::new();
            for (k, c) in row {
                for (j, d) in &b[*k] {
                    let entry = out.entry(*j).or_insert_with(|| Cyclotomic::zero(n));
                    *entry = &*entry + &(c * d);
                }
            }
            out.into_iter().filter(|(_, c)| !c.is_zero()).collect()
        })
        .collect()
}

/// `M p`: where a point goes. If `f(M x)` lies in the span of the equations for every
/// equation `f`, `M p` solves them whenever `p` does.
fn apply(m: &Sparse, point: &[Cyclotomic], n: u32) -> Vec<Cyclotomic> {
    m.iter()
        .map(|row| {
            row.iter()
                .fold(Cyclotomic::zero(n), |acc, (j, c)| &acc + &(c * &point[*j]))
        })
        .collect()
}

fn dense(m: &Sparse, n: u32, vars: usize) -> Vec<Vec<Cyclotomic>> {
    m.iter()
        .map(|row| {
            let mut out = vec![Cyclotomic::zero(n); vars];
            for (j, c) in row {
                out[*j] = c.clone();
            }
            out
        })
        .collect()
}

/// The generators of the `modulo` action as matrices, each with how it is named in a
/// diagnostic. A conjugation generator stands for one matrix per element.
fn generator_matrices(symbolic: &Symbolic) -> Result<Vec<(String, Sparse)>, String> {
    let (group, n, vars) = (symbolic.group, symbolic.n, symbolic.vars());
    let order = group.order;
    let Some(modulo) = &symbolic.stmt.modulo else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for generator in &modulo.generators {
        match generator {
            Generator::Conjugation(name) => {
                let elements: Vec<u32> = if *name == symbolic.stmt.group {
                    (0..order).collect()
                } else {
                    symbolic
                        .subgroups
                        .iter()
                        .find(|(s, _)| s == name)
                        .map(|(_, e)| e.clone())
                        .ok_or_else(|| format!("no choice of the subgroup `{name}`"))?
                };
                for x in elements {
                    let matrix = (0..vars as u32)
                        .map(|i| {
                            let j = group.conjugate(i / order, x) * order
                                + group.conjugate(i % order, x);
                            vec![(j as usize, Cyclotomic::one(n))]
                        })
                        .collect();
                    out.push((format!("conjugation by element {x} of `{name}`"), matrix));
                }
            }
            Generator::Linear {
                num,
                den,
                image,
                text,
            } => {
                let scalar = Cyclotomic::root_of_unity(n, *num, *den)
                    .expect("the field contains the generator's root of unity");
                let unknown = &symbolic.stmt.unknown;
                let mut matrix: Sparse = vec![Vec::new(); vars];
                for ((g, h), p) in symbolic.term(image)? {
                    let row = &mut matrix[(g * order + h) as usize];
                    for (monomial, c) in p.terms() {
                        let j = (monomial.degree() == 1)
                            .then(|| monomial.0.iter().position(|&e| e == 1))
                            .flatten()
                            .ok_or_else(|| {
                                format!("the generator `{text}` is not linear in `{unknown}`")
                            })?;
                        row.push((j, &scalar * c));
                    }
                    row.sort_by_key(|(j, _)| *j);
                }
                out.push((format!("the generator `{text}`"), matrix));
            }
        }
    }
    Ok(out)
}

/// The acting matrices of a `modulo` clause, for one choice of the subgroup parameters:
/// for `modulo K` the elements of `K`, one matrix each (repeats included); for
/// `modulo ⟨…⟩` the finite group the generators generate, each element once. Without a
/// clause, the identity.
fn action(symbolic: &Symbolic) -> Result<Vec<Sparse>, String> {
    let (n, vars) = (symbolic.n, symbolic.vars());
    let generators = generator_matrices(symbolic)?;
    let Some(modulo) = &symbolic.stmt.modulo else {
        return Ok(vec![identity(n, vars)]);
    };
    if modulo.bare {
        return Ok(generators.into_iter().map(|(_, m)| m).collect());
    }
    let one = identity(n, vars);
    let mut seen = std::collections::HashSet::from([one.clone()]);
    let (mut elements, mut next) = (vec![one.clone()], 0);
    while next < elements.len() {
        for (_, g) in &generators {
            let product = compose(&elements[next], g, n);
            if seen.insert(product.clone()) {
                if elements.len() == MAX_ACTION {
                    return Err(format!(
                        "`modulo {modulo}` generates more than {MAX_ACTION} transformations of the unknowns"
                    ));
                }
                elements.push(product);
            }
        }
        next += 1;
    }
    // A finite set closed under the generators is a group once each generator has a
    // power that is the identity.
    for (name, g) in &generators {
        let mut power = g.clone();
        let mut k = 1;
        while power != one {
            if k > elements.len() {
                return Err(format!("{name} is not invertible"));
            }
            power = compose(&power, g, n);
            k += 1;
        }
    }
    Ok(elements)
}

/// The linear span of polynomials, in row echelon form by insertion order: each row is
/// monic and has no term at an earlier row's leading monomial.
struct LinearSpan(Vec<Poly>);

impl LinearSpan {
    fn reduce(&self, p: &Poly) -> Poly {
        let mut p = p.clone();
        for row in &self.0 {
            let (lead, _) = row.leading().expect("rows are nonzero");
            let c = p.coefficient(lead);
            if !c.is_zero() {
                p = p.sub(&row.scale(&c));
            }
        }
        p
    }

    fn insert(&mut self, p: &Poly) {
        let p = self.reduce(p);
        if !p.is_zero() {
            self.0.push(p.monic());
        }
    }
}

/// `f(M x)`.
fn substitute(f: &Poly, m: &Sparse, n: u32, vars: usize) -> Poly {
    let images: Vec<Poly> = m
        .iter()
        .map(|row| {
            row.iter().fold(Poly::zero(n, vars), |acc, (j, c)| {
                acc.add(&Poly::var(n, vars, *j).scale(c))
            })
        })
        .collect();
    f.substitute(&images, vars)
}

/// Every assignment of the subgroup parameters the equations mention.
fn subgroup_choices(
    stmt: &SolveStmt,
    declared: &[(String, String)],
    group: &FinGroup,
) -> Vec<Vec<(String, Vec<u32>)>> {
    fn uses(t: &Term, name: &str) -> bool {
        match t {
            Term::Boundary(h) => h == name,
            Term::Sum(s) => {
                s.inv_card.as_deref() == Some(name) || s.binders.iter().any(|(_, d)| d == name)
            }
            Term::S(a) | Term::T(a) | Term::Ground(a) => uses(a, name),
            Term::Mul(a, b) => uses(a, name) || uses(b, name),
            Term::Label(..) | Term::Vacuum | Term::Unknown(_) => false,
        }
    }
    let used: Vec<&String> = declared
        .iter()
        .filter(|(name, of)| {
            *of == stmt.group
                && (stmt
                    .modulo
                    .iter()
                    .flat_map(|m| &m.generators)
                    .any(|g| match g {
                        Generator::Conjugation(k) => k == name,
                        Generator::Linear { image, .. } => uses(image, name),
                    })
                    || stmt
                        .equations
                        .iter()
                        .any(|p| matches!(p, Prop::Eq(a, b) if uses(a, name) || uses(b, name))))
        })
        .map(|(name, _)| name)
        .collect();
    let all = group.subgroups();
    let mut out = vec![Vec::new()];
    for name in used {
        out = out
            .into_iter()
            .flat_map(|prefix: Vec<(String, Vec<u32>)>| {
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

/// T-Solve: every generator of the `modulo` action maps each equation into the linear
/// span of the equations, so the action preserves the ideal and permutes the solutions;
/// and the generators generate a finite group of invertible maps.
fn check_invariance(
    stmt: &SolveStmt,
    declared: &[(String, String)],
    group: &FinGroup,
) -> Result<(), String> {
    // Every choice of the subgroup parameters the statement uses is checked.
    for subgroups in subgroup_choices(stmt, declared, group) {
        let symbolic = Symbolic {
            stmt,
            group,
            n: field(stmt, group)?,
            subgroups: &subgroups,
        };
        let (n, vars) = (symbolic.n, symbolic.vars());
        let equations = symbolic.equations()?;
        let mut span = LinearSpan(Vec::new());
        for e in &equations {
            span.insert(e);
        }
        for (name, m) in generator_matrices(&symbolic)? {
            if equations
                .iter()
                .any(|e| !span.reduce(&substitute(e, &m, n, vars)).is_zero())
            {
                return Err(format!("{name} does not preserve the equations"));
            }
        }
        action(&symbolic)?;
    }
    Ok(())
}

/// The solutions of a `solve` statement on one instance.
#[derive(Debug, Clone)]
pub struct SolveOutcome {
    pub instance: String,
    /// The subgroup parameters this outcome is for.
    pub subgroups: Vec<(String, Vec<u32>)>,
    pub unknowns: usize,
    pub free_unknowns: usize,
    /// Point solutions as elements of the algebra.
    pub solutions: Vec<RibbonElement>,
    /// Orbits under the `modulo` action (indices into `solutions`).
    pub orbits: Vec<Vec<usize>>,
    /// For each orbit: the subgroup and cocycle class of a constructed boundary `A_H^μ`
    /// in it, if there is one.
    pub known: Vec<Option<(Vec<u32>, Vec<u32>)>>,
    pub complete: bool,
    /// The largest dimension of a component; `Some(0)` when everything is a point.
    pub dimension: Option<usize>,
    /// Components that are not points over the coefficient field.
    pub unresolved: usize,
    /// Those components one by one, with the `modulo` action on them.
    pub families: Vec<FamilySummary>,
    /// Whether every component is proved irreducible over the coefficient field.
    pub irreducible: bool,
    pub notes: Vec<String>,
}

/// A component of the solution set that is not a point over the coefficient field.
#[derive(Debug, Clone)]
pub struct FamilySummary {
    /// Dimension, degree and what is known about it, in words.
    pub description: String,
    pub dimension: usize,
    /// The orbit of the component under the `modulo` action, numbered from zero.
    pub orbit: usize,
    /// How many of the acting elements map the component to itself.
    pub stabilizer: usize,
    /// How many of those fix every point of the component: the kernel of the induced
    /// action.
    pub kernel: usize,
    /// The order of the group the stabilizer induces on the component, counted in distinct
    /// transformations of the unknowns.
    pub effective: usize,
    /// The dimension of the points fixed by each stabilizing element outside the kernel
    /// (`None`: no point of the component is fixed). Off these loci a point has
    /// stabilizer exactly the kernel.
    pub fixed: Vec<Option<usize>>,
}

fn describe(component: &Component) -> Option<(usize, String, &[Poly])> {
    match component {
        Component::Point(_) => None,
        Component::ClosedPoint {
            degree,
            minimal,
            ideal,
            ..
        } => Some((
            0,
            format!(
                "{degree} points conjugate over Q(ζ), roots of an irreducible polynomial of degree {} in a linear form",
                minimal.degree()
            ),
            ideal,
        )),
        Component::Family {
            dimension,
            degree,
            ideal,
            sheets,
            parametrization,
            ..
        } => {
            let degree = degree.map_or(String::new(), |d| format!(", degree {d}"));
            let shape = match (parametrization, sheets) {
                (Some(p), _) => format!(
                    "polynomial parametrization by {} parameter(s)",
                    p.parameters.len()
                ),
                (None, Some((_, count))) => format!("{count} sheets over its free unknowns"),
                (None, None) => "no parametrization".to_string(),
            };
            Some((
                *dimension,
                format!("irreducible family of dimension {dimension}{degree}; {shape}"),
                ideal,
            ))
        }
        Component::Unresolved {
            dimension,
            points,
            ideal,
        } => {
            let size = points.map_or(String::new(), |k| format!(", {k} points"));
            Some((
                *dimension,
                format!("part of dimension {dimension}{size}, NOT proved irreducible"),
                ideal,
            ))
        }
    }
}

/// Solve one statement on one finite group.
pub fn solve_on(
    stmt: &SolveStmt,
    declared_subgroups: &[(String, String)],
    instance: &str,
    limits: GroebnerLimits,
) -> Result<Vec<SolveOutcome>, String> {
    let group = library::instance(instance)
        .ok_or_else(|| format!("`{instance}` is not a known finite group"))?;
    let n = field(stmt, &group)?;
    let order = group.order;
    let candidates = std::cell::OnceCell::new();
    let clause = stmt
        .modulo
        .as_ref()
        .map_or(String::new(), |m| m.text.clone());
    let mut outcomes = Vec::new();
    for subgroups in subgroup_choices(stmt, declared_subgroups, &group) {
        let symbolic = Symbolic {
            stmt,
            group: &group,
            n,
            subgroups: &subgroups,
        };
        let equations = symbolic.equations()?;
        let unknowns = symbolic.vars();
        let raw = solve(n, unknowns, &equations, limits).map_err(|e| e.to_string())?;
        let points: Vec<&[Cyclotomic]> = raw
            .components
            .iter()
            .filter_map(|c| match c {
                Component::Point(point) => Some(&point[..]),
                _ => None,
            })
            .collect();
        let solutions: Vec<RibbonElement> = points
            .iter()
            .map(|point| {
                let mut element = RibbonElement::zero(n);
                for (i, c) in point.iter().enumerate() {
                    element.add_term(i as u32 / order, i as u32 % order, c);
                }
                element
            })
            .collect();
        let by = action(&symbolic)?;
        let mut orbit_of: Vec<Option<usize>> = vec![None; points.len()];
        let mut orbits: Vec<Vec<usize>> = Vec::new();
        for i in 0..points.len() {
            if orbit_of[i].is_some() {
                continue;
            }
            // The acting matrices form a group, so one pass over them gives the orbit.
            let mut orbit = Vec::new();
            for m in &by {
                let moved = apply(m, points[i], n);
                let j = points
                    .iter()
                    .position(|p| **p == moved[..])
                    .ok_or_else(|| {
                        format!("the solutions are not closed under `modulo {clause}`")
                    })?;
                if orbit_of[j].is_none() {
                    orbit_of[j] = Some(orbits.len());
                    orbit.push(j);
                }
            }
            orbit.sort_unstable();
            orbits.push(orbit);
        }
        let described: Vec<(usize, String, &[Poly])> =
            raw.components.iter().filter_map(describe).collect();
        let mut families = Vec::new();
        if !described.is_empty() {
            let ideals: Vec<Vec<Poly>> = described
                .iter()
                .map(|(_, _, ideal)| ideal.to_vec())
                .collect();
            let linear = LinearAction {
                matrices: by.iter().map(|m| dense(m, n, unknowns)).collect(),
            };
            let action = weyl_num::solve::decompose::orbits(n, unknowns, &ideals, &linear, limits)
                .map_err(|e| {
                    format!("the components are not closed under `modulo {clause}`: {e}")
                })?;
            for (i, (dimension, description, _)) in described.iter().enumerate() {
                families.push(FamilySummary {
                    description: description.clone(),
                    dimension: *dimension,
                    orbit: action.orbit_of[i],
                    stabilizer: action.stabilizer[i].len(),
                    kernel: action.kernel[i].len(),
                    effective: action.effective[i],
                    fixed: action.fixed[i].iter().map(|f| f.dimension).collect(),
                });
            }
        }
        // The constructed boundaries live in Q(ζ_exponent), a subfield of Q(ζ_n).
        let mut notes = raw.notes.clone();
        let constructed = if solutions.is_empty() {
            &[][..]
        } else {
            match candidates.get_or_init(|| boundary_candidates(&group, stmt.product)) {
                Ok(entries) => entries.as_slice(),
                Err(reason) => {
                    notes.push(format!("boundary comparison unavailable: {reason}"));
                    &[]
                }
            }
        };
        let lifted: Vec<(&Vec<u32>, &Vec<u32>, RibbonElement)> = constructed
            .iter()
            .filter_map(|(subgroup, class, element)| {
                let mut out = RibbonElement::zero(n);
                for (g, h, c) in element.terms() {
                    out.add_term(g, h, &c.embed(n)?);
                }
                Some((subgroup, class, out))
            })
            .collect();
        let known = orbits
            .iter()
            .map(|orbit| {
                lifted.iter().find_map(|(subgroup, class, element)| {
                    // Any conjugate of the constructed element may be the one in the orbit.
                    let hit = (0..order).any(|x| {
                        let moved = element.conjugated(&group, x);
                        orbit.iter().any(|i| solutions[*i] == moved)
                    });
                    hit.then(|| ((*subgroup).clone(), (*class).clone()))
                })
            })
            .collect();
        outcomes.push(SolveOutcome {
            instance: instance.to_string(),
            subgroups,
            unknowns,
            free_unknowns: raw.free_unknowns,
            unresolved: raw.components.len() - solutions.len(),
            families,
            irreducible: raw.irreducible,
            solutions,
            orbits,
            known,
            complete: raw.complete,
            dimension: raw.dimension(),
            notes,
        });
    }
    Ok(outcomes)
}

/// The status of a theorem about lattice operators after the theorem pipeline.
#[derive(Debug, Clone)]
pub enum OperatorStatus {
    /// A finite instance refutes the statement.
    Refuted(String),
    /// The instances could not be evaluated.
    Failed(String),
    /// No counterexample; the statement was not sent to Lean (`--no-lean`).
    NotSent,
    /// No counterexample, but the statement has no Lean translation.
    NotTranslated(String),
    /// Lean and the Weyl kernel disagree about the translated statement on an instance:
    /// the translation is wrong, and nothing was proved.
    TranslationMismatch(String),
    /// Lean agrees with the kernel on `compared`; `skipped` were too large for Lean to
    /// evaluate. `proof` is the outcome of the proof search.
    Checked {
        compared: Vec<String>,
        skipped: Vec<String>,
        proof: Box<weyl_lean::prove::ProofReport>,
    },
}

/// Send an operator theorem through falsification, translation, the two-sided instance
/// check and the proof search.
fn check_operator_theorem(
    gauge: &crate::gauge_model::GaugeProgram,
    theorem: &crate::gauge_model::OpTheorem,
    lean: bool,
    project: &weyl_lean::lean::LeanProject,
) -> OperatorStatus {
    use weyl_lean::lean::foreign_axioms;
    use weyl_lean::prove::{
        Outcome, PortfolioPolicy, ProofBudget, RecordedPolicy, Sandbox, TacticPolicy, search,
    };
    match gauge.falsify(theorem) {
        Ok(Some(counterexample)) => return OperatorStatus::Refuted(counterexample),
        Ok(None) => {}
        Err(reason) => return OperatorStatus::Failed(reason),
    }
    if !lean {
        return OperatorStatus::NotSent;
    }
    let statement = match gauge.lean_statement(theorem) {
        Ok(statement) => statement,
        Err(reason) => return OperatorStatus::NotTranslated(reason),
    };
    let (mut compared, mut skipped) = (Vec::new(), Vec::new());
    for name in &theorem.falsify {
        let Some(group) = library::instance(name) else {
            continue;
        };
        match gauge.lean_instance_source(theorem, &group) {
            Err(reason) => return OperatorStatus::NotTranslated(reason),
            Ok(None) => skipped.push(name.clone()),
            Ok(Some((mut source, names))) => {
                for n in &names {
                    source.push_str(&format!("#print axioms {n}\n"));
                }
                let output = match project.verified(&source, &names, &[]) {
                    Ok(output) => output,
                    Err(reason) => return OperatorStatus::Failed(reason),
                };
                let mut disagreement = output.first_error().or_else(|| {
                    (!output.success).then(|| "Lean exited unsuccessfully".to_string())
                });
                if disagreement.is_none() {
                    disagreement = names.iter().find_map(|n| {
                        let foreign = output
                            .axioms_of(n)
                            .map(|a| foreign_axioms(&a, &[]))
                            .unwrap_or_else(|| vec!["(no axiom report)".to_string()]);
                        (!foreign.is_empty())
                            .then(|| format!("{n} depends on {}", foreign.join(", ")))
                    });
                }
                if let Some(reason) = disagreement {
                    return OperatorStatus::TranslationMismatch(format!("on {name}: {reason}"));
                }
                compared.push(format!("{name} ({} cases)", names.len()));
            }
        }
    }
    // Recorded proofs first, then the general portfolio; the first the kernel accepts.
    let mut policies: Vec<Box<dyn TacticPolicy>> = gauge
        .recorded_proofs(theorem)
        .into_iter()
        .map(|script| Box::new(RecordedPolicy::new(script)) as Box<dyn TacticPolicy>)
        .collect();
    policies.push(Box::new(PortfolioPolicy::default()));
    let mut last = None;
    for mut policy in policies {
        let mut sandbox = Sandbox::new(
            project,
            &theorem.name,
            statement.clone(),
            ProofBudget::default(),
        );
        match search(&mut sandbox, policy.as_mut()) {
            Ok(report) => {
                let proved = matches!(report.outcome, Outcome::Proved { .. });
                last = Some(report);
                if proved {
                    break;
                }
            }
            Err(reason) => return OperatorStatus::Failed(reason),
        }
    }
    OperatorStatus::Checked {
        compared,
        skipped,
        proof: Box::new(last.expect("the portfolio always runs")),
    }
}

/// What `run` did with the exact-layer statements.
#[derive(Debug, Clone, Default)]
pub struct ExactReport {
    pub solved: Vec<(usize, Vec<SolveOutcome>)>,
    /// Each theorem's name with the pipeline's verdict, or why it could not run.
    pub theorems: Vec<(String, Result<weyl_lean::TheoremStatus, String>)>,
    /// Each operator theorem with what the pipeline found.
    pub operator_theorems: Vec<(String, OperatorStatus)>,
    pub diagnostics: Vec<Diagnostic>,
}

impl ExactReport {
    /// Whether nothing failed: every solve ran and every theorem is proved or assumed.
    pub fn ok(&self) -> bool {
        !self.diagnostics.iter().any(Diagnostic::is_error)
            && self
                .operator_theorems
                .iter()
                .all(|(_, status)| match status {
                    OperatorStatus::NotSent => true,
                    OperatorStatus::Checked { proof, .. } => {
                        matches!(proof.outcome, weyl_lean::prove::Outcome::Proved { .. })
                    }
                    _ => false,
                })
            && self.theorems.iter().all(|(_, status)| match status {
                Ok(weyl_lean::TheoremStatus::Checked(claims)) => claims
                    .iter()
                    .all(|(_, s)| !matches!(s, weyl_lean::ClaimStatus::Unproved(_))),
                _ => false,
            })
    }
}

/// Run the exact-layer statements. With `lean` false, theorems go through `falsify` only.
pub fn execute(program: &ExactProgram, lean: bool) -> ExactReport {
    let mut report = ExactReport::default();
    let project = weyl_lean::lean::LeanProject::discover();
    for (index, stmt) in program.solves.iter().enumerate() {
        if stmt.instances.is_empty() {
            report.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0374,
                    format!(
                        "`solve for {}` has no finite instance of `{}` to solve on",
                        stmt.unknown, stmt.group
                    ),
                )
                .with_primary_label(stmt.span, "here")
                .with_help(format!(
                    "end the statement with `for {} = S₃`, or add a `check … for {} = S₃`",
                    stmt.group, stmt.group
                )),
            );
            continue;
        }
        let mut outcomes = Vec::new();
        for instance in &stmt.instances {
            match solve_on(
                stmt,
                &program.subgroups,
                instance,
                GroebnerLimits {
                    // `WEYL_MSOLVE` selects the external F4 engine for the modular
                    // images; the exact check stays here either way.
                    engine: PrimeEngine::from_env(600_000),
                    ..GroebnerLimits::default()
                },
            ) {
                Ok(found) => {
                    for outcome in &found {
                        if outcome.dimension.is_some_and(|d| d > 0) {
                            report.diagnostics.push(
                                Diagnostic::warning(
                                    DiagCode::W0376,
                                    format!(
                                        "on {instance} the solutions of `solve for {}` include a continuous family of dimension {}",
                                        stmt.unknown,
                                        outcome.dimension.unwrap_or(0)
                                    ),
                                )
                                .with_primary_label(stmt.span, "here")
                                .with_help("if the family is an orbit of a symmetry, state it with `modulo`"),
                            );
                        }
                    }
                    outcomes.extend(found);
                }
                Err(reason) => report.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0374,
                        format!("`solve` failed on {instance}: {reason}"),
                    )
                    .with_primary_label(stmt.span, "here"),
                ),
            }
        }
        report.solved.push((index, outcomes));
    }
    // Prepare independent finite checks for the entire file in one Lean invocation.
    // The normal per-theorem path below reads these verified results and owns diagnostics.
    if lean {
        let mut jobs = Vec::new();
        let mut proofs = Vec::new();
        for theorem in &program.gauge.theorems {
            if !matches!(program.gauge.falsify(theorem), Ok(None)) {
                continue;
            }
            if let Ok(statement) = program.gauge.lean_statement(theorem)
                && let Some(script) = program.gauge.recorded_proofs(theorem).into_iter().next()
            {
                proofs.push((statement, script));
            }
            for name in &theorem.falsify {
                if let Some(group) = library::instance(name)
                    && let Ok(Some((mut source, names))) =
                        program.gauge.lean_instance_source(theorem, &group)
                {
                    for n in &names {
                        source.push_str(&format!("#print axioms {n}\n"));
                    }
                    jobs.push((source, names));
                }
            }
        }
        for (theorem, _) in &program.theorems {
            if !matches!(eval::falsify(theorem), Ok(result) if result.counterexample.is_none()) {
                continue;
            }
            for claim in &theorem.claims {
                if let Ok(t) = weyl_lean::translate::translate_claim(theorem, claim)
                    && let Some(script) = library::recorded_for(&t.statement)
                {
                    proofs.push((t.statement, script));
                }
            }
            for name in &theorem.falsify {
                if let Some(group) = library::instance(name) {
                    for claim in &theorem.claims {
                        if let Ok(cases) = eval::evaluate_claim(theorem, claim, &group)
                            && let Ok((mut source, names)) = weyl_lean::translate::instance_source(
                                theorem, claim, &group, &cases,
                            )
                        {
                            for n in &names {
                                source.push_str(&format!("#print axioms {n}\n"));
                            }
                            jobs.push((source, names));
                        }
                    }
                }
            }
        }
        let _ = weyl_lean::prove::verify_batch(&project, &jobs);
        let _ = weyl_lean::prove::verify_recorded_batch(&project, &proofs);
    }
    for theorem in &program.gauge.theorems {
        let found = check_operator_theorem(&program.gauge, theorem, lean, &project);
        if let OperatorStatus::Refuted(counterexample) = &found {
            report.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0303,
                    format!(
                        "theorem `{}` is false: `{}` fails on {counterexample}",
                        theorem.name, theorem.text
                    ),
                )
                .with_primary_label(theorem.span, "refuted by a finite instance"),
            );
        }
        report.operator_theorems.push((theorem.name.clone(), found));
    }
    for (theorem, _) in &program.theorems {
        let status = if lean {
            let name = theorem.name.clone();
            let theorem_for_policy = theorem.clone();
            weyl_lean::check_theorem(
                &project,
                theorem,
                weyl_lean::prove::ProofBudget::default(),
                None,
                &mut |claim: &str| -> Box<dyn weyl_lean::prove::TacticPolicy> {
                    // A recorded proof of the same statement, if the library has one;
                    // otherwise the portfolio searches.
                    let recorded = theorem_for_policy
                        .claims
                        .iter()
                        .find(|c| c.name == claim)
                        .and_then(|c| {
                            weyl_lean::translate::translate_claim(&theorem_for_policy, c).ok()
                        })
                        .and_then(|t| library::recorded_for(&t.statement));
                    let _ = &name;
                    match recorded {
                        Some(script) => Box::new(weyl_lean::prove::RecordedPolicy::new(script)),
                        None => Box::new(weyl_lean::prove::PortfolioPolicy::default()),
                    }
                },
            )
        } else {
            match eval::falsify(theorem) {
                Ok(found) => match found.counterexample {
                    Some(c) => Ok(weyl_lean::TheoremStatus::Refuted(c)),
                    None => Err("not sent to Lean (falsify found no counterexample)".to_string()),
                },
                Err(e) => Err(e),
            }
        };
        report.theorems.push((theorem.name.clone(), status));
    }
    report
}

/// A readable account of a report.
pub fn render(program: &ExactProgram, report: &ExactReport) -> String {
    use std::fmt::Write as _;
    use weyl_lean::prove::Outcome;
    use weyl_lean::{ClaimStatus, TheoremStatus};
    let mut out = crate::gauge_model::render(&program.gauge);
    out.push_str(&crate::tensor_model::render(&program.tensor));
    out.push_str(&crate::string_net_model::render(&program.string_net));
    out.push_str(&crate::cohomology_model::render(&program.cohomology));
    for ((name, found), theorem) in report.operator_theorems.iter().zip(&program.gauge.theorems) {
        let instances = if theorem.falsify.is_empty() {
            "any instance (none named)".to_string()
        } else {
            theorem.falsify.join(", ")
        };
        let group = &program.gauge.names.group;
        let _ = writeln!(out, "theorem {name}: `{}`", theorem.text);
        let _ = match found {
            OperatorStatus::Refuted(counterexample) => {
                writeln!(out, "  REFUTED on {counterexample}")
            }
            OperatorStatus::Failed(reason) => writeln!(out, "  not checked: {reason}"),
            OperatorStatus::NotSent => {
                writeln!(
                    out,
                    "  no counterexample on {instances}; not sent to Lean; NOT proved for every {group}"
                )
            }
            OperatorStatus::NotTranslated(reason) => writeln!(
                out,
                "  no counterexample on {instances}; NOT proved for every {group}: no Lean translation ({reason})"
            ),
            OperatorStatus::TranslationMismatch(reason) => {
                writeln!(
                    out,
                    "  the Lean translation disagrees with the kernel {reason}; nothing was proved"
                )
            }
            OperatorStatus::Checked {
                compared,
                skipped,
                proof,
            } => {
                let _ = writeln!(out, "  no counterexample on {instances}");
                let _ = writeln!(
                    out,
                    "  Lean agrees with the kernel on: {}{}",
                    if compared.is_empty() {
                        "(nothing)".to_string()
                    } else {
                        compared.join(", ")
                    },
                    if skipped.is_empty() {
                        String::new()
                    } else {
                        format!("; too large for Lean to evaluate: {}", skipped.join(", "))
                    }
                );
                match &proof.outcome {
                    weyl_lean::prove::Outcome::Proved { axioms, .. } => writeln!(
                        out,
                        "  proved for every {group} by Lean's kernel ({} tactics, policy {}; axioms: {})",
                        proof.tactics.len(),
                        proof.policy,
                        axioms.join(", ")
                    ),
                    weyl_lean::prove::Outcome::Open { goals } => {
                        writeln!(
                            out,
                            "  NOT proved for every {group}; remaining goals:\n{goals}"
                        )
                    }
                    weyl_lean::prove::Outcome::Rejected { reason } => {
                        writeln!(out, "  NOT proved for every {group}; rejected: {reason}")
                    }
                }
            }
        };
    }
    for (index, outcomes) in &report.solved {
        let stmt = &program.solves[*index];
        for o in outcomes {
            let _ = write!(
                out,
                "solve for {} on {} = {}",
                stmt.unknown, stmt.group, o.instance
            );
            for (name, elements) in &o.subgroups {
                let _ = write!(out, ", {name} = {elements:?}");
            }
            let _ = writeln!(
                out,
                ": Ribbon({}, {}), {} unknowns, {} after linear elimination",
                stmt.group, stmt.product, o.unknowns, o.free_unknowns
            );
            let modulo = stmt
                .modulo
                .as_ref()
                .map_or(String::new(), |k| format!(" modulo {k}"));
            let _ = writeln!(
                out,
                "  {} solution(s) in {} orbit(s){modulo}; {}",
                o.solutions.len(),
                o.orbits.len(),
                if o.complete && o.unresolved == 0 {
                    "complete for the stated equations".to_string()
                } else if o.complete && o.irreducible {
                    format!(
                        "{} further irreducible component(s) are not points over Q(ζ); the equation decomposition is complete and verified",
                        o.unresolved
                    )
                } else if o.complete {
                    format!(
                        "{} further part(s) are not points over Q(ζ), not all proved irreducible",
                        o.unresolved
                    )
                } else {
                    "the search is NOT complete".to_string()
                }
            );
            for (orbit, known) in o.orbits.iter().zip(&o.known) {
                let label = match known {
                    Some((subgroup, class)) if class.iter().all(|k| *k == 0) => {
                        format!("matches A_H for H = {subgroup:?}")
                    }
                    Some((subgroup, class)) => {
                        format!("matches A_H^μ for H = {subgroup:?}, [μ] = {class:?}")
                    }
                    None => "no matching boundary identified".to_string(),
                };
                let _ = writeln!(out, "    orbit of {}: {label}", orbit.len());
                if known.is_none() {
                    let element = &o.solutions[orbit[0]];
                    let _ = write!(out, "      representative: {}", stmt.unknown);
                    if element.is_zero() {
                        let _ = write!(out, " = 0");
                    }
                    for (g, h, c) in element.terms() {
                        let _ = write!(out, " [{g},{h}]={c}");
                    }
                    out.push('\n');
                }
            }
            let acting = if stmt.modulo.is_some() {
                "acting elements"
            } else {
                "acting element"
            };
            for family in &o.families {
                let induced = if family.effective == 1 {
                    "each fixing it point by point".to_string()
                } else {
                    let loci: Vec<String> = family
                        .fixed
                        .iter()
                        .map(|d| d.map_or_else(|| "none".to_string(), |d| format!("dim {d}")))
                        .collect();
                    format!(
                        "{} fixing it point by point; the rest act as a group of order {}, \
                         with fixed points {}",
                        family.kernel,
                        family.effective,
                        loci.join(", ")
                    )
                };
                let _ = writeln!(
                    out,
                    "    component (orbit {}): {}; mapped to itself by {} {acting}, {induced}",
                    family.orbit, family.description, family.stabilizer,
                );
            }
            for note in &o.notes {
                let _ = writeln!(out, "  note: {note}");
            }
        }
    }
    for (name, status) in &report.theorems {
        match status {
            Ok(TheoremStatus::Refuted(c)) => {
                let _ = writeln!(out, "theorem {name}: REFUTED: {c}");
            }
            Ok(TheoremStatus::TranslationMismatch(c)) => {
                let _ = writeln!(
                    out,
                    "theorem {name}: the Lean translation disagrees with the kernel on {} (claim {}): {}",
                    c.group,
                    c.claim,
                    c.disagreement.as_deref().unwrap_or("")
                );
            }
            Ok(TheoremStatus::Checked(claims)) => {
                let _ = writeln!(
                    out,
                    "theorem {name}: no counterexample; Lean agrees with the kernel on the instances"
                );
                for (claim, status) in claims {
                    let _ = match status {
                        ClaimStatus::Proved(r) => match &r.outcome {
                            Outcome::Proved { axioms, .. } => {
                                writeln!(
                                    out,
                                    "  {claim}: proved by Lean's kernel (axioms: {})",
                                    axioms.join(", ")
                                )
                            }
                            _ => unreachable!("a proved claim has a proved outcome"),
                        },
                        ClaimStatus::Unproved(r) => match &r.outcome {
                            Outcome::Open { goals } => {
                                writeln!(out, "  {claim}: NOT proved; remaining goals:\n{goals}")
                            }
                            Outcome::Rejected { reason } => {
                                writeln!(out, "  {claim}: NOT proved; rejected: {reason}")
                            }
                            Outcome::Proved { .. } => {
                                unreachable!("an unproved claim has no proof")
                            }
                        },
                        ClaimStatus::Assumed { cite } => {
                            writeln!(
                                out,
                                "  {claim}: ASSUMED by citation \"{cite}\" (an unproved hypothesis)"
                            )
                        }
                    };
                }
            }
            Err(reason) => {
                let _ = writeln!(out, "theorem {name}: not checked: {reason}");
            }
        }
    }
    out
}
