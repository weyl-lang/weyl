//! Exact-layer statements of a program: `unknown`
//! declarations, `solve for … such that …`, and `theorem`.
//!
//! [`analyze`] is the static half and runs as part of `check`. It applies T-Solve:
//!
//! * the group of `Ribbon(G)` must be declared (`E0370`);
//! * a `solve` equation may contain exact quantities only, and an unknown may occur
//!   nowhere but in `solve` (`E0374`);
//! * with `modulo K`, every equation set must be invariant under the action of `K`,
//!   checked by bounded exhaustion on the statement's instances (`E0375`).
//!
//! [`execute`] is the dynamic half and runs as part of `run`: it solves on each instance,
//! sorts the solutions into orbits, reports continuous families (`W0376`), and sends
//! theorems through the Lean pipeline.

use std::collections::BTreeMap;

use weyl_lean::ir::{Prop, Term, Theorem};
use weyl_lean::parse::{ParseError, Scope, parse_equations, parse_theorem};
use weyl_lean::{eval, library};
use weyl_num::Cyclotomic;
use weyl_num::solve::{Component, GroebnerLimits, Poly, solve};
use weyl_syntax::{DiagCode, Diagnostic, FileId, Span, SyntaxKind, SyntaxNode};
use weyl_topo::boundary::constructed_boundaries;
use weyl_topo::{FinGroup, RibbonElement};

/// A `solve` statement after static checking.
#[derive(Debug, Clone)]
pub struct SolveStmt {
    pub unknown: String,
    pub group: String,
    pub equations: Vec<Prop>,
    /// `modulo K`: the group or subgroup parameter acting on the solutions.
    pub modulo: Option<String>,
    /// The finite groups to solve on.
    pub instances: Vec<String>,
    pub span: Span,
}

/// The exact-layer content of a program.
#[derive(Debug, Clone, Default)]
pub struct ExactProgram {
    /// Declared `finite group` parameters.
    pub groups: Vec<String>,
    /// Declared subgroups with their groups.
    pub subgroups: Vec<(String, String)>,
    /// Declared unknowns with the group of their ribbon algebra.
    pub unknowns: Vec<(String, String)>,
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
    let tensor = crate::tensor_model::analyze(root, file);
    if tensor.active {
        return ExactProgram {
            diagnostics: tensor.diagnostics.clone(),
            tensor,
            pure: true,
            ..Default::default()
        };
    }
    let cohomology = crate::cohomology_model::analyze(root, file);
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
                if kind == "finite group" {
                    out.groups.extend(names);
                } else if let Some(of) = kind.strip_prefix("subgroup of ") {
                    out.subgroups
                        .extend(names.into_iter().map(|n| (n, of.trim().to_string())));
                } else if let Some(algebra) = kind.strip_prefix("unknown coefficients of ") {
                    let group = algebra
                        .trim()
                        .strip_prefix("Ribbon(")
                        .and_then(|g| g.strip_suffix(')'));
                    match group {
                        Some(g) => out.unknowns.extend(names.into_iter().map(|n| (n, g.trim().to_string()))),
                        None => out.diagnostics.push(error(
                            DiagCode::E0374,
                            span,
                            format!("unknown coefficients live in a ribbon algebra `Ribbon(G)`, not in `{}`", algebra.trim()),
                        )),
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
                for group in out.groups.clone() {
                    if let Some((_, names)) = instances_of(&text, &group) {
                        check_instances.push((group, names));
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
    for (name, group) in out.unknowns.clone() {
        if !out.groups.contains(&group) {
            let span = statements
                .iter()
                .find(|s| s.kind() == SyntaxKind::GivenStmt && mentions(&s.trimmed_text(), &name))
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

    out.gauge = crate::gauge_model::analyze(root, file, &out.groups, &out.subgroups);
    out.diagnostics
        .extend(out.gauge.diagnostics.iter().cloned());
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
                let Some((_, group)) = out.unknowns.iter().find(|(n, _)| *n == unknown).cloned()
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
                let mut modulo = None;
                if let Some((equations, by)) = body.clone().split_once(" modulo ") {
                    modulo = Some(by.trim().to_string());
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
                if let Some(k) = &modulo
                    && *k != group
                    && !scope.subgroups.contains(k)
                {
                    out.diagnostics.push(error(
                        DiagCode::E0375,
                        span,
                        format!("`{k}` in `modulo {k}` is neither `{group}` nor a declared subgroup of it"),
                    ));
                    continue;
                }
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
                for (name, _) in &out.unknowns {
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

    fn constant(&self, element: &RibbonElement) -> PolyRibbon {
        element
            .terms()
            .map(|(g, h, c)| ((g, h), Poly::constant(self.n, self.vars(), c.clone())))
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
            ),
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
            Term::Mul(a, b) => {
                let (a, b) = (self.term(a)?, self.term(b)?);
                let mut out = PolyRibbon::new();
                for ((g, h), p) in &a {
                    for ((_, h2), q) in b.range((*g, 0)..=(*g, u32::MAX)) {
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

/// The elements a `modulo` clause acts with, for each choice of the subgroup parameters.
fn acting(stmt: &SolveStmt, group: &FinGroup, subgroups: &[(String, Vec<u32>)]) -> Vec<u32> {
    match &stmt.modulo {
        None => vec![0],
        Some(k) if *k == stmt.group => (0..group.order).collect(),
        Some(k) => subgroups
            .iter()
            .find(|(n, _)| n == k)
            .map(|(_, e)| e.clone())
            .unwrap_or_else(|| vec![0]),
    }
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
            Term::S(a) | Term::T(a) => uses(a, name),
            Term::Mul(a, b) => uses(a, name) || uses(b, name),
            Term::Label(..) | Term::Vacuum | Term::Unknown(_) => false,
        }
    }
    let used: Vec<&String> = declared
        .iter()
        .filter(|(name, of)| {
            *of == stmt.group
                && (stmt.modulo.as_ref() == Some(name)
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

/// T-Solve: conjugation by every acting element maps the equation set to itself.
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
            n: group.exponent(),
            subgroups: &subgroups,
        };
        let equations = symbolic.equations()?;
        let normal: Vec<Poly> = equations.iter().map(Poly::monic).collect();
        let order = group.order;
        let vars = symbolic.vars();
        for x in acting(stmt, group, &subgroups) {
            let images: Vec<Poly> = (0..order * order)
                .map(|i| {
                    let (g, h) = (group.conjugate(i / order, x), group.conjugate(i % order, x));
                    Poly::var(symbolic.n, vars, (g * order + h) as usize)
                })
                .collect();
            for e in &normal {
                let moved = e.substitute(&images, vars).monic();
                if !normal.contains(&moved) {
                    return Err(format!(
                        "conjugation by element {x} of `{}` does not preserve the equations",
                        stmt.modulo.as_deref().unwrap_or("")
                    ));
                }
            }
        }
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
    /// Whether those elements fix every point of the component.
    pub pointwise: bool,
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
    let n = group.exponent();
    let order = group.order;
    let constructed = constructed_boundaries(&group)?;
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
        let mut solutions = Vec::new();
        for component in &raw.components {
            if let Component::Point(point) = component {
                let mut element = RibbonElement::zero(n);
                for (i, c) in point.iter().enumerate() {
                    element.add_term(i as u32 / order, i as u32 % order, c);
                }
                solutions.push(element);
            }
        }
        let by = acting(stmt, &group, &subgroups);
        let mut orbit_of: Vec<Option<usize>> = vec![None; solutions.len()];
        let mut orbits: Vec<Vec<usize>> = Vec::new();
        for i in 0..solutions.len() {
            if orbit_of[i].is_some() {
                continue;
            }
            // The acting elements form a group, so one pass over them gives the orbit.
            let mut orbit = Vec::new();
            for &x in &by {
                let moved = solutions[i].conjugated(&group, x);
                let j = solutions.iter().position(|s| *s == moved).ok_or_else(|| {
                    format!(
                        "the solutions are not closed under `modulo {}`",
                        stmt.modulo.as_deref().unwrap_or("")
                    )
                })?;
                if orbit_of[j].is_none() {
                    orbit_of[j] = Some(orbits.len());
                    orbit.push(j);
                }
            }
            orbit.sort_unstable();
            orbits.push(orbit);
        }
        // The action on the unknowns: the coefficient of (g, h) moves to (g^x, h^x).
        let described: Vec<(usize, String, &[Poly])> =
            raw.components.iter().filter_map(describe).collect();
        let mut families = Vec::new();
        if !described.is_empty() {
            let permutations: Vec<Vec<usize>> = by
                .iter()
                .map(|&x| {
                    (0..unknowns as u32)
                        .map(|i| {
                            (group.conjugate(i / order, x) * order + group.conjugate(i % order, x))
                                as usize
                        })
                        .collect()
                })
                .collect();
            let ideals: Vec<Vec<Poly>> = described
                .iter()
                .map(|(_, _, ideal)| ideal.to_vec())
                .collect();
            let action =
                weyl_num::solve::decompose::orbits(n, unknowns, &ideals, &permutations, limits)
                    .map_err(|e| {
                        format!(
                            "the components are not closed under `modulo {}`: {e}",
                            stmt.modulo.as_deref().unwrap_or("")
                        )
                    })?;
            for (i, (dimension, description, _)) in described.iter().enumerate() {
                families.push(FamilySummary {
                    description: description.clone(),
                    dimension: *dimension,
                    orbit: action.orbit_of[i],
                    stabilizer: action.stabilizer[i].len(),
                    pointwise: action.pointwise[i],
                });
            }
        }
        let known = orbits
            .iter()
            .map(|orbit| {
                constructed.iter().find_map(|(subgroup, class, element)| {
                    // Any conjugate of the constructed element may be the one in the orbit.
                    let hit = (0..order).any(|x| {
                        let moved = element.conjugated(&group, x);
                        orbit.iter().any(|i| solutions[*i] == moved)
                    });
                    hit.then(|| (subgroup.clone(), class.clone()))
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
            notes: raw.notes.clone(),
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
            &project,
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
                GroebnerLimits::default(),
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
            if let Ok(statement) = program.gauge.lean_statement(theorem) {
                if let Some(script) = program.gauge.recorded_proofs(theorem).into_iter().next() {
                    proofs.push((statement, script));
                }
            }
            for name in &theorem.falsify {
                if let Some(group) = library::instance(name) {
                    if let Ok(Some((mut source, names))) =
                        program.gauge.lean_instance_source(theorem, &group)
                    {
                        for n in &names {
                            source.push_str(&format!("#print axioms {n}\n"));
                        }
                        jobs.push((source, names));
                    }
                }
            }
        }
        for (theorem, _) in &program.theorems {
            if !matches!(eval::falsify(theorem), Ok(result) if result.counterexample.is_none()) {
                continue;
            }
            for claim in &theorem.claims {
                if let Ok(t) = weyl_lean::translate::translate_claim(theorem, claim) {
                    if let Some(script) = library::recorded_for(&t.statement) {
                        proofs.push((t.statement, script));
                    }
                }
            }
            for name in &theorem.falsify {
                if let Some(group) = library::instance(name) {
                    for claim in &theorem.claims {
                        if let Ok(cases) = eval::evaluate_claim(theorem, claim, &group) {
                            if let Ok((mut source, names)) = weyl_lean::translate::instance_source(
                                theorem, claim, &group, &cases,
                            ) {
                                for n in &names {
                                    source.push_str(&format!("#print axioms {n}\n"));
                                }
                                jobs.push((source, names));
                            }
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
                ": {} unknowns, {} after linear elimination",
                o.unknowns, o.free_unknowns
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
                    "the list is complete".to_string()
                } else if o.complete && o.irreducible {
                    format!(
                        "{} further irreducible component(s) are not points over Q(ζ); the decomposition is complete and verified",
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
                        format!("A_H for H = {subgroup:?}")
                    }
                    Some((subgroup, class)) => {
                        format!("A_H^μ for H = {subgroup:?}, [μ] = {class:?}")
                    }
                    None => "not one of the constructed boundaries A_H^μ".to_string(),
                };
                let _ = writeln!(out, "    orbit of {}: {label}", orbit.len());
            }
            let acting = if stmt.modulo.is_some() {
                "acting elements"
            } else {
                "acting element"
            };
            for family in &o.families {
                let _ = writeln!(
                    out,
                    "    component (orbit {}): {}; mapped to itself by {} {acting}, {}",
                    family.orbit,
                    family.description,
                    family.stabilizer,
                    if family.pointwise {
                        "each fixing it point by point"
                    } else {
                        "not all fixing it point by point"
                    }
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
