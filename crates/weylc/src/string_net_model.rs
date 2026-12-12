//! Finite honeycomb string-net declarations and their exact instance calculations.
use std::fmt::Write;

use weyl_num::{Cyclotomic, Rational};
use weyl_syntax::{DiagCode, Diagnostic, FileId, Span, SyntaxKind, SyntaxNode};
use weyl_topo::{
    FinGroup,
    string_net::{StringNet, StringNetReport},
};

#[derive(Debug, Clone, Default)]
pub struct StringNetProgram {
    pub active: bool,
    pub report: Option<StringNetReport>,
    pub diagnostics: Vec<Diagnostic>,
    pub model_name: String,
    pub adjacent_configurations: usize,
}

fn compact(text: &str) -> String {
    text.chars().filter(|c| !c.is_whitespace()).collect()
}
fn error(code: DiagCode, span: Span, text: impl Into<String>) -> Diagnostic {
    Diagnostic::error(code, text.into()).with_primary_label(span, "string-net model")
}

fn category(description: &str) -> Result<StringNet, String> {
    let (base, override_f) = description
        .split_once("with")
        .map_or((description, None), |(a, b)| (a, Some(b)));
    let net = if base == "fusioncategoryFibonacci" {
        StringNet::fibonacci()
    } else if let Some(group) = base
        .strip_prefix("fusioncategoryVec(")
        .and_then(|x| x.strip_suffix(')'))
    {
        let group = FinGroup::named(group).ok_or_else(|| format!("unknown group {group}"))?;
        if group.order > 3 {
            return Err("explicit string-net sectors currently have a budget of three simple labels; use a smaller group".into());
        }
        StringNet::pointed(&group)
    } else {
        return Err("expected fusion category Fibonacci or Vec(G)".into());
    };
    let Some(entry) = override_f else {
        return Ok(net);
    };
    let (indices, value) = entry
        .strip_prefix("F[")
        .and_then(|x| x.split_once("]="))
        .ok_or("write an F-symbol as F[a,b,c,d,e,f] = rational")?;
    let labels: Vec<_> = indices
        .split(',')
        .map(|name| {
            net.category
                .names
                .iter()
                .position(|n| n == name)
                .ok_or_else(|| format!("unknown simple {name}"))
        })
        .collect::<Result<_, _>>()?;
    if labels.len() != 6 {
        return Err("an F-symbol needs four objects and two intermediate channels".into());
    }
    let (a, b) = value.split_once('/').unwrap_or((value, "1"));
    let a = a
        .parse::<i64>()
        .map_err(|_| "F-symbol numerator must be an integer")?;
    let b = b
        .parse::<i64>()
        .map_err(|_| "F-symbol denominator must be an integer")?;
    let rational = Rational::new_i64(a, b).map_err(|e| e.to_string())?;
    let category = net
        .category
        .with_f_symbol(
            (
                [labels[0], labels[1], labels[2], labels[3]],
                (labels[4], 0, 0),
                (labels[5], 0, 0),
            ),
            Cyclotomic::from_rational(net.category.n, rational),
        )
        .map_err(|e| e.to_string())?;
    // Loop values and vertex rotations are re-derived from the edited associator.
    StringNet::new(category).map(|edited| edited.with_metric(net.metric))
}

pub fn analyze(root: &SyntaxNode, file: FileId) -> StringNetProgram {
    let statements = root.children();
    let mut out = StringNetProgram {
        active: statements.iter().any(|s| {
            s.kind() == SyntaxKind::GivenStmt && compact(&s.trimmed_text()).contains(":StringNet<")
        }),
        ..Default::default()
    };
    if !out.active {
        return out;
    }
    let mut lattice: Option<(String, u32, u32)> = None;
    let mut data: Option<(String, StringNet)> = None;
    let mut space = None;
    let mut definition = None;
    let mut claims = Vec::new();
    for stmt in &statements {
        let text = compact(&stmt.trimmed_text());
        let span = stmt.span(file);
        match stmt.kind() {
            SyntaxKind::ModelStmt => {}
            SyntaxKind::GivenStmt => {
                let Some((name, description)) =
                    text.strip_prefix("given").and_then(|x| x.split_once(':'))
                else {
                    out.diagnostics.push(error(
                        DiagCode::E0370,
                        span,
                        "malformed string-net declaration",
                    ));
                    continue;
                };
                if description.starts_with("fusioncategory") {
                    if data.is_some() {
                        out.diagnostics.push(error(
                            DiagCode::E0370,
                            span,
                            "declare one input fusion category",
                        ));
                        continue;
                    }
                    match category(description) {
                        Ok(net) => data = Some((name.into(), net)),
                        Err(e) => out.diagnostics.push(error(DiagCode::E0370, span, e)),
                    }
                } else if let Some(extents) = description
                    .strip_prefix("honeycomblatticeonatorus(circumference")
                    .and_then(|x| x.strip_suffix(')'))
                {
                    let sizes = extents
                        .split_once(",height")
                        .and_then(|(a, b)| Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?)));
                    if lattice.is_some() {
                        out.diagnostics.push(error(
                            DiagCode::E0201,
                            span,
                            "declare one honeycomb torus",
                        ));
                    } else if let Some((lx, ly)) = sizes {
                        lattice = Some((name.into(), lx, ly));
                    } else {
                        out.diagnostics.push(error(
                            DiagCode::E0201,
                            span,
                            "torus dimensions must be positive integer literals",
                        ));
                    }
                } else if description.starts_with("StringNet<") {
                    if space.is_some() {
                        out.diagnostics.push(error(
                            DiagCode::E0370,
                            span,
                            "declare one string-net state space",
                        ));
                    } else {
                        space = Some((name.to_string(), description.to_string(), span));
                    }
                } else {
                    out.diagnostics.push(error(
                        DiagCode::E0370,
                        span,
                        format!("unsupported string-net declaration: {description}"),
                    ));
                }
            }
            SyntaxKind::DefineStmt => {
                let body = text.strip_prefix("define").unwrap_or(&text);
                if let Some((name, body)) = body.split_once('≔').or_else(|| body.split_once(":="))
                {
                    if definition.is_some() {
                        out.diagnostics.push(error(
                            DiagCode::E0370,
                            span,
                            "declare one LevinWen Hamiltonian",
                        ));
                    } else {
                        definition = Some((name.to_string(), body.to_string(), span));
                    }
                } else {
                    out.diagnostics.push(error(
                        DiagCode::E0370,
                        span,
                        "expected a LevinWen Hamiltonian definition",
                    ));
                }
            }
            SyntaxKind::ClaimStmt => claims.push((
                text.strip_prefix("claim").unwrap_or(&text).to_string(),
                span,
            )),
            _ => out.diagnostics.push(error(
                DiagCode::E0370,
                span,
                "statement is not supported in a finite string-net model",
            )),
        }
    }
    if !out.diagnostics.is_empty() {
        return out;
    }
    let (
        Some((lat, lx, ly)),
        Some((cat, net)),
        Some((field, space, space_span)),
        Some((ham, definition, span)),
    ) = (lattice, data, space, definition)
    else {
        out.diagnostics.push(error(DiagCode::E0370,root.span(file),"declare a fusion category, honeycomb torus, StringNet edge space, and LevinWen Hamiltonian"));
        return out;
    };
    if [&lat, &cat, &ham, &field]
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>()
        .len()
        != 4
    {
        out.diagnostics.push(error(
            DiagCode::E0370,
            span,
            "fusion category, lattice, state space and Hamiltonian must have distinct names",
        ));
        return out;
    }
    if space != format!("StringNet<{cat}>onedges({lat})") {
        out.diagnostics.push(error(
            DiagCode::E0370,
            space_span,
            "StringNet must reference the declared category and lattice",
        ));
    }
    if definition != format!("LevinWen({cat},{lat})") {
        out.diagnostics.push(error(
            DiagCode::E0370,
            span,
            "expected LevinWen(category, lattice) using the declared names",
        ));
    }
    if !out.diagnostics.is_empty() {
        return out;
    }
    out.model_name = ham.clone();
    let mut expected = Vec::new();
    for (claim, claim_span) in claims {
        if claim == format!("{ham}:Hermitian") || claim == format!("alltermsof{ham}commute") {
            continue;
        }
        if let Some(value) = claim.strip_prefix(&format!("dimgroundspaceof{ham}="))
            && let Ok(value) = value.parse::<i64>()
        {
            expected.push((value, claim_span));
            continue;
        }
        out.diagnostics.push(error(
            DiagCode::E0370,
            claim_span,
            format!("unsupported string-net claim: {claim}"),
        ));
    }
    if !out.diagnostics.is_empty() {
        return out;
    }
    match net.verify_torus(lx, ly) {
        Ok(report) => {
            for (expected, claim_span) in expected {
                if report.ground_state_degeneracy != Cyclotomic::from_i64(net.category.n, expected)
                {
                    out.diagnostics.push(error(
                        DiagCode::E0340,
                        claim_span,
                        format!(
                            "ground-space trace is {}, not {expected}",
                            report.ground_state_degeneracy
                        ),
                    ));
                }
            }
            out.report = Some(report);
        }
        Err(e) => out.diagnostics.push(error(DiagCode::E0371, span, e)),
    }
    if out.diagnostics.is_empty() {
        // The unwrapped patch proves local commutation independently of identifications
        // on the finite torus. Its cost is bounded by fixed support, not torus size.
        match net.verify_adjacent() {
            Ok(count) => out.adjacent_configurations = count,
            Err(e) => out.diagnostics.push(error(DiagCode::E0371, span, e)),
        }
    }
    out
}

pub fn render(program: &StringNetProgram) -> String {
    let Some(report) = &program.report else {
        return String::new();
    };
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{} : H = −Σ_v Q_v − Σ_p B_p, exact string-net Hamiltonian",
        program.model_name
    );
    let _ = writeln!(
        out,
        "honeycomb torus: {} vertices, {} edges, {} plaquettes",
        report.vertices, report.edges, report.plaquettes
    );
    let _ = writeln!(
        out,
        "B_p = Σ_s d_s B_p^s / Σ_s d_s d_s̄; each B_p^s is the six-F contraction with vertex projectors"
    );
    let _ = writeln!(
        out,
        "projectors: idempotent; Hermiticity: configuration diagonal metric, exact cyclotomic arithmetic"
    );
    let _ = writeln!(
        out,
        "19-edge adjacent patch: {} admissible configurations, commutator = 0",
        program.adjacent_configurations
    );
    let _ = writeln!(
        out,
        "torus: {} admissible states, {} adjacent pairs checked",
        report.allowed_states, report.adjacent_pairs
    );
    let _ = writeln!(
        out,
        "GSD = tr(∏_v Q_v ∏_p B_p) = {}",
        report.ground_state_degeneracy
    );
    out
}
