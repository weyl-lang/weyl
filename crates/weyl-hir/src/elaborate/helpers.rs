use super::*;

// =============================================================================
// CST extraction helpers
// =============================================================================

/// The target of a `claim <target> : <properties>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ClaimSubject {
    /// None of the claimed properties is checked against the target here.
    Unchecked,
    /// A declared name, checked by its type and definition.
    Named,
    /// An expression, checked by its own type and normal form.
    Expr(ExprId),
    /// A name that nothing declares.
    Undefined,
}

pub(super) fn compact_atom_name(node: &SyntaxNode) -> String {
    node.text().trim().to_string()
}

/// An expression as it is written in the source.
pub(super) fn written_text(written: &ast::statement::Written) -> SmolStr {
    match &written.node {
        Some(node) => SmolStr::new(node.trimmed_text()),
        None => SmolStr::new(written.term.to_string()),
    }
}

/// The name a head defines or a claim is about: `ω` of `ω(k)`, `A_v^g` of `A_v^g`.
pub(super) fn defined_name(written: &ast::statement::Written) -> SmolStr {
    match (&written.term, &written.node) {
        (Term::Apply { square: false, .. }, Some(node)) => node
            .children()
            .first()
            .map(|applied| SmolStr::new(applied.trimmed_text()))
            .unwrap_or_default(),
        _ => written_text(written),
    }
}

/// The binder and, when written, its domain.
/// The binder of a big operator and the domain its subscript gives it: `⟨i,j⟩` a bond,
/// `l ∋ v` the edges at a vertex, `l ∈ ∂p` the edges around a plaquette, `i ∈ D` a named
/// domain, and a bare `i` none.
pub(super) fn big_op_binder(entries: &[Term]) -> (SmolStr, Option<DomainExpr>) {
    let opened = |t: &Term| match t {
        Term::Product(factors) => match factors.as_slice() {
            [open, name] if open.is_word("⟨") || open.is_word("<") => Some(name.spelled()),
            _ => None,
        },
        _ => None,
    };
    let closed = |t: &Term| match t {
        Term::Product(factors) => match factors.as_slice() {
            [name, close] if close.is_word("⟩") || close.is_word(">") => Some(name.spelled()),
            _ => None,
        },
        _ => None,
    };
    match entries {
        [first, second] if let (Some(i), Some(j)) = (opened(first), closed(second)) => (
            SmolStr::new(i),
            Some(DomainExpr::Bonds {
                partner: SmolStr::new(j),
            }),
        ),
        [
            Term::Relation {
                relation: term::Relation::Contains,
                lhs,
                rhs,
            },
        ] => (
            SmolStr::new(lhs.spelled()),
            Some(DomainExpr::IncidentEdges {
                vertex: SmolStr::new(rhs.spelled()),
            }),
        ),
        [
            Term::Relation {
                relation: term::Relation::In,
                lhs,
                rhs,
            },
        ] => (
            SmolStr::new(lhs.spelled()),
            Some(match rhs.boundary_of() {
                Some(plaquette) => DomainExpr::BoundaryEdges {
                    plaquette: SmolStr::new(plaquette),
                },
                None => written_domain(rhs),
            }),
        ),
        _ => (SmolStr::new(spelled_list(entries)), None),
    }
}

/// The cells a set function names: `vertices` of `vertices(Λ)`.
pub(super) fn cells_of(head: &Term) -> Option<fn(SmolStr) -> DomainExpr> {
    let Term::Name(name) = head else {
        return None;
    };
    Some(match name.as_str() {
        "sites" => DomainExpr::Sites,
        "vertices" => DomainExpr::Vertices,
        "edges" => DomainExpr::Edges,
        "plaquettes" => DomainExpr::Plaquettes,
        "cells" => DomainExpr::Cells,
        _ => return None,
    })
}

/// A domain written after `∈`: a set of sites, a range of sites, or a named domain.
pub(super) fn written_domain(domain: &Term) -> DomainExpr {
    let signed = |t: &Term| match t {
        Term::Negate(inner) => inner
            .integer()
            .and_then(|n| i64::try_from(n).ok())
            .map(|n| -n),
        other => other.integer().and_then(|n| i64::try_from(n).ok()),
    };
    let dots = |factors: &[Term]| factors.len() == 2 && factors.iter().all(|f| f.is_word("."));
    let range = |entry: &Term| match entry {
        Term::Product(factors) => match factors.as_slice() {
            [start, rest @ .., end] if dots(rest) => Some((signed(start)?, signed(end)?, false)),
            _ => None,
        },
        Term::Relation {
            relation: term::Relation::Equal,
            lhs,
            rhs,
        } => match lhs.as_ref() {
            Term::Product(factors) => match factors.as_slice() {
                [start, rest @ ..] if dots(rest) => Some((signed(start)?, signed(rhs)?, true)),
                _ => None,
            },
            _ => None,
        },
        _ => None,
    };
    match domain {
        Term::Set(entries) => {
            if let [entry] = entries.as_slice()
                && let Some((start, end, inclusive)) = range(entry)
            {
                return DomainExpr::Range {
                    start,
                    end,
                    inclusive,
                };
            }
            match entries.iter().map(signed).collect::<Option<Vec<i64>>>() {
                Some(sites) if !sites.is_empty() => DomainExpr::Listed(sites),
                _ => DomainExpr::Named(SmolStr::new(domain.spelled())),
            }
        }
        Term::Apply {
            head,
            square: false,
            args,
        } if let [host] = args.as_slice()
            && let Some(cells) = cells_of(head) =>
        {
            cells(SmolStr::new(host.spelled()))
        }
        written => match (signed(written), cells_of(written)) {
            (Some(site), _) => DomainExpr::Listed(vec![site]),
            (None, Some(cells)) => cells(SmolStr::default()),
            (None, None) => DomainExpr::Named(SmolStr::new(written.spelled())),
        },
    }
}

/// The names whose subscript starts with `binder`, in written order: `d` of `σᶻ_{d_{i+1}}`
/// for `i`.
pub(super) fn subscript_owners<'t>(written: &'t Term, binder: &str, owners: &mut Vec<&'t str>) {
    if let Term::Scripted { base, scripts } = written {
        let starts = scripts.iter().any(|script| match script {
            term::Script::Sub(entries) => entries
                .first()
                .is_some_and(|first| affine_origin(first) == binder),
            _ => false,
        });
        if starts && let Some(owner) = base.base_name() {
            owners.push(owner);
        }
    }
    for part in written.parts() {
        subscript_owners(part, binder, owners);
    }
}

/// The name an atom spells without its daggers: `c_k` of `c†_k`, `A` of `A^{†}`.
pub(super) fn undaggered_name(elements: &[SyntaxElement]) -> String {
    elements
        .iter()
        .filter_map(|element| match element {
            SyntaxElement::Token(t) if t.kind() == TokenKind::Dagger => None,
            SyntaxElement::Token(t) => Some(t.text().to_string()),
            SyntaxElement::Node(n)
                if n.kind() == SyntaxKind::SuperscriptArg
                    && script_word(&term::script(n)) == "†" =>
            {
                None
            }
            SyntaxElement::Node(n) => Some(n.trimmed_text()),
        })
        .collect()
}

/// A site written as script entries: one entry is read as a site, several are kept as
/// written (`k, σ`).
pub(super) fn site_of(entries: &[Term]) -> SiteExpr {
    match entries {
        [one] => site_term(one),
        _ => SiteExpr::Var(SmolStr::new(spelled_list(entries))),
    }
}

/// Script entries as one word, comma-separated: `k+q,σ`.
pub(super) fn spelled_list(entries: &[Term]) -> String {
    entries
        .iter()
        .map(Term::spelled)
        .collect::<Vec<_>>()
        .join(",")
}

/// A superscript as the word it spells: `⁻¹` and `^{-1}` are `-1`, `ᶻ²` is `z2`.
pub(super) fn script_word(entries: &[Term]) -> String {
    entries
        .iter()
        .map(|entry| match entry {
            Term::Negate(inner) => format!("-{}", inner.spelled()),
            other => other.spelled(),
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// `i+1` → (`i`, 1), `i−2` → (`i`, −2): an index displaced by a literal count.
pub(super) fn shifted(site: &Term) -> Option<(&Term, i64)> {
    match site.unparenthesized() {
        Term::Binary {
            operator: operator @ (term::Operator::Add | term::Operator::Subtract),
            lhs,
            rhs,
        } => {
            let count = i64::try_from(rhs.integer()?).ok()?;
            Some((
                lhs,
                if *operator == term::Operator::Add {
                    count
                } else {
                    -count
                },
            ))
        }
        _ => None,
    }
}

/// The site a subscript entry names: `d_{i+1}` is the family site `d` at `i` shifted by
/// one, `i−1` the site one cell before `i`, `1+1` the site `2`.
pub(super) fn site_term(site: &Term) -> SiteExpr {
    if let Some((prefix, [inner])) = site.subscripted() {
        let (var, delta) = shifted(inner).map_or_else(
            || (inner.spelled(), 0),
            |(var, delta)| (var.spelled(), delta),
        );
        return SiteExpr::Indexed {
            prefix: SmolStr::new(prefix),
            var: SmolStr::new(var),
            delta: i32::try_from(delta).unwrap_or(0),
        };
    }
    if let Some((var, delta)) = shifted(site) {
        if let Some(base) = var.integer().and_then(|b| i64::try_from(b).ok())
            && let Some(folded) = base.checked_add(delta)
        {
            return SiteExpr::Var(SmolStr::new(folded.to_string()));
        }
        if let Ok(delta) = i32::try_from(delta) {
            let var = SmolStr::new(var.spelled());
            return SiteExpr::Indexed {
                prefix: var.clone(),
                var,
                delta,
            };
        }
    }
    SiteExpr::Var(SmolStr::new(site.spelled()))
}

/// `site` reduced to its representative on a ring of `period` sites numbered
/// `1..=period`: a literal site modulo the period, a shifted index `i+δ` to the
/// displacement nearest zero.
pub(super) fn reduce_ring_site(site: SiteExpr, period: i64) -> SiteExpr {
    match &site {
        SiteExpr::Var(v) if let Ok(n) = v.parse::<i64>() => n.checked_sub(1).map_or(site, |m| {
            SiteExpr::Var(SmolStr::new((m.rem_euclid(period) + 1).to_string()))
        }),
        SiteExpr::Indexed { prefix, var, delta } if prefix == var => {
            let d = i64::from(*delta).rem_euclid(period);
            let d = if d > period / 2 { d - period } else { d };
            match i32::try_from(d) {
                Ok(0) => SiteExpr::Var(var.clone()),
                Ok(delta) => SiteExpr::Indexed {
                    prefix: prefix.clone(),
                    var: var.clone(),
                    delta,
                },
                Err(_) => site,
            }
        }
        _ => site,
    }
}

pub(super) fn site_expr_to_cell_site(site: &SiteExpr) -> (CellOffset, SmolStr) {
    match site {
        SiteExpr::Indexed { prefix, delta, .. } => (CellOffset::new(*delta, 0), prefix.clone()),
        SiteExpr::Var(v) => (CellOffset::new(0, 0), v.clone()),
        SiteExpr::Raw(r) => (CellOffset::new(0, 0), r.clone()),
    }
}

pub(super) fn expr_to_scalar(expr: &Expr, id: ExprId, complex: bool) -> ScalarExpr {
    match expr {
        Expr::Number(n) => ScalarExpr::Int(*n),
        Expr::ScalarRef(s) if complex && s == "i" => ScalarExpr::ImagUnit,
        Expr::ScalarRef(s) => ScalarExpr::Var(s.clone()),
        Expr::Neg(inner) => ScalarExpr::Neg(Box::new(ScalarExpr::Expr(*inner))),
        _ => ScalarExpr::Expr(id),
    }
}

/// Promote two scalar types to their common supertype (`Complex > Real > Int > Nat`).
pub(super) fn promote_scalar(a: ScalarTy, b: ScalarTy) -> ScalarTy {
    match (a, b) {
        (ScalarTy::Complex, _) | (_, ScalarTy::Complex) => ScalarTy::Complex,
        (ScalarTy::Real, _) | (_, ScalarTy::Real) => ScalarTy::Real,
        (ScalarTy::Int, _) | (_, ScalarTy::Int) => ScalarTy::Int,
        (ScalarTy::Nat, _) | (_, ScalarTy::Nat) => ScalarTy::Nat,
        (ScalarTy::Bool, ScalarTy::Bool) => ScalarTy::Bool,
    }
}

/// True iff `id` is a syntactic literal zero (`0`, `-0`, `0.0` lowered to `0 / 1`, etc.).
pub(super) fn is_literal_zero(exprs: &crate::Arena<Expr>, id: ExprId) -> bool {
    match &exprs[id] {
        Expr::Number(0) => true,
        Expr::Neg(inner) => is_literal_zero(exprs, *inner),
        Expr::Div(num, _) => is_literal_zero(exprs, *num),
        _ => false,
    }
}

/// Parse a decimal literal (e.g. `0.5`, `1.25`) into a reduced `(numerator, denominator)` pair.
/// Helper accessor for SIR lowering to inspect an interned `OpTy`.
pub fn get_op_ty(hir: &HirModule, id: ExprId) -> Option<OpTy> {
    hir.types.get_expr(id)?.ty.op_in(&hir.interner).cloned()
}
