//! Find the scalar series a program asks expansion passes to sample, including
//! the unnamed points in a linear expression such as (ω(0) − ν(π)) / 2.
use std::collections::BTreeSet;

use super::*;

#[derive(Default)]
pub(crate) struct SeriesPlan {
    pub points: Vec<DispersionPoint>,
    pub combinations: BTreeMap<SmolStr, BTreeMap<SmolStr, Rational>>,
}

fn point(hir: &HirModule, id: ExprId, functions: &BTreeSet<SmolStr>) -> Option<DispersionPoint> {
    let Expr::Call { callee, args } = &hir.exprs[id] else {
        return None;
    };
    if args.len() != 1 || !functions.contains(callee) {
        return None;
    }
    let (momentum, label) = match &hir.exprs[args[0]] {
        Expr::Number(0) => (Momentum::Zero, "0"),
        Expr::ScalarRef(s) if s == "π" || s == "pi" => (Momentum::Pi, "π"),
        _ => return None,
    };
    Some(DispersionPoint {
        name: format!("{callee}({label})").into(),
        function: callee.clone(),
        momentum,
    })
}

struct Linear<'a> {
    hir: &'a HirModule,
    functions: &'a BTreeSet<SmolStr>,
    available: &'a BTreeSet<SmolStr>,
    inline: BTreeMap<SmolStr, DispersionPoint>,
    inputs: BTreeMap<SmolStr, Rational>,
}

impl Linear<'_> {
    /// Keep even cancelled inputs so that both the dependency and its uncertainty
    /// survive a zero coefficient. Use the same bounds as scalar model expressions.
    fn read(&mut self, id: ExprId, depth: u32) -> Option<ParamPoly> {
        if depth > 64 {
            return None;
        }
        let hir = self.hir;
        let mut child = |id| self.read(id, depth + 1);
        let name = match &hir.exprs[id] {
            Expr::Number(n) => return Some(ParamPoly::constant(Rational::from_i64(*n))),
            Expr::Neg(a) => return Some(poly_scale(&child(*a)?, -1)),
            Expr::Add(a, b) => return bounded_poly_add(&child(*a)?, &child(*b)?, 1),
            Expr::Sub(a, b) => return bounded_poly_add(&child(*a)?, &child(*b)?, -1),
            Expr::Div(a, b) => return bounded_poly_div(child(*a)?, &child(*b)?),
            Expr::Mul(a, b) => {
                let (a, b) = (child(*a)?, child(*b)?);
                if [&a, &b]
                    .iter()
                    .all(|p| p.terms.iter().any(|(m, _)| !m.is_empty()))
                {
                    return None;
                }
                return bounded_poly_mul(&a, &b);
            }
            Expr::ScalarRef(name) if self.available.contains(name) => name.clone(),
            Expr::Ref { name, indices, .. }
                if indices.is_empty() && self.available.contains(name) =>
            {
                name.clone()
            }
            Expr::ScalarRef(_) | Expr::Ref { .. }
                if hir.types.get_expr(id).is_some_and(|ty| ty.err.is_exact()) =>
            {
                let value = resolved_poly_of(hir, id)?;
                return value
                    .terms
                    .iter()
                    .all(|(mono, _)| mono.is_empty())
                    .then_some(value);
            }
            Expr::Call { .. } => {
                let p = point(hir, id, self.functions)?;
                let name = p.name.clone();
                self.inline.insert(name.clone(), p);
                name
            }
            _ => return None,
        };
        self.inputs.insert(name.clone(), Rational::zero());
        Some(ParamPoly::linear(name, Rational::one()))
    }
}

pub(crate) fn series_plan(hir: &HirModule) -> SeriesPlan {
    let expansions: BTreeSet<_> = hir
        .items
        .iter()
        .filter_map(|(_, item)| match item {
            Item::Expand(e) => Some(e.name.clone()),
            _ => None,
        })
        .collect();
    let mut all_functions = BTreeSet::new();
    let functions: BTreeSet<_> = dispersions(hir)
        .into_iter()
        .map(|d| (d.name, d.operator))
        .chain(weights(hir).into_iter().map(|w| (w.name, w.operator)))
        .chain(
            structure_factors(hir)
                .into_iter()
                .map(|s| (s.name, s.operator)),
        )
        .filter_map(|(name, op)| {
            all_functions.insert(name.clone());
            expansions.contains(&op).then_some(name)
        })
        .collect();
    if expansions.is_empty() && all_functions.is_empty() {
        return SeriesPlan::default();
    }
    let mut available: BTreeSet<_> = vacuum_densities(hir)
        .into_iter()
        .filter_map(|v| expansions.contains(&v.operator).then_some(v.name))
        .collect();
    let mut plan = SeriesPlan::default();
    let mut inline = BTreeMap::new();
    for (_, item) in hir.items.iter() {
        let Item::Define(d) = item else { continue };
        if let Some(mut p) = point(hir, d.body, &all_functions) {
            if functions.contains(&p.function) {
                available.insert(d.name.clone());
            }
            p.name = d.name.clone();
            plan.points.push(p);
            continue;
        }
        if d.is_function
            || d.index_param.is_some()
            || !matches!(d.form, DefinitionForm::Expression(_))
        {
            continue;
        }
        if !is_scalar(hir, d.body) || (available.is_empty() && functions.is_empty()) {
            continue;
        }
        let mut expr = Linear {
            hir,
            functions: &functions,
            available: &available,
            inline: BTreeMap::new(),
            inputs: BTreeMap::new(),
        };
        let Some(poly) = expr.read(d.body, 0) else {
            continue;
        };
        if expr.inputs.is_empty() || poly.terms.iter().any(|(m, _)| m.is_empty()) {
            continue;
        }
        for (mono, coeff) in poly.terms {
            if let Some((name, _)) = mono.first_key_value() {
                expr.inputs.insert(name.clone(), coeff);
            }
        }
        inline.extend(expr.inline);
        plan.combinations.insert(d.name.clone(), expr.inputs);
        available.insert(d.name.clone());
    }
    plan.points.extend(inline.into_values());
    plan
}
