//! Exact polynomial normal forms for finite Pauli expressions.

use std::rc::Rc;

use rustc_hash::FxHashMap;
use smol_str::SmolStr;
use weyl_canonical::{CRational, Monomial, OperatorAlgebra, ParamWord, PauliWord, Poly, Tensor};

use super::fermi::{
    MAX_COEFF_BITS, MAX_NF_TERMS, MAX_PARAM_POWER, Wrap, coeff_bits, param_degree, within_nf,
};
use crate::hir::{CompIdx, Expr, ExprId, GivenIdentity, HirModule, Item, ScalarExpr, SiteExpr};

type PauliPolynomial = Poly<Tensor<ParamWord, PauliWord>>;

/// The expressions of a claim share site and parameter numbering. Caching across claims
/// avoids expanding the same named operator, such as a plaquette projector, repeatedly.
/// A site on a ring of known period is reduced to its representative in `1..=period`.
#[derive(Default)]
pub(super) struct PauliNormalForms {
    wrap: Wrap,
    sites: FxHashMap<(SmolStr, i32), u32>,
    parameters: FxHashMap<SmolStr, u32>,
    cache: FxHashMap<ExprId, Option<Rc<PauliPolynomial>>>,
    /// The walk reached the depth cut-off since the flag was last cleared: a result so
    /// cut off depends on how deep it was asked for, and is not cached.
    cut: bool,
}

/// Whether `x · y` stays within the normal-form budget: a product of monomials has at
/// most `|x|·|y|` terms, exponents the sum of its factors' and coefficient sizes the sum
/// of its factors'. Decided from the factors alone, without multiplying.
fn within_budget(x: &PauliPolynomial, y: &PauliPolynomial) -> bool {
    param_degree(x) + param_degree(y) <= MAX_PARAM_POWER
        && coeff_bits(x).saturating_add(coeff_bits(y)) <= MAX_COEFF_BITS
        && x.terms()
            .count()
            .checked_mul(y.terms().count())
            .is_some_and(|n| n <= MAX_NF_TERMS)
}

/// `x · y`, unless it may exceed the normal-form budget.
fn bounded_mul(x: &PauliPolynomial, y: &PauliPolynomial) -> Option<PauliPolynomial> {
    within_budget(x, y).then(|| x.mul(y))
}

/// `[x, y]` (or `[x, y]₊`), unless either product may exceed the normal-form budget.
fn bounded_bracket(
    x: &PauliPolynomial,
    y: &PauliPolynomial,
    anti: bool,
) -> Option<PauliPolynomial> {
    within_budget(x, y).then(|| {
        if anti {
            x.anticommutator(y)
        } else {
            x.commutator(y)
        }
    })
}

/// A literal index or literal index plus a displacement, such as `1` or `1+2`.
fn finite_site(site: &SiteExpr) -> Option<i32> {
    match site {
        SiteExpr::Var(number) => number.parse().ok(),
        SiteExpr::Indexed { prefix, var, delta } if prefix == var => {
            var.parse::<i32>().ok()?.checked_add(*delta)
        }
        _ => None,
    }
}

impl PauliNormalForms {
    pub(super) fn new(wrap: Wrap) -> Self {
        Self {
            wrap,
            ..Self::default()
        }
    }

    pub(super) fn normalize(
        &mut self,
        module: &HirModule,
        id: ExprId,
    ) -> Option<Rc<PauliPolynomial>> {
        self.expression(module, id, 0)
    }

    fn expression(
        &mut self,
        module: &HirModule,
        id: ExprId,
        depth: u32,
    ) -> Option<Rc<PauliPolynomial>> {
        if let Some(cached) = self.cache.get(&id) {
            return cached.clone();
        }
        // A definition may refer to itself through more than one alias.
        if depth > 96 {
            self.cut = true;
            return None;
        }
        let outer = std::mem::replace(&mut self.cut, false);
        let result = self.evaluate(module, id, depth + 1);
        if !self.cut {
            self.cache.insert(id, result.clone());
        }
        self.cut |= outer;
        result
    }

    fn evaluate(
        &mut self,
        module: &HirModule,
        id: ExprId,
        depth: u32,
    ) -> Option<Rc<PauliPolynomial>> {
        let p = match &module.exprs[id] {
            Expr::Gen {
                generator,
                comp: CompIdx::Pauli(axis),
                site,
            } => {
                let mut site = finite_site(site)?;
                if let Some(period) = self.wrap.period(generator) {
                    let period = i32::try_from(period).ok()?;
                    site = site.checked_sub(1)?.rem_euclid(period) + 1;
                }
                let next = u32::try_from(self.sites.len()).ok()?;
                let site = *self.sites.entry((generator.clone(), site)).or_insert(next);
                PauliPolynomial::monomial(
                    Tensor(ParamWord::identity(), PauliWord::single(site, *axis)),
                    CRational::one(),
                )
            }
            Expr::Ref { name, indices, .. } if indices.is_empty() => {
                return self.symbol(module, name, depth);
            }
            Expr::ScalarRef(name) => return self.symbol(module, name, depth),
            Expr::Number(n) => PauliPolynomial::scalar(CRational::from_i64(*n)),
            Expr::Adjoint(a) => self.expression(module, *a, depth)?.adjoint(),
            Expr::Neg(a) => self.expression(module, *a, depth)?.neg(),
            Expr::Add(a, b) => within_nf(
                self.expression(module, *a, depth)?
                    .add(self.expression(module, *b, depth)?.as_ref()),
            )?,
            Expr::Sub(a, b) => within_nf(
                self.expression(module, *a, depth)?
                    .sub(self.expression(module, *b, depth)?.as_ref()),
            )?,
            Expr::Mul(a, b) => bounded_mul(
                &*self.expression(module, *a, depth)?,
                &*self.expression(module, *b, depth)?,
            )?,
            Expr::Div(a, b) => {
                let denominator = self.expression(module, *b, depth)?;
                let constant = denominator.constant();
                if denominator.as_ref() != &PauliPolynomial::scalar(constant.clone()) {
                    return None;
                }
                within_nf(self.expression(module, *a, depth)?.scale(&constant.inv()?))?
            }
            Expr::Scale(s, a) => bounded_mul(
                &*self.coefficient(module, s, depth)?,
                &*self.expression(module, *a, depth)?,
            )?,
            Expr::Pow { base, exp } if (0..=16).contains(exp) => {
                let base = self.expression(module, *base, depth)?;
                let mut out = PauliPolynomial::scalar(CRational::one());
                for _ in 0..*exp {
                    out = bounded_mul(&out, &base)?;
                }
                out
            }
            Expr::Comm { lhs, rhs, anti } => bounded_bracket(
                &*self.expression(module, *lhs, depth)?,
                &*self.expression(module, *rhs, depth)?,
                *anti,
            )?,
            _ => return None,
        };
        Some(Rc::new(p))
    }

    fn symbol(
        &mut self,
        module: &HirModule,
        name: &SmolStr,
        depth: u32,
    ) -> Option<Rc<PauliPolynomial>> {
        let Some(symbol) = module.symbols.get(name) else {
            return (name == "i").then(|| Rc::new(PauliPolynomial::scalar(CRational::i())));
        };
        match &module.items[symbol.item] {
            Item::Define(d) if d.index_param.is_none() && !d.is_function => {
                self.expression(module, d.body, depth)
            }
            Item::Given(g)
                if matches!(
                    g.identity,
                    GivenIdentity::PositiveInteger
                        | GivenIdentity::Integer
                        | GivenIdentity::RealNumber
                        | GivenIdentity::SmallParameter
                        | GivenIdentity::Physical { .. }
                ) && matches!(
                    symbol.kind,
                    weyl_types::Kind::Int | weyl_types::Kind::Nat | weyl_types::Kind::Real
                ) =>
            {
                let next = self.parameters.len() as u32;
                let parameter = *self.parameters.entry(name.clone()).or_insert(next);
                Some(Rc::new(PauliPolynomial::monomial(
                    Tensor(ParamWord::var(parameter), PauliWord::identity()),
                    CRational::one(),
                )))
            }
            _ => None,
        }
    }

    fn coefficient(
        &mut self,
        module: &HirModule,
        coefficient: &ScalarExpr,
        depth: u32,
    ) -> Option<Rc<PauliPolynomial>> {
        match coefficient {
            ScalarExpr::Int(n) => Some(Rc::new(PauliPolynomial::scalar(CRational::from_i64(*n)))),
            ScalarExpr::ImagUnit => Some(Rc::new(PauliPolynomial::scalar(CRational::i()))),
            ScalarExpr::Var(name) => self.symbol(module, name, depth),
            ScalarExpr::Expr(id) => self.expression(module, *id, depth),
            ScalarExpr::Neg(inner) => Some(Rc::new(self.coefficient(module, inner, depth)?.neg())),
        }
    }
}
