//! Exact polynomial normal forms for finite Pauli expressions.

use std::rc::Rc;

use rustc_hash::FxHashMap;
use smol_str::SmolStr;
use weyl_canonical::{CRational, Monomial, OperatorAlgebra, ParamWord, PauliWord, Poly, Tensor};

use crate::hir::{CompIdx, Expr, ExprId, GivenIdentity, HirModule, Item, ScalarExpr, SiteExpr};

type PauliPolynomial = Poly<Tensor<ParamWord, PauliWord>>;

/// The expressions of a claim share site and parameter numbering. Caching across claims
/// avoids expanding the same named operator, such as a plaquette projector, repeatedly.
#[derive(Default)]
pub(super) struct PauliNormalForms {
    sites: FxHashMap<(SmolStr, i32), u32>,
    parameters: FxHashMap<SmolStr, u32>,
    cache: FxHashMap<ExprId, Option<Rc<PauliPolynomial>>>,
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
            return None;
        }
        let result = self.evaluate(module, id, depth + 1);
        self.cache.insert(id, result.clone());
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
                let site = finite_site(site)?;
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
            Expr::Add(a, b) => self
                .expression(module, *a, depth)?
                .add(self.expression(module, *b, depth)?.as_ref()),
            Expr::Sub(a, b) => self
                .expression(module, *a, depth)?
                .sub(self.expression(module, *b, depth)?.as_ref()),
            Expr::Mul(a, b) => self
                .expression(module, *a, depth)?
                .mul(self.expression(module, *b, depth)?.as_ref()),
            Expr::Div(a, b) => {
                let denominator = self.expression(module, *b, depth)?;
                let constant = denominator.constant();
                if denominator.as_ref() != &PauliPolynomial::scalar(constant.clone()) {
                    return None;
                }
                self.expression(module, *a, depth)?.scale(&constant.inv()?)
            }
            Expr::Scale(s, a) => self
                .coefficient(module, s, depth)?
                .mul(self.expression(module, *a, depth)?.as_ref()),
            Expr::Pow { base, exp } if (0..=16).contains(exp) => {
                self.expression(module, *base, depth)?.pow(*exp as u32)
            }
            Expr::Comm { lhs, rhs, anti } => {
                let a = self.expression(module, *lhs, depth)?;
                let b = self.expression(module, *rhs, depth)?;
                if *anti {
                    a.anticommutator(&b)
                } else {
                    a.commutator(&b)
                }
            }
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
