//! Exact polynomial normal forms for finite Pauli expressions.

use std::collections::BTreeMap;
use std::rc::Rc;

use rustc_hash::{FxHashMap, FxHashSet};
use smol_str::SmolStr;
use weyl_canonical::{CRational, Monomial, OperatorAlgebra, ParamWord, PauliWord, Poly, Tensor};

use super::fermi::{
    MAX_COEFF_BITS, MAX_NF_TERMS, MAX_PARAM_POWER, Wrap, coeff_bits, param_degree, within_nf,
};
use crate::hir::{CompIdx, Expr, ExprId, GivenIdentity, HirModule, Item, ScalarExpr, SiteExpr};

pub(super) type PauliPolynomial = Poly<Tensor<ParamWord, PauliWord>>;

const MAX_FACTORED_GROUPS: usize = 256;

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
pub(super) fn bounded_mul(x: &PauliPolynomial, y: &PauliPolynomial) -> Option<PauliPolynomial> {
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

/// Split a canonical Pauli word into `(private_sites, shared_sites)`.
fn split_pauli_word(word: &PauliWord, shared: &FxHashSet<u32>) -> (PauliWord, PauliWord) {
    let mut priv_factors = Vec::new();
    let mut shared_factors = Vec::new();
    for (site, axis) in word.entries() {
        if shared.contains(&site) {
            shared_factors.push((site, axis));
        } else {
            priv_factors.push((site, axis));
        }
    }
    let (p1, priv_w) = PauliWord::from_factors(priv_factors);
    let (p2, shared_w) = PauliWord::from_factors(shared_factors);
    debug_assert_eq!(p1, weyl_canonical::Phase::One);
    debug_assert_eq!(p2, weyl_canonical::Phase::One);
    (priv_w, shared_w)
}

/// Normalize a nonzero polynomial by its leading coefficient for scalar-multiple deduplication.
fn normalize_leading(poly: &PauliPolynomial) -> PauliPolynomial {
    let Some((_, first)) = poly.terms().next() else {
        return PauliPolynomial::zero();
    };
    if let Some(inv) = first.inv() {
        let scaled = poly.scale(&inv);
        if coeff_bits(&scaled) <= MAX_COEFF_BITS / 2 {
            return scaled;
        }
    }
    poly.clone()
}

fn dedup_factored_groups(
    groups: &BTreeMap<PauliWord, PauliPolynomial>,
) -> Option<(Option<&PauliPolynomial>, Vec<PauliPolynomial>)> {
    let id = PauliWord::identity();
    let mut id_poly = None;
    let mut non_id_unique: Vec<PauliPolynomial> = Vec::new();
    for (priv_w, poly) in groups {
        if *priv_w == id {
            id_poly = Some(poly);
            continue;
        }
        let norm = normalize_leading(poly);
        if !non_id_unique.contains(&norm) {
            if non_id_unique.len() >= MAX_FACTORED_GROUPS {
                return None;
            }
            non_id_unique.push(norm);
        }
    }
    Some((id_poly, non_id_unique))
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

    /// Decide whether `[lhs, rhs]` (or `[lhs, rhs]₊`) equals a scalar `c · 𝟙`.
    /// Returns `Some(Some(c))` if scalar, `Some(None)` if guaranteed non-scalar,
    /// and `None` if undecided or outside budget.
    pub(super) fn bracket_scalar(
        &mut self,
        module: &HirModule,
        lhs: ExprId,
        rhs: ExprId,
        anti: bool,
    ) -> Option<Option<CRational>> {
        let x = self.normalize(module, lhs)?;
        let y = self.normalize(module, rhs)?;
        bracket_scalar_polys(&x, &y, anti)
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
                        | GivenIdentity::SmallParameter(_)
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

fn bracket_scalar_polys(
    x: &PauliPolynomial,
    y: &PauliPolynomial,
    anti: bool,
) -> Option<Option<CRational>> {
    if within_budget(x, y) {
        let poly = within_nf(if anti {
            x.anticommutator(y)
        } else {
            x.commutator(y)
        })?;
        let c = poly.constant();
        return Some((poly == Poly::scalar(c.clone())).then_some(c));
    }
    if param_degree(x) + param_degree(y) > MAX_PARAM_POWER
        || coeff_bits(x).saturating_add(coeff_bits(y)) > MAX_COEFF_BITS
    {
        return None;
    }
    if x.is_zero() || y.is_zero() {
        return Some(Some(CRational::zero()));
    }
    let sites_x: FxHashSet<u32> = x
        .terms()
        .flat_map(|(Tensor(_, w), _)| w.entries().map(|(s, _)| s))
        .collect();
    let shared: FxHashSet<u32> = y
        .terms()
        .flat_map(|(Tensor(_, w), _)| w.entries().map(|(s, _)| s))
        .filter(|s| sites_x.contains(s))
        .collect();
    if shared.is_empty() {
        if !anti {
            return Some(Some(CRational::zero()));
        }
        let cx = x.constant();
        let cy = y.constant();
        if *x == Poly::scalar(cx.clone()) && *y == Poly::scalar(cy.clone()) {
            let value = &(&CRational::from_i64(2) * &cx) * &cy;
            let poly = within_nf(PauliPolynomial::scalar(value))?;
            return Some(Some(poly.constant()));
        }
        return Some(None);
    }
    let split = |poly: &PauliPolynomial| -> BTreeMap<PauliWord, PauliPolynomial> {
        let mut groups: BTreeMap<PauliWord, PauliPolynomial> = BTreeMap::new();
        for (Tensor(param, word), coeff) in poly.terms() {
            let (priv_w, shared_w) = split_pauli_word(word, &shared);
            groups
                .entry(priv_w)
                .or_default()
                .add_term(Tensor(param.clone(), shared_w), coeff);
        }
        groups.retain(|_, p| !p.is_zero());
        groups
    };
    let groups_x = split(x);
    let groups_y = split(y);
    let (x_id, x_non_id) = dedup_factored_groups(&groups_x)?;
    let (y_id, y_non_id) = dedup_factored_groups(&groups_y)?;
    let mut work = 0usize;
    let mut check_pair = |a: &PauliPolynomial, b: &PauliPolynomial| -> Option<()> {
        if param_degree(a) + param_degree(b) > MAX_PARAM_POWER
            || coeff_bits(a).saturating_add(coeff_bits(b)) > MAX_COEFF_BITS
        {
            return None;
        }
        work = work.checked_add(a.n_terms().checked_mul(b.n_terms())?)?;
        (work <= MAX_NF_TERMS).then_some(())
    };
    if let (Some(a), Some(b)) = (x_id, y_id) {
        check_pair(a, b)?;
    }
    if let Some(a) = x_id {
        for b in &y_non_id {
            check_pair(a, b)?;
        }
    }
    if let Some(b) = y_id {
        for a in &x_non_id {
            check_pair(a, b)?;
        }
    }
    for a in &x_non_id {
        for b in &y_non_id {
            check_pair(a, b)?;
        }
    }
    let bracket = |a: &PauliPolynomial, b: &PauliPolynomial| -> Option<PauliPolynomial> {
        within_nf(if anti {
            a.anticommutator(b)
        } else {
            a.commutator(b)
        })
    };
    if let Some(a) = x_id {
        for b in &y_non_id {
            if !bracket(a, b)?.is_zero() {
                return Some(None);
            }
        }
    }
    if let Some(b) = y_id {
        for a in &x_non_id {
            if !bracket(a, b)?.is_zero() {
                return Some(None);
            }
        }
    }
    for a in &x_non_id {
        for b in &y_non_id {
            if !bracket(a, b)?.is_zero() {
                return Some(None);
            }
        }
    }
    match (x_id, y_id) {
        (Some(a), Some(b)) => {
            let poly = bracket(a, b)?;
            let c = poly.constant();
            Some((poly == Poly::scalar(c.clone())).then_some(c))
        }
        _ => Some(Some(CRational::zero())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use weyl_canonical::PauliAxis;

    fn poly_on(sites: &[u32], shared_site: u32, shared_axis: PauliAxis) -> PauliPolynomial {
        let mut out = PauliPolynomial::scalar(CRational::one());
        let shared = PauliPolynomial::monomial(
            Tensor(
                ParamWord::identity(),
                PauliWord::single(shared_site, shared_axis),
            ),
            CRational::one(),
        );
        for &s in sites {
            let term = PauliPolynomial::scalar(CRational::one()).add(&PauliPolynomial::monomial(
                Tensor(ParamWord::identity(), PauliWord::single(s, PauliAxis::X)),
                CRational::one(),
            ));
            out = out.mul(&term);
        }
        out.mul(&shared)
    }

    #[test]
    fn factored_bracket_decides_large_shared_support_polynomials() {
        let a = poly_on(&[1, 2, 3, 4, 5, 6, 7, 8, 9], 0, PauliAxis::Z);
        let b_comm = poly_on(&[11, 12, 13, 14, 15, 16, 17, 18, 19], 0, PauliAxis::Z);
        let b_anti = poly_on(&[11, 12, 13, 14, 15, 16, 17, 18, 19], 0, PauliAxis::X);
        assert!(a.n_terms() * b_comm.n_terms() > MAX_NF_TERMS);
        assert_eq!(
            bracket_scalar_polys(&a, &b_comm, false),
            Some(Some(CRational::zero()))
        );
        assert_eq!(bracket_scalar_polys(&a, &b_anti, false), Some(None));
        assert_eq!(
            bracket_scalar_polys(&a, &b_anti, true),
            Some(Some(CRational::zero()))
        );
    }

    #[test]
    fn bracket_enforces_result_coefficient_bit_budget() {
        let half = (MAX_COEFF_BITS / 2) as u32;
        let mut r = weyl_num::Rational::from_i64(2);
        let mut big = weyl_num::Rational::from_i64(1);
        let mut e = half;
        while e > 0 {
            if e & 1 == 1 {
                big = &big * &r;
            }
            r = &r * &r;
            e >>= 1;
        }
        let coeff = CRational::real(big);
        let p = PauliPolynomial::monomial(
            Tensor(ParamWord::identity(), PauliWord::single(0, PauliAxis::X)),
            coeff,
        );
        assert_eq!(bracket_scalar_polys(&p, &p, true), None);
    }
}
