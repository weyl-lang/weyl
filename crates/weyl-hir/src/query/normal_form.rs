use super::*;

// =============================================================================
// Operator normal form (rule ClaimEq)
// =============================================================================

/// Key of a normal-form entry: reference-strip row, whether the term is summed over its
/// translation orbit, and the local Pauli word with its leftmost cell moved to `x = 0`.
pub type NormalWord = (i32, bool, Vec<(i64, i32, SmolStr, u8)>);

/// Exact normal form of an operator expression: every additive term is expanded to core
/// Pauli words on the reference strip and coefficients are collected as polynomials.
pub type OperatorNormalForm = BTreeMap<NormalWord, ParamPoly>;

/// Pauli axis per `(cell offset, field)` of a single-term product.
pub(crate) type PauliFactors =
    BTreeMap<(weyl_types::CellOffset, SmolStr), weyl_canonical::PauliAxis>;

/// Evaluate the exact algebraic phase of a single-term Pauli product expression so that
/// same-site products such as `X Z X = -Z` preserve their sign in both `ClaimEq` and SIR
/// lowering (`PauliGrade` intentionally discards phase).
pub(crate) fn pauli_expr_phase(
    hir: &HirModule,
    id: ExprId,
) -> Option<(weyl_canonical::Phase, PauliFactors)> {
    let mut memo = PhaseMemo::default();
    let found = pauli_phase(hir, id, 0, &mut memo);
    if memo.cut { None } else { found }
}

/// Phases of the definitions met by [`pauli_phase`], each computed once.
type PhaseMemo = DefineMemo<SmolStr, Option<(weyl_canonical::Phase, PauliFactors)>>;

fn pauli_phase(
    hir: &HirModule,
    id: ExprId,
    depth: u32,
    memo: &mut PhaseMemo,
) -> Option<(weyl_canonical::Phase, PauliFactors)> {
    use weyl_canonical::Phase;
    if depth > 64 {
        memo.cut = true;
        return None;
    }
    match &hir.exprs[id] {
        Expr::Gen { .. } => {
            let op = get_op_ty(hir, id)?;
            let GradeSet::Single(g) = &op.reps.pauli else {
                return None;
            };
            Some((Phase::One, g.factors.clone()))
        }
        Expr::Neg(inner) => {
            let (p, factors) = pauli_phase(hir, *inner, depth + 1, memo)?;
            Some((p * Phase::MinusOne, factors))
        }
        Expr::Scale(_, inner) => pauli_phase(hir, *inner, depth + 1, memo),
        Expr::Div(a, b)
            if hir.types.get_expr(*a).is_some_and(|t| t.ty.is_op())
                && hir.types.get_expr(*b).is_some_and(|t| {
                    matches!(
                        t.ty,
                        weyl_types::Ty::Scalar(_) | weyl_types::Ty::Series { .. }
                    )
                }) =>
        {
            pauli_phase(hir, *a, depth + 1, memo)
        }
        Expr::Mul(a, b)
            if hir.types.get_expr(*a).is_some_and(|t| {
                matches!(
                    t.ty,
                    weyl_types::Ty::Scalar(_) | weyl_types::Ty::Series { .. }
                )
            }) && hir.types.get_expr(*b).is_some_and(|t| t.ty.is_op()) =>
        {
            pauli_phase(hir, *b, depth + 1, memo)
        }
        Expr::Mul(a, b)
            if hir.types.get_expr(*a).is_some_and(|t| t.ty.is_op())
                && hir.types.get_expr(*b).is_some_and(|t| {
                    matches!(
                        t.ty,
                        weyl_types::Ty::Scalar(_) | weyl_types::Ty::Series { .. }
                    )
                }) =>
        {
            pauli_phase(hir, *a, depth + 1, memo)
        }
        Expr::Mul(a, b) => {
            let (pa, mut fa) = pauli_phase(hir, *a, depth + 1, memo)?;
            let (pb, fb) = pauli_phase(hir, *b, depth + 1, memo)?;
            let mut phase = pa * pb;
            for (site, ax_b) in fb {
                match fa.get(&site).copied() {
                    Some(ax_a) => {
                        let (p, combined) = ax_a.mul(ax_b);
                        phase = phase * p;
                        match combined {
                            Some(ax) => {
                                fa.insert(site, ax);
                            }
                            None => {
                                fa.remove(&site);
                            }
                        }
                    }
                    None => {
                        fa.insert(site, ax_b);
                    }
                }
            }
            Some((phase, fa))
        }
        Expr::Adjoint(inner) => {
            let (p, factors) = pauli_phase(hir, *inner, depth + 1, memo)?;
            let conj_p = match p {
                Phase::One => Phase::One,
                Phase::MinusOne => Phase::MinusOne,
                Phase::I => Phase::MinusI,
                Phase::MinusI => Phase::I,
            };
            Some((conj_p, factors))
        }
        Expr::Pow { base, exp } if *exp >= 0 => {
            let (p, factors) = pauli_phase(hir, *base, depth + 1, memo)?;
            let mut pow_p = Phase::One;
            for _ in 0..(*exp % 4) {
                pow_p = pow_p * p;
            }
            if *exp % 2 == 0 {
                Some((pow_p, BTreeMap::new()))
            } else {
                Some((pow_p, factors))
            }
        }
        Expr::Ref { name, .. } if family(hir, name).is_none() => {
            let body = define_body(hir, name)?;
            if body == id {
                return None;
            }
            memo.through(name.clone(), None, |memo| {
                pauli_phase(hir, body, depth + 1, memo)
            })
        }
        _ => None,
    }
}

/// True when `id` is an operator product containing an unexpanded additive sum (`Add`/`Sub`)
/// inside its operator operands (e.g. `(X_a + X_a) Z_b`), whose multiplicity cannot be
/// recovered from `PauliGrade` alone.
pub(crate) fn product_contains_sum(hir: &HirModule, id: ExprId) -> bool {
    /// Each definition is walked once per context (inside a product or not). A cycle or a
    /// walk cut off by the depth limit is undecided, which counts as containing a sum.
    fn walk(
        hir: &HirModule,
        id: ExprId,
        in_mul: bool,
        memo: &mut DefineMemo<(SmolStr, bool), bool>,
        depth: u32,
    ) -> bool {
        if depth > 64 {
            memo.cut = true;
            return true;
        }
        let is_op = |eid: ExprId| hir.types.get_expr(eid).is_some_and(|t| t.ty.is_op());
        match &hir.exprs[id] {
            Expr::Add(_, _) | Expr::Sub(_, _) if in_mul => true,
            Expr::Mul(a, b) if is_op(*a) && is_op(*b) => {
                walk(hir, *a, true, memo, depth + 1) || walk(hir, *b, true, memo, depth + 1)
            }
            Expr::Mul(a, _) if is_op(*a) => walk(hir, *a, in_mul, memo, depth + 1),
            Expr::Mul(_, b) if is_op(*b) => walk(hir, *b, in_mul, memo, depth + 1),
            Expr::Scale(_, inner) | Expr::Neg(inner) | Expr::Adjoint(inner) => {
                walk(hir, *inner, in_mul, memo, depth + 1)
            }
            Expr::Pow { base, exp } => walk(hir, *base, in_mul || *exp > 1, memo, depth + 1),
            Expr::Div(a, _) if is_op(*a) => walk(hir, *a, in_mul, memo, depth + 1),
            Expr::Ref { name, .. }
                if family(hir, name).is_none()
                    && define_body(hir, name).is_some_and(|b| b != id) =>
            {
                let body = define_body(hir, name).expect("checked above");
                memo.through((name.clone(), in_mul), in_mul, |memo| {
                    walk(hir, body, in_mul, memo, depth + 1)
                })
            }
            _ => false,
        }
    }
    let mut memo = DefineMemo::default();
    walk(hir, id, false, &mut memo, 0) || memo.cut
}

/// Normal form of the operator `root`, or why it cannot be computed.
pub fn operator_normal_form(
    hir: &HirModule,
    catalog: &StabilizerCatalog,
    root: ExprId,
) -> Result<OperatorNormalForm, String> {
    let all = conservation_catalog(hir, catalog);
    let terms = additive_terms(hir, root)?;
    let mut out: OperatorNormalForm = BTreeMap::new();
    for term in &terms {
        if matches!(hir.exprs[term.body], Expr::Number(0)) {
            continue;
        }
        if !term.extra_domains.is_empty() {
            return Err(format!(
                "term `{}` appears inside nested sums, which cannot be reduced to a single orbit",
                term.name
            ));
        }
        if product_contains_sum(hir, term.body) {
            return Err(format!(
                "term `{}` multiplies a sum of operators; expand the product before normal-form comparison",
                term.name
            ));
        }
        let mut coeff = coeff_poly(hir, term)
            .ok_or_else(|| format!("coefficient of `{}` is not a polynomial", term.name))?;
        let is_family =
            matches!(&hir.exprs[term.body], Expr::Ref { name, .. } if family(hir, name).is_some());
        if !is_family && let Some((phase, _)) = pauli_expr_phase(hir, term.body) {
            match phase {
                weyl_canonical::Phase::One => {}
                weyl_canonical::Phase::MinusOne => coeff = poly_scale(&coeff, -1),
                weyl_canonical::Phase::I | weyl_canonical::Phase::MinusI => {
                    return Err(format!(
                        "term `{}` has imaginary Pauli product phase",
                        term.name
                    ));
                }
            }
        }
        let summed = term.domain.is_some();
        for (row, grade) in term_instances(hir, &all, term)? {
            let GradeSet::Single(g) = &grade else {
                return Err(format!("term `{}` is not a single Pauli word", term.name));
            };
            let dx = if summed {
                g.factors
                    .keys()
                    .map(|(off, _)| i64::from(off.0[0]))
                    .min()
                    .unwrap_or(0)
            } else {
                0
            };
            let mut word: Vec<(i64, i32, SmolStr, u8)> = g
                .factors
                .iter()
                .map(|((off, label), axis)| {
                    let rank = match axis {
                        weyl_canonical::PauliAxis::X => 0,
                        weyl_canonical::PauliAxis::Y => 1,
                        weyl_canonical::PauliAxis::Z => 2,
                    };
                    (i64::from(off.0[0]) - dx, off.0[1], label.clone(), rank)
                })
                .collect();
            word.sort();
            let slot = out
                .entry((row, summed, word))
                .or_insert_with(|| ParamPoly { terms: Vec::new() });
            *slot = poly_add(slot, &coeff);
        }
    }
    out.retain(|_, c| !c.terms.is_empty());
    Ok(out)
}

/// One-line description of a normal-form word for diagnostics.
pub fn describe_normal_word(word: &NormalWord) -> String {
    let factors: Vec<String> = word
        .2
        .iter()
        .map(|(x, y, sub, ax)| format!("σ{}@({x},{y})[{sub}]", ["ˣ", "ʸ", "ᶻ"][*ax as usize]))
        .collect();
    format!(
        "{}{} in row {}",
        if word.1 { "Σ " } else { "" },
        factors.join(" "),
        word.0
    )
}

// =============================================================================
// ΔQ selection rule for perturbation terms
// =============================================================================

/// Scalar coefficient and sign embedded in an indexed family's defining body
/// (e.g. `P_i ≔ −2 σᶻ_{d_i}` has family body coefficient `−2`).
fn family_body_coeff_phased(
    hir: &HirModule,
    id: ExprId,
    depth: u32,
    memo: &mut PhaseMemo,
) -> Option<(weyl_canonical::Phase, ParamPoly)> {
    use weyl_canonical::Phase;
    if depth > 64 {
        memo.cut = true;
        return None;
    }
    let is_scalar = |eid: ExprId| {
        hir.types.get_expr(eid).is_some_and(|t| {
            matches!(
                t.ty,
                weyl_types::Ty::Scalar(_) | weyl_types::Ty::Series { .. }
            )
        })
    };
    let is_op = |eid: ExprId| hir.types.get_expr(eid).is_some_and(|t| t.ty.is_op());
    match &hir.exprs[id] {
        Expr::Add(_, _) | Expr::Sub(_, _) => None,
        Expr::Neg(inner) => {
            let (p, poly) = family_body_coeff_phased(hir, *inner, depth + 1, memo)?;
            Some((p * Phase::MinusOne, poly))
        }
        Expr::Adjoint(inner) => {
            let (p, poly) = family_body_coeff_phased(hir, *inner, depth + 1, memo)?;
            let conj_p = match p {
                Phase::One => Phase::One,
                Phase::MinusOne => Phase::MinusOne,
                Phase::I => Phase::MinusI,
                Phase::MinusI => Phase::I,
            };
            Some((conj_p, poly))
        }
        Expr::Scale(s, inner) => {
            let (p, poly) = family_body_coeff_phased(hir, *inner, depth + 1, memo)?;
            Some((p, bounded_poly_mul(&scalar_poly(hir, s)?, &poly)?))
        }
        Expr::Mul(a, b) if is_scalar(*a) && is_op(*b) => {
            let (p, poly) = family_body_coeff_phased(hir, *b, depth + 1, memo)?;
            Some((p, bounded_poly_mul(&expr_poly(hir, *a, 0)?, &poly)?))
        }
        Expr::Mul(a, b) if is_op(*a) && is_scalar(*b) => {
            let (p, poly) = family_body_coeff_phased(hir, *a, depth + 1, memo)?;
            Some((p, bounded_poly_mul(&expr_poly(hir, *b, 0)?, &poly)?))
        }
        Expr::Mul(a, b) if is_op(*a) && is_op(*b) => {
            let (pa_c, ca) = family_body_coeff_phased(hir, *a, depth + 1, memo)?;
            let (pb_c, cb) = family_body_coeff_phased(hir, *b, depth + 1, memo)?;
            let (p_full, _) = pauli_phase(hir, id, 0, memo)?;
            let (pa_e, _) = pauli_phase(hir, *a, 0, memo)?;
            let (pb_e, _) = pauli_phase(hir, *b, 0, memo)?;
            // `pa_c * pb_c` already carries the phases of `a` and `b`; multiply by the
            // extra commutation/multiplication phase `p_full / (pa_e * pb_e)`.
            let inv = |ph: Phase| match ph {
                Phase::One => Phase::One,
                Phase::MinusOne => Phase::MinusOne,
                Phase::I => Phase::MinusI,
                Phase::MinusI => Phase::I,
            };
            let total_phase = pa_c * pb_c * p_full * inv(pa_e) * inv(pb_e);
            Some((total_phase, bounded_poly_mul(&ca, &cb)?))
        }
        Expr::Div(a, b) if is_op(*a) && is_scalar(*b) => {
            let (p, num) = family_body_coeff_phased(hir, *a, depth + 1, memo)?;
            Some((p, bounded_poly_div(num, &expr_poly(hir, *b, 0)?)?))
        }
        _ => {
            let p = pauli_phase(hir, id, 0, memo).map_or(Phase::One, |(ph, _)| ph);
            Some((p, ParamPoly::constant(Rational::one())))
        }
    }
}

/// The phases of shared definitions are computed once for the whole body.
fn family_body_coeff(hir: &HirModule, id: ExprId) -> Option<ParamPoly> {
    let mut memo = PhaseMemo::default();
    let found = family_body_coeff_phased(hir, id, 0, &mut memo);
    if memo.cut {
        return None;
    }
    let (phase, poly) = found?;
    match phase {
        weyl_canonical::Phase::One => Some(poly),
        weyl_canonical::Phase::MinusOne => Some(poly_scale(&poly, -1)),
        weyl_canonical::Phase::I | weyl_canonical::Phase::MinusI => None,
    }
}

/// Coefficient of a term as a polynomial in the model parameters, if it is one.
pub fn coeff_poly(hir: &HirModule, term: &HamTerm) -> Option<ParamPoly> {
    let mut acc = ParamPoly::constant(Rational::from_i64(term.sign));
    for c in &term.coeffs {
        acc = bounded_poly_mul(&acc, &scalar_poly(hir, c)?)?;
    }
    for &r in &term.recip_coeffs {
        acc = bounded_poly_div(acc, &expr_poly(hir, r, 0)?)?;
    }
    if let Expr::Ref { name, .. } = &hir.exprs[term.body]
        && let Some(fam) = family(hir, name)
        && let Some(body) = define_body(hir, &fam.base).or_else(|| define_body(hir, &fam.name))
    {
        acc = bounded_poly_mul(&acc, &family_body_coeff(hir, body)?)?;
    }
    Some(acc)
}

fn scalar_poly(hir: &HirModule, s: &ScalarExpr) -> Option<ParamPoly> {
    match s {
        ScalarExpr::Int(n) => Some(ParamPoly::constant(Rational::from_i64(*n))),
        ScalarExpr::Var(v) => Some(ParamPoly::linear(v.clone(), Rational::one())),
        ScalarExpr::Neg(inner) => Some(poly_scale(&scalar_poly(hir, inner)?, -1)),
        ScalarExpr::ImagUnit => None,
        ScalarExpr::Expr(id) => expr_poly(hir, *id, 0),
    }
}

pub(super) fn expr_poly(hir: &HirModule, id: ExprId, depth: u32) -> Option<ParamPoly> {
    if depth > 64 {
        return None;
    }
    match &hir.exprs[id] {
        Expr::Number(n) => Some(ParamPoly::constant(Rational::from_i64(*n))),
        // The imaginary unit, or a summation index used as a site-dependent weight (typed
        // an integer by the elaborator): no polynomial in the couplings. An undeclared
        // lattice size such as `L` stays a parameter.
        Expr::ScalarRef(name)
            if hir.symbols.get(name).is_none()
                && hir.types.get_expr(id).is_some_and(|t| {
                    matches!(
                        t.ty,
                        weyl_types::Ty::Scalar(
                            weyl_types::ScalarTy::Complex | weyl_types::ScalarTy::Int
                        )
                    )
                }) =>
        {
            None
        }
        Expr::ScalarRef(name) => Some(ParamPoly::linear(name.clone(), Rational::one())),
        Expr::Neg(inner) => Some(poly_scale(&expr_poly(hir, *inner, depth + 1)?, -1)),
        Expr::Mul(a, b) => bounded_poly_mul(
            &expr_poly(hir, *a, depth + 1)?,
            &expr_poly(hir, *b, depth + 1)?,
        ),
        Expr::Add(a, b) => bounded_poly_add(
            &expr_poly(hir, *a, depth + 1)?,
            &expr_poly(hir, *b, depth + 1)?,
            1,
        ),
        Expr::Sub(a, b) => bounded_poly_add(
            &expr_poly(hir, *a, depth + 1)?,
            &expr_poly(hir, *b, depth + 1)?,
            -1,
        ),
        Expr::Div(a, b) => bounded_poly_div(
            expr_poly(hir, *a, depth + 1)?,
            &expr_poly(hir, *b, depth + 1)?,
        ),
        Expr::Pow { base, exp } if *exp >= 0 => {
            try_poly_pow(expr_poly(hir, *base, depth + 1)?, *exp as u64)
        }
        _ => None,
    }
}

use weyl_sir::{accumulate_product, poly_normalize};
pub use weyl_sir::{poly_add, poly_mul, poly_scale, try_poly_mul};

/// Whether every coefficient of `p` stays within [`MAX_POW_COEFF_BITS`] bits and `p`
/// within [`MAX_POW_TERMS`] terms: the bounds every source-built polynomial keeps.
fn within_source_bounds(p: &ParamPoly) -> bool {
    p.terms.len() <= MAX_POW_TERMS
        && p.terms
            .iter()
            .all(|(_, c)| c.numer().bits().max(c.denom().bits()) <= MAX_POW_COEFF_BITS)
}

/// A sum of source-built polynomials (`a ± b` as written), `None` once it passes
/// [`MAX_POW_TERMS`] terms or a coefficient passes [`MAX_POW_COEFF_BITS`] bits.
pub(super) fn bounded_poly_add(a: &ParamPoly, b: &ParamPoly, sign: i64) -> Option<ParamPoly> {
    if a.terms.len().saturating_add(b.terms.len()) > MAX_POW_TERMS.saturating_mul(2) {
        return None;
    }
    let k = Rational::from_i64(sign);
    let sum = poly_normalize(
        a.terms.iter().cloned().chain(
            b.terms
                .iter()
                .map(|(m, c)| (m.clone(), c.clone() * k.clone())),
        ),
    );
    within_source_bounds(&sum).then_some(sum)
}

/// `num / den` for a source-built `den` that is a nonzero rational constant (including
/// decimal literals `a / 10^k`); `None` for any other divisor, or once a coefficient of
/// the quotient passes [`MAX_POW_COEFF_BITS`] bits.
pub(super) fn bounded_poly_div(num: ParamPoly, den: &ParamPoly) -> Option<ParamPoly> {
    let [(mono, c)] = den.terms.as_slice() else {
        return None;
    };
    if !mono.is_empty() || c.is_zero() {
        return None;
    }
    let inv = c.inv().ok()?;
    let quotient = poly_normalize(num.terms.into_iter().map(|(m, k)| (m, k * inv.clone())));
    within_source_bounds(&quotient).then_some(quotient)
}

/// The most terms a power of a parameter polynomial may expand to.
const MAX_POW_TERMS: usize = 1 << 16;
/// The most term-by-term products one multiplication step of a power may take.
const MAX_POW_PAIRS: usize = 1 << 24;
/// The largest exponent applied to a polynomial whose coefficients can grow.
const MAX_POW_EXP: u64 = 4096;
/// The most bits a coefficient of a source-built product may reach: nested powers such as
/// `((2^4096)^4096)^4096` stay within [`MAX_POW_EXP`] at every level, yet their value does
/// not fit in memory.
const MAX_POW_COEFF_BITS: u64 = 1 << 14;

/// A product of source-built polynomials (a step of [`try_poly_pow`], or a written
/// product), refused before any work when it would take more than [`MAX_POW_PAIRS`]
/// products, and as soon as it passes [`MAX_POW_TERMS`] terms or a coefficient passes
/// [`MAX_POW_COEFF_BITS`] bits.
pub(super) fn bounded_poly_mul(a: &ParamPoly, b: &ParamPoly) -> Option<ParamPoly> {
    if a.terms.len().saturating_mul(b.terms.len()) > MAX_POW_PAIRS {
        return None;
    }
    accumulate_product(a, b, MAX_POW_TERMS, MAX_POW_COEFF_BITS)
}

/// `base^exp` by repeated squaring, returning `None` on exponent overflow, when a step
/// would exceed [`MAX_POW_PAIRS`] products, [`MAX_POW_TERMS`] terms or
/// [`MAX_POW_COEFF_BITS`] coefficient bits, or past [`MAX_POW_EXP`] for a base whose
/// coefficients can grow.
pub fn try_poly_pow(mut base: ParamPoly, mut exp: u64) -> Option<ParamPoly> {
    // Coefficients grow like `c^exp`; only a unit monomial (or zero) stays small under a huge
    // exponent.
    let unit_monomial = match base.terms.as_slice() {
        [] => true,
        [(_, c)] => *c == Rational::one() || *c == -Rational::one(),
        _ => false,
    };
    if exp > MAX_POW_EXP && !unit_monomial {
        return None;
    }
    if base.terms.len() > MAX_POW_TERMS {
        return None;
    }
    let mut acc = ParamPoly::constant(Rational::one());
    while exp > 0 {
        if exp & 1 == 1 {
            acc = bounded_poly_mul(&acc, &base)?;
        }
        exp >>= 1;
        if exp > 0 {
            base = bounded_poly_mul(&base, &base)?;
        }
    }
    Some(acc)
}

/// Allowed quasiparticle-number changes of each perturbation term.
///
/// `H₀ = −Σ w_t G_t` gives every stabilizer the cost `w_t / g` in units of `ε₀ = 2g`. A
/// perturbation flips the stabilizers it anticommutes with; depending on the state each flip
/// raises or lowers `Q` by its cost, so the allowed `ΔQ` are all signed sums of the costs.
/// Costs stay symbolic in the model parameters (`{−J, J}`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaQTable {
    /// `perturbation term name -> allowed ΔQ`, sorted and deduplicated.
    pub allowed: BTreeMap<SmolStr, Vec<ParamPoly>>,
    /// `H₀ term name -> cost`.
    pub costs: BTreeMap<SmolStr, ParamPoly>,
}

/// Derive the `ΔQ` rule of every `perturbation` term against the stabilizers `unperturbed`.
///
/// Only which stabilizers a term violates enters, so `_theory` is not consulted.
pub fn delta_q_table<T: AnyonTheory>(
    hir: &HirModule,
    catalog: &StabilizerCatalog,
    _theory: &T,
    unperturbed: &[HamTerm],
    perturbation: &[HamTerm],
) -> DeltaQTable {
    // Stabilizer catalog of H₀ itself: its family terms, plus bare Pauli terms as one-row
    // families. Weights are `−coefficient`.
    let mut h0 = StabilizerCatalog {
        families: Vec::new(),
        condensed_boundaries: BTreeMap::new(),
        ..catalog.clone()
    };
    if h0.region_rep_y.is_empty() {
        // No anyon-labelled catalog was built: lay out the minimal reference strip.
        h0.ref_height_w = hir.lattice.ref_height(1);
        h0.region_rep_y = hir
            .lattice
            .region_classes(1)
            .into_iter()
            .map(|(class, rep)| (class.id, rep))
            .collect();
        if hir.lattice.open_y() {
            h0.bottom_region = Some(crate::lattice::BOTTOM);
            h0.top_region = Some(crate::lattice::TOP);
        }
    }
    let mut weights: BTreeMap<SmolStr, ParamPoly> = BTreeMap::new();
    let mut bare_keys: Vec<(RegionClassId, weyl_types::PauliGrade, SmolStr)> = Vec::new();
    for term in unperturbed {
        let Some(coeff) = coeff_poly(hir, term) else {
            continue;
        };
        let weight = poly_scale(&coeff, -1);
        if let Expr::Ref { name, .. } = &hir.exprs[term.body]
            && let Some(fam) = family(hir, name)
        {
            let key = fam.name.clone();
            if let Some(prev) = weights.get_mut(&key) {
                *prev = poly_add(prev, &weight);
            } else {
                weights.insert(key.clone(), weight);
                h0.families.push(StabilizerFamilySpec {
                    family: key,
                    templates_by_region: fam.templates.clone(),
                    y_domain: fam.y_domain,
                    excitation: AnyonId(1),
                    dual_probe: None,
                });
            }
        } else {
            let op = get_op_ty(hir, term.body);
            let region = match &term.domain {
                Some(DomainExpr::Cells(b)) => hir.lattice.region_of(b),
                _ => None,
            }
            .or(op.as_ref().map(|o| o.supp.region));
            let bare_weight = match pauli_expr_phase(hir, term.body) {
                Some((weyl_canonical::Phase::MinusOne, _)) => poly_scale(&weight, -1),
                _ => weight,
            };
            if let (Some(grade), Some(region)) =
                (op.and_then(|o| o.reps.pauli.as_single().cloned()), region)
            {
                // Give each structurally distinct inline stabilizer its own family key so
                // distinct inline Pauli products (`term`) do not overwrite each other's costs.
                if let Some((_, _, existing_key)) = bare_keys
                    .iter()
                    .find(|(r, g, _)| *r == region && *g == grade)
                {
                    if let Some(prev) = weights.get_mut(existing_key) {
                        *prev = poly_add(prev, &bare_weight);
                    }
                } else {
                    let key = SmolStr::new(format!("__bare_{}", bare_keys.len()));
                    let y_domain = if region == BULK {
                        match &term.domain {
                            Some(DomainExpr::Plaquettes(_)) => YDomain::PlaquetteRows,
                            _ => YDomain::VertexRows,
                        }
                    } else {
                        YDomain::SingleRow {
                            at_top: region == crate::lattice::TOP,
                        }
                    };
                    bare_keys.push((region, grade.clone(), key.clone()));
                    weights.insert(key.clone(), bare_weight);
                    h0.families.push(StabilizerFamilySpec {
                        family: key,
                        templates_by_region: BTreeMap::from([(region, grade)]),
                        y_domain,
                        excitation: AnyonId(1),
                        dual_probe: None,
                    });
                }
            }
        }
    }
    // Drop stabilizers whose signed weights cancelled to zero (e.g. `-Z_a - X_a Z_a X_a`).
    weights.retain(|_, w| !w.terms.is_empty());
    h0.families.retain(|f| weights.contains_key(&f.family));

    // ε₀ = 2g with g the exact arbitrary-precision gcd of the integer content of the weights.
    let mut g = Rational::zero();
    for w in weights.values() {
        for (_, c) in &w.terms {
            if let Some(next) = g.gcd_integers(c) {
                g = next;
            }
        }
    }
    if g.is_zero() {
        g = Rational::one();
    }
    let costs: BTreeMap<SmolStr, ParamPoly> = weights
        .iter()
        .map(|(name, w)| {
            let scaled = ParamPoly {
                terms: w
                    .terms
                    .iter()
                    .map(|(m, c)| (m.clone(), c.clone() / g.clone()))
                    .collect(),
            };
            (name.clone(), scaled)
        })
        .collect();

    let mut allowed: BTreeMap<SmolStr, Vec<ParamPoly>> = BTreeMap::new();
    for term in perturbation {
        let Ok(insts) = term_instances(hir, &h0, term) else {
            continue;
        };
        let mut values: Vec<ParamPoly> = Vec::new();
        for (row, grade) in insts {
            for g in grade_elems(&grade) {
                // Each violated stabilizer contributes ± its cost; which stabilizers a term
                // violates does not depend on how their excitations fuse.
                let hits = syndrome_hits(&h0, g, row);
                let flipped: Vec<&ParamPoly> = hits
                    .iter()
                    .filter_map(|(pos, _)| costs.get(pos.split('@').next().unwrap_or("")))
                    .collect();
                // Accumulate all distinct reachable signed sums ±cost_1 ± ... ± cost_k
                // without an exponential 2^k enumeration cap.
                let mut sums: Vec<ParamPoly> = vec![ParamPoly { terms: Vec::new() }];
                for cost in &flipped {
                    let mut next: Vec<ParamPoly> = Vec::with_capacity(sums.len() * 2);
                    for s in &sums {
                        for sign in [-1, 1] {
                            let cand = poly_add(s, &poly_scale(cost, sign));
                            if !next.contains(&cand) {
                                next.push(cand);
                            }
                        }
                    }
                    sums = next;
                }
                for sum in sums {
                    if !values.contains(&sum) {
                        values.push(sum);
                    }
                }
            }
        }
        values.sort_by_key(|p| format!("{:?}", p.terms));
        let slot = allowed.entry(term.name.clone()).or_default();
        for v in values {
            if !slot.contains(&v) {
                slot.push(v);
            }
        }
    }
    DeltaQTable { allowed, costs }
}

fn rational_to_i64(c: &Rational) -> Option<i64> {
    if c.is_integer() {
        c.numer().to_string().parse::<i64>().ok()
    } else {
        None
    }
}

/// The integer value of a constant polynomial.
pub fn poly_as_int(p: &ParamPoly) -> Option<i32> {
    match p.terms.as_slice() {
        [] => Some(0),
        [(mono, c)] if mono.is_empty() => rational_to_i64(c).and_then(|n| i32::try_from(n).ok()),
        _ => None,
    }
}
