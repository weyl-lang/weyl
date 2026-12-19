//! Type queries over a typed [`HirModule`].
//!
//! The functions here are pure in the module and the stabilizer catalog, so the elaborator's
//! global rules, SIR lowering and tools all ask the same questions and get the same answers.
//! [`TypeDb`] wraps them behind the memoized query interface `type_of` / `syndrome` /
//! `conserved` / `check_item`.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use rustc_hash::FxHashMap;
use smol_str::SmolStr;
use weyl_num::Rational;
use weyl_syntax::{DiagCode, Diagnostic, Span};
use weyl_topo::{AnyonId, AnyonTheory};
use weyl_types::{
    AbelianTopoTheory, AnyonCharge, ChargeSet, ConservedSet, GradeSet, OpTyId, PauliGrade,
    RegionClassId, RowTerm, StabilizerCatalog, StabilizerFamilySpec, SyndromeError, Typed, YDomain,
    compute_conserved_rows, syndrome_hits, synth_syndrome,
};

use crate::elaborate::get_op_ty;
use crate::hir::{
    DefinitionForm, DomainExpr, Expr, ExprId, FamilyTemplates, HirModule, Item, ItemId, ScalarExpr,
    TheoryMorphism,
};
use crate::lattice::{BULK, IndexError};
use crate::sir::ParamPoly;

/// Named theory map in the source program, including expanded definitions.
pub fn theory_morphism<'a>(hir: &'a HirModule, name: &str) -> Option<&'a TheoryMorphism> {
    hir.morphisms.get(name)
}

/// All named theory maps in name order.
pub fn theory_morphisms(hir: &HirModule) -> impl Iterator<Item = (&SmolStr, &TheoryMorphism)> {
    hir.morphisms.iter()
}

/// One additive term `coeffs · Σ_domain body` of a Hamiltonian.
#[derive(Debug, Clone)]
pub struct HamTerm {
    pub name: SmolStr,
    pub body: ExprId,
    pub coeffs: Vec<ScalarExpr>,
    /// Scalar denominators from enclosing `op / scalar` divisions.
    pub recip_coeffs: Vec<ExprId>,
    /// Overall sign from enclosing `−` and subtraction.
    pub sign: i64,
    pub domain: Option<DomainExpr>,
    /// Any outer sum domains when this term appeared inside nested sums `Σ_a (Σ_b ...)`.
    pub extra_domains: Vec<DomainExpr>,
}

/// The anyon theory of the module: `D(G)` for the declared gauge group, `D(ℤ₂)` when no
/// topological order is declared.
pub fn theory_of(hir: &HirModule) -> AbelianTopoTheory {
    hir.items
        .iter()
        .find_map(|(_, item)| match item {
            Item::Given(decl) => match &decl.identity {
                crate::hir::GivenIdentity::TopoOrder { group, .. } => {
                    crate::expand_model::parse_abelian_group(
                        &crate::hir::GivenIdentity::topo_group_name(group),
                    )
                }
                _ => None,
            },
            _ => None,
        })
        .map(|g| AbelianTopoTheory::new(weyl_topo::AbelianDouble::from_group(g)))
        .unwrap_or_else(AbelianTopoTheory::z2)
}

/// Body expression of `define <name> ≔ …`.
pub fn define_body(hir: &HirModule, name: &str) -> Option<ExprId> {
    // The last definition wins, as in the symbol table.
    hir.items
        .iter()
        .filter_map(|(_, item)| match item {
            Item::Define(d) if d.name == name => Some(d.body),
            _ => None,
        })
        .last()
}

/// The model Hamiltonian, from declarations only: the target of a
/// `claim … : Hermitian`, else the target of an `expand`, else the unique
/// operator definition that no other operator definition refers to. Never chosen
/// by the spelling of a name.
pub fn model_hamiltonian(hir: &HirModule) -> Option<SmolStr> {
    if let Some(h) = &hir.hamiltonian {
        return Some(h.clone());
    }
    let expanded = hir.items.iter().find_map(|(_, item)| match item {
        Item::Expand(e) => match &hir.exprs[e.target] {
            Expr::Ref { name, .. } => Some(name.clone()),
            _ => None,
        },
        _ => None,
    });
    if expanded.is_some() {
        return expanded;
    }
    let is_operator = |name: &str| {
        hir.types
            .named_types
            .get(name)
            .is_some_and(|t| t.ty.as_op().is_some() || t.ty.as_model().is_some())
    };
    let operators: Vec<(SmolStr, ExprId)> = hir
        .items
        .iter()
        .filter_map(|(_, item)| match item {
            Item::Define(d) if is_operator(&d.name) => Some((d.name.clone(), d.body)),
            _ => None,
        })
        .collect();
    let mut referenced = std::collections::BTreeSet::new();
    for (name, body) in &operators {
        if let Some(src) = theory_morphism(hir, name).and_then(TheoryMorphism::source_name) {
            referenced.insert(src.into());
        }
        collect_refs(hir, *body, &mut referenced);
    }
    let mut roots = operators
        .iter()
        .map(|(name, _)| name)
        .filter(|name| !referenced.contains(*name))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter();
    match (roots.next(), roots.next()) {
        (Some(root), None) => Some(root.clone()),
        _ => None,
    }
}

/// Names referenced anywhere inside `id` (iterative, no depth limit).
pub(crate) fn collect_refs(
    hir: &HirModule,
    root: ExprId,
    out: &mut std::collections::BTreeSet<SmolStr>,
) {
    let mut stack = vec![root];
    let mut seen = std::collections::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        match &hir.exprs[id] {
            Expr::Sum { body, .. } | Expr::Prod { body, .. } => stack.push(*body),
            Expr::Mul(a, b) | Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Div(a, b) => {
                stack.push(*a);
                stack.push(*b);
            }
            Expr::Comm { lhs, rhs, .. } => {
                stack.push(*lhs);
                stack.push(*rhs);
            }
            Expr::Neg(a) | Expr::Scale(_, a) | Expr::Adjoint(a) | Expr::Act { on: a, .. } => {
                stack.push(*a);
            }
            Expr::Pow { base, .. } => stack.push(*base),
            Expr::Call { callee, args } => {
                out.insert(callee.clone());
                stack.extend(args.iter().copied());
            }
            Expr::Braket { op: Some(op), .. } => stack.push(*op),
            Expr::Morphism(morphism) => {
                if let Some(src) = morphism.source_name() {
                    out.insert(src.into());
                }
            }
            Expr::Ref { name, .. } | Expr::ScalarRef(name) => {
                out.insert(name.clone());
            }
            _ => {}
        }
    }
}

/// The scalar `define name ≔ …` as a polynomial in the model's parameters, with
/// references to other scalar definitions substituted.
pub fn define_poly(hir: &HirModule, name: &str) -> Option<ParamPoly> {
    resolved_poly_of(hir, define_body(hir, name)?)
}

/// Expansions of definitions within one query, each computed once however often it is
/// referenced: `a₁ ≔ a₀ + a₀, a₂ ≔ a₁ + a₁, …` costs one expansion per definition, not
/// `2ⁿ`. A reference to a definition still being expanded (a cycle, which a redefinition
/// can close) gets the query's fail-closed value. A walk cut off by the depth limit marks
/// the whole query `cut`, and the query then fails closed, so every recorded expansion is
/// valid wherever the definition is met again.
struct DefineMemo<K, V> {
    done: FxHashMap<K, V>,
    active: Vec<K>,
    cut: bool,
}

impl<K, V> Default for DefineMemo<K, V> {
    fn default() -> Self {
        Self {
            done: FxHashMap::default(),
            active: Vec::new(),
            cut: false,
        }
    }
}

impl<K: std::hash::Hash + Eq + Clone, V: Clone> DefineMemo<K, V> {
    /// The expansion of the definition `key`, computed by `expand` on first use.
    fn through(&mut self, key: K, cyclic: V, expand: impl FnOnce(&mut Self) -> V) -> V {
        if let Some(done) = self.done.get(&key) {
            return done.clone();
        }
        if self.active.contains(&key) {
            return cyclic;
        }
        self.active.push(key.clone());
        let value = expand(self);
        self.active.pop();
        self.done.insert(key, value.clone());
        value
    }
}

/// [`resolved_poly`] from the top, failing closed when the walk was cut off.
fn resolved_poly_of(hir: &HirModule, id: ExprId) -> Option<ParamPoly> {
    let mut memo = DefineMemo::default();
    let poly = resolved_poly(hir, id, 0, &mut memo);
    if memo.cut { None } else { poly }
}

/// [`expr_poly`] that also substitutes references to scalar definitions.
fn resolved_poly(
    hir: &HirModule,
    id: ExprId,
    depth: u32,
    memo: &mut DefineMemo<SmolStr, Option<ParamPoly>>,
) -> Option<ParamPoly> {
    if depth > 64 {
        memo.cut = true;
        return None;
    }
    let reference = match &hir.exprs[id] {
        Expr::Ref { name, indices, .. } if indices.is_empty() => Some(name),
        Expr::ScalarRef(name) => Some(name),
        _ => None,
    };
    if let Some(name) = reference
        && let Some(body) = define_body(hir, name)
    {
        return memo.through(name.clone(), None, |memo| {
            resolved_poly(hir, body, depth + 1, memo)
        });
    }
    let mut two = |a: ExprId, b: ExprId| {
        Some((
            resolved_poly(hir, a, depth + 1, memo)?,
            resolved_poly(hir, b, depth + 1, memo)?,
        ))
    };
    match &hir.exprs[id] {
        Expr::Neg(inner) => Some(poly_scale(
            &resolved_poly(hir, *inner, depth + 1, memo)?,
            -1,
        )),
        Expr::Mul(a, b) => two(*a, *b).and_then(|(a, b)| bounded_poly_mul(&a, &b)),
        Expr::Add(a, b) => two(*a, *b).and_then(|(a, b)| bounded_poly_add(&a, &b, 1)),
        Expr::Sub(a, b) => two(*a, *b).and_then(|(a, b)| bounded_poly_add(&a, &b, -1)),
        Expr::Div(a, b) => two(*a, *b).and_then(|(num, den)| bounded_poly_div(num, &den)),
        Expr::Pow { base, exp } if *exp >= 0 => {
            try_poly_pow(resolved_poly(hir, *base, depth + 1, memo)?, *exp as u64)
        }
        _ => expr_poly(hir, id, depth),
    }
}

/// A vacuum-energy density `define e ≔ (⟨vac| H |vac⟩ − E_ref) / L`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VacuumDensity {
    /// The defined observable (`e₀`).
    pub name: SmolStr,
    /// The operator whose vacuum expectation is taken (`H_eff`).
    pub operator: SmolStr,
    /// The subtracted reference energy, as a parameter polynomial (`−J(2W+1)L`).
    pub offset: ParamPoly,
    /// The extent the energy is divided by (`L`).
    pub per: SmolStr,
}

/// Every definition of the form `(⟨vac| H |vac⟩ − E_ref) / L` or `⟨vac| H |vac⟩ / L`.
pub fn vacuum_densities(hir: &HirModule) -> Vec<VacuumDensity> {
    let mut out = Vec::new();
    for (_, item) in hir.items.iter() {
        let Item::Define(d) = item else { continue };
        if d.is_function || d.index_param.is_some() {
            continue;
        }
        let Expr::Div(num, den) = &hir.exprs[d.body] else {
            continue;
        };
        let Expr::ScalarRef(per) = &hir.exprs[*den] else {
            continue;
        };
        let (braket, offset) = match &hir.exprs[*num] {
            Expr::Sub(a, b) => match resolved_poly_of(hir, *b) {
                Some(off) => (*a, off),
                None => continue,
            },
            _ => (*num, ParamPoly { terms: Vec::new() }),
        };
        let Expr::Braket {
            bra: Some(bra),
            op: Some(op),
            ket: Some(ket),
        } = &hir.exprs[braket]
        else {
            continue;
        };
        if bra != ket || !matches!(bra.as_str(), "vac" | "0" | "GS" | "Ω") {
            continue;
        }
        let operator = match &hir.exprs[*op] {
            Expr::Ref { name, indices, .. } if indices.is_empty() => name.clone(),
            Expr::ScalarRef(name) => name.clone(),
            _ => continue,
        };
        out.push(VacuumDensity {
            name: d.name.clone(),
            operator,
            offset,
            per: per.clone(),
        });
    }
    out
}

/// A one-particle dispersion `define ω(k) ≔ one-particle dispersion of H_eff`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dispersion {
    /// The defined function (`ω`).
    pub name: SmolStr,
    /// The effective operator whose one-particle block it describes (`H_eff`).
    pub operator: SmolStr,
}

/// Every definition of the form `f(k) ≔ one-particle dispersion of H`.
pub fn dispersions(hir: &HirModule) -> Vec<Dispersion> {
    let mut out = Vec::new();
    for (_, item) in hir.items.iter() {
        let Item::Define(d) = item else { continue };
        if let DefinitionForm::Dispersion { of } = &d.form {
            out.push(Dispersion {
                name: d.name.clone(),
                operator: of.clone(),
            });
        }
    }
    out
}

/// A momentum at which a dispersion has an exact rational series.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Momentum {
    Zero,
    Pi,
}

/// A dispersion evaluated at a fixed momentum, `define Δ ≔ ω(0)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DispersionPoint {
    /// The defined observable (`Δ`).
    pub name: SmolStr,
    /// The dispersion it evaluates (`ω`).
    pub function: SmolStr,
    pub momentum: Momentum,
}

/// Every definition `g ≔ f(0)` or `g ≔ f(π)` of a declared dispersion `f`.
pub fn dispersion_points(hir: &HirModule) -> Vec<DispersionPoint> {
    let functions = dispersions(hir);
    let mut out = Vec::new();
    for (_, item) in hir.items.iter() {
        let Item::Define(d) = item else { continue };
        let Expr::Call { callee, args } = &hir.exprs[d.body] else {
            continue;
        };
        if !functions.iter().any(|f| f.name == *callee) || args.len() != 1 {
            continue;
        }
        let momentum = match &hir.exprs[args[0]] {
            Expr::Number(0) => Momentum::Zero,
            Expr::ScalarRef(s) if s == "π" || s == "pi" => Momentum::Pi,
            _ => continue,
        };
        out.push(DispersionPoint {
            name: d.name.clone(),
            function: callee.clone(),
            momentum,
        });
    }
    out
}

/// The indexed family called `name` (full `A_v` or base `A`).
pub fn family<'a>(hir: &'a HirModule, name: &str) -> Option<&'a FamilyTemplates> {
    hir.families
        .iter()
        .find(|f| f.name == name || f.base == name)
}

/// Short human label of a term body (`A`, `σ^Z_{d_i}`).
pub fn term_label(hir: &HirModule, id: ExprId) -> SmolStr {
    match &hir.exprs[id] {
        Expr::Sum { body, .. } => term_label(hir, *body),
        Expr::Ref { name, .. } => name.clone(),
        Expr::Gen {
            generator,
            comp,
            site,
        } => SmolStr::new(format!("{generator}^{comp}_{{{}}}", site.display_str())),
        _ => SmolStr::new("term"),
    }
}

/// Decompose `define <target>` into additive terms, following references to composite
/// definitions (`H ≔ H₀ + V`) but keeping stabilizer families as leaves. Fails when the
/// decomposition exceeds [`MAX_HAM_TERMS`] terms.
pub fn ham_terms(hir: &HirModule, target: &str) -> Result<Vec<HamTerm>, String> {
    match define_body(hir, target) {
        Some(root) => additive_terms(hir, root),
        None => Ok(Vec::new()),
    }
}

/// Most distinct additive terms one operator decomposes into, and most scalar factors
/// one term collects from a product.
const MAX_HAM_TERMS: usize = 1 << 14;
const MAX_TERM_FACTORS: usize = 1 << 12;

/// The additive terms of definitions met by [`additive_terms`], each relative to the
/// reference: no enclosing coefficient, sign `+1`, no enclosing sum.
type TermMemo = DefineMemo<SmolStr, Option<Result<Rc<Vec<HamTerm>>, String>>>;

/// The additive terms of `root`. A definition is decomposed once, however often it is
/// referenced, and its terms are then placed under each reference's coefficients, sign and
/// sums; identical terms are merged by adding their signs, so `a₁ ≔ a₀ + a₀, a₂ ≔ a₁ + a₁, …`
/// stays one term with sign `2ⁿ`, and terms whose signs cancel are dropped.
fn additive_terms(hir: &HirModule, root: ExprId) -> Result<Vec<HamTerm>, String> {
    let mut memo = TermMemo::default();
    let terms = relative_terms(hir, root, &mut memo)?;
    if memo.cut {
        return Err("the operator is nested too deeply to decompose into terms".into());
    }
    Ok(terms.into_iter().filter(|t| t.sign != 0).collect())
}

/// Additive terms under construction, with identical ones merged.
#[derive(Default)]
struct TermSet {
    terms: Vec<HamTerm>,
    index: FxHashMap<TermKey, usize>,
}

type TermKey = (
    ExprId,
    Vec<ScalarExpr>,
    Vec<ExprId>,
    Option<DomainExpr>,
    Vec<DomainExpr>,
);

impl TermSet {
    fn push(&mut self, term: HamTerm) -> Result<(), String> {
        let key = (
            term.body,
            term.coeffs.clone(),
            term.recip_coeffs.clone(),
            term.domain.clone(),
            term.extra_domains.clone(),
        );
        if let Some(&at) = self.index.get(&key) {
            let merged = &mut self.terms[at].sign;
            *merged = merged
                .checked_add(term.sign)
                .ok_or("the multiplicity of a term overflows")?;
            return Ok(());
        }
        if self.terms.len() >= MAX_HAM_TERMS {
            return Err(format!(
                "the operator decomposes into more than {MAX_HAM_TERMS} distinct terms"
            ));
        }
        self.index.insert(key, self.terms.len());
        self.terms.push(term);
        Ok(())
    }
}

fn relative_terms(
    hir: &HirModule,
    root: ExprId,
    memo: &mut TermMemo,
) -> Result<Vec<HamTerm>, String> {
    // Within one definition the expression is a tree, walked with an explicit stack so
    // arbitrarily long sums never overflow; references are decomposed through `memo`.
    struct Frame {
        id: ExprId,
        coeffs: Vec<ScalarExpr>,
        recip_coeffs: Vec<ExprId>,
        sign: i64,
        domain: Option<DomainExpr>,
        extra_domains: Vec<DomainExpr>,
    }
    let mut stack = vec![Frame {
        id: root,
        coeffs: Vec::new(),
        recip_coeffs: Vec::new(),
        sign: 1,
        domain: None,
        extra_domains: Vec::new(),
    }];
    let mut out = TermSet::default();
    let is_scalar = |expr_id: ExprId| {
        hir.types.get_expr(expr_id).is_some_and(|t| {
            matches!(
                t.ty,
                weyl_types::Ty::Scalar(_) | weyl_types::Ty::Series { .. }
            )
        })
    };
    let is_op = |expr_id: ExprId| hir.types.get_expr(expr_id).is_some_and(|t| t.ty.is_op());
    while let Some(frame) = stack.pop() {
        let Frame {
            id,
            mut coeffs,
            mut recip_coeffs,
            sign,
            mut domain,
            mut extra_domains,
        } = frame;
        let operand = |id: ExprId, sign: i64| Frame {
            id,
            coeffs: coeffs.clone(),
            recip_coeffs: recip_coeffs.clone(),
            sign,
            domain: domain.clone(),
            extra_domains: extra_domains.clone(),
        };
        match &hir.exprs[id] {
            Expr::Add(a, b) | Expr::Sub(a, b) => {
                let b_sign = if matches!(hir.exprs[id], Expr::Sub(..)) {
                    -sign
                } else {
                    sign
                };
                // Push rhs first so lhs is processed first, preserving source order.
                let (b, a) = (operand(*b, b_sign), operand(*a, sign));
                stack.push(b);
                stack.push(a);
            }
            Expr::Neg(inner) => {
                let inner = operand(*inner, -sign);
                stack.push(inner);
            }
            Expr::Scale(scalar, inner) => {
                coeffs.push(scalar.clone());
                stack.push(Frame {
                    id: *inner,
                    coeffs,
                    recip_coeffs,
                    sign,
                    domain,
                    extra_domains,
                });
            }
            Expr::Mul(a, b) if is_scalar(*a) && is_op(*b) => {
                coeffs.push(ScalarExpr::Expr(*a));
                stack.push(Frame {
                    id: *b,
                    coeffs,
                    recip_coeffs,
                    sign,
                    domain,
                    extra_domains,
                });
            }
            Expr::Mul(a, b) if is_op(*a) && is_scalar(*b) => {
                coeffs.push(ScalarExpr::Expr(*b));
                stack.push(Frame {
                    id: *a,
                    coeffs,
                    recip_coeffs,
                    sign,
                    domain,
                    extra_domains,
                });
            }
            Expr::Div(a, b) if is_op(*a) && is_scalar(*b) => {
                recip_coeffs.push(*b);
                stack.push(Frame {
                    id: *a,
                    coeffs,
                    recip_coeffs,
                    sign,
                    domain,
                    extra_domains,
                });
            }
            Expr::Sum {
                domain: d, body, ..
            } => {
                if let Some(outer) = domain.replace(d.clone()) {
                    extra_domains.push(outer);
                }
                stack.push(Frame {
                    id: *body,
                    coeffs,
                    recip_coeffs,
                    sign,
                    domain,
                    extra_domains,
                });
            }
            Expr::Ref { name, .. }
                if family(hir, name).is_none()
                    && let Some(body) = define_body(hir, name).filter(|&b| b != id)
                    && let Some(inner) = memo.through(name.clone(), None, |memo| {
                        Some(relative_terms(hir, body, memo).map(Rc::new))
                    }) =>
            {
                // A cyclic reference is not decomposed again: it stays a leaf below.
                for t in inner?.iter() {
                    let mut placed = t.clone();
                    placed.sign = sign
                        .checked_mul(t.sign)
                        .ok_or("the multiplicity of a term overflows")?;
                    placed.coeffs = coeffs.iter().chain(&t.coeffs).cloned().collect();
                    placed.recip_coeffs = recip_coeffs
                        .iter()
                        .chain(&t.recip_coeffs)
                        .copied()
                        .collect();
                    match &t.domain {
                        None => {
                            placed.domain = domain.clone();
                            placed.extra_domains = extra_domains.clone();
                        }
                        Some(_) => {
                            placed.extra_domains = extra_domains
                                .iter()
                                .chain(&domain)
                                .chain(&t.extra_domains)
                                .cloned()
                                .collect();
                        }
                    }
                    out.push(placed)?;
                }
            }
            _ => {
                // If an operator product contains nested scalar factors such as `(2 · X_a) · Z_b`,
                // extract those scalar factors so they are not dropped when lowering the product.
                let (inner_coeffs, inner_recips) = nested_mul_scalars(hir, id)?;
                coeffs.extend(inner_coeffs);
                recip_coeffs.extend(inner_recips);
                if coeffs.len() + recip_coeffs.len() > MAX_TERM_FACTORS {
                    return Err(format!(
                        "a term collects more than {MAX_TERM_FACTORS} scalar factors"
                    ));
                }
                out.push(HamTerm {
                    name: term_label(hir, id),
                    body: id,
                    coeffs,
                    recip_coeffs,
                    sign,
                    domain,
                    extra_domains,
                })?;
            }
        }
    }
    Ok(out.terms)
}

/// Scalar factors and denominators nested in an operator product, from the top.
type Factors = (Vec<ScalarExpr>, Vec<ExprId>);

/// The scalar factors nested inside the operator product `id`, such as the `2` of
/// `(2 · X_a) · Z_b`. A shared definition is searched once; a product too deep to search,
/// or with more than [`MAX_TERM_FACTORS`] factors, is refused rather than losing factors.
fn nested_mul_scalars(hir: &HirModule, id: ExprId) -> Result<Factors, String> {
    let mut memo = DefineMemo::default();
    let mut out = (Vec::new(), Vec::new());
    collect_nested_mul_scalars(hir, id, &mut out, &mut memo, 0)?;
    if memo.cut {
        return Err("an operator product is nested too deeply to collect its coefficients".into());
    }
    Ok(out)
}

fn collect_nested_mul_scalars(
    hir: &HirModule,
    id: ExprId,
    out: &mut Factors,
    memo: &mut DefineMemo<SmolStr, Result<Rc<Factors>, String>>,
    depth: u32,
) -> Result<(), String> {
    if depth > 64 {
        memo.cut = true;
        return Ok(());
    }
    let too_many = || format!("a term collects more than {MAX_TERM_FACTORS} scalar factors");
    let is_scalar = |expr_id: ExprId| {
        hir.types.get_expr(expr_id).is_some_and(|t| {
            matches!(
                t.ty,
                weyl_types::Ty::Scalar(_) | weyl_types::Ty::Series { .. }
            )
        })
    };
    let is_op = |expr_id: ExprId| hir.types.get_expr(expr_id).is_some_and(|t| t.ty.is_op());
    match &hir.exprs[id] {
        Expr::Mul(a, b) if is_op(*a) && is_op(*b) => {
            collect_nested_mul_scalars(hir, *a, out, memo, depth + 1)?;
            collect_nested_mul_scalars(hir, *b, out, memo, depth + 1)?;
        }
        Expr::Mul(a, b) if is_scalar(*a) && is_op(*b) => {
            out.0.push(ScalarExpr::Expr(*a));
            collect_nested_mul_scalars(hir, *b, out, memo, depth + 1)?;
        }
        Expr::Mul(a, b) if is_op(*a) && is_scalar(*b) => {
            out.0.push(ScalarExpr::Expr(*b));
            collect_nested_mul_scalars(hir, *a, out, memo, depth + 1)?;
        }
        Expr::Scale(s, inner) => {
            out.0.push(s.clone());
            collect_nested_mul_scalars(hir, *inner, out, memo, depth + 1)?;
        }
        Expr::Div(a, b) if is_op(*a) && is_scalar(*b) => {
            out.1.push(*b);
            collect_nested_mul_scalars(hir, *a, out, memo, depth + 1)?;
        }
        Expr::Neg(inner) | Expr::Adjoint(inner) => {
            // Sign/conjugation is handled by `pauli_expr_phase`; still descend for nested scales.
            collect_nested_mul_scalars(hir, *inner, out, memo, depth + 1)?;
        }
        Expr::Pow { base, exp } if *exp >= 0 => {
            let mut sub = (Vec::new(), Vec::new());
            collect_nested_mul_scalars(hir, *base, &mut sub, memo, depth + 1)?;
            if !(sub.0.is_empty() && sub.1.is_empty()) {
                let copies = usize::try_from(*exp).map_err(|_| too_many())?;
                let added = (sub.0.len() + sub.1.len())
                    .checked_mul(copies)
                    .ok_or_else(too_many)?;
                if out.0.len() + out.1.len() + added > MAX_TERM_FACTORS {
                    return Err(too_many());
                }
                for _ in 0..copies {
                    out.0.extend(sub.0.iter().cloned());
                    out.1.extend(sub.1.iter().copied());
                }
            }
        }
        Expr::Ref { name, .. }
            if family(hir, name).is_none()
                && let Some(body) = define_body(hir, name).filter(|&b| b != id) =>
        {
            // A cyclic reference contributes no factors of its own.
            let inner = memo.through(name.clone(), Ok(Rc::default()), |memo| {
                let mut sub = (Vec::new(), Vec::new());
                collect_nested_mul_scalars(hir, body, &mut sub, memo, depth + 1)?;
                Ok(Rc::new(sub))
            })?;
            out.0.extend(inner.0.iter().cloned());
            out.1.extend(inner.1.iter().copied());
        }
        _ => {}
    }
    if out.0.len() + out.1.len() > MAX_TERM_FACTORS {
        return Err(too_many());
    }
    Ok(())
}

/// The grades of a homogeneous or mixed grade set.
pub fn grade_elems(gs: &GradeSet) -> Vec<&PauliGrade> {
    match gs {
        GradeSet::Single(g) => vec![g],
        GradeSet::Mixed(list) => list.iter().collect(),
    }
}

/// Replace the site label `from` by the sublattice `to` in every factor.
fn relabel(grade: &GradeSet, from: &SmolStr, to: &SmolStr) -> GradeSet {
    let one = |g: &PauliGrade| PauliGrade {
        factors: g
            .factors
            .iter()
            .map(|((off, label), &ax)| {
                // A field-qualified variable (`l·τ`) keeps its field on each sublattice.
                let label = if crate::lattice::site_of_label(label) == from.as_str() {
                    match label.split_once('·') {
                        Some((_, field)) => SmolStr::new(format!("{to}·{field}")),
                        None => to.clone(),
                    }
                } else {
                    label.clone()
                };
                ((*off, label), ax)
            })
            .collect(),
    };
    match grade {
        GradeSet::Single(g) => GradeSet::Single(one(g)),
        GradeSet::Mixed(list) => GradeSet::Mixed(list.iter().map(one).collect()),
    }
}

fn bulk_row(catalog: &StabilizerCatalog) -> i32 {
    catalog.region_rep_y.get(&BULK).copied().unwrap_or(1)
}

/// Template of `fam` in row `y` of the reference strip.
fn family_template_at<'a>(
    catalog: &StabilizerCatalog,
    fam: &'a FamilyTemplates,
    y: i32,
) -> Option<&'a PauliGrade> {
    let region = catalog.region_for_y(y);
    fam.templates.get(&region).or_else(|| match fam.y_domain {
        YDomain::VertexRows | YDomain::PlaquetteRows => fam.templates.get(&BULK),
        YDomain::SingleRow { .. } | YDomain::ExplicitY(_) => fam.templates.values().next(),
    })
}

/// Every placement `(row, template)` of a family on the reference strip.
pub fn family_instances(
    hir: &HirModule,
    catalog: &StabilizerCatalog,
    fam: &FamilyTemplates,
) -> Vec<(i32, PauliGrade)> {
    let rows = if hir.lattice.open_y() {
        fam.y_domain.y_rows(catalog.ref_height_w)
    } else {
        vec![bulk_row(catalog)]
    };
    rows.into_iter()
        .filter_map(|y| family_template_at(catalog, fam, y).map(|t| (y, t.clone())))
        .collect()
}

/// Whether a sum ranges over every edge of the lattice: `for l ∈ edges(Λ)` or a written
/// `Σ_{l ∈ edges(Λ)}`, whose domain is kept as spelled.
fn ranges_over_edges(domain: Option<&DomainExpr>, geom: &crate::lattice::Lattice) -> bool {
    match domain {
        Some(DomainExpr::Edges(host)) => host.is_empty() || *host == geom.name,
        _ => false,
    }
}

/// Every placement `(row, grade)` of a Hamiltonian term on the reference strip, or why its
/// sites cannot be reduced to "cell offset + sublattice".
pub fn term_instances(
    hir: &HirModule,
    catalog: &StabilizerCatalog,
    term: &HamTerm,
) -> Result<Vec<(i32, GradeSet)>, String> {
    let w = catalog.ref_height_w;
    let geom = &hir.lattice;
    if let Expr::Ref { name, .. } = &hir.exprs[term.body]
        && let Some(fam) = family(hir, name)
    {
        let target_region = match &term.domain {
            Some(DomainExpr::Cells(b)) => hir.lattice.region_of(b),
            _ => None,
        };
        return Ok(family_instances(hir, catalog, fam)
            .into_iter()
            .filter(|(y, _)| target_region.is_none_or(|r| catalog.region_for_y(*y) == r))
            .map(|(y, g)| (y, GradeSet::Single(g)))
            .collect());
    }

    let Some(op) = get_op_ty(hir, term.body) else {
        return Err(format!("term `{}` is not an operator", term.name));
    };
    if op.reps.pauli.is_unknown() {
        return Err(format!(
            "the Pauli grade of term `{}` is not known, so the stabilizers it breaks cannot be listed",
            term.name
        ));
    }

    // A bare edge variable (`Σ_{l ∈ edges(Λ)} σᶻ_l`) ranges over every edge sublattice;
    // the factors of every qubit field at that site (`σˣ_l τᶻ_l`) move together.
    let mut unknown: Vec<SmolStr> = Vec::new();
    for g in grade_elems(&op.reps.pauli) {
        for (_, label) in g.factors.keys() {
            let site = crate::lattice::site_of_label(label);
            if !geom.is_sublattice(site) && !unknown.iter().any(|u| u == site) {
                unknown.push(SmolStr::new(site));
            }
        }
    }
    let variants: Vec<GradeSet> = match unknown.as_slice() {
        [] => vec![op.reps.pauli.clone()],
        [var] if ranges_over_edges(term.domain.as_ref(), geom) => geom
            .edge_sublattices()
            .into_iter()
            .map(|sub| relabel(&op.reps.pauli, var, &sub))
            .collect(),
        [var, ..] => {
            return Err(format!(
                "{} in term `{}`",
                IndexError::UnknownSublattice(var.clone()),
                term.name
            ));
        }
    };

    let fixed_region = match &term.domain {
        Some(DomainExpr::Cells(b)) => geom.region_of(b),
        _ => None,
    }
    .or((op.supp.region != BULK).then_some(op.supp.region));

    let mut out = Vec::new();
    for grade in variants {
        let fits = |y: i32| {
            grade_elems(&grade)
                .iter()
                .all(|g| geom.check_placement(g, y, w).is_ok())
        };
        let rows: Vec<i32> = if !geom.open_y() {
            vec![bulk_row(catalog)]
        } else if let Some(region) = fixed_region {
            let rows = catalog.rows_of_region(region);
            for &y in &rows {
                for g in grade_elems(&grade) {
                    if let Err(e) = geom.check_placement(g, y, w) {
                        return Err(format!("{e} in term `{}`", term.name));
                    }
                }
            }
            rows
        } else {
            (0..=w).filter(|&y| fits(y)).collect()
        };
        out.extend(rows.into_iter().map(|y| (y, grade.clone())));
    }
    Ok(out)
}

/// The catalog extended with every defined stabilizer family, labelled or not, so that
/// `Cons(H)` ranges over all stabilizer templates.
pub fn conservation_catalog(hir: &HirModule, catalog: &StabilizerCatalog) -> StabilizerCatalog {
    let mut all = catalog.clone();
    for fam in &hir.families {
        if all.families.iter().any(|f| f.family == fam.name) {
            continue;
        }
        all.families.push(StabilizerFamilySpec {
            family: fam.name.clone(),
            templates_by_region: fam.templates.clone(),
            y_domain: fam.y_domain,
            // Only the position of a violation matters for conservation.
            excitation: AnyonId(1),
            dual_probe: None,
        });
    }
    all
}

/// `Cons(H)` for `define <target>`, with the terms that could not be placed on the lattice.
pub fn conserved<T: AnyonTheory>(
    hir: &HirModule,
    catalog: &StabilizerCatalog,
    theory: &T,
    target: &str,
) -> (ConservedSet, Vec<String>) {
    let all = conservation_catalog(hir, catalog);
    let mut placed: Vec<(SmolStr, i32, GradeSet)> = Vec::new();
    let mut unresolved = Vec::new();
    // An operator that cannot be decomposed into terms may break any stabilizer.
    let terms = ham_terms(hir, target).unwrap_or_else(|msg| {
        placed.push((SmolStr::new(target), 0, GradeSet::unknown()));
        unresolved.push(msg);
        Vec::new()
    });
    for term in terms {
        match term_instances(hir, &all, &term) {
            Ok(insts) => {
                for (row, grade) in insts {
                    placed.push((term.name.clone(), row, grade));
                }
            }
            // A term whose placements cannot be listed may break any stabilizer: it
            // leaves every layer undecided rather than vanishing from `Cons(H)`.
            Err(msg) => {
                placed.push((term.name.clone(), 0, GradeSet::unknown()));
                unresolved.push(msg);
            }
        }
    }
    let row_terms: Vec<RowTerm<'_>> = placed
        .iter()
        .map(|(name, row, grade)| RowTerm {
            name: name.as_str(),
            grade,
            rows: vec![*row],
        })
        .collect();
    (compute_conserved_rows(&all, theory, &row_terms), unresolved)
}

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

fn expr_poly(hir: &HirModule, id: ExprId, depth: u32) -> Option<ParamPoly> {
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

type Monomial = BTreeMap<SmolStr, u32>;

fn poly_normalize(terms: impl IntoIterator<Item = (Monomial, Rational)>) -> ParamPoly {
    let mut map: BTreeMap<Monomial, Rational> = BTreeMap::new();
    for (mono, c) in terms {
        let slot = map.entry(mono).or_insert_with(Rational::zero);
        *slot = slot.clone() + c;
    }
    ParamPoly {
        terms: map
            .into_iter()
            .filter(|(_, c)| *c != Rational::zero())
            .collect(),
    }
}

/// Sum of two parameter polynomials, in canonical form.
pub fn poly_add(a: &ParamPoly, b: &ParamPoly) -> ParamPoly {
    poly_normalize(a.terms.iter().chain(&b.terms).cloned())
}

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
fn bounded_poly_add(a: &ParamPoly, b: &ParamPoly, sign: i64) -> Option<ParamPoly> {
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
fn bounded_poly_div(num: ParamPoly, den: &ParamPoly) -> Option<ParamPoly> {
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

/// Fallible product of two parameter polynomials, returning `None` on exponent overflow.
pub fn try_poly_mul(a: &ParamPoly, b: &ParamPoly) -> Option<ParamPoly> {
    accumulate_product(a, b, usize::MAX, u64::MAX)
}

/// `a·b` accumulated straight into canonical form, so memory follows the distinct
/// monomials rather than the `|a|·|b|` raw products. `None` on exponent overflow, once
/// more than `max_terms` distinct monomials appear, or once a coefficient's numerator or
/// denominator passes `max_bits` bits.
fn accumulate_product(
    a: &ParamPoly,
    b: &ParamPoly,
    max_terms: usize,
    max_bits: u64,
) -> Option<ParamPoly> {
    let fits = |c: &Rational| c.numer().bits().max(c.denom().bits()) <= max_bits;
    let mut map: BTreeMap<Monomial, Rational> = BTreeMap::new();
    for (ma, ca) in &a.terms {
        for (mb, cb) in &b.terms {
            let mut mono = ma.clone();
            for (v, e) in mb {
                let slot = mono.entry(v.clone()).or_insert(0);
                *slot = slot.checked_add(*e)?;
            }
            let product = ca.clone() * cb.clone();
            if !fits(&product) {
                return None;
            }
            match map.get_mut(&mono) {
                Some(slot) => {
                    *slot = slot.clone() + product;
                    if !fits(slot) {
                        return None;
                    }
                }
                None => {
                    if map.len() >= max_terms {
                        return None;
                    }
                    map.insert(mono, product);
                }
            }
        }
    }
    Some(ParamPoly {
        terms: map
            .into_iter()
            .filter(|(_, c)| *c != Rational::zero())
            .collect(),
    })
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
fn bounded_poly_mul(a: &ParamPoly, b: &ParamPoly) -> Option<ParamPoly> {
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

/// Product of two parameter polynomials, in canonical form.
pub fn poly_mul(a: &ParamPoly, b: &ParamPoly) -> ParamPoly {
    try_poly_mul(a, b).expect("parameter polynomial exponent overflow")
}

/// Integer multiple of a parameter polynomial, in canonical form.
pub fn poly_scale(a: &ParamPoly, k: i64) -> ParamPoly {
    poly_normalize(
        a.terms
            .iter()
            .map(|(m, c)| (m.clone(), c.clone() * Rational::from_i64(k))),
    )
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

// =============================================================================
// Memoized query interface
// =============================================================================

/// Memoized type queries over one elaborated module.
pub struct TypeDb<'a> {
    hir: &'a HirModule,
    diagnostics: &'a [Diagnostic],
    theory: AbelianTopoTheory,
    syndrome_cache: RefCell<FxHashMap<(OpTyId, RegionClassId), AnyonCharge>>,
    conserved_cache: RefCell<FxHashMap<ItemId, Arc<ConservedSet>>>,
    check_cache: RefCell<FxHashMap<ItemId, Arc<[Diagnostic]>>>,
}

impl<'a> TypeDb<'a> {
    pub fn new(hir: &'a HirModule, diagnostics: &'a [Diagnostic]) -> Self {
        Self {
            hir,
            diagnostics,
            theory: theory_of(hir),
            syndrome_cache: RefCell::default(),
            conserved_cache: RefCell::default(),
            check_cache: RefCell::default(),
        }
    }

    pub fn hir(&self) -> &'a HirModule {
        self.hir
    }

    /// Inferred type and error grade of an expression.
    pub fn type_of(&self, e: ExprId) -> Result<Typed, Diagnostic> {
        self.hir.types.get_expr(e).cloned().ok_or_else(|| {
            let span = self
                .hir
                .spans
                .exprs
                .get(&e)
                .copied()
                .unwrap_or(Span::dummy());
            Diagnostic::error(DiagCode::E0101, "expression has no inferred type")
                .with_primary_label(span, "untyped expression")
        })
    }

    /// Anyon charge of operator type `op` placed on the representative of `region`.
    ///
    /// Fails when a fusion along the way has no unique channel, rather than guessing one.
    pub fn syndrome(
        &self,
        op: OpTyId,
        region: RegionClassId,
    ) -> Result<AnyonCharge, SyndromeError> {
        if let Some(hit) = self.syndrome_cache.borrow().get(&(op, region)) {
            return Ok(hit.clone());
        }
        let grade = &self.hir.interner.get_op(op).reps.pauli;
        let charge = match synth_syndrome(&self.hir.catalog, &self.theory, grade, region)? {
            ChargeSet::Single(c) => c,
            // A mixed operator has no single charge; report the fusion of its branches.
            ChargeSet::Mixed(list) => list.iter().try_fold(AnyonCharge::trivial(), |acc, c| {
                acc.fuse_in(&self.theory, c)
            })?,
        };
        self.syndrome_cache
            .borrow_mut()
            .insert((op, region), charge.clone());
        Ok(charge)
    }

    /// `Cons(H)` for the Hamiltonian defined by item `h`.
    pub fn conserved(&self, h: ItemId) -> Arc<ConservedSet> {
        if let Some(hit) = self.conserved_cache.borrow().get(&h) {
            return Arc::clone(hit);
        }
        let set = match &self.hir.items[h] {
            Item::Define(d) => conserved(self.hir, &self.hir.catalog, &self.theory, &d.name).0,
            _ => ConservedSet::default(),
        };
        let set = Arc::new(set);
        self.conserved_cache
            .borrow_mut()
            .insert(h, Arc::clone(&set));
        set
    }

    /// Diagnostics attributed to one item: those whose primary label lies inside it.
    pub fn check_item(&self, item: ItemId) -> Arc<[Diagnostic]> {
        if let Some(hit) = self.check_cache.borrow().get(&item) {
            return Arc::clone(hit);
        }
        let diags: Vec<Diagnostic> = match self.hir.spans.items.get(&item) {
            Some(span) => self
                .diagnostics
                .iter()
                .filter(|d| {
                    d.labels.iter().any(|l| {
                        l.primary
                            && l.span.file == span.file
                            && l.span.start >= span.start
                            && l.span.end <= span.end
                    })
                })
                .cloned()
                .collect(),
            None => Vec::new(),
        };
        let diags: Arc<[Diagnostic]> = diags.into();
        self.check_cache
            .borrow_mut()
            .insert(item, Arc::clone(&diags));
        diags
    }

    /// Whether an expression is an operator, as opposed to a scalar or series.
    pub fn is_operator(&self, e: ExprId) -> bool {
        self.hir.types.get_expr(e).is_some_and(|t| t.ty.is_op())
    }
}

// =============================================================================
// Cross-edit incremental query database (Salsa-style revisions + early cutoff)
// =============================================================================

/// Monotonically increasing database revision number.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Revision(pub u64);

/// Execution counters for [`IncrementalDb`], useful for diagnostics and testing early cutoff.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QueryStats {
    pub item_runs: u64,
    pub item_hits: u64,
    /// Steps of a model family taken, and taken from the previous revision.
    pub model_runs: u64,
    pub model_hits: u64,
    pub parse_runs: u64,
    pub elaborate_runs: u64,
    pub early_cutoffs: u64,
    pub cache_hits: u64,
}

#[derive(Debug, Clone)]
struct InputEntry {
    text: Arc<str>,
    changed_at: Revision,
}

#[derive(Debug, Clone)]
struct MemoEntry<T> {
    value: T,
    /// Structural fingerprint used for early-cutoff comparison across revisions.
    fingerprint: u64,
    /// Fingerprint of the significant tokens *with their byte offsets*.
    layout_fingerprint: u64,
    verified_at: Revision,
    /// Last revision at which the value changed structurally (ignoring source positions).
    changed_at: Revision,
    /// Last revision at which the value changed at all, spans included.
    layout_changed_at: Revision,
}

/// Per-item memo table of the incremental database.
type ItemMemo<T> = RefCell<FxHashMap<(weyl_syntax::FileId, ItemId), MemoEntry<T>>>;

/// Cross-edit incremental query database (A.4 / A.6).
///
/// Tracks per-file input revisions, memoizes `parse`, `elaborate`, `syndrome`, `conserved`,
/// and `check_item` queries, and performs Salsa-style **early cutoff** on two axes:
///
/// - *structure* (`changed_at`): the significant-token stream. An edit to comments or
///   formatting leaves it unchanged, so span-free queries (`syndrome`, `conserved`) are
///   reused without recomputation.
/// - *layout* (`layout_changed_at`): the same tokens with their byte offsets. Elaboration
///   and `check_item` carry source spans, so they are recomputed whenever a significant token
///   moves; an edit that only touches text after the last significant token (or whitespace
///   that shifts nothing) reuses them as well. Cached diagnostics never point at stale spans.
///   A program written with constructions elaborates to its expansion, which keeps the
///   comments of the source, so its elaboration is reused only while the text is unchanged.
pub struct IncrementalDb {
    items: RefCell<FxHashMap<weyl_syntax::FileId, crate::elaborate::incremental::ItemGraph>>,
    revision: Revision,
    inputs: FxHashMap<weyl_syntax::FileId, InputEntry>,
    parse_memo: RefCell<FxHashMap<weyl_syntax::FileId, MemoEntry<Arc<weyl_syntax::Parse>>>>,
    elab_memo:
        RefCell<FxHashMap<weyl_syntax::FileId, MemoEntry<Arc<crate::elaborate::ElaborateResult>>>>,
    syndrome_memo:
        RefCell<FxHashMap<(weyl_syntax::FileId, OpTyId, RegionClassId), MemoEntry<AnyonCharge>>>,
    conserved_memo: ItemMemo<Arc<ConservedSet>>,
    check_memo: ItemMemo<Arc<[Diagnostic]>>,
    proofs: ProofEnv,
    stats: RefCell<QueryStats>,
}

/// The theorem verifier elaboration consults for `scaling_limit … by theorem`, and the
/// revision of the proof library it checks against. The library can change while every
/// source file stays the same, so it is an input of its own.
struct ProofEnv {
    verify: fn(&str, &str) -> bool,
    revision: String,
    changed_at: Revision,
}

impl Default for IncrementalDb {
    fn default() -> Self {
        Self::new()
    }
}

impl IncrementalDb {
    pub fn new() -> Self {
        Self {
            revision: Revision(1),
            items: Default::default(),
            inputs: FxHashMap::default(),
            parse_memo: RefCell::default(),
            elab_memo: RefCell::default(),
            syndrome_memo: RefCell::default(),
            conserved_memo: RefCell::default(),
            check_memo: RefCell::default(),
            proofs: ProofEnv {
                verify: |_, _| false,
                revision: String::new(),
                changed_at: Revision(0),
            },
            stats: RefCell::default(),
        }
    }

    /// Install the scaling-limit theorem verifier and the revision of the library it
    /// checks against. Elaborations made under another revision are recomputed.
    ///
    /// Returns `true` if the revision changed and bumped the database revision.
    pub fn set_scaling_verifier(
        &mut self,
        verify: fn(&str, &str) -> bool,
        revision: impl Into<String>,
    ) -> bool {
        let revision = revision.into();
        let first = self.proofs.changed_at == Revision(0);
        self.proofs.verify = verify;
        if !first && self.proofs.revision == revision {
            return false;
        }
        self.revision = Revision(self.revision.0 + 1);
        self.proofs.revision = revision;
        self.proofs.changed_at = self.revision;
        true
    }

    pub fn revision(&self) -> Revision {
        self.revision
    }

    pub fn stats(&self) -> QueryStats {
        self.stats.borrow().clone()
    }

    /// Update (or insert) the source text of `file`.
    ///
    /// Returns `true` if the text actually changed and bumped the database revision.
    pub fn set_source(&mut self, file: weyl_syntax::FileId, text: impl Into<Arc<str>>) -> bool {
        let text: Arc<str> = text.into();
        if let Some(prev) = self.inputs.get(&file)
            && prev.text == text
        {
            return false;
        }
        self.revision = Revision(self.revision.0 + 1);
        self.inputs.insert(
            file,
            InputEntry {
                text,
                changed_at: self.revision,
            },
        );
        true
    }

    /// Incremental parse query with significant-token early cutoff.
    pub fn parse_file(&self, file: weyl_syntax::FileId) -> Arc<weyl_syntax::Parse> {
        let rev = self.revision;
        let input = self
            .inputs
            .get(&file)
            .expect("IncrementalDb::parse_file called for unregistered FileId");

        if let Some(entry) = self.parse_memo.borrow_mut().get_mut(&file) {
            if entry.verified_at == rev {
                self.stats.borrow_mut().cache_hits += 1;
                return Arc::clone(&entry.value);
            }
            if input.changed_at <= entry.verified_at {
                entry.verified_at = rev;
                self.stats.borrow_mut().cache_hits += 1;
                return Arc::clone(&entry.value);
            }
        }

        self.stats.borrow_mut().parse_runs += 1;
        let parsed = Arc::new(weyl_syntax::parse(&input.text, file));
        let (fp, layout_fp) = parse_fingerprint(&parsed);

        let mut memo = self.parse_memo.borrow_mut();
        if let Some(prev) = memo.get_mut(&file)
            && prev.fingerprint == fp
        {
            // Early cutoff: significant token stream and syntax diagnostics are unchanged.
            prev.value = Arc::clone(&parsed);
            prev.verified_at = rev;
            if prev.layout_fingerprint != layout_fp {
                prev.layout_fingerprint = layout_fp;
                prev.layout_changed_at = rev;
            }
            self.stats.borrow_mut().early_cutoffs += 1;
            return parsed;
        }
        memo.insert(
            file,
            MemoEntry {
                value: Arc::clone(&parsed),
                fingerprint: fp,
                layout_fingerprint: layout_fp,
                verified_at: rev,
                changed_at: rev,
                layout_changed_at: rev,
            },
        );
        parsed
    }

    /// `(structure, layout)` revisions at which the parse of `file` last changed.
    fn parse_changed_at(&self, file: weyl_syntax::FileId) -> (Revision, Revision) {
        let _ = self.parse_file(file);
        self.parse_memo
            .borrow()
            .get(&file)
            .map(|e| (e.changed_at, e.layout_changed_at))
            .unwrap_or((self.revision, self.revision))
    }

    /// Incremental elaboration query.
    ///
    /// Elaboration is a function of the significant-token stream, and its result carries
    /// spans; it is reused only while no significant token has moved. When the tokens moved but
    /// did not change, it is re-run for fresh spans, yet keeps its structural `changed_at`, so
    /// span-free downstream queries still hit their memos.
    pub fn elaborate_file(
        &self,
        file: weyl_syntax::FileId,
    ) -> Arc<crate::elaborate::ElaborateResult> {
        let rev = self.revision;
        let (dep_changed, dep_layout) = self.parse_changed_at(file);
        let (dep_changed, dep_layout) = (
            dep_changed.max(self.proofs.changed_at),
            dep_layout.max(self.proofs.changed_at),
        );

        let text_changed = self.inputs.get(&file).map_or(rev, |input| input.changed_at);
        let mut structural_since = None;
        if let Some(entry) = self.elab_memo.borrow_mut().get_mut(&file) {
            if entry.verified_at == rev {
                self.stats.borrow_mut().cache_hits += 1;
                return Arc::clone(&entry.value);
            }
            let verbatim = entry.value.module.expanded_source.is_some();
            if dep_layout <= entry.verified_at && (!verbatim || text_changed <= entry.verified_at) {
                entry.verified_at = rev;
                self.stats.borrow_mut().cache_hits += 1;
                return Arc::clone(&entry.value);
            }
            if dep_changed <= entry.verified_at {
                structural_since = Some(entry.changed_at);
            }
        }

        let parsed = self.parse_file(file);
        self.stats.borrow_mut().elaborate_runs += 1;
        let mut items = self.items.borrow_mut();
        let graph = items.entry(file).or_default();
        if self.proofs.changed_at > graph.revision {
            *graph = Default::default();
        }
        graph.revision = rev;
        graph.hits = 0;
        graph.runs = 0;
        graph.prepared = false;
        let elab = Arc::new(crate::elaborate::elaborate_incremental(
            &parsed.syntax(),
            file,
            self.proofs.verify,
            Some(graph),
        ));
        self.stats.borrow_mut().item_runs += graph.runs;
        self.stats.borrow_mut().item_hits += graph.hits;
        self.stats.borrow_mut().model_runs += graph.models.ran.len() as u64;
        self.stats.borrow_mut().model_hits += graph.models.hits;
        if !graph.prepared {
            *graph = Default::default();
        }
        if let Some(prev) = graph.previous.as_ref() {
            let a = &prev.module.catalog;
            let b = &elab.module.catalog;
            if a.families != b.families
                || a.region_rep_y != b.region_rep_y
                || a.ref_height_w != b.ref_height_w
            {
                graph.catalog_revision = rev;
            }
            self.syndrome_memo.borrow_mut().retain(|(f, op, _), entry| {
                *f != file
                    || (entry.verified_at >= graph.catalog_revision
                        && (op.0 as usize) < elab.module.interner.len()
                        && prev.module.interner.get_op(*op).reps.pauli
                            == elab.module.interner.get_op(*op).reps.pauli)
            });
            for (&(f, id), memo) in self.check_memo.borrow().iter() {
                if f == file
                    && elab.module.items.get(id).is_some()
                    && (!memo.value.is_empty() || !elab.diagnostics.is_empty())
                {
                    let now = TypeDb::new(&elab.module, &elab.diagnostics).check_item(id);
                    if memo.value != now {
                        graph.layout.insert(id, rev);
                    }
                }
            }
        }
        graph.previous = Some(elab.clone());
        let mut memo = self.elab_memo.borrow_mut();
        memo.insert(
            file,
            MemoEntry {
                value: Arc::clone(&elab),
                fingerprint: 0,
                layout_fingerprint: 0,
                verified_at: rev,
                changed_at: structural_since.unwrap_or(rev),
                layout_changed_at: rev,
            },
        );
        elab
    }

    /// `(structure, layout)` revisions at which the elaboration of `file` last changed.
    fn elab_changed_at(&self, file: weyl_syntax::FileId) -> (Revision, Revision) {
        let _ = self.elaborate_file(file);
        self.elab_memo
            .borrow()
            .get(&file)
            .map(|e| (e.changed_at, e.layout_changed_at))
            .unwrap_or((self.revision, self.revision))
    }

    /// Incremental `type_of` query.
    pub fn type_of(&self, file: weyl_syntax::FileId, e: ExprId) -> Result<Typed, Diagnostic> {
        let elab = self.elaborate_file(file);
        TypeDb::new(&elab.module, &elab.diagnostics).type_of(e)
    }

    /// Incremental `syndrome` query, memoized across revisions.
    pub fn syndrome(
        &self,
        file: weyl_syntax::FileId,
        op: OpTyId,
        region: RegionClassId,
    ) -> Result<AnyonCharge, SyndromeError> {
        let rev = self.revision;
        // Charges carry no spans: only a structural change invalidates them.
        let (changed, _) = self.elab_changed_at(file);
        let dep_changed = self
            .items
            .borrow()
            .get(&file)
            .filter(|g| g.revision != Revision(0))
            .map_or(changed, |g| g.catalog_revision);
        let key = (file, op, region);

        if let Some(entry) = self.syndrome_memo.borrow_mut().get_mut(&key)
            && dep_changed <= entry.verified_at
        {
            entry.verified_at = rev;
            self.stats.borrow_mut().cache_hits += 1;
            return Ok(entry.value.clone());
        }

        let elab = self.elaborate_file(file);
        let charge = TypeDb::new(&elab.module, &elab.diagnostics).syndrome(op, region)?;
        self.syndrome_memo.borrow_mut().insert(
            key,
            MemoEntry {
                value: charge.clone(),
                fingerprint: 0,
                layout_fingerprint: 0,
                verified_at: rev,
                changed_at: rev,
                layout_changed_at: rev,
            },
        );
        Ok(charge)
    }

    /// Incremental `conserved` query, memoized across revisions.
    pub fn conserved(&self, file: weyl_syntax::FileId, h: ItemId) -> Arc<ConservedSet> {
        let rev = self.revision;
        // `Cons(H)` carries no spans: only a structural change invalidates it.
        let (changed, _) = self.elab_changed_at(file);
        let dep_changed = self
            .items
            .borrow()
            .get(&file)
            .and_then(|g| g.changed.get(&h).map(|r| (*r).max(g.catalog_revision)))
            .unwrap_or(changed);
        let key = (file, h);

        if let Some(entry) = self.conserved_memo.borrow_mut().get_mut(&key)
            && dep_changed <= entry.verified_at
        {
            entry.verified_at = rev;
            self.stats.borrow_mut().cache_hits += 1;
            return Arc::clone(&entry.value);
        }

        let elab = self.elaborate_file(file);
        let set = TypeDb::new(&elab.module, &elab.diagnostics).conserved(h);
        self.conserved_memo.borrow_mut().insert(
            key,
            MemoEntry {
                value: Arc::clone(&set),
                fingerprint: 0,
                layout_fingerprint: 0,
                verified_at: rev,
                changed_at: rev,
                layout_changed_at: rev,
            },
        );
        set
    }

    /// Incremental `check_item` query, memoized across revisions.
    pub fn check_item(&self, file: weyl_syntax::FileId, item: ItemId) -> Arc<[Diagnostic]> {
        let rev = self.revision;
        // Diagnostics carry spans: any layout change invalidates them.
        let (_, changed) = self.elab_changed_at(file);
        let dep_changed = self
            .items
            .borrow()
            .get(&file)
            .and_then(|g| g.layout.get(&item))
            .copied()
            .unwrap_or(changed);
        let key = (file, item);

        if let Some(entry) = self.check_memo.borrow_mut().get_mut(&key)
            && dep_changed <= entry.verified_at
        {
            entry.verified_at = rev;
            self.stats.borrow_mut().cache_hits += 1;
            return Arc::clone(&entry.value);
        }

        let elab = self.elaborate_file(file);
        let diags = TypeDb::new(&elab.module, &elab.diagnostics).check_item(item);
        self.check_memo.borrow_mut().insert(
            key,
            MemoEntry {
                value: Arc::clone(&diags),
                fingerprint: 0,
                layout_fingerprint: 0,
                verified_at: rev,
                changed_at: rev,
                layout_changed_at: rev,
            },
        );
        diags
    }
}

/// Fingerprints of a parsed file for [`IncrementalDb`]: `(structure, layout)`.
///
/// The structural one hashes the CST shape, significant tokens and line breaks but ignores
/// whitespace, comments and repeated blank lines, so formatting/comment edits trigger early
/// cutoff; the layout one also hashes each significant token's offset and the
/// syntax diagnostics' spans, so it changes exactly when a span-carrying result would.
fn parse_fingerprint(parsed: &weyl_syntax::Parse) -> (u64, u64) {
    use std::hash::{Hash, Hasher};
    use weyl_syntax::cst::SyntaxElement;
    use weyl_syntax::token::TokenKind;
    enum Visit {
        Enter(SyntaxElement),
        Exit,
    }
    let mut h = rustc_hash::FxHasher::default();
    let mut layout = rustc_hash::FxHasher::default();
    // Pre-order walk hashing every node kind (with its end), every significant token,
    // and line breaks (a run of blank lines counts once): statement boundaries depend on
    // newlines and the CST shape, so neither may be invisible to early cutoff. The layout
    // takes the range of every node below the root too, since a statement's span runs
    // through the comment that ends it.
    // Line breaks before the first significant token separate nothing.
    let mut last_newline = false;
    let mut seen_token = false;
    let mut stack = vec![Visit::Enter(SyntaxElement::Node(parsed.syntax()))];
    while let Some(visit) = stack.pop() {
        match visit {
            Visit::Exit => 0xFFu8.hash(&mut h),
            Visit::Enter(SyntaxElement::Node(node)) => {
                1u8.hash(&mut h);
                node.kind().hash(&mut h);
                if node.kind() != weyl_syntax::SyntaxKind::SourceFile {
                    node.text_range().hash(&mut layout);
                }
                stack.push(Visit::Exit);
                stack.extend(
                    node.children_with_tokens()
                        .into_iter()
                        .rev()
                        .map(Visit::Enter),
                );
            }
            Visit::Enter(SyntaxElement::Token(tok)) => {
                if tok.kind() == TokenKind::Newline {
                    if seen_token && !last_newline {
                        2u8.hash(&mut h);
                        last_newline = true;
                    }
                } else if !tok.kind().is_trivia() {
                    3u8.hash(&mut h);
                    tok.kind().hash(&mut h);
                    tok.text().hash(&mut h);
                    tok.text_range().hash(&mut layout);
                    last_newline = false;
                    seen_token = true;
                }
            }
        }
    }
    parsed.diagnostics.len().hash(&mut h);
    for d in &parsed.diagnostics {
        d.code.hash(&mut h);
        d.message.hash(&mut h);
        format!("{:?}", d.labels).hash(&mut layout);
    }
    let structure = h.finish();
    structure.hash(&mut layout);
    (structure, layout.finish())
}

#[cfg(test)]
mod tests {
    use weyl_syntax::{FileId, parse};

    use super::{parse_fingerprint, try_poly_pow};
    use crate::sir::ParamPoly;
    use weyl_num::Rational;

    fn structure(src: &str) -> u64 {
        parse_fingerprint(&parse(src, FileId(0))).0
    }

    #[test]
    fn line_breaks_are_part_of_the_structural_fingerprint() {
        let two = "define A ≔ x\ndefine B ≔ y\n";
        assert_eq!(
            structure(two),
            structure("define A ≔ x\n\n\ndefine B ≔ y\n")
        );
        assert_eq!(
            structure(two),
            structure("define A ≔ x   -- note\ndefine B ≔ y\n")
        );
        assert_ne!(structure(two), structure("define A ≔ x define B ≔ y\n"));
        assert_eq!(
            structure(two),
            structure("-- a note\n\ndefine A ≔ x\ndefine B ≔ y\n")
        );
    }

    #[test]
    fn huge_powers_are_refused_rather_than_expanded() {
        let x_plus_one = super::poly_normalize(vec![
            (
                std::collections::BTreeMap::from([("x".into(), 1)]),
                Rational::one(),
            ),
            (std::collections::BTreeMap::new(), Rational::one()),
        ]);
        let cube = try_poly_pow(x_plus_one.clone(), 3).expect("a small power expands");
        assert_eq!(cube.terms.len(), 4);
        assert!(try_poly_pow(x_plus_one, u64::MAX).is_none());
        // Nested small powers: each level is within the exponent limit, the value is not.
        let two = ParamPoly::constant(Rational::from_i64(2));
        let level = try_poly_pow(two, 4096).expect("2^4096 fits");
        assert!(try_poly_pow(level, 4096).is_none());
        // A unit monomial stays one term, but its exponent still overflows.
        assert!(try_poly_pow(ParamPoly::linear("x", Rational::one()), u64::MAX).is_none());
        assert_eq!(
            try_poly_pow(ParamPoly::constant(-Rational::one()), u64::MAX),
            Some(ParamPoly::constant(-Rational::one()))
        );
    }

    fn module(src: &str) -> crate::HirModule {
        crate::elaborate(&parse(src, FileId(0)).syntax(), FileId(0)).module
    }

    #[test]
    fn shared_definitions_are_substituted_once() {
        // `a_k ≔ a_{k-1} + a_{k-1}` doubles at every step: expanded per reference it
        // would take `2³⁰` steps; substituted once per definition it is immediate.
        let mut src = String::from("define a0 ≔ x\n");
        for k in 1..=30 {
            src.push_str(&format!("define a{k} ≔ a{} + a{}\n", k - 1, k - 1));
        }
        let poly = super::define_poly(&module(&src), "a30").expect("a polynomial");
        let mut two_30 = Rational::one();
        for _ in 0..30 {
            two_30 = two_30 * Rational::from_i64(2);
        }
        assert_eq!(poly, ParamPoly::linear("x", two_30));
    }

    #[test]
    fn written_quotients_and_sums_stay_within_the_coefficient_bound() {
        // Each `/ 2^4096` adds 4096 bits to the denominator: the fourth passes the bound.
        let mut src = String::from("define q0 ≔ x\n");
        for k in 1..=5 {
            src.push_str(&format!("define q{k} ≔ q{} / 2^4096\n", k - 1));
        }
        let hir = module(&src);
        assert!(super::define_poly(&hir, "q3").is_some());
        assert!(super::define_poly(&hir, "q4").is_none());
        // A sum keeps the bound too: each term is `2^16383`, within it; their sum is not.
        let hir = module("define s ≔ (2^4095)^4 * 8 + (2^4095)^4 * 8\n");
        assert!(super::define_poly(&hir, "s").is_none());
    }
}

#[test]
fn incremental_transitive_definition_edit() {
    let mut db = IncrementalDb::new();
    let file = weyl_syntax::FileId(0);
    let source = "model graph\ngiven Λ : square lattice on a cylinder (circumference L, height W)\ngiven σ : qubit on edges(Λ)\ndefine A ≔ σˣ_{d_i}\ndefine B ≔ A + A\ndefine C ≔ σᶻ_{d_i}\ndefine D ≔ C + C\n";
    db.set_source(file, source);
    let before = db.elaborate_file(file);
    let id = before.module.symbols.get("D").unwrap().item;
    let memo = db.conserved(file, id);
    let stats = db.stats();
    let edit = source.replace("σˣ_{d_i}", "σᶻ_{d_i} + σˣ_{d_i}");
    db.set_source(file, edit.clone());
    let after = db.elaborate_file(file);
    let batch = crate::elaborate(&weyl_syntax::parse(&edit, file).syntax(), file);
    assert_eq!(after.diagnostics, batch.diagnostics);
    assert_eq!(format!("{:?}", after.module), format!("{:?}", batch.module));
    assert_eq!(db.stats().item_runs - stats.item_runs, 2);
    assert!(Arc::ptr_eq(&memo, &db.conserved(file, id)));
}

#[cfg(test)]
fn reached(db: &IncrementalDb, file: weyl_syntax::FileId) -> Vec<SmolStr> {
    let elab = db.elaborate_file(file);
    let items = db.items.borrow();
    let graph = &items[&file];
    let mut names: Vec<SmolStr> = elab
        .module
        .items
        .iter()
        .filter(|(id, _)| graph.changed.get(id) == Some(&db.revision))
        .map(|(id, item)| match item {
            Item::Define(d) => d.name.clone(),
            Item::Claim(_) => SmolStr::new(format!("claim {}", elab.module.spans.items[&id].start)),
            other => SmolStr::new(other.noun()),
        })
        .collect();
    names.sort();
    names
}

#[test]
fn incremental_claim_edit_reruns_no_definition() {
    let mut db = IncrementalDb::new();
    let file = weyl_syntax::FileId(0);
    let source = "model graph\ngiven Λ : square lattice on a cylinder (circumference L, height W)\ngiven σ : qubit on edges(Λ)\ndefine A ≔ σˣ_{d_i}\ndefine B ≔ A + A\nclaim B : Hermitian\n";
    db.set_source(file, source);
    let before = db.elaborate_file(file);
    let id = before.module.symbols.get("B").unwrap().item;
    let memo = db.conserved(file, id);
    let stats = db.stats();
    let edit = source.replace("claim B : Hermitian", "claim A : Hermitian");
    db.set_source(file, edit.clone());
    let after = db.elaborate_file(file);
    let batch = crate::elaborate(&weyl_syntax::parse(&edit, file).syntax(), file);
    assert_eq!(after.diagnostics, batch.diagnostics);
    assert_eq!(format!("{:?}", after.module), format!("{:?}", batch.module));
    assert_eq!(db.stats().item_runs - stats.item_runs, 0);
    assert_eq!(reached(&db, file).len(), 1);
    assert!(Arc::ptr_eq(&memo, &db.conserved(file, id)));
}

#[test]
fn incremental_model_family_edit_reaches_its_dependents_only() {
    let mut db = IncrementalDb::new();
    let file = weyl_syntax::FileId(0);
    let source = include_str!("../../../examples/string_net_peps_mpo.weyl");
    db.set_source(file, source);
    let before = db.elaborate_file(file);
    assert!(before.module.tensor.is_some());
    let id = before.module.symbols.get("A_g").unwrap().item;
    let memo = db.conserved(file, id);
    let edit = source.replace("define K ≔ {0}", "define K ≔ {0,1}");
    db.set_source(file, edit.clone());
    let after = db.elaborate_file(file);
    let batch = crate::elaborate(&weyl_syntax::parse(&edit, file).syntax(), file);
    assert_eq!(after.diagnostics, batch.diagnostics);
    assert_eq!(format!("{:?}", after.module), format!("{:?}", batch.module));
    let hit = reached(&db, file);
    assert_eq!(hit.len(), 3, "{hit:?}");
    assert!(hit.contains(&SmolStr::new("K")), "{hit:?}");
    assert!(Arc::ptr_eq(&memo, &db.conserved(file, id)));

    let source = include_str!("../../../examples/double_semion_czx.weyl");
    db.set_source(file, source);
    let before = db.elaborate_file(file);
    assert!(before.module.cohomology.is_some());
    let edit = source.replace("claim ω ~ ω", "claim ω ~ 0");
    db.set_source(file, edit.clone());
    let after = db.elaborate_file(file);
    let batch = crate::elaborate(&weyl_syntax::parse(&edit, file).syntax(), file);
    assert_eq!(after.diagnostics, batch.diagnostics);
    assert_eq!(format!("{:?}", after.module), format!("{:?}", batch.module));
    let hit = reached(&db, file);
    assert_eq!(hit.len(), 1, "{hit:?}");
}

#[cfg(test)]
fn model_steps_after(
    db: &mut IncrementalDb,
    source: &str,
    edit: &str,
) -> (
    Vec<crate::elaborate::incremental::StepKey>,
    u64,
    Vec<Diagnostic>,
) {
    let file = weyl_syntax::FileId(0);
    db.set_source(file, source);
    db.elaborate_file(file);
    db.set_source(file, edit);
    let after = db.elaborate_file(file);
    let batch = crate::elaborate(&weyl_syntax::parse(edit, file).syntax(), file);
    assert_eq!(after.diagnostics, batch.diagnostics, "{edit}");
    let (module, expected) = (format!("{:?}", after.module), format!("{:?}", batch.module));
    let split = module
        .char_indices()
        .zip(expected.chars())
        .find(|((_, a), b)| a != b)
        .map_or(module.len().min(expected.len()), |((at, _), _)| at);
    let from = module.floor_char_boundary(split.saturating_sub(300));
    assert!(
        module == expected,
        "{edit}\nincremental …{}\nbatch …{}",
        &module[from..module.floor_char_boundary(split + 300)],
        &expected[expected.floor_char_boundary(from)..expected.floor_char_boundary(split + 300)],
    );
    let items = db.items.borrow();
    let steps = &items[&file].models;
    (steps.ran.clone(), steps.hits, after.diagnostics.clone())
}

#[cfg(test)]
fn model_step_names(ran: &[crate::elaborate::incremental::StepKey], model: &str) -> Vec<bool> {
    ran.iter()
        .filter(|(m, _, _)| *m == model)
        .map(|(_, item, _)| item.is_some())
        .collect()
}

#[test]
fn incremental_claim_edit_retakes_only_the_claims_step() {
    let mut db = IncrementalDb::new();
    let source = include_str!("../../../examples/fibonacci_string_net.weyl");
    let edit = source.replace("dim ground space of H = 4", "dim ground space of H = 5");
    let (ran, hits, _) = model_steps_after(&mut db, source, &edit);
    assert_eq!(model_step_names(&ran, "string-net"), [true], "{ran:?}");
    assert!(hits >= 3, "{ran:?} {hits}");

    let source = include_str!("../../../examples/double_semion_czx.weyl");
    let edit = source.replace("claim ω ~ ω", "claim ω ~ 0");
    let (ran, _, _) = model_steps_after(&mut db, source, &edit);
    assert_eq!(model_step_names(&ran, "cohomology"), [true], "{ran:?}");

    let source = include_str!("../../../examples/quantum_double_boundary.weyl");
    let edit = source.replace(
        "claim  A_v, B_p, A_v^K, T_l^K : projector",
        "claim  A_v, B_p, A_v^K, T_l^K : unitary  ",
    );
    let (ran, hits, _) = model_steps_after(&mut db, source, &edit);
    let gauge = model_step_names(&ran, "gauge");
    assert!(
        !gauge.is_empty() && gauge.iter().all(|claim| *claim),
        "{ran:?}"
    );
    assert!(hits > 1, "{ran:?} {hits}");

    let source = include_str!("../../../examples/string_net_peps_mpo.weyl");
    let edit = source.replace("claim A_g : G-injective", "claim A_g : G-injectivf");
    let (ran, _, _) = model_steps_after(&mut db, source, &edit);
    assert_eq!(model_step_names(&ran, "tensor"), [true], "{ran:?}");
}

#[test]
fn incremental_definition_edit_retakes_the_declarations_and_its_claims() {
    let mut db = IncrementalDb::new();
    let source = include_str!("../../../examples/quantum_double_boundary.weyl");
    let edit = source.replace("define T^h  ≔ |h⟩⟨h|", "define T^h  ≔ |h⟩⟨h⁻¹|");
    let (ran, hits, _) = model_steps_after(&mut db, source, &edit);
    let gauge = model_step_names(&ran, "gauge");
    assert_eq!(gauge.first(), Some(&false), "{ran:?}");
    let file = weyl_syntax::FileId(0);
    let elab = db.elaborate_file(file);
    let start = edit.find("claim  A_v^g").unwrap() as u32;
    let unitary = elab
        .module
        .spans
        .items
        .iter()
        .find(|(_, span)| span.start == start)
        .map(|(id, _)| *id);
    assert!(unitary.is_some());
    assert!(!ran.iter().any(|(_, item, _)| *item == unitary), "{ran:?}");
    assert!(hits > 0, "{ran:?}");
}

#[test]
fn incremental_edit_of_what_a_claim_reads_without_naming_it_retakes_the_claim() {
    let mut db = IncrementalDb::new();
    let source = include_str!("../../../examples/quantum_double_boundary.weyl");
    let edit = source.replace("A_v^K − Σ_{l ∈ ∂Λ} T_l^K", "A_v^K + Σ_{l ∈ ∂Λ} T_l^K");
    let (ran, _, diagnostics) = model_steps_after(&mut db, source, &edit);
    assert!(!diagnostics.is_empty(), "{ran:?}");
    assert!(model_step_names(&ran, "gauge").len() > 1, "{ran:?}");

    let source = include_str!("../../../examples/double_semion_czx.weyl");
    let edit = source.replace("define H_spt ≔ SPT(ℤ₂, ω)", "define H_spt ≔ {1}");
    let (_, _, diagnostics) = model_steps_after(&mut db, source, &edit);
    assert!(!diagnostics.is_empty());

    let source = include_str!("../../../examples/string_net_peps_mpo.weyl");
    let edit = source.replace("define A, O ≔", "define A, P ≔");
    let (_, _, diagnostics) = model_steps_after(&mut db, source, &edit);
    assert!(!diagnostics.is_empty());
}

#[test]
fn incremental_model_elaboration_agrees_with_batch_after_any_statement_edit() {
    let examples = [
        include_str!("../../../examples/fibonacci_string_net.weyl"),
        include_str!("../../../examples/fibonacci_string_net_invalid.weyl"),
        include_str!("../../../examples/double_semion_czx.weyl"),
        include_str!("../../../examples/double_semion_invalid_boundary.weyl"),
        include_str!("../../../examples/string_net_peps_mpo.weyl"),
        include_str!("../../../examples/peps_pulling_through_invalid.weyl"),
        include_str!("../../../examples/toric_gauge_combinators.weyl"),
    ]
    .map(String::from);
    let gauge = include_str!("../../../examples/quantum_double_boundary.weyl")
        .replace("G = S₃, K ∈ subgroups(S₃)", "G = ℤ₂, K ∈ subgroups(ℤ₂)");
    let checked = crate::elaborate(
        &weyl_syntax::parse(&gauge, weyl_syntax::FileId(0)).syntax(),
        weyl_syntax::FileId(0),
    );
    let claims = &checked.module.gauge.as_ref().unwrap().claims;
    assert!(!claims.is_empty() && claims.iter().all(|(_, r)| !r.verified.is_empty()));
    for source in examples.into_iter().chain([gauge]) {
        let mut db = IncrementalDb::new();
        let lines: Vec<&str> = source.lines().collect();
        let mut edits = Vec::new();
        for (at, line) in lines.iter().enumerate() {
            let with = |line: String| {
                let mut edited = lines.clone();
                edited[at] = &line;
                edited.join("\n") + "\n"
            };
            edits.push(with(String::new()));
            if let Some((i, digit)) = line.char_indices().find(|(_, c)| c.is_ascii_digit()) {
                let other = if digit == '1' { '2' } else { '1' };
                edits.push(with(format!("{}{other}{}", &line[..i], &line[i + 1..])));
                edits.push(with(format!("{}{digit}0{}", &line[..i], &line[i + 1..])));
            }
            if let Some(i) = line.rfind('−') {
                edits.push(with(format!(
                    "{}+{}",
                    &line[..i],
                    &line[i + '−'.len_utf8()..]
                )));
            }
            if let Some(head) = line.strip_prefix("define ")
                && let Some((names, _)) = head.split_once('≔')
            {
                edits.push(with(format!("define Z{head}")));
                for (i, _) in names.match_indices(", ") {
                    edits.push(with(format!("define {}, Z{}", &head[..i], &head[i + 2..])));
                }
                edits.push(with(format!("define {names}≔ {{1}}")));
            }
        }
        for edit in edits {
            model_steps_after(&mut db, &source, &edit);
        }
    }
}
