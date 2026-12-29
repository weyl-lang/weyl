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
use weyl_group::{AnyonId, AnyonTheory};
use weyl_num::Rational;
use weyl_syntax::{DiagCode, Diagnostic, Span};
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

/// Whether an expression is typed as a scalar or a series of scalars.
fn is_scalar(hir: &HirModule, id: ExprId) -> bool {
    hir.types.get_expr(id).is_some_and(|t| {
        matches!(
            t.ty,
            weyl_types::Ty::Scalar(_) | weyl_types::Ty::Series { .. }
        )
    })
}

/// Whether an expression is typed as an operator.
fn is_op(hir: &HirModule, id: ExprId) -> bool {
    hir.types.get_expr(id).is_some_and(|t| t.ty.is_op())
}

/// Domain of the `for` clause of the definition named `base`.
fn family_domain(hir: &HirModule, base: &str) -> Option<DomainExpr> {
    hir.items.iter().find_map(|(_, item)| match item {
        Item::Define(d) if d.name == base => d.domain.clone(),
        _ => None,
    })
}

pub(crate) struct TransitionTemplates {
    pub family: bool,
    pub domain: Option<DomainExpr>,
    pub placements: Vec<(RegionClassId, Option<PauliGrade>)>,
}
pub(crate) fn transition_templates(hir: &HirModule, term: &HamTerm) -> TransitionTemplates {
    let op_ty = get_op_ty(hir, term.body);
    // (region, grade) placements: every region template of a family, or the term's own grade.
    let family = match &hir.exprs[term.body] {
        Expr::Ref { name, .. } => family(hir, name),
        _ => None,
    };
    let domain = term
        .domain
        .clone()
        .or_else(|| family.and_then(|f| family_domain(hir, &f.base)));
    let placements: Vec<(RegionClassId, Option<weyl_types::PauliGrade>)> = match family {
        Some(fam) => {
            let filter_region = match &term.domain {
                Some(DomainExpr::Cells(b)) => hir.lattice.region_of(b),
                _ => None,
            };
            fam.templates
                .iter()
                .filter(|(region, _)| filter_region.is_none_or(|r| **region == r))
                .map(|(region, grade)| (*region, Some(grade.clone())))
                .collect()
        }
        None => {
            let region = match &domain {
                Some(DomainExpr::Cells(b)) => hir.lattice.region_of(b),
                _ => None,
            }
            .or(op_ty.as_ref().map(|o| o.supp.region))
            .unwrap_or(RegionClassId(0));
            let grade = op_ty
                .as_ref()
                .and_then(|o| o.reps.transition_word().cloned());
            vec![(region, grade)]
        }
    };

    if let Some(cell) = hir.lattice.vertex_basis()
        && family.is_none()
    {
        let placements = placements
            .into_iter()
            .flat_map(|(region, grade)| {
                let copies = grade
                    .map(|g| vertex_placements(&g, domain.as_ref(), cell))
                    .unwrap_or_default();
                if copies.is_empty() {
                    vec![(region, None)]
                } else {
                    copies.into_iter().map(|g| (region, Some(g))).collect()
                }
            })
            .collect();
        return TransitionTemplates {
            family: false,
            domain,
            placements,
        };
    }

    // A sum over bonds places its summand once along every bond direction of the lattice,
    // with both ends named from the first one.
    let placements: Vec<(RegionClassId, Option<weyl_types::PauliGrade>)> = match &term.domain {
        Some(DomainExpr::Bonds { partner }) if family.is_none() => placements
            .into_iter()
            .flat_map(|(region, grade)| {
                let along: Vec<Option<weyl_types::PauliGrade>> = match &grade {
                    Some(g) if !hir.lattice.bonds.is_empty() => hir
                        .lattice
                        .bonds
                        .iter()
                        .map(|bond| Some(along_bond(g, partner, *bond)))
                        .collect(),
                    _ => vec![grade],
                };
                along.into_iter().map(move |g| (region, g))
            })
            .collect(),
        _ => placements,
    };

    TransitionTemplates {
        family: family.is_some(),
        domain,
        placements,
    }
}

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
                    <AbelianTopoTheory as weyl_types::TopoTheory>::from_declaration(
                        &crate::hir::GivenIdentity::topo_group_name(group),
                    )
                }
                _ => None,
            },
            _ => None,
        })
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
            .is_some_and(|t| t.ty.op_in(&hir.interner).is_some())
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
            Expr::Scale(coefficient, a) => {
                stack.push(*a);
                let mut scalar = coefficient;
                while let ScalarExpr::Neg(inner) = scalar {
                    scalar = inner;
                }
                match scalar {
                    ScalarExpr::Expr(id) => stack.push(*id),
                    ScalarExpr::Var(name) => {
                        out.insert(name.clone());
                    }
                    _ => {}
                }
            }
            Expr::Neg(a) | Expr::Adjoint(a) | Expr::Act { on: a, .. } => {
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

#[test]
fn dependencies_include_nested_scale_coefficients() {
    let mut hir = HirModule::default();
    let factor = hir.exprs.alloc(Expr::ScalarRef("factor".into()));
    let operand = hir.exprs.alloc(Expr::ScalarRef("operand".into()));
    let inner = hir
        .exprs
        .alloc(Expr::Scale(ScalarExpr::Var("weight".into()), operand));
    let root = hir.exprs.alloc(Expr::Scale(
        ScalarExpr::Neg(Box::new(ScalarExpr::Expr(factor))),
        inner,
    ));
    let mut names = std::collections::BTreeSet::new();
    collect_refs(&hir, root, &mut names);
    assert_eq!(
        names,
        ["factor", "operand", "weight"].map(SmolStr::from).into()
    );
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
    /// The extents the energy is divided by (`L`, or `L M` on a torus).
    pub per: Vec<SmolStr>,
}

/// The scalar names a product of scalars is made of.
fn scalar_factors(hir: &HirModule, id: ExprId, out: &mut Vec<SmolStr>) -> bool {
    match &hir.exprs[id] {
        Expr::ScalarRef(name) => {
            out.push(name.clone());
            true
        }
        Expr::Mul(a, b) => scalar_factors(hir, *a, out) && scalar_factors(hir, *b, out),
        _ => false,
    }
}

/// Every definition of the form `(⟨vac| H |vac⟩ − E_ref) / L` or `⟨vac| H |vac⟩ / L`, where
/// `L` may be a product of extents.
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
        let mut per = Vec::new();
        if let Expr::Number(n) = hir.exprs[*den]
            && hir.lattice.open_chain()
        {
            per.push(SmolStr::new(n.to_string()));
        } else if !scalar_factors(hir, *den, &mut per) {
            continue;
        }
        per.sort();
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
        if bra != ket || hir.symbols.reference_state(bra).is_none() {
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
            per,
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
                operator: hir
                    .expansion_fourier
                    .get(of)
                    .map_or_else(|| of.clone(), |(root, _)| root.clone()),
            });
        }
    }
    out
}

/// A one-particle weight `I(k) ≔ one-particle weight of M [with N] in H_eff`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Weight {
    /// The defined function (`I`).
    pub name: SmolStr,
    /// The observable whose weight it is (`M`).
    pub observable: SmolStr,
    /// The second observable of a cross weight (`N`).
    pub partner: Option<SmolStr>,
    /// The effective operator whose one-particle states carry it (`H_eff`).
    pub operator: SmolStr,
}

/// Every definition of the form `f(k) ≔ one-particle weight of M in H`.
pub fn weights(hir: &HirModule) -> Vec<Weight> {
    let mut out = Vec::new();
    for (_, item) in hir.items.iter() {
        let Item::Define(d) = item else { continue };
        if let DefinitionForm::Weight {
            observable,
            partner,
            of,
        } = &d.form
        {
            out.push(Weight {
                name: d.name.clone(),
                observable: observable.clone(),
                partner: partner.clone(),
                operator: of.clone(),
            });
        }
    }
    out
}

/// A structure factor `S(q) ≔ structure factor of M | (M₁, M₂, …) in H_eff`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructureFactorDecl {
    pub name: SmolStr,
    pub observables: Vec<SmolStr>,
    pub operator: SmolStr,
}

/// Every definition of the form `S(q) ≔ structure factor of … in H`.
pub fn structure_factors(hir: &HirModule) -> Vec<StructureFactorDecl> {
    let mut out = Vec::new();
    for (_, item) in hir.items.iter() {
        let Item::Define(d) = item else { continue };
        if let DefinitionForm::StructureFactor { observables, of } = &d.form {
            out.push(StructureFactorDecl {
                name: d.name.clone(),
                observables: observables.clone(),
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

/// A dispersion or a one-particle weight evaluated at a fixed momentum, `define Δ ≔ ω(0)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DispersionPoint {
    /// The defined observable (`Δ`).
    pub name: SmolStr,
    /// The function it evaluates (`ω`).
    pub function: SmolStr,
    pub momentum: Momentum,
}

mod series;
pub(crate) use series::series_plan;

/// Fixed momenta requested by named observables and their linear combinations.
pub fn dispersion_points(hir: &HirModule) -> Vec<DispersionPoint> {
    series_plan(hir).points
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

mod incremental;
mod normal_form;
mod terms;

pub use incremental::*;
pub use normal_form::*;
pub use terms::*;

use normal_form::{bounded_poly_add, bounded_poly_div, bounded_poly_mul, expr_poly};

/// Energy rank of a numerical dispersion, ascending at the evaluation
/// point. A declared name takes precedence over this optional suffix.
pub fn band_selector(target: &str) -> Option<(&str, Option<usize>)> {
    if let Some(name) = target
        .strip_suffix(".upper")
        .or_else(|| target.strip_suffix("_upper"))
    {
        return Some((name, None));
    }
    let (name, rank) = target
        .rsplit_once(".band")
        .or_else(|| target.rsplit_once("_band"))?;
    Some((name, Some(rank.parse().ok()?)))
}

/// Physical dimensions of named outputs, before numerical normalization.
/// Dlog-Padé locates a singularity in a reduced parameter and its exponent.
pub fn observable_dimensions(hir: &HirModule) -> BTreeMap<SmolStr, weyl_types::QuantityDim> {
    use weyl_types::QuantityDim::*;
    let mut dims = BTreeMap::new();
    for d in dispersions(hir) {
        dims.insert(d.name, Energy);
    }
    for v in vacuum_densities(hir) {
        dims.insert(v.name, EnergyPerCell);
    }
    for w in weights(hir) {
        dims.insert(w.name, Dimensionless);
    }
    for s in structure_factors(hir) {
        dims.insert(s.name, Dimensionless);
    }
    let plan = series_plan(hir);
    for p in plan.points {
        if let Some(&dim) = dims.get(&p.function) {
            dims.insert(p.name, dim);
        }
    }
    for (_, item) in hir.items.iter() {
        match item {
            Item::Estimate(e) => {
                for name in e.qualified_targets() {
                    dims.insert(name, Dimensionless);
                }
            }
            Item::Define(d) => {
                if let Expr::Call { callee, .. } = &hir.exprs[d.body]
                    && let Some(c) = crate::hir::mapping_contract(callee)
                {
                    dims.insert(d.name.clone(), c.dimension);
                }
                if let Some(inputs) = plan.combinations.get(&d.name)
                    && let Some(&dim) = inputs.keys().next().and_then(|n| dims.get(n))
                    && inputs.keys().all(|n| dims.get(n) == Some(&dim))
                {
                    dims.insert(d.name.clone(), dim);
                }
            }
            _ => {}
        }
    }
    dims
}
