//! Type queries over a typed [`HirModule`].
//!
//! The functions here are pure in the module and the stabilizer catalog, so the elaborator's
//! global rules, SIR lowering and tools all ask the same questions and get the same answers.
//! [`TypeDb`] wraps them behind the memoized query interface `type_of` / `syndrome` /
//! `conserved` / `check_item`.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::Arc;

use rustc_hash::FxHashMap;
use smol_str::SmolStr;
use weyl_num::Rational;
use weyl_syntax::{DiagCode, Diagnostic, Span};
use weyl_topo::{AnyonId, AnyonTheory};
use weyl_types::{
    AbelianTopoTheory, AnyonCharge, ChargeSet, ConservedSet, GradeSet, NonUniqueFusion, OpTyId,
    PauliGrade, RegionClassId, RowTerm, StabilizerCatalog, StabilizerFamilySpec, Typed, YDomain,
    compute_conserved_rows, syndrome_hits, synth_syndrome,
};

use crate::elaborate::get_op_ty;
use crate::hir::{
    DomainExpr, Expr, ExprId, FamilyTemplates, HirModule, Item, ItemId, ScalarExpr, TheoryMorphism,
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
    /// Overall sign from enclosing `−` and subtraction.
    pub sign: i64,
    pub domain: Option<DomainExpr>,
}

/// The anyon theory of the module: `D(G)` for the declared gauge group, `D(ℤ₂)` when no
/// topological order is declared.
pub fn theory_of(hir: &HirModule) -> AbelianTopoTheory {
    hir.items
        .iter()
        .find_map(|(_, item)| match item {
            Item::Given(decl) => match &decl.identity {
                crate::hir::GivenIdentity::TopoOrder { group_name, .. } => {
                    crate::expand_model::parse_abelian_group(group_name)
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
        collect_refs(hir, *body, &mut referenced, 0);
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

/// Names referenced anywhere inside `id`.
fn collect_refs(
    hir: &HirModule,
    id: ExprId,
    out: &mut std::collections::BTreeSet<SmolStr>,
    depth: u32,
) {
    if depth > 256 {
        return;
    }
    let mut visit = |child: ExprId| collect_refs(hir, child, out, depth + 1);
    match &hir.exprs[id] {
        Expr::Sum { body, .. } | Expr::Prod { body, .. } => visit(*body),
        Expr::Mul(a, b) | Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Div(a, b) => {
            visit(*a);
            visit(*b);
        }
        Expr::Comm { lhs, rhs, .. } => {
            visit(*lhs);
            visit(*rhs);
        }
        Expr::Neg(a) | Expr::Scale(_, a) | Expr::Adjoint(a) | Expr::Act { on: a, .. } => visit(*a),
        Expr::Pow { base, .. } => visit(*base),
        Expr::Call { callee, args } => {
            out.insert(callee.clone());
            for arg in args {
                collect_refs(hir, *arg, out, depth + 1);
            }
        }
        Expr::Braket { op: Some(op), .. } => visit(*op),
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

/// The scalar `define name ≔ …` as a polynomial in the model's parameters, with
/// references to other scalar definitions substituted.
pub fn define_poly(hir: &HirModule, name: &str) -> Option<ParamPoly> {
    resolved_poly(hir, define_body(hir, name)?, 0)
}

/// [`expr_poly`] that also substitutes references to scalar definitions.
fn resolved_poly(hir: &HirModule, id: ExprId, depth: u32) -> Option<ParamPoly> {
    if depth > 64 {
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
        return resolved_poly(hir, body, depth + 1);
    }
    let two = |a: ExprId, b: ExprId| {
        Some((
            resolved_poly(hir, a, depth + 1)?,
            resolved_poly(hir, b, depth + 1)?,
        ))
    };
    match &hir.exprs[id] {
        Expr::Neg(inner) => Some(poly_scale(&resolved_poly(hir, *inner, depth + 1)?, -1)),
        Expr::Mul(a, b) => two(*a, *b).map(|(a, b)| poly_mul(&a, &b)),
        Expr::Add(a, b) => two(*a, *b).map(|(a, b)| poly_add(&a, &b)),
        Expr::Sub(a, b) => two(*a, *b).map(|(a, b)| poly_add(&a, &poly_scale(&b, -1))),
        Expr::Pow { base, exp } if *exp >= 0 => {
            let b = resolved_poly(hir, *base, depth + 1)?;
            let mut acc = ParamPoly::constant(Rational::one());
            for _ in 0..*exp {
                acc = poly_mul(&acc, &b);
            }
            Some(acc)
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
            Expr::Sub(a, b) => match resolved_poly(hir, *b, 0) {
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
        if bra != ket {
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
        let Expr::Phrase(phrase) = &hir.exprs[d.body] else {
            continue;
        };
        let words: Vec<&str> = phrase.split_whitespace().collect();
        let Some(at) = words.iter().position(|w| *w == "dispersion") else {
            continue;
        };
        if !phrase.contains("one-particle") && !phrase.contains("one - particle") {
            continue;
        }
        if let [.., "of", operator] = words[at..] {
            out.push(Dispersion {
                name: d.name.clone(),
                operator: SmolStr::new(operator),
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
/// definitions (`H ≔ H₀ + V`) but keeping stabilizer families as leaves.
pub fn ham_terms(hir: &HirModule, target: &str) -> Vec<HamTerm> {
    let mut out = Vec::new();
    if let Some(root) = define_body(hir, target) {
        collect_ham_terms(hir, root, &mut Vec::new(), 1, None, 0, &mut out);
    }
    out
}

fn collect_ham_terms(
    hir: &HirModule,
    id: ExprId,
    coeffs: &mut Vec<ScalarExpr>,
    sign: i64,
    domain: Option<&DomainExpr>,
    depth: u32,
    out: &mut Vec<HamTerm>,
) {
    if depth > 64 {
        return;
    }
    match &hir.exprs[id] {
        Expr::Add(a, b) => {
            collect_ham_terms(hir, *a, coeffs, sign, domain, depth + 1, out);
            collect_ham_terms(hir, *b, coeffs, sign, domain, depth + 1, out);
        }
        Expr::Sub(a, b) => {
            collect_ham_terms(hir, *a, coeffs, sign, domain, depth + 1, out);
            collect_ham_terms(hir, *b, coeffs, -sign, domain, depth + 1, out);
        }
        Expr::Neg(inner) => collect_ham_terms(hir, *inner, coeffs, -sign, domain, depth + 1, out),
        Expr::Scale(scalar, inner) => {
            coeffs.push(scalar.clone());
            collect_ham_terms(hir, *inner, coeffs, sign, domain, depth + 1, out);
            coeffs.pop();
        }
        Expr::Sum {
            domain: d, body, ..
        } => collect_ham_terms(hir, *body, coeffs, sign, Some(d), depth + 1, out),
        Expr::Ref { name, .. }
            if family(hir, name).is_none() && define_body(hir, name).is_some_and(|b| b != id) =>
        {
            let body = define_body(hir, name).expect("checked above");
            collect_ham_terms(hir, body, coeffs, sign, domain, depth + 1, out);
        }
        _ => out.push(HamTerm {
            name: term_label(hir, id),
            body: id,
            coeffs: coeffs.clone(),
            sign,
            domain: domain.cloned(),
        }),
    }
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
                let label = if label == from {
                    to.clone()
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
        return Ok(family_instances(hir, catalog, fam)
            .into_iter()
            .map(|(y, g)| (y, GradeSet::Single(g)))
            .collect());
    }

    let Some(op) = get_op_ty(hir, term.body) else {
        return Err(format!("term `{}` is not an operator", term.name));
    };

    // A bare edge variable (`Σ_{l ∈ edges(Λ)} σᶻ_l`) ranges over every edge sublattice.
    let mut unknown: Vec<SmolStr> = Vec::new();
    for g in grade_elems(&op.reps.pauli) {
        for (_, label) in g.factors.keys() {
            if !geom.is_sublattice(label) && !unknown.contains(label) {
                unknown.push(label.clone());
            }
        }
    }
    let variants: Vec<GradeSet> = match unknown.as_slice() {
        [] => vec![op.reps.pauli.clone()],
        [var] if matches!(term.domain, Some(DomainExpr::Edges(_))) => geom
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
    for term in ham_terms(hir, target) {
        match term_instances(hir, &all, &term) {
            Ok(insts) => {
                for (row, grade) in insts {
                    placed.push((term.name.clone(), row, grade));
                }
            }
            Err(msg) => unresolved.push(msg),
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
pub type NormalWord = (i32, bool, Vec<(i32, i32, SmolStr, u8)>);

/// Exact normal form of an operator expression: every additive term is expanded to core
/// Pauli words on the reference strip and coefficients are collected as polynomials.
pub type OperatorNormalForm = BTreeMap<NormalWord, ParamPoly>;

/// Normal form of the operator `root`, or why it cannot be computed.
pub fn operator_normal_form(
    hir: &HirModule,
    catalog: &StabilizerCatalog,
    root: ExprId,
) -> Result<OperatorNormalForm, String> {
    let all = conservation_catalog(hir, catalog);
    let mut terms = Vec::new();
    collect_ham_terms(hir, root, &mut Vec::new(), 1, None, 0, &mut terms);
    let mut out: OperatorNormalForm = BTreeMap::new();
    for term in &terms {
        if matches!(hir.exprs[term.body], Expr::Number(0)) {
            continue;
        }
        let coeff = coeff_poly(hir, term)
            .ok_or_else(|| format!("coefficient of `{}` is not a polynomial", term.name))?;
        let summed = term.domain.is_some();
        for (row, grade) in term_instances(hir, &all, term)? {
            let GradeSet::Single(g) = &grade else {
                return Err(format!("term `{}` is not a single Pauli word", term.name));
            };
            let dx = if summed {
                g.factors.keys().map(|(off, _)| off.0[0]).min().unwrap_or(0)
            } else {
                0
            };
            let mut word: Vec<(i32, i32, SmolStr, u8)> = g
                .factors
                .iter()
                .map(|((off, label), axis)| {
                    let rank = match axis {
                        weyl_canonical::PauliAxis::X => 0,
                        weyl_canonical::PauliAxis::Y => 1,
                        weyl_canonical::PauliAxis::Z => 2,
                    };
                    (off.0[0] - dx, off.0[1], label.clone(), rank)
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

/// Coefficient of a term as a polynomial in the model parameters, if it is one.
pub fn coeff_poly(hir: &HirModule, term: &HamTerm) -> Option<ParamPoly> {
    let mut acc = ParamPoly::constant(Rational::from_i64(term.sign));
    for c in &term.coeffs {
        acc = poly_mul(&acc, &scalar_poly(hir, c)?);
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
        Expr::ScalarRef(name) if name == "i" && hir.symbols.get("i").is_none() => None,
        Expr::ScalarRef(name) => Some(ParamPoly::linear(name.clone(), Rational::one())),
        Expr::Neg(inner) => Some(poly_scale(&expr_poly(hir, *inner, depth + 1)?, -1)),
        Expr::Mul(a, b) => Some(poly_mul(
            &expr_poly(hir, *a, depth + 1)?,
            &expr_poly(hir, *b, depth + 1)?,
        )),
        Expr::Add(a, b) => Some(poly_add(
            &expr_poly(hir, *a, depth + 1)?,
            &expr_poly(hir, *b, depth + 1)?,
        )),
        Expr::Sub(a, b) => Some(poly_add(
            &expr_poly(hir, *a, depth + 1)?,
            &poly_scale(&expr_poly(hir, *b, depth + 1)?, -1),
        )),
        Expr::Pow { base, exp } if *exp >= 0 => {
            let b = expr_poly(hir, *base, depth + 1)?;
            let mut acc = ParamPoly::constant(Rational::one());
            for _ in 0..*exp {
                acc = poly_mul(&acc, &b);
            }
            Some(acc)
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

/// Product of two parameter polynomials, in canonical form.
pub fn poly_mul(a: &ParamPoly, b: &ParamPoly) -> ParamPoly {
    let mut out = Vec::new();
    for (ma, ca) in &a.terms {
        for (mb, cb) in &b.terms {
            let mut mono = ma.clone();
            for (v, e) in mb {
                *mono.entry(v.clone()).or_insert(0) += e;
            }
            out.push((mono, ca.clone() * cb.clone()));
        }
    }
    poly_normalize(out)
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
    for term in unperturbed {
        let Some(coeff) = coeff_poly(hir, term) else {
            continue;
        };
        let weight = poly_scale(&coeff, -1);
        let spec = if let Expr::Ref { name, .. } = &hir.exprs[term.body]
            && let Some(fam) = family(hir, name)
        {
            Some(StabilizerFamilySpec {
                family: fam.name.clone(),
                templates_by_region: fam.templates.clone(),
                y_domain: fam.y_domain,
                excitation: AnyonId(1),
                dual_probe: None,
            })
        } else {
            let op = get_op_ty(hir, term.body);
            let region = match &term.domain {
                Some(DomainExpr::Cells(b)) => hir.lattice.region_of(b),
                _ => None,
            }
            .or(op.as_ref().map(|o| o.supp.region).filter(|r| *r != BULK));
            match (op.and_then(|o| o.reps.pauli.as_single().cloned()), region) {
                (Some(grade), Some(region)) => Some(StabilizerFamilySpec {
                    family: term.name.clone(),
                    templates_by_region: BTreeMap::from([(region, grade)]),
                    y_domain: YDomain::SingleRow {
                        at_top: region == crate::lattice::TOP,
                    },
                    excitation: AnyonId(1),
                    dual_probe: None,
                }),
                _ => None,
            }
        };
        if let Some(spec) = spec {
            weights.insert(spec.family.clone(), weight);
            h0.families.push(spec);
        }
    }

    // ε₀ = 2g with g the gcd of the integer content of the weights.
    let mut g: i128 = 0;
    for w in weights.values() {
        for (_, c) in &w.terms {
            if let Some(n) = rational_to_i64(c) {
                g = gcd_i128(g, i128::from(n));
            }
        }
    }
    let g = if g == 0 { 1 } else { g as i64 };
    let costs: BTreeMap<SmolStr, ParamPoly> = weights
        .iter()
        .map(|(name, w)| {
            let scaled = ParamPoly {
                terms: w
                    .terms
                    .iter()
                    .map(|(m, c)| (m.clone(), c.clone() / Rational::from_i64(g)))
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
                for mask in 0u32..(1 << flipped.len().min(16)) {
                    let mut sum = ParamPoly { terms: Vec::new() };
                    for (bit, cost) in flipped.iter().enumerate() {
                        let sign = if mask >> bit & 1 == 1 { 1 } else { -1 };
                        sum = poly_add(&sum, &poly_scale(cost, sign));
                    }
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

fn gcd_i128(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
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
    #[allow(clippy::result_large_err)]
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
    ) -> Result<AnyonCharge, NonUniqueFusion> {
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
pub struct IncrementalDb {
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

        let mut structural_since = None;
        if let Some(entry) = self.elab_memo.borrow_mut().get_mut(&file) {
            if entry.verified_at == rev {
                self.stats.borrow_mut().cache_hits += 1;
                return Arc::clone(&entry.value);
            }
            if dep_layout <= entry.verified_at {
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
        let elab = Arc::new(crate::elaborate::elaborate_with_scaling_proofs(
            &parsed.syntax(),
            file,
            self.proofs.verify,
        ));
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
    #[allow(clippy::result_large_err)]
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
    ) -> Result<AnyonCharge, NonUniqueFusion> {
        let rev = self.revision;
        // Charges carry no spans: only a structural change invalidates them.
        let (dep_changed, _) = self.elab_changed_at(file);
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
        let (dep_changed, _) = self.elab_changed_at(file);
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
        let (_, dep_changed) = self.elab_changed_at(file);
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
/// The structural one ignores trivia (comments & whitespace), so formatting/comment edits
/// trigger early cutoff; the layout one also hashes each significant token's offset and the
/// syntax diagnostics' spans, so it changes exactly when a span-carrying result would.
fn parse_fingerprint(parsed: &weyl_syntax::Parse) -> (u64, u64) {
    use std::hash::{Hash, Hasher};
    let mut h = rustc_hash::FxHasher::default();
    let mut layout = rustc_hash::FxHasher::default();
    for tok in parsed.syntax().descendants_tokens() {
        if !tok.kind().is_trivia() {
            tok.kind().hash(&mut h);
            tok.text().hash(&mut h);
            tok.text_range().hash(&mut layout);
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
