use super::*;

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
pub(crate) const MAX_HAM_TERMS: usize = 1 << 14;
const MAX_TERM_FACTORS: usize = 1 << 12;

/// The additive terms of definitions met by [`additive_terms`], each relative to the
/// reference: no enclosing coefficient, sign `+1`, no enclosing sum.
type TermMemo = DefineMemo<SmolStr, Option<Result<Rc<Vec<HamTerm>>, String>>>;

/// The additive terms of `root`. A definition is decomposed once, however often it is
/// referenced, and its terms are then placed under each reference's coefficients, sign and
/// sums; identical terms are merged by adding their signs, so `a₁ ≔ a₀ + a₀, a₂ ≔ a₁ + a₁, …`
/// stays one term with sign `2ⁿ`, and terms whose signs cancel are dropped.
pub(crate) fn additive_terms(hir: &HirModule, root: ExprId) -> Result<Vec<HamTerm>, String> {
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
    let is_scalar = |id| super::is_scalar(hir, id);
    let is_op = |id| super::is_op(hir, id);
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
    let is_scalar = |id| super::is_scalar(hir, id);
    let is_op = |id| super::is_op(hir, id);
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
pub(crate) fn relabel(grade: &GradeSet, from: &SmolStr, to: &SmolStr) -> GradeSet {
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

/// Keep the summation variable and qualify the field by its vertex index.
/// This also keeps the two ends of a zero-displacement bond distinct.
pub(crate) fn vertex_placements(
    grade: &weyl_types::PauliGrade,
    domain: Option<&DomainExpr>,
    cell: &crate::hir::LatticeCell,
) -> Vec<weyl_types::PauliGrade> {
    use crate::lattice::site_of_label;
    let partner = match domain {
        Some(DomainExpr::Bonds { partner }) => Some(partner.as_str()),
        Some(DomainExpr::Vertices(_) | DomainExpr::Sites(_) | DomainExpr::Named(_)) => None,
        _ => return vec![],
    };
    let Some(binder) = grade
        .factors
        .keys()
        .map(|(_, s)| site_of_label(s))
        .find(|s| Some(*s) != partner)
    else {
        return vec![];
    };
    if matches!(domain, Some(DomainExpr::Named(name)) if name != binder) {
        return vec![];
    }
    // A free site variable cannot be identified with the summation variable.
    if grade.factors.keys().any(|(_, s)| {
        let site = site_of_label(s);
        site != binder && Some(site) != partner
    }) {
        return vec![];
    }
    let place = |a: usize, b: usize, dx: i32, dy: i32| {
        let mut out = weyl_types::PauliGrade::identity();
        for ((p, label), &axis) in &grade.factors {
            let (v, off) = if Some(site_of_label(label)) == partner {
                (
                    b,
                    weyl_types::CellOffset::new(p.0[0].checked_add(dx)?, p.0[1].checked_add(dy)?),
                )
            } else {
                (a, *p)
            };
            let field = label.split_once('·').map_or("", |(_, f)| f);
            let key = (off, SmolStr::new(format!("{binder}·#{v}:{field}")));
            if out.factors.insert(key, axis).is_some() {
                return None;
            }
        }
        Some(out)
    };
    if partner.is_some() {
        cell.bonds
            .iter()
            .map(|b| place(b.source, b.target, b.shift[0], b.shift[1]))
            .collect::<Option<Vec<_>>>()
            .unwrap_or_default()
    } else {
        (0..cell.vertices)
            .map(|v| place(v, v, 0, 0))
            .collect::<Option<Vec<_>>>()
            .unwrap_or_default()
    }
}

/// `grade` with the sites named by `partner` moved by `bond` and named as the other end.
pub(crate) fn along_bond(
    grade: &weyl_types::PauliGrade,
    partner: &SmolStr,
    bond: weyl_types::CellOffset,
) -> weyl_types::PauliGrade {
    let site = crate::lattice::site_of_label;
    let Some(binder) = grade
        .factors
        .keys()
        .map(|(_, label)| site(label))
        .find(|s| s != partner)
        .map(SmolStr::new)
    else {
        return grade.clone();
    };
    let mut out = weyl_types::PauliGrade::identity();
    for ((offset, label), &axis) in &grade.factors {
        let key = if site(label) == partner.as_str() {
            let moved =
                weyl_types::CellOffset::new(offset.0[0] + bond.0[0], offset.0[1] + bond.0[1]);
            let renamed = match label.split_once('·') {
                Some((_, field)) => SmolStr::new(format!("{binder}·{field}")),
                None => binder.clone(),
            };
            (moved, renamed)
        } else {
            (*offset, label.clone())
        };
        out.factors.insert(key, axis);
    }
    out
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
