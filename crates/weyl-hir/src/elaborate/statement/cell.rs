//! A second T-Pcut proof, independent of the involution and occupation proofs.
//! A finite cluster is its own unit. On a lattice we first prove locality from
//! the binders and translation vectors, before inspecting any operator on the
//! serialization box. In particular a spectrum of the box is never evidence
//! for a spectrum of the translation-invariant model.
use super::{BTreeMap, BTreeSet, Elaborator, Rational, SmolStr};
use crate::hir::{DomainExpr, Expr, ExprId, ScalarExpr, SiteExpr};
use crate::sir::{FermiSwModel, FermiTerm, MixedPoly, SwModel, mixed_poly_with_bose_caps};
use weyl_canonical::{
    CRational, OperatorAlgebra,
    krylov::{Krylov, project},
};
use weyl_num::{
    Cyclotomic,
    roots::{UniPoly, roots_in_field},
};

const BUDGET: &str = "exact unit-cell spectral proof exceeded the local algebra budget";

/// Only one translation sum per product. An index may select a local
/// generator, never a position-dependent coefficient. Offsets of perturbations
/// are allowed; offsets of H₀ would tie different copies of the unit together.
fn translated(elab: &Elaborator, root: ExprId, reference: bool) -> Result<(), String> {
    let mut stack = vec![(root, Vec::<SmolStr>::new())];
    let mut visited = BTreeSet::new();
    while let Some((id, bound)) = stack.pop() {
        if !visited.insert((id, bound.clone())) {
            continue;
        }
        let local = |name: &SmolStr| bound.contains(name);
        let mut push = |id| stack.push((id, bound.clone()));
        match &elab.module.exprs[id] {
            Expr::Gen { site, .. } => {
                let (index, offset) = match site {
                    SiteExpr::Indexed { var, delta, .. } => (var, *delta),
                    SiteExpr::Raw(v) | SiteExpr::Var(v) => (v, 0),
                };
                if !local(index) {
                    return Err("a fixed site does not specify a translated operator".into());
                }
                if reference && offset != 0 {
                    return Err("H₀ crosses unit-cell boundaries; overlapping translates have no independent-cell proof".into());
                }
            }
            Expr::Sum {
                binder,
                domain,
                body,
            } if bound.is_empty() => {
                let mut vars = vec![binder.clone()];
                match domain {
                    DomainExpr::Bonds { partner } => {
                        let cell = &elab.geom.unit_cell.kind;
                        if reference
                            && (elab.geom.chain
                                || cell.bonds.is_empty()
                                || cell.bonds.iter().any(|b| b.shift.iter().any(|&d| d != 0)))
                        {
                            return Err(
                                "H₀ has inter-cell bonds with potentially overlapping translates"
                                    .into(),
                            );
                        }
                        vars.push(partner.clone());
                    }
                    DomainExpr::Vertices(_) | DomainExpr::Sites(_) | DomainExpr::Named(_) => (),
                    _ => return Err("expected a translation sum over all sites or bonds".into()),
                }
                stack.push((*body, vars));
            }
            Expr::Add(a, b) | Expr::Sub(a, b) => {
                push(*a);
                push(*b);
            }
            Expr::Div(a, b) | Expr::Mul(a, b) | Expr::Comm { lhs: a, rhs: b, .. } => {
                if bound.is_empty()
                    && super::super::get_op_ty(&elab.module, *a).is_some()
                    && super::super::get_op_ty(&elab.module, *b).is_some()
                {
                    return Err("products of independent sums are not local templates".into());
                }
                push(*a);
                push(*b);
            }
            Expr::Scale(scale, body) => {
                push(*body);
                let mut factor = scale;
                while let ScalarExpr::Neg(inner) = factor {
                    factor = inner;
                }
                match factor {
                    ScalarExpr::Var(v) if local(v) => return Err("site-dependent scale".into()),
                    ScalarExpr::Expr(id) => push(*id),
                    _ => (),
                }
            }
            Expr::Adjoint(x) | Expr::Neg(x) => push(*x),
            Expr::Pow { base, .. } if !bound.is_empty() => push(*base),
            Expr::Ref { name, .. } if bound.is_empty() => push(
                *elab
                    .define_exprs
                    .get(name)
                    .ok_or("expected a local polynomial definition")?,
            ),
            Expr::ScalarRef(v) if !local(v) => (),
            Expr::Number(_) => (),
            _ => return Err("cannot establish translation locality from the sum binders".into()),
        }
    }
    Ok(())
}

/// Return the powers up to (but excluding) the first dependence, and its
/// monic polynomial. Limits give an undecided premise, never a rounded root.
fn orbit(
    seed: MixedPoly,
    h: &MixedPoly,
    ad: bool,
) -> Result<(Vec<MixedPoly>, Vec<Rational>), String> {
    let mut basis = Krylov::default();
    let mut powers = vec![];
    let mut v = seed;
    loop {
        if v.n_terms() > 4096
            || powers.len() > 64
            || v.terms().any(|(_, c)| {
                [&c.re, &c.im]
                    .iter()
                    .any(|r| r.numer().bits() + r.denom().bits() > 4096)
            })
        {
            return Err(BUDGET.into());
        }
        if let Some(relation) = basis.relation(&v) {
            let p = relation
                .iter()
                .map(|c| c.as_real().cloned())
                .collect::<Option<Vec<_>>>()
                .ok_or("non-real minimal polynomial")?;
            return Ok((powers, p));
        }
        if v.n_terms().saturating_mul(h.n_terms()) > 65536 {
            return Err(BUDGET.into());
        }
        let next = if ad { h.commutator(&v) } else { h.mul(&v) };
        powers.push(v);
        v = next;
    }
}

/// A rational factorization is a proof only when *all* distinct roots
/// have been recovered. Refuse unresolved algebraic scales.
fn split(p: Vec<Rational>) -> Result<Vec<Rational>, String> {
    let poly = UniPoly::new(
        1,
        p.into_iter()
            .map(|r| Cyclotomic::from_rational(1, r))
            .collect(),
    );
    let result = roots_in_field(&poly);
    if !result.complete || result.roots.len() != poly.degree() {
        return Err(
            "H₀ has no certified rational unit-cell ladder (unresolved or irrational levels)"
                .into(),
        );
    }
    let mut levels = result
        .roots
        .iter()
        .map(|c| c.as_rational().ok_or("non-rational level"))
        .collect::<Result<Vec<_>, _>>()?;
    levels.sort();
    Ok(levels)
}

/// For a Hermitian h the minimal polynomial on 1 has each distinct
/// eigenvalue exactly once. Degenerate eigenspaces need no choice of
/// basis. Use the primitive quantum, even when some integers do not occur.
fn ladder(h: &MixedPoly) -> Result<(Rational, Rational), String> {
    let (_, p) = orbit(MixedPoly::identity(), h, false)?;
    let levels = split(p)?;
    if levels.len() < 2 {
        return Err("H₀ has no nonconstant levels".into());
    }
    let step = levels
        .windows(2)
        .fold(Rational::zero(), |g, w| g.gcd(&(&w[1] - &w[0])));
    if !levels
        .iter()
        .all(|e| ((e - &levels[0]) / step.clone()).is_integer())
    {
        return Err("incommensurate unit-cell levels".into());
    }
    Ok((levels[0].clone(), step))
}

/// Resolve one local template on the cells it touches. Every other q_c
/// commutes with it by disjoint support and even parity. Verify both spectral
/// equations on the actual normal forms (also for a degenerate zero transfer).
fn verify(q: &MixedPoly, v: MixedPoly) -> Result<(), String> {
    if v.is_zero() {
        return Ok(());
    }
    let (powers, p) = orbit(v.clone(), q, true)?;
    let roots = split(p)?;
    if !roots.iter().all(Rational::is_integer) {
        return Err("ad_Q does not close on the integer transfer lattice".into());
    }
    let mut sum = MixedPoly::zero();
    for (i, n) in roots.iter().enumerate() {
        let t = project(&powers, &roots, i);
        if q.commutator(&t) != t.scale(&CRational::real(n.clone())) {
            return Err("failed [Q,T_n] = n T_n".into());
        }
        sum += t;
    }
    if sum != v {
        return Err("the transfer components do not reconstruct V".into());
    }
    Ok(())
}

fn support(t: &FermiTerm, m: &FermiSwModel, cells: usize) -> Result<BTreeSet<usize>, String> {
    let cell = |idx: u32, count: usize| {
        let idx = idx as usize;
        (idx < count)
            .then(|| idx / (count / cells))
            .ok_or_else(|| "operator outside the cell layout".to_string())
    };
    if !t.bose.is_empty() {
        return Err("boson outside the finite cell layout".into());
    }
    t.create
        .iter()
        .chain(&t.annihilate)
        .map(|&i| cell(i, m.modes.len()))
        .chain(t.spin.iter().map(|s| cell(s.spin, m.spins.len())))
        .collect()
}

pub(super) fn certify(
    elab: &Elaborator,
    model: &SwModel,
    around: ExprId,
    target: ExprId,
) -> Result<(), String> {
    let SwModel::Numeric(m) = model else {
        return Err("symbolic cell energies".into());
    };
    if !m.physical.is_empty() || !m.bose_modes.is_empty() {
        return Err("the unit-cell proof needs unprojected finite spin or fermion factors".into());
    }
    // Keep the existing stronger, gap-free premise for purely diagonal
    // occupation models. This proof extends it to non-diagonal units.
    if m.h0
        .iter()
        .all(|t| t.create == t.annihilate && t.spin.iter().all(|s| s.shift == 0))
    {
        return Err("diagonal H₀ requires an occupation ladder".into());
    }
    let cells = if let Some(lat) = m.lattice {
        translated(elab, around, true)?;
        translated(elab, target, false)?;
        lat.dims
            .0
            .checked_mul(lat.dims.1)
            .ok_or("cell count overflow")? as usize
    } else {
        1
    };
    certify_units(m, cells)
}

fn certify_units(m: &FermiSwModel, cells: usize) -> Result<(), String> {
    if cells == 0 || !m.modes.len().is_multiple_of(cells) || !m.spins.len().is_multiple_of(cells) {
        return Err("invalid unit-cell layout".into());
    }
    let modes = m.modes.len() / cells;
    let spins = m.spins.len() / cells;
    if m.spins
        .iter()
        .zip(m.spins.iter().skip(spins))
        .any(|(a, b)| a.two_s != b.two_s)
    {
        return Err("different spin dimensions across cells".into());
    }
    // A single normal-ordered product can branch into as many words as
    // the local Hilbert dimension (contractions and eliminated projectors).
    // Bound this before multiplying, including across adjacent cells.
    let dimension = m
        .spins
        .iter()
        .take(spins)
        .map(|s| usize::from(s.two_s) + 1)
        .chain(std::iter::repeat_n(2, modes))
        .fold(1usize, usize::saturating_mul);
    if dimension > 256 {
        return Err(BUDGET.into());
    }
    let poly = |terms: &[FermiTerm]| {
        mixed_poly_with_bose_caps(terms, &m.spins, &m.bose_max_occ).ok_or("invalid local operator")
    };
    let mut units = vec![MixedPoly::zero(); cells];
    let mut local = vec![MixedPoly::zero(); cells];
    let mut offset = CRational::zero();
    for t in &m.h0 {
        if cells > 1 && !(t.create.len() + t.annihilate.len()).is_multiple_of(2) {
            return Err("H₀ must have even fermion parity in each cell".into());
        }
        let sites = support(t, m, cells)?;
        if sites.len() > 1 {
            return Err("overlapping H₀ cells are not independent".into());
        }
        if let Some(&i) = sites.first() {
            units[i] += poly(std::slice::from_ref(t))?;
            if i > 0 {
                let mut copy = t.clone();
                for j in copy.create.iter_mut().chain(&mut copy.annihilate) {
                    *j -= (i * modes) as u32;
                }
                for s in &mut copy.spin {
                    s.spin -= (i * spins) as u32;
                }
                local[i] += poly(std::slice::from_ref(&copy))?;
            }
        } else {
            offset = &offset + &t.coeff
        }
    }
    let shift = MixedPoly::scalar(
        offset.scale(&Rational::new_i64(1, cells as i64).map_err(|_| "empty lattice")?),
    );
    // Compare normal forms after relabelling, including empty cells.
    if local.iter().skip(1).any(|h| h != &units[0]) {
        return Err("H₀ differs between translated cells".into());
    }
    let (ground, step) = ladder(&units[0].add(&shift))?;
    let inv = CRational::real(step.inv().map_err(|_| "zero ladder spacing")?);
    let constant = shift.sub(&MixedPoly::scalar(CRational::real(ground)));
    for h in &mut units {
        *h = h.add(&constant).scale(&inv);
    }
    for terms in m
        .perturbations
        .iter()
        .map(|(_, v)| v)
        .chain(m.higher.iter().map(|(_, v)| v))
    {
        let mut groups = BTreeMap::<_, Vec<FermiTerm>>::new();
        for t in terms {
            groups
                .entry(support(t, m, cells)?)
                .or_default()
                .push(t.clone());
        }
        for (sites, terms) in groups {
            if sites
                .iter()
                .fold(1usize, |d, _| d.saturating_mul(dimension))
                > 256
            {
                return Err(BUDGET.into());
            }
            let q = sites
                .iter()
                .fold(MixedPoly::zero(), |a, &i| a.add(&units[i]));
            verify(&q, poly(&terms)?)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair() -> FermiSwModel {
        let mut h0 = Vec::new();
        for i in [0, 2] {
            for (a, b) in [(i, i + 1), (i + 1, i)] {
                h0.push(FermiTerm {
                    coeff: CRational::one(),
                    create: vec![a],
                    annihilate: vec![b],
                    spin: vec![],
                    bose: vec![],
                });
            }
        }
        FermiSwModel {
            modes: vec![SmolStr::default(); 4],
            h0,
            name: SmolStr::default(),
            order: 1,
            kind: Default::default(),
            physical: Default::default(),
            geometry: Default::default(),
            perturbations: vec![],
            higher: vec![],
            symmetry: None,
            spin: None,
            bose_modes: vec![],
            bose_max_occ: vec![],
            spins: vec![],
            host: None,
            lattice: None,
            probes: vec![],
            dressed_probes: vec![],
        }
    }

    #[test]
    fn independent_cells_require_even_parity() {
        let mut m = pair();
        for t in &mut m.h0 {
            t.annihilate.clear();
        }
        assert!(certify_units(&m, 2).unwrap_err().contains("parity"));
    }

    #[test]
    fn translated_cells_must_match() {
        let mut m = pair();
        certify_units(&m, 2).unwrap();
        m.h0.truncate(2);
        assert!(certify_units(&m, 2).unwrap_err().contains("differs"));
    }

    #[test]
    fn invalid_cell_counts_are_rejected_before_indexing() {
        let mut m = pair();
        for cells in [0, 3, 5] {
            assert!(certify_units(&m, cells).unwrap_err().contains("layout"));
        }
        m.spins.push(crate::sir::SpinSite {
            name: SmolStr::default(),
            two_s: 1,
            pauli: false,
        });
        assert!(certify_units(&m, 2).unwrap_err().contains("layout"));
    }
}
