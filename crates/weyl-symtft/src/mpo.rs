//! Closed MPO symmetry loops of a fusion category as exact operators.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, OnceLock};

use smol_str::SmolStr;
use weyl_canonical::OperatorAlgebra;
use weyl_core::{Carrier, Coeff, CoreTerm, CoreTheory, GenAlgebra};
use weyl_num::Cyclotomic;
use weyl_topo::{FusionData, MatrixUnitOp, StringNetPeps};
use weyl_types::FusionCat;

use crate::category::{group, string_net};

fn algebra_of<'a>(theory: &'a CoreTheory, name: &str) -> Option<&'a GenAlgebra> {
    theory.generators.get(name)?.algebra.as_ref()
}

pub fn coeff_to_cyclotomic(coeff: &Coeff, n: u32) -> Option<Cyclotomic> {
    let Coeff::CRat(c) = coeff else {
        return None;
    };
    let re = Cyclotomic::from_rational(n, c.re.clone());
    if c.im.is_zero() {
        return Some(re);
    }
    if !n.is_multiple_of(4) {
        return None;
    }
    let i_unit = Cyclotomic::root(n, i64::from(n / 4));
    let im = i_unit.scale(&c.im);
    Some(&re + &im)
}

pub struct CachedMpoCarrier {
    pub data: FusionData,
    pub metric: weyl_topo::string_net::VertexMetric,
    /// Precomputed 3-site physical-sector loop operators `sectors[outer_idx][simple_idx]`.
    pub sectors: Vec<Vec<MatrixUnitOp>>,
}

fn mpo_carrier_cache() -> &'static Mutex<BTreeMap<FusionCat, Arc<CachedMpoCarrier>>> {
    static CACHE: OnceLock<Mutex<BTreeMap<FusionCat, Arc<CachedMpoCarrier>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

const MAX_SIMPLES: usize = 12;

/// Materialize the tensors once. Their physical representation is certified
/// against the fusion table by the kernel when auditing a loop proof.
pub fn carrier_of(kind: &FusionCat) -> Result<Arc<CachedMpoCarrier>, String> {
    if let Ok(guard) = mpo_carrier_cache().lock()
        && let Some(hit) = guard.get(kind)
    {
        return Ok(Arc::clone(hit));
    }
    let check_size = |s: usize| {
        if s > MAX_SIMPLES {
            return Err(format!(
                "fusion category `{kind}` has {s} simple objects; exact MPO sector materialization is bounded to ≤ {MAX_SIMPLES} simple objects"
            ));
        }
        Ok(())
    };
    // Pointed categories have one simple per group element, even with a twist.
    // Check before computing cohomology or allocating the cubic fusion table.
    if let FusionCat::Vec(name) | FusionCat::TwistedVec(name) = kind {
        check_size(group(name)?.order as usize)?;
    }
    let net = string_net(kind)?;
    let data = net.category;
    check_size(data.simples())?;
    let peps = StringNetPeps::from_fusion(data)?;
    let sectors = peps
        .three_site_sectors()
        .map(|sector| sector.map(|(_, operators)| operators))
        .collect::<Result<_, _>>()?;
    let built = Arc::new(CachedMpoCarrier {
        data: peps.data,
        metric: net.metric,
        sectors,
    });
    if let Ok(mut guard) = mpo_carrier_cache().lock() {
        guard.insert(kind.clone(), Arc::clone(&built));
    }
    Ok(built)
}

fn embed_matrix_unit_op(op: &MatrixUnitOp, target_n: u32) -> Option<MatrixUnitOp> {
    if op.order() == target_n {
        return Some(op.clone());
    }
    let sites = op.sites();
    let entries = op
        .terms()
        .iter()
        .map(|(k, v)| Some((k.clone(), v.embed(target_n)?)))
        .collect::<Option<Vec<_>>>()?;
    Some(MatrixUnitOp::from_terms(
        target_n,
        op.dim(),
        sites.to_vec(),
        entries,
    ))
}

fn collect_mpo_categories(
    theory: &CoreTheory,
    term: &CoreTerm,
    out: &mut BTreeSet<FusionCat>,
    depth: usize,
) {
    if depth > 64 {
        return;
    }
    let inspect_name = |name: &SmolStr, out: &mut BTreeSet<FusionCat>| {
        if let Some(GenAlgebra::MpoLoop {
            category,
            simple_index,
        }) = algebra_of(theory, name)
        {
            if *simple_index > 0 {
                out.insert(category.clone());
            }
            return;
        }
        if let Some(def) = theory.defs.get(name) {
            collect_mpo_categories(theory, def, out, depth + 1);
        }
    };
    for node in term.subterms() {
        match node {
            CoreTerm::Var(name) => inspect_name(name, out),
            CoreTerm::Gen { name, indices } if indices.is_empty() => inspect_name(name, out),
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_mpo_term_on_sector(
    theory: &CoreTheory,
    term: &CoreTerm,
    kind: &FusionCat,
    data: &FusionData,
    ops: &[MatrixUnitOp],
    field_n: u32,
    adjoint: bool,
    depth: usize,
) -> Option<MatrixUnitOp> {
    if depth > 64 {
        return None;
    }
    let dim = data.simples() as u32;
    let lookup_named = |name: &SmolStr| -> Option<MatrixUnitOp> {
        if let Some(GenAlgebra::MpoLoop {
            category,
            simple_index,
        }) = algebra_of(theory, name)
        {
            if *simple_index == 0 {
                return ops.first().cloned();
            }
            if category != kind || *simple_index >= data.simples() {
                return None;
            }
            let idx = if adjoint {
                data.dual(*simple_index)
            } else {
                *simple_index
            };
            return ops.get(idx).cloned();
        }
        if let Some(def) = theory.defs.get(name) {
            return eval_mpo_term_on_sector(
                theory,
                def,
                kind,
                data,
                ops,
                field_n,
                adjoint,
                depth + 1,
            );
        }
        None
    };
    match term {
        CoreTerm::Id(_) => ops.first().cloned(),
        CoreTerm::Zero { .. } => Some(MatrixUnitOp::zero(field_n, dim)),
        CoreTerm::Scalar(c) => {
            let eff = if adjoint { c.conj() } else { c.clone() };
            let cyc = coeff_to_cyclotomic(&eff, field_n)?;
            ops.first().map(|id| id.scale(&cyc))
        }
        CoreTerm::Var(name) => lookup_named(name),
        CoreTerm::Gen { name, indices } if indices.is_empty() => lookup_named(name),
        CoreTerm::Comp(a, b) => {
            if adjoint {
                let mb =
                    eval_mpo_term_on_sector(theory, b, kind, data, ops, field_n, true, depth + 1)?;
                let ma =
                    eval_mpo_term_on_sector(theory, a, kind, data, ops, field_n, true, depth + 1)?;
                Some(mb.mul(&ma))
            } else {
                let ma =
                    eval_mpo_term_on_sector(theory, a, kind, data, ops, field_n, false, depth + 1)?;
                let mb =
                    eval_mpo_term_on_sector(theory, b, kind, data, ops, field_n, false, depth + 1)?;
                Some(ma.mul(&mb))
            }
        }
        CoreTerm::Add(a, b) => {
            let ma =
                eval_mpo_term_on_sector(theory, a, kind, data, ops, field_n, adjoint, depth + 1)?;
            let mb =
                eval_mpo_term_on_sector(theory, b, kind, data, ops, field_n, adjoint, depth + 1)?;
            Some(ma.add(&mb))
        }
        CoreTerm::Scale { coeff, body } => {
            let eff = if adjoint { coeff.conj() } else { coeff.clone() };
            let cyc = coeff_to_cyclotomic(&eff, field_n)?;
            let mb = eval_mpo_term_on_sector(
                theory,
                body,
                kind,
                data,
                ops,
                field_n,
                adjoint,
                depth + 1,
            )?;
            Some(mb.scale(&cyc))
        }
        CoreTerm::Adj(inner) => {
            eval_mpo_term_on_sector(theory, inner, kind, data, ops, field_n, !adjoint, depth + 1)
        }
        _ => None,
    }
}

/// The common loop category of a chain or presentation. Vacuum loops are
/// identities, so they do not select a category in a mixed surface model.
pub fn mpo_category<'a>(
    theory: &CoreTheory,
    terms: impl IntoIterator<Item = &'a CoreTerm>,
) -> Option<FusionCat> {
    let mut cats = BTreeSet::new();
    for term in terms {
        collect_mpo_categories(theory, term, &mut cats, 0);
        if cats.len() > 1 {
            return None;
        }
    }
    cats.pop_first().or_else(|| match &theory.carrier {
        Some(Carrier::Fusion(k)) => Some(k.clone()),
        _ => theory.generators.values().find_map(|g| match &g.algebra {
            Some(GenAlgebra::MpoLoop { category, .. }) => Some(category.clone()),
            _ => None,
        }),
    })
}

/// Decide `lhs = rhs` between closed MPO loops by exact contraction on every three-site
/// physical sector. `None` if a side is not built from loops of one category.
pub(crate) fn try_decide_equal(
    theory: &CoreTheory,
    lhs: &CoreTerm,
    rhs: &CoreTerm,
) -> Option<bool> {
    let kind = mpo_category(theory, [lhs, rhs])?;
    let cached = carrier_of(&kind).ok()?;
    let needs_i = lhs
        .coefficients()
        .chain(rhs.coefficients())
        .any(|k| matches!(k,Coeff::CRat(c) if !c.im.is_zero()));
    let field_n = if needs_i {
        Cyclotomic::common_order(cached.data.n, 4)?
    } else {
        cached.data.n
    };
    for sector_ops in &cached.sectors {
        let embedded: Option<Vec<MatrixUnitOp>> = if field_n == cached.data.n {
            None
        } else {
            Some(
                sector_ops
                    .iter()
                    .map(|op| embed_matrix_unit_op(op, field_n))
                    .collect::<Option<Vec<_>>>()?,
            )
        };
        let ops = embedded.as_deref().unwrap_or(sector_ops);
        let ml = eval_mpo_term_on_sector(theory, lhs, &kind, &cached.data, ops, field_n, false, 0)?;
        let mr = eval_mpo_term_on_sector(theory, rhs, &kind, &cached.data, ops, field_n, false, 0)?;
        if ml != mr {
            return Some(false);
        }
    }
    Some(true)
}

/// The linear combination `Σ c_a O_a` a term of closed loops equals, multiplied out with the
/// fusion rules `O_a O_b = Σ_c N_ab^c O_c` used in the Lean sector certificate.
pub(crate) fn loop_combination(
    theory: &CoreTheory,
    term: &CoreTerm,
    kind: &FusionCat,
    data: &FusionData,
    depth: usize,
) -> Option<Vec<(Coeff, usize)>> {
    if depth > 64 {
        return None;
    }
    let of = |t: &CoreTerm| loop_combination(theory, t, kind, data, depth + 1);
    let named = |name: &SmolStr| match algebra_of(theory, name) {
        Some(GenAlgebra::MpoLoop {
            category,
            simple_index,
        }) => (*simple_index < data.simples() && (*simple_index == 0 || category == kind))
            .then(|| vec![(Coeff::one(), *simple_index)]),
        Some(_) => None,
        None => of(theory.defs.get(name)?),
    };
    match term {
        CoreTerm::Id(_) => Some(vec![(Coeff::one(), 0)]),
        CoreTerm::Scalar(c) => Some(vec![(c.clone(), 0)]),
        CoreTerm::Zero { .. } => Some(Vec::new()),
        CoreTerm::Var(name) => named(name),
        CoreTerm::Gen { name, indices } if indices.is_empty() => named(name),
        CoreTerm::Add(a, b) => {
            let mut sum = of(a)?;
            sum.extend(of(b)?);
            Some(sum)
        }
        CoreTerm::Scale { coeff, body } => Some(
            of(body)?
                .into_iter()
                .map(|(c, a)| (coeff.mul(&c), a))
                .collect(),
        ),
        CoreTerm::Adj(body) => Some(
            of(body)?
                .into_iter()
                .map(|(c, a)| (c.conj(), data.dual(a)))
                .collect(),
        ),
        CoreTerm::Comp(a, b) => {
            let (a, b) = (of(a)?, of(b)?);
            let mut product = Vec::new();
            for (ca, x) in &a {
                for (cb, y) in &b {
                    for z in 0..data.simples() {
                        for _ in 0..data.multiplicity(*x, *y, z) {
                            product.push((ca.mul(cb), z));
                        }
                    }
                }
            }
            Some(product)
        }
        _ => None,
    }
}

/// The category whose loops `term` is built from, if it is exactly one.
pub(crate) fn category_of(theory: &CoreTheory, term: &CoreTerm) -> Option<FusionCat> {
    let mut found = BTreeSet::new();
    collect_mpo_categories(theory, term, &mut found, 0);
    (found.len() == 1).then(|| found.pop_first())?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pointed_carriers_check_size_before_building_the_category() {
        // A declaration alone needs only the loop labels, even above the MPO limit.
        let plain = FusionCat::Vec("Z13".into());
        assert_eq!(crate::mpo_loops(&plain).unwrap().len(), 13);
        assert!(matches!(carrier_of(&plain), Err(e) if e.contains("13 simple objects")));

        // Computing H³ first would instead fail with the cochain table limit.
        let twisted = FusionCat::TwistedVec("Z32xZ32".into());
        assert!(matches!(carrier_of(&twisted), Err(e) if e.contains("1024 simple objects")));

        let small = FusionCat::Vec("Z2".into());
        assert_eq!(carrier_of(&small).unwrap().data.simples(), 2);
    }
}
