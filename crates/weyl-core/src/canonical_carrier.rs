//! Unified canonical operator-algebra carrier connecting `weyl-canonical` (exact Pauli algebra)
//! directly into Core Weyl's `CarrierEval` interface.
//!
//! Resolves Pauli generators strictly from declared `hermitian && unitary` endomorphisms in
//! `theory.generators`, interns structured index tuples losslessly across arbitrary arities,
//! and refuses to emit any Pauli axis whose generator is not declared in `theory`.

use std::collections::BTreeMap;

use smol_str::SmolStr;
use weyl_canonical::{CRational, PauliAxis, PauliWord, Phase};

use crate::eval::{CarrierEval, MonoidalLinearCarrier};
use crate::ir::{Coeff, CoreTerm, CoreTheory, IndexArg, Obj};

/// Authoritative Pauli + monoidal-linear normalizer backed by `weyl_canonical::PauliWord`.
#[derive(Debug, Default, Clone, Copy)]
pub struct CanonicalAlgebraCarrier;

#[derive(Default)]
struct SiteInterner {
    to_id: BTreeMap<Vec<IndexArg>, u32>,
    to_args: Vec<Vec<IndexArg>>,
}

impl SiteInterner {
    fn intern(&mut self, args: Vec<IndexArg>) -> u32 {
        if let Some(&id) = self.to_id.get(&args) {
            return id;
        }
        let id = self.to_args.len() as u32;
        self.to_id.insert(args.clone(), id);
        self.to_args.push(args);
        id
    }

    fn resolve(&self, id: u32) -> &[IndexArg] {
        &self.to_args[id as usize]
    }
}

/// Resolved Pauli triple metadata extracted strictly from `theory.generators`.
struct PauliBinding {
    obj: Obj,
    arity: usize,
    /// Only axes actually declared in `theory` with matching `(obj, arity)` are `Some`.
    names: [Option<SmolStr>; 3],
}

fn axis_of_name(name: &str) -> Option<PauliAxis> {
    match name {
        "sigma_x" | "sigmax" | "σx" => Some(PauliAxis::X),
        "sigma_y" | "sigmay" | "σy" => Some(PauliAxis::Y),
        "sigma_z" | "sigmaz" | "σz" => Some(PauliAxis::Z),
        _ => None,
    }
}

fn axis_slot(axis: PauliAxis) -> usize {
    match axis {
        PauliAxis::X => 0,
        PauliAxis::Y => 1,
        PauliAxis::Z => 2,
    }
}

fn binding_from_theory(theory: &CoreTheory, obj: &Obj, arity: usize) -> PauliBinding {
    let mut names: [Option<SmolStr>; 3] = [None, None, None];
    for (gname, decl) in &theory.generators {
        if decl.hermitian
            && decl.unitary
            && decl.dom.normalize_monoidal() == *obj
            && decl.cod.normalize_monoidal() == *obj
            && decl.index_params.len() == arity
            && let Some(axis) = axis_of_name(gname)
        {
            let slot = axis_slot(axis);
            if names[slot].is_none() {
                names[slot] = Some(gname.clone());
            }
        }
    }
    PauliBinding {
        obj: obj.clone(),
        arity,
        names,
    }
}

fn resolve_pauli_gen(
    theory: &CoreTheory,
    name: &str,
    indices: &[IndexArg],
) -> Option<(PauliAxis, Obj, usize)> {
    let decl = theory.generators.get(name)?;
    if !decl.hermitian || !decl.unitary {
        return None;
    }
    let dom = decl.dom.normalize_monoidal();
    if dom != decl.cod.normalize_monoidal() {
        return None;
    }
    if decl.index_params.len() != indices.len() {
        return None;
    }
    let axis = axis_of_name(name)?;
    Some((axis, dom, decl.index_params.len()))
}

fn phase_to_crat(p: Phase) -> CRational {
    match p {
        Phase::One => CRational::one(),
        Phase::I => CRational::i(),
        Phase::MinusOne => CRational::from_i64(-1),
        Phase::MinusI => -CRational::i(),
    }
}

type PauliPoly = BTreeMap<PauliWord, Coeff>;

fn poly_add(a: &mut PauliPoly, b: PauliPoly) -> Result<(), ()> {
    for (word, coeff) in b {
        if coeff.is_zero() {
            continue;
        }
        match a.get(&word) {
            None => {
                a.insert(word, coeff);
            }
            Some(prev) => {
                let sum = prev.try_add(&coeff).ok_or(())?;
                if sum.is_zero() {
                    a.remove(&word);
                } else {
                    a.insert(word, sum);
                }
            }
        }
    }
    Ok(())
}

fn poly_scale(poly: &PauliPoly, factor: &Coeff) -> PauliPoly {
    if factor.is_zero() {
        return BTreeMap::new();
    }
    let mut out = BTreeMap::new();
    for (w, c) in poly {
        let prod = c.mul(factor);
        if !prod.is_zero() {
            out.insert(w.clone(), prod);
        }
    }
    out
}

fn poly_mul(a: &PauliPoly, b: &PauliPoly) -> Result<PauliPoly, ()> {
    let mut out = BTreeMap::new();
    for (wa, ca) in a {
        for (wb, cb) in b {
            let (phase, word) = wa.mul_word(wb);
            let coeff = ca.mul(cb).mul(&Coeff::CRat(phase_to_crat(phase)));
            if !coeff.is_zero() {
                let mut single = BTreeMap::new();
                single.insert(word, coeff);
                poly_add(&mut out, single)?;
            }
        }
    }
    Ok(out)
}

fn merge_binding(
    a: Option<PauliBinding>,
    b: Option<PauliBinding>,
) -> Result<Option<PauliBinding>, ()> {
    match (a, b) {
        (None, x) | (x, None) => Ok(x),
        (Some(mut ba), Some(bb)) => {
            if ba.obj != bb.obj || ba.arity != bb.arity {
                return Err(());
            }
            for i in 0..3 {
                if ba.names[i].is_none() {
                    ba.names[i] = bb.names[i].clone();
                }
            }
            Ok(Some(ba))
        }
    }
}

fn try_to_pauli_poly(
    theory: &CoreTheory,
    term: &CoreTerm,
    sites: &mut SiteInterner,
) -> Result<(PauliPoly, Option<PauliBinding>), ()> {
    match term {
        CoreTerm::Id(_) => {
            let mut m = BTreeMap::new();
            m.insert(PauliWord::identity(), Coeff::one());
            Ok((m, None))
        }
        CoreTerm::Zero { dom, cod } if dom.normalize_monoidal() == cod.normalize_monoidal() => {
            Ok((BTreeMap::new(), None))
        }
        CoreTerm::Gen { name, indices } => {
            let (axis, obj, arity) = resolve_pauli_gen(theory, name, indices).ok_or(())?;
            let site_id = sites.intern(indices.clone());
            let mut m = BTreeMap::new();
            m.insert(PauliWord::single(site_id, axis), Coeff::one());
            let mut binding = binding_from_theory(theory, &obj, arity);
            binding.names[axis_slot(axis)] = Some(name.clone());
            Ok((m, Some(binding)))
        }
        CoreTerm::Scale { coeff, body } => {
            let (p, b) = try_to_pauli_poly(theory, body, sites)?;
            Ok((poly_scale(&p, coeff), b))
        }
        CoreTerm::Add(a, b) => {
            let (mut pa, ba) = try_to_pauli_poly(theory, a, sites)?;
            let (pb, bb) = try_to_pauli_poly(theory, b, sites)?;
            let binding = merge_binding(ba, bb)?;
            poly_add(&mut pa, pb)?;
            Ok((pa, binding))
        }
        CoreTerm::Comp(a, b) => {
            let (pa, ba) = try_to_pauli_poly(theory, a, sites)?;
            let (pb, bb) = try_to_pauli_poly(theory, b, sites)?;
            let binding = merge_binding(ba, bb)?;
            Ok((poly_mul(&pa, &pb)?, binding))
        }
        CoreTerm::Adj(body) => {
            let (p, b) = try_to_pauli_poly(theory, body, sites)?;
            let adj = p.into_iter().map(|(w, c)| (w, c.conj())).collect();
            Ok((adj, b))
        }
        _ => Err(()),
    }
}

fn pauli_poly_to_term(
    poly: PauliPoly,
    sites: &SiteInterner,
    binding: &PauliBinding,
) -> Result<CoreTerm, ()> {
    if poly.is_empty() {
        return Ok(CoreTerm::Zero {
            dom: binding.obj.clone(),
            cod: binding.obj.clone(),
        });
    }
    let mut terms = Vec::with_capacity(poly.len());
    for (word, coeff) in poly {
        let mut factors = Vec::new();
        for (site_id, axis) in word.entries() {
            let gname = binding.names[axis_slot(axis)].as_ref().ok_or(())?;
            factors.push(CoreTerm::generator(
                gname.clone(),
                sites.resolve(site_id).to_vec(),
            ));
        }
        let mut iter = factors.into_iter();
        let base = match iter.next() {
            None => CoreTerm::Id(binding.obj.clone()),
            Some(first) => iter.fold(first, CoreTerm::comp),
        };
        let scaled = if coeff.is_one() {
            base
        } else {
            CoreTerm::scale(coeff, base)
        };
        terms.push(scaled);
    }
    let mut it = terms.into_iter();
    let first = it.next().unwrap();
    Ok(it.fold(first, CoreTerm::plus))
}

impl CarrierEval for CanonicalAlgebraCarrier {
    fn carrier_name(&self) -> &'static str {
        "canonical"
    }

    fn normalize(&self, theory: &CoreTheory, term: &CoreTerm) -> Result<CoreTerm, String> {
        let linear = MonoidalLinearCarrier.normalize(theory, term)?;
        let mut sites = SiteInterner::default();
        if let Ok((poly, Some(binding))) = try_to_pauli_poly(theory, &linear, &mut sites)
            && let Ok(rebuilt) = pauli_poly_to_term(poly, &sites, &binding)
        {
            return Ok(rebuilt);
        }
        Ok(linear)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::GenDecl;

    fn pauli_theory() -> CoreTheory {
        let q = Obj::named("Q");
        let mut theory = CoreTheory {
            name: SmolStr::new("SpinChain"),
            objects: vec![SmolStr::new("Q")],
            ..Default::default()
        };
        for name in ["sigma_x", "sigma_y", "sigma_z"] {
            theory.generators.insert(
                SmolStr::new(name),
                GenDecl {
                    name: SmolStr::new(name),
                    index_params: vec![(SmolStr::new("i"), SmolStr::new("Index"))],
                    dom: q.clone(),
                    cod: q.clone(),
                    hermitian: true,
                    unitary: true,
                },
            );
        }
        theory
    }

    #[test]
    fn canonical_carrier_reduces_pauli_products_preserving_declared_object() {
        let theory = pauli_theory();
        let sx0 = CoreTerm::generator("sigma_x", vec![IndexArg::Int(0)]);
        let sy0 = CoreTerm::generator("sigma_y", vec![IndexArg::Int(0)]);
        let sz0 = CoreTerm::generator("sigma_z", vec![IndexArg::Int(0)]);

        let prod = CoreTerm::comp(sx0.clone(), sy0.clone());
        let nf = CanonicalAlgebraCarrier.normalize(&theory, &prod).unwrap();
        assert_eq!(nf, CoreTerm::scale(Coeff::imag_unit(), sz0.clone()));

        let sq = CoreTerm::comp(sx0.clone(), sx0);
        assert_eq!(
            CanonicalAlgebraCarrier.normalize(&theory, &sq).unwrap(),
            CoreTerm::Id(Obj::named("Q"))
        );
    }

    #[test]
    fn canonical_carrier_never_emits_undeclared_axis_and_preserves_multi_index_arity() {
        let q = Obj::named("Q");
        let mut no_y = CoreTheory {
            name: SmolStr::new("XZOnly"),
            objects: vec![SmolStr::new("Q")],
            ..Default::default()
        };
        for name in ["sigma_x", "sigma_z"] {
            no_y.generators.insert(
                SmolStr::new(name),
                GenDecl {
                    name: SmolStr::new(name),
                    index_params: vec![
                        (SmolStr::new("x"), SmolStr::new("Index")),
                        (SmolStr::new("y"), SmolStr::new("Index")),
                    ],
                    dom: q.clone(),
                    cod: q.clone(),
                    hermitian: true,
                    unitary: true,
                },
            );
        }
        let sx01 = CoreTerm::generator("sigma_x", vec![IndexArg::Int(0), IndexArg::Int(1)]);
        let sz01 = CoreTerm::generator("sigma_z", vec![IndexArg::Int(0), IndexArg::Int(1)]);
        // `sigma_x[0, 1] ; sigma_z[0, 1]` would need undeclared `sigma_y` -> retains original.
        let xz = CoreTerm::comp(sx01.clone(), sz01);
        assert_eq!(CanonicalAlgebraCarrier.normalize(&no_y, &xz).unwrap(), xz);
        // `sigma_x[0, 1] ; sigma_x[0, 1]` reduces cleanly to `id(Q)` while preserving 2D index arity.
        let xx = CoreTerm::comp(sx01.clone(), sx01);
        assert_eq!(
            CanonicalAlgebraCarrier.normalize(&no_y, &xx).unwrap(),
            CoreTerm::Id(q)
        );
    }
}
