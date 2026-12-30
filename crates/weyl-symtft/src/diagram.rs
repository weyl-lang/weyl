//! Exact evaluation of string diagrams of a theory in the comb basis of its fusion category.

use std::collections::BTreeMap;

use weyl_core::{CoreTerm, CoreTheory, Obj};
use weyl_topo::{FusionData, fusion::Morphism};

use crate::mpo::coeff_to_cyclotomic;

pub fn resolve_fusion_wires(data: &FusionData, obj: &Obj) -> Option<Vec<usize>> {
    match obj.normalize_monoidal() {
        Obj::Unit => Some(vec![0]),
        Obj::Named(name) => Some(vec![data.resolve_simple(name.as_str())?]),
        Obj::Tensor(a, b) => {
            let mut left = resolve_fusion_wires(data, &a)?;
            let right = resolve_fusion_wires(data, &b)?;
            left.extend(right);
            left.retain(|&w| w != 0);
            if left.is_empty() {
                left.push(0);
            }
            Some(left)
        }
        _ => None,
    }
}

fn morphism_add(a: &Morphism, b: &Morphism) -> Option<Morphism> {
    if a.dom != b.dom || a.cod != b.cod || a.field_order != b.field_order {
        return None;
    }
    let mut blocks = a.blocks.clone();
    for (&total, mat_b) in &b.blocks {
        match blocks.get_mut(&total) {
            Some(mat_a) => {
                if mat_a.len() != mat_b.len() {
                    return None;
                }
                for (ra, rb) in mat_a.iter_mut().zip(mat_b) {
                    if ra.len() != rb.len() {
                        return None;
                    }
                    for (ea, eb) in ra.iter_mut().zip(rb) {
                        *ea = &*ea + eb;
                    }
                }
            }
            None => {
                blocks.insert(total, mat_b.clone());
            }
        }
    }
    blocks.retain(|_, mat| mat.iter().flatten().any(|x| !x.is_zero()));
    Some(Morphism {
        dom: a.dom.clone(),
        cod: a.cod.clone(),
        field_order: a.field_order,
        blocks,
    })
}

/// The basic vertex `dom → cod` of a multiplicity-free channel: a fusion or a splitting.
fn vertex(data: &FusionData, dom: &[usize], cod: &[usize]) -> Option<Morphism> {
    match (dom, cod) {
        (&[a, b], &[c]) if data.multiplicity(a, b, c) == 1 => data.fuse(a, b, c).ok(),
        (&[c], &[a, b]) if data.multiplicity(a, b, c) == 1 => data.split(c, a, b).ok(),
        _ => None,
    }
}

/// Evaluate a string diagram in the comb basis of the category, or `None` if a part of it is
/// not one.
pub(crate) fn eval(
    theory: &CoreTheory,
    term: &CoreTerm,
    data: &FusionData,
    depth: usize,
) -> Option<Morphism> {
    if depth > 64 {
        return None;
    }
    let mut value = match term {
        CoreTerm::Id(obj) => {
            let wires = resolve_fusion_wires(data, obj)?;
            Some(data.identity(&wires))
        }
        CoreTerm::Zero { dom, cod } => {
            let dw = resolve_fusion_wires(data, dom)?;
            let cw = resolve_fusion_wires(data, cod)?;
            Some(Morphism {
                dom: dw,
                cod: cw,
                field_order: data.n,
                blocks: BTreeMap::new(),
            })
        }
        CoreTerm::Var(name) => {
            if let Some(def) = theory.defs.get(name) {
                return eval(theory, def, data, depth + 1);
            }
            eval(
                theory,
                &CoreTerm::Gen {
                    name: name.clone(),
                    indices: Vec::new(),
                },
                data,
                depth + 1,
            )
        }
        CoreTerm::Braid {
            left,
            right,
            inverse,
        } => {
            let lw = resolve_fusion_wires(data, left)?;
            let rw = resolve_fusion_wires(data, right)?;
            if lw.len() == 1 && rw.len() == 1 {
                data.braid(lw[0], rw[0], *inverse).ok()
            } else {
                None
            }
        }
        CoreTerm::Gen { name, indices } if indices.is_empty() => {
            if let Some(def) = theory.defs.get(name) {
                return eval(theory, def, data, depth + 1);
            }
            let decl = theory.generators.get(name)?;
            let dom = resolve_fusion_wires(data, &decl.dom)?;
            let cod = resolve_fusion_wires(data, &decl.cod)?;
            vertex(data, &dom, &cod)
        }
        CoreTerm::Comp(a, b) => {
            let ma = eval(theory, a, data, depth + 1)?;
            let mb = eval(theory, b, data, depth + 1)?;
            data.compose(&ma, &mb).ok()
        }
        CoreTerm::Tensor(a, b) => {
            let ma = eval(theory, a, data, depth + 1)?;
            let mb = eval(theory, b, data, depth + 1)?;
            // f ⊗ g = (f ⊗ id_{dom(g)}) ; (id_{cod(f)} ⊗ g) via exact F-whiskering.
            let left = data.whisker(&[], &ma, &mb.dom).ok()?;
            let right = data.whisker(&ma.cod, &mb, &[]).ok()?;
            data.compose(&left, &right).ok()
        }
        CoreTerm::Add(a, b) => {
            let ma = eval(theory, a, data, depth + 1)?;
            let mb = eval(theory, b, data, depth + 1)?;
            morphism_add(&ma, &mb)
        }
        CoreTerm::Adj(inner) => match inner.as_ref() {
            CoreTerm::Var(name) => eval(
                theory,
                &CoreTerm::adj(CoreTerm::Gen {
                    name: name.clone(),
                    indices: Vec::new(),
                }),
                data,
                depth + 1,
            ),
            CoreTerm::Gen { name, indices } if indices.is_empty() => {
                if let Some(def) = theory.defs.get(name) {
                    return eval(theory, &CoreTerm::adj(def.clone()), data, depth + 1);
                }
                let decl = theory.generators.get(name)?;
                let dom = resolve_fusion_wires(data, &decl.dom)?;
                let cod = resolve_fusion_wires(data, &decl.cod)?;
                vertex(data, &cod, &dom)
            }
            CoreTerm::Braid {
                left,
                right,
                inverse,
            } => eval(
                theory,
                &CoreTerm::Braid {
                    left: right.clone(),
                    right: left.clone(),
                    inverse: !inverse,
                },
                data,
                depth + 1,
            ),
            CoreTerm::Comp(a, b) => {
                let mb = eval(theory, &CoreTerm::adj((**b).clone()), data, depth + 1)?;
                let ma = eval(theory, &CoreTerm::adj((**a).clone()), data, depth + 1)?;
                data.compose(&mb, &ma).ok()
            }
            CoreTerm::Tensor(a, b) => eval(
                theory,
                &CoreTerm::tensor(CoreTerm::adj((**a).clone()), CoreTerm::adj((**b).clone())),
                data,
                depth + 1,
            ),
            CoreTerm::Add(a, b) => eval(
                theory,
                &CoreTerm::plus(CoreTerm::adj((**a).clone()), CoreTerm::adj((**b).clone())),
                data,
                depth + 1,
            ),
            CoreTerm::Scale { coeff, body } => eval(
                theory,
                &CoreTerm::scale(coeff.conj(), CoreTerm::adj((**body).clone())),
                data,
                depth + 1,
            ),
            CoreTerm::Adj(x) => eval(theory, x, data, depth + 1),
            CoreTerm::Id(o) => eval(theory, &CoreTerm::Id(o.clone()), data, depth + 1),
            CoreTerm::Zero { dom, cod } => eval(
                theory,
                &CoreTerm::Zero {
                    dom: cod.clone(),
                    cod: dom.clone(),
                },
                data,
                depth + 1,
            ),
            _ => None,
        },
        CoreTerm::Scale { coeff, body } => {
            let cyc = coeff_to_cyclotomic(coeff, data.n)?;
            let mut m = eval(theory, body, data, depth + 1)?;
            for mat in m.blocks.values_mut() {
                for row in mat.iter_mut() {
                    for entry in row.iter_mut() {
                        *entry = &*entry * &cyc;
                    }
                }
            }
            m.blocks
                .retain(|_, mat| mat.iter().flatten().any(|x| !x.is_zero()));
            Some(m)
        }
        _ => None,
    }?;
    // Keep 0 as a simple label for looking up fusion and braid symbols, but
    // use the empty word for I in every map, as in FusionDiagramCheck.wire.
    // A unit wire has a unique continuation of the current charge, so deleting
    // it preserves the order of comb states and the blocks need no permutation.
    value.dom.retain(|&a| a != 0);
    value.cod.retain(|&a| a != 0);
    Some(value)
}
