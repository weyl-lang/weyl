//! Export of the reduced model for off-the-shelf exact-diagonalization solvers.
//!
//! Only the stabilizer reduction is the oracle's own work that nobody else can do; what
//! is left afterwards is an ordinary sparse eigenproblem. The export writes that problem
//! down as data (schema [`MODEL_SCHEMA`]): the effective Hamiltonian at one or more
//! parameter points, the translation, and every symmetry sector with what identifies it —
//! its momenta, the eigenvalues of its symmetry generators and of the named Wilson loops,
//! and its unperturbed reference state as the eigenvalues of the `H₀` words. A solver run
//! on it is a second implementation of everything after the reduction.
//!
//! - [`export_model`] writes one point, with the energies the oracle's own solver finds,
//!   for a solver to reproduce.
//! - [`export_claim`] writes one document per ray of an ED claim, with every point of the
//!   ray; the solver's eigenvalues ([`crate::protocol::ExternalEnergies`]) then go through
//!   the oracle's residual protocol in [`crate::protocol::check_ed_external`].
//!
//! [`QUSPIN_SCRIPT`] solves both with QuSpin's `user_basis`; [`SOLVER_SCRIPT`] is a
//! numpy/scipy-only check of single-point exports.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value, json};
use smol_str::SmolStr;
use weyl_hir::SirModel;
use weyl_hir::lattice::{Extent, Lattice};
use weyl_num::Rational;

use crate::ed::{
    BlockHamiltonian, LanczosOpts, Momentum, MomentumBasis, Reference, Sector, lowest_eigenvalue,
};
use crate::micro::{MicroModel, Reduced, ReducedTerm, ZLoop, eval_poly};
use crate::protocol::{EdClaim, isolated_particle, point, ray_setup};

pub const MODEL_SCHEMA: &str = "weyl.ed-model";

/// A solver for single-point exports that uses numpy and scipy only.
pub const SOLVER_SCRIPT: &str = include_str!("solve_ed.py");

/// A solver for every export built on QuSpin's `user_basis`: the symmetry generators as
/// constraints of the basis, the translation as a symmetry map with its momentum.
pub const QUSPIN_SCRIPT: &str = include_str!("solve_ed_quspin.py");

fn hex(mask: u64) -> String {
    format!("{mask:#x}")
}

fn momentum_label(m: Momentum) -> &'static str {
    match m {
        Momentum::Zero => "0",
        Momentum::Pi => "pi",
    }
}

/// The Hamiltonian at one point: the constant and the coefficient of every effective word,
/// like words merged, the empty word folded into the constant.
struct Coefficients {
    constant: Rational,
    z: BTreeMap<u64, Rational>,
    x: BTreeMap<u64, Rational>,
}

fn coefficients(red: &Reduced, at: &BTreeMap<SmolStr, Rational>) -> Result<Coefficients, String> {
    let mut constant = Rational::zero();
    for (poly, eigen) in &red.conserved {
        constant = constant + eval_poly(poly, at)? * Rational::from_i64(i64::from(*eigen));
    }
    let merged = |terms: &[ReducedTerm]| -> Result<BTreeMap<u64, Rational>, String> {
        let mut by_mask: BTreeMap<u64, Rational> = BTreeMap::new();
        for t in terms {
            let c = eval_poly(&t.coeff, at)? * Rational::from_i64(i64::from(t.sign));
            let slot = by_mask.entry(t.mask).or_insert_with(Rational::zero);
            *slot = slot.clone() + c;
        }
        Ok(by_mask)
    };
    let mut z = merged(&red.z_terms)?;
    let mut x = merged(&red.x_terms)?;
    for words in [&mut z, &mut x] {
        if let Some(c) = words.remove(&0) {
            constant = constant + c;
        }
    }
    Ok(Coefficients { constant, z, x })
}

/// One sector of an export, at the momenta wanted.
struct Block<'a> {
    reference: &'a Reference,
    sector: &'a Sector,
    momenta: Vec<Momentum>,
    /// The oracle's own energy at each momentum (single-point exports).
    expected: Option<Map<String, Value>>,
}

/// A parameter point: its position `t` on the ray, if on one, and its values.
struct Point {
    t: Option<Rational>,
    at: BTreeMap<SmolStr, Rational>,
}

fn at_json(at: &BTreeMap<SmolStr, Rational>) -> Value {
    Value::Object(
        at.iter()
            .map(|(k, v)| (k.to_string(), json!(v.to_string())))
            .collect(),
    )
}

/// Shared model and reduction inputs for an export document.
struct DocumentContext<'a> {
    model: &'a MicroModel,
    model_name: &'a str,
    l: u32,
    w: u32,
    red: &'a Reduced,
    z_loops: &'a [ZLoop],
}

/// The document shared by both exports; `extra` adds fields at the top level.
fn document(
    DocumentContext {
        model,
        model_name,
        l,
        w,
        red,
        z_loops,
    }: DocumentContext<'_>,
    blocks: &[Block<'_>],
    points: &[Point],
    extra: Map<String, Value>,
) -> Result<Value, String> {
    let translation = red
        .translation
        .as_ref()
        .ok_or("translation does not act as a permutation of the reduced basis")?;
    let first = points.first().ok_or("an export needs at least one point")?;

    // Every word nonzero at some point, in one order for all points.
    let per_point = points
        .iter()
        .map(|p| coefficients(red, &p.at))
        .collect::<Result<Vec<_>, String>>()?;
    let words = |pick: fn(&Coefficients) -> &BTreeMap<u64, Rational>| -> Vec<u64> {
        per_point
            .iter()
            .flat_map(|c| {
                pick(c)
                    .iter()
                    .filter(|(_, v)| !v.is_zero())
                    .map(|(m, _)| *m)
            })
            .collect::<BTreeSet<u64>>()
            .into_iter()
            .collect()
    };
    let z_masks = words(|c| &c.z);
    let x_masks = words(|c| &c.x);
    let coeff = |map: &BTreeMap<u64, Rational>, mask: u64| -> String {
        map.get(&mask)
            .cloned()
            .unwrap_or_else(Rational::zero)
            .to_string()
    };
    let listed = |masks: &[u64], map: &BTreeMap<u64, Rational>| -> Vec<Value> {
        masks
            .iter()
            .map(|&m| json!({ "mask": hex(m), "coeff": coeff(map, m) }))
            .collect()
    };
    let points_json: Vec<Value> = points
        .iter()
        .zip(&per_point)
        .map(|(p, c)| {
            json!({
                "t": p.t.as_ref().map(ToString::to_string),
                "at": at_json(&p.at),
                "constant": c.constant.to_string(),
                "z_coeffs": z_masks.iter().map(|&m| coeff(&c.z, m)).collect::<Vec<_>>(),
                "x_coeffs": x_masks.iter().map(|&m| coeff(&c.x, m)).collect::<Vec<_>>(),
            })
        })
        .collect();

    // The named loops as effective words `sign · Z̃^{mask}`, when they reduce to one.
    let loops: Vec<(String, Option<(i8, u64)>)> = z_loops
        .iter()
        .map(|lp| {
            let word = model
                .z_loop_word(lp)
                .and_then(|word| red.reduce_z_word(word));
            (lp.name.clone(), word)
        })
        .collect();

    let mut sectors = Vec::new();
    for block in blocks {
        let (name, band) = match block.reference {
            Reference::Vacuum => ("vacuum", Value::Null),
            Reference::Particle { template } => ("one-particle", json!(template)),
        };
        let conditions: Vec<Value> = block
            .sector
            .reference_conditions(red)
            .into_iter()
            .map(|(is_x, mask, e)| {
                json!({ "type": if is_x { "x" } else { "z" }, "mask": hex(mask), "eigenvalue": e })
            })
            .collect();
        let wilson: Map<String, Value> = loops
            .iter()
            .map(|(lp, word)| {
                let value =
                    word.and_then(|(sign, mask)| block.sector.z_value(mask).map(|v| v * sign));
                (lp.clone(), json!(value))
            })
            .collect();
        let mut doc = json!({
            "name": name,
            "band": band,
            "reference": {
                "kind": if band.is_null() { "vacuum" } else { "particle" },
                "template": band,
                "conditions": conditions,
            },
            "symmetries": block
                .sector
                .symmetries()
                .iter()
                .zip(&block.sector.symmetry_values)
                .map(|(mask, value)| json!({ "mask": hex(*mask), "value": value }))
                .collect::<Vec<_>>(),
            "wilson": wilson,
            "dimension": block.sector.dim(),
            "momenta": block
                .momenta
                .iter()
                .map(|&m| json!({
                    "label": momentum_label(m),
                    // QuSpin's quantum number: k = 2π · m / period.
                    "quantum_number": match m { Momentum::Zero => 0, Momentum::Pi => l / 2 },
                }))
                .collect::<Vec<_>>(),
        });
        if let Some(expected) = &block.expected {
            doc["expected"] = Value::Object(expected.clone());
        }
        sectors.push(doc);
    }

    let mut out = json!({
        "schema": MODEL_SCHEMA,
        "model": model_name,
        "size_L": l,
        "height_W": w,
        "at": at_json(&first.at),
        "qubits": model.n_qubits,
        "conserved": { "x": red.rank_x, "z": red.rank_z },
        "n_eff": red.n_eff,
        "constant": per_point[0].constant.to_string(),
        "z_terms": listed(&z_masks, &per_point[0].z),
        "x_terms": listed(&x_masks, &per_point[0].x),
        "points": points_json,
        "translation": {
            "period": l,
            "columns": translation.columns.iter().map(|c| hex(*c)).collect::<Vec<_>>(),
            "constant": hex(translation.constant),
        },
        "wilson_loops": loops
            .iter()
            .map(|(name, word)| match word {
                Some((sign, mask)) => json!({ "name": name, "mask": hex(*mask), "sign": sign }),
                None => json!({ "name": name, "mask": null, "sign": null }),
            })
            .collect::<Vec<_>>(),
        "sectors": sectors,
    });
    if let Value::Object(map) = &mut out {
        map.extend(extra);
    }
    Ok(out)
}

/// The reduced model of `sir` on an `l × w` cylinder at the parameter point `at`, with the
/// vacuum sector and the one-particle sector of `band` (found by symmetry when `None`),
/// and the eigenvalue of each of `z_loops` in each.
pub fn export_model(
    sir: &SirModel,
    lattice: &Lattice,
    l: u32,
    w: u32,
    at: &BTreeMap<SmolStr, Rational>,
    band: Option<&SmolStr>,
    z_loops: &[ZLoop],
) -> Result<Value, String> {
    let mut at = at.clone();
    for (extent, value) in [(&lattice.circumference, l), (&lattice.height, w)] {
        if let Some(Extent::Symbol(s)) = extent {
            at.insert(s.clone(), Rational::from_i64(i64::from(value)));
        }
    }
    let model = MicroModel::place(sir, lattice, l as i32, w as i32)?;
    let red = Reduced::new(&model, &at)?;
    let translation = red
        .translation
        .as_ref()
        .ok_or("translation does not act as a permutation of the reduced basis")?;

    let band = match band {
        Some(b) => Some(b.clone()),
        None => isolated_particle(&red, &at).ok(),
    };
    let mut wanted = vec![(Reference::Vacuum, vec![Momentum::Zero])];
    if let Some(template) = &band {
        wanted.push((
            Reference::Particle {
                template: template.clone(),
            },
            // Momentum π exists on rings of even length only.
            if l.is_multiple_of(2) {
                vec![Momentum::Zero, Momentum::Pi]
            } else {
                vec![Momentum::Zero]
            },
        ));
    }
    let mut sectors = Vec::new();
    for (reference, momenta) in &wanted {
        let sector = Sector::of(&red, reference, &at)?;
        let perm = sector
            .translation(translation)
            .ok_or("translation does not preserve the sector")?;
        let mut expected = Map::new();
        for &momentum in momenta {
            let basis = MomentumBasis::new(&perm, l as usize, momentum)?;
            let h = BlockHamiltonian::<f64>::new(&red, &sector, &basis, &at)?;
            let start = basis.project(&sector.reference_state::<f64>(&red)?);
            let e = lowest_eigenvalue(&h, start, None, &LanczosOpts::default())?;
            if !e.converged {
                return Err(format!(
                    "the oracle's solver did not converge in the {reference:?} sector"
                ));
            }
            expected.insert(momentum_label(momentum).to_string(), json!(e.value));
        }
        sectors.push((sector, expected));
    }
    let blocks: Vec<Block<'_>> = wanted
        .iter()
        .zip(&sectors)
        .map(|((reference, momenta), (sector, expected))| Block {
            reference,
            sector,
            momenta: momenta.clone(),
            expected: Some(expected.clone()),
        })
        .collect();
    document(
        DocumentContext {
            model: &model,
            model_name: &sir.name,
            l,
            w,
            red: &red,
            z_loops,
        },
        &blocks,
        &[Point { t: None, at }],
        Map::new(),
    )
}

/// One document per ray of `claim`: the reduction the protocol makes on that ray, the
/// sectors it diagonalizes with their momenta, and the Hamiltonian at every `t` of the
/// claim. Nothing is solved here.
pub fn export_claim(claim: &EdClaim) -> Result<Vec<Value>, String> {
    let model = MicroModel::place(
        &claim.sir,
        &claim.lattice,
        claim.size_l as i32,
        claim.height_w as i32,
    )?;
    let mut docs = Vec::new();
    for ray in &claim.rays {
        if ray.len() != claim.vars.len() {
            return Err(format!(
                "ray {ray:?} does not have one component per expansion variable"
            ));
        }
        let setup = ray_setup(claim, &model, ray)?;
        docs.push(claim_document(claim, &model, ray, &setup)?);
    }
    Ok(docs)
}

pub(crate) fn claim_document(
    claim: &EdClaim,
    model: &MicroModel,
    ray: &[Rational],
    setup: &crate::protocol::RaySetup,
) -> Result<Value, String> {
    // One block per sector, with every momentum the protocol wants of it.
    let mut blocks: Vec<Block<'_>> = Vec::new();
    for (reference, momentum, sector) in &setup.wanted {
        match blocks.iter_mut().find(|b| b.reference == reference) {
            Some(b) => b.momenta.push(*momentum),
            None => blocks.push(Block {
                reference,
                sector,
                momenta: vec![*momentum],
                expected: None,
            }),
        }
    }
    let points: Vec<Point> = claim
        .t_values
        .iter()
        .map(|t| Point {
            t: Some(t.clone()),
            at: point(claim, ray, t),
        })
        .collect();
    let mut extra = Map::new();
    extra.insert(
        "vars".to_string(),
        json!(claim.vars.iter().map(SmolStr::as_str).collect::<Vec<_>>()),
    );
    extra.insert(
        "ray".to_string(),
        json!(ray.iter().map(ToString::to_string).collect::<Vec<_>>()),
    );
    document(
        DocumentContext {
            model,
            model_name: &claim.sir.name,
            l: claim.size_l,
            w: claim.height_w,
            red: &setup.red,
            z_loops: &claim.z_loops,
        },
        &blocks,
        &points,
        extra,
    )
}
