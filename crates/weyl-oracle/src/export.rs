//! Export of the reduced model for off-the-shelf exact-diagonalization solvers.
//!
//! Only the stabilizer reduction is the oracle's own work that nobody else can do; what
//! is left afterwards is an ordinary sparse eigenproblem. [`export_model`] writes that
//! problem down as data (schema [`MODEL_SCHEMA`]): the effective Hamiltonian, the
//! symmetry sectors, the translation, and the energies the oracle's own solver finds, so
//! that an external solver can be run as a second implementation of everything after the
//! reduction. [`SOLVER_SCRIPT`] is such a run with numpy/scipy.

use std::collections::BTreeMap;

use serde_json::{Value, json};
use smol_str::SmolStr;
use weyl_hir::SirModel;
use weyl_hir::lattice::{Extent, Lattice};
use weyl_num::Rational;

use crate::ed::{
    BlockHamiltonian, LanczosOpts, Momentum, MomentumBasis, Reference, Sector, lowest_eigenvalue,
};
use crate::micro::{MicroModel, Reduced, eval_poly};
use crate::protocol::isolated_particle;

pub const MODEL_SCHEMA: &str = "weyl.ed-model";

/// A solver for exported models that uses numpy and scipy only.
pub const SOLVER_SCRIPT: &str = include_str!("solve_ed.py");

fn hex(mask: u64) -> String {
    format!("{mask:#x}")
}

/// The reduced model of `sir` on an `l × w` cylinder at the parameter point `at`, with the
/// vacuum sector and the one-particle sector of `band` (found by symmetry when `None`).
pub fn export_model(
    sir: &SirModel,
    lattice: &Lattice,
    l: u32,
    w: u32,
    at: &BTreeMap<SmolStr, Rational>,
    band: Option<&SmolStr>,
) -> Result<Value, String> {
    let mut at = at.clone();
    for (extent, value) in [(&lattice.circumference, l), (&lattice.height, w)] {
        if let Some(Extent::Symbol(s)) = extent {
            at.entry(s.clone())
                .or_insert_with(|| Rational::from_i64(i64::from(value)));
        }
    }
    let model = MicroModel::place(sir, lattice, l as i32, w as i32)?;
    let red = Reduced::new(&model, &at)?;
    let translation = red
        .translation
        .as_ref()
        .ok_or("translation does not act as a permutation of the reduced basis")?;

    let mut constant = Rational::zero();
    for (poly, eigen) in &red.conserved {
        constant = constant + eval_poly(poly, &at)? * Rational::from_i64(i64::from(*eigen));
    }
    // Like words merged, as a solver would want them.
    let merged = |terms: &[crate::micro::ReducedTerm]| -> Result<BTreeMap<u64, Rational>, String> {
        let mut by_mask: BTreeMap<u64, Rational> = BTreeMap::new();
        for t in terms {
            let c = eval_poly(&t.coeff, &at)? * Rational::from_i64(i64::from(t.sign));
            let slot = by_mask.entry(t.mask).or_insert_with(Rational::zero);
            *slot = slot.clone() + c;
        }
        Ok(by_mask)
    };
    let mut z_words = merged(&red.z_terms)?;
    let mut x_words = merged(&red.x_terms)?;
    // The empty word is a constant, whichever type it came from.
    for words in [&mut z_words, &mut x_words] {
        if let Some(c) = words.remove(&0) {
            constant = constant + c;
        }
    }
    let listed = |words: BTreeMap<u64, Rational>| -> Vec<Value> {
        words
            .into_iter()
            .filter(|(_, c)| !c.is_zero())
            .map(|(mask, c)| json!({ "mask": hex(mask), "coeff": c.to_string() }))
            .collect()
    };
    let (z_terms, x_terms) = (listed(z_words), listed(x_words));

    let band = match band {
        Some(b) => Some(b.clone()),
        None => isolated_particle(&red, &at).ok(),
    };
    let mut wanted = vec![("vacuum", Reference::Vacuum, vec![Momentum::Zero])];
    if let Some(template) = &band {
        wanted.push((
            "one-particle",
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
    for (name, reference, momenta) in wanted {
        let sector = Sector::of(&red, &reference, &at)?;
        let perm = sector
            .translation(translation)
            .ok_or("translation does not preserve the sector")?;
        let mut expected = serde_json::Map::new();
        for momentum in momenta {
            let basis = MomentumBasis::new(&perm, l as usize, momentum)?;
            let h = BlockHamiltonian::<f64>::new(&red, &sector, &basis, &at)?;
            let start = basis.project(&sector.reference_state::<f64>(&red)?);
            let e = lowest_eigenvalue(&h, start, None, &LanczosOpts::default())?;
            if !e.converged {
                return Err(format!(
                    "the oracle's solver did not converge in the {name} sector"
                ));
            }
            let key = match momentum {
                Momentum::Zero => "0",
                Momentum::Pi => "pi",
            };
            expected.insert(key.to_string(), json!(e.value));
        }
        sectors.push(json!({
            "name": name,
            "band": match &reference {
                Reference::Vacuum => Value::Null,
                Reference::Particle { template } => json!(template),
            },
            "symmetries": sector
                .symmetries()
                .iter()
                .zip(&sector.symmetry_values)
                .map(|(mask, value)| json!({ "mask": hex(*mask), "value": value }))
                .collect::<Vec<_>>(),
            "dimension": sector.dim(),
            "expected": expected,
        }));
    }

    Ok(json!({
        "schema": MODEL_SCHEMA,
        "model": sir.name,
        "size_L": l,
        "height_W": w,
        "at": at.iter().map(|(k, v)| (k.to_string(), json!(v.to_string()))).collect::<serde_json::Map<_, _>>(),
        "qubits": model.n_qubits,
        "conserved": { "x": red.rank_x, "z": red.rank_z },
        "n_eff": red.n_eff,
        "constant": constant.to_string(),
        "z_terms": z_terms,
        "x_terms": x_terms,
        "translation": {
            "period": l,
            "columns": translation.columns.iter().map(|c| hex(*c)).collect::<Vec<_>>(),
            "constant": hex(translation.constant),
        },
        "sectors": sectors,
    }))
}
