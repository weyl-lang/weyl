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
use weyl_num::Rational;
use weyl_sir::SirModel;
use weyl_sir::lattice::{Extent, Lattice};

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

#[derive(Clone, Copy, Debug)]
pub struct SwSector {
    pub particles: Option<usize>,
    pub levels: usize,
    pub boson_cutoff: Option<u32>,
}

fn sw_terms(terms: &[weyl_sir::FermiTerm]) -> Vec<Value> {
    terms
        .iter()
        .map(|term| {
            json!({
                "re":term.coeff.re.to_string(),"im":term.coeff.im.to_string(),
                "create":term.create,"annihilate":term.annihilate,
                "spin":term.spin,"bose":term.bose
            })
        })
        .collect()
}

pub fn export_sw(
    model: &weyl_sir::FermiSwModel,
    effective: &weyl_sir::EffectiveHamiltonian,
    at: &BTreeMap<SmolStr, Rational>,
    sector: SwSector,
) -> Result<Value, String> {
    let vars = &effective.vars;
    if model.lattice.is_some()
        || effective.cell.is_some()
        || model.modes != effective.modes
        || model.spins != effective.spins
        || model.bose_modes != effective.bose_modes
        || model.perturbations.iter().map(|(v, _)| v).ne(vars.iter())
    {
        return Err(
            "SW export needs a finite cluster and its matching effective Hamiltonian".into(),
        );
    }
    if sector.levels == 0
        || sector
            .particles
            .is_some_and(|n| model.modes.is_empty() || n > model.modes.len())
    {
        return Err("invalid SW level count or particle sector".into());
    }
    let resolved_boson_cutoff = if model.bose_modes.is_empty() {
        if sector.boson_cutoff.is_some() {
            return Err("do not specify --boson-cutoff for clusters without boson modes".into());
        }
        None
    } else {
        if sector.boson_cutoff == Some(0) {
            return Err("specify a positive --boson-cutoff for clusters with boson modes".into());
        }
        let caps = crate::resolve_boson_cutoffs(model, sector.boson_cutoff.unwrap_or(0))
            .map_err(|e| e.to_string())?;
        let first = caps[0];
        if caps.iter().any(|&c| c != first) {
            return Err(format!(
                "external QuSpin SW export requires a uniform effective boson cutoff across modes, got {caps:?}"
            ));
        }
        Some(u32::from(first))
    };
    if !at.is_empty() && (at.len() != vars.len() || vars.iter().any(|v| !at.contains_key(v))) {
        return Err(format!(
            "--at must assign every SW parameter: {}",
            vars.join(", ")
        ));
    }
    let ts = crate::protocol::default_t_values();
    let scale = ts.last().unwrap().inv().map_err(|e| e.to_string())?;
    let ray: Vec<_> = vars
        .iter()
        .map(|v| at.get(v).map_or_else(Rational::one, |x| x * &scale))
        .collect();
    if ray.iter().all(Rational::is_zero) {
        return Err("SW comparison needs a nonzero ray".into());
    }
    let mut bare = Vec::new();
    for (i, (_, terms)) in model.perturbations.iter().enumerate() {
        let mut powers = vec![0; vars.len()];
        powers[i] = 1;
        bare.push(json!([powers, sw_terms(terms)]));
    }
    let blocks = |series: &[(Vec<u8>, Vec<weyl_sir::FermiTerm>)]| {
        series
            .iter()
            .map(|(powers, terms)| json!([powers, sw_terms(terms)]))
            .collect::<Vec<_>>()
    };
    bare.extend(blocks(&model.higher));
    Ok(json!({
        "schema":"weyl.sw-ed-model","name":model.name,"order":effective.order,
        "geometry":model.geometry,"modes":model.modes,"spins":model.spins,"physical":model.physical,
        "bosons":model.bose_modes,"boson_cutoff":resolved_boson_cutoff,
        "particles":sector.particles,"levels":sector.levels,
        "variables":vars,"ray":ray.iter().map(ToString::to_string).collect::<Vec<_>>(),
        "points":ts.iter().map(ToString::to_string).collect::<Vec<_>>(),
        "h0":sw_terms(&model.h0),"bare":bare,"effective":blocks(&effective.terms)
    }))
}

#[derive(serde::Deserialize)]
struct SwEnergies {
    model: Value,
    dimension: usize,
    spectra: Vec<SwSample>,
}

#[derive(serde::Deserialize)]
struct SwSample {
    t: String,
    bare: Vec<[f64; 2]>,
    effective: Vec<[f64; 2]>,
}

pub fn check_sw_energies(
    model: &Value,
    result: &[u8],
) -> Result<Vec<crate::protocol::RayOutcome>, String> {
    let data: SwEnergies = serde_json::from_slice(result).map_err(|e| e.to_string())?;
    if data.model != *model {
        return Err("QuSpin returned energies for a different SW model".into());
    }
    let levels = model["levels"].as_u64().ok_or("missing level count")? as usize;
    let order = u32::try_from(model["order"].as_u64().ok_or("missing SW order")?)
        .map_err(|e| e.to_string())?;
    let ray = model["ray"]
        .as_array()
        .ok_or("missing SW ray")?
        .iter()
        .map(|v| {
            v.as_str()
                .and_then(|s| s.parse::<Rational>().ok())
                .ok_or("invalid SW ray")
        })
        .collect::<Result<Vec<_>, _>>()?;
    let ts = crate::protocol::default_t_values();
    if data.spectra.len() != ts.len() || data.dimension < levels {
        return Err("incomplete QuSpin spectrum".into());
    }
    let mut residuals = vec![Vec::new(); levels];
    for (sample, t) in data.spectra.iter().zip(ts) {
        if sample.t != t.to_string() {
            return Err("QuSpin parameter points do not match".into());
        }
        for spectrum in [&sample.bare, &sample.effective] {
            if spectrum.len() != levels
                || spectrum
                    .iter()
                    .any(|[v, e]| !v.is_finite() || !e.is_finite() || *e < 0.)
                || spectrum.windows(2).any(|w| w[0][0] > w[1][0])
            {
                return Err("invalid ordered QuSpin eigenvalues or residual norms".into());
            }
        }
        for (i, row) in residuals.iter_mut().enumerate() {
            let [a, ea] = sample.bare[i];
            let [b, eb] = sample.effective[i];
            row.push((
                t.to_f64(),
                a - b,
                ea + eb + f64::EPSILON * (a.abs() + b.abs()),
            ));
        }
    }
    Ok(residuals
        .into_iter()
        .enumerate()
        .map(|(i, r)| {
            let mut outcome =
                crate::protocol::judge_residuals(&format!("SW level {i}"), &ray, order, None, r);
            if !model["boson_cutoff"].is_null()
                && !matches!(outcome.status, crate::protocol::RayStatus::Fail)
            {
                outcome.status = crate::protocol::RayStatus::Inconclusive;
                outcome.first_bad_order = None;
                outcome.note = format!(
                    "finite boson cutoff {} without a truncation bound",
                    model["boson_cutoff"]
                );
            }
            outcome
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn boson_sw_fixture(bose_max_occ: Vec<u16>) -> (weyl_sir::FermiSwModel, weyl_sir::EffectiveHamiltonian) {
        let model = weyl_sir::FermiSwModel {
            physical: BTreeMap::new(),
            kind: weyl_sir::SwExpansionKind::SchriefferWolff,
            name: SmolStr::new("boson_test"),
            modes: vec![SmolStr::new("c_0")],
            h0: Vec::new(),
            perturbations: vec![(SmolStr::new("g"), Vec::new())],
            higher: Vec::new(),
            order: 2,
            symmetry: None,
            spin: None,
            bose_modes: vec![SmolStr::new("a_0"), SmolStr::new("a_1")],
            bose_max_occ,
            host: None,
            spins: Vec::new(),
            geometry: Default::default(),
            lattice: None,
            probes: Vec::new(),
            dressed_probes: Vec::new(),
        };
        let effective = weyl_sir::EffectiveHamiltonian {
            name: SmolStr::new("boson_test"),
            vars: vec![SmolStr::new("g")],
            order: 2,
            modes: model.modes.clone(),
            bose_modes: model.bose_modes.clone(),
            spins: Vec::new(),
            terms: Vec::new(),
            transfers: Vec::new(),
            reduced: None,
            dressed: BTreeMap::new(),
            generator_poles: Vec::new(),
            cell: None,
        };
        (model, effective)
    }

    #[test]
    fn export_sw_resolves_boson_cutoffs_consistently_with_sparse_tir() {
        let at = BTreeMap::new();

        // 1. Model cap [2, 2] clamps larger requested cutoff Some(5) to 2.
        let (m_uniform, e_uniform) = boson_sw_fixture(vec![2, 2]);
        let doc = export_sw(
            &m_uniform,
            &e_uniform,
            &at,
            SwSector {
                particles: None,
                levels: 1,
                boson_cutoff: Some(5),
            },
        )
        .unwrap();
        assert_eq!(doc["boson_cutoff"], json!(2));

        // 2. Model cap [2, 2] with boson_cutoff: None resolves to 2.
        let doc_model_only = export_sw(
            &m_uniform,
            &e_uniform,
            &at,
            SwSector {
                particles: None,
                levels: 1,
                boson_cutoff: None,
            },
        )
        .unwrap();
        assert_eq!(doc_model_only["boson_cutoff"], json!(2));

        // 3. Heterogeneous effective caps [2, 3] with Some(5) are rejected cleanly.
        let (m_het, e_het) = boson_sw_fixture(vec![2, 3]);
        let err = export_sw(
            &m_het,
            &e_het,
            &at,
            SwSector {
                particles: None,
                levels: 1,
                boson_cutoff: Some(5),
            },
        )
        .unwrap_err();
        assert!(err.contains("uniform effective boson cutoff"), "{err}");

        // 4. Heterogeneous model caps [2, 3] clamped by Some(2) become uniform [2, 2] and succeed.
        let doc_clamped = export_sw(
            &m_het,
            &e_het,
            &at,
            SwSector {
                particles: None,
                levels: 1,
                boson_cutoff: Some(2),
            },
        )
        .unwrap();
        assert_eq!(doc_clamped["boson_cutoff"], json!(2));

        // 5. Untruncated model with None is rejected consistently with sparse TIR.
        let (m_untrunc, e_untrunc) = boson_sw_fixture(Vec::new());
        let untrunc_err = export_sw(
            &m_untrunc,
            &e_untrunc,
            &at,
            SwSector {
                particles: None,
                levels: 1,
                boson_cutoff: None,
            },
        )
        .unwrap_err();
        assert!(untrunc_err.contains("untruncated"), "{untrunc_err}");
    }
}
