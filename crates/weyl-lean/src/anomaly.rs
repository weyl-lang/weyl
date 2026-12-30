//! Kernel verification of a pullback in normalized group cohomology.
//! Coordinates refer to the supplied generators. Nontriviality is witnessed
//! independently of the Smith reduction by pairing with an integral cycle.

use crate::lean::{LeanProject, decide};
use crate::modular::twist_table;
use std::fmt::Write;
use weyl_topo::{GroupCohomology, NCocycle};

pub(crate) fn representative(
    coh: &GroupCohomology,
    coords: &[u32],
    table: &str,
    source: &mut String,
    names: &mut Vec<String>,
) -> Result<NCocycle, String> {
    if coords.len() != coh.invariants().len() {
        return Err(format!("wrong number of coordinates for {table}"));
    }
    let rep = coh.cocycle(coords);
    let chain = coh.separating_cycle(&rep)?;
    let gens = (0..coords.len())
        .map(|i| coh.generator(i).map(|g| twist_table(coh.group(), &g)))
        .collect::<Result<Vec<_>, _>>()?
        .join(",");
    let t = twist_table(coh.group(), &rep);
    writeln!(source, "def {table} := {t}").unwrap();
    decide(
        source,
        names,
        format!("{table}Class"),
        &format!(
            "({table}.represents {} {coords:?} [{gens}] {chain:?})",
            rep.degree
        ),
    );
    Ok(rep)
}

/// Verify the IR and UV class representatives, the homomorphism, the
/// pointwise pullback and a coboundary relating it to the UV representative.
pub fn check(
    uv: &GroupCohomology,
    ir: &GroupCohomology,
    hom: &[u32],
    ir_class: &[u32],
    uv_class: &[u32],
    pulled: &NCocycle,
) -> Result<(), String> {
    let mut source = format!(
        "import Std\n{}\n{}\nopen ModularCheck\nset_option maxHeartbeats 8000000\nset_option maxRecDepth 8192\n",
        include_str!("../../../lean/TwistCheck.lean"),
        include_str!("../../../lean/AnomalyCheck.lean"),
    );
    let mut names = vec![];
    let omega = representative(ir, ir_class, "irAnomaly", &mut source, &mut names)?;
    let eta = representative(uv, uv_class, "uvAnomaly", &mut source, &mut names)?;
    if omega.degree != eta.degree || omega.degree != pulled.degree {
        return Err("anomaly degree mismatch".into());
    }
    let p = uv
        .equivalence_witness(pulled, &eta)?
        .ok_or("no coboundary witness for the claimed pullback")?;
    decide(
        &mut source,
        &mut names,
        "anomalyPullback".into(),
        &format!(
            "(irAnomaly.pullback uvAnomaly {} {} {} #{hom:?})",
            twist_table(uv.group(), pulled),
            twist_table(uv.group(), &p),
            omega.degree
        ),
    );
    source.push_str("def anomalyLaws := ModularCheck.Twist.pullback_sound anomalyPullback\n#print axioms anomalyLaws\n");
    names.push("anomalyLaws".into());
    LeanProject::discover().certify(&source, &names)
}
