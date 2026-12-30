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
    let (rep, _) = representative_with_chain(coh, coords, table, source, names)?;
    Ok(rep)
}

fn representative_with_chain(
    coh: &GroupCohomology,
    coords: &[u32],
    table: &str,
    source: &mut String,
    names: &mut Vec<String>,
) -> Result<(NCocycle, Option<String>), String> {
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
    let chain_lit = format!("{chain:?}");
    decide(
        source,
        names,
        format!("{table}Class"),
        &format!(
            "({table}.represents {} {coords:?} [{gens}] {chain_lit})",
            rep.degree
        ),
    );
    let detecting = (coords.iter().any(|&c| c != 0) && !chain.is_empty() && rep.degree > 0)
        .then_some(chain_lit);
    Ok((rep, detecting))
}

fn emit_bridge_group(table: &str, source: &mut String, names: &mut Vec<String>) {
    decide(
        source,
        names,
        format!("{table}GroupValid"),
        &format!("WeylLib.AnomalyBridge.groupCheck {table}.n {table}.prod"),
    );
}

fn emit_bridge_obstruction(
    table: &str,
    degree: usize,
    chain_lit: &str,
    source: &mut String,
    names: &mut Vec<String>,
) {
    let k = degree - 1;
    let group_thm = format!("{table}GroupValid");
    let detects_thm = format!("{table}DetectsValid");
    let not_cob_thm = format!("{table}NotCoboundary");
    decide(
        source,
        names,
        detects_thm.clone(),
        &format!(
            "WeylLib.AnomalyBridge.detectsCheck {table}.n {table}.prod {table}.den {table}.values {degree} {chain_lit}"
        ),
    );
    writeln!(
        source,
        "theorem {not_cob_thm} :\n  ¬ WeylLib.AnomalyBridge.IsNormalizedCoboundary\n    (G := (WeylLib.AnomalyBridge.groupTable_of_bool {table}.n {table}.prod {group_thm}).Carrier)\n    (WeylLib.AnomalyBridge.ofIntTable {table}.den\n      (fun w : Fin ({k} + 1) → (WeylLib.AnomalyBridge.groupTable_of_bool {table}.n {table}.prod {group_thm}).Carrier =>\n        (({table}.values[WeylLib.AnomalyBridge.wordIdx {table}.n w]! : ℕ) : ℤ))) :=\n  WeylLib.AnomalyBridge.detects_implies_not_coboundary {group_thm} (by decide : 0 < {table}.den) {detects_thm}\n#print axioms {not_cob_thm}"
    )
    .unwrap();
    names.push(not_cob_thm);
}

fn emit_bridge_pullback(
    degree: usize,
    hom: &[u32],
    source: &mut String,
    names: &mut Vec<String>,
) {
    let k = degree - 1;
    decide(
        source,
        names,
        "anomalyPullbackCheck".into(),
        &format!(
            "WeylLib.AnomalyBridge.pullbackCheck irAnomaly.n irAnomaly.prod irAnomaly.den irAnomaly.values uvAnomaly.n uvAnomaly.prod uvAnomaly.den uvAnomaly.values anomalyCoboundary.den anomalyCoboundary.values {degree} #{hom:?}"
        ),
    );
    writeln!(
        source,
        "theorem anomalyPullbackBridge :\n  WeylLib.AnomalyBridge.Cohomologous\n    (G := (WeylLib.AnomalyBridge.groupTable_of_bool uvAnomaly.n uvAnomaly.prod uvAnomalyGroupValid).Carrier)\n    (WeylLib.AnomalyBridge.pullback\n      (WeylLib.AnomalyBridge.homOfBool uvAnomalyGroupValid irAnomalyGroupValid (WeylLib.AnomalyBridge.pullbackCheck_hom anomalyPullbackCheck))\n      (WeylLib.AnomalyBridge.ofIntTable irAnomaly.den\n        (fun w : Fin ({k} + 1) → (WeylLib.AnomalyBridge.groupTable_of_bool irAnomaly.n irAnomaly.prod irAnomalyGroupValid).Carrier =>\n          ((irAnomaly.values[WeylLib.AnomalyBridge.wordIdx irAnomaly.n w]! : ℕ) : ℤ))))\n    (WeylLib.AnomalyBridge.ofIntTable uvAnomaly.den\n      (fun w : Fin ({k} + 1) → (WeylLib.AnomalyBridge.groupTable_of_bool uvAnomaly.n uvAnomaly.prod uvAnomalyGroupValid).Carrier =>\n        ((uvAnomaly.values[WeylLib.AnomalyBridge.wordIdx uvAnomaly.n w]! : ℕ) : ℤ))) :=\n  WeylLib.AnomalyBridge.pullback_implies_cohomologous irAnomalyGroupValid uvAnomalyGroupValid anomalyPullbackCheck\n#print axioms anomalyPullbackBridge"
    )
    .unwrap();
    names.push("anomalyPullbackBridge".into());
}

fn check_source(
    uv: &GroupCohomology,
    ir: &GroupCohomology,
    hom: &[u32],
    ir_class: &[u32],
    uv_class: &[u32],
    pulled: &NCocycle,
) -> Result<(String, Vec<String>), String> {
    let mut body = format!(
        "{}\n{}\nopen ModularCheck\nset_option maxHeartbeats 8000000\nset_option maxRecDepth 8192\n",
        include_str!("../../../lean/TwistCheck.lean"),
        include_str!("../../../lean/AnomalyCheck.lean"),
    );
    let mut names = vec![];
    let (omega, ir_chain) =
        representative_with_chain(ir, ir_class, "irAnomaly", &mut body, &mut names)?;
    let (eta, uv_chain) =
        representative_with_chain(uv, uv_class, "uvAnomaly", &mut body, &mut names)?;
    if omega.degree != eta.degree || omega.degree != pulled.degree {
        return Err("anomaly degree mismatch".into());
    }
    if omega.degree == 0 {
        return Err("anomaly degree must be positive".into());
    }
    emit_bridge_group("irAnomaly", &mut body, &mut names);
    emit_bridge_group("uvAnomaly", &mut body, &mut names);
    if let Some(chain_lit) = &ir_chain {
        emit_bridge_obstruction("irAnomaly", omega.degree, chain_lit, &mut body, &mut names);
    }
    if let Some(chain_lit) = &uv_chain {
        emit_bridge_obstruction("uvAnomaly", eta.degree, chain_lit, &mut body, &mut names);
    }
    let p = uv
        .equivalence_witness(pulled, &eta)?
        .ok_or("no coboundary witness for the claimed pullback")?;
    writeln!(
        body,
        "def anomalyCoboundary := {}",
        twist_table(uv.group(), &p)
    )
    .unwrap();
    decide(
        &mut body,
        &mut names,
        "anomalyPullback".into(),
        &format!(
            "(irAnomaly.pullback uvAnomaly {} anomalyCoboundary {} #{hom:?})",
            twist_table(uv.group(), pulled),
            omega.degree
        ),
    );
    body.push_str("def anomalyLaws := ModularCheck.Twist.pullback_sound anomalyPullback\n#print axioms anomalyLaws\n");
    names.push("anomalyLaws".into());
    emit_bridge_pullback(omega.degree, hom, &mut body, &mut names);
    Ok((format!("import Std\nimport WeylLib.AnomalyBridge\n{body}"), names))
}

/// Verify the IR and UV class representatives, the homomorphism, the
/// pointwise pullback and a coboundary relating it to the UV representative.
/// When a nontrivial class is detected, also certifies `¬ IsNormalizedCoboundary`
/// over `ℚ / ℤ` via `WeylLib.AnomalyBridge.detects_implies_not_coboundary`.
pub fn check(
    uv: &GroupCohomology,
    ir: &GroupCohomology,
    hom: &[u32],
    ir_class: &[u32],
    uv_class: &[u32],
    pulled: &NCocycle,
) -> Result<(), String> {
    let (source, names) = check_source(uv, ir, hom, ir_class, uv_class, pulled)?;
    LeanProject::discover().certify(&source, &names)
}

#[cfg(test)]
mod tests {
    use super::check_source;
    use crate::lean::forbidden_word;
    use weyl_group::FinGroup;
    use weyl_topo::GroupCohomology;

    #[test]
    fn nontrivial_anomaly_certificate_emits_mathlib_not_coboundary_obstruction() {
        let z2 = FinGroup::cyclic(2);
        let ir = GroupCohomology::compute(&z2, 3).unwrap();
        let w = ir.generator(0).unwrap();
        let (source, names) = check_source(&ir, &ir, &[0, 1], &[1], &[1], &w).unwrap();
        assert!(source.contains("import WeylLib.AnomalyBridge"));
        assert!(source.contains("WeylLib.AnomalyBridge.detects_implies_not_coboundary"));
        assert_eq!(forbidden_word(&source), None);
        for expected in [
            "irAnomalyClass",
            "uvAnomalyClass",
            "irAnomalyGroupValid",
            "irAnomalyDetectsValid",
            "irAnomalyNotCoboundary",
            "uvAnomalyGroupValid",
            "uvAnomalyDetectsValid",
            "uvAnomalyNotCoboundary",
            "anomalyPullback",
            "anomalyLaws",
            "anomalyPullbackCheck",
            "anomalyPullbackBridge",
        ] {
            assert!(
                names.iter().any(|n| n == expected),
                "missing audited theorem {expected}"
            );
            assert!(
                source.contains(&format!("#print axioms {expected}")),
                "missing axiom audit for {expected}"
            );
        }
    }
}
