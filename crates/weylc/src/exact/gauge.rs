//! Certificates for claims about finite-group lattice matrices.
//!
//! Rust selects a possible library theorem. Its conclusion must unify with the
//! matrices translated from the submitted definitions, including all references.

use crate::gauge_model::{Binder, CellKind, Claim, DefSup, Expr, GaugeProgram, Property};
use std::fmt::Write;
use weyl_core::LeanCheck;

const GROUP: &str = "{G : Type} [Group G] [Fintype G] [DecidableEq G]";
const LATTICE: &str = "{V E P : Type} [Fintype E] [DecidableEq E] (Λ : Gauge.Lattice V E P)";
const SUBGROUP: &str = "(K : Subgroup G) [DecidablePred (· ∈ K)]";

fn action(program: &GaugeProgram, target: usize) -> Option<String> {
    let d = &program.defs[target];
    let (c, CellKind::Vertex) = d.cell.as_ref()? else {
        return None;
    };
    let DefSup::Param(x) = &d.sup else {
        return None;
    };
    let mut groups = vec![];
    program.subgroups_in(&d.body, &mut groups);
    if !groups.is_empty() {
        return None;
    }
    program.claim_matrix(&d.body, c, Some(x)).ok()
}

fn projector(program: &GaugeProgram, target: usize, property: Property) -> Option<String> {
    let d = &program.defs[target];
    let (c, kind) = d.cell.as_ref()?;
    let mut groups = vec![];
    program.subgroups_in(&d.body, &mut groups);
    if groups.len() > 1 || matches!(d.sup, DefSup::Param(_)) {
        return None;
    }
    let matrix = program.claim_matrix(&d.body, c, None).ok()?;
    let (cell, lemma) = match (kind, &d.body) {
        (CellKind::Vertex, Expr::Mul(_)) if groups.is_empty() => (
            "(c : V) (hv : Λ.SimpleAt c)",
            "Gauge.bulk_projector (G := G) Λ hv",
        ),
        (CellKind::Vertex, Expr::Mul(_)) => (
            "(c : V) (hv : Λ.SimpleAt c)",
            "Gauge.average_projector Λ K hv",
        ),
        (CellKind::Plaquette, Expr::Holonomy(_)) => {
            ("(c : P)", "Gauge.face_projector (G := G) Λ c")
        }
        (CellKind::Edge, Expr::Sum { .. }) if !groups.is_empty() => {
            ("(c : E)", "Gauge.edge_projector K c")
        }
        _ => return None,
    };
    let subgroup = if groups.is_empty() { "" } else { SUBGROUP };
    let binder = format!("{GROUP} {LATTICE} {subgroup} {cell}");
    match property {
        Property::Projector => Some(format!("{binder} : Gauge.Projector ({matrix}) := {lemma}")),
        Property::Hermitian => Some(format!(
            "{binder} : ({matrix})ᴴ = ({matrix}) := ({lemma}).1"
        )),
        Property::Unitary => None,
    }
}

/// Keep the four families separate. In particular a cancellation in H cannot
/// hide a noncommuting term or change the sign of a cylinder constraint.
fn families(program: &GaugeProgram, target: usize) -> Option<(String, String)> {
    let h = &program.defs[target].body;
    let mut groups = vec![];
    program.subgroups_in(h, &mut groups);
    let [k] = groups.as_slice() else { return None };
    let Expr::Add(terms) = h else { return None };
    let mut slots: [Option<String>; 4] = Default::default();
    for (minus, term) in terms {
        if !minus {
            return None;
        }
        let Expr::Sum { binders, body } = term else {
            return None;
        };
        let [Binder::Cell { var, on_boundary }] = binders.as_slice() else {
            return None;
        };
        let i = match (program.cell_kind(var, body)?, on_boundary) {
            (CellKind::Vertex, Some(false)) => 0,
            (CellKind::Plaquette, None) => 1,
            (CellKind::Vertex, Some(true)) => 2,
            (CellKind::Edge, Some(true)) => 3,
            _ => return None,
        };
        let m = program.claim_matrix(body, var, None).ok()?;
        if slots[i].replace(format!("fun c => {m}")).is_some() {
            return None;
        }
    }
    let fields = slots.into_iter().collect::<Option<Vec<_>>>()?.join(",\n  ");
    Some((
        k.clone(),
        format!(
            "def submitted{target} {GROUP} {LATTICE} {SUBGROUP} : Gauge.Families V E P G :=\n  ⟨{fields}⟩\n"
        ),
    ))
}

fn statement(
    program: &GaugeProgram,
    claim: &Claim,
    defs: &mut std::collections::BTreeMap<usize, String>,
) -> Option<String> {
    match *claim {
        Claim::Property {
            target,
            property: Property::Unitary,
        } => {
            let m = action(program, target)?;
            Some(format!(
                "{GROUP} {LATTICE} (c : V) (hv : Λ.SimpleAt c) (g : G) : Gauge.Unitary ({m}) := Gauge.vertex_unitary Λ hv g"
            ))
        }
        Claim::Property { target, property } => projector(program, target, property),
        Claim::Representation { target } => {
            let m = action(program, target)?;
            Some(format!(
                "{GROUP} {LATTICE} (c : V) (hv : Λ.SimpleAt c) : Gauge.Representation (fun g : G => {m}) := Gauge.vertex_representation (G := G) Λ hv"
            ))
        }
        Claim::TermsCommute { hamiltonian }
        | Claim::Condenses { hamiltonian, .. }
        | Claim::CylinderDimension { hamiltonian } => {
            let (k, definition) = families(program, hamiltonian)?;
            let model = format!("submitted{hamiltonian}");
            let bind = format!("{GROUP} {LATTICE} {SUBGROUP} (wf : Λ.WellFormed)");
            let statement = match claim {
                Claim::TermsCommute { .. } => format!(
                    "{bind} [DecidablePred (· ∈ Λ.bdyV)]
    (bd : ∀ v l, v ∉ Λ.bdyV → l ∈ Λ.bdyE → Λ.Away v l) :
    ({model} Λ K).Commuting Λ := Gauge.commuting Λ K wf bd"
                ),
                Claim::Condenses {
                    subgroup, family, ..
                } if *subgroup == k => {
                    let m = action(program, family.or_else(|| program.boundary_action())?)?;
                    format!(
                        "{bind} : ({model} Λ K).Condenses Λ (fun c g => {m}) (Gauge.boundaryData K).A := Gauge.condenses Λ K wf"
                    )
                }
                Claim::CylinderDimension { .. } if program.names.subgroups.first() == Some(&k) => {
                    format!(
                        "{GROUP} {SUBGROUP} (L : Subgroup G) [DecidablePred (· ∈ L)] :
    Gauge.Cylinder.dimGround ({model} Gauge.Cylinder.lattice K) ({model} Gauge.Cylinder.lattice L) =
      ∑ i, (Gauge.boundaryData K).A.multiplicity i * (Gauge.boundaryData L).A.multiplicity i :=
    Gauge.Cylinder.dimension K L"
                    )
                }
                _ => return None,
            };
            defs.insert(hamiltonian, definition);
            Some(statement)
        }
    }
}

/// Emit the same self-contained certificate for verification and model export.
/// The proposed report is conditional on kernel acceptance of every named theorem.
pub(crate) fn certificate(program: &GaugeProgram) -> (String, Vec<String>, LeanCheck) {
    let mut result = LeanCheck {
        proved: vec![],
        open: vec![],
    };
    let mut defs = std::collections::BTreeMap::new();
    let mut body = String::new();
    let mut names = Vec::new();
    for (i, (claim, report)) in program.claims.iter().enumerate() {
        if report.failure.is_none()
            && let Some(stmt) = statement(program, claim, &mut defs)
        {
            writeln!(body, "theorem claim{i} {stmt}\n#print axioms claim{i}").unwrap();
            names.push(format!("GaugeProof.claim{i}"));
            result.proved.push(report.text.clone());
        } else {
            result.open.push(report.text.clone());
        }
    }
    if names.is_empty() {
        return (String::new(), names, result);
    }
    let mut source = String::from(
        "import WeylLib.GaugeCylinder\nopen WeylLib Matrix\nnamespace GaugeProof\nnoncomputable section\nset_option maxHeartbeats 1200000\n",
    );
    source.extend(defs.values().map(String::as_str));
    source.push_str(&body);
    source.push_str("end\nend GaugeProof\n");
    (source, names, result)
}

pub(super) fn check(program: &GaugeProgram) -> Result<LeanCheck, String> {
    let (source, names, result) = certificate(program);
    if !names.is_empty() {
        weyl_lean::lean::LeanProject::discover().certify(&source, &names)?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn submitted_gauge_matrices_are_checked() {
        let checked = crate::CompileSession::from_source(
            "double.weyl",
            include_str!("../../../../examples/quantum_double_boundary.weyl"),
        )
        .check();
        let mut gauge = checked.exact.gauge().cloned().unwrap();
        let mut defs = std::collections::BTreeMap::new();
        for (claim, _) in &gauge.claims {
            assert!(statement(&gauge, claim, &mut defs).is_some(), "{claim:?}");
        }
        if weyl_lean::lean::LeanProject::discover()
            .unavailable()
            .is_some()
        {
            return;
        }
        let result = check(&gauge).unwrap();
        assert!(result.open.is_empty(), "{result:?}");
        assert_eq!(result.proved.len(), 9);

        // Do not trust the successful instance reports after an operator changes.
        let program = std::sync::Arc::make_mut(&mut gauge.0);
        let family = program.boundary_action().unwrap();
        program.defs[family].body = Expr::Num(0);
        program
            .claims
            .retain(|(c, _)| matches!(c, Claim::Representation { .. }));
        assert!(check(&gauge).is_err());
    }
}
