//! Bind the candidate modular data to the construction witnesses, independently
//! of modularity. In particular, relabelling just S and T preserves modularity
//! but must fail the character/trace equations at the original indices.

use super::{Checks, ModularCategory, Witnesses, twist_table};
use std::fmt::Write;
use weyl_topo::condensation::{GroupBoundaryName, ModularOrigin, VerifiedLagrangian};

/// Only the finite table and its categorical witnesses are read by Lean.
/// Reject inconsistent annotations before using those witnesses in a report.
pub(super) fn check_metadata(
    category: &ModularCategory,
    algebra: &VerifiedLagrangian,
) -> Result<(), String> {
    let b = &algebra.boundary;
    if algebra.quantum_dim != category.total_dim
        || b.algebra_multiplicities != algebra.multiplicities
    {
        return Err("inconsistent algebra dimension or boundary vacuum column".into());
    }
    if b.branching_complete
        && (b.simple_objects.len() != b.simple_dims.len()
            || b.simple_objects.iter().any(|s| s.trim().is_empty())
            || b.simple_objects
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != b.simple_objects.len()
            || b.non_invertible != b.simple_dims.iter().any(|d| !d.is_one()))
    {
        return Err("inconsistent boundary table shape, labels or invertibility".into());
    }
    if let ModularOrigin::Chiral(data) = &category.origin
        && b.branching_complete
        && b.simple_objects != data.names
    {
        return Err("diagonal boundary labels disagree with the chiral input".into());
    }
    Ok(())
}

/// A claimed transport also uses the labels of boundaries which were not
/// requested independently. Check those names against the inducing pairs.
pub(super) fn registered(
    category: &ModularCategory,
    claims: &[&super::ModularClaim],
) -> Result<Vec<GroupBoundaryName>, String> {
    use super::ModularClaim;
    let transport = claims
        .iter()
        .any(|c| matches!(c, ModularClaim::Symmetry(_)));
    if !transport
        && !claims
            .iter()
            .any(|c| matches!(c, ModularClaim::Lagrangian(_)))
    {
        return Ok(Vec::new());
    }
    let entries = category.group_boundary_names()?;
    if transport
        && category
            .lagrangians
            .iter()
            .any(|a| !entries.iter().any(|r| r.matches(a)))
    {
        return Err("symmetry refers to an unregistered group boundary".into());
    }
    Ok(entries)
}

pub(super) fn branching_goals(
    category: &ModularCategory,
    algebra: &VerifiedLagrangian,
    i: usize,
) -> Vec<String> {
    let mut goals = Vec::new();
    if matches!(category.origin, ModularOrigin::Double(_))
        && algebra
            .subgroup_witness
            .as_ref()
            .is_some_and(|(h, _)| h.len() == 1)
    {
        goals.push(format!("boundary{i}.electric table groupData"));
    }
    if let Some(witness) = &algebra.realization {
        let images = witness
            .images
            .iter()
            .map(|(a, row)| format!("({a}, #{row:?})"))
            .collect::<Vec<_>>()
            .join(",");
        goals.push(format!(
            "boundary{i}.realizes {:?} [{images}]",
            witness.labels
        ));
    }
    goals
}

pub(super) fn append(
    category: &ModularCategory,
    witnesses: &Witnesses,
    source: &mut String,
    checks: &mut Checks,
) -> Result<(), String> {
    let n = category.n;
    let rank = category.dims.len();
    match &category.origin {
        ModularOrigin::Chiral(data) => {
            source.push_str(include_str!("../../../../lean/ChiralCheck.lean"));
            if data.n != n {
                return Err("chiral data in a different cyclotomic field".into());
            }
            source.push_str(&super::chiral::table(category, data)?);
            checks.witness("chiralValid".into(), "chiral.valid table");
            for i in 0..rank {
                checks.witness(
                    format!("productRow{i}"),
                    &format!("chiral.productRow table {i}"),
                );
            }
        }
        ModularOrigin::Double(d) => {
            group(
                rank,
                &witnesses.double_characters()?.flat(&d.group),
                None,
                source,
                checks,
            );
        }
        ModularOrigin::Twisted(d) => {
            group(
                rank,
                &witnesses.double_characters()?.flat(&d.group),
                Some(twist_table(&d.group, &d.omega)),
                source,
                checks,
            );
        }
    }
    Ok(())
}

/// Bind the submitted S, T and dimensions to the group and its character
/// table for both the exact model and SymTFT entry points.
pub(super) fn group(
    rank: usize,
    characters: &str,
    twist: Option<String>,
    source: &mut String,
    checks: &mut Checks,
) {
    source.push_str(include_str!("../../../../lean/TwistCheck.lean"));
    source.push_str(include_str!("../../../../lean/ProvenanceCheck.lean"));
    source.push_str(characters);
    let untwisted =
        "⟨groupData.inv.size, groupData.prod, 1, Array.replicate (groupData.inv.size ^ 3) 0⟩";
    writeln!(
        source,
        "def twist : Twist := {}",
        twist.as_deref().unwrap_or(untwisted)
    )
    .unwrap();
    if twist.is_some() {
        checks.witness("twistClosed".into(), "twist.valid");
        checks
            .consequences
            .push(("twistPentagon".into(), "twist.pentagon twistClosed".into()));
        checks.witness(
            "twistValid".into(),
            "(twist.prod == groupData.prod && twist.n == groupData.inv.size && table.n % twist.den == 0)",
        );
    }
    checks.witness("doubleValid".into(), "groupData.valid table");
    for i in 0..rank {
        checks.witness(
            format!("character{i}"),
            &format!("groupData.character table twist {i}"),
        );
        checks.witness(
            format!("doubleTrace{i}"),
            &format!("groupData.doubleTrace table {i}"),
        );
    }
}

/// `absorbs` includes the modular boundary test. In an untwisted double also
/// bind the multiplicities to their inducing pair (H, ψ), checking ψ on H's
/// actual multiplication table before taking its commutator phase.
pub(super) fn boundary_goals(
    category: &ModularCategory,
    algebra: &VerifiedLagrangian,
) -> Result<Vec<String>, String> {
    let v = &algebra.multiplicities;
    if !matches!(category.origin, ModularOrigin::Double(_)) {
        return Ok(vec![format!("table.boundary #{v:?}")]);
    }
    let (k, psi) = algebra
        .subgroup_witness
        .as_ref()
        .ok_or("missing D(G) subgroup and cocycle")?;
    let den = psi.den;
    let values = &psi.values;
    Ok(vec![
        format!(
            "({} == (#{k:?} : Array Nat).size && twist.trivializes #{k:?} {den} #{values:?})",
            psi.order
        ),
        format!("groupData.absorbs table #{k:?} #{v:?} {den} #{values:?}"),
    ])
}
