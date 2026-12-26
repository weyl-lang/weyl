use super::{ExactProgram, ExactResults};
use weyl_group::FinGroup;
use weyl_syntax::{DiagCode, Diagnostic};

fn check_boundaries(name: &str) -> Result<(), String> {
    let group = FinGroup::named(name).ok_or_else(|| format!("unknown group {name}"))?;
    let theory = weyl_models::modular_order::DoubleTopoTheory::new(group).map_err(|d| d.message)?;
    weyl_lean::modular::check_subgroups(theory.inner(), |k| theory.boundary_multiplicities(k))
}

pub(super) fn run(program: &ExactProgram, report: &mut ExactResults) {
    for data in program
        .string_net
        .category
        .iter()
        .chain(&program.tensor.categories)
        .chain(
            program
                .cohomology
                .gauged_models
                .values()
                .map(|m| &m.category),
        )
    {
        if let Err(e) = weyl_lean::fusion::coherence(data) {
            report.diagnostics.push(Diagnostic::error(
                DiagCode::E0370,
                format!("fusion coherence: {e}"),
            ));
        }
    }
    if let Err(e) = weyl_lean::modular::cohomology(
        program.cohomology.cocycles.values(),
        &program.cohomology.witnesses,
    ) {
        report
            .diagnostics
            .push(Diagnostic::error(DiagCode::E0350, e));
    }
    let mut symmetry = weyl_lean::fusion::Contractions::default();
    for model in program.cohomology.spts.values() {
        symmetry.spt(model);
    }
    for (group, family) in program.cohomology.edge_actions.values() {
        symmetry.group_action(group, family);
    }
    if let Err(e) = symmetry.verify() {
        report.diagnostics.push(Diagnostic::error(
            DiagCode::E0372,
            format!("SPT contractions: {e}"),
        ));
    } else {
        report.checked_symmetry = true;
    }
    for (&n, equations) in &program.cohomology.torus_equations {
        if let Err(e) = weyl_lean::fusion::verify(equations, n) {
            report.diagnostics.push(Diagnostic::error(
                DiagCode::E0371,
                format!("twisted string-net contractions: {e}"),
            ));
        }
    }
    if let Err(e) = program.string_net.contractions.verify() {
        report.diagnostics.push(Diagnostic::error(
            DiagCode::E0371,
            format!("string-net contractions: {e}"),
        ));
    }
    if let Err(e) = program.tensor.contractions.verify() {
        report.diagnostics.push(Diagnostic::error(
            DiagCode::E0373,
            format!("tensor contractions: {e}"),
        ));
    }
    if let Err(e) = program.tensor.obligations.verify() {
        report.diagnostics.push(Diagnostic::error(
            DiagCode::E0373,
            format!("tensor invariants: {e}"),
        ));
    }
    report.checked_tensor =
        program.tensor.active && !report.diagnostics.iter().any(Diagnostic::is_error);
    fn check_order(
        order: &weyl_models::modular_order::ModularOrder,
        actions: &[&weyl_models::cohomology_model::BoundaryAction],
    ) -> Result<(), String> {
        use weyl_models::modular_order::ModularOrder;
        match order {
            ModularOrder::Double(d) => weyl_lean::modular::check_double(d.inner()),
            ModularOrder::Twisted(d) => {
                let (vectors, actions): (Vec<_>, Vec<_>) = actions
                    .iter()
                    .map(|a| (a.multiplicities.clone(), (a.subgroup.as_slice(), &a.phases)))
                    .unzip();
                weyl_lean::modular::check_twisted(d, &vectors, &actions)
            }
            ModularOrder::Abelian(t) => weyl_lean::modular::metric_group(t, None),
            ModularOrder::Product { left, right, rank } => {
                if left.rank().checked_mul(right.rank()) != Some(*rank) {
                    return Err("invalid Deligne product rank".into());
                }
                check_order(left, &[])?;
                check_order(right, &[])
            }
        }
    }
    for (name, order) in &program.cohomology.orders {
        let actions = program
            .cohomology
            .boundary_actions
            .iter()
            .filter(|a| a.bulk == *name)
            .collect::<Vec<_>>();
        match check_order(order, &actions) {
            Ok(()) => report.checked_modular.push(name.clone()),
            Err(e) => report.diagnostics.push(Diagnostic::error(
                DiagCode::E0372,
                format!("modular and fusion data of {name}: {e}"),
            )),
        }
    }
    if !program.gauge.claims.is_empty() {
        match super::gauge::check(&program.gauge) {
            Ok(check) => report.checked_gauge = Some(check),
            Err(e) => report.diagnostics.push(Diagnostic::error(
                DiagCode::E0372,
                format!("lattice gauge claims: {e}"),
            )),
        }
    }
    if let Some((_, claim)) = program
        .gauge
        .claims
        .iter()
        .find(|(c, _)| matches!(c, crate::gauge_model::Claim::Condenses { .. }))
    {
        for name in &program.gauge.instances {
            match check_boundaries(name) {
                Ok(()) => report.checked_boundaries.push(name.clone()),
                Err(e) => report.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0372,
                        format!("boundary invariants on {name}: {e}"),
                    )
                    .with_primary_label(claim.span, "here"),
                ),
            }
        }
    }
}
