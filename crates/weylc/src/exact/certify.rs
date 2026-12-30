use super::{ExactProgram, ExactResults};
use weyl_group::FinGroup;
use weyl_syntax::{DiagCode, Diagnostic};

fn check_boundaries(name: &str) -> Result<(), String> {
    let group = FinGroup::named(name).ok_or_else(|| format!("unknown group {name}"))?;
    let theory = weyl_models::modular_order::DoubleTopoTheory::new(group).map_err(|d| d.message)?;
    weyl_lean::modular::check_subgroups(theory.inner(), |k| theory.boundary_multiplicities(k))
}

const CERTIFY_BUDGET_MSG: &str = "session budget deadline exceeded before exact certification";

pub(super) fn run(
    program: &ExactProgram,
    deadline: Option<std::time::Instant>,
    report: &mut ExactResults,
) {
    if let Some(string_net) = &program.string_net {
        if super::deadline_exceeded(deadline) {
            report.budget_exceeded.push((
                format!("string_net:{}", string_net.model_name),
                CERTIFY_BUDGET_MSG.into(),
            ));
            return;
        }
        let before = report.diagnostics.len();
        if let Some(data) = &string_net.category
            && let Err(e) = weyl_lean::fusion::coherence(data)
        {
            report.diagnostics.push(Diagnostic::error(
                DiagCode::E0370,
                format!("fusion coherence: {e}"),
            ));
        }
        if super::deadline_exceeded(deadline) {
            report.budget_exceeded.push((
                format!("string_net:{}", string_net.model_name),
                CERTIFY_BUDGET_MSG.into(),
            ));
            return;
        }
        if let Err(e) = string_net.contractions.verify() {
            report.diagnostics.push(Diagnostic::error(
                DiagCode::E0371,
                format!("string-net contractions: {e}"),
            ));
        }
        report.checked_string_net = !report.diagnostics[before..]
            .iter()
            .any(Diagnostic::is_error);
    }
    if let Some(tensor) = &program.tensor {
        if super::deadline_exceeded(deadline) {
            report
                .budget_exceeded
                .push(("tensor".into(), CERTIFY_BUDGET_MSG.into()));
            return;
        }
        let before = report.diagnostics.len();
        for data in &tensor.categories {
            if super::deadline_exceeded(deadline) {
                report
                    .budget_exceeded
                    .push(("tensor.coherence".into(), CERTIFY_BUDGET_MSG.into()));
                return;
            }
            if let Err(e) = weyl_lean::fusion::coherence(data) {
                report.diagnostics.push(Diagnostic::error(
                    DiagCode::E0370,
                    format!("fusion coherence: {e}"),
                ));
            }
        }
        if super::deadline_exceeded(deadline) {
            report
                .budget_exceeded
                .push(("tensor.contractions".into(), CERTIFY_BUDGET_MSG.into()));
            return;
        }
        if let Err(e) = tensor.contractions.verify() {
            report.diagnostics.push(Diagnostic::error(
                DiagCode::E0373,
                format!("tensor contractions: {e}"),
            ));
        }
        if super::deadline_exceeded(deadline) {
            report
                .budget_exceeded
                .push(("tensor.obligations".into(), CERTIFY_BUDGET_MSG.into()));
            return;
        }
        if let Err(e) = tensor.obligations.verify() {
            report.diagnostics.push(Diagnostic::error(
                DiagCode::E0373,
                format!("tensor invariants: {e}"),
            ));
        }
        report.checked_tensor = !report.diagnostics[before..]
            .iter()
            .any(Diagnostic::is_error);
    }
    if let Some(cohomology) = &program.cohomology {
        for (name, model) in &cohomology.gauged_models {
            if super::deadline_exceeded(deadline) {
                report.budget_exceeded.push((
                    format!("cohomology.fusion:{name}"),
                    CERTIFY_BUDGET_MSG.into(),
                ));
                return;
            }
            if let Err(e) = weyl_lean::fusion::coherence(&model.category) {
                report.diagnostics.push(Diagnostic::error(
                    DiagCode::E0370,
                    format!("fusion coherence: {e}"),
                ));
            }
        }
        if !cohomology.cocycles.is_empty() || !cohomology.witnesses.is_empty() {
            if super::deadline_exceeded(deadline) {
                report
                    .budget_exceeded
                    .push(("cohomology.cocycles".into(), CERTIFY_BUDGET_MSG.into()));
                return;
            }
            if let Err(e) = weyl_lean::modular::cohomology(
                cohomology.cocycles.values(),
                &cohomology.witnesses,
            ) {
                report
                    .diagnostics
                    .push(Diagnostic::error(DiagCode::E0350, e));
            } else {
                report.checked_cohomology_cocycles = true;
            }
        }
        if !cohomology.spts.is_empty() || !cohomology.edge_actions.is_empty() {
            if super::deadline_exceeded(deadline) {
                report
                    .budget_exceeded
                    .push(("cohomology.symmetry".into(), CERTIFY_BUDGET_MSG.into()));
                return;
            }
            let mut symmetry = weyl_lean::fusion::Contractions::default();
            for model in cohomology.spts.values() {
                symmetry.spt(model);
            }
            for (group, family) in cohomology.edge_actions.values() {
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
        } else {
            report.checked_symmetry = true;
        }
        if !cohomology.torus_equations.is_empty() {
            let before = report.diagnostics.len();
            for (&n, equations) in &cohomology.torus_equations {
                if super::deadline_exceeded(deadline) {
                    report.budget_exceeded.push((
                        format!("cohomology.torus:{n}"),
                        CERTIFY_BUDGET_MSG.into(),
                    ));
                    return;
                }
                if let Err(e) = weyl_lean::fusion::verify(equations, n) {
                    report.diagnostics.push(Diagnostic::error(
                        DiagCode::E0371,
                        format!("twisted string-net contractions: {e}"),
                    ));
                }
            }
            report.checked_cohomology_torus = !report.diagnostics[before..]
                .iter()
                .any(Diagnostic::is_error);
        }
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
                        .map(|a| {
                            (a.multiplicities.clone(), (a.subgroup.as_slice(), &a.phases))
                        })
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
        for (name, order) in &cohomology.orders {
            if super::deadline_exceeded(deadline) {
                report.budget_exceeded.push((
                    format!("cohomology.order:{name}"),
                    CERTIFY_BUDGET_MSG.into(),
                ));
                return;
            }
            let actions = cohomology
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
    }
    if let Some(gauge) = &program.gauge {
        if !gauge.claims.is_empty() {
            if super::deadline_exceeded(deadline) {
                report
                    .budget_exceeded
                    .push(("gauge.claims".into(), CERTIFY_BUDGET_MSG.into()));
                return;
            }
            match super::gauge::check(gauge) {
                Ok(check) => report.checked_gauge = Some(check),
                Err(e) => report.diagnostics.push(Diagnostic::error(
                    DiagCode::E0372,
                    format!("lattice gauge claims: {e}"),
                )),
            }
        }
        if let Some((_, claim)) = gauge
            .claims
            .iter()
            .find(|(c, _)| matches!(c, crate::gauge_model::Claim::Condenses { .. }))
        {
            for name in &gauge.instances {
                if super::deadline_exceeded(deadline) {
                    report.budget_exceeded.push((
                        format!("gauge.boundaries:{name}"),
                        CERTIFY_BUDGET_MSG.into(),
                    ));
                    return;
                }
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
}
