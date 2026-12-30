use weyl_sir::hir;
pub mod cohomology_model;
pub mod gauge_model;
pub mod modular_order;
pub mod steps;
pub mod string_net_model;
pub mod tensor_model;

use hir::{Declarations, GivenIdentity};
use steps::ModelSteps;

/// Composable exact-layer models recognized from surface declarations.
///
/// Any subset of orthogonal exact model families may be populated simultaneously;
/// there is no mutual exclusion across exact model families.
#[derive(Debug, Default, Clone)]
pub struct ExactModels {
    pub gauge: Option<Box<gauge_model::GaugeProgram>>,
    pub string_net: Option<Box<string_net_model::StringNetModel>>,
    pub tensor: Option<Box<tensor_model::TensorModel>>,
    pub cohomology: Option<Box<cohomology_model::CohomologyProgram>>,
}

impl ExactModels {
    pub fn is_empty(&self) -> bool {
        self.gauge.is_none()
            && self.string_net.is_none()
            && self.tensor.is_none()
            && self.cohomology.is_none()
    }

    pub fn has_active(&self) -> bool {
        self.gauge.as_ref().is_some_and(|m| m.active)
            || self.string_net.as_ref().is_some_and(|m| m.active)
            || self.tensor.as_ref().is_some_and(|m| m.active)
            || self.cohomology.as_ref().is_some_and(|m| m.active)
    }
}

/// Read all exact-layer models selected by `input` into a composable [`ExactModels`] bundle.
pub fn read(input: &Declarations, steps: &mut ModelSteps) -> ExactModels {
    let mut out = ExactModels::default();
    if tensor_model::selected(input) {
        out.tensor = Some(Box::new(tensor_model::recognise(input, steps)));
    }
    if cohomology_model::selected(input) {
        out.cohomology = Some(Box::new(cohomology_model::analyze(input, steps)));
    }
    if string_net_model::selected(input) {
        out.string_net = Some(Box::new(string_net_model::recognise(input, steps)));
    }
    // When cohomology already owns a fixed-group `gauge G in ...` surface form,
    // only also elaborate the lattice gauge model if explicit gauge DOF or a
    // parameterized finite group is declared.
    let has_explicit_gauge_dof = input.givens().any(|(g, _)| {
        matches!(
            g.identity,
            GivenIdentity::EdgeBasis { .. }
                | GivenIdentity::Qudit { .. }
                | GivenIdentity::FiniteGroup { instance: None }
        )
    });
    if (out.cohomology.is_none() || has_explicit_gauge_dof)
        && let Some(groups) = gauge_model::selected(input)
    {
        out.gauge = Some(Box::new(gauge_model::elaborate(input, groups, steps)));
    }
    out
}
