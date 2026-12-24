use weyl_sir::hir;
pub mod cohomology_model;
pub mod gauge_model;
pub mod modular_order;
pub mod steps;
pub mod string_net_model;
pub mod tensor_model;

use hir::Declarations;
use steps::ModelSteps;
use weyl_syntax::{DiagCode, Diagnostic};

pub enum Model {
    Hamiltonian,
    Gauge(Box<gauge_model::GaugeProgram>),
    StringNet(Box<string_net_model::StringNetModel>),
    Tensor(Box<tensor_model::TensorModel>),
    Cohomology(Box<cohomology_model::CohomologyProgram>),
}
pub fn read(input: &Declarations, steps: &mut ModelSteps) -> Result<Model, Diagnostic> {
    match (
        tensor_model::selected(input),
        cohomology_model::selected(input),
        string_net_model::selected(input),
    ) {
        (true, false, false) => Ok(Model::Tensor(Box::new(tensor_model::recognise(
            input, steps,
        )))),
        (false, true, false) => Ok(Model::Cohomology(Box::new(cohomology_model::analyze(
            input, steps,
        )))),
        (false, false, true) => Ok(Model::StringNet(Box::new(string_net_model::recognise(
            input, steps,
        )))),
        (false, false, false) => Ok(match gauge_model::selected(input) {
            Some(groups) => Model::Gauge(Box::new(gauge_model::elaborate(input, groups, steps))),
            None => Model::Hamiltonian,
        }),
        _ => Err(Diagnostic::error(
            DiagCode::E0002,
            "the declarations select multiple exact models",
        )
        .with_primary_label(
            input.statements().next().unwrap().1,
            "separate tensor, cohomology and string-net models",
        )),
    }
}
