//! Topological-order data over the finite groups of `weyl-group`: the quantum double
//! $D(G)$ and its twisted forms with their anyon data and Lagrangian algebras, fusion
//! categories given by `N`, `F`, `R` symbols (with multiplicities), group cohomology,
//! lattice gauge models, string nets and tensor networks.

pub mod boundary;
pub mod cohomology;
pub mod condensation;
pub mod double;
pub mod double_fusion;
pub mod fusion;
pub mod gauge;
pub mod irrep;
pub mod lift;
mod linalg;
pub mod modular;
pub mod twisted_double;
pub use twisted_double::TwistedQuantumDouble;
pub mod matrix_unit;
pub mod peps;
pub mod tensor;
pub use peps::{GInjectivePeps, PullingThroughDefect, StringNetPeps, check_mpo_pulls_through};
pub mod lu;
pub use lu::{LuCircuit, LuCircuitSummary, LuGate, LuLayer, PhaseInvariant, check_lu_inequivalent};
pub use tensor::{ExactTensor, Leg, LegRole, TensorMismatch};
pub mod ribbon;
pub mod spt;
pub mod string_net;
pub use spt::SptModel;

pub use boundary::{
    BoundaryCorrespondence, BoundaryMatch, RibbonBoundaryOrbit, boundary_correspondence,
    ribbon_boundary_orbits,
};
pub use cohomology::{
    Cocycle, GroupCohomology, NCocycle, SecondCohomology, trivializes_on_subgroup,
};
pub use double::{DoubleAnyon, LagrangianAlgebra, QuantumDouble};
pub use fusion::FusionData;
pub use gauge::GaugeLattice;
pub use irrep::MatrixIrrep;
pub use matrix_unit::{LocalSpaceOp, MatrixUnitOp};
pub use ribbon::{RibbonElement, RibbonProduct};

pub mod solve;
