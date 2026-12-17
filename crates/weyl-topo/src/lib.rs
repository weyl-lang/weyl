//! Finite groups, the quantum double $D(G)$ with its anyon data and Lagrangian algebras,
//! and fusion categories given by `N`, `F`, `R` symbols (with multiplicities), including
//! those of `Rep(G)` and of the non-abelian $D(G)$.

pub mod anyon;
pub mod boundary;
pub mod character;
pub mod cohomology;
pub mod double;
pub mod double_fusion;
pub mod fusion;
pub mod gauge;
pub mod group;
pub mod irrep;
mod linalg;
mod modular;
pub mod twisted_double;
pub use twisted_double::TwistedQuantumDouble;
pub mod matrix_unit;
pub mod peps;
pub mod tensor;
pub use peps::{GInjectivePeps, PullingThroughDefect, StringNetPeps, check_mpo_pulls_through};
pub mod lu;
pub use lu::{LuCircuit, LuCircuitSummary, LuGate, LuLayer, PhaseInvariant, check_lu_inequivalent};
pub use tensor::{ExactTensor, Leg, LegRole, TensorMismatch};
pub mod point_group;
pub mod qudit;
pub mod ribbon;
pub mod spt;
pub mod stabilizer;
pub mod string_net;
pub use spt::SptModel;

pub use anyon::{AbelianDouble, AnyonId, AnyonSubgroup, AnyonTheory, FusionResult, RootOfUnity};
pub use boundary::{
    BoundaryCorrespondence, BoundaryMatch, RibbonBoundaryOrbit, boundary_correspondence,
    ribbon_boundary_orbits,
};
pub use character::CharacterTable;
pub use cohomology::{
    Cocycle, GroupCohomology, NCocycle, SecondCohomology, trivializes_on_subgroup,
};
pub use double::{DoubleAnyon, LagrangianAlgebra, QuantumDouble};
pub use fusion::FusionData;
pub use gauge::GaugeLattice;
pub use group::FinGroup;
pub use irrep::MatrixIrrep;
pub use matrix_unit::{LocalSpaceOp, MatrixUnitOp};
pub use point_group::{Mat3, PointGroup};
pub use qudit::{GroupQuditOp, QuditOp};
pub use ribbon::{Inconsistency, RibbonElement, RibbonProduct};
pub use stabilizer::{
    DeltaQRule, HamiltonianTerm, PauliDecomp, StabilizerRelation, StabilizerState,
    StabilizerTableau, apply_decomp,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_group_axioms_and_direct_product() {
        let z2 = FinGroup::cyclic(2);
        assert!(z2.validate());
        assert!(z2.is_abelian());
        assert_eq!(z2.order, 2);

        let z2_x_z2 = FinGroup::direct_product(&z2, &z2);
        assert!(z2_x_z2.validate());
        assert!(z2_x_z2.is_abelian());
        assert_eq!(z2_x_z2.order, 4);
        assert_eq!(z2_x_z2.exponent(), 2);
        // Klein four-group has 5 subgroups: {0}, three Z2 subgroups, and full group
        assert_eq!(z2_x_z2.subgroups().len(), 5);
    }

    #[test]
    fn d_z2_spins_braiding_and_lagrangian_subgroups() {
        let dz2 = AbelianDouble::z2();
        assert_eq!(dz2.anyons().len(), 4);

        let id = dz2.anyon_by_name("1").unwrap();
        let e = dz2.anyon_by_name("e").unwrap();
        let m = dz2.anyon_by_name("m").unwrap();
        let f = dz2.anyon_by_name("f").unwrap();

        // Topological spins: θ = (1, 1, 1, -1)
        assert_eq!(dz2.spin(id), RootOfUnity::one());
        assert_eq!(dz2.spin(e), RootOfUnity::one());
        assert_eq!(dz2.spin(m), RootOfUnity::one());
        assert_eq!(dz2.spin(f), RootOfUnity::minus_one());

        // Fusion rules: e × m = f, e × e = 1, m × m = 1, f × f = 1
        assert_eq!(dz2.fuse_abelian(e, m), f);
        assert_eq!(dz2.fuse_abelian(e, e), id);
        assert_eq!(dz2.fuse_abelian(m, m), id);
        assert_eq!(dz2.fuse_abelian(f, f), id);

        // Mutual braiding matrix M(a, b)
        assert_eq!(dz2.mutual(e, m), RootOfUnity::minus_one());
        assert_eq!(dz2.mutual(m, e), RootOfUnity::minus_one());
        assert_eq!(dz2.mutual(e, f), RootOfUnity::minus_one());
        assert_eq!(dz2.mutual(m, f), RootOfUnity::minus_one());
        assert_eq!(dz2.mutual(e, e), RootOfUnity::one());
        assert_eq!(dz2.mutual(m, m), RootOfUnity::one());
        assert_eq!(dz2.mutual(f, f), RootOfUnity::one());

        // Lagrangian subgroups: exactly {1, e} and {1, m}
        let lags = dz2.lagrangians();
        assert_eq!(lags.len(), 2);
        assert!(lags.contains(&AnyonSubgroup::new(vec![id, e])));
        assert!(lags.contains(&AnyonSubgroup::new(vec![id, m])));

        // {1, f} is NOT Lagrangian (θ(f) = -1) -> E0360
        let bad = AnyonSubgroup::new(vec![id, f]);
        let err = dz2
            .verify_lagrangian(&bad, weyl_syntax::Span::dummy())
            .unwrap_err();
        assert_eq!(err.code, weyl_syntax::DiagCode::E0360);
    }

    #[test]
    fn d_z2_x_z2_has_six_lagrangian_subgroups() {
        // Known benchmark: D(Z2 × Z2) has 6 Lagrangian subgroups!
        let g = FinGroup::direct_product(&FinGroup::cyclic(2), &FinGroup::cyclic(2));
        let d = AbelianDouble::from_group(g);
        assert_eq!(d.anyons().len(), 16);
        assert_eq!(d.lagrangians().len(), 6);
    }
}
