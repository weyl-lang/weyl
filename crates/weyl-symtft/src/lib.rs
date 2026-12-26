//! The authority on symmetry topological field theory for Core Weyl.
//!
//! Core declares *that* a theory sits on a bulk or a fusion category and *that* a transform
//! condenses an algebra or acts by a duality. This crate computes what those declarations
//! stand for from the exact data of `weyl-topo` and answers with typed results:
//!
//! - [`bulk`]: every condensation and duality gets a [`weyl_core::TransformVerdict`], which
//!   the rewrite engine carries out without judging it again;
//! - [`carrier`]: [`FusionCarrier`] is the `normalize(fusion)` carrier and decides equations
//!   between MPO loops and between string diagrams;
//! - [`category`]: the one place a [`weyl_types::FusionCat`] becomes fusion data, a string
//!   net or its closed MPO loops;
//! - [`anomaly`]: pullback of 't Hooft anomaly classes along group homomorphisms.

pub mod anomaly;
pub mod bulk;
pub mod carrier;
pub mod category;
mod diagram;
mod mpo;

pub use bulk::{ModularInstance, SymTftAnalysis, SymTftFindings, analyze_core_module};
pub use carrier::{CARRIERS, FusionCarrier, prove_exact_equiv, verify_fusion_theories};
pub use category::{fusion_data, mpo_loops, string_net};
pub use diagram::resolve_fusion_wires;
pub use mpo::{CachedMpoCarrier, carrier_of as mpo_carrier, coeff_to_cyclotomic, mpo_category};
