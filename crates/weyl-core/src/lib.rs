//! Minimal unified core calculus (`Core Weyl`) for categorical, algebraic, and physical
//! derivations.
//!
//! All surface syntax (ASCII core and Unicode mathematical sugar) desugars into [`CoreModule`].
//! A single authoritative type/grade checker ([`check`]) and carrier evaluation interface
//! ([`eval::CarrierEval`]) govern objects, morphisms, presentations ([`CoreTheory`]),
//! programmable rewrite rules ([`CoreRule`]), graded transformations ([`CoreTransform`]),
//! derivation pipelines ([`CoreDerive`]), and exact-to-physical realizations ([`CoreRealize`]).

pub mod canonical_carrier;
pub mod check;
pub mod eval;
pub mod format;
pub mod ir;

pub use canonical_carrier::CanonicalAlgebraCarrier;

pub use check::{
    CheckError, ExactEquivProver, Judgment, TypeEnv, beta_reduce, check_module,
    check_module_with_host, check_realization, check_realization_with_prover, check_term,
    check_theory,
};
pub use eval::{
    CarrierEval, DerivationTrace, HostCarriers, LeanCheck, MonoidalLinearCarrier, TraceStep,
    apply_realization, apply_realization_in_theory, find_carrier,
};
pub use format::{FormatStyle, format_obj, format_rule, format_term, format_theory};
pub use ir::*;
