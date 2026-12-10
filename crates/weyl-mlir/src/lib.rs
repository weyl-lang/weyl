//! MLIR backend for verified TIR kernels.
//!
//! The MLIR data model with a printer of the generic operation syntax ([`ir`]), a parser
//! of that syntax ([`parse`]), a structural verifier ([`verify`]), a reference
//! interpreter ([`interp`]) and the lowering of TIR kernels ([`lower`]) need no LLVM
//! installation. Ahead-of-time compilation ([`aot`]) runs an installed toolchain
//! (`mlir-opt`, `mlir-translate`, `clang`) as external processes.

pub mod aot;
pub mod artifact;
#[cfg(feature = "melior")]
pub mod inprocess;
pub mod interp;
pub mod ir;
pub mod lower;
pub mod parse;
pub mod verify;

mod tensor;
