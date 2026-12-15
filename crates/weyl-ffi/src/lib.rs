//! The thin interoperability layer.
//!
//! Three ways across the language boundary, each as narrow as it can be:
//!
//! * **out, by the C ABI** ([`capi`], `include/weyl.h`, the `cdylib`): compiled
//!   numerical kernels behind an opaque handle, for C, Fortran or anything with a C FFI;
//! * **out, to Python** ([`python`], feature `python`): the same kernels as the `weyl`
//!   module, for TeNPy scripts and downstream analysis;
//! * **in** ([`dense`]): dense symmetric eigensolvers as a second implementation for
//!   checks: Eigen through `cxx` (feature `eigen`; C++ exceptions become `Err`) and
//!   LAPACK through `lax` (feature `lapack`), next to a
//!   reference Jacobi solver written here; ARPACK's Lanczos for the lowest eigenpairs
//!   of large sparse operators ([`arpack`], feature `arpack`) and ITensor's DMRG
//!   through `cxx` ([`itensor`], feature `itensor`);
//! * **to files and other codes**: HDF5 ([`hdf5`], feature `hdf5`) and generated
//!   TeNPy / ITensors.jl DMRG scripts ([`mps`]).
//!
//! No core crate depends on this one. Everything that passes through it is a `f64`:
//! foreign libraries serve as numerical back ends and as independent checks, and what
//! they return is never an exact value of the compiler.

pub use weyl_neural_rt as neural;
use weyl_tir::{Precision, TirKernel};

#[cfg(feature = "arpack")]
pub mod arpack;
pub mod capi;
pub mod dense;
#[cfg(feature = "eigen")]
pub mod eigen;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "hdf5")]
pub mod hdf5;
#[cfg(feature = "itensor")]
pub mod itensor;
#[cfg(feature = "lapack")]
pub mod lapack;
pub mod mps;
#[cfg(feature = "native")]
pub mod native;
#[cfg(feature = "python")]
pub mod python;
pub mod quantum;
pub mod sdp;

/// What can go wrong at the boundary.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum FfiError {
    #[error("not the JSON of a kernel or of a list of kernels: {0}")]
    Json(String),
    #[error("there is no kernel {index}; there are {len}")]
    Index { index: usize, len: usize },
    #[error("the kernel is a {found}, not a {expected}")]
    Kind {
        expected: &'static str,
        found: &'static str,
    },
    #[error("expected {expected} numbers, got {found}")]
    Length { expected: usize, found: usize },
    #[error(
        "the kernel asks for double-double precision; this interface computes in double precision only"
    )]
    Precision,
    #[error(
        "the matrix is not symmetric: entries ({row}, {col}) and ({col}, {row}) differ by {difference:e}"
    )]
    NotSymmetric {
        row: usize,
        col: usize,
        difference: f64,
    },
    #[error("{backend}: {message}")]
    Backend {
        backend: &'static str,
        message: String,
    },
}

/// Compiled kernels, as `weylc dump-ir --emit tir-json` writes them.
#[derive(Debug, Clone, PartialEq)]
pub struct Kernels(Vec<TirKernel>);

pub(crate) fn kind(kernel: &TirKernel) -> &'static str {
    match kernel {
        TirKernel::Tensor(_) => "tensor program",
        TirKernel::AffineMap(_) => "affine map",
        TirKernel::MatVec { .. } => "matvec kernel",
        TirKernel::SeriesTable { .. } => "series",
        TirKernel::MultiSeriesTable { .. } | TirKernel::OperatorSeries { .. } => {
            "multivariate series"
        }
    }
}

impl Kernels {
    pub fn new(kernels: Vec<TirKernel>) -> Self {
        Self(kernels)
    }

    /// From the JSON of one kernel or of an array of kernels.
    pub fn from_json(text: &str) -> Result<Self, FfiError> {
        match serde_json::from_str::<Vec<TirKernel>>(text) {
            Ok(list) => Ok(Self(list)),
            Err(as_list) => serde_json::from_str::<TirKernel>(text)
                .map(|one| Self(vec![one]))
                .map_err(|_| FfiError::Json(as_list.to_string())),
        }
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(&self.0).expect("kernels serialize")
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn get(&self, index: usize) -> Result<&TirKernel, FfiError> {
        self.0.get(index).ok_or(FfiError::Index {
            index,
            len: self.0.len(),
        })
    }

    /// The dimension of a matvec kernel, the number of coefficients of a series, the
    /// number of variables of a multivariate series.
    pub fn size(&self, index: usize) -> Result<usize, FfiError> {
        Ok(match self.get(index)? {
            TirKernel::Tensor(program) => {
                program.output_len().map_err(|message| FfiError::Backend {
                    backend: "TIR",
                    message,
                })?
            }
            TirKernel::AffineMap(map) => map.outputs.len(),
            TirKernel::MatVec { basis, .. } => basis.dim(),
            TirKernel::SeriesTable { coeffs, .. } => coeffs.len(),
            TirKernel::MultiSeriesTable { vars, .. } | TirKernel::OperatorSeries { vars, .. } => {
                vars.len()
            }
        })
    }

    /// What the kernel is, with the error grade the compiler attached to it.
    pub fn describe(&self, index: usize) -> Result<String, FfiError> {
        Ok(match self.get(index)? {
            TirKernel::Tensor(program) => format!(
                "tensor {}: {} inputs, {} contractions",
                program.name,
                program.inputs.len(),
                program.steps.len()
            ),
            TirKernel::AffineMap(map) => format!(
                "affine map {} ({} inputs, {} outputs, error {})",
                map.name,
                map.inputs.len(),
                map.outputs.len(),
                map.err
            ),
            TirKernel::MatVec {
                basis,
                terms,
                precision,
            } => {
                format!(
                    "matvec on {} ({} states), {} Pauli terms, {precision:?}",
                    basis.label,
                    basis.dim(),
                    terms.len()
                )
            }
            TirKernel::SeriesTable { var, coeffs, err } => format!(
                "series in {var}, {} coefficients, error {err:?}",
                coeffs.len()
            ),
            TirKernel::OperatorSeries {
                operator,
                vars,
                terms,
                err,
            } => format!(
                "operator coefficient {}.{} (vars={}, terms={}, err={err})",
                operator.source,
                operator.label,
                vars.join(","),
                terms.len()
            ),
            TirKernel::MultiSeriesTable { vars, terms, err } => format!(
                "series in {}, {} terms, error {err:?}",
                vars.join(", "),
                terms.len()
            ),
        })
    }

    /// A univariate series at `x`.
    pub fn eval(&self, index: usize, x: f64) -> Result<f64, FfiError> {
        let kernel = self.get(index)?;
        if !matches!(kernel, TirKernel::SeriesTable { .. }) {
            return Err(FfiError::Kind {
                expected: "series",
                found: kind(kernel),
            });
        }
        self.eval_at(index, &[x])
    }

    /// A multivariate series at a point.
    pub fn eval_at(&self, index: usize, point: &[f64]) -> Result<f64, FfiError> {
        let kernel = self.get(index)?;
        let expected = match kernel {
            TirKernel::MultiSeriesTable { vars, .. } | TirKernel::OperatorSeries { vars, .. } => {
                vars.len()
            }
            TirKernel::SeriesTable { .. } => 1,
            other => {
                return Err(FfiError::Kind {
                    expected: "multivariate series",
                    found: kind(other),
                });
            }
        };
        if point.len() != expected {
            return Err(FfiError::Length {
                expected,
                found: point.len(),
            });
        }
        kernel
            .validate_numerical_shape()
            .map_err(|message| FfiError::Backend {
                backend: "TIR",
                message,
            })?;
        match kernel {
            TirKernel::SeriesTable { .. } => kernel.eval_series_f64(point[0]),
            _ => kernel.eval_multi_series_f64(point),
        }
        .ok_or_else(|| FfiError::Backend {
            backend: "TIR",
            message: "non-finite series input or result".into(),
        })
    }

    /// `H · input` for a matvec kernel.
    pub fn apply(&self, index: usize, input: &[f64]) -> Result<Vec<f64>, FfiError> {
        let kernel = self.get(index)?;
        if let TirKernel::Tensor(program) = kernel {
            let expected = program.input_len().map_err(|message| FfiError::Backend {
                backend: "TIR",
                message,
            })?;
            if input.len() != expected {
                return Err(FfiError::Length {
                    expected,
                    found: input.len(),
                });
            }
            return program
                .evaluate(input)
                .map_err(|message| FfiError::Backend {
                    backend: "TIR",
                    message,
                });
        }
        if let TirKernel::AffineMap(map) = kernel {
            if input.len() != map.inputs.len() {
                return Err(FfiError::Length {
                    expected: map.inputs.len(),
                    found: input.len(),
                });
            }
            return map.evaluate(input).map_err(|message| FfiError::Backend {
                backend: "TIR",
                message,
            });
        }
        let TirKernel::MatVec {
            basis, precision, ..
        } = kernel
        else {
            return Err(FfiError::Kind {
                expected: "matvec kernel",
                found: kind(kernel),
            });
        };
        if *precision != Precision::F64 {
            return Err(FfiError::Precision);
        }
        if input.len() != basis.dim() {
            return Err(FfiError::Length {
                expected: basis.dim(),
                found: input.len(),
            });
        }
        kernel.apply_matvec_f64(input).ok_or(FfiError::Kind {
            expected: "real matvec kernel",
            found: "kernel with a complex action",
        })
    }
}
