//! The `weyl` Python module: compiled kernels for Python
//! scripts. Built as part of the `cdylib` with the feature `python`; copy or link
//! `libweyl_ffi.so` as `weyl.so` (or use maturin) to import it.
//!
//! ```python
//! import weyl
//! ks = weyl.Kernels.from_json(open("kernels.json").read())
//! ks.describe(0); ks.eval(0, 0.1); ks.apply(1, vector); ks.spectrum(1, "eigen")
//! ```
//!
//! Everything returned is a Python float computed in double precision: numerical data,
//! not an exact result of the compiler.

use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;

use crate::dense::{backends, cross_check, dense_matrix};
use crate::{FfiError, Kernels as Inner};

fn raise(error: FfiError) -> PyErr {
    match error {
        FfiError::Index { .. } => PyIndexError::new_err(error.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}

/// A list of compiled kernels.
#[pyclass(frozen)]
struct Kernels(Inner);

#[pymethods]
impl Kernels {
    /// Parse the output of `weylc dump-ir --emit tir-json`.
    #[staticmethod]
    fn from_json(text: &str) -> PyResult<Self> {
        Inner::from_json(text).map(Self).map_err(raise)
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    /// The dimension of a matvec kernel, the number of coefficients of a series, the
    /// number of variables of a multivariate series.
    fn size(&self, index: usize) -> PyResult<usize> {
        self.0.size(index).map_err(raise)
    }

    /// What the kernel is, with the error grade the compiler attached to it.
    fn describe(&self, index: usize) -> PyResult<String> {
        self.0.describe(index).map_err(raise)
    }

    /// A univariate series at `x`.
    fn eval(&self, index: usize, x: f64) -> PyResult<f64> {
        self.0.eval(index, x).map_err(raise)
    }

    /// A multivariate series at a point.
    fn eval_at(&self, index: usize, point: Vec<f64>) -> PyResult<f64> {
        self.0.eval_at(index, &point).map_err(raise)
    }

    /// `H · vector` for a matvec kernel.
    fn apply(&self, index: usize, vector: Vec<f64>) -> PyResult<Vec<f64>> {
        self.0.apply(index, &vector).map_err(raise)
    }

    /// The dense matrix of a matvec kernel as a list of rows.
    fn matrix(&self, index: usize) -> PyResult<Vec<Vec<f64>>> {
        let (n, a) = dense_matrix(&self.0, index).map_err(raise)?;
        Ok(a.chunks(n.max(1)).take(n).map(<[f64]>::to_vec).collect())
    }

    /// The eigenvalues of a matvec kernel by the named solver (see `weyl.backends()`),
    /// the built-in one by default.
    #[pyo3(signature = (index, backend=None))]
    fn spectrum(&self, index: usize, backend: Option<&str>) -> PyResult<Vec<f64>> {
        let (n, a) = dense_matrix(&self.0, index).map_err(raise)?;
        let all = backends();
        let chosen = match backend {
            None => &all[0],
            Some(name) => all
                .iter()
                .find(|b| b.name().starts_with(name))
                .ok_or_else(|| {
                    PyValueError::new_err(format!("no solver `{name}` in this build"))
                })?,
        };
        chosen.eigenvalues(n, &a).map_err(raise)
    }

    /// The largest disagreement between the spectra computed by the compiled solvers.
    fn cross_check(&self, index: usize) -> PyResult<f64> {
        cross_check(&self.0, index)
            .map(|(_, worst)| worst)
            .map_err(raise)
    }
}

/// The names of the dense eigensolvers compiled into this build.
#[pyfunction(name = "backends")]
fn backend_names() -> Vec<&'static str> {
    backends().iter().map(|b| b.name()).collect()
}

#[pymodule]
fn weyl(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Kernels>()?;
    module.add_function(wrap_pyfunction!(backend_names, module)?)?;
    module.add("ABI_VERSION", crate::capi::WEYL_ABI_VERSION)?;
    Ok(())
}
