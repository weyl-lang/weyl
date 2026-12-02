//! The `weyl` Python module: compiled kernels for Python
//! scripts. Install from the repository with `python -m pip install .`.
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

use crate::dense::{backends, cross_check, dense_matrix, solver};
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

/// Native code loaded from a Weyl shared artifact and its generated metadata.
#[pyclass(frozen)]
struct NativeKernels(crate::native::NativeKernels);

/// A neural committee with an immutable confidence policy and optional reference.
#[pyclass(frozen)]
struct NeuralRuntime(weyl_neural_rt::Runtime);

fn python_json(py: Python<'_>, value: &impl serde::Serialize) -> PyResult<Py<PyAny>> {
    let text =
        serde_json::to_string(value).map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(PyModule::import(py, "json")?
        .call_method1("loads", (text,))?
        .unbind())
}

#[pymethods]
impl NeuralRuntime {
    #[staticmethod]
    fn from_json(text: &str) -> PyResult<Self> {
        weyl_neural_rt::Runtime::from_json(text)
            .map(Self)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn evaluate(
        &self,
        py: Python<'_>,
        species: Vec<usize>,
        positions: Vec<[f64; 3]>,
    ) -> PyResult<Py<PyAny>> {
        let configuration = weyl_neural_rt::Configuration::new(species, positions)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let result = py
            .detach(|| self.0.evaluate(&configuration))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        python_json(py, &result)
    }

    /// Batch input is a JSON array; output retains each accepted evaluation or rejection.
    fn evaluate_batch_json(&self, py: Python<'_>, configurations: &str) -> PyResult<Py<PyAny>> {
        let configurations: Vec<weyl_neural_rt::Configuration> =
            serde_json::from_str(configurations)
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let result = py.detach(|| self.0.evaluate_batch(&configurations));
        python_json(py, &result)
    }
}

#[pymethods]
impl NativeKernels {
    /// Evaluate the objective and full PSD blocks, including numerical spectra.
    #[pyo3(signature = (index, input, backend="jacobi"))]
    fn sdp(
        &self,
        py: Python<'_>,
        index: usize,
        input: Vec<f64>,
        backend: &str,
    ) -> PyResult<Py<PyAny>> {
        let result = py
            .detach(|| self.0.sdp(index, &input, backend))
            .map_err(raise)?;
        python_json(py, &result)
    }

    /// Load trusted executable code produced by `weylc compile`.
    #[staticmethod]
    fn load(binary: &str, metadata: &str) -> PyResult<Self> {
        // Loading a native extension is an explicit Python operation, just like import.
        unsafe { crate::native::NativeKernels::load(binary.as_ref(), metadata.as_ref()) }
            .map(Self)
            .map_err(raise)
    }
    fn __len__(&self) -> usize {
        self.0.len()
    }
    fn describe(&self, index: usize) -> PyResult<String> {
        self.0.describe(index).map_err(raise)
    }
    fn call(&self, index: usize, input: Vec<f64>) -> PyResult<Vec<f64>> {
        self.0.call(index, &input).map_err(raise)
    }
    #[pyo3(signature = (index, backend="jacobi"))]
    fn spectrum(&self, index: usize, backend: &str) -> PyResult<Vec<f64>> {
        self.0.spectrum(index, backend).map_err(raise)
    }
}

#[pymethods]
impl Kernels {
    /// Evaluate the objective and full PSD blocks, including numerical spectra.
    #[pyo3(signature = (index, input, backend="jacobi"))]
    fn sdp(
        &self,
        py: Python<'_>,
        index: usize,
        input: Vec<f64>,
        backend: &str,
    ) -> PyResult<Py<PyAny>> {
        let result = py
            .detach(|| self.0.sdp(index, &input, backend))
            .map_err(raise)?;
        python_json(py, &result)
    }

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

    /// The eigenvalues of a matvec kernel by the named solver (its key such as
    /// `"jacobi"`, or a full name from `weyl.backends()`), the built-in one by default.
    #[pyo3(signature = (index, backend=None))]
    fn spectrum(&self, index: usize, backend: Option<&str>) -> PyResult<Vec<f64>> {
        let (n, a) = dense_matrix(&self.0, index).map_err(raise)?;
        let chosen = match backend {
            None => backends().swap_remove(0),
            Some(name) => solver(name).map_err(|e| PyValueError::new_err(e.to_string()))?,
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
    module.add_class::<NativeKernels>()?;
    module.add_class::<NeuralRuntime>()?;
    module.add_function(wrap_pyfunction!(backend_names, module)?)?;
    module.add("ABI_VERSION", crate::capi::WEYL_ABI_VERSION)?;
    Ok(())
}
