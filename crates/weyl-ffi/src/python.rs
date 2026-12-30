//! The `weyl` Python module: compiled kernels for Python
//! scripts. Install from the repository with `python -m pip install .`.
//!
//! ```python
//! import weyl
//! ks = weyl.Kernels.from_json(open("kernels.json").read())
//! ks.describe(0); ks.eval(0, 0.1); ks.apply(1, vector); ks.spectrum(1, "eigen")
//! ```
//!
//! Vectors cross as NumPy `float64` arrays without copies: an aligned C-contiguous
//! `float64` argument is read in place, and anything else array-like (a list, an `int`
//! array, a strided or unaligned view) is first converted by NumPy into a fresh aligned
//! array. Every returned vector or matrix is a NumPy array that takes over the buffer
//! Rust computed it in.
//!
//! Reading a caller's array in place is a zero-copy contract: for the
//! duration of the call the caller must ensure that no other thread writes an input
//! array, through that object or any other view
//! of the same buffer. Holding the GIL does not provide this — NumPy operations in
//! other threads may run with the GIL released, outside NumPy's borrow tracking.
//! Such kernels still run holding the GIL; every other kernel, including one whose
//! input was converted into storage nothing else references, runs with the GIL
//! released.
//!
//! Everything returned is computed in double precision: numerical data, not an exact
//! result of the compiler.

use numpy::npyffi::{NPY_ARRAY_CARRAY_RO, NPY_ARRAY_FORCECAST};
use numpy::{
    Element, IntoPyArray, PY_ARRAY_API, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1,
};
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

/// Any array-like of numbers, as an aligned C-contiguous `float64` array, and whether
/// that array is storage the conversion just created and nothing else references.
struct Vector<'py> {
    array: PyReadonlyArray1<'py, f64>,
    exclusive: bool,
}

impl<'a, 'py> FromPyObject<'a, 'py> for Vector<'py> {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let py = ob.py();
        // NumPy returns `ob` itself when it already is an aligned C-contiguous `float64`
        // array, and otherwise a converted copy; no Rust view is formed before alignment
        // is guaranteed. Any other dimension than one is a `TypeError` of the cast.
        let converted = unsafe {
            let ptr = PY_ARRAY_API.PyArray_FromAny(
                py,
                ob.as_ptr(),
                f64::get_dtype(py).into_ptr().cast(),
                0,
                0,
                NPY_ARRAY_FORCECAST | NPY_ARRAY_CARRAY_RO,
                std::ptr::null_mut(),
            );
            Bound::from_owned_ptr_or_err(py, ptr)?
        };
        let array = converted.cast_into::<PyArray1<f64>>()?;
        // A new array that owns its data and is referenced only here: no Python object
        // can reach its storage, so it may be read without the GIL.
        let exclusive = array.as_ptr() != ob.as_ptr()
            && unsafe { pyo3::ffi::Py_REFCNT(array.as_ptr()) } == 1
            && array
                .getattr("flags")?
                .getattr("owndata")?
                .extract::<bool>()?;
        let array = array
            .try_readonly()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self { array, exclusive })
    }
}

impl Vector<'_> {
    fn slice(&self) -> &[f64] {
        self.array
            .as_slice()
            .expect("NumPy returned an aligned C-contiguous array")
    }
}

/// `f` on the elements of a vector argument. A caller's array is read in place holding
/// the GIL, under the zero-copy contract of the module documentation; a converted copy
/// that nothing else references is read with the GIL released.
fn with_elements<R: Send>(
    py: Python<'_>,
    vector: &Vector<'_>,
    f: impl FnOnce(&[f64]) -> R + Send,
) -> R {
    let slice = vector.slice();
    if vector.exclusive {
        py.detach(|| f(slice))
    } else {
        f(slice)
    }
}

fn array(py: Python<'_>, values: Vec<f64>) -> Bound<'_, PyArray1<f64>> {
    values.into_pyarray(py)
}

fn python_json(py: Python<'_>, value: &impl serde::Serialize) -> PyResult<Py<PyAny>> {
    let text =
        serde_json::to_string(value).map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(PyModule::import(py, "json")?
        .call_method1("loads", (text,))?
        .unbind())
}

#[pymethods]
impl Kernels {
    /// Evaluate the objective and full PSD blocks, including numerical spectra.
    #[pyo3(signature = (index, input, backend="jacobi"))]
    fn sdp(
        &self,
        py: Python<'_>,
        index: usize,
        input: Vector<'_>,
        backend: &str,
    ) -> PyResult<Py<PyAny>> {
        let result =
            with_elements(py, &input, |input| self.0.sdp(index, input, backend)).map_err(raise)?;
        python_json(py, &result)
    }

    /// Solve an SDP kernel with the built-in interior-point method; the solution as
    /// a dictionary.
    #[pyo3(signature = (index, tolerance=1e-8, max_iterations=200))]
    fn solve_sdp(
        &self,
        py: Python<'_>,
        index: usize,
        tolerance: f64,
        max_iterations: usize,
    ) -> PyResult<Py<PyAny>> {
        let options = crate::sdp::SdpOptions {
            tolerance,
            max_iterations,
        };
        let result = py
            .detach(|| self.0.solve_sdp(index, options))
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

    /// A univariate series at every point of an array.
    fn eval_many<'py>(
        &self,
        py: Python<'py>,
        index: usize,
        xs: Vector<'py>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let values = with_elements(py, &xs, |xs| {
            xs.iter()
                .map(|&x| self.0.eval(index, x))
                .collect::<Result<Vec<_>, _>>()
        })
        .map_err(raise)?;
        Ok(array(py, values))
    }

    /// A multivariate series at a point.
    fn eval_at(&self, py: Python<'_>, index: usize, point: Vector<'_>) -> PyResult<f64> {
        with_elements(py, &point, |point| self.0.eval_at(index, point)).map_err(raise)
    }

    /// Return (coefficient, operator_json) together.
    fn eval_operator_at(
        &self,
        py: Python<'_>,
        index: usize,
        point: Vector<'_>,
    ) -> PyResult<(f64, String)> {
        with_elements(py, &point, |point| self.0.eval_operator_at(index, point)).map_err(raise)
    }

    /// `H · vector` for a matvec kernel (the map of a tensor or affine kernel).
    fn apply<'py>(
        &self,
        py: Python<'py>,
        index: usize,
        vector: Vector<'py>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let output =
            with_elements(py, &vector, |vector| self.0.apply(index, vector)).map_err(raise)?;
        Ok(array(py, output))
    }

    /// The dense matrix of a matvec kernel, an `n × n` array.
    fn matrix<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (n, a) = py.detach(|| dense_matrix(&self.0, index)).map_err(raise)?;
        // Row-major `n²` values: the reshape is a view of the same buffer.
        array(py, a).reshape([n, n])
    }

    /// The eigenvalues of a matvec kernel by the named solver (its key such as
    /// `"jacobi"`, or a full name from `weyl.backends()`), the built-in one by default.
    #[pyo3(signature = (index, backend=None))]
    fn spectrum<'py>(
        &self,
        py: Python<'py>,
        index: usize,
        backend: Option<&str>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let chosen = match backend {
            None => backends().swap_remove(0),
            Some(name) => solver(name).map_err(|e| PyValueError::new_err(e.to_string()))?,
        };
        let values = py
            .detach(|| {
                let (n, a) = dense_matrix(&self.0, index)?;
                chosen.eigenvalues(n, &a)
            })
            .map_err(raise)?;
        Ok(array(py, values))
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
