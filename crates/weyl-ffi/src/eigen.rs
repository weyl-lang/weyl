//! Eigen's self-adjoint eigensolver through `cxx` (C++ template
//! libraries have no C ABI, so this is the one place C++ is called in process).
//!
//! The bridge exposes one opaque type and four functions. Each fallible function is
//! declared `-> Result<_>`: `cxx` catches whatever the C++ side throws and returns it as
//! an error value, so no exception crosses into Rust.

use crate::FfiError;
use crate::dense::SymmetricEigen;

#[cxx::bridge(namespace = "weyl")]
mod bridge {
    unsafe extern "C++" {
        include!("weyl-ffi/cxx/eigen_bridge.h");

        /// The eigendecomposition of a real symmetric matrix, owned by C++.
        type DenseSolver;

        fn new_dense_solver(n: usize, row_major: &[f64]) -> Result<UniquePtr<DenseSolver>>;
        fn eigenvalues(self: &DenseSolver) -> Result<Vec<f64>>;
        fn eigenvector(self: &DenseSolver, k: usize) -> Result<Vec<f64>>;
        fn dim(self: &DenseSolver) -> usize;
        fn eigen_version() -> String;
    }
}

fn error(e: cxx::Exception) -> FfiError {
    FfiError::Backend {
        backend: "eigen",
        message: e.what().to_string(),
    }
}

/// A decomposition held on the C++ side.
pub struct Decomposition(cxx::UniquePtr<bridge::DenseSolver>);

impl Decomposition {
    pub fn new(n: usize, row_major: &[f64]) -> Result<Self, FfiError> {
        bridge::new_dense_solver(n, row_major)
            .map(Self)
            .map_err(error)
    }

    pub fn dim(&self) -> usize {
        self.0.dim()
    }

    /// Increasing.
    pub fn eigenvalues(&self) -> Result<Vec<f64>, FfiError> {
        self.0.eigenvalues().map_err(error)
    }

    /// The normalized eigenvector of the `k`-th eigenvalue.
    pub fn eigenvector(&self, k: usize) -> Result<Vec<f64>, FfiError> {
        self.0.eigenvector(k).map_err(error)
    }
}

/// The version of the Eigen headers this build was compiled against.
pub fn version() -> String {
    bridge::eigen_version()
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Eigen;

impl SymmetricEigen for Eigen {
    fn name(&self) -> &'static str {
        "eigen (C++ via cxx)"
    }

    fn eigenvalues(&self, n: usize, a: &[f64]) -> Result<Vec<f64>, FfiError> {
        Decomposition::new(n, a)?.eigenvalues()
    }
}
