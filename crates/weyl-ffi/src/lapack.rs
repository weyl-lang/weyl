//! LAPACK's `dsyev` through its Fortran ABI.

use std::ffi::{c_char, c_int};

use crate::FfiError;
use crate::dense::{SymmetricEigen, check_symmetric};

unsafe extern "C" {
    #[link_name = "dsyev_"]
    fn dsyev(
        jobz: *const c_char,
        uplo: *const c_char,
        n: *const c_int,
        a: *mut f64,
        lda: *const c_int,
        w: *mut f64,
        work: *mut f64,
        lwork: *const c_int,
        info: *mut c_int,
        jobz_len: usize,
        uplo_len: usize,
    );
}

fn failure(message: String) -> FfiError {
    FfiError::Backend {
        backend: "lapack",
        message,
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Lapack;

impl SymmetricEigen for Lapack {
    fn name(&self) -> &'static str {
        "lapack dsyev (Fortran ABI via bindgen)"
    }

    fn eigenvalues(&self, n: usize, a: &[f64]) -> Result<Vec<f64>, FfiError> {
        check_symmetric(n, a)?;
        if n == 0 {
            return Ok(Vec::new());
        }
        if a.iter().any(|x| !x.is_finite()) {
            return Err(failure(
                "the matrix has an entry that is not finite".to_string(),
            ));
        }
        let order = c_int::try_from(n)
            .map_err(|_| failure(format!("dimension {n} does not fit LAPACK's integers")))?;
        // A symmetric matrix is its own transpose, so row-major is column-major.
        let mut matrix = a.to_vec();
        let mut values = vec![0.0f64; n];
        let (jobz, uplo) = (b"N", b"U");
        let mut info: c_int = 0;
        // Workspace query, then the computation.
        let mut optimal = [0.0f64; 1];
        let query: c_int = -1;
        // SAFETY: every pointer refers to a live buffer of the size `dsyev` reads or
        // writes for these arguments (`a`: n × n, `w`: n, `work`: 1 for a query); the
        // character lengths are passed as gfortran expects.
        unsafe {
            dsyev(
                jobz.as_ptr().cast(),
                uplo.as_ptr().cast(),
                &order,
                matrix.as_mut_ptr(),
                &order,
                values.as_mut_ptr(),
                optimal.as_mut_ptr(),
                &query,
                &mut info,
                1,
                1,
            );
        }
        if info != 0 {
            return Err(failure(format!(
                "the workspace query returned info = {info}"
            )));
        }
        let size = (optimal[0] as usize).max(3 * n);
        let mut work = vec![0.0f64; size];
        let lwork = c_int::try_from(size)
            .map_err(|_| failure("the workspace does not fit LAPACK's integers".to_string()))?;
        // SAFETY: as above, with `work` of `lwork` entries.
        unsafe {
            dsyev(
                jobz.as_ptr().cast(),
                uplo.as_ptr().cast(),
                &order,
                matrix.as_mut_ptr(),
                &order,
                values.as_mut_ptr(),
                work.as_mut_ptr(),
                &lwork,
                &mut info,
                1,
                1,
            );
        }
        match info {
            0 => Ok(values),
            i if i < 0 => Err(failure(format!("argument {} of dsyev is illegal", -i))),
            i => Err(failure(format!(
                "dsyev did not converge: {i} off-diagonal elements remain"
            ))),
        }
    }
}
