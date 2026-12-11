use crate::FfiError;
use crate::dense::{SymmetricEigen, check_symmetric};
use lax::{Lapack as _, UPLO, layout::MatrixLayout};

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
        "lapack (lax)"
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
        let order = i32::try_from(n)
            .map_err(|_| failure(format!("dimension {n} does not fit LAPACK's integers")))?;
        f64::eigh(
            false,
            MatrixLayout::F {
                col: order,
                lda: order,
            },
            UPLO::Upper,
            &mut a.to_vec(),
        )
        .map_err(|e| failure(e.to_string()))
    }
}
