//! Dense symmetric eigensolvers: independent implementations to check one another and
//! the matrix-free path.

use weyl_tir::{Precision, TirKernel};

use crate::{FfiError, Kernels};

/// A solver for the eigenvalues of a real symmetric matrix; one solver may serve
/// several threads.
pub trait SymmetricEigen: Send + Sync {
    fn name(&self) -> &'static str;
    /// The eigenvalues of the `n × n` matrix `a` (row-major), increasing.
    fn eigenvalues(&self, n: usize, a: &[f64]) -> Result<Vec<f64>, FfiError>;
}

/// Default maximum byte budget for materializing a dense `n × n` `f64` matrix (256 MiB).
pub const DEFAULT_MAX_DENSE_BYTES: usize = 256 * 1024 * 1024;

fn allocate_dense_buffer(n: usize, max_bytes: usize) -> Result<Vec<f64>, FfiError> {
    let total = n.checked_mul(n).ok_or_else(|| FfiError::Backend {
        backend: "dense",
        message: format!("dense matrix dimension {n}x{n} overflows usize"),
    })?;
    let bytes = total
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| FfiError::Backend {
            backend: "dense",
            message: format!("dense matrix byte size for {n}x{n} overflows usize"),
        })?;
    if bytes > max_bytes {
        return Err(FfiError::Backend {
            backend: "dense",
            message: format!(
                "dense matrix {n}x{n} requires {bytes} bytes, exceeding limit of {max_bytes} bytes"
            ),
        });
    }
    let mut a = Vec::new();
    a.try_reserve_exact(total).map_err(|e| FfiError::Backend {
        backend: "dense",
        message: format!("failed to allocate {bytes} bytes for {n}x{n} dense matrix: {e}"),
    })?;
    a.resize(total, 0.0);
    Ok(a)
}

/// The matrix of a matvec or sparse matrix kernel, row-major; the kernel must be real
/// and symmetric and fit within [`DEFAULT_MAX_DENSE_BYTES`].
pub fn dense_matrix(kernels: &Kernels, index: usize) -> Result<(usize, Vec<f64>), FfiError> {
    dense_matrix_with_limit(kernels, index, DEFAULT_MAX_DENSE_BYTES)
}

/// The matrix of a matvec or sparse matrix kernel, row-major, bounded by `max_bytes`;
/// the kernel must be real and symmetric.
pub fn dense_matrix_with_limit(
    kernels: &Kernels,
    index: usize,
    max_bytes: usize,
) -> Result<(usize, Vec<f64>), FfiError> {
    match kernels.get(index)? {
        TirKernel::MatVec {
            basis, precision, ..
        } => {
            if *precision != Precision::F64 {
                return Err(FfiError::Precision);
            }
            let n = basis.dim();
            let mut a = allocate_dense_buffer(n, max_bytes)?;
            let mut unit = Vec::new();
            unit.try_reserve_exact(n).map_err(|e| FfiError::Backend {
                backend: "dense",
                message: format!("failed to allocate {n}-element basis vector: {e}"),
            })?;
            unit.resize(n, 0.0);
            for j in 0..n {
                unit[j] = 1.0;
                let column = kernels.apply(index, &unit)?;
                unit[j] = 0.0;
                for (i, x) in column.iter().enumerate() {
                    a[i * n + j] = *x;
                }
            }
            check_symmetric(n, &a)?;
            Ok((n, a))
        }
        kernel @ TirKernel::SparseMatrix {
            dim,
            entries,
            precision,
            ..
        } => {
            if *precision != Precision::F64 {
                return Err(FfiError::Precision);
            }
            kernel
                .validate_numerical_shape()
                .map_err(|message| FfiError::Backend {
                    backend: "TIR",
                    message,
                })?;
            let n = *dim;
            let mut a = allocate_dense_buffer(n, max_bytes)?;
            for (row, col, val) in entries.iter_f64() {
                a[row * n + col] += val;
            }
            check_symmetric(n, &a)?;
            Ok((n, a))
        }
        other => Err(FfiError::Kind {
            expected: "matvec or sparse_matrix",
            found: match other {
                TirKernel::SeriesTable { .. } => "series",
                TirKernel::MultiSeriesTable { .. } => "multi_series",
                TirKernel::OperatorSeries { .. } => "operator_series",
                TirKernel::AffineMap { .. } => "affine_map",
                TirKernel::MatVec { .. } | TirKernel::SparseMatrix { .. } => unreachable!(),
            },
        }),
    }
}

pub(crate) fn check_symmetric(n: usize, a: &[f64]) -> Result<(), FfiError> {
    let expected = n.checked_mul(n).ok_or_else(|| FfiError::Backend {
        backend: "dense",
        message: format!("dense matrix dimension {n}x{n} overflows usize"),
    })?;
    if a.len() != expected {
        return Err(FfiError::Length {
            expected,
            found: a.len(),
        });
    }
    if a.iter().any(|x| !x.is_finite()) {
        return Err(FfiError::Backend {
            backend: "dense",
            message: "matrix contains a non-finite entry (NaN or infinity)".to_string(),
        });
    }
    let scale = a.iter().fold(0.0f64, |acc, x| acc.max(x.abs()));
    if scale == 0.0 {
        return Ok(());
    }
    for row in 0..n {
        for col in 0..row {
            let difference = (a[row * n + col] - a[col * n + row]).abs();
            if difference.is_nan() || difference > 1e-12 * scale {
                return Err(FfiError::NotSymmetric {
                    row,
                    col,
                    difference,
                });
            }
        }
    }
    Ok(())
}

/// Cyclic Jacobi rotations via [`weyl_num::jacobi`], serving as the built-in reference
/// against which foreign eigensolvers are compared.
#[derive(Debug, Clone, Copy, Default)]
pub struct Jacobi;

impl SymmetricEigen for Jacobi {
    fn name(&self) -> &'static str {
        "jacobi (built in)"
    }

    fn eigenvalues(&self, n: usize, a: &[f64]) -> Result<Vec<f64>, FfiError> {
        check_symmetric(n, a)?;
        let is_diagonal = (0..n).all(|i| (0..n).all(|j| i == j || a[i * n + j] == 0.0));
        if is_diagonal {
            let mut values: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
            values.sort_by(f64::total_cmp);
            return Ok(values);
        }
        let rows: Vec<Vec<f64>> = (0..n).map(|i| a[i * n..(i + 1) * n].to_vec()).collect();
        let (mut values, _, _) = weyl_num::jacobi(rows).map_err(|message| FfiError::Backend {
            backend: "jacobi",
            message,
        })?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(FfiError::Backend {
                backend: "jacobi",
                message: "eigenvalue overflowed finite f64 range".to_string(),
            });
        }
        values.sort_by(f64::total_cmp);
        Ok(values)
    }
}

/// A solver's name and the eigenvalues it found.
pub type Spectrum = (&'static str, Vec<f64>);

/// Every solver compiled into this build, the built-in one first.
pub fn backends() -> Vec<Box<dyn SymmetricEigen>> {
    let out: Vec<Box<dyn SymmetricEigen>> = vec![
        Box::new(Jacobi),
        #[cfg(feature = "eigen")]
        Box::new(crate::eigen::Eigen),
        #[cfg(feature = "lapack")]
        Box::new(crate::lapack::Lapack),
    ];
    out
}

/// The compiled solver selected by `name`: either its key (the first word of
/// [`SymmetricEigen::name`], such as `jacobi`) or its full name as `backends()` lists
/// it. Every entry point that takes a solver name selects it here.
pub fn solver(name: &str) -> Result<Box<dyn SymmetricEigen>, FfiError> {
    backends()
        .into_iter()
        .find(|s| s.name() == name || s.name().split_whitespace().next() == Some(name))
        .ok_or_else(|| FfiError::Backend {
            backend: "dense",
            message: format!("no solver `{name}` in this build"),
        })
}

/// The spectrum of a matvec or sparse matrix kernel by every compiled solver, and the
/// largest disagreement between any two of them. This is a consistency check between
/// independent implementations; the numbers are not exact results.
pub fn cross_check(kernels: &Kernels, index: usize) -> Result<(Vec<Spectrum>, f64), FfiError> {
    let (n, a) = dense_matrix(kernels, index)?;
    let mut spectra = Vec::new();
    for backend in backends() {
        spectra.push((backend.name(), backend.eigenvalues(n, &a)?));
    }
    let mut worst = 0.0f64;
    if !spectra.is_empty() {
        for k in 0..n {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for (_, values) in &spectra {
                let v = values[k];
                lo = lo.min(v);
                hi = hi.max(v);
            }
            worst = worst.max(hi - lo);
        }
    }
    Ok((spectra, worst))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every entry point accepts a solver by its key or by its listed name.
    #[test]
    fn solvers_are_selected_by_key_or_full_name_only() {
        for listed in backends() {
            let key = listed.name().split_whitespace().next().unwrap();
            assert_eq!(solver(key).unwrap().name(), listed.name());
            assert_eq!(solver(listed.name()).unwrap().name(), listed.name());
        }
        assert!(solver("jac").is_err());
        assert!(solver("").is_err());
    }
}
