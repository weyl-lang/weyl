//! Dense symmetric eigensolvers: independent implementations to check one another and
//! the matrix-free path.

use weyl_tir::TirKernel;

use crate::{FfiError, Kernels};

/// A solver for the eigenvalues of a real symmetric matrix; one solver may serve
/// several threads.
pub trait SymmetricEigen: Send + Sync {
    fn name(&self) -> &'static str;
    /// The eigenvalues of the `n × n` matrix `a` (row-major), increasing.
    fn eigenvalues(&self, n: usize, a: &[f64]) -> Result<Vec<f64>, FfiError>;
}

/// The matrix of a matvec kernel, row-major, obtained by applying it to the basis; the
/// kernel must be real and symmetric.
pub fn dense_matrix(kernels: &Kernels, index: usize) -> Result<(usize, Vec<f64>), FfiError> {
    let n = match kernels.get(index)? {
        TirKernel::MatVec { basis, .. } => basis.dim(),
        other => {
            return Err(FfiError::Kind {
                expected: "matvec",
                found: match other {
                    TirKernel::SeriesTable { .. } => "series",
                    TirKernel::MultiSeriesTable { .. } => "multi_series",
                    TirKernel::OperatorSeries { .. } => "operator_series",
                    TirKernel::AffineMap { .. } => "affine_map",
                    TirKernel::Tensor(_) => "tensor",
                    TirKernel::MatVec { .. } => unreachable!(),
                },
            });
        }
    };
    let total = n.checked_mul(n).ok_or_else(|| FfiError::Backend {
        backend: "dense",
        message: format!("dense matrix dimension {n}x{n} overflows usize"),
    })?;
    let mut a = vec![0.0; total];
    let mut unit = vec![0.0; n];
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

/// Cyclic Jacobi rotations: slow, short, and written here, as the reference the
/// foreign solvers are compared with.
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
        let max_abs = a.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
        if max_abs == 0.0 {
            return Ok(vec![0.0; n]);
        }
        // Rescale entries into [-1, 1] so squared Frobenius norms cannot overflow to infinity.
        let mut a: Vec<f64> = a.iter().map(|x| x / max_abs).collect();
        let off = |a: &[f64]| -> f64 {
            (0..n)
                .flat_map(|i| (0..n).filter(move |j| *j != i).map(move |j| (i, j)))
                .map(|(i, j)| a[i * n + j] * a[i * n + j])
                .sum()
        };
        let scale: f64 = a.iter().map(|x| x * x).sum::<f64>().max(f64::MIN_POSITIVE);
        for _sweep in 0..100 {
            if off(&a) <= 1e-30 * scale {
                let mut values: Vec<f64> = (0..n).map(|i| a[i * n + i] * max_abs).collect();
                if values.iter().any(|v| !v.is_finite()) {
                    return Err(FfiError::Backend {
                        backend: "jacobi",
                        message: "eigenvalue overflowed finite f64 range".to_string(),
                    });
                }
                values.sort_by(f64::total_cmp);
                return Ok(values);
            }
            for p in 0..n {
                for q in p + 1..n {
                    let apq = a[p * n + q];
                    if apq == 0.0 {
                        continue;
                    }
                    let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                    let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                    let t = if theta == 0.0 { 1.0 } else { t };
                    let c = 1.0 / (t * t + 1.0).sqrt();
                    let s = t * c;
                    for k in 0..n {
                        let (akp, akq) = (a[k * n + p], a[k * n + q]);
                        a[k * n + p] = c * akp - s * akq;
                        a[k * n + q] = s * akp + c * akq;
                    }
                    for k in 0..n {
                        let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                        a[p * n + k] = c * apk - s * aqk;
                        a[q * n + k] = s * apk + c * aqk;
                    }
                }
            }
        }
        Err(FfiError::Backend {
            backend: "jacobi",
            message: "no convergence in 100 sweeps".to_string(),
        })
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

/// The spectrum of a matvec kernel by every compiled solver, and the largest
/// disagreement between any two of them. This is a consistency check between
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
