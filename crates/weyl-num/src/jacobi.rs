use crate::dd::Real;

/// Sorted eigenvalues, corresponding eigenvectors in columns, and residual norm.
pub type JacobiResult<R> = (Vec<R>, Vec<Vec<R>>, f64);

/// Diagonalize a real symmetric matrix by cyclic Jacobi rotations.
pub fn jacobi<R: Real>(mut a: Vec<Vec<R>>) -> Result<JacobiResult<R>, String> {
    let n = a.len();
    let mut v: Vec<Vec<R>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| if i == j { R::ONE } else { R::ZERO })
                .collect()
        })
        .collect();
    let raw_scale: f64 = a
        .iter()
        .flatten()
        .map(|x| x.to_f64().abs())
        .fold(0.0, f64::max);
    if !raw_scale.is_finite() {
        return Err("nonfinite Jacobi matrix".into());
    }
    if raw_scale == 0.0 {
        return Ok((vec![R::ZERO; n], v, 0.0));
    }
    // Rescale entries into [-1, 1] by direct division so subnormal scales (e.g. 2^-1074)
    // do not overflow `1 / raw_scale` to infinity.
    let scale_r = R::from_f64(raw_scale);
    for row in a.iter_mut() {
        for x in row.iter_mut() {
            *x = *x / scale_r;
        }
    }
    let mut residual = 0.;
    for sweep in 0..=64 {
        let off = a
            .iter()
            .enumerate()
            .flat_map(|(i, row)| row[..i].iter())
            .map(|x| x.to_f64().powi(2))
            .sum::<f64>();
        residual = (2. * off).sqrt() * raw_scale;
        if off.sqrt() <= R::EPSILON * n as f64 {
            break;
        }
        if sweep == 64 {
            return Err(format!(
                "Jacobi did not converge after 64 sweeps (off-diagonal Frobenius norm {residual:.3e})"
            ));
        }
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q].to_f64() == 0.0 {
                    continue;
                }
                // Rotation angle from the stable formula t = sgn(θ)/(|θ| + √(θ² + 1)),
                // using the asymptotic 1/(2θ) branch when |θ| is huge so θ² cannot overflow.
                let theta = (a[q][q] - a[p][p]) / (a[p][q] + a[p][q]);
                let t = if theta.abs().to_f64() > 1e150 {
                    R::ONE / (theta + theta)
                } else {
                    let root = (theta * theta + R::ONE).sqrt();
                    let t = R::ONE / (theta.abs() + root);
                    if theta < R::ZERO { -t } else { t }
                };
                let c = R::ONE / (t * t + R::ONE).sqrt();
                let s = t * c;
                for row in a.iter_mut() {
                    let (akp, akq) = (row[p], row[q]);
                    row[p] = c * akp - s * akq;
                    row[q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p][k], a[q][k]);
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for row in v.iter_mut() {
                    let (vp, vq) = (row[p], row[q]);
                    row[p] = c * vp - s * vq;
                    row[q] = s * vp + c * vq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        a[i][i]
            .partial_cmp(&a[j][j])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let values = order.iter().map(|&i| a[i][i] * scale_r).collect();
    let vectors = (0..n)
        .map(|r| order.iter().map(|&i| v[r][i]).collect())
        .collect();
    Ok((values, vectors, residual))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dd::Dd;

    #[test]
    fn jacobi_diagonalizes_a_small_matrix() {
        // [[2, 1], [1, 2]] has eigenvalues 1 and 3.
        let (values, vectors, _) = jacobi(vec![vec![2.0f64, 1.0], vec![1.0, 2.0]]).unwrap();
        assert!((values[0] - 1.0).abs() < 1e-14);
        assert!((values[1] - 3.0).abs() < 1e-14);
        assert!((vectors[0][0] + vectors[1][0]).abs() < 1e-14);
        let d = |x: f64| Dd::from_f64(x);
        let (values, _, _) = jacobi(vec![vec![d(2.0), d(1.0)], vec![d(1.0), d(2.0)]]).unwrap();
        assert!((values[0] - d(1.0)).to_f64().abs() < 1e-30);
        assert!((values[1] - d(3.0)).to_f64().abs() < 1e-30);
    }
}
