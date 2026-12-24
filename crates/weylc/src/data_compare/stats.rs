/// The rows of a data file: numbers separated by commas or blanks, one row per line.
/// Blank lines and lines starting with `#` are skipped. A first line of words is a header
/// and must name the declared columns in order.
pub fn parse_rows(text: &str, names: &[String]) -> Result<Vec<Vec<f64>>, String> {
    let mut rows = Vec::new();
    let mut first = true;
    for (number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|field| !field.is_empty())
            .collect();
        let words = fields.iter().all(|field| field.parse::<f64>().is_err());
        let values: Vec<Option<f64>> = fields
            .iter()
            .map(|field| field.parse::<f64>().ok().filter(|v| v.is_finite()))
            .collect();
        if std::mem::take(&mut first) && words {
            if fields != names.iter().map(String::as_str).collect::<Vec<_>>() {
                return Err(format!(
                    "line {}: the header names the columns `{}`, the declaration `{}`",
                    number + 1,
                    fields.join(", "),
                    names.join(", ")
                ));
            }
            continue;
        }
        if values.len() != names.len() {
            return Err(format!(
                "line {}: {} value(s) for the {} declared column(s) `{}`",
                number + 1,
                values.len(),
                names.len(),
                names.join(", ")
            ));
        }
        let row: Option<Vec<f64>> = values.into_iter().collect();
        rows.push(row.ok_or_else(|| format!("line {}: not a row of finite numbers", number + 1))?);
    }
    if rows.is_empty() {
        return Err("the file holds no row".into());
    }
    Ok(rows)
}

pub(super) fn ln_gamma(x: f64) -> f64 {
    const G: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let x = x - 1.0;
    let t = x + 7.5;
    let series: f64 = G[0]
        + G[1..]
            .iter()
            .enumerate()
            .map(|(i, g)| g / (x + i as f64 + 1.0))
            .sum::<f64>();
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + series.ln()
}

/// The regularized upper incomplete gamma function `Q(a, x) = Γ(a, x)/Γ(a)` for `a > 0`
/// and `x ≥ 0`: the probability that a χ² variable with `2a` degrees of freedom exceeds
/// `2x`.
pub fn upper_gamma(a: f64, x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 1.0;
    }
    if x.is_infinite() {
        return 0.0;
    }
    let prefactor = (a * x.ln() - x - ln_gamma(a)).exp();
    if x < a + 1.0 {
        let mut term = 1.0 / a;
        let mut sum = term;
        let mut n = a;
        for _ in 0..10_000 {
            n += 1.0;
            term *= x / n;
            sum += term;
            if term.abs() < sum.abs() * 1e-16 {
                break;
            }
        }
        (1.0 - prefactor * sum).clamp(0.0, 1.0)
    } else {
        let tiny = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..10_000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        (prefactor * h).clamp(0.0, 1.0)
    }
}

/// The two-sided tail probability of `sigmas` standard deviations of a normal variable.
pub fn tail(sigmas: u32) -> f64 {
    upper_gamma(0.5, f64::from(sigmas).powi(2) / 2.0)
}

/// The lower factor `L` of a symmetric matrix `LLᵀ`; `None` unless the matrix is positive
/// definite.
pub(super) fn cholesky(matrix: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = matrix.len();
    let mut factor = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = matrix[i][j];
            for k in 0..j {
                sum -= factor[i][k] * factor[j][k];
            }
            if i == j {
                if sum.is_nan() || sum <= 0.0 {
                    return None;
                }
                factor[i][i] = sum.sqrt();
            } else {
                factor[i][j] = sum / factor[j][j];
            }
        }
    }
    Some(factor)
}

/// `L⁻¹v` in place for a lower factor `L`.
pub(super) fn forward(factor: &[Vec<f64>], vector: &mut [f64]) {
    for i in 0..vector.len() {
        let mut y = vector[i];
        for k in 0..i {
            y -= factor[i][k] * vector[k];
        }
        vector[i] = y / factor[i][i];
    }
}

/// `vᵀC⁻¹v` and `ln det C` for a symmetric positive definite `C`.
pub(super) fn quadratic(matrix: &[Vec<f64>], vector: &[f64]) -> Option<(f64, f64)> {
    let factor = cholesky(matrix)?;
    let mut white = vector.to_vec();
    forward(&factor, &mut white);
    let value: f64 = white.iter().map(|w| w * w).sum();
    let spread: f64 = (0..white.len()).map(|i| 2.0 * factor[i][i].ln()).sum();
    (value.is_finite() && spread.is_finite()).then_some((value, spread))
}

/// The solution of a small linear system by elimination with partial pivoting.
pub(super) fn solve(mut matrix: Vec<Vec<f64>>, mut vector: Vec<f64>) -> Option<Vec<f64>> {
    let n = vector.len();
    for column in 0..n {
        let pivot = (column..n).max_by(|a, b| {
            matrix[*a][column]
                .abs()
                .total_cmp(&matrix[*b][column].abs())
        })?;
        let size = matrix[pivot][column].abs();
        if size.is_nan() || size <= 1e-300 {
            return None;
        }
        matrix.swap(column, pivot);
        vector.swap(column, pivot);
        for row in column + 1..n {
            let factor = matrix[row][column] / matrix[column][column];
            for at in column..n {
                matrix[row][at] -= factor * matrix[column][at];
            }
            vector[row] -= factor * vector[column];
        }
    }
    for column in (0..n).rev() {
        for at in column + 1..n {
            vector[column] -= matrix[column][at] * vector[at];
        }
        vector[column] /= matrix[column][column];
    }
    vector.iter().all(|v| v.is_finite()).then_some(vector)
}

/// The inverse of the matrix `JᵀJ` of the normal equations: the covariance of the estimated
/// parameters. `None` where the matrix does not determine every parameter.
pub(super) fn covariance(matrix: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = matrix.len();
    let scale: Vec<f64> = (0..n).map(|i| matrix[i][i].sqrt()).collect();
    if scale.iter().any(|s| s.is_nan() || *s <= 0.0) {
        return None;
    }
    let scaled: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| matrix[i][j] / (scale[i] * scale[j]))
                .collect()
        })
        .collect();
    let columns: Vec<Vec<f64>> = (0..n)
        .map(|j| {
            let unit = (0..n).map(|i| f64::from(u8::from(i == j))).collect();
            let column = solve(scaled.clone(), unit)?;
            (column[j] > 0.0 && column[j] < 1e12).then_some(column)
        })
        .collect::<Option<_>>()?;
    Some(
        (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| (columns[j][i] + columns[i][j]) / (2.0 * scale[i] * scale[j]))
                    .collect()
            })
            .collect(),
    )
}

/// The standard errors of the parameters from the curvature of χ² at a minimum: the roots
/// of the diagonal of `(JᵀJ)⁻¹`. `None` where the data leave a combination undetermined.
pub(super) fn standard_errors(matrix: &[Vec<f64>]) -> Option<Vec<f64>> {
    let found = covariance(matrix)?;
    Some((0..found.len()).map(|j| found[j][j].sqrt()).collect())
}
