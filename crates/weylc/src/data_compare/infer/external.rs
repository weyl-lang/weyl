use super::*;
use std::io::Write;
use std::process::{Command, Stdio};

#[derive(Deserialize)]
pub(super) struct Fit {
    pub values: Vec<f64>,
    pub sampled_errors: Vec<f64>,
    chi2: f64,
    errors: Vec<f64>,
}

/// Only the bundled affine solver is executable. Source text cannot choose a process.
pub(super) fn fit(
    b: &Bound<'_>,
    prediction: &Prediction,
    p: &CompareParams,
    best: &[f64],
    errors: &[f64],
) -> Result<Fit, Undecided> {
    let (name, seed, samples) = p.backend.as_ref().unwrap();
    if name != "python_gls" || !(1..=100000).contains(samples) || !b.given.is_empty() {
        return Err(unsupported(
            "expected python_gls with 1..100000 samples and no uncertain inputs".into(),
        ));
    }
    let Prediction::Series { terms, .. } = prediction else {
        return Err(unsupported("python_gls requires an affine series".into()));
    };
    if terms
        .iter()
        .any(|(e, _)| b.free.iter().map(|i| e[*i]).sum::<u32>() > 1)
    {
        return Err(unsupported("nonlinear prediction in python_gls".into()));
    }
    let zero = vec![0.; best.len()];
    let columns: Vec<_> = b
        .free
        .iter()
        .map(|&v| b.project(prediction, &zero, Some(v)))
        .collect();
    let request = serde_json::json!({"seed":seed,"samples":samples,"columns":columns,"observations":b.project(prediction,&zero,None)});
    let fail = |e: std::io::Error| unsupported(format!("python_gls: {e}"));
    let mut child = Command::new("timeout")
        .args(["20", "python3", "-I", "-S", "-c", include_str!("gls.py")])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(fail)?;
    let sent = child
        .stdin
        .take()
        .unwrap()
        .write_all(request.to_string().as_bytes());
    let output = child.wait_with_output().map_err(fail)?;
    sent.map_err(fail)?;
    if !output.status.success() {
        return Err(unsupported("python_gls failed or timed out".into()));
    }
    let result: Fit =
        serde_json::from_slice(&output.stdout).map_err(|e| unsupported(e.to_string()))?;
    let close =
        |x: f64, y: f64| x.is_finite() && y.is_finite() && (x - y).abs() <= 1e-7 * (1. + y.abs());
    let matches =
        |x: &[f64], y: &[f64]| x.len() == y.len() && x.iter().zip(y).all(|(&a, &b)| close(a, b));
    if !matches(&result.values, best)
        || !matches(&result.errors, errors)
        || result.sampled_errors.len() != best.len()
        || result
            .sampled_errors
            .iter()
            .any(|v| !v.is_finite() || *v < 0.)
        || !close(result.chi2, b.chi2(prediction, &result.values))
        || !close(result.chi2, b.chi2(prediction, best))
    {
        return Err(unsupported(
            "external dimensions, errors or residuals disagree with GLS".into(),
        ));
    }
    Ok(result)
}
