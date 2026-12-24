use super::*;

/// The terms of a polynomial as `(exponents, coefficient)`.
pub(super) type Terms = Vec<(Vec<u32>, f64)>;

/// A prediction as a function of a row: its value and its theory diagnostic.
#[derive(Clone)]
pub(super) enum Prediction {
    /// A polynomial in `vars`, as `(exponents, coefficient)`.
    Series { vars: Vec<String>, terms: Terms },
    /// `t_0 + 2 Σ_δ (Re t_δ cos k·δ + Im t_δ sin k·δ)` with each `t_δ` a polynomial in
    /// `vars`: the sum runs over one displacement of each pair `±δ`, and `t_{−δ}` is the
    /// conjugate of `t_δ`. A displacement counts cells along the two translations of the
    /// lattice, and `k·δ` pairs them with the two components of the momentum.
    Fourier {
        vars: Vec<String>,
        harmonics: Vec<Harmonic>,
        /// Whether a particle also moves across rows, so that the momentum has two
        /// components.
        planar: bool,
    },
    Number {
        value: f64,
        spread: f64,
        /// When `Some(r)`, `r` is a deterministic certified error radius (`value ± r`)
        /// shared across all rows rather than an independent per-row Gaussian variance.
        bound: Option<f64>,
    },
}

pub(super) fn terms_of(kernel: &TirKernel) -> Option<(Vec<String>, Terms)> {
    match kernel {
        TirKernel::SeriesTable { var, coeffs, .. } => Some((
            vec![var.clone()],
            coeffs
                .iter()
                .enumerate()
                .map(|(n, c)| (vec![n as u32], c.to_f64()))
                .collect(),
        )),
        TirKernel::MultiSeriesTable { vars, terms, .. } => Some((
            vars.clone(),
            terms.iter().map(|(e, c)| (e.clone(), c.to_f64())).collect(),
        )),
        _ => None,
    }
}

pub(super) fn kernel_err(kernel: &TirKernel) -> Err {
    match kernel {
        TirKernel::SeriesTable { err, .. } | TirKernel::MultiSeriesTable { err, .. } => err.clone(),
        _ => Err::exact(),
    }
}

pub(super) fn degree(exponents: &[u32]) -> u32 {
    exponents.iter().sum()
}

pub(super) fn monomial(exponents: &[u32], point: &[f64]) -> f64 {
    exponents
        .iter()
        .zip(point)
        .map(|(e, x)| x.powi(*e as i32))
        .product()
}

/// One amplitude of a [`Prediction::Fourier`].
#[derive(Debug, Clone)]
pub(super) struct Harmonic {
    pub(super) delta: [i32; 2],
    pub(super) imaginary: bool,
    pub(super) terms: Terms,
}

impl Harmonic {
    /// The factor of the amplitude at momentum `k`.
    pub(super) fn factor(&self, k: [f64; 2]) -> f64 {
        let phase = k[0] * f64::from(self.delta[0]) + k[1] * f64::from(self.delta[1]);
        let both = if self.delta == [0, 0] { 1.0 } else { 2.0 };
        both * if self.imaginary {
            phase.sin()
        } else {
            phase.cos()
        }
    }
}

impl Prediction {
    pub(super) fn vars(&self) -> &[String] {
        match self {
            Self::Series { vars, .. } | Self::Fourier { vars, .. } => vars,
            Self::Number { .. } => &[],
        }
    }

    pub(super) fn top(&self) -> u32 {
        match self {
            Self::Series { terms, .. } => terms.iter().map(|(e, _)| degree(e)).max().unwrap_or(0),
            Self::Fourier { harmonics, .. } => harmonics
                .iter()
                .flat_map(|h| h.terms.iter().map(|(e, _)| degree(e)))
                .max()
                .unwrap_or(0),
            Self::Number { .. } => 0,
        }
    }

    pub(super) fn truncate(&mut self, order: u32) {
        match self {
            Self::Series { terms, .. } => terms.retain(|(e, _)| degree(e) <= order),
            Self::Fourier { harmonics, .. } => {
                for h in harmonics {
                    h.terms.retain(|(e, _)| degree(e) <= order);
                }
            }
            Self::Number { .. } => {}
        }
    }

    /// The value at `point` and at momentum `k`, and the part of it of total degree `top`.
    pub(super) fn eval(&self, point: &[f64], k: [f64; 2], top: u32) -> (f64, f64) {
        let sum = |terms: &[(Vec<u32>, f64)]| {
            terms.iter().fold((0.0, 0.0), |(all, last), (e, c)| {
                let v = c * monomial(e, point);
                (all + v, if degree(e) == top { last + v } else { last })
            })
        };
        match self {
            Self::Series { terms, .. } => {
                let (all, last) = sum(terms);
                (all, last.abs())
            }
            Self::Fourier { harmonics, .. } => {
                let (all, last) = harmonics.iter().fold((0.0, 0.0), |(all, last), h| {
                    let factor = h.factor(k);
                    let (a, l) = sum(&h.terms);
                    (all + factor * a, last + factor * l)
                });
                (all, last.abs())
            }
            Self::Number { value, spread, .. } => (*value, *spread),
        }
    }

    /// The derivative of the value with respect to the variable `var`.
    fn slope(&self, point: &[f64], k: [f64; 2], var: usize) -> f64 {
        let sum = |terms: &[(Vec<u32>, f64)]| -> f64 {
            terms
                .iter()
                .filter(|(e, _)| e[var] > 0)
                .map(|(e, c)| {
                    let mut lowered = e.clone();
                    lowered[var] -= 1;
                    c * f64::from(e[var]) * monomial(&lowered, point)
                })
                .sum()
        };
        match self {
            Self::Series { terms, .. } => sum(terms),
            Self::Fourier { harmonics, .. } => {
                harmonics.iter().map(|h| h.factor(k) * sum(&h.terms)).sum()
            }
            Self::Number { .. } => 0.0,
        }
    }
}

pub(super) fn prediction(cx: &PassCx, target: &str) -> Result<(Prediction, Err), String> {
    let named: Vec<_> = cx
        .series
        .iter()
        .filter(|s| s.name == target && s.slice.is_none())
        .collect();
    if let [series] = named[..] {
        let (vars, terms) = terms_of(&series.kernel)
            .ok_or_else(|| format!("`{target}` is not a series of numbers"))?;
        return Ok((
            Prediction::Series { vars, terms },
            kernel_err(&series.kernel),
        ));
    }
    if named.len() > 1 {
        return Err(format!(
            "`{target}` names {} series, one for each value of a fixed parameter",
            named.len()
        ));
    }
    if let Some(estimate) = cx.estimates.iter().find(|e| e.name == target) {
        return Ok((
            Prediction::Number {
                value: estimate.value,
                spread: estimate.spread,
                bound: estimate.certified_bound.as_ref().map(|b| b.bound),
            },
            estimate.err.clone(),
        ));
    }
    let mut vars: Vec<String> = Vec::new();
    let mut harmonics = Vec::new();
    let mut err = Err::exact();
    for series in cx.series.iter().filter(|s| s.slice.is_none()) {
        let (delta, row, imaginary) = match &series.kind {
            SeriesKind::Hopping {
                dispersion,
                delta,
                row,
                imaginary,
            } if dispersion == target => (*delta, *row, *imaginary),
            SeriesKind::Weight {
                weight,
                delta,
                row,
                imaginary,
            } if weight == target => (*delta, *row, *imaginary),
            _ => continue,
        };
        if !crate::pass::forward(&[delta, row]) {
            return Err(format!(
                "`{target}` is not a real function of the momentum: its coefficients at opposite displacements are not conjugate"
            ));
        }
        let (own, terms) = terms_of(&series.kernel)
            .ok_or_else(|| format!("`{}` is not a series of numbers", series.name))?;
        if vars.is_empty() {
            vars = own;
        } else if vars != own {
            return Err(format!(
                "the amplitudes of `{target}` are series in different variables"
            ));
        }
        err = err.join(&kernel_err(&series.kernel));
        harmonics.push(Harmonic {
            delta: [delta, row],
            imaginary,
            terms,
        });
    }
    if harmonics.is_empty() {
        return Err(format!(
            "the run produced no series, dispersion, weight or estimate named `{target}`"
        ));
    }
    let planar = harmonics.iter().any(|h| h.delta[1] != 0);
    Ok((
        Prediction::Fourier {
            vars,
            harmonics,
            planar,
        },
        err,
    ))
}

pub(super) fn number(written: &str) -> Option<f64> {
    let written = written.replace('−', "-");
    match written.split_once('/') {
        Some((p, q)) => {
            let value = p.trim().parse::<f64>().ok()? / q.trim().parse::<f64>().ok()?;
            value.is_finite().then_some(value)
        }
        None => written.trim().parse::<f64>().ok().filter(|v| v.is_finite()),
    }
}

/// The file of a data set below `root`, with no way out of it by `..` or a link.
pub(super) fn resolve(root: &Path, file: &str) -> Result<PathBuf, String> {
    let relative = Path::new(file);
    if file.is_empty()
        || !relative
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
    {
        return Err(format!(
            "`{file}` is not a path below the directory of the source"
        ));
    }
    let root = if root.as_os_str().is_empty() {
        Path::new(".")
    } else {
        root
    };
    let root = root
        .canonicalize()
        .map_err(|e| format!("cannot open the directory of the source: {e}"))?;
    let path = root
        .join(relative)
        .canonicalize()
        .map_err(|e| format!("cannot open `{file}`: {e}"))?;
    if !path.starts_with(&root) {
        return Err(format!("`{file}` leads out of the directory of the source"));
    }
    Ok(path)
}

/// A comparison that could not be made, as the cause and the reason.
pub(super) type Undecided = (InconclusiveCause, String);

pub(super) fn missing(why: String) -> Undecided {
    (InconclusiveCause::MissingInput, why)
}

pub(super) fn unsupported(why: String) -> Undecided {
    (InconclusiveCause::Unsupported, why)
}

/// The correlation matrix of the measured column over the rows, with its lower Cholesky
/// factor.
pub(super) struct Correlated {
    pub(super) source: CorrelationSource,
    pub(super) matrix: Vec<Vec<f64>>,
    pub(super) factor: Vec<Vec<f64>>,
}

/// The rows of a declared data set and the SHA-256 of the file they were read from.
pub(super) struct Table {
    pub(super) names: Vec<String>,
    pub(super) rows: Vec<Vec<f64>>,
    pub(super) sha256: String,
    pub(super) correlations: Option<Correlated>,
}

impl Table {
    pub(super) fn correlation_source(&self) -> Option<CorrelationSource> {
        self.correlations.as_ref().map(|c| c.source.clone())
    }
}

/// Normalize a safe relative data path (`a/b.csv`), rejecting empty, absolute, or `..` paths.
pub(crate) fn normalize_data_path(file: &str) -> Result<String, String> {
    let mut parts = Vec::new();
    for component in std::path::Path::new(file).components() {
        match component {
            std::path::Component::Normal(seg) => {
                parts.push(seg.to_string_lossy().into_owned());
            }
            std::path::Component::CurDir => {}
            _ => {
                return Err(format!("`{file}` is not a path below the source directory"));
            }
        }
    }
    if parts.is_empty() {
        return Err("empty data file path".into());
    }
    Ok(parts.join("/"))
}

/// The bytes of a file bundled in the session or below the directory of the source, as
/// text, with their SHA-256.
pub(super) fn read(cx: &PassCx, file: &str) -> Result<(String, String), Undecided> {
    let normalized = normalize_data_path(file).map_err(missing)?;
    if let Some(bytes) = cx.data_files.get(&normalized) {
        let sha256 = weyl_syntax::sha256_hex(bytes);
        let text = String::from_utf8(bytes.clone())
            .map_err(|_| unsupported(format!("`{file}` is not text in UTF-8")))?;
        return Ok((text, sha256));
    }
    let root = cx.data_root.as_deref().ok_or_else(|| {
        missing(
            "the source was not read from a file, so there is no directory to read the data from"
                .into(),
        )
    })?;
    let path = resolve(root, file).map_err(missing)?;
    let bytes = std::fs::read(&path).map_err(|e| missing(format!("cannot read `{file}`: {e}")))?;
    let sha256 = weyl_syntax::sha256_hex(&bytes);
    let text = String::from_utf8(bytes)
        .map_err(|_| unsupported(format!("`{file}` is not text in UTF-8")))?;
    Ok((text, sha256))
}

/// The correlation matrix in `file`: one row of the matrix per line, as many rows and
/// columns as the data set has rows, symmetric, with unit diagonal and positive definite.
pub(super) fn correlated(cx: &PassCx, file: &str, rows: usize) -> Result<Correlated, Undecided> {
    let (text, sha256) = read(cx, file)?;
    let wrong = |why: String| unsupported(format!("`{file}`: {why}"));
    let mut matrix: Vec<Vec<f64>> = Vec::new();
    for (number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let row: Option<Vec<f64>> = line
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|field| !field.is_empty())
            .map(|field| field.parse::<f64>().ok().filter(|v| v.is_finite()))
            .collect();
        let row =
            row.ok_or_else(|| wrong(format!("line {}: not a row of finite numbers", number + 1)))?;
        if row.len() != rows {
            return Err(wrong(format!(
                "line {}: {} value(s) for the {rows} row(s) of the data set",
                number + 1,
                row.len()
            )));
        }
        matrix.push(row);
    }
    if matrix.len() != rows {
        return Err(wrong(format!(
            "{} row(s) of correlations for the {rows} row(s) of the data set",
            matrix.len()
        )));
    }
    for i in 0..rows {
        if (matrix[i][i] - 1.0).abs() > 1e-9 {
            return Err(wrong(format!(
                "the correlation of row {} with itself is {}, not 1",
                i + 1,
                matrix[i][i]
            )));
        }
        for j in 0..i {
            if (matrix[i][j] - matrix[j][i]).abs() > 1e-9 {
                return Err(wrong(format!(
                    "the correlations of rows {} and {} differ between the two halves of the matrix",
                    j + 1,
                    i + 1
                )));
            }
            let mean = (matrix[i][j] + matrix[j][i]) / 2.0;
            matrix[i][j] = mean;
            matrix[j][i] = mean;
        }
    }
    let factor = cholesky(&matrix)
        .ok_or_else(|| wrong("the correlation matrix is not positive definite".to_string()))?;
    Ok(Correlated {
        source: CorrelationSource {
            file: file.to_string(),
            sha256,
        },
        matrix,
        factor,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ColumnDim {
    Angle,
    Energy,
    EnergyPerCell,
    Dimensionless,
}

pub(super) fn angular_scale(unit: &str) -> Option<f64> {
    match unit {
        "rad" => Some(1.),
        "deg" => Some(std::f64::consts::PI / 180.),
        "rlu" => Some(2.0 * std::f64::consts::PI),
        _ => None,
    }
}

fn energy_scale_ev(unit: &str) -> Option<(f64, bool)> {
    let (base, per_cell) = if let Some(b) = unit
        .strip_suffix("/atom")
        .or_else(|| unit.strip_suffix("/site"))
        .or_else(|| unit.strip_suffix("/cell"))
    {
        (b, true)
    } else {
        (unit, false)
    };
    let ev = match base {
        "eV" => 1.0,
        "meV" => 1e-3,
        "μeV" | "µeV" | "ueV" => 1e-6,
        "K" => 8.617_333_262e-5,
        "THz" => 4.135_667_696e-3,
        "GHz" => 4.135_667_696e-6,
        "cm⁻¹" | "cm^-1" => 1.239_841_984e-4,
        _ => return None,
    };
    Some((ev, per_cell))
}

pub(super) fn unit_dim(unit: &str) -> Option<ColumnDim> {
    if angular_scale(unit).is_some() {
        return Some(ColumnDim::Angle);
    }
    energy_scale_ev(unit).map(|(_, per_cell)| {
        if per_cell {
            ColumnDim::EnergyPerCell
        } else {
            ColumnDim::Energy
        }
    })
}

/// Infer the expected physical dimension of a target observable from its series kind.
pub(super) fn target_dim(cx: &PassCx, target: &str) -> Option<ColumnDim> {
    for s in cx.series.iter().filter(|s| s.slice.is_none()) {
        if s.name == target {
            return Some(match &s.kind {
                SeriesKind::VacuumDensity { .. } => ColumnDim::EnergyPerCell,
                SeriesKind::EndpointEnergy { .. }
                | SeriesKind::DispersionPoint { .. }
                | SeriesKind::Hopping { .. } => ColumnDim::Energy,
                SeriesKind::Weight { .. } | SeriesKind::WeightPoint { .. } => {
                    ColumnDim::Dimensionless
                }
            });
        }
        match &s.kind {
            SeriesKind::Hopping { dispersion, .. } if dispersion == target => {
                return Some(ColumnDim::Energy);
            }
            SeriesKind::Weight { weight, .. } if weight == target => {
                return Some(ColumnDim::Dimensionless);
            }
            _ => {}
        }
    }
    None
}

pub(super) fn column_scale(name: &str, unit: &str, units: &[String]) -> Result<f64, Undecided> {
    if let Some(factor) = angular_scale(unit) {
        return Ok(factor);
    }
    let (source, _) = energy_scale_ev(unit)
        .ok_or_else(|| unsupported(format!("unsupported unit `{unit}` for {name}")))?;
    let scales: Vec<_> = units
        .iter()
        .filter_map(|u| energy_scale_ev(u).map(|(ev, _)| ev))
        .collect();
    let [target] = scales.as_slice() else {
        return Err(unsupported(format!(
            "declare one energy scale in units for {name} ({unit})"
        )));
    };
    Ok(source / target)
}

pub(super) fn check_column_dim(cx: &PassCx, target: &str, p: &Params) -> Result<(), Undecided> {
    let Some(expected) = target_dim(cx, target) else {
        return Ok(());
    };
    let Some(col) = p.columns.iter().find(|c| c.name == p.column) else {
        return Ok(());
    };
    let Some(unit) = col.unit.as_deref() else {
        return Ok(());
    };
    let Some(actual) = unit_dim(unit) else {
        return Ok(());
    };
    let compatible = matches!(
        (expected, actual),
        (ColumnDim::Energy, ColumnDim::Energy)
            | (
                ColumnDim::EnergyPerCell,
                ColumnDim::Energy | ColumnDim::EnergyPerCell
            )
            | (ColumnDim::Angle, ColumnDim::Angle)
            | (ColumnDim::Dimensionless, ColumnDim::Dimensionless)
    );
    if !compatible {
        return Err(unsupported(format!(
            "column `{}` of `{}` has unit `{unit}`, which does not match the dimension of `{target}`",
            p.column, p.dataset
        )));
    }
    Ok(())
}

pub(super) fn load(cx: &PassCx, p: &Params) -> Result<Table, Undecided> {
    let (text, sha256) = read(cx, &p.file)?;
    let names: Vec<String> = p
        .columns
        .iter()
        .flat_map(|c| std::iter::once(c.name.clone()).chain(c.uncertainty.clone()))
        .collect();
    let mut rows =
        parse_rows(&text, &names).map_err(|why| unsupported(format!("`{}`: {why}", p.file)))?;
    for column in &p.columns {
        let Some(unit) = column.unit.as_deref() else {
            continue;
        };
        let scale = column_scale(&column.name, unit, &p.units)?;
        for name in std::iter::once(&column.name).chain(&column.uncertainty) {
            let index = names
                .iter()
                .position(|n| n == name)
                .expect("column in schema");
            for row in &mut rows {
                row[index] *= scale;
            }
        }
    }
    let correlations = p
        .columns
        .iter()
        .find(|c| c.name == p.column)
        .and_then(|c| c.correlations.as_deref())
        .map(|file| correlated(cx, file, rows.len()))
        .transpose()?;
    Ok(Table {
        names,
        rows,
        sha256,
        correlations,
    })
}

/// Where the value of a variable of the prediction comes from.
pub(super) enum Source {
    Column(usize),
    Fixed(f64),
    /// The parameter of this index among those being estimated.
    Free(usize),
}

/// A prediction tied to the rows of a table: which column or fixed value each of its
/// variables takes, and the columns of the measured value and of its uncertainty.
pub(super) struct Bound<'a> {
    pub(super) rows: &'a [Vec<f64>],
    pub(super) sources: Vec<Source>,
    /// The variable of the prediction each estimated parameter is.
    pub(super) free: Vec<usize>,
    pub(super) momentum: Momentum,
    pub(super) measured: usize,
    pub(super) uncertainty: usize,
    /// The variables set to estimates: the variable, the standard error of the estimate
    /// and its truncation shift.
    pub(super) given: Vec<(usize, f64, f64)>,
    /// The lower factor of the covariance of the estimates in `given`: its columns turn
    /// the slopes of the prediction into changes that are independent of each other.
    pub(super) mixing: Vec<Vec<f64>>,
    pub(super) correlations: Option<&'a Correlated>,
}

pub(super) fn bind<'a>(
    prediction: &Prediction,
    table: &'a Table,
    p: &Params,
    free: &[String],
    inputs: &[EstimatedInput],
) -> Result<Bound<'a>, Undecided> {
    let position = |name: &str| table.names.iter().position(|n| n == name);
    let measured = position(&p.column)
        .ok_or_else(|| missing(format!("`{}` has no column `{}`", p.dataset, p.column)))?;
    let uncertainty = p
        .columns
        .iter()
        .find(|c| c.name == p.column)
        .and_then(|c| c.uncertainty.as_deref())
        .and_then(position)
        .ok_or_else(|| missing(format!("the column `{}` states no uncertainty", p.column)))?;
    let fixed: BTreeMap<&str, f64> = p
        .at
        .iter()
        .map(|(name, written)| {
            number(written)
                .map(|value| (name.as_str(), value))
                .ok_or_else(|| unsupported(format!("`{name} = {written}` is not a finite number")))
        })
        .collect::<Result<_, _>>()?;
    let vars = prediction.vars();
    if let Some(name) = fixed.keys().find(|name| {
        !vars.iter().any(|v| v == *name)
            && !p
                .spreads
                .iter()
                .any(|(k, s)| s.as_str() == **name && fixed.contains_key(k.as_str()))
    }) {
        return Err(unsupported(format!(
            "`{}` does not depend on `{name}`, which `at` fixes",
            p.target
        )));
    }
    let free: Vec<usize> = free
        .iter()
        .map(|name| {
            vars.iter().position(|v| v == name).ok_or_else(|| {
                unsupported(format!(
                    "`{}` does not depend on `{name}`, so the data say nothing about it",
                    p.target
                ))
            })
        })
        .collect::<Result<_, _>>()?;
    let sources: Vec<Source> = vars
        .iter()
        .enumerate()
        .map(|(index, var)| {
            free.iter()
                .position(|at| *at == index)
                .map(Source::Free)
                .or_else(|| position(var).map(Source::Column))
                .or_else(|| fixed.get(var.as_str()).copied().map(Source::Fixed))
                .or_else(|| {
                    inputs
                        .iter()
                        .find(|input| input.parameter == *var)
                        .map(|input| Source::Fixed(input.value))
                })
                .ok_or_else(|| {
                    missing(format!(
                        "`{}` depends on `{var}`, which is neither a column of `{}` nor fixed by `at`",
                        p.target, p.dataset
                    ))
                })
        })
        .collect::<Result<_, _>>()?;
    let given = inputs
        .iter()
        .map(|input| {
            vars.iter()
                .position(|v| *v == input.parameter)
                .map(|var| {
                    (
                        var,
                        input.standard_error,
                        input.truncation_shift.unwrap_or(0.0),
                    )
                })
                .ok_or_else(|| {
                    unsupported(format!(
                        "`{}` does not depend on `{}`, which is taken from an estimate",
                        p.target, input.parameter
                    ))
                })
        })
        .collect::<Result<_, _>>()?;
    let covariance: Vec<Vec<f64>> = inputs
        .iter()
        .map(|a| {
            inputs
                .iter()
                .map(|b| {
                    if a.estimate == b.estimate {
                        a.standard_error * a.standard_error
                    } else {
                        a.covariances.get(&b.estimate).copied().unwrap_or(0.0)
                    }
                })
                .collect()
        })
        .collect();
    let mixing = cholesky(&covariance).ok_or((
        InconclusiveCause::Arithmetic,
        "the covariance of the estimates the statement takes is not positive definite".to_string(),
    ))?;
    let component = |name: &str| {
        position(name).ok_or_else(|| {
            missing(format!(
                "`{}` is a function of the momentum, and `{}` has no column `{name}`",
                p.target, p.dataset
            ))
        })
    };
    let momentum = match prediction {
        Prediction::Fourier { planar: false, .. } => Momentum::Line(component("k")?),
        Prediction::Fourier { planar: true, .. } => {
            Momentum::Plane(component("kx")?, component("ky")?)
        }
        _ => Momentum::None,
    };
    for c in &p.columns {
        let Some(unit) = &c.unit else { continue };
        let index = position(&c.name);
        let is_angle = match momentum {
            Momentum::None => false,
            Momentum::Line(i) => Some(i) == index,
            Momentum::Plane(i, j) => Some(i) == index || Some(j) == index,
        };
        if is_angle != angular_scale(unit).is_some() {
            return Err(unsupported(format!(
                "unit {unit} has the wrong dimension for {}",
                c.name
            )));
        }
    }
    if let Some((index, row)) = table
        .rows
        .iter()
        .enumerate()
        .find(|(_, row)| row[uncertainty] <= 0.0)
    {
        return Err(unsupported(format!(
            "row {} of `{}` states the uncertainty {}, which is not positive",
            index + 1,
            p.file,
            row[uncertainty]
        )));
    }
    Ok(Bound {
        rows: &table.rows,
        sources,
        free,
        momentum,
        measured,
        uncertainty,
        given,
        mixing,
        correlations: table.correlations.as_ref(),
    })
}

/// The columns that give the momentum of a row.
#[derive(Debug, Clone, Copy)]
pub(super) enum Momentum {
    None,
    /// The column `k` of a chain or a strip.
    Line(usize),
    /// The columns `kx` and `ky`, along the two translations of the lattice.
    Plane(usize, usize),
}

/// What the rows say about a prediction at given values of the estimated parameters.
pub(super) struct Residuals {
    pub(super) chi2_data: f64,
    pub(super) chi2_total: f64,
    /// `Σ ln(1 + δ²/σ²)`: what the wider Gaussian of the theory diagnostic adds to minus
    /// twice the logarithm of the likelihood.
    pub(super) widening: f64,
    /// `ln det(1 + GᵀG/σ²)`: what the uncertainty of the estimated parameters, common to
    /// all rows, adds to minus twice the logarithm of the likelihood with the uncertainty
    /// of the data alone. It is part of `widening` as well.
    pub(super) spread: f64,
    pub(super) largest_uncertainty: f64,
    pub(super) largest_diagnostic: f64,
    /// For each estimated parameter, the largest change of the prediction over the rows
    /// when the parameter moves by its standard error.
    pub(super) contributions: Vec<f64>,
    pub(super) worst_row: usize,
    pub(super) worst_pull: f64,
}

impl Bound<'_> {
    fn point(&self, row: &[f64], theta: &[f64]) -> Vec<f64> {
        self.sources
            .iter()
            .map(|source| match source {
                Source::Column(at) => row[*at],
                Source::Fixed(value) => *value,
                Source::Free(at) => theta[*at],
            })
            .collect()
    }

    fn k(&self, row: &[f64]) -> [f64; 2] {
        match self.momentum {
            Momentum::None => [0.0, 0.0],
            Momentum::Line(at) => [row[at], 0.0],
            Momentum::Plane(x, y) => [row[x], row[y]],
        }
    }

    pub(super) fn residuals(
        &self,
        prediction: &Prediction,
        theta: &[f64],
    ) -> Result<Residuals, Undecided> {
        // For a single scalar prediction backed by a deterministic certified error radius
        // `R` (`value ± R`), profile `χ²(μ) = (y − μ·1)ᵀ C⁻¹ (y − μ·1)` over the shared
        // admissible interval `μ ∈ [value − R, value + R]` instead of treating `R` as
        // independent per-row Gaussian noise.
        if let Prediction::Number {
            value,
            bound: Some(radius),
            ..
        } = *prediction
        {
            let mut pulls_raw = Vec::with_capacity(self.rows.len());
            let mut inv_sigma = Vec::with_capacity(self.rows.len());
            let mut largest_uncertainty = 0.0_f64;
            let mut worst_row = 0usize;
            let mut worst_pull = 0.0_f64;
            for (index, row) in self.rows.iter().enumerate() {
                let sigma = row[self.uncertainty];
                let pull = (row[self.measured] - value) / sigma;
                if !pull.is_finite() {
                    return Err((
                        InconclusiveCause::Arithmetic,
                        format!("residual is not finite at row {}", index + 1),
                    ));
                }
                pulls_raw.push(pull);
                inv_sigma.push(1.0 / sigma);
                largest_uncertainty = largest_uncertainty.max(sigma);
                if pull.abs() > worst_pull.abs() {
                    (worst_row, worst_pull) = (index + 1, pull);
                }
            }
            let p = self.whiten(pulls_raw);
            let u = self.whiten(inv_sigma);
            let chi2_data: f64 = p.iter().map(|x| x * x).sum();
            let uu: f64 = u.iter().map(|x| x * x).sum();
            let pu: f64 = p.iter().zip(&u).map(|(a, b)| a * b).sum();
            let delta = if uu > 0.0 {
                (pu / uu).clamp(-radius, radius)
            } else {
                0.0
            };
            let chi2_total: f64 = p.iter().zip(&u).map(|(a, b)| (a - delta * b).powi(2)).sum();
            return Ok(Residuals {
                chi2_data,
                chi2_total,
                widening: 0.0,
                spread: 0.0,
                largest_uncertainty,
                largest_diagnostic: radius,
                contributions: vec![0.0; self.given.len()],
                worst_row,
                worst_pull,
            });
        }
        let top = prediction.top();
        let mut out = Residuals {
            chi2_data: 0.0,
            chi2_total: 0.0,
            widening: 0.0,
            spread: 0.0,
            largest_uncertainty: 0.0,
            largest_diagnostic: 0.0,
            contributions: vec![0.0; self.given.len()],
            worst_row: 0,
            worst_pull: 0.0,
        };
        let mut common_data = Common::new(self.given.len());
        let mut common_total = Common::new(self.given.len());
        let mut scaled: Vec<(f64, f64, Vec<f64>)> = Vec::new();
        for (index, row) in self.rows.iter().enumerate() {
            let sigma = row[self.uncertainty];
            let point = self.point(row, theta);
            let k = self.k(row);
            let (value, own) = prediction.eval(&point, k, top);
            let slopes: Vec<f64> = self
                .given
                .iter()
                .map(|(var, _, _)| prediction.slope(&point, k, *var))
                .collect();
            let changes: Vec<f64> = (0..slopes.len())
                .map(|j| {
                    (j..slopes.len())
                        .map(|i| slopes[i] * self.mixing[i][j])
                        .sum()
                })
                .collect();
            let diagnostic = slopes
                .iter()
                .zip(&self.given)
                .fold(own * own, |sum, (slope, (_, _, shift))| {
                    sum + (slope * shift).powi(2)
                })
                .sqrt();
            for ((largest, slope), (_, error, _)) in
                out.contributions.iter_mut().zip(&slopes).zip(&self.given)
            {
                *largest = largest.max((slope * error).abs());
            }
            if !value.is_finite() {
                return Err((
                    InconclusiveCause::Arithmetic,
                    format!("the prediction is not finite at row {}", index + 1),
                ));
            }
            let residual = row[self.measured] - value;
            let pull = residual / sigma;
            out.chi2_data += pull * pull;
            let widened = sigma * sigma + diagnostic * diagnostic;
            if !(widened.is_finite() && sigma * sigma > 0.0) {
                return Err((
                    InconclusiveCause::Arithmetic,
                    format!(
                        "the square of the uncertainty at row {} is outside the range of the arithmetic",
                        index + 1
                    ),
                ));
            }
            out.chi2_total += residual * residual / widened;
            out.widening += (diagnostic / sigma).powi(2).ln_1p();
            scaled.push((
                pull,
                (diagnostic / sigma).powi(2),
                changes.iter().map(|change| change / sigma).collect(),
            ));
            common_data.add(&changes, residual, sigma * sigma);
            common_total.add(&changes, residual, widened);
            out.largest_uncertainty = out.largest_uncertainty.max(sigma);
            out.largest_diagnostic = out.largest_diagnostic.max(diagnostic);
            if pull.abs() > out.worst_pull.abs() {
                (out.worst_row, out.worst_pull) = (index + 1, pull);
            }
            if !(out.chi2_data.is_finite()
                && out.chi2_total.is_finite()
                && out.widening.is_finite())
            {
                return Err((
                    InconclusiveCause::Arithmetic,
                    format!("χ² is not finite from row {} on", index + 1),
                ));
            }
        }
        let closed = |common: Common| {
            common.close().ok_or_else(|| {
                (
                    InconclusiveCause::Arithmetic,
                    "χ² with the uncertainty of the estimated parameters is not finite".to_string(),
                )
            })
        };
        let (less, spread) = closed(common_data)?;
        out.chi2_data = (out.chi2_data - less).max(0.0);
        out.spread = spread;
        let (less, spread) = closed(common_total)?;
        out.chi2_total = (out.chi2_total - less).max(0.0);
        out.widening += spread;
        if let Some(correlations) = self.correlations {
            let pulls: Vec<f64> = scaled.iter().map(|(pull, _, _)| *pull).collect();
            let mut matrix = correlations.matrix.clone();
            let found = quadratic(&matrix, &pulls).and_then(|(_, base)| {
                for (i, (_, _, a)) in scaled.iter().enumerate() {
                    for (j, (_, _, b)) in scaled.iter().enumerate() {
                        matrix[i][j] += a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
                    }
                }
                let (chi2_data, with_inputs) = quadratic(&matrix, &pulls)?;
                for (i, (_, widened, _)) in scaled.iter().enumerate() {
                    matrix[i][i] += widened;
                }
                let (chi2_total, with_theory) = quadratic(&matrix, &pulls)?;
                Some((
                    chi2_data,
                    chi2_total,
                    with_inputs - base,
                    with_theory - base,
                ))
            });
            let Some((chi2_data, chi2_total, spread, widening)) = found else {
                return Err((
                    InconclusiveCause::Arithmetic,
                    "χ² with the correlations of the rows is not finite".to_string(),
                ));
            };
            out.chi2_data = chi2_data;
            out.chi2_total = chi2_total;
            out.spread = spread.max(0.0);
            out.widening = widening.max(0.0);
        }
        Ok(out)
    }

    /// The vector over the rows in the basis where the rows are uncorrelated, given in
    /// units of the uncertainty of each row.
    fn whiten(&self, mut pulls: Vec<f64>) -> Vec<f64> {
        if let Some(correlations) = self.correlations {
            forward(&correlations.factor, &mut pulls);
        }
        pulls
    }

    fn profiled_pulls(&self, prediction: &Prediction, theta: &[f64]) -> Vec<f64> {
        let n = self.given.len();
        let mut columns = vec![Vec::with_capacity(self.rows.len()); n];
        let mut residuals = Vec::with_capacity(self.rows.len());
        for row in self.rows {
            let sigma = row[self.uncertainty];
            let point = self.point(row, theta);
            let k = self.k(row);
            let (value, _) = prediction.eval(&point, k, 0);
            residuals.push((row[self.measured] - value) / sigma);
            for col in &mut columns {
                col.push(0.);
            }
            for (i, (var, _, _)) in self.given.iter().enumerate() {
                let slope = prediction.slope(&point, k, *var) / sigma;
                for (col, &factor) in columns.iter_mut().zip(&self.mixing[i]) {
                    *col.last_mut().unwrap() += slope * factor;
                }
            }
        }
        let mut pulls = self.whiten(residuals);
        let columns: Vec<_> = columns.into_iter().map(|v| self.whiten(v)).collect();
        let mut shared = Common::new(n);
        for (i, &r) in pulls.iter().enumerate() {
            let shifts: Vec<_> = columns.iter().map(|v| v[i]).collect();
            shared.add(&shifts, r, 1.);
        }
        for (j, row) in shared.matrix.iter_mut().enumerate() {
            row[j] += 1.;
        }
        let Some(offsets) = solve(shared.matrix, shared.vector) else {
            return vec![f64::NAN; pulls.len() + n];
        };
        for (col, offset) in columns.iter().zip(&offsets) {
            for (pull, change) in pulls.iter_mut().zip(col) {
                *pull -= offset * change;
            }
        }
        pulls.extend(offsets);
        pulls
    }

    /// `Σ r²/σ²` at `theta`, or `rᵀC⁻¹r` where the rows are correlated.
    pub(super) fn chi2(&self, prediction: &Prediction, theta: &[f64]) -> f64 {
        if !self.given.is_empty() {
            return self
                .profiled_pulls(prediction, theta)
                .iter()
                .map(|r| r * r)
                .sum();
        }
        let pulls = self
            .rows
            .iter()
            .map(|row| {
                let (value, _) = prediction.eval(&self.point(row, theta), self.k(row), 0);
                (row[self.measured] - value) / row[self.uncertainty]
            })
            .collect();
        self.whiten(pulls).iter().map(|pull| pull * pull).sum()
    }

    /// The normal equations of the linearized problem at `theta`: `JᵀJ` and `Jᵀr` with
    /// `r` the residuals and `J` the derivatives of the prediction, both in units of the
    /// uncertainty of each row and in the basis where the rows are uncorrelated.
    pub(super) fn normal(
        &self,
        prediction: &Prediction,
        theta: &[f64],
    ) -> (Vec<Vec<f64>>, Vec<f64>) {
        let n = theta.len();
        let (pulls, slopes) = if self.given.is_empty() {
            let mut pulls = Vec::with_capacity(self.rows.len());
            let mut slopes = vec![Vec::with_capacity(self.rows.len()); n];
            for row in self.rows {
                let sigma = row[self.uncertainty];
                let point = self.point(row, theta);
                let k = self.k(row);
                let (value, _) = prediction.eval(&point, k, 0);
                pulls.push((row[self.measured] - value) / sigma);
                for (column, var) in slopes.iter_mut().zip(&self.free) {
                    column.push(prediction.slope(&point, k, *var) / sigma);
                }
            }
            let pulls = self.whiten(pulls);
            let slopes: Vec<Vec<f64>> = slopes.into_iter().map(|c| self.whiten(c)).collect();
            (pulls, slopes)
        } else {
            let pulls = self.profiled_pulls(prediction, theta);
            let slopes = (0..n)
                .map(|j| {
                    let h = f64::EPSILON.cbrt() * theta[j].abs().max(1.);
                    let mut x = theta.to_vec();
                    x[j] -= h;
                    let left = self.profiled_pulls(prediction, &x);
                    x[j] += 2. * h;
                    let right = self.profiled_pulls(prediction, &x);
                    left.iter()
                        .zip(right)
                        .map(|(a, b)| (a - b) / (2. * h))
                        .collect()
                })
                .collect();
            (pulls, slopes)
        };
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let matrix = slopes
            .iter()
            .map(|a| slopes.iter().map(|b| dot(a, b)).collect())
            .collect();
        let vector = slopes.iter().map(|a| dot(a, &pulls)).collect();
        (matrix, vector)
    }

    /// Whether every free parameter in `theta` is locally identifiable (the Gauss–Newton
    /// normal matrix `JᵀJ` is strictly positive definite with scale-relative Cholesky pivots).
    pub(super) fn identifiable(&self, prediction: &Prediction, theta: &[f64]) -> bool {
        if theta.is_empty() {
            return true;
        }
        let (matrix, _) = self.normal(prediction, theta);
        let max_diag = matrix
            .iter()
            .enumerate()
            .map(|(i, row)| row[i])
            .fold(0.0_f64, f64::max);
        if !max_diag.is_finite() || max_diag <= 1e-12 {
            return false;
        }
        let tol = 1e-10 * max_diag;
        if matrix
            .iter()
            .enumerate()
            .any(|(i, row)| !row[i].is_finite() || row[i] <= tol)
        {
            return false;
        }
        let Some(factor) = cholesky(&matrix) else {
            return false;
        };
        factor
            .iter()
            .enumerate()
            .all(|(i, row)| row[i].is_finite() && row[i] * row[i] > tol)
    }

    /// Coordinate pattern-search optimization of a general smooth objective `obj(theta)`
    /// (such as `chi2_data + spread` or `chi2_total + widening`), seeded from `starts`.
    pub(super) fn minimize_objective(
        &self,
        starts: &[Vec<f64>],
        obj: impl Fn(&[f64]) -> Option<f64>,
    ) -> Option<(Vec<f64>, f64)> {
        let mut best: Option<(Vec<f64>, f64)> = None;
        for start in starts {
            let Some(mut val) = obj(start) else {
                continue;
            };
            if !val.is_finite() {
                continue;
            }
            let mut x = start.clone();
            let mut step = 0.25_f64;
            while step >= 1e-9 {
                let mut improved = false;
                for j in 0..x.len() {
                    let base = x[j];
                    for dir in [-1.0, 1.0] {
                        x[j] = base + dir * step;
                        if let Some(cand) = obj(&x)
                            && cand.is_finite()
                            && cand < val - 1e-14
                        {
                            val = cand;
                            improved = true;
                            break;
                        }
                        x[j] = base;
                    }
                }
                if !improved {
                    step *= 0.5;
                }
            }
            if best.as_ref().is_none_or(|(_, b)| val < *b) {
                best = Some((x, val));
            }
        }
        best
    }

    /// A local minimum of χ² reached from `start` by damped Gauss–Newton steps, with the
    /// parameter `frozen` held at its starting value. `None` where χ² is not finite at
    /// `start` or the steps end before the gradient, in units of the curvature, falls
    /// below the size of χ².
    pub(super) fn minimize(
        &self,
        prediction: &Prediction,
        start: &[f64],
        frozen: Option<usize>,
    ) -> Option<(Vec<f64>, f64)> {
        let active: Vec<usize> = (0..start.len()).filter(|j| Some(*j) != frozen).collect();
        let mut theta = start.to_vec();
        let mut chi2 = self.chi2(prediction, &theta);
        if !chi2.is_finite() {
            return None;
        }
        let mut damping = 1e-3;
        for _ in 0..200 {
            let (matrix, vector) = self.normal(prediction, &theta);
            let mut moved = false;
            while damping <= 1e12 && !active.is_empty() {
                let damped: Vec<Vec<f64>> = active
                    .iter()
                    .map(|i| {
                        active
                            .iter()
                            .map(|j| {
                                if i == j {
                                    matrix[*i][*i] + damping * matrix[*i][*i].max(1e-12)
                                } else {
                                    matrix[*i][*j]
                                }
                            })
                            .collect()
                    })
                    .collect();
                let rhs: Vec<f64> = active.iter().map(|i| vector[*i]).collect();
                let trial = solve(damped, rhs).map(|step| {
                    let mut trial = theta.clone();
                    for (at, d) in active.iter().zip(step) {
                        trial[*at] += d;
                    }
                    trial
                });
                let reached = trial
                    .map(|trial| (self.chi2(prediction, &trial), trial))
                    .filter(|(value, _)| value.is_finite() && *value <= chi2);
                let Some((value, trial)) = reached else {
                    damping *= 10.0;
                    continue;
                };
                let size = theta
                    .iter()
                    .zip(&trial)
                    .map(|(a, b)| (a - b).abs() / (1.0 + a.abs()))
                    .fold(0.0, f64::max);
                theta = trial;
                chi2 = value;
                damping = (damping / 10.0).max(1e-12);
                moved = true;
                if size <= 1e-12 {
                    return self
                        .stationary(prediction, &theta, &active, chi2)
                        .then_some((theta, chi2));
                }
                break;
            }
            if !moved {
                break;
            }
        }
        self.stationary(prediction, &theta, &active, chi2)
            .then_some((theta, chi2))
    }

    /// The distinct local minima of χ² in `n` parameters reached from every point of the
    /// grid of starting values [`STARTS`] in each parameter.
    pub(super) fn minima(&self, prediction: &Prediction, n: usize) -> Vec<(Vec<f64>, f64)> {
        let mut minima: Vec<(Vec<f64>, f64)> = Vec::new();
        for index in 0..STARTS.len().pow(n as u32) {
            let start: Vec<f64> = (0..n)
                .map(|j| STARTS[index / STARTS.len().pow(j as u32) % STARTS.len()])
                .collect();
            let Some((theta, chi2)) = self.minimize(prediction, &start, None) else {
                continue;
            };
            let known = minima.iter().any(|(other, _)| {
                other
                    .iter()
                    .zip(&theta)
                    .all(|(a, b)| (a - b).abs() <= 1e-6 * (1.0 + a.abs()))
            });
            if !known {
                minima.push((theta, chi2));
            }
        }
        minima
    }

    /// Whether the decrease of χ² a further step along any active parameter promises,
    /// `(Jᵀr)ᵢ² / (JᵀJ)ᵢᵢ`, is negligible against χ².
    fn stationary(
        &self,
        prediction: &Prediction,
        theta: &[f64],
        active: &[usize],
        chi2: f64,
    ) -> bool {
        let (matrix, vector) = self.normal(prediction, theta);
        active.iter().all(|i| {
            let promised = vector[*i] * vector[*i] / matrix[*i][*i].max(1e-300);
            promised <= 1e-9 * (1.0 + chi2)
        })
    }
}
