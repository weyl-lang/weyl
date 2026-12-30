//! Numerical Target Intermediate Representation (TIR) and reference interpreter
//! (zero certificate coupling).

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use weyl_canonical::{PauliAxis, PauliWord, Phase};
use weyl_num::Rational;
use weyl_types::Err;

pub mod affine;
pub mod sdp;
pub use affine::AffineMap;

/// Numerical floating-point precision for TIR kernels.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Precision {
    #[default]
    F64,
    DoubleDouble,
}

/// Physical basis family of a finite Hilbert space or symmetry sector.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BasisKind {
    #[default]
    Qubit,
    Fock,
    Spin,
    Qudit,
}

/// Basis of a symmetry/stabilizer sector for matrix-free `MatVec`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SectorBasis {
    pub n_qubits: u32,
    pub label: String,
    /// Explicitly enumerated computational-basis bitstrings spanning the sector.
    pub states: Vec<u64>,
    #[serde(default)]
    pub kind: BasisKind,
}

impl SectorBasis {
    pub fn full(n_qubits: u32) -> Self {
        assert!(
            n_qubits < 64,
            "SectorBasis::full qubit count {n_qubits} overflows"
        );
        let dim = 1u64 << n_qubits;
        Self {
            n_qubits,
            label: format!("full({n_qubits}q)"),
            states: (0..dim).collect(),
            kind: BasisKind::Qubit,
        }
    }

    pub fn dim(&self) -> usize {
        self.states.len()
    }
}

/// Single weighted Pauli operator term in a TIR `MatVec` kernel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PauliTerm {
    pub coeff: Rational,
    pub phase: Phase,
    pub word: PauliWord,
}

/// Verified numerical kernel IR for a cluster operator (fermions, bosons, and spins).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterOperator {
    /// The source effective Hamiltonian and this coefficient's basis label.
    pub source: String,
    pub label: String,
    pub modes: Vec<String>,
    /// Boson modes of a mixed cluster, indexed by boson mode number.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bose_modes: Vec<String>,
    /// Spins of the cluster with their `2S`, indexed by spin number.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spins: Vec<(String, u16)>,
    /// Normal-ordered monomials. Lists follow written operator order.
    pub terms: Vec<ClusterMonomial>,
}

/// `(re + i·im) c†_{create…} c_{annihilate…} Π (a†_mode)^cre (a_mode)^ann Π E_{shift,m}`,
/// boson factors `(mode, cre, ann)` by ascending mode after the fermions, then spin
/// factors `(spin, shift, 2m)` standing for `(S⁺)^shift Π_m` (`(S⁻)^{−shift} Π_m` when
/// `shift < 0`) by ascending spin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterMonomial {
    pub create: Vec<u32>,
    pub annihilate: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bose: Vec<(u32, u16, u16)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spin: Vec<(u32, i16, i16)>,
    pub re: Rational,
    pub im: Rational,
}

/// A finite `f64` matrix entry explicitly marked as a floating-point approximation
/// (never an exact compiler rational).
///
/// Equality and hashing are canonicalized on IEEE-754 bits with `-0.0` normalized to `+0.0`.
#[derive(Debug, Copy, Clone, Serialize)]
#[serde(transparent)]
pub struct ApproxF64(f64);

impl ApproxF64 {
    /// Construct a finite floating-point entry; returns `None` for `NaN` or `±inf`.
    pub fn new(value: f64) -> Option<Self> {
        if !value.is_finite() {
            return None;
        }
        Some(Self(if value == 0.0 { 0.0 } else { value }))
    }

    pub fn get(self) -> f64 {
        self.0
    }

    #[inline]
    fn canonical_bits(self) -> u64 {
        if self.0 == 0.0 {
            0.0f64.to_bits()
        } else {
            self.0.to_bits()
        }
    }
}

impl PartialEq for ApproxF64 {
    fn eq(&self, other: &Self) -> bool {
        self.canonical_bits() == other.canonical_bits()
    }
}

impl Eq for ApproxF64 {}

impl std::hash::Hash for ApproxF64 {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.canonical_bits().hash(state);
    }
}

impl std::fmt::Display for ApproxF64 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl<'de> Deserialize<'de> for ApproxF64 {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = f64::deserialize(deserializer)?;
        Self::new(value).ok_or_else(|| {
            serde::de::Error::custom("ApproxF64 entry must be finite (not NaN or infinity)")
        })
    }
}

/// Entries of a [`TirKernel::SparseMatrix`], strictly distinguishing exact rational
/// matrix elements from explicitly approximate `f64` matrix elements.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "triples", rename_all = "snake_case")]
pub enum SparseEntries {
    /// Exact arbitrary-precision rational `(row, col, value)` triples.
    Exact(Vec<(usize, usize, Rational)>),
    /// Explicitly approximate finite `f64` `(row, col, value)` triples (for example,
    /// orthonormal boson/spin ladder factors containing irrational square roots).
    ApproxF64(Vec<(usize, usize, ApproxF64)>),
}

impl SparseEntries {
    pub fn len(&self) -> usize {
        match self {
            Self::Exact(entries) => entries.len(),
            Self::ApproxF64(entries) => entries.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_exact(&self) -> bool {
        matches!(self, Self::Exact(_))
    }

    pub fn kind_label(&self) -> &'static str {
        match self {
            Self::Exact(_) => "exact",
            Self::ApproxF64(_) => "approx_f64",
        }
    }

    /// Iterate over `(row, col, f64_value)` triples for numerical execution.
    pub fn iter_f64(&self) -> SparseEntriesF64Iter<'_> {
        match self {
            Self::Exact(entries) => SparseEntriesF64Iter::Exact(entries.iter()),
            Self::ApproxF64(entries) => SparseEntriesF64Iter::ApproxF64(entries.iter()),
        }
    }
}

/// Iterator over `(row, col, f64)` triples produced by [`SparseEntries::iter_f64`].
#[derive(Debug, Clone)]
pub enum SparseEntriesF64Iter<'a> {
    Exact(std::slice::Iter<'a, (usize, usize, Rational)>),
    ApproxF64(std::slice::Iter<'a, (usize, usize, ApproxF64)>),
}

impl Iterator for SparseEntriesF64Iter<'_> {
    type Item = (usize, usize, f64);

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Exact(it) => it.next().map(|(r, c, v)| (*r, *c, v.to_f64())),
            Self::ApproxF64(it) => it.next().map(|(r, c, v)| (*r, *c, v.get())),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Exact(it) => it.size_hint(),
            Self::ApproxF64(it) => it.size_hint(),
        }
    }
}

impl ExactSizeIterator for SparseEntriesF64Iter<'_> {}

/// Verified numerical kernel IR.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TirKernel {
    /// Sparse affine map with named coordinates, used by reductions and SDP blocks.
    AffineMap(AffineMap),
    /// Matrix-free Hamiltonian action $H \cdot v$ (for Lanczos / ED reference).
    MatVec {
        basis: SectorBasis,
        terms: Vec<PauliTerm>,
        precision: Precision,
    },
    /// Real-symmetric or general sparse matrix kernel on an arbitrary finite basis
    /// (fermions, bosons, spin-S, qudits, or symmetry-reduced sectors), with entries
    /// explicitly typed as either exact rationals or finite `f64` approximations.
    SparseMatrix {
        label: String,
        basis_kind: BasisKind,
        dim: usize,
        /// Sparse `(row, col, value)` triples (0-based, `< dim`).
        entries: SparseEntries,
        precision: Precision,
    },
    /// Univariate exact rational power series table carrying its static error grade.
    SeriesTable {
        var: String,
        coeffs: Vec<Rational>,
        err: Err,
    },
    /// Multivariate exact rational power series: the nonzero coefficients by exponent
    /// vector over `vars`, sorted by total degree and then by exponents, descending.
    MultiSeriesTable {
        vars: Vec<String>,
        terms: Vec<(Vec<u32>, Rational)>,
        err: Err,
    },
    /// A scalar coefficient multiplying the recorded cluster operator.
    /// Together these kernels reconstruct the perturbative correction to H₀.
    OperatorSeries {
        operator: ClusterOperator,
        vars: Vec<String>,
        terms: Vec<(Vec<u32>, Rational)>,
        err: Err,
    },
}

/// Unified read-only view over any series-bearing [`TirKernel`] variant
/// (`SeriesTable`, `MultiSeriesTable`, or `OperatorSeries`).
#[derive(Debug, Clone, Copy)]
pub struct SeriesView<'a> {
    kind: SeriesViewKind<'a>,
    err: &'a Err,
    operator: Option<&'a ClusterOperator>,
}

#[derive(Debug, Clone, Copy)]
enum SeriesViewKind<'a> {
    Univariate {
        var: &'a str,
        coeffs: &'a [Rational],
    },
    Multivariate {
        vars: &'a [String],
        terms: &'a [(Vec<u32>, Rational)],
    },
}

/// Iterator over `(exponents, &coeff)` pairs yielded by [`SeriesView::terms_iter`].
#[derive(Debug, Clone)]
pub enum SeriesTermsIter<'a> {
    Univariate {
        coeffs: std::iter::Enumerate<std::slice::Iter<'a, Rational>>,
    },
    Multivariate {
        terms: std::slice::Iter<'a, (Vec<u32>, Rational)>,
    },
}

impl<'a> Iterator for SeriesTermsIter<'a> {
    type Item = (Vec<u32>, &'a Rational);

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Univariate { coeffs } => coeffs
                .next()
                .map(|(order, coeff)| (vec![order as u32], coeff)),
            Self::Multivariate { terms } => terms.next().map(|(exps, coeff)| (exps.clone(), coeff)),
        }
    }
}

impl<'a> SeriesView<'a> {
    /// Variable names in coordinate order.
    pub fn vars(&self) -> Vec<&'a str> {
        match self.kind {
            SeriesViewKind::Univariate { var, .. } => vec![var],
            SeriesViewKind::Multivariate { vars, .. } => vars.iter().map(String::as_str).collect(),
        }
    }

    /// Number of expansion variables.
    pub fn arity(&self) -> usize {
        match self.kind {
            SeriesViewKind::Univariate { .. } => 1,
            SeriesViewKind::Multivariate { vars, .. } => vars.len(),
        }
    }

    /// Static error grade attached to the series.
    pub fn err(&self) -> &'a Err {
        self.err
    }

    /// Cluster operator multiplied by this series when it came from `OperatorSeries`.
    pub fn operator(&self) -> Option<&'a ClusterOperator> {
        self.operator
    }

    /// Whether this view represents an `OperatorSeries` coefficient.
    pub fn is_operator(&self) -> bool {
        self.operator.is_some()
    }

    /// Iterate over every `(exponents, coefficient)` term in canonical representation.
    pub fn terms_iter(&self) -> SeriesTermsIter<'a> {
        match self.kind {
            SeriesViewKind::Univariate { coeffs, .. } => SeriesTermsIter::Univariate {
                coeffs: coeffs.iter().enumerate(),
            },
            SeriesViewKind::Multivariate { terms, .. } => SeriesTermsIter::Multivariate {
                terms: terms.iter(),
            },
        }
    }

    /// Shape and finite-coefficient invariants for numerical evaluation.
    pub fn validate(&self) -> Result<(), String> {
        match self.kind {
            SeriesViewKind::Univariate { coeffs, .. } => {
                if coeffs.iter().any(|c| !c.to_f64().is_finite()) {
                    return Err("a coefficient is not finite in f64".into());
                }
            }
            SeriesViewKind::Multivariate { vars, terms } => {
                if terms
                    .iter()
                    .any(|(exponents, _)| exponents.len() != vars.len())
                {
                    return Err("each monomial must have one exponent per variable".into());
                }
                if terms.iter().any(|(_, c)| !c.to_f64().is_finite()) {
                    return Err("a coefficient is not finite in f64".into());
                }
            }
        }
        Ok(())
    }

    /// Evaluate the series at a floating-point coordinate `point` (`point.len() == self.arity()`).
    pub fn eval_f64_at(&self, point: &[f64]) -> Option<f64> {
        if point.len() != self.arity()
            || point.iter().any(|x| !x.is_finite())
            || self.validate().is_err()
        {
            return None;
        }
        let sum = match self.kind {
            SeriesViewKind::Univariate { coeffs, .. } => {
                let x = point[0];
                let mut acc = 0.0f64;
                for c in coeffs.iter().rev() {
                    acc = acc * x + c.to_f64();
                }
                acc
            }
            SeriesViewKind::Multivariate { terms, .. } => {
                let mut acc = 0.0f64;
                for (exponents, coefficient) in terms {
                    let mut product = 1.0f64;
                    for (exponent, x) in exponents.iter().zip(point) {
                        for _ in 0..*exponent {
                            product *= x;
                        }
                    }
                    acc += coefficient.to_f64() * product;
                }
                acc
            }
        };
        sum.is_finite().then_some(sum)
    }

    /// Univariate power series along the ray `vars = t · direction`, through `max_degree`.
    pub fn along_ray(&self, direction: &[Rational], max_degree: u32) -> Option<Vec<Rational>> {
        if direction.len() != self.arity() {
            return None;
        }
        let mut out = vec![Rational::zero(); max_degree as usize + 1];
        match self.kind {
            SeriesViewKind::Univariate { coeffs, .. } => {
                let d = &direction[0];
                let mut pow_d = Rational::one();
                for (degree, c) in coeffs.iter().enumerate() {
                    if degree > max_degree as usize {
                        break;
                    }
                    if !c.is_zero() {
                        out[degree] = &out[degree] + &(c * &pow_d);
                    }
                    pow_d = &pow_d * d;
                }
            }
            SeriesViewKind::Multivariate { vars, terms } => {
                for (exps, c) in terms {
                    if exps.len() != vars.len() {
                        return None;
                    }
                    let degree: u64 = exps.iter().map(|&e| u64::from(e)).sum();
                    if degree > u64::from(max_degree) {
                        continue;
                    }
                    let mut value = c.clone();
                    for (d, &e) in direction.iter().zip(exps) {
                        for _ in 0..e {
                            value = &value * d;
                        }
                    }
                    out[degree as usize] = &out[degree as usize] + &value;
                }
            }
        }
        Some(out)
    }

    /// Format the series in human-readable polynomial + remainder form.
    pub fn format(&self) -> String {
        let vars = self.vars();
        let parts: Vec<String> = self
            .terms_iter()
            .filter(|(_, c)| !c.is_zero())
            .map(|(exps, c)| {
                let mono: Vec<String> = vars
                    .iter()
                    .zip(&exps)
                    .filter(|(_, e)| **e > 0)
                    .map(|(v, &e)| {
                        if e == 1 {
                            (*v).to_string()
                        } else {
                            format!("{v}^{e}")
                        }
                    })
                    .collect();
                if mono.is_empty() {
                    c.to_string()
                } else {
                    format!("({c})·{}", mono.join("·"))
                }
            })
            .collect();
        let poly = if parts.is_empty() {
            "0".to_string()
        } else {
            parts.join(" + ")
        };
        if self.err.is_exact() {
            poly
        } else {
            format!("{poly} + {}", self.err)
        }
    }
}

impl TirKernel {
    /// Unified read-only view for any series-bearing kernel (`SeriesTable`,
    /// `MultiSeriesTable`, or `OperatorSeries`).
    pub fn series_view(&self) -> Option<SeriesView<'_>> {
        match self {
            Self::SeriesTable { var, coeffs, err } => Some(SeriesView {
                kind: SeriesViewKind::Univariate { var, coeffs },
                err,
                operator: None,
            }),
            Self::MultiSeriesTable { vars, terms, err } => Some(SeriesView {
                kind: SeriesViewKind::Multivariate { vars, terms },
                err,
                operator: None,
            }),
            Self::OperatorSeries {
                operator,
                vars,
                terms,
                err,
            } => Some(SeriesView {
                kind: SeriesViewKind::Multivariate { vars, terms },
                err,
                operator: Some(operator),
            }),
            Self::AffineMap(_) | Self::MatVec { .. } | Self::SparseMatrix { .. } => None,
        }
    }

    /// Expansion variable names if this kernel is a series variant.
    pub fn series_vars(&self) -> Option<Vec<&str>> {
        self.series_view().map(|view| view.vars())
    }

    /// Static error grade attached to this kernel, when present.
    pub fn err(&self) -> Option<&Err> {
        match self {
            Self::AffineMap(map) => Some(&map.err),
            _ => self.series_view().map(|view| view.err()),
        }
    }

    /// Iterate over `(exponents, &coeff)` pairs for any series variant.
    pub fn terms_iter(&self) -> Option<SeriesTermsIter<'_>> {
        self.series_view().map(|view| view.terms_iter())
    }

    /// Shape invariants required by numerical execution.
    pub fn validate_numerical_shape(&self) -> Result<(), String> {
        if let Self::OperatorSeries { operator, .. } = self {
            for term in &operator.terms {
                if term
                    .create
                    .iter()
                    .chain(&term.annihilate)
                    .any(|mode| *mode as usize >= operator.modes.len())
                {
                    return Err("a fermion operator acts outside the declared modes".into());
                }
                if term
                    .bose
                    .iter()
                    .any(|&(mode, _, _)| mode as usize >= operator.bose_modes.len())
                {
                    return Err("a boson operator acts outside the declared modes".into());
                }
                for &(spin, shift, m2) in &term.spin {
                    let Some((_, two_s)) = operator.spins.get(spin as usize) else {
                        return Err("a spin operator acts outside the declared spins".into());
                    };
                    let (s2, m2) = (i32::from(*two_s), i32::from(m2));
                    if (s2 - m2) % 2 != 0 || m2.abs() > s2 || (m2 + 2 * i32::from(shift)).abs() > s2
                    {
                        return Err("a spin operator names a weight outside its spin".into());
                    }
                }
            }
        }
        match self {
            Self::AffineMap(map) => map.validate()?,
            Self::MatVec { basis, terms, .. } => {
                if basis.n_qubits > 64 {
                    return Err("basis states use at most 64 qubits".into());
                }
                if basis.n_qubits < 64
                    && basis.states.iter().any(|s| *s >= (1u64 << basis.n_qubits))
                {
                    return Err("a basis state exceeds the declared qubit count".into());
                }
                // Full computational bases and ordered sectors are already unique.
                if !basis.states.windows(2).all(|pair| pair[0] < pair[1]) {
                    let unique: std::collections::BTreeSet<_> = basis.states.iter().collect();
                    if unique.len() != basis.states.len() {
                        return Err("basis states must be distinct".into());
                    }
                }
                if terms
                    .iter()
                    .any(|t| t.word.entries().any(|(site, _)| site >= basis.n_qubits))
                {
                    return Err("a Pauli operator acts outside the declared basis".into());
                }
                if terms.iter().any(|t| !t.coeff.to_f64().is_finite()) {
                    return Err("a coefficient is not finite in f64".into());
                }
            }
            Self::SparseMatrix {
                dim,
                entries,
                precision,
                ..
            } => {
                if !entries.is_exact() && *precision == Precision::DoubleDouble {
                    return Err(
                        "approximate f64 sparse matrix entries cannot claim DoubleDouble precision"
                            .into(),
                    );
                }
                for (row, col, val) in entries.iter_f64() {
                    if row >= *dim || col >= *dim {
                        return Err(format!(
                            "sparse matrix entry ({row}, {col}) is out of bounds for dim {dim}"
                        ));
                    }
                    if !val.is_finite() {
                        return Err("a coefficient is not finite in f64".into());
                    }
                }
            }
            Self::SeriesTable { .. }
            | Self::MultiSeriesTable { .. }
            | Self::OperatorSeries { .. } => {
                self.series_view()
                    .expect("series variant")
                    .validate()?;
            }
        }
        Ok(())
    }

    /// Evaluate any series variant (`SeriesTable`, `MultiSeriesTable`, or `OperatorSeries`)
    /// at a floating-point coordinate `point`.
    pub fn eval_series_f64_at(&self, point: &[f64]) -> Option<f64> {
        let view = self.series_view()?;
        self.validate_numerical_shape().ok()?;
        view.eval_f64_at(point)
    }

    /// Multivariate evaluation.
    pub fn eval_multi_series_f64(&self, point: &[f64]) -> Option<f64> {
        match self {
            Self::MultiSeriesTable { .. } | Self::OperatorSeries { .. } => {
                self.eval_series_f64_at(point)
            }
            _ => None,
        }
    }

    /// Evaluate a `SeriesTable` at floating-point point `x` via Horner's method.
    pub fn eval_series_f64(&self, x: f64) -> Option<f64> {
        match self {
            Self::SeriesTable { .. } => self.eval_series_f64_at(&[x]),
            _ => None,
        }
    }

    /// A `MultiSeriesTable` from coefficients in any order; zeros are dropped.
    pub fn multi_series(
        vars: Vec<String>,
        terms: impl IntoIterator<Item = (Vec<u32>, Rational)>,
        err: Err,
    ) -> Self {
        let mut terms: Vec<(Vec<u32>, Rational)> =
            terms.into_iter().filter(|(_, c)| !c.is_zero()).collect();
        terms.sort_by(|(a, _), (b, _)| {
            let da: u64 = a.iter().map(|&e| u64::from(e)).sum();
            let db: u64 = b.iter().map(|&e| u64::from(e)).sum();
            da.cmp(&db).then_with(|| b.cmp(a))
        });
        Self::MultiSeriesTable { vars, terms, err }
    }

    /// The univariate series along the ray `vars = t · direction`, through total degree
    /// `max_degree`: the coefficient of `t^n` is the sum of the degree-`n` terms
    /// evaluated at `direction`.
    pub fn along_ray(&self, direction: &[Rational], max_degree: u32) -> Option<Vec<Rational>> {
        self.series_view()?.along_ray(direction, max_degree)
    }

    /// Format a series table in human-readable polynomial + remainder form.
    pub fn format_series(&self) -> Option<String> {
        self.series_view().map(|view| view.format())
    }

    /// Whether a `MatVec` kernel has a term with an imaginary matrix element, after
    /// each `Y` contributes its factor of `i`. `None` for any other kernel.
    pub fn matvec_is_complex(&self) -> Option<bool> {
        let Self::MatVec { terms, .. } = self else {
            return None;
        };
        Some(terms.iter().filter(|t| !t.coeff.is_zero()).any(|term| {
            let phase = term
                .word
                .entries()
                .filter(|(_, axis)| *axis == PauliAxis::Y)
                .fold(term.phase, |p, _| p * Phase::I);
            matches!(phase, Phase::I | Phase::MinusI)
        }))
    }

    /// The number of `dim`-long planes a `MatVec` buffer holds: 1 (real `f64`),
    /// 2 (`[re, im]` complex `f64` or `[hi, lo]` real double-double) or 4
    /// (`[re_hi, re_lo, im_hi, im_lo]` complex double-double).
    pub fn matvec_planes(&self) -> Option<usize> {
        let Self::MatVec { precision, .. } = self else {
            return None;
        };
        let complex = self.matvec_is_complex()?;
        Some(match (precision, complex) {
            (Precision::F64, false) => 1,
            (Precision::F64, true) | (Precision::DoubleDouble, false) => 2,
            (Precision::DoubleDouble, true) => 4,
        })
    }

    /// Reference `f64` matrix-vector product $y = H \cdot v$ for real `MatVec` and
    /// `SparseMatrix` kernels, assuming [`Self::validate_numerical_shape`] has already
    /// succeeded.
    fn apply_f64_validated(&self, input: &[f64]) -> Option<Vec<f64>> {
        match self {
            Self::MatVec { .. } => {
                if self.matvec_is_complex()? {
                    return None;
                }
                let zero = vec![0.0f64; input.len()];
                self.apply_matvec_complex_f64_validated(input, &zero)
                    .map(|(re, _)| re)
            }
            Self::SparseMatrix { dim, entries, .. } => {
                if input.len() != *dim || input.iter().any(|x| !x.is_finite()) {
                    return None;
                }
                let mut out = vec![0.0f64; *dim];
                for (row, col, val) in entries.iter_f64() {
                    let &x = input.get(col)?;
                    let slot = out.get_mut(row)?;
                    if x != 0.0 {
                        *slot += val * x;
                    }
                }
                out.iter().all(|y| y.is_finite()).then_some(out)
            }
            _ => None,
        }
    }

    /// Validate numerical shape invariants once and compute $y = H \cdot v$ for real
    /// `MatVec` and `SparseMatrix` kernels, returning a descriptive error on shape,
    /// complexity, or non-finite failures.
    pub fn apply_f64_checked(&self, input: &[f64]) -> Result<Vec<f64>, String> {
        self.validate_numerical_shape()?;
        match self {
            Self::MatVec { .. } => {
                if self.matvec_is_complex().unwrap_or(true) {
                    return Err("real matvec kernel cannot have a complex action".into());
                }
                self.apply_f64_validated(input)
                    .ok_or_else(|| "invalid matvec input length or basis state".into())
            }
            Self::SparseMatrix { .. } => self
                .apply_f64_validated(input)
                .ok_or_else(|| "non-finite sparse matrix input or result".into()),
            _ => Err("kernel does not support matrix-vector application".into()),
        }
    }

    /// Reference `f64` matrix-vector product $y = H \cdot v$ for real `MatVec` and
    /// `SparseMatrix` kernels.
    pub fn apply_f64(&self, input: &[f64]) -> Option<Vec<f64>> {
        self.apply_f64_checked(input).ok()
    }

    /// Reference f64 matrix-free application $y = H \cdot v$ for real symmetric `MatVec` kernels.
    pub fn apply_matvec_f64(&self, input: &[f64]) -> Option<Vec<f64>> {
        // A real numerical interface must not silently discard imaginary terms.
        if self.matvec_is_complex()? {
            return None;
        }
        let zero = vec![0.0f64; input.len()];
        self.apply_matvec_complex_f64(input, &zero)
            .map(|(re, _)| re)
    }

    /// Reference f64 matrix-free application $y = H \cdot v$ for any `MatVec` kernel, on
    /// a complex vector given as its real and imaginary parts. Basis states the operator
    /// maps outside the sector are dropped.
    pub fn apply_matvec_complex_f64(&self, re: &[f64], im: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
        self.validate_numerical_shape().ok()?;
        self.apply_matvec_complex_f64_validated(re, im)
    }

    fn apply_matvec_complex_f64_validated(
        &self,
        re: &[f64],
        im: &[f64],
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        let Self::MatVec { basis, terms, .. } = self else {
            return None;
        };
        if re.len() != basis.dim() || im.len() != basis.dim() {
            return None;
        }
        // Fast lookup from basis bitstring -> index
        let mut index_of = std::collections::HashMap::with_capacity(basis.dim());
        for (idx, &state) in basis.states.iter().enumerate() {
            index_of.insert(state, idx);
        }

        let mut out_re = vec![0.0f64; basis.dim()];
        let mut out_im = vec![0.0f64; basis.dim()];
        for term in terms {
            let c = term.coeff.to_f64();
            for (col, &ket) in basis.states.iter().enumerate() {
                let (a, b) = (re[col], im[col]);
                if a == 0.0 && b == 0.0 {
                    continue;
                }
                let mut target = ket;
                let mut phase = term.phase;
                for (site, axis) in term.word.entries() {
                    if site >= 64 {
                        return None;
                    }
                    let bit = (ket >> site) & 1;
                    match axis {
                        PauliAxis::X => {
                            target ^= 1u64 << site;
                        }
                        PauliAxis::Y => {
                            target ^= 1u64 << site;
                            // Y|0> = i|1>, Y|1> = -i|0>
                            phase = phase * if bit == 0 { Phase::I } else { Phase::MinusI };
                        }
                        PauliAxis::Z => {
                            if bit == 1 {
                                phase = phase.neg();
                            }
                        }
                    }
                }
                if let Some(&row) = index_of.get(&target) {
                    // c · phase · (a + i b)
                    let (pr, pi) = match phase {
                        Phase::One => (a, b),
                        Phase::MinusOne => (-a, -b),
                        Phase::I => (-b, a),
                        Phase::MinusI => (b, -a),
                    };
                    out_re[row] += c * pr;
                    out_im[row] += c * pi;
                }
            }
        }
        Some((out_re, out_im))
    }

    /// Human-readable TIR dump (`weylc dump-ir --emit tir`).
    pub fn dump(&self) -> String {
        let mut out = String::new();
        if let Self::OperatorSeries { operator, .. } = self {
            let _ = writeln!(
                out,
                "Operator coefficient {}.{}: {:?}",
                operator.source, operator.label, operator.terms
            );
        }
        match self {
            Self::MatVec {
                basis,
                terms,
                precision,
            } => {
                let _ = writeln!(
                    out,
                    "TirKernel::MatVec (basis={}, kind={:?}, dim={}, terms={}, precision={precision:?})",
                    basis.label,
                    basis.kind,
                    basis.dim(),
                    terms.len()
                );
                for t in terms {
                    let _ = writeln!(out, "  ({}) * ({}) {}", t.coeff, t.phase, t.word);
                }
            }
            Self::SparseMatrix {
                label,
                basis_kind,
                dim,
                entries,
                precision,
            } => {
                let _ = writeln!(
                    out,
                    "TirKernel::SparseMatrix (label={label}, basis={basis_kind:?}, dim={dim}, nnz={}, entries={}, precision={precision:?})",
                    entries.len(),
                    entries.kind_label()
                );
                match entries {
                    SparseEntries::Exact(triples) => {
                        for (row, col, val) in triples {
                            let _ = writeln!(out, "  ({row}, {col}) -> {val}");
                        }
                    }
                    SparseEntries::ApproxF64(triples) => {
                        for (row, col, val) in triples {
                            let _ = writeln!(out, "  ({row}, {col}) -> {val}");
                        }
                    }
                }
            }
            Self::AffineMap(map) => {
                let _ = writeln!(
                    out,
                    "TirKernel::AffineMap {} ({} inputs, {} outputs, err={})",
                    map.name,
                    map.inputs.len(),
                    map.outputs.len(),
                    map.err
                );
            }
            Self::SeriesTable { var, coeffs, err } => {
                let _ = writeln!(
                    out,
                    "TirKernel::SeriesTable (var={var}, len={}, err={err})",
                    coeffs.len()
                );
                if let Some(s) = self.format_series() {
                    let _ = writeln!(out, "  {s}");
                }
            }
            Self::MultiSeriesTable { vars, terms, err }
            | Self::OperatorSeries {
                vars, terms, err, ..
            } => {
                let _ = writeln!(
                    out,
                    "TirKernel::MultiSeriesTable (vars={}, terms={}, err={err})",
                    vars.join(","),
                    terms.len()
                );
                if let Some(s) = self.format_series() {
                    let _ = writeln!(out, "  {s}");
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use weyl_types::Trunc;

    use super::*;

    #[test]
    fn series_table_horner_eval_and_formatting() {
        // Stage A ground-state energy density e0(x) = -1 - x^2/4 - x^4/64 + O(x^5)
        let k = TirKernel::SeriesTable {
            var: "x".into(),
            coeffs: vec![
                Rational::from_i64(-1),
                Rational::zero(),
                Rational::new_i64(-1, 4).unwrap(),
                Rational::zero(),
                Rational::new_i64(-1, 64).unwrap(),
            ],
            err: Err::perturbative(Trunc::box_trunc(&[("x", 5)])),
        };
        let val = k.eval_series_f64(0.5).unwrap();
        let expected = -1.0 - 0.25 / 4.0 - 0.0625 / 64.0;
        assert!((val - expected).abs() < 1e-12);
        let fmt = k.format_series().unwrap();
        assert!(fmt.contains("-1/4"));
        assert!(fmt.contains("O(x^5)"));
    }

    #[test]
    fn matvec_reference_interpreter_applies_pauli_terms() {
        // H = -Z_0 - X_0 on 1 qubit: H|0> = -|0> - |1>
        let k = TirKernel::MatVec {
            basis: SectorBasis::full(1),
            terms: vec![
                PauliTerm {
                    coeff: Rational::from_i64(-1),
                    phase: Phase::One,
                    word: PauliWord::single(0, PauliAxis::Z),
                },
                PauliTerm {
                    coeff: Rational::from_i64(-1),
                    phase: Phase::One,
                    word: PauliWord::single(0, PauliAxis::X),
                },
            ],
            precision: Precision::F64,
        };
        let out = k.apply_matvec_f64(&[1.0, 0.0]).unwrap();
        assert!((out[0] - (-1.0)).abs() < 1e-12);
        assert!((out[1] - (-1.0)).abs() < 1e-12);
        assert_eq!(k.apply_f64(&[1.0, 0.0]).unwrap(), out);
    }

    #[test]
    fn series_view_unifies_all_series_variants() {
        let err = Err::perturbative(Trunc::box_trunc(&[("x", 4)]));
        let uni = TirKernel::SeriesTable {
            var: "x".into(),
            coeffs: vec![
                Rational::from_i64(1),
                Rational::zero(),
                Rational::new_i64(-1, 2).unwrap(),
            ],
            err: err.clone(),
        };
        let multi = TirKernel::multi_series(
            vec!["x".into(), "y".into()],
            vec![
                (vec![0, 0], Rational::from_i64(1)),
                (vec![1, 1], Rational::from_i64(2)),
            ],
            err.clone(),
        );
        let op = TirKernel::OperatorSeries {
            operator: ClusterOperator {
                source: "H_eff".into(),
                label: "n_0".into(),
                modes: vec!["c0".into()],
                bose_modes: vec![],
                spins: vec![],
                terms: vec![ClusterMonomial {
                    create: vec![0],
                    annihilate: vec![0],
                    bose: vec![],
                    spin: vec![],
                    re: Rational::one(),
                    im: Rational::zero(),
                }],
            },
            vars: vec!["x".into()],
            terms: vec![(vec![2], Rational::new_i64(3, 4).unwrap())],
            err: err.clone(),
        };

        assert_eq!(uni.series_vars(), Some(vec!["x"]));
        assert_eq!(multi.series_vars(), Some(vec!["x", "y"]));
        assert_eq!(op.series_vars(), Some(vec!["x"]));
        assert_eq!(uni.err(), Some(&err));
        assert_eq!(multi.err(), Some(&err));
        assert_eq!(op.err(), Some(&err));

        assert!((uni.eval_series_f64_at(&[2.0]).unwrap() - (-1.0)).abs() < 1e-12);
        assert!((multi.eval_series_f64_at(&[2.0, 3.0]).unwrap() - 13.0).abs() < 1e-12);
        assert!((op.eval_series_f64_at(&[2.0]).unwrap() - 3.0).abs() < 1e-12);

        let ray = uni.along_ray(&[Rational::from_i64(2)], 2).unwrap();
        assert_eq!(
            ray,
            vec![Rational::from_i64(1), Rational::zero(), Rational::from_i64(-2)]
        );
        assert_eq!(
            uni.format_series().as_deref(),
            Some("1 + (-1/2)·x^2 + O(x^4)")
        );
        assert_eq!(uni.terms_iter().unwrap().count(), 3);
        assert_eq!(multi.terms_iter().unwrap().count(), 2);
        assert_eq!(op.terms_iter().unwrap().count(), 1);
    }

    #[test]
    fn sparse_matrix_validation_apply_and_dump() {
        let q = |n, d| Rational::new_i64(n, d).unwrap();
        // 2x2 symmetric matrix [[1, -1/2], [-1/2, 2]] with split diagonal entries to test summing.
        let k = TirKernel::SparseMatrix {
            label: "dimer".into(),
            basis_kind: BasisKind::Fock,
            dim: 2,
            entries: SparseEntries::Exact(vec![
                (0, 0, q(1, 2)),
                (0, 0, q(1, 2)),
                (0, 1, q(-1, 2)),
                (1, 0, q(-1, 2)),
                (1, 1, q(2, 1)),
            ]),
            precision: Precision::F64,
        };
        assert!(k.validate_numerical_shape().is_ok());
        let y = k.apply_f64(&[2.0, 4.0]).unwrap();
        assert!((y[0] - 0.0).abs() < 1e-12);
        assert!((y[1] - 7.0).abs() < 1e-12);
        assert_eq!(k.apply_f64_checked(&[2.0, 4.0]).unwrap(), y);
        assert!(k.apply_f64(&[1.0]).is_none());
        let dumped = k.dump();
        assert!(dumped.contains("TirKernel::SparseMatrix"));
        assert!(dumped.contains("Fock"));
        assert!(dumped.contains("entries=exact"));

        let bad = TirKernel::SparseMatrix {
            label: "oob".into(),
            basis_kind: BasisKind::Spin,
            dim: 2,
            entries: SparseEntries::Exact(vec![(0, 2, Rational::one())]),
            precision: Precision::F64,
        };
        assert!(bad.validate_numerical_shape().is_err());
        assert!(bad.apply_f64(&[1.0, 0.0]).is_none());

        // ApproxF64 canonicalizes -0.0 and rejects non-finite values.
        assert_eq!(ApproxF64::new(-0.0), ApproxF64::new(0.0));
        assert!(ApproxF64::new(f64::NAN).is_none());
        assert!(ApproxF64::new(f64::INFINITY).is_none());
        assert!(ApproxF64::new(f64::NEG_INFINITY).is_none());

        let approx = TirKernel::SparseMatrix {
            label: "rabi_approx".into(),
            basis_kind: BasisKind::Fock,
            dim: 2,
            entries: SparseEntries::ApproxF64(vec![
                (0, 1, ApproxF64::new(2.0f64.sqrt()).unwrap()),
                (1, 0, ApproxF64::new(2.0f64.sqrt()).unwrap()),
            ]),
            precision: Precision::F64,
        };
        assert!(approx.validate_numerical_shape().is_ok());
        assert!(approx.dump().contains("entries=approx_f64"));
        let ay = approx.apply_f64(&[1.0, 2.0]).unwrap();
        assert!((ay[0] - 2.0 * 2.0f64.sqrt()).abs() < 1e-12);
        assert!((ay[1] - 2.0f64.sqrt()).abs() < 1e-12);

        let bad_dd_approx = TirKernel::SparseMatrix {
            label: "rabi_dd".into(),
            basis_kind: BasisKind::Fock,
            dim: 2,
            entries: SparseEntries::ApproxF64(vec![(0, 0, ApproxF64::new(1.0).unwrap())]),
            precision: Precision::DoubleDouble,
        };
        assert!(bad_dd_approx.validate_numerical_shape().is_err());
    }
}
