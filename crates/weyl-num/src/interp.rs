//! Rational-function reconstruction in symbolic parameters (5.3 / 6.6).
//!
//! A quantity computed at many exact parameter values is rebuilt as a rational function of
//! those parameters. The result is only certified [`Certificate::Exact`] when the degree
//! bound it was reconstructed under is *proven* — derived independently of the samples —
//! and an exact identity check passes: the numerator of `f − r` has a known per-variable
//! degree bound `g`, and it vanishes on a tensor grid with more than `g` values per
//! variable, so it is the zero polynomial. Without a proven bound the samples only show
//! agreement at finitely many points, which is reported as [`Certificate::Unverified`].
//!
//! Reconstruction looks for the representation of least total degree: if `f = P/Q` in
//! lowest terms, the linear system `p(xᵢ) − f(xᵢ) q(xᵢ) = 0` has no solution with
//! `deg p + deg q < deg P + deg Q`, and at `deg p + deg q = deg P + deg Q` its solutions are
//! exactly the multiples of `(P, Q)` (because `Q | q` by coprimality). So the first nonempty
//! null space in increasing total degree is one-dimensional and gives the reduced function.

use std::collections::BTreeMap;
use std::fmt;

use crate::rational::Rational;
use crate::seed::DetRng;

/// Why a reconstruction failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InterpError {
    /// Fewer usable sample points than the bound needs.
    TooFewPoints { need: usize, have: usize },
    /// Two samples share a node.
    DuplicateNode(String),
    /// No rational function within the bound fits the samples.
    Inconsistent,
    /// The reconstruction disagrees with the black box at a check point.
    CheckFailed {
        at: String,
        expected: String,
        got: String,
    },
    /// The variable counts of the bound and the samples differ.
    Arity,
    /// The black box was undefined at every node tried.
    NoNodes,
}

impl fmt::Display for InterpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFewPoints { need, have } => {
                write!(
                    f,
                    "{have} usable sample points; the degree bound needs {need}"
                )
            }
            Self::DuplicateNode(x) => write!(f, "two samples at the node {x}"),
            Self::Inconsistent => {
                write!(
                    f,
                    "no rational function within the degree bound fits the samples"
                )
            }
            Self::CheckFailed { at, expected, got } => write!(
                f,
                "the reconstruction gives {got} at {at}, the black box {expected}"
            ),
            Self::Arity => write!(f, "the bound and the samples have different arity"),
            Self::NoNodes => write!(f, "the function is undefined at every node tried"),
        }
    }
}

impl std::error::Error for InterpError {}

/// How far a reconstruction is established.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Certificate {
    /// The degree bound was proven and the numerator of `f − r` vanishes on a grid larger
    /// than its degree in every variable: `r = f` identically.
    Exact { grid_points: usize },
    /// Agreement at the sample and check points only.
    Unverified { reason: String },
}

impl Certificate {
    pub fn is_exact(&self) -> bool {
        matches!(self, Self::Exact { .. })
    }
}

/// A reconstructed function with how far it is established.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reconstruction<T> {
    pub value: T,
    pub certificate: Certificate,
    /// Black-box evaluations used, check points included.
    pub evaluations: usize,
}

// ---------------------------------------------------------------------------------------
// Univariate polynomials and rational functions.
// ---------------------------------------------------------------------------------------

/// A univariate polynomial over ℚ, coefficients from the constant term up, without
/// trailing zeros.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct UPoly(Vec<Rational>);

impl UPoly {
    pub fn new(mut coeffs: Vec<Rational>) -> Self {
        while coeffs.last().is_some_and(Rational::is_zero) {
            coeffs.pop();
        }
        Self(coeffs)
    }

    pub fn zero() -> Self {
        Self(Vec::new())
    }

    pub fn constant(c: Rational) -> Self {
        Self::new(vec![c])
    }

    /// `a + b·x`.
    pub fn linear(a: Rational, b: Rational) -> Self {
        Self::new(vec![a, b])
    }

    pub fn coeffs(&self) -> &[Rational] {
        &self.0
    }

    pub fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    /// Degree; `None` for the zero polynomial.
    pub fn degree(&self) -> Option<usize> {
        self.0.len().checked_sub(1)
    }

    pub fn leading(&self) -> Option<&Rational> {
        self.0.last()
    }

    pub fn eval(&self, x: &Rational) -> Rational {
        let mut acc = Rational::zero();
        for c in self.0.iter().rev() {
            acc = &(&acc * x) + c;
        }
        acc
    }

    pub fn add(&self, rhs: &Self) -> Self {
        let n = self.0.len().max(rhs.0.len());
        let zero = Rational::zero();
        Self::new(
            (0..n)
                .map(|i| self.0.get(i).unwrap_or(&zero) + rhs.0.get(i).unwrap_or(&zero))
                .collect(),
        )
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        let n = self.0.len().max(rhs.0.len());
        let zero = Rational::zero();
        Self::new(
            (0..n)
                .map(|i| self.0.get(i).unwrap_or(&zero) - rhs.0.get(i).unwrap_or(&zero))
                .collect(),
        )
    }

    pub fn derivative(&self) -> Self {
        Self::new(
            self.0
                .iter()
                .enumerate()
                .skip(1)
                .map(|(i, c)| c * &Rational::from_i64(i as i64))
                .collect(),
        )
    }

    pub fn scale(&self, c: &Rational) -> Self {
        Self::new(self.0.iter().map(|a| a * c).collect())
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        if self.is_zero() || rhs.is_zero() {
            return Self::zero();
        }
        let mut out = vec![Rational::zero(); self.0.len() + rhs.0.len() - 1];
        for (i, a) in self.0.iter().enumerate() {
            for (j, b) in rhs.0.iter().enumerate() {
                out[i + j] = &out[i + j] + &(a * b);
            }
        }
        Self::new(out)
    }

    /// Quotient and remainder by a nonzero divisor.
    pub fn div_rem(&self, d: &Self) -> (Self, Self) {
        let dl = d
            .leading()
            .expect("division by the zero polynomial")
            .clone();
        let dd = d.0.len() - 1;
        let mut rem = self.0.clone();
        if rem.len() <= dd {
            return (Self::zero(), self.clone());
        }
        let mut quo = vec![Rational::zero(); rem.len() - dd];
        for k in (0..quo.len()).rev() {
            let c = &rem[k + dd] / &dl;
            if !c.is_zero() {
                for (j, dj) in d.0.iter().enumerate() {
                    rem[k + j] = &rem[k + j] - &(&c * dj);
                }
            }
            quo[k] = c;
        }
        rem.truncate(dd);
        (Self::new(quo), Self::new(rem))
    }

    /// Monic greatest common divisor (zero if both are zero).
    pub fn gcd(&self, rhs: &Self) -> Self {
        let (mut a, mut b) = (self.clone(), rhs.clone());
        while !b.is_zero() {
            let r = a.div_rem(&b).1;
            a = b;
            b = r;
        }
        a.monic()
    }

    pub fn monic(&self) -> Self {
        match self.leading() {
            None => Self::zero(),
            Some(l) => {
                let inv = l.inv().expect("leading coefficient is nonzero");
                self.scale(&inv)
            }
        }
    }

    /// `∏ (aᵢ + bᵢ x)^{eᵢ}`.
    pub fn product_of_linear(factors: &[(Rational, Rational, u32)]) -> Self {
        let mut out = Self::constant(Rational::one());
        for (a, b, e) in factors {
            let f = Self::linear(a.clone(), b.clone());
            for _ in 0..*e {
                out = out.mul(&f);
            }
        }
        out
    }
}

impl fmt::Display for UPoly {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt_upoly(self, "x", f)
    }
}

fn fmt_upoly(p: &UPoly, var: &str, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    if p.is_zero() {
        return write!(f, "0");
    }
    let mut first = true;
    for (i, c) in p.0.iter().enumerate().rev().filter(|(_, c)| !c.is_zero()) {
        if !first {
            write!(f, " + ")?;
        }
        first = false;
        match i {
            0 => write!(f, "{c}")?,
            1 => write!(f, "({c})·{var}")?,
            _ => write!(f, "({c})·{var}^{i}")?,
        }
    }
    Ok(())
}

/// What a rational function does as its variable grows without bound.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Limit {
    Finite(Rational),
    /// `|f| → ∞`; `positive` is the sign of `f` for large positive arguments.
    Infinite {
        positive: bool,
    },
}

/// A univariate rational function in lowest terms with monic denominator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RatFun {
    num: UPoly,
    den: UPoly,
}

impl RatFun {
    /// `num/den` reduced to lowest terms; `None` if `den` is zero.
    pub fn new(num: UPoly, den: UPoly) -> Option<Self> {
        if den.is_zero() {
            return None;
        }
        if num.is_zero() {
            return Some(Self {
                num,
                den: UPoly::constant(Rational::one()),
            });
        }
        let g = num.gcd(&den);
        let num = num.div_rem(&g).0;
        let den = den.div_rem(&g).0;
        let l = den.leading().expect("nonzero").inv().expect("nonzero");
        Some(Self {
            num: num.scale(&l),
            den: den.scale(&l),
        })
    }

    pub fn constant(c: Rational) -> Self {
        Self::new(UPoly::constant(c), UPoly::constant(Rational::one())).expect("nonzero den")
    }

    pub fn num(&self) -> &UPoly {
        &self.num
    }

    pub fn den(&self) -> &UPoly {
        &self.den
    }

    /// Value at `x`; `None` at a pole.
    pub fn eval(&self, x: &Rational) -> Option<Rational> {
        let d = self.den.eval(x);
        (!d.is_zero()).then(|| &self.num.eval(x) / &d)
    }

    pub fn limit_at_infinity(&self) -> Limit {
        let dn = self.num.degree();
        let dd = self.den.degree().expect("nonzero denominator");
        match dn {
            None => Limit::Finite(Rational::zero()),
            Some(n) if n < dd => Limit::Finite(Rational::zero()),
            Some(n) if n == dd => Limit::Finite(self.num.leading().expect("nonzero").clone()),
            Some(_) => Limit::Infinite {
                positive: *self.num.leading().expect("nonzero") > Rational::zero(),
            },
        }
    }

    /// The function of `u = 1/x`, in lowest terms.
    pub fn at_reciprocal(&self) -> Self {
        let dn = self.num.degree().unwrap_or(0);
        let dd = self.den.degree().unwrap_or(0);
        let d = dn.max(dd);
        // x = 1/u: multiply numerator and denominator by u^d, d the larger degree.
        let flip = |p: &UPoly| {
            let mut c = vec![Rational::zero(); d + 1];
            for (i, a) in p.0.iter().enumerate() {
                c[d - i] = a.clone();
            }
            UPoly::new(c)
        };
        Self::new(flip(&self.num), flip(&self.den)).expect("nonzero denominator")
    }

    /// The first `n` Taylor coefficients at `x = 0`; `None` if `0` is a pole.
    pub fn taylor_at_zero(&self, n: usize) -> Option<Vec<Rational>> {
        let d0 = self.den.0.first()?.clone();
        if d0.is_zero() {
            return None;
        }
        let zero = Rational::zero();
        let mut out: Vec<Rational> = Vec::with_capacity(n);
        for k in 0..n {
            let mut acc = self.num.0.get(k).unwrap_or(&zero).clone();
            for (j, c) in out.iter().enumerate() {
                if let Some(dj) = self.den.0.get(k - j)
                    && k - j > 0
                {
                    acc = &acc - &(dj * c);
                }
            }
            out.push(&acc / &d0);
        }
        Some(out)
    }

    pub fn display_in<'a>(&'a self, var: &'a str) -> impl fmt::Display + 'a {
        struct D<'a>(&'a RatFun, &'a str);
        impl fmt::Display for D<'_> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                if self.0.den.degree() == Some(0) {
                    return fmt_upoly(&self.0.num, self.1, f);
                }
                write!(f, "(")?;
                fmt_upoly(&self.0.num, self.1, f)?;
                write!(f, ") / (")?;
                fmt_upoly(&self.0.den, self.1, f)?;
                write!(f, ")")
            }
        }
        D(self, var)
    }
}

impl fmt::Display for RatFun {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.display_in("x"))
    }
}

/// Bounds on the numerator and denominator degrees, and whether they are proven
/// independently of the samples.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DegreeBound {
    pub num: u32,
    pub den: u32,
    pub proven: bool,
}

/// Exact null space of a matrix over ℚ, one basis vector per free column.
fn nullspace(mut rows: Vec<Vec<Rational>>, ncols: usize) -> Vec<Vec<Rational>> {
    let mut pivots: Vec<usize> = Vec::new();
    let mut r = 0;
    for c in 0..ncols {
        let Some(p) = (r..rows.len()).find(|&i| !rows[i][c].is_zero()) else {
            continue;
        };
        rows.swap(r, p);
        let inv = rows[r][c].inv().expect("nonzero pivot");
        for v in rows[r].iter_mut() {
            *v = &*v * &inv;
        }
        let pivot_row = rows[r].clone();
        for (i, row) in rows.iter_mut().enumerate() {
            if i != r && !row[c].is_zero() {
                let f = row[c].clone();
                for (v, pv) in row.iter_mut().zip(&pivot_row) {
                    if !pv.is_zero() {
                        *v = &*v - &(&f * pv);
                    }
                }
            }
        }
        pivots.push(c);
        r += 1;
        if r == rows.len() {
            break;
        }
    }
    let mut basis = Vec::new();
    for free in (0..ncols).filter(|c| !pivots.contains(c)) {
        let mut v = vec![Rational::zero(); ncols];
        v[free] = Rational::one();
        for (i, &pc) in pivots.iter().enumerate() {
            v[pc] = -rows[i][free].clone();
        }
        basis.push(v);
    }
    basis
}

/// The reduced rational function of least total degree within `bound` through every
/// point. The nodes must be distinct, and every point must be attained (no point may sit
/// on a pole of the result).
pub fn interpolate(
    points: &[(Rational, Rational)],
    bound: &DegreeBound,
) -> Result<RatFun, InterpError> {
    let need = (bound.num + bound.den + 1) as usize;
    if points.len() < need {
        return Err(InterpError::TooFewPoints {
            need,
            have: points.len(),
        });
    }
    for (i, (x, _)) in points.iter().enumerate() {
        if points[..i].iter().any(|(y, _)| y == x) {
            return Err(InterpError::DuplicateNode(x.to_string()));
        }
    }
    let powers: Vec<Vec<Rational>> = points
        .iter()
        .map(|(x, _)| {
            let mut p = vec![Rational::one()];
            for _ in 0..(bound.num.max(bound.den)) {
                let next = p.last().expect("nonempty") * x;
                p.push(next);
            }
            p
        })
        .collect();
    for total in 0..=(bound.num + bound.den) {
        for dn in (0..=total.min(bound.num)).rev() {
            let dd = total - dn;
            if dd > bound.den {
                continue;
            }
            let (n_num, n_den) = (dn as usize + 1, dd as usize + 1);
            let rows: Vec<Vec<Rational>> = points
                .iter()
                .zip(&powers)
                .map(|((_, y), pw)| {
                    let mut row: Vec<Rational> = pw[..n_num].to_vec();
                    row.extend(pw[..n_den].iter().map(|p| -(p * y)));
                    row
                })
                .collect();
            let ns = nullspace(rows, n_num + n_den);
            let Some(v) = ns.into_iter().next() else {
                continue;
            };
            let num = UPoly::new(v[..n_num].to_vec());
            let den = UPoly::new(v[n_num..].to_vec());
            if den.is_zero() {
                // The numerator vanishes at more points than its degree: only zero does.
                continue;
            }
            if points.iter().any(|(x, _)| den.eval(x).is_zero()) {
                return Err(InterpError::Inconsistent);
            }
            return RatFun::new(num, den).ok_or(InterpError::Inconsistent);
        }
    }
    Err(InterpError::Inconsistent)
}

/// The polynomial `num` of degree at most `num_deg` with `f = num / den` at every point,
/// reduced to lowest terms: reconstruction with a known denominator multiple.
pub fn interpolate_with_denominator(
    points: &[(Rational, Rational)],
    den: &UPoly,
    num_deg: u32,
) -> Result<RatFun, InterpError> {
    let need = num_deg as usize + 1;
    for (i, (x, _)) in points.iter().enumerate() {
        if points[..i].iter().any(|(z, _)| z == x) {
            return Err(InterpError::DuplicateNode(x.to_string()));
        }
    }
    // A root of `den` carries no equation `num = y den` that fixes `y`: interpolate on the
    // other points and test the roots against the reduced function.
    let (regular, roots): (Vec<_>, Vec<_>) =
        points.iter().partition(|(x, _)| !den.eval(x).is_zero());
    if regular.len() < need {
        return Err(InterpError::TooFewPoints {
            need,
            have: regular.len(),
        });
    }
    // Newton divided differences on the first `need` regular points, checked on the rest.
    let xs: Vec<&Rational> = regular.iter().map(|(x, _)| x).collect();
    let mut table: Vec<Rational> = regular[..need]
        .iter()
        .map(|(x, y)| y * &den.eval(x))
        .collect();
    for level in 1..need {
        for i in (level..need).rev() {
            let dx = xs[i] - xs[i - level];
            table[i] = &(&table[i] - &table[i - 1]) / &dx;
        }
    }
    let mut num = UPoly::constant(table[need - 1].clone());
    for i in (0..need - 1).rev() {
        num = num
            .mul(&UPoly::linear(-xs[i].clone(), Rational::one()))
            .add(&UPoly::constant(table[i].clone()));
    }
    for (x, y) in &regular[need..] {
        let d = den.eval(x);
        let lhs = num.eval(x);
        if lhs != y * &d {
            return Err(InterpError::CheckFailed {
                at: x.to_string(),
                expected: y.to_string(),
                got: (&lhs / &d).to_string(),
            });
        }
    }
    let f = RatFun::new(num, den.clone()).ok_or(InterpError::Inconsistent)?;
    for (x, y) in roots {
        match f.eval(x) {
            Some(v) if &v == y => {}
            got => {
                return Err(InterpError::CheckFailed {
                    at: x.to_string(),
                    expected: y.to_string(),
                    got: got.map_or_else(|| "a pole".into(), |v| v.to_string()),
                });
            }
        }
    }
    Ok(f)
}

/// Reconstruct `f` from its values at successive `nodes` (undefined values are skipped),
/// then evaluate `checks` further nodes. Certified [`Certificate::Exact`] when the bound is
/// proven: the interpolation nodes alone already make the numerator of `f − r`, of degree
/// at most `num + den`, vanish at `num + den + 1` points.
pub fn reconstruct<F, I>(
    mut f: F,
    bound: &DegreeBound,
    nodes: I,
    checks: usize,
) -> Result<Reconstruction<RatFun>, InterpError>
where
    F: FnMut(&Rational) -> Option<Rational>,
    I: IntoIterator<Item = Rational>,
{
    let need = (bound.num + bound.den + 1) as usize;
    let mut nodes = nodes.into_iter();
    let mut points = Vec::with_capacity(need);
    let mut evaluations = 0;
    while points.len() < need {
        let Some(x) = nodes.next() else {
            return Err(InterpError::TooFewPoints {
                need,
                have: points.len(),
            });
        };
        evaluations += 1;
        if let Some(y) = f(&x) {
            points.push((x, y));
        }
    }
    let r = interpolate(&points, bound)?;
    let mut checked = 0;
    while checked < checks {
        let Some(x) = nodes.next() else { break };
        evaluations += 1;
        let (Some(y), Some(ry)) = (f(&x), r.eval(&x)) else {
            continue;
        };
        if y != ry {
            return Err(InterpError::CheckFailed {
                at: x.to_string(),
                expected: y.to_string(),
                got: ry.to_string(),
            });
        }
        checked += 1;
    }
    let certificate = if bound.proven {
        Certificate::Exact { grid_points: need }
    } else {
        Certificate::Unverified {
            reason: format!(
                "degree bound ({}, {}) not proven; agreement at {} points",
                bound.num,
                bound.den,
                need + checked
            ),
        }
    };
    Ok(Reconstruction {
        value: r,
        certificate,
        evaluations,
    })
}

// ---------------------------------------------------------------------------------------
// Multivariate.
// ---------------------------------------------------------------------------------------

/// A multivariate polynomial over ℚ: exponent vectors to nonzero coefficients.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MPoly {
    nvars: usize,
    terms: BTreeMap<Vec<u32>, Rational>,
}

impl MPoly {
    pub fn new(nvars: usize, terms: impl IntoIterator<Item = (Vec<u32>, Rational)>) -> Self {
        let mut out = BTreeMap::new();
        for (e, c) in terms {
            assert_eq!(e.len(), nvars, "monomial arity");
            if !c.is_zero() {
                let slot = out.entry(e).or_insert_with(Rational::zero);
                *slot = &*slot + &c;
            }
        }
        out.retain(|_, c: &mut Rational| !c.is_zero());
        Self { nvars, terms: out }
    }

    pub fn nvars(&self) -> usize {
        self.nvars
    }

    pub fn terms(&self) -> &BTreeMap<Vec<u32>, Rational> {
        &self.terms
    }

    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn eval(&self, x: &[Rational]) -> Rational {
        let mut acc = Rational::zero();
        for (e, c) in &self.terms {
            let mut t = c.clone();
            for (xi, &k) in x.iter().zip(e) {
                for _ in 0..k {
                    t = &t * xi;
                }
            }
            acc = &acc + &t;
        }
        acc
    }

    /// Degree in each variable.
    pub fn degrees(&self) -> Vec<u32> {
        let mut d = vec![0; self.nvars];
        for e in self.terms.keys() {
            for (di, &k) in d.iter_mut().zip(e) {
                *di = (*di).max(k);
            }
        }
        d
    }

    /// The leading monomial in graded lexicographic order.
    fn leading(&self) -> Option<(&Vec<u32>, &Rational)> {
        self.terms.iter().max_by(|a, b| {
            let da: u32 = a.0.iter().sum();
            let db: u32 = b.0.iter().sum();
            da.cmp(&db).then_with(|| a.0.cmp(b.0))
        })
    }

    fn scale(&self, c: &Rational) -> Self {
        Self::new(
            self.nvars,
            self.terms.iter().map(|(e, a)| (e.clone(), a * c)),
        )
    }
}

/// A multivariate rational function; the denominator's graded-lex leading coefficient is 1.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MRatFun {
    pub num: MPoly,
    pub den: MPoly,
}

impl MRatFun {
    pub fn eval(&self, x: &[Rational]) -> Option<Rational> {
        let d = self.den.eval(x);
        (!d.is_zero()).then(|| &self.num.eval(x) / &d)
    }
}

/// Per-variable degree bounds of numerator and denominator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiDegreeBound {
    pub num: Vec<u32>,
    pub den: Vec<u32>,
    pub proven: bool,
}

/// Exponent vectors within the per-variable box `bound` with total degree at most `total`.
fn box_monomials(bound: &[u32], total: u32) -> Vec<Vec<u32>> {
    let mut out = vec![Vec::new()];
    for &b in bound {
        out = out
            .into_iter()
            .flat_map(|e: Vec<u32>| {
                let used: u32 = e.iter().sum();
                (0..=b.min(total.saturating_sub(used))).map(move |k| {
                    let mut e2 = e.clone();
                    e2.push(k);
                    e2
                })
            })
            .collect();
    }
    out
}

fn monomial_value(e: &[u32], x: &[Rational]) -> Rational {
    let mut t = Rational::one();
    for (xi, &k) in x.iter().zip(e) {
        for _ in 0..k {
            t = &t * xi;
        }
    }
    t
}

/// Grid budget for the exact identity check; larger grids leave the result unverified.
pub const GRID_BUDGET: usize = 1 << 14;

/// Reconstruct a multivariate rational function from a black box. Sample points are drawn
/// deterministically from `seed`; values where `f` is undefined are skipped. With a proven
/// bound, the result is checked on a tensor grid with `numᵢ + den'ᵢ + 1` (and symmetric)
/// values per variable — the numerator of `f − r` then vanishes identically — and
/// certified exact; a grid beyond [`GRID_BUDGET`] or an unproven bound leaves it unverified.
pub fn reconstruct_multivariate<F>(
    mut f: F,
    bound: &MultiDegreeBound,
    seed: u64,
) -> Result<Reconstruction<MRatFun>, InterpError>
where
    F: FnMut(&[Rational]) -> Option<Rational>,
{
    let n = bound.num.len();
    if bound.den.len() != n {
        return Err(InterpError::Arity);
    }
    let mut rng = DetRng::from_u64(seed).derive("rational-interpolation");
    let width = 1 << 20;
    let draw = |rng: &mut DetRng| -> Vec<Rational> {
        (0..n)
            .map(|_| Rational::from_i64(rng.gen_range(width) as i64 - (width as i64) / 2))
            .collect()
    };
    let max_num: u32 = bound.num.iter().sum();
    let max_den: u32 = bound.den.iter().sum();
    let unknowns =
        box_monomials(&bound.num, max_num).len() + box_monomials(&bound.den, max_den).len();
    let mut evaluations = 0;
    let mut samples: Vec<(Vec<Rational>, Rational)> = Vec::new();
    let mut misses = 0;
    while samples.len() < unknowns + 4 {
        let x = draw(&mut rng);
        evaluations += 1;
        match f(&x) {
            Some(y) => samples.push((x, y)),
            None => {
                misses += 1;
                if misses > 64 + 4 * unknowns {
                    return Err(InterpError::NoNodes);
                }
            }
        }
    }
    let mut found = None;
    'search: for total in 0..=(max_num + max_den) {
        for dn in (0..=total.min(max_num)).rev() {
            let dd = total - dn;
            if dd > max_den {
                continue;
            }
            let num_m = box_monomials(&bound.num, dn);
            let den_m = box_monomials(&bound.den, dd);
            let rows: Vec<Vec<Rational>> = samples
                .iter()
                .map(|(x, y)| {
                    let mut row: Vec<Rational> =
                        num_m.iter().map(|e| monomial_value(e, x)).collect();
                    row.extend(den_m.iter().map(|e| -(&monomial_value(e, x) * y)));
                    row
                })
                .collect();
            let ns = nullspace(rows, num_m.len() + den_m.len());
            if ns.is_empty() {
                continue;
            }
            if ns.len() > 1 {
                // Degenerate samples: the reduced representation is unique at the least
                // total degree, so more independent points separate it.
                return Err(InterpError::Inconsistent);
            }
            let v = &ns[0];
            let num = MPoly::new(
                n,
                num_m.iter().cloned().zip(v[..num_m.len()].iter().cloned()),
            );
            let den = MPoly::new(
                n,
                den_m.iter().cloned().zip(v[num_m.len()..].iter().cloned()),
            );
            if den.is_zero() {
                continue;
            }
            let l = den.leading().expect("nonzero").1.inv().expect("nonzero");
            found = Some(MRatFun {
                num: num.scale(&l),
                den: den.scale(&l),
            });
            break 'search;
        }
    }
    let r = found.ok_or(InterpError::Inconsistent)?;
    // Spot checks at fresh random points.
    // Random points miss the poles of `f` and `r` almost surely; past a bound of tries the
    // check is reported as impossible rather than retried forever.
    let mut checked = 0;
    let mut tries = 0;
    while checked < 4 {
        if tries == 64 {
            return Err(InterpError::NoNodes);
        }
        tries += 1;
        let x = draw(&mut rng);
        evaluations += 1;
        let (Some(y), Some(ry)) = (f(&x), r.eval(&x)) else {
            continue;
        };
        if y != ry {
            return Err(InterpError::CheckFailed {
                at: format!("{x:?}"),
                expected: y.to_string(),
                got: ry.to_string(),
            });
        }
        checked += 1;
    }
    if !bound.proven {
        return Ok(Reconstruction {
            value: r,
            certificate: Certificate::Unverified {
                reason: "degree bound not proven".to_string(),
            },
            evaluations,
        });
    }
    // Per-variable degree of the numerator of f − r = Pf·Qr − Pr·Qf.
    let (rn, rd) = (r.num.degrees(), r.den.degrees());
    let g: Vec<u32> = (0..n)
        .map(|i| (bound.num[i] + rd[i]).max(rn[i] + bound.den[i]))
        .collect();
    let grid: usize = g.iter().map(|&d| d as usize + 1).product();
    if grid > GRID_BUDGET {
        return Ok(Reconstruction {
            value: r,
            certificate: Certificate::Unverified {
                reason: format!("identity grid of {grid} points exceeds the budget {GRID_BUDGET}"),
            },
            evaluations,
        });
    }
    'grid: for attempt in 0..8u64 {
        let sets: Vec<Vec<Rational>> = g
            .iter()
            .enumerate()
            .map(|(i, &d)| {
                let offset = (attempt as i64 + 1) * 7919 * (i as i64 + 1);
                (0..=d as i64)
                    .map(|k| Rational::from_i64(offset + 3 * k))
                    .collect()
            })
            .collect();
        let mut idx = vec![0usize; n];
        let mut pending = Vec::with_capacity(grid);
        loop {
            let x: Vec<Rational> = idx.iter().zip(&sets).map(|(&k, s)| s[k].clone()).collect();
            if r.den.eval(&x).is_zero() {
                continue 'grid;
            }
            pending.push(x);
            let mut i = 0;
            loop {
                if i == n {
                    break;
                }
                idx[i] += 1;
                if idx[i] < sets[i].len() {
                    break;
                }
                idx[i] = 0;
                i += 1;
            }
            if i == n {
                break;
            }
        }
        for x in &pending {
            evaluations += 1;
            let Some(y) = f(x) else { continue 'grid };
            let ry = r.eval(x).expect("checked nonzero");
            if y != ry {
                return Err(InterpError::CheckFailed {
                    at: format!("{x:?}"),
                    expected: y.to_string(),
                    got: ry.to_string(),
                });
            }
        }
        return Ok(Reconstruction {
            value: r,
            certificate: Certificate::Exact { grid_points: grid },
            evaluations,
        });
    }
    Ok(Reconstruction {
        value: r,
        certificate: Certificate::Unverified {
            reason: "every identity grid tried meets a pole".to_string(),
        },
        evaluations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(n: i64, d: i64) -> Rational {
        Rational::new_i64(n, d).unwrap()
    }

    fn int(n: i64) -> Rational {
        Rational::from_i64(n)
    }

    /// (3J² − 2J + 5) / ((2J + 1)(J + 3))
    fn sample(j: &Rational) -> Option<Rational> {
        let num = &(&(&int(3) * &(j * j)) - &(&int(2) * j)) + &int(5);
        let den = &(&(&int(2) * j) + &int(1)) * &(j + &int(3));
        (!den.is_zero()).then(|| &num / &den)
    }

    #[test]
    fn univariate_reconstructs_lowest_terms_from_loose_bounds() {
        let bound = DegreeBound {
            num: 5,
            den: 4,
            proven: true,
        };
        let r = reconstruct(sample, &bound, (1..).map(int), 3).unwrap();
        assert!(r.certificate.is_exact());
        assert_eq!(r.value.num().degree(), Some(2));
        assert_eq!(r.value.den().degree(), Some(2));
        assert_eq!(r.value.limit_at_infinity(), Limit::Finite(q(3, 2)));
        for j in [-7, 0, 11, 1000] {
            assert_eq!(r.value.eval(&int(j)), sample(&int(j)));
        }
    }

    #[test]
    fn unproven_bound_is_not_exact_and_bound_violation_is_caught() {
        let loose = DegreeBound {
            num: 3,
            den: 3,
            proven: false,
        };
        let r = reconstruct(sample, &loose, (1..).map(int), 2).unwrap();
        assert!(!r.certificate.is_exact());
        // A bound too small for the function fits nothing or fails its checks.
        let tight = DegreeBound {
            num: 1,
            den: 1,
            proven: true,
        };
        assert!(reconstruct(sample, &tight, (1..).map(int), 2).is_err());
    }

    #[test]
    fn poles_are_skipped_and_reciprocal_expansion_matches() {
        let bound = DegreeBound {
            num: 2,
            den: 2,
            proven: true,
        };
        // −3 is a pole of the sample.
        let r = reconstruct(sample, &bound, (-4..).map(int), 0).unwrap();
        let u = r.value.at_reciprocal();
        let t = u.taylor_at_zero(3).unwrap();
        assert_eq!(t[0], q(3, 2));
        // f(J) = 3/2 − (25/4)/J + O(1/J²)
        assert_eq!(t[1], q(-25, 4));
    }

    #[test]
    fn known_denominator_reconstruction() {
        let den = UPoly::product_of_linear(&[(int(1), int(2), 1), (int(3), int(1), 2)]);
        let pts: Vec<(Rational, Rational)> = (1..=6)
            .map(|j| (int(j), sample(&int(j)).unwrap()))
            .collect();
        let r = interpolate_with_denominator(&pts, &den, 4).unwrap();
        assert_eq!(r.eval(&int(17)), sample(&int(17)));
        assert_eq!(r.den().degree(), Some(2));
    }

    #[test]
    fn known_denominator_roots_are_checked_not_interpolated() {
        // f = x + 2 over the denominator multiple x − 1, sampled at its root too.
        let den = UPoly::linear(int(-1), int(1));
        let mut pts: Vec<(Rational, Rational)> = (0..=4).map(|j| (int(j), int(j + 2))).collect();
        let r = interpolate_with_denominator(&pts, &den, 2).unwrap();
        assert_eq!(r.eval(&int(1)), Some(int(3)));
        assert_eq!(r.den().degree(), Some(0));
        // A wrong value at the root is caught, not absorbed into `num(1) = 0`.
        pts[1].1 = int(7);
        assert!(matches!(
            interpolate_with_denominator(&pts, &den, 2),
            Err(InterpError::CheckFailed { .. })
        ));
        // A root does not count towards the points the numerator needs.
        assert!(matches!(
            interpolate_with_denominator(&pts[..3], &den, 2),
            Err(InterpError::TooFewPoints { need: 3, have: 2 })
        ));
    }

    #[test]
    fn multivariate_reconstruction_is_certified_on_a_grid() {
        // (x² y − 3 y + 1) / (x y + 2)
        let f = |v: &[Rational]| {
            let (x, y) = (&v[0], &v[1]);
            let num = &(&(&(x * x) * y) - &(&int(3) * y)) + &int(1);
            let den = &(x * y) + &int(2);
            (!den.is_zero()).then(|| &num / &den)
        };
        let bound = MultiDegreeBound {
            num: vec![3, 2],
            den: vec![2, 2],
            proven: true,
        };
        let r = reconstruct_multivariate(f, &bound, 7).unwrap();
        assert!(r.certificate.is_exact(), "{:?}", r.certificate);
        assert_eq!(r.value.num.degrees(), vec![2, 1]);
        assert_eq!(r.value.den.degrees(), vec![1, 1]);
        assert_eq!(r.value.eval(&[q(1, 3), q(-5, 2)]), f(&[q(1, 3), q(-5, 2)]));
    }
}
