//! Exact coefficient fields of the epCUT flow: ℚ and ℚ(J).
//!
//! The flow equations are solved in closed form, so the only operations a coefficient field
//! needs are exact field arithmetic, an exact zero test and the sign of an element. Over ℚ
//! the sign is immediate. Over ℚ(J) an element has a sign only on a [`Chamber`], an open
//! interval of `J` on which it neither vanishes nor has a pole; [`RatFn::sign_on`] decides
//! that exactly with a Sturm sequence and reports the wall otherwise.

use std::fmt;
use std::hash::Hash;

use weyl_num::Rational;

/// An exact field in which the flow equations are integrated.
///
/// `Ord` is a structural total order used only to keep maps deterministic; the order that
/// matters physically is [`FlowField::sign`].
pub trait FlowField: Clone + Eq + Ord + Hash + fmt::Debug + fmt::Display {
    /// What fixes the sign of an element: nothing for ℚ, a [`Chamber`] for ℚ(J).
    type Order: Clone + fmt::Debug;

    fn zero() -> Self;
    fn one() -> Self;
    fn from_i64(n: i64) -> Self;
    fn from_rational(r: &Rational) -> Self;
    fn is_zero(&self) -> bool;
    fn add(&self, rhs: &Self) -> Self;
    fn sub(&self, rhs: &Self) -> Self;
    fn mul(&self, rhs: &Self) -> Self;
    fn neg(&self) -> Self;
    /// Multiplicative inverse, `None` for zero.
    fn inv(&self) -> Option<Self>;
    /// The sign (−1, 0 or 1) of the element, or a description of why it has none.
    fn sign(&self, order: &Self::Order) -> Result<i8, String>;
}

impl FlowField for Rational {
    type Order = ();

    fn zero() -> Self {
        Rational::zero()
    }

    fn one() -> Self {
        Rational::one()
    }

    fn from_i64(n: i64) -> Self {
        Rational::from_i64(n)
    }

    fn from_rational(r: &Rational) -> Self {
        r.clone()
    }

    fn is_zero(&self) -> bool {
        Rational::is_zero(self)
    }

    fn add(&self, rhs: &Self) -> Self {
        self + rhs
    }

    fn sub(&self, rhs: &Self) -> Self {
        self - rhs
    }

    fn mul(&self, rhs: &Self) -> Self {
        self * rhs
    }

    fn neg(&self) -> Self {
        -self.clone()
    }

    fn inv(&self) -> Option<Self> {
        Rational::inv(self).ok()
    }

    fn sign(&self, _order: &()) -> Result<i8, String> {
        Ok(rational_sign(self))
    }
}

fn rational_sign(r: &Rational) -> i8 {
    match r.cmp(&Rational::zero()) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

// ---------------------------------------------------------------------------------------
// Polynomials over ℚ, coefficients from the constant term upwards, no trailing zeros.
// ---------------------------------------------------------------------------------------

type Poly = Vec<Rational>;

fn trim(mut p: Poly) -> Poly {
    while p.last().is_some_and(Rational::is_zero) {
        p.pop();
    }
    p
}

fn poly_add(a: &[Rational], b: &[Rational]) -> Poly {
    let mut out = Vec::with_capacity(a.len().max(b.len()));
    for i in 0..a.len().max(b.len()) {
        out.push(match (a.get(i), b.get(i)) {
            (Some(x), Some(y)) => x + y,
            (Some(x), None) | (None, Some(x)) => x.clone(),
            (None, None) => unreachable!(),
        });
    }
    trim(out)
}

fn poly_scale(a: &[Rational], c: &Rational) -> Poly {
    trim(a.iter().map(|x| x * c).collect())
}

fn poly_mul(a: &[Rational], b: &[Rational]) -> Poly {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![Rational::zero(); a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            out[i + j] = &out[i + j] + &(x * y);
        }
    }
    trim(out)
}

/// Quotient and remainder of `a` by the nonzero polynomial `b`.
fn poly_divrem(a: &[Rational], b: &[Rational]) -> (Poly, Poly) {
    let lead = b.last().expect("division by the zero polynomial");
    let mut rem: Poly = a.to_vec();
    if a.len() < b.len() {
        return (Vec::new(), trim(rem));
    }
    let mut quot = vec![Rational::zero(); a.len() - b.len() + 1];
    for shift in (0..quot.len()).rev() {
        let top = &rem[shift + b.len() - 1];
        if top.is_zero() {
            continue;
        }
        let factor = top / lead;
        for (i, y) in b.iter().enumerate() {
            rem[shift + i] = &rem[shift + i] - &(&factor * y);
        }
        quot[shift] = factor;
    }
    (trim(quot), trim(rem))
}

fn poly_monic(a: &[Rational]) -> Poly {
    match a.last() {
        None => Vec::new(),
        Some(lead) => {
            let inv = lead
                .inv()
                .expect("a trimmed polynomial has a nonzero leading coefficient");
            a.iter().map(|x| x * &inv).collect()
        }
    }
}

/// Monic greatest common divisor (the zero polynomial when both arguments vanish).
fn poly_gcd(a: &[Rational], b: &[Rational]) -> Poly {
    let (mut x, mut y) = (a.to_vec(), b.to_vec());
    while !y.is_empty() {
        let (_, r) = poly_divrem(&x, &y);
        x = y;
        y = r;
    }
    poly_monic(&x)
}

fn poly_eval(a: &[Rational], at: &Rational) -> Rational {
    let mut acc = Rational::zero();
    for c in a.iter().rev() {
        acc = &(&acc * at) + c;
    }
    acc
}

fn poly_derivative(a: &[Rational]) -> Poly {
    trim(
        a.iter()
            .enumerate()
            .skip(1)
            .map(|(i, c)| c * &Rational::from_i64(i as i64))
            .collect(),
    )
}

fn poly_display(a: &[Rational]) -> String {
    if a.is_empty() {
        return "0".to_string();
    }
    let mut parts = Vec::new();
    for (i, c) in a.iter().enumerate() {
        if c.is_zero() {
            continue;
        }
        parts.push(match i {
            0 => format!("{c}"),
            1 => format!("({c})*J"),
            _ => format!("({c})*J^{i}"),
        });
    }
    parts.join(" + ")
}

/// Number of distinct real roots of the nonzero polynomial `p` strictly inside `(lo, hi)`.
fn roots_inside(p: &[Rational], lo: &Rational, hi: &Rational) -> usize {
    // Roots at the end points are outside the open interval: divide them out.
    let mut p = p.to_vec();
    for end in [lo, hi] {
        let linear = vec![-end.clone(), Rational::one()];
        while p.len() > 1 && poly_eval(&p, end).is_zero() {
            p = poly_divrem(&p, &linear).0;
        }
    }
    if p.len() <= 1 {
        return 0;
    }
    // Sturm chain of the square-free part.
    let g = poly_gcd(&p, &poly_derivative(&p));
    let square_free = poly_divrem(&p, &g).0;
    let mut chain = vec![square_free.clone(), poly_derivative(&square_free)];
    while chain.last().is_some_and(|q| !q.is_empty()) {
        let k = chain.len();
        let (_, r) = poly_divrem(&chain[k - 2], &chain[k - 1]);
        chain.push(poly_scale(&r, &Rational::from_i64(-1)));
    }
    let changes = |at: &Rational| {
        let mut count = 0usize;
        let mut last = 0i8;
        for q in &chain {
            let s = rational_sign(&poly_eval(q, at));
            if s != 0 {
                if last != 0 && s != last {
                    count += 1;
                }
                last = s;
            }
        }
        count
    };
    changes(lo) - changes(hi)
}

/// An open interval `(lo, hi)` of the symbolic parameter `J` on which signs are taken.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chamber {
    lo: Rational,
    hi: Rational,
}

impl Chamber {
    /// The open interval `(lo, hi)`; `None` unless `lo < hi`.
    pub fn new(lo: Rational, hi: Rational) -> Option<Self> {
        (lo < hi).then_some(Self { lo, hi })
    }

    pub fn lo(&self) -> &Rational {
        &self.lo
    }

    pub fn hi(&self) -> &Rational {
        &self.hi
    }

    fn midpoint(&self) -> Rational {
        &(&self.lo + &self.hi) * &Rational::new_i64(1, 2).expect("2 is nonzero")
    }
}

/// An element of ℚ(J) in lowest terms with a monic denominator.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RatFn {
    num: Poly,
    den: Poly,
}

impl RatFn {
    fn normalized(num: Poly, den: Poly) -> Self {
        let num = trim(num);
        let den = trim(den);
        assert!(!den.is_empty(), "rational function with a zero denominator");
        if num.is_empty() {
            return Self {
                num,
                den: vec![Rational::one()],
            };
        }
        if den.len() == 1 {
            let d0 = &den[0];
            if *d0 == Rational::one() {
                return Self { num, den };
            }
            let lead = d0.inv().expect("nonzero lead");
            return Self {
                num: poly_scale(&num, &lead),
                den: vec![Rational::one()],
            };
        }
        let g = poly_gcd(&num, &den);
        let (num, den) = if g.len() <= 1 {
            (num, den)
        } else {
            (poly_divrem(&num, &g).0, poly_divrem(&den, &g).0)
        };
        let lead = den
            .last()
            .expect("nonzero denominator")
            .inv()
            .expect("nonzero lead");
        Self {
            num: poly_scale(&num, &lead),
            den: poly_scale(&den, &lead),
        }
    }

    /// The symbol `J` itself.
    pub fn symbol() -> Self {
        Self {
            num: vec![Rational::zero(), Rational::one()],
            den: vec![Rational::one()],
        }
    }

    /// The polynomial with the given coefficients, constant term first.
    pub fn polynomial(coeffs: &[Rational]) -> Self {
        Self::normalized(coeffs.to_vec(), vec![Rational::one()])
    }

    /// Numerator coefficients, constant term first (empty for zero).
    pub fn numerator(&self) -> &[Rational] {
        &self.num
    }

    /// Denominator coefficients, constant term first; monic.
    pub fn denominator(&self) -> &[Rational] {
        &self.den
    }

    /// The value at `J = at`, or `None` at a pole.
    pub fn eval(&self, at: &Rational) -> Option<Rational> {
        let d = poly_eval(&self.den, at);
        if d.is_zero() {
            return None;
        }
        Some(&poly_eval(&self.num, at) / &d)
    }

    /// The sign of the function on the whole chamber, or the reason it has none there: a
    /// zero or a pole strictly inside the interval.
    pub fn sign_on(&self, chamber: &Chamber) -> Result<i8, String> {
        if self.num.is_empty() {
            return Ok(0);
        }
        for (what, p) in [("vanishes", &self.num), ("has a pole", &self.den)] {
            if roots_inside(p, &chamber.lo, &chamber.hi) > 0 {
                let place = if p.len() == 2 {
                    format!("at J = {}", &(-p[0].clone()) / &p[1])
                } else {
                    format!("at a root of {}", poly_display(p))
                };
                return Err(format!(
                    "{self} {what} {place}, inside the chamber ({}, {})",
                    chamber.lo, chamber.hi
                ));
            }
        }
        let mid = chamber.midpoint();
        Ok(rational_sign(&poly_eval(&self.num, &mid)) * rational_sign(&poly_eval(&self.den, &mid)))
    }
}

impl fmt::Display for RatFn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den.len() == 1 {
            write!(f, "{}", poly_display(&self.num))
        } else {
            write!(
                f,
                "({})/({})",
                poly_display(&self.num),
                poly_display(&self.den)
            )
        }
    }
}

impl FlowField for RatFn {
    type Order = Chamber;

    fn zero() -> Self {
        Self {
            num: Vec::new(),
            den: vec![Rational::one()],
        }
    }

    fn one() -> Self {
        Self {
            num: vec![Rational::one()],
            den: vec![Rational::one()],
        }
    }

    fn from_i64(n: i64) -> Self {
        if n == 0 {
            Self::zero()
        } else {
            Self {
                num: vec![Rational::from_i64(n)],
                den: vec![Rational::one()],
            }
        }
    }

    fn from_rational(r: &Rational) -> Self {
        if r.is_zero() {
            Self::zero()
        } else {
            Self {
                num: vec![r.clone()],
                den: vec![Rational::one()],
            }
        }
    }

    fn is_zero(&self) -> bool {
        self.num.is_empty()
    }

    fn add(&self, rhs: &Self) -> Self {
        if self.num.is_empty() {
            return rhs.clone();
        }
        if rhs.num.is_empty() {
            return self.clone();
        }
        if self.den == rhs.den {
            if self.den.len() == 1 {
                return Self {
                    num: trim(poly_add(&self.num, &rhs.num)),
                    den: vec![Rational::one()],
                };
            }
            return Self::normalized(poly_add(&self.num, &rhs.num), self.den.clone());
        }
        Self::normalized(
            poly_add(
                &poly_mul(&self.num, &rhs.den),
                &poly_mul(&rhs.num, &self.den),
            ),
            poly_mul(&self.den, &rhs.den),
        )
    }

    fn sub(&self, rhs: &Self) -> Self {
        self.add(&rhs.neg())
    }

    fn mul(&self, rhs: &Self) -> Self {
        if self.num.is_empty() || rhs.num.is_empty() {
            return Self::zero();
        }
        if self.den.len() == 1 && rhs.den.len() == 1 {
            return Self {
                num: poly_mul(&self.num, &rhs.num),
                den: vec![Rational::one()],
            };
        }
        Self::normalized(poly_mul(&self.num, &rhs.num), poly_mul(&self.den, &rhs.den))
    }

    fn neg(&self) -> Self {
        Self {
            num: poly_scale(&self.num, &Rational::from_i64(-1)),
            den: self.den.clone(),
        }
    }

    fn inv(&self) -> Option<Self> {
        if self.num.is_empty() {
            return None;
        }
        Some(Self::normalized(self.den.clone(), self.num.clone()))
    }

    fn sign(&self, order: &Chamber) -> Result<i8, String> {
        self.sign_on(order)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(n: i64, d: i64) -> Rational {
        Rational::new_i64(n, d).unwrap()
    }

    fn poly(c: &[i64]) -> RatFn {
        RatFn::polynomial(&c.iter().map(|&x| Rational::from_i64(x)).collect::<Vec<_>>())
    }

    #[test]
    fn arithmetic_reduces_to_lowest_terms() {
        let j = RatFn::symbol();
        // (J² − 1)/(J − 1) = J + 1.
        let a = poly(&[-1, 0, 1]).mul(&poly(&[-1, 1]).inv().unwrap());
        assert_eq!(a, poly(&[1, 1]));
        // 1/(J+1) + 1/(J−1) = 2J/(J²−1).
        let b = poly(&[1, 1])
            .inv()
            .unwrap()
            .add(&poly(&[-1, 1]).inv().unwrap());
        assert_eq!(b, poly(&[0, 2]).mul(&poly(&[-1, 0, 1]).inv().unwrap()));
        assert_eq!(b.denominator(), poly(&[-1, 0, 1]).numerator());
        assert!(j.sub(&j).is_zero());
        assert_eq!(RatFn::zero().inv(), None);
        // Field identities agree with evaluation at a point.
        let at = q(7, 3);
        let c = a.mul(&b).sub(&j.inv().unwrap());
        let expect = &(&a.eval(&at).unwrap() * &b.eval(&at).unwrap()) - &at.inv().unwrap();
        assert_eq!(c.eval(&at).unwrap(), expect);
        assert_eq!(poly(&[-1, 1]).inv().unwrap().eval(&q(1, 1)), None);
    }

    #[test]
    fn signs_are_decided_on_the_whole_chamber() {
        let chamber = Chamber::new(q(1, 1), q(2, 1)).unwrap();
        assert_eq!(Chamber::new(q(2, 1), q(2, 1)), None);
        // 3 − 2J changes sign at 3/2.
        let err = poly(&[3, -2]).sign_on(&chamber).unwrap_err();
        assert!(err.contains("J = 3/2"), "{err}");
        // J − 1 and J − 2 vanish only at the end points.
        assert_eq!(poly(&[-1, 1]).sign_on(&chamber), Ok(1));
        assert_eq!(poly(&[-2, 1]).sign_on(&chamber), Ok(-1));
        assert_eq!(poly(&[5, -2]).sign_on(&chamber), Ok(1));
        assert_eq!(RatFn::zero().sign_on(&chamber), Ok(0));
        // A pole inside the chamber leaves the sign undetermined.
        assert!(poly(&[-3, 2]).inv().unwrap().sign_on(&chamber).is_err());
        // Higher degree: (J − 1)²(J² − 2) has the irrational root √2 inside (1, 2), while
        // J² + 1 and (J − 3)² have none.
        assert!(
            poly(&[-1, 1])
                .mul(&poly(&[-1, 1]))
                .mul(&poly(&[-2, 0, 1]))
                .sign_on(&chamber)
                .is_err()
        );
        assert_eq!(poly(&[1, 0, 1]).sign_on(&chamber), Ok(1));
        assert_eq!(
            poly(&[-3, 1]).mul(&poly(&[-3, 1])).neg().sign_on(&chamber),
            Ok(-1)
        );
        // A double root inside the chamber is still a wall.
        assert!(
            poly(&[-3, 2])
                .mul(&poly(&[-3, 2]))
                .sign_on(&chamber)
                .is_err()
        );
    }
}
