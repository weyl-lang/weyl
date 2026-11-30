//! Double-double arithmetic (about 106 bits of significand) and the [`Real`] abstraction
//! numerical kernels are generic over (matrix elements, vectors, inner
//! products, the Ritz problem and the final energy differences all run at one precision).
//!
//! Nothing in the exact symbolic path uses this module; it serves the ED oracle and the
//! JIT backend, which must agree on the arithmetic bit for bit.
//!
//! A [`Dd`] is an unevaluated sum `hi + lo` with `|lo| ≤ ulp(hi)/2`. The algorithms are the
//! classical error-free transformations (Knuth's two-sum, the FMA two-product) and the
//! accurate ("IEEE-style") double-double sum and product of Hida, Li and Bailey.

use std::ops::{Add, Div, Mul, Neg, Sub};

use num_bigint::{BigInt, BigUint, Sign};
use crate::Rational;

/// A double-double number `hi + lo`. The layout is fixed (`hi` then `lo`), so a slice of
/// them is a slice of `f64` pairs for generated code.
#[derive(Debug, Copy, Clone, PartialEq, PartialOrd, Default)]
#[repr(C)]
pub struct Dd {
    pub hi: f64,
    pub lo: f64,
}

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

#[inline]
fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    (s, b - (s - a))
}

#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, a.mul_add(b, -p))
}

impl Dd {
    pub const ZERO: Self = Self { hi: 0.0, lo: 0.0 };
    pub const ONE: Self = Self { hi: 1.0, lo: 0.0 };
    /// Unit roundoff of the format, `2⁻¹⁰⁵` up to a small factor.
    pub const EPSILON: f64 = 4.93038065763132e-32;

    #[inline]
    pub fn from_f64(x: f64) -> Self {
        Self { hi: x, lo: 0.0 }
    }

    pub fn to_f64(self) -> f64 {
        self.hi + self.lo
    }

    pub fn abs(self) -> Self {
        if self.hi < 0.0 || (self.hi == 0.0 && self.lo < 0.0) {
            -self
        } else {
            self
        }
    }

    pub fn sqrt(self) -> Self {
        if self.hi <= 0.0 {
            return Self::ZERO;
        }
        // One Newton step on the double-precision root, carried out in double-double.
        let x = 1.0 / self.hi.sqrt();
        let ax = self.hi * x;
        let diff = (self - Self::from_f64(ax) * Self::from_f64(ax)).hi;
        let (hi, lo) = quick_two_sum(ax, diff * x * 0.5);
        Self { hi, lo }
    }

    /// The nearest double-double to a nonnegative integer.
    fn from_biguint(n: &BigUint) -> Self {
        // Horner over 32-bit digits, most significant first; each step is exact until the
        // value exceeds 106 bits, after which it rounds like any double-double product.
        let radix = Self::from_f64(4294967296.0);
        n.iter_u32_digits()
            .rev()
            .fold(Self::ZERO, |acc, d| acc * radix + Self::from_f64(f64::from(d)))
    }

    fn from_bigint(n: &BigInt) -> Self {
        let (sign, mag) = (n.sign(), n.magnitude());
        let v = Self::from_biguint(mag);
        if sign == Sign::Minus { -v } else { v }
    }

    /// The double-double nearest to a rational, up to one rounding of the final division.
    pub fn from_rational(q: &Rational) -> Self {
        Self::from_bigint(q.numer()) / Self::from_biguint(q.denom())
    }
}

impl Neg for Dd {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
}

impl Add for Dd {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        let (s1, s2) = two_sum(self.hi, o.hi);
        let (t1, t2) = two_sum(self.lo, o.lo);
        let (s1, s2) = quick_two_sum(s1, s2 + t1);
        let (hi, lo) = quick_two_sum(s1, s2 + t2);
        Self { hi, lo }
    }
}

impl Sub for Dd {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        self + (-o)
    }
}

impl Mul for Dd {
    type Output = Self;
    #[inline]
    fn mul(self, o: Self) -> Self {
        let (p1, p2) = two_prod(self.hi, o.hi);
        let p2 = p2 + (self.hi * o.lo + self.lo * o.hi);
        let (hi, lo) = quick_two_sum(p1, p2);
        Self { hi, lo }
    }
}

impl Div for Dd {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        // Long division: three quotient digits, each corrected by an exact remainder.
        let q1 = self.hi / o.hi;
        let r = self - o * Self::from_f64(q1);
        let q2 = r.hi / o.hi;
        let r = r - o * Self::from_f64(q2);
        let q3 = r.hi / o.hi;
        let (hi, lo) = quick_two_sum(q1, q2);
        Self { hi, lo } + Self::from_f64(q3)
    }
}

/// The real number type of an ED run: `f64` or [`Dd`].
pub trait Real:
    Copy
    + Send
    + Sync
    + PartialOrd
    + std::fmt::Debug
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + 'static
{
    const ZERO: Self;
    const ONE: Self;
    /// Unit roundoff.
    const EPSILON: f64;
    /// Bytes one value occupies in a state vector.
    const BYTES: u64;
    fn from_f64(x: f64) -> Self;
    fn from_rational(q: &Rational) -> Self;
    fn to_f64(self) -> f64;
    /// The value as a double-double (exact for both implementations).
    fn to_dd(self) -> Dd;
    fn sqrt(self) -> Self;
    fn abs(self) -> Self;
}

impl Real for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const EPSILON: f64 = f64::EPSILON / 2.0;
    const BYTES: u64 = 8;
    fn from_f64(x: f64) -> Self {
        x
    }
    fn from_rational(q: &Rational) -> Self {
        Dd::from_rational(q).to_f64()
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn to_dd(self) -> Dd {
        Dd::from_f64(self)
    }
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    fn abs(self) -> Self {
        f64::abs(self)
    }
}

impl Real for Dd {
    const ZERO: Self = Dd::ZERO;
    const ONE: Self = Dd::ONE;
    const EPSILON: f64 = Dd::EPSILON;
    const BYTES: u64 = 16;
    fn from_f64(x: f64) -> Self {
        Dd::from_f64(x)
    }
    fn from_rational(q: &Rational) -> Self {
        Dd::from_rational(q)
    }
    fn to_f64(self) -> f64 {
        Dd::to_f64(self)
    }
    fn to_dd(self) -> Dd {
        self
    }
    fn sqrt(self) -> Self {
        Dd::sqrt(self)
    }
    fn abs(self) -> Self {
        Dd::abs(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dd(x: f64) -> Dd {
        Dd::from_f64(x)
    }

    #[test]
    fn keeps_what_f64_drops() {
        // 1 + 2⁻⁸⁰ − 1 = 2⁻⁸⁰ exactly; in f64 the small term is lost.
        let tiny = 2f64.powi(-80);
        assert_eq!((dd(1.0) + dd(tiny) - dd(1.0)).to_f64(), tiny);
        assert_eq!(1.0 + tiny - 1.0, 0.0);
    }

    #[test]
    fn product_is_exact_to_the_last_bit_of_two_doubles() {
        // (1 + 2⁻³⁰)² = 1 + 2⁻²⁹ + 2⁻⁶⁰
        let a = dd(1.0) + dd(2f64.powi(-30));
        let sq = a * a;
        let rest = sq - dd(1.0) - dd(2f64.powi(-29));
        assert_eq!(rest.to_f64(), 2f64.powi(-60));
    }

    #[test]
    fn division_and_sqrt_round_trip() {
        let third = dd(1.0) / dd(3.0);
        let back = third * dd(3.0) - dd(1.0);
        assert!(back.to_f64().abs() < 4.0 * Dd::EPSILON, "{back:?}");
        let two = dd(2.0);
        let r = two.sqrt();
        assert!((r * r - two).to_f64().abs() < 8.0 * Dd::EPSILON);
        assert_eq!(dd(0.0).sqrt(), Dd::ZERO);
    }

    #[test]
    fn rationals_convert_beyond_double_precision() {
        let q = Rational::new_i64(1, 3).unwrap();
        let x = Dd::from_rational(&q);
        assert!((x * dd(3.0) - dd(1.0)).to_f64().abs() < 4.0 * Dd::EPSILON);
        // A numerator far beyond 2⁵³ keeps its low bits.
        let big = Rational::new(
            BigInt::from(1u64 << 62) * BigInt::from(1u64 << 30) + BigInt::from(1),
            BigInt::from(1),
        )
        .unwrap();
        let y = Dd::from_rational(&big);
        assert_eq!((y - dd(2f64.powi(92))).to_f64(), 1.0);
        assert_eq!(Dd::from_rational(&Rational::from_i64(-7)).to_f64(), -7.0);
    }

    #[test]
    fn ordering_uses_both_words() {
        let a = dd(1.0) + dd(2f64.powi(-70));
        assert!(a > dd(1.0));
        assert!(-a < dd(-1.0));
        assert_eq!((-a).abs(), a);
    }
}
