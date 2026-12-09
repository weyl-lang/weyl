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

use crate::Rational;

/// A double-double number `hi + lo`. The layout is fixed (`hi` then `lo`), so a slice of
/// them is a slice of `f64` pairs for generated code.
#[derive(Debug, Copy, Clone, PartialEq, PartialOrd, Default)]
#[repr(C)]
pub struct Dd {
    pub hi: f64,
    pub lo: f64,
}

#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

#[inline(always)]
fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    (s, b - (s - a))
}

#[inline(always)]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, a.mul_add(b, -p))
}

impl Dd {
    pub const ZERO: Self = Self { hi: 0.0, lo: 0.0 };
    pub const ONE: Self = Self { hi: 1.0, lo: 0.0 };
    /// Unit roundoff of the format, `2⁻¹⁰⁵` up to a small factor.
    pub const EPSILON: f64 = 4.93038065763132e-32;

    #[inline(always)]
    pub fn from_f64(x: f64) -> Self {
        Self { hi: x, lo: 0.0 }
    }

    #[inline(always)]
    pub fn to_f64(self) -> f64 {
        self.hi + self.lo
    }

    #[inline(always)]
    pub fn abs(self) -> Self {
        if self.hi < 0.0 || (self.hi == 0.0 && self.lo < 0.0) {
            -self
        } else {
            self
        }
    }

    #[inline(always)]
    pub fn mul_f64(self, b: f64) -> Self {
        let (p1, p2) = two_prod(self.hi, b);
        let p2 = p2 + self.lo * b;
        let (hi, lo) = quick_two_sum(p1, p2);
        Self { hi, lo }
    }

    #[inline(always)]
    pub fn add_f64(self, b: f64) -> Self {
        let (s1, s2) = two_sum(self.hi, b);
        let (hi, lo) = quick_two_sum(s1, s2 + self.lo);
        Self { hi, lo }
    }

    pub fn sqrt(self) -> Self {
        if self.hi == 0.0 && self.lo == 0.0 {
            return Self::ZERO;
        }
        if self.hi < 0.0 || (self.hi == 0.0 && self.lo < 0.0) {
            return Self::from_f64(f64::NAN);
        }
        if !self.hi.is_finite() {
            return Self::from_f64(self.hi.sqrt());
        }
        // Scale extreme magnitudes by an exact power of 4 so `ax * ax` never overflows or underflows.
        let (scaled, rescale) = if self.hi > 1e150 {
            let s = f64::from_bits((1023u64 - 512) << 52); // 2^-512
            let r = f64::from_bits((1023u64 + 256) << 52); // 2^256
            (
                Self {
                    hi: self.hi * s,
                    lo: self.lo * s,
                },
                r,
            )
        } else if self.hi < 1e-150 {
            let s = f64::from_bits((1023u64 + 512) << 52); // 2^512
            let r = f64::from_bits((1023u64 - 256) << 52); // 2^-256
            (
                Self {
                    hi: self.hi * s,
                    lo: self.lo * s,
                },
                r,
            )
        } else {
            (self, 1.0)
        };
        // One Newton step on the double-precision root, carried out in double-double.
        let x = 1.0 / scaled.hi.sqrt();
        let ax = scaled.hi * x;
        let (sq_hi, sq_lo) = two_prod(ax, ax);
        let diff = (scaled
            - Self {
                hi: sq_hi,
                lo: sq_lo,
            })
        .hi;
        let (hi, lo) = quick_two_sum(ax, diff * x * 0.5);
        Self {
            hi: hi * rescale,
            lo: lo * rescale,
        }
    }

    /// The double-double nearest to a rational: exact nearest `hi = q.to_f64()` plus the
    /// exact nearest `lo = (q - hi).to_f64()` computed from the rational residual, matching
    /// MLIR's lowering bit-for-bit without truncating intermediate bits.
    pub fn from_rational(q: &Rational) -> Self {
        let hi = q.to_f64();
        if !hi.is_finite() || hi == 0.0 {
            return Self::from_f64(hi);
        }
        let Some(hi_rat) = Rational::from_f64_exact(hi) else {
            return Self::from_f64(hi);
        };
        let lo = (q - &hi_rat).to_f64();
        let (hi, lo) = quick_two_sum(hi, lo);
        Self { hi, lo }
    }
}

impl Neg for Dd {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
}

impl Add for Dd {
    type Output = Self;
    #[inline(always)]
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
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        self + (-o)
    }
}

impl Mul for Dd {
    type Output = Self;
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        let (p1, p2) = two_prod(self.hi, o.hi);
        let p2 = p2 + (self.hi * o.lo + self.lo * o.hi);
        let (hi, lo) = quick_two_sum(p1, p2);
        Self { hi, lo }
    }
}

impl Div for Dd {
    type Output = Self;
    #[inline]
    fn div(self, o: Self) -> Self {
        // Long division: three quotient digits, each corrected by an exact remainder.
        let q1 = self.hi / o.hi;
        let r = self - o.mul_f64(q1);
        let q2 = r.hi / o.hi;
        let r = r - o.mul_f64(q2);
        let q3 = r.hi / o.hi;
        let (hi, lo) = quick_two_sum(q1, q2);
        Self { hi, lo }.add_f64(q3)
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
        q.to_f64()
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
    use num_bigint::BigInt;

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
        // Huge numerator and denominator whose ratio is finite (~1.0) must not produce NaN.
        let pow2048: BigInt = BigInt::from(1u32) << 2048u32;
        let near_one = Rational::new(&pow2048 + 1, pow2048).unwrap();
        let d = Dd::from_rational(&near_one);
        assert!(d.hi.is_finite() && d.lo.is_finite(), "{d:?}");
        assert_eq!(d.to_f64(), 1.0);
        // Exact representable powers of two with >1000-bit operands.
        let pow1000: BigInt = BigInt::from(1u32) << 1000u32;
        let big_pow = Rational::new(pow1000.clone(), BigInt::from(1)).unwrap();
        let small_pow = Rational::new(BigInt::from(1), pow1000).unwrap();
        assert_eq!(big_pow.to_f64(), 2f64.powi(1000));
        assert_eq!(small_pow.to_f64(), 2f64.powi(-1000));
        assert_eq!(Dd::from_rational(&big_pow).to_f64(), 2f64.powi(1000));
        assert_eq!(Dd::from_rational(&small_pow).to_f64(), 2f64.powi(-1000));
    }

    #[test]
    fn ordering_uses_both_words() {
        let a = dd(1.0) + dd(2f64.powi(-70));
        assert!(a > dd(1.0));
        assert!(-a < dd(-1.0));
        assert_eq!((-a).abs(), a);
    }
}
