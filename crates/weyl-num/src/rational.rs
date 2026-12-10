//! Arbitrary-precision rational arithmetic, multi-prime Chinese Remainder Theorem (CRT)
//! with centered representatives, and Wang's rational reconstruction algorithm.

use std::cmp::Ordering;
use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Sub};

use num_bigint::{BigInt, BigUint, Sign};
use num_integer::Integer;
use num_traits::{One, Signed, ToPrimitive, Zero};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum NumError {
    #[error("division by zero")]
    DivisionByZero,
    #[error("not an exact rational: expected an integer, `p/q` or a finite decimal")]
    Unparsable,
    #[error("moduli in CRT are not pairwise coprime")]
    NonCoprimeModuli,
    #[error("empty CRT residue list")]
    EmptyResidues,
    #[error("the prime pool cannot exceed the required reconstruction bound")]
    InsufficientPrimes,
    #[error("coefficient denominator does not divide the declared common denominator")]
    DenominatorMismatch,
}

/// Exact arbitrary-precision rational number `num / den` kept in lowest terms with `den > 0`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct Rational {
    num: BigInt,
    den: BigUint,
}

impl<'de> Deserialize<'de> for Rational {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct RawRational {
            num: BigInt,
            den: BigUint,
        }
        let raw = RawRational::deserialize(deserializer)?;
        if raw.den.is_zero() {
            return Err(serde::de::Error::custom(
                "rational denominator cannot be zero",
            ));
        }
        Ok(Self::from_parts_normalized(raw.num, raw.den))
    }
}

impl Rational {
    /// Non-negative arbitrary-precision GCD of two integer-valued rationals (or `None` if either is non-integer).
    pub fn gcd_integers(&self, other: &Self) -> Option<Self> {
        if !self.is_integer() || !other.is_integer() {
            return None;
        }
        let g = self.num.magnitude().gcd(other.num.magnitude());
        Some(Self {
            num: BigInt::from(g),
            den: BigUint::one(),
        })
    }

    pub fn zero() -> Self {
        Self {
            num: BigInt::zero(),
            den: BigUint::one(),
        }
    }

    pub fn one() -> Self {
        Self {
            num: BigInt::one(),
            den: BigUint::one(),
        }
    }

    pub fn from_i64(n: i64) -> Self {
        Self {
            num: BigInt::from(n),
            den: BigUint::one(),
        }
    }

    pub fn from_bigint(n: BigInt) -> Self {
        Self {
            num: n,
            den: BigUint::one(),
        }
    }

    pub fn from_u64(n: u64) -> Self {
        Self {
            num: BigInt::from(n),
            den: BigUint::one(),
        }
    }

    /// Construct a normalized rational `num / den`. Returns `Err` if `den == 0`.
    pub fn new(num: BigInt, den: BigInt) -> Result<Self, NumError> {
        if den.is_zero() {
            return Err(NumError::DivisionByZero);
        }
        let (num, den_mag) = if den.is_negative() {
            (-num, (-den).into_parts().1)
        } else {
            (num, den.into_parts().1)
        };
        Ok(Self::from_parts_normalized(num, den_mag))
    }

    pub fn new_i64(num: i64, den: i64) -> Result<Self, NumError> {
        Self::new(BigInt::from(num), BigInt::from(den))
    }

    /// Construct from an already-reduced `(num, den)` with `den > 0` and `gcd(|num|, den) == 1`.
    #[inline]
    pub fn from_reduced_i64_u64(num: i64, den: u64) -> Self {
        debug_assert!(den > 0);
        if num == 0 {
            return Self::zero();
        }
        Self {
            num: BigInt::from(num),
            den: BigUint::from(den),
        }
    }

    fn from_parts_normalized(num: BigInt, den: BigUint) -> Self {
        if num.is_zero() {
            return Self::zero();
        }
        if den.is_one() {
            return Self { num, den };
        }
        let (sign, num_mag) = num.into_parts();
        let g = num_mag.gcd(&den);
        if g.is_one() {
            return Self {
                num: BigInt::from_biguint(sign, num_mag),
                den,
            };
        }
        let red_num = BigInt::from_biguint(sign, num_mag / &g);
        let red_den = den / g;
        Self {
            num: red_num,
            den: red_den,
        }
    }

    pub fn numer(&self) -> &BigInt {
        &self.num
    }

    pub fn denom(&self) -> &BigUint {
        &self.den
    }

    /// Exact fractional part `self - floor(self) ∈ [0, 1)` computed via integer division.
    pub fn fract_euclid(&self) -> Self {
        let d = BigInt::from(self.den.clone());
        let rem = self.num.mod_floor(&d);
        Self::from_parts_normalized(rem, self.den.clone())
    }

    pub fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    pub fn is_integer(&self) -> bool {
        self.den.is_one()
    }

    pub fn inv(&self) -> Result<Self, NumError> {
        if self.is_zero() {
            return Err(NumError::DivisionByZero);
        }
        // `self` is already in lowest terms with `den > 0`, so `gcd(|num|, den) == 1`.
        let num = BigInt::from_biguint(self.num.sign(), self.den.clone());
        let den = self.num.magnitude().clone();
        Ok(Self { num, den })
    }

    /// Exact rational representation of any finite IEEE-754 `f64` (`None` for NaN/infinity).
    pub fn from_f64_exact(x: f64) -> Option<Self> {
        if !x.is_finite() {
            return None;
        }
        if x == 0.0 {
            return Some(Self::zero());
        }
        let bits = x.to_bits();
        let neg = (bits >> 63) != 0;
        let raw_exp = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        let (mant, exp) = if raw_exp == 0 {
            (frac, -1074i32)
        } else {
            (frac | (1u64 << 52), raw_exp - 1023 - 52)
        };
        let tz = mant.trailing_zeros() as i32;
        let m = mant >> tz;
        let e = exp + tz;
        let (num, den) = if e >= 0 {
            (BigUint::from(m) << (e as u32), BigUint::one())
        } else {
            (BigUint::from(m), BigUint::one() << ((-e) as u32))
        };
        let sign = if neg { Sign::Minus } else { Sign::Plus };
        Some(Self {
            num: BigInt::from_biguint(sign, num),
            den,
        })
    }

    pub fn to_f64(&self) -> f64 {
        if self.num.is_zero() {
            return 0.0;
        }
        let neg = self.num.sign() == Sign::Minus;
        let a = self.num.magnitude();
        let b = &self.den;
        let diff = a.bits() as i64 - b.bits() as i64;
        if diff > 1024 {
            return if neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        if diff < -1075 {
            return if neg { -0.0 } else { 0.0 };
        }
        let mut exp = diff;
        let less = if exp >= 0 {
            *a < (b << (exp as u64))
        } else {
            (a << ((-exp) as u64)) < *b
        };
        if less {
            exp -= 1;
        }
        if exp > 1023 {
            return if neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        if exp < -1075 {
            return if neg { -0.0 } else { 0.0 };
        }
        let scale = if exp >= -1022 { 52 - exp } else { 1074 };
        let (mut q, rem, div) = if scale >= 0 {
            let (q, rem) = (a << (scale as u64)).div_rem(b);
            (q, rem, std::borrow::Cow::Borrowed(b))
        } else {
            let d = b << ((-scale) as u64);
            let (q, rem) = a.div_rem(&d);
            (q, rem, std::borrow::Cow::Owned(d))
        };
        match (&rem << 1u32).cmp(div.as_ref()) {
            Ordering::Greater => q += 1u32,
            Ordering::Equal if q.bit(0) => q += 1u32,
            _ => {}
        }
        let mut q_u64 = q.to_u64().unwrap_or(0);
        let sign_bit = (neg as u64) << 63;
        let bits = if exp >= -1022 {
            if q_u64 == (1u64 << 53) {
                q_u64 >>= 1;
                exp += 1;
            }
            if exp > 1023 {
                return if neg {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
            }
            sign_bit | (((exp + 1023) as u64) << 52) | (q_u64 & ((1u64 << 52) - 1))
        } else if q_u64 == (1u64 << 52) {
            sign_bit | (1u64 << 52)
        } else {
            sign_bit | q_u64
        };
        f64::from_bits(bits)
    }
}

impl std::str::FromStr for Rational {
    type Err = NumError;

    /// An exact rational written as an integer, `p/q` or a finite decimal (`0.05`, `-1e-3`).
    fn from_str(text: &str) -> Result<Self, NumError> {
        parse_exact(text).ok_or(NumError::Unparsable)
    }
}

fn parse_exact(text: &str) -> Option<Rational> {
    let s = text.trim();
    if let Some((p, q)) = s.split_once('/') {
        let p: BigInt = p.trim().parse().ok()?;
        let q: BigInt = q.trim().parse().ok()?;
        return Rational::new(p, q).ok();
    }
    let (mantissa, exp10) = match s.split_once(['e', 'E']) {
        Some((m, e)) => (m, e.parse::<i32>().ok()?),
        None => (s, 0),
    };
    let (neg, digits) = match mantissa.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, mantissa.strip_prefix('+').unwrap_or(mantissa)),
    };
    let (int, frac) = digits.split_once('.').unwrap_or((digits, ""));
    if int.is_empty() && frac.is_empty()
        || !int.chars().chain(frac.chars()).all(|c| c.is_ascii_digit())
    {
        return None;
    }
    let mut num: BigInt = format!("{int}{frac}").parse().ok()?;
    if neg {
        num = -num;
    }
    // `10^shift` is materialized: a decimal exponent past this bound is refused rather
    // than allocated.
    const MAX_DECIMAL_SHIFT: u32 = 4096;
    let shift = exp10.checked_sub(i32::try_from(frac.len()).ok()?)?;
    if shift.unsigned_abs() > MAX_DECIMAL_SHIFT {
        return None;
    }
    let ten = |n: u32| BigInt::from(10u32).pow(n);
    if shift >= 0 {
        Rational::new(num * ten(shift as u32), BigInt::from(1))
    } else {
        Rational::new(num, ten(shift.unsigned_abs()))
    }
    .ok()
}

impl Default for Rational {
    fn default() -> Self {
        Self::zero()
    }
}

impl fmt::Display for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den.is_one() {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

impl PartialOrd for Rational {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Rational {
    fn cmp(&self, other: &Self) -> Ordering {
        let s_cmp = self.num.sign().cmp(&other.num.sign());
        if s_cmp != Ordering::Equal {
            return s_cmp;
        }
        if self.den == other.den {
            return self.num.cmp(&other.num);
        }
        let lhs = &self.num * BigInt::from(other.den.clone());
        let rhs = &other.num * BigInt::from(self.den.clone());
        lhs.cmp(&rhs)
    }
}

impl Add for Rational {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        if self.is_zero() {
            return rhs;
        }
        if rhs.is_zero() {
            return self;
        }
        if self.den == rhs.den {
            return Self::from_parts_normalized(self.num + rhs.num, self.den);
        }
        let num =
            self.num * BigInt::from(rhs.den.clone()) + rhs.num * BigInt::from(self.den.clone());
        let den = self.den * rhs.den;
        Self::from_parts_normalized(num, den)
    }
}

impl Add for &Rational {
    type Output = Rational;

    fn add(self, rhs: Self) -> Self::Output {
        if self.is_zero() {
            return rhs.clone();
        }
        if rhs.is_zero() {
            return self.clone();
        }
        if self.den == rhs.den {
            return Rational::from_parts_normalized(&self.num + &rhs.num, self.den.clone());
        }
        let num =
            &self.num * BigInt::from(rhs.den.clone()) + &rhs.num * BigInt::from(self.den.clone());
        let den = &self.den * &rhs.den;
        Rational::from_parts_normalized(num, den)
    }
}

impl Sub for Rational {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        if rhs.is_zero() {
            return self;
        }
        if self.is_zero() {
            return -rhs;
        }
        if self.den == rhs.den {
            return Self::from_parts_normalized(self.num - rhs.num, self.den);
        }
        let num =
            self.num * BigInt::from(rhs.den.clone()) - rhs.num * BigInt::from(self.den.clone());
        let den = self.den * rhs.den;
        Self::from_parts_normalized(num, den)
    }
}

impl Mul for Rational {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        if self.is_zero() || rhs.is_zero() {
            return Self::zero();
        }
        let num = self.num * rhs.num;
        let den = self.den * rhs.den;
        Self::from_parts_normalized(num, den)
    }
}

impl Mul for &Rational {
    type Output = Rational;

    fn mul(self, rhs: Self) -> Self::Output {
        if self.is_zero() || rhs.is_zero() {
            return Rational::zero();
        }
        let num = &self.num * &rhs.num;
        let den = &self.den * &rhs.den;
        Rational::from_parts_normalized(num, den)
    }
}

impl Div for Rational {
    type Output = Self;

    fn div(self, rhs: Self) -> Self::Output {
        assert!(!rhs.is_zero(), "Rational division by zero");
        if self.is_zero() {
            return Self::zero();
        }
        let (rhs_sign, rhs_mag) = rhs.num.into_parts();
        let inv_num = BigInt::from_biguint(rhs_sign, rhs.den);
        Self::from_parts_normalized(self.num * inv_num, self.den * rhs_mag)
    }
}

impl Div for &Rational {
    type Output = Rational;

    fn div(self, rhs: Self) -> Self::Output {
        assert!(!rhs.is_zero(), "Rational division by zero");
        if self.is_zero() {
            return Rational::zero();
        }
        let inv_num = BigInt::from_biguint(rhs.num.sign(), rhs.den.clone());
        Rational::from_parts_normalized(&self.num * inv_num, &self.den * rhs.num.magnitude())
    }
}

impl Sub for &Rational {
    type Output = Rational;

    fn sub(self, rhs: Self) -> Self::Output {
        if rhs.is_zero() {
            return self.clone();
        }
        if self.is_zero() {
            return -rhs.clone();
        }
        if self.den == rhs.den {
            return Rational::from_parts_normalized(&self.num - &rhs.num, self.den.clone());
        }
        let num =
            &self.num * BigInt::from(rhs.den.clone()) - &rhs.num * BigInt::from(self.den.clone());
        let den = &self.den * &rhs.den;
        Rational::from_parts_normalized(num, den)
    }
}

impl Rational {
    /// Absolute value $|r|$.
    pub fn abs(&self) -> Self {
        Self {
            num: self.num.abs(),
            den: self.den.clone(),
        }
    }

    /// Greatest common divisor of two rationals: the largest `g ≥ 0` such that both are
    /// integer multiples of `g` (`gcd(a/b, c/d) = gcd(a·d, c·b) / (b·d)`).
    pub fn gcd(&self, other: &Self) -> Self {
        let lhs = self.num.magnitude() * &other.den;
        let rhs = other.num.magnitude() * &self.den;
        let num = lhs.gcd(&rhs);
        Self::from_parts_normalized(BigInt::from(num), &self.den * &other.den)
    }

    /// Construct from a [`BigInt`] numerator and [`BigUint`] denominator (normalized).
    pub fn from_big_parts(num: BigInt, den: BigUint) -> Result<Self, NumError> {
        if den.is_zero() {
            return Err(NumError::DivisionByZero);
        }
        Ok(Self::from_parts_normalized(num, den))
    }
}

impl Neg for Rational {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self {
            num: -self.num,
            den: self.den,
        }
    }
}

/// Combine residues `[(r_i, p_i)]` via the Chinese Remainder Theorem,
/// returning `(a_mod_m, M)` where `0 <= a_mod_m < M` and `M = prod p_i`.
pub fn crt_merge_unsigned(residues: &[(u64, u64)]) -> Result<(BigUint, BigUint), NumError> {
    if residues.is_empty() {
        return Err(NumError::EmptyResidues);
    }
    if residues.iter().any(|&(_, p)| p == 0) {
        return Err(NumError::DivisionByZero);
    }
    let mut acc = BigUint::from(residues[0].0 % residues[0].1);
    let mut modulus = BigUint::from(residues[0].1);

    for &(r_i, p_i) in &residues[1..] {
        if p_i == 1 {
            continue;
        }
        let m_mod = (&modulus % p_i).to_u64().unwrap();
        let Some(inv_m) = crate::fp::mod_inv_u64(m_mod, p_i) else {
            return Err(NumError::NonCoprimeModuli);
        };
        let acc_mod = (&acc % p_i).to_u64().unwrap();
        let target = r_i % p_i;
        let diff = if target >= acc_mod {
            target - acc_mod
        } else {
            p_i - (acc_mod - target)
        };
        let k = ((diff as u128 * inv_m as u128) % (p_i as u128)) as u64;
        if k != 0 {
            acc += &modulus * k;
        }
        modulus *= p_i;
    }

    Ok((acc, modulus))
}

/// Multi-prime CRT merging returning the **centered** integer representative
/// `x ∈ (-M/2, M/2]` along with `M = prod p_i`.
pub fn crt_merge_centered(residues: &[(u64, u64)]) -> Result<(BigInt, BigUint), NumError> {
    let (a, m) = crt_merge_unsigned(residues)?;
    let half = &m >> 1usize;
    let centered = if a > half {
        BigInt::from(a) - BigInt::from(m.clone())
    } else {
        BigInt::from(a)
    };
    Ok((centered, m))
}

/// Wang's rational reconstruction algorithm.
///
/// Given residue `a` modulo `m`, recovers the unique reduced rational `n / d`
/// satisfying `n ≡ a * d (mod m)`, `|n| <= bound`, `1 <= d <= bound`, and `gcd(|n|, d) = 1`,
/// where `bound = floor(sqrt((m - 1) / 2))`.
pub fn rational_reconstruct(a: &BigUint, m: &BigUint) -> Option<Rational> {
    if m <= &BigUint::one() {
        return None;
    }
    let bound = ((m - BigUint::one()) >> 1usize).sqrt();
    if bound.is_zero() {
        return None;
    }
    let a_red = a % m;
    if a_red.is_zero() {
        return Some(Rational::zero());
    }
    let bound_i = BigInt::from(bound.clone());

    let mut r0 = BigInt::from(m.clone());
    let mut r1 = BigInt::from(a_red);
    let mut t0 = BigInt::zero();
    let mut t1 = BigInt::one();

    while r1 > bound_i {
        let (q, r2) = r0.div_rem(&r1);
        let t2 = &t0 - &q * &t1;
        r0 = r1;
        r1 = r2;
        t0 = t1;
        t1 = t2;
    }

    let (num, den_i) = if t1.is_negative() {
        (-r1, -t1)
    } else {
        (r1, t1)
    };

    if den_i.is_zero() || den_i > bound_i {
        return None;
    }
    let (_, num_mag) = num.clone().into_parts();
    let (den_sign, den_mag) = den_i.into_parts();
    if den_sign != Sign::Plus || num_mag > bound {
        return None;
    }
    if !num_mag.gcd(&den_mag).is_one() {
        return None;
    }

    // Double-check congruence: num ≡ a * den (mod m)
    let m_i = BigInt::from(m.clone());
    let lhs = ((&num % &m_i) + &m_i) % &m_i;
    let rhs = (BigInt::from(a.clone()) * BigInt::from(den_mag.clone())) % &m_i;
    if lhs != rhs {
        return None;
    }

    Some(Rational { num, den: den_mag })
}

#[cfg(test)]
mod parse_tests {
    use super::*;

    fn q(n: i64, d: i64) -> Rational {
        Rational::new_i64(n, d).unwrap()
    }

    fn parse_rational(s: &str) -> Option<Rational> {
        s.parse().ok()
    }

    #[test]
    fn parses_exact_rationals() {
        assert_eq!(parse_rational("1/20"), Some(q(1, 20)));
        assert_eq!(parse_rational(" 1 / 20 "), Some(q(1, 20)));
        assert_eq!(parse_rational("0.05"), Some(q(1, 20)));
        assert_eq!(parse_rational("-1e-3"), Some(q(-1, 1000)));
        assert_eq!(parse_rational("2.5E1"), Some(q(25, 1)));
        assert_eq!(parse_rational("0"), Some(q(0, 1)));
        assert_eq!(parse_rational("1/0"), None);
        assert_eq!(parse_rational("."), None);
        assert_eq!(parse_rational("abc"), None);
        assert_eq!(parse_rational("1.0.0"), None);
    }
}
