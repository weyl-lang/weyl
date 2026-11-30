//! Gaussian rationals `ℚ(i)`: the exact coefficient field of operator polynomials.
//!
//! Pauli products already need `i` (`XY = iZ`), and so do Hermitian fermion and boson
//! polynomials with complex hoppings; one coefficient type for every algebra keeps the
//! normal forms interchangeable.

use std::fmt;
use std::ops::{Add, Mul, Neg, Sub};

use serde::{Deserialize, Serialize};
use weyl_num::Rational;

use crate::algebra::Phase;

/// `re + i·im` with rational parts.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CRational {
    pub re: Rational,
    pub im: Rational,
}

impl CRational {
    pub fn new(re: Rational, im: Rational) -> Self {
        Self { re, im }
    }

    pub fn zero() -> Self {
        Self::new(Rational::zero(), Rational::zero())
    }

    pub fn one() -> Self {
        Self::new(Rational::one(), Rational::zero())
    }

    pub fn i() -> Self {
        Self::new(Rational::zero(), Rational::one())
    }

    pub fn from_i64(n: i64) -> Self {
        Self::new(Rational::from_i64(n), Rational::zero())
    }

    /// `num / den`; panics if `den` is zero.
    pub fn ratio(num: i64, den: i64) -> Self {
        Self::real(Rational::new_i64(num, den).expect("nonzero denominator"))
    }

    pub fn real(re: Rational) -> Self {
        Self::new(re, Rational::zero())
    }

    pub fn from_phase(phase: Phase) -> Self {
        match phase {
            Phase::One => Self::one(),
            Phase::I => Self::i(),
            Phase::MinusOne => Self::from_i64(-1),
            Phase::MinusI => Self::new(Rational::zero(), Rational::from_i64(-1)),
        }
    }

    pub fn is_zero(&self) -> bool {
        self.re.is_zero() && self.im.is_zero()
    }

    pub fn is_real(&self) -> bool {
        self.im.is_zero()
    }

    pub fn is_imaginary(&self) -> bool {
        self.re.is_zero()
    }

    pub fn conj(&self) -> Self {
        Self::new(self.re.clone(), -self.im.clone())
    }

    /// The real value, if the imaginary part vanishes.
    pub fn as_real(&self) -> Option<&Rational> {
        self.is_real().then_some(&self.re)
    }

    /// `1 / self`, or `None` for zero.
    pub fn inv(&self) -> Option<Self> {
        let norm = &(&self.re * &self.re) + &(&self.im * &self.im);
        if norm.is_zero() {
            return None;
        }
        Some(Self::new(&self.re / &norm, &(-self.im.clone()) / &norm))
    }

    pub fn scale(&self, by: &Rational) -> Self {
        Self::new(&self.re * by, &self.im * by)
    }
}

impl Default for CRational {
    fn default() -> Self {
        Self::zero()
    }
}

impl From<Rational> for CRational {
    fn from(re: Rational) -> Self {
        Self::real(re)
    }
}

impl Add for &CRational {
    type Output = CRational;

    fn add(self, rhs: Self) -> CRational {
        CRational::new(&self.re + &rhs.re, &self.im + &rhs.im)
    }
}

impl Sub for &CRational {
    type Output = CRational;

    fn sub(self, rhs: Self) -> CRational {
        CRational::new(&self.re - &rhs.re, &self.im - &rhs.im)
    }
}

impl Mul for &CRational {
    type Output = CRational;

    fn mul(self, rhs: Self) -> CRational {
        if self.im.is_zero() && rhs.im.is_zero() {
            return CRational::real(&self.re * &rhs.re);
        }
        CRational::new(
            &(&self.re * &rhs.re) - &(&self.im * &rhs.im),
            &(&self.re * &rhs.im) + &(&self.im * &rhs.re),
        )
    }
}

impl Neg for &CRational {
    type Output = CRational;

    fn neg(self) -> CRational {
        CRational::new(-self.re.clone(), -self.im.clone())
    }
}

impl Neg for CRational {
    type Output = CRational;

    fn neg(self) -> CRational {
        -&self
    }
}

impl fmt::Display for CRational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.re.is_zero(), self.im.is_zero()) {
            (_, true) => write!(f, "{}", self.re),
            (true, false) => write!(f, "{}i", self.im),
            (false, false) => write!(f, "({} + {}i)", self.re, self.im),
        }
    }
}
