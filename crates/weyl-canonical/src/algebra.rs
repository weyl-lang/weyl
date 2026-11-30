//! Graded algebra abstraction (`Grade`, `Phase`, `WordBuf`, `GradedAlgebra`).

use std::fmt;
use std::hash::Hash;
use std::ops::Mul;

use serde::{Deserialize, Serialize};
use weyl_num::Rational;

/// $\mathbb{Z}_2$ fermion/boson grading parity.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Grade {
    #[default]
    Even,
    Odd,
}

impl Grade {
    pub const fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::Even, Self::Even) | (Self::Odd, Self::Odd) => Self::Even,
            _ => Self::Odd,
        }
    }
}

/// Fourth-roots-of-unity phase group $\mathbb{Z}_4 = \{+1, +i, -1, -i\}$.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum Phase {
    #[default]
    One = 0,
    I = 1,
    MinusOne = 2,
    MinusI = 3,
}

impl Phase {
    pub const fn from_quarter_turns(q: u8) -> Self {
        match q & 3 {
            0 => Self::One,
            1 => Self::I,
            2 => Self::MinusOne,
            _ => Self::MinusI,
        }
    }

    pub const fn quarter_turns(self) -> u8 {
        self as u8
    }

    pub const fn is_real(self) -> bool {
        matches!(self, Self::One | Self::MinusOne)
    }

    pub const fn is_imaginary(self) -> bool {
        matches!(self, Self::I | Self::MinusI)
    }

    pub const fn conj(self) -> Self {
        Self::from_quarter_turns((4 - self.quarter_turns()) & 3)
    }

    pub const fn neg(self) -> Self {
        Self::from_quarter_turns((self.quarter_turns() + 2) & 3)
    }

    /// Real sign (+1 or -1) if `self.is_real()`, else `None`.
    pub fn as_real_rational(self) -> Option<Rational> {
        match self {
            Self::One => Some(Rational::from_i64(1)),
            Self::MinusOne => Some(Rational::from_i64(-1)),
            _ => None,
        }
    }
}

impl Mul for Phase {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self::from_quarter_turns(self.quarter_turns().wrapping_add(rhs.quarter_turns()))
    }
}

impl fmt::Display for Phase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::One => write!(f, "+1"),
            Self::I => write!(f, "+i"),
            Self::MinusOne => write!(f, "-1"),
            Self::MinusI => write!(f, "-i"),
        }
    }
}

/// Reusable scratch buffer for canonical normal-form monomial byte encodings.
#[derive(Debug, Default, Clone, PartialEq, Eq, Hash)]
pub struct WordBuf {
    bytes: Vec<u8>,
}

impl WordBuf {
    pub fn new() -> Self {
        Self { bytes: Vec::new() }
    }

    pub fn clear(&mut self) {
        self.bytes.clear();
    }

    pub fn push_bytes(&mut self, data: &[u8]) {
        self.bytes.extend_from_slice(data);
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.bytes
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

/// Normal-form graded operator algebra.
pub trait GradedAlgebra {
    type Word: AsRef<[u8]> + Ord + Hash;
    type Phase: Copy;

    fn grade(w: &Self::Word) -> Grade;
    fn mul(a: &Self::Word, b: &Self::Word, out: &mut WordBuf) -> Self::Phase;
    fn commutes(a: &Self::Word, b: &Self::Word) -> bool;
    fn adjoint(w: &Self::Word, out: &mut WordBuf) -> Self::Phase;
}
