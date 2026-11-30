//! Abstract field trait shared by prime fields (`Fp`) and exact arithmetic.

use std::hash::Hash;
use std::ops::{Add, Mul, Neg, Sub};

/// Commutative field abstraction for symbolic and finite-field kernels.
pub trait Field:
    Copy + Eq + Hash + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Neg<Output = Self>
{
    fn zero() -> Self;
    fn one() -> Self;
    fn inv(self) -> Option<Self>;

    fn is_zero(self) -> bool {
        self == Self::zero()
    }
}
