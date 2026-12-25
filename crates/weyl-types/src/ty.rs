//! Core type representations (`Kind`, `OpTy`, `Ty`, `Typed`, `TypeInterner`)
//! of the type system.

use std::collections::BTreeMap;
use std::fmt;

use indexmap::IndexSet;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use smol_str::SmolStr;
use weyl_canonical::PauliAxis;
use weyl_group::{AnyonId, AnyonTheory};

use crate::err::{Err, Valuation, VarSet};
use crate::reps::Reps;

/// Identifier for a registered operator algebra family.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct AlgId(pub u32);

/// Identifier for a translation-equivalence region class (bulk, rough boundary, smooth top, ...).
#[derive(
    Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct RegionClassId(pub u32);

/// Interned identifier for an [`OpTy`] inside [`TypeInterner`].
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct OpTyId(pub u32);

/// 2D unit-cell integer offset `(dx, dy)` relative to a region-class representative.
#[derive(
    Debug, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
pub struct CellOffset(pub [i32; 2]);

impl CellOffset {
    pub const fn new(dx: i32, dy: i32) -> Self {
        Self([dx, dy])
    }

    pub fn manhattan_dist(self, other: Self) -> i32 {
        let dx = (i64::from(self.0[0]) - i64::from(other.0[0])).abs();
        let dy = (i64::from(self.0[1]) - i64::from(other.0[1])).abs();
        i32::try_from(dx + dy).unwrap_or(i32::MAX)
    }
}

/// Kinds distinguish namespaces (groups, lattices, operators, scalars, etc.).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Kind {
    Nat,
    Int,
    Real,
    Complex,
    Group,
    Lattice,
    SiteSet,
    Space,
    Algebra,
    Op,
    Topo,
    Sector,
    Covariant,
    /// States on an observable algebra and the values they assign.
    State,
    /// Theories: the codomain of a theory morphism such as a scaling limit.
    Theory,
    Series,
    Model,
}

/// Scalar base types.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScalarTy {
    Nat,
    Int,
    Real,
    Complex,
    Bool,
}

impl fmt::Display for ScalarTy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nat => write!(f, "positive integer"),
            Self::Int => write!(f, "integer"),
            Self::Real => write!(f, "real number"),
            Self::Complex => write!(f, "complex number"),
            Self::Bool => write!(f, "boolean"),
        }
    }
}

/// Hermiticity refinement class.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Herm {
    Herm,
    AntiHerm,
    #[default]
    Gen,
}

impl Herm {
    pub fn intersect(self, other: Self) -> Self {
        if self == other { self } else { Self::Gen }
    }

    pub fn flip(self) -> Self {
        match self {
            Self::Herm => Self::AntiHerm,
            Self::AntiHerm => Self::Herm,
            Self::Gen => Self::Gen,
        }
    }
}

impl fmt::Display for Herm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Herm => write!(f, "Hermitian"),
            Self::AntiHerm => write!(f, "anti-Hermitian"),
            Self::Gen => write!(f, "general"),
        }
    }
}

/// O(3) vector transformation character (a strict index).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum VectorKind {
    #[default]
    Scalar,
    Polar,
    Axial,
    PseudoScalar,
}

impl VectorKind {
    /// $O(3)$ tensor-product / scalar-contraction character multiplication.
    pub const fn mul(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::Scalar, v) | (v, Self::Scalar) => v,
            (Self::Polar, Self::Polar)
            | (Self::Axial, Self::Axial)
            | (Self::PseudoScalar, Self::PseudoScalar) => Self::Scalar,
            (Self::Polar, Self::Axial) | (Self::Axial, Self::Polar) => Self::PseudoScalar,
            (Self::PseudoScalar, Self::Polar) | (Self::Polar, Self::PseudoScalar) => Self::Axial,
            (Self::PseudoScalar, Self::Axial) | (Self::Axial, Self::PseudoScalar) => Self::Polar,
        }
    }
}

/// Discrete $\mathbb{Z}_2$ parity ($\mathcal{T}$ or $\mathcal{P}$), plus `Mixed` when an
/// operation (such as scaling by a general complex number under antiunitary $\mathcal{T}$)
/// breaks definite parity.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Parity {
    #[default]
    Even,
    Odd,
    /// Neither even nor odd (broken/mixed parity); rejected by strict addition and
    /// symmetry-invariance checks.
    Mixed,
}

impl Parity {
    pub const fn flip(self) -> Self {
        match self {
            Self::Even => Self::Odd,
            Self::Odd => Self::Even,
            Self::Mixed => Self::Mixed,
        }
    }

    pub const fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::Mixed, _) | (_, Self::Mixed) => Self::Mixed,
            (Self::Even, Self::Even) | (Self::Odd, Self::Odd) => Self::Even,
            (Self::Even, Self::Odd) | (Self::Odd, Self::Even) => Self::Odd,
        }
    }
}

impl fmt::Display for Parity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Even => write!(f, "even"),
            Self::Odd => write!(f, "odd"),
            Self::Mixed => write!(f, "mixed"),
        }
    }
}

/// Reduced rational exponent `num / den` (`den > 0`) for the `ℚ·ε` factor of
/// generalized physical dimensions `ℤᵏ ⊕ ℚ·ε` (e.g. `d = 4 − ε` in dimensional regularization).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RatExp {
    pub num: i32,
    pub den: u32,
}

impl Default for RatExp {
    fn default() -> Self {
        Self::ZERO
    }
}

impl RatExp {
    pub const ZERO: Self = Self { num: 0, den: 1 };

    pub fn new(num: i32, den: u32) -> Self {
        assert!(den > 0, "RatExp denominator must be positive");
        if num == 0 {
            return Self::ZERO;
        }
        let g = num_integer::gcd(num.unsigned_abs(), den);
        let red_num = i64::from(num) / i64::from(g);
        let red_den = den / g;
        Self {
            num: i32::try_from(red_num).expect("RatExp numerator overflow"),
            den: red_den,
        }
    }

    fn from_i128(num: i128, den: u128) -> Self {
        assert!(den != 0, "RatExp denominator must be non-zero");
        if num == 0 {
            return Self::ZERO;
        }
        let g = num_integer::gcd(num.unsigned_abs(), den);
        let red_num = num / (g as i128);
        let red_den = den / g;
        Self {
            num: i32::try_from(red_num).expect("RatExp numerator overflow"),
            den: u32::try_from(red_den).expect("RatExp denominator overflow"),
        }
    }

    pub const fn is_zero(self) -> bool {
        self.num == 0
    }

    pub fn try_scale(self, k: i32) -> Option<Self> {
        let num = i128::from(self.num) * i128::from(k);
        let den = u128::from(self.den);
        if num == 0 {
            return Some(Self::ZERO);
        }
        let g = num_integer::gcd(num.unsigned_abs(), den);
        let red_num = i32::try_from(num / (g as i128)).ok()?;
        let red_den = u32::try_from(den / g).ok()?;
        Some(Self {
            num: red_num,
            den: red_den,
        })
    }

    pub fn scale(self, k: i32) -> Self {
        Self::from_i128(i128::from(self.num) * i128::from(k), u128::from(self.den))
    }
}

impl std::ops::Add for RatExp {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        let num =
            i128::from(self.num) * i128::from(rhs.den) + i128::from(rhs.num) * i128::from(self.den);
        let den = u128::from(self.den) * u128::from(rhs.den);
        Self::from_i128(num, den)
    }
}

impl std::ops::Sub for RatExp {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        let num =
            i128::from(self.num) * i128::from(rhs.den) - i128::from(rhs.num) * i128::from(self.den);
        let den = u128::from(self.den) * u128::from(rhs.den);
        Self::from_i128(num, den)
    }
}

impl std::ops::Neg for RatExp {
    type Output = Self;

    fn neg(self) -> Self {
        Self::from_i128(-i128::from(self.num), u128::from(self.den))
    }
}

impl fmt::Display for RatExp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

/// Generalized physical dimension in the finitely generated abelian group `ℤᵏ ⊕ ℚ·ε`.
///
/// The first 4 slots are `[energy, length, time, charge]`; additional slots may be
/// registered via [`IndexRegistry`] to extend the rank `k` without modifying core types.
///
/// Equality and hashing treat missing trailing slots as zero, so a rank-4 vector and its
/// zero-padded rank-5 extension are the same dimension (and intern to the same type).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DimVec {
    /// Integer exponents for each registered base dimension (default rank 4).
    pub exps: SmallVec<[i16; 6]>,
    /// Rational coefficient of the dimensional-regularization parameter `ε`.
    #[serde(default)]
    pub eps: RatExp,
}

impl Default for DimVec {
    fn default() -> Self {
        Self::zero()
    }
}

impl DimVec {
    /// The exponents without trailing zeros: the canonical form for comparison.
    fn significant(&self) -> &[i16] {
        let end = self.exps.iter().rposition(|e| *e != 0).map_or(0, |i| i + 1);
        &self.exps[..end]
    }
}

impl PartialEq for DimVec {
    fn eq(&self, other: &Self) -> bool {
        self.significant() == other.significant() && self.eps == other.eps
    }
}

impl Eq for DimVec {}

impl std::hash::Hash for DimVec {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.significant().hash(state);
        self.eps.hash(state);
    }
}

impl DimVec {
    pub fn zero() -> Self {
        Self {
            exps: SmallVec::from_slice(&[0, 0, 0, 0]),
            eps: RatExp::ZERO,
        }
    }

    pub fn from_arr(arr: [i8; 4]) -> Self {
        Self {
            exps: SmallVec::from_slice(&[
                i16::from(arr[0]),
                i16::from(arr[1]),
                i16::from(arr[2]),
                i16::from(arr[3]),
            ]),
            eps: RatExp::ZERO,
        }
    }

    pub fn with_eps(mut self, num: i32, den: u32) -> Self {
        self.eps = RatExp::new(num, den);
        self
    }

    pub fn get(&self, idx: usize) -> i16 {
        self.exps.get(idx).copied().unwrap_or(0)
    }

    pub fn set(&mut self, idx: usize, val: i16) {
        if idx >= self.exps.len() {
            self.exps.resize(idx + 1, 0);
        }
        self.exps[idx] = val;
    }

    pub fn is_zero(&self) -> bool {
        self.eps.is_zero() && self.exps.iter().all(|&e| e == 0)
    }

    pub fn rank(&self) -> usize {
        self.exps.len()
    }

    pub fn as_i64_vec(&self) -> Vec<i64> {
        self.exps.iter().map(|&e| i64::from(e)).collect()
    }

    pub fn try_add(&self, rhs: &Self) -> Option<Self> {
        let n = self.exps.len().max(rhs.exps.len());
        let mut exps = SmallVec::with_capacity(n);
        for i in 0..n {
            exps.push(self.get(i).checked_add(rhs.get(i))?);
        }
        let num = i128::from(self.eps.num) * i128::from(rhs.eps.den)
            + i128::from(rhs.eps.num) * i128::from(self.eps.den);
        let den = u128::from(self.eps.den) * u128::from(rhs.eps.den);
        let eps = if num == 0 {
            RatExp::ZERO
        } else {
            let g = num_integer::gcd(num.unsigned_abs(), den);
            RatExp {
                num: i32::try_from(num / (g as i128)).ok()?,
                den: u32::try_from(den / g).ok()?,
            }
        };
        Some(Self { exps, eps })
    }

    pub fn try_sub(&self, rhs: &Self) -> Option<Self> {
        let n = self.exps.len().max(rhs.exps.len());
        let mut exps = SmallVec::with_capacity(n);
        for i in 0..n {
            let diff = i64::from(self.get(i)) - i64::from(rhs.get(i));
            exps.push(i16::try_from(diff).ok()?);
        }
        let num = i128::from(self.eps.num) * i128::from(rhs.eps.den)
            - i128::from(rhs.eps.num) * i128::from(self.eps.den);
        let den = u128::from(self.eps.den) * u128::from(rhs.eps.den);
        let eps = if num == 0 {
            RatExp::ZERO
        } else {
            let g = num_integer::gcd(num.unsigned_abs(), den);
            RatExp {
                num: i32::try_from(num / (g as i128)).ok()?,
                den: u32::try_from(den / g).ok()?,
            }
        };
        Some(Self { exps, eps })
    }

    pub fn add(&self, rhs: &Self) -> Self {
        self.try_add(rhs).expect("dimension exponent overflow")
    }

    pub fn neg(&self) -> Self {
        Self {
            exps: self
                .exps
                .iter()
                .map(|&e| e.checked_neg().expect("dimension exponent overflow"))
                .collect(),
            eps: -self.eps,
        }
    }

    pub fn try_scale(&self, exp: i32) -> Option<Self> {
        let exps: Option<SmallVec<[i16; 6]>> = self
            .exps
            .iter()
            .map(|&e| i16::try_from(i64::from(e) * i64::from(exp)).ok())
            .collect();
        Some(Self {
            exps: exps?,
            eps: self.eps.try_scale(exp)?,
        })
    }

    pub fn scale(&self, exp: i32) -> Self {
        self.try_scale(exp).expect("dimension exponent overflow")
    }
}

impl From<[i8; 4]> for DimVec {
    fn from(arr: [i8; 4]) -> Self {
        Self::from_arr(arr)
    }
}

/// Value stored in an open signature-registered strict index slot.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IndexVal {
    /// Finitely generated `ℤ` charge (adds on multiplication, must match on addition).
    Additive(i32),
    /// Cyclic `ℤ_m` grade (adds modulo `modulus` on multiplication, must match on addition).
    Mod { value: u32, modulus: u32 },
    /// Nominal superselection tag (must match on addition).
    Tag(SmolStr),
    /// The product of two incompatible values (different kinds, moduli or tags). Kept
    /// rather than dropped so the incompatibility is never silently forgotten: every rule
    /// that compares strict indices rejects it.
    Conflict(Box<IndexVal>, Box<IndexVal>),
}

/// Two values of one strict index that cannot be multiplied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexMismatch {
    pub key: SmolStr,
    pub lhs: IndexVal,
    pub rhs: IndexVal,
}

impl std::fmt::Display for IndexMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "strict index `{}` cannot multiply {:?} by {:?}",
            self.key, self.lhs, self.rhs
        )
    }
}

impl IndexVal {
    pub fn mul(&self, rhs: &Self) -> Option<Self> {
        match (self, rhs) {
            (Self::Additive(a), Self::Additive(b)) => a.checked_add(*b).map(Self::Additive),
            (
                Self::Mod {
                    value: a,
                    modulus: ma,
                },
                Self::Mod {
                    value: b,
                    modulus: mb,
                },
            ) if ma == mb && *ma > 0 => Some(Self::Mod {
                value: ((u64::from(*a) + u64::from(*b)) % u64::from(*ma)) as u32,
                modulus: *ma,
            }),
            (Self::Tag(a), Self::Tag(b)) if a == b => Some(Self::Tag(a.clone())),
            _ => None,
        }
    }

    pub fn is_conflict(&self) -> bool {
        matches!(self, Self::Conflict(..))
    }

    pub fn inv(&self) -> Self {
        match self {
            Self::Additive(a) => match a.checked_neg() {
                Some(neg) => Self::Additive(neg),
                None => Self::Conflict(Box::new(self.clone()), Box::new(Self::Additive(-1))),
            },
            Self::Mod { value, modulus } if *modulus > 0 => Self::Mod {
                value: (*modulus - (*value % *modulus)) % *modulus,
                modulus: *modulus,
            },
            other => other.clone(),
        }
    }

    pub fn pow(&self, exp: i32) -> Self {
        match self {
            Self::Additive(a) => match a.checked_mul(exp) {
                Some(prod) => Self::Additive(prod),
                None => Self::Conflict(Box::new(self.clone()), Box::new(Self::Additive(exp))),
            },
            Self::Mod { value, modulus } if *modulus > 0 => {
                let m = i64::from(*modulus);
                let v = (i64::from(*value) * i64::from(exp)).rem_euclid(m) as u32;
                Self::Mod {
                    value: v,
                    modulus: *modulus,
                }
            }
            other => other.clone(),
        }
    }

    /// True iff this value is the neutral/identity element of its index monoid
    /// (`0` for additive or modular indices). Missing open-index keys are treated as
    /// neutral in addition, while non-neutral values must be present on both sides.
    pub fn is_identity(&self) -> bool {
        matches!(self, Self::Additive(0) | Self::Mod { value: 0, .. })
    }
}

/// Declared kind of a signature-registered strict index slot.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IndexKind {
    Additive,
    Mod(u32),
    Tag,
}

/// Signature registry for open strict indices and extended base dimensions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexRegistry {
    /// Names of base dimensions (indices 0..4 default to `energy, length, time, charge`).
    pub dim_names: Vec<SmolStr>,
    /// Registered open strict-index slots beyond dimensions / O(3) / 𝒯 / 𝒫.
    pub slots: BTreeMap<SmolStr, IndexKind>,
}

impl Default for IndexRegistry {
    fn default() -> Self {
        Self {
            dim_names: vec![
                SmolStr::new("energy"),
                SmolStr::new("length"),
                SmolStr::new("time"),
                SmolStr::new("charge"),
            ],
            slots: BTreeMap::new(),
        }
    }
}

impl IndexRegistry {
    pub fn register_dim(&mut self, name: impl Into<SmolStr>) -> usize {
        let name = name.into();
        if let Some(pos) = self.dim_names.iter().position(|d| d == &name) {
            return pos;
        }
        let idx = self.dim_names.len();
        self.dim_names.push(name);
        idx
    }

    pub fn register_slot(&mut self, name: impl Into<SmolStr>, kind: IndexKind) {
        self.slots.insert(name.into(), kind);
    }

    pub fn dim_unit(&self, name: &str) -> Option<DimVec> {
        let idx = self.dim_names.iter().position(|d| d == name)?;
        let mut v = DimVec::zero();
        v.set(idx, 1);
        Some(v)
    }
}

/// Strict physical indices that must match across addition.
///
/// Combines generalized dimensions (`ℤᵏ ⊕ ℚ·ε`), O(3)/𝒯/𝒫 characters, and an open
/// signature-registered index table (`extra`) for domain-specific superselection labels.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct StrictIndices {
    /// Generalized physical dimension in `ℤᵏ ⊕ ℚ·ε`.
    pub dim: DimVec,
    pub vector_kind: VectorKind,
    /// Optional time-reversal $\mathcal{T}$ parity (`None` when unconstrained).
    pub t_parity: Option<Parity>,
    /// Optional spatial-inversion $\mathcal{P}$ parity (`None` when unconstrained).
    pub p_parity: Option<Parity>,
    /// Open signature-registered strict index table.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<SmolStr, IndexVal>,
}

impl StrictIndices {
    pub fn with_dim(dim: [i8; 4]) -> Self {
        Self {
            dim: DimVec::from_arr(dim),
            vector_kind: VectorKind::Scalar,
            t_parity: None,
            p_parity: None,
            extra: BTreeMap::new(),
        }
    }

    pub fn with_dim_vec(dim: DimVec) -> Self {
        Self {
            dim,
            vector_kind: VectorKind::Scalar,
            t_parity: None,
            p_parity: None,
            extra: BTreeMap::new(),
        }
    }

    pub fn scalar_even(dim: [i8; 4]) -> Self {
        Self {
            dim: DimVec::from_arr(dim),
            vector_kind: VectorKind::Scalar,
            t_parity: Some(Parity::Even),
            p_parity: Some(Parity::Even),
            extra: BTreeMap::new(),
        }
    }

    pub fn with_vector_kind(mut self, vector_kind: VectorKind) -> Self {
        self.vector_kind = vector_kind;
        self
    }

    pub fn with_parities(mut self, t_parity: Option<Parity>, p_parity: Option<Parity>) -> Self {
        self.t_parity = t_parity;
        self.p_parity = p_parity;
        self
    }

    pub fn with_index(mut self, key: impl Into<SmolStr>, val: IndexVal) -> Self {
        self.extra.insert(key.into(), val);
        self
    }

    /// Multiply two strict-index records (`T-Idx-Mul`), failing on the first open index whose
    /// values cannot be multiplied (or which already holds a [`IndexVal::Conflict`]).
    pub fn try_mul(&self, rhs: &Self) -> Result<Self, IndexMismatch> {
        let out = self.mul(rhs);
        match out.extra.iter().find(|(_, v)| v.is_conflict()) {
            None => Ok(out),
            Some((key, _)) => Err(IndexMismatch {
                key: key.clone(),
                lhs: self
                    .extra
                    .get(key)
                    .cloned()
                    .unwrap_or(IndexVal::Additive(0)),
                rhs: rhs.extra.get(key).cloned().unwrap_or(IndexVal::Additive(0)),
            }),
        }
    }

    /// Multiply two strict-index records (`T-Idx-Mul`). Incompatible open-index values
    /// become [`IndexVal::Conflict`] (never silently removed); use [`Self::try_mul`] to
    /// report them at the product.
    pub fn mul(&self, rhs: &Self) -> Self {
        let combine_p = |a: Option<Parity>, b: Option<Parity>| match (a, b) {
            (Some(Parity::Mixed), _) | (_, Some(Parity::Mixed)) => Some(Parity::Mixed),
            (Some(x), Some(y)) => Some(x.combine(y)),
            _ => None,
        };
        let mut extra = self.extra.clone();
        for (k, vb) in &rhs.extra {
            let next = match extra.get(k) {
                Some(va) => va.mul(vb).unwrap_or_else(|| {
                    IndexVal::Conflict(Box::new(va.clone()), Box::new(vb.clone()))
                }),
                None => vb.clone(),
            };
            extra.insert(k.clone(), next);
        }
        Self {
            dim: self.dim.add(&rhs.dim),
            vector_kind: self.vector_kind.mul(rhs.vector_kind),
            t_parity: combine_p(self.t_parity, rhs.t_parity),
            p_parity: combine_p(self.p_parity, rhs.p_parity),
            extra,
        }
    }

    /// Reciprocal strict indices (for division).
    pub fn inv(&self) -> Self {
        Self {
            dim: self.dim.neg(),
            vector_kind: self.vector_kind,
            t_parity: self.t_parity,
            p_parity: self.p_parity,
            extra: self
                .extra
                .iter()
                .map(|(k, v)| (k.clone(), v.inv()))
                .collect(),
        }
    }

    /// Integer power of strict indices.
    pub fn pow(&self, exp: i32) -> Self {
        let even = exp % 2 == 0;
        Self {
            dim: self.dim.scale(exp),
            vector_kind: if even {
                VectorKind::Scalar
            } else {
                self.vector_kind
            },
            t_parity: self.t_parity.map(|p| match p {
                Parity::Mixed if exp != 0 => Parity::Mixed,
                _ if even => Parity::Even,
                p => p,
            }),
            p_parity: self.p_parity.map(|p| match p {
                Parity::Mixed if exp != 0 => Parity::Mixed,
                _ if even => Parity::Even,
                p => p,
            }),
            extra: self
                .extra
                .iter()
                .map(|(k, v)| (k.clone(), v.pow(exp)))
                .collect(),
        }
    }
}

/// Symbolic support template: region class + finite set of `(cell_offset, site_label)` pairs.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct SuppTemplate {
    pub region: RegionClassId,
    pub sites: SmallVec<[(CellOffset, SmolStr); 8]>,
}

impl SuppTemplate {
    pub fn single(region: RegionClassId, offset: CellOffset, label: impl Into<SmolStr>) -> Self {
        let mut sites = SmallVec::new();
        sites.push((offset, label.into()));
        Self { region, sites }
    }

    pub fn union(&self, other: &Self) -> Self {
        let mut sites = self.sites.clone();
        for s in &other.sites {
            if !sites.contains(s) {
                sites.push(s.clone());
            }
        }
        sites.sort();
        Self {
            region: self.region,
            sites,
        }
    }

    /// Maximum Manhattan cell diameter across the support template.
    pub fn diameter(&self) -> i32 {
        let mut max_d = 0;
        for (i, (a, left)) in self.sites.iter().enumerate() {
            for (b, right) in &self.sites[i + 1..] {
                let distance = match (left.parse::<i64>(), right.parse::<i64>()) {
                    (Ok(x), Ok(y)) => i32::try_from(x.abs_diff(y)).unwrap_or(i32::MAX),
                    _ => a.manhattan_dist(*b),
                };
                max_d = max_d.max(distance);
            }
        }
        max_d
    }
}

/// Sparse symplectic grade vector over a symbolic support (L-independent).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct PauliGrade {
    /// Sorted map from symbolic site `(CellOffset, site_label)` to non-identity Pauli axis.
    #[serde(with = "map_as_pairs")]
    pub factors: BTreeMap<(CellOffset, SmolStr), PauliAxis>,
}

impl PauliGrade {
    pub fn identity() -> Self {
        Self::default()
    }

    pub fn single(offset: CellOffset, site: impl Into<SmolStr>, axis: PauliAxis) -> Self {
        let mut factors = BTreeMap::new();
        factors.insert((offset, site.into()), axis);
        Self { factors }
    }

    pub fn is_identity(&self) -> bool {
        self.factors.is_empty()
    }
}

/// Homogeneous or mixed operator grade.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GradeSet {
    Single(PauliGrade),
    Mixed(SmallVec<[PauliGrade; 2]>),
}

impl GradeSet {
    pub fn identity() -> Self {
        Self::Single(PauliGrade::identity())
    }

    pub fn as_single(&self) -> Option<&PauliGrade> {
        match self {
            Self::Single(g) => Some(g),
            Self::Mixed(_) => None,
        }
    }

    /// The direct summands: one grade when homogeneous, each component when mixed.
    pub fn elems(&self) -> impl Iterator<Item = &PauliGrade> {
        match self {
            Self::Single(g) => std::slice::from_ref(g).iter(),
            Self::Mixed(gs) => gs.iter(),
        }
    }

    /// No grade known: `Mixed([])`, as left by a power whose summands are unknown. It
    /// absorbs every union and product, never reading as the identity grade.
    pub fn unknown() -> Self {
        Self::Mixed(SmallVec::new())
    }

    pub fn is_unknown(&self) -> bool {
        matches!(self, Self::Mixed(gs) if gs.is_empty())
    }

    pub fn union(&self, other: &Self) -> Self {
        if self.is_unknown() || other.is_unknown() {
            return Self::unknown();
        }
        Self::from_grades(self.elems().chain(other.elems()).cloned())
    }

    /// The direct sum of `grades`, each distinct grade once in first-seen order; the
    /// identity grade when there are none.
    pub fn from_grades(grades: impl IntoIterator<Item = PauliGrade>) -> Self {
        let mut items: indexmap::IndexSet<PauliGrade, rustc_hash::FxBuildHasher> =
            indexmap::IndexSet::default();
        items.extend(grades);
        match items.len() {
            0 => Self::identity(),
            1 => Self::Single(items.pop().expect("one grade")),
            _ => Self::Mixed(items.into_iter().collect()),
        }
    }
}

/// Formal sum of anyon charges located at symbolic stabilizer positions.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct AnyonCharge {
    pub terms: SmallVec<[(SmolStr, AnyonId); 4]>,
}

impl AnyonCharge {
    pub fn trivial() -> Self {
        Self::default()
    }

    pub fn single(pos: impl Into<SmolStr>, anyon: AnyonId) -> Self {
        let mut terms = SmallVec::new();
        if anyon.0 != 0 {
            terms.push((pos.into(), anyon));
        }
        Self { terms }
    }

    pub fn is_trivial(&self) -> bool {
        self.terms.is_empty()
    }

    /// Build a canonical, position-sorted `AnyonCharge` by fusing entries at identical
    /// positions under `theory`.
    ///
    /// Fails with [`NonUniqueFusion`] when two anyons at the same position have more than
    /// one fusion channel: such a position carries no single charge, and no identifier
    /// arithmetic may stand in for the fusion.
    pub fn from_terms<T: AnyonTheory>(
        theory: &T,
        entries: impl IntoIterator<Item = (SmolStr, AnyonId)>,
    ) -> Result<Self, NonUniqueFusion> {
        let mut map: BTreeMap<SmolStr, AnyonId> = BTreeMap::new();
        for (pos, id) in entries {
            if id.0 == 0 {
                continue;
            }
            match map.get(&pos).copied() {
                None => {
                    map.insert(pos, id);
                }
                Some(prev) => {
                    let fused = fuse_unique(theory, prev, id)?;
                    if fused.0 == 0 {
                        map.remove(&pos);
                    } else {
                        map.insert(pos, fused);
                    }
                }
            }
        }
        let terms = map.into_iter().collect();
        Ok(Self { terms })
    }

    /// The charge of the adjoint: the dual anyon at every position.
    pub fn dual_in<T: AnyonTheory>(&self, theory: &T) -> Self {
        Self {
            terms: self
                .terms
                .iter()
                .map(|(pos, id)| (pos.clone(), theory.dual(*id)))
                .collect(),
        }
    }

    /// Fuse two `AnyonCharge`s position-wise under `theory` (the charge of a product).
    pub fn fuse_in<T: AnyonTheory>(
        &self,
        theory: &T,
        other: &Self,
    ) -> Result<Self, NonUniqueFusion> {
        Self::from_terms(theory, self.terms.iter().chain(&other.terms).cloned())
    }

    /// Every fusion channel of the product of two charges, position by position: the
    /// charge of a product is the tensor product in the fusion ring, a direct sum when
    /// some fusion has several channels.
    pub fn fuse_channels<T: AnyonTheory>(&self, theory: &T, other: &Self) -> SmallVec<[Self; 2]> {
        let mut branches: Vec<BTreeMap<SmolStr, AnyonId>> = vec![BTreeMap::new()];
        for (pos, id) in self.terms.iter().chain(&other.terms) {
            if id.0 == 0 {
                continue;
            }
            let mut next = Vec::with_capacity(branches.len());
            for branch in branches {
                match branch.get(pos).copied() {
                    None => {
                        let mut b = branch;
                        b.insert(pos.clone(), *id);
                        next.push(b);
                    }
                    Some(prev) => {
                        for (c, _) in theory.fuse(prev, *id).channels {
                            let mut b = branch.clone();
                            if c.0 == 0 {
                                b.remove(pos);
                            } else {
                                b.insert(pos.clone(), c);
                            }
                            if !next.contains(&b) {
                                next.push(b);
                            }
                        }
                    }
                }
            }
            branches = next;
        }
        branches
            .into_iter()
            .map(|b| Self {
                terms: b.into_iter().collect(),
            })
            .collect()
    }

    /// Every channel of the total bulk charge (all positions fused, positions ignored).
    pub fn net_channels<T: AnyonTheory>(&self, theory: &T) -> SmallVec<[AnyonId; 2]> {
        let mut acc: SmallVec<[AnyonId; 2]> = SmallVec::new();
        acc.push(AnyonId(0));
        for &(_, id) in &self.terms {
            let mut next: SmallVec<[AnyonId; 2]> = SmallVec::new();
            for a in &acc {
                for (c, _) in theory.fuse(*a, id).channels {
                    if !next.contains(&c) {
                        next.push(c);
                    }
                }
            }
            acc = next;
        }
        acc
    }
}

/// Two anyons whose fusion has no unique outcome, so a charge built from them is not a
/// single anyon. Raised instead of guessing a channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NonUniqueFusion {
    pub a: AnyonId,
    pub b: AnyonId,
    pub a_name: SmolStr,
    pub b_name: SmolStr,
    /// Number of distinct fusion channels (with multiplicity) of `a × b`.
    pub channels: u32,
}

impl fmt::Display for NonUniqueFusion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the fusion {} × {} has {} channels, so the charge is not a single anyon",
            self.a_name, self.b_name, self.channels
        )
    }
}

impl std::error::Error for NonUniqueFusion {}

/// Why an operator's syndrome is no definite charge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SyndromeError {
    /// Two excitations at one stabilizer fuse in more than one channel.
    NonUniqueFusion(NonUniqueFusion),
    /// The operator's Pauli grade is unknown, so its charge is too (never trivial).
    UnknownGrade,
}

impl From<NonUniqueFusion> for SyndromeError {
    fn from(e: NonUniqueFusion) -> Self {
        Self::NonUniqueFusion(e)
    }
}

impl fmt::Display for SyndromeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonUniqueFusion(e) => e.fmt(f),
            Self::UnknownGrade => write!(f, "the operator's Pauli grade is unknown"),
        }
    }
}

impl std::error::Error for SyndromeError {}

/// The unique fusion channel of `a × b`, or [`NonUniqueFusion`].
pub fn fuse_unique<T: AnyonTheory>(
    theory: &T,
    a: AnyonId,
    b: AnyonId,
) -> Result<AnyonId, NonUniqueFusion> {
    let result = theory.fuse(a, b);
    result.unique().ok_or_else(|| NonUniqueFusion {
        a,
        b,
        a_name: SmolStr::new(theory.anyon_name(a)),
        b_name: SmolStr::new(theory.anyon_name(b)),
        channels: result.channels.iter().map(|&(_, n)| n).sum(),
    })
}

/// Homogeneous or mixed charge set.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ChargeSet {
    Single(AnyonCharge),
    Mixed(SmallVec<[AnyonCharge; 2]>),
}

impl ChargeSet {
    pub fn trivial() -> Self {
        Self::Single(AnyonCharge::trivial())
    }

    pub fn is_trivial(&self) -> bool {
        match self {
            Self::Single(c) => c.is_trivial(),
            Self::Mixed(cs) => cs.iter().all(AnyonCharge::is_trivial),
        }
    }

    /// Distinct net charges across all branches and fusion channels of this `ChargeSet`.
    pub fn net_charges<T: AnyonTheory>(&self, theory: &T) -> SmallVec<[AnyonId; 2]> {
        let mut out: SmallVec<[AnyonId; 2]> = SmallVec::new();
        for c in self.branches() {
            for net in c.net_channels(theory) {
                if !out.contains(&net) {
                    out.push(net);
                }
            }
        }
        out
    }

    /// The branches of this set (one for `Single`).
    pub fn branches(&self) -> &[AnyonCharge] {
        match self {
            Self::Single(c) => std::slice::from_ref(c),
            Self::Mixed(cs) => cs,
        }
    }

    /// Charge set of a product `a · b`: the tensor product in the fusion ring. Every branch
    /// of `self` is fused with every branch of `other` in every channel, deduplicated. (A
    /// sum combines branches by [`Self::union`] instead.)
    pub fn fuse_pairwise<T: AnyonTheory>(&self, theory: &T, other: &Self) -> Self {
        let mut items: SmallVec<[AnyonCharge; 2]> = SmallVec::new();
        for ca in self.branches() {
            for cb in other.branches() {
                for fused in
                    crate::ChargeTheory::fuse(&crate::traits::AnyonChannels(theory), ca, cb)
                {
                    if !items.contains(&fused) {
                        items.push(fused);
                    }
                }
            }
        }
        match items.len() {
            0 => Self::trivial(),
            1 => Self::Single(items.pop().unwrap()),
            _ => Self::Mixed(items),
        }
    }

    /// Charge set of the adjoint `a†`: every branch is replaced by its dual.
    pub fn dual_in<T: AnyonTheory>(&self, theory: &T) -> Self {
        match self {
            Self::Single(c) => Self::Single(crate::ChargeTheory::dual(
                &crate::traits::AnyonChannels(theory),
                c,
            )),
            Self::Mixed(cs) => Self::Mixed(
                cs.iter()
                    .map(|c| crate::ChargeTheory::dual(&crate::traits::AnyonChannels(theory), c))
                    .collect(),
            ),
        }
    }

    pub fn union(&self, other: &Self) -> Self {
        let mut items: SmallVec<[AnyonCharge; 2]> = SmallVec::new();
        let mut push_unique = |c: &AnyonCharge| {
            if !items.contains(c) {
                items.push(c.clone());
            }
        };
        match self {
            Self::Single(c) => push_unique(c),
            Self::Mixed(cs) => cs.iter().for_each(&mut push_unique),
        }
        match other {
            Self::Single(c) => push_unique(c),
            Self::Mixed(cs) => cs.iter().for_each(&mut push_unique),
        }
        if items.len() == 1 {
            Self::Single(items.pop().unwrap())
        } else {
            Self::Mixed(items)
        }
    }
}

/// Representation / canonical-transformation frame of an operator.
///
/// Operators in different frames (e.g. a bare operator `H` vs a Schrieffer–Wolff
/// effective Hamiltonian `H_eff = e^S H e^{-S}`, or two distinct expansions with
/// potentially different gauge choices `S_1 != S_2`) cannot be added, multiplied, or
/// commuted directly without first transforming through the expansion's `TheoryMorphism`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OpFrame {
    #[default]
    Bare,
    Effective {
        expansion: SmolStr,
    },
    Projected {
        base: Box<OpFrame>,
        sector: SmolStr,
    },
}

impl fmt::Display for OpFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bare => f.write_str("bare"),
            Self::Effective { expansion } => write!(f, "effective frame of `{expansion}`"),
            Self::Projected { base, sector } => {
                write!(f, "projected subspace `{sector}` of {base}")
            }
        }
    }
}

/// Operator type: the algebra it lives in, where it is supported, its Hermiticity,
/// its representation content under every symmetry it is graded by ([`Reps`]), and
/// the canonical-transformation frame ([`OpFrame`]) in which it is expressed.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OpTy {
    pub alg: AlgId,
    pub supp: SuppTemplate,
    pub herm: Herm,
    pub reps: Reps,
    #[serde(default)]
    pub frame: OpFrame,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelGroup {
    Z2,
    Named {
        symbol: SmolStr,
        instance: Option<SmolStr>,
    },
}

impl ModelGroup {
    pub fn resolve(&self) -> Option<weyl_group::FinGroup> {
        match self {
            Self::Z2 => Some(weyl_group::FinGroup::cyclic(2)),
            Self::Named { instance, .. } => {
                instance.as_deref().and_then(weyl_group::FinGroup::named)
            }
        }
    }
}

impl fmt::Display for ModelGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Z2 => "ℤ₂",
            Self::Named { symbol, .. } => symbol,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelAlgebra {
    VertexQubit,
    VertexRegular(ModelGroup),
    EdgeQudit(ModelGroup),
    Tensor(Box<Self>, Box<Self>),
}

impl ModelAlgebra {
    pub fn on(&self, lattice: &str) -> String {
        match self {
            Self::VertexQubit => format!("Qubit on vertices({lattice})"),
            Self::VertexRegular(g) => format!("ℂ[{g}] on vertices({lattice})"),
            Self::EdgeQudit(g) => format!("Qudit⟨{g}⟩ on edges({lattice})"),
            Self::Tensor(a, b) => format!("{} ⊗̂ {}", a.on(lattice), b.on(lattice)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelSymmetry {
    OnSite(ModelGroup),
    OneForm(ModelGroup),
    Rep(ModelGroup),
    Product(Box<Self>, Box<Self>),
}

impl ModelSymmetry {
    pub fn product(self, other: Self) -> Self {
        Self::Product(Box::new(self), Box::new(other))
    }
}

impl fmt::Display for ModelSymmetry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OnSite(g) => write!(f, "{g}"),
            Self::OneForm(g) => write!(f, "{g}^(1)"),
            Self::Rep(g) => write!(f, "Rep({g})"),
            Self::Product(a, b) => write!(f, "{a} × {b}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelOrder {
    Double(ModelGroup),
    Deligne(Box<Self>, Box<Self>),
    Condensed {
        parent: Box<Self>,
        algebra: Vec<SmolStr>,
    },
}

impl fmt::Display for ModelOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Double(g) => write!(f, "D({g})"),
            Self::Deligne(a, b) => {
                if matches!(**a, Self::Condensed { .. }) {
                    write!(f, "({a}) ⊠ {b}")
                } else {
                    write!(f, "{a} ⊠ {b}")
                }
            }
            Self::Condensed { parent, algebra } => {
                write!(f, "condense {{{}}} in {parent}", algebra.join(", "))
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FixedPointCondition {
    ParameterZero(SmolStr),
    CouplingZero(SmolStr),
    TermZero(SmolStr),
}

impl fmt::Display for FixedPointCondition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::ParameterZero(n) | Self::CouplingZero(n) | Self::TermZero(n) => n,
        };
        write!(f, "{name} = 0")
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BoundaryCondensate {
    pub boundary: SmolStr,
    pub anyons: Vec<SmolStr>,
}

/// Topological-order index of a model: the theory and the conditions under which the model
/// is at one of its fixed points. Away from them the type claims no phase.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TopoIndex {
    pub theory: ModelOrder,
    /// Extra conditions defining the fixed point (`V = 0`, …); empty at the bare fixed point.
    pub fixed_point: Vec<FixedPointCondition>,
}

impl TopoIndex {
    pub fn require(&mut self, condition: FixedPointCondition) {
        if !self.fixed_point.contains(&condition) {
            self.fixed_point.push(condition);
        }
    }

    pub fn conditions_text(&self) -> String {
        self.fixed_point
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// High-level model type `Model[Λ; 𝔄; G; 𝒞@θ]`: a Hermitian local
/// Hamiltonian family on lattice `Λ` in algebra `𝔄`, with symmetry `G`, at a fixed point of
/// topological order `𝒞`, plus boundary condensations proven at that fixed point.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModelTy {
    pub lattice: SmolStr,
    pub algebra: ModelAlgebra,
    pub symmetry: Option<ModelSymmetry>,
    pub topo: Option<TopoIndex>,
    /// `(boundary, condensed anyons)` refinements carried by construction.
    pub condensates: Vec<BoundaryCondensate>,
    /// The operator type the model is a subtype of.
    pub op: OpTy,
}

/// Types belonging to the Hamiltonian formalism context (operators and models).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HamTy {
    Op(OpTyId),
    Model(Box<ModelTy>),
}

/// Carriers of the covariant perturbation formalism.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CovTy {
    Amplitude,
    LoopIntegral,
    /// A relation among integrals obtained by integration by parts.
    IbpRelation,
}

/// A state ω on an observable algebra 𝒜 — a positive normalized linear functional — with
/// the refinements known about it. As a type, `{ω : State⟨𝒜⟩ | refinements}`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StateTy {
    /// The algebra 𝒜, once resolved from a Hamiltonian on it.
    pub algebra: Option<AlgId>,
    /// `ω ∘ g = ω` for every element of this group.
    pub invariant: Option<SmolStr>,
    /// `ω(HO) = ω(OH)` for this Hamiltonian.
    pub stationary: Option<SmolStr>,
    /// ω is a KMS (equilibrium) state of the stationary Hamiltonian.
    pub equilibrium: bool,
    /// ω is supported in this sector.
    pub sector: Option<SmolStr>,
}

impl StateTy {
    /// Subtyping of refinement types: every state satisfying `self` satisfies `other`.
    /// An equilibrium state of H is stationary for H, so it lies in the moment cone of H.
    pub fn refines(&self, other: &StateTy) -> bool {
        fn implies<T: PartialEq>(have: &Option<T>, need: &Option<T>) -> bool {
            need.is_none() || have == need
        }
        implies(&self.algebra, &other.algebra)
            && implies(&self.invariant, &other.invariant)
            && implies(&self.stationary, &other.stationary)
            && (self.equilibrium || !other.equilibrium)
            && implies(&self.sector, &other.sector)
    }

    /// `equilibrium state of H invariant under G in sector S`.
    pub fn describe(&self, noun: &str) -> String {
        let mut out = match (&self.stationary, self.equilibrium) {
            (Some(h), true) => format!("equilibrium {noun} of {h}"),
            (Some(h), false) => format!("{noun} stationary under {h}"),
            (None, _) => noun.to_string(),
        };
        if let Some(g) = &self.invariant {
            out.push_str(&format!(" invariant under {g}"));
        }
        if let Some(s) = &self.sector {
            out.push_str(&format!(" in sector {s}"));
        }
        out
    }
}

/// A value a state assigns to observables.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FunctionalTy {
    /// `ω(O₁ ⋯ Oₙ)`.
    Correlator,
    /// The linear response of one observable to the field coupling to another in a state,
    /// evolving under the state's Hamiltonian; the selection rules act on its tensor
    /// structure.
    Response {
        quantity: crate::fiber::Quantity,
        state: SmolStr,
        hamiltonian: Option<SmolStr>,
    },
}

/// A theory, as the codomain of a theory morphism.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TheoryTy {
    /// An abstract lattice model, including the image of a gauge or duality map.
    Lattice,
    /// The continuum conformal field theory a lattice model flows to, as correlation data.
    Conformal,
}

/// What a symmetry-forbidden or algebraically vanishing `Zero` quantity is a zero *of*.
///
/// Carrying strict indices (and the operator algebra for operator zeros) prevents `Zero`
/// from acting as an untyped universal subtype that bypasses dimensional/polar-axial checks
/// or conflates scalar zero with operator zero.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ZeroOf {
    /// A vanishing scalar quantity (e.g. from `T-Select`), retaining its strict indices.
    Scalar(Box<StrictIndices>),
    /// A vanishing operator (e.g. from `[A, B] = 0`), retaining its algebra and strict indices.
    Op {
        alg: AlgId,
        spacetime: Box<StrictIndices>,
    },
}

impl ZeroOf {
    pub fn strict(&self) -> &StrictIndices {
        match self {
            Self::Scalar(s) | Self::Op { spacetime: s, .. } => s,
        }
    }

    pub fn is_op(&self) -> bool {
        matches!(self, Self::Op { .. })
    }

    pub fn alg(&self) -> Option<AlgId> {
        match self {
            Self::Op { alg, .. } => Some(*alg),
            Self::Scalar(_) => None,
        }
    }
}

/// Core Weyl value type.
///
/// Cross-context top-level types (`Scalar`, `Series`, `Zero`) live alongside
/// formalism-specific context variants (`Ham`, `Cov`, states and theories).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Ty {
    Scalar(ScalarTy),
    Series {
        base: ScalarTy,
        vars: VarSet,
        val: Valuation,
    },
    Zero(ZeroOf),
    /// Hamiltonian formalism context (`Op`, `Model`).
    Ham(HamTy),
    Cov(CovTy),
    /// A state on an observable algebra.
    State(StateTy),
    /// A refinement type of states: the moment cone of a Hamiltonian in a sector.
    States(StateTy),
    /// A value assigned by a state.
    Functional(FunctionalTy),
    Theory(TheoryTy),
}

impl Ty {
    pub fn scalar_zero(strict: StrictIndices) -> Self {
        Self::Zero(ZeroOf::Scalar(Box::new(strict)))
    }

    pub fn op_zero(alg: AlgId, strict: StrictIndices) -> Self {
        Self::Zero(ZeroOf::Op {
            alg,
            spacetime: Box::new(strict),
        })
    }

    pub fn is_zero(&self) -> bool {
        matches!(self, Self::Zero(_))
    }

    pub fn is_scalar_zero(&self) -> bool {
        matches!(self, Self::Zero(ZeroOf::Scalar(_)))
    }

    pub fn is_op_zero(&self) -> bool {
        matches!(self, Self::Zero(ZeroOf::Op { .. }))
    }

    pub fn zero_strict(&self) -> Option<&StrictIndices> {
        match self {
            Self::Zero(z) => Some(z.strict()),
            _ => None,
        }
    }

    pub fn op(id: OpTyId) -> Self {
        Self::Ham(HamTy::Op(id))
    }

    pub fn model(m: ModelTy) -> Self {
        Self::Ham(HamTy::Model(Box::new(m)))
    }

    pub fn as_op(&self) -> Option<OpTyId> {
        match self {
            Self::Ham(HamTy::Op(id)) => Some(*id),
            _ => None,
        }
    }

    /// The operator type of a Hamiltonian-context value: its own for an operator, and
    /// the one a model is a subtype of (`Model <: Op`).
    pub fn op_in<'a>(&'a self, interner: &'a TypeInterner) -> Option<&'a OpTy> {
        match self {
            Self::Ham(HamTy::Op(id)) => Some(interner.get_op(*id)),
            Self::Ham(HamTy::Model(m)) => Some(&m.op),
            _ => None,
        }
    }

    pub fn as_model(&self) -> Option<&ModelTy> {
        match self {
            Self::Ham(HamTy::Model(m)) => Some(m),
            _ => None,
        }
    }

    pub fn is_op(&self) -> bool {
        matches!(self, Self::Ham(HamTy::Op(_) | HamTy::Model(_)))
    }

    /// Whether the type lies outside the equal-time operator formalism, so that the
    /// operator rules have no implicit interpretation on it.
    pub fn outside_operators(&self) -> bool {
        matches!(
            self,
            Self::Cov(_) | Self::State(_) | Self::States(_) | Self::Functional(_) | Self::Theory(_)
        )
    }
}

/// Value type paired with its static error grade `τ @ ε`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Typed {
    pub ty: Ty,
    pub err: Err,
}

impl Typed {
    pub fn exact(ty: Ty) -> Self {
        Self {
            ty,
            err: Err::exact(),
        }
    }

    pub fn new(ty: Ty, err: Err) -> Self {
        Self { ty, err }
    }

    /// Format in physicist-friendly vocabulary for `weylc explain`.
    pub fn explain(&self, interner: &TypeInterner) -> String {
        match &self.ty {
            Ty::Scalar(s) => {
                if self.err.is_exact() {
                    format!("{s}, exact")
                } else if !self.err.epi.is_exact() {
                    format!("{s} ± σ (extrapolated: {})", self.err.epi)
                } else {
                    format!("{s} + {}", self.err.trunc)
                }
            }
            Ty::Series { base, vars, .. } => {
                let vlist = vars
                    .vars
                    .iter()
                    .map(SmolStr::as_str)
                    .collect::<Vec<_>>()
                    .join(", ");
                if self.err.is_exact() {
                    format!("power series in ({vlist}) of {base}, exact")
                } else {
                    format!("power series in ({vlist}) + {}", self.err)
                }
            }
            Ty::Ham(HamTy::Op(id)) => {
                let op = interner.get_op(*id);
                let supp_names: Vec<String> = op
                    .supp
                    .sites
                    .iter()
                    .map(|(off, lbl)| {
                        if off.0 == [0, 0] {
                            lbl.to_string()
                        } else {
                            format!("{lbl}@({},{})", off.0[0], off.0[1])
                        }
                    })
                    .collect();
                let err_str = if self.err.is_exact() {
                    "exact".to_string()
                } else {
                    format!("+ {}", self.err)
                };
                if supp_names.is_empty() {
                    format!("{} operator, {}", op.herm, err_str)
                } else {
                    format!(
                        "{} operator, support {{{}}}, {}",
                        op.herm,
                        supp_names.join(", "),
                        err_str
                    )
                }
            }
            Ty::Cov(c) => format!(
                "{}, {}",
                match c {
                    CovTy::Amplitude => "covariant amplitude",
                    CovTy::LoopIntegral => "loop integral",
                    CovTy::IbpRelation => "integration-by-parts relation",
                },
                self.err
            ),
            Ty::State(st) => format!("{}, {}", st.describe("state"), self.err),
            Ty::States(st) if st.stationary.is_some() && !st.equilibrium => {
                format!("moment cone ({}), {}", st.describe("states"), self.err)
            }
            Ty::States(st) => format!("{}, {}", st.describe("states"), self.err),
            Ty::Functional(FunctionalTy::Correlator) => format!("correlator, {}", self.err),
            Ty::Functional(FunctionalTy::Response { state, .. }) => {
                format!("linear-response coefficient in {state}, {}", self.err)
            }
            Ty::Theory(TheoryTy::Lattice) => format!("lattice model, {}", self.err),
            Ty::Theory(TheoryTy::Conformal) => format!("continuum CFT data, {}", self.err),
            Ty::Zero(ZeroOf::Scalar(_)) => {
                if self.err.is_exact() {
                    "Zero (symmetry-forbidden), exact".to_string()
                } else {
                    format!("Zero (symmetry-forbidden) + {}", self.err)
                }
            }
            Ty::Zero(ZeroOf::Op { .. }) => {
                if self.err.is_exact() {
                    "Zero operator, exact".to_string()
                } else {
                    format!("Zero operator + {}", self.err)
                }
            }
            Ty::Ham(HamTy::Model(m)) => {
                let topo = m
                    .topo
                    .as_ref()
                    .map(|t| {
                        if t.fixed_point.is_empty() {
                            format!(", topological order {}", t.theory)
                        } else {
                            format!(
                                ", topological order {} at {}",
                                t.theory,
                                t.conditions_text()
                            )
                        }
                    })
                    .unwrap_or_default();
                let sym = m
                    .symmetry
                    .as_ref()
                    .map(|g| format!(", symmetry {g}"))
                    .unwrap_or_default();
                let bdy: String = m
                    .condensates
                    .iter()
                    .map(|c| format!(", {} condenses {{{}}}", c.boundary, c.anyons.join(", ")))
                    .collect();
                let err = if self.err.is_exact() {
                    "exact".to_string()
                } else {
                    format!("+ {}", self.err)
                };
                format!("model on {}{topo}{sym}{bdy}, {err}", m.lattice)
            }
        }
    }
}

/// Deduplicating interner for [`OpTy`] so operator type comparisons are O(1) integer checks.
#[derive(Debug, Default, Clone)]
pub struct TypeInterner {
    ops: IndexSet<OpTy>,
}

impl TypeInterner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn intern_op(&mut self, op: OpTy) -> OpTyId {
        let (idx, _) = self.ops.insert_full(op);
        OpTyId(idx as u32)
    }

    pub fn get_op(&self, id: OpTyId) -> &OpTy {
        self.ops
            .get_index(id.0 as usize)
            .expect("invalid OpTyId in TypeInterner")
    }

    pub fn len(&self) -> usize {
        self.ops.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }
}

/// Serde form of a map whose keys are not strings: a list of `[key, value]` pairs in key
/// order, which every self-describing format (JSON included) can hold.
mod map_as_pairs {
    use std::collections::BTreeMap;

    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<K, V, S>(map: &BTreeMap<K, V>, s: S) -> Result<S::Ok, S::Error>
    where
        K: Serialize,
        V: Serialize,
        S: Serializer,
    {
        s.collect_seq(map.iter())
    }

    pub fn deserialize<'de, K, V, D>(d: D) -> Result<BTreeMap<K, V>, D::Error>
    where
        K: Deserialize<'de> + Ord,
        V: Deserialize<'de>,
        D: Deserializer<'de>,
    {
        Ok(Vec::<(K, V)>::deserialize(d)?.into_iter().collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_grades_absorb_unions() {
        let id = GradeSet::identity();
        assert!(GradeSet::unknown().union(&id).is_unknown());
        assert!(id.union(&GradeSet::unknown()).is_unknown());
        assert_eq!(id.union(&id), id);
        assert_eq!(GradeSet::from_grades([]), id);
    }
}
