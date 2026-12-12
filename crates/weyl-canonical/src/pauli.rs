//! Sparse big-endian canonical Pauli word representation.

use std::cmp::Ordering;
use std::fmt;

use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use crate::algebra::{Grade, GradedAlgebra, Phase, WordBuf};

/// Single-qubit Pauli generator axis.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum PauliAxis {
    X = 1,
    Y = 2,
    Z = 3,
}

impl PauliAxis {
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::X),
            2 => Some(Self::Y),
            3 => Some(Self::Z),
            _ => None,
        }
    }

    /// Single-site multiplication table: `a * b = (phase, Option<axis>)`.
    /// `None` denotes the identity operator $I$.
    pub const fn mul(self, rhs: Self) -> (Phase, Option<Self>) {
        match (self, rhs) {
            (Self::X, Self::X) | (Self::Y, Self::Y) | (Self::Z, Self::Z) => (Phase::One, None),
            (Self::X, Self::Y) => (Phase::I, Some(Self::Z)),
            (Self::Y, Self::Z) => (Phase::I, Some(Self::X)),
            (Self::Z, Self::X) => (Phase::I, Some(Self::Y)),
            (Self::Y, Self::X) => (Phase::MinusI, Some(Self::Z)),
            (Self::Z, Self::Y) => (Phase::MinusI, Some(Self::X)),
            (Self::X, Self::Z) => (Phase::MinusI, Some(Self::Y)),
        }
    }
}

impl fmt::Display for PauliAxis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::X => write!(f, "X"),
            Self::Y => write!(f, "Y"),
            Self::Z => write!(f, "Z"),
        }
    }
}

/// Canonical sparse Pauli word encoded as sorted big-endian `u32` entries `(site << 2) | code`.
///
/// Big-endian byte layout guarantees that byte-slice comparison (`AsRef<[u8]>`) matches
/// exact lexicographic ordering on `(site, axis)` for direct `memcmp` sorting in KIR.
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize)]
pub struct PauliWord {
    #[serde(deserialize_with = "deserialize_word")]
    bytes: Vec<u8>,
}

fn deserialize_word<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
    let bytes = Vec::<u8>::deserialize(d)?;
    let (entries, tail) = bytes.as_chunks::<4>();
    if !tail.is_empty() {
        return Err(serde::de::Error::custom("incomplete Pauli word entry"));
    }
    let mut previous = None;
    for &entry in entries {
        let packed = u32::from_be_bytes(entry);
        let site = packed >> 2;
        if packed & 3 == 0 || previous.is_some_and(|p| p >= site) {
            return Err(serde::de::Error::custom(
                "Pauli words require axes X, Y or Z and strictly increasing sites",
            ));
        }
        previous = Some(site);
    }
    Ok(bytes)
}

impl PauliWord {
    pub fn identity() -> Self {
        Self { bytes: Vec::new() }
    }

    pub fn single(site: u32, axis: PauliAxis) -> Self {
        let mut bytes = Vec::with_capacity(4);
        bytes.extend_from_slice(&encode_entry(site, axis).to_be_bytes());
        Self { bytes }
    }

    /// Construct a canonical `PauliWord` from an unsorted iterator of `(site, axis)` factors,
    /// returning `(phase, word)` after merging duplicate sites via the Pauli multiplication table.
    pub fn from_factors(factors: impl IntoIterator<Item = (u32, PauliAxis)>) -> (Phase, Self) {
        let mut acc = Self::identity();
        let mut phase = Phase::One;
        for (site, axis) in factors {
            let rhs = Self::single(site, axis);
            let (p, prod) = acc.mul_word(&rhs);
            phase = phase * p;
            acc = prod;
        }
        (phase, acc)
    }

    /// Construct directly from canonical big-endian bytes produced by `GradedAlgebra::mul`.
    pub(crate) fn from_canonical_bytes(bytes: Vec<u8>) -> Self {
        debug_assert_eq!(bytes.len() % 4, 0);
        Self { bytes }
    }

    pub fn is_identity(&self) -> bool {
        self.bytes.is_empty()
    }

    pub fn weight(&self) -> usize {
        self.bytes.len() / 4
    }

    pub fn entries(&self) -> impl Iterator<Item = (u32, PauliAxis)> + '_ {
        self.bytes.as_chunks::<4>().0.iter().map(|chunk| {
            let word = u32::from_be_bytes(*chunk);
            decode_entry(word)
        })
    }

    pub fn sites(&self) -> SmallVec<[u32; 8]> {
        self.entries().map(|(s, _)| s).collect()
    }

    /// Linear-time merge multiplication returning `(phase, product_word)`.
    pub fn mul_word(&self, rhs: &Self) -> (Phase, Self) {
        let mut buf = WordBuf::new();
        let phase = PauliAlgebra::mul(self, rhs, &mut buf);
        (phase, Self::from_canonical_bytes(buf.into_bytes()))
    }

    /// Symplectic inner product mod 2: returns `true` iff `self` and `rhs` commute.
    pub fn commutes_with(&self, rhs: &Self) -> bool {
        PauliAlgebra::commutes(self, rhs)
    }

    /// Adjoint of a canonical Pauli word (always Hermitian with phase `+1`).
    pub fn adjoint_word(&self) -> (Phase, Self) {
        (Phase::One, self.clone())
    }
}

impl AsRef<[u8]> for PauliWord {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

impl fmt::Debug for PauliWord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PauliWord({self})")
    }
}

impl fmt::Display for PauliWord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_identity() {
            return write!(f, "I");
        }
        for (idx, (site, axis)) in self.entries().enumerate() {
            if idx > 0 {
                write!(f, " ")?;
            }
            write!(f, "{axis}_{site}")?;
        }
        Ok(())
    }
}

#[inline]
const fn encode_entry(site: u32, axis: PauliAxis) -> u32 {
    assert!(site < (1u32 << 30), "site index must fit in 30 bits");
    (site << 2) | (axis as u32)
}

#[inline]
const fn decode_entry(word: u32) -> (u32, PauliAxis) {
    let site = word >> 2;
    let axis = match word & 0b11 {
        1 => PauliAxis::X,
        2 => PauliAxis::Y,
        3 => PauliAxis::Z,
        _ => unreachable!(),
    };
    (site, axis)
}

/// Phase 1 Pauli algebra implementing [`GradedAlgebra`].
#[derive(Debug, Copy, Clone, Default)]
pub struct PauliAlgebra;

impl GradedAlgebra for PauliAlgebra {
    type Word = PauliWord;
    type Phase = Phase;

    fn grade(_w: &Self::Word) -> Grade {
        // Pauli spin operators are bosonic / even-graded.
        Grade::Even
    }

    fn mul(a: &Self::Word, b: &Self::Word, out: &mut WordBuf) -> Self::Phase {
        out.clear();
        let mut ia = 0usize;
        let mut ib = 0usize;
        let na = a.bytes.len();
        let nb = b.bytes.len();
        let mut phase = Phase::One;

        while ia < na && ib < nb {
            let wa = u32::from_be_bytes([
                a.bytes[ia],
                a.bytes[ia + 1],
                a.bytes[ia + 2],
                a.bytes[ia + 3],
            ]);
            let wb = u32::from_be_bytes([
                b.bytes[ib],
                b.bytes[ib + 1],
                b.bytes[ib + 2],
                b.bytes[ib + 3],
            ]);
            let (sa, pa) = decode_entry(wa);
            let (sb, pb) = decode_entry(wb);

            match sa.cmp(&sb) {
                Ordering::Less => {
                    out.push_bytes(&a.bytes[ia..ia + 4]);
                    ia += 4;
                }
                Ordering::Greater => {
                    out.push_bytes(&b.bytes[ib..ib + 4]);
                    ib += 4;
                }
                Ordering::Equal => {
                    let (p, axis_opt) = pa.mul(pb);
                    phase = phase * p;
                    if let Some(axis) = axis_opt {
                        out.push_bytes(&encode_entry(sa, axis).to_be_bytes());
                    }
                    ia += 4;
                    ib += 4;
                }
            }
        }

        if ia < na {
            out.push_bytes(&a.bytes[ia..na]);
        }
        if ib < nb {
            out.push_bytes(&b.bytes[ib..nb]);
        }
        phase
    }

    fn commutes(a: &Self::Word, b: &Self::Word) -> bool {
        let mut ia = 0usize;
        let mut ib = 0usize;
        let na = a.bytes.len();
        let nb = b.bytes.len();
        let mut anticomm_count = 0u32;

        while ia < na && ib < nb {
            let wa = u32::from_be_bytes([
                a.bytes[ia],
                a.bytes[ia + 1],
                a.bytes[ia + 2],
                a.bytes[ia + 3],
            ]);
            let wb = u32::from_be_bytes([
                b.bytes[ib],
                b.bytes[ib + 1],
                b.bytes[ib + 2],
                b.bytes[ib + 3],
            ]);
            let (sa, pa) = decode_entry(wa);
            let (sb, pb) = decode_entry(wb);

            match sa.cmp(&sb) {
                Ordering::Less => ia += 4,
                Ordering::Greater => ib += 4,
                Ordering::Equal => {
                    if pa != pb {
                        anticomm_count += 1;
                    }
                    ia += 4;
                    ib += 4;
                }
            }
        }

        anticomm_count.is_multiple_of(2)
    }

    fn adjoint(w: &Self::Word, out: &mut WordBuf) -> Self::Phase {
        out.clear();
        out.push_bytes(&w.bytes);
        Phase::One
    }
}

impl crate::opalg::Monomial for PauliWord {
    fn identity() -> Self {
        Self::default()
    }

    fn mul_into(&self, rhs: &Self, out: &mut Vec<(Self, crate::scalar::CRational)>) {
        let (phase, word) = self.mul_word(rhs);
        out.push((word, crate::scalar::CRational::from_phase(phase)));
    }

    fn adjoint_into(&self, out: &mut Vec<(Self, crate::scalar::CRational)>) {
        let (phase, word) = self.adjoint_word();
        out.push((word, crate::scalar::CRational::from_phase(phase)));
    }

    fn grade(&self) -> Grade {
        Grade::Even
    }

    fn support(&self) -> Vec<u32> {
        self.sites().into_iter().collect()
    }
}

/// Polynomials in Pauli operators with coefficients in `ℚ(i)`.
pub type PauliPoly = crate::opalg::Poly<PauliWord>;

impl crate::opalg::Poly<PauliWord> {
    /// The single-site Pauli operator `axis` at `site`.
    pub fn pauli(site: u32, axis: PauliAxis) -> Self {
        Self::monomial(
            PauliWord::single(site, axis),
            crate::scalar::CRational::one(),
        )
    }
}
