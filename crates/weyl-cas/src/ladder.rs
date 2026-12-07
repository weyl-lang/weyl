//! Normal-ordered hard-core ladder words: the operator basis of epCUT.
//!
//! A two-level site (qubit in the eigenbasis of the unperturbed Hamiltonian, state `0` empty
//! and state `1` holding one quasiparticle) has the operator basis `{1, N, R, L}` with
//! `R = |1⟩⟨0|` (create), `L = |0⟩⟨1|` (annihilate) and `N = RL = |1⟩⟨1|`. All three
//! non-identity elements are normal ordered with respect to the empty state. A
//! [`LadderWord`] is a product of such elements on distinct sites, stored sorted by site, so
//! the stored form is the normal form and every word carries a definite quasiparticle
//! transfer: one per `R`, minus one per `L`.
//!
//! The local multiplication table (left factor first) is
//!
//! | ·   | N | R     | L |
//! | --- | - | ----- | - |
//! | N   | N | R     | 0 |
//! | R   | 0 | 0     | N |
//! | L   | L | 1 − N | 0 |
//!
//! so a product of words is an integer combination of words ([`LadderWord::mul`]). The
//! table is checked against dense matrices in this module's tests.

use std::collections::BTreeMap;

/// A non-identity element of the local operator basis.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum LadderOp {
    /// Occupation `N = |1⟩⟨1|`.
    N = 1,
    /// Creation `R = |1⟩⟨0|`.
    R = 2,
    /// Annihilation `L = |0⟩⟨1|`.
    L = 3,
}

impl LadderOp {
    fn from_code(code: u32) -> Option<Self> {
        match code {
            1 => Some(Self::N),
            2 => Some(Self::R),
            3 => Some(Self::L),
            _ => None,
        }
    }

    /// Hermitian conjugate.
    pub fn adjoint(self) -> Self {
        match self {
            Self::N => Self::N,
            Self::R => Self::L,
            Self::L => Self::R,
        }
    }
}

/// The product of two elements on one site.
enum Local {
    Zero,
    One(LadderOp),
    /// `1 − N`.
    Hole,
}

fn local_mul(a: LadderOp, b: LadderOp) -> Local {
    use LadderOp::{L, N, R};
    match (a, b) {
        (N, N) => Local::One(N),
        (N, R) => Local::One(R),
        (L, N) => Local::One(L),
        (R, L) => Local::One(N),
        (L, R) => Local::Hole,
        (N, L) | (R, N) | (R, R) | (L, L) => Local::Zero,
    }
}

/// Offset added to a site before it is packed, so that negative sites sort first.
const SITE_BIAS: i64 = 1 << 29;

/// A product of ladder elements on distinct sites, sorted by site. The empty word is the
/// identity.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct LadderWord {
    factors: Vec<(i32, LadderOp)>,
}

impl LadderWord {
    /// The identity operator.
    pub fn identity() -> Self {
        Self::default()
    }

    /// Build a word from factors on distinct sites, in any order. Returns `None` if a site
    /// repeats (use [`LadderWord::mul`] to multiply elements on one site).
    pub fn new(factors: &[(i32, LadderOp)]) -> Option<Self> {
        let mut factors = factors.to_vec();
        factors.sort_unstable();
        if factors.windows(2).any(|w| w[0].0 == w[1].0) {
            return None;
        }
        Some(Self { factors })
    }

    /// The factors, sorted by site.
    pub fn factors(&self) -> &[(i32, LadderOp)] {
        &self.factors
    }

    pub fn is_identity(&self) -> bool {
        self.factors.is_empty()
    }

    /// Number of sites the word acts on.
    pub fn support_len(&self) -> usize {
        self.factors.len()
    }

    pub fn min_site(&self) -> Option<i32> {
        self.factors.first().map(|f| f.0)
    }

    pub fn max_site(&self) -> Option<i32> {
        self.factors.last().map(|f| f.0)
    }

    /// `true` when the word is a product of occupations only (diagonal in the occupation
    /// basis).
    pub fn is_diagonal(&self) -> bool {
        self.factors.iter().all(|f| f.1 == LadderOp::N)
    }

    /// Number of sites carrying `N` or `L`: the word annihilates every state with fewer
    /// quasiparticles than this.
    pub fn annihilated_sites(&self) -> usize {
        self.factors.iter().filter(|f| f.1 != LadderOp::R).count()
    }

    /// Sites carrying `R` and sites carrying `L`.
    pub fn transfers(&self) -> impl Iterator<Item = (i32, i8)> + '_ {
        self.factors.iter().filter_map(|&(s, op)| match op {
            LadderOp::N => None,
            LadderOp::R => Some((s, 1)),
            LadderOp::L => Some((s, -1)),
        })
    }

    /// The word translated by `d` sites.
    pub fn shifted(&self, d: i32) -> Self {
        Self {
            factors: self
                .factors
                .iter()
                .map(|&(s, op)| {
                    (
                        s.checked_add(d).expect("ladder site coordinate overflow"),
                        op,
                    )
                })
                .collect(),
        }
    }

    /// Hermitian conjugate.
    pub fn adjoint(&self) -> Self {
        Self {
            factors: self
                .factors
                .iter()
                .map(|&(s, op)| (s, op.adjoint()))
                .collect(),
        }
    }

    /// `true` when the two words share a site.
    pub fn overlaps(&self, other: &Self) -> bool {
        let (mut i, mut j) = (0, 0);
        while i < self.factors.len() && j < other.factors.len() {
            match self.factors[i].0.cmp(&other.factors[j].0) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => return true,
            }
        }
        false
    }

    /// The product `self · other` (so `other` acts first) as an integer combination of
    /// words, sorted by word, without zero entries.
    pub fn mul(&self, other: &Self) -> Vec<(LadderWord, i64)> {
        let mut acc = BTreeMap::new();
        self.mul_into(other, 1, &mut acc);
        acc.into_iter().filter(|e| e.1 != 0).collect()
    }

    /// Add `scale · self · other` to `acc`.
    pub fn mul_into(&self, other: &Self, scale: i64, acc: &mut BTreeMap<LadderWord, i64>) {
        let mut wide: BTreeMap<LadderWord, i128> = BTreeMap::new();
        self.mul_into_i128(other, i128::from(scale), &mut wide);
        for (word, delta) in wide {
            if delta == 0 {
                continue;
            }
            let slot = acc.entry(word).or_insert(0);
            *slot = i64::try_from(i128::from(*slot) + delta).expect("ladder coefficient overflow");
        }
    }

    fn mul_into_i128(&self, other: &Self, scale: i128, acc: &mut BTreeMap<LadderWord, i128>) {
        // Sites where the product is `1 − N` double the number of words.
        let mut fixed: Vec<(i32, LadderOp)> =
            Vec::with_capacity(self.factors.len() + other.factors.len());
        let mut holes: Vec<i32> = Vec::new();
        let (mut i, mut j) = (0, 0);
        while i < self.factors.len() || j < other.factors.len() {
            let take_left = j == other.factors.len()
                || (i < self.factors.len() && self.factors[i].0 < other.factors[j].0);
            let take_right = i == self.factors.len()
                || (j < other.factors.len() && other.factors[j].0 < self.factors[i].0);
            if take_left {
                fixed.push(self.factors[i]);
                i += 1;
            } else if take_right {
                fixed.push(other.factors[j]);
                j += 1;
            } else {
                let site = self.factors[i].0;
                match local_mul(self.factors[i].1, other.factors[j].1) {
                    Local::Zero => return,
                    Local::One(op) => fixed.push((site, op)),
                    Local::Hole => holes.push(site),
                }
                i += 1;
                j += 1;
            }
        }
        assert!(
            holes.len() < 64,
            "ladder contraction on {} hole sites exceeds 63-bit subset enumeration",
            holes.len()
        );
        for subset in 0u64..(1u64 << holes.len()) {
            let mut factors = fixed.clone();
            for (b, &site) in holes.iter().enumerate() {
                if subset >> b & 1 == 1 {
                    factors.push((site, LadderOp::N));
                }
            }
            factors.sort_unstable();
            let sign = if subset.count_ones() % 2 == 1 {
                -scale
            } else {
                scale
            };
            *acc.entry(LadderWord { factors }).or_insert(0) += sign;
        }
    }

    /// The commutator `[self, other] = self·other − other·self`, sorted by word, without
    /// zero entries.
    pub fn commutator(&self, other: &Self) -> Vec<(LadderWord, i64)> {
        let mut acc = BTreeMap::new();
        self.commutator_into(other, 1, &mut acc);
        acc.into_iter().filter(|e| e.1 != 0).collect()
    }

    /// Add `scale · [self, other]` to `acc`. Entries may be left at zero.
    pub fn commutator_into(&self, other: &Self, scale: i64, acc: &mut BTreeMap<LadderWord, i64>) {
        if !self.overlaps(other) {
            return;
        }
        let mut wide: BTreeMap<LadderWord, i128> = BTreeMap::new();
        let s = i128::from(scale);
        self.mul_into_i128(other, s, &mut wide);
        other.mul_into_i128(self, -s, &mut wide);
        for (word, delta) in wide {
            if delta == 0 {
                continue;
            }
            let slot = acc.entry(word).or_insert(0);
            *slot = i64::try_from(i128::from(*slot) + delta).expect("ladder coefficient overflow");
        }
    }

    /// Apply the word to the occupation state `state` (bit `s` set when site `s` is
    /// occupied). Every nonzero matrix element is 1, so the result is the image state, or
    /// `None` when the word annihilates the state.
    ///
    /// # Panics
    /// If a site lies outside `0..64`.
    pub fn apply(&self, state: u64) -> Option<u64> {
        let mut out = state;
        for &(site, op) in &self.factors {
            assert!(
                (0..64).contains(&site),
                "site {site} does not fit a 64-bit state"
            );
            let bit = 1u64 << site;
            let occupied = state & bit != 0;
            match op {
                LadderOp::N if occupied => {}
                LadderOp::R if !occupied => out |= bit,
                LadderOp::L if occupied => out &= !bit,
                _ => return None,
            }
        }
        Some(out)
    }

    /// Byte key of the word: one big-endian `u32` `(site + 2²⁹) << 2 | code` per factor, so
    /// comparing keys bytewise compares words factor by factor (the same layout
    /// as Pauli words). Returns `None` if a site does not fit 30 bits.
    pub fn to_bytes(&self) -> Option<Vec<u8>> {
        let mut out = Vec::with_capacity(4 * self.factors.len());
        for &(site, op) in &self.factors {
            let biased = i64::from(site) + SITE_BIAS;
            if !(0..(1i64 << 30)).contains(&biased) {
                return None;
            }
            let packed = ((biased as u32) << 2) | op as u32;
            out.extend_from_slice(&packed.to_be_bytes());
        }
        Some(out)
    }

    /// Inverse of [`LadderWord::to_bytes`]; `None` for bytes that are not a canonical key.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if !bytes.len().is_multiple_of(4) {
            return None;
        }
        let mut factors = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.as_chunks::<4>().0 {
            let packed = u32::from_be_bytes(*chunk);
            let op = LadderOp::from_code(packed & 3)?;
            let site = i64::from(packed >> 2) - SITE_BIAS;
            factors.push((site as i32, op));
        }
        if factors.windows(2).any(|w| w[0].0 >= w[1].0) {
            return None;
        }
        Some(Self { factors })
    }
}

impl std::fmt::Display for LadderWord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.factors.is_empty() {
            return write!(f, "1");
        }
        for (idx, &(site, op)) in self.factors.iter().enumerate() {
            if idx > 0 {
                write!(f, " ")?;
            }
            let name = match op {
                LadderOp::N => "N",
                LadderOp::R => "R",
                LadderOp::L => "L",
            };
            write!(f, "{name}({site})")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SITES: usize = 4;
    const DIM: usize = 1 << SITES;

    type Matrix = Vec<Vec<i64>>;

    fn zero() -> Matrix {
        vec![vec![0; DIM]; DIM]
    }

    /// Dense matrix of one element, built from its definition rather than from `apply`.
    fn dense_local(site: usize, op: LadderOp) -> Matrix {
        let mut m = zero();
        for (col, row) in (0..DIM).filter_map(|col| {
            let occupied = col >> site & 1 == 1;
            match (op, occupied) {
                (LadderOp::N, true) => Some((col, col)),
                (LadderOp::R, false) => Some((col, col | 1 << site)),
                (LadderOp::L, true) => Some((col, col & !(1 << site))),
                _ => None,
            }
        }) {
            m[row][col] = 1;
        }
        m
    }

    fn matmul(a: &Matrix, b: &Matrix) -> Matrix {
        let mut out = zero();
        for i in 0..DIM {
            for k in 0..DIM {
                if a[i][k] == 0 {
                    continue;
                }
                for j in 0..DIM {
                    out[i][j] += a[i][k] * b[k][j];
                }
            }
        }
        out
    }

    fn dense(word: &LadderWord) -> Matrix {
        let mut m = zero();
        for (i, row) in m.iter_mut().enumerate() {
            row[i] = 1;
        }
        for &(site, op) in word.factors() {
            m = matmul(&m, &dense_local(site as usize, op));
        }
        m
    }

    fn dense_sum(terms: &[(LadderWord, i64)]) -> Matrix {
        let mut out = zero();
        for (word, c) in terms {
            let m = dense(word);
            for i in 0..DIM {
                for j in 0..DIM {
                    out[i][j] += c * m[i][j];
                }
            }
        }
        out
    }

    /// Every word on `SITES` sites in a fixed order (4^SITES of them).
    fn all_words() -> Vec<LadderWord> {
        let ops = [
            None,
            Some(LadderOp::N),
            Some(LadderOp::R),
            Some(LadderOp::L),
        ];
        (0..(1usize << (2 * SITES)))
            .map(|code| {
                let factors: Vec<(i32, LadderOp)> = (0..SITES)
                    .filter_map(|s| ops[code >> (2 * s) & 3].map(|op| (s as i32, op)))
                    .collect();
                LadderWord::new(&factors).unwrap()
            })
            .collect()
    }

    #[test]
    fn apply_agrees_with_the_dense_matrix() {
        for word in all_words() {
            let m = dense(&word);
            for col in 0..DIM {
                let image = word.apply(col as u64);
                for (row, m_row) in m.iter().enumerate() {
                    let expect = i64::from(image == Some(row as u64));
                    assert_eq!(m_row[col], expect, "{word} on state {col:04b}");
                }
            }
        }
    }

    #[test]
    fn products_and_commutators_agree_with_dense_matrices() {
        // A deterministic sample of pairs out of the 256 × 256 possible ones, plus every
        // pair of words on the first two sites.
        let words = all_words();
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for a in 0..16 {
            for b in 0..16 {
                pairs.push((a, b));
            }
        }
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        for _ in 0..600 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let a = (seed >> 33) as usize % words.len();
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let b = (seed >> 33) as usize % words.len();
            pairs.push((a, b));
        }
        for (a, b) in pairs {
            let (wa, wb) = (&words[a], &words[b]);
            let (ma, mb) = (dense(wa), dense(wb));
            let product = matmul(&ma, &mb);
            assert_eq!(dense_sum(&wa.mul(wb)), product, "({wa}) · ({wb})");
            let reverse = matmul(&mb, &ma);
            let mut comm = product;
            for i in 0..DIM {
                for j in 0..DIM {
                    comm[i][j] -= reverse[i][j];
                }
            }
            assert_eq!(dense_sum(&wa.commutator(wb)), comm, "[{wa}, {wb}]");
        }
    }

    #[test]
    fn words_are_linearly_independent_normal_forms() {
        // 4^SITES words span the full matrix algebra, so the normal form is unique: no two
        // words share a dense matrix.
        let mut seen = std::collections::BTreeSet::new();
        for word in all_words() {
            assert!(seen.insert(dense(&word)), "{word} repeats a matrix");
        }
    }

    #[test]
    fn adjoint_is_the_transpose() {
        for word in all_words().iter().step_by(7) {
            let (m, t) = (dense(word), dense(&word.adjoint()));
            for i in 0..DIM {
                for j in 0..DIM {
                    assert_eq!(m[i][j], t[j][i]);
                }
            }
        }
    }

    #[test]
    fn byte_keys_round_trip_and_sort_like_words() {
        let mut words = all_words();
        words.push(LadderWord::new(&[(-3, LadderOp::R), (5, LadderOp::L)]).unwrap());
        words.push(LadderWord::new(&[(-3, LadderOp::L)]).unwrap());
        for word in &words {
            let bytes = word.to_bytes().unwrap();
            assert_eq!(LadderWord::from_bytes(&bytes).as_ref(), Some(word));
        }
        let mut by_word = words.clone();
        by_word.sort();
        let mut by_bytes = words;
        by_bytes.sort_by_key(|w| w.to_bytes().unwrap());
        assert_eq!(by_word, by_bytes);
        assert_eq!(LadderWord::from_bytes(&[0, 0, 0]), None);
        assert_eq!(LadderWord::from_bytes(&[0, 0, 0, 0]), None);
    }

    #[test]
    fn repeated_sites_are_rejected_and_shifts_translate() {
        assert_eq!(LadderWord::new(&[(1, LadderOp::R), (1, LadderOp::L)]), None);
        let w = LadderWord::new(&[(2, LadderOp::R), (0, LadderOp::N)]).unwrap();
        assert_eq!(w.min_site(), Some(0));
        assert_eq!(
            w.shifted(-2).factors(),
            &[(-2, LadderOp::N), (0, LadderOp::R)]
        );
        assert_eq!(w.annihilated_sites(), 1);
        assert!(!w.is_diagonal());
        assert!(LadderWord::identity().is_diagonal());
    }
}
