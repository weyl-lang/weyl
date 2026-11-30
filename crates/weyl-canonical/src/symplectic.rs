//! Bit-packed symplectic Pauli representation and $\mathbb{F}_2$ Gaussian elimination
//!.
//!
//! Uses the $Y$-factorized convention matching [`PauliWord`]:
//! $$P = i^{\phi} \bigotimes_{q=0}^{N-1} \sigma_q^{(x_q, z_q)},$$
//! where $\sigma^{(0,0)} = I$, $\sigma^{(1,0)} = X$, $\sigma^{(0,1)} = Z$, and
//! $\sigma^{(1,1)} = Y = iXZ$. Under this convention, $\phi \in \mathbb{Z}_4$ is
//! identical to the [`Phase`] paired with a [`PauliWord`], and $P$ is Hermitian
//! ($P^\dagger = P \iff P^2 = +I$) iff `phase.is_real()`.

use std::fmt;

use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use crate::algebra::Phase;
use crate::pauli::{PauliAxis, PauliWord};

/// Errors produced by symplectic Pauli construction, algebra, or $\mathbb{F}_2$ elimination.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SymplecticError {
    SiteOutOfBounds { site: usize, n_qubits: usize },
    QubitCountMismatch { expected: usize, got: usize },
    NonHermitianGenerator { index: usize, phase: Phase },
    NonCommutingGenerators { first: usize, second: usize },
    TooManyQubitsForPauliWord { n_qubits: usize },
}

impl fmt::Display for SymplecticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SiteOutOfBounds { site, n_qubits } => {
                write!(f, "qubit site {site} out of bounds for {n_qubits} qubits")
            }
            Self::QubitCountMismatch { expected, got } => {
                write!(f, "qubit count mismatch: expected {expected}, got {got}")
            }
            Self::NonHermitianGenerator { index, phase } => {
                write!(
                    f,
                    "stabilizer generator {index} is non-Hermitian (phase {phase})"
                )
            }
            Self::NonCommutingGenerators { first, second } => {
                write!(f, "stabilizer generators {first} and {second} anticommute")
            }
            Self::TooManyQubitsForPauliWord { n_qubits } => {
                write!(
                    f,
                    "qubit count {n_qubits} exceeds PauliWord 30-bit site limit"
                )
            }
        }
    }
}

impl std::error::Error for SymplecticError {}

#[inline]
const fn words_for_bits(n_bits: usize) -> usize {
    n_bits.div_ceil(64)
}

#[inline]
const fn tail_mask(n_bits: usize) -> u64 {
    let rem = n_bits % 64;
    if rem == 0 {
        u64::MAX
    } else {
        (1u64 << rem) - 1
    }
}

/// Bit-packed $N$-qubit Pauli operator $P = i^{\phi} \bigotimes_q \sigma_q^{(x_q, z_q)}$
/// with $Y = iXZ$.
///
/// Unused bits beyond `n_qubits` in the trailing `u64` word of `x_bits` and `z_bits`
/// are strictly maintained as `0` so `PartialEq`, `Eq`, `Hash`, `count_ones()`, and
/// `trailing_zeros()` are exact for all $N \ge 0$.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SymplecticVec {
    n_qubits: usize,
    x_bits: SmallVec<[u64; 2]>,
    z_bits: SmallVec<[u64; 2]>,
    pub phase: Phase,
}

impl SymplecticVec {
    /// $N$-qubit identity operator $+I$.
    pub fn identity(n_qubits: usize) -> Self {
        let n_words = words_for_bits(n_qubits);
        Self {
            n_qubits,
            x_bits: SmallVec::from_elem(0, n_words),
            z_bits: SmallVec::from_elem(0, n_words),
            phase: Phase::One,
        }
    }

    /// Single-site Pauli operator $\sigma_{\text{site}}^{\text{axis}}$ on an $N$-qubit register.
    pub fn single(n_qubits: usize, site: usize, axis: PauliAxis) -> Result<Self, SymplecticError> {
        if site >= n_qubits {
            return Err(SymplecticError::SiteOutOfBounds { site, n_qubits });
        }
        let mut out = Self::identity(n_qubits);
        let word = site / 64;
        let bit = 1u64 << (site % 64);
        match axis {
            PauliAxis::X => out.x_bits[word] |= bit,
            PauliAxis::Y => {
                out.x_bits[word] |= bit;
                out.z_bits[word] |= bit;
            }
            PauliAxis::Z => out.z_bits[word] |= bit,
        }
        Ok(out)
    }

    /// Construct from raw `(x_words, z_words)` bit slices, masking unused tail bits to zero.
    pub fn from_words(
        n_qubits: usize,
        x_words: &[u64],
        z_words: &[u64],
        phase: Phase,
    ) -> Result<Self, SymplecticError> {
        let n_words = words_for_bits(n_qubits);
        if x_words.len() != n_words || z_words.len() != n_words {
            return Err(SymplecticError::QubitCountMismatch {
                expected: n_qubits,
                got: x_words.len().max(z_words.len()) * 64,
            });
        }
        let mut out = Self {
            n_qubits,
            x_bits: SmallVec::from_slice(x_words),
            z_bits: SmallVec::from_slice(z_words),
            phase,
        };
        out.mask_tail();
        Ok(out)
    }

    /// Return a copy with its global phase replaced by `phase`.
    pub fn with_phase(mut self, phase: Phase) -> Self {
        self.phase = phase;
        self
    }

    /// Return a copy normalized to `Phase::One` (the canonical phaseless `PauliWord` sign).
    pub fn normalize_positive(&self) -> Self {
        let mut out = self.clone();
        out.phase = Phase::One;
        out
    }

    /// Convert a phased [`PauliWord`] onto a fixed `n_qubits` register.
    pub fn from_pauli_word(
        n_qubits: usize,
        word: &PauliWord,
        phase: Phase,
    ) -> Result<Self, SymplecticError> {
        let mut out = Self::identity(n_qubits);
        out.phase = phase;
        for (site, axis) in word.entries() {
            let s = site as usize;
            if s >= n_qubits {
                return Err(SymplecticError::SiteOutOfBounds { site: s, n_qubits });
            }
            let w = s / 64;
            let b = 1u64 << (s % 64);
            match axis {
                PauliAxis::X => out.x_bits[w] |= b,
                PauliAxis::Y => {
                    out.x_bits[w] |= b;
                    out.z_bits[w] |= b;
                }
                PauliAxis::Z => out.z_bits[w] |= b,
            }
        }
        Ok(out)
    }

    /// Resize this vector to `new_n_qubits`, failing if shrinking would drop an active site.
    pub fn resized(&self, new_n_qubits: usize) -> Result<Self, SymplecticError> {
        if new_n_qubits < self.n_qubits {
            for w in 0..self.x_bits.len() {
                let active = self.x_bits[w] | self.z_bits[w];
                if active == 0 {
                    continue;
                }
                let highest_bit = 63 - active.leading_zeros() as usize;
                let highest_site = w * 64 + highest_bit;
                if highest_site >= new_n_qubits {
                    return Err(SymplecticError::SiteOutOfBounds {
                        site: highest_site,
                        n_qubits: new_n_qubits,
                    });
                }
            }
        }
        let new_words = words_for_bits(new_n_qubits);
        let mut x_bits = SmallVec::from_elem(0, new_words);
        let mut z_bits = SmallVec::from_elem(0, new_words);
        let copy_words = new_words.min(self.x_bits.len());
        x_bits[..copy_words].copy_from_slice(&self.x_bits[..copy_words]);
        z_bits[..copy_words].copy_from_slice(&self.z_bits[..copy_words]);
        let mut out = Self {
            n_qubits: new_n_qubits,
            x_bits,
            z_bits,
            phase: self.phase,
        };
        out.mask_tail();
        Ok(out)
    }

    /// Convert the Pauli tensor part (ignoring `self.phase`) to a canonical [`PauliWord`].
    pub fn to_pauli_word(&self) -> PauliWord {
        assert!(
            self.n_qubits <= (1usize << 30),
            "qubit count {} exceeds PauliWord 30-bit site limit",
            self.n_qubits
        );
        let mut bytes = Vec::with_capacity(self.weight() * 4);
        for w in 0..self.x_bits.len() {
            let xw = self.x_bits[w];
            let zw = self.z_bits[w];
            let mut active = xw | zw;
            while active != 0 {
                let bit_idx = active.trailing_zeros() as usize;
                let mask = 1u64 << bit_idx;
                let code = match ((xw & mask) != 0, (zw & mask) != 0) {
                    (true, false) => PauliAxis::X as u32,
                    (true, true) => PauliAxis::Y as u32,
                    (false, true) => PauliAxis::Z as u32,
                    (false, false) => unreachable!(),
                };
                let site = (w * 64 + bit_idx) as u32;
                let entry = (site << 2) | code;
                bytes.extend_from_slice(&entry.to_be_bytes());
                active &= active - 1;
            }
        }
        PauliWord::from_canonical_bytes(bytes)
    }

    /// Convert to `(self.phase, self.to_pauli_word())`.
    pub fn to_phased_pauli_word(&self) -> (Phase, PauliWord) {
        (self.phase, self.to_pauli_word())
    }

    #[inline]
    pub fn n_qubits(&self) -> usize {
        self.n_qubits
    }

    #[inline]
    pub fn n_words(&self) -> usize {
        self.x_bits.len()
    }

    #[inline]
    pub fn x_words(&self) -> &[u64] {
        &self.x_bits
    }

    #[inline]
    pub fn z_words(&self) -> &[u64] {
        &self.z_bits
    }

    #[inline]
    pub fn x_bit(&self, site: usize) -> bool {
        assert!(
            site < self.n_qubits,
            "site {site} out of bounds for {} qubits",
            self.n_qubits
        );
        ((self.x_bits[site / 64] >> (site % 64)) & 1) != 0
    }

    #[inline]
    pub fn z_bit(&self, site: usize) -> bool {
        assert!(
            site < self.n_qubits,
            "site {site} out of bounds for {} qubits",
            self.n_qubits
        );
        ((self.z_bits[site / 64] >> (site % 64)) & 1) != 0
    }

    #[inline]
    pub fn set_x_bit(&mut self, site: usize, val: bool) {
        assert!(
            site < self.n_qubits,
            "site {site} out of bounds for {} qubits",
            self.n_qubits
        );
        let mask = 1u64 << (site % 64);
        if val {
            self.x_bits[site / 64] |= mask;
        } else {
            self.x_bits[site / 64] &= !mask;
        }
    }

    #[inline]
    pub fn set_z_bit(&mut self, site: usize, val: bool) {
        assert!(
            site < self.n_qubits,
            "site {site} out of bounds for {} qubits",
            self.n_qubits
        );
        let mask = 1u64 << (site % 64);
        if val {
            self.z_bits[site / 64] |= mask;
        } else {
            self.z_bits[site / 64] &= !mask;
        }
    }

    /// Access the concatenated symplectic bit at column `col` in `0..2*n_qubits`
    /// (`0..n_qubits` for $X$, `n_qubits..2*n_qubits` for $Z$).
    #[inline]
    pub fn symplectic_bit(&self, col: usize) -> bool {
        assert!(
            col < 2 * self.n_qubits,
            "symplectic column {col} out of bounds for {} qubits",
            self.n_qubits
        );
        if col < self.n_qubits {
            self.x_bit(col)
        } else {
            self.z_bit(col - self.n_qubits)
        }
    }

    /// Returns `true` iff all $X$ and $Z$ bits are zero (ignoring `self.phase`).
    pub fn is_identity_pauli(&self) -> bool {
        self.x_bits.iter().all(|&w| w == 0) && self.z_bits.iter().all(|&w| w == 0)
    }

    /// Returns `true` iff this operator equals $+I$ (`phase == Phase::One` and all bits zero).
    pub fn is_identity(&self) -> bool {
        self.phase == Phase::One && self.is_identity_pauli()
    }

    /// Returns `true` iff $P^\dagger = P$ (equivalently $P^2 = +I$), i.e. `self.phase` is real.
    pub fn is_hermitian(&self) -> bool {
        self.phase.is_real()
    }

    /// Number of non-identity single-qubit factors.
    pub fn weight(&self) -> usize {
        self.x_bits
            .iter()
            .zip(self.z_bits.iter())
            .map(|(&x, &z)| (x | z).count_ones() as usize)
            .sum()
    }

    /// Symplectic inner product $\omega(u, v) = (\sum_q (u_{x,q} v_{z,q} + u_{z,q} v_{x,q})) \bmod 2 \in \{0, 1\}$.
    pub fn try_symplectic_inner(&self, other: &Self) -> Result<u8, SymplecticError> {
        if self.n_qubits != other.n_qubits {
            return Err(SymplecticError::QubitCountMismatch {
                expected: self.n_qubits,
                got: other.n_qubits,
            });
        }
        let mut parity = 0u32;
        for w in 0..self.x_bits.len() {
            parity ^= (self.x_bits[w] & other.z_bits[w]).count_ones()
                ^ (self.z_bits[w] & other.x_bits[w]).count_ones();
        }
        Ok((parity & 1) as u8)
    }

    /// Symplectic inner product $\omega(u, v) \in \{0, 1\}$, panicking on `n_qubits` mismatch.
    pub fn symplectic_inner(&self, other: &Self) -> u8 {
        self.try_symplectic_inner(other)
            .expect("symplectic_inner requires matching n_qubits")
    }

    /// Returns `true` iff `self` and `other` commute ($\omega(u, v) = 0$).
    pub fn commutes_with(&self, other: &Self) -> bool {
        self.symplectic_inner(other) == 0
    }

    /// Word-parallel Pauli multiplication returning an error on `n_qubits` mismatch.
    pub fn try_mul(&self, rhs: &Self) -> Result<Self, SymplecticError> {
        if self.n_qubits != rhs.n_qubits {
            return Err(SymplecticError::QubitCountMismatch {
                expected: self.n_qubits,
                got: rhs.n_qubits,
            });
        }
        let n_words = self.x_bits.len();
        let mut x_bits = SmallVec::with_capacity(n_words);
        let mut z_bits = SmallVec::with_capacity(n_words);
        let mut q_turns = (self.phase.quarter_turns() + rhs.phase.quarter_turns()) as u32;

        for w in 0..n_words {
            let x1 = self.x_bits[w];
            let z1 = self.z_bits[w];
            let x2 = rhs.x_bits[w];
            let z2 = rhs.z_bits[w];
            let x3 = x1 ^ x2;
            let z3 = z1 ^ z2;

            let y1 = (x1 & z1).count_ones();
            let y2 = (x2 & z2).count_ones();
            let zx = (z1 & x2).count_ones();
            let y3 = (x3 & z3).count_ones();

            // The phase table of single-site products, word-parallel: Y = iXZ on each
            // operand and on the product, and a sign for every Z that passes an X.
            let zx_sign = if fault::wrong_zx_entry() { 0 } else { zx << 1 };
            q_turns = q_turns
                .wrapping_add(y1)
                .wrapping_add(y2)
                .wrapping_add(zx_sign)
                .wrapping_sub(y3);

            x_bits.push(x3);
            z_bits.push(z3);
        }

        Ok(Self {
            n_qubits: self.n_qubits,
            x_bits,
            z_bits,
            phase: Phase::from_quarter_turns((q_turns & 3) as u8),
        })
    }

    /// Word-parallel Pauli multiplication, panicking on `n_qubits` mismatch.
    pub fn mul(&self, rhs: &Self) -> Self {
        self.try_mul(rhs)
            .expect("SymplecticVec::mul requires matching n_qubits")
    }

    /// Hermitian adjoint $P^\dagger$: conjugates `self.phase`.
    pub fn adjoint(&self) -> Self {
        let mut out = self.clone();
        out.phase = out.phase.conj();
        out
    }

    fn xor_symp_in_place(&mut self, rhs: &Self) {
        debug_assert_eq!(self.n_qubits, rhs.n_qubits);
        for w in 0..self.x_bits.len() {
            self.x_bits[w] ^= rhs.x_bits[w];
            self.z_bits[w] ^= rhs.z_bits[w];
        }
    }

    fn first_set_symplectic_bit(&self) -> Option<usize> {
        for (w, &xw) in self.x_bits.iter().enumerate() {
            if xw != 0 {
                return Some(w * 64 + xw.trailing_zeros() as usize);
            }
        }
        for (w, &zw) in self.z_bits.iter().enumerate() {
            if zw != 0 {
                return Some(self.n_qubits + w * 64 + zw.trailing_zeros() as usize);
            }
        }
        None
    }

    fn mask_tail(&mut self) {
        if self.n_qubits == 0 {
            return;
        }
        let mask = tail_mask(self.n_qubits);
        if let Some(last) = self.x_bits.last_mut() {
            *last &= mask;
        }
        if let Some(last) = self.z_bits.last_mut() {
            *last &= mask;
        }
    }
}

impl From<&PauliWord> for SymplecticVec {
    fn from(word: &PauliWord) -> Self {
        let n_qubits = word
            .entries()
            .map(|(site, _)| site as usize + 1)
            .max()
            .unwrap_or(0);
        Self::from_pauli_word(n_qubits, word, Phase::One)
            .expect("inferred n_qubits accommodates all PauliWord sites")
    }
}

/// Relationship between an input stabilizer generator $G_m$ and the chosen
/// independent stabilizer basis $\{S_0, \dots, S_{r-1}\}$:
/// $$G_m = (-1)^{\sigma_m} \prod_{j : \text{mask}[j] = 1} S_j.$$
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeneratorRelation {
    pub generator_index: usize,
    pub independent_index: Option<usize>,
    pub stabilizer_mask: SmallVec<[u64; 2]>,
    pub n_stabilizers: usize,
    pub sign_flip: bool,
}

impl GeneratorRelation {
    /// Returns `true` iff this input generator was selected as an independent basis stabilizer $S_j$.
    pub fn is_independent(&self) -> bool {
        self.independent_index.is_some()
    }

    /// Returns `true` iff $S_j$ participates in the product expansion of $G_m$.
    pub fn uses_stabilizer(&self, j: usize) -> bool {
        if j >= self.n_stabilizers {
            return false;
        }
        ((self.stabilizer_mask[j / 64] >> (j % 64)) & 1) != 0
    }

    /// Iterate over all $j \in 0..r$ participating in $G_m = (-1)^{\sigma_m} \prod_j S_j$ in ascending order.
    pub fn active_stabilizers(&self) -> impl Iterator<Item = usize> + '_ {
        self.stabilizer_mask
            .iter()
            .enumerate()
            .flat_map(|(w, &word)| ActiveBitIter { word, base: w * 64 })
            .take_while(|&idx| idx < self.n_stabilizers)
    }
}

struct ActiveBitIter {
    word: u64,
    base: usize,
}

impl Iterator for ActiveBitIter {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        if self.word == 0 {
            return None;
        }
        let tz = self.word.trailing_zeros() as usize;
        self.word &= self.word - 1;
        Some(self.base + tz)
    }
}

/// Result of $\mathbb{F}_2$ Gaussian elimination over commuting Hermitian Pauli generators.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymplecticElimination {
    pub n_qubits: usize,
    pub independent_indices: Vec<usize>,
    pub independent_stabilizers: Vec<SymplecticVec>,
    pub relations: Vec<GeneratorRelation>,
}

impl SymplecticElimination {
    /// Number of independent stabilizer generators $r$.
    pub fn rank(&self) -> usize {
        self.independent_stabilizers.len()
    }

    /// Number of encoded logical qubits $k = N - r$.
    pub fn logical_qubits(&self) -> usize {
        self.n_qubits - self.rank()
    }

    /// Iterator over all redundant (linearly dependent) generator relations.
    pub fn redundant_relations(&self) -> impl Iterator<Item = &GeneratorRelation> {
        self.relations.iter().filter(|r| !r.is_independent())
    }

    /// Returns `true` iff every redundant generator is consistent with the $+1$ eigenspace
    /// ($\sigma_m = 0$ for all $m$).
    pub fn is_consistent_all_plus_one(&self) -> bool {
        self.relations.iter().all(|r| !r.sign_flip)
    }

    /// Iterator over all generators with `sign_flip == true` ($G_m = -\prod S_j$).
    pub fn inconsistent_relations(&self) -> impl Iterator<Item = &GeneratorRelation> {
        self.relations.iter().filter(|r| r.sign_flip)
    }
}

#[inline]
fn set_mask_bit(mask: &mut SmallVec<[u64; 2]>, idx: usize) {
    let w = idx / 64;
    if w >= mask.len() {
        mask.resize(w + 1, 0);
    }
    mask[w] |= 1u64 << (idx % 64);
}

#[inline]
fn xor_mask_into(dst: &mut SmallVec<[u64; 2]>, src: &[u64]) {
    if dst.len() < src.len() {
        dst.resize(src.len(), 0);
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d ^= s;
    }
}

#[inline]
fn mask_has_bit(mask: &[u64], idx: usize) -> bool {
    let w = idx / 64;
    w < mask.len() && ((mask[w] >> (idx % 64)) & 1) != 0
}

/// Perform $\mathbb{F}_2$ Gaussian elimination on a list of commuting Hermitian Pauli generators.
///
/// Validates uniform `n_qubits`, Hermiticity (`is_hermitian()`), and pairwise commutation.
/// Selects a maximal $\mathbb{F}_2$-linearly independent subset `{S_j}` in input order
/// (preserving each original [`SymplecticVec`] and its $\pm 1$ sign) and records for every
/// input generator $G_m$ its multi-word dependency mask and exact `sign_flip` $\sigma_m$ such
/// that $G_m = (-1)^{\sigma_m} \prod_{j : \text{mask}[j]} S_j$.
pub fn f2_gaussian_elimination(
    generators: &[SymplecticVec],
) -> Result<SymplecticElimination, SymplecticError> {
    if generators.is_empty() {
        return Ok(SymplecticElimination {
            n_qubits: 0,
            independent_indices: Vec::new(),
            independent_stabilizers: Vec::new(),
            relations: Vec::new(),
        });
    }

    let n_qubits = generators[0].n_qubits();
    for (idx, g) in generators.iter().enumerate() {
        if g.n_qubits() != n_qubits {
            return Err(SymplecticError::QubitCountMismatch {
                expected: n_qubits,
                got: g.n_qubits(),
            });
        }
        if !g.is_hermitian() {
            return Err(SymplecticError::NonHermitianGenerator {
                index: idx,
                phase: g.phase,
            });
        }
    }

    for i in 0..generators.len() {
        for j in (i + 1)..generators.len() {
            if !generators[i].commutes_with(&generators[j]) {
                return Err(SymplecticError::NonCommutingGenerators {
                    first: i,
                    second: j,
                });
            }
        }
    }

    let mut independent_indices = Vec::new();
    let mut independent_stabilizers: Vec<SymplecticVec> = Vec::new();
    let mut pivots: Vec<(usize, SymplecticVec, SmallVec<[u64; 2]>)> = Vec::new();

    struct PendingRel {
        generator_index: usize,
        independent_index: Option<usize>,
        mask: SmallVec<[u64; 2]>,
        sign_flip: bool,
    }
    let mut pending = Vec::with_capacity(generators.len());

    for (m, gen_m) in generators.iter().enumerate() {
        let mut cur = gen_m.normalize_positive();
        let mut dep_mask: SmallVec<[u64; 2]> = SmallVec::new();

        for (pcol, piv_vec, piv_mask) in &pivots {
            if cur.symplectic_bit(*pcol) {
                cur.xor_symp_in_place(piv_vec);
                xor_mask_into(&mut dep_mask, piv_mask);
            }
        }

        if let Some(pcol) = cur.first_set_symplectic_bit() {
            let r_idx = independent_stabilizers.len();
            independent_indices.push(m);
            independent_stabilizers.push(gen_m.clone());

            set_mask_bit(&mut dep_mask, r_idx);
            pivots.push((pcol, cur, dep_mask));

            let mut self_mask: SmallVec<[u64; 2]> = SmallVec::new();
            set_mask_bit(&mut self_mask, r_idx);
            pending.push(PendingRel {
                generator_index: m,
                independent_index: Some(r_idx),
                mask: self_mask,
                sign_flip: false,
            });
        } else {
            let mut prod = SymplecticVec::identity(n_qubits);
            for (j, stab_j) in independent_stabilizers.iter().enumerate() {
                if mask_has_bit(&dep_mask, j) {
                    prod = prod.mul(stab_j);
                }
            }
            debug_assert_eq!(prod.x_words(), gen_m.x_words());
            debug_assert_eq!(prod.z_words(), gen_m.z_words());
            debug_assert!(prod.is_hermitian());

            let sign_flip = prod.phase != gen_m.phase;
            pending.push(PendingRel {
                generator_index: m,
                independent_index: None,
                mask: dep_mask,
                sign_flip,
            });
        }
    }

    let r = independent_stabilizers.len();
    let mask_words = words_for_bits(r);
    let relations = pending
        .into_iter()
        .map(|mut p| {
            p.mask.resize(mask_words, 0);
            GeneratorRelation {
                generator_index: p.generator_index,
                independent_index: p.independent_index,
                stabilizer_mask: p.mask,
                n_stabilizers: r,
                sign_flip: p.sign_flip,
            }
        })
        .collect();

    Ok(SymplecticElimination {
        n_qubits,
        independent_indices,
        independent_stabilizers,
        relations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use weyl_num::DetRng;

    const ALL_PHASES: [Phase; 4] = [Phase::One, Phase::I, Phase::MinusOne, Phase::MinusI];
    const ALL_AXES_OPT: [Option<PauliAxis>; 4] = [
        None,
        Some(PauliAxis::X),
        Some(PauliAxis::Y),
        Some(PauliAxis::Z),
    ];

    fn random_symplectic(rng: &mut DetRng, n_qubits: usize) -> SymplecticVec {
        let phase = ALL_PHASES[rng.gen_range(4) as usize];
        let mut factors = Vec::new();
        for site in 0..n_qubits {
            if let Some(ax) = ALL_AXES_OPT[rng.gen_range(4) as usize] {
                factors.push((site as u32, ax));
            }
        }
        let (p_f, word) = PauliWord::from_factors(factors);
        debug_assert_eq!(p_f, Phase::One);
        SymplecticVec::from_pauli_word(n_qubits, &word, phase).unwrap()
    }

    #[test]
    fn exhaustive_256_single_qubit_phased_products_match_pauli_word() {
        let mut count = 0usize;
        for &p1 in &ALL_PHASES {
            for &ax1 in &ALL_AXES_OPT {
                let w1 = match ax1 {
                    None => PauliWord::identity(),
                    Some(a) => PauliWord::single(0, a),
                };
                let s1 = SymplecticVec::from_pauli_word(1, &w1, p1).unwrap();
                assert_eq!(s1.to_phased_pauli_word(), (p1, w1.clone()));

                for &p2 in &ALL_PHASES {
                    for &ax2 in &ALL_AXES_OPT {
                        let w2 = match ax2 {
                            None => PauliWord::identity(),
                            Some(a) => PauliWord::single(0, a),
                        };
                        let s2 = SymplecticVec::from_pauli_word(1, &w2, p2).unwrap();

                        let (pw_phase, pw_word) = w1.mul_word(&w2);
                        let expected_phase = p1 * p2 * pw_phase;
                        let prod = s1.mul(&s2);

                        assert_eq!(prod.phase, expected_phase);
                        assert_eq!(prod.to_pauli_word(), pw_word);
                        assert_eq!(prod.to_phased_pauli_word(), (expected_phase, pw_word));
                        assert_eq!(s1.commutes_with(&s2), w1.commutes_with(&w2));
                        assert_eq!(s1.adjoint().phase, p1.conj());
                        count += 1;
                    }
                }
            }
        }
        assert_eq!(count, 256);
    }

    #[test]
    fn random_multi_qubit_parity_across_word_boundaries() {
        let mut rng = DetRng::from_u64(0x5EED_C0DE_1234_5678);
        let sizes = [0usize, 1, 6, 63, 64, 65, 128, 135];
        let mut total_cases = 0usize;

        for &n_qubits in &sizes {
            for _ in 0..80 {
                let s1 = random_symplectic(&mut rng, n_qubits);
                let s2 = random_symplectic(&mut rng, n_qubits);
                let s3 = random_symplectic(&mut rng, n_qubits);

                let (p1, w1) = s1.to_phased_pauli_word();
                let (p2, w2) = s2.to_phased_pauli_word();

                // Roundtrip via from_pauli_word and From<&PauliWord>
                assert_eq!(
                    SymplecticVec::from_pauli_word(n_qubits, &w1, p1).unwrap(),
                    s1
                );
                let inferred = SymplecticVec::from(&w1);
                assert!(inferred.n_qubits() <= n_qubits);
                assert_eq!(inferred.resized(n_qubits).unwrap().with_phase(p1), s1);

                // Multiplication parity vs PauliWord::mul_word
                let (pw_p, pw_w) = w1.mul_word(&w2);
                let expected_phase = p1 * p2 * pw_p;
                let prod = s1.mul(&s2);
                assert_eq!(prod.to_phased_pauli_word(), (expected_phase, pw_w));

                // Commutation & inner product parity
                assert_eq!(s1.commutes_with(&s2), w1.commutes_with(&w2));
                assert_eq!(s1.symplectic_inner(&s2), u8::from(!w1.commutes_with(&w2)));
                assert_eq!(s1.symplectic_inner(&s2), s2.symplectic_inner(&s1));

                // Adjoint & associativity
                assert_eq!(s1.adjoint().to_phased_pauli_word(), (p1.conj(), w1.clone()));
                assert_eq!(s1.mul(&s2).mul(&s3), s1.mul(&s2.mul(&s3)));

                // Trailing-bit invariant check for Eq & Hash
                if n_qubits > 0 {
                    let rem = n_qubits % 64;
                    if rem != 0 {
                        let forbidden = !((1u64 << rem) - 1);
                        assert_eq!(prod.x_words().last().copied().unwrap() & forbidden, 0);
                        assert_eq!(prod.z_words().last().copied().unwrap() & forbidden, 0);
                    }
                }
                total_cases += 1;
            }
        }
        assert!(total_cases >= 500);
    }

    #[test]
    fn f2_gaussian_elimination_edge_cases_and_errors() {
        // Empty input
        let empty = f2_gaussian_elimination(&[]).unwrap();
        assert_eq!(empty.rank(), 0);
        assert_eq!(empty.n_qubits, 0);
        assert!(empty.is_consistent_all_plus_one());

        // 0-qubit identity and -I
        let id0 = SymplecticVec::identity(0);
        let neg_id0 = id0.clone().with_phase(Phase::MinusOne);
        let elim0 = f2_gaussian_elimination(&[id0, neg_id0]).unwrap();
        assert_eq!(elim0.rank(), 0);
        assert!(!elim0.is_consistent_all_plus_one());
        assert!(!elim0.relations[0].sign_flip);
        assert!(elim0.relations[1].sign_flip);

        // N-qubit: -I, duplicates (+G0, -G0), and Y-sign relation (X0 X1)(Z0 Z1) = - Y0 Y1
        let x01 = SymplecticVec::from_pauli_word(
            2,
            &PauliWord::from_factors([(0, PauliAxis::X), (1, PauliAxis::X)]).1,
            Phase::One,
        )
        .unwrap();
        let z01 = SymplecticVec::from_pauli_word(
            2,
            &PauliWord::from_factors([(0, PauliAxis::Z), (1, PauliAxis::Z)]).1,
            Phase::One,
        )
        .unwrap();
        // (X0 X1)(Z0 Z1) = (-i Y0)(-i Y1) = - Y0 Y1, so Y0 Y1 = -(X0 X1)(Z0 Z1) => sign_flip = true!
        let y01 = SymplecticVec::from_pauli_word(
            2,
            &PauliWord::from_factors([(0, PauliAxis::Y), (1, PauliAxis::Y)]).1,
            Phase::One,
        )
        .unwrap();
        let neg_x01 = x01.clone().with_phase(Phase::MinusOne);
        let neg_id2 = SymplecticVec::identity(2).with_phase(Phase::MinusOne);

        let elim =
            f2_gaussian_elimination(&[x01.clone(), z01.clone(), y01.clone(), neg_x01, neg_id2])
                .unwrap();
        assert_eq!(elim.rank(), 2);
        assert_eq!(elim.independent_indices, vec![0, 1]);
        assert!(!elim.is_consistent_all_plus_one());

        // Relation 2 (Y0 Y1): uses S_0 and S_1, sign_flip == true
        assert!(!elim.relations[2].is_independent());
        assert_eq!(
            elim.relations[2].active_stabilizers().collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert!(elim.relations[2].sign_flip);

        // Relation 3 (-X0 X1): uses S_0, sign_flip == true
        assert_eq!(
            elim.relations[3].active_stabilizers().collect::<Vec<_>>(),
            vec![0]
        );
        assert!(elim.relations[3].sign_flip);

        // Relation 4 (-I): empty mask, sign_flip == true
        assert!(elim.relations[4].active_stabilizers().next().is_none());
        assert!(elim.relations[4].sign_flip);

        // Error cases: mismatch, non-Hermitian, non-commuting
        let q3 = SymplecticVec::identity(3);
        assert_eq!(
            f2_gaussian_elimination(&[x01.clone(), q3]).unwrap_err(),
            SymplecticError::QubitCountMismatch {
                expected: 2,
                got: 3
            }
        );

        let non_herm = x01.clone().with_phase(Phase::I);
        assert_eq!(
            f2_gaussian_elimination(&[x01.clone(), non_herm]).unwrap_err(),
            SymplecticError::NonHermitianGenerator {
                index: 1,
                phase: Phase::I
            }
        );

        let x0 = SymplecticVec::single(2, 0, PauliAxis::X).unwrap();
        let z0 = SymplecticVec::single(2, 0, PauliAxis::Z).unwrap();
        assert_eq!(
            f2_gaussian_elimination(&[x0, z0]).unwrap_err(),
            SymplecticError::NonCommutingGenerators {
                first: 0,
                second: 1
            }
        );
    }

    #[test]
    fn f2_gaussian_elimination_multiword_more_than_64_stabilizers() {
        // 72 qubits (e.g. L=12, W=2 scale): 70 independent Z stabilizers + 2 redundant products
        let n = 72usize;
        let mut gens = Vec::with_capacity(72);
        for q in 0..70 {
            let mut g = SymplecticVec::single(n, q, PauliAxis::Z).unwrap();
            if q % 7 == 0 {
                g.phase = Phase::MinusOne;
            }
            gens.push(g);
        }
        // Redundant generator 70: product of stabilizers 0..=69 (exact phase)
        let mut prod_all = SymplecticVec::identity(n);
        for g in &gens[..70] {
            prod_all = prod_all.mul(g);
        }
        gens.push(prod_all.clone());
        // Redundant generator 71: negative product of stabilizers {1, 65, 69}
        let g71 = gens[1]
            .mul(&gens[65])
            .mul(&gens[69])
            .with_phase(Phase::MinusOne);
        gens.push(g71.clone());

        let elim = f2_gaussian_elimination(&gens).unwrap();
        assert_eq!(elim.rank(), 70);
        assert_eq!(elim.logical_qubits(), 2);
        assert!(!elim.is_consistent_all_plus_one());

        // Verify multi-word stabilizer_mask length == 2 (70 bits -> 2 u64 words)
        assert_eq!(elim.relations[70].stabilizer_mask.len(), 2);
        let active70: Vec<usize> = elim.relations[70].active_stabilizers().collect();
        assert_eq!(active70, (0..70).collect::<Vec<_>>());
        assert!(!elim.relations[70].sign_flip);

        let active71: Vec<usize> = elim.relations[71].active_stabilizers().collect();
        assert_eq!(active71, vec![1, 65, 69]);
        assert!(elim.relations[71].sign_flip);

        // Reconstruct every generator from its relation
        for (m, rel) in elim.relations.iter().enumerate() {
            let mut recon = SymplecticVec::identity(n);
            for j in rel.active_stabilizers() {
                recon = recon.mul(&elim.independent_stabilizers[j]);
            }
            if rel.sign_flip {
                recon.phase = recon.phase.neg();
            }
            assert_eq!(recon, gens[m], "reconstruction failed for generator {m}");
        }
    }
}

/// Fault injection for the mutation tests: one wrong entry in the Pauli
/// phase table. Armed per thread and only for the duration of a closure.
pub mod fault {
    use std::cell::Cell;

    thread_local! {
        static WRONG_ZX: Cell<bool> = const { Cell::new(false) };
    }

    pub(super) fn wrong_zx_entry() -> bool {
        WRONG_ZX.with(Cell::get)
    }

    /// Run `f` with the `Z·X` entry of the phase table wrong: the product keeps the sign
    /// of `X·Z`.
    pub fn with_wrong_zx_entry<R>(f: impl FnOnce() -> R) -> R {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                WRONG_ZX.with(|c| c.set(false));
            }
        }
        WRONG_ZX.with(|c| c.set(true));
        let _reset = Reset;
        f()
    }
}
