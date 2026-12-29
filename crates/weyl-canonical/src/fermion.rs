//! Fermion normal forms: Majorana words and CAR normal-ordered words.
//!
//! * **Majorana**: `γ_i γ_j + γ_j γ_i = 2δ_ij`. A word is an ascending list of indices;
//!   products are a merge that counts inversions, so the algebra has a pure-phase
//!   exchange law and implements [`GradedAlgebra`] as well as [`Monomial`].
//! * **CAR**: `{c_i, c_j†} = δ_ij`. A word is `c†_{a₁}⋯c†_{a_k} c_{b₁}⋯c_{b_l}` with both
//!   lists ascending. A product of two words is a sum of words (Wick contractions), so
//!   CAR implements [`Monomial`] only.

use smallvec::SmallVec;

use crate::algebra::{Grade, GradedAlgebra, Phase, WordBuf};
use crate::opalg::{Monomial, OperatorAlgebra, Poly};
use crate::scalar::CRational;

fn sign(odd: bool) -> CRational {
    CRational::from_i64(if odd { -1 } else { 1 })
}

// ---------------------------------------------------------------------------------------
// Majorana
// ---------------------------------------------------------------------------------------

/// A product `γ_{i₁} γ_{i₂} ⋯ γ_{i_k}` with `i₁ < i₂ < ⋯ < i_k`, stored as big-endian
/// `u32` indices so that byte order is word order.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct MajoranaWord {
    bytes: Vec<u8>,
}

impl MajoranaWord {
    pub fn identity() -> Self {
        Self::default()
    }

    pub fn single(index: u32) -> Self {
        Self {
            bytes: index.to_be_bytes().to_vec(),
        }
    }

    /// The normal form of `γ_{i₁} ⋯ γ_{i_k}` for indices in any order, with its sign.
    pub fn from_factors(indices: impl IntoIterator<Item = u32>) -> (Phase, Self) {
        let mut phase = Phase::One;
        let mut word = Self::identity();
        for i in indices {
            let (p, w) = word.mul_word(&Self::single(i));
            phase = phase * p;
            word = w;
        }
        (phase, word)
    }

    pub fn from_canonical_bytes(bytes: Vec<u8>) -> Self {
        debug_assert!(bytes.len().is_multiple_of(4));
        Self { bytes }
    }

    pub fn indices(&self) -> impl Iterator<Item = u32> + '_ {
        self.bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_be_bytes(*c))
    }

    pub fn weight(&self) -> usize {
        self.bytes.len() / 4
    }

    /// `self · rhs = ± word`.
    pub fn mul_word(&self, rhs: &Self) -> (Phase, Self) {
        let a: SmallVec<[u32; 8]> = self.indices().collect();
        let b: SmallVec<[u32; 8]> = rhs.indices().collect();
        let mut out = Vec::with_capacity(self.bytes.len() + rhs.bytes.len());
        let (mut i, mut j) = (0, 0);
        let mut odd = false;
        while i < a.len() || j < b.len() {
            if j == b.len() || (i < a.len() && a[i] < b[j]) {
                out.extend_from_slice(&a[i].to_be_bytes());
                i += 1;
            } else {
                // b[j] moves left past the a[i..] still to its left, all larger than it
                // except an equal one, with which it squares to one.
                let larger = a.len() - i - usize::from(i < a.len() && a[i] == b[j]);
                odd ^= larger % 2 == 1;
                if i < a.len() && a[i] == b[j] {
                    i += 1;
                } else {
                    out.extend_from_slice(&b[j].to_be_bytes());
                }
                j += 1;
            }
        }
        let phase = if odd { Phase::MinusOne } else { Phase::One };
        (phase, Self { bytes: out })
    }

    /// `γ_A γ_B = (−1)^{|A||B| − |A∩B|} γ_B γ_A`.
    pub fn commutes_with(&self, rhs: &Self) -> bool {
        let a: SmallVec<[u32; 8]> = self.indices().collect();
        let common = rhs.indices().filter(|i| a.binary_search(i).is_ok()).count();
        (self.weight() * rhs.weight() - common).is_multiple_of(2)
    }

    /// Reversing `k` anticommuting factors gives `(−1)^{k(k−1)/2}`.
    pub fn adjoint_word(&self) -> (Phase, Self) {
        let k = self.weight();
        let odd = (k * k.saturating_sub(1) / 2) % 2 == 1;
        (if odd { Phase::MinusOne } else { Phase::One }, self.clone())
    }
}

impl AsRef<[u8]> for MajoranaWord {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

/// The Majorana (Clifford) algebra as a [`GradedAlgebra`]; its phases are `±1`.
#[derive(Debug, Copy, Clone, Default)]
pub struct MajoranaAlgebra;

impl GradedAlgebra for MajoranaAlgebra {
    type Word = MajoranaWord;
    type Phase = Phase;

    fn grade(w: &Self::Word) -> Grade {
        if w.weight().is_multiple_of(2) {
            Grade::Even
        } else {
            Grade::Odd
        }
    }

    fn mul(a: &Self::Word, b: &Self::Word, out: &mut WordBuf) -> Self::Phase {
        let (phase, word) = a.mul_word(b);
        out.clear();
        out.push_bytes(word.as_ref());
        phase
    }

    fn commutes(a: &Self::Word, b: &Self::Word) -> bool {
        a.commutes_with(b)
    }

    fn adjoint(w: &Self::Word, out: &mut WordBuf) -> Self::Phase {
        let (phase, word) = w.adjoint_word();
        out.clear();
        out.push_bytes(word.as_ref());
        phase
    }
}

impl Monomial for MajoranaWord {
    fn identity() -> Self {
        Self::default()
    }

    fn mul_into(&self, rhs: &Self, out: &mut Vec<(Self, CRational)>) {
        let (phase, word) = self.mul_word(rhs);
        out.push((word, CRational::from_phase(phase)));
    }

    fn adjoint_into(&self, out: &mut Vec<(Self, CRational)>) {
        let (phase, word) = self.adjoint_word();
        out.push((word, CRational::from_phase(phase)));
    }

    fn grade(&self) -> Grade {
        MajoranaAlgebra::grade(self)
    }

    fn support(&self) -> Vec<u32> {
        self.indices().collect()
    }
}

/// Polynomials in Majorana operators.
pub type MajoranaPoly = Poly<MajoranaWord>;

// ---------------------------------------------------------------------------------------
// CAR
// ---------------------------------------------------------------------------------------

/// The normal-ordered word `c†_{a₁}⋯c†_{a_k} c_{b₁}⋯c_{b_l}`, `a` and `b` ascending.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct FermiWord {
    cre: SmallVec<[u32; 4]>,
    ann: SmallVec<[u32; 4]>,
}

impl FermiWord {
    /// `c†_mode`.
    pub fn create(mode: u32) -> Self {
        Self {
            cre: SmallVec::from_slice(&[mode]),
            ann: SmallVec::new(),
        }
    }

    /// `c_mode`.
    pub fn annihilate(mode: u32) -> Self {
        Self {
            cre: SmallVec::new(),
            ann: SmallVec::from_slice(&[mode]),
        }
    }

    pub fn creators(&self) -> &[u32] {
        &self.cre
    }

    pub fn annihilators(&self) -> &[u32] {
        &self.ann
    }

    /// Change of a U(1) charge that assigns `charge(mode)` to each mode, accumulated in `i128`.
    pub fn charge_change_i128(&self, charge: impl Fn(u32) -> i64) -> i128 {
        self.cre
            .iter()
            .map(|m| i128::from(charge(*m)))
            .sum::<i128>()
            - self
                .ann
                .iter()
                .map(|m| i128::from(charge(*m)))
                .sum::<i128>()
    }

    /// Change of a U(1) charge that assigns `charge(mode)` to each mode.
    pub fn charge_change(&self, charge: impl Fn(u32) -> i64) -> i64 {
        i64::try_from(self.charge_change_i128(charge)).expect("fermion charge change overflow")
    }

    /// `self · c_mode`, or `None` if it vanishes.
    fn mul_annihilate(&self, mode: u32) -> Option<(Self, bool)> {
        let pos = match self.ann.binary_search(&mode) {
            Ok(_) => return None,
            Err(pos) => pos,
        };
        let mut word = self.clone();
        word.ann.insert(pos, mode);
        Some((word, (self.ann.len() - pos) % 2 == 1))
    }

    /// `self · c†_mode` as up to two `(word, is_negative)` terms: the reordered word and
    /// the contraction with an equal annihilator.
    fn mul_create(&self, mode: u32, out: &mut SmallVec<[(Self, bool); 2]>) {
        let l = self.ann.len();
        if let Err(pos) = self.cre.binary_search(&mode) {
            let mut word = self.clone();
            word.cre.insert(pos, mode);
            out.push((word, (l + self.cre.len() - pos) % 2 == 1));
        }
        if let Ok(p) = self.ann.binary_search(&mode) {
            let mut word = self.clone();
            word.ann.remove(p);
            out.push((word, (l - 1 - p) % 2 == 1));
        }
    }
}

impl Monomial for FermiWord {
    fn known_commuting(&self, rhs: &Self) -> bool {
        (self.grade() == Grade::Even || rhs.grade() == Grade::Even)
            && self.ann.iter().all(|i| !rhs.cre.contains(i))
            && rhs.ann.iter().all(|i| !self.cre.contains(i))
    }
    fn identity() -> Self {
        Self::default()
    }

    fn mul_into(&self, rhs: &Self, out: &mut Vec<(Self, CRational)>) {
        // Multiply by the elementary factors of `rhs` one at a time from the left end.
        let mut current: Vec<(Self, bool)> = vec![(self.clone(), false)];
        let mut next: Vec<(Self, bool)> = Vec::new();
        let mut pieces: SmallVec<[(Self, bool); 2]> = SmallVec::new();
        for &mode in &rhs.cre {
            next.clear();
            for (word, neg) in &current {
                pieces.clear();
                word.mul_create(mode, &mut pieces);
                next.extend(pieces.drain(..).map(|(w, s)| (w, s ^ neg)));
            }
            std::mem::swap(&mut current, &mut next);
        }
        for &mode in &rhs.ann {
            next.clear();
            for (word, neg) in &current {
                if let Some((w, s)) = word.mul_annihilate(mode) {
                    next.push((w, s ^ neg));
                }
            }
            std::mem::swap(&mut current, &mut next);
        }
        out.extend(current.into_iter().map(|(w, neg)| (w, sign(neg))));
    }

    fn adjoint_into(&self, out: &mut Vec<(Self, CRational)>) {
        // (c†_A c_B)† = c†_{B reversed} c_{A reversed}; each reversal of k factors costs
        // (−1)^{k(k−1)/2}.
        let rev = |k: usize| (k * k.saturating_sub(1) / 2) % 2 == 1;
        let word = Self {
            cre: self.ann.clone(),
            ann: self.cre.clone(),
        };
        out.push((word, sign(rev(self.cre.len()) ^ rev(self.ann.len()))));
    }

    fn grade(&self) -> Grade {
        if (self.cre.len() + self.ann.len()).is_multiple_of(2) {
            Grade::Even
        } else {
            Grade::Odd
        }
    }

    fn support(&self) -> Vec<u32> {
        let mut out: Vec<u32> = self.cre.iter().chain(&self.ann).copied().collect();
        out.sort_unstable();
        out.dedup();
        out
    }
}

/// Polynomials in fermion creation and annihilation operators, normal-ordered.
pub type FermiPoly = Poly<FermiWord>;

impl Poly<FermiWord> {
    /// `c†_mode`.
    pub fn create(mode: u32) -> Self {
        Self::monomial(FermiWord::create(mode), CRational::one())
    }

    /// `c_mode`.
    pub fn annihilate(mode: u32) -> Self {
        Self::monomial(FermiWord::annihilate(mode), CRational::one())
    }

    /// `n_mode = c†_mode c_mode`.
    pub fn number(mode: u32) -> Self {
        Self::create(mode).mul(&Self::annihilate(mode))
    }

    /// `c†_to c_from`.
    pub fn hop(to: u32, from: u32) -> Self {
        Self::create(to).mul(&Self::annihilate(from))
    }
}

/// `Π c†_create Π c_annihilate |state⟩ = ± |image⟩` in the occupation basis with
/// `|n⟩ = Π_{m ascending} (c†_m)^{n_m} |0⟩`: the image and whether the sign is minus, or
/// `None` if the word annihilates the state. Modes must be below 64.
pub fn fock_action(create: &[u32], annihilate: &[u32], state: u64) -> Option<(u64, bool)> {
    let mut s = state;
    let mut negative = false;
    // Rightmost factor acts first.
    for &m in annihilate.iter().rev() {
        if s >> m & 1 == 0 {
            return None;
        }
        negative ^= (s & ((1u64 << m) - 1)).count_ones() % 2 == 1;
        s &= !(1u64 << m);
    }
    for &m in create.iter().rev() {
        if s >> m & 1 == 1 {
            return None;
        }
        negative ^= (s & ((1u64 << m) - 1)).count_ones() % 2 == 1;
        s |= 1u64 << m;
    }
    Some((s, negative))
}

impl<C: crate::Coefficient> Poly<FermiWord, C> {
    /// Whether every term changes the charge `Σ charge(mode) n_mode` by zero, i.e. the
    /// operator commutes with that charge.
    pub fn conserves(&self, charge: impl Fn(u32) -> i64) -> bool {
        self.terms()
            .all(|(w, _)| w.charge_change_i128(&charge) == 0)
    }

    /// Action on the occupation-number basis state `state` (bit `m` set = mode `m`
    /// occupied, with `|n⟩ = Π_{m ascending} (c†_m)^{n_m} |0⟩`): the image as
    /// `(state, amplitude)` pairs, unmerged.
    ///
    /// # Panics
    /// If a mode is 64 or more, which a `u64` state cannot hold.
    pub fn apply(&self, state: u64) -> Vec<(u64, C)> {
        let mut out = Vec::new();
        for (word, coeff) in self.terms() {
            assert!(
                word.annihilators()
                    .iter()
                    .chain(word.creators())
                    .all(|&m| m < 64),
                "a u64 occupation state holds modes 0..64 only"
            );
            let Some((s, neg)) = fock_action(word.creators(), word.annihilators(), state) else {
                continue;
            };
            out.push((s, if neg { coeff.negated() } else { coeff.clone() }));
        }
        out
    }
}

impl Poly<FermiWord> {
    /// The `2ⁿ × 2ⁿ` matrix on the Fock space of modes `0..n_modes`, `m[row][col]`.
    pub fn fock_matrix(&self, n_modes: u32) -> Vec<Vec<CRational>> {
        assert!(
            n_modes <= 16,
            "a dense Fock matrix on {n_modes} modes is too large"
        );
        assert!(
            self.terms().all(|(w, _)| w
                .annihilators()
                .iter()
                .chain(w.creators())
                .all(|&m| m < n_modes)),
            "the operator acts on a mode outside 0..{n_modes}"
        );
        let dim = 1usize << n_modes;
        let mut m = vec![vec![CRational::zero(); dim]; dim];
        for col in 0..dim {
            for (row, amp) in self.apply(col as u64) {
                let slot = &mut m[row as usize];
                slot[col] = &slot[col] + &amp;
            }
        }
        m
    }

    /// The polynomial of a Majorana polynomial under `γ_{2j} = c_j + c†_j`,
    /// `γ_{2j+1} = −i (c_j − c†_j)`.
    pub fn from_majorana(poly: &MajoranaPoly) -> Self {
        let gamma = |index: u32| -> Self {
            let (c, cd) = (Self::annihilate(index / 2), Self::create(index / 2));
            if index.is_multiple_of(2) {
                c.add(&cd)
            } else {
                c.sub(&cd).scale(&-CRational::i())
            }
        };
        let mut out = Self::zero();
        for (word, coeff) in poly.terms() {
            let mut term = Self::scalar(coeff.clone());
            for index in word.indices() {
                term = term.mul(&gamma(index));
            }
            out = out.add(&term);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use weyl_num::DetRng;

    use super::*;

    type Mat = Vec<Vec<CRational>>;

    fn matmul(a: &Mat, b: &Mat) -> Mat {
        let n = a.len();
        let mut out = vec![vec![CRational::zero(); n]; n];
        for r in 0..n {
            for k in 0..n {
                if a[r][k].is_zero() {
                    continue;
                }
                for c in 0..n {
                    if !b[k][c].is_zero() {
                        out[r][c] = &out[r][c] + &(&a[r][k] * &b[k][c]);
                    }
                }
            }
        }
        out
    }

    fn dagger(a: &Mat) -> Mat {
        let n = a.len();
        (0..n)
            .map(|r| (0..n).map(|c| a[c][r].conj()).collect())
            .collect()
    }

    /// Jordan–Wigner matrix of `c_m` (or `c†_m`), written out independently of `apply`.
    fn jw(n: u32, m: u32, create: bool) -> Mat {
        let dim = 1usize << n;
        let mut out = vec![vec![CRational::zero(); dim]; dim];
        for (row, out_row) in out.iter_mut().enumerate() {
            let col = row ^ (1 << m);
            let occupied = col >> m & 1 == 1;
            if occupied == create {
                continue;
            }
            let below = (col & ((1 << m) - 1)).count_ones();
            out_row[col] = CRational::from_i64(if below % 2 == 1 { -1 } else { 1 });
        }
        out
    }

    fn random_poly(rng: &mut DetRng, n: u32) -> (FermiPoly, Mat) {
        let dim = 1usize << n;
        let mut poly = FermiPoly::zero();
        let mut mat = vec![vec![CRational::zero(); dim]; dim];
        for _ in 0..1 + rng.gen_range(3) {
            let coeff = CRational::new(
                weyl_num::Rational::from_i64(rng.gen_range(7) as i64 - 3),
                weyl_num::Rational::from_i64(rng.gen_range(5) as i64 - 2),
            );
            let mut term = FermiPoly::scalar(coeff.clone());
            let mut term_mat: Mat = (0..dim)
                .map(|r| {
                    (0..dim)
                        .map(|c| {
                            if r == c {
                                coeff.clone()
                            } else {
                                CRational::zero()
                            }
                        })
                        .collect()
                })
                .collect();
            for _ in 0..rng.gen_range(5) {
                let m = rng.gen_range(u64::from(n)) as u32;
                let create = rng.gen_range(2) == 1;
                let factor = if create {
                    FermiPoly::create(m)
                } else {
                    FermiPoly::annihilate(m)
                };
                term = term.mul(&factor);
                term_mat = matmul(&term_mat, &jw(n, m, create));
            }
            poly = poly.add(&term);
            for r in 0..dim {
                for c in 0..dim {
                    mat[r][c] = &mat[r][c] + &term_mat[r][c];
                }
            }
        }
        (poly, mat)
    }

    #[test]
    fn car_relations_hold_in_normal_form() {
        let (c0, c1) = (FermiPoly::annihilate(0), FermiPoly::annihilate(1));
        let (d0, d1) = (FermiPoly::create(0), FermiPoly::create(1));
        assert_eq!(c0.anticommutator(&d0), FermiPoly::identity());
        assert!(c0.anticommutator(&d1).is_zero());
        assert!(c0.anticommutator(&c1).is_zero());
        assert!(d0.anticommutator(&d1).is_zero());
        assert!(c0.mul(&c0).is_zero());
        // [n_0, c†_0] = c†_0: the overlap is decided by the normal form.
        assert_eq!(FermiPoly::number(0).commutator(&d0), d0);
        // n² = n.
        assert_eq!(FermiPoly::number(1).pow(2), FermiPoly::number(1));
        // Hopping is Hermitian only with its conjugate.
        let hop = FermiPoly::hop(0, 1);
        assert!(!hop.is_hermitian());
        assert!(hop.add(&hop.adjoint()).is_hermitian());
        assert!(hop.sub(&hop.adjoint()).is_anti_hermitian());
        assert_eq!(hop.grade(), Some(Grade::Even));
        assert_eq!(c0.add(&FermiPoly::number(0)).grade(), None);
    }

    #[test]
    fn random_car_products_and_adjoints_match_jordan_wigner_matrices() {
        let mut rng = DetRng::from_u64(0xFE2_3105);
        for case in 0..160u64 {
            let n = 1 + (case % 4) as u32;
            let (a, ma) = random_poly(&mut rng, n);
            let (b, mb) = random_poly(&mut rng, n);
            assert_eq!(a.fock_matrix(n), ma, "normal form, case {case}");
            assert_eq!(
                a.mul(&b).fock_matrix(n),
                matmul(&ma, &mb),
                "product, case {case}"
            );
            assert_eq!(
                a.adjoint().fock_matrix(n),
                dagger(&ma),
                "adjoint, case {case}"
            );
            // Equal operators are equal normal forms.
            assert_eq!(
                a.mul(&b).adjoint(),
                b.adjoint().mul(&a.adjoint()),
                "anti-involution, case {case}"
            );
        }
    }

    #[test]
    fn majorana_words_match_the_car_realization() {
        let mut rng = DetRng::from_u64(0x3A70_2A4A);
        for case in 0..200u64 {
            let draw = |rng: &mut DetRng| {
                let k = rng.gen_range(6);
                MajoranaWord::from_factors((0..k).map(|_| rng.gen_range(6) as u32))
            };
            let (pa, a) = draw(&mut rng);
            let (pb, b) = draw(&mut rng);
            let (pab, ab) = a.mul_word(&b);
            let to_car = |phase: Phase, w: &MajoranaWord| {
                FermiPoly::from_majorana(&MajoranaPoly::monomial(
                    w.clone(),
                    CRational::from_phase(phase),
                ))
            };
            let (fa, fb) = (to_car(pa, &a), to_car(pb, &b));
            assert_eq!(
                fa.mul(&fb),
                to_car(pa * pb * pab, &ab),
                "product, case {case}"
            );
            assert_eq!(
                a.commutes_with(&b),
                fa.commutes_with(&fb),
                "commutes, case {case}"
            );
            let (padj, adj) = a.adjoint_word();
            assert_eq!(
                fa.adjoint(),
                to_car(pa * padj, &adj),
                "adjoint, case {case}"
            );
            let mut buf = WordBuf::new();
            assert_eq!(MajoranaAlgebra::mul(&a, &b, &mut buf), pab);
            assert_eq!(buf.as_slice(), ab.as_ref());
        }
        // γ² = 1, distinct γ anticommute, and the byte order is the index order.
        let g = |i| MajoranaWord::single(i);
        assert_eq!(g(3).mul_word(&g(3)), (Phase::One, MajoranaWord::identity()));
        assert_eq!(g(2).mul_word(&g(1)).0, Phase::MinusOne);
        assert!(g(1) < g(256));
    }
}
