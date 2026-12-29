//! Operator polynomials in normal form, generic over the monomial algebra.
//!
//! [`GradedAlgebra`](crate::GradedAlgebra) covers the algebras in which a product of two
//! monomials is again one monomial up to a phase (Pauli, Majorana). CAR and CCR are not
//! of that kind: `c c† = 1 − c† c` has two terms. [`Monomial`] therefore lets a product
//! be a short sum, and [`Poly`] is the resulting algebra of finite sums with coefficients
//! in a [`Coefficient`] field, `ℚ(i)` unless said otherwise. Equal operators are equal values, so vanishing commutators and Hermiticity
//! are decided exactly by comparison.
//!
//! [`OperatorAlgebra`] is the interface the type rules and the series expansions are
//! written against; besides every [`Poly`] it is implemented by the group-algebra
//! operators of `Qudit<G>` in `weyl-topo`.

use std::collections::BTreeMap;
use std::fmt;

use crate::algebra::Grade;
use crate::scalar::CRational;

/// A normal-ordered basis monomial of an operator algebra.
pub trait Monomial: Clone + Ord + Send + Sync {
    /// The identity operator.
    fn identity() -> Self;

    /// `self · rhs` in normal form, appended to `out` as `(monomial, coefficient)` terms.
    /// Terms may repeat; the caller collects them.
    fn mul_into(&self, rhs: &Self, out: &mut Vec<(Self, CRational)>);

    /// `self†` in normal form, appended to `out` as `(monomial, coefficient)` terms. Most
    /// algebras give one term; one whose phases are not in `ℚ(i)` (ℤ_N parafermions)
    /// expands the conjugate phase in its basis.
    fn adjoint_into(&self, out: &mut Vec<(Self, CRational)>);

    /// ℤ₂ parity of the monomial (fermion parity; `Even` for bosonic algebras). Every term
    /// of a product has the product of the parities.
    fn grade(&self) -> Grade;

    /// The local modes or sites the monomial acts on, ascending.
    fn support(&self) -> Vec<u32>;

    fn known_commuting(&self, rhs: &Self) -> bool {
        self == rhs
    }
}

/// Exact operator algebra: a ring with an adjoint in which equality is decidable.
pub trait OperatorAlgebra: Clone + PartialEq {
    type Scalar: Clone;

    /// The zero operator of the same algebra as `self`.
    fn zero_like(&self) -> Self;
    /// The identity operator of the same algebra as `self`.
    fn identity_like(&self) -> Self;
    fn is_zero(&self) -> bool;
    fn add(&self, rhs: &Self) -> Self;
    fn neg(&self) -> Self;
    fn scale(&self, by: &Self::Scalar) -> Self;
    fn mul(&self, rhs: &Self) -> Self;
    fn adjoint(&self) -> Self;
    /// Number of normal-form terms (a size measure for budgets and telemetry).
    fn n_terms(&self) -> usize;

    fn sub(&self, rhs: &Self) -> Self {
        self.add(&rhs.neg())
    }

    fn commutator(&self, rhs: &Self) -> Self {
        self.mul(rhs).sub(&rhs.mul(self))
    }

    fn anticommutator(&self, rhs: &Self) -> Self {
        self.mul(rhs).add(&rhs.mul(self))
    }

    fn commutes_with(&self, rhs: &Self) -> bool {
        self.commutator(rhs).is_zero()
    }

    fn is_hermitian(&self) -> bool {
        self.adjoint() == *self
    }

    fn is_anti_hermitian(&self) -> bool {
        self.adjoint() == self.neg()
    }

    /// `P† = P = P²`.
    fn is_projector(&self) -> bool {
        self.is_hermitian() && self.mul(self) == *self
    }

    /// `U U† = U† U = 1`.
    fn is_unitary(&self) -> bool {
        let adj = self.adjoint();
        let one = self.identity_like();
        self.mul(&adj) == one && adj.mul(self) == one
    }
}

/// A field of coefficients containing `ℚ(i)`, with a conjugation, in which equality is
/// decidable. [`CRational`] is the numbers; [`SymRatFunc`](crate::SymRatFunc) the rational
/// functions of symbolic energy scales.
pub trait Coefficient: Clone + PartialEq + Eq + fmt::Debug + Send + Sync {
    fn zero() -> Self;
    fn from_scalar(c: CRational) -> Self;
    /// The number this is, or `None` if it depends on a parameter.
    fn as_scalar(&self) -> Option<CRational>;
    fn is_zero(&self) -> bool;
    fn plus(&self, rhs: &Self) -> Self;
    fn times(&self, rhs: &Self) -> Self;
    fn times_scalar(&self, by: &CRational) -> Self;
    fn negated(&self) -> Self;
    fn conjugate(&self) -> Self;
    /// `self / by`, or `None` where `by` is zero or the quotient cannot be represented.
    fn checked_div(&self, by: &Self) -> Option<Self>;
    /// The scalar multiplying `by` to give `self`, if unique.
    fn scalar_ratio(&self, by: &Self) -> Option<CRational> {
        self.checked_div(by)?.as_scalar()
    }
    /// `op = Σ_i s_i P_i` with numeric operators `P_i` and distinct parameter monomials
    /// `s_i`; the number field has the one monomial `1`.
    fn split<W: Monomial>(op: &Poly<W, Self>) -> Vec<(Self, Poly<W>)>;
    /// Readable text, the parameters named by `params`.
    fn render<N: AsRef<str>>(&self, params: &[N]) -> String;
    /// Linear denominator factors that must stay nonzero for this coefficient to be defined.
    fn denominator_forms(&self) -> Vec<crate::LinearForm> {
        Vec::new()
    }

    fn one() -> Self {
        Self::from_scalar(CRational::one())
    }
}

impl Coefficient for CRational {
    fn zero() -> Self {
        Self::zero()
    }
    fn from_scalar(c: CRational) -> Self {
        c
    }
    fn as_scalar(&self) -> Option<CRational> {
        Some(self.clone())
    }
    fn is_zero(&self) -> bool {
        self.is_zero()
    }
    fn plus(&self, rhs: &Self) -> Self {
        self + rhs
    }
    fn times(&self, rhs: &Self) -> Self {
        self * rhs
    }
    fn times_scalar(&self, by: &CRational) -> Self {
        self * by
    }
    fn negated(&self) -> Self {
        -self
    }
    fn conjugate(&self) -> Self {
        self.conj()
    }
    fn checked_div(&self, by: &Self) -> Option<Self> {
        Some(self * &by.inv()?)
    }
    fn split<W: Monomial>(op: &Poly<W>) -> Vec<(Self, Poly<W>)> {
        if op.is_zero() {
            Vec::new()
        } else {
            vec![(Self::one(), op.clone())]
        }
    }
    fn render<N: AsRef<str>>(&self, _: &[N]) -> String {
        self.to_string()
    }
}

/// A finite sum of monomials with coefficients in `C`; zero coefficients are not stored.
#[derive(Clone, PartialEq, Eq)]
pub struct Poly<W: Monomial, C: Coefficient = CRational> {
    terms: BTreeMap<W, C>,
}

impl<W: Monomial, C: Coefficient> Default for Poly<W, C> {
    fn default() -> Self {
        Self::zero()
    }
}

impl<W: Monomial, C: Coefficient> Poly<W, C> {
    pub fn zero() -> Self {
        Self {
            terms: BTreeMap::new(),
        }
    }

    pub fn identity() -> Self {
        Self::monomial(W::identity(), C::one())
    }

    pub fn scalar(value: C) -> Self {
        Self::monomial(W::identity(), value)
    }

    pub fn monomial(word: W, coeff: C) -> Self {
        let mut out = Self::zero();
        out.add_term(word, &coeff);
        out
    }

    pub fn from_terms(terms: impl IntoIterator<Item = (W, C)>) -> Self {
        let mut out = Self::zero();
        for (w, c) in terms {
            out.add_term(w, &c);
        }
        out
    }

    /// Add `coeff · word`, dropping the entry if it cancels.
    pub fn add_term(&mut self, word: W, coeff: &C) {
        if coeff.is_zero() {
            return;
        }
        self.add_nonzero_term(word, coeff.clone());
    }

    fn add_nonzero_term(&mut self, word: W, coeff: C) {
        match self.terms.entry(word) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(coeff);
            }
            std::collections::btree_map::Entry::Occupied(mut slot) => {
                let sum = slot.get().plus(&coeff);
                if sum.is_zero() {
                    slot.remove();
                } else {
                    *slot.get_mut() = sum;
                }
            }
        }
    }

    pub fn terms(&self) -> impl Iterator<Item = (&W, &C)> {
        self.terms.iter()
    }

    pub fn coeff(&self, word: &W) -> C {
        self.terms.get(word).cloned().unwrap_or_else(C::zero)
    }

    /// `by · self` for a number `by`.
    pub fn rescale(&self, by: &CRational) -> Self {
        if by.is_zero() {
            return Self::zero();
        }
        Self {
            terms: self
                .terms
                .iter()
                .map(|(w, c)| (w.clone(), c.times_scalar(by)))
                .collect(),
        }
    }

    /// The coefficient of the identity.
    pub fn constant(&self) -> C {
        self.coeff(&W::identity())
    }

    /// The parity shared by all terms, or `None` if the polynomial mixes parities. The
    /// zero polynomial is even.
    pub fn grade(&self) -> Option<Grade> {
        let mut grades = self.terms.keys().map(Monomial::grade);
        let first = grades.next().unwrap_or(Grade::Even);
        grades.all(|g| g == first).then_some(first)
    }

    /// The union of the supports of all terms, ascending.
    pub fn support(&self) -> Vec<u32> {
        let mut out: Vec<u32> = self.terms.keys().flat_map(Monomial::support).collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    pub fn pow(&self, mut exp: u32) -> Self {
        let mut out = Self::identity();
        if exp == 0 {
            return out;
        }
        let mut base = self.clone();
        while exp > 0 {
            if exp & 1 == 1 {
                out = OperatorAlgebra::mul(&out, &base);
            }
            exp >>= 1;
            if exp > 0 {
                base = OperatorAlgebra::mul(&base, &base);
            }
        }
        out
    }
}

impl<W: Monomial, C: Coefficient> std::ops::AddAssign<&Self> for Poly<W, C> {
    fn add_assign(&mut self, rhs: &Self) {
        for (w, c) in &rhs.terms {
            self.add_term(w.clone(), c);
        }
    }
}

impl<W: Monomial, C: Coefficient> std::ops::AddAssign for Poly<W, C> {
    fn add_assign(&mut self, rhs: Self) {
        for (w, c) in rhs.terms {
            if !c.is_zero() {
                self.add_nonzero_term(w, c);
            }
        }
    }
}

impl<W: Monomial, C: Coefficient> OperatorAlgebra for Poly<W, C> {
    type Scalar = C;

    fn zero_like(&self) -> Self {
        Self::zero()
    }

    fn identity_like(&self) -> Self {
        Self::identity()
    }

    fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    fn add(&self, rhs: &Self) -> Self {
        let mut out = self.clone();
        out += rhs;
        out
    }

    fn neg(&self) -> Self {
        Self {
            terms: self
                .terms
                .iter()
                .map(|(w, c)| (w.clone(), c.negated()))
                .collect(),
        }
    }

    fn scale(&self, by: &C) -> Self {
        if by.is_zero() {
            return Self::zero();
        }
        Self {
            terms: self
                .terms
                .iter()
                .map(|(w, c)| (w.clone(), c.times(by)))
                .collect(),
        }
    }

    fn mul(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        let mut scratch = Vec::new();
        for (wa, ca) in &self.terms {
            for (wb, cb) in &rhs.terms {
                scratch.clear();
                wa.mul_into(wb, &mut scratch);
                let c = ca.times(cb);
                for (w, k) in scratch.drain(..) {
                    out.add_term(w, &c.times_scalar(&k));
                }
            }
        }
        out
    }

    fn commutator(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        let mut terms = Vec::new();
        for (a, ca) in &self.terms {
            for (b, cb) in &rhs.terms {
                if a.known_commuting(b) {
                    continue;
                }
                a.mul_into(b, &mut terms);
                let forward = terms.len();
                b.mul_into(a, &mut terms);
                if terms.is_empty() {
                    continue;
                }
                let scale = ca.times(cb);
                for (i, (word, factor)) in terms.drain(..).enumerate() {
                    let c = scale.times_scalar(&factor);
                    let c = if i < forward { c } else { c.negated() };
                    out.add_term(word, &c);
                }
            }
        }
        out
    }

    fn adjoint(&self) -> Self {
        let mut out = Self::zero();
        let mut scratch = Vec::new();
        for (w, c) in &self.terms {
            w.adjoint_into(&mut scratch);
            let c = c.conjugate();
            for (adj, k) in scratch.drain(..) {
                out.add_term(adj, &c.times_scalar(&k));
            }
        }
        out
    }

    fn n_terms(&self) -> usize {
        self.terms.len()
    }
}

impl<W: Monomial> Poly<W> {
    /// `by · self` over the field of `by`.
    pub fn times_coefficient<C: Coefficient>(&self, by: &C) -> Poly<W, C> {
        Poly::from_terms(self.terms().map(|(w, c)| (w.clone(), by.times_scalar(c))))
    }

    /// The same operator over a larger field.
    pub fn over<C: Coefficient>(&self) -> Poly<W, C> {
        Poly::from_terms(
            self.terms()
                .map(|(w, c)| (w.clone(), C::from_scalar(c.clone()))),
        )
    }
}

impl<W: Monomial + fmt::Debug, C: Coefficient> fmt::Debug for Poly<W, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.terms.is_empty() {
            return write!(f, "0");
        }
        for (k, (w, c)) in self.terms.iter().enumerate() {
            if k > 0 {
                write!(f, " + ")?;
            }
            write!(f, "{}·{w:?}", c.render::<&str>(&[]))?;
        }
        Ok(())
    }
}

/// Graded tensor product of two monomial algebras: the factors act on
/// different degrees of freedom, and odd elements of the two factors anticommute
/// (Koszul sign), so `(a₁ ⊗ b₁)(a₂ ⊗ b₂) = (−1)^{|b₁||a₂|} a₁a₂ ⊗ b₁b₂`.
///
/// `Tensor<PauliWord, FermiWord>` is the algebra of a Kondo lattice; two fermion species
/// kept in separate factors anticommute as they must.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Tensor<A, B>(pub A, pub B);

impl<A: Monomial, B: Monomial> Tensor<A, B> {
    fn collect_product(
        mut left: Vec<(A, CRational)>,
        mut right: Vec<(B, CRational)>,
        odd: bool,
        out: &mut Vec<(Self, CRational)>,
    ) {
        if left.len() == 1 && right.len() == 1 {
            let (a, ca) = left.pop().expect("one term");
            let (b, cb) = right.pop().expect("one term");
            let c = &ca * &cb;
            out.push((Self(a, b), if odd { -c } else { c }));
            return;
        }
        for (a, ca) in &left {
            for (b, cb) in &right {
                let c = ca * cb;
                out.push((Self(a.clone(), b.clone()), if odd { -c } else { c }));
            }
        }
    }
}

impl<A: Monomial, B: Monomial> Monomial for Tensor<A, B> {
    fn identity() -> Self {
        Self(A::identity(), B::identity())
    }

    fn known_commuting(&self, rhs: &Self) -> bool {
        self.0.known_commuting(&rhs.0)
            && self.1.known_commuting(&rhs.1)
            && (self.1.grade() == Grade::Odd && rhs.0.grade() == Grade::Odd)
                == (rhs.1.grade() == Grade::Odd && self.0.grade() == Grade::Odd)
    }

    fn mul_into(&self, rhs: &Self, out: &mut Vec<(Self, CRational)>) {
        let odd = self.1.grade() == Grade::Odd && rhs.0.grade() == Grade::Odd;
        let mut left = Vec::new();
        let mut right = Vec::new();
        self.0.mul_into(&rhs.0, &mut left);
        self.1.mul_into(&rhs.1, &mut right);
        Self::collect_product(left, right, odd, out);
    }

    fn adjoint_into(&self, out: &mut Vec<(Self, CRational)>) {
        // (a ⊗ b)† = b† a† = (−1)^{|a||b|} a† ⊗ b†.
        let (mut left, mut right) = (Vec::new(), Vec::new());
        self.0.adjoint_into(&mut left);
        self.1.adjoint_into(&mut right);
        let odd = self.0.grade() == Grade::Odd && self.1.grade() == Grade::Odd;
        Self::collect_product(left, right, odd, out);
    }

    fn grade(&self) -> Grade {
        self.0.grade().combine(self.1.grade())
    }

    /// Supports of the two factors are numbered independently; the second factor's
    /// modes are reported after the first's with the top bit set.
    fn support(&self) -> Vec<u32> {
        let mut out = self.0.support();
        out.extend(self.1.support().into_iter().map(|m| m | (1 << 31)));
        out
    }
}

/// A monomial in commuting real indeterminates, `Π_v x_v^{p_v}`.
///
/// `Poly<Tensor<ParamWord, W>>` is the algebra over `W` with coefficients in
/// `ℚ(i)[x₁, x₂, …]`: operator polynomials whose couplings are symbolic real
/// parameters, compared exactly.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct ParamWord {
    /// `(variable, power)` with variables ascending and powers positive.
    powers: Vec<(u32, u16)>,
}

impl ParamWord {
    pub fn var(variable: u32) -> Self {
        Self {
            powers: vec![(variable, 1)],
        }
    }

    pub fn powers(&self) -> &[(u32, u16)] {
        &self.powers
    }

    /// The factors whose variable satisfies `keep`, and the others.
    pub fn partition(&self, keep: impl Fn(u32) -> bool) -> (Self, Self) {
        let (kept, rest) = self.powers.iter().partition(|(v, _)| keep(*v));
        (Self { powers: kept }, Self { powers: rest })
    }
}

impl Monomial for ParamWord {
    fn identity() -> Self {
        Self::default()
    }

    fn mul_into(&self, rhs: &Self, out: &mut Vec<(Self, CRational)>) {
        let mut powers = self.powers.clone();
        for &(v, p) in &rhs.powers {
            match powers.binary_search_by_key(&v, |x| x.0) {
                Ok(at) => {
                    powers[at].1 = powers[at]
                        .1
                        .checked_add(p)
                        .expect("parameter exponent overflow");
                }
                Err(at) => powers.insert(at, (v, p)),
            }
        }
        out.push((Self { powers }, CRational::one()));
    }

    fn adjoint_into(&self, out: &mut Vec<(Self, CRational)>) {
        out.push((self.clone(), CRational::one()));
    }

    fn grade(&self) -> Grade {
        Grade::Even
    }

    fn support(&self) -> Vec<u32> {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FermiPoly, FermiWord, PauliAxis, PauliPoly, PauliWord};

    #[test]
    fn pauli_polynomials_carry_the_su2_relations() {
        let (x, y, z) = (
            PauliPoly::pauli(0, PauliAxis::X),
            PauliPoly::pauli(0, PauliAxis::Y),
            PauliPoly::pauli(0, PauliAxis::Z),
        );
        let two_i = CRational::i().scale(&weyl_num::Rational::from_i64(2));
        assert_eq!(x.commutator(&y), z.scale(&two_i));
        assert!(x.anticommutator(&y).is_zero());
        // S·S on two sites is Hermitian and commutes with total Sᶻ.
        let dot = [PauliAxis::X, PauliAxis::Y, PauliAxis::Z]
            .into_iter()
            .map(|ax| PauliPoly::pauli(0, ax).mul(&PauliPoly::pauli(1, ax)))
            .fold(PauliPoly::zero(), |acc, t| acc.add(&t));
        let sz = PauliPoly::pauli(0, PauliAxis::Z).add(&PauliPoly::pauli(1, PauliAxis::Z));
        assert!(dot.is_hermitian());
        assert!(dot.commutes_with(&sz));
        assert_eq!(dot.support(), vec![0, 1]);
    }

    #[test]
    fn graded_tensor_product_of_spins_and_fermions() {
        type Kondo = Poly<Tensor<PauliWord, FermiWord>>;
        let spin = |ax| {
            Kondo::monomial(
                Tensor(PauliWord::single(0, ax), FermiWord::identity()),
                CRational::one(),
            )
        };
        let fermi = |f: &FermiPoly| {
            Kondo::from_terms(
                f.terms()
                    .map(|(w, c)| (Tensor(PauliWord::identity(), w.clone()), c.clone())),
            )
        };
        // Spins commute with fermion operators of either parity.
        let c = fermi(&FermiPoly::annihilate(0));
        assert!(spin(PauliAxis::X).commutes_with(&c));
        // Kondo coupling Sᶻ (n↑ − n↓) is Hermitian and conserves the electron number.
        let sz_el = fermi(&FermiPoly::number(0).sub(&FermiPoly::number(1)));
        let kondo = spin(PauliAxis::Z).mul(&sz_el);
        assert!(kondo.is_hermitian());
        assert_eq!(kondo.grade(), Some(Grade::Even));

        // Two fermion species in separate factors anticommute through the Koszul sign.
        type Two = Poly<Tensor<FermiWord, FermiWord>>;
        let f = Two::monomial(
            Tensor(FermiWord::annihilate(0), FermiWord::identity()),
            CRational::one(),
        );
        let g = Two::monomial(
            Tensor(FermiWord::identity(), FermiWord::create(0)),
            CRational::one(),
        );
        assert!(f.anticommutator(&g).is_zero());
        assert!(!f.commutes_with(&g));
        assert_eq!(f.mul(&g).adjoint(), g.adjoint().mul(&f.adjoint()));
    }
}
