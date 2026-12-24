//! Multivariate polynomials over `Q(ζ_n)` in the graded reverse lexicographic order.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fmt;

use weyl_num::cyclotomic::Cyclotomic;

/// A monomial: one exponent per variable. Ordered by total degree, ties broken reverse
/// lexicographically.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Monomial(pub Vec<u16>);

impl Monomial {
    pub fn one(vars: usize) -> Self {
        Self(vec![0; vars])
    }

    pub fn var(vars: usize, i: usize) -> Self {
        let mut m = Self::one(vars);
        m.0[i] = 1;
        m
    }

    pub fn degree(&self) -> u32 {
        u32::try_from(self.degree_u64()).expect("monomial degree overflow")
    }

    fn degree_u64(&self) -> u64 {
        self.0.iter().map(|e| u64::from(*e)).sum()
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        assert_eq!(self.0.len(), rhs.0.len(), "monomial arity mismatch");
        Self(
            self.0
                .iter()
                .zip(&rhs.0)
                .map(|(a, b)| a.checked_add(*b).expect("monomial exponent overflow"))
                .collect(),
        )
    }

    pub fn divides(&self, rhs: &Self) -> bool {
        assert_eq!(self.0.len(), rhs.0.len(), "monomial arity mismatch");
        self.0.iter().zip(&rhs.0).all(|(a, b)| a <= b)
    }

    /// `rhs / self`, when `self` divides `rhs`.
    pub fn quotient_of(&self, rhs: &Self) -> Option<Self> {
        self.divides(rhs)
            .then(|| Self(rhs.0.iter().zip(&self.0).map(|(a, b)| a - b).collect()))
    }

    pub fn lcm(&self, rhs: &Self) -> Self {
        assert_eq!(self.0.len(), rhs.0.len(), "monomial arity mismatch");
        Self(self.0.iter().zip(&rhs.0).map(|(a, b)| *a.max(b)).collect())
    }

    pub fn is_one(&self) -> bool {
        self.0.iter().all(|e| *e == 0)
    }
}

impl Ord for Monomial {
    fn cmp(&self, other: &Self) -> Ordering {
        self.degree_u64()
            .cmp(&other.degree_u64())
            .then_with(|| self.0.len().cmp(&other.0.len()))
            .then_with(|| {
                // The monomial with the smaller exponent in the last differing variable is larger.
                for (a, b) in self.0.iter().zip(&other.0).rev() {
                    match a.cmp(b) {
                        Ordering::Equal => continue,
                        other => return other.reverse(),
                    }
                }
                Ordering::Equal
            })
    }
}

impl PartialOrd for Monomial {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// A polynomial in `vars` variables with coefficients in `Q(ζ_n)`; zero terms are not stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Poly {
    n: u32,
    vars: usize,
    terms: BTreeMap<Monomial, Cyclotomic>,
}

impl Poly {
    pub fn zero(n: u32, vars: usize) -> Self {
        Self {
            n,
            vars,
            terms: BTreeMap::new(),
        }
    }

    pub fn constant(n: u32, vars: usize, c: Cyclotomic) -> Self {
        let mut out = Self::zero(n, vars);
        out.add_term(Monomial::one(vars), &c);
        out
    }

    /// The variable `x_i`.
    pub fn var(n: u32, vars: usize, i: usize) -> Self {
        let mut out = Self::zero(n, vars);
        out.add_term(Monomial::var(vars, i), &Cyclotomic::one(n));
        out
    }

    pub fn order(&self) -> u32 {
        self.n
    }

    pub fn vars(&self) -> usize {
        self.vars
    }

    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn len(&self) -> usize {
        self.terms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn terms(&self) -> impl DoubleEndedIterator<Item = (&Monomial, &Cyclotomic)> {
        self.terms.iter()
    }

    pub fn degree(&self) -> u32 {
        self.terms.keys().next_back().map_or(0, Monomial::degree)
    }

    pub fn leading(&self) -> Option<(&Monomial, &Cyclotomic)> {
        self.terms.iter().next_back()
    }

    pub fn coefficient(&self, m: &Monomial) -> Cyclotomic {
        self.terms
            .get(m)
            .cloned()
            .unwrap_or_else(|| Cyclotomic::zero(self.n))
    }

    pub fn add_term(&mut self, m: Monomial, c: &Cyclotomic) {
        assert_eq!(m.0.len(), self.vars, "monomial arity mismatch");
        assert_eq!(c.order(), self.n, "cyclotomic field mismatch");
        if c.is_zero() {
            return;
        }
        match self.terms.get_mut(&m) {
            Some(old) => {
                let sum = &*old + c;
                if sum.is_zero() {
                    self.terms.remove(&m);
                } else {
                    *old = sum;
                }
            }
            None => {
                self.terms.insert(m, c.clone());
            }
        }
    }

    pub fn add(&self, rhs: &Self) -> Self {
        assert_eq!(self.n, rhs.n, "polynomial field mismatch");
        assert_eq!(self.vars, rhs.vars, "polynomial arity mismatch");
        let mut out = self.clone();
        for (m, c) in rhs.terms() {
            out.add_term(m.clone(), c);
        }
        out
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        assert_eq!(self.n, rhs.n, "polynomial field mismatch");
        assert_eq!(self.vars, rhs.vars, "polynomial arity mismatch");
        let mut out = self.clone();
        for (m, c) in rhs.terms() {
            out.add_term(m.clone(), &-c);
        }
        out
    }

    pub fn scale(&self, by: &Cyclotomic) -> Self {
        assert_eq!(by.order(), self.n, "cyclotomic field mismatch");
        let mut out = Self::zero(self.n, self.vars);
        if !by.is_zero() {
            for (m, c) in self.terms() {
                out.terms.insert(m.clone(), c * by);
            }
        }
        out
    }

    /// `self − c · m · rhs`, in place.
    pub fn sub_multiple(&mut self, c: &Cyclotomic, m: &Monomial, rhs: &Self) {
        assert_eq!(self.n, rhs.n, "polynomial field mismatch");
        assert_eq!(self.vars, rhs.vars, "polynomial arity mismatch");
        assert_eq!(m.0.len(), self.vars, "monomial arity mismatch");
        assert_eq!(c.order(), self.n, "cyclotomic field mismatch");
        for (m2, c2) in rhs.terms() {
            self.add_term(m.mul(m2), &-&(c * c2));
        }
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        assert_eq!(self.n, rhs.n, "polynomial field mismatch");
        assert_eq!(self.vars, rhs.vars, "polynomial arity mismatch");
        let mut out = Self::zero(self.n, self.vars);
        for (m, c) in self.terms() {
            for (m2, c2) in rhs.terms() {
                out.add_term(m.mul(m2), &(c * c2));
            }
        }
        out
    }

    /// The same polynomial with leading coefficient one.
    pub fn monic(&self) -> Self {
        match self.leading() {
            Some((_, c)) if !c.is_one() => {
                self.scale(&c.inv().expect("leading coefficients are nonzero"))
            }
            _ => self.clone(),
        }
    }

    /// The value at a point.
    pub fn eval(&self, point: &[Cyclotomic]) -> Cyclotomic {
        assert_eq!(point.len(), self.vars, "evaluation point arity mismatch");
        let mut total = Cyclotomic::zero(self.n);
        for (m, c) in self.terms() {
            let mut term = c.clone();
            for (x, e) in point.iter().zip(&m.0) {
                if *e > 0 {
                    term = &term * &x.pow(u32::from(*e));
                }
            }
            total = &total + &term;
        }
        total
    }

    /// Replace every variable by a polynomial in `to_vars` variables.
    pub fn substitute(&self, images: &[Poly], to_vars: usize) -> Self {
        assert_eq!(images.len(), self.vars, "substitution image arity mismatch");
        let mut out = Self::zero(self.n, to_vars);
        for (m, c) in self.terms() {
            let mut term = Self::constant(self.n, to_vars, c.clone());
            for (image, e) in images.iter().zip(&m.0) {
                assert_eq!(image.n, self.n, "substitution field mismatch");
                assert_eq!(image.vars, to_vars, "substitution target arity mismatch");
                for _ in 0..*e {
                    term = term.mul(image);
                }
            }
            out = out.add(&term);
        }
        out
    }

    /// The remainder on division by `basis`: no term of the result is divisible by a
    /// leading monomial of the basis.
    pub fn normal_form(&self, basis: &[Poly]) -> Self {
        let mut work = self.clone();
        let mut rest = Self::zero(self.n, self.vars);
        while let Some((m, c)) = work.terms.pop_last() {
            let reducer = basis.iter().find_map(|g| {
                let (lm, lc) = g.leading()?;
                lm.quotient_of(&m).map(|q| (g, q, lc))
            });
            match reducer {
                Some((g, q, lc)) => {
                    let factor = &c * &lc.inv().expect("leading coefficients are nonzero");
                    // The leading terms cancel by construction; subtract the tail only.
                    let mut tail = g.clone();
                    tail.terms.pop_last();
                    work.sub_multiple(&factor, &q, &tail);
                }
                None => {
                    rest.terms.insert(m, c);
                }
            }
        }
        rest
    }
}

impl fmt::Display for Poly {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_zero() {
            return write!(f, "0");
        }
        for (i, (m, c)) in self.terms().rev().enumerate() {
            if i > 0 {
                write!(f, " + ")?;
            }
            write!(f, "({c})")?;
            for (v, e) in m.0.iter().enumerate() {
                match e {
                    0 => {}
                    1 => write!(f, "·x{v}")?,
                    _ => write!(f, "·x{v}^{e}")?,
                }
            }
        }
        Ok(())
    }
}
