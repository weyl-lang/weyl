//! `Spin<S>`: the SU(2) algebra of a spin-`S` site, in an exact normal form.
//!
//! On one site the operators of spin `S` form the full matrix algebra of dimension
//! `(2S+1)²`. Its basis here is
//!
//! ```text
//! E_{a,m} = (S⁺)^a Π_m   (a ≥ 0)        E_{a,m} = (S⁻)^{|a|} Π_m   (a < 0)
//! ```
//!
//! where `Π_m` projects on the `Sᶻ = m` state and `m, m + a ∈ {−S, …, S}`: `E_{a,m}` maps
//! the weight `m` to the weight `m + a`. The projectors sum to the identity, so one of
//! them is redundant next to the identity monomial; `Π_{−S}` is written as
//! `1 − Σ_{m>−S} Π_m` and never stored. With that, equal operators have equal normal
//! forms, and the coefficients of every product are rational:
//!
//! ```text
//! E_{a,m} E_{b,n} = δ_{m, n+b} · c · E_{a+b, n}
//! ```
//!
//! where `c` collects the `S⁺S⁻` (or `S⁻S⁺`) pairs, each the eigenvalue
//! `S(S+1) − p(p ∓ 1)` on the weight `p` it meets. The adjoint is
//! `E_{a,m}† = E_{−a, m+a}`. `S = ½` is the Pauli algebra with `Sᵃ = σᵃ/2`.
//!
//! Weights are stored doubled (`m2 = 2m`), so half-integer spins are exact integers.
//! Different sites commute; the algebra is parity-even.

use crate::algebra::Grade;
use crate::opalg::{Monomial, OperatorAlgebra, Poly};
use crate::scalar::CRational;
use weyl_num::Rational;

/// The largest supported `2S`. Every component expands into its `2S + 1` matrix units,
/// so a bond `Sᵃ_i Sᵇ_j` carries `(2S + 1)²` monomials; beyond `S = 32` the normal form
/// stops being interactive (the large-`S` limit belongs to spin-wave theory instead).
pub const MAX_TWO_S: u16 = 64;

/// One site's factor `E_{shift, m}` of a [`SpinWord`] (never the identity, never
/// `Π_{−S}`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpinFactor {
    pub site: u32,
    /// `2S`.
    pub two_s: u16,
    /// The change of `Sᶻ`, `a`.
    pub shift: i16,
    /// `2m`, twice the weight the factor accepts.
    pub m2: i16,
}

impl SpinFactor {
    fn new(site: u32, two_s: u16, shift: i16, m2: i16) -> Self {
        let s2 = two_s as i16;
        debug_assert!((m2 + s2) % 2 == 0, "weight of the wrong half-integrality");
        debug_assert!(m2.abs() <= s2 && (m2 + 2 * shift).abs() <= s2);
        debug_assert!(shift != 0 || m2 > -s2, "Π_{{−S}} is not a basis element");
        Self {
            site,
            two_s,
            shift,
            m2,
        }
    }
}

/// A product of single-site factors on distinct sites, ascending.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct SpinWord {
    factors: Vec<SpinFactor>,
}

impl SpinWord {
    pub fn factors(&self) -> &[SpinFactor] {
        &self.factors
    }

    /// The single-site word `E_{shift, m}`; `None` outside the weight range or for the
    /// redundant `Π_{−S}`.
    pub fn single(site: u32, two_s: u16, shift: i16, m2: i16) -> Option<Self> {
        let (s2, m, k) = (i32::from(two_s), i32::from(m2), i32::from(shift));
        let ok = (1..=MAX_TWO_S).contains(&two_s)
            && (m + s2) % 2 == 0
            && m.abs() <= s2
            && (m + 2 * k).abs() <= s2
            && (k != 0 || m > -s2);
        ok.then(|| Self {
            factors: vec![SpinFactor::new(site, two_s, shift, m2)],
        })
    }
}

/// Panics unless `2S` is in `1..=MAX_TWO_S`, so that weights fit the `i16` of a factor.
fn assert_supported(two_s: u16) {
    assert!(
        (1..=MAX_TWO_S).contains(&two_s),
        "2S = {two_s} outside 1..={MAX_TWO_S}"
    );
}

/// `num / den` for a nonzero constant denominator.
fn q(num: i64, den: i64) -> Rational {
    Rational::new_i64(num, den).expect("nonzero denominator")
}

/// `S(S+1) − p(p+σ)` for `σ = ±1`, with `p` doubled: `(2S(2S+2) − p2(p2 + 2σ)) / 4`.
fn ladder_eigen(two_s: u16, p2: i16, sigma: i16) -> Rational {
    let s2 = i64::from(two_s);
    let p2 = i64::from(p2);
    q(s2 * (s2 + 2) - p2 * (p2 + 2 * sigma as i64), 4)
}

/// One site's operator in the unreduced basis: `None` is the identity.
type SiteTerm = (Option<(i16, i16)>, Rational);

/// `E_{a,m} E_{b,n}` on one site of spin `two_s / 2`: `(shift, input weight)` and the
/// coefficient, or `None` if the weights do not chain.
fn site_product(two_s: u16, (a, m2): (i16, i16), (b, n2): (i16, i16)) -> Option<SiteTerm> {
    if m2 != n2 + 2 * b {
        return None;
    }
    let mut coeff = Rational::one();
    if a.signum() * b.signum() < 0 {
        let (c, d) = (a.abs(), b.abs());
        let k = c.min(d);
        if a > 0 {
            // (S⁺)^a (S⁻)^d Π_n: k pairs S⁺S⁻ on the weights p, p−1, …, p = n − d + k.
            let p2 = n2 - 2 * (d - k);
            for j in 0..k {
                coeff = &coeff * &ladder_eigen(two_s, p2 - 2 * j, -1);
            }
        } else {
            // (S⁻)^c (S⁺)^d Π_n: k pairs S⁻S⁺ on the weights p, p+1, …, p = n + d − k.
            let p2 = n2 + 2 * (d - k);
            for j in 0..k {
                coeff = &coeff * &ladder_eigen(two_s, p2 + 2 * j, 1);
            }
        }
    }
    Some((Some((a + b, n2)), coeff))
}

/// Rewrite `E_{0,−S}` as `1 − Σ_{m>−S} Π_m`.
fn reduce_site(two_s: u16, term: SiteTerm, out: &mut Vec<SiteTerm>) {
    let s2 = two_s as i16;
    match term {
        (Some((0, m2)), c) if m2 == -s2 => {
            out.push((None, c.clone()));
            let minus = -c.clone();
            for p2 in ((-s2 + 2)..=s2).step_by(2) {
                out.push((Some((0, p2)), minus.clone()));
            }
        }
        other => out.push(other),
    }
}

/// The single-site product including the identity and the redundant projector.
fn site_mul(two_s: u16, x: Option<(i16, i16)>, y: Option<(i16, i16)>, out: &mut Vec<SiteTerm>) {
    match (x, y) {
        (None, None) => out.push((None, Rational::one())),
        (Some(f), None) | (None, Some(f)) => out.push((Some(f), Rational::one())),
        (Some(f), Some(g)) => {
            if let Some(t) = site_product(two_s, f, g) {
                reduce_site(two_s, t, out);
            }
        }
    }
}

impl Monomial for SpinWord {
    fn known_commuting(&self, rhs: &Self) -> bool {
        self.factors.iter().all(|a| {
            rhs.factors.iter().all(|b| {
                a.site != b.site
                    || (a.two_s == b.two_s
                        && (a.m2 + 2 * a.shift != b.m2 && b.m2 + 2 * b.shift != a.m2 || a == b))
            })
        })
    }
    fn identity() -> Self {
        Self::default()
    }

    fn mul_into(&self, rhs: &Self, out: &mut Vec<(Self, CRational)>) {
        let mut acc: Vec<(Vec<SpinFactor>, Rational)> = vec![(Vec::new(), Rational::one())];
        let (mut i, mut j) = (0, 0);
        let (l, r) = (&self.factors, &rhs.factors);
        let mut site_terms = Vec::new();
        while i < l.len() || j < r.len() {
            let site = match (l.get(i), r.get(j)) {
                (Some(a), Some(b)) => a.site.min(b.site),
                (Some(a), None) => a.site,
                (None, Some(b)) => b.site,
                (None, None) => unreachable!(),
            };
            let x = l.get(i).filter(|f| f.site == site).copied();
            let y = r.get(j).filter(|f| f.site == site).copied();
            i += usize::from(x.is_some());
            j += usize::from(y.is_some());
            let two_s = x.or(y).map(|f| f.two_s).expect("a factor on this site");
            if let (Some(x), Some(y)) = (x, y) {
                assert_eq!(x.two_s, y.two_s, "site {site} carries two different spins");
            }
            site_terms.clear();
            site_mul(
                two_s,
                x.map(|f| (f.shift, f.m2)),
                y.map(|f| (f.shift, f.m2)),
                &mut site_terms,
            );
            if site_terms.is_empty() {
                return;
            }
            if let [(factor, k)] = site_terms.as_slice() {
                for (word, c) in &mut acc {
                    if let Some((shift, m2)) = *factor {
                        word.push(SpinFactor::new(site, two_s, shift, m2));
                    }
                    if *k != Rational::one() {
                        *c = &*c * k;
                    }
                }
                continue;
            }
            let mut next = Vec::with_capacity(acc.len() * site_terms.len());
            for (word, c) in &acc {
                for (f, k) in &site_terms {
                    let mut w = word.clone();
                    if let Some((shift, m2)) = *f {
                        w.push(SpinFactor::new(site, two_s, shift, m2));
                    }
                    next.push((w, c * k));
                }
            }
            acc = next;
        }
        out.extend(
            acc.into_iter()
                .map(|(factors, c)| (Self { factors }, CRational::real(c))),
        );
    }

    fn adjoint_into(&self, out: &mut Vec<(Self, CRational)>) {
        let factors = self
            .factors
            .iter()
            .map(|f| SpinFactor::new(f.site, f.two_s, -f.shift, f.m2 + 2 * f.shift))
            .collect();
        out.push((Self { factors }, CRational::one()));
    }

    fn grade(&self) -> Grade {
        Grade::Even
    }

    fn support(&self) -> Vec<u32> {
        self.factors.iter().map(|f| f.site).collect()
    }
}

/// Polynomials in spin-`S` operators, sites of any (fixed) spin.
///
/// # Panics
///
/// Multiplying words that put two different spins on one site panics: a site is one
/// spin space. Callers that build sites from user input check this first, as
/// `weyl_types::LocalOp` does (its product is `None` then) and as the elaborator does by
/// giving each spin field its own modes.
pub type SpinPoly = Poly<SpinWord>;

/// The three Cartesian components and the two ladder operators of a spin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpinComponent {
    X,
    Y,
    Z,
    Plus,
    Minus,
}

impl SpinComponent {
    /// `x`, `y`, `z`, `+`, `-` (and their superscript forms).
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "x" | "X" | "ˣ" => Self::X,
            "y" | "Y" | "ʸ" => Self::Y,
            "z" | "Z" | "ᶻ" => Self::Z,
            "+" | "⁺" => Self::Plus,
            "-" | "−" | "⁻" => Self::Minus,
            _ => return None,
        })
    }
}

impl Poly<SpinWord> {
    /// `Π_m` on `site` (`m2 = 2m`), with `Π_{−S}` expanded through the identity; zero
    /// for a weight spin `S` does not have.
    pub fn spin_projector(site: u32, two_s: u16, m2: i16) -> Self {
        assert_supported(two_s);
        let s2 = i32::from(two_s);
        if i32::from(m2).abs() > s2 || (i32::from(m2) + s2) % 2 != 0 {
            return Self::zero();
        }
        let mut terms = Vec::new();
        reduce_site(two_s, (Some((0, m2)), Rational::one()), &mut terms);
        Self::from_terms(terms.into_iter().map(|(f, c)| {
            let word = match f {
                None => SpinWord::identity(),
                Some((shift, m2)) => SpinWord {
                    factors: vec![SpinFactor::new(site, two_s, shift, m2)],
                },
            };
            (word, CRational::real(c))
        }))
    }

    /// `S⁺` (`raise`) or `S⁻` on `site`, normalized so that `[S⁺, S⁻] = 2Sᶻ`.
    pub fn spin_ladder(site: u32, two_s: u16, raise: bool) -> Self {
        assert_supported(two_s);
        let s2 = two_s as i16;
        let shift = if raise { 1 } else { -1 };
        Self::from_terms(
            (-s2..=s2)
                .step_by(2)
                .filter_map(|m2| SpinWord::single(site, two_s, shift, m2))
                .map(|w| (w, CRational::one())),
        )
    }

    /// The spin component on `site` of a spin `two_s / 2`.
    pub fn spin(site: u32, two_s: u16, comp: SpinComponent) -> Self {
        assert_supported(two_s);
        let s2 = two_s as i16;
        match comp {
            SpinComponent::Plus => Self::spin_ladder(site, two_s, true),
            SpinComponent::Minus => Self::spin_ladder(site, two_s, false),
            SpinComponent::Z => (-s2..=s2).step_by(2).fold(Self::zero(), |acc, m2| {
                let m = CRational::real(q(i64::from(m2), 2));
                acc.add(&Self::spin_projector(site, two_s, m2).scale(&m))
            }),
            SpinComponent::X | SpinComponent::Y => {
                let p = Self::spin_ladder(site, two_s, true);
                let m = Self::spin_ladder(site, two_s, false);
                if comp == SpinComponent::X {
                    p.add(&m).scale(&CRational::ratio(1, 2))
                } else {
                    // (S⁺ − S⁻) / 2i
                    p.sub(&m).scale(&CRational::new(Rational::zero(), q(-1, 2)))
                }
            }
        }
    }

    /// The image `Θ A Θ⁻¹` under time reversal, the antiunitary `Θ` with `Θ Sᵃ Θ⁻¹ = −Sᵃ`.
    /// It maps `Π_m` to `Π_{−m}` and `S^±` to `−S^∓`, so `E_{a,m}` goes to
    /// `(−1)^{|a|} E_{−a,−m}`, and conjugates every coefficient.
    /// A bound on the number of terms [`Self::time_reversed`] builds before collecting
    /// them: the lowest-weight projector `Π_{−S}`, image of `Π_S`, expands into `2S + 1`
    /// terms, every other factor into one. Saturates at `usize::MAX`.
    pub fn time_reversed_len_bound(&self) -> usize {
        self.terms()
            .map(|(word, _)| {
                word.factors()
                    .iter()
                    .filter(|f| f.shift == 0 && f.m2 == f.two_s as i16)
                    .fold(1usize, |n, f| n.saturating_mul(usize::from(f.two_s) + 1))
            })
            .fold(0usize, usize::saturating_add)
    }

    pub fn time_reversed(&self) -> Self {
        let mut out = Self::zero();
        for (word, coeff) in self.terms() {
            let mut image = Self::scalar(coeff.conj());
            for f in word.factors() {
                let site = if f.shift == 0 {
                    Self::spin_projector(f.site, f.two_s, -f.m2)
                } else {
                    let sign = if f.shift % 2 == 0 { 1 } else { -1 };
                    let w = SpinWord::single(f.site, f.two_s, -f.shift, -f.m2)
                        .expect("the mirrored weights stay in range");
                    Self::monomial(w, CRational::ratio(sign, 1))
                };
                image = image.mul(&site);
            }
            out += image;
        }
        out
    }

    /// `S(S+1)`, the Casimir eigenvalue of spin `two_s / 2`.
    pub fn casimir(two_s: u16) -> Rational {
        let s2 = i64::from(two_s);
        q(s2 * (s2 + 2), 4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PauliAxis, PauliPoly};

    fn s(site: u32, two_s: u16, c: SpinComponent) -> SpinPoly {
        SpinPoly::spin(site, two_s, c)
    }

    /// The matrix of a single-site polynomial in the non-unitary rational basis
    /// `S⁺ v_m = v_{m+1}`, `S⁻ v_m = (S(S+1) − m(m−1)) v_{m−1}`, which is similar to the
    /// standard one by a diagonal matrix and therefore carries the same products.
    fn dense(p: &SpinPoly, two_s: u16) -> Vec<Vec<CRational>> {
        let d = usize::from(two_s) + 1;
        let idx = |m2: i16| ((m2 + two_s as i16) / 2) as usize;
        let mut out = vec![vec![CRational::zero(); d]; d];
        for (w, c) in p.terms() {
            match w.factors() {
                [] => (0..d).for_each(|i| out[i][i] = &out[i][i] + c),
                [f] => {
                    let mut coeff = c.clone();
                    let mut m2 = f.m2;
                    for _ in 0..(-f.shift).max(0) {
                        coeff = &coeff * &CRational::real(ladder_eigen(two_s, m2, -1));
                        m2 -= 2;
                    }
                    let to = f.m2 + 2 * f.shift;
                    out[idx(to)][idx(f.m2)] = &out[idx(to)][idx(f.m2)] + &coeff;
                }
                _ => panic!("single-site polynomial expected"),
            }
        }
        out
    }

    fn matmul(a: &[Vec<CRational>], b: &[Vec<CRational>]) -> Vec<Vec<CRational>> {
        let d = a.len();
        (0..d)
            .map(|r| {
                (0..d)
                    .map(|c| (0..d).fold(CRational::zero(), |acc, k| &acc + &(&a[r][k] * &b[k][c])))
                    .collect()
            })
            .collect()
    }

    #[test]
    fn su2_relations_and_casimir_for_every_spin_up_to_four() {
        for two_s in 1..=8u16 {
            let (x, y, z) = (
                s(0, two_s, SpinComponent::X),
                s(0, two_s, SpinComponent::Y),
                s(0, two_s, SpinComponent::Z),
            );
            let (p, m) = (
                s(0, two_s, SpinComponent::Plus),
                s(0, two_s, SpinComponent::Minus),
            );
            let i = CRational::i();
            assert_eq!(x.commutator(&y), z.scale(&i), "2S = {two_s}");
            assert_eq!(y.commutator(&z), x.scale(&i));
            assert_eq!(z.commutator(&x), y.scale(&i));
            assert_eq!(p.commutator(&m), z.scale(&CRational::from_i64(2)));
            assert_eq!(z.commutator(&p), p);
            let cas = x.mul(&x).add(&y.mul(&y)).add(&z.mul(&z));
            assert_eq!(
                cas,
                SpinPoly::scalar(CRational::real(SpinPoly::casimir(two_s)))
            );
            assert!(x.is_hermitian() && y.is_hermitian() && z.is_hermitian());
            assert_eq!(p.adjoint(), m);
            // (S⁺)^{2S+1} = 0, and the projectors resolve the identity.
            assert!(p.pow(u32::from(two_s) + 1).is_zero());
            assert!(!p.pow(u32::from(two_s)).is_zero());
            let s2 = two_s as i16;
            let sum = (-s2..=s2).step_by(2).fold(SpinPoly::zero(), |a, m2| {
                a.add(&SpinPoly::spin_projector(0, two_s, m2))
            });
            assert_eq!(sum, SpinPoly::identity());
            assert!(SpinPoly::spin_projector(0, two_s, -s2).is_projector());
            // A weight the spin does not have projects onto nothing.
            assert!(SpinPoly::spin_projector(0, two_s, s2 + 1).is_zero());
            assert!(SpinPoly::spin_projector(0, two_s, s2 + 2).is_zero());
        }
        // Out-of-range shifts and weights are rejected, not overflowed.
        assert!(SpinWord::single(0, 1, i16::MAX, 1).is_none());
        assert!(SpinWord::single(0, 1, i16::MIN, i16::MIN).is_none());
    }

    #[test]
    fn spin_half_is_half_the_pauli_algebra() {
        // Compare the multiplication tables of {1, Sˣ, Sʸ, Sᶻ} with {1, σ/2}.
        let comps = [SpinComponent::X, SpinComponent::Y, SpinComponent::Z];
        let axes = [PauliAxis::X, PauliAxis::Y, PauliAxis::Z];
        let half = CRational::ratio(1, 2);
        let as_pauli = |p: &SpinPoly| -> Option<PauliPoly> {
            // Decompose in the basis {1, Sˣ, Sʸ, Sᶻ} by the trace form 2·tr(A Sᵃ).
            let m = dense(p, 1);
            let c0 = &(&m[0][0] + &m[1][1]) * &half;
            let mut out = PauliPoly::scalar(c0.clone());
            let rest = p.sub(&SpinPoly::scalar(c0.clone()));
            let mut rebuilt = SpinPoly::scalar(c0);
            for (c, ax) in comps.iter().zip(axes) {
                let sa = s(0, 1, *c);
                let coeff = dense(&rest.mul(&sa), 1);
                let tr = &coeff[0][0] + &coeff[1][1];
                let k = &tr * &CRational::from_i64(2);
                rebuilt = rebuilt.add(&sa.scale(&k));
                out = out.add(&PauliPoly::pauli(0, ax).scale(&(&k * &half)));
            }
            (rebuilt == *p).then_some(out)
        };
        for a in comps {
            for b in comps {
                let prod = s(0, 1, a).mul(&s(0, 1, b));
                let pa = as_pauli(&s(0, 1, a)).unwrap();
                let pb = as_pauli(&s(0, 1, b)).unwrap();
                assert_eq!(as_pauli(&prod).unwrap(), pa.mul(&pb));
            }
        }
    }

    #[test]
    fn products_match_the_rational_matrix_representation() {
        let mut rng = weyl_num::DetRng::from_u64(0x5917_2025);
        for case in 0..300u64 {
            let two_s = 1 + (case % 6) as u16;
            let s2 = two_s as i16;
            let random = |rng: &mut weyl_num::DetRng| -> SpinPoly {
                let mut p = SpinPoly::zero();
                for _ in 0..4 {
                    let shift = rng.gen_range(u64::from(two_s) * 2 + 1) as i16 - s2;
                    let m2 = 2 * rng.gen_range(u64::from(two_s) + 1) as i16 - s2;
                    let c = CRational::from_i64(rng.gen_range(7) as i64 - 3);
                    if let Some(w) = SpinWord::single(0, two_s, shift, m2) {
                        p.add_term(w, &c);
                    } else if shift == 0 {
                        p = p.add(&SpinPoly::spin_projector(0, two_s, m2).scale(&c));
                    }
                }
                p.add(&SpinPoly::scalar(CRational::from_i64(
                    rng.gen_range(3) as i64
                )))
            };
            let a = random(&mut rng);
            let b = random(&mut rng);
            assert_eq!(
                dense(&a.mul(&b), two_s),
                matmul(&dense(&a, two_s), &dense(&b, two_s)),
                "2S = {two_s}, case {case}"
            );
            // The adjoint reverses products.
            assert_eq!(a.mul(&b).adjoint(), b.adjoint().mul(&a.adjoint()));
        }
    }

    #[test]
    fn different_sites_commute_and_heisenberg_conserves_total_sz() {
        let two_s = 2;
        let dot = |i, j| {
            [SpinComponent::X, SpinComponent::Y, SpinComponent::Z]
                .into_iter()
                .fold(SpinPoly::zero(), |acc, c| {
                    acc.add(&s(i, two_s, c).mul(&s(j, two_s, c)))
                })
        };
        assert!(s(0, two_s, SpinComponent::X).commutes_with(&s(1, two_s, SpinComponent::Y)));
        let h = dot(0, 1).add(&dot(1, 2));
        let sz = (0..3).fold(SpinPoly::zero(), |acc, i| {
            acc.add(&s(i, two_s, SpinComponent::Z))
        });
        assert!(h.is_hermitian());
        assert!(h.commutes_with(&sz));
        assert_eq!(h.support(), vec![0, 1, 2]);
        // Single-ion anisotropy (Sᶻ)² does not commute with Sˣ for S = 1.
        let d = s(0, two_s, SpinComponent::Z).pow(2);
        assert!(!d.commutes_with(&s(0, two_s, SpinComponent::X)));
        assert!(d.commutes_with(&sz));
    }

    #[test]
    fn time_reversal_flips_every_component() {
        for two_s in 1..=5u16 {
            for c in [SpinComponent::X, SpinComponent::Y, SpinComponent::Z] {
                let a = s(0, two_s, c);
                assert_eq!(a.time_reversed(), a.scale(&CRational::ratio(-1, 1)));
            }
            let (p, m) = (
                s(0, two_s, SpinComponent::Plus),
                s(0, two_s, SpinComponent::Minus),
            );
            assert_eq!(p.time_reversed(), m.scale(&CRational::ratio(-1, 1)));
            // Every projector, Π_{−S} included through the identity, goes to its mirror.
            for m2 in (-(two_s as i16)..=two_s as i16).step_by(2) {
                let pi = SpinPoly::spin_projector(0, two_s, m2);
                assert_eq!(pi.time_reversed(), SpinPoly::spin_projector(0, two_s, -m2));
            }
            // S⁺_0 S⁻_1 alone is not 𝒯-even; with its Hermitian partner it is.
            let pm = p.mul(&s(1, two_s, SpinComponent::Minus));
            let mp = m.mul(&s(1, two_s, SpinComponent::Plus));
            assert_ne!(pm.time_reversed(), pm);
            let xy = pm.add(&mp);
            assert_eq!(xy.time_reversed(), xy);
            // i Sᶻ is 𝒯-even: the conjugation of i cancels the sign of Sᶻ.
            let isz = s(0, two_s, SpinComponent::Z)
                .scale(&CRational::new(Rational::zero(), Rational::one()));
            assert_eq!(isz.time_reversed(), isz);
        }
    }
}
