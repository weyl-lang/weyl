//! `Irrep<G>`: representations of a point group as a type index, and the selection
//! rules that follow from them.
//!
//! A [`RepTy`] is the multiset of irreducible representations a quantity transforms in
//! ("the multiplicity set"). Products decompose through the character table,
//! which is computed and verified exactly in `weyl-topo`; nothing here is a lookup of
//! published tables.
//!
//! * `⟨f| O |i⟩` is forbidden when the trivial representation is absent from
//!   `ρ_f* ⊗ ρ_O ⊗ ρ_i` ([`matrix_element_forbidden`]).
//! * A function on the Brillouin zone is a [`LatticeHarmonic`]; the type checker
//!   computes which irreps it contains and where symmetry forces it to vanish.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use weyl_num::Rational;
use weyl_syntax::{DiagCode, Diagnostic, Span};
use weyl_topo::PointGroup;
use weyl_topo::point_group::{Mat3, mat_apply};

/// A representation of a point group, up to isomorphism: one multiplicity per irrep.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepTy {
    pub group: Arc<PointGroup>,
    pub multiplicities: Vec<u32>,
}

impl RepTy {
    fn with(group: &Arc<PointGroup>, multiplicities: Vec<u32>) -> Self {
        Self {
            group: group.clone(),
            multiplicities,
        }
    }

    /// The irrep named `label` (`B1g`, `B₁g`, `Eu`, …); `None` if the group has none.
    pub fn irrep(group: &Arc<PointGroup>, label: &str) -> Option<Self> {
        let i = group.irrep(label)?;
        Some(Self::with(group, group.irrep_rep(i)))
    }

    pub fn trivial(group: &Arc<PointGroup>) -> Self {
        Self::with(group, group.irrep_rep(0))
    }

    /// A polar vector (position, electric field, current).
    pub fn polar_vector(group: &Arc<PointGroup>) -> Self {
        Self::with(group, group.vector_rep(false))
    }

    /// An axial vector (magnetic field, angular momentum).
    pub fn axial_vector(group: &Arc<PointGroup>) -> Self {
        Self::with(group, group.vector_rep(true))
    }

    pub fn dimension(&self) -> u32 {
        self.multiplicities
            .iter()
            .enumerate()
            .try_fold(0u32, |acc, (i, &m)| {
                let term = m.checked_mul(self.group.table.degree(i))?;
                acc.checked_add(term)
            })
            .expect("representation dimension overflow")
    }

    pub fn is_irreducible(&self) -> bool {
        self.multiplicities.iter().filter(|&&m| m == 1).count() == 1
            && self.multiplicities.iter().all(|&m| m <= 1)
    }

    pub fn contains_trivial(&self) -> bool {
        self.multiplicities[0] > 0
    }

    pub fn is_trivial(&self) -> bool {
        self.contains_trivial() && self.is_irreducible()
    }

    /// Whether every irrep of `other` (with multiplicity) occurs in `self`.
    pub fn contains(&self, other: &Self) -> bool {
        self.group.name == other.group.name
            && self.multiplicities.len() == other.multiplicities.len()
            && self
                .multiplicities
                .iter()
                .zip(&other.multiplicities)
                .all(|(a, b)| a >= b)
    }

    /// `self ⊗ rhs`, decomposed.
    pub fn tensor(&self, rhs: &Self) -> Self {
        self.assert_same_group(rhs);
        Self::with(
            &self.group,
            self.group
                .table
                .tensor(&self.multiplicities, &rhs.multiplicities),
        )
    }

    /// `self ⊕ rhs`.
    pub fn direct_sum(&self, rhs: &Self) -> Self {
        self.assert_same_group(rhs);
        let sum = self
            .multiplicities
            .iter()
            .zip(&rhs.multiplicities)
            .map(|(a, b)| {
                a.checked_add(*b)
                    .expect("representation multiplicity overflow")
            })
            .collect();
        Self::with(&self.group, sum)
    }

    /// The dual (complex conjugate) representation.
    pub fn dual(&self) -> Self {
        Self::with(&self.group, self.group.table.dual(&self.multiplicities))
    }

    fn assert_same_group(&self, rhs: &Self) {
        assert!(
            Arc::ptr_eq(&self.group, &rhs.group) || self.group == rhs.group,
            "representations of different groups: {} and {}",
            self.group.name,
            rhs.group.name
        );
    }
}

impl fmt::Display for RepTy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} of {}",
            self.group.format_rep(&self.multiplicities),
            self.group.name
        )
    }
}

/// `T-Select` for `⟨f| O |i⟩`: `true` when symmetry forces the matrix element to vanish,
/// i.e. `ρ_f* ⊗ ρ_O ⊗ ρ_i` does not contain the trivial representation.
pub fn matrix_element_forbidden(bra: &RepTy, op: &RepTy, ket: &RepTy) -> bool {
    !bra.dual().tensor(op).tensor(ket).contains_trivial()
}

/// `T-Select` for `⟨O⟩` in a symmetric state: forbidden unless `ρ_O` contains the
/// trivial representation.
pub fn expectation_forbidden(op: &RepTy) -> bool {
    !op.contains_trivial()
}

/// `claim X : ρ of G` against the representation the type checker computed for `X`
/// (`E0520` when they differ).
pub fn check_irrep_claim(
    label: &str,
    computed: &RepTy,
    claimed: &RepTy,
    span: Span,
) -> Result<(), Diagnostic> {
    if computed == claimed {
        return Ok(());
    }
    Err(Diagnostic::error(
        DiagCode::E0520,
        format!("`{label}` transforms as {computed}, not as {claimed}"),
    )
    .with_primary_label(span, "irreducible representation mismatch")
    .with_reasoning(
        "T-Sym",
        Some(span),
        format!(
            "the projection of `{label}` onto each irrep of {} was computed from the character table",
            computed.group.name
        ),
    ))
}

/// A real function on the Brillouin zone, `Σ_n a_n cos(n·k) + b_n sin(n·k)` with integer
/// harmonics `n`: lattice vectors in lattice coordinates (Cartesian, or `(a₁, a₂, c)` for
/// a hexagonal point group), with `k` in reciprocal-lattice coordinates.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LatticeHarmonic {
    /// `(n, is_sine) ↦ coefficient`; `n` is normalized so its first nonzero entry is
    /// positive, and zero coefficients are not stored.
    terms: BTreeMap<([i32; 3], bool), Rational>,
}

impl LatticeHarmonic {
    pub fn zero() -> Self {
        Self::default()
    }

    /// Nonzero coefficients in the canonical cosine/sine basis.
    pub fn terms(&self) -> impl Iterator<Item = (([i32; 3], bool), &Rational)> {
        self.terms.iter().map(|(mode, value)| (*mode, value))
    }

    /// `coeff · cos(n·k)`.
    pub fn cos(n: [i32; 3], coeff: Rational) -> Self {
        let mut out = Self::zero();
        out.add_term(n, false, coeff);
        out
    }

    /// `coeff · sin(n·k)`.
    pub fn sin(n: [i32; 3], coeff: Rational) -> Self {
        let mut out = Self::zero();
        out.add_term(n, true, coeff);
        out
    }

    fn add_term(&mut self, n: [i32; 3], sine: bool, coeff: Rational) {
        let flip = n.iter().find(|x| **x != 0).is_some_and(|x| *x < 0);
        let n = if flip {
            n.map(|x| x.checked_neg().expect("lattice harmonic mode overflow"))
        } else {
            n
        };
        let coeff = if flip && sine { -coeff } else { coeff };
        if sine && n == [0, 0, 0] {
            return;
        }
        let sum = match self.terms.get(&(n, sine)) {
            Some(prev) => prev + &coeff,
            None => coeff,
        };
        if sum.is_zero() {
            self.terms.remove(&(n, sine));
        } else {
            self.terms.insert((n, sine), sum);
        }
    }

    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn add(&self, rhs: &Self) -> Self {
        let mut out = self.clone();
        for ((n, sine), c) in &rhs.terms {
            out.add_term(*n, *sine, c.clone());
        }
        out
    }

    pub fn scale(&self, by: &Rational) -> Self {
        let mut out = Self::zero();
        for ((n, sine), c) in &self.terms {
            out.add_term(*n, *sine, c * by);
        }
        out
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        self.add(&rhs.scale(&Rational::from_i64(-1)))
    }

    /// The pointwise product, by the product-to-sum identities.
    pub fn mul(&self, rhs: &Self) -> Self {
        let half = Rational::new_i64(1, 2).expect("nonzero denominator");
        let mut out = Self::zero();
        for ((n, sn), a) in &self.terms {
            for ((m, sm), b) in &rhs.terms {
                let c = &(a * b) * &half;
                let sum = [
                    n[0].checked_add(m[0])
                        .expect("lattice harmonic mode overflow"),
                    n[1].checked_add(m[1])
                        .expect("lattice harmonic mode overflow"),
                    n[2].checked_add(m[2])
                        .expect("lattice harmonic mode overflow"),
                ];
                let diff = [
                    n[0].checked_sub(m[0])
                        .expect("lattice harmonic mode overflow"),
                    n[1].checked_sub(m[1])
                        .expect("lattice harmonic mode overflow"),
                    n[2].checked_sub(m[2])
                        .expect("lattice harmonic mode overflow"),
                ];
                match (sn, sm) {
                    // cos A cos B = [cos(A − B) + cos(A + B)]/2
                    (false, false) => {
                        out.add_term(diff, false, c.clone());
                        out.add_term(sum, false, c);
                    }
                    // sin A sin B = [cos(A − B) − cos(A + B)]/2
                    (true, true) => {
                        out.add_term(diff, false, c.clone());
                        out.add_term(sum, false, -c);
                    }
                    // sin A cos B = [sin(A + B) + sin(A − B)]/2
                    (true, false) => {
                        out.add_term(sum, true, c.clone());
                        out.add_term(diff, true, c);
                    }
                    // cos A sin B = [sin(A + B) − sin(A − B)]/2
                    (false, true) => {
                        out.add_term(sum, true, c.clone());
                        out.add_term(diff, true, -c);
                    }
                }
            }
        }
        out
    }

    /// The constant function `value`.
    pub fn constant(value: Rational) -> Self {
        Self::cos([0, 0, 0], value)
    }

    /// The function restricted to a linear subspace `k = L s`: every harmonic `n`
    /// becomes `Lᵀ n`. `lt` is `Lᵀ`; it need not be invertible.
    pub fn restrict(&self, lt: &Mat3) -> Self {
        self.transform(lt)
    }

    /// `(g·f)(k) = f(gᵀk)`, sending each harmonic `n ↦ g n`, for an integer matrix `g`
    /// acting on lattice coordinates (any [`Basis`](weyl_topo::point_group::Basis)). Momenta
    /// in reciprocal-lattice coordinates transform by `g_k = (g⁻¹)ᵀ`, so this is the
    /// natural action `f ↦ f ∘ g_k⁻¹`; for an orthogonal `g` it is `f(g⁻¹k)`.
    pub fn transform(&self, g: &Mat3) -> Self {
        let mut out = Self::zero();
        for ((n, sine), c) in &self.terms {
            out.add_term(mat_apply(g, *n), *sine, c.clone());
        }
        out
    }

    /// `q ↦ f(k₀ + q)` around a time-reversal-invariant momentum `k₀`, given as
    /// `twice = 2k₀` in reciprocal-lattice coordinates. Since `sin(n·k₀) = 0` there,
    /// every harmonic only picks up `cos(n·k₀) = (−1)^{n·twice}`.
    pub fn around_trim(&self, twice: [i32; 3]) -> Self {
        let mut out = Self::zero();
        for ((n, sine), c) in &self.terms {
            let odd = n
                .iter()
                .zip(twice)
                .fold(0u32, |acc, (a, b)| acc ^ ((a & 1) as u32 & (b & 1) as u32))
                == 1;
            let c = if odd { -c.clone() } else { c.clone() };
            out.add_term(*n, *sine, c);
        }
        out
    }

    /// `f(−k)`-type reflection composed with `g`: `(g·f)(−k)`, the action of an
    /// antilinear symmetry whose spatial part is `g`.
    pub fn transform_reversed(&self, g: &Mat3) -> Self {
        let mut out = Self::zero();
        for ((n, sine), c) in &self.terms {
            out.add_term(mat_apply(g, *n).map(|x| -x), *sine, c.clone());
        }
        out
    }

    /// Whether `g·f = −f`, which forces `f` to vanish at every `k` fixed by `g`.
    pub fn odd_under(&self, g: &Mat3) -> bool {
        self.transform(g) == self.scale(&Rational::from_i64(-1))
    }

    /// The projection onto the irrep `irrep` of `group`, `(d/|G|) Σ_g χ(g)* g·f`. `None`
    /// for an irrep whose character is not rational (the projection is then not real).
    pub fn project(&self, group: &PointGroup, irrep: usize) -> Option<Self> {
        let degree = Rational::from_i64(i64::from(group.table.degree(irrep)));
        let order = Rational::from_i64(i64::from(group.order()));
        let mut out = Self::zero();
        for (g, m) in group.mats.iter().enumerate() {
            let chi = group.table.value(irrep, g as u32).as_rational()?;
            out = out.add(&self.transform(m).scale(&chi));
        }
        Some(out.scale(&(&degree / &order)))
    }

    /// The irreps of `group` that occur in `f`, as a representation with multiplicity
    /// one each, or `None` if a complex irrep is involved. A function transforming as a
    /// single irrep returns that irrep.
    pub fn irrep_content(&self, group: &Arc<PointGroup>) -> Option<RepTy> {
        let mut multiplicities = vec![0; group.table.n_irreps()];
        let mut total = Self::zero();
        for (i, slot) in multiplicities.iter_mut().enumerate() {
            let Some(part) = self.project(group, i) else {
                continue;
            };
            if !part.is_zero() {
                *slot = 1;
                total = total.add(&part);
            }
        }
        (total == *self).then(|| RepTy::with(group, multiplicities))
    }
}

#[cfg(test)]
mod tests {
    use weyl_topo::point_group::{MX, MXY};

    use super::*;

    fn q(n: i64) -> Rational {
        Rational::from_i64(n)
    }

    #[test]
    fn hexagonal_harmonics_fall_into_the_irreps_of_6_mmm() {
        // Nearest-neighbour harmonics on the triangular lattice, n in lattice coordinates.
        let g = Arc::new(PointGroup::named("6/mmm").unwrap());
        let one = Rational::from_i64(1);
        let cos = |n| LatticeHarmonic::cos(n, one.clone());
        let sin = |n| LatticeHarmonic::sin(n, one.clone());
        let s_wave = cos([1, 0, 0]).add(&cos([0, 1, 0])).add(&cos([1, 1, 0]));
        assert_eq!(
            s_wave.irrep_content(&g).unwrap().to_string(),
            "A1g of 6/mmm"
        );
        // The f-wave sin(k·a₁) + sin(k·a₂) − sin(k·(a₁ + a₂)) ~ x³ − 3xy², with C₂′ ‖ x.
        let f_wave = sin([1, 0, 0]).add(&sin([0, 1, 0])).sub(&sin([1, 1, 0]));
        let content = f_wave.irrep_content(&g).unwrap().to_string();
        assert_eq!(content, "B1u of 6/mmm");
        // cos(k·a₁) − cos(k·a₂) is one partner of the d-wave pair E2g.
        let d_wave = cos([1, 0, 0]).sub(&cos([0, 1, 0]));
        assert_eq!(
            d_wave.irrep_content(&g).unwrap().to_string(),
            "E2g of 6/mmm"
        );
    }

    #[test]
    fn braket_selection_uses_the_tensor_product_not_labels() {
        use crate::rules::synth_select_braket;
        use crate::ty::StrictIndices;
        let g = Arc::new(PointGroup::named("4/mmm").unwrap());
        let rep = |label: &str| RepTy::irrep(&g, label).unwrap();
        let strict = StrictIndices::default();
        let sel = |b: &RepTy, o: &RepTy, k: &RepTy| {
            synth_select_braket(Some(b), Some(o), Some(k), &strict, true, true, None)
        };
        // B1g ⊗ B1g ∋ A1g: the label is not "A1g", but the element may be nonzero.
        assert!(!sel(&rep("B1g"), &rep("A1g"), &rep("B1g")));
        assert!(!sel(&rep("A1g"), &rep("B1g"), &rep("B1g")));
        // Eg ⊗ Eg ⊇ A1g ⊕ A2g ⊕ B1g ⊕ B2g: an A2g operator connects Eg to Eg.
        assert!(!sel(&rep("Eg"), &rep("A2g"), &rep("Eg")));
        assert!(sel(&rep("A1g"), &rep("A2g"), &rep("B1g")));
        // A reducible operator is allowed as soon as one part is.
        let mixed = rep("A2g").direct_sum(&rep("B1g"));
        assert!(!sel(&rep("A1g"), &mixed, &rep("B1g")));
    }

    #[test]
    fn dipole_selection_rules_of_d4h_and_oh() {
        let g = Arc::new(PointGroup::named("4/mmm").unwrap());
        let rep = |label: &str| RepTy::irrep(&g, label).unwrap();
        let dipole = RepTy::polar_vector(&g);
        assert_eq!(dipole.to_string(), "A2u ⊕ Eu of 4/mmm");
        // Laporte: g ↔ g is dipole forbidden, g ↔ u may be allowed.
        assert!(matrix_element_forbidden(&rep("A1g"), &dipole, &rep("B1g")));
        assert!(matrix_element_forbidden(&rep("Eg"), &dipole, &rep("Eg")));
        assert!(!matrix_element_forbidden(&rep("A1g"), &dipole, &rep("Eu")));
        assert!(!matrix_element_forbidden(&rep("A1g"), &dipole, &rep("A2u")));
        // A1g → B1u needs an operator containing B1u, which a vector does not.
        assert!(matrix_element_forbidden(&rep("A1g"), &dipole, &rep("B1u")));
        // Magnetic dipole (axial) connects states of equal parity.
        let magnetic = RepTy::axial_vector(&g);
        assert!(!matrix_element_forbidden(
            &rep("A1g"),
            &magnetic,
            &rep("A2g")
        ));
        assert!(matrix_element_forbidden(
            &rep("A1g"),
            &magnetic,
            &rep("A2u")
        ));
        // Expectation values: only the invariant part of an operator survives.
        assert!(expectation_forbidden(&dipole));
        assert!(!expectation_forbidden(&rep("Eg").tensor(&rep("Eg"))));

        // Oh: d-orbitals split as Eg ⊕ T2g; d → d is dipole forbidden, T2g → T1u allowed.
        let oh = Arc::new(PointGroup::named("m-3m").unwrap());
        let r = |label: &str| RepTy::irrep(&oh, label).unwrap();
        let x = RepTy::polar_vector(&oh);
        assert_eq!(x.tensor(&x).to_string(), "A1g ⊕ Eg ⊕ T1g ⊕ T2g of m-3m");
        assert!(matrix_element_forbidden(&r("Eg"), &x, &r("T2g")));
        assert!(!matrix_element_forbidden(&r("T2g"), &x, &r("T1u")));
        assert_eq!(r("T2g").dimension(), 3);
    }

    #[test]
    fn lattice_harmonics_are_classified_by_irrep() {
        let g = Arc::new(PointGroup::named("4/mmm").unwrap());
        let cx = LatticeHarmonic::cos([1, 0, 0], q(1));
        let cy = LatticeHarmonic::cos([0, 1, 0], q(1));
        let s_wave = cx.add(&cy);
        let d_wave = cx.sub(&cy);
        assert_eq!(
            s_wave.irrep_content(&g).unwrap().to_string(),
            "A1g of 4/mmm"
        );
        let d_rep = d_wave.irrep_content(&g).unwrap();
        assert_eq!(d_rep.to_string(), "B1g of 4/mmm");
        // d_{xy} = sin kx sin ky = [cos(kx − ky) − cos(kx + ky)]/2 is B2g.
        let dxy =
            LatticeHarmonic::cos([1, -1, 0], q(1)).sub(&LatticeHarmonic::cos([1, 1, 0], q(1)));
        assert_eq!(dxy.irrep_content(&g).unwrap().to_string(), "B2g of 4/mmm");
        // A p-wave pair (sin kx, sin ky) spans Eu; one component alone is inside Eu.
        let px = LatticeHarmonic::sin([1, 0, 0], q(1));
        assert_eq!(px.irrep_content(&g).unwrap().to_string(), "Eu of 4/mmm");
        // Products reduce by the product-to-sum identities: sin kx sin ky is d_xy.
        let sxsy = px.mul(&LatticeHarmonic::sin([0, 1, 0], q(1)));
        assert_eq!(sxsy, dxy.scale(&Rational::new_i64(1, 2).unwrap()));
        assert_eq!(
            cx.mul(&cx).sub(&px.mul(&px)),
            LatticeHarmonic::cos([2, 0, 0], q(1))
        );
        // On the diagonal k_x = k_y the d-wave function is identically zero.
        assert!(
            d_wave
                .restrict(&[[1, 1, 0], [0, 0, 0], [0, 0, 1]])
                .is_zero()
        );
        assert!(
            !s_wave
                .restrict(&[[1, 1, 0], [0, 0, 0], [0, 0, 1]])
                .is_zero()
        );
        // A mixture is reported as such.
        assert_eq!(
            cx.irrep_content(&g).unwrap().to_string(),
            "A1g ⊕ B1g of 4/mmm"
        );

        // Nodes: B1g is odd under the diagonal mirrors, so it vanishes on kx = ±ky; it
        // is even under m_x and has no node forced on kx = 0.
        assert!(d_wave.odd_under(&MXY));
        assert!(!d_wave.odd_under(&MX));
        assert!(px.odd_under(&MX));

        // A wrong claim is an E0520.
        let claimed = RepTy::irrep(&g, "A1g").unwrap();
        let err = check_irrep_claim("Δ", &d_rep, &claimed, Span::dummy()).unwrap_err();
        assert_eq!(err.code, DiagCode::E0520);
        assert!(
            check_irrep_claim(
                "Δ",
                &d_rep,
                &RepTy::irrep(&g, "B₁g").unwrap(),
                Span::dummy()
            )
            .is_ok()
        );
    }
}
