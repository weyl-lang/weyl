//! Decomposing operators under a symmetry group.
//!
//! The Reynolds operator `R = |G|⁻¹ Σ_g g` projects onto invariants; the isotypic
//! projectors `P_ρ = (d_ρ/|G|) Σ_g χ_ρ(g)* g` split an operator by irrep. Coupling
//! constants allowed by symmetry are coordinates in a basis of the invariant subspace;
//! an effective Hamiltonian is determined by its reduced coefficients in that basis.

use std::collections::BTreeMap;

use weyl_canonical::{CRational, OperatorAlgebra, Poly};
use weyl_num::Rational;

use crate::action::Generators;
use crate::group::SymmetryGroup;

/// `|G|⁻¹ Σ_g g · op`: the invariant part of `op`.
pub fn reynolds<W: Generators>(group: &SymmetryGroup<W>, op: &Poly<W>) -> Poly<W> {
    let mut sum = Poly::zero();
    for g in &group.elements {
        sum = sum.add(&g.apply(op));
    }
    let n = Rational::from_i64(group.order() as i64);
    sum.scale(&CRational::real(Rational::one() / n))
}

/// Whether every generator fixes `op`.
pub fn is_invariant<W: Generators>(group: &SymmetryGroup<W>, op: &Poly<W>) -> bool {
    group
        .generators
        .iter()
        .all(|(_, i)| group.elements[*i].apply(op) == *op)
}

/// `χ` with `g · op = χ(g) op` for every element (a one-dimensional representation), or
/// `None` when `op` is not an eigen-operator of the whole group. Zero transforms trivially.
pub fn character_of<W: Generators>(
    group: &SymmetryGroup<W>,
    op: &Poly<W>,
) -> Option<Vec<CRational>> {
    let Some((w0, c0)) = op.terms().next() else {
        return Some(vec![CRational::one(); group.order()]);
    };
    let inv = c0.inv()?;
    group
        .elements
        .iter()
        .map(|g| {
            let image = g.apply(op);
            let chi = &image.coeff(w0) * &inv;
            (image == op.scale(&chi)).then_some(chi)
        })
        .collect()
}

/// `|G|⁻¹ Σ_g χ(g)* g · op`: the part of `op` that transforms by the one-dimensional
/// representation `chi`.
pub fn project<W: Generators>(
    group: &SymmetryGroup<W>,
    op: &Poly<W>,
    chi: &[CRational],
) -> Poly<W> {
    assert_eq!(
        chi.len(),
        group.order(),
        "character vector length {} must match group order {}",
        chi.len(),
        group.order()
    );
    let mut sum = Poly::zero();
    for (g, c) in group.elements.iter().zip(chi) {
        sum = sum.add(&g.apply(op).scale(&c.conj()));
    }
    let n = Rational::from_i64(group.order() as i64);
    sum.scale(&CRational::real(Rational::one() / n))
}

/// `χ(P)=−1, χ(S)=1` for a one-dimensional representation given on every element.
pub fn character_label<W: Generators>(group: &SymmetryGroup<W>, chi: &[CRational]) -> String {
    assert_eq!(
        chi.len(),
        group.order(),
        "character vector length {} must match group order {}",
        chi.len(),
        group.order()
    );
    group
        .generators
        .iter()
        .map(|(n, g)| format!("χ({n})={}", chi[*g]).replace('-', "−"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Why an operator is not invariant.
#[derive(Debug, Clone)]
pub struct Violation<W: Generators> {
    /// Generators that move the operator.
    pub moved_by: Vec<String>,
    /// `op − R(op)`: the part outside the trivial isotypic component.
    pub breaking: Poly<W>,
    /// The non-trivial isotypic components, when the group is linear.
    pub components: Vec<Component<W>>,
}

/// `None` when `op` is invariant; otherwise which generators move it and how.
pub fn violation<W: Generators>(group: &SymmetryGroup<W>, op: &Poly<W>) -> Option<Violation<W>> {
    let moved_by: Vec<String> = group
        .generators
        .iter()
        .filter(|(_, i)| group.elements[*i].apply(op) != *op)
        .map(|(n, _)| n.clone())
        .collect();
    if moved_by.is_empty() {
        return None;
    }
    let breaking = op.sub(&reynolds(group, op));
    let components = isotypic(group, op)
        .map(|cs| cs.into_iter().filter(|c| !c.irreps.contains(&0)).collect())
        .unwrap_or_default();
    Some(Violation {
        moved_by,
        breaking,
        components,
    })
}

/// The part of an operator in one rational isotypic component: the sum of the isotypic
/// components of a Galois orbit of irreps (an orbit sums to a rational projector, so the
/// part has coefficients in ℚ(i) like the operator).
#[derive(Debug, Clone)]
pub struct Component<W: Generators> {
    /// Character-table rows in the orbit; row 0 is the trivial irrep.
    pub irreps: Vec<usize>,
    /// The irreps, written by dimension and their characters on the generators.
    pub label: String,
    pub part: Poly<W>,
}

/// Split `op` into rational isotypic components (zero components omitted). Needs a linear
/// group: with antilinear elements the right notion is corepresentations.
pub fn isotypic<W: Generators>(
    group: &SymmetryGroup<W>,
    op: &Poly<W>,
) -> Result<Vec<Component<W>>, String> {
    let table = group
        .characters
        .as_ref()
        .ok_or("isotypic decomposition needs a group of linear symmetries")?;
    let images: Vec<Poly<W>> = group.elements.iter().map(|g| g.apply(op)).collect();
    let order = Rational::from_i64(group.order() as i64);
    let mut out = Vec::new();
    for orbit in galois_orbits(table) {
        let d = Rational::from_i64(i64::from(table.degree(orbit[0])));
        let mut part = Poly::zero();
        for (g, img) in images.iter().enumerate() {
            let mut sum = weyl_num::Cyclotomic::zero(table.n);
            for i in &orbit {
                sum = &sum + &table.value(*i, g as u32).conj();
            }
            let coeff = sum
                .as_rational()
                .ok_or("a Galois orbit of characters did not sum to a rational number")?;
            if !coeff.is_zero() {
                part = part.add(&img.scale(&CRational::real(&(&d * &coeff) / &order)));
            }
        }
        if !part.is_zero() {
            out.push(Component {
                label: orbit
                    .iter()
                    .map(|i| irrep_label(group, *i))
                    .collect::<Vec<_>>()
                    .join(" ⊕ "),
                irreps: orbit,
                part,
            });
        }
    }
    Ok(out)
}

/// `dim d, χ(P)=…, χ(S)=…`, or `trivial`.
pub fn irrep_label<W: Generators>(group: &SymmetryGroup<W>, i: usize) -> String {
    let Some(table) = &group.characters else {
        return format!("Γ{i}");
    };
    if i == 0 {
        return "trivial".into();
    }
    let chars: Vec<String> = group
        .generators
        .iter()
        .map(|(n, g)| format!("χ({n})={}", table.value(i, *g as u32)))
        .collect();
    match table.degree(i) {
        1 => chars.join(", "),
        d => format!("dim {d}: {}", chars.join(", ")),
    }
}

fn galois_orbits(table: &weyl_topo::CharacterTable) -> Vec<Vec<usize>> {
    let n = table.n as i64;
    let mut seen = vec![false; table.n_irreps()];
    let mut out = Vec::new();
    for i in 0..table.n_irreps() {
        if seen[i] {
            continue;
        }
        let mut orbit = Vec::new();
        for k in (1..=n.max(1)).filter(|k| gcd(*k, n) == 1) {
            let Some(row) = table.chars[i]
                .iter()
                .map(|c| c.galois(k))
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            if let Some(j) = table.chars.iter().position(|r| *r == row)
                && !seen[j]
            {
                seen[j] = true;
                orbit.push(j);
            }
        }
        orbit.sort_unstable();
        out.push(orbit);
    }
    out
}

fn gcd(a: i64, b: i64) -> i64 {
    if b == 0 { a.abs() } else { gcd(b, a % b) }
}

// ---------------------------------------------------------------------------------------
// The invariant subspace.
// ---------------------------------------------------------------------------------------

type Coord<W> = (W, bool);
type RealVec<W> = BTreeMap<Coord<W>, Rational>;

fn to_real<W: Generators>(op: &Poly<W>) -> RealVec<W> {
    let mut v = BTreeMap::new();
    for (w, c) in op.terms() {
        if !c.re.is_zero() {
            v.insert((w.clone(), false), c.re.clone());
        }
        if !c.im.is_zero() {
            v.insert((w.clone(), true), c.im.clone());
        }
    }
    v
}

fn from_real<W: Generators>(v: &RealVec<W>) -> Poly<W> {
    let mut op = Poly::zero();
    for ((w, im), x) in v {
        let c = if *im {
            CRational::new(Rational::zero(), x.clone())
        } else {
            CRational::real(x.clone())
        };
        op.add_term(w.clone(), &c);
    }
    op
}

/// `v -= k · r`.
fn axpy<W: Generators>(v: &mut RealVec<W>, k: &Rational, r: &RealVec<W>) {
    for (coord, x) in r {
        let entry = v.entry(coord.clone()).or_insert_with(Rational::zero);
        *entry = &*entry - &(k * x);
        if entry.is_zero() {
            v.remove(coord);
        }
    }
}

/// A basis of Hermitian invariant operators, in reduced row-echelon form over ℚ: each
/// element has coefficient 1 on its pivot term, which no other element contains.
#[derive(Debug, Clone)]
pub struct InvariantBasis<W: Generators> {
    rows: Vec<RealVec<W>>,
    pivots: Vec<Coord<W>>,
    /// The operators as inserted: the basis reported to users.
    originals: Vec<Poly<W>>,
    /// Each row as a combination of `originals`.
    transforms: Vec<Vec<Rational>>,
}

impl<W: Generators> Default for InvariantBasis<W> {
    fn default() -> Self {
        Self {
            rows: Vec::new(),
            pivots: Vec::new(),
            originals: Vec::new(),
            transforms: Vec::new(),
        }
    }
}

fn axpy_vec(v: &mut Vec<Rational>, k: &Rational, x: &[Rational]) {
    if v.len() < x.len() {
        v.resize(x.len(), Rational::zero());
    }
    for (vi, xi) in v.iter_mut().zip(x) {
        *vi = &*vi - &(k * xi);
    }
}

impl<W: Generators> InvariantBasis<W> {
    /// The Hermitian invariants in the real span of the `G`-orbit of the monomials of
    /// `seed`: the couplings the symmetry allows among operators of that shape.
    pub fn spanned_by(group: &SymmetryGroup<W>, seed: &Poly<W>) -> Self {
        let mut basis = Self::default();
        for (w, _) in seed.terms() {
            for c in [CRational::one(), CRational::i()] {
                let t = Poly::monomial(w.clone(), c);
                let h = t.add(&t.adjoint()).scale(&CRational::ratio(1, 2));
                basis.insert(&reynolds(group, &h));
            }
        }
        basis
    }

    /// Add an operator to the span; returns whether the span grew.
    pub fn insert(&mut self, op: &Poly<W>) -> bool {
        let mut v = to_real(op);
        let n = self.originals.len();
        let mut t = vec![Rational::zero(); n + 1];
        t[n] = Rational::one();
        for ((row, pivot), tr) in self.rows.iter().zip(&self.pivots).zip(&self.transforms) {
            if let Some(k) = v.get(pivot).cloned() {
                axpy(&mut v, &k, row);
                axpy_vec(&mut t, &k, tr);
            }
        }
        let Some((pivot, lead)) = v.iter().next().map(|(p, x)| (p.clone(), x.clone())) else {
            return false;
        };
        let inv = lead.inv().expect("a non-zero leading entry");
        for x in v.values_mut() {
            *x = &*x * &inv;
        }
        for x in &mut t {
            *x = &*x * &inv;
        }
        for (row, tr) in self.rows.iter_mut().zip(&mut self.transforms) {
            if let Some(k) = row.get(&pivot).cloned() {
                axpy(row, &k, &v);
                axpy_vec(tr, &k, &t);
            }
        }
        self.originals.push(op.clone());
        // Keep the rows ordered by pivot.
        let at = self.pivots.partition_point(|p| *p < pivot);
        self.pivots.insert(at, pivot);
        self.rows.insert(at, v);
        self.transforms.insert(at, t);
        true
    }

    /// The operators in the order they were inserted (each one that grew the span): the
    /// basis [`InvariantBasis::coordinates`] refers to.
    pub fn originals(&self) -> &[Poly<W>] {
        &self.originals
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The `k`-th inserted operator.
    pub fn element(&self, k: usize) -> Poly<W> {
        self.originals[k].clone()
    }

    pub fn elements(&self) -> Vec<Poly<W>> {
        self.originals.clone()
    }

    /// The real coefficients of `op` in the inserted operators; `Err` with the remainder
    /// when `op` lies outside the span (not invariant, not Hermitian, or not of this
    /// shape).
    pub fn coordinates(&self, op: &Poly<W>) -> Result<Vec<Rational>, Poly<W>> {
        let mut v = to_real(op);
        let mut coords = vec![Rational::zero(); self.originals.len()];
        for ((row, pivot), tr) in self.rows.iter().zip(&self.pivots).zip(&self.transforms) {
            let k = v.get(pivot).cloned().unwrap_or_else(Rational::zero);
            if !k.is_zero() {
                axpy(&mut v, &k, row);
                // op ∋ k·row, and row = Σ tr_j · original_j.
                let minus_k = &Rational::zero() - &k;
                axpy_vec(&mut coords, &minus_k, tr);
            }
        }
        if v.is_empty() {
            Ok(coords)
        } else {
            Err(from_real(&v))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::Auto;
    use weyl_canonical::FermiWord;

    // Modes: 0 = c↑₁, 1 = c↓₁, 2 = c↑₂, 3 = c↓₂.
    fn c(m: u32) -> Poly<FermiWord> {
        FermiWord::base(m)
    }
    fn cd(m: u32) -> Poly<FermiWord> {
        c(m).adjoint()
    }
    fn n(m: u32) -> Poly<FermiWord> {
        cd(m).mul(&c(m))
    }
    fn q(a: i64, b: i64) -> CRational {
        CRational::ratio(a, b)
    }

    fn dimer_group() -> SymmetryGroup<FermiWord> {
        let p = Auto::new([(0, c(2)), (2, c(0)), (1, c(3)), (3, c(1))], false).unwrap();
        let s = Auto::new(
            [(0, c(1)), (1, c(0).neg()), (2, c(3)), (3, c(2).neg())],
            false,
        )
        .unwrap();
        SymmetryGroup::generate("𝒢", vec![("P".into(), p), ("S".into(), s)]).unwrap()
    }

    fn hopping() -> Poly<FermiWord> {
        let mut t = Poly::zero();
        for (a, b) in [(0, 2), (1, 3)] {
            t = t.add(&cd(a).mul(&c(b))).add(&cd(b).mul(&c(a)));
        }
        t.neg()
    }

    fn hubbard() -> Poly<FermiWord> {
        n(0).mul(&n(1)).add(&n(2).mul(&n(3)))
    }

    /// `S₁·S₂ − n₁n₂/4` for the dimer, written out in modes.
    fn heisenberg() -> Poly<FermiWord> {
        let sz = |up: u32, dn: u32| n(up).sub(&n(dn)).scale(&q(1, 2));
        let sp = |up: u32, dn: u32| cd(up).mul(&c(dn));
        let ntot = |up: u32, dn: u32| n(up).add(&n(dn));
        let flip = sp(0, 1)
            .mul(&sp(2, 3).adjoint())
            .add(&sp(0, 1).adjoint().mul(&sp(2, 3)));
        sz(0, 1)
            .mul(&sz(2, 3))
            .add(&flip.scale(&q(1, 2)))
            .sub(&ntot(0, 1).mul(&ntot(2, 3)).scale(&q(1, 4)))
    }

    #[test]
    fn hubbard_dimer_is_invariant() {
        let g = dimer_group();
        let h = hopping().add(&hubbard());
        assert!(is_invariant(&g, &h));
        assert_eq!(reynolds(&g, &h), h);
        assert!(violation(&g, &h).is_none());
    }

    #[test]
    fn symmetry_breaking_terms_are_reported() {
        let g = dimer_group();
        // A Zeeman field on site 1 only breaks both P and S.
        let zeeman = n(0).sub(&n(1));
        let v = violation(&g, &zeeman).expect("not invariant");
        assert_eq!(v.moved_by, vec!["P".to_string(), "S".to_string()]);
        assert_eq!(v.breaking, zeeman);
        // The parts recombine to the operator, and none is trivial.
        let parts = isotypic(&g, &zeeman).unwrap();
        let sum = parts.iter().fold(Poly::zero(), |acc, c| acc.add(&c.part));
        assert_eq!(sum, zeeman);
        assert!(parts.iter().all(|c| !c.irreps.contains(&0)));
        // A staggered chemical potential breaks only P.
        let stagger = n(0).add(&n(1)).sub(&n(2)).sub(&n(3));
        assert_eq!(
            violation(&g, &stagger).unwrap().moved_by,
            vec!["P".to_string()]
        );
    }

    #[test]
    fn superexchange_has_one_reduced_coefficient() {
        let g = dimer_group();
        let j = heisenberg();
        assert!(is_invariant(&g, &j));
        let basis = InvariantBasis::spanned_by(&g, &j);
        assert!(!basis.is_empty());
        let coords = basis.coordinates(&j).expect("invariant and Hermitian");
        assert!(coords.iter().any(|x| !x.is_zero()));
        // J(S₁·S₂ − n₁n₂/4) with J = 4t²/U, t = 1, U = 8: J = 1/2.
        let jeff = j.scale(&q(1, 2));
        let scaled = basis.coordinates(&jeff).unwrap();
        for (a, b) in coords.iter().zip(&scaled) {
            assert_eq!(&(a * &Rational::new_i64(1, 2).unwrap()), b);
        }
        // An operator that breaks the symmetry is not in the invariant span.
        assert!(basis.coordinates(&n(0)).is_err());
    }

    #[test]
    fn invariant_basis_of_one_body_terms() {
        let g = dimer_group();
        // Orbit of c†↑₁ c↑₂ under 𝒢 spans the hoppings; the Hermitian invariants among them
        // are the real hopping and the current (i(c†₁c₂ − h.c.)), which P sends to minus
        // itself, so one invariant survives.
        let basis = InvariantBasis::spanned_by(&g, &cd(0).mul(&c(2)));
        assert_eq!(basis.len(), 1);
        assert!(basis.coordinates(&hopping()).is_ok());
        // On-site terms: the total density.
        let basis = InvariantBasis::spanned_by(&g, &n(0));
        assert_eq!(basis.len(), 1);
        let ntot = n(0).add(&n(1)).add(&n(2)).add(&n(3));
        assert!(basis.coordinates(&ntot).is_ok());
    }

    #[test]
    fn coordinates_refer_to_the_inserted_operators() {
        let mut basis = InvariantBasis::default();
        let ntot = n(0).add(&n(1)).add(&n(2)).add(&n(3));
        // Overlapping operators: the reduced rows differ from what was inserted.
        let a = ntot.add(&hopping());
        let b = hopping().scale(&q(2, 1));
        assert!(basis.insert(&a));
        assert!(basis.insert(&b));
        assert!(!basis.insert(&ntot));
        let op = ntot.scale(&q(3, 1)).add(&hopping().scale(&q(-1, 2)));
        let k = basis.coordinates(&op).unwrap();
        let rebuilt = a
            .scale(&CRational::real(k[0].clone()))
            .add(&b.scale(&CRational::real(k[1].clone())));
        assert_eq!(rebuilt, op);
    }
}
