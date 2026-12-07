//! SU(2) spin rotations acting on fermion modes paired into doublets `(c↑_i, c↓_i)`.
//!
//! The total spin `S⁺ = Σ_i c†↑_i c↓_i`, `S^z = ½ Σ_i (n↑_i − n↓_i)` generates the action
//! on operators by commutators. An operator is invariant (rank 0) when it commutes with
//! `S⁺`, `S⁻` and `S^z`; otherwise its spherical-tensor content is read off from how many
//! times `ad_{S⁺}` can act on each `ΔS^z` component before it vanishes.
//!
//! On a subspace `P` closed under SU(2) the states split as `⊕_j V_j ⊗ M_j`, with
//! multiplicity `m_j = #(S^z = j) − #(S^z = j + 1)`. A finite group `H` commuting with the
//! spin acts on each multiplicity space `M_j` with character
//! `χ_j(h) = tr_{S^z = j} h − tr_{S^z = j+1} h`, and the operators commuting with both are
//! `⊕_j End_H(M_j)`, of dimension `Σ_j |H|⁻¹ Σ_h |χ_j(h)|²`.

use std::collections::BTreeMap;

use weyl_canonical::{CRational, FermiPoly, FermiWord, OperatorAlgebra};
use weyl_num::Rational;

use crate::action::Auto;
use crate::fock::Occupation;
use crate::group::SymmetryGroup;

/// Modes paired into spin doublets `(up, down)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Doublets(pub Vec<(u32, u32)>);

impl Doublets {
    /// `S⁺ = Σ c†↑ c↓`.
    pub fn s_plus(&self) -> FermiPoly {
        self.0.iter().fold(FermiPoly::zero(), |acc, &(u, d)| {
            acc.add(&FermiPoly::hop(u, d))
        })
    }

    /// `S⁻ = (S⁺)†`.
    pub fn s_minus(&self) -> FermiPoly {
        self.s_plus().adjoint()
    }

    /// `S^z = ½ Σ (n↑ − n↓)`.
    pub fn s_z(&self) -> FermiPoly {
        self.0
            .iter()
            .fold(FermiPoly::zero(), |acc, &(u, d)| {
                acc.add(&FermiPoly::number(u).sub(&FermiPoly::number(d)))
            })
            .scale(&CRational::ratio(1, 2))
    }

    /// `2 S^z` of an occupation basis state.
    pub fn two_sz(&self, occ: Occupation) -> i64 {
        self.0
            .iter()
            .map(|&(u, d)| i64::from((occ >> u & 1) as u8) - i64::from((occ >> d & 1) as u8))
            .sum()
    }

    /// `2 ΔS^z` of a word: what it adds to `2 S^z`.
    pub fn two_delta_sz(&self, word: &FermiWord) -> i64 {
        word.charge_change(|m| {
            if self.0.iter().any(|&(u, _)| u == m) {
                1
            } else if self.0.iter().any(|&(_, d)| d == m) {
                -1
            } else {
                0
            }
        })
    }

    /// The modes are distinct, fit in `u64` occupations, and `S⁺, S⁻, S^z` close into su(2): `[S⁺, S⁻] = 2 S^z`.
    pub fn check(&self) -> Result<(), String> {
        let mut seen = std::collections::BTreeSet::new();
        for &(u, d) in &self.0 {
            if u >= 64 || d >= 64 {
                return Err("spin doublet mode index must be < 64".into());
            }
            if !seen.insert(u) || !seen.insert(d) {
                return Err("a mode appears in two spin doublets".into());
            }
        }
        Ok(())
    }

    /// Whether `op` commutes with the whole spin algebra.
    pub fn commutes(&self, op: &FermiPoly) -> bool {
        [self.s_plus(), self.s_minus(), self.s_z()]
            .iter()
            .all(|s| comm(s, op).is_zero())
    }

    /// Whether the automorphism `g` commutes with every spin rotation.
    pub fn commutes_with_auto(&self, g: &Auto<FermiWord>) -> bool {
        !g.is_antilinear()
            && g.apply(&self.s_plus()) == self.s_plus()
            && g.apply(&self.s_z()) == self.s_z()
    }
}

fn comm(a: &FermiPoly, b: &FermiPoly) -> FermiPoly {
    a.mul(b).sub(&b.mul(a))
}

/// The spherical-tensor ranks present in `op` under the spin rotations, in doubled units
/// `(2 ΔS^z, 2 k)` so half-integer spinor operators (e.g. `c†_↑` with `2 ΔS^z = 1, 2k = 1`)
/// are represented without truncation. `{ (0, 0) }` holds iff `op` is invariant.
pub fn tensor_ranks_doubled(doublets: &Doublets, op: &FermiPoly) -> BTreeMap<i64, u32> {
    let mut by_q: BTreeMap<i64, FermiPoly> = BTreeMap::new();
    for (word, c) in op.terms() {
        let q2 = doublets.two_delta_sz(word);
        let term = FermiPoly::monomial(word.clone(), c.clone());
        let slot = by_q.entry(q2).or_insert_with(FermiPoly::zero);
        *slot = slot.add(&term);
    }
    let sp = doublets.s_plus();
    let mut out = BTreeMap::new();
    for (q2, mut part) in by_q {
        if part.is_zero() {
            continue;
        }
        let mut n = 0i64;
        while !part.is_zero() && n < 64 {
            part = comm(&sp, &part);
            n += 1;
        }
        let k2 = (q2 + 2 * (n - 1)).max(q2.abs()) as u32;
        out.insert(q2, k2);
    }
    out
}

/// The spherical-tensor ranks present in `op` under the spin rotations: `{0}` exactly when
/// it is invariant. Each `ΔS^z = q` component holds ranks `k ≥ |q|`; the highest is
/// `q + n − 1`, where `ad_{S⁺}ⁿ` is the first power that kills the component. The result
/// lists, for each `q`, that highest rank (for integer-spin operators; use
/// [`tensor_ranks_doubled`] for half-integer spinors).
pub fn tensor_ranks(doublets: &Doublets, op: &FermiPoly) -> BTreeMap<i64, u32> {
    let mut out = BTreeMap::new();
    for (q2, k2) in tensor_ranks_doubled(doublets, op) {
        let q = q2 / 2;
        let k = k2.div_ceil(2);
        out.entry(q)
            .and_modify(|prev: &mut u32| *prev = (*prev).max(k))
            .or_insert(k);
    }
    out
}

/// The SU(2) content of a spin-closed subspace and the operators allowed on it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpinContent {
    /// `(2j, m_j)` for every spin that occurs.
    pub multiplicities: Vec<(u32, u64)>,
    /// `dim End_{SU(2) × H}(P)`.
    pub commutant: u64,
    /// `|H|`: the elements of the finite group that commute with the spin.
    pub finite_order: usize,
}

impl SpinContent {
    /// `2·0 ⊕ 2·½ ⊕ 1`.
    pub fn decomposition(&self) -> String {
        let spin = |j2: u32| {
            if j2.is_multiple_of(2) {
                (j2 / 2).to_string()
            } else if j2 == 1 {
                "½".to_string()
            } else {
                format!("{j2}/2")
            }
        };
        self.multiplicities
            .iter()
            .map(|&(j2, m)| {
                if m == 1 {
                    spin(j2)
                } else {
                    format!("{m}·{}", spin(j2))
                }
            })
            .collect::<Vec<_>>()
            .join(" ⊕ ")
    }
}

fn closed_under(op: &FermiPoly, states: &[Occupation]) -> bool {
    states.iter().all(|&s| {
        let mut image: BTreeMap<Occupation, CRational> = BTreeMap::new();
        for (o, c) in op.apply(s) {
            let slot = image.entry(o).or_insert_with(CRational::zero);
            *slot = &*slot + &c;
        }
        image
            .into_iter()
            .all(|(o, c)| c.is_zero() || states.binary_search(&o).is_ok())
    })
}

/// `tr_S g` over the occupation states `S`, which `g` must leave invariant.
fn trace(
    g: &Auto<FermiWord>,
    sector: &[Occupation],
    all: &[Occupation],
) -> Result<CRational, String> {
    let mut tr = CRational::zero();
    for &s in sector {
        let image = g.apply(&crate::fock::state_word(s));
        for (o, c) in crate::fock::on_vacuum(&image) {
            if all.binary_search(&o).is_err() {
                return Err("the subspace is not invariant under the group".into());
            }
            if o == s {
                tr = &tr + &c;
            }
        }
    }
    Ok(tr)
}

/// The SU(2) multiplicities on `P` and `dim End(P)` commuting with the spin rotations and
/// with the elements of `group` that commute with them. Elements that do not (for example
/// a spin rotation by π, already inside SU(2)) are left out, which can only enlarge the
/// commutant: the count stays an upper bound on the couplings allowed.
pub fn spin_content(
    doublets: &Doublets,
    group: Option<&SymmetryGroup<FermiWord>>,
    states: &[Occupation],
) -> Result<SpinContent, String> {
    spin_content_weighted(doublets, group, states, None)
}

/// [`spin_content`] with `commutant` replaced by the number of operators on `P` that
/// commute with the spin rotations and satisfy `h·O = ψ(h) O` for the elements `h` of
/// `group` that commute with them: `Σ_j |H|⁻¹ Σ_h ψ(h)* |χ_j(h)|²`, with `ψ` given on every
/// element of `group`.
pub fn spin_covariant_dimension(
    doublets: &Doublets,
    group: &SymmetryGroup<FermiWord>,
    states: &[Occupation],
    psi: &[CRational],
) -> Result<u64, String> {
    Ok(spin_content_weighted(doublets, Some(group), states, Some(psi))?.commutant)
}

fn spin_content_weighted(
    doublets: &Doublets,
    group: Option<&SymmetryGroup<FermiWord>>,
    states: &[Occupation],
    psi: Option<&[CRational]>,
) -> Result<SpinContent, String> {
    doublets.check()?;
    let mut states = states.to_vec();
    states.sort_unstable();
    if states.windows(2).any(|w| w[0] == w[1]) {
        return Err("duplicate occupation state in basis".into());
    }
    if let (Some(g), Some(p)) = (group, psi)
        && p.len() != g.elements.len()
    {
        return Err(format!(
            "character has {} entries for a group of order {}",
            p.len(),
            g.elements.len()
        ));
    }
    if !closed_under(&doublets.s_plus(), &states) || !closed_under(&doublets.s_minus(), &states) {
        return Err("the subspace is not closed under spin rotations".into());
    }
    let identity = Auto::identity();
    let one = CRational::one();
    let elements: Vec<(&Auto<FermiWord>, &CRational)> = match group {
        Some(g) => g
            .elements
            .iter()
            .enumerate()
            .filter(|(_, e)| doublets.commutes_with_auto(e))
            .map(|(i, e)| (e, psi.map_or(&one, |p| &p[i])))
            .collect(),
        None => vec![(&identity, &one)],
    };
    let mut by_sz: BTreeMap<i64, Vec<Occupation>> = BTreeMap::new();
    for &s in &states {
        by_sz.entry(doublets.two_sz(s)).or_default().push(s);
    }
    let order = Rational::from_i64(elements.len() as i64);
    let mut multiplicities = Vec::new();
    let mut commutant = Rational::zero();
    let empty = Vec::new();
    for (&two_j, sector) in by_sz.range(0..) {
        let above = by_sz.get(&(two_j + 2)).unwrap_or(&empty);
        let m = sector.len() as i64 - above.len() as i64;
        if m < 0 {
            return Err("the S^z multiplicities do not come from SU(2) multiplets".into());
        }
        if m == 0 {
            continue;
        }
        multiplicities.push((two_j as u32, m as u64));
        let mut sum = CRational::zero();
        for (g, weight) in &elements {
            let chi = &trace(g, sector, &states)? - &trace(g, above, &states)?;
            let norm = CRational::real(&(&chi.re * &chi.re) + &(&chi.im * &chi.im));
            sum = &sum + &(&weight.conj() * &norm);
        }
        if !sum.im.is_zero() {
            return Err(format!("a multiplicity {sum}/|H| is not real"));
        }
        commutant = &commutant + &(&sum.re / &order);
    }
    if !commutant.is_integer() || commutant < Rational::zero() {
        return Err(format!(
            "Σ ⟨χ_j, χ_j⟩ = {commutant} is not an integer: a character is wrong"
        ));
    }
    let commutant = commutant
        .to_string()
        .parse()
        .map_err(|_| format!("{commutant} is out of range"))?;
    Ok(SpinContent {
        multiplicities,
        commutant,
        finite_order: elements.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::Generators;

    fn c(m: u32) -> FermiPoly {
        FermiWord::base(m)
    }

    fn n(m: u32) -> FermiPoly {
        FermiPoly::number(m)
    }

    fn dimer() -> Doublets {
        Doublets(vec![(0, 1), (2, 3)])
    }

    #[test]
    fn ranks_of_spin_operators() {
        let d = dimer();
        // Hubbard U and hopping are scalars.
        assert_eq!(tensor_ranks(&d, &n(0).mul(&n(1))), BTreeMap::from([(0, 0)]));
        let hop = FermiPoly::hop(0, 2).add(&FermiPoly::hop(1, 3));
        let hop = hop.add(&hop.adjoint());
        assert!(d.commutes(&hop));
        // A Zeeman field is a vector.
        assert!(!d.commutes(&d.s_z()));
        assert_eq!(tensor_ranks(&d, &d.s_z()), BTreeMap::from([(0, 1)]));
        assert_eq!(tensor_ranks(&d, &d.s_plus()), BTreeMap::from([(1, 1)]));
        // S^z_1 S^z_2 = (rank 0) + (rank 2).
        let sz = |u: u32, dn: u32| n(u).sub(&n(dn));
        assert_eq!(
            tensor_ranks(&d, &sz(0, 1).mul(&sz(2, 3))),
            BTreeMap::from([(0, 2)])
        );
    }

    #[test]
    fn hubbard_dimer_spin_content() {
        let h0 = n(0).mul(&n(1)).add(&n(2).mul(&n(3)));
        let p0 = crate::fock::ground_space(&h0, 4).unwrap();
        let d = dimer();
        // Alone, SU(2): N = 0 singlet, N = 1 two doublets, N = 2 singlet ⊕ triplet.
        let alone = spin_content(&d, None, &p0).unwrap();
        assert_eq!(alone.multiplicities, vec![(0, 2), (1, 2), (2, 1)]);
        assert_eq!(alone.decomposition(), "2·0 ⊕ 2·½ ⊕ 1");
        assert_eq!(alone.commutant, 4 + 4 + 1);
        // With the site swap P and the spin flip S: S and S³ lie in SU(2) and drop out;
        // e, S² = (−1)^N, P, P S² act on the multiplicity spaces.
        let p = Auto::new([(0, c(2)), (2, c(0)), (1, c(3)), (3, c(1))], false).unwrap();
        let s = Auto::new(
            [(0, c(1)), (1, c(0).neg()), (2, c(3)), (3, c(2).neg())],
            false,
        )
        .unwrap();
        let g = SymmetryGroup::generate("𝒢", vec![("P".into(), p), ("S".into(), s)]).unwrap();
        let both = spin_content(&d, Some(&g), &p0).unwrap();
        assert_eq!(both.finite_order, 4);
        // Singlets: P and (−1)^N trivial, 2² = 4; doublets c†↑₁, c†↑₂ split by P: 1 + 1;
        // the triplet: 1.
        assert_eq!(both.commutant, 4 + 2 + 1);
        // The finite group alone allows 13.
        assert_eq!(crate::fock::commutant_dimension(&g, &p0).unwrap(), 13);
    }

    #[test]
    fn operators_odd_under_the_site_swap_on_the_dimer() {
        let p = Auto::new([(0, c(2)), (2, c(0)), (1, c(3)), (3, c(1))], false).unwrap();
        let s = Auto::new(
            [(0, c(1)), (1, c(0).neg()), (2, c(3)), (3, c(2).neg())],
            false,
        )
        .unwrap();
        let g = SymmetryGroup::generate("𝒢", vec![("P".into(), p), ("S".into(), s)]).unwrap();
        // The staggered potential transforms by χ(P) = −1, χ(S) = 1.
        let stagger = n(0).add(&n(1)).sub(&n(2)).sub(&n(3));
        let psi = crate::character_of(&g, &stagger).expect("an eigen-operator of 𝒢");
        assert_eq!(crate::character_label(&g, &psi), "χ(P)=−1, χ(S)=1");
        assert_eq!(
            crate::project(&g, &n(0), &psi),
            stagger.scale(&CRational::ratio(1, 4))
        );
        assert_eq!(crate::character_of(&g, &n(0)), None);
        let d = dimer();
        // No double occupancy: the two spin-½ multiplets (bonding, antibonding) have
        // P = ±1, so a spin-invariant P-odd operator maps one to the other: 2 of them. The
        // singlets (vacuum, N = 2) both have P = +1 and the triplet is alone: none there.
        let h0 = n(0).mul(&n(1)).add(&n(2).mul(&n(3)));
        let p0 = crate::fock::ground_space(&h0, 4).unwrap();
        assert_eq!(spin_covariant_dimension(&d, &g, &p0, &psi).unwrap(), 2);
        // Half filling: singlet (P = +1) ⊕ triplet (P = −1), nothing P-odd commutes with
        // spin, so V_δ and every odd order in δ vanish there. Without spin there is room.
        let n_total = n(0).add(&n(1)).add(&n(2)).add(&n(3));
        let half = h0.sub(&n_total.scale(&CRational::ratio(1, 2)));
        let p0 = crate::fock::ground_space(&half, 4).unwrap();
        assert_eq!(p0.len(), 4);
        assert_eq!(spin_covariant_dimension(&d, &g, &p0, &psi).unwrap(), 0);
        assert!(crate::fock::covariant_dimension(&g, &p0, &psi).unwrap() > 0);
    }

    #[test]
    fn a_subspace_that_breaks_spin_is_refused() {
        let d = dimer();
        assert!(spin_content(&d, None, &[0b0001]).is_err());
    }
}
