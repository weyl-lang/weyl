//! A symmetry group acting on the Fock space of finitely many fermion modes.
//!
//! An automorphism of the mode algebra that fixes the vacuum acts on states by
//! `g · c†_{a}…c†_{b}|0⟩ = (g c†_{a})…(g c†_{b})|0⟩`. On a `G`-invariant subspace `P` with
//! character `χ`, the operators commuting with `G` form `End_G(P) ≅ ⊕_ρ M_{m_ρ}(ℂ)`, of
//! dimension `Σ_ρ m_ρ² = |G|⁻¹ Σ_g |χ(g)|²`. This is how many independent Hermitian
//! couplings a symmetric effective Hamiltonian can have on `P`, and it is known before
//! any expansion is done.

use weyl_canonical::{CRational, FermiPoly, FermiWord, OperatorAlgebra};
use weyl_num::Rational;

use crate::group::SymmetryGroup;

/// A Fock basis state: bit `m` set means mode `m` is occupied.
pub type Occupation = u64;

/// `|occ⟩ = c†_{m₁} c†_{m₂} … |0⟩` with `m₁ < m₂ < …`, as an operator applied to the vacuum.
pub(crate) fn state_word(occ: Occupation) -> FermiPoly {
    (0..64u32)
        .filter(|m| occ >> m & 1 == 1)
        .fold(FermiPoly::identity(), |acc, m| {
            acc.mul(&FermiPoly::create(m))
        })
}

/// The components of `op |0⟩` on the Fock basis.
pub(crate) fn on_vacuum(op: &FermiPoly) -> Vec<(Occupation, CRational)> {
    let mut out = Vec::new();
    for (word, c) in op.terms() {
        if !word.annihilators().is_empty() || word.creators().iter().any(|&m| m >= 64) {
            continue;
        }
        let occ = word
            .creators()
            .iter()
            .fold(0u64, |acc, m| acc | (1u64 << m));
        // The normal form orders creators like `state_word`, up to a sign it records.
        let reference = state_word(occ);
        let (ref_word, ref_c) = reference
            .terms()
            .next()
            .expect("a non-empty product of creators");
        debug_assert_eq!(ref_word, word);
        out.push((occ, c * &ref_c.inv().expect("±1")));
    }
    out
}

fn creators_only(word: &FermiWord) -> bool {
    word.annihilators().is_empty()
}

/// `⟨out| op |inp⟩`.
pub fn matrix_element(op: &FermiPoly, out: Occupation, inp: Occupation) -> CRational {
    on_vacuum(&op.mul(&state_word(inp)))
        .into_iter()
        .find(|(o, _)| *o == out)
        .map_or_else(CRational::zero, |(_, c)| c)
}

/// The states of lowest energy when `h0` is diagonal in the occupation basis; `None`
/// when it is not (or has a complex diagonal).
pub fn ground_space(h0: &FermiPoly, n_modes: u32) -> Option<Vec<Occupation>> {
    if !h0.terms().all(|(w, _)| w.creators() == w.annihilators()) || n_modes > 20 {
        return None;
    }
    let mut energies = Vec::with_capacity(1 << n_modes);
    for occ in 0..(1u64 << n_modes) {
        let e = matrix_element(h0, occ, occ);
        if !e.im.is_zero() {
            return None;
        }
        energies.push((occ, e.re));
    }
    let min = energies.iter().map(|(_, e)| e.clone()).min()?;
    Some(
        energies
            .into_iter()
            .filter(|(_, e)| *e == min)
            .map(|(o, _)| o)
            .collect(),
    )
}

/// `χ(g) = Σ_{s∈P} ⟨s| g |s⟩` for every element, after checking that `P` is invariant.
pub fn character(
    group: &SymmetryGroup<FermiWord>,
    states: &[Occupation],
) -> Result<Vec<CRational>, String> {
    if group.has_antilinear() {
        return Err("a Fock-space character needs a group of linear symmetries".into());
    }
    let mut sorted = states.to_vec();
    sorted.sort_unstable();
    if sorted.windows(2).any(|w| w[0] == w[1]) {
        return Err("duplicate occupation state in basis".into());
    }
    let states = &sorted[..];
    let mut chi = Vec::with_capacity(group.order());
    for g in &group.elements {
        let mut trace = CRational::zero();
        for &s in states {
            let image = g.apply(&state_word(s));
            if !image.terms().all(|(w, _)| creators_only(w)) {
                return Err("a group element does not fix the vacuum".into());
            }
            for (o, c) in on_vacuum(&image) {
                if states.binary_search(&o).is_err() {
                    return Err("the subspace is not invariant under the group".into());
                }
                if o == s {
                    trace = &trace + &c;
                }
            }
        }
        chi.push(trace);
    }
    Ok(chi)
}

/// `dim End_G(P) = |G|⁻¹ Σ_g |χ(g)|²`: the number of independent Hermitian operators on
/// `P` that commute with the group.
pub fn commutant_dimension(
    group: &SymmetryGroup<FermiWord>,
    states: &[Occupation],
) -> Result<u64, String> {
    let chi = character(group, states)?;
    let sum = chi.iter().fold(Rational::zero(), |acc, c| {
        &acc + &(&(&c.re * &c.re) + &(&c.im * &c.im))
    });
    let dim = &sum / &Rational::from_i64(group.order() as i64);
    if !dim.is_integer() {
        return Err(format!(
            "⟨χ, χ⟩ = {dim} is not an integer: the character is wrong"
        ));
    }
    dim.to_string()
        .parse()
        .map_err(|_| format!("⟨χ, χ⟩ = {dim} is out of range"))
}

/// `dim Hom_G(P, P ⊗ ψ) = |G|⁻¹ Σ_g ψ(g)* |χ(g)|²`: the number of independent operators on
/// `P` with `g·O = ψ(g) O`. For a real `ψ` the space is closed under `†`, so this also
/// counts Hermitian ones. Zero means an operator transforming by `ψ` vanishes on `P`.
pub fn covariant_dimension(
    group: &SymmetryGroup<FermiWord>,
    states: &[Occupation],
    psi: &[CRational],
) -> Result<u64, String> {
    if psi.len() != group.order() {
        return Err(format!(
            "character has {} entries for a group of order {}",
            psi.len(),
            group.order()
        ));
    }
    let chi = character(group, states)?;
    let sum = chi.iter().zip(psi).fold(CRational::zero(), |acc, (c, p)| {
        let norm = CRational::real(&(&c.re * &c.re) + &(&c.im * &c.im));
        &acc + &(&p.conj() * &norm)
    });
    let dim = &sum.re / &Rational::from_i64(group.order() as i64);
    if !sum.im.is_zero() || !dim.is_integer() || dim < Rational::zero() {
        return Err(format!(
            "the multiplicity {sum}/|G| is not a natural number"
        ));
    }
    dim.to_string()
        .parse()
        .map_err(|_| format!("the multiplicity {dim} is out of range"))
}

/// The real dimension of the span of `ops` restricted to `P` (as matrices `P → P`).
pub fn rank_on(ops: &[FermiPoly], states: &[Occupation]) -> usize {
    let mut rows: Vec<Vec<Rational>> = Vec::new();
    let mut pivots: Vec<usize> = Vec::new();
    let index: std::collections::HashMap<Occupation, usize> =
        states.iter().enumerate().map(|(k, s)| (*s, k)).collect();
    let n = states.len();
    for op in ops {
        // Column by column: one application of `op` per input state.
        let mut v = vec![Rational::zero(); 2 * n * n];
        for (col, &i) in states.iter().enumerate() {
            for (o, c) in op.apply(i) {
                if let Some(&row) = index.get(&o) {
                    let at = 2 * (col * n + row);
                    v[at] = &v[at] + &c.re;
                    v[at + 1] = &v[at + 1] + &c.im;
                }
            }
        }
        for (row, &p) in rows.iter().zip(&pivots) {
            if !v[p].is_zero() {
                let k = v[p].clone();
                for (x, r) in v.iter_mut().zip(row) {
                    *x = &*x - &(&k * r);
                }
            }
        }
        if let Some(p) = v.iter().position(|x| !x.is_zero()) {
            let inv = v[p].inv().expect("non-zero");
            for x in &mut v {
                *x = &*x * &inv;
            }
            rows.push(v);
            pivots.push(p);
        }
    }
    rows.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::{Auto, Generators};

    fn c(m: u32) -> FermiPoly {
        FermiWord::base(m)
    }

    fn n(m: u32) -> FermiPoly {
        FermiPoly::create(m).mul(&FermiPoly::annihilate(m))
    }

    #[test]
    fn hubbard_dimer_low_energy_couplings() {
        // Modes: 0 = c↑₁, 1 = c↓₁, 2 = c↑₂, 3 = c↓₂; H₀ = n↑₁n↓₁ + n↑₂n↓₂.
        let h0 = n(0).mul(&n(1)).add(&n(2).mul(&n(3)));
        let p0 = ground_space(&h0, 4).unwrap();
        // No double occupancy: 1 + 4 + 4 states.
        assert_eq!(p0.len(), 9);
        let p = Auto::new([(0, c(2)), (2, c(0)), (1, c(3)), (3, c(1))], false).unwrap();
        let s = Auto::new(
            [(0, c(1)), (1, c(0).neg()), (2, c(3)), (3, c(2).neg())],
            false,
        )
        .unwrap();
        let g = SymmetryGroup::generate("𝒢", vec![("P".into(), p), ("S".into(), s)]).unwrap();
        // Half filling, one electron per site: the four spin states.
        let half: Vec<Occupation> = p0.iter().copied().filter(|o| o.count_ones() == 2).collect();
        assert_eq!(half, vec![0b0101, 0b0110, 0b1001, 0b1010]);
        let chi = character(&g, &half).unwrap();
        assert_eq!(chi[0], CRational::from_i64(4));
        // P swaps the sites, S rotates spins by π about y (S² = 1 here). On ½ ⊗ ½ the
        // triplet components T_x, T_z share one irrep, T_y and the singlet one each:
        // dim End_G = 2² + 1 + 1 = 6. Full SU(2) would leave 2.
        assert_eq!(commutant_dimension(&g, &half).unwrap(), 6);
        // The identity and S₁·S₂ span two of them.
        let sz = |a: u32, b: u32| n(a).sub(&n(b)).scale(&CRational::ratio(1, 2));
        let flip = FermiPoly::create(0)
            .mul(&FermiPoly::annihilate(1))
            .mul(&FermiPoly::create(3))
            .mul(&FermiPoly::annihilate(2));
        let heis = sz(0, 1)
            .mul(&sz(2, 3))
            .add(&flip.add(&flip.adjoint()).scale(&CRational::ratio(1, 2)));
        assert_eq!(
            rank_on(
                &[
                    FermiPoly::identity(),
                    heis.clone(),
                    heis.scale(&CRational::from_i64(3))
                ],
                &half
            ),
            2
        );
    }

    #[test]
    fn invariance_of_the_subspace_is_checked() {
        let p = Auto::new([(0, c(1)), (1, c(0))], false).unwrap();
        let g = SymmetryGroup::generate("P", vec![("P".into(), p)]).unwrap();
        assert!(character(&g, &[0b01]).is_err());
        // Both one-particle states: χ = (2, 0), one copy each of the two irreps.
        assert_eq!(commutant_dimension(&g, &[0b01, 0b10]).unwrap(), 2);
    }
}
