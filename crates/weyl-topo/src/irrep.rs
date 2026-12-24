//! Irreducible representations as explicit matrices over `Q(ζ_n)`.
//!
//! A character alone does not give Clebsch–Gordan coefficients, and those are what the
//! `F` and `R` symbols of `Rep(G)` and `D(G)` are made of. The matrices are built by
//! Dixon's method: find a subgroup `H` with a linear character `λ` that occurs exactly
//! once in `χ|_H`. Then, in the group algebra with its idempotents
//!
//! ```text
//! e_χ = χ(1)/|G| Σ_g conj χ(g) g,        e_λ = 1/|H| Σ_h conj λ(h) h,
//! ```
//!
//! the left ideal `Q(ζ_n)[G] e_χ e_λ` is the `χ`-isotypic part of `Ind_H^G λ`, in which
//! `χ` has multiplicity `⟨λ, χ|_H⟩ = 1` by Frobenius reciprocity: it *is* the irreducible
//! representation. A basis is chosen among the translates `g · e_χ e_λ` and the matrices
//! of left multiplication are read off in it. Cyclic subgroups are tried first, then all
//! subgroups; the result is verified to be a homomorphism with character `χ`.

use weyl_num::{Cyclotomic, Rational};

use crate::linalg::{Echelon, Frame, Matrix, identity, multiply};
use weyl_group::character::CharacterTable;
use weyl_group::group::FinGroup;

/// An irreducible representation `G → GL_d(Q(ζ_n))`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatrixIrrep {
    pub n: u32,
    pub degree: usize,
    /// `matrices[g][row][column]`.
    pub matrices: Vec<Matrix>,
}

/// A subgroup with a linear character: the elements and the character's values on them.
type Witness = Vec<(u32, Cyclotomic)>;

/// `⟨λ, χ|_H⟩` for the witness `(H, λ)`.
fn occurrences(table: &CharacterTable, irrep: usize, witness: &Witness) -> Cyclotomic {
    let sum = witness
        .iter()
        .fold(Cyclotomic::zero(table.n), |acc, (h, value)| {
            &acc + &(table.value(irrep, *h) * &value.conj())
        });
    sum.scale(&Rational::new_i64(1, witness.len() as i64).expect("subgroups are not empty"))
}

fn witness(group: &FinGroup, table: &CharacterTable, irrep: usize) -> Result<Witness, String> {
    let n = table.n;
    for g in 0..group.order {
        let order = group.element_order(g);
        if !n.is_multiple_of(order) {
            return Err(format!(
                "the characters live in Q(ζ_{n}), which lacks the {order}-th roots of unity"
            ));
        }
        let powers: Vec<u32> = (0..order)
            .scan(0u32, |acc, _| {
                Some(std::mem::replace(acc, group.multiply(*acc, g)))
            })
            .collect();
        for k in 0..order {
            let candidate: Witness = powers
                .iter()
                .enumerate()
                .map(|(j, h)| {
                    (
                        *h,
                        Cyclotomic::root(n, i64::from(n / order) * (j as i64) * i64::from(k)),
                    )
                })
                .collect();
            if occurrences(table, irrep, &candidate).is_one() {
                return Ok(candidate);
            }
        }
    }
    for subgroup in group.subgroups() {
        let h = group.subgroup(&subgroup);
        if h.is_abelian()
            && subgroup
                .iter()
                .any(|x| group.subgroup_generated_by(&[*x]).len() == subgroup.len())
        {
            continue; // cyclic: tried above
        }
        let characters = CharacterTable::compute(&h, n)?;
        for linear in (0..characters.n_irreps()).filter(|i| characters.degree(*i) == 1) {
            let candidate: Witness = subgroup
                .iter()
                .enumerate()
                .map(|(local, x)| (*x, characters.value(linear, local as u32).clone()))
                .collect();
            if occurrences(table, irrep, &candidate).is_one() {
                return Ok(candidate);
            }
        }
    }
    Err(format!(
        "no subgroup of {} has a linear character occurring once in irreducible character {irrep}",
        group.name
    ))
}

impl MatrixIrrep {
    /// The matrices of irreducible character `irrep` of `table`, the character table of
    /// `group`.
    pub fn construct(
        group: &FinGroup,
        table: &CharacterTable,
        irrep: usize,
    ) -> Result<Self, String> {
        let n = table.n;
        let degree = table.degree(irrep) as usize;
        let size = group.order as usize;
        if degree == 1 {
            let matrices = (0..group.order)
                .map(|g| vec![vec![table.value(irrep, g).clone()]])
                .collect();
            return Ok(Self {
                n,
                degree,
                matrices,
            });
        }
        let witness = witness(group, table, irrep)?;
        // w = e_χ e_λ up to a factor: w(x) = Σ_h conj χ(x h⁻¹) conj λ(h).
        let w: Vec<Cyclotomic> = (0..group.order)
            .map(|x| {
                witness.iter().fold(Cyclotomic::zero(n), |acc, (h, value)| {
                    &acc + &(table.value(irrep, group.multiply(x, group.inverse(*h))) * value)
                        .conj()
                })
            })
            .collect();
        // (g · w)(y) = w(g⁻¹ y).
        let translate = |g: u32| -> Vec<Cyclotomic> {
            (0..group.order)
                .map(|y| w[group.multiply(group.inverse(g), y) as usize].clone())
                .collect()
        };
        let mut echelon = Echelon::default();
        let mut chosen = Vec::with_capacity(degree);
        for g in 0..group.order {
            if echelon.insert(translate(g)) {
                chosen.push(g);
            }
        }
        if chosen.len() != degree {
            return Err(format!(
                "the ideal of irreducible character {irrep} of {} has dimension {}, expected {degree}",
                group.name,
                chosen.len()
            ));
        }
        let frame = Frame::new(n, chosen.iter().map(|g| translate(*g)).collect())
            .ok_or("the chosen translates are dependent")?;
        let mut matrices = vec![vec![vec![Cyclotomic::zero(n); degree]; degree]; size];
        for g in 0..group.order {
            for (column, basis) in chosen.iter().enumerate() {
                let image = frame
                    .coordinates(&translate(group.multiply(g, *basis)))
                    .ok_or("a translate left the ideal")?;
                for (row, value) in image.into_iter().enumerate() {
                    matrices[g as usize][row][column] = value;
                }
            }
        }
        let out = Self {
            n,
            degree,
            matrices,
        };
        out.verify(group, table, irrep)?;
        Ok(out)
    }

    /// Prove that the matrices form a representation with the character `irrep`.
    pub fn verify(
        &self,
        group: &FinGroup,
        table: &CharacterTable,
        irrep: usize,
    ) -> Result<(), String> {
        if self.matrices[0] != identity(self.n, self.degree) {
            return Err("the identity is not represented by the unit matrix".to_string());
        }
        for g in 0..group.order {
            let trace = (0..self.degree).fold(Cyclotomic::zero(self.n), |acc, i| {
                &acc + &self.matrices[g as usize][i][i]
            });
            if trace != *table.value(irrep, g) {
                return Err(format!(
                    "the trace at element {g} is {trace}, not the character value"
                ));
            }
            for h in 0..group.order {
                if multiply(
                    self.n,
                    &self.matrices[g as usize],
                    &self.matrices[h as usize],
                ) != self.matrices[group.multiply(g, h) as usize]
                {
                    return Err(format!("not a homomorphism at ({g}, {h})"));
                }
            }
        }
        Ok(())
    }

    pub fn matrix(&self, g: u32) -> &Matrix {
        &self.matrices[g as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_irreducible_character_of_the_standard_groups_is_realized() {
        let z2 = FinGroup::cyclic(2);
        let groups = [
            FinGroup::cyclic(4),
            FinGroup::direct_product(&z2, &z2),
            FinGroup::symmetric(3),
            FinGroup::dihedral(4),
            FinGroup::quaternion(),
            FinGroup::alternating(4),
            FinGroup::symmetric(4),
            FinGroup::dihedral(5),
        ];
        for group in groups {
            let table = CharacterTable::compute(&group, group.exponent()).unwrap();
            let mut squares = 0;
            for irrep in 0..table.n_irreps() {
                // `construct` verifies the homomorphism property and the character.
                let rep = MatrixIrrep::construct(&group, &table, irrep)
                    .unwrap_or_else(|e| panic!("{}: {e}", group.name));
                assert_eq!(rep.degree, table.degree(irrep) as usize);
                squares += rep.degree * rep.degree;
            }
            assert_eq!(squares, group.order as usize, "{}", group.name);
        }
    }

    #[test]
    fn a_wrong_matrix_is_caught() {
        let group = FinGroup::symmetric(3);
        let table = CharacterTable::compute(&group, 6).unwrap();
        let irrep = (0..3).find(|i| table.degree(*i) == 2).unwrap();
        let mut rep = MatrixIrrep::construct(&group, &table, irrep).unwrap();
        rep.matrices[1][0][0] = &rep.matrices[1][0][0] + &Cyclotomic::one(6);
        assert!(rep.verify(&group, &table, irrep).is_err());
    }
}
