//! Character tables of finite groups, exact in `Q(ζ_n)`.
//!
//! The table is found by the Burnside–Dixon method: the irreducible characters are the
//! common eigenvectors of the class-sum multiplication matrices, which split completely
//! over a prime field `F_p` with `p ≡ 1 (mod n)`; the eigenvectors are lifted to
//! cyclotomic integers through the eigenvalue multiplicities of each group element.
//!
//! The modular computation is only a way of finding the table. [`CharacterTable::verify`]
//! then proves, in `Q(ζ_n)`, that what was found is the character table: every row is a
//! homomorphism of the class algebra (so it is a multiple of an irreducible character),
//! has norm one and positive integer degree (so it is that character), the rows are
//! distinct, and there are as many as classes.

use weyl_num::{Cyclotomic, Rational, is_prime_u64, mod_inv_u64, pow_mod_u64};

use crate::group::FinGroup;

/// The irreducible characters of a group, with values in `Q(ζ_n)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharacterTable {
    /// The cyclotomic order of the values: a multiple of the group's exponent.
    pub n: u32,
    /// Conjugacy classes as in [`FinGroup::conjugacy_classes`].
    pub classes: Vec<Vec<u32>>,
    /// The class index of every element.
    pub class_of: Vec<u32>,
    /// `chars[i][c]`: the value of the `i`-th irreducible character on class `c`. The
    /// trivial character is row 0; the rest are ordered by degree, then by value.
    pub chars: Vec<Vec<Cyclotomic>>,
}

/// A basis of `{y : A y = 0}` over `F_p`, for a matrix given by rows.
fn nullspace(mut rows: Vec<Vec<u64>>, cols: usize, p: u64) -> Vec<Vec<u64>> {
    let mut pivots: Vec<usize> = Vec::new();
    let mut rank = 0;
    for col in 0..cols {
        let Some(found) = (rank..rows.len()).find(|r| rows[*r][col] != 0) else {
            continue;
        };
        rows.swap(rank, found);
        let inv = mod_inv_u64(rows[rank][col], p).expect("nonzero modulo a prime");
        for entry in rows[rank].iter_mut() {
            *entry = *entry * inv % p;
        }
        let pivot_row = rows[rank].clone();
        for (r, row) in rows.iter_mut().enumerate() {
            if r != rank && row[col] != 0 {
                let factor = row[col];
                for (entry, x) in row.iter_mut().zip(&pivot_row) {
                    *entry = (*entry + (p - factor) * x) % p;
                }
            }
        }
        pivots.push(col);
        rank += 1;
    }
    (0..cols)
        .filter(|c| !pivots.contains(c))
        .map(|free| {
            let mut v = vec![0; cols];
            v[free] = 1;
            for (r, &pc) in pivots.iter().enumerate() {
                v[pc] = (p - rows[r][free]) % p;
            }
            v
        })
        .collect()
}

impl CharacterTable {
    /// The character table of `group` with values in `Q(ζ_n)`; `n` must be a multiple of
    /// the group's exponent.
    pub fn compute(group: &FinGroup, n: u32) -> Result<Self, String> {
        let exponent = group.exponent();
        if n == 0 || !n.is_multiple_of(exponent) {
            return Err(format!(
                "the characters of {} need ζ_{exponent}, which Q(ζ_{n}) does not contain",
                group.name
            ));
        }
        let order = u64::from(group.order);
        let classes = group.conjugacy_classes();
        let r = classes.len();
        let mut class_of = vec![0u32; group.order as usize];
        for (c, class) in classes.iter().enumerate() {
            for &g in class {
                class_of[g as usize] = c as u32;
            }
        }
        // Class algebra: K_j K_i = Σ_k a[j][i][k] K_k.
        let mut a = vec![vec![vec![0u64; r]; r]; r];
        for (j, cj) in classes.iter().enumerate() {
            for (i, ci) in classes.iter().enumerate() {
                for &x in cj {
                    for &y in ci {
                        let z = group.multiply(x, y);
                        let k = class_of[z as usize] as usize;
                        if z == classes[k][0] {
                            a[j][i][k] += 1;
                        }
                    }
                }
            }
        }

        // The smallest prime p ≡ 1 (mod n) above 2√|G|: degrees and multiplicities are
        // then determined by their residues.
        let mut p = u64::from(n) + 1;
        while !(is_prime_u64(p) && p * p > 4 * order) {
            p += u64::from(n);
        }
        // Common eigenvectors w of every M_j (entries a[j][i][k]): w_k = ω_χ(K_k).
        let mut spaces: Vec<Vec<Vec<u64>>> = vec![
            (0..r)
                .map(|i| (0..r).map(|k| u64::from(i == k)).collect())
                .collect(),
        ];
        for m in &a {
            if spaces.iter().all(|s| s.len() == 1) {
                break;
            }
            let mut next = Vec::new();
            for space in spaces {
                if space.len() == 1 {
                    next.push(space);
                    continue;
                }
                // M restricted to the span of `space` (as columns): M·B.
                let mb: Vec<Vec<u64>> = (0..r)
                    .map(|row| {
                        space
                            .iter()
                            .map(|b| (0..r).fold(0, |acc, k| (acc + m[row][k] % p * b[k]) % p))
                            .collect()
                    })
                    .collect();
                let mut found = 0;
                for lambda in 0..p {
                    if found == space.len() {
                        break;
                    }
                    // (M − λ) B y = 0.
                    let system: Vec<Vec<u64>> = (0..r)
                        .map(|row| {
                            space
                                .iter()
                                .enumerate()
                                .map(|(c, b)| (mb[row][c] + (p - lambda) * b[row]) % p)
                                .collect()
                        })
                        .collect();
                    let kernel = nullspace(system, space.len(), p);
                    if kernel.is_empty() {
                        continue;
                    }
                    found += kernel.len();
                    next.push(
                        kernel
                            .iter()
                            .map(|y| {
                                (0..r)
                                    .map(|k| {
                                        space
                                            .iter()
                                            .zip(y)
                                            .fold(0, |acc, (b, c)| (acc + b[k] * c) % p)
                                    })
                                    .collect()
                            })
                            .collect(),
                    );
                }
                if found != space.len() {
                    return Err(format!(
                        "the class algebra of {} does not split modulo {p}",
                        group.name
                    ));
                }
            }
            spaces = next;
        }
        if spaces.len() != r || spaces.iter().any(|s| s.len() != 1) {
            return Err(format!(
                "found {} common eigenspaces for the {r} classes of {}",
                spaces.len(),
                group.name
            ));
        }

        let inverse_class: Vec<usize> = classes
            .iter()
            .map(|c| class_of[group.inverse(c[0]) as usize] as usize)
            .collect();
        // χ(g^l) is needed for the lift: the class of every power of every representative.
        let power_class: Vec<Vec<usize>> = classes
            .iter()
            .map(|c| {
                (0..n)
                    .map(|l| class_of[group.power(c[0], i64::from(l)) as usize] as usize)
                    .collect()
            })
            .collect();
        // An element of order exactly n in F_p^×.
        let omega = (2..p)
            .map(|g| pow_mod_u64(g, (p - 1) / u64::from(n), p))
            .find(|w| (1..n).all(|k| pow_mod_u64(*w, u64::from(k), p) != 1))
            .ok_or_else(|| format!("no element of order {n} modulo {p}"))?;
        let inv_n = mod_inv_u64(u64::from(n) % p, p).expect("p does not divide n");

        let mut chars: Vec<Vec<Cyclotomic>> = Vec::with_capacity(r);
        for space in &spaces {
            let mut w = space[0].clone();
            let scale = mod_inv_u64(w[0], p)
                .ok_or_else(|| "an eigenvector vanishes on the identity class".to_string())?;
            for entry in w.iter_mut() {
                *entry = *entry * scale % p;
            }
            // d² Σ_k w_k w_{k⁻¹} / |C_k| = |G|.
            let sum = (0..r).fold(0, |acc, k| {
                let size = classes[k].len() as u64 % p;
                (acc + w[k] * w[inverse_class[k]] % p * mod_inv_u64(size, p).expect("p ∤ |G|")) % p
            });
            let d_squared = order % p * mod_inv_u64(sum, p).ok_or("a character of norm zero")? % p;
            let degree = (1..=order)
                .take_while(|d| d * d <= order)
                .find(|d| d * d % p == d_squared)
                .ok_or_else(|| format!("no degree squares to {d_squared} modulo {p}"))?;
            let chi_mod: Vec<u64> = (0..r)
                .map(|k| {
                    let size = classes[k].len() as u64 % p;
                    degree * w[k] % p * mod_inv_u64(size, p).expect("p ∤ |G|") % p
                })
                .collect();
            // χ(g) = Σ_s m_s ζ^s with m_s the multiplicity of the eigenvalue ζ^s of g:
            // m_s = (1/n) Σ_l χ(g^l) ω^{−sl}, a number in 0..=degree.
            let mut row = Vec::with_capacity(r);
            for powers in &power_class {
                let mut value = Cyclotomic::zero(n);
                for s in 0..n {
                    let m = (0..n).fold(0, |acc, l| {
                        let phase = pow_mod_u64(omega, u64::from((n - s) % n) * u64::from(l), p);
                        (acc + chi_mod[powers[l as usize]] * phase) % p
                    }) * inv_n
                        % p;
                    if m > degree {
                        return Err(format!("a multiplicity {m} above the degree {degree}"));
                    }
                    if m != 0 {
                        value = &value
                            + &Cyclotomic::root(n, i64::from(s))
                                .scale(&Rational::from_i64(m as i64));
                    }
                }
                row.push(value);
            }
            chars.push(row);
        }
        let trivial = Cyclotomic::one(n);
        chars.sort_by(|x, y| {
            let key = |row: &Vec<Cyclotomic>| (row.iter().any(|v| *v != trivial), row[0].clone());
            key(x).cmp(&key(y)).then_with(|| x.cmp(y))
        });
        let table = Self {
            n,
            classes,
            class_of,
            chars,
        };
        table.verify(group)?;
        Ok(table)
    }

    /// Prove in `Q(ζ_n)` that this is the character table of `group`.
    pub fn verify(&self, group: &FinGroup) -> Result<(), String> {
        let r = self.classes.len();
        if self.chars.len() != r {
            return Err(format!("{} characters for {r} classes", self.chars.len()));
        }
        let order = Rational::from_i64(i64::from(group.order));
        let size = |k: usize| Rational::from_i64(self.classes[k].len() as i64);
        for (i, chi) in self.chars.iter().enumerate() {
            let degree = chi[0]
                .as_rational()
                .filter(|d| d.is_integer() && *d > Rational::zero())
                .ok_or_else(|| format!("character {i} has degree {}", chi[0]))?;
            // ω(K_k) = |C_k| χ(g_k) / χ(1) is multiplicative on class sums.
            let omega: Vec<Cyclotomic> = (0..r)
                .map(|k| chi[k].scale(&(&size(k) / &degree)))
                .collect();
            for (j, cj) in self.classes.iter().enumerate() {
                for (l, cl) in self.classes.iter().enumerate() {
                    let mut expected = Cyclotomic::zero(self.n);
                    for &x in cj {
                        for &y in cl {
                            let z = group.multiply(x, y);
                            let k = self.class_of[z as usize] as usize;
                            if z == self.classes[k][0] {
                                expected = &expected + &omega[k];
                            }
                        }
                    }
                    if &omega[j] * &omega[l] != expected {
                        return Err(format!(
                            "character {i} is not a homomorphism of the class algebra"
                        ));
                    }
                }
            }
            for (i2, psi) in self.chars.iter().enumerate().skip(i) {
                let inner = (0..r).fold(Cyclotomic::zero(self.n), |acc, k| {
                    &acc + &(&chi[k] * &psi[k].conj()).scale(&size(k))
                });
                let expected = if i == i2 {
                    order.clone()
                } else {
                    Rational::zero()
                };
                if inner.as_rational() != Some(expected) {
                    return Err(format!("characters {i} and {i2} are not orthonormal"));
                }
            }
        }
        Ok(())
    }

    pub fn n_irreps(&self) -> usize {
        self.chars.len()
    }

    /// The degree of irreducible character `i`.
    pub fn degree(&self, i: usize) -> u32 {
        self.chars[i][0]
            .as_rational()
            .and_then(|d| d.as_u32())
            .expect("character degree is a positive integer bounded by the group order")
    }

    /// The value of character `i` on the group element `g`.
    pub fn value(&self, i: usize, g: u32) -> &Cyclotomic {
        &self.chars[i][self.class_of[g as usize] as usize]
    }
}

/// Multiplicity of a (possibly projective) irreducible character in a
/// character with the same multiplier. Both lists use group element order.
pub fn multiplicity<'a>(
    n: u32,
    irrep: impl ExactSizeIterator<Item = &'a Cyclotomic>,
    character: &[Cyclotomic],
) -> Option<u32> {
    if n == 0 || character.is_empty() || character.len() != irrep.len() {
        return None;
    }
    let mut sum = Cyclotomic::zero(n);
    for (x, y) in irrep.zip(character) {
        if x.order() != n {
            return None;
        }
        let embedded;
        let value = if y.order() == n {
            y
        } else {
            embedded = y.embed(n)?;
            &embedded
        };
        sum = &sum + &(value * &x.conj());
    }
    (&sum.as_rational()? / &Rational::from_u64(character.len() as u64)).as_u32()
}

impl CharacterTable {
    /// The multiplicities of the irreducible characters in the class function `chi`
    /// (given on every group element): `m_i = ⟨χ_i, χ⟩`. `None` unless `chi` is the
    /// character of a representation, i.e. every multiplicity is a non-negative integer.
    pub fn decompose(&self, chi: &[Cyclotomic]) -> Option<Vec<u32>> {
        let order = chi.len();
        if order != self.class_of.len() {
            return None;
        }
        (0..self.n_irreps())
            .map(|i| multiplicity(self.n, (0..order).map(|g| self.value(i, g as u32)), chi))
            .collect()
    }

    /// The character, on every group element, of the representation with the given
    /// irrep multiplicities.
    pub fn character_of(&self, multiplicities: &[u32]) -> Vec<Cyclotomic> {
        (0..self.class_of.len() as u32)
            .map(|g| {
                let mut sum = Cyclotomic::zero(self.n);
                for (i, m) in multiplicities.iter().enumerate() {
                    if *m != 0 {
                        sum = &sum + &self.value(i, g).scale(&Rational::from_i64(i64::from(*m)));
                    }
                }
                sum
            })
            .collect()
    }

    /// The irrep multiplicities of the tensor product of two representations.
    pub fn tensor(&self, a: &[u32], b: &[u32]) -> Vec<u32> {
        let (ca, cb) = (self.character_of(a), self.character_of(b));
        let product: Vec<Cyclotomic> = ca.iter().zip(&cb).map(|(x, y)| x * y).collect();
        self.decompose(&product)
            .expect("a product of characters is a character")
    }

    /// The irrep multiplicities of the dual (complex conjugate) representation.
    pub fn dual(&self, a: &[u32]) -> Vec<u32> {
        let conj: Vec<Cyclotomic> = self.character_of(a).iter().map(Cyclotomic::conj).collect();
        self.decompose(&conj)
            .expect("the conjugate of a character is a character")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiplicities_reject_truncation_and_saturation() {
        let max = i64::from(u32::MAX);
        let trivial = [Cyclotomic::one(4)];
        for (n, expected) in [(max, Some(u32::MAX)), (max + 1, None), (-1, None)] {
            let chi = [Cyclotomic::from_i64(2, n)];
            assert_eq!(multiplicity(4, trivial.iter(), &chi), expected);
        }
        let chi = [Cyclotomic::one(4), Cyclotomic::zero(4)];
        assert_eq!(
            multiplicity(4, [&trivial[0], &trivial[0]].into_iter(), &chi),
            None
        );
        assert_eq!(multiplicity(4, trivial.iter(), &chi), None);
        assert_eq!(
            multiplicity(4, trivial.iter(), &[Cyclotomic::root(3, 1)]),
            None
        );
        assert_eq!(
            multiplicity(4, trivial.iter(), &[Cyclotomic::root(4, 1)]),
            None
        );
        assert_eq!(multiplicity(0, trivial.iter(), &chi[..1]), None);
    }

    fn degrees(group: &FinGroup) -> Vec<u32> {
        let table = CharacterTable::compute(group, group.exponent()).unwrap();
        (0..table.n_irreps()).map(|i| table.degree(i)).collect()
    }

    #[test]
    fn degrees_of_the_standard_groups() {
        assert_eq!(degrees(&FinGroup::cyclic(1)), [1]);
        assert_eq!(degrees(&FinGroup::cyclic(5)), [1; 5]);
        assert_eq!(degrees(&FinGroup::symmetric(3)), [1, 1, 2]);
        assert_eq!(degrees(&FinGroup::dihedral(4)), [1, 1, 1, 1, 2]);
        assert_eq!(degrees(&FinGroup::quaternion()), [1, 1, 1, 1, 2]);
        assert_eq!(degrees(&FinGroup::alternating(4)), [1, 1, 1, 3]);
        assert_eq!(degrees(&FinGroup::symmetric(4)), [1, 1, 2, 3, 3]);
        assert_eq!(degrees(&FinGroup::alternating(5)), [1, 3, 3, 4, 5]);
    }

    #[test]
    fn the_table_of_s3_is_the_textbook_one() {
        let s3 = FinGroup::symmetric(3);
        let table = CharacterTable::compute(&s3, 6).unwrap();
        // Classes ordered by least element: identity, then by what the numbering gives.
        let by_order = |ord: u32| {
            table
                .classes
                .iter()
                .position(|c| s3.element_order(c[0]) == ord)
                .unwrap()
        };
        let (e, t, c) = (by_order(1), by_order(2), by_order(3));
        let int = |i: usize, k: usize| table.chars[i][k].as_rational().unwrap().to_f64() as i64;
        assert_eq!([int(0, e), int(0, t), int(0, c)], [1, 1, 1]);
        assert_eq!([int(1, e), int(1, t), int(1, c)], [1, -1, 1]);
        assert_eq!([int(2, e), int(2, t), int(2, c)], [2, 0, -1]);
    }

    #[test]
    fn irrational_characters_are_lifted_exactly() {
        // Z₃: the two nontrivial characters are ζ₃ and its conjugate.
        let table = CharacterTable::compute(&FinGroup::cyclic(3), 3).unwrap();
        let values: Vec<&Cyclotomic> = (1..3).map(|i| table.value(i, 1)).collect();
        assert!(values.contains(&&Cyclotomic::root(3, 1)));
        assert!(values.contains(&&Cyclotomic::root(3, 2)));
        // A₅: the two 3-dimensional characters take the golden ratio and its conjugate
        // on the 5-cycles; their sum there is 1.
        let a5 = FinGroup::alternating(5);
        let table = CharacterTable::compute(&a5, 30).unwrap();
        let five = table
            .classes
            .iter()
            .position(|c| a5.element_order(c[0]) == 5)
            .unwrap();
        let (x, y) = (&table.chars[1][five], &table.chars[2][five]);
        assert_eq!(x.as_rational(), None);
        assert_eq!((x + y).as_rational(), Some(Rational::one()));
        assert_eq!((x * y).as_rational(), Some(Rational::from_i64(-1)));
        // A larger field than needed gives the same table, embedded.
        let small = CharacterTable::compute(&FinGroup::symmetric(3), 6).unwrap();
        let large = CharacterTable::compute(&FinGroup::symmetric(3), 12).unwrap();
        for (a, b) in small
            .chars
            .iter()
            .flatten()
            .zip(large.chars.iter().flatten())
        {
            assert_eq!(a.embed(12).as_ref(), Some(b));
        }
        assert!(CharacterTable::compute(&FinGroup::symmetric(3), 4).is_err());
    }

    #[test]
    fn verification_rejects_a_wrong_table() {
        let d4 = FinGroup::dihedral(4);
        let table = CharacterTable::compute(&d4, 4).unwrap();
        assert!(table.verify(&d4).is_ok());
        // A wrong degree.
        let mut wrong_degree = table.clone();
        wrong_degree.chars[1][0] = Cyclotomic::from_i64(4, 2);
        assert!(wrong_degree.verify(&d4).is_err());
        // A sign error in a linear character.
        let mut wrong_sign = table.clone();
        let at = (1..5)
            .find(|k| wrong_sign.chars[1][*k] == Cyclotomic::from_i64(4, -1))
            .unwrap();
        wrong_sign.chars[1][at] = Cyclotomic::one(4);
        assert!(wrong_sign.verify(&d4).is_err());
        // A missing or repeated row.
        let mut short = table.clone();
        short.chars.pop();
        assert!(short.verify(&d4).is_err());
        let mut repeated = table.clone();
        repeated.chars[2] = repeated.chars[1].clone();
        assert!(repeated.verify(&d4).is_err());
    }
}
