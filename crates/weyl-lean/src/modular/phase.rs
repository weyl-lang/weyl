//! Scalar witnesses common to the pointed double constructions.
pub(super) type Product = Vec<Vec<usize>>;
pub(super) type Phases = Vec<Vec<u64>>;

/// Extend by a largest cyclic factor disjoint from the factors already chosen.
/// The input is a finite abelian group table with the identity in position 0.
fn factors(prod: &Product) -> Option<Vec<Vec<usize>>> {
    let mut seen = vec![false; prod.len()];
    *seen.first_mut()? = true;
    let mut generated = vec![0];
    let mut factors = Vec::new();
    while generated.len() < prod.len() {
        let powers = (1..prod.len())
            .filter(|&g| !seen[g])
            .filter_map(|g| {
                let mut powers = vec![0];
                let mut x = g;
                while !seen[x] && powers.len() <= prod.len() {
                    powers.push(x);
                    x = prod[x][g];
                }
                (x == 0).then_some(powers)
            })
            .max_by_key(Vec::len)?;
        let old = generated.len();
        for &x in &powers[1..] {
            for i in 0..old {
                let y = prod[generated[i]][x];
                if seen[y] {
                    return None;
                }
                seen[y] = true;
                generated.push(y);
            }
        }
        factors.push(powers);
    }
    Some(factors)
}

pub(super) struct Coordinates {
    /// Generator zero starts each word at the unit. Nonzero generators
    /// occur in descending index order, each below its cyclic order.
    pub(super) generators: Vec<usize>,
    pub(super) words: Vec<Vec<usize>>,
}
impl Coordinates {
    pub(super) fn new(prod: &Product) -> Option<Self> {
        let mut words = vec![Vec::new(); prod.len()];
        let mut generated = vec![0];
        let mut generators = vec![0];
        for factor in factors(prod)? {
            let k = generators.len();
            generators.push(factor[1]);
            let old = generated.len();
            for (e, &x) in factor.iter().enumerate().skip(1) {
                for i in 0..old {
                    let y = prod[generated[i]][x];
                    words[y] = std::iter::repeat_n(k, e)
                        .chain(words[generated[i]].iter().copied())
                        .collect();
                    generated.push(y);
                }
            }
        }
        Some(Self { generators, words })
    }

    /// Choose the ordered-word gauge for a tensorator J with
    /// δJ = source associator − target associator and
    /// J(a,b) − J(b,a) = target braiding − source braiding.
    ///
    /// The two differences are exponents modulo m. For zero associator
    /// difference this gives the upper triangular bicharacter. Lean
    /// independently checks the resulting tensorator on all labels.
    pub(super) fn tensorator(
        &self,
        prod: &Product,
        m: u64,
        braid: impl Fn(usize, usize) -> u64,
        assoc: impl Fn(usize, usize, usize) -> u64,
    ) -> Phases {
        let gens = &self.generators;
        let words = &self.words;
        let mut order = (1..prod.len()).collect::<Vec<_>>();
        order.sort_by_key(|&i| words[i].len());
        let mut table = vec![vec![0u64; prod.len()]; prod.len()];
        let mut prev = vec![0; prod.len()];
        let eval = |w: &[usize]| w.iter().fold(0, |x, &i| prod[x][gens[i]]);
        for &x in &order {
            prev[x] = eval(&words[x][..words[x].len() - 1]);
        }
        // Appending a generator in order, without a carry, costs zero.
        // Fix the scalar around each pure power cycle to one.
        for (j, &g) in gens.iter().enumerate().skip(1) {
            for &x in &order {
                let i = *words[x].last().unwrap();
                if i < j {
                    // Commute the final two generators using both pentagons
                    // and the braided square. Column i is already complete.
                    let a = prev[x];
                    let b = gens[i];
                    table[x][g] =
                        (table[a][g] + table[prod[a][g]][b] + braid(b, g) + assoc(a, g, b) + 2 * m
                            - table[a][b]
                            - assoc(a, b, g))
                            % m;
                } else if words[prod[x][g]].len() < words[x].len() {
                    // Carry: reassociate the entire trailing cyclic factor.
                    let a = prod[x][g];
                    let mut power = 0;
                    let mut value = 0;
                    for _ in words[x].iter().rev().take_while(|&&h| h == j) {
                        power = prod[power][g];
                        value = (value + m - assoc(a, power, g)) % m;
                    }
                    table[x][g] = value;
                }
            }
        }
        // Extend the second argument along its ordered word by the pentagon.
        for &y in &order {
            let b = prev[y];
            if b == 0 {
                continue;
            }
            let g = gens[*words[y].last().unwrap()];
            for a in 0..prod.len() {
                table[a][y] =
                    (table[a][b] + table[prod[a][b]][g] + assoc(a, b, g) + m - table[b][g]) % m;
            }
        }
        table
    }
}

/// Integrate the symmetric discrepancy between the transported and target
/// multiplications. An extra factor of the group exponent permits the root
/// choice on every cyclic generator, including factors of even order.
pub(super) fn integrate(
    prod: &Product,
    modulus: u64,
    c: impl Fn(usize, usize) -> u64,
) -> Option<Vec<u64>> {
    let mut scale = vec![0; prod.len()];
    let mut generated = vec![0];
    for powers in factors(prod)? {
        let g = powers[1];
        let order = powers.len() as u64;
        let sum = powers
            .iter()
            .try_fold(0u64, |s, &i| s.checked_add(c(i, g)))?;
        if !sum.is_multiple_of(order) {
            return None;
        }
        let x = sum / order;
        let old = generated.len();
        for _ in 1..powers.len() {
            let start = generated.len() - old;
            for i in start..start + old {
                let a = generated[i];
                let b = prod[a][g];
                scale[b] = (scale[a] + x + modulus - c(a, g)) % modulus;
                generated.push(b);
            }
        }
    }
    Some(scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use weyl_group::FinGroup;
    use weyl_topo::{NCocycle, trivializes_on_subgroup};

    #[test]
    fn ordered_tensorator_matches_smith_up_to_change_of_basis() {
        let group = FinGroup::direct_product(&FinGroup::cyclic(4), &FinGroup::cyclic(2));
        let prod: Product = group
            .mul
            .as_chunks::<8>()
            .0
            .iter()
            .map(|r| r.iter().map(|&x| x as usize).collect())
            .collect();
        let coords = Coordinates::new(&prod).unwrap();
        let cochain = |x: usize, y: usize| {
            if x == 0 || y == 0 {
                0
            } else {
                (((x * x + y + 3 * x * y) ^ (x + 2 * y)) % 8) as u64
            }
        };
        let braid = |x, y| (cochain(x, y) + 8 - cochain(y, x)) % 8;
        let assoc = |x: usize, y: usize, z: usize| {
            (cochain(y, z) + cochain(x, prod[y][z]) + 16 - cochain(prod[x][y], z) - cochain(x, y))
                % 8
        };
        let j = coords.tensorator(&prod, 8, braid, assoc);
        let mut values = Vec::new();
        for a in 0..8 {
            for b in 0..8 {
                assert_eq!((j[a][b] + 8 - j[b][a]) % 8, braid(a, b));
                for c in 0..8 {
                    let phase = assoc(a, b, c);
                    assert_eq!(
                        (j[a][b] + j[prod[a][b]][c] + phase) % 8,
                        (j[b][c] + j[a][prod[b][c]]) % 8
                    );
                    values.push(phase as u32);
                }
            }
        }
        // The former solver chose a Smith primitive and then fixed its
        // alternating part by an upper triangular bicharacter.
        let omega = NCocycle {
            order: 8,
            degree: 3,
            den: 8,
            values,
        };
        let primitive = trivializes_on_subgroup(&omega, &group, &(0..8).collect::<Vec<_>>())
            .unwrap()
            .unwrap();
        let modulus = 64 * u64::from(primitive.den);
        let w = |x: usize, y: usize| 64 * u64::from(primitive.values[8 * x + y]);
        let a = coords.generators[1];
        let b = coords.generators[2];
        let upper = (braid(a, b) * (modulus / 8) + w(b, a) + modulus - w(a, b)) % modulus;
        let triangular = coords.tensorator(
            &prod,
            modulus,
            |i, k| (braid(i, k) * (modulus / 8) + w(k, i) + modulus - w(i, k)) % modulus,
            |_, _, _| 0,
        );
        let mut diff = vec![vec![0; 8]; 8];
        for i in 0..8 {
            for k in 0..8 {
                let xi = coords.words[i].iter().filter(|&&x| x == 1).count() as u64;
                let yk = coords.words[k].iter().filter(|&&x| x == 2).count() as u64;
                assert_eq!(triangular[i][k], upper * xi * yk % modulus);
                let old = (w(i, k) + upper * xi * yk) % modulus;
                diff[i][k] = (old + modulus - j[i][k] * (modulus / 8)) % modulus;
            }
        }
        let scale = integrate(&prod, modulus, |a, b| diff[a][b]).unwrap();
        for i in 0..8 {
            for k in 0..8 {
                assert_eq!(
                    (scale[i] + scale[k]) % modulus,
                    (scale[prod[i][k]] + diff[i][k]) % modulus
                );
            }
        }
    }

    #[test]
    fn scalar_choices_on_independent_even_factors() {
        // On Z4 × Z2 the symmetric cocycle has a fourth-root term and a
        // mixed sign. The integrating cochain can need eighth roots.
        let prod: Product = (0..8)
            .map(|x| (0..8).map(|y| (x + y) % 4 + ((x ^ y) & 4)).collect())
            .collect();
        let Coordinates { generators, words } = Coordinates::new(&prod).unwrap();
        assert_eq!(generators.len(), 3);
        for (i, word) in words.iter().enumerate() {
            let label = word
                .iter()
                .fold(generators[0], |a, &b| prod[a][generators[b]]);
            assert_eq!(label, i);
        }
        let phases: Phases = (0u64..8)
            .map(|x| {
                (0u64..8)
                    .map(|y| (2 * (x % 4) * (y % 4) + 4 * ((x / 4) * y + x * (y / 4))) % 8)
                    .collect()
            })
            .collect();
        let scale = integrate(&prod, 8, |a, b| phases[a][b]).unwrap();
        assert!(scale.iter().any(|x| x % 2 == 1));
        for i in 0..8 {
            for j in 0..8 {
                assert_eq!(
                    (scale[i] + scale[j]) % 8,
                    (scale[prod[i][j]] + phases[i][j]) % 8
                );
            }
        }
    }
}
