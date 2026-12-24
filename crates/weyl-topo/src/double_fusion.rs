//! The `N`, `F` and `R` symbols of `D(G)` for an arbitrary finite group, computed from
//! its representation theory (the non-abelian case is stored as fusion
//! coefficients, `F` and `R` symbols, with the pentagon and hexagons verified).
//!
//! The anyon `[C, π]` is the `D(G)`-module with basis `|c, i⟩`, `c ∈ C`, `i` a basis
//! vector of the representation `π` of the centralizer `Z(r)` of the class representative
//! `r`. With a transversal `q_c r q_c⁻¹ = c`, `q_r = 1`:
//!
//! ```text
//! g |c, i⟩ = Σ_j π(q_{gcg⁻¹}⁻¹ g q_c)_{ji} |gcg⁻¹, j⟩,        P_h |c, i⟩ = δ_{h,c} |c, i⟩.
//! ```
//!
//! `g` acts diagonally on a tensor product and its flux is the product of the fluxes. The
//! associator is trivial and the braiding is `|x⟩ ⊗ |y⟩ ↦ flux(x)·|y⟩ ⊗ |x⟩`.
//!
//! * A vertex `c → a ⊗ b` is a module map `V_c → V_a ⊗ V_b`. Such a map is determined by
//!   its restriction to the vectors of flux `r_c`, a `Z(r_c)`-map from `π_c` into the
//!   flux-`r_c` sector of `V_a ⊗ V_b`. These are found by averaging over `Z(r_c)`; the
//!   basis is the reduced row echelon form of the space, so it depends on nothing but the
//!   matrices of the irreducible representations. The dimension is checked against the
//!   Verlinde formula.
//! * `F` and `R` compare module maps, which are determined by the image of one vector of
//!   the irreducible source: `F^{abc}_d` expresses the vectors `(α ⊗ 1)β|r_d, 0⟩` in the
//!   basis `(1 ⊗ μ)ν|r_d, 0⟩`, and `R^{ab}_c` the braided `α|r_c, 0⟩` in the basis of
//!   `Hom(c, b ⊗ a)`.
//!
//! Everything is exact in `Q(ζ_n)`, `n = exp(G)`. The gauge is not unitary in general.
//! [`FusionData::with_multiplicities`] then proves the pentagon and both hexagons.

use std::collections::BTreeMap;

use rustc_hash::FxHashMap;
use weyl_num::Cyclotomic;

use crate::double::QuantumDouble;
use crate::fusion::{FKey, FusionData, RKey};
use crate::irrep::MatrixIrrep;
use crate::linalg::{Echelon, Frame};

pub type Sparse = Vec<(usize, Cyclotomic)>;

fn collect(terms: impl IntoIterator<Item = (usize, Cyclotomic)>) -> Sparse {
    let mut sum: BTreeMap<usize, Cyclotomic> = BTreeMap::new();
    for (index, value) in terms {
        match sum.get_mut(&index) {
            Some(known) => *known = &*known + &value,
            None => {
                sum.insert(index, value);
            }
        }
    }
    sum.into_iter()
        .filter(|(_, value)| !value.is_zero())
        .collect()
}

/// An irreducible module of `D(G)`.
pub struct Module {
    pub dim: usize,
    /// The dimension of the centralizer's representation: the vectors `0..degree` are
    /// those of flux `r`.
    degree: usize,
    /// The flux of every basis vector.
    pub flux: Vec<u32>,
    /// For every class element, in the order of the basis: `q_c`.
    transversal: Vec<u32>,
    /// `action[g][x]`: the image of basis vector `x` under `g`.
    pub action: Vec<Vec<Sparse>>,
}

/// A module map `V_c → V_a ⊗ V_b`: the images of the basis vectors, a pair `(x, y)` of
/// basis vectors of `V_a` and `V_b` having the index `x · dim V_b + y`.
pub type Vertex = Vec<Sparse>;

pub struct FusionWitness {
    pub modules: Vec<Module>,
    pub vertices: Vec<Vec<Vec<Vec<Vertex>>>>,
    pub data: FusionData,
}

impl FusionWitness {
    pub fn projection(&self, a: usize, b: usize) -> Option<Vec<Vec<Cyclotomic>>> {
        let size = self.modules[a].dim * self.modules[b].dim;
        let mut inclusion = vec![vec![Cyclotomic::zero(self.data.n); size]; size];
        let columns = self.vertices[a][b].iter().flatten().flatten();
        if columns.clone().count() != size {
            return None;
        }
        for (j, column) in columns.enumerate() {
            for (i, entry) in column {
                inclusion[*i][j] = entry.clone();
            }
        }
        crate::linalg::invert(self.data.n, &inclusion)
    }
}

impl QuantumDouble {
    fn module(&self, anyon: usize) -> Result<Module, String> {
        let g = &self.group;
        let anyon = &self.anyons[anyon];
        let (class, centralizer) = (&self.classes[anyon.class], &self.centralizers[anyon.class]);
        let representation = MatrixIrrep::construct(
            &g.subgroup(&centralizer.elements),
            &centralizer.table,
            anyon.irrep,
        )?;
        let degree = representation.degree;
        let transversal: Vec<u32> = class
            .iter()
            .map(|c| {
                (0..g.order)
                    .find(|p| g.conjugate(centralizer.representative, *p) == *c)
                    .expect("conjugate to the representative")
            })
            .collect();
        let mut action = Vec::with_capacity(g.order as usize);
        for x in 0..g.order {
            let mut columns = Vec::with_capacity(class.len() * degree);
            for (at, c) in class.iter().enumerate() {
                let to = class
                    .binary_search(&g.conjugate(*c, x))
                    .expect("classes are closed under conjugation");
                let z = g.multiply(g.inverse(transversal[to]), g.multiply(x, transversal[at]));
                let local = centralizer
                    .elements
                    .binary_search(&z)
                    .map_err(|_| "a transversal does not conjugate to the representative")?;
                let matrix = representation.matrix(local as u32);
                for i in 0..degree {
                    columns.push(
                        (0..degree)
                            .filter(|j| !matrix[*j][i].is_zero())
                            .map(|j| (to * degree + j, matrix[j][i].clone()))
                            .collect(),
                    );
                }
            }
            action.push(columns);
        }
        Ok(Module {
            dim: class.len() * degree,
            degree,
            flux: class
                .iter()
                .flat_map(|c| std::iter::repeat_n(*c, degree))
                .collect(),
            transversal,
            action,
        })
    }

    /// `g` on a vector of `V_a ⊗ V_b`.
    fn act(&self, a: &Module, b: &Module, g: u32, vector: &Sparse) -> Sparse {
        let mut terms = Vec::new();
        for (index, value) in vector {
            for (x, p) in &a.action[g as usize][index / b.dim] {
                let left = value * p;
                for (y, q) in &b.action[g as usize][index % b.dim] {
                    terms.push((x * b.dim + y, &left * q));
                }
            }
        }
        collect(terms)
    }

    /// A basis of the module maps `V_c → V_a ⊗ V_b`.
    fn vertices(&self, a: &Module, b: &Module, c: &Module) -> Vec<Vertex> {
        let g = &self.group;
        let r = c.flux[0];
        let sector: Vec<usize> = (0..a.dim * b.dim)
            .filter(|index| g.multiply(a.flux[index / b.dim], b.flux[index % b.dim]) == r)
            .collect();
        if sector.is_empty() {
            return Vec::new();
        }
        let position: FxHashMap<usize, usize> = sector
            .iter()
            .enumerate()
            .map(|(s, index)| (*index, s))
            .collect();
        let centralizer = g.centralizer(r);
        // Row 0 of π(z⁻¹), for every z of the centralizer.
        let first_rows: Vec<Vec<Cyclotomic>> = centralizer
            .iter()
            .map(|z| {
                let back = &c.action[g.inverse(*z) as usize];
                (0..c.degree)
                    .map(|k| {
                        back[k]
                            .iter()
                            .find(|(row, _)| *row == 0)
                            .map_or_else(|| Cyclotomic::zero(self.n), |(_, value)| value.clone())
                    })
                    .collect()
            })
            .collect();
        // Σ_z ρ(z) |s⟩⟨0| π(z⁻¹) for every s spans the Z(r)-maps π → sector: a map that
        // pairs to zero with all of them has its image in the kernel of ⟨0|, a proper
        // submodule of the irreducible π. Entry (s, k) has the index s · degree + k.
        let mut echelon = Echelon::default();
        for start in &sector {
            let mut map = vec![Cyclotomic::zero(self.n); sector.len() * c.degree];
            for (z, row) in centralizer.iter().zip(&first_rows) {
                for (index, value) in self.act(a, b, *z, &vec![(*start, Cyclotomic::one(self.n))]) {
                    for (k, weight) in row.iter().enumerate().filter(|(_, w)| !w.is_zero()) {
                        let at = position[&index] * c.degree + k;
                        map[at] = &map[at] + &(&value * weight);
                    }
                }
            }
            echelon.insert(map);
        }
        echelon
            .into_basis()
            .into_iter()
            .map(|map| {
                // |c, k⟩ = q_c |r, k⟩.
                let mut columns = Vec::with_capacity(c.dim);
                for q in &c.transversal {
                    for k in 0..c.degree {
                        let at_r: Sparse = sector
                            .iter()
                            .enumerate()
                            .filter(|(s, _)| !map[s * c.degree + k].is_zero())
                            .map(|(s, index)| (*index, map[s * c.degree + k].clone()))
                            .collect();
                        columns.push(self.act(a, b, *q, &at_r));
                    }
                }
                columns
            })
            .collect()
    }

    /// The coordinates of `targets` in the basis `basis` of sparse vectors.
    fn coordinates(
        &self,
        basis: &[Sparse],
        targets: &[Sparse],
    ) -> Result<Vec<Vec<Cyclotomic>>, String> {
        let mut support: BTreeMap<usize, usize> = BTreeMap::new();
        for (index, _) in basis.iter().flatten() {
            let next = support.len();
            support.entry(*index).or_insert(next);
        }
        let dense = |vector: &Sparse| -> Option<Vec<Cyclotomic>> {
            let mut out = vec![Cyclotomic::zero(self.n); support.len()];
            for (index, value) in vector {
                out[*support.get(index)?] = value.clone();
            }
            Some(out)
        };
        let frame = Frame::new(
            self.n,
            basis
                .iter()
                .map(|v| dense(v).expect("in its own support"))
                .collect(),
        )
        .ok_or("trees of module maps are linearly dependent")?;
        targets
            .iter()
            .map(|target| {
                dense(target)
                    .and_then(|t| frame.coordinates(&t))
                    .ok_or_else(|| {
                        "a tree of module maps is not in the span of the regrouped trees"
                            .to_string()
                    })
            })
            .collect()
    }

    /// The name of an anyon as a simple object of [`Self::fusion_data`]: `1` for the
    /// vacuum, otherwise `c<class>r<irrep>`, flux class and charge by index.
    pub fn simple_name(&self, anyon: usize) -> String {
        let a = &self.anyons[anyon];
        if anyon == self.vacuum() {
            "1".to_string()
        } else {
            format!("c{}r{}", a.class, a.irrep)
        }
    }

    /// The braided fusion category `D(G)`: every anyon a simple object, in the order of
    /// [`Self::anyons`].
    pub fn fusion_data(&self) -> Result<FusionData, String> {
        self.fusion_data_on(&(0..self.n_anyons()).collect::<Vec<_>>())
    }

    /// The symmetric fusion category `Rep(G)`: the pure charges of `D(G)`, in the order
    /// of the character table of `G`.
    pub fn charge_fusion_data(&self) -> Result<FusionData, String> {
        self.fusion_data_on(
            &(0..self.n_anyons())
                .filter(|a| self.anyons[*a].class == 0)
                .collect::<Vec<_>>(),
        )
    }

    /// The braided fusion subcategory of `D(G)` on the given anyons, which must start
    /// with the vacuum and be closed under fusion.
    pub fn fusion_data_on(&self, anyons: &[usize]) -> Result<FusionData, String> {
        self.fusion_witness(anyons).map(|w| w.data)
    }

    pub fn fusion_witness(&self, anyons: &[usize]) -> Result<FusionWitness, String> {
        let size = anyons.len();
        if anyons.first() != Some(&self.vacuum()) {
            return Err("the first simple object must be the vacuum".to_string());
        }
        let modules: Vec<Module> = anyons
            .iter()
            .map(|a| self.module(*a))
            .collect::<Result<_, _>>()?;
        // homs[a][b][c]: the vertices c → a ⊗ b.
        let mut homs: Vec<Vec<Vec<Vec<Vertex>>>> = Vec::with_capacity(size);
        for a in 0..size {
            let mut row = Vec::with_capacity(size);
            for b in 0..size {
                for other in (0..self.n_anyons()).filter(|x| !anyons.contains(x)) {
                    if self.fusion(anyons[a], anyons[b], other) != Some(0) {
                        return Err(format!(
                            "not closed under fusion: {} ⊗ {} contains {}",
                            self.simple_name(anyons[a]),
                            self.simple_name(anyons[b]),
                            self.simple_name(other)
                        ));
                    }
                }
                let mut entry = Vec::with_capacity(size);
                for c in 0..size {
                    let vertices = self.vertices(&modules[a], &modules[b], &modules[c]);
                    let expected = self.fusion(anyons[a], anyons[b], anyons[c]);
                    if expected != Some(vertices.len() as u32) {
                        return Err(format!(
                            "{} → {} ⊗ {}: {} module maps, but the Verlinde formula gives {expected:?}",
                            self.simple_name(anyons[c]),
                            self.simple_name(anyons[a]),
                            self.simple_name(anyons[b]),
                            vertices.len()
                        ));
                    }
                    entry.push(vertices);
                }
                row.push(entry);
            }
            homs.push(row);
        }
        let dim = |x: usize| modules[x].dim;

        let mut f: BTreeMap<FKey, Cyclotomic> = BTreeMap::new();
        for a in 0..size {
            for b in 0..size {
                for c in 0..size {
                    for d in 0..size {
                        // ((a b)_{e,α} c)_{d,β}: (α ⊗ 1_c) β |r_d, 0⟩.
                        let (mut left, mut left_vectors) = (Vec::new(), Vec::new());
                        for e in 0..size {
                            for (alpha, top) in homs[a][b][e].iter().enumerate() {
                                for (beta, bottom) in homs[e][c][d].iter().enumerate() {
                                    let terms = bottom[0].iter().flat_map(|(index, value)| {
                                        top[index / dim(c)].iter().map(move |(i, w)| {
                                            (i * dim(c) + index % dim(c), value * w)
                                        })
                                    });
                                    left.push((e, alpha, beta));
                                    left_vectors.push(collect(terms));
                                }
                            }
                        }
                        // (a (b c)_{f,μ})_{d,ν}: (1_a ⊗ μ) ν |r_d, 0⟩.
                        let (mut right, mut right_vectors) = (Vec::new(), Vec::new());
                        for x in 0..size {
                            for (mu, top) in homs[b][c][x].iter().enumerate() {
                                for (nu, bottom) in homs[a][x][d].iter().enumerate() {
                                    let terms = bottom[0].iter().flat_map(|(index, value)| {
                                        top[index % dim(x)].iter().map(move |(j, w)| {
                                            ((index / dim(x)) * dim(b) * dim(c) + j, value * w)
                                        })
                                    });
                                    right.push((x, mu, nu));
                                    right_vectors.push(collect(terms));
                                }
                            }
                        }
                        if left.len() != right.len() {
                            return Err("the two groupings of a triple product have different numbers of trees".to_string());
                        }
                        if left.is_empty() {
                            continue;
                        }
                        let matrix = self.coordinates(&right_vectors, &left_vectors)?;
                        for (l, row) in left.iter().zip(matrix) {
                            for (r, value) in right.iter().zip(row) {
                                if !value.is_zero() {
                                    f.insert(([a, b, c, d], *l, *r), value);
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut r: BTreeMap<RKey, Cyclotomic> = BTreeMap::new();
        for a in 0..size {
            for b in 0..size {
                for c in 0..size {
                    if homs[a][b][c].is_empty() {
                        continue;
                    }
                    // |x⟩ ⊗ |y⟩ ↦ flux(x)·|y⟩ ⊗ |x⟩ on α |r_c, 0⟩.
                    let braided: Vec<Sparse> = homs[a][b][c]
                        .iter()
                        .map(|alpha| {
                            let terms = alpha[0].iter().flat_map(|(index, value)| {
                                let x = index / dim(b);
                                modules[b].action[modules[a].flux[x] as usize][index % dim(b)]
                                    .iter()
                                    .map(move |(y, w)| (y * dim(a) + x, value * w))
                            });
                            collect(terms)
                        })
                        .collect();
                    let basis: Vec<Sparse> =
                        homs[b][a][c].iter().map(|alpha| alpha[0].clone()).collect();
                    for (alpha, row) in self.coordinates(&basis, &braided)?.into_iter().enumerate()
                    {
                        for (alpha_prime, value) in row.into_iter().enumerate() {
                            if !value.is_zero() {
                                r.insert(([a, b, c], alpha, alpha_prime), value);
                            }
                        }
                    }
                }
            }
        }

        let names: Vec<String> = anyons.iter().map(|a| self.simple_name(*a)).collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        FusionData::with_multiplicities(self.n, &refs, |a, b, c| homs[a][b][c].len(), f, Some(r))
            .map(|data| FusionWitness {
                data,
                modules,
                vertices: homs,
            })
            .map_err(|e| {
                format!(
                    "the symbols of D({}) are inconsistent: {e}",
                    self.group.name
                )
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fusion::Morphism;
    use weyl_group::group::FinGroup;
    use weyl_num::Rational;

    fn trace(n: u32, data: &FusionData, a: usize, b: usize, c: usize) -> Cyclotomic {
        (0..data.multiplicity(a, b, c)).fold(Cyclotomic::zero(n), |acc, v| {
            &acc + &data.r(a, b, c, v, v).unwrap()
        })
    }

    /// The twists and the monodromy from `R` agree with `T` of the modular data.
    fn check_against_modular_data(double: &QuantumDouble, data: &FusionData) {
        let n = double.n;
        let size = double.n_anyons();
        for a in 0..size {
            // θ_a = 1/d_a Σ_c d_c tr R^{aa}_c.
            let mut sum = Cyclotomic::zero(n);
            for &c in data.product(a, a) {
                sum = &sum
                    + &trace(n, data, a, a, c)
                        .scale(&Rational::from_i64(i64::from(double.anyons[c].dim)));
            }
            let twist = sum.scale(&Rational::new_i64(1, i64::from(double.anyons[a].dim)).unwrap());
            assert_eq!(
                twist, double.t[a],
                "{}: twist of {}",
                double.group.name, data.names[a]
            );
        }
        for a in 0..size {
            for b in 0..size {
                for &c in data.product(a, b) {
                    // R^{ba}_c R^{ab}_c = θ_c / (θ_a θ_b) on all of Hom(c, a ⊗ b).
                    let expected = &double.t[c] * &(&double.t[a] * &double.t[b]).inv().unwrap();
                    let count = data.multiplicity(a, b, c);
                    for x in 0..count {
                        for z in 0..count {
                            let entry = (0..count).fold(Cyclotomic::zero(n), |acc, y| {
                                &acc + &(&data.r(a, b, c, x, y).unwrap()
                                    * &data.r(b, a, c, y, z).unwrap())
                            });
                            let wanted = if x == z {
                                expected.clone()
                            } else {
                                Cyclotomic::zero(n)
                            };
                            assert_eq!(
                                entry, wanted,
                                "{}: monodromy of {} and {} in {}",
                                double.group.name, data.names[a], data.names[b], data.names[c]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_double_of_z2_is_the_toric_code_with_its_symbols() {
        let double = QuantumDouble::new(FinGroup::cyclic(2)).unwrap();
        let data = double.fusion_data().unwrap();
        assert_eq!(data.names, ["1", "c0r1", "c1r0", "c1r1"]);
        assert!(!data.has_multiplicities());
        check_against_modular_data(&double, &data);
        // e and m braid with −1 in total, and the fermion with itself.
        let (e, m, f) = (1, 2, 3);
        let double_braid = &data.r(e, m, f, 0, 0).unwrap() * &data.r(m, e, f, 0, 0).unwrap();
        assert_eq!(double_braid, Cyclotomic::from_i64(2, -1));
        assert_eq!(data.r(f, f, 0, 0, 0).unwrap(), Cyclotomic::from_i64(2, -1));
    }

    #[test]
    fn the_double_of_s3_has_verified_symbols() {
        let double = QuantumDouble::new(FinGroup::symmetric(3)).unwrap();
        // `fusion_data` proves the pentagon and both hexagons and compares the number of
        // vertices with the Verlinde formula.
        let data = double.fusion_data().unwrap();
        assert_eq!(data.simples(), 8);
        assert!(data.is_braided() && !data.has_multiplicities());
        check_against_modular_data(&double, &data);
        // Non-abelian: some F-matrix is larger than 1 × 1, and the braid group acts
        // non-commutatively on three anyons of dimension 2.
        let c = (0..8)
            .find(|i| double.anyons[*i].dim == 2 && double.anyons[*i].class != 0)
            .unwrap();
        assert_eq!(data.channels(c, c, c, c).0.len(), 3);
        let sigma = data.braid(c, c, false).unwrap();
        let s1 = data.whisker(&[], &sigma, &[c]).unwrap();
        let s2 = data.whisker(&[c], &sigma, &[]).unwrap();
        let chain = |ms: &[&Morphism]| {
            ms[1..]
                .iter()
                .fold(ms[0].clone(), |acc, m| data.compose(&acc, m).unwrap())
        };
        assert_eq!(chain(&[&s1, &s2, &s1]), chain(&[&s2, &s1, &s2]));
        assert_ne!(chain(&[&s1, &s2]), chain(&[&s2, &s1]));
    }

    #[test]
    fn the_doubles_of_d4_and_q8_have_verified_symbols() {
        for group in [FinGroup::dihedral(4), FinGroup::quaternion()] {
            let double = QuantumDouble::new(group).unwrap();
            let data = double.fusion_data().unwrap();
            assert_eq!(data.simples(), 22);
            check_against_modular_data(&double, &data);
        }
    }

    #[test]
    fn the_double_of_a4_has_multiplicities_and_verified_symbols() {
        let double = QuantumDouble::new(FinGroup::alternating(4)).unwrap();
        let data = double.fusion_data().unwrap();
        assert_eq!(data.simples(), 14);
        assert!(data.has_multiplicities());
        check_against_modular_data(&double, &data);
        // Multiplicities occur among dyons too, not only among the charges of Rep(A₄).
        let dyonic = (0..14).any(|a| {
            (0..14).any(|b| {
                (0..14).any(|c| {
                    double.anyons[a].class != 0
                        && double.anyons[c].class != 0
                        && data.multiplicity(a, b, c) > 1
                })
            })
        });
        assert!(dyonic);
        // Yang–Baxter for a flux of dimension 4, through F-matrices with vertex labels.
        let flux = (0..14).find(|a| double.anyons[*a].dim == 4).unwrap();
        let sigma = data.braid(flux, flux, false).unwrap();
        let s1 = data.whisker(&[], &sigma, &[flux]).unwrap();
        let s2 = data.whisker(&[flux], &sigma, &[]).unwrap();
        let chain = |ms: &[&Morphism]| {
            ms[1..]
                .iter()
                .fold(ms[0].clone(), |acc, m| data.compose(&acc, m).unwrap())
        };
        assert_eq!(chain(&[&s1, &s2, &s1]), chain(&[&s2, &s1, &s2]));
        assert_ne!(chain(&[&s1, &s2]), chain(&[&s2, &s1]));
    }

    #[test]
    fn rep_a4_has_a_two_dimensional_vertex_space() {
        let double = QuantumDouble::new(FinGroup::alternating(4)).unwrap();
        let data = double.charge_fusion_data().unwrap();
        assert_eq!(data.simples(), 4);
        let three = 3;
        // 3 ⊗ 3 = 1 + 1' + 1'' + 2 · 3.
        assert_eq!(
            (0..4)
                .map(|c| data.multiplicity(three, three, c))
                .collect::<Vec<_>>(),
            [1, 1, 1, 2]
        );
        assert!(data.has_multiplicities());
        assert_eq!(data.states(&[three, three], three).len(), 2);
        assert_eq!(data.channels(three, three, three, three).0.len(), 3 + 4);
        // The braiding is symmetric; on the two copies of 3 in 3 ⊗ 3 it is +1 on the
        // symmetric square and −1 on the exterior square.
        let n = double.n;
        assert_eq!(trace(n, &data, three, three, three), Cyclotomic::zero(n));
        for c in 0..3 {
            assert_eq!(data.r(three, three, c, 0, 0).unwrap(), Cyclotomic::one(n));
        }
        let sigma = data.braid(three, three, false).unwrap();
        assert_eq!(
            data.compose(&sigma, &sigma).unwrap(),
            data.identity(&[three, three])
        );
        assert_eq!(sigma, data.braid(three, three, true).unwrap());
        // Vertices: dual bases, a resolution of the identity, and an ambiguity that must
        // be named.
        assert!(data.split(three, three, three).is_err());
        assert!(data.split_at(three, three, three, 2).is_err());
        let mut sum: BTreeMap<usize, Vec<Vec<Cyclotomic>>> = BTreeMap::new();
        for c in 0..4 {
            for v in 0..data.multiplicity(three, three, c) {
                for w in 0..data.multiplicity(three, three, c) {
                    let bubble = data
                        .compose(
                            &data.split_at(c, three, three, v).unwrap(),
                            &data.fuse_at(three, three, c, w).unwrap(),
                        )
                        .unwrap();
                    assert_eq!(
                        bubble.blocks.get(&c).map(|m| m[0][0].clone()),
                        (v == w).then(|| Cyclotomic::one(n))
                    );
                }
                let projector = data
                    .compose(
                        &data.fuse_at(three, three, c, v).unwrap(),
                        &data.split_at(c, three, three, v).unwrap(),
                    )
                    .unwrap();
                for (charge, block) in projector.blocks {
                    match sum.get_mut(&charge) {
                        Some(known) => known.iter_mut().zip(&block).for_each(|(row, add)| {
                            row.iter_mut().zip(add).for_each(|(x, y)| *x = &*x + y)
                        }),
                        None => {
                            sum.insert(charge, block);
                        }
                    }
                }
            }
        }
        assert_eq!(sum, data.identity(&[three, three]).blocks);
        // Naturality of the braiding with vertices from a two-dimensional space, which
        // exercises the regrouping through F-matrices with vertex labels.
        for (a, b) in [(three, three), (1, three), (three, 2)] {
            for total in data.product(a, b).to_vec() {
                for v in 0..data.multiplicity(a, b, total) {
                    for x in 0..4 {
                        let split = data.split_at(total, a, b, v).unwrap();
                        let first = data.whisker(&[], &split, &[x]).unwrap();
                        let cross_b = data
                            .whisker(&[a], &data.braid(b, x, false).unwrap(), &[])
                            .unwrap();
                        let cross_a = data
                            .whisker(&[], &data.braid(a, x, false).unwrap(), &[b])
                            .unwrap();
                        let lhs = data
                            .compose(&data.compose(&first, &cross_b).unwrap(), &cross_a)
                            .unwrap();
                        let rhs = data
                            .compose(
                                &data.braid(total, x, false).unwrap(),
                                &data.whisker(&[x], &split, &[]).unwrap(),
                            )
                            .unwrap();
                        assert_eq!(
                            lhs, rhs,
                            "{} {} {} {} vertex {v}",
                            data.names[a], data.names[b], data.names[total], data.names[x]
                        );
                    }
                }
            }
        }
        // Interchange and Yang–Baxter on four and three strands.
        let left = data.whisker(&[], &sigma, &[three, three]).unwrap();
        let right = data.whisker(&[three, three], &sigma, &[]).unwrap();
        assert_eq!(
            data.compose(&left, &right).unwrap(),
            data.compose(&right, &left).unwrap()
        );
        let s1 = data.whisker(&[], &sigma, &[three]).unwrap();
        let s2 = data.whisker(&[three], &sigma, &[]).unwrap();
        let chain = |ms: &[&Morphism]| {
            ms[1..]
                .iter()
                .fold(ms[0].clone(), |acc, m| data.compose(&acc, m).unwrap())
        };
        assert_eq!(chain(&[&s1, &s2, &s1]), chain(&[&s2, &s1, &s2]));
    }

    #[test]
    fn subcategories_must_be_closed() {
        let double = QuantumDouble::new(FinGroup::symmetric(3)).unwrap();
        let flux = (0..8).find(|i| double.anyons[*i].class != 0).unwrap();
        assert!(
            double
                .fusion_data_on(&[0, flux])
                .unwrap_err()
                .contains("not closed")
        );
        assert!(double.fusion_data_on(&[flux]).is_err());
        // The pure charges of S₃ form Rep(S₃), and its abelian part Rep(Z₂).
        assert_eq!(double.charge_fusion_data().unwrap().simples(), 3);
        let sign = (1..8)
            .find(|i| double.anyons[*i].class == 0 && double.anyons[*i].dim == 1)
            .unwrap();
        assert_eq!(double.fusion_data_on(&[0, sign]).unwrap().simples(), 2);
    }
}
