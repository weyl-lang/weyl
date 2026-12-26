//! Candidates for the simple H-bimodules in G-graded vector spaces.
//!
//! For x in H\G/H, pairs (a,b) in H×H with ax = xb act on the x-fiber by
//! L_a R_b⁻¹. Its multiplier is μ(a,a') / μ(b,b'). Thus one projective
//! character table per double coset supplies all the simple characters.
//! We use the same central extensions as for twisted double characters.

use super::{BoundaryModuleCategory, is_s3};
use crate::{Cocycle, LagrangianAlgebra, QuantumDouble, cohomology::projective_irreps};
use std::collections::BTreeMap;
use weyl_group::{CharacterTable, FinGroup, character::multiplicity};
use weyl_num::Cyclotomic;

struct Action<'a> {
    g: &'a FinGroup,
    h: &'a [u32],
    mu: &'a Cocycle,
    n: u32,
}

struct Orbit {
    rep: u32,
    pairs: Vec<(u32, u32)>,
    den: u32,
    extension: FinGroup,
}

/// Character values on an individual fixed fiber. Only the simple objects
/// from one orbit can contribute there, starting at index `offset`.
struct Fiber {
    offset: usize,
    values: Vec<Cyclotomic>,
}

type Fibers = Vec<BTreeMap<u32, Fiber>>;

impl Action<'_> {
    fn local(&self, x: u32) -> u32 {
        self.h.binary_search(&x).expect("element of H") as u32
    }

    fn phase(&self, a: u32, x: u32, b: u32) -> i64 {
        self.mu
            .transport_phase(self.local(a), self.local(x), self.local(b))
            .into()
    }

    fn root(&self, k: i64) -> Cyclotomic {
        Cyclotomic::root(self.n, k * i64::from(self.n / self.mu.den))
    }

    fn orbit(&self, rep: u32) -> Result<Orbit, String> {
        let inv = self.g.inverse(rep);
        let pairs: Vec<_> = self
            .h
            .iter()
            .filter_map(|&a| {
                let b = self.g.conjugate(a, inv);
                self.h.binary_search(&b).is_ok().then_some((a, b))
            })
            .collect();
        let left: Vec<_> = pairs.iter().map(|p| p.0).collect();
        let stab = self.g.subgroup(&left);
        let mut factor = Cocycle::trivial(stab.order);
        let den = i64::from(self.mu.den);
        for (slot, ((a, b), (c, d))) in factor.values.iter_mut().zip(
            pairs
                .iter()
                .flat_map(|p| pairs.iter().map(move |q| (*p, *q))),
        ) {
            let value = |a, b| i64::from(self.mu.value(self.local(a), self.local(b)));
            *slot = (value(a, c) - value(b, d)).rem_euclid(den) as u32;
        }
        let (den, extension) = if factor.is_trivial() {
            (1, stab)
        } else {
            factor.den = self.mu.den;
            (factor.den, factor.central_extension(&stab)?)
        };
        Ok(Orbit {
            rep,
            pairs,
            den,
            extension,
        })
    }

    /// Conjugate fixed pairs through x = u rep v⁻¹. Both left and right
    /// transport phases are necessary for a nontrivial subgroup cocycle.
    fn induce(&self, fibers: &mut Fibers, orbit: &Orbit, offset: usize, chars: &[Vec<Cyclotomic>]) {
        let g = self.g;
        for &u in self.h {
            for &v in self.h {
                let x = g.multiply(g.multiply(u, orbit.rep), g.inverse(v));
                let row = &mut fibers[x as usize];
                if !row.is_empty() {
                    continue;
                }
                for (at, &(a, b)) in orbit.pairs.iter().enumerate() {
                    let p = g.conjugate(a, u);
                    let q = g.conjugate(b, v);
                    let phase = self.root(self.phase(p, u, a) - self.phase(q, v, b));
                    row.insert(
                        p,
                        Fiber {
                            offset,
                            values: chars.iter().map(|chi| &phase * &chi[at]).collect(),
                        },
                    );
                }
            }
        }
    }

    /// The free bimodule has fiber ⊕_h μ[H]_h ⊗ X_{h⁻¹x}. On a summand
    /// with ah = hb the second factor is acted on from the right by b⁻¹.
    fn restrict(
        &self,
        orbit: &Orbit,
        x: &crate::ribbon::RibbonElement,
    ) -> Result<Vec<Cyclotomic>, String> {
        let g = self.g;
        orbit
            .pairs
            .iter()
            .map(|&(a, b)| {
                let mut sum = Cyclotomic::zero(self.n);
                for &h in self.h {
                    if g.multiply(a, h) == g.multiply(h, b) {
                        let z = g.multiply(g.inverse(h), orbit.rep);
                        let value = x
                            .coefficient(g.inverse(b), z)
                            .embed(self.n)
                            .ok_or("incompatible character field")?;
                        sum = &sum + &(&value * &self.root(self.phase(a, h, b)));
                    }
                }
                Ok(sum)
            })
            .collect()
    }

    /// On the fiber of M ⊗_H N at x, the summands are indexed by rH.
    /// Only fixed cosets contribute to a trace. The matching middle
    /// actions for c = r⁻¹ar cancel in the balanced tensor product.
    fn products(
        &self,
        orbit: &Orbit,
        fibers: &Fibers,
        cosets: &[u32],
    ) -> BTreeMap<(usize, usize), Vec<Cyclotomic>> {
        let mut out = BTreeMap::new();
        for (at, &(a, _)) in orbit.pairs.iter().enumerate() {
            for &r in cosets {
                let Some(left) = fibers[r as usize].get(&a) else {
                    continue;
                };
                let c = self.g.conjugate(a, self.g.inverse(r));
                let s = self.g.multiply(self.g.inverse(r), orbit.rep);
                let right = &fibers[s as usize][&c];
                for (i, u) in left.values.iter().enumerate() {
                    for (j, v) in right.values.iter().enumerate() {
                        let key = (left.offset + i, right.offset + j);
                        let row = out
                            .entry(key)
                            .or_insert_with(|| vec![Cyclotomic::zero(self.n); orbit.pairs.len()]);
                        row[at] = &row[at] + &(u * v);
                    }
                }
            }
        }
        out
    }
}

pub(super) fn boundary(
    qd: &QuantumDouble,
    traces: &[crate::RibbonElement],
    lag: &LagrangianAlgebra,
    name: String,
) -> Result<BoundaryModuleCategory, String> {
    let g = &qd.group;
    let h = &lag.subgroup;
    let mu = &lag.cocycle;
    let mut action = Action {
        g,
        h,
        mu,
        n: Cyclotomic::common_order(qd.n, mu.den).ok_or("invalid cocycle field order")?,
    };
    let orbits = g
        .double_coset_representatives(h, h)
        .into_iter()
        .map(|x| action.orbit(x))
        .collect::<Result<Vec<_>, _>>()?;
    for orbit in &orbits {
        action.n = Cyclotomic::common_order(action.n, orbit.extension.exponent())
            .ok_or("projective character field order overflow")?;
    }
    let n = action.n;
    let mut fibers: Fibers = (0..g.order).map(|_| BTreeMap::new()).collect();
    let mut simple_objects = vec![];
    let mut simple_dims = vec![];
    let mut blocks = vec![];
    let rep = h.len() == g.order as usize && mu.is_trivial();
    for orbit in &orbits {
        let table;
        let tab = if h.len() == g.order as usize && n == qd.n {
            &qd.centralizers[0].table
        } else {
            table = CharacterTable::compute(&orbit.extension, n)?;
            &table
        };
        let offset = simple_objects.len();
        let mut chars = Vec::new();
        for (j, ir) in projective_irreps(tab, orbit.den).into_iter().enumerate() {
            let degree = tab.degree(ir);
            simple_dims.push(Cyclotomic::from_i64(
                qd.n,
                i64::from(degree) * (h.len() / orbit.pairs.len()) as i64,
            ));
            simple_objects.push(if offset + j == 0 {
                "1".into()
            } else if is_s3(g) && h.len() == 3 {
                format!("g{}", offset + j)
            } else if is_s3(g) {
                if degree as usize * h.len() == orbit.pairs.len() {
                    "ε".into()
                } else {
                    "σ".into()
                }
            } else if rep {
                format!("ρ{j}")
            } else {
                format!("d({},{j})", orbit.rep)
            });
            // In Rep(G) the conventional labels are right representations.
            chars.push(
                (0..orbit.pairs.len() as u32)
                    .map(|a| {
                        let chi = tab.value(ir, a * orbit.den);
                        if rep { chi.conj() } else { chi.clone() }
                    })
                    .collect(),
            );
        }
        action.induce(&mut fibers, orbit, offset, &chars);
        blocks.push((offset, chars));
    }
    let rank = simple_objects.len();
    let mut branching = vec![vec![0; rank]; qd.n_anyons()];
    let mut fusion_rules = vec![vec![vec![0; rank]; rank]; rank];
    let cosets = g.left_cosets(h);
    for (orbit, (offset, chars)) in orbits.iter().zip(blocks) {
        let decompose = |row: &mut [u32], value: &[Cyclotomic]| -> Result<(), String> {
            for (i, chi) in chars.iter().enumerate() {
                row[offset + i] = multiplicity(n, chi.iter(), value).ok_or_else(|| {
                    format!("cannot decompose the projective character at {}", orbit.rep)
                })?;
            }
            Ok(())
        };
        for (row, x) in branching.iter_mut().zip(traces) {
            decompose(row, &action.restrict(orbit, x)?)?;
        }
        for ((i, j), value) in action.products(orbit, &fibers, &cosets) {
            decompose(&mut fusion_rules[i][j], &value)?;
        }
    }
    Ok(BoundaryModuleCategory {
        name,
        simple_objects,
        non_invertible: simple_dims.iter().any(|d| !d.is_one()),
        simple_dims,
        fusion_rules,
        branching,
        algebra_multiplicities: lag.multiplicities.clone(),
        branching_complete: true,
    })
}
