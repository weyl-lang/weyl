//! Resolve an SW series into End_SU(2)(P). The reference point orders the
//! joint H₀ eigenvalues only. All transformations of the series are exact.
use crate::sw_particle::{levels, projector};
use serde::Serialize;
use smol_str::SmolStr;
use std::collections::{BTreeMap, BTreeSet};
use weyl_canonical::{CRational as C, Coefficient, FermiPoly, OperatorAlgebra, SymRatFunc as F};
use weyl_num::Rational as Q;
use weyl_rep::spin::{
    Doublets,
    multiplet::{self, Basis, Ket, act, add_scaled, residual},
};
use weyl_sir::{SwEffective, SwModel, fermi_poly};

pub type Block = Vec<Vec<F>>;
#[derive(Debug, Clone, Serialize)]
pub struct Order {
    pub exponent: Vec<u8>,
    pub blocks: BTreeMap<u32, Block>,
    /// Coefficients in increasing powers of X=S₁·S₂ when this is a basis.
    pub dot_powers: Option<Vec<F>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Manifold {
    pub source: SmolStr,
    pub modes: Vec<SmolStr>,
    pub particles: u32,
    pub parameters: Vec<SmolStr>,
    pub reference: Vec<Q>,
    /// All must be strictly positive. SW denominators must also be nonzero.
    pub gaps: Vec<F>,
    pub nonzero: BTreeSet<weyl_canonical::LinearForm>,
    /// Squared norms at the top of each ladder, in block order.
    pub metric: BTreeMap<u32, Vec<Q>>,
    pub variables: Vec<SmolStr>,
    pub order: u32,
    pub error: weyl_types::Err,
    pub basis: Basis,
    pub dimension: usize,
    pub invariant_dimension: usize,
    pub terms: Vec<Order>,
}

// Enumerate fixed-popcount bitstrings, never the full Fock space.
fn sector(n: usize, particles: u32) -> Result<Vec<u64>, String> {
    if n > 64 || particles as usize > n {
        return Err(format!("invalid particle number {particles} for {n} modes"));
    }
    let mut out = Vec::new();
    let mut bits = (1u128 << particles) - 1;
    while bits < (1u128 << n) {
        if out.len() >= 4096 {
            return Err("fixed-charge sector exceeds the 4096-state exact matrix budget".into());
        }
        out.push(bits as u64);
        if bits == 0 {
            break;
        }
        let low = bits.isolate_lowest_one();
        let next = bits + low;
        bits = next | (((next ^ bits) >> 2) / low);
    }
    Ok(out)
}

// Diagonalize each connected component separately. In particular a diagonal
// Hubbard H₀ needs only singleton blocks, independent of the lattice size.
fn eigenspaces(op: &FermiPoly, states: &[u64]) -> Result<BTreeMap<Q, Vec<Ket>>, String> {
    if !op.is_hermitian() || !op.conserves(|_| 1) {
        return Err("H₀ must be Hermitian and conserve particle number".into());
    }
    let mut result = BTreeMap::<Q, Vec<Ket>>::new();
    let mut pending: BTreeSet<_> = states.iter().copied().collect();
    while let Some(first) = pending.pop_first() {
        let mut labels = vec![first];
        let mut cols = Vec::new();
        while cols.len() < labels.len() {
            let s = labels[cols.len()];
            let column = act(op, &Ket::from([(s, C::one())]));
            for &t in column.keys() {
                if pending.remove(&t) {
                    labels.push(t);
                }
            }
            if labels.len() > 128 {
                return Err(
                    "connected H₀ block exceeds the 128-state dense spectral budget".into(),
                );
            }
            cols.push(column);
        }
        if labels.len() == 1 {
            let e = cols[0].remove(&first).unwrap_or_else(C::zero).re;
            result
                .entry(e)
                .or_default()
                .push(Ket::from([(first, C::one())]));
            continue;
        }
        let h = labels
            .iter()
            .map(|i| {
                cols.iter()
                    .map(|v| v.get(i).cloned().unwrap_or_else(C::zero))
                    .collect()
            })
            .collect();
        let energies = levels(&h)?;
        let mut rank = 0;
        for e in &energies {
            let p = projector(&h, &energies, e)?;
            let mut vectors = Vec::new();
            for k in 0..labels.len() {
                let v = labels
                    .iter()
                    .enumerate()
                    .filter(|(r, _)| !p[*r][k].is_zero())
                    .map(|(r, s)| (*s, p[r][k].clone()))
                    .collect();
                let v = residual(v, &vectors);
                if !v.is_empty() {
                    vectors.push(v);
                }
            }
            rank += vectors.len();
            result.entry(e.clone()).or_default().extend(vectors);
        }
        if rank != labels.len() {
            return Err("incomplete H₀ eigenspaces".into());
        }
    }
    Ok(result)
}

fn ground(
    parts: Vec<(F, FermiPoly)>,
    states: &[u64],
    point: &[Q],
) -> Result<(F, Vec<Ket>, Vec<F>), String> {
    let mut spaces = vec![(
        F::zero(),
        states
            .iter()
            .map(|&s| Ket::from([(s, C::one())]))
            .collect::<Vec<_>>(),
    )];
    for (scale, op) in parts {
        let spectrum = eigenspaces(&op, states)?;
        let mut next = vec![];
        for (base, space) in spaces {
            // Index the orthogonal projection onto this joint eigenspace by
            // occupation, so disjoint supports cost no inner products.
            let mut rows = BTreeMap::<u64, Vec<(usize, C)>>::new();
            for (i, v) in space.iter().enumerate() {
                let inv = v
                    .values()
                    .fold(C::zero(), |s, c| &s + &(c * &c.conj()))
                    .inv()
                    .ok_or("zero eigenvector")?;
                for (&s, c) in v {
                    rows.entry(s).or_default().push((i, &inv * &c.conj()));
                }
            }
            let mut rank = 0;
            for (e, vectors) in &spectrum {
                let mut sub = Vec::new();
                for v in vectors {
                    let mut projected = Ket::new();
                    for (s, c) in v {
                        for (i, k) in rows.get(s).into_iter().flatten() {
                            add_scaled(&mut projected, &space[*i], &(c * k));
                        }
                    }
                    if projected.is_empty() {
                        continue;
                    }
                    let w = if space.len() == states.len() {
                        projected
                    } else {
                        residual(projected, &sub)
                    };
                    if w.is_empty() {
                        continue;
                    }
                    let mut check = act(&op, &w);
                    add_scaled(&mut check, &w, &C::real(-e.clone()));
                    if !check.is_empty() {
                        return Err("H₀ scales have no common eigenbasis".into());
                    }
                    sub.push(w);
                }
                if !sub.is_empty() {
                    rank += sub.len();
                    next.push((base.add(&scale.scale(&C::real(e.clone()))), sub));
                }
            }
            if rank != space.len() {
                return Err("joint eigenspaces do not cover the sector".into());
            }
        }
        spaces = next;
    }
    let mut sorted = spaces
        .into_iter()
        .map(|(e, v)| {
            let value = e.eval(point).ok_or("singular H₀ at reference point")?;
            Ok((value.re, e, v))
        })
        .collect::<Result<Vec<_>, String>>()?;
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    let (min, energy, mut vectors) = sorted.remove(0);
    let mut gaps = Vec::new();
    for (value, e, v) in sorted {
        let gap = e.sub(&energy);
        if gap.is_zero() {
            vectors.extend(v);
        } else if value == min {
            return Err("reference point is on a ground-level crossing; specialize H₀ there or choose a point inside a phase".into());
        } else {
            gaps.push(gap);
        }
    }
    Ok((energy, vectors, gaps))
}

// X is a valid coordinate only on a product of two fixed local spins.
// Determine its eigenvalues from the representation, never from site names.
fn dot_nodes(basis: &Basis, spin: &Doublets, sites: &[u32]) -> Option<Vec<Q>> {
    if basis.values().any(|l| l.len() != 1) {
        return None;
    }
    let mut local = [Doublets(vec![]), Doublets(vec![])];
    for &(u, d) in &spin.0 {
        if sites.get(u as usize)? != sites.get(d as usize)? {
            return None;
        }
        local.get_mut(sites[u as usize] as usize)?.0.push((u, d));
    }
    let casimir = |j: u32| Q::new_i64(i64::from(j) * i64::from(j + 2), 4).unwrap();
    let mut shift = Q::zero();
    let mut product = 1;
    for d in local {
        let z = d.s_z();
        let square = d.s_minus().mul(&d.s_plus()).add(&z.mul(&z)).add(&z);
        let blocks = multiplet::resolve(basis, &square).ok()?;
        let c = blocks.values().next()?[0][0].as_real()?;
        if blocks.values().any(|b| b[0][0].as_real() != Some(c)) {
            return None;
        }
        let j = (0..=d.0.len() as u32).find(|&j| casimir(j) == *c)?;
        product *= j + 1;
        shift = &shift + c;
    }
    if product != basis.keys().map(|j| j + 1).sum::<u32>() {
        return None;
    }
    Some(
        basis
            .keys()
            .map(|&j| (casimir(j) - shift.clone()) / Q::from_i64(2))
            .collect(),
    )
}

fn interpolate(nodes: &[Q], blocks: &BTreeMap<u32, Block>) -> Vec<F> {
    let mut result = vec![F::zero(); nodes.len()];
    for (x, b) in nodes.iter().zip(blocks.values()) {
        let mut poly = vec![b[0][0].clone()];
        for y in nodes.iter().filter(|y| *y != x) {
            let inv = C::real((x - y).inv().expect("distinct Casimir eigenvalues"));
            let mut next = vec![F::zero(); poly.len() + 1];
            for (k, c) in poly.iter().enumerate() {
                let c = c.scale(&inv);
                next[k] = next[k].sub(&c.scale(&C::real(y.clone())));
                next[k + 1] = next[k + 1].add(&c);
            }
            poly = next;
        }
        for (r, c) in result.iter_mut().zip(poly) {
            *r = r.add(&c);
        }
    }
    result
}

impl Manifold {
    pub fn build(
        model: &SwModel,
        eff: &SwEffective,
        particles: u32,
        reference: Vec<Q>,
        error: weyl_types::Err,
    ) -> Result<Self, String> {
        if model.name() != eff.name() || model.vars() != *eff.vars() || model.modes() != eff.modes()
        {
            return Err("SW expansion and model do not agree".into());
        }
        if model.lattice().is_some() || !model.bose_modes().is_empty() || !model.spins().is_empty()
        {
            return Err("spin_manifold requires a finite fermionic SW cluster".into());
        }
        let (parameters, m, e) = match (model, eff) {
            (SwModel::Numeric(m), SwEffective::Numeric(e)) => (
                vec![],
                m.try_map(&|c| Some(F::constant(c.clone()))).unwrap(),
                e.try_map(&|c| Some(F::constant(c.clone()))).unwrap(),
            ),
            (SwModel::Symbolic(m), SwEffective::Symbolic(e)) if m.h0_params == e.h0_params => {
                (m.h0_params.clone(), m.data.clone(), e.data.clone())
            }
            _ => return Err("incompatible coefficient fields".into()),
        };
        if parameters.len() != reference.len() {
            return Err(format!(
                "expected reference values for ({})",
                parameters.join(", ")
            ));
        }
        let rotation = m
            .spin
            .as_ref()
            .ok_or("declare spin rotations leaving H₀ and the perturbations invariant")?;
        let spin = Doublets(rotation.doublets.clone());
        spin.check()?;
        if spin
            .0
            .iter()
            .any(|&(u, d)| u.max(d) as usize >= m.modes.len())
        {
            return Err("spin doublet outside the model".into());
        }
        if m.perturbations
            .iter()
            .map(|(_, op)| op)
            .chain(m.higher.iter().map(|(_, op)| op))
            .any(|op| !fermi_poly(op).conserves(|_| 1))
        {
            return Err("fixed N requires number conserving perturbations".into());
        }
        let nonzero: BTreeSet<_> = e
            .terms
            .iter()
            .flat_map(|(_, ts)| ts)
            .flat_map(|t| t.coeff.den.keys().cloned())
            .chain(e.generator_poles.iter().cloned())
            .collect();
        if nonzero.iter().any(|f| f.eval(&reference).is_zero()) {
            return Err("reference point lies on an SW pole".into());
        }
        let states = sector(m.modes.len(), particles)?;
        let h0 = fermi_poly(&m.h0);
        let (energy, states, gaps) = ground(F::split(&h0), &states, &reference)?;
        let basis = multiplet::decompose(&spin, &states)?;
        let metric: BTreeMap<_, Vec<Q>> = basis
            .iter()
            .map(|(&j, ladders)| {
                (
                    j,
                    ladders
                        .iter()
                        .map(|l| l[0].values().fold(Q::zero(), |s, c| s + (c * &c.conj()).re))
                        .collect(),
                )
            })
            .collect();
        let invariant_dimension = basis.values().map(|l| l.len() * l.len()).sum::<usize>();
        if invariant_dimension.saturating_mul(e.terms.len() + 1) > 2_000_000 {
            return Err(format!(
                "{invariant_dimension} matrix units exceed the exact series storage budget"
            ));
        }
        let nodes = if m.geometry.sites == 2 {
            dot_nodes(&basis, &spin, &m.geometry.fermion_site)
        } else {
            None
        };
        let mut terms = vec![];
        for (exponent, op) in std::iter::once((vec![0; e.vars.len()], h0))
            .chain(e.terms.iter().map(|(p, t)| (p.clone(), fermi_poly(t))))
        {
            let blocks = multiplet::resolve(&basis, &op)
                .map_err(|why| format!("at powers {exponent:?}: {why}"))?;
            for (j, b) in &blocks {
                let g = &metric[j];
                for (i, row) in b.iter().enumerate() {
                    for (k, c) in row.iter().enumerate() {
                        if !c
                            .scale(&C::real(g[i].clone()))
                            .sub(&b[k][i].conj().scale(&C::real(g[k].clone())))
                            .is_zero()
                        {
                            return Err(format!(
                                "non-Hermitian spin block at powers {exponent:?}, 2S={j}"
                            ));
                        }
                    }
                }
            }
            if exponent.iter().all(|&p| p == 0) {
                for b in blocks.values() {
                    for (i, row) in b.iter().enumerate() {
                        for (k, c) in row.iter().enumerate() {
                            if (i == k && !c.sub(&energy).is_zero()) || (i != k && !c.is_zero()) {
                                return Err("H₀ is not scalar on the selected space".into());
                            }
                        }
                    }
                }
            }
            if blocks
                .values()
                .flatten()
                .flatten()
                .any(|c| c.eval(&reference).is_none())
            {
                return Err("singular SW coefficient at reference point".into());
            }
            let dot_powers = nodes.as_ref().map(|xs| interpolate(xs, &blocks));
            if let (Some(nodes), Some(poly)) = (&nodes, &dot_powers) {
                for (x, b) in nodes.iter().zip(blocks.values()) {
                    let value = poly
                        .iter()
                        .rev()
                        .fold(F::zero(), |s, c| s.scale(&C::real(x.clone())).add(c));
                    if !value.sub(&b[0][0]).is_zero() {
                        return Err("spin polynomial reconstruction failed".into());
                    }
                }
            }
            terms.push(Order {
                exponent,
                blocks,
                dot_powers,
            });
        }
        Ok(Self {
            source: m.name,
            modes: m.modes,
            particles,
            parameters,
            reference,
            gaps,
            nonzero,
            metric,
            variables: e.vars,
            order: e.order,
            error,
            basis,
            dimension: states.len(),
            invariant_dimension,
            terms,
        })
    }

    fn check_degree(&self, powers: &[u8]) -> Result<(), String> {
        if powers.len() != self.variables.len()
            || powers.iter().copied().map(u32::from).sum::<u32>() > self.order
        {
            return Err(format!(
                "expected powers in ({}) through computed total order {}",
                self.variables.join(", "),
                self.order
            ));
        }
        Ok(())
    }

    pub fn entry(&self, j: u32, row: usize, col: usize, powers: &[u8]) -> Result<F, String> {
        self.check_degree(powers)?;
        if self.basis.get(&j).is_none_or(|l| row.max(col) >= l.len()) {
            return Err(format!(
                "no matrix unit (2S={j}, {row}, {col}) in this manifold"
            ));
        }
        Ok(self
            .terms
            .iter()
            .find(|t| t.exponent == powers)
            .map_or_else(F::zero, |t| t.blocks[&j][row][col].clone()))
    }

    pub fn dot(&self, k: usize, powers: &[u8]) -> Result<F, String> {
        self.check_degree(powers)?;
        if self.terms[0]
            .dot_powers
            .as_ref()
            .is_none_or(|p| k >= p.len())
        {
            return Err(format!(
                "X^{k} is not an independent coupling on this space; read the spin blocks instead"
            ));
        }
        Ok(self
            .terms
            .iter()
            .find(|t| t.exponent == powers)
            .map_or_else(F::zero, |t| t.dot_powers.as_ref().unwrap()[k].clone()))
    }

    /// Coefficient of Tr(H^power), with the magnetic degeneracies restored.
    /// Convolve inside each multiplicity block, preserving matrix order.
    pub fn moment(&self, power: u32, powers: &[u8]) -> Result<F, String> {
        self.check_degree(powers)?;
        let mut trace = F::zero();
        for (&j, ladders) in &self.basis {
            let n = ladders.len();
            let mut identity = vec![vec![F::zero(); n]; n];
            for (i, row) in identity.iter_mut().enumerate() {
                row[i] = F::one();
            }
            let mut series = BTreeMap::from([(vec![0u8; powers.len()], identity)]);
            for _ in 0..power {
                let mut next = BTreeMap::new();
                for (p, a) in &series {
                    for term in &self.terms {
                        let Some(sum) = p
                            .iter()
                            .zip(&term.exponent)
                            .zip(powers)
                            .map(|((&x, &y), &limit)| x.checked_add(y).filter(|&s| s <= limit))
                            .collect::<Option<Vec<_>>>()
                        else {
                            continue;
                        };
                        let out = next
                            .entry(sum)
                            .or_insert_with(|| vec![vec![F::zero(); n]; n]);
                        for (row, dest) in a.iter().zip(out) {
                            for (x, b) in row.iter().zip(&term.blocks[&j]) {
                                if !x.is_zero() {
                                    for (z, y) in dest.iter_mut().zip(b) {
                                        *z = z.add(&x.mul(y));
                                    }
                                }
                            }
                        }
                    }
                }
                series = next;
            }
            if let Some(block) = series.get(powers) {
                for (i, row) in block.iter().enumerate() {
                    trace = trace.add(&row[i].scale(&C::from_i64(i64::from(j + 1))));
                }
            }
        }
        Ok(trace)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_casimirs_detect_triplets_with_interleaved_sites() {
        // Neither occupancy order nor site adjacency is a coupling convention.
        let spin = Doublets(vec![(0, 1), (2, 3), (4, 5), (6, 7)]);
        let sites = [0, 0, 1, 1, 0, 0, 1, 1];
        let square = |d: Doublets| {
            let z = d.s_z();
            d.s_minus().mul(&d.s_plus()).add(&z.mul(&z)).add(&z)
        };
        let h = square(Doublets(vec![(0, 1), (4, 5)])).add(&square(Doublets(vec![(2, 3), (6, 7)])));
        let states = sector(8, 4).unwrap();
        assert_eq!(states.len(), 70);
        for (sign, triplets) in [(-1, true), (0, false), (1, false)] {
            let (energy, vectors, _) =
                ground(vec![(F::one(), h.scale(&C::from_i64(sign)))], &states, &[]).unwrap();
            let basis = multiplet::decompose(&spin, &vectors).unwrap();
            let nodes = dot_nodes(&basis, &spin, &sites);
            if !triplets {
                assert!(nodes.is_none());
                continue;
            }
            assert_eq!(energy, F::constant(C::from_i64(-4)));
            let xs = nodes.unwrap();
            assert_eq!(xs, [-2, -1, 1].map(Q::from_i64));
            let blocks = multiplet::resolve(&basis, &square(spin.clone()).over::<F>()).unwrap();
            assert_eq!(
                interpolate(&xs, &blocks),
                [4, 2, 0].map(|n| F::constant(C::from_i64(n)))
            );
            assert!(multiplet::resolve(&basis, &spin.s_z()).is_err());
            assert!(multiplet::resolve(&basis, &FermiPoly::hop(2, 0)).is_err());
        }
    }

    #[test]
    fn joint_levels_change_across_the_crossing() {
        let states = sector(2, 1).unwrap();
        let parts = vec![
            (F::var(0), FermiPoly::number(0)),
            (F::var(1), FermiPoly::number(1)),
        ];
        assert!(ground(parts.clone(), &states, &[Q::one(), Q::one()]).is_err());
        for (point, occupation) in [([1, 2], 1), ([2, 1], 2)] {
            let (_, vectors, gaps) =
                ground(parts.clone(), &states, &point.map(Q::from_i64)).unwrap();
            assert_eq!(vectors, vec![Ket::from([(occupation, C::one())])]);
            assert_eq!(gaps[0].eval(&point.map(Q::from_i64)).unwrap(), C::one());
        }
    }
}
