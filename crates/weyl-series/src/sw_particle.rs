//! The vacuum energy and the one-particle hopping amplitudes of a Schrieffer–Wolff
//! Hamiltonian per unit cell of spins 1/2.
//!
//! The vacuum is the product of the ground states of the cells under `H₀`, and a particle
//! is a cell in its lowest excited level. That level is the smallest excitation energy of
//! the lattice, so the states with one particle fill an eigenspace of `H₀`, and `H_eff`,
//! which commutes with `H₀`, maps it to itself. Every monomial of `H_eff` is a product of
//! operators on separate cells, so its matrix elements between product states factorize:
//! a cell left in the vacuum contributes its vacuum expectation value, and the cell the
//! particle leaves and the one it enters contribute the transition operators between the
//! two levels.
use std::collections::BTreeMap;

use weyl_canonical::CRational as C;
use weyl_num::roots::{UniPoly, roots_in_field};
use weyl_num::{Cyclotomic, Rational as Q};
use weyl_sir::{CellModes, EffectiveHamiltonian, FermiSwModel, FermiTerm, SpinPower};

/// The largest cell: 4 spins 1/2.
const MAX_SPINS: usize = 4;

type Matrix = Vec<Vec<C>>;
/// A displacement in cells, `(x, y)`.
pub type Hop = (i32, i32);

fn zeros(d: usize) -> Matrix {
    vec![vec![C::zero(); d]; d]
}

fn identity(d: usize) -> Matrix {
    let mut m = zeros(d);
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = C::one();
    }
    m
}

fn product(a: &Matrix, b: &Matrix) -> Matrix {
    let d = a.len();
    let mut out = zeros(d);
    for i in 0..d {
        for k in 0..d {
            if a[i][k].is_zero() {
                continue;
            }
            for j in 0..d {
                if !b[k][j].is_zero() {
                    out[i][j] = &out[i][j] + &(&a[i][k] * &b[k][j]);
                }
            }
        }
    }
    out
}

fn add_scaled(target: &mut Matrix, m: &Matrix, c: &C) {
    for (row, source) in target.iter_mut().zip(m) {
        for (entry, value) in row.iter_mut().zip(source) {
            if !value.is_zero() {
                *entry = &*entry + &(value * c);
            }
        }
    }
}

fn trace(m: &Matrix) -> C {
    let mut total = C::zero();
    for (i, row) in m.iter().enumerate() {
        total = &total + &row[i];
    }
    total
}

/// The product of the factors `Π_↑`, `S⁺` and `S⁻` on separate spins of a cell, in the
/// basis whose bit `k` says that spin `k` is up.
#[allow(clippy::needless_range_loop)]
fn local(d: usize, factors: &[(u32, i16, i16)]) -> Result<Matrix, String> {
    let mut m = zeros(d);
    'states: for state in 0..d {
        let mut image = state;
        for &(k, shift, m2) in factors {
            let up = state >> k & 1 == 1;
            match (shift, m2) {
                (0, 1) if up => {}
                (1, -1) if !up => image |= 1 << k,
                (-1, 1) if up => image &= !(1 << k),
                (0, 1) | (1, -1) | (-1, 1) => continue 'states,
                _ => return Err("the model has a spin above 1/2".into()),
            }
        }
        m[image][state] = C::one();
    }
    Ok(m)
}

/// The distinct eigenvalues of a Hermitian matrix with rational spectrum, ascending.
fn levels(h: &Matrix) -> Result<Vec<Q>, String> {
    let d = h.len();
    // Faddeev–LeVerrier: `M₁ = 1`, `c_{d−k} = −tr(h M_k)/k`, `M_{k+1} = h M_k + c_{d−k}`.
    let mut coeffs = vec![Q::zero(); d + 1];
    coeffs[d] = Q::one();
    let mut m = identity(d);
    for k in 1..=d {
        let hm = product(h, &m);
        let t = trace(&hm);
        let Some(t) = t.as_real() else {
            return Err("the unperturbed Hamiltonian of a cell is not Hermitian".into());
        };
        let c = -(t * &Q::from_i64(k as i64).inv().map_err(|e| e.to_string())?);
        m = hm;
        add_scaled(&mut m, &identity(d), &C::real(c.clone()));
        coeffs[d - k] = c;
    }
    let found = roots_in_field(&UniPoly::new(
        1,
        coeffs
            .into_iter()
            .map(|c| Cyclotomic::from_rational(1, c))
            .collect(),
    ));
    if !found.complete || found.cofactor.coeffs.len() > 1 {
        return Err(
            "the levels of a cell under the unperturbed Hamiltonian are not rational".into(),
        );
    }
    let mut roots = found
        .roots
        .iter()
        .map(|r| r.as_rational().ok_or("a level of a cell is not rational"))
        .collect::<Result<Vec<_>, _>>()?;
    roots.sort();
    Ok(roots)
}

/// The projector on the level `e`: `Π_{e′ ≠ e} (h − e′)/(e − e′)`.
fn projector(h: &Matrix, all: &[Q], e: &Q) -> Result<Matrix, String> {
    let d = h.len();
    let mut p = identity(d);
    for other in all.iter().filter(|o| *o != e) {
        let mut factor = h.clone();
        add_scaled(&mut factor, &identity(d), &C::real(-other.clone()));
        let scale = (e - other).inv().map_err(|e| e.to_string())?;
        let mut scaled = zeros(d);
        add_scaled(&mut scaled, &factor, &C::real(scale));
        p = product(&p, &scaled);
    }
    Ok(p)
}

/// The factors `(spin, shift, 2m)` of a monomial on one cell.
type Factors = Vec<(u32, i16, i16)>;

/// What one cell contributes to a matrix element of a monomial.
struct Local {
    /// Its vacuum expectation value.
    vacuum: C,
    /// `P₁ O P₁`: the particle stays on the cell.
    stays: Matrix,
    /// `P₁ O P₀`: the particle arrives.
    arrives: Matrix,
    /// `P₀ O P₁`: the particle leaves.
    leaves: Matrix,
}

/// The series of the one-particle sector, each by order from 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OneParticle {
    /// How many states the excited level of a cell has.
    pub multiplicity: usize,
    /// The vacuum energy per cell.
    pub vacuum: Vec<Q>,
    /// The amplitude of moving the particle by each displacement; the zero displacement
    /// holds the energy of the particle above the vacuum. The amplitudes of opposite
    /// displacements are conjugate.
    pub hops: BTreeMap<Hop, Vec<C>>,
}

impl OneParticle {
    /// `ω(k) = Σ_δ t_δ e^{−ik·δ}` at `k = 0`, or at `π` in every direction, where the
    /// imaginary parts of opposite displacements cancel.
    pub fn omega(&self, pi: bool) -> Vec<Q> {
        let orders = self.vacuum.len();
        let mut out = vec![Q::zero(); orders];
        for (&(x, y), series) in &self.hops {
            let odd = pi && (x + y).rem_euclid(2) == 1;
            for (total, c) in out.iter_mut().zip(series) {
                *total = if odd {
                    &*total - &c.re
                } else {
                    &*total + &c.re
                };
            }
        }
        out
    }
}

/// The levels of one cell under `H₀`: the vacuum and the particle.
struct Levels {
    /// The dimension of the cell.
    d: usize,
    /// The energies of the vacuum and of the excited level.
    energies: (Q, Q),
    p0: Matrix,
    p1: Matrix,
    multiplicity: usize,
}

fn spin_only(term: &FermiTerm) -> Result<(), String> {
    if term.create.is_empty() && term.annihilate.is_empty() && term.bose.is_empty() {
        Ok(())
    } else {
        Err("the operator acts on fermion or boson modes".into())
    }
}

fn levels_of(cell: &FermiSwModel, effective: &EffectiveHamiltonian) -> Result<Levels, String> {
    if effective.cell.is_none() {
        return Err("it is not an expansion per unit cell of a lattice".into());
    }
    if effective.vars.len() != 1 {
        return Err("the expansion has several parameters".into());
    }
    if !cell.modes.is_empty() || !cell.bose_modes.is_empty() || cell.spins.is_empty() {
        return Err(
            "the cell holds fermion or boson modes; the product vacuum is read for spins 1/2"
                .into(),
        );
    }
    if cell.spins.iter().any(|s| s.two_s != 1) {
        return Err("the model has a spin above 1/2".into());
    }
    let spins = cell.spins.len();
    if spins > MAX_SPINS {
        return Err(format!(
            "a cell holds {spins} spins; at most {MAX_SPINS} are read"
        ));
    }
    let d = 1usize << spins;
    let mut h = zeros(d);
    for term in &cell.h0 {
        spin_only(term)?;
        let on: Vec<(u32, i16, i16)> = term
            .spin
            .iter()
            .map(|&SpinPower { spin, shift, m2 }| (spin, shift, m2))
            .collect();
        add_scaled(
            &mut h,
            &local(d, &on)?,
            &C::new(term.re.clone(), term.im.clone()),
        );
    }
    if (0..d).any(|i| (0..d).any(|j| h[i][j] != h[j][i].conj())) {
        return Err("the unperturbed Hamiltonian of a cell is not Hermitian".into());
    }
    let basis: Vec<_> = (0..d)
        .filter(|&i| cell.is_physical(|k| i & (1 << k) != 0))
        .collect();
    let restricted: Matrix = basis
        .iter()
        .map(|&i| basis.iter().map(|&j| h[i][j].clone()).collect())
        .collect();
    let all = levels(&restricted)?;
    if all.len() < 2 {
        return Err("the cell has a single level under the unperturbed Hamiltonian".into());
    }
    let embed = |e: &Q| -> Result<Matrix, String> {
        let block = projector(&restricted, &all, e)?;
        let mut out = zeros(d);
        for (i, &a) in basis.iter().enumerate() {
            for (j, &b) in basis.iter().enumerate() {
                out[a][b] = block[i][j].clone();
            }
        }
        Ok(out)
    };
    let (p0, p1) = (embed(&all[0])?, embed(&all[1])?);
    if trace(&p0) != C::one() {
        return Err(
            "the lowest level of a cell is degenerate; the vacuum is not a product state".into(),
        );
    }
    let multiplicity = (1..=d)
        .find(|&n| trace(&p1) == C::from_i64(n as i64))
        .ok_or("internal: the projector on the excited level has no integer rank")?;
    Ok(Levels {
        d,
        energies: (all[0].clone(), all[1].clone()),
        p0,
        p1,
        multiplicity,
    })
}

/// The factors of a term on each cell it acts on.
fn by_cell(term: &FermiTerm, at: &CellModes) -> Result<BTreeMap<Hop, Factors>, String> {
    spin_only(term)?;
    let mut cells: BTreeMap<Hop, Factors> = BTreeMap::new();
    for power in &term.spin {
        let &(x, y, _, k) = at
            .spin_at
            .get(power.spin as usize)
            .ok_or("the operator names a spin outside its cells")?;
        cells
            .entry((x, y))
            .or_default()
            .push((k, power.shift, power.m2));
    }
    Ok(cells)
}

fn conjugate_transpose(m: &Matrix) -> Matrix {
    let d = m.len();
    let mut out = zeros(d);
    for (i, row) in m.iter().enumerate() {
        for (j, c) in row.iter().enumerate() {
            out[j][i] = c.conj();
        }
    }
    out
}

/// The amplitudes `A(δ)`, by order from 0, with which the local operator `dressed`, written
/// in the frame of the effective Hamiltonian, takes the product vacuum to the cell `δ` in
/// its excited level.
fn amplitudes(
    cell: &FermiSwModel,
    dressed: &EffectiveHamiltonian,
    orders: usize,
) -> Result<BTreeMap<Hop, Vec<Matrix>>, String> {
    let Levels { d, p0, p1, .. } = levels_of(cell, dressed)?;
    let at = dressed.cell.as_ref().expect("checked by `levels_of`");
    let mut cache: BTreeMap<Factors, (C, Matrix)> = BTreeMap::new();
    let mut out: BTreeMap<Hop, Vec<Matrix>> = BTreeMap::new();
    for (exponents, terms) in &dressed.terms {
        let order = exponents.iter().map(|&e| e as usize).sum::<usize>();
        if order >= orders {
            continue;
        }
        for term in terms {
            let cells = by_cell(term, at)?;
            for on in cells.values() {
                if !cache.contains_key(on) {
                    let o = local(d, on)?;
                    let entry = (trace(&product(&p0, &o)), product(&product(&p1, &o), &p0));
                    cache.insert(on.clone(), entry);
                }
            }
            let c = C::new(term.re.clone(), term.im.clone());
            for (&excited, on) in &cells {
                let mut weight = c.clone();
                for (_, other) in cells.iter().filter(|(u, _)| **u != excited) {
                    weight = &weight * &cache[other].0;
                }
                if weight.is_zero() {
                    continue;
                }
                let series = out.entry(excited).or_insert_with(|| vec![zeros(d); orders]);
                add_scaled(&mut series[order], &cache[on].1, &weight);
            }
        }
    }
    Ok(out)
}

/// The one-particle weight of two observables `A = Σ_R T_R a`, `B = Σ_R T_R b`: with
/// `O(k) = N^{−1/2} Σ_R e^{ik·R} T_R o`, the sum of `⟨vac| A(k)† |ψ⟩⟨ψ| B(k) |vac⟩` over
/// the states `ψ` of one particle of momentum `k` is `Σ_Δ w_Δ e^{−ik·Δ}`. `left` and
/// `right` are the local parts `a` and `b` at the origin in the frame of the effective
/// Hamiltonian, where the vacuum is the product state and the particle a cell in its
/// excited level: with `A(δ)`, `B(δ)` the amplitudes with which they excite the cell `δ`,
/// `w_Δ = Σ_δ tr A(δ)† B(δ + Δ)`. For `A = B`, `w_{−Δ}` is the conjugate of `w_Δ` and this
/// is `I(k) = Σ_Δ (Re w_Δ cos(k·Δ) + Im w_Δ sin(k·Δ))`. The series are by order from 0.
pub fn one_particle_weight(
    cell: &FermiSwModel,
    left: &EffectiveHamiltonian,
    right: &EffectiveHamiltonian,
) -> Result<BTreeMap<Hop, Vec<C>>, String> {
    let orders = left.order.min(right.order) as usize + 1;
    let bras = amplitudes(cell, left, orders)?;
    let kets = amplitudes(cell, right, orders)?;
    let mut out: BTreeMap<Hop, Vec<C>> = BTreeMap::new();
    for (&from, left) in &bras {
        for (&to, right) in &kets {
            let delta = (to.0 - from.0, to.1 - from.1);
            for (a, bra) in left.iter().enumerate() {
                let bra = conjugate_transpose(bra);
                for (b, ket) in right.iter().enumerate().take(orders - a) {
                    let value = trace(&product(&bra, ket));
                    if value.is_zero() {
                        continue;
                    }
                    let series = out.entry(delta).or_insert_with(|| vec![C::zero(); orders]);
                    series[a + b] = &series[a + b] + &value;
                }
            }
        }
    }
    out.retain(|_, series| series.iter().any(|c| !c.is_zero()));
    Ok(out)
}

/// The one-particle sector of `effective`, the expansion per unit cell of a lattice whose
/// cell is the model `cell`.
pub fn one_particle(
    cell: &FermiSwModel,
    effective: &EffectiveHamiltonian,
) -> Result<OneParticle, String> {
    let Levels {
        d,
        energies,
        p0,
        p1,
        multiplicity,
    } = levels_of(cell, effective)?;
    let at = effective.cell.as_ref().expect("checked by `levels_of`");
    let all = [energies.0, energies.1];
    let per_state = C::real(
        Q::from_i64(multiplicity as i64)
            .inv()
            .map_err(|e| e.to_string())?,
    );

    let orders = effective.order as usize + 1;
    let mut vacuum = vec![Q::zero(); orders];
    let mut hops: BTreeMap<Hop, Vec<C>> = BTreeMap::new();
    vacuum[0] = all[0].clone();
    hops.insert((0, 0), vec![C::zero(); orders]);
    hops.get_mut(&(0, 0)).expect("just inserted")[0] = C::real(&all[1] - &all[0]);

    let mut cache: BTreeMap<Vec<(u32, i16, i16)>, Local> = BTreeMap::new();
    for (exponents, terms) in &effective.terms {
        let order = exponents.iter().map(|&e| e as usize).sum::<usize>();
        if order == 0 || order >= orders {
            continue;
        }
        let mut energy = C::zero();
        let mut blocks: BTreeMap<Hop, Matrix> = BTreeMap::new();
        for term in terms {
            let cells = by_cell(term, at)?;
            for on in cells.values() {
                if !cache.contains_key(on) {
                    let o = local(d, on)?;
                    let entry = Local {
                        vacuum: trace(&product(&p0, &o)),
                        stays: product(&product(&p1, &o), &p1),
                        arrives: product(&product(&p1, &o), &p0),
                        leaves: product(&product(&p0, &o), &p1),
                    };
                    cache.insert(on.clone(), entry);
                }
            }
            let c = C::new(term.re.clone(), term.im.clone());
            let parts: Vec<(Hop, &Local)> = cells.iter().map(|(&u, on)| (u, &cache[on])).collect();
            let others = |skip: &[usize]| {
                let mut value = c.clone();
                for (i, (_, part)) in parts.iter().enumerate() {
                    if !skip.contains(&i) {
                        value = &value * &part.vacuum;
                    }
                }
                value
            };
            let in_vacuum = others(&[]);
            energy = &energy + &in_vacuum;
            for (i, (from, leaving)) in parts.iter().enumerate() {
                // The translate that puts this cell on the particle, less the vacuum
                // energy the same translate has without the particle.
                let weight = others(&[i]);
                let stay = blocks.entry((0, 0)).or_insert_with(|| zeros(d));
                add_scaled(stay, &leaving.stays, &weight);
                add_scaled(stay, &p1, &-&in_vacuum);
                for (j, (to, arriving)) in parts.iter().enumerate() {
                    if i == j {
                        continue;
                    }
                    let weight = others(&[i, j]);
                    if weight.is_zero() {
                        continue;
                    }
                    add_scaled(
                        blocks
                            .entry((to.0 - from.0, to.1 - from.1))
                            .or_insert_with(|| zeros(d)),
                        &product(&arriving.arrives, &leaving.leaves),
                        &weight,
                    );
                }
            }
        }
        vacuum[order] = energy
            .as_real()
            .cloned()
            .ok_or("the vacuum energy is not real")?;
        for (delta, block) in blocks {
            let amplitude = &trace(&block) * &per_state;
            let mut rest = block;
            add_scaled(&mut rest, &p1, &-&amplitude);
            if rest.iter().flatten().any(|c| !c.is_zero()) {
                return Err(format!(
                    "at order {order} the excited level of a cell, {multiplicity} states, moves by ({}, {}) with amplitudes that differ between its states: the particle has several bands",
                    delta.0, delta.1
                ));
            }
            if !amplitude.is_zero() {
                hops.entry(delta).or_insert_with(|| vec![C::zero(); orders])[order] = amplitude;
            }
        }
    }
    for (&(x, y), series) in &hops {
        let mirrored = hops
            .get(&(-x, -y))
            .is_some_and(|m| m.iter().zip(series).all(|(m, c)| *m == c.conj()));
        if !mirrored {
            return Err(format!(
                "the hopping amplitudes by ({x}, {y}) and by ({}, {}) are not conjugate",
                -x, -y
            ));
        }
    }
    Ok(OneParticle {
        multiplicity,
        vacuum,
        hops,
    })
}
