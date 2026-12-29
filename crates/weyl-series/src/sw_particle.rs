//! The vacuum energy, one-particle hopping amplitudes (single-band or multi-band), and
//! one-particle spectral weights of a Schrieffer–Wolff Hamiltonian per unit cell of
//! spin-1/2 and/or fermion modes.
//!
//! The vacuum is the product of the ground states of the cells under `H₀`, and a particle
//! is a cell in its lowest excited level. That level is the smallest excitation energy of
//! the lattice, so the states with one particle fill an eigenspace of `H₀`, and `H_eff`,
//! which commutes with `H₀`, maps it to itself. Every monomial of `H_eff` factorizes into
//! cell-local operators (accounting for Jordan–Wigner fermion exchange signs across cells):
//! a spectator cell left in the vacuum contributes its vacuum expectation value, and the
//! cell the particle leaves and the one it enters contribute the transition operators
//! between the two levels.
use std::collections::BTreeMap;

use weyl_canonical::CRational as C;
use weyl_num::roots::{UniPoly, roots_in_field};
use weyl_num::{Cyclotomic, Rational as Q};
use weyl_sir::{CellModes, EffectiveHamiltonian, FermiSwModel, FermiTerm, SpinPower};

/// The largest cell Hilbert space: up to 4 fermion modes and/or spins 1/2 (`d <= 16`).
const MAX_LOCAL_BITS: usize = 4;

pub type Matrix = Vec<Vec<C>>;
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

/// Cell-local normal-ordered factors `(create_fermions, annihilate_fermions, spins)`.
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Factors {
    create: Vec<u32>,
    annihilate: Vec<u32>,
    spin: Vec<(u32, i16, i16)>,
}

/// Matrix of a cell-local normal-ordered fermion ⊗ spin-1/2 operator in the basis whose
/// low `n_fermi` bits are fermion occupations (with Jordan–Wigner order `0 < 1 < …`) and
/// next `n_spins` bits indicate spin-up.
#[allow(clippy::needless_range_loop)]
fn local(d: usize, n_fermi: usize, factors: &Factors) -> Result<Matrix, String> {
    let mut m = zeros(d);
    'states: for state in 0..d {
        let mut image = state;
        let mut negative = false;
        // Annihilation operators act right-to-left (highest index first in normal order).
        for &mode in factors.annihilate.iter().rev() {
            let bit = 1usize << mode;
            if image & bit == 0 {
                continue 'states;
            }
            let lower_mask = bit - 1;
            if (image & lower_mask).count_ones() % 2 == 1 {
                negative = !negative;
            }
            image &= !bit;
        }
        // Creation operators act right-to-left.
        for &mode in factors.create.iter().rev() {
            let bit = 1usize << mode;
            if image & bit != 0 {
                continue 'states;
            }
            let lower_mask = bit - 1;
            if (image & lower_mask).count_ones() % 2 == 1 {
                negative = !negative;
            }
            image |= bit;
        }
        for &(k, shift, m2) in &factors.spin {
            let bit_pos = n_fermi + k as usize;
            let up = (image >> bit_pos) & 1 == 1;
            match (shift, m2) {
                (0, 1) if up => {}
                (1, -1) if !up => image |= 1 << bit_pos,
                (-1, 1) if up => image &= !(1 << bit_pos),
                (0, 1) | (1, -1) | (-1, 1) => continue 'states,
                _ => return Err("the model has a spin above 1/2".into()),
            }
        }
        m[image][state] = if negative { -C::one() } else { C::one() };
    }
    Ok(m)
}

/// The distinct eigenvalues of a Hermitian matrix with rational spectrum, ascending.
pub(crate) fn levels(h: &Matrix) -> Result<Vec<Q>, String> {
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
pub(crate) fn projector(h: &Matrix, all: &[Q], e: &Q) -> Result<Matrix, String> {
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

/// Fermion parity (`0` = even, `1` = odd) of a projector's support, or `None` if it mixes parities.
fn subspace_parity(p: &Matrix, n_fermi: usize) -> Option<u32> {
    if n_fermi == 0 {
        return Some(0);
    }
    let fermi_mask = (1usize << n_fermi) - 1;
    let mut parity = None;
    for (i, row) in p.iter().enumerate() {
        if row.iter().all(C::is_zero) {
            continue;
        }
        let par = (i & fermi_mask).count_ones() & 1;
        match parity {
            None => parity = Some(par),
            Some(prev) if prev == par => {}
            Some(_) => return None,
        }
    }
    parity
}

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

/// Multi-band one-particle sector: projected hopping matrices `P₁ T_δ P₁` by order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiBand {
    /// Dimension of the cell's lowest excited level (number of bands).
    pub multiplicity: usize,
    /// Projector onto the cell's lowest excited level.
    pub projector: Matrix,
    /// The vacuum energy per cell, by order from 0.
    pub vacuum: Vec<Q>,
    /// Projected hopping matrices `P₁ T_δ P₁` (in the cell basis), by displacement and order.
    /// Satisfies `T_{−δ} = T_δ†`.
    pub blocks: BTreeMap<Hop, Vec<Matrix>>,
}

/// The levels of one cell under `H₀`: the vacuum and the particle.
struct Levels {
    /// The dimension of the cell.
    d: usize,
    /// Number of fermion modes in a cell.
    n_fermi: usize,
    /// The energies of the vacuum and of the excited level.
    energies: (Q, Q),
    p0: Matrix,
    p1: Matrix,
    multiplicity: usize,
    /// Whether the one-particle excitation changes the cell's fermion parity.
    fermionic_excitation: bool,
}

fn no_bosons(term: &FermiTerm) -> Result<(), String> {
    if term.bose.is_empty() {
        Ok(())
    } else {
        Err("the operator acts on unbounded boson modes".into())
    }
}

fn levels_of(cell: &FermiSwModel, effective: &EffectiveHamiltonian) -> Result<Levels, String> {
    if effective.cell.is_none() {
        return Err("it is not an expansion per unit cell of a lattice".into());
    }
    if effective.vars.len() != 1 {
        return Err("the expansion has several parameters".into());
    }
    if !cell.bose_modes.is_empty() {
        return Err(
            "the cell holds boson modes; single-particle sectors require a finite-dimensional cell"
                .into(),
        );
    }
    if cell.modes.is_empty() && cell.spins.is_empty() {
        return Err("the cell has no spin or fermion degrees of freedom".into());
    }
    if cell.spins.iter().any(|s| s.two_s != 1) {
        return Err("the model has a spin above 1/2".into());
    }
    let n_fermi = cell.modes.len();
    let n_spins = cell.spins.len();
    let total_bits = n_fermi + n_spins;
    if total_bits > MAX_LOCAL_BITS {
        return Err(format!(
            "a cell holds {total_bits} fermion/spin-1/2 modes; at most {MAX_LOCAL_BITS} are read"
        ));
    }
    let d = 1usize << total_bits;
    let mut h = zeros(d);
    for term in &cell.h0 {
        no_bosons(term)?;
        let factors = Factors {
            create: term.create.clone(),
            annihilate: term.annihilate.clone(),
            spin: term
                .spin
                .iter()
                .map(|&SpinPower { spin, shift, m2 }| (spin, shift, m2))
                .collect(),
        };
        add_scaled(&mut h, &local(d, n_fermi, &factors)?, &term.coeff.clone());
    }
    if (0..d).any(|i| (0..d).any(|j| h[i][j] != h[j][i].conj())) {
        return Err("the unperturbed Hamiltonian of a cell is not Hermitian".into());
    }
    let basis: Vec<_> = (0..d)
        .filter(|&i| cell.is_physical(|k| i & (1 << (n_fermi + k)) != 0))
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
    let p0_par = subspace_parity(&p0, n_fermi)
        .ok_or("the vacuum of a cell does not have definite fermion parity")?;
    let p1_par = subspace_parity(&p1, n_fermi)
        .ok_or("the excited level of a cell mixes even and odd fermion parities")?;
    let fermionic_excitation = p0_par != p1_par;
    if fermionic_excitation && p0_par == 1 {
        return Err(
            "the vacuum of a cell has odd fermion parity; fermionic one-particle hopping requires an even-parity cell vacuum"
                .into(),
        );
    }
    Ok(Levels {
        d,
        n_fermi,
        energies: (all[0].clone(), all[1].clone()),
        p0,
        p1,
        multiplicity,
        fermionic_excitation,
    })
}

/// Cell ordering key matching `sw_lattice` (`(y, x)` lexicographic).
fn cell_order((x, y): Hop) -> (i32, i32) {
    (y, x)
}

/// The factors of a term grouped by cell in ascending cell order `(y, x)`, together with
/// whether reordering its fermion operators into cell-grouped order flips the sign.
fn cell_strides(cell: &FermiSwModel) -> (u32, u32) {
    let sites = cell.geometry.sites.max(1);
    (
        (cell.modes.len() as u32) / sites,
        (cell.spins.len() as u32) / sites,
    )
}

fn by_cell(
    term: &FermiTerm,
    at: &CellModes,
    nf_per_site: u32,
    ns_per_site: u32,
) -> Result<(BTreeMap<Hop, Factors>, bool), String> {
    no_bosons(term)?;
    let mut cells: BTreeMap<Hop, Factors> = BTreeMap::new();
    let mut fermi_cells: Vec<(i32, i32)> =
        Vec::with_capacity(term.create.len() + term.annihilate.len());
    for &mode in &term.create {
        let &(x, y, s, k) = at
            .fermion_at
            .get(mode as usize)
            .ok_or("the operator names a fermion mode outside its cells")?;
        fermi_cells.push(cell_order((x, y)));
        cells
            .entry((x, y))
            .or_default()
            .create
            .push(s * nf_per_site + k);
    }
    for &mode in &term.annihilate {
        let &(x, y, s, k) = at
            .fermion_at
            .get(mode as usize)
            .ok_or("the operator names a fermion mode outside its cells")?;
        fermi_cells.push(cell_order((x, y)));
        cells
            .entry((x, y))
            .or_default()
            .annihilate
            .push(s * nf_per_site + k);
    }
    // Stable sort inversion parity: sign from grouping fermion operators by cell order.
    let mut negative = false;
    for i in 0..fermi_cells.len() {
        for j in (i + 1)..fermi_cells.len() {
            if fermi_cells[i] > fermi_cells[j] {
                negative = !negative;
            }
        }
    }
    // Within each cell, ensure local create/annihilate indices are sorted in normal order.
    for factors in cells.values_mut() {
        for list in [&mut factors.create, &mut factors.annihilate] {
            for i in 1..list.len() {
                let mut j = i;
                while j > 0 && list[j - 1] > list[j] {
                    list.swap(j - 1, j);
                    negative = !negative;
                    j -= 1;
                }
            }
        }
    }
    for power in &term.spin {
        let &(x, y, s, k) = at
            .spin_at
            .get(power.spin as usize)
            .ok_or("the operator names a spin outside its cells")?;
        cells
            .entry((x, y))
            .or_default()
            .spin
            .push((s * ns_per_site + k, power.shift, power.m2));
    }
    Ok((cells, negative))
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
    let Levels {
        d, n_fermi, p0, p1, ..
    } = levels_of(cell, dressed)?;
    let at = dressed.cell.as_ref().expect("checked by `levels_of`");
    let (nf_per_site, ns_per_site) = cell_strides(cell);
    let mut cache: BTreeMap<Factors, (C, Matrix)> = BTreeMap::new();
    let mut out: BTreeMap<Hop, Vec<Matrix>> = BTreeMap::new();
    for (exponents, terms) in &dressed.terms {
        let order = exponents.iter().map(|&e| e as usize).sum::<usize>();
        if order >= orders {
            continue;
        }
        for term in terms {
            let (cells, group_neg) = by_cell(term, at, nf_per_site, ns_per_site)?;
            for on in cells.values() {
                if !cache.contains_key(on) {
                    let o = local(d, n_fermi, on)?;
                    let entry = (trace(&product(&p0, &o)), product(&product(&p1, &o), &p0));
                    cache.insert(on.clone(), entry);
                }
            }
            let c = term.coeff.clone();
            let c = if group_neg { -c } else { c };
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

/// Combine intra-cell site weights and cross-weights `w_{α,β}(Δ)` with G1 unit-cell
/// fractional/integer site positions `r_α` into the neutron-scattering dynamical structure
/// factor `S(q) = Σ_{α,β} e^{i q·(r_α − r_β)} Σ_Δ w_{α,β}(Δ) e^{−i q·Δ}`.
///
/// Returns exact `f64` series coefficients by perturbation order `0..orders` at momentum
/// `q` (in reciprocal-lattice radians where lattice vectors have period `2π`).
pub type PairWeight<'a> = ((usize, usize), &'a BTreeMap<Hop, Vec<C>>);

pub fn structure_factor(
    positions: &[[f64; 2]],
    weights: &[PairWeight<'_>],
    q: [f64; 2],
    orders: usize,
) -> Vec<f64> {
    let mut out = vec![0.0f64; orders];
    for &((alpha, beta), table) in weights {
        let Some(&ra) = positions.get(alpha) else {
            continue;
        };
        let Some(&rb) = positions.get(beta) else {
            continue;
        };
        let dr = [ra[0] - rb[0], ra[1] - rb[1]];
        for (&(dx, dy), series) in table {
            let phase = q[0] * (dr[0] - f64::from(dx)) + q[1] * (dr[1] - f64::from(dy));
            let (sin_p, cos_p) = phase.sin_cos();
            for (dst, c) in out.iter_mut().zip(series) {
                *dst += c.re.to_f64() * cos_p - c.im.to_f64() * sin_p;
            }
        }
    }
    out
}

/// The multi-band one-particle sector of `effective` on a lattice whose cell is `cell`.
pub fn one_particle_bands(
    cell: &FermiSwModel,
    effective: &EffectiveHamiltonian,
) -> Result<MultiBand, String> {
    let Levels {
        d,
        n_fermi,
        energies,
        p0,
        p1,
        multiplicity,
        fermionic_excitation,
    } = levels_of(cell, effective)?;
    let at = effective.cell.as_ref().expect("checked by `levels_of`");
    let orders = effective.order as usize + 1;
    let mut vacuum = vec![Q::zero(); orders];
    vacuum[0] = energies.0.clone();

    let mut blocks: BTreeMap<Hop, Vec<Matrix>> = BTreeMap::new();
    let mut zero_series = vec![zeros(d); orders];
    add_scaled(
        &mut zero_series[0],
        &p1,
        &C::real(&energies.1 - &energies.0),
    );
    blocks.insert((0, 0), zero_series);

    let (nf_per_site, ns_per_site) = cell_strides(cell);
    let mut cache: BTreeMap<Factors, Local> = BTreeMap::new();
    for (exponents, terms) in &effective.terms {
        let order = exponents.iter().map(|&e| e as usize).sum::<usize>();
        if order == 0 || order >= orders {
            continue;
        }
        let mut energy = C::zero();
        let mut order_blocks: BTreeMap<Hop, Matrix> = BTreeMap::new();
        for term in terms {
            let (cells, group_neg) = by_cell(term, at, nf_per_site, ns_per_site)?;
            for on in cells.values() {
                if !cache.contains_key(on) {
                    let o = local(d, n_fermi, on)?;
                    let entry = Local {
                        vacuum: trace(&product(&p0, &o)),
                        stays: product(&product(&p1, &o), &p1),
                        arrives: product(&product(&p1, &o), &p0),
                        leaves: product(&product(&p0, &o), &p1),
                    };
                    cache.insert(on.clone(), entry);
                }
            }
            let c = term.coeff.clone();
            let c = if group_neg { -c } else { c };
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
            for (i, &(from, leaving)) in parts.iter().enumerate() {
                let weight = others(&[i]);
                let stay = order_blocks.entry((0, 0)).or_insert_with(|| zeros(d));
                add_scaled(stay, &leaving.stays, &weight);
                add_scaled(stay, &p1, &-&in_vacuum);
                for (j, &(to, arriving)) in parts.iter().enumerate() {
                    if i == j {
                        continue;
                    }
                    let mut weight = others(&[i, j]);
                    if weight.is_zero() {
                        continue;
                    }
                    // When a fermionic excitation hops from an earlier cell to a later cell,
                    // O_to passes the excited cell `from`, contributing (−1).
                    if fermionic_excitation && cell_order(from) < cell_order(to) {
                        weight = -weight;
                    }
                    add_scaled(
                        order_blocks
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
        for (delta, block) in order_blocks {
            if block.iter().flatten().any(|c| !c.is_zero()) {
                let series = blocks
                    .entry(delta)
                    .or_insert_with(|| vec![zeros(d); orders]);
                series[order] = block;
            }
        }
    }
    for (&(x, y), series) in &blocks {
        let mirrored = blocks.get(&(-x, -y)).is_some_and(|m| {
            m.iter()
                .zip(series)
                .all(|(opp, cur)| *opp == conjugate_transpose(cur))
        });
        if !mirrored {
            return Err(format!(
                "the hopping matrices by ({x}, {y}) and by ({}, {}) are not adjoint",
                -x, -y
            ));
        }
    }
    Ok(MultiBand {
        multiplicity,
        projector: p1,
        vacuum,
        blocks,
    })
}

/// The single-band one-particle sector of `effective`, the expansion per unit cell of a
/// lattice whose cell is the model `cell`.
pub fn one_particle(
    cell: &FermiSwModel,
    effective: &EffectiveHamiltonian,
) -> Result<OneParticle, String> {
    let bands = one_particle_bands(cell, effective)?;
    let multiplicity = bands.multiplicity;
    let p1 = &bands.projector;
    let per_state = C::real(
        Q::from_i64(multiplicity as i64)
            .inv()
            .map_err(|e| e.to_string())?,
    );
    let orders = bands.vacuum.len();
    let mut hops: BTreeMap<Hop, Vec<C>> = BTreeMap::new();
    for (delta, series) in bands.blocks {
        let mut scalar = vec![C::zero(); orders];
        for (order, block) in series.into_iter().enumerate() {
            let amplitude = &trace(&block) * &per_state;
            let mut rest = block;
            add_scaled(&mut rest, p1, &-&amplitude);
            if rest.iter().flatten().any(|c| !c.is_zero()) {
                return Err(format!(
                    "at order {order} the excited level of a cell, {multiplicity} states, moves by ({}, {}) with amplitudes that differ between its states: the particle has several bands",
                    delta.0, delta.1
                ));
            }
            scalar[order] = amplitude;
        }
        if delta == (0, 0) || scalar.iter().any(|c| !c.is_zero()) {
            hops.insert(delta, scalar);
        }
    }
    Ok(OneParticle {
        multiplicity,
        vacuum: bands.vacuum,
        hops,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use smol_str::SmolStr;
    use weyl_sir::ClusterGeometry;

    fn q(n: i64, d: i64) -> Q {
        Q::new_i64(n, d).unwrap()
    }

    #[test]
    fn fermion_chain_single_particle_hopping_preserves_exchange_sign() {
        // 1D tight-binding fermion chain: H₀ = Σ_i c†_i c_i, V = -t Σ_i (c†_i c_{i+1} + c†_{i+1} c_i).
        // Cell vacuum is |0⟩ (E=0, even), particle is c†|0⟩ (E=1, odd).
        // Exact hopping: t_{±1} = -1 at order 1, ω(k) = 1 - 2 t cos k.
        let cell = FermiSwModel {
            name: SmolStr::new("fermi_chain"),
            modes: vec![SmolStr::new("c")],
            h0: vec![FermiTerm {
                create: vec![0],
                annihilate: vec![0],
                bose: Vec::new(),
                spin: Vec::new(),
                coeff: C::new(q(1, 1), q(0, 1)),
            }],
            perturbations: vec![(SmolStr::new("t"), Vec::new())],
            higher: Vec::new(),
            order: 1,
            symmetry: None,
            spin: None,
            bose_modes: Vec::new(),
            bose_max_occ: Vec::new(),
            host: None,
            spins: Vec::new(),
            geometry: ClusterGeometry {
                sites: 1,
                bonds: Vec::new(),
                fermion_site: vec![0],
                boson_site: Vec::new(),
                spin_site: Vec::new(),
            },
            lattice: None,
            probes: Vec::new(),
            dressed_probes: Vec::new(),
            physical: BTreeMap::new(),
            kind: weyl_sir::SwExpansionKind::SchriefferWolff,
        };
        // Per-cell H_eff at order 1: -c†_0 c_1 - c†_1 c_0.
        let effective = EffectiveHamiltonian {
            name: SmolStr::new("fermi_chain"),
            vars: vec![SmolStr::new("t")],
            order: 1,
            modes: vec![SmolStr::new("c_0"), SmolStr::new("c_1")],
            bose_modes: Vec::new(),
            spins: Vec::new(),
            terms: vec![(
                vec![1],
                vec![
                    FermiTerm {
                        create: vec![0],
                        annihilate: vec![1],
                        bose: Vec::new(),
                        spin: Vec::new(),
                        coeff: C::new(q(-1, 1), q(0, 1)),
                    },
                    FermiTerm {
                        create: vec![1],
                        annihilate: vec![0],
                        bose: Vec::new(),
                        spin: Vec::new(),
                        coeff: C::new(q(-1, 1), q(0, 1)),
                    },
                ],
            )],
            transfers: vec![vec!["0".into()]],
            reduced: None,
            dressed: BTreeMap::new(),
            generator_poles: Vec::new(),
            cell: Some(CellModes {
                fermion_at: vec![(0, 0, 0, 0), (1, 0, 0, 0)],
                boson_at: Vec::new(),
                spin_at: Vec::new(),
                planar: false,
            }),
        };
        let sector = one_particle(&cell, &effective).expect("fermion one-particle dispersion");
        assert_eq!(sector.multiplicity, 1);
        assert_eq!(sector.vacuum, vec![q(0, 1), q(0, 1)]);
        assert_eq!(sector.hops[&(0, 0)], vec![C::real(q(1, 1)), C::zero()]);
        assert_eq!(sector.hops[&(1, 0)], vec![C::zero(), C::real(q(-1, 1))]);
        assert_eq!(sector.hops[&(-1, 0)], vec![C::zero(), C::real(q(-1, 1))]);
        assert_eq!(sector.omega(false), vec![q(1, 1), q(-2, 1)]);
        assert_eq!(sector.omega(true), vec![q(1, 1), q(2, 1)]);
    }

    #[test]
    fn multi_band_fermion_cell_returns_exact_hopping_matrices() {
        // Two-orbital fermion cell (a, b) with degenerate excited level E=1 and distinct
        // hoppings t_a = -1, t_b = -2: single-band `one_particle` rejects, while
        // `one_particle_bands` returns the exact diagonal 2-band hopping matrix.
        let cell = FermiSwModel {
            name: SmolStr::new("two_band"),
            modes: vec![SmolStr::new("a"), SmolStr::new("b")],
            h0: vec![
                FermiTerm {
                    create: vec![0],
                    annihilate: vec![0],
                    bose: Vec::new(),
                    spin: Vec::new(),
                    coeff: C::new(q(1, 1), q(0, 1)),
                },
                FermiTerm {
                    create: vec![1],
                    annihilate: vec![1],
                    bose: Vec::new(),
                    spin: Vec::new(),
                    coeff: C::new(q(1, 1), q(0, 1)),
                },
            ],
            perturbations: vec![(SmolStr::new("t"), Vec::new())],
            higher: Vec::new(),
            order: 1,
            symmetry: None,
            spin: None,
            bose_modes: Vec::new(),
            bose_max_occ: Vec::new(),
            host: None,
            spins: Vec::new(),
            geometry: ClusterGeometry {
                sites: 1,
                bonds: Vec::new(),
                fermion_site: vec![0, 0],
                boson_site: Vec::new(),
                spin_site: Vec::new(),
            },
            lattice: None,
            probes: Vec::new(),
            dressed_probes: Vec::new(),
            physical: BTreeMap::new(),
            kind: weyl_sir::SwExpansionKind::SchriefferWolff,
        };
        let effective = EffectiveHamiltonian {
            name: SmolStr::new("two_band"),
            vars: vec![SmolStr::new("t")],
            order: 1,
            modes: vec![
                SmolStr::new("a_0"),
                SmolStr::new("b_0"),
                SmolStr::new("a_1"),
                SmolStr::new("b_1"),
            ],
            bose_modes: Vec::new(),
            spins: Vec::new(),
            terms: vec![(
                vec![1],
                vec![
                    FermiTerm {
                        create: vec![0],
                        annihilate: vec![2],
                        bose: Vec::new(),
                        spin: Vec::new(),
                        coeff: C::new(q(-1, 1), q(0, 1)),
                    },
                    FermiTerm {
                        create: vec![2],
                        annihilate: vec![0],
                        bose: Vec::new(),
                        spin: Vec::new(),
                        coeff: C::new(q(-1, 1), q(0, 1)),
                    },
                    FermiTerm {
                        create: vec![1],
                        annihilate: vec![3],
                        bose: Vec::new(),
                        spin: Vec::new(),
                        coeff: C::new(q(-2, 1), q(0, 1)),
                    },
                    FermiTerm {
                        create: vec![3],
                        annihilate: vec![1],
                        bose: Vec::new(),
                        spin: Vec::new(),
                        coeff: C::new(q(-2, 1), q(0, 1)),
                    },
                ],
            )],
            transfers: vec![vec!["0".into()]],
            reduced: None,
            dressed: BTreeMap::new(),
            generator_poles: Vec::new(),
            cell: Some(CellModes {
                fermion_at: vec![(0, 0, 0, 0), (0, 0, 0, 1), (1, 0, 0, 0), (1, 0, 0, 1)],
                boson_at: Vec::new(),
                spin_at: Vec::new(),
                planar: false,
            }),
        };
        assert!(one_particle(&cell, &effective).is_err());
        let bands = one_particle_bands(&cell, &effective).expect("multi-band hopping matrices");
        assert_eq!(bands.multiplicity, 2);
        // Basis state 1 = |10⟩ (orbital a), basis state 2 = |01⟩ (orbital b).
        assert_eq!(bands.blocks[&(1, 0)][1][1][1], C::real(q(-1, 1)));
        assert_eq!(bands.blocks[&(1, 0)][1][2][2], C::real(q(-2, 1)));
    }

    #[test]
    fn structure_factor_combines_intra_cell_weights_with_site_positions() {
        // Two sites in a unit cell at r_0 = (0, 0), r_1 = (0.5, 0) with w_{00} = w_{11} = 1,
        // w_{01} = w_{10} = -1 (staggered singlet-triplet transition).
        // S(q) = 2 - 2 cos(q_x / 2): vanishes at q = 0, equals 4 at q_x = 2π.
        let one = BTreeMap::from([((0, 0), vec![C::one()])]);
        let neg = BTreeMap::from([((0, 0), vec![-C::one()])]);
        let positions = [[0.0, 0.0], [0.5, 0.0]];
        let weights = [
            ((0, 0), &one),
            ((1, 1), &one),
            ((0, 1), &neg),
            ((1, 0), &neg),
        ];
        let at_0 = structure_factor(&positions, &weights, [0.0, 0.0], 1);
        let at_2pi = structure_factor(&positions, &weights, [2.0 * std::f64::consts::PI, 0.0], 1);
        assert!(at_0[0].abs() < 1e-14);
        assert!((at_2pi[0] - 4.0).abs() < 1e-14);
    }

    #[test]
    fn mixed_cell_physical_spin_restriction_offsets_past_fermion_bits() {
        // 1 fermion mode (bit 0) + 2 spin-1/2 bits (bits 1, 2) encoding a 3-state physical
        // spin space (d = 3 excludes spin bits = 11, i.e., basis indices 6 and 7).
        // H₀ = c†c + 2 Π_{↑,0} + 2 Π_{↑,1} - 10 Π_{↑,0} Π_{↑,1}:
        // On the unphysical spin state |11⟩ (indices 6, 7), H₀ has energy -6 and -5.
        // Restricting to the physical spin subspace (bits 1, 2 != 11) discards indices 6, 7,
        // leaving unique physical vacuum |0; 00⟩ at E₀ = 0 and lowest excited state |1; 00⟩ at E₁ = 1.
        let cell = FermiSwModel {
            name: "mixed_phys".into(),
            geometry: ClusterGeometry {
                sites: 1,
                bonds: Vec::new(),
                fermion_site: vec![0],
                boson_site: Vec::new(),
                spin_site: vec![0, 0],
            },
            modes: vec!["c".into()],
            bose_modes: Vec::new(),
            bose_max_occ: Vec::new(),
            host: None,
            spins: vec![
                weyl_sir::SpinSite {
                    name: "s0".into(),
                    two_s: 1,
                    pauli: false,
                },
                weyl_sir::SpinSite {
                    name: "s1".into(),
                    two_s: 1,
                    pauli: false,
                },
            ],
            physical: BTreeMap::from([(0, 3)]),
            kind: weyl_sir::SwExpansionKind::SchriefferWolff,
            h0: vec![
                FermiTerm {
                    create: vec![0],
                    annihilate: vec![0],
                    bose: Vec::new(),
                    spin: Vec::new(),
                    coeff: C::new(q(1, 1), q(0, 1)),
                },
                FermiTerm {
                    create: Vec::new(),
                    annihilate: Vec::new(),
                    bose: Vec::new(),
                    spin: vec![SpinPower {
                        spin: 0,
                        shift: 0,
                        m2: 1,
                    }],
                    coeff: C::new(q(2, 1), q(0, 1)),
                },
                FermiTerm {
                    create: Vec::new(),
                    annihilate: Vec::new(),
                    bose: Vec::new(),
                    spin: vec![SpinPower {
                        spin: 1,
                        shift: 0,
                        m2: 1,
                    }],
                    coeff: C::new(q(2, 1), q(0, 1)),
                },
                FermiTerm {
                    create: Vec::new(),
                    annihilate: Vec::new(),
                    bose: Vec::new(),
                    spin: vec![
                        SpinPower {
                            spin: 0,
                            shift: 0,
                            m2: 1,
                        },
                        SpinPower {
                            spin: 1,
                            shift: 0,
                            m2: 1,
                        },
                    ],
                    coeff: C::new(q(-10, 1), q(0, 1)),
                },
            ],
            perturbations: vec![("t".into(), Vec::new())],
            higher: Vec::new(),
            probes: Vec::new(),
            dressed_probes: Vec::new(),
            symmetry: None,
            spin: None,
            lattice: None,
            order: 1,
        };
        let effective = EffectiveHamiltonian {
            name: "mixed_phys".into(),
            modes: vec!["c".into()],
            bose_modes: Vec::new(),
            spins: cell.spins.clone(),
            vars: vec!["t".into()],
            order: 1,
            terms: vec![(vec![0], cell.h0.clone())],
            transfers: vec![vec!["0".into()]],
            reduced: None,
            dressed: BTreeMap::new(),
            generator_poles: Vec::new(),
            cell: Some(CellModes {
                fermion_at: vec![(0, 0, 0, 0)],
                boson_at: Vec::new(),
                spin_at: vec![(0, 0, 0, 0), (0, 0, 0, 1)],
                planar: false,
            }),
        };
        let bands = one_particle_bands(&cell, &effective).expect("physical excited state");
        assert_eq!(bands.vacuum[0], q(0, 1));
        assert_eq!(bands.multiplicity, 1);
        assert_eq!(bands.blocks[&(0, 0)][0][1][1], C::real(q(1, 1)));
    }
}
