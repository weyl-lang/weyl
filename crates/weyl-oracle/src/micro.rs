//! The microscopic Hamiltonian on a finite cylinder and its reduction to the sector of the
//! conserved stabilizers.
//!
//! Everything here is derived from the SIR templates and the lattice description alone. It
//! shares no code with the pCUT path: the placement of templates, the symplectic linear
//! algebra and the choice of effective qubits are implemented independently, so an error in
//! the stabilizer coordinates of `weyl-topo` or in the cluster evaluator cannot reappear
//! here.
//!
//! # Reduction
//!
//! The model must be CSS: every Hamiltonian term is a product of `X`s or a product of `Z`s.
//! A term that commutes with every other term is conserved; the conserved terms split into
//! an `X`-type family `C_X` and a `Z`-type family `C_Z`, each fixed to the eigenvalue that
//! minimises its own energy. On the joint eigenspace the remaining degrees of freedom are
//! `n_eff = N − rank C_X − rank C_Z` effective qubits:
//!
//! - `Z̃_a` span the `Z`-type words commuting with `C_X`, modulo `C_Z`;
//! - `X̃_a` span the `X`-type words commuting with `C_Z`, modulo `C_X`, chosen dual to them.
//!
//! Products of same-type Pauli words carry no phase, so a non-conserved `Z`-type term is
//! `± Z̃^v` with `v_a = ⟨X̃_a, term⟩` and the sign the product of the fixed eigenvalues of
//! the `C_Z` generators that complete it; likewise for `X`-type terms. The reduced
//! Hamiltonian is real and acts on basis states `|b⟩`, `b ∈ 𝔽₂^{n_eff}`, by bit flips
//! (`X̃^u`) and signs (`Z̃^v`).

use std::collections::BTreeMap;

use smol_str::SmolStr;
use weyl_canonical::PauliAxis;
use weyl_num::Rational;
use weyl_sir::lattice::{Lattice, Topology};
use weyl_sir::{ParamPoly, SirModel};

/// Whether a term is a product of `X`s or of `Z`s.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum CssType {
    X,
    Z,
}

/// One term `coeff · word` of the microscopic Hamiltonian.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MicroTerm {
    pub template: SmolStr,
    pub unperturbed: bool,
    /// Unit cell and row of the anchor.
    pub cell: i32,
    pub row: i32,
    pub coeff: ParamPoly,
    /// Qubits carrying an `X` (or `Y`) and a `Z` (or `Y`).
    pub x: u128,
    pub z: u128,
}

impl MicroTerm {
    pub fn css_type(&self) -> Option<CssType> {
        match (self.x != 0, self.z != 0) {
            (true, false) => Some(CssType::X),
            (false, true) => Some(CssType::Z),
            _ => None,
        }
    }

    fn mask(&self) -> u128 {
        self.x | self.z
    }
}

/// The model on a cylinder of circumference `l` with rows `0..=w`.
#[derive(Debug, Clone)]
pub struct MicroModel {
    pub l: i32,
    pub w: i32,
    pub n_qubits: usize,
    pub terms: Vec<MicroTerm>,
    /// Where translation by one cell sends each qubit.
    pub shift: Vec<u32>,
    /// Qubit number of each site `(cell, row, sublattice)`.
    pub sites: BTreeMap<(i32, i32, SmolStr), u32>,
}

fn parity(m: u128) -> bool {
    m.count_ones() & 1 == 1
}

/// Whether two CSS words anticommute.
fn anticommute(a: &MicroTerm, b: &MicroTerm) -> bool {
    parity(a.x & b.z) ^ parity(a.z & b.x)
}

/// Row a region class sits on: odd classes count rows up from the bottom end, even ones
/// down from the top end, and class `0` is the bulk.
fn region_row(class: u32, w: i32) -> Option<i32> {
    match class {
        0 => None,
        c if c % 2 == 1 => Some(((c - 1) / 2) as i32),
        c => Some(w - ((c - 2) / 2) as i32),
    }
}

/// Value of a parameter polynomial at rational values of all its parameters.
pub fn eval_poly(poly: &ParamPoly, at: &BTreeMap<SmolStr, Rational>) -> Result<Rational, String> {
    let mut acc = Rational::zero();
    for (mono, c) in &poly.terms {
        let mut term = c.clone();
        for (v, &e) in mono {
            let value = at
                .get(v)
                .ok_or_else(|| format!("no value for parameter `{v}`"))?;
            for _ in 0..e {
                term = &term * value;
            }
        }
        acc = acc + term;
    }
    Ok(acc)
}

impl MicroModel {
    /// Place every template of `sir` on the cylinder.
    ///
    /// A template of a boundary region sits on that region's row. A bulk template sits on
    /// every row where all of its sites exist, except rows where a template of the same
    /// name and a boundary region already sits (a truncated star replaces the bulk star).
    pub fn place(sir: &SirModel, lattice: &Lattice, l: i32, w: i32) -> Result<Self, String> {
        if lattice.topology != Topology::Cylinder {
            return Err(format!(
                "{:?} lattices are not supported by the ED oracle (cylinders only)",
                lattice.topology
            ));
        }
        if l < 1 || w < 1 {
            return Err(format!("degenerate cylinder {l} × {w}"));
        }
        let labels = lattice.edge_sublattices();
        let mut index: BTreeMap<(i32, i32, SmolStr), u32> = BTreeMap::new();
        for y in 0..=w {
            for x in 0..l {
                for label in &labels {
                    if lattice.site_exists(label, y, w) {
                        if index.len() >= 128 {
                            return Err(
                                "more than 128 qubits exceed the 128 the ED oracle's bit masks hold"
                                    .to_string(),
                            );
                        }
                        let id = index.len() as u32;
                        index.insert((x, y, label.clone()), id);
                    }
                }
            }
        }
        let n_qubits = index.len();
        let mut shift = vec![0u32; n_qubits];
        for ((x, y, label), &id) in &index {
            shift[id as usize] = index[&((x + 1) % l, *y, label.clone())];
        }

        let mut special: BTreeMap<SmolStr, Vec<i32>> = BTreeMap::new();
        for t in &sir.terms {
            if let Some(row) = region_row(t.orbit.region_class.0, w) {
                special.entry(t.name.clone()).or_default().push(row);
            }
        }
        let mut terms = Vec::new();
        for t in &sir.terms {
            let fits = |y: i32| {
                t.local.factors.iter().all(|f| {
                    i32::try_from(i64::from(y) + i64::from(f.offset.0[1]))
                        .is_ok_and(|ys| lattice.site_exists(&f.sublattice, ys, w))
                })
            };
            let rows: Vec<i32> = match region_row(t.orbit.region_class.0, w) {
                Some(row) if fits(row) => vec![row],
                Some(row) => {
                    return Err(format!(
                        "template `{}` does not fit on its row {row} of a cylinder of height {w}",
                        t.name
                    ));
                }
                None => (0..=w)
                    .filter(|&y| fits(y) && !special.get(&t.name).is_some_and(|r| r.contains(&y)))
                    .collect(),
            };
            // Canonicalize same-site Pauli products before wrapping onto the ring so
            // repeated factors at the same original site (e.g. X_0 Y_0 X_0 = -Y_0) are
            // combined rather than misdiagnosed as periodic self-overlap.
            let mut site_axes: BTreeMap<(weyl_types::CellOffset, SmolStr), PauliAxis> =
                BTreeMap::new();
            let mut phase = weyl_canonical::Phase::One;
            for f in &t.local.factors {
                let skey = (f.offset, f.sublattice.clone());
                match site_axes.get(&skey).copied() {
                    None => {
                        site_axes.insert(skey, f.axis);
                    }
                    Some(prev) => {
                        let (p, prod) = prev.mul(f.axis);
                        phase = phase * p;
                        match prod {
                            Some(axis) => {
                                site_axes.insert(skey, axis);
                            }
                            None => {
                                site_axes.remove(&skey);
                            }
                        }
                    }
                }
            }
            if !phase.is_real() {
                return Err(format!(
                    "template `{}` simplifies to an imaginary phase ({phase})",
                    t.name
                ));
            }
            let mut coeff = t.coeff.clone();
            if phase == weyl_canonical::Phase::MinusOne {
                for (_, c) in &mut coeff.terms {
                    *c = -c.clone();
                }
            }
            for &row in &rows {
                for cell in 0..l {
                    let (mut x, mut z) = (0u128, 0u128);
                    for ((offset, sublattice), axis) in &site_axes {
                        let y_site = i32::try_from(i64::from(row) + i64::from(offset.0[1]))
                            .map_err(|_| {
                                format!("template `{}` vertical coordinate overflows", t.name)
                            })?;
                        let key = (
                            (i64::from(cell) + i64::from(offset.0[0])).rem_euclid(i64::from(l))
                                as i32,
                            y_site,
                            sublattice.clone(),
                        );
                        let q = *index.get(&key).ok_or_else(|| {
                            format!("template `{}` reaches a missing site", t.name)
                        })?;
                        let bit = 1u128 << q;
                        let (fx, fz) = match axis {
                            PauliAxis::X => (bit, 0),
                            PauliAxis::Z => (0, bit),
                            PauliAxis::Y => (bit, bit),
                        };
                        if (x | z) & bit != 0 {
                            return Err(format!(
                                "template `{}` meets its own periodic image on a ring of {l} cells",
                                t.name
                            ));
                        }
                        x |= fx;
                        z |= fz;
                    }
                    terms.push(MicroTerm {
                        template: t.name.clone(),
                        unperturbed: t.tags.is_unperturbed,
                        cell,
                        row,
                        coeff: coeff.clone(),
                        x,
                        z,
                    });
                }
            }
        }
        Ok(Self {
            l,
            w,
            n_qubits,
            terms,
            shift,
            sites: index,
        })
    }

    /// `mask` translated by one cell.
    fn shifted(&self, mask: u128) -> u128 {
        let mut out = 0u128;
        let mut rest = mask;
        while rest != 0 {
            let q = rest.trailing_zeros();
            out |= 1u128 << self.shift[q as usize];
            rest &= rest - 1;
        }
        out
    }
}

// =============================================================================
// Linear algebra over 𝔽₂
// =============================================================================

/// An echelon basis of row vectors, each remembering which generators it is the sum of.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Echelon {
    /// `(vector, generators)`; every vector's highest set bit is set in no other vector
    /// above... kept fully reduced: a pivot bit appears in exactly one row.
    rows: Vec<(u128, u128)>,
}

impl Echelon {
    /// Reduce `v`: the remainder outside the span and the generators subtracted.
    fn reduce(&self, mut v: u128) -> (u128, u128) {
        let mut combo = 0u128;
        for (row, gens) in &self.rows {
            let pivot = 127 - row.leading_zeros();
            if v >> pivot & 1 == 1 {
                v ^= row;
                combo ^= gens;
            }
        }
        (v, combo)
    }

    /// Add generator number `index` with vector `v`. `Ok(true)` if it enlarged the span;
    /// `Err(relation)` never happens here: a dependent vector returns `Ok(false)` together
    /// with the relation through [`Echelon::reduce`].
    fn insert(&mut self, v: u128, index: usize) -> bool {
        let (rest, combo) = self.reduce(v);
        if rest == 0 {
            return false;
        }
        let pivot = 127 - rest.leading_zeros();
        let gens = combo ^ (1u128 << index);
        for (row, g) in &mut self.rows {
            if *row >> pivot & 1 == 1 {
                *row ^= rest;
                *g ^= gens;
            }
        }
        self.rows.push((rest, gens));
        // Keep rows ordered by descending pivot so `reduce` meets pivots high to low.
        self.rows
            .sort_by_key(|(row, _)| std::cmp::Reverse(127 - row.leading_zeros()));
        true
    }

    fn rank(&self) -> usize {
        self.rows.len()
    }
}

/// A basis of `{ z ∈ 𝔽₂ⁿ : |z ∧ c| even for every constraint c }`.
fn nullspace(constraints: &[u128], n: usize) -> Vec<u128> {
    let mut ech = Echelon::default();
    for (i, &c) in constraints.iter().enumerate() {
        ech.insert(c, i % 128);
    }
    let pivots: Vec<u32> = ech
        .rows
        .iter()
        .map(|(row, _)| 127 - row.leading_zeros())
        .collect();
    let mut out = Vec::new();
    for free in 0..n as u32 {
        if pivots.contains(&free) {
            continue;
        }
        // Set the free bit; each pivot bit is then fixed by its (fully reduced) row.
        let mut z = 1u128 << free;
        for ((row, _), &p) in ech.rows.iter().zip(&pivots) {
            if row >> free & 1 == 1 {
                z |= 1u128 << p;
            }
        }
        out.push(z);
    }
    out
}

/// Inverse of a square matrix over 𝔽₂ given by its rows.
fn invert(rows: &[u64]) -> Option<Vec<u64>> {
    let n = rows.len();
    let mut a: Vec<u64> = rows.to_vec();
    let mut inv: Vec<u64> = (0..n).map(|i| 1u64 << i).collect();
    for col in 0..n {
        let p = (col..n).find(|&r| a[r] >> col & 1 == 1)?;
        a.swap(col, p);
        inv.swap(col, p);
        for r in 0..n {
            if r != col && a[r] >> col & 1 == 1 {
                a[r] ^= a[col];
                inv[r] ^= inv[col];
            }
        }
    }
    Some(inv)
}

// =============================================================================
// Reduction
// =============================================================================

/// A non-conserved term on the effective qubits: `sign · coeff · X̃^mask` or `· Z̃^mask`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReducedTerm {
    pub template: SmolStr,
    pub unperturbed: bool,
    pub cell: i32,
    pub row: i32,
    pub coeff: ParamPoly,
    pub sign: i8,
    pub mask: u64,
}

/// An affine map `b ↦ M b ⊕ c` on bit vectors, `M` given by its columns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Affine {
    pub columns: Vec<u64>,
    pub constant: u64,
}

impl Affine {
    pub fn apply(&self, b: u64) -> u64 {
        let mut out = self.constant;
        let mut rest = b;
        while rest != 0 {
            out ^= self.columns[rest.trailing_zeros() as usize];
            rest &= rest - 1;
        }
        out
    }
}

/// The Hamiltonian restricted to the ground sector of its conserved stabilizers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reduced {
    pub n_eff: usize,
    pub x_terms: Vec<ReducedTerm>,
    pub z_terms: Vec<ReducedTerm>,
    /// Conserved terms with their fixed eigenvalue: they add `Σ coeff · eigenvalue`.
    pub conserved: Vec<(ParamPoly, i8)>,
    /// Independent conserved generators of each type.
    pub rank_x: usize,
    pub rank_z: usize,
    /// Translation by one cell as a permutation of the basis states, when the reduction
    /// is translation covariant.
    pub translation: Option<Affine>,
    /// The microscopic words of the effective operators, for cross-checks.
    pub z_eff: Vec<u128>,
    pub x_eff: Vec<u128>,
    /// The conserved `Z`-type generators and their fixed eigenvalues.
    z_conserved: Echelon,
    z_eigen: Vec<i8>,
}

/// Sign of a coefficient that is a nonzero constant along the whole ray, else an error.
fn fixed_sign(
    poly: &ParamPoly,
    at: &BTreeMap<SmolStr, Rational>,
    what: &str,
) -> Result<i8, String> {
    let v = eval_poly(poly, at)?;
    if v.is_zero() {
        return Err(format!("the coefficient of {what} vanishes"));
    }
    Ok(if v < Rational::zero() { -1 } else { 1 })
}

impl Reduced {
    /// Reduce `model`, keeping the terms whose coefficient is nonzero at `generic` (a
    /// generic point of the family of parameter values the reduction will be used at).
    pub fn new(model: &MicroModel, generic: &BTreeMap<SmolStr, Rational>) -> Result<Self, String> {
        let mut active = Vec::new();
        let mut constants = Vec::new();
        for t in &model.terms {
            if !eval_poly(&t.coeff, generic)?.is_zero() {
                if t.x == 0 && t.z == 0 {
                    // Pure identity energy offset: commutes with everything, eigenvalue +1.
                    constants.push((t.coeff.clone(), 1));
                    continue;
                }
                if t.css_type().is_none() {
                    return Err(format!(
                        "term `{}` mixes X and Z factors; the reduction handles CSS models only",
                        t.template
                    ));
                }
                active.push(t);
            }
        }
        let conserved: Vec<bool> = active
            .iter()
            .map(|t| active.iter().all(|u| !anticommute(t, u)))
            .collect();

        // Conserved generators of each type with the eigenvalue of lowest energy.
        let mut ech = [Echelon::default(), Echelon::default()];
        let mut eigen: [Vec<i8>; 2] = [Vec::new(), Vec::new()];
        let slot = |ty: CssType| if ty == CssType::X { 0 } else { 1 };
        for (t, _) in active.iter().zip(&conserved).filter(|(_, c)| **c) {
            let ty = t.css_type().expect("checked");
            let sign = fixed_sign(
                &t.coeff,
                generic,
                &format!("conserved term `{}`", t.template),
            )?;
            if !t.unperturbed {
                return Err(format!(
                    "the perturbation term `{}` is conserved; its sector is not fixed by H₀",
                    t.template
                ));
            }
            let value = -sign;
            let s = slot(ty);
            let (rest, combo) = ech[s].reduce(t.mask());
            if rest == 0 {
                // A product relation among conserved terms: the chosen eigenvalues must
                // multiply to this term's own.
                let mut product = 1i8;
                let mut gens = combo;
                while gens != 0 {
                    product *= eigen[s][gens.trailing_zeros() as usize];
                    gens &= gens - 1;
                }
                if product != value {
                    return Err(format!(
                        "the conserved terms cannot all take their lowest-energy eigenvalue (a relation through `{}` is violated)",
                        t.template
                    ));
                }
            } else {
                let index = eigen[s].len();
                if index >= 128 {
                    return Err("more than 128 conserved generators of one type".to_string());
                }
                eigen[s].push(value);
                ech[s].insert(t.mask(), index);
            }
            constants.push((t.coeff.clone(), value));
        }
        let (rank_x, rank_z) = (ech[0].rank(), ech[1].rank());
        let n = model.n_qubits;
        let n_eff = n - rank_x - rank_z;
        if n_eff > 62 {
            return Err(format!(
                "{n_eff} effective qubits exceed the 62 the reduced basis holds"
            ));
        }

        let gens = |s: usize| -> Vec<u128> { ech[s].rows.iter().map(|(row, _)| *row).collect() };
        // Complement of `within`'s span inside the nullspace of `against`.
        let complement = |against: &[u128], within: &Echelon| -> Vec<u128> {
            let mut grown = within.clone();
            let mut out = Vec::new();
            for v in nullspace(against, n) {
                if grown.insert(v, 0) {
                    out.push(v);
                }
            }
            out
        };
        let z_eff = complement(&gens(0), &ech[1]);
        let x_raw = complement(&gens(1), &ech[0]);
        if z_eff.len() != n_eff || x_raw.len() != n_eff {
            return Err("internal: effective operator count does not match N − rank".to_string());
        }
        // Dualise: X̃_a = Σ_b (G⁻¹)_{ab} x_raw_b with G_{ab} = ⟨x_raw_a, Z̃_b⟩.
        let gram: Vec<u64> = x_raw
            .iter()
            .map(|x| {
                z_eff
                    .iter()
                    .enumerate()
                    .fold(0u64, |acc, (b, z)| acc | u64::from(parity(x & z)) << b)
            })
            .collect();
        let inv = invert(&gram)
            .ok_or_else(|| "internal: effective X and Z operators are not dual".to_string())?;
        let x_eff: Vec<u128> = inv
            .iter()
            .map(|row| {
                (0..n_eff)
                    .filter(|b| row >> b & 1 == 1)
                    .fold(0u128, |acc, b| acc ^ x_raw[b])
            })
            .collect();

        // `word` of type `ty`, commuting with the conserved set, as sign · (effective mask).
        let eigen_product = |s: usize, combo: u128| {
            let mut product = 1i8;
            let mut gens = combo;
            while gens != 0 {
                product *= eigen[s][gens.trailing_zeros() as usize];
                gens &= gens - 1;
            }
            product
        };
        let decompose = |ty: CssType, word: u128| -> Option<(i8, u64)> {
            let (duals, own, s) = match ty {
                CssType::Z => (&x_eff, &z_eff, 1),
                CssType::X => (&z_eff, &x_eff, 0),
            };
            let mut mask = 0u64;
            let mut rest = word;
            for a in 0..n_eff {
                if parity(duals[a] & word) {
                    mask |= 1u64 << a;
                    rest ^= own[a];
                }
            }
            let (left, combo) = ech[s].reduce(rest);
            (left == 0).then(|| (eigen_product(s, combo), mask))
        };

        let mut x_terms = Vec::new();
        let mut z_terms = Vec::new();
        for (t, _) in active.iter().zip(&conserved).filter(|(_, c)| !**c) {
            let ty = t.css_type().expect("checked");
            let (sign, mask) = decompose(ty, t.mask()).ok_or_else(|| {
                format!(
                    "internal: term `{}` does not reduce to the effective qubits",
                    t.template
                )
            })?;
            let term = ReducedTerm {
                template: t.template.clone(),
                unperturbed: t.unperturbed,
                cell: t.cell,
                row: t.row,
                coeff: t.coeff.clone(),
                sign,
                mask,
            };
            match ty {
                CssType::X => x_terms.push(term),
                CssType::Z => z_terms.push(term),
            }
        }

        // Translation: T Z̃_a T† = σ_a Z̃^{M_a}. Then T|b⟩ = |b′⟩ with M b′ = b ⊕ σ, with no
        // phase provided the X-type conserved terms all sit at +1 (the reduced basis
        // states are then nonnegative combinations of computational states, which a
        // permutation of qubits maps onto each other).
        let translation = (|| {
            if eigen[0].iter().any(|&e| e != 1) {
                return None;
            }
            let mut m_rows = vec![0u64; n_eff];
            let mut sigma = 0u64;
            for a in 0..n_eff {
                let (sign, mask) = decompose(CssType::Z, model.shifted(z_eff[a]))?;
                m_rows[a] = mask;
                if sign < 0 {
                    sigma |= 1u64 << a;
                }
                // The X̃ must map into the effective algebra as well.
                decompose(CssType::X, model.shifted(x_eff[a]))?;
            }
            let inv = invert(&m_rows)?;
            // Columns of M⁻¹ from its rows.
            let columns: Vec<u64> = (0..n_eff)
                .map(|c| (0..n_eff).fold(0u64, |acc, r| acc | (inv[r] >> c & 1) << r))
                .collect();
            let map = Affine {
                columns,
                constant: 0,
            };
            let constant = map.apply(sigma);
            Some(Affine { constant, ..map })
        })();

        let [_, z_conserved] = ech;
        let [_, z_eigen] = eigen;
        Ok(Self {
            n_eff,
            x_terms,
            z_terms,
            conserved: constants,
            rank_x,
            rank_z,
            translation,
            z_eff,
            x_eff,
            z_conserved,
            z_eigen,
        })
    }

    /// A microscopic `Z`-type word as `sign · Z̃^{mask}` on the effective qubits, with the
    /// conserved generators at their fixed eigenvalues. `None` if the word does not
    /// commute with the conserved `X`-type terms (it then leaves the reduced space).
    pub fn reduce_z_word(&self, word: u128) -> Option<(i8, u64)> {
        let mut mask = 0u64;
        let mut rest = word;
        for a in 0..self.n_eff {
            if parity(self.x_eff[a] & word) {
                mask |= 1u64 << a;
                rest ^= self.z_eff[a];
            }
        }
        let (left, combo) = self.z_conserved.reduce(rest);
        if left != 0 {
            return None;
        }
        let mut sign = 1i8;
        let mut gens = combo;
        while gens != 0 {
            sign *= self.z_eigen[gens.trailing_zeros() as usize];
            gens &= gens - 1;
        }
        Some((sign, mask))
    }
}

/// Which row of the cylinder a loop runs along.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopRow {
    Top,
    Bottom,
    At(i32),
}

/// A named closed loop of `σᶻ` around the cylinder: every site of one sublattice in one
/// row (for the horizontal edges `h`, the Wilson loop `W_e` of that row).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZLoop {
    pub name: String,
    pub sublattice: SmolStr,
    pub row: LoopRow,
}

impl MicroModel {
    /// The word of a loop: the qubits of its sublattice in its row, or `None` if the
    /// lattice has no such row.
    pub fn z_loop_word(&self, lp: &ZLoop) -> Option<u128> {
        let rows = || {
            self.sites
                .keys()
                .filter(|(_, _, s)| *s == lp.sublattice)
                .map(|(_, r, _)| *r)
        };
        let row = match lp.row {
            LoopRow::Top => rows().max()?,
            LoopRow::Bottom => rows().min()?,
            LoopRow::At(r) => r,
        };
        let mut word = 0u128;
        let mut cells = 0;
        for ((_, r, s), q) in &self.sites {
            if *r == row && *s == lp.sublattice {
                word |= 1u128 << q;
                cells += 1;
            }
        }
        (cells == self.l).then_some(word)
    }
}

pub struct FullMatVec {
    diagonal: Vec<f64>,
    flips: Vec<(usize, f64)>,
}

impl FullMatVec {
    pub fn new(n: usize, terms: &[(&MicroTerm, Rational)]) -> Result<Self, String> {
        if n > 24 {
            return Err(format!("{n} qubits: the unreduced basis is limited to 24"));
        }
        let mut diagonal = vec![0.0; 1usize << n];
        let mut flips = Vec::new();
        for (term, coeff) in terms {
            let c = coeff.to_f64();
            match term
                .css_type()
                .ok_or("the unreduced control requires CSS terms")?
            {
                CssType::X => flips.push((term.x as usize, c)),
                CssType::Z => {
                    for (i, d) in diagonal.iter_mut().enumerate() {
                        *d += if (i & term.z as usize).count_ones().is_multiple_of(2) {
                            c
                        } else {
                            -c
                        };
                    }
                }
            }
        }
        Ok(Self { diagonal, flips })
    }

    pub fn dim(&self) -> usize {
        self.diagonal.len()
    }

    pub fn apply(&self, input: &[f64], output: &mut [f64]) {
        assert_eq!(input.len(), self.diagonal.len());
        assert_eq!(output.len(), input.len());
        for (i, y) in output.iter_mut().enumerate() {
            *y = self.diagonal[i] * input[i];
            for &(mask, c) in &self.flips {
                *y += c * input[i ^ mask];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn echelon_tracks_generators_and_relations() {
        let mut e = Echelon::default();
        assert!(e.insert(0b0110, 0));
        assert!(e.insert(0b0011, 1));
        // 0b0101 = g0 ⊕ g1: dependent, and `reduce` names the relation.
        assert!(!e.insert(0b0101, 2));
        assert_eq!(e.reduce(0b0101), (0, 0b11));
        assert_eq!(e.rank(), 2);
        assert_eq!(e.reduce(0b1000).0, 0b1000);
    }

    #[test]
    fn nullspace_is_orthogonal_and_complete() {
        let constraints = [0b1011u128, 0b0110];
        let ns = nullspace(&constraints, 4);
        assert_eq!(ns.len(), 2);
        for z in &ns {
            for c in &constraints {
                assert!(!parity(z & c));
            }
        }
        let mut e = Echelon::default();
        assert!(ns.iter().all(|&z| e.insert(z, 0)));
    }

    #[test]
    fn inverse_over_f2() {
        let rows = [0b011u64, 0b110, 0b100];
        let inv = invert(&rows).unwrap();
        // rows · inv = identity, as matrices over 𝔽₂ acting on row vectors.
        for (i, &r) in rows.iter().enumerate() {
            let mut acc = 0u64;
            for (b, &row) in inv.iter().enumerate().take(3) {
                if r >> b & 1 == 1 {
                    acc ^= row;
                }
            }
            assert_eq!(acc, 1 << i);
        }
        assert!(invert(&[0b11, 0b11]).is_none());
    }

    #[test]
    fn affine_map_applies_columns() {
        let m = Affine {
            columns: vec![0b10, 0b01, 0b111],
            constant: 0b100,
        };
        assert_eq!(m.apply(0), 0b100);
        assert_eq!(m.apply(0b101), 0b100 ^ 0b10 ^ 0b111);
    }
}
