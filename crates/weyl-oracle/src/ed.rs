//! Exact diagonalization of the reduced Hamiltonian in a symmetry sector.
//!
//! A [`Reduced`] Hamiltonian acts on `n_eff` effective qubits. Its `Z̃`-type symmetries (the
//! words `Z̃^w` commuting with every `X̃`-type term; for the benchmark the single Wilson loop
//! `W_e^top`) split the basis into sectors, each an affine subspace of `𝔽₂^{n_eff}` that is
//! enumerated by its free bits. In a sector the Hamiltonian is a real diagonal plus a sum
//! of bit-flip terms, and translation by one cell is a permutation of the basis.
//!
//! The lowest eigenvalue of a sector, optionally at momentum `0` or `π`, comes from a
//! Lanczos iteration with full reorthogonalization. It starts from the unperturbed
//! eigenstate (the stabilizer state of `H₀` in that sector), so each step adds about one
//! order of perturbation theory and a few dozen steps reach the roundoff floor. All of it
//! is generic over [`Real`]: `f64`, or double-double for high-order residuals.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use smol_str::SmolStr;
use weyl_num::Rational;

use crate::dd::Real;
use crate::micro::{Affine, Reduced, ReducedTerm, eval_poly};

/// Elements per unit of parallel work. Fixed, so that sums are grouped the same way for
/// any number of threads and results are bit-identical.
const CHUNK: usize = 1 << 14;

/// Below this many elements a loop runs on the calling thread.
const PAR_MIN: usize = 1 << 17;

fn workers_for(len: usize) -> usize {
    if len < PAR_MIN {
        return 1;
    }
    std::thread::available_parallelism()
        .map_or(1, |w| w.get())
        .min(len.div_ceil(CHUNK))
        .max(1)
}

/// Run `f` on every chunk index `0..n` and return the results in chunk order. `len` is the
/// number of elements behind the chunks and decides whether threads are worth starting.
fn par_map<T: Send>(n: usize, len: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let workers = workers_for(len).min(n.max(1));
    if workers <= 1 {
        return (0..n).map(f).collect();
    }
    let cursor = AtomicUsize::new(0);
    let (f, cursor) = (&f, &cursor);
    let mut parts: Vec<(usize, T)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(move || {
                    let mut done = Vec::new();
                    loop {
                        let i = cursor.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        done.push((i, f(i)));
                    }
                    done
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("ED worker panicked"))
            .collect()
    });
    parts.sort_by_key(|(i, _)| *i);
    parts.into_iter().map(|(_, t)| t).collect()
}

/// Overwrite `out[i] = f(i, out[i])` for every `i`, in place.
fn par_update<T: Send>(out: &mut [T], f: impl Fn(usize, &T) -> T + Sync) {
    let workers = workers_for(out.len());
    if workers <= 1 {
        for (i, x) in out.iter_mut().enumerate() {
            *x = f(i, x);
        }
        return;
    }
    let piece = out.len().div_ceil(workers);
    let f = &f;
    std::thread::scope(|scope| {
        for (k, part) in out.chunks_mut(piece).enumerate() {
            scope.spawn(move || {
                for (i, x) in part.iter_mut().enumerate() {
                    *x = f(k * piece + i, x);
                }
            });
        }
    });
}

/// A new vector with `out[i] = f(i)`.
fn par_fill<T: Send + Copy>(len: usize, zero: T, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut out = vec![zero; len];
    par_update(&mut out, |i, _| f(i));
    out
}

fn dot<R: Real>(a: &[R], b: &[R]) -> R {
    let chunks = a.len().div_ceil(CHUNK);
    par_map(chunks, a.len(), |c| {
        let start = c * CHUNK;
        let end = (start + CHUNK).min(a.len());
        a[start..end]
            .iter()
            .zip(&b[start..end])
            .fold(R::ZERO, |acc, (x, y)| acc + *x * *y)
    })
    .into_iter()
    .fold(R::ZERO, |acc, x| acc + x)
}

/// `w ← w − c · b`.
fn axpy_sub<R: Real>(w: &mut [R], c: R, b: &[R]) {
    par_update(w, |i, x| *x - c * b[i]);
}

fn parity64(m: u64) -> bool {
    m.count_ones() & 1 == 1
}

/// Which unperturbed eigenstate a sector is built around.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Reference {
    /// Every `H₀` term satisfied.
    Vacuum,
    /// Every `H₀` term satisfied except the one of this template anchored in cell `0`.
    Particle { template: SmolStr },
}

/// A sector of the reduced basis: fixed eigenvalues of all `Z̃`-type symmetries.
#[derive(Debug, Clone)]
pub struct Sector {
    /// Number of free bits; the sector has `2^nf` basis states.
    pub nf: usize,
    /// Effective-qubit position of each free bit.
    free: Vec<u32>,
    /// One entry per symmetry: its pivot position, its free-bit mask, and its target bit.
    pivots: Vec<(u32, u64, bool)>,
    /// Eigenvalue of each symmetry generator in this sector, in the order found.
    pub symmetry_values: Vec<i8>,
    /// The symmetry generators as `Z̃` words on the effective qubits, in the same order.
    symmetries: Vec<u64>,
    /// Desired eigenvalue of every unperturbed term's effective word in the reference state:
    /// `(is_x_type, index into x_terms / z_terms, eigenvalue)`.
    reference: Vec<(bool, usize, i8)>,
}

/// Basis of the `𝔽₂` nullspace of `rows` in `n` columns, fully reduced so that each basis
/// vector has a pivot bit no other basis vector contains.
fn reduced_nullspace(rows: &[u64], n: usize) -> Vec<u64> {
    // Row-reduce the constraints.
    let mut ech: Vec<u64> = Vec::new();
    for &r in rows {
        let mut v = r;
        for &e in &ech {
            if v >> (63 - e.leading_zeros()) & 1 == 1 {
                v ^= e;
            }
        }
        if v == 0 {
            continue;
        }
        let p = 63 - v.leading_zeros();
        for e in &mut ech {
            if *e >> p & 1 == 1 {
                *e ^= v;
            }
        }
        ech.push(v);
        ech.sort_by_key(|e| std::cmp::Reverse(63 - e.leading_zeros()));
    }
    let pivots: Vec<u32> = ech.iter().map(|e| 63 - e.leading_zeros()).collect();
    let mut basis: Vec<u64> = Vec::new();
    for free in 0..n as u32 {
        if pivots.contains(&free) {
            continue;
        }
        let mut z = 1u64 << free;
        for (e, &p) in ech.iter().zip(&pivots) {
            if e >> free & 1 == 1 {
                z |= 1u64 << p;
            }
        }
        basis.push(z);
    }
    // Reduce the basis itself: highest bit of each vector is its pivot.
    let mut out: Vec<u64> = Vec::new();
    for b in basis {
        let mut v = b;
        for &e in &out {
            if v >> (63 - e.leading_zeros()) & 1 == 1 {
                v ^= e;
            }
        }
        let p = 63 - v.leading_zeros();
        for e in &mut out {
            if *e >> p & 1 == 1 {
                *e ^= v;
            }
        }
        out.push(v);
        out.sort_by_key(|e| std::cmp::Reverse(63 - e.leading_zeros()));
    }
    out
}

/// Solve `rows[i] · f = rhs[i]` over `𝔽₂` (free variables zero), or `None` if inconsistent.
fn solve_f2(rows: &[(u64, bool)]) -> Option<u64> {
    let mut ech: Vec<(u64, bool)> = Vec::new();
    for &(r, b) in rows {
        let (mut v, mut rhs) = (r, b);
        for &(e, eb) in &ech {
            if v >> (63 - e.leading_zeros()) & 1 == 1 {
                v ^= e;
                rhs ^= eb;
            }
        }
        if v == 0 {
            if rhs {
                return None;
            }
            continue;
        }
        let p = 63 - v.leading_zeros();
        for (e, eb) in &mut ech {
            if *e >> p & 1 == 1 {
                *e ^= v;
                *eb ^= rhs;
            }
        }
        ech.push((v, rhs));
        ech.sort_by_key(|(e, _)| std::cmp::Reverse(63 - e.leading_zeros()));
    }
    // Fully reduced: with free variables zero each pivot variable equals its right side.
    Some(
        ech.iter()
            .filter(|(_, b)| *b)
            .fold(0u64, |acc, (e, _)| acc | 1u64 << (63 - e.leading_zeros())),
    )
}

impl Sector {
    /// The sector containing `reference`, given the sign of every coefficient at `at` (any
    /// point of the family; only the signs of the `H₀` coefficients are used).
    pub fn of(
        red: &Reduced,
        reference: &Reference,
        at: &BTreeMap<SmolStr, Rational>,
    ) -> Result<Self, String> {
        // Eigenvalue of each unperturbed term's effective word in the reference state.
        let particle = |t: &ReducedTerm| match reference {
            Reference::Vacuum => false,
            Reference::Particle { template } => t.template == *template && t.cell == 0,
        };
        let mut wanted: Vec<(bool, usize, i8)> = Vec::new();
        let mut found_particle = matches!(reference, Reference::Vacuum);
        for (is_x, terms) in [(true, &red.x_terms), (false, &red.z_terms)] {
            let mut first_row: Option<i32> = None;
            for (i, t) in terms.iter().enumerate().filter(|(_, t)| t.unperturbed) {
                let c = eval_poly(&t.coeff, at)?;
                if c.is_zero() {
                    return Err(format!("the coefficient of `{}` vanishes", t.template));
                }
                // Word eigenvalue of lowest energy, times the reduction sign.
                let mut e = if c < Rational::zero() { 1 } else { -1 } * t.sign;
                if particle(t) && first_row.is_none_or(|r| r == t.row) {
                    first_row = Some(t.row);
                    found_particle = true;
                    e = -e;
                }
                wanted.push((is_x, i, e));
            }
        }
        if !found_particle {
            return Err(format!(
                "{reference:?}: no unperturbed term of that name acts on the effective qubits"
            ));
        }

        let x_masks: Vec<u64> = red.x_terms.iter().map(|t| t.mask).collect();
        let symmetries = reduced_nullspace(&x_masks, red.n_eff);
        let pivot_of = |w: u64| 63 - w.leading_zeros();
        let pivot_bits: Vec<u32> = symmetries.iter().map(|&w| pivot_of(w)).collect();
        let free: Vec<u32> = (0..red.n_eff as u32)
            .filter(|p| !pivot_bits.contains(p))
            .collect();
        let compact = |mask: u64| -> u64 {
            free.iter()
                .enumerate()
                .fold(0u64, |acc, (i, &p)| acc | (mask >> p & 1) << i)
        };

        // Each symmetry must be a product of unperturbed Z-type terms; its value on the
        // reference state is then the product of their eigenvalues.
        let z_wanted: Vec<(u64, i8)> = wanted
            .iter()
            .filter(|(is_x, _, _)| !*is_x)
            .map(|&(_, i, e)| (red.z_terms[i].mask, e))
            .collect();
        let mut pivots = Vec::new();
        let mut symmetry_values = Vec::new();
        for &w in &symmetries {
            let value = product_value(&z_wanted, w).ok_or_else(|| {
                "a symmetry of the reduced Hamiltonian is not fixed by the unperturbed terms (degenerate reference state)".to_string()
            })?;
            symmetry_values.push(value);
            pivots.push((pivot_of(w), compact(w), value < 0));
        }
        Ok(Self {
            nf: free.len(),
            symmetries,
            free,
            pivots,
            symmetry_values,
            reference: wanted,
        })
    }

    pub fn dim(&self) -> usize {
        1usize << self.nf
    }

    /// The symmetry generators as `Z̃` words on the effective qubits, in the order of
    /// [`Sector::symmetry_values`].
    pub fn symmetries(&self) -> &[u64] {
        &self.symmetries
    }

    /// The unperturbed reference state as conditions: `(is_x_type, mask, eigenvalue)` for
    /// the effective word of every unperturbed term (`X̃^{mask}` or `Z̃^{mask}`), whose joint
    /// eigenstate with these eigenvalues is [`Sector::reference_state`].
    pub fn reference_conditions(&self, red: &Reduced) -> Vec<(bool, u64, i8)> {
        self.reference
            .iter()
            .map(|&(is_x, i, e)| {
                let mask = if is_x {
                    red.x_terms[i].mask
                } else {
                    red.z_terms[i].mask
                };
                (is_x, mask, e)
            })
            .collect()
    }

    /// The eigenvalue in this sector of the effective word `Z̃^{mask}`, if it is a product
    /// of the symmetry generators (otherwise it is not conserved and has none).
    pub fn z_value(&self, mask: u64) -> Option<i8> {
        let mut rest = mask;
        let mut value = 1i8;
        // Fully reduced generators: each pivot bit belongs to one generator only.
        for (&w, &v) in self.symmetries.iter().zip(&self.symmetry_values) {
            if rest >> (63 - w.leading_zeros()) & 1 == 1 {
                rest ^= w;
                value *= v;
            }
        }
        (rest == 0).then_some(value)
    }

    /// The symmetry generators as microscopic `Z`-type words (masks over the qubits of the
    /// cylinder), in the order of [`Sector::symmetry_values`]: the product of the
    /// effective `Z̃` words each generator is made of.
    pub fn symmetry_words(&self, red: &Reduced) -> Vec<u128> {
        self.symmetries
            .iter()
            .map(|&w| {
                (0..red.n_eff)
                    .filter(|a| w >> a & 1 == 1)
                    .fold(0u128, |acc, a| acc ^ red.z_eff[a])
            })
            .collect()
    }

    /// Free-bit mask of an `X̃`-type flip (it never moves a state out of the sector).
    fn flip(&self, mask: u64) -> u64 {
        self.free
            .iter()
            .enumerate()
            .fold(0u64, |acc, (i, &p)| acc | (mask >> p & 1) << i)
    }

    /// A `Z̃`-type word as `(free-bit mask, constant)`: its sign on state `f` is
    /// `(−1)^{constant ⊕ |mask ∧ f|}`.
    fn sign_form(&self, mask: u64) -> (u64, bool) {
        let mut form = self.flip(mask);
        let mut constant = false;
        for &(p, w_free, target) in &self.pivots {
            if mask >> p & 1 == 1 {
                form ^= w_free;
                constant ^= target;
            }
        }
        (form, constant)
    }

    /// The full effective bit string of the state with free bits `f`.
    fn expand(&self, f: u64) -> u64 {
        let mut b = self
            .free
            .iter()
            .enumerate()
            .fold(0u64, |acc, (i, &p)| acc | (f >> i & 1) << p);
        for &(p, w_free, target) in &self.pivots {
            if target ^ parity64(w_free & f) {
                b |= 1u64 << p;
            }
        }
        b
    }

    /// Translation by one cell as a permutation of the sector's states: `perm[f]` is where
    /// state `f` goes. `None` if the reduction is not translation covariant or translation
    /// leaves the sector.
    pub fn translation(&self, map: &Affine) -> Option<Vec<u32>> {
        if self.nf > 32 {
            return None;
        }
        let image = |f: u64| -> Option<u64> {
            let b = map.apply(self.expand(f));
            let g = self.flip(b);
            (self.expand(g) == b).then_some(g)
        };
        let constant = image(0)?;
        let columns: Option<Vec<u64>> = (0..self.nf)
            .map(|i| image(1 << i).map(|g| g ^ constant))
            .collect();
        let columns = columns?;
        let affine = Affine { columns, constant };
        Some(par_fill(self.dim(), 0u32, |f| {
            affine.apply(f as u64) as u32
        }))
    }

    /// The unperturbed eigenstate of this sector's reference: the basis state satisfying
    /// the `Z̃`-type conditions, projected onto the `X̃`-type ones, normalized.
    pub fn reference_state<R: Real>(&self, red: &Reduced) -> Result<Vec<R>, String> {
        let conditions: Vec<(u64, bool)> = self
            .reference
            .iter()
            .filter(|(is_x, _, _)| !*is_x)
            .map(|&(_, i, e)| {
                let (form, constant) = self.sign_form(red.z_terms[i].mask);
                (form, constant ^ (e < 0))
            })
            .collect();
        let f0 = solve_f2(&conditions).ok_or_else(|| {
            "the unperturbed Z-type terms cannot all be satisfied in this sector".to_string()
        })?;
        let mut v = vec![R::ZERO; self.dim()];
        v[f0 as usize] = R::ONE;
        for &(_, i, e) in self.reference.iter().filter(|(is_x, _, _)| *is_x) {
            let u = self.flip(red.x_terms[i].mask) as usize;
            let s = if e < 0 { -R::ONE } else { R::ONE };
            let prev = v;
            v = par_fill(prev.len(), R::ZERO, |f| prev[f] + s * prev[f ^ u]);
        }
        normalize(&mut v).ok_or_else(|| {
            "the unperturbed X-type terms cannot all be satisfied in this sector".to_string()
        })?;
        Ok(v)
    }
}

/// The value of `Z̃^w` on a state where each `(mask, eigenvalue)` word has that eigenvalue,
/// if `w` is a product of those words.
fn product_value(words: &[(u64, i8)], w: u64) -> Option<i8> {
    // Echelon form of the words, each row carrying the product of its eigenvalues.
    let mut ech: Vec<(u64, i8)> = Vec::new();
    let reduce = |ech: &[(u64, i8)], mut v: u64, mut e: i8| {
        for &(row, re) in ech {
            if v >> (63 - row.leading_zeros()) & 1 == 1 {
                v ^= row;
                e *= re;
            }
        }
        (v, e)
    };
    for &(mask, e) in words {
        let (v, e) = reduce(&ech, mask, e);
        if v == 0 {
            continue;
        }
        let p = 63 - v.leading_zeros();
        for (row, re) in &mut ech {
            if *row >> p & 1 == 1 {
                *row ^= v;
                *re *= e;
            }
        }
        ech.push((v, e));
        ech.sort_by_key(|(row, _)| std::cmp::Reverse(63 - row.leading_zeros()));
    }
    let (rest, value) = reduce(&ech, w, 1);
    (rest == 0).then_some(value)
}

/// Scale `v` to unit norm; `None` if it vanishes or has non-finite entries.
fn normalize<R: Real>(v: &mut [R]) -> Option<R> {
    let max_abs = v.iter().map(|x| x.to_f64().abs()).fold(0.0f64, f64::max);
    if max_abs == 0.0 || !max_abs.is_finite() {
        return None;
    }
    let s = R::from_f64(max_abs);
    par_update(v, |_, x| *x / s);
    let unit_norm = dot(v, v).sqrt();
    if unit_norm.to_f64() == 0.0 || !unit_norm.to_f64().is_finite() {
        return None;
    }
    par_update(v, |_, x| *x / unit_norm);
    Some(unit_norm * s)
}

fn scale<R: Real>(v: &mut [R], c: R) {
    par_update(v, |_, x| *x * c);
}

/// A symmetric linear operator the Lanczos iteration can apply.
pub trait LinOp<R: Real>: Sync {
    fn dim(&self) -> usize;
    /// `H · v`.
    fn apply(&self, v: &[R]) -> Vec<R>;
}

/// The terms of a sector's Hamiltonian at one parameter point: a diagonal given by sign
/// forms on the free bits, and bit flips.
struct SectorTerms<R> {
    constant: R,
    /// `(mask, c)`: adds `c · (−1)^{|mask ∧ f|}` to the diagonal entry of state `f`.
    forms: Vec<(u64, R)>,
    /// `(mask, c)`: `c · |f ⊕ mask⟩⟨f|`, one entry per distinct nonzero mask.
    flips: Vec<(usize, R)>,
}

impl<R: Real> SectorTerms<R> {
    fn new(
        red: &Reduced,
        sector: &Sector,
        at: &BTreeMap<SmolStr, Rational>,
    ) -> Result<Self, String> {
        let mut constant = Rational::zero();
        for (poly, eigen) in &red.conserved {
            constant = constant + eval_poly(poly, at)? * Rational::from_i64(i64::from(*eigen));
        }
        let mut forms: BTreeMap<u64, Rational> = BTreeMap::new();
        for t in &red.z_terms {
            let (form, neg) = sector.sign_form(t.mask);
            let mut c = eval_poly(&t.coeff, at)? * Rational::from_i64(i64::from(t.sign));
            if neg {
                c = -c;
            }
            if form == 0 {
                constant = constant + c;
            } else {
                let slot = forms.entry(form).or_insert_with(Rational::zero);
                *slot = slot.clone() + c;
            }
        }
        let mut flips: BTreeMap<u64, Rational> = BTreeMap::new();
        for t in &red.x_terms {
            let c = eval_poly(&t.coeff, at)? * Rational::from_i64(i64::from(t.sign));
            let mask = sector.flip(t.mask);
            if mask == 0 {
                // An X̃ word that is trivial in this sector is a constant.
                constant = constant + c;
            } else {
                let slot = flips.entry(mask).or_insert_with(Rational::zero);
                *slot = slot.clone() + c;
            }
        }
        let convert = |m: BTreeMap<u64, Rational>| -> Vec<(u64, R)> {
            m.into_iter()
                .filter(|(_, c)| !c.is_zero())
                .map(|(m, c)| (m, R::from_rational(&c)))
                .collect()
        };
        Ok(Self {
            constant: R::from_rational(&constant),
            forms: convert(forms),
            flips: convert(flips)
                .into_iter()
                .map(|(m, c)| (m as usize, c))
                .collect(),
        })
    }

    fn diagonal(&self, f: u64) -> R {
        self.forms.iter().fold(self.constant, |acc, &(m, c)| {
            if parity64(m & f) { acc - c } else { acc + c }
        })
    }
}

/// The Hamiltonian of a whole sector at one parameter point.
#[derive(Debug, Clone)]
pub struct SectorHamiltonian<R> {
    diag: Vec<R>,
    flips: Vec<(usize, R)>,
}

impl<R: Real> SectorHamiltonian<R> {
    pub fn new(
        red: &Reduced,
        sector: &Sector,
        at: &BTreeMap<SmolStr, Rational>,
    ) -> Result<Self, String> {
        let terms = SectorTerms::<R>::new(red, sector, at)?;
        let diag = par_fill(sector.dim(), R::ZERO, |f| terms.diagonal(f as u64));
        Ok(Self {
            diag,
            flips: terms.flips,
        })
    }
}

impl<R: Real> LinOp<R> for SectorHamiltonian<R> {
    fn dim(&self) -> usize {
        self.diag.len()
    }

    fn apply(&self, v: &[R]) -> Vec<R> {
        par_fill(v.len(), R::ZERO, |f| {
            self.flips
                .iter()
                .fold(self.diag[f] * v[f], |acc, &(u, c)| acc + c * v[f ^ u])
        })
    }
}

/// A momentum the solver resolves exactly in real arithmetic.
#[derive(Debug, Copy, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Momentum {
    Zero,
    Pi,
}

/// The projector onto momentum `0` or `π` of a sector.
#[derive(Debug, Clone)]
pub struct MomentumProjector {
    perm: Vec<u32>,
    period: usize,
    momentum: Momentum,
}

impl MomentumProjector {
    /// `perm` is translation by one cell and `period` the number of cells.
    pub fn new(perm: Vec<u32>, period: usize, momentum: Momentum) -> Result<Self, String> {
        if period == 0 {
            return Err("translation period must be positive".to_string());
        }
        if momentum == Momentum::Pi && period % 2 == 1 {
            return Err(format!(
                "momentum π does not exist on a ring of {period} cells"
            ));
        }
        let dim = perm.len();
        let mut hit = vec![false; dim];
        for &target in &perm {
            let t = target as usize;
            if t >= dim || hit[t] {
                return Err("translation of the sector is not a valid permutation".to_string());
            }
            hit[t] = true;
        }
        // T^period must be the identity.
        let ok = par_map(perm.len().div_ceil(CHUNK), perm.len(), |c| {
            let start = c * CHUNK;
            (start..(start + CHUNK).min(perm.len())).all(|f| {
                let mut g = f;
                for _ in 0..period {
                    g = perm[g] as usize;
                }
                g == f
            })
        })
        .into_iter()
        .all(|b| b);
        if !ok {
            return Err("translation of the sector does not close after one turn".to_string());
        }
        Ok(Self {
            perm,
            period,
            momentum,
        })
    }

    /// `(1/L) Σ_j e^{−ikj} T^j v`.
    pub fn apply<R: Real>(&self, v: &[R]) -> Vec<R> {
        // inverse[g] = f with perm[f] = g, so (T w)[g] = w[inverse[g]].
        let mut inverse = vec![0u32; self.perm.len()];
        for (f, &g) in self.perm.iter().enumerate() {
            inverse[g as usize] = f as u32;
        }
        let mut acc = v.to_vec();
        let mut cur = v.to_vec();
        for j in 1..self.period {
            let prev = cur;
            cur = par_fill(prev.len(), R::ZERO, |g| prev[inverse[g] as usize]);
            let minus = self.momentum == Momentum::Pi && j % 2 == 1;
            par_update(
                &mut acc,
                |i, a| if minus { *a - cur[i] } else { *a + cur[i] },
            );
        }
        let inv = R::ONE / R::from_f64(self.period as f64);
        scale(&mut acc, inv);
        acc
    }
}

/// The translation orbits of a sector that carry momentum `0` or `π`, as an orthonormal
/// basis: orbit `r` of length `N_r` contributes `|r_k⟩ = N_r^{-1/2} Σ_{j<N_r} χ^j T^j |r⟩`
/// with `χ = e^{ik} = ±1`, provided `χ^{N_r} = 1`.
///
/// Working in this basis divides the dimension by about the ring length, which is what
/// makes reorthogonalized double-double Lanczos affordable at `L = 12`.
#[derive(Debug, Clone)]
pub struct MomentumBasis {
    momentum: Momentum,
    /// The smallest state of each compatible orbit.
    reps: Vec<u32>,
    /// Orbit length of each basis vector.
    lengths: Vec<u8>,
    /// For every sector state: its basis vector, or `NONE` if its orbit has no weight.
    index: Vec<u32>,
    /// For every sector state: whether an odd number of translations takes the orbit's
    /// representative to it.
    odd: Vec<bool>,
}

const NONE: u32 = u32::MAX;

impl MomentumBasis {
    /// `perm` is translation by one cell and `period` the number of cells.
    pub fn new(perm: &[u32], period: usize, momentum: Momentum) -> Result<Self, String> {
        if period == 0 {
            return Err("translation period must be positive".to_string());
        }
        if momentum == Momentum::Pi && period % 2 == 1 {
            return Err(format!(
                "momentum π does not exist on a ring of {period} cells"
            ));
        }
        if period > 255 {
            return Err(format!(
                "a ring of {period} cells exceeds the 255 the orbit table holds"
            ));
        }
        let dim = perm.len();
        let mut hit = vec![false; dim];
        for &target in perm {
            let t = target as usize;
            if t >= dim || hit[t] {
                return Err("translation of the sector is not a valid permutation".to_string());
            }
            hit[t] = true;
        }
        let mut index = vec![NONE; dim];
        let mut odd = vec![false; dim];
        let mut seen = vec![false; dim];
        let (mut reps, mut lengths) = (Vec::new(), Vec::new());
        // Ascending scan: the first unseen state of an orbit is its smallest.
        for f in 0..dim {
            if seen[f] {
                continue;
            }
            let mut length = 0usize;
            let mut g = f;
            loop {
                seen[g] = true;
                length += 1;
                g = perm[g] as usize;
                if g == f {
                    break;
                }
                if seen[g] || length > period {
                    return Err(
                        "translation of the sector is not a permutation of period L".to_string()
                    );
                }
            }
            if !period.is_multiple_of(length) {
                return Err("an orbit length does not divide the ring length".to_string());
            }
            if momentum == Momentum::Pi && length % 2 == 1 {
                continue;
            }
            let id = reps.len() as u32;
            let mut g = f;
            for j in 0..length {
                index[g] = id;
                odd[g] = j % 2 == 1;
                g = perm[g] as usize;
            }
            reps.push(f as u32);
            lengths.push(length as u8);
        }
        Ok(Self {
            momentum,
            reps,
            lengths,
            index,
            odd,
        })
    }

    pub fn dim(&self) -> usize {
        self.reps.len()
    }

    fn minus(&self, state: usize) -> bool {
        self.momentum == Momentum::Pi && self.odd[state]
    }

    /// The components `⟨r_k|v⟩` of a vector of the whole sector.
    pub fn project<R: Real>(&self, v: &[R]) -> Vec<R> {
        let mut out = vec![R::ZERO; self.dim()];
        for (f, &x) in v.iter().enumerate() {
            let id = self.index[f];
            if id != NONE {
                let slot = &mut out[id as usize];
                *slot = if self.minus(f) { *slot - x } else { *slot + x };
            }
        }
        par_update(&mut out, |i, x| {
            *x / R::from_f64(f64::from(self.lengths[i])).sqrt()
        });
        out
    }
}

/// The Hamiltonian of one momentum block of a sector at one parameter point.
pub struct BlockHamiltonian<'a, R> {
    basis: &'a MomentumBasis,
    diag: Vec<R>,
    flips: Vec<(usize, R)>,
    /// `√N_r` and its inverse per basis vector.
    root: Vec<R>,
    inv_root: Vec<R>,
}

impl<'a, R: Real> BlockHamiltonian<'a, R> {
    pub fn new(
        red: &Reduced,
        sector: &Sector,
        basis: &'a MomentumBasis,
        at: &BTreeMap<SmolStr, Rational>,
    ) -> Result<Self, String> {
        let terms = SectorTerms::<R>::new(red, sector, at)?;
        let diag = par_fill(basis.dim(), R::ZERO, |i| {
            terms.diagonal(u64::from(basis.reps[i]))
        });
        let root = par_fill(basis.dim(), R::ZERO, |i| {
            R::from_f64(f64::from(basis.lengths[i])).sqrt()
        });
        let inv_root = par_fill(basis.dim(), R::ZERO, |i| R::ONE / root[i]);
        Ok(Self {
            basis,
            diag,
            flips: terms.flips,
            root,
            inv_root,
        })
    }
}

impl<R: Real> LinOp<R> for BlockHamiltonian<'_, R> {
    fn dim(&self) -> usize {
        self.diag.len()
    }

    /// `⟨s_k|H|r_k⟩ = Σ_u c_u χ^l √(N_s / N_r)` over the flips `u` with `s ⊕ u = T^l r`
    /// (the matrix is symmetric, so the sum is gathered from the row of `s`).
    fn apply(&self, v: &[R]) -> Vec<R> {
        let b = self.basis;
        par_fill(v.len(), R::ZERO, |i| {
            let s = b.reps[i] as usize;
            let mut acc = self.diag[i] * v[i];
            for &(u, c) in &self.flips {
                let target = s ^ u;
                let j = b.index[target];
                if j == NONE {
                    continue;
                }
                let j = j as usize;
                let mut x = c * v[j];
                if b.lengths[i] != b.lengths[j] {
                    x = x * self.root[i] * self.inv_root[j];
                }
                acc = if b.minus(target) { acc - x } else { acc + x };
            }
            acc
        })
    }
}

/// Lowest eigenpair of a small dense symmetric matrix by cyclic Jacobi rotations:
/// `(eigenvalues ascending, eigenvectors as columns in the same order)`.
pub(crate) fn jacobi<R: Real>(mut a: Vec<Vec<R>>) -> (Vec<R>, Vec<Vec<R>>) {
    let n = a.len();
    let mut v: Vec<Vec<R>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| if i == j { R::ONE } else { R::ZERO })
                .collect()
        })
        .collect();
    let raw_scale: f64 = a
        .iter()
        .flatten()
        .map(|x| x.to_f64().abs())
        .fold(0.0, f64::max);
    if raw_scale == 0.0 || !raw_scale.is_finite() {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| {
            a[i][i]
                .partial_cmp(&a[j][j])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let values = order.iter().map(|&i| a[i][i]).collect();
        let vectors = (0..n)
            .map(|r| order.iter().map(|&i| v[r][i]).collect())
            .collect();
        return (values, vectors);
    }
    // Rescale entries into [-1, 1] by direct division so subnormal scales (e.g. 2^-1074)
    // do not overflow `1 / raw_scale` to infinity.
    let scale_r = R::from_f64(raw_scale);
    for row in a.iter_mut() {
        for x in row.iter_mut() {
            *x = *x / scale_r;
        }
    }
    for _sweep in 0..64 {
        let off: f64 = (0..n)
            .flat_map(|i| (0..i).map(move |j| (i, j)))
            .map(|(i, j)| a[i][j].to_f64().abs())
            .fold(0.0, f64::max);
        if off <= R::EPSILON {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q].to_f64() == 0.0 {
                    continue;
                }
                // Rotation angle from the stable formula t = sgn(θ)/(|θ| + √(θ² + 1)),
                // using the asymptotic 1/(2θ) branch when |θ| is huge so θ² cannot overflow.
                let theta = (a[q][q] - a[p][p]) / (a[p][q] + a[p][q]);
                let t = if theta.abs().to_f64() > 1e150 {
                    R::ONE / (theta + theta)
                } else {
                    let root = (theta * theta + R::ONE).sqrt();
                    let t = R::ONE / (theta.abs() + root);
                    if theta < R::ZERO { -t } else { t }
                };
                let c = R::ONE / (t * t + R::ONE).sqrt();
                let s = t * c;
                for row in a.iter_mut() {
                    let (akp, akq) = (row[p], row[q]);
                    row[p] = c * akp - s * akq;
                    row[q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p][k], a[q][k]);
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for row in v.iter_mut() {
                    let (vp, vq) = (row[p], row[q]);
                    row[p] = c * vp - s * vq;
                    row[q] = s * vp + c * vq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        a[i][i]
            .partial_cmp(&a[j][j])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let values = order.iter().map(|&i| a[i][i] * scale_r).collect();
    let vectors = (0..n)
        .map(|r| order.iter().map(|&i| v[r][i]).collect())
        .collect();
    (values, vectors)
}

/// Limits of one Lanczos run.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct LanczosOpts {
    pub max_iterations: usize,
    /// Most Lanczos vectors kept for reorthogonalization (a memory bound).
    pub max_vectors: usize,
    /// Reproject onto the momentum sector every this many steps.
    pub reproject_every: usize,
}

impl Default for LanczosOpts {
    fn default() -> Self {
        Self {
            max_iterations: 200,
            max_vectors: 200,
            reproject_every: 4,
        }
    }
}

/// The lowest eigenvalue found, with what is known about its accuracy.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Eigenvalue<R> {
    pub value: R,
    /// Estimated absolute error: the larger of the roundoff floor and the Ritz error bound
    /// `min(ρ, ρ²/gap)` from the residual norm `ρ` and the gap to the next Ritz value.
    pub error: f64,
    pub residual: f64,
    pub gap: f64,
    pub iterations: usize,
    pub converged: bool,
}

/// Lowest eigenvalue of `h` in the Krylov space of `start`, optionally kept in a momentum
/// sector. `start` must be nonzero (and is projected first when a projector is given).
pub fn lowest_eigenvalue<R: Real>(
    h: &impl LinOp<R>,
    start: Vec<R>,
    projector: Option<&MomentumProjector>,
    opts: &LanczosOpts,
) -> Result<Eigenvalue<R>, String> {
    if start.len() != h.dim() {
        return Err(format!(
            "start vector length {} does not match Hamiltonian dimension {}",
            start.len(),
            h.dim()
        ));
    }
    if let Some(p) = projector
        && p.perm.len() != h.dim()
    {
        return Err(format!(
            "momentum projector dimension {} does not match Hamiltonian dimension {}",
            p.perm.len(),
            h.dim()
        ));
    }
    let mut v = match projector {
        Some(p) => p.apply(&start),
        None => start,
    };
    normalize(&mut v).ok_or_else(|| "the start vector has no weight in the sector".to_string())?;
    let mut basis: Vec<Vec<R>> = Vec::new();
    let mut alpha: Vec<R> = Vec::new();
    let mut beta: Vec<R> = Vec::new();
    let mut best: Option<Eigenvalue<R>> = None;
    let limit = opts.max_iterations.min(opts.max_vectors).max(1);
    for m in 1..=limit {
        let mut w = h.apply(&v);
        let a = dot(&w, &v);
        alpha.push(a);
        basis.push(v);
        // Full reorthogonalization, twice (classical Gram–Schmidt needs the second pass).
        for _ in 0..2 {
            for b in &basis {
                let c = dot(&w, b);
                axpy_sub(&mut w, c, b);
            }
        }
        if let Some(p) = projector
            && m % opts.reproject_every.max(1) == 0
        {
            w = p.apply(&w);
        }
        // Scaled Euclidean norm so large finite vectors (e.g. entries ~1e200) do not
        // overflow `dot(&w, &w)` to infinity before taking the square root.
        let w_max: f64 = w.iter().map(|x| x.to_f64().abs()).fold(0.0, f64::max);
        if !w_max.is_finite() {
            return Err("non-finite Lanczos residual vector".into());
        }
        let b = if w_max == 0.0 {
            R::ZERO
        } else {
            let s = R::from_f64(w_max);
            let mut sum_sq = R::ZERO;
            for &x in &w {
                let y = x / s;
                sum_sq = sum_sq + y * y;
            }
            sum_sq.sqrt() * s
        };
        if !b.to_f64().is_finite() {
            return Err("non-finite Lanczos subdiagonal norm".into());
        }

        // Ritz problem of the m × m tridiagonal matrix.
        let mut t = vec![vec![R::ZERO; m]; m];
        for i in 0..m {
            t[i][i] = alpha[i];
            if i + 1 < m {
                t[i][i + 1] = beta[i];
                t[i + 1][i] = beta[i];
            }
        }
        if t.iter().flatten().any(|x| !x.to_f64().is_finite()) {
            return Err("non-finite Lanczos tridiagonal matrix".into());
        }
        let (values, vectors) = jacobi(t);
        if values.iter().any(|x| !x.to_f64().is_finite()) {
            return Err("non-finite Lanczos Ritz value".into());
        }
        let theta = values[0];
        let last = vectors[m - 1][0];
        let residual = (b * last).to_f64().abs();
        let gap = if m >= 2 {
            (values[1] - values[0]).to_f64()
        } else {
            f64::INFINITY
        };
        let spread = values
            .iter()
            .map(|x| x.to_f64().abs())
            .chain(std::iter::once(b.to_f64().abs()))
            .fold(0.0f64, f64::max);
        let floor = 64.0 * R::EPSILON * spread;
        // The quadratic bound is only an a-posteriori estimate once the residual itself is
        // small; stopping on `residual^2 / gap <= floor` while `residual >> floor` can halt
        // prematurely on a nearly-invariant subspace before discovering lower eigenvalues.
        let bound = if gap.is_finite() && gap > residual {
            (residual * (residual / gap)).min(residual)
        } else {
            residual
        };
        let converged = residual.is_finite() && (residual <= floor || b.to_f64() <= floor);
        best = Some(Eigenvalue {
            value: theta,
            error: bound.max(floor),
            residual,
            gap,
            iterations: m,
            converged,
        });
        if converged {
            break;
        }
        beta.push(b);
        for x in w.iter_mut() {
            *x = *x / b;
        }
        v = w;
    }
    best.ok_or_else(|| "no Lanczos step was taken".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dd::Dd;

    #[test]
    fn jacobi_diagonalizes_a_small_matrix() {
        // [[2, 1], [1, 2]] has eigenvalues 1 and 3.
        let (values, vectors) = jacobi(vec![vec![2.0f64, 1.0], vec![1.0, 2.0]]);
        assert!((values[0] - 1.0).abs() < 1e-14);
        assert!((values[1] - 3.0).abs() < 1e-14);
        assert!((vectors[0][0] + vectors[1][0]).abs() < 1e-14);
        let d = |x: f64| Dd::from_f64(x);
        let (values, _) = jacobi(vec![vec![d(2.0), d(1.0)], vec![d(1.0), d(2.0)]]);
        assert!((values[0] - d(1.0)).to_f64().abs() < 1e-30);
        assert!((values[1] - d(3.0)).to_f64().abs() < 1e-30);
    }

    #[test]
    fn nullspace_basis_has_private_pivots() {
        // Constraints x0 ⊕ x1 = 0 and x2 ⊕ x3 = 0 in four variables.
        let ns = reduced_nullspace(&[0b0011, 0b1100], 4);
        assert_eq!(ns.len(), 2);
        for (i, v) in ns.iter().enumerate() {
            assert!(!parity64(v & 0b0011) && !parity64(v & 0b1100));
            let p = 63 - v.leading_zeros();
            for (j, w) in ns.iter().enumerate() {
                assert_eq!(w >> p & 1 == 1, i == j);
            }
        }
    }

    #[test]
    fn f2_systems_solve_or_report_inconsistency() {
        let f = solve_f2(&[(0b011, true), (0b110, false)]).unwrap();
        assert!(parity64(f & 0b011) && !parity64(f & 0b110));
        assert_eq!(solve_f2(&[(0b011, true), (0b011, false)]), None);
    }

    #[test]
    fn product_value_multiplies_eigenvalues() {
        let words = [(0b011u64, -1i8), (0b110, 1), (0b101, -1)];
        assert_eq!(product_value(&words, 0b101), Some(-1));
        assert_eq!(product_value(&words, 0b110), Some(1));
        assert_eq!(product_value(&words, 0b001), None);
    }
}
