//! Second cohomology `H²(H, U(1))` of a finite group with explicit cocycle
//! representatives (`Cocycle<H, 2, U(1)>`).
//!
//! A normalized 2-cochain is a function `θ : (H∖1)² → R/Z`; it is a cocycle when
//! `θ(b,c) − θ(ab,c) + θ(a,bc) − θ(a,b) ∈ Z` for all `a, b, c`. Writing these conditions
//! as an integer matrix `D` and diagonalizing it, `U D V = diag(d_i)`, the cocycles are
//! `θ = V φ` with `d_i φ_i ∈ Z`. The coordinates with `d_i = 0` sweep out a torus, which is
//! exactly the group of coboundaries (the coboundaries are a connected subgroup of finite
//! index), so
//!
//! ```text
//! H²(H, U(1)) ≅ ⊕_{d_i > 1} Z/d_i ,   generators  θ_i = (column i of V) / d_i .
//! ```
//!
//! The same matrices give the class of any cocycle: its coordinates are `d_i (V⁻¹θ)_i`
//! modulo `d_i`. Every representative returned is re-checked against the cocycle
//! condition before it leaves this module.

use weyl_group::{CharacterTable, FinGroup};
use weyl_num::{Cyclotomic, Rational};

/// A normalized 2-cocycle with values in the `den`-th roots of unity:
/// `ω(a, b) = e^{2πi · values[a·|H| + b] / den}`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Cocycle {
    pub order: u32,
    pub den: u32,
    pub values: Vec<u32>,
}

/// Check the domain and residue representation before indexing a dense cochain.
/// Closure and normalization are separate mathematical obligations.
fn valid_cochain(order: usize, degree: usize, den: u32, values: &[u32]) -> bool {
    order > 0
        && den > 0
        && u32::try_from(degree)
            .ok()
            .and_then(|d| order.checked_pow(d))
            == Some(values.len())
        && values.iter().all(|&v| v < den)
}

/// Select the summands where the central generator acts by the prescribed root.
pub(crate) fn projective_irreps(table: &CharacterTable, den: u32) -> Vec<usize> {
    let root = Cyclotomic::root(table.n, i64::from(table.n / den));
    (0..table.n_irreps())
        .filter(|&i| {
            *table.value(i, 1 % den) == root.scale(&Rational::from_i64(i64::from(table.degree(i))))
        })
        .collect()
}

impl Cocycle {
    /// A well-formed table on a subgroup of this size, independently of closure.
    pub fn is_cochain_on(&self, order: usize) -> bool {
        self.order as usize == order && valid_cochain(order, 2, self.den, &self.values)
    }

    /// The trivial cocycle on a group of the given order.
    pub fn trivial(order: u32) -> Self {
        let len = (order as usize)
            .checked_mul(order as usize)
            .expect("cocycle table size overflow");
        Self {
            order,
            den: 1,
            values: vec![0; len],
        }
    }

    pub fn is_trivial(&self) -> bool {
        self.values.iter().all(|v| *v == 0)
    }

    /// `ω(a, b)` as a fraction of a turn: numerator over [`Cocycle::den`].
    pub fn value(&self, a: u32, b: u32) -> u32 {
        self.values[a as usize * self.order as usize + b as usize]
    }

    /// `ω(a, b) / ω(b, a)` as a fraction of a turn. For commuting `a`, `b` this is the
    /// value at `b` of a one-dimensional character of the centralizer of `a`; it depends
    /// only on the cohomology class.
    pub fn commutator_phase(&self, a: u32, b: u32) -> u32 {
        self.transport_phase(a, b, a)
    }

    pub fn transport_phase(&self, a: u32, b: u32, source: u32) -> u32 {
        let den = u64::from(self.den);
        let ab = u64::from(self.value(a, b)) % den;
        let ba = u64::from(self.value(b, source)) % den;
        ((ab + den - ba) % den) as u32
    }

    /// The central extension with multiplication (a,x)(b,y) =
    /// (ab, x+y+ω(a,b)). The second component is numbered fastest.
    pub(crate) fn central_extension(&self, local: &FinGroup) -> Result<FinGroup, String> {
        let den = self.den;
        if !self.is_cochain_on(local.order as usize) {
            return Err("cocycle does not belong to the extension base".into());
        }
        let size = local
            .order
            .checked_mul(den)
            .ok_or("central extension is too large")?;
        if size > 512 {
            return Err("central extension exceeds 512 elements".into());
        }
        let table: Vec<Vec<_>> = (0..size)
            .map(|a| {
                (0..size)
                    .map(|b| {
                        local.multiply(a / den, b / den) * den
                            + ((u64::from(a % den)
                                + u64::from(b % den)
                                + u64::from(self.value(a / den, b / den)))
                                % u64::from(den)) as u32
                    })
                    .collect()
            })
            .collect();
        let extension = FinGroup::from_table("projective central extension", &table)
            .ok_or("invalid central extension")?;
        Ok(extension)
    }

    /// Whether the cocycle condition and the normalization hold on `group`.
    pub fn is_cocycle(&self, group: &FinGroup) -> bool {
        let n = group.order;
        if !self.is_cochain_on(n as usize) {
            return false;
        }
        let den = u64::from(self.den);
        (0..n).all(|a| self.value(a, 0) == 0 && self.value(0, a) == 0)
            && (0..n).all(|a| {
                (0..n).all(|b| {
                    (0..n).all(|c| {
                        let lhs = u64::from(self.value(b, c))
                            + u64::from(self.value(a, group.multiply(b, c)));
                        let rhs = u64::from(self.value(group.multiply(a, b), c))
                            + u64::from(self.value(a, b));
                        lhs % den == rhs % den
                    })
                })
            })
    }

    /// The pullback along a map of elements, `ω'(a, b) = ω(f(a), f(b))` (for an
    /// automorphism `f`, another cocycle on the same group).
    pub fn pullback(&self, f: impl Fn(u32) -> u32) -> Self {
        self.pullback_on(self.order, f)
    }

    /// The domain of an inflation may be larger than the original group.
    pub(crate) fn pullback_on(&self, order: u32, f: impl Fn(u32) -> u32) -> Self {
        let n = order as usize;
        let len = n.checked_mul(n).expect("cocycle table size overflow");
        Self {
            order,
            den: self.den,
            values: (0..len)
                .map(|i| self.value(f((i / n) as u32), f((i % n) as u32)))
                .collect(),
        }
    }
}

/// `H²(H, U(1))` with generators.
#[derive(Debug, Clone)]
pub struct SecondCohomology {
    group: FinGroup,
    order: u32,
    /// The orders `d_i > 1` of the cyclic factors.
    pub invariants: Vec<u32>,
    /// For each factor, the column of `V` (indexed by pairs of non-identity elements).
    columns: Vec<Vec<i128>>,
    /// For each factor, the row of `V⁻¹`.
    rows: Vec<Vec<i128>>,
}

fn overflow() -> String {
    "integer overflow while diagonalizing the cocycle conditions".to_string()
}

impl SecondCohomology {
    pub fn compute(group: &FinGroup) -> Result<Self, String> {
        let n = group.order;
        let m = (n - 1) as usize;
        let cols = m * m;
        let col = |a: u32, b: u32| -> Option<usize> {
            (a != 0 && b != 0).then(|| (a as usize - 1) * m + (b as usize - 1))
        };
        // One row per triple; identical rows are kept once.
        let mut d: Vec<Vec<i128>> = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for a in 1..n {
            for b in 1..n {
                for c in 1..n {
                    let mut row = vec![0i128; cols];
                    let terms = [
                        (col(b, c), 1),
                        (col(group.multiply(a, b), c), -1),
                        (col(a, group.multiply(b, c)), 1),
                        (col(a, b), -1),
                    ];
                    for (at, sign) in terms {
                        if let Some(at) = at {
                            row[at] += sign;
                        }
                    }
                    if row.iter().any(|x| *x != 0) && seen.insert(row.clone()) {
                        d.push(row);
                    }
                }
            }
        }
        drop(seen);
        let n_rows = d.len();
        let mut v: Vec<Vec<i128>> = (0..cols)
            .map(|i| (0..cols).map(|j| i128::from(i == j)).collect())
            .collect();
        let mut v_inv = v.clone();
        let mul = |a: i128, b: i128| a.checked_mul(b).ok_or_else(overflow);
        let sub = |a: i128, b: i128| a.checked_sub(b).ok_or_else(overflow);
        let add = |a: i128, b: i128| a.checked_add(b).ok_or_else(overflow);

        let mut diagonal: Vec<i128> = Vec::new();
        let mut t = 0;
        while t < n_rows.min(cols) {
            // The entry of least magnitude in the remaining block becomes the pivot.
            let mut best: Option<(usize, usize, i128)> = None;
            for (r, row) in d.iter().enumerate().skip(t) {
                for (c, x) in row.iter().enumerate().skip(t) {
                    if *x != 0 && best.is_none_or(|(_, _, b)| x.abs() < b) {
                        best = Some((r, c, x.abs()));
                    }
                }
            }
            let Some((mut pr, mut pc, _)) = best else {
                break;
            };
            loop {
                d.swap(t, pr);
                if pc != t {
                    for row in d.iter_mut() {
                        row.swap(t, pc);
                    }
                    for row in v.iter_mut() {
                        row.swap(t, pc);
                    }
                    v_inv.swap(t, pc);
                }
                let pivot = d[t][t];
                // Clear the pivot column with row operations (not recorded: they do not
                // change the solution set).
                let pivot_row = d[t].clone();
                for row in d.iter_mut().skip(t + 1) {
                    let q = row[t].div_euclid(pivot);
                    if q != 0 {
                        for (x, p) in row.iter_mut().zip(&pivot_row).skip(t) {
                            *x = sub(*x, mul(q, *p)?)?;
                        }
                    }
                }
                // Clear the pivot row with column operations, recorded in V and V⁻¹.
                for (c, &pivot_entry) in pivot_row.iter().enumerate().skip(t + 1) {
                    let q = pivot_entry.div_euclid(pivot);
                    if q == 0 {
                        continue;
                    }
                    for row in d.iter_mut().skip(t) {
                        row[c] = sub(row[c], mul(q, row[t])?)?;
                    }
                    for row in v.iter_mut() {
                        row[c] = sub(row[c], mul(q, row[t])?)?;
                    }
                    let source = v_inv[c].clone();
                    for (x, s) in v_inv[t].iter_mut().zip(&source) {
                        *x = add(*x, mul(q, *s)?)?;
                    }
                }
                // Remainders left in the pivot row or column: take the smallest as the
                // new pivot and repeat. Magnitudes strictly decrease, so this ends.
                let mut next: Option<(usize, usize, i128)> = None;
                for (r, row) in d.iter().enumerate().skip(t + 1) {
                    if row[t] != 0 && next.is_none_or(|(_, _, b)| row[t].abs() < b) {
                        next = Some((r, t, row[t].abs()));
                    }
                }
                for (c, &x) in d[t].iter().enumerate().skip(t + 1) {
                    if x != 0 && next.is_none_or(|(_, _, b)| x.abs() < b) {
                        next = Some((t, c, x.abs()));
                    }
                }
                match next {
                    Some((r, c, _)) => {
                        pr = r;
                        pc = c;
                    }
                    None => break,
                }
            }
            diagonal.push(d[t][t].abs());
            t += 1;
        }

        let mut out = Self {
            group: group.clone(),
            order: n,
            invariants: Vec::new(),
            columns: Vec::new(),
            rows: Vec::new(),
        };
        for (i, &di) in diagonal.iter().enumerate() {
            if di > 1 {
                out.invariants
                    .push(u32::try_from(di).map_err(|_| overflow())?);
                out.columns.push(v.iter().map(|row| row[i]).collect());
                out.rows.push(v_inv[i].clone());
            }
        }
        // Every class representative must be a cocycle, and must be recognized as itself.
        for class in out.classes() {
            let cocycle = out.cocycle(&class);
            if !cocycle.is_cocycle(group) {
                return Err(format!(
                    "the representative of class {class:?} is not a cocycle"
                ));
            }
            if out.class_of(&cocycle).as_ref() != Some(&class) {
                return Err(format!("class {class:?} is not recognized as itself"));
            }
        }
        Ok(out)
    }

    /// The order of the cohomology group.
    pub fn size(&self) -> u64 {
        self.invariants.iter().map(|d| u64::from(*d)).product()
    }

    /// Every class as a vector of exponents, the trivial class first.
    pub fn classes(&self) -> Vec<Vec<u32>> {
        let mut out = vec![Vec::new()];
        for &d in &self.invariants {
            out = out
                .into_iter()
                .flat_map(|prefix: Vec<u32>| {
                    (0..d).map(move |k| {
                        let mut next = prefix.clone();
                        next.push(k);
                        next
                    })
                })
                .collect();
        }
        out
    }

    /// The representative of the class with the given exponents.
    pub fn cocycle(&self, class: &[u32]) -> Cocycle {
        assert_eq!(
            class.len(),
            self.invariants.len(),
            "one exponent per cyclic factor"
        );
        let n = self.order;
        let m = n - 1;
        let den = self
            .invariants
            .iter()
            .fold(1u32, |acc, d| num_integer::lcm(acc, *d));
        let mut values = vec![0u32; (n * n) as usize];
        for a in 1..n {
            for b in 1..n {
                let at = ((a - 1) * m + (b - 1)) as usize;
                let mut total: i128 = 0;
                for (i, k) in class.iter().enumerate() {
                    let d = i128::from(self.invariants[i]);
                    let scale = i128::from(den) / d;
                    total += i128::from(*k) * self.columns[i][at].rem_euclid(d) * scale;
                }
                values[(a * n + b) as usize] = total.rem_euclid(i128::from(den)) as u32;
            }
        }
        Cocycle {
            order: n,
            den,
            values,
        }
    }

    /// The class of a cocycle; `None` if it is not one.
    pub fn class_of(&self, cocycle: &Cocycle) -> Option<Vec<u32>> {
        if !cocycle.is_cocycle(&self.group) {
            return None;
        }
        let n = self.order;
        let m = n - 1;
        let den = i128::from(cocycle.den);
        let mut class = Vec::with_capacity(self.invariants.len());
        for (i, &d) in self.invariants.iter().enumerate() {
            let mut total: i128 = 0;
            for a in 1..n {
                for b in 1..n {
                    let at = ((a - 1) * m + (b - 1)) as usize;
                    total += self.rows[i][at].rem_euclid(den) * i128::from(cocycle.value(a, b));
                }
            }
            // d · (V⁻¹θ)_i must be an integer.
            let scaled = total * i128::from(d);
            if scaled % den != 0 {
                return None;
            }
            class.push((scaled / den).rem_euclid(i128::from(d)) as u32);
        }
        Some(class)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h2(group: &FinGroup) -> Vec<u32> {
        let mut inv = SecondCohomology::compute(group).unwrap().invariants;
        inv.sort_unstable();
        inv
    }

    #[test]
    fn schur_multipliers_of_small_groups() {
        let z = FinGroup::cyclic;
        let product = |a: &FinGroup, b: &FinGroup| FinGroup::direct_product(a, b);
        assert_eq!(h2(&z(1)), [] as [u32; 0]);
        assert_eq!(h2(&z(2)), [] as [u32; 0]);
        assert_eq!(h2(&z(6)), [] as [u32; 0]);
        assert_eq!(h2(&product(&z(2), &z(2))), [2]);
        assert_eq!(h2(&product(&z(3), &z(3))), [3]);
        assert_eq!(h2(&product(&z(2), &z(4))), [2]);
        assert_eq!(h2(&FinGroup::symmetric(3)), [] as [u32; 0]);
        assert_eq!(h2(&FinGroup::dihedral(4)), [2]);
        assert_eq!(h2(&FinGroup::quaternion()), [] as [u32; 0]);
        // Z₂³ has multiplier Z₂³.
        assert_eq!(h2(&product(&product(&z(2), &z(2)), &z(2))), [2, 2, 2]);
    }

    #[test]
    fn schur_multiplier_of_a4() {
        // 1331 conditions on 121 unknowns.
        assert_eq!(h2(&FinGroup::alternating(4)), [2]);
    }

    #[test]
    fn the_klein_four_cocycle_is_the_pauli_one() {
        let v4 = FinGroup::direct_product(&FinGroup::cyclic(2), &FinGroup::cyclic(2));
        let h = SecondCohomology::compute(&v4).unwrap();
        assert_eq!(h.size(), 2);
        let classes = h.classes();
        assert_eq!(classes, [vec![0], vec![1]]);
        assert!(h.cocycle(&classes[0]).is_trivial());
        let omega = h.cocycle(&classes[1]);
        assert!(omega.is_cocycle(&v4));
        assert_eq!(omega.den, 2);
        // The nontrivial class is the one whose projective representation is the Pauli
        // matrices: every two distinct non-identity elements anticommute.
        for a in 1..4 {
            for b in 1..4 {
                assert_eq!(omega.commutator_phase(a, b), u32::from(a != b), "{a} {b}");
            }
        }
        // Automorphisms fix the class; a coboundary shift does too.
        let swapped = omega.pullback(|g| [0, 2, 1, 3][g as usize]);
        assert_eq!(h.class_of(&swapped), Some(vec![1]));
        let mut shifted = omega.clone();
        // Add dφ for φ(1) = 1/2: dφ(a,b) = φ(a) + φ(b) − φ(ab).
        let phi = [0u32, 1, 0, 0];
        for a in 0..4u32 {
            for b in 0..4u32 {
                let delta = phi[a as usize] + phi[b as usize] + 2 - phi[v4.multiply(a, b) as usize];
                shifted.values[(a * 4 + b) as usize] = (omega.value(a, b) + delta) % 2;
            }
        }
        assert!(shifted.is_cocycle(&v4));
        assert_eq!(h.class_of(&shifted), Some(vec![1]));
        // Something that is not a cocycle has no class.
        let mut broken = omega.clone();
        broken.values[5] ^= 1;
        assert!(!broken.is_cocycle(&v4));
    }
}

#[derive(Debug, Clone)]
pub enum CohomologyWitness {
    Equivalent(FinGroup, NCocycle, NCocycle, NCocycle),
    Admissible(FinGroup, NCocycle, Vec<u32>, NCocycle),
}

mod higher;
pub use higher::{GroupCohomology, NCocycle, descend_associator, trivializes_on_subgroup};
