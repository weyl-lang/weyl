//! An eigenbasis of `H₀` on a block, modulo `p`.
//!
//! The manifold splitting check reads the `H₀` manifolds off a diagonal `H₀`. When `H₀`
//! is not diagonal in the occupation basis (exchange-coupled dimers, hopping inside a
//! cell), it is diagonalised here first: the block splits into the components `H₀`
//! connects, and on each the characteristic polynomial is found by Hessenberg reduction,
//! its roots in `𝔽_p` by `gcd(χ, x^p − x)` and equal-degree splitting, and the
//! eigenvectors as null spaces. Conjugating `H₀`, every `V_j`, every coefficient of
//! `H_eff` and every symmetry weight by the eigenvector matrix leaves all traces and
//! commutators unchanged and makes `H₀` diagonal.
//!
//! `None` when `H₀` has no full eigenbasis over `𝔽_p`: an eigenvalue outside the field
//! (irrational, and not a residue at this prime) or a defective matrix.

use super::{Matrix, add, mod_inv_u64, mul};

/// Polynomials over `𝔽_p`, coefficients from the constant term up, no trailing zeros.
type Polynomial = Vec<u64>;

fn sub(a: u64, b: u64, p: u64) -> u64 {
    add(a, p - b % p, p) % p
}

fn trim(mut a: Polynomial) -> Polynomial {
    while a.last() == Some(&0) {
        a.pop();
    }
    a
}

/// Quotient and remainder by a nonzero `b`.
fn div_rem(a: &[u64], b: &[u64], p: u64) -> Option<(Polynomial, Polynomial)> {
    let lead = mod_inv_u64(*b.last()?, p)?;
    let mut r = a.to_vec();
    let mut q = vec![0u64; a.len().saturating_sub(b.len() - 1)];
    while r.len() >= b.len() {
        let shift = r.len() - b.len();
        let f = mul(*r.last()?, lead, p);
        q[shift] = f;
        for (slot, &y) in r[shift..].iter_mut().zip(b) {
            *slot = sub(*slot, mul(f, y, p), p);
        }
        r.pop();
        r = trim(r);
    }
    Some((trim(q), r))
}

fn gcd(a: &[u64], b: &[u64], p: u64) -> Option<Polynomial> {
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    while !b.is_empty() {
        let (_, r) = div_rem(&a, &b, p)?;
        a = std::mem::replace(&mut b, r);
    }
    let lead = mod_inv_u64(*a.last()?, p)?;
    Some(a.iter().map(|&x| mul(x, lead, p)).collect())
}

fn mul_mod(a: &[u64], b: &[u64], modulus: &[u64], p: u64) -> Option<Polynomial> {
    if a.is_empty() || b.is_empty() {
        return Some(Vec::new());
    }
    let mut out = vec![0u64; a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate().filter(|(_, x)| **x != 0) {
        for (slot, &y) in out[i..].iter_mut().zip(b) {
            *slot = add(*slot, mul(x, y, p), p);
        }
    }
    Some(div_rem(&trim(out), modulus, p)?.1)
}

fn pow_mod(base: &[u64], mut exp: u64, modulus: &[u64], p: u64) -> Option<Polynomial> {
    let mut out = div_rem(&[1], modulus, p)?.1;
    let mut base = div_rem(base, modulus, p)?.1;
    while exp > 0 {
        if exp & 1 == 1 {
            out = mul_mod(&out, &base, modulus, p)?;
        }
        base = mul_mod(&base, &base, modulus, p)?;
        exp >>= 1;
    }
    Some(out)
}

/// The roots of a product of distinct linear factors.
fn split(g: Polynomial, p: u64, out: &mut Vec<u64>) -> Option<()> {
    match g.len() {
        0 | 1 => return Some(()),
        2 => {
            out.push(mul(sub(0, g[0], p), mod_inv_u64(g[1], p)?, p));
            return Some(());
        }
        _ => {}
    }
    for shift in 1..p {
        let mut h = pow_mod(&[shift, 1], (p - 1) / 2, &g, p)?;
        if h.is_empty() {
            h.push(0);
        }
        h[0] = sub(h[0], 1, p);
        let h = gcd(&g, &trim(h), p)?;
        if h.len() > 1 && h.len() < g.len() {
            let (rest, _) = div_rem(&g, &h, p)?;
            split(h, p, out)?;
            return split(rest, p, out);
        }
    }
    None
}

/// The distinct roots in `𝔽_p` of a polynomial of positive degree.
fn roots(chi: &[u64], p: u64) -> Option<Vec<u64>> {
    let mut frobenius = pow_mod(&[0, 1], p, chi, p)?;
    frobenius.resize(frobenius.len().max(2), 0);
    frobenius[1] = sub(frobenius[1], 1, p);
    let frobenius = trim(frobenius);
    let linear = if frobenius.is_empty() {
        let lead = mod_inv_u64(*chi.last()?, p)?;
        chi.iter().map(|&x| mul(x, lead, p)).collect()
    } else {
        gcd(chi, &frobenius, p)?
    };
    let mut out = Vec::new();
    split(linear, p, &mut out)?;
    Some(out)
}

/// The characteristic polynomial of a row-major `n × n` matrix, by reduction to upper
/// Hessenberg form.
fn characteristic(mut a: Matrix, n: usize, p: u64) -> Option<Polynomial> {
    for k in 0..n.saturating_sub(2) {
        let Some(pivot) = (k + 1..n).find(|&i| a[i * n + k] != 0) else {
            continue;
        };
        if pivot != k + 1 {
            for c in 0..n {
                a.swap(pivot * n + c, (k + 1) * n + c);
            }
            for r in 0..n {
                a.swap(r * n + pivot, r * n + k + 1);
            }
        }
        let inv = mod_inv_u64(a[(k + 1) * n + k], p)?;
        for i in k + 2..n {
            let f = mul(a[i * n + k], inv, p);
            if f == 0 {
                continue;
            }
            for c in 0..n {
                let x = mul(f, a[(k + 1) * n + c], p);
                a[i * n + c] = sub(a[i * n + c], x, p);
            }
            for r in 0..n {
                let x = mul(f, a[r * n + i], p);
                a[r * n + k + 1] = add(a[r * n + k + 1], x, p);
            }
        }
    }
    let mut minors: Vec<Polynomial> = vec![vec![1]];
    for k in 1..=n {
        let previous = &minors[k - 1];
        let mut next = vec![0u64; k + 1];
        let diagonal = a[(k - 1) * n + k - 1];
        for (d, &c) in previous.iter().enumerate() {
            next[d + 1] = add(next[d + 1], c, p);
            next[d] = sub(next[d], mul(diagonal, c, p), p);
        }
        let mut below = 1 % p;
        for i in (0..k - 1).rev() {
            below = mul(below, a[(i + 1) * n + i], p);
            let f = mul(a[i * n + k - 1], below, p);
            if f == 0 {
                continue;
            }
            for (d, &c) in minors[i].iter().enumerate() {
                next[d] = sub(next[d], mul(f, c, p), p);
            }
        }
        minors.push(next);
    }
    minors.pop()
}

/// A basis of the null space of `a − e` for a row-major `n × n` matrix.
fn null_space(a: &Matrix, n: usize, e: u64, p: u64) -> Option<Vec<Vec<u64>>> {
    let mut m = a.clone();
    for i in 0..n {
        m[i * n + i] = sub(m[i * n + i], e, p);
    }
    let mut pivots: Vec<usize> = Vec::new();
    let mut row = 0;
    for col in 0..n {
        let Some(found) = (row..n).find(|&r| m[r * n + col] != 0) else {
            continue;
        };
        for c in 0..n {
            m.swap(found * n + c, row * n + c);
        }
        let inv = mod_inv_u64(m[row * n + col], p)?;
        for c in 0..n {
            m[row * n + c] = mul(m[row * n + c], inv, p);
        }
        for r in (0..n).filter(|&r| r != row) {
            let f = m[r * n + col];
            if f == 0 {
                continue;
            }
            for c in 0..n {
                let x = mul(f, m[row * n + c], p);
                m[r * n + c] = sub(m[r * n + c], x, p);
            }
        }
        pivots.push(col);
        row += 1;
    }
    let free = (0..n).filter(|c| !pivots.contains(c));
    Some(
        free.map(|f| {
            let mut v = vec![0u64; n];
            v[f] = 1;
            for (r, &c) in pivots.iter().enumerate() {
                v[c] = sub(0, m[r * n + f], p);
            }
            v
        })
        .collect(),
    )
}

/// The inverse of a row-major `n × n` matrix.
fn inverse(a: &Matrix, n: usize, p: u64) -> Option<Matrix> {
    let mut m = a.clone();
    let mut out: Matrix = (0..n * n).map(|i| u64::from(i % (n + 1) == 0)).collect();
    for col in 0..n {
        let found = (col..n).find(|&r| m[r * n + col] != 0)?;
        for c in 0..n {
            m.swap(found * n + c, col * n + c);
            out.swap(found * n + c, col * n + c);
        }
        let inv = mod_inv_u64(m[col * n + col], p)?;
        for c in 0..n {
            m[col * n + c] = mul(m[col * n + c], inv, p);
            out[col * n + c] = mul(out[col * n + c], inv, p);
        }
        for r in (0..n).filter(|&r| r != col) {
            let f = m[r * n + col];
            if f == 0 {
                continue;
            }
            for c in 0..n {
                let x = mul(f, m[col * n + c], p);
                m[r * n + c] = sub(m[r * n + c], x, p);
                let y = mul(f, out[col * n + c], p);
                out[r * n + c] = sub(out[r * n + c], y, p);
            }
        }
    }
    Some(out)
}

/// The eigenvector matrix `B` of `H₀` on a block and its inverse, both sparse: `B` by
/// columns, `B⁻¹` by rows, as `(index, entry)` lists.
pub(super) struct Eigenbasis {
    n: usize,
    columns: Vec<Vec<(usize, u64)>>,
    inverse_rows: Vec<Vec<(usize, u64)>>,
}

impl Eigenbasis {
    /// An eigenbasis of the row-major `n × n` matrix `h0`, or `None` if it has none over
    /// `𝔽_p`.
    pub(super) fn of(h0: &Matrix, n: usize, p: u64) -> Option<Self> {
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        for i in 0..n {
            for j in 0..n {
                if i != j && h0[i * n + j] != 0 {
                    let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                    parent[a] = b;
                }
            }
        }
        let mut components = std::collections::BTreeMap::<usize, Vec<usize>>::new();
        for i in 0..n {
            let root = find(&mut parent, i);
            components.entry(root).or_default().push(i);
        }
        let mut columns = vec![Vec::new(); n];
        let mut inverse_rows = vec![Vec::new(); n];
        for indices in components.into_values() {
            let c = indices.len();
            if c == 1 {
                columns[indices[0]].push((indices[0], 1));
                inverse_rows[indices[0]].push((indices[0], 1));
                continue;
            }
            let local: Matrix = indices
                .iter()
                .flat_map(|&i| indices.iter().map(move |&j| h0[i * n + j]))
                .collect();
            let chi = characteristic(local.clone(), c, p)?;
            let mut vectors = Vec::with_capacity(c);
            for e in roots(&chi, p)? {
                vectors.extend(null_space(&local, c, e, p)?);
            }
            if vectors.len() != c {
                return None;
            }
            let mut basis = vec![0u64; c * c];
            for (col, v) in vectors.iter().enumerate() {
                for (row, &x) in v.iter().enumerate() {
                    basis[row * c + col] = x;
                }
            }
            let inv = inverse(&basis, c, p)?;
            for k in 0..c {
                columns[indices[k]] = (0..c)
                    .filter(|&r| basis[r * c + k] != 0)
                    .map(|r| (indices[r], basis[r * c + k]))
                    .collect();
                inverse_rows[indices[k]] = (0..c)
                    .filter(|&j| inv[k * c + j] != 0)
                    .map(|j| (indices[j], inv[k * c + j]))
                    .collect();
            }
        }
        Some(Self {
            n,
            columns,
            inverse_rows,
        })
    }

    /// `B⁻¹ M B`.
    pub(super) fn conjugate(&self, m: &Matrix, p: u64) -> Matrix {
        let n = self.n;
        let mut right = vec![0u64; n * n];
        for (c, column) in self.columns.iter().enumerate() {
            for &(j, b) in column {
                for i in 0..n {
                    let x = m[i * n + j];
                    if x != 0 {
                        right[i * n + c] = add(right[i * n + c], mul(x, b, p), p);
                    }
                }
            }
        }
        let mut out = vec![0u64; n * n];
        for (r, row) in self.inverse_rows.iter().enumerate() {
            for &(i, b) in row {
                for c in 0..n {
                    let x = right[i * n + c];
                    if x != 0 {
                        out[r * n + c] = add(out[r * n + c], mul(b, x, p), p);
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::super::pow;
    use super::*;

    const P: u64 = 9_223_372_036_854_775_783;

    fn is_diagonal(m: &Matrix, n: usize) -> bool {
        m.iter()
            .enumerate()
            .all(|(i, &x)| i % (n + 1) == 0 || x == 0)
    }

    #[test]
    fn an_exchange_dimer_next_to_a_spectator_is_diagonalised() {
        // States 0 and 3 are spectators; 1 and 2 are coupled by [[−1, 2], [2, −1]],
        // with eigenvalues 1 and −3.
        let n = 4;
        let mut h = vec![0u64; n * n];
        h[0] = 5;
        h[n + 1] = P - 1;
        h[n + 2] = 2;
        h[2 * n + 1] = 2;
        h[2 * n + 2] = P - 1;
        h[3 * n + 3] = 7;
        let basis = Eigenbasis::of(&h, n, P).expect("rational spectrum");
        let d = basis.conjugate(&h, P);
        assert!(is_diagonal(&d, n));
        let mut spectrum: Vec<u64> = (0..n).map(|i| d[i * n + i]).collect();
        spectrum.sort_unstable();
        assert_eq!(spectrum, vec![1, 5, 7, P - 3]);
    }

    #[test]
    fn repeated_eigenvalues_keep_a_full_eigenbasis() {
        // The all-ones 3 × 3 matrix: eigenvalue 3 once and 0 twice.
        let n = 3;
        let h = vec![1u64; n * n];
        let basis = Eigenbasis::of(&h, n, P).expect("diagonalisable");
        let d = basis.conjugate(&h, P);
        assert!(is_diagonal(&d, n));
        let mut spectrum: Vec<u64> = (0..n).map(|i| d[i * n + i]).collect();
        spectrum.sort_unstable();
        assert_eq!(spectrum, vec![0, 0, 3]);
    }

    #[test]
    fn a_defective_block_or_a_missing_root_has_no_eigenbasis() {
        // A Jordan block is not diagonalisable.
        assert!(Eigenbasis::of(&vec![2, 1, 0, 2], 2, P).is_none());
        // [[0, 1], [g, 0]] has the eigenvalues ±√g; take g a non-residue.
        let g = (2..50u64)
            .find(|&g| pow(g, (P - 1) / 2, P) == P - 1)
            .expect("a non-residue below 50");
        assert!(Eigenbasis::of(&vec![0, 1, g, 0], 2, P).is_none());
    }
}
