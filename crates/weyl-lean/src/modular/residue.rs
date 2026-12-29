//! Linear equations over `ℤ/n`.
//!
//! A tensorator on fusion channels with values in the `n`-th roots of unity is a solution
//! of a linear system in the exponents. The modulus need not be prime, so the rows are
//! kept in Howell form: besides the usual echelon shape, every multiple of a row that
//! kills its pivot is itself reduced against the later rows. Back substitution then
//! succeeds for every choice of the free and the partly determined unknowns, and an
//! inconsistent system is detected instead of being missed by an unlucky choice.

use std::collections::BTreeMap;

/// A sparse row; the key `vars` holds the right-hand side.
type Row = BTreeMap<usize, u64>;

pub(super) struct System {
    n: u64,
    vars: usize,
    pivots: BTreeMap<usize, Row>,
    consistent: bool,
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// `(g, x, y)` with `a x + b y = g`.
fn bezout(a: i128, b: i128) -> (i128, i128, i128) {
    if b == 0 {
        (a, 1, 0)
    } else {
        let (g, x, y) = bezout(b, a % b);
        (g, y, x - (a / b) * y)
    }
}

impl System {
    /// The modulus fits `u32`, so that products of residues and of Bézout
    /// coefficients stay within `i128`.
    pub(super) fn new(n: u32, vars: usize) -> Self {
        assert!(n > 0);
        Self {
            n: u64::from(n),
            vars,
            pivots: BTreeMap::new(),
            consistent: true,
        }
    }

    fn combine(&self, x: i128, a: &Row, y: i128, b: &Row) -> Row {
        let n = i128::from(self.n);
        let mut out = Row::new();
        for (&k, &v) in a {
            out.insert(k, (x * i128::from(v)).rem_euclid(n) as u64);
        }
        for (&k, &v) in b {
            let e = out.entry(k).or_insert(0);
            *e = (i128::from(*e) + y * i128::from(v)).rem_euclid(n) as u64;
        }
        out.retain(|_, v| *v != 0);
        out
    }

    /// A unit `u` of `ℤ/n` with `u p ≡ gcd(p, n)`.
    fn normalizer(&self, p: u64) -> u64 {
        let g = gcd(p, self.n);
        let m = self.n / g;
        let (_, x, _) = bezout(i128::from(p / g), i128::from(m));
        let base = x.rem_euclid(i128::from(m.max(1))) as u64;
        (0..g)
            .map(|k| (base + k * m) % self.n)
            .find(|&u| gcd(u, self.n) == 1)
            .expect("a unit modulo n/g lifts to a unit modulo n")
    }

    /// Add `Σ coefficient · x_var ≡ rhs`.
    pub(super) fn add(&mut self, terms: &[(usize, i64)], rhs: u64) {
        let n = i128::from(self.n);
        let mut row = Row::new();
        for &(var, c) in terms {
            assert!(var < self.vars);
            let e = row.entry(var).or_insert(0);
            *e = (i128::from(*e) + i128::from(c)).rem_euclid(n) as u64;
        }
        row.insert(self.vars, rhs % self.n);
        row.retain(|_, v| *v != 0);
        let mut queue = vec![row];
        while let Some(mut row) = queue.pop() {
            while let Some((&col, &value)) = row.iter().next() {
                if col == self.vars {
                    self.consistent = false;
                    return;
                }
                let Some(pivot) = self.pivots.get(&col) else {
                    let u = self.normalizer(value);
                    let row = self.combine(i128::from(u), &row, 0, &Row::new());
                    let g = row[&col];
                    if g > 1 {
                        queue.push(self.combine(i128::from(self.n / g), &row, 0, &Row::new()));
                    }
                    self.pivots.insert(col, row);
                    break;
                };
                let p = pivot[&col];
                if value.is_multiple_of(p) {
                    row = self.combine(1, &row, -i128::from(value / p), pivot);
                    continue;
                }
                // The pivot shrinks to gcd(p, value), which still divides n.
                let (g, x, y) = bezout(i128::from(p), i128::from(value));
                let reduced = self.combine(x, pivot, y, &row);
                let rest = self.combine(i128::from(p) / g, &row, -(i128::from(value) / g), pivot);
                let g = reduced[&col];
                queue.push(self.combine(i128::from(self.n / g), &reduced, 0, &Row::new()));
                self.pivots.insert(col, reduced);
                row = rest;
            }
        }
    }

    /// One solution, with every free unknown zero.
    pub(super) fn solve(&self) -> Option<Vec<u64>> {
        if !self.consistent {
            return None;
        }
        let n = i128::from(self.n);
        let mut x = vec![0u64; self.vars];
        for (&col, row) in self.pivots.iter().rev() {
            let mut rhs = i128::from(row.get(&self.vars).copied().unwrap_or(0));
            for (&k, &v) in row.range(col + 1..self.vars) {
                rhs -= i128::from(v) * i128::from(x[k]);
            }
            let rhs = rhs.rem_euclid(n) as u64;
            let p = row[&col];
            if !rhs.is_multiple_of(p) {
                return None;
            }
            x[col] = rhs / p;
        }
        Some(x)
    }

    /// Generators of the solutions of the homogeneous system.
    pub(super) fn kernel(&self) -> Vec<Vec<u64>> {
        let n = i128::from(self.n);
        (0..self.vars)
            .filter_map(|top| {
                let mut x = vec![0u64; self.vars];
                x[top] = self.pivots.get(&top).map_or(1, |row| self.n / row[&top]) % self.n;
                if x[top] == 0 {
                    return None;
                }
                for (&col, row) in self.pivots.range(..top).rev() {
                    let sum: i128 = row
                        .range(col + 1..self.vars)
                        .map(|(&k, &v)| i128::from(v) * i128::from(x[k]))
                        .sum();
                    x[col] = (-sum).rem_euclid(n) as u64 / row[&col];
                }
                Some(x)
            })
            .collect()
    }

    /// The least representative of a vector modulo the span of the rows.
    pub(super) fn reduce(&self, x: &mut [u64]) {
        for (&col, row) in &self.pivots {
            let times = x[col] / row[&col];
            for (&k, &v) in row.range(..self.vars) {
                let shift = u128::from(times) * u128::from(v) % u128::from(self.n);
                x[k] = (x[k] + self.n - shift as u64) % self.n;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(n: u64, vars: usize, eqs: &[(Vec<(usize, i64)>, u64)]) -> Option<Vec<u64>> {
        let mut system = System::new(n.try_into().unwrap(), vars);
        for (terms, rhs) in eqs {
            system.add(terms, *rhs);
        }
        let x = system.solve()?;
        for (terms, rhs) in eqs {
            let sum: i128 = terms
                .iter()
                .map(|&(v, c)| i128::from(c) * i128::from(x[v]))
                .sum();
            assert_eq!(sum.rem_euclid(i128::from(n)) as u64, rhs % n);
        }
        Some(x)
    }

    #[test]
    fn composite_moduli_are_decided_exactly() {
        // 2x = 2 has solutions modulo 4, 2x = 1 has none.
        assert!(check(4, 1, &[(vec![(0, 2)], 2)]).is_some());
        assert!(check(4, 1, &[(vec![(0, 2)], 1)]).is_none());
        // 2x + y = 1 and 2y = 2 force y odd; 2x = 1 - y is then solvable.
        assert!(check(4, 2, &[(vec![(0, 2), (1, 1)], 1), (vec![(1, 2)], 2)]).is_some());
        // 2x = 0 and 3x = 3 over ℤ/6 force x = 1 + 2k and x ∈ {0, 3}: x = 3.
        assert_eq!(
            check(6, 1, &[(vec![(0, 2)], 0), (vec![(0, 3)], 3)]),
            Some(vec![3])
        );
        // x + y = 1, x - y = 0 over ℤ/4 needs 2x = 1.
        assert!(
            check(
                4,
                2,
                &[(vec![(0, 1), (1, 1)], 1), (vec![(0, 1), (1, -1)], 0)]
            )
            .is_none()
        );
    }

    #[test]
    fn agrees_with_exhaustive_search() {
        // A fixed pseudo-random family of small systems over ℤ/12.
        let n = 12u64;
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..200 {
            let eqs: Vec<(Vec<(usize, i64)>, u64)> = (0..3)
                .map(|_| {
                    let terms = (0..3).map(|v| (v, (next() % n) as i64)).collect();
                    (terms, next() % n)
                })
                .collect();
            let brute = (0..n * n * n).any(|code| {
                let x = [code % n, code / n % n, code / (n * n)];
                eqs.iter().all(|(terms, rhs)| {
                    terms.iter().map(|&(v, c)| c as u64 * x[v]).sum::<u64>() % n == *rhs
                })
            });
            assert_eq!(check(n, 3, &eqs).is_some(), brute, "{eqs:?}");

            // The kernel generators span exactly the homogeneous solutions, and the
            // solutions modulo them all reduce to zero.
            let mut system = System::new(n as u32, 3);
            for (terms, _) in &eqs {
                system.add(terms, 0);
            }
            let mut span = System::new(n as u32, 3);
            for x in system.kernel() {
                let terms: Vec<_> = x.iter().enumerate().map(|(v, &c)| (v, c as i64)).collect();
                span.add(&terms, 0);
            }
            for code in 0..n * n * n {
                let mut x = [code % n, code / n % n, code / (n * n)];
                let solves = eqs.iter().all(|(terms, _)| {
                    terms.iter().map(|&(v, c)| c as u64 * x[v]).sum::<u64>() % n == 0
                });
                span.reduce(&mut x);
                assert_eq!(solves, x == [0; 3], "{eqs:?}");
            }
        }
    }
}
