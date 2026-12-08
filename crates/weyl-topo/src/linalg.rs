//! Exact linear algebra over `Q(ζ_n)` for the small matrices of this crate.

use weyl_num::Cyclotomic;

pub(crate) type Matrix = Vec<Vec<Cyclotomic>>;

pub(crate) fn identity(n: u32, size: usize) -> Matrix {
    (0..size)
        .map(|i| {
            (0..size)
                .map(|j| {
                    if i == j {
                        Cyclotomic::one(n)
                    } else {
                        Cyclotomic::zero(n)
                    }
                })
                .collect()
        })
        .collect()
}

pub(crate) fn invert(n: u32, m: &Matrix) -> Option<Matrix> {
    let size = m.len();
    let mut a: Matrix = m
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut row = row.clone();
            row.extend((0..size).map(|j| {
                if i == j {
                    Cyclotomic::one(n)
                } else {
                    Cyclotomic::zero(n)
                }
            }));
            row
        })
        .collect();
    for col in 0..size {
        let pivot = (col..size).find(|r| !a[*r][col].is_zero())?;
        a.swap(col, pivot);
        let inv = a[col][col].inv()?;
        for x in &mut a[col][col..] {
            if !x.is_zero() {
                *x = &*x * &inv;
            }
        }
        let (above, rest) = a.split_at_mut(col);
        let (pivot_row, below) = rest.split_first_mut().unwrap();
        let pivot_slice = &pivot_row[col..];
        for row in above.iter_mut().chain(below.iter_mut()) {
            if row[col].is_zero() {
                continue;
            }
            let factor = row[col].clone();
            for (x, s) in row[col..].iter_mut().zip(pivot_slice) {
                if !s.is_zero() {
                    *x = &*x - &(&factor * s);
                }
            }
        }
    }
    Some(a.into_iter().map(|row| row[size..].to_vec()).collect())
}

pub(crate) fn multiply(n: u32, a: &Matrix, b: &Matrix) -> Matrix {
    let cols = b.first().map_or(0, Vec::len);
    a.iter()
        .map(|row| {
            let mut out = vec![Cyclotomic::zero(n); cols];
            for (x, b_row) in row.iter().zip(b) {
                if x.is_zero() {
                    continue;
                }
                for (dst, y) in out.iter_mut().zip(b_row) {
                    if !y.is_zero() {
                        *dst = &*dst + &(x * y);
                    }
                }
            }
            out
        })
        .collect()
}

/// Independent vectors kept in reduced row echelon form.
#[derive(Debug, Clone, Default)]
pub(crate) struct Echelon {
    /// `(pivot, row)`: the row is `1` at its pivot and `0` at every other row's pivot.
    rows: Vec<(usize, Vec<Cyclotomic>)>,
}

impl Echelon {
    /// Add a vector to the span; `false` if it was already in it.
    pub(crate) fn insert(&mut self, mut v: Vec<Cyclotomic>) -> bool {
        for (pivot, row) in &self.rows {
            if v[*pivot].is_zero() {
                continue;
            }
            let factor = v[*pivot].clone();
            for (x, r) in v.iter_mut().zip(row) {
                if !r.is_zero() {
                    *x = &*x - &(&factor * r);
                }
            }
        }
        let Some(pivot) = v.iter().position(|x| !x.is_zero()) else {
            return false;
        };
        let inv = v[pivot].inv().expect("nonzero");
        for x in v.iter_mut() {
            if !x.is_zero() {
                *x = &*x * &inv;
            }
        }
        for (_, row) in &mut self.rows {
            if row[pivot].is_zero() {
                continue;
            }
            let factor = row[pivot].clone();
            for (x, r) in row.iter_mut().zip(&v) {
                if !r.is_zero() {
                    *x = &*x - &(&factor * r);
                }
            }
        }
        self.rows.push((pivot, v));
        true
    }

    /// The pivot columns, increasing.
    pub(crate) fn pivots(&self) -> Vec<usize> {
        let mut out: Vec<usize> = self.rows.iter().map(|(p, _)| *p).collect();
        out.sort_unstable();
        out
    }

    /// The reduced row echelon basis of the span: it depends on the span only.
    pub(crate) fn into_basis(mut self) -> Vec<Vec<Cyclotomic>> {
        self.rows.sort_by_key(|(p, _)| *p);
        self.rows.into_iter().map(|(_, row)| row).collect()
    }
}

/// A basis of a subspace in which coordinates can be taken.
#[derive(Debug, Clone)]
pub(crate) struct Frame {
    n: u32,
    vectors: Vec<Vec<Cyclotomic>>,
    pivots: Vec<usize>,
    inverse: Matrix,
}

impl Frame {
    /// `None` if the vectors are linearly dependent.
    pub(crate) fn new(n: u32, vectors: Vec<Vec<Cyclotomic>>) -> Option<Self> {
        let mut echelon = Echelon::default();
        for v in &vectors {
            if !echelon.insert(v.clone()) {
                return None;
            }
        }
        let pivots = echelon.pivots();
        let restricted: Matrix = pivots
            .iter()
            .map(|p| vectors.iter().map(|v| v[*p].clone()).collect())
            .collect();
        let inverse = invert(n, &restricted)?;
        Some(Self {
            n,
            vectors,
            pivots,
            inverse,
        })
    }

    /// The coordinates of `target`, or `None` if it is not in the span.
    pub(crate) fn coordinates(&self, target: &[Cyclotomic]) -> Option<Vec<Cyclotomic>> {
        let coordinates: Vec<Cyclotomic> = self
            .inverse
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&self.pivots)
                    .fold(Cyclotomic::zero(self.n), |acc, (x, p)| {
                        if x.is_zero() || target[*p].is_zero() {
                            acc
                        } else {
                            &acc + &(x * &target[*p])
                        }
                    })
            })
            .collect();
        let exact = target.iter().enumerate().all(|(i, t)| {
            let sum = coordinates.iter().zip(&self.vectors).fold(
                Cyclotomic::zero(self.n),
                |acc, (c, v)| {
                    if c.is_zero() || v[i].is_zero() {
                        acc
                    } else {
                        &acc + &(c * &v[i])
                    }
                },
            );
            sum == *t
        });
        exact.then_some(coordinates)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn echelon_and_frame() {
        let q = |x: i64| Cyclotomic::from_i64(4, x);
        let i = Cyclotomic::root(4, 1);
        let vectors = vec![vec![q(0), q(2), i.clone()], vec![q(1), q(1), q(0)]];
        let mut echelon = Echelon::default();
        assert!(echelon.insert(vectors[0].clone()));
        assert!(echelon.insert(vectors[1].clone()));
        assert!(!echelon.insert(vec![q(1), q(3), i.clone()]));
        assert_eq!(echelon.pivots(), [0, 1]);
        let basis = echelon.into_basis();
        assert_eq!(basis[0][..2], [q(1), q(0)]);
        assert_eq!(basis[1][..2], [q(0), q(1)]);
        let frame = Frame::new(4, vectors.clone()).unwrap();
        let target: Vec<Cyclotomic> = (0..3)
            .map(|k| &(&i * &vectors[0][k]) - &vectors[1][k])
            .collect();
        assert_eq!(frame.coordinates(&target), Some(vec![i.clone(), q(-1)]));
        assert_eq!(frame.coordinates(&[q(0), q(0), q(1)]), None);
        assert!(Frame::new(4, vec![vectors[0].clone(), vectors[0].clone()]).is_none());
        let m = vec![vec![q(1), i.clone()], vec![q(0), q(2)]];
        assert_eq!(multiply(4, &m, &invert(4, &m).unwrap()), identity(4, 2));
    }
}
