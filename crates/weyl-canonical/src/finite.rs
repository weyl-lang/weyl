use crate::{CRational, OperatorAlgebra, ParaWord, Poly, SpinPoly, SpinWord, Tensor};
use std::collections::BTreeMap;
use weyl_num::{Cyclotomic, Rational};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Matrix {
    pub dimension: usize,
    pub order: u32,
    pub entries: BTreeMap<(usize, usize), Cyclotomic>,
}

impl Matrix {
    pub fn new(dimension: usize, order: u32, rows: &[Vec<i32>]) -> Result<Self, &'static str> {
        let mut m = Self {
            dimension,
            order,
            entries: BTreeMap::new(),
        };
        for row in rows {
            let (i, j, n, d, k) = match row[..] {
                [i, j, n] => (i, j, n, 1, 0),
                [i, j, n, d, k] => (i, j, n, d, k),
                _ => return Err("expected (row,column,numerator[,denominator,root power])"),
            };
            if i < 1 || j < 1 || i as usize > dimension || j as usize > dimension {
                return Err("matrix index outside the basis");
            }
            let q = Rational::new_i64(n.into(), d.into()).map_err(|_| "zero denominator")?;
            m.add_entry(
                (i as usize - 1, j as usize - 1),
                Cyclotomic::root(order, k.into()).scale(&q),
            );
        }
        Ok(m)
    }

    fn add_entry(&mut self, pos: (usize, usize), v: Cyclotomic) {
        let value = match self.entries.remove(&pos) {
            Some(x) => x + v,
            None => v,
        };
        if !value.is_zero() {
            self.entries.insert(pos, value);
        }
    }

    pub fn adjoint(&self) -> Self {
        Self {
            dimension: self.dimension,
            order: self.order,
            entries: self
                .entries
                .iter()
                .map(|(&(i, j), v)| ((j, i), v.conj()))
                .collect(),
        }
    }

    pub fn product(&self, b: &Self) -> Self {
        let mut out = Self {
            dimension: self.dimension,
            order: self.order,
            entries: BTreeMap::new(),
        };
        for (&(i, k), x) in &self.entries {
            for (&(_, j), y) in b.entries.range((k, 0)..=(k, usize::MAX)) {
                out.add_entry((i, j), x * y)
            }
        }
        out
    }

    pub fn binary(&self, first: u32, order: u32) -> Option<Poly<Tensor<SpinWord, ParaWord>>> {
        let bits = self.dimension.next_power_of_two().trailing_zeros().max(1);
        let mut out = Poly::zero();
        for (&(i, j), v) in &self.entries {
            let value = ParaWord::coefficient(v, order)?;
            let mut term = SpinPoly::identity();
            for bit in 0..bits {
                let a = ((i >> bit) & 1) as i16;
                let b = ((j >> bit) & 1) as i16;
                let site = first.checked_add(bit)?;
                let unit = if a == b {
                    SpinPoly::spin_projector(site, 1, 2 * b - 1)
                } else {
                    SpinPoly::monomial(
                        SpinWord::single(site, 1, a - b, 2 * b - 1)?,
                        CRational::one(),
                    )
                };
                term = term.mul(&unit);
            }
            for (s, a) in term.terms() {
                for (p, b) in value.terms() {
                    out.add_term(Tensor(s.clone(), p.clone()), &(a * b))
                }
            }
        }
        Some(out)
    }
}
