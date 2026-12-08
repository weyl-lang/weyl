//! Sparse typed-leg tensors with exact cyclotomic contraction.
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use weyl_num::Cyclotomic;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegRole {
    Physical,
    Virtual,
    MpoBond,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Leg {
    pub name: String,
    pub dim: usize,
    pub role: LegRole,
}
impl Leg {
    pub fn new(name: impl Into<String>, dim: usize, role: LegRole) -> Self {
        Self {
            name: name.into(),
            dim,
            role,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactTensor {
    pub n: u32,
    pub legs: Vec<Leg>,
    pub entries: BTreeMap<Vec<usize>, Cyclotomic>,
}
/// Why two tensors differ: incompatible shapes, or the first differing entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorMismatch {
    Shape(String),
    Entry {
        coords: Vec<(String, usize)>,
        lhs: Cyclotomic,
        rhs: Cyclotomic,
    },
}
impl fmt::Display for TensorMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(reason) => write!(f, "tensor shape mismatch: {reason}"),
            Self::Entry { coords, lhs, rhs } => {
                write!(f, "tensor mismatch at ")?;
                for (i, (name, index)) in coords.iter().enumerate() {
                    if i != 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{name}={index}")?;
                }
                write!(f, ": lhs = {lhs}, rhs = {rhs}")
            }
        }
    }
}
impl std::error::Error for TensorMismatch {}
impl ExactTensor {
    pub fn zero(n: u32, legs: Vec<Leg>) -> Self {
        assert!(n > 0 && legs.iter().all(|l| l.dim > 0));
        Self {
            n,
            legs,
            entries: BTreeMap::new(),
        }
    }
    pub fn from_entries(
        n: u32,
        legs: Vec<Leg>,
        entries: impl IntoIterator<Item = (Vec<usize>, Cyclotomic)>,
    ) -> Result<Self, String> {
        if n == 0 || legs.iter().any(|l| l.dim == 0) {
            return Err("tensor field and dimensions must be positive".into());
        }
        let mut out = Self::zero(n, legs);
        for (key, value) in entries {
            if value.order() != n
                || key.len() != out.legs.len()
                || key.iter().zip(&out.legs).any(|(i, l)| *i >= l.dim)
            {
                return Err(format!("invalid tensor entry {key:?}"));
            }
            out.accumulate(key, value);
        }
        Ok(out)
    }
    fn accumulate(&mut self, key: Vec<usize>, value: Cyclotomic) {
        if value.is_zero() {
            return;
        }
        match self.entries.entry(key) {
            std::collections::btree_map::Entry::Occupied(mut occ) => {
                let sum = occ.get() + &value;
                if sum.is_zero() {
                    occ.remove();
                } else {
                    *occ.get_mut() = sum;
                }
            }
            std::collections::btree_map::Entry::Vacant(vac) => {
                vac.insert(value);
            }
        }
    }
    pub fn identity_matrix(n: u32, dim: usize) -> Self {
        Self::from_entries(
            n,
            vec![
                Leg::new("out", dim, LegRole::Virtual),
                Leg::new("in", dim, LegRole::Virtual),
            ],
            (0..dim).map(|i| (vec![i, i], Cyclotomic::one(n))),
        )
        .unwrap()
    }
    pub fn add(&self, rhs: &Self) -> Result<Self, String> {
        if self.n != rhs.n || self.legs != rhs.legs {
            return Err("tensor fields or typed legs differ".into());
        }
        let mut out = self.clone();
        for (key, value) in &rhs.entries {
            out.accumulate(key.clone(), value.clone());
        }
        Ok(out)
    }
    pub fn sub(&self, rhs: &Self) -> Result<Self, String> {
        self.add(&rhs.scale(&Cyclotomic::from_i64(rhs.n, -1)))
    }
    pub fn scale(&self, c: &Cyclotomic) -> Self {
        assert_eq!(self.n, c.order());
        Self::from_entries(
            self.n,
            self.legs.clone(),
            self.entries.iter().map(|(k, v)| (k.clone(), v * c)),
        )
        .unwrap()
    }
    pub fn conj(&self) -> Self {
        Self {
            n: self.n,
            legs: self.legs.clone(),
            entries: self
                .entries
                .iter()
                .map(|(k, v)| (k.clone(), v.conj()))
                .collect(),
        }
    }
    pub fn transpose(&self, permutation: &[usize]) -> Result<Self, String> {
        if permutation.len() != self.legs.len()
            || permutation.iter().copied().collect::<BTreeSet<_>>()
                != (0..self.legs.len()).collect()
        {
            return Err("transpose requires a permutation of all legs".into());
        }
        Self::from_entries(
            self.n,
            permutation.iter().map(|&i| self.legs[i].clone()).collect(),
            self.entries
                .iter()
                .map(|(k, v)| (permutation.iter().map(|&i| k[i]).collect(), v.clone())),
        )
    }
    /// Output order: uncontracted left legs, then uncontracted right legs.
    /// A hash-free sparse join indexes the right tensor by all contracted coordinates.
    pub fn contract(&self, rhs: &Self, pairs: &[(usize, usize)]) -> Result<Self, String> {
        if self.n != rhs.n {
            return Err("contraction fields differ".into());
        }
        let mut left = BTreeSet::new();
        let mut right = BTreeSet::new();
        for &(a, b) in pairs {
            if a >= self.legs.len() || b >= rhs.legs.len() || !left.insert(a) || !right.insert(b) {
                return Err("invalid or repeated contracted leg".into());
            }
            if self.legs[a].dim != rhs.legs[b].dim || self.legs[a].role != rhs.legs[b].role {
                return Err(format!(
                    "contracted legs {} and {} differ in dimension or role",
                    self.legs[a].name, rhs.legs[b].name
                ));
            }
        }
        let l: Vec<_> = (0..self.legs.len()).filter(|i| !left.contains(i)).collect();
        let r: Vec<_> = (0..rhs.legs.len()).filter(|i| !right.contains(i)).collect();
        let mut out = Self::zero(
            self.n,
            l.iter()
                .map(|&i| self.legs[i].clone())
                .chain(r.iter().map(|&i| rhs.legs[i].clone()))
                .collect(),
        );
        let mut index: BTreeMap<Vec<usize>, Vec<_>> = BTreeMap::new();
        for (k, v) in &rhs.entries {
            index
                .entry(pairs.iter().map(|&(_, b)| k[b]).collect())
                .or_default()
                .push((k, v));
        }
        for (k, v) in &self.entries {
            let key: Vec<_> = pairs.iter().map(|&(a, _)| k[a]).collect();
            if let Some(matches) = index.get(&key) {
                for (j, w) in matches {
                    out.accumulate(
                        l.iter()
                            .map(|&i| k[i])
                            .chain(r.iter().map(|&i| j[i]))
                            .collect(),
                        v * *w,
                    );
                }
            }
        }
        Ok(out)
    }
    pub fn equals_with_witness(&self, rhs: &Self) -> Result<(), TensorMismatch> {
        if self.n != rhs.n || self.legs != rhs.legs {
            return Err(TensorMismatch::Shape(format!(
                "fields Q(ζ{}) and Q(ζ{}), legs {:?} and {:?}",
                self.n, rhs.n, self.legs, rhs.legs
            )));
        }
        for k in self.entries.keys().chain(rhs.entries.keys()) {
            let zero = Cyclotomic::zero(self.n);
            let a = self.entries.get(k).unwrap_or(&zero);
            let b = rhs.entries.get(k).unwrap_or(&zero);
            if a != b {
                return Err(TensorMismatch::Entry {
                    coords: self
                        .legs
                        .iter()
                        .zip(k)
                        .map(|(l, &i)| (l.name.clone(), i))
                        .collect(),
                    lhs: a.clone(),
                    rhs: b.clone(),
                });
            }
        }
        Ok(())
    }
    /// Matrix rank after grouping `row_legs` against all remaining legs.
    pub fn rank(&self, row_legs: &[usize]) -> Result<usize, String> {
        let rows: BTreeSet<_> = row_legs.iter().copied().collect();
        if rows.len() != row_legs.len() || rows.iter().any(|&i| i >= self.legs.len()) {
            return Err("invalid matrix row legs".into());
        }
        let cols: Vec<_> = (0..self.legs.len()).filter(|i| !rows.contains(i)).collect();
        // Only occupied columns are needed, even when the ambient tensor is enormous.
        let column_keys: BTreeSet<Vec<_>> = self
            .entries
            .keys()
            .map(|k| cols.iter().map(|&i| k[i]).collect())
            .collect();
        let index: BTreeMap<_, _> = column_keys
            .into_iter()
            .enumerate()
            .map(|(i, k)| (k, i))
            .collect();
        // Sparse Gaussian elimination over Q(ζ_n): avoids densifying large sparse tensors
        // such as G-injective projectors.
        let mut sparse_rows: BTreeMap<Vec<usize>, BTreeMap<usize, Cyclotomic>> = BTreeMap::new();
        for (k, v) in &self.entries {
            if v.is_zero() {
                continue;
            }
            let key = row_legs.iter().map(|&i| k[i]).collect();
            let col: Vec<_> = cols.iter().map(|&i| k[i]).collect();
            sparse_rows
                .entry(key)
                .or_default()
                .insert(index[&col], v.clone());
        }
        let mut pivots: BTreeMap<usize, BTreeMap<usize, Cyclotomic>> = BTreeMap::new();
        for (_, mut row) in sparse_rows {
            while let Some((&col, _)) = row.first_key_value() {
                if let Some(piv) = pivots.get(&col) {
                    let factor = row.remove(&col).expect("first key");
                    for (&c, pv) in piv {
                        if c == col {
                            continue;
                        }
                        let delta = &factor * pv;
                        match row.get_mut(&c) {
                            Some(cur) => {
                                *cur = &*cur - &delta;
                                if cur.is_zero() {
                                    row.remove(&c);
                                }
                            }
                            None => {
                                let neg = -&delta;
                                if !neg.is_zero() {
                                    row.insert(c, neg);
                                }
                            }
                        }
                    }
                } else {
                    let inv = row[&col].inv().expect("nonzero pivot in cyclotomic field");
                    for val in row.values_mut() {
                        *val = &*val * &inv;
                    }
                    pivots.insert(col, row);
                    break;
                }
            }
        }
        Ok(pivots.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sparse_matrix_contraction_rank_and_cancellation() {
        let shape = vec![
            Leg::new("out", 2, LegRole::Virtual),
            Leg::new("in", 2, LegRole::Virtual),
        ];
        let i = Cyclotomic::root(4, 1);
        let one = Cyclotomic::one(4);
        let a = ExactTensor::from_entries(
            4,
            shape,
            [
                (vec![0, 0], one.clone()),
                (vec![0, 1], i.clone()),
                (vec![1, 0], i.clone()),
                (vec![1, 1], Cyclotomic::from_i64(4, -1)),
                (vec![1, 1], one.clone()),
                (vec![1, 1], Cyclotomic::from_i64(4, -1)),
            ],
        )
        .unwrap();
        assert_eq!(a.rank(&[0]).unwrap(), 1);
        assert!(a.sub(&a).unwrap().entries.is_empty());
        let id = ExactTensor::identity_matrix(4, 2);
        a.contract(&id, &[(1, 0)])
            .unwrap()
            .equals_with_witness(&a)
            .unwrap();
        let adj = a.conj().transpose(&[1, 0]).unwrap();
        let norm = a.contract(&adj, &[(0, 0), (1, 1)]).unwrap();
        assert_eq!(norm.entries[&vec![]], Cyclotomic::from_i64(4, 4));
        let outer = a.contract(&id, &[]).unwrap();
        assert_eq!(outer.rank(&[0, 2]).unwrap(), 2);
        let TensorMismatch::Entry { coords, lhs, .. } = a.equals_with_witness(&id).unwrap_err()
        else {
            panic!("same shapes differ entrywise");
        };
        assert_eq!(coords, vec![("out".into(), 0), ("in".into(), 1)]);
        assert_eq!(lhs, i);
    }
    #[test]
    fn typed_shapes_and_invalid_coordinates_are_rejected() {
        let id = ExactTensor::identity_matrix(3, 2);
        assert!(id.contract(&id, &[(0, 0), (0, 1)]).is_err());
        assert!(id.contract(&id, &[(2, 0)]).is_err());
        assert!(
            id.contract(&ExactTensor::identity_matrix(3, 3), &[(1, 0)])
                .is_err()
        );
        let mut physical = id.clone();
        physical.legs[0].role = LegRole::Physical;
        assert!(id.contract(&physical, &[(1, 0)]).is_err());
        assert!(id.add(&physical).is_err());
        assert!(id.transpose(&[0, 0]).is_err());
        assert!(id.rank(&[0, 0]).is_err());
        assert!(
            ExactTensor::from_entries(3, id.legs.clone(), [(vec![2, 0], Cyclotomic::one(3))])
                .is_err()
        );
        assert!(
            ExactTensor::from_entries(3, id.legs.clone(), [(vec![0, 0], Cyclotomic::one(4))])
                .is_err()
        );
        assert_eq!(ExactTensor::zero(3, id.legs.clone()).rank(&[0]).unwrap(), 0);
    }
}
