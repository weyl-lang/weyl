use crate::MatrixUnitOp;
use std::collections::{BTreeMap, BTreeSet};
use weyl_num::Cyclotomic;

pub type Sum = Vec<Vec<usize>>;
pub type Rows = BTreeMap<(Vec<usize>, Vec<usize>), usize>;

#[derive(Default, Clone, Debug)]
pub struct Coordinates {
    constants: BTreeMap<Cyclotomic, usize>,
    equations: BTreeSet<(Sum, Sum)>,
}

impl Coordinates {
    pub fn symbol(&mut self, z: &Cyclotomic) -> usize {
        let i = self.constants.len();
        *self.constants.entry(z.clone()).or_insert(i)
    }

    pub fn constants(&self) -> &BTreeMap<Cyclotomic, usize> {
        &self.constants
    }

    pub fn equations(&self) -> &BTreeSet<(Sum, Sum)> {
        &self.equations
    }

    pub fn record<K>(&mut self, column: BTreeMap<K, (Sum, Sum)>) {
        for (lhs, rhs) in column.into_values() {
            self.insert(lhs, rhs);
        }
    }

    fn insert(&mut self, mut lhs: Sum, mut rhs: Sum) -> bool {
        for side in [&mut lhs, &mut rhs] {
            for term in side.iter_mut() {
                term.sort_unstable();
            }
            side.sort_unstable();
        }

        self.equations.insert((lhs, rhs))
    }

    pub(super) fn check(&mut self, n: u32, eq: &super::CoherenceEquation<'_>) -> bool {
        let mut lhs = Vec::new();
        let mut rhs = Vec::new();
        for pair in &eq.pairs {
            lhs.push(pair.map(|z| self.symbol(z)).to_vec());
        }
        for triple in &eq.left {
            lhs.push(triple.map(|z| self.symbol(z)).to_vec());
        }
        for triple in &eq.right {
            rhs.push(triple.map(|z| self.symbol(z)).to_vec());
        }

        !self.insert(lhs, rhs) || eq.holds(n)
    }

    pub fn entries(&mut self, op: &MatrixUnitOp, sites: &[u32]) -> Rows {
        op.entries_on(sites)
            .into_iter()
            .map(|(key, c)| {
                let ij = key
                    .into_iter()
                    .map(|(i, j)| (i as usize, j as usize))
                    .unzip();
                (ij, self.symbol(&c))
            })
            .collect()
    }

    pub fn product<'a>(&mut self, a: &Rows, b: &Rows, rhs: impl IntoIterator<Item = &'a Rows>) {
        let mut rows = BTreeMap::<_, (Sum, Sum)>::new();
        let mut index = BTreeMap::<_, Vec<_>>::new();
        for ((k, j), &y) in b {
            index.entry(k).or_default().push((j, y));
        }
        for ((i, k), &x) in a {
            for &(j, y) in index.get(k).into_iter().flatten() {
                rows.entry((i, j)).or_default().0.push(vec![x, y]);
            }
        }
        for m in rhs {
            for ((i, j), &x) in m {
                rows.entry((i, j)).or_default().1.push(vec![x]);
            }
        }
        self.record(rows);
    }
}
