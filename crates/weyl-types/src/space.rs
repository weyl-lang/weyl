use crate::{AlgebraFamily, ChargeTheory, CyclicCharges, GenSpec, Herm, Relation, SpaceKind};
use smol_str::SmolStr;
use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroU32,
};
use weyl_canonical::{
    MAX_PARAFERMION_ORDER, OperatorAlgebra, ParaWord, Poly, SpinWord, Tensor, finite::Matrix,
};
use weyl_syntax::ast::Space;

#[derive(Clone, Debug)]
pub struct FiniteSpace {
    pub matrices: BTreeMap<SmolStr, Matrix>,
    pub grades: BTreeMap<SmolStr, u32>,
    pub statistics: u32,
    pub bits: u32,
    twist: Matrix,
    relations: Vec<Relation>,
}

impl AlgebraFamily for FiniteSpace {
    type Operator = Matrix;
    fn space(&self) -> Option<SpaceKind> {
        Some(SpaceKind::Qudit(self.twist.dimension as u32))
    }
    fn generator(&self, name: &str) -> Option<GenSpec> {
        self.matrices.contains_key(name).then(|| GenSpec {
            period: None,
            vector_component: false,
            reps: crate::Reps::spin_mode(),
            grade: if self.statistics == 2 && self.grades[name] == 1 {
                weyl_canonical::Grade::Odd
            } else {
                weyl_canonical::Grade::Even
            },
            component: name.into(),
            axis: None,
            herm: self.herm(name),
        })
    }
    fn generators(&self) -> Vec<GenSpec> {
        self.matrices
            .keys()
            .filter_map(|name| self.generator(name))
            .collect()
    }
    fn relations(&self) -> Vec<Relation> {
        self.relations.clone()
    }
    fn canonical(&self, left: &Matrix, right: &Matrix) -> Option<Matrix> {
        (left.dimension == self.twist.dimension
            && right.dimension == self.twist.dimension
            && left.order == right.order)
            .then(|| left.product(right))
    }
}

impl FiniteSpace {
    pub fn cyclic(n: u32) -> Result<Self, String> {
        let d = n as usize;
        let shift: Vec<_> = (0..n)
            .map(|i| vec![((i + 1) % n + 1) as i32, i as i32 + 1, 1])
            .collect();
        let twist: Vec<_> = (0..n as i32)
            .map(|i| vec![i + 1, i + 1, 1, 1, -i])
            .collect();
        Ok(Self {
            matrices: BTreeMap::from([("c".into(), Matrix::new(d, n, &shift)?)]),
            grades: BTreeMap::from([("c".into(), 1)]),
            statistics: n,
            bits: n.next_power_of_two().trailing_zeros(),
            twist: Matrix::new(d, n, &twist)?,
            relations: Vec::new(),
        })
    }
    pub fn declare(space: &Space) -> Result<Self, String> {
        let d = space.basis.len();
        if d == 0
            || space.basis.iter().collect::<BTreeSet<_>>().len() != d
            || space.grades.len() != d
        {
            return Err("the basis needs distinct states and one grade per state".into());
        }
        let n = space.statistics;
        if !(1..=MAX_PARAFERMION_ORDER).contains(&space.roots)
            || !(1..=MAX_PARAFERMION_ORDER).contains(&n)
        {
            return Err(format!(
                "root and statistics orders must lie in 1..={MAX_PARAFERMION_ORDER}"
            ));
        }
        let charges = CyclicCharges(NonZeroU32::new(n).unwrap());
        let q = |i: usize| space.grades[i].rem_euclid(n as i32) as u32;
        let mut matrices = BTreeMap::new();
        let mut grades = BTreeMap::new();
        for g in &space.generators {
            let m = Matrix::new(d, space.roots, &g.entries)?;
            let mut grade = None;
            for &(i, j) in m.entries.keys() {
                let value = charges.fuse(&q(i), &charges.dual(&q(j)))[0];
                if grade.replace(value).is_some_and(|v| v != value) {
                    return Err(format!("{} has mixed exchange grade", g.name));
                }
            }
            grades.insert(g.name.clone(), grade.unwrap_or(0));
            if matrices.insert(g.name.clone(), m).is_some() {
                return Err(format!("duplicate generator {}", g.name));
            }
        }
        let entries: Vec<_> = (0..d)
            .map(|i| vec![i as i32 + 1, i as i32 + 1, 1, 1, -(q(i) as i32)])
            .collect();
        let mut family = Self {
            relations: Vec::new(),
            matrices,
            grades,
            statistics: n,
            bits: d.next_power_of_two().trailing_zeros().max(1),
            twist: Matrix::new(d, n, &entries)?,
        };
        let get = |name: &SmolStr| {
            family
                .matrices
                .get(name)
                .ok_or_else(|| format!("unknown matrix {name}"))
        };
        for g in &space.generators {
            if &get(&g.name)?.adjoint() != get(&g.adjoint)? {
                return Err(format!("{}† differs from {}", g.name, g.adjoint));
            }
        }
        for r in &space.relations {
            let [a, b, c] = r.as_slice() else {
                return Err("a product relation takes three generator names".into());
            };
            if family.canonical(get(a)?, get(b)?).as_ref() != Some(get(c)?) {
                return Err(format!("{a} {b} differs from {c}"));
            }
            family.relations.push(Relation {
                description: format!("{a} {b} = {c}").into(),
            });
        }
        Ok(family)
    }
    pub fn dimension(&self) -> usize {
        self.twist.dimension
    }
    pub fn herm(&self, name: &str) -> Herm {
        let m = &self.matrices[name];
        if m == &m.adjoint() {
            Herm::Herm
        } else {
            Herm::Gen
        }
    }
    pub fn operator<'a>(
        &self,
        name: &str,
        first: u32,
        previous: impl IntoIterator<Item = (&'a FiniteSpace, u32)>,
        order: u32,
        apply_charge: bool,
    ) -> Option<Poly<Tensor<SpinWord, ParaWord>>> {
        let mut op = self.matrices.get(name)?.binary(first, order)?;
        let grade = self.grades[name];
        if grade > 0 {
            if apply_charge {
                let phase = weyl_num::Cyclotomic::root(self.statistics, i64::from(grade));
                let root = ParaWord::coefficient(&phase, order)?;
                op = op
                    .mul(&Poly::from_terms(root.terms().map(|(p, c)| {
                        (Tensor(SpinWord::default(), p.clone()), c.clone())
                    })));
            }
            for (space, p) in previous {
                let mut twist = space.twist.clone();
                for _ in 1..grade {
                    twist = space.canonical(&twist, &space.twist)?;
                }
                let mut next = twist.binary(p, order)?;
                if space.dimension() != 1usize << space.bits {
                    let rows = (1..=space.dimension() as i32)
                        .map(|i| vec![i, i, 1])
                        .collect::<Vec<_>>();
                    let identity = Matrix::new(space.dimension(), space.statistics, &rows)
                        .ok()?
                        .binary(p, order)?;
                    next = next.add(&Poly::identity().sub(&identity));
                }
                if op.n_terms().checked_mul(next.n_terms())? > 65536 {
                    return None;
                }
                op = op.mul(&next);
            }
        }
        Some(op)
    }
}
