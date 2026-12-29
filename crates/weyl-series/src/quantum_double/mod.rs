//! Untwisted quantum double on a cylinder with a fixed top rim.
//! We sum linked intervals by embedding them on a ring longer than the
//! perturbation order. Disconnected vacuum bubbles cancel in E1 - E0.
//! Two consecutive circumferences undo aliasing without a 2n+1-site basis.
mod flux;
mod potts;
use num_bigint::BigUint;
use num_integer::Integer;
use num_traits::ToPrimitive;
use std::collections::BTreeMap;
use weyl_group::FinGroup;
use weyl_num::{Field, Fp, PrimeId, PrimePlan, Rational as R, reconstruct_with_denominator};

pub type Polynomial = BTreeMap<(usize, usize), R>;
#[derive(Debug, Clone, Default)]
pub struct BoundarySeries {
    pub density: Polynomial,
    /// One amplitude per pair ±d. On a finite even ring the antipodal
    /// amplitude is counted once (the two paths already add).
    pub hopping: Vec<Polynomial>,
    pub gap: Polynomial,
    /// Additional sign representation of the S3 regular coset space.
    pub sign: Option<Box<BoundarySeries>>,
    pub pinned: Option<Polynomial>,
    pub circumference: Option<usize>,
}
impl BoundarySeries {
    fn finish(&mut self) {
        self.gap.clear();
        for (d, t) in self.hopping.iter().enumerate() {
            let mult = if d == 0 || self.circumference == Some(2 * d) {
                1
            } else {
                2
            };
            for (&key, v) in t {
                let a = self.gap.entry(key).or_default();
                *a = a.clone() + v.clone() * R::from_i64(mult);
            }
        }
    }
}
#[derive(Clone, Copy, PartialEq)]
enum Sector {
    Vacuum,
    Mobile,
    Pinned,
}

// Clear denominators before CRT. The bound covers each ring separately,
// before subtracting the vacuum or unfolding the displacement.
fn lift(
    den: &BigUint,
    height: &BigUint,
    mut compute: impl FnMut(PrimeId) -> Vec<Fp>,
) -> Result<Vec<R>, String> {
    let plan = PrimePlan::for_known_denominator(den, &(den * height)).map_err(|e| e.to_string())?;
    let mut rows = Vec::new();
    for id in plan.primes {
        let factor = Fp::new((den % id.modulus()).to_u64().unwrap(), id);
        let mut row = compute(id);
        for a in &mut row {
            *a = *a * factor;
        }
        rows.push(row);
    }
    (0..rows[0].len())
        .map(|i| {
            let pairs: Vec<_> = rows
                .iter()
                .map(|r| (r[i].value(), r[i].modulus()))
                .collect();
            reconstruct_with_denominator(&pairs, den).map_err(|e| e.to_string())
        })
        .collect()
}

/// For d>0, h_L[d]=t[d]+t[L-d]. Thus h_L[d]-h_(L+1)[d]
/// gives the consecutive differences t[L-d]-t[L+1-d], with t[L]=0.
fn unfold(a: &[R], b: &[R]) -> Vec<R> {
    let mut out = vec![a[0].clone(); a.len()];
    let mut last = R::zero();
    for d in 1..a.len() {
        last = last + a[d].clone() - b[d].clone();
        out[a.len() - d] = last.clone();
    }
    out
}

pub struct Boundary<'a> {
    group: &'a FinGroup,
    subgroup: &'a [u32],
    j: i32,
    q: usize,
}
/// Check both expansion budgets without constructing any ring basis.
pub fn supports(
    group: &FinGroup,
    subgroup: &[u32],
    j: u32,
    pure: u32,
    total: u32,
) -> Result<(), String> {
    let model = Boundary::new(group, subgroup, j)?;
    potts::supports(model.q, pure as usize)?;
    flux::supports(&model, total as usize, (total as usize).saturating_add(1))
}

impl<'a> Boundary<'a> {
    pub fn new(group: &'a FinGroup, subgroup: &'a [u32], j: u32) -> Result<Self, String> {
        if j == 0
            || j > i32::MAX as u32 / 16
            || !group.validate()
            || subgroup.is_empty()
            || subgroup.len() >= group.order as usize
            || subgroup.iter().any(|&a| a >= group.order)
            || !group.is_subgroup(subgroup)
        {
            return Err("expected a proper subgroup and positive representable bulk gap".into());
        }
        Ok(Self {
            group,
            subgroup,
            j: j as i32,
            q: group.order as usize / subgroup.len(),
        })
    }
    pub fn stage_a(&self, n: usize) -> Result<BoundarySeries, String> {
        potts::series(self.q, self.subgroup.len() > 1, n)
    }
    pub fn stage_b(
        &self,
        n: usize,
        circumference: Option<usize>,
    ) -> Result<BoundarySeries, String> {
        flux::series(self, n, circumference)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn potts_benchmarks() {
        for (q, n) in [(2, 10), (3, 10), (6, 8)] {
            let a = potts::series(q, q < 6, n).unwrap();
            let gap: Vec<_> = a.gap.values().cloned().collect();
            let fit = crate::pade::dlog_pade(&gap).unwrap();
            if q == 2 {
                assert!(gap[2..].iter().all(R::is_zero));
            }
            if q == 3 {
                assert!((fit.x_c - 1.).abs() < 0.002);
                assert!((fit.z_nu - 5. / 6.).abs() < 0.01);
            }
            assert_eq!(gap[1], R::new_i64(-2, q as i64).unwrap());
        }
    }
    #[test]
    fn flux_benchmarks() {
        let g = FinGroup::named("S3").unwrap();
        for size in [3, 2, 1] {
            let k = g.subgroups().into_iter().find(|s| s.len() == size).unwrap();
            assert_eq!(g.is_normal_subgroup(&k), size != 2);
            let model = Boundary::new(&g, &k, 2).unwrap();
            let a = model.stage_a(6).unwrap();
            for j in [2, 3] {
                let b = Boundary::new(&g, &k, j).unwrap().stage_b(6, None).unwrap();
                let q = 6 / size as i64;
                assert_eq!(
                    b.gap[&(1, 2)],
                    R::new_i64(1, 3 * q * i64::from(j * j)).unwrap()
                );
                assert_eq!(
                    b.density[&(0, 2)],
                    R::new_i64(-5, 36 * i64::from(j)).unwrap()
                );
                if let Some(ref sign) = b.sign {
                    assert_eq!(sign.hopping, b.hopping);
                }
                if let Some(ref pin) = b.pinned {
                    assert!(!pin[&(2, 2)].is_zero());
                }
                for i in 0..=6 {
                    assert_eq!(a.density[&(i, 0)], b.density[&(i, 0)]);
                    assert_eq!(a.gap[&(i, 0)], b.gap[&(i, 0)]);
                    for (u, v) in a.hopping.iter().zip(&b.hopping) {
                        assert_eq!(u[&(i, 0)], v[&(i, 0)]);
                    }
                }
            }
        }
    }
    #[test]
    fn validates_subgroup_and_gap() {
        let g = FinGroup::cyclic(4);
        assert!(Boundary::new(&g, &[0, 1], 2).is_err());
        assert!(Boundary::new(&g, &[0, 2], 0).is_err());
        let b = Boundary::new(&g, &[0, 2], 1)
            .unwrap()
            .stage_b(4, None)
            .unwrap();
        assert_eq!(b.density[&(0, 2)], R::new_i64(-3, 16).unwrap());
    }
}

#[cfg(test)]
mod matrix_tests {
    use super::*;
    #[test]
    fn nonnormal_block_and_pinned_multiplicity() {
        let g = FinGroup::named("S3").unwrap();
        let k = g.subgroups().into_iter().find(|s| s.len() == 2).unwrap();
        let boundary = Boundary::new(&g, &k, 2).unwrap();
        let coeff = boundary.stage_b(4, None).unwrap();
        let matrix = boundary.bloch_matrix(4).unwrap();
        let mut at_zero = vec![vec![vec![R::zero(); 5]; 5]; 5];
        for ((row, col, d), poly) in matrix {
            for (key, value) in poly {
                if row != col {
                    assert!(value.is_zero());
                } else if row < 2 {
                    assert_eq!(value, coeff.hopping[d.unsigned_abs() as usize][&key]);
                }
                let x = &mut at_zero[key.0 + key.1][row][col];
                *x = x.clone() + value;
            }
        }
        let bands = crate::cluster::eigen::eigen_series(&at_zero).unwrap();
        assert_eq!(bands[0], bands[1]);
        assert_eq!(bands[2], bands[4]);
        assert_ne!(bands[1], bands[2]);
        let resonant = Boundary::new(&g, &k, 1).unwrap().bloch_matrix(3).unwrap();
        assert!(
            resonant
                .iter()
                .any(|(&(a, b, _), p)| a < 2 && b >= 5 && p.values().any(|v| !v.is_zero()))
        );
    }
}
