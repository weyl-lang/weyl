//! Shared exact modular and Verlinde identities.
use crate::double::DoubleAnyon;
use num_traits::ToPrimitive;
use weyl_num::{Cyclotomic, Rational};
pub(crate) struct ModularData<'a> {
    pub n: u32,
    pub order: u32,
    pub anyons: &'a [DoubleAnyon],
    pub s: &'a [Vec<Cyclotomic>],
    pub t: &'a [Cyclotomic],
}
impl ModularData<'_> {
    fn n_anyons(&self) -> usize {
        self.anyons.len()
    }
    fn mat_mul(&self, a: &[Vec<Cyclotomic>], b: &[Vec<Cyclotomic>]) -> Vec<Vec<Cyclotomic>> {
        let m = a.len();
        (0..m)
            .map(|i| {
                (0..m)
                    .map(|j| {
                        (0..m).fold(Cyclotomic::zero(self.n), |acc, k| {
                            &acc + &(&a[i][k] * &b[k][j])
                        })
                    })
                    .collect()
            })
            .collect()
    }

    /// The charge conjugate of anyon `i`: the anyon `j` with `(S²)_{ij} = 1`.
    pub fn conjugate(&self, i: usize) -> Option<usize> {
        let row: Vec<Cyclotomic> = (0..self.n_anyons())
            .map(|j| {
                (0..self.n_anyons()).fold(Cyclotomic::zero(self.n), |acc, k| {
                    &acc + &(&self.s[i][k] * &self.s[k][j])
                })
            })
            .collect();
        let at = row.iter().position(Cyclotomic::is_one)?;
        row.iter()
            .enumerate()
            .all(|(j, v)| j == at || v.is_zero())
            .then_some(at)
    }

    /// The fusion multiplicity `N_{ij}^k` from the Verlinde formula.
    pub fn fusion(&self, i: usize, j: usize, k: usize) -> Option<u32> {
        let mut sum = Cyclotomic::zero(self.n);
        for l in 0..self.n_anyons() {
            let inv = self.s[0][l].inv()?;
            sum = &sum + &(&(&self.s[i][l] * &self.s[j][l]) * &(&self.s[k][l].conj() * &inv));
        }
        let value = sum.as_rational()?;
        if value.is_integer() && value >= Rational::zero() {
            value.numer().to_u32()
        } else {
            None
        }
    }

    /// Prove the modular relations in `Q(ζ_n)`.
    pub fn verify_modular(&self) -> Result<(), String> {
        let m = self.n_anyons();
        let order = i64::from(self.order);
        let total: i64 = self.anyons.iter().map(|a| i64::from(a.dim).pow(2)).sum();
        if total != order * order {
            return Err(format!("Σ d² = {total}, expected |G|² = {}", order * order));
        }
        for i in 0..m {
            // The first row is d_a / |G|.
            let expected =
                Rational::new_i64(i64::from(self.anyons[i].dim), order).expect("|G| > 0");
            if self.s[0][i].as_rational() != Some(expected) {
                return Err(format!("S_{{1,{}}} = {} is not d/|G|", i, self.s[0][i]));
            }
            for j in 0..m {
                if self.s[i][j] != self.s[j][i] {
                    return Err(format!("S is not symmetric at ({i}, {j})"));
                }
            }
            if !self.t[i].pow(self.n).is_one() {
                return Err(format!(
                    "T_{i} = {} is not an {}-th root of unity",
                    self.t[i], self.n
                ));
            }
        }
        if !self.t[0].is_one() {
            return Err("the vacuum has nontrivial spin".to_string());
        }
        let identity = |i: usize, j: usize| {
            if i == j {
                Cyclotomic::one(self.n)
            } else {
                Cyclotomic::zero(self.n)
            }
        };
        let s_dagger: Vec<Vec<Cyclotomic>> = (0..m)
            .map(|i| (0..m).map(|j| self.s[j][i].conj()).collect())
            .collect();
        let unitary = self.mat_mul(self.s, &s_dagger);
        if (0..m).any(|i| (0..m).any(|j| unitary[i][j] != identity(i, j))) {
            return Err("S is not unitary".to_string());
        }
        let st: Vec<Vec<Cyclotomic>> = (0..m)
            .map(|i| (0..m).map(|j| &self.s[i][j] * &self.t[j]).collect())
            .collect();
        let st3 = self.mat_mul(&self.mat_mul(&st, &st), &st);
        let s2 = self.mat_mul(self.s, self.s);
        if st3 != s2 {
            return Err("(ST)³ ≠ S²".to_string());
        }
        // S² is a permutation matrix of order two fixing the vacuum, preserving T.
        for i in 0..m {
            let j = self
                .conjugate(i)
                .ok_or_else(|| format!("row {i} of S² is not a unit vector"))?;
            if self.conjugate(j) != Some(i)
                || self.t[i] != self.t[j]
                || self.anyons[i].dim != self.anyons[j].dim
            {
                return Err(format!("charge conjugation is inconsistent at {i}"));
            }
        }
        if self.conjugate(0) != Some(0) {
            return Err("the vacuum is not self-conjugate".to_string());
        }
        Ok(())
    }

    /// Prove that the Verlinde formula gives a fusion ring: non-negative integers, the
    /// vacuum as unit, dimensions multiplicative.
    pub fn verify_fusion(&self) -> Result<(), String> {
        let m = self.n_anyons();
        for i in 0..m {
            for j in i..m {
                let mut dim = 0u64;
                for k in 0..m {
                    let nijk = self.fusion(i, j, k).ok_or_else(|| {
                        format!("N_{{{i},{j}}}^{k} is not a non-negative integer")
                    })?;
                    if i == 0 && nijk != u32::from(j == k) {
                        return Err(format!("the vacuum is not the unit at ({j}, {k})"));
                    }
                    dim += u64::from(nijk) * u64::from(self.anyons[k].dim);
                }
                if dim != u64::from(self.anyons[i].dim) * u64::from(self.anyons[j].dim) {
                    return Err(format!("dimensions are not multiplicative at ({i}, {j})"));
                }
            }
        }
        Ok(())
    }
}
