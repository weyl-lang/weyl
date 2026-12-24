//! Modular data and Verlinde coefficients.
use crate::double::DoubleAnyon;
use num_traits::ToPrimitive;
use weyl_num::{Cyclotomic, Rational};
pub struct ModularData<'a> {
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

    pub(crate) fn multiplicities<'a>(
        &self,
        g: &weyl_group::FinGroup,
        subgroup: &[u32],
        cocycle: &crate::Cocycle,
        centralizer: impl Fn(usize) -> (u32, &'a [u32]),
        character: impl Fn(&DoubleAnyon, u32) -> Cyclotomic,
    ) -> Result<Vec<u32>, String> {
        if !g.is_subgroup(subgroup) {
            return Err("the given subset is not a valid sorted subgroup".to_string());
        }
        let sub_group = g.subgroup(subgroup);
        if !cocycle.is_cocycle(&sub_group) {
            return Err("the cocycle is not valid on this subgroup".to_string());
        }
        let local = |x: u32| subgroup.binary_search(&x).ok().map(|i| i as u32);
        let cosets = g.left_cosets(subgroup);
        let mut out = Vec::with_capacity(self.n_anyons());
        for anyon in self.anyons {
            let (a, elements) = centralizer(anyon.class);
            let mut sum = Cyclotomic::zero(self.n);
            for &zeta in elements {
                let mut fixed = Cyclotomic::zero(self.n);
                for &x in &cosets {
                    let x_inv = g.inverse(x);
                    let (Some(h), Some(k)) = (
                        local(g.conjugate(a, x_inv)),
                        local(g.conjugate(zeta, x_inv)),
                    ) else {
                        continue;
                    };
                    let phase = Cyclotomic::root_of_unity(
                        self.n,
                        i64::from(cocycle.commutator_phase(h, k)),
                        cocycle.den,
                    )
                    .ok_or_else(|| {
                        format!(
                            "the cocycle takes a value outside Q(ζ_{}) on a commuting pair",
                            self.n
                        )
                    })?;
                    fixed = &fixed + &phase;
                }
                sum = &sum + &(&character(anyon, zeta).conj() * &fixed);
            }
            let value = sum
                .scale(&Rational::new_i64(1, elements.len() as i64).expect("not empty"))
                .as_rational()
                .filter(|v| v.is_integer() && *v >= Rational::zero())
                .ok_or_else(|| "a multiplicity is not a non-negative integer".to_string())?;
            out.push(value.numer().to_u32().ok_or("multiplicity exceeds u32")?);
        }
        Ok(out)
    }
}
