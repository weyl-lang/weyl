//! Restrict the associator along the flux of the support. A primitive
//! determines multiplication up to a two-cocycle. Search H² for the class
//! whose commutator cancels the actual braiding on the supported objects.
use super::{VerifiedLagrangian, boundary_tables};
use std::fmt::Write;
use weyl_group::FinGroup;
use weyl_topo::{SecondCohomology, trivializes_on_subgroup, twisted_double::TwistedCharacters};

pub(super) struct Witness {
    pub(super) group: FinGroup,
    pub(super) labels: Vec<usize>,
    pub(super) phases: Vec<u32>,
}

impl Witness {
    pub(super) fn find(
        d: &TwistedCharacters,
        a: &VerifiedLagrangian,
        products: &[usize],
        fluxes: &[u32],
        characters: &[usize],
    ) -> Result<Option<Self>, String> {
        let size = d.group.order as usize;
        let rank = d.anyons.len();
        let labels: Vec<_> = a
            .multiplicities
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (v != 0).then_some(i))
            .collect();
        if labels.len() != size || !a.boundary.branching_complete || labels.first() != Some(&0) {
            return Ok(None);
        }
        let mut table = Vec::with_capacity(size);
        for &i in &labels {
            let mut row = Vec::with_capacity(size);
            for &j in &labels {
                let Ok(k) = labels.binary_search(&products[i * rank + j]) else {
                    return Ok(None);
                };
                row.push(k as u32);
            }
            table.push(row);
        }
        let Some(group) = FinGroup::from_table("support", &table) else {
            return Ok(None);
        };
        let flux: Vec<_> = labels.iter().map(|&i| fluxes[i]).collect();
        let omega = d.omega.pullback(&group, &d.group, &flux)?;
        let Some(primitive) =
            trivializes_on_subgroup(&omega, &group, &(0..group.order).collect::<Vec<_>>())?
        else {
            return Ok(None);
        };
        let h2 = SecondCohomology::compute(&group)?;
        let n = d.n;
        for class in h2.classes() {
            let alpha = h2.cocycle(&class);
            if !n.is_multiple_of(primitive.den) || !n.is_multiple_of(alpha.den) {
                continue;
            }
            let phases: Vec<_> = alpha
                .values
                .iter()
                .zip(&primitive.values)
                .map(|(&u, &v)| {
                    (i64::from(u * (n / alpha.den)) - i64::from(v * (n / primitive.den)))
                        .rem_euclid(i64::from(n)) as u32
                })
                .collect();
            if (0..size).all(|i| {
                (0..size).all(|j| {
                    let r = characters[labels[i] * size + flux[j] as usize];
                    (r + phases[j * size + i] as usize) % n as usize
                        == phases[i * size + j] as usize
                })
            }) {
                return Ok(Some(Self {
                    group,
                    labels,
                    phases,
                }));
            }
        }
        Ok(None)
    }

    pub(super) fn write(
        &self,
        source: &mut String,
        i: usize,
        n: u32,
        a: &VerifiedLagrangian,
    ) -> Result<(), String> {
        let size = self.group.order as usize;
        let (branches, rules) = boundary_tables(a, size)?;
        let image: Vec<_> = a
            .boundary
            .branching
            .iter()
            .map(|row| {
                row.iter()
                    .position(|x| *x == 1)
                    .ok_or("missing support coset")
            })
            .collect::<Result<_, _>>()?;
        let reps: Vec<_> = (0..size)
            .map(|x| {
                image
                    .iter()
                    .position(|j| *j == x)
                    .ok_or("missing support representative")
            })
            .collect::<Result<_, _>>()?;
        writeln!(source, "theorem bulkCard{i} : Fintype.card Label = {size} := by rw [← Fintype.card_congr labelEquiv, Fintype.card_fin]\nnamespace Subgroup{i}").unwrap();
        super::super::double_trace::group_label(source, &self.group);
        writeln!(source,r#"abbrev B := Fin {size}
def support : PointedData.SubgroupData I Label where
  label k := (#{:?} : Array I)[k.id.val]!
  m k l := (#{:?} : Array Nat)[k.id.val * {size} + l.id.val]!
theorem ok : support.Valid data {n} := by constructor <;> decide +kernel
def algebra := ok.algebra valid primitive (by decide +kernel) (by
  rw [← Fintype.card_congr labelEquiv, Fintype.card_fin, bulkCard{i}])
def mult (j : I) := (#{:?} : Array Nat)[j.val]!
theorem multiplicity : ∀ j, Module.finrank ℂ (X j ⟶ algebra.X) = mult j := by
  have m : ∀ j, Fintype.card {{k // j = support.label k}} = mult j := by decide +kernel
  exact fun j => (ok.multiplicity valid primitive j).trans (m j)
def column (j : I) := (#{image:?} : Array B)[j.val]!
def rep (x : B) := (#{reps:?} : Array I)[x.val]!
def branch (j : I) (x : B) := (#{branches:?} : Array Nat)[j.val * {size} + x.val]!
def rules (x y u : B) := (#{rules:?} : Array Nat)[(x.val * {size} + y.val) * {size} + u.val]!
theorem columns : support.Columns data column rep branch rules := by constructor <;> decide +kernel
theorem modules : PointedData.SubgroupData.Boundary algebra.toCondensableAlgebra X rep branch rules :=
  ok.boundary valid primitive (by decide +kernel) (by
    rw [← Fintype.card_congr labelEquiv, Fintype.card_fin, bulkCard{i}]) realized columns
abbrev groupLabel : Group Label := inferInstance
abbrev fintypeLabel : Fintype Label := inferInstance
end Subgroup{i}
#print axioms Subgroup{i}.multiplicity
#print axioms Subgroup{i}.modules"#,self.labels,self.phases,a.multiplicities).unwrap();
        Ok(())
    }
}
