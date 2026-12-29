//! Construct an ordered tensorator from the associator and the braiding.
//! Lean compares the entries with the actual charge realization.
use super::super::{
    double_lift::boundary_index,
    phase::{Coordinates, Phases, Product, integrate},
};
use super::{ModularCategory, ModularClaim, subgroup::Witness};
use std::fmt::Write;
use weyl_topo::twisted_double::TwistedCharacters;

pub(super) struct Chart<'a> {
    pub d: &'a TwistedCharacters,
    pub category: &'a ModularCategory,
    pub flux: &'a [u32],
    pub characters: &'a [usize],
    pub products: &'a [usize],
}

struct Tensorator {
    step: u64,
    table: Phases,
}

impl Chart<'_> {
    fn tensorator(&self, prod: &Product, coords: &Coordinates, p: &[usize]) -> Tensorator {
        let d = self.d;
        let size = d.group.order as usize;
        // A pointed double has size² labels fitting in one usize. The extra
        // factor of size permits all roots needed on a boundary subgroup.
        let step = u64::from(d.group.order);
        let m = u64::from(d.n) * step;
        let r =
            |a: usize, b: usize| step * self.characters[a * size + self.flux[b] as usize] as u64;
        let phase = |a: usize, b: usize, c: usize| {
            let i = (self.flux[a] as usize * size + self.flux[b] as usize) * size
                + self.flux[c] as usize;
            u64::from(d.omega.values[i] % d.omega.den) * (m / u64::from(d.omega.den))
        };
        let table = coords.tensorator(
            prod,
            m,
            |a, b| (r(p[a], p[b]) + m - r(a, b)) % m,
            |a, b, c| (phase(a, b, c) + m - phase(p[a], p[b], p[c])) % m,
        );
        Tensorator { step, table }
    }

    pub(super) fn append(
        &self,
        claims: &[&ModularClaim],
        source: &mut String,
        names: &mut Vec<String>,
        facts: &mut crate::modular::Obligations,
    ) -> Result<(), String> {
        let rank = self.category.dims.len();
        let requests = claims
            .iter()
            .enumerate()
            .filter_map(|(i, claim)| match claim {
                ModularClaim::Symmetry(p)
                    if p.len() == rank
                        && p.iter().all(|&j| j < rank)
                        && !p.iter().copied().eq(0..rank) =>
                {
                    Some((i, p))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        if requests.is_empty() {
            return Ok(());
        }
        let prod: Product = self
            .products
            .chunks_exact(rank)
            .map(<[_]>::to_vec)
            .collect();
        let coords = Coordinates::new(&prod).ok_or("invalid pointed fusion group")?;
        let inverse = prod
            .iter()
            .map(|r| r.iter().position(|&i| i == 0))
            .collect::<Option<Vec<_>>>()
            .ok_or("simple label without dual")?;
        source.insert_str(0, "import WeylLib.TwistedLiftCertificate\n");
        let Coordinates { generators, words } = &coords;
        let m = generators.len() - 1;
        writeln!(
            source,
            r#"
namespace Joint
abbrev Charges := PointedData.Joint I
def inv (i : I) := (#{:?} : Array I)[i.val]!
scoped instance : Group Charges := valid.labelGroup primitive 0 inv (by decide +kernel) (by decide +kernel)
def chart : data.Index Charges where
  id := PointedData.jointEquiv.symm
  unit := by decide +kernel
  trivial := by decide +kernel
  product _ _ := rfl
  comm a b := congrArg PointedData.Joint.mk (valid.product_comm primitive a.id b.id)
def generator (i : Fin ({m}+1)) := (#{generators:?} : Array I)[i.val]!
def word (i : I) := (#{words:?} : Array (List (Fin ({m}+1))))[i.val]!
theorem cover : ∀ x, (word x).foldl (fun a i => data.product a (generator i)) (generator 0) = x :=
  by decide +kernel
end Joint
open scoped Joint
"#,
            inverse
        )
        .unwrap();
        let n = self.d.n;
        let mut boundaries = Vec::new();
        for (j, a) in self.category.lagrangians.iter().enumerate() {
            let Some(w) = Witness::find(self.d, a, self.products, self.flux, self.characters)?
            else {
                break;
            };
            let id = boundary_index(self.category, claims, j);
            boundaries.push((id, w));
        }
        let complete =
            !boundaries.is_empty() && boundaries.len() == self.category.lagrangians.len();
        if complete {
            source.insert_str(0, "import WeylLib.TwistedLiftElectric\n");
            if !source.contains("import WeylLib.TwistedSubgroupModules") {
                source.insert_str(0, "import WeylLib.TwistedSubgroupModules\n");
            }
            for ((id, w), a) in boundaries.iter().zip(&self.category.lagrangians) {
                let name = format!("Subgroup{id}.multiplicity");
                if !names.contains(&name) {
                    w.write(source, *id, n, a)?;
                    names.extend([name, format!("Subgroup{id}.modules")]);
                }
                writeln!(
                    source,
                    "attribute [local instance] Subgroup{id}.groupLabel Subgroup{id}.fintypeLabel"
                )
                .unwrap();
                if w.labels.iter().all(|&i| self.flux[i] == 0) {
                    // The electric boundary claims use functions on the group,
                    // whereas the lifted map acts in the basis of characters.
                    writeln!(
                        source,
                        r#"
abbrev presented{id} := (Electric.algebra w).toMon
def identify{id} : Subgroup{id}.algebra.toMon ≅ presented{id} :=
  Subgroup{id}.ok.electricIso valid primitive
    (by decide +kernel) (by unfold Function.Injective; decide +kernel)
    (by rw [← Fintype.card_congr Subgroup{id}.labelEquiv,Fintype.card_fin,bulkCard{id}])
    (by decide +kernel)
#print axioms identify{id}"#
                    )
                    .unwrap();
                    names.push(format!("identify{id}"));
                } else {
                    writeln!(
                        source,
                        r#"
abbrev presented{id} := Subgroup{id}.algebra.toMon
def identify{id} : Subgroup{id}.algebra.toMon ≅ presented{id} := Iso.refl _"#
                    )
                    .unwrap();
                }
            }
        }
        for (i, p) in requests {
            let t = self.tensorator(&prod, &coords, p);
            let step = t.step;
            let table = super::packed(&t.table.concat());
            writeln!(source,r#"
namespace Exchange{i}
def image (i : I) := (#{p:?} : Array I)[i.val]!
def entries := {table}
def J (a b : I) := entries (a.val * {rank} + b.val)
theorem coherent : data.Tensorator image J {n} {step} (Joint.chart.id 1) :=
  PointedData.Tensorator.generated valid primitive (Joint.chart.id 1) image J {step}
    Joint.generator Joint.word Joint.cover (by unfold Function.Injective; decide +kernel)
    (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (by unfold PointedData.Tensorator.At; decide +kernel) (by decide +kernel)
def y := Units.mk0 (Complex.exp (2 * Real.pi * Complex.I / (↑({n}*{step}:ℕ):ℂ))) (Complex.exp_ne_zero _)
theorem prim : IsPrimitiveRoot (y:ℂ) ({n}*{step}) := Complex.isPrimitiveRoot_exp _ (by decide)
theorem extension : y ^ {step} = zeta := by
  apply Units.ext
  rw [Units.val_pow_eq_pow_val]
  exact PointedData.extend {n} {step} (by decide) (by decide)
def lift := coherent.lift Joint.chart valid primitive realized prim extension
def braidedLift := lift.braidedLift
theorem onSimples (i : I) : Nonempty (lift.central.obj (X i) ≅ X (image i)) :=
  coherent.onSimples Joint.chart valid primitive realized prim extension i
#print axioms braidedLift
#print axioms onSimples
end Exchange{i}"#).unwrap();
            names.push(format!("Exchange{i}.braidedLift"));
            names.push(format!("Exchange{i}.onSimples"));
            facts.lift(source, i, crate::modular::Action::Pointed);
            if complete {
                let mut proved = 0;
                for (k, j) in self.category.boundary_action(p).into_iter().enumerate() {
                    let Some(target) = boundaries.get(j) else {
                        break;
                    };
                    let scope = format!("Exchange{i}.Transport{k}");
                    if t.transport(source, &scope, p, &boundaries[k], target, n)
                        .is_none()
                    {
                        break;
                    }
                    names.push(format!("{scope}.transport"));
                    proved += 1;
                }
                if proved == boundaries.len() {
                    facts.exchange(
                        source,
                        i,
                        crate::modular::Action::Pointed,
                        self.category
                            .boundary_action(p)
                            .into_iter()
                            .enumerate()
                            .map(|(k, j)| (boundaries[k].0, boundaries[j].0)),
                    );
                }
            }
        }
        Ok(())
    }
}

impl Tensorator {
    fn transport(
        &self,
        source: &mut String,
        scope: &str,
        p: &[usize],
        (a, src): &(usize, Witness),
        (b, dst): &(usize, Witness),
        n: u32,
    ) -> Option<()> {
        let order = src.labels.len();
        let modulus = u64::from(n) * self.step;
        let mut f = Vec::with_capacity(order);
        let mut inv = vec![0; order];
        for (i, &x) in src.labels.iter().enumerate() {
            let j = dst.labels.binary_search(&p[x]).ok()?;
            f.push(j);
            inv[j] = i;
        }
        let prod = src
            .group
            .mul
            .chunks_exact(order)
            .map(|r| r.iter().map(|&x| x as usize).collect())
            .collect();
        let s = integrate(&prod, modulus, |i, j| {
            (self.table[src.labels[i]][src.labels[j]]
                + self.step * u64::from(src.phases[i * order + j])
                + modulus
                - self.step * u64::from(dst.phases[f[i] * order + f[j]]))
                % modulus
        })?;
        writeln!(source,r#"
namespace {scope}
def perm : Subgroup{a}.Label ≃* Subgroup{b}.Label where
  toFun x := ⟨(#{f:?} : Array (Fin {order}))[x.id.val]!⟩
  invFun x := ⟨(#{inv:?} : Array (Fin {order}))[x.id.val]!⟩
  left_inv := by unfold Function.LeftInverse; decide +kernel
  right_inv := by unfold Function.RightInverse Function.LeftInverse; decide +kernel
  map_mul' := by decide +kernel
def scale (x : Subgroup{a}.Label) := (#{s:?} : Array ℕ)[x.id.val]!
theorem transport : letI := lift.centralBraided
    Nonempty (lift.central.mapMon.obj presented{a} ≅ presented{b}) := by
  letI := lift.centralBraided
  obtain ⟨f⟩ := coherent.transport Joint.chart valid primitive realized Subgroup{a}.ok Subgroup{b}.ok
    prim extension perm scale (by decide +kernel) (by decide +kernel) (by decide +kernel)
  exact ⟨lift.central.mapMon.mapIso identify{a}.symm ≪≫ f ≪≫ identify{b}⟩
#print axioms transport
end {scope}"#).unwrap();
        Some(())
    }
}
