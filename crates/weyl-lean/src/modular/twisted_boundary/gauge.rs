use super::Emit;
use super::{Fact, ModularCategory, ModularClaim, packed};
use std::fmt::Write;
use weyl_topo::{lift::GaugeSearch, twisted_double::TwistedCharacters};
fn is_electric_lagrangian(d: &TwistedCharacters, mults: &[u32]) -> bool {
    mults.len() == d.anyons.len()
        && mults
            .iter()
            .zip(&d.anyons)
            .all(|(&v, a)| v == if a.class == 0 { a.dim } else { 0 })
}

/// A primitive root `y` of order `n · step` with `y ^ step = zeta`.
pub(super) fn root(n: u32, step: u64) -> String {
    if step == 1 {
        format!(
            r#"abbrev y := zeta
theorem prim : IsPrimitiveRoot (y : ℂ) ({n} * 1) := by simpa using primitive
theorem extension : y ^ 1 = zeta := pow_one zeta"#
        )
    } else {
        format!(
            r#"def y := Units.mk0 (Complex.exp (2 * Real.pi * Complex.I / (↑({n} * {step} : ℕ) : ℂ))) (Complex.exp_ne_zero _)
theorem prim : IsPrimitiveRoot (y : ℂ) ({n} * {step}) := Complex.isPrimitiveRoot_exp _ (by decide)
theorem extension : y ^ {step} = zeta := by
  apply Units.ext
  rw [Units.val_pow_eq_pow_val]
  change Complex.exp (2 * Real.pi * Complex.I / (↑({n} * {step} : ℕ) : ℂ)) ^ {step} =
    Complex.exp (2 * Real.pi * Complex.I / ({n} : ℂ))
  rw [← Complex.exp_nat_mul]
  congr 1
  push_cast
  field_simp"#
        )
    }
}

pub(super) fn append<P: Emit>(
    d: &TwistedCharacters,
    category: &ModularCategory,
    table: &P,
    claims: &[&ModularClaim],
    source: &mut String,
    names: &mut Vec<String>,
    facts: &mut crate::modular::Obligations,
) -> Result<(), String> {
    let rank = category.dims.len();
    let requests = claims
        .iter()
        .enumerate()
        .filter_map(|(i, claim)| match claim {
            ModularClaim::Symmetry(p)
                if super::is_permutation(p, rank) && !p.iter().copied().eq(0..rank) =>
            {
                Some((i, p))
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    if requests.is_empty() {
        return Ok(());
    }
    let search = GaugeSearch::new(d)?;
    let size = d.group.order;
    let electric_only = category.lagrangians.len() == 1
        && is_electric_lagrangian(d, &category.lagrangians[0].multiplicities);
    let mut imported = false;

    for (claim_idx, p) in requests {
        let Some(w) = facts.witness_from_search(claim_idx, search.find(table, p)?) else {
            continue;
        };
        if !imported {
            source.insert_str(0, P::GAUGE);
            let extra = P::EXTRA;
            imported = true;
            if electric_only {
                // The transported algebra is the listed boundary: same multiplicities.
                writeln!(
                    source,
                    r#"def listedMult (j : I) := (#{:?} : Array Nat)[j.val]!
theorem listedElectric :
    ∀ j, Module.finrank ℂ (X j ⟶ (Electric.algebra w).X) = listedMult j :=
  valid.electric primitive{extra} listedMult (by decide +kernel)
#print axioms listedElectric"#,
                    category.lagrangians[0].multiplicities
                )
                .unwrap();
                names.push("listedElectric".into());
            }
        }
        let is_id = w.e.iter().enumerate().all(|(i, &x)| x as usize == i);
        let aut_def = if is_id {
            "def aut : Label ≃* Label := MulEquiv.refl Label".to_string()
        } else {
            let mut inv = vec![0u32; size as usize];
            for (i, &img) in w.e.iter().enumerate() {
                inv[img as usize] = i as u32;
            }
            format!(
                r#"def autFwd := {}
def autInv := {}
def aut : Label ≃* Label where
  toFun x := ⟨Fin.ofNat {size} (autFwd x.id.val)⟩
  invFun x := ⟨Fin.ofNat {size} (autInv x.id.val)⟩
  left_inv := by unfold Function.LeftInverse; decide +kernel
  right_inv := by unfold Function.RightInverse Function.LeftInverse; decide +kernel
  map_mul' := by decide +kernel"#,
                packed(&w.e),
                packed(&inv)
            )
        };
        let step = w.step;
        writeln!(
            source,
            r#"
namespace Exchange{claim_idx}
{aut_def}
def etaTable := {}
def image (i : I) := (#{p:?} : Array I)[i.val]!"#,
            packed(&w.eta)
        )
        .unwrap();
        let proof = P::gauge(source, d, step, w.action);
        writeln!(
            source,
            r#"theorem braidedLift :
    Nonempty auto.centerFunctor.Braided ∧ auto.centerFunctor.IsEquivalence ∧
      auto.centerFunctor.Linear ℂ :=
  auto.braidedLift
theorem onSimples (i : I) : Nonempty (auto.centerFunctor.obj (X i) ≅ X (image i)) :=
  {proof}
#print axioms braidedLift
#print axioms onSimples"#,
        )
        .unwrap();
        names.push(format!("Exchange{claim_idx}.braidedLift"));
        names.push(format!("Exchange{claim_idx}.onSimples"));
        facts.lift(source, claim_idx, crate::modular::Action::Gauge);
        if electric_only {
            writeln!(
                source,
                r#"theorem transport0 :
    Nonempty (auto.centerFunctor.mapMon.obj (Mon.mk (Electric.algebra w).X) ≅
      Mon.mk (Electric.algebra w).X) :=
  ⟨auto.electricIso⟩
#print axioms transport0"#
            )
            .unwrap();
            names.push(format!("Exchange{claim_idx}.transport0"));
            facts.certify(
                source,
                claim_idx,
                Fact::Transport,
                format!("Exchange{claim_idx}.transport0"),
                crate::modular::Context::Boundary(crate::modular::Action::Gauge, 0, 0),
            );
        }
        writeln!(source, "end Exchange{claim_idx}").unwrap();
    }
    Ok(())
}
