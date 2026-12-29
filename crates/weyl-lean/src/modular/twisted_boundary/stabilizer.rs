use super::Emit;
use super::{Fact, ModularClaim, packed};
use std::fmt::Write;
use weyl_topo::lift::{Conflict, refusal};
use weyl_topo::twisted_double::TwistedCharacters;
/// Called after the lift search. A permutation without a complete set of refusals
/// stays open, and so does one that moves a pure charge to an object with flux.
pub(super) fn append<P: Emit>(
    d: &TwistedCharacters,
    table: &P,
    claims: &[&ModularClaim],
    source: &mut String,
    names: &mut Vec<String>,
    facts: &mut crate::modular::Obligations,
) {
    let rank = d.n_anyons();
    let size = d.group.order;
    let mut imported = false;
    for (claim_idx, claim) in claims.iter().enumerate() {
        let (ModularClaim::Symmetry(p) | ModularClaim::NotSymmetry(p)) = claim else {
            continue;
        };
        if facts.contains(&(claim_idx, Fact::Lift)) {
            continue;
        }
        let Some(w) = facts.witness_from_search(claim_idx, refusal(d, table, p)) else {
            continue;
        };
        let (gens, word, refusals) = (w.generators, w.words, w.conflicts);
        if !imported {
            imported = true;
            source.insert_str(0, P::STABILIZER);
            writeln!(
                source,
                r#"def generators : List Label := ({gens:?} : List Nat).map fun g => ⟨Fin.ofNat {size} g⟩
def word (g : Label) : List Nat := (#{word:?} : Array (List Nat))[g.id.val]!
theorem spells : ∀ g, MonomialData.spell generators (word g) = g := by decide +kernel"#
            )
            .unwrap();
        }
        let excluded = format!("{}.excluded", P::KIND);
        let rows: Vec<_> = refusals
            .iter()
            .map(|c| match *c {
                Conflict::Product(x, y) => [0, x as usize, y as usize, 0, 0],
                Conflict::Collision(x, y) => [1, x as usize, y as usize, 0, 0],
                Conflict::Flux { simple, flux } => [2, simple, flux as usize, 0, 0],
                Conflict::Trace {
                    first,
                    second,
                    flux,
                    element,
                    ..
                } => [3, first, second, flux as usize, element as usize],
            })
            .collect();
        let inverses = refusals
            .iter()
            .map(|c| match c {
                Conflict::Trace { inverse, .. } => crate::ribbon::value(inverse),
                _ => "[]".into(),
            })
            .collect::<Vec<_>>()
            .join(",");
        let column = |k: usize| packed(&rows.iter().map(|r| r[k]).collect::<Vec<_>>());
        writeln!(
            source,
            r#"
namespace Refused{claim_idx}
def image (i : I) := (#{p:?} : Array I)[i.val]!
def kind := {}
def one := {}
def two := {}
def three := {}
def four := {}
def inverses : Array Value := #[{inverses}]
def reason (l : List Label) : MonomialData.Refusal Label I :=
  let at' := l.foldl (fun a g => a * {size} + g.id.val) 0
  let element (k : Nat) : Label := ⟨Fin.ofNat {size} k⟩
  match kind at' with
  | 0 => .product (element (one at')) (element (two at'))
  | 1 => .collision (element (one at')) (element (two at'))
  | 2 => .flux (Fin.ofNat {rank} (one at')) (element (two at'))
  | _ => .phase (Fin.ofNat {rank} (one at')) (Fin.ofNat {rank} (two at'))
      (element (three at')) (element (four at')) inverses[at']!
theorem excluded (F : TwistedDouble w ⥤ TwistedDouble w) [F.IsEquivalence] [F.Braided]
    [F.Additive] [Functor.Linear ℂ F] : ¬ WeylLib.Topo.Symmetry.Acts X F image :=
  {excluded} valid primitive relation pos realized.complete image (by decide +kernel)
    generators word spells reason (by decide +kernel) F
#print axioms excluded
end Refused{claim_idx}"#,
            column(0),
            column(1),
            column(2),
            column(3),
            column(4)
        )
        .unwrap();
        names.push(format!("Refused{claim_idx}.excluded"));
        facts.certify(
            source,
            claim_idx,
            Fact::Restriction,
            format!("Refused{claim_idx}.excluded"),
            crate::modular::Context::Stabilizer,
        );
    }
}
