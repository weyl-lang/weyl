use super::Emit;
use super::gauge::root;
use super::{Fact, ModularCategory, ModularClaim, packed};
use std::fmt::Write;
use weyl_topo::lift::{BimoduleWitness, Search, dualities};
use weyl_topo::twisted_double::TwistedCharacters;
fn write<P: Emit>(
    w: BimoduleWitness<P>,
    d: &TwistedCharacters,
    p: &[usize],
    claim: usize,
    source: &mut String,
) {
    let super::DualEncoding {
        entries,
        lookup,
        args,
        constructor,
        action_checks,
    } = P::duality(w.action, d.n, w.modulus, p.len());
    let kind = P::KIND;
    let extra = P::EXTRA;
    let mut base = String::new();
    super::super::double_trace::group_label(&mut base, &w.base);
    let base = base.replace("local instance", "instance");
    writeln!(
        source,
        r#"
namespace Duality{claim}
namespace Base
{base}end Base
def pTable := {}
def qTable := {}
def leftTable := {}
def middleTable := {}
def rightTable := {}
{entries}
def image (i : I) := (#{p:?} : Array I)[i.val]!
def table : data.Duality Base.Label {constructor} where
  p := MonoidHom.mk' (fun g => ⟨Fin.ofNat {k} (pTable g.id.val)⟩) (by decide +kernel)
  q := MonoidHom.mk' (fun g => ⟨Fin.ofNat {k} (qTable g.id.val)⟩) (by decide +kernel)
  L a b k := leftTable ((a.id.val * {size} + b.id.val) * {k} + k.id.val)
  M a k b := middleTable ((a.id.val * {k} + k.id.val) * {size} + b.id.val)
  R k a b := rightTable ((k.id.val * {size} + a.id.val) * {size} + b.id.val)
  image := image
  φ i k a b := {lookup}
theorem coherent : table.Coherent := by
  constructor <;> decide +kernel
{action_checks}
{root}
def lift := {kind}.Duality.bimodule valid primitive {args} coherent
theorem braidedLift : Nonempty lift.functor.Braided ∧ lift.functor.IsEquivalence ∧
    lift.functor.Linear ℂ := lift.braidedLift
theorem onSimples (i : I) : Nonempty (lift.functor.obj (X i) ≅ X (image i)) :=
  {kind}.Duality.onSimples valid primitive {extra} {args} coherent i (acts i)
#print axioms braidedLift
#print axioms onSimples"#,
        packed(&w.p),
        packed(&w.q),
        packed(&w.left),
        packed(&w.middle),
        packed(&w.right),
        k = w.base.order,
        size = d.group.order,
        root = root(d.n, w.modulus / u64::from(d.n)),
    )
    .unwrap();
}
/// The orbit of the electric boundary vector under a permutation, if it contains every
/// listed boundary.
fn orbit(category: &ModularCategory, electric: &[u32], p: &[usize]) -> Option<Vec<Vec<u32>>> {
    let mut out = vec![electric.to_vec()];
    loop {
        let mut next = vec![0; p.len()];
        for (&j, &v) in p.iter().zip(&out[out.len() - 1]) {
            next[j] = v;
        }
        if next == electric {
            break;
        }
        out.push(next);
    }
    category
        .lagrangians
        .iter()
        .all(|a| out.contains(&a.multiplicities))
        .then_some(out)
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
    let rank = d.n_anyons();
    let electric: Vec<u32> = d
        .anyons
        .iter()
        .map(|a| if a.class == 0 { a.dim } else { 0 })
        .collect();
    let open: Vec<(usize, &Vec<usize>)> = claims
        .iter()
        .enumerate()
        .filter_map(|(i, claim)| match claim {
            ModularClaim::Symmetry(p) => Some((i, p)),
            _ => None,
        })
        .filter(|(i, p)| {
            super::is_permutation(p, rank)
                && !p.iter().copied().eq(0..rank)
                && !facts.contains(&(*i, Fact::Lift))
                && !facts.contains(&(*i, Fact::Restriction))
        })
        .collect();
    if open.is_empty() {
        return Ok(());
    }
    let requests: Vec<_> = open.iter().map(|(_, p)| p.as_slice()).collect();
    let results = dualities(d, table, &requests)?;
    let extra = P::EXTRA;
    if results.iter().any(|r| matches!(r, Search::Found(_))) {
        source.insert_str(0, P::DUALITY);
    }
    for ((i, p), result) in open.into_iter().zip(results) {
        let Some(w) = facts.witness_from_search(i, result) else {
            continue;
        };
        write(w, d, p, i, source);
        names.push(format!("Duality{i}.braidedLift"));
        names.push(format!("Duality{i}.onSimples"));
        facts.lift(source, i, crate::modular::Action::Duality);
        if let Some(vectors) = orbit(category, &electric, p) {
            // Position 0 is the electric boundary. The image of a listed boundary that is not
            // listed itself is part of the orbit and gets its algebra from the same theorem.
            let count = vectors.len();
            let targets: Vec<_> = (0..count).map(|k| (k + 1) % count).collect();
            let total = category.lagrangians.len();
            let requested: Vec<_> = category
                .lagrangians
                .iter()
                .map(|a| &a.multiplicities)
                .collect();
            let listed: Vec<_> = category
                .lagrangians
                .iter()
                .map(|a| vectors.iter().position(|v| *v == a.multiplicities).unwrap())
                .collect();
            writeln!(
                source,
                r#"def electricMult (j : I) := (#{electric:?} : Array Nat)[j.val]!
def boundaryMult (b : Fin {count}) (j : I) := ((#{vectors:?} : Array (List Nat))[b.val]!)[j.val]!
def target (b : Fin {count}) := (#{targets:?} : Array (Fin {count}))[b.val]!
def listedPosition (a : Fin {total}) := (#{listed:?} : Array (Fin {count}))[a.val]!
def listedMult (a : Fin {total}) (j : I) := ((#{requested:?} : Array (List Nat))[a.val]!)[j.val]!
theorem listed : ∀ a j, boundaryMult (listedPosition a) j = listedMult a j := by decide +kernel
theorem transport : ∃ A : Fin {count} → WeylLib.Topo.LagrangianAlgebra (TwistedDouble w),
    (∀ b i, Module.finrank ℂ (X i ⟶ (A b).X) = boundaryMult b i) ∧
    ∀ b, Nonempty (lift.functor.mapMon.obj (Mon.mk (A b).X) ≅ Mon.mk (A (target b)).X) :=
  Electric.boundaries lift.functor X image onSimples realized.complete electricMult
    (valid.electric primitive{extra} electricMult (by decide +kernel)) boundaryMult target Fin.val {count}
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
#print axioms listed
#print axioms transport"#
            )
            .unwrap();
            names.push(format!("Duality{i}.listed"));
            names.push(format!("Duality{i}.transport"));
            facts.certify(
                source,
                i,
                Fact::Transport,
                format!("Duality{i}.transport"),
                crate::modular::Context::Orbit(count),
            );
        }
        writeln!(source, "end Duality{i}").unwrap();
    }
    Ok(())
}
