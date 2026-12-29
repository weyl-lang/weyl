//! Discover actual changes of presentation of an untwisted double. An S,T
//! permutation alone supplies neither a tensorator nor an algebra isomorphism.
mod abelian;
mod partial;
mod transport;
use super::{ModularCategory, ModularClaim, Witnesses};
use partial::Splitting;
use std::collections::{BTreeSet, VecDeque};
use std::fmt::Write;
use weyl_group::FinGroup;
use weyl_topo::{Cocycle, RibbonElement, condensation::ModularOrigin, double::DoubleCharacters};

/// Refer to the existing subgroup proof if the boundary is also a claim.
pub(super) fn boundary_index(c: &ModularCategory, claims: &[&ModularClaim], i: usize) -> usize {
    claims
        .iter()
        .position(
            |x| matches!(x, ModularClaim::Lagrangian(a) if a.same_boundary(&c.lagrangians[i])),
        )
        .unwrap_or(claims.len() + i)
}

/// Visit the automorphisms of the input group whose every pair of assigned elements
/// satisfies `matches`, until `visit` returns `true`. Each partial map forces all products
/// in its domain, which prevents factorial enumeration.
fn automorphisms(
    g: &FinGroup,
    matches: &impl Fn(u32, u32, u32, u32) -> bool,
    f: Vec<u32>,
    visit: &mut impl FnMut(Vec<u32>) -> bool,
) -> bool {
    let Some(a) = (0..g.order).find(|&x| f[x as usize] == g.order) else {
        return visit(f);
    };
    'image: for b in 1..g.order {
        if f.contains(&b) || g.element_order(a) != g.element_order(b) {
            continue;
        }
        let mut next = f.clone();
        let mut todo = vec![(a, b)];
        while let Some((x, y)) = todo.pop() {
            if next[x as usize] == y {
                continue;
            }
            if next[x as usize] != g.order || next.contains(&y) {
                continue 'image;
            }
            next[x as usize] = y;
            for (t, &u) in next.iter().enumerate().filter(|(_, u)| **u != g.order) {
                let t = t as u32;
                if !matches(x, y, t, u) || !matches(t, u, x, y) {
                    continue 'image;
                }
                todo.push((g.multiply(x, t), g.multiply(y, u)));
                todo.push((g.multiply(t, x), g.multiply(u, y)));
            }
        }
        if automorphisms(g, matches, next, visit) {
            return true;
        }
    }
    false
}

/// The partial map that fixes the identity only.
fn unassigned(g: &FinGroup) -> Vec<u32> {
    let mut image = vec![g.order; g.order as usize];
    image[0] = 0;
    image
}

/// An automorphism of the input group that induces the permutation `p`.
fn relabel(g: &FinGroup, rows: &[RibbonElement], p: &[usize]) -> Option<Vec<u32>> {
    let matches = |a: u32, b: u32, x: u32, y: u32| {
        p.iter()
            .enumerate()
            .all(|(i, &j)| rows[i].coefficient(x, a) == rows[j].coefficient(y, b))
    };
    let mut found = None;
    automorphisms(g, &matches, unassigned(g), &mut |f| {
        found = Some(f);
        true
    });
    found
}

/// The most group automorphisms read off as generators of the word search.
const MAX_AUTOMORPHISMS: usize = 1024;
/// The most permutations of simple objects the word search reaches.
const MAX_WORD_IMAGES: usize = 4096;

/// One automorphism for every nontrivial permutation of the simple objects that group
/// automorphisms induce, among the first [`MAX_AUTOMORPHISMS`].
fn relabellings(d: &DoubleCharacters, rows: &[RibbonElement]) -> Vec<Step> {
    let mut steps: Vec<Step> = Vec::new();
    let mut visited = 0;
    automorphisms(
        &d.group,
        &|_, _, _, _| true,
        unassigned(&d.group),
        &mut |f| {
            visited += 1;
            let image = rows
                .iter()
                .map(|row| {
                    let mut out = RibbonElement::zero(d.n);
                    for (x, a, value) in row.terms() {
                        out.add_term(f[x as usize], f[a as usize], value);
                    }
                    rows.iter().position(|r| *r == out)
                })
                .collect::<Option<Vec<_>>>();
            if let Some(image) = image
                && image.iter().enumerate().any(|(i, &j)| i != j)
                && steps.iter().all(|s| s.image != image)
            {
                steps.push(Step {
                    change: Change::Relabel(f),
                    image,
                });
            }
            visited >= MAX_AUTOMORPHISMS
        },
    );
    steps
}

fn cocycle(
    i: &str,
    n: u32,
    twist: &Cocycle,
    p: &[usize],
    trace: &mut String,
    names: &mut Vec<String>,
) {
    let m = twist.order;
    let d = twist.den;
    let rank = p.len();
    let f = twist
        .values
        .iter()
        .map(|&x| u64::from(n) * u64::from(x))
        .collect::<Vec<_>>();
    writeln!(
        trace,
        r#"
namespace Exchange{i}
def f (a b : Label) : Nat := (#{f:?} : Array Nat)[a.id.val * {m} + b.id.val]!
def p (a b : Label) := ((f a b + {n} * {d} - f b a) % ({n} * {d})) / {d}
def image (i : I) := (#{p:?} : Array (Fin {rank}))[i.val]!
def lift := CocycleLift.ofTable ({n}*{d}) (by decide) f (by decide +kernel) (by decide +kernel)
noncomputable def step : Autoequivalence Label := .of lift.functor
theorem braidedLift : step.functor.IsEquivalence ∧ Nonempty step.functor.Braided :=
  ⟨step.equivalence, ⟨step.braided⟩⟩
#print axioms braidedLift
theorem onSimples (R : traceTable.Realization) (i : I) :
    Nonempty (step.functor.obj (TraceTable.simpleObject (R.labels i)) ≅
      TraceTable.simpleObject (R.labels (image i))) := by
  exact lift.action_on_simples {n} {d} (by decide) (by decide) f p (by intros; rfl)
    (by decide +kernel) relation (by decide +kernel) valid image (by decide +kernel) R i
#print axioms onSimples
end Exchange{i}"#
    )
    .unwrap();
    names.push(format!("Exchange{i}.braidedLift"));
    names.push(format!("Exchange{i}.onSimples"));
}

fn automorphism(i: &str, f: &[u32], p: &[usize], trace: &mut String, names: &mut Vec<String>) {
    let size = f.len();
    let rank = p.len();
    let mut inverse = vec![0usize; size];
    for (a, &b) in f.iter().enumerate() {
        inverse[b as usize] = a;
    }
    writeln!(
        trace,
        r#"
namespace Exchange{i}
def chart : Label ≃* Label where
  toFun a := ⟨(#{f:?} : Array (Fin {size}))[a.id.val]!⟩
  invFun a := ⟨(#{inverse:?} : Array (Fin {size}))[a.id.val]!⟩
  left_inv := by unfold Function.LeftInverse; decide +kernel
  right_inv := by unfold Function.RightInverse Function.LeftInverse; decide +kernel
  map_mul' := by decide +kernel
def image (i : I) := (#{p:?} : Array (Fin {rank}))[i.val]!
noncomputable def step : Autoequivalence Label := .of (Relabel.functor chart)
theorem braidedLift : step.functor.IsEquivalence ∧ Nonempty step.functor.Braided :=
  ⟨step.equivalence, ⟨step.braided⟩⟩
#print axioms braidedLift
theorem onSimples (R : traceTable.Realization) (i : I) :
    Nonempty (step.functor.obj (TraceTable.simpleObject (R.labels i)) ≅
      TraceTable.simpleObject (R.labels (image i))) := by
  have h : ∀ a b t, chi a (chart.symm b) (chart.symm t) = chi (image a) b t :=
    by decide +kernel
  exact R.relabel_image chart i (image i) (fun b t => congrArg (Scalar.eval z) (h i b t))
#print axioms onSimples
end Exchange{i}"#
    )
    .unwrap();
    names.push(format!("Exchange{i}.braidedLift"));
    names.push(format!("Exchange{i}.onSimples"));
}

/// The partial Fourier transform of a split abelian normal subgroup, with its action on the
/// labelled simple objects of the trace certificate.
fn fourier(i: &str, split: &Splitting, p: &[usize], trace: &mut String, names: &mut Vec<String>) {
    let Splitting {
        proj,
        exponents,
        n,
        kernel,
    } = split;
    let size = proj.len();
    let rank = p.len();
    let order = kernel.len();
    writeln!(
        trace,
        r#"
namespace Exchange{i}
def proj : Label →* Label where
  toFun a := ⟨(#{proj:?} : Array (Fin {size}))[a.id.val]!⟩
  map_one' := by decide +kernel
  map_mul' := by decide +kernel
def exponent (a b : Label) := (#{exponents:?} : Array Nat)[a.id.val * {size} + b.id.val]!
def table : PairingTable Label := ⟨proj, exponent, {n}, {order}⟩
theorem tableValid : table.Valid := by constructor <;> decide +kernel
noncomputable def step : Autoequivalence Label := .of tableValid.pairing.lift.functor
def image (i : I) := (#{p:?} : Array (Fin {rank}))[i.val]!
theorem braidedLift : step.functor.IsEquivalence ∧ Nonempty step.functor.Braided :=
  ⟨step.equivalence, ⟨step.braided⟩⟩
#print axioms braidedLift
theorem onSimples (R : traceTable.Realization) (i : I) :
    Nonempty (step.functor.obj (TraceTable.simpleObject (R.labels i)) ≅
      TraceTable.simpleObject (R.labels (image i))) :=
  tableValid.action_on_simples relation (by decide +kernel) valid image (by decide +kernel) R i
#print axioms onSimples
end Exchange{i}"#
    )
    .unwrap();
    names.push(format!("Exchange{i}.braidedLift"));
    names.push(format!("Exchange{i}.onSimples"));
}

/// Compose two actual braided functors, including the monoidal comparison
/// between their actions on algebra objects. The middle boundary is shared.
/// `left` and `right` name the factors.
fn compose(
    c: &ModularCategory,
    claims: &[&ModularClaim],
    (i, left, right): (&str, &str, &str),
    (p, first): (&[usize], &[usize]),
    transport: bool,
    trace: &mut String,
    names: &mut Vec<String>,
) {
    let rank = p.len();
    writeln!(
        trace,
        r#"
namespace Exchange{i}
open CategoryTheory WeylLib.Topo.DoubleRep
noncomputable def step := Exchange{left}.step.comp Exchange{right}.step
def image (i : I) := (#{p:?} : Array (Fin {rank}))[i.val]!
theorem braidedLift : step.functor.IsEquivalence ∧ Nonempty step.functor.Braided :=
  ⟨step.equivalence, ⟨step.braided⟩⟩
#print axioms braidedLift
theorem onSimples (R : traceTable.Realization) (i : I) :
    Nonempty (step.functor.obj (TraceTable.simpleObject (R.labels i)) ≅
      TraceTable.simpleObject (R.labels (image i))) := by
  have h : ∀ j, image j = Exchange{right}.image (Exchange{left}.image j) := by decide +kernel
  rw [h]
  exact Autoequivalence.comp_object (M := step) rfl (Exchange{left}.onSimples R i)
    (Exchange{right}.onSimples R (Exchange{left}.image i))
#print axioms onSimples"#
    )
    .unwrap();
    names.push(format!("Exchange{i}.braidedLift"));
    names.push(format!("Exchange{i}.onSimples"));
    if transport {
        for (j, (mid, dst)) in c
            .boundary_action(first)
            .into_iter()
            .zip(c.boundary_action(p))
            .enumerate()
        {
            let a = boundary_index(c, claims, j);
            let b = boundary_index(c, claims, dst);
            writeln!(
                trace,
                r#"
namespace Transport{j}
theorem columns : ∀ i, Induced{a}.v i = Induced{b}.v (image i) := by decide +kernel
#print axioms columns
theorem transport : Nonempty (Mon.mk Induced{b}.data.A.X ≅
    step.functor.mapMon.obj (Mon.mk Induced{a}.data.A.X)) :=
  Autoequivalence.comp_algebra (M := step) rfl Exchange{left}.Transport{j}.transport
    Exchange{right}.Transport{mid}.transport
#print axioms transport
end Transport{j}"#
            )
            .unwrap();
            names.push(format!("Exchange{i}.Transport{j}.columns"));
            names.push(format!("Exchange{i}.Transport{j}.transport"));
        }
    }
    writeln!(trace, "end Exchange{i}").unwrap();
}

enum Change {
    Relabel(Vec<u32>),
    Fourier(Splitting),
    Twist(Cocycle),
}

/// A braided autoequivalence with its permutation of the simple objects.
struct Step {
    change: Change,
    image: Vec<usize>,
}

/// Braided autoequivalences whose composite induces a permutation: the distinct factors,
/// and the word in them, first applied first.
struct Lift {
    steps: Vec<Step>,
    word: Vec<usize>,
}

/// A shortest word in group automorphisms, partial Fourier transforms and cocycle twists
/// that induces `p`. `None` says only that the bounded search found no such word.
fn discover(
    c: &ModularCategory,
    d: &DoubleCharacters,
    chars: &[RibbonElement],
    p: &[usize],
) -> Option<Lift> {
    if let Some(f) = relabel(&d.group, chars, p) {
        return Some(Lift {
            steps: vec![Step {
                change: Change::Relabel(f),
                image: p.to_vec(),
            }],
            word: vec![0],
        });
    }
    let fourier = partial::splittings(&d.group, d.n)
        .into_iter()
        .filter_map(|split| {
            let image = split.image(d, chars)?;
            Some(Step {
                change: Change::Fourier(split),
                image,
            })
        });
    let twists = c.lagrangians.iter().filter_map(|a| {
        let (h, psi) = a.subgroup_witness.as_ref()?;
        let (twist, image) = d.cocycle_image(h, psi)?;
        Some(Step {
            change: Change::Twist(twist),
            image,
        })
    });
    let mut generators: Vec<Step> = fourier.chain(twists).collect();
    if generators.is_empty() {
        return None;
    }
    generators.extend(relabellings(d, chars));

    let word = shortest_word(&generators, p)?;
    let mut used = word.clone();
    used.sort_unstable();
    used.dedup();
    let word = word
        .iter()
        .map(|g| used.binary_search(g).expect("a letter of the word"))
        .collect();
    let steps = generators
        .into_iter()
        .enumerate()
        .filter(|(g, _)| used.binary_search(g).is_ok())
        .map(|(_, step)| step)
        .collect();
    Some(Lift { steps, word })
}

/// `second ∘ first` as permutations.
fn then(first: &[usize], second: &[usize]) -> Vec<usize> {
    first.iter().map(|&a| second[a]).collect()
}

/// Breadth-first search for a nonempty word in `generators` whose composite is `p`.
fn shortest_word(generators: &[Step], p: &[usize]) -> Option<Vec<usize>> {
    let identity: Vec<usize> = (0..p.len()).collect();
    let mut seen = BTreeSet::from([identity.clone()]);
    let mut queue = VecDeque::from([(identity, Vec::new())]);
    while let Some((image, word)) = queue.pop_front() {
        for (g, step) in generators.iter().enumerate() {
            let next = then(&image, &step.image);
            let mut longer: Vec<usize> = word.clone();
            longer.push(g);
            if next == p {
                return Some(longer);
            }
            if seen.len() < MAX_WORD_IMAGES && seen.insert(next.clone()) {
                queue.push_back((next, longer));
            }
        }
    }
    None
}

pub(super) fn append(
    category: &ModularCategory,
    witnesses: &Witnesses,
    claims: &[&ModularClaim],
    trace: &mut String,
    trace_names: &mut Vec<String>,
    trace_facts: &mut crate::modular::Obligations,
) -> Result<(), String> {
    let ModularOrigin::Double(d) = &category.origin else {
        return Ok(());
    };
    if category.cyclic_order().is_some() {
        return Ok(());
    }
    if d.group.is_abelian()
        && claims
            .iter()
            .any(|c| matches!(c, ModularClaim::Symmetry(_)))
    {
        return abelian::append(
            category,
            d,
            &witnesses.rows,
            claims,
            trace,
            trace_names,
            trace_facts,
        );
    }
    let mut pending = Vec::new();
    for (i, claim) in claims.iter().enumerate() {
        let ModularClaim::Symmetry(p) = claim else {
            continue;
        };
        let mut seen = vec![false; p.len()];
        if p.len() != d.n_anyons()
            || p.iter()
                .any(|&a| a >= p.len() || std::mem::replace(&mut seen[a], true))
        {
            continue;
        }
        let Some(lift) = discover(category, d, &witnesses.double_characters()?.ribbons, p) else {
            continue;
        };
        pending.push((i, p.as_slice(), lift));
    }

    // Close a batch under composition before emitting another expensive
    // generator. Only reuse actions whose boundary maps were also proved.
    pending.sort_by_key(|(_, _, lift)| lift.word.len());
    let mut known = std::collections::BTreeMap::<&[usize], usize>::new();
    while !pending.is_empty() {
        let product = pending.iter().enumerate().find_map(|(slot, (_, p, _))| {
            known.iter().find_map(|(&first, &left)| {
                let mut second = vec![0; p.len()];
                for (&a, &b) in first.iter().zip(*p) {
                    second[a] = b;
                }
                known
                    .get(second.as_slice())
                    .map(|&right| (slot, left, right, first))
            })
        });
        let (i, p, transported) = if let Some((slot, left, right, first)) = product {
            let (i, p, _) = pending.remove(slot);
            compose(
                category,
                claims,
                (&i.to_string(), &left.to_string(), &right.to_string()),
                (p, first),
                true,
                trace,
                trace_names,
            );
            (i, p, true)
        } else {
            let (i, p, lift) = pending.remove(0);
            let transported =
                lift.append(&i.to_string(), category, d, claims, trace, trace_names)?;
            (i, p, transported)
        };
        trace_facts.lift(i, &format!("Exchange{i}"));
        if transported {
            known.insert(p, i);
            trace_facts.exchange(i, category.lagrangians.len());
        }
    }
    Ok(())
}

impl Lift {
    /// Emit every factor once, then the composites of the prefixes of the word, the whole
    /// word being `Exchange{claim}`. Returns whether every boundary algebra is transported.
    fn append(
        &self,
        claim: &str,
        category: &ModularCategory,
        d: &DoubleCharacters,
        claims: &[&ModularClaim],
        trace: &mut String,
        names: &mut Vec<String>,
    ) -> Result<bool, String> {
        for import in [
            "import WeylLib.DoubleLiftCompose\n",
            "import WeylLib.DoubleLiftScalar\n",
            "import WeylLib.DoubleAlgebraCertificate\n",
        ] {
            if !trace.contains(import) {
                trace.insert_str(0, import);
            }
        }
        let single = self.word.len() == 1;
        let name = |g: usize| {
            if single {
                claim.to_string()
            } else {
                format!("{claim}Step{g}")
            }
        };
        let mut transported = true;
        for (g, Step { change, image }) in self.steps.iter().enumerate() {
            let step = name(g);
            match change {
                Change::Relabel(phi) => automorphism(&step, phi, image, trace, names),
                Change::Fourier(split) => fourier(&step, split, image, trace, names),
                Change::Twist(twist) => {
                    let import = "import WeylLib.DoubleLiftCocycleCertificate\n";
                    if !trace.contains(import) {
                        trace.insert_str(0, import);
                    }
                    cocycle(&step, d.n, twist, image, trace, names);
                }
            }
            let action = transport::Action {
                claim: &step,
                image,
                change,
            };
            transported &= action.append(category, &d.group, claims, trace, names)?;
        }
        let (&first, rest) = self.word.split_first().ok_or("an empty word of lifts")?;
        let mut left = name(first);
        let mut image = self.steps[first].image.clone();
        for (k, &g) in rest.iter().enumerate() {
            let step = &self.steps[g];
            let right = name(g);
            let whole = then(&image, &step.image);
            let composite = if k + 1 == rest.len() {
                claim.to_string()
            } else {
                format!("{claim}Upto{}", k + 1)
            };
            compose(
                category,
                claims,
                (&composite, &left, &right),
                (&whole, &image),
                transported,
                trace,
                names,
            );
            left = composite;
            image = whole;
        }
        Ok(transported)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lean::LeanProject;
    use crate::modular::Fact;

    fn witnesses(c: &ModularCategory) -> Witnesses {
        Witnesses::new(c, &super::super::Table::of_category(c)).unwrap()
    }

    #[test]
    fn small_nonabelian_boundary_exchanges() {
        for group in [FinGroup::dihedral(5), FinGroup::alternating(4)] {
            let c = ModularCategory::from_quantum_double(group).unwrap();
            let duality = c.verify_duality("exchange", None).unwrap();
            let claim = ModularClaim::Symmetry(duality.perm);
            let mut facts = crate::modular::Obligations::default();
            let mut names = vec![];
            append(
                &c,
                &witnesses(&c),
                &[&claim],
                &mut String::new(),
                &mut names,
                &mut facts,
            )
            .unwrap();
            assert!(facts.contains(&(0, Fact::Lift)), "{}", c.name);
            assert!(facts.contains(&(0, Fact::Transport)), "{}", c.name);
            for i in 0..c.lagrangians.len() {
                assert!(names.contains(&format!("Exchange0.Transport{i}.transport")));
            }
        }
    }

    /// Partial dualities, cocycle twists and group automorphisms generate all 24 braided
    /// autoequivalences of `D(D₄)`, whose group is `S₄`. Each has a word whose factors all
    /// transport the boundary algebras.
    #[test]
    fn dihedral_four_words_reach_every_autoequivalence() {
        let c = ModularCategory::from_quantum_double(FinGroup::dihedral(4)).unwrap();
        let ModularOrigin::Double(d) = &c.origin else {
            unreachable!()
        };
        let w = witnesses(&c);
        let chars = &w.double_characters().unwrap().ribbons;
        let twists = c.lagrangians.iter().filter_map(|a| {
            let (h, psi) = a.subgroup_witness.as_ref()?;
            Some(d.cocycle_image(h, psi)?.1)
        });
        let generators: Vec<_> = partial::splittings(&d.group, d.n)
            .iter()
            .map(|s| {
                s.image(d, chars)
                    .expect("a permutation of the simple objects")
            })
            .chain(twists)
            .chain(relabellings(d, chars).into_iter().map(|s| s.image))
            .collect();
        let mut group = vec![(0..c.t.len()).collect::<Vec<_>>()];
        let mut at = 0;
        while at < group.len() {
            for g in &generators {
                let next = then(&group[at], g);
                if !group.contains(&next) {
                    group.push(next);
                }
            }
            at += 1;
        }
        assert_eq!(group.len(), 24);
        for p in &group {
            let pairs: Vec<_> = p
                .iter()
                .enumerate()
                .map(|(i, &j)| (c.anyon_names[i].clone(), c.anyon_names[j].clone()))
                .collect();
            assert!(c.verify_duality("generated", Some(&pairs)).is_ok());
            let lift = discover(&c, d, chars, p).expect("a word in the generators");
            let image = lift
                .word
                .iter()
                .fold((0..p.len()).collect::<Vec<_>>(), |image, &g| {
                    then(&image, &lift.steps[g].image)
                });
            assert_eq!(&image, p);
        }
    }

    /// Every partial duality carries every boundary algebra to one, including those with a
    /// nontrivial cocycle.
    #[test]
    fn partial_dualities_transport_every_boundary() {
        for group in [
            FinGroup::symmetric(3),
            FinGroup::dihedral(4),
            FinGroup::alternating(4),
        ] {
            let c = ModularCategory::from_quantum_double(group).unwrap();
            let ModularOrigin::Double(d) = &c.origin else {
                unreachable!()
            };
            let w = witnesses(&c);
            let chars = &w.double_characters().unwrap().ribbons;
            for split in partial::splittings(&d.group, d.n) {
                let image = split.image(d, chars).unwrap();
                for (a, b) in c.boundary_action(&image).into_iter().enumerate() {
                    let (h, psi) = c.lagrangians[a].subgroup_witness.as_ref().unwrap();
                    let (k, theta) = c.lagrangians[b].subgroup_witness.as_ref().unwrap();
                    assert!(
                        partial::intertwiner(&d.group, &split, (h, psi), (k, theta)).is_some(),
                        "{}: A = {:?}, {h:?} to {k:?}",
                        c.name,
                        split.kernel
                    );
                }
            }
        }
    }

    /// Lean accepts a word with a repeated letter, whose prefixes are composites.
    #[test]
    fn a_three_letter_word_is_certified() {
        let c = ModularCategory::from_quantum_double(FinGroup::symmetric(3)).unwrap();
        let ModularOrigin::Double(d) = &c.origin else {
            unreachable!()
        };
        let p = c.verify_duality("exchange", None).unwrap().perm;
        let claims = [ModularClaim::Symmetry(p.clone())];
        let mut file = super::super::proofs(&c, &claims.iter().collect::<Vec<_>>())
            .unwrap()
            .pop()
            .unwrap();
        let mut lift = discover(
            &c,
            d,
            &witnesses(&c).double_characters().unwrap().ribbons,
            &p,
        )
        .unwrap();
        lift.word = vec![0, 0, 0];
        let at = file.source.strip_suffix("end\n").unwrap().len();
        file.source.truncate(at);
        assert!(
            lift.append(
                "Cube",
                &c,
                d,
                &claims.iter().collect::<Vec<_>>(),
                &mut file.source,
                &mut file.names
            )
            .unwrap()
        );
        file.source.push_str("end\n");
        assert!(file.names.contains(&"ExchangeCubeUpto1.onSimples".into()));
        assert!(
            file.names
                .contains(&"ExchangeCube.Transport0.transport".into())
        );
        let project = LeanProject::discover();
        if let Some(reason) = project.unavailable() {
            eprintln!("skipped: {reason}");
            return;
        }
        project.certify(&file.source, &file.names).unwrap();
    }

    fn condensing_only(c: &ModularCategory) -> Vec<usize> {
        let duality = c.verify_duality("exchange", None).unwrap();
        // The old lexicographic search moved just the two condensing
        // fluxes. This preserves S,T and has the same boundary action, but
        // the cocycle also exchanges their noncondensing partners.
        let pairs = duality
            .perm
            .iter()
            .enumerate()
            .filter(|&(i, &j)| i != j && c.lagrangians.iter().any(|a| a.multiplicities[i] != 0))
            .map(|(i, &j)| (c.anyon_names[i].clone(), c.anyon_names[j].clone()))
            .collect::<Vec<_>>();
        let partial = c.verify_duality("partial", Some(&pairs)).unwrap();
        assert_ne!(partial.perm, duality.perm);
        assert_eq!(partial.induced_boundary_map, duality.induced_boundary_map);
        partial.perm
    }

    #[test]
    fn boundary_action_alone_does_not_select_a_twist() {
        let c = ModularCategory::from_quantum_double(FinGroup::alternating(4)).unwrap();
        let claim = ModularClaim::Symmetry(condensing_only(&c));
        let mut facts = crate::modular::Obligations::default();
        append(
            &c,
            &witnesses(&c),
            &[&claim],
            &mut String::new(),
            &mut vec![],
            &mut facts,
        )
        .unwrap();
        assert!(facts.is_empty());
    }

    fn exchange_kernel(group: FinGroup) {
        let c = ModularCategory::from_quantum_double(group).unwrap();
        let p = c.verify_duality("exchange", None).unwrap().perm;
        let claim = ModularClaim::Symmetry(p);
        let mut claims = vec![claim];
        claims.extend(
            c.lagrangians
                .iter()
                .cloned()
                .map(|a| ModularClaim::Lagrangian(Box::new(a))),
        );
        let files = super::super::proofs(&c, &claims.iter().collect::<Vec<_>>()).unwrap();
        let project = LeanProject::discover();
        assert!(
            files
                .iter()
                .any(|f| f.facts.contains(&(0, Fact::Lift))
                    && f.facts.contains(&(0, Fact::Transport)))
        );
        for mut f in files {
            if f.source.contains("def lift := CocycleLift.ofTable") {
                let wrong = condensing_only(&c);
                let rank = wrong.len();
                let at = f.source.strip_suffix("end\n").unwrap().len();
                f.source.truncate(at);
                writeln!(
                    f.source,
                    r#"
def condensingOnly (i : I) := (#{wrong:?} : Array (Fin {rank}))[i.val]!
theorem rejectPartial : ¬ (∀ (i : I) (a t : Label), a*t = t*a →
    RibbonCheck.mul phi (List.replicate (Exchange0.p a t) 0 ++ [1]) (chi i a t) =
      chi (condensingOnly i) a t) := by decide +kernel
#print axioms rejectPartial
end"#
                )
                .unwrap();
                f.names.push("rejectPartial".into());
            }
            project.certify(&f.source, &f.names).unwrap();
        }
    }

    #[test]
    #[ignore = "full kernel reduction of the rank-16 character, fusion and algebra tables"]
    fn dihedral_boundary_exchange_kernel() {
        exchange_kernel(FinGroup::dihedral(5))
    }

    #[test]
    #[ignore = "full kernel reduction of the rank-14 character, fusion and algebra tables"]
    fn alternating_boundary_exchange_kernel() {
        exchange_kernel(FinGroup::alternating(4))
    }

    /// The duality along a Klein four-group of `D₄` moves boundaries with a nontrivial cocycle
    /// and needs eighth roots of unity, which no character of `D(D₄)` does.
    #[test]
    #[ignore = "full kernel reduction of the rank-22 character, fusion and algebra tables"]
    fn klein_duality_of_dihedral_four_kernel() {
        let c = ModularCategory::from_quantum_double(FinGroup::dihedral(4)).unwrap();
        let ModularOrigin::Double(d) = &c.origin else {
            unreachable!()
        };
        let w = witnesses(&c);
        let chars = &w.double_characters().unwrap().ribbons;
        let p = partial::splittings(&d.group, d.n)
            .iter()
            .filter(|s| s.kernel.iter().all(|&x| d.group.element_order(x) <= 2))
            .map(|s| s.image(d, chars).unwrap())
            .next()
            .unwrap();
        let claim = ModularClaim::Symmetry(p);
        let file = super::super::proofs(&c, &[&claim]).unwrap().remove(0);
        assert!(file.facts.contains(&(0, Fact::Lift)));
        assert!(file.facts.contains(&(0, Fact::Transport)));
        LeanProject::discover()
            .certify(&file.source, &file.names)
            .unwrap();
    }

    #[test]
    fn partial_fourier_lift_and_boundary_transport() {
        let category = ModularCategory::from_quantum_double(FinGroup::symmetric(3)).unwrap();
        let perm = category
            .verify_duality(
                "exchange",
                Some(&[
                    ("C".to_owned(), "D".to_owned()),
                    ("D".to_owned(), "C".to_owned()),
                ]),
            )
            .unwrap()
            .perm;
        let identity = ModularClaim::Symmetry((0..perm.len()).collect());
        let claim = ModularClaim::Symmetry(perm.clone());
        let mut files = super::super::proofs(&category, &[&claim, &identity]).unwrap();
        assert_eq!(files.len(), 1);
        let mut trace = files.pop().unwrap();
        for i in 0..2 {
            assert!(trace.facts.contains(&(i, Fact::Lift)));
            assert!(trace.facts.contains(&(i, Fact::Transport)));
            assert!(trace.names.contains(&format!("Exchange{i}.onSimples")));
            for j in 0..category.lagrangians.len() {
                assert!(
                    trace
                        .names
                        .contains(&format!("Exchange{i}.Transport{j}.transport"))
                );
            }
        }

        let project = LeanProject::discover();
        if let Some(reason) = project.unavailable() {
            eprintln!("skipped: {reason}");
            return;
        }
        // A second S,T symmetry cannot replace the image of this functor.
        // Assert the negation in the kernel instead of matching a diagnostic.
        let neg = r#"
open WeylLib.Topo.DoubleRep
theorem rejectIdentity : ¬ (∀ i b t, Exchange0.table.exchange data labelEquiv
    phi i b t = data.χ i b t) := by decide +kernel
#print axioms rejectIdentity
open Exchange0.Transport0 in
theorem rejectWrongInverse : ¬ (∀ i j, Scalar.dot phi (backward j) (fun a => backward a i) =
    TraceInput.natVal phi (if i = j then 1 else 0)) := by decide +kernel
#print axioms rejectWrongInverse
"#;
        let at = trace.source.strip_suffix("end\n").unwrap().len();
        trace.source.truncate(at);
        compose(
            &category,
            &[&claim, &identity],
            ("Composed", "0", "1"),
            (&perm, &perm),
            true,
            &mut trace.source,
            &mut trace.names,
        );
        trace.source.push_str(neg);
        trace.source.push_str("end\n");
        trace
            .names
            .extend(["rejectIdentity".into(), "rejectWrongInverse".into()]);
        project.certify(&trace.source, &trace.names).unwrap();
    }

    /// Verify word-search lift coverage across small nonabelian untwisted doubles:
    /// `S₃` (2/2), `D₄` (24/24), `Q₈` (6/6), `D₅` (4/4), `D₆` (16/16) reach every S,T
    /// symmetry, and `A₄` (12/24) reaches all 12 genuine braided autoequivalences
    /// (excluding fake S,T symmetries like `condensing_only`).
    #[test]
    fn small_nonabelian_word_search_coverage() {
        fn dfs(
            cat: &ModularCategory,
            i: usize,
            perm: &mut Vec<usize>,
            used: &mut Vec<bool>,
            out: &mut Vec<Vec<usize>>,
        ) {
            if out.len() >= 100 {
                return;
            }
            let rank = cat.t.len();
            if i == rank {
                out.push(perm.clone());
                return;
            }
            for j in 0..rank {
                if used[j] || cat.t[i] != cat.t[j] || cat.dims[i] != cat.dims[j] {
                    continue;
                }
                if (0..i).any(|k| cat.s[i][k] != cat.s[j][perm[k]]) || cat.s[i][i] != cat.s[j][j] {
                    continue;
                }
                used[j] = true;
                perm[i] = j;
                dfs(cat, i + 1, perm, used, out);
                used[j] = false;
            }
        }
        for (group, expected_total, expected_discovered) in [
            (FinGroup::symmetric(3), 2, 2),
            (FinGroup::dihedral(4), 24, 24),
            (FinGroup::quaternion(), 6, 6),
            (FinGroup::dihedral(5), 4, 4),
            (FinGroup::alternating(4), 24, 12),
            (FinGroup::dihedral(6), 16, 16),
        ] {
            let c = ModularCategory::from_quantum_double(group).unwrap();
            let ModularOrigin::Double(d) = &c.origin else {
                unreachable!()
            };
            let w = witnesses(&c);
            let chars = &w.double_characters().unwrap().ribbons;
            let rank = c.t.len();
            let mut perm = vec![0; rank];
            let mut used = vec![false; rank];
            used[0] = true;
            let mut syms = Vec::new();
            dfs(&c, 1, &mut perm, &mut used, &mut syms);
            let discovered = syms
                .iter()
                .filter(|p| p.iter().copied().eq(0..rank) || discover(&c, d, chars, p).is_some())
                .count();
            assert_eq!(
                (syms.len(), discovered),
                (expected_total, expected_discovered),
                "{}",
                d.group.name
            );
        }
        // Verify Q8's nontrivial Out(Q8) lift generates both Fact::Lift and Fact::Transport
        // across all 6 Lagrangian boundaries.
        let q8 = ModularCategory::from_quantum_double(FinGroup::quaternion()).unwrap();
        let ModularOrigin::Double(d) = &q8.origin else {
            unreachable!()
        };
        let w = witnesses(&q8);
        let chars = &w.double_characters().unwrap().ribbons;
        let step = relabellings(d, chars).into_iter().next().unwrap();
        let claim = ModularClaim::Symmetry(step.image);
        let mut facts = crate::modular::Obligations::default();
        let mut names = vec![];
        append(
            &q8,
            &w,
            &[&claim],
            &mut String::new(),
            &mut names,
            &mut facts,
        )
        .unwrap();
        assert!(facts.contains(&(0, Fact::Lift)), "{facts:?}");
        assert!(facts.contains(&(0, Fact::Transport)), "{facts:?}");
    }

    #[test]
    fn identity_transports_nontrivial_cocycles() {
        let project = LeanProject::discover();
        // The dihedral group of a digon is the Klein four-group.
        let category = ModularCategory::from_quantum_double(FinGroup::dihedral(2)).unwrap();
        assert!(category.lagrangians.iter().any(|lag| {
            lag.subgroup_witness
                .as_ref()
                .is_some_and(|(_, psi)| !psi.is_trivial())
        }));
        let claim = ModularClaim::Symmetry((0..category.dims.len()).collect());
        let mut files = super::super::proofs(&category, &[&claim]).unwrap();
        let trace = files.pop().unwrap();
        assert!(trace.facts.contains(&(0, Fact::Lift)));
        assert!(trace.facts.contains(&(0, Fact::Transport)));
        for j in 0..category.lagrangians.len() {
            assert!(
                trace
                    .names
                    .contains(&format!("Exchange0.Transport{j}.transport"))
            );
        }
        if let Some(reason) = project.unavailable() {
            eprintln!("skipped: {reason}");
            return;
        }
        project.certify(&trace.source, &trace.names).unwrap();
    }
}
