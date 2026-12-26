//! Discover actual changes of presentation of an untwisted double. An S,T
//! permutation alone supplies neither a tensorator nor an algebra isomorphism.
mod abelian;
mod transport;
use super::{Fact, ModularCategory, ModularClaim, Witnesses};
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

/// Coordinates r^a s^k of a split cyclic extension by inversion. Use a
/// reflection in the supplied order-two boundary where possible.
fn dihedral_coordinates(d: &DoubleCharacters, c: &ModularCategory) -> Option<Vec<u32>> {
    let g = &d.group;
    let q = g.order / 2;
    if g.order != 2 * q || q < 3 || g.is_abelian() {
        return None;
    }
    let mut refs = (1..g.order)
        .filter(|&t| g.element_order(t) == 2)
        .collect::<Vec<_>>();
    refs.sort_by_key(|s| {
        !c.lagrangians.iter().any(|a| {
            a.subgroup_witness
                .as_ref()
                .is_some_and(|(h, _)| h == &[0, *s])
        })
    });
    // A change of the Fourier pairing is an automorphism on the output.
    // One choice of generator therefore suffices.
    for r in (1..g.order).filter(|&r| g.element_order(r) == q) {
        let mut coords: Vec<_> = (0..q).map(|a| g.power(r, i64::from(a))).collect();
        let Some(&s) = refs
            .iter()
            .find(|&&s| !coords.contains(&s) && g.multiply(r, s) == g.multiply(s, g.inverse(r)))
        else {
            continue;
        };
        coords.extend((0..q).map(|a| g.multiply(g.power(r, i64::from(a)), s)));
        return Some(coords);
    }
    None
}

/// Propose the complete simple permutation of the partial Fourier functor.
/// For r^j s^k, `left` is j and `index` is (-1)^k j. Splitting the input
/// translation as u times the reflection part of t leaves q² output entries
/// per occupied character cell. Lean checks the full character transform.
fn fourier_image(
    d: &DoubleCharacters,
    chars: &[RibbonElement],
    labels: &[u32],
) -> Option<Vec<usize>> {
    use weyl_num::{Cyclotomic, Rational};
    let q = labels.len() / 2;
    let mut coords = vec![0; labels.len()];
    for (i, &x) in labels.iter().enumerate() {
        coords[x as usize] = i;
    }
    let denom = Rational::new_i64(1, q as i64).ok()?;
    let weights = (0..q)
        .map(|k| Cyclotomic::root(d.n, (k * (d.n as usize / q)) as i64).scale(&denom))
        .collect::<Vec<_>>();
    chars
        .iter()
        .map(|row| {
            let mut out = weyl_topo::RibbonElement::zero(d.n);
            for (x, a, value) in row.terms() {
                let u = coords[x as usize] % q;
                let h = coords[x as usize] / q;
                let k = coords[a as usize] / q;
                let j = coords[a as usize] % q;
                let index = if k == 0 { j } else { (2 * u + q - j) % q };
                for b in 0..q {
                    for t in 0..q {
                        let e = (index * t + q * q - b * u) % q;
                        out.add_term(labels[h * q + t], labels[k * q + b], &(value * &weights[e]));
                    }
                }
            }
            chars.iter().position(|r| *r == out)
        })
        .collect()
}

/// Search only for an automorphism of the input group. Each partial map
/// forces all products in its domain, which prevents factorial enumeration.
fn relabel(g: &FinGroup, rows: &[RibbonElement], p: &[usize]) -> Option<Vec<u32>> {
    let matches = |a: u32, b: u32, x: u32, y: u32| {
        p.iter()
            .enumerate()
            .all(|(i, &j)| rows[i].coefficient(x, a) == rows[j].coefficient(y, b))
    };
    fn extend(
        g: &FinGroup,
        matches: &impl Fn(u32, u32, u32, u32) -> bool,
        f: Vec<u32>,
    ) -> Option<Vec<u32>> {
        let Some(a) = (0..g.order).find(|&x| f[x as usize] == g.order) else {
            return Some(f);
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
            if let Some(phi) = extend(g, matches, next) {
                return Some(phi);
            }
        }
        None
    }
    let mut image = vec![g.order; g.order as usize];
    image[0] = 0;
    extend(g, &matches, image)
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
theorem braidedLift : lift.functor.IsEquivalence ∧ Nonempty lift.functor.Braided :=
  ⟨inferInstance, ⟨inferInstance⟩⟩
#print axioms braidedLift
theorem onSimples (R : traceTable.Realization) (i : I) :
    Nonempty (lift.functor.obj (TraceTable.simpleObject (R.labels i)) ≅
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
theorem braidedLift : (Relabel.functor chart).IsEquivalence ∧
    Nonempty (Relabel.functor chart).Braided := ⟨inferInstance, ⟨inferInstance⟩⟩
#print axioms braidedLift
theorem onSimples (R : traceTable.Realization) (i : I) :
    Nonempty ((Relabel.functor chart).obj (TraceTable.simpleObject (R.labels i)) ≅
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

/// Reindex the actual quantum double via the discovered group isomorphism.
/// The same labelled simple objects as the trace certificate are used.
fn fourier(
    i: &str,
    n: u32,
    labels: &[u32],
    p: &[usize],
    trace: &mut String,
    names: &mut Vec<String>,
) {
    let q = labels.len() / 2;
    let size = labels.len();
    let rank = p.len();
    let step = n as usize / q;
    let mut coords = vec![String::new(); size];
    for (x, &a) in labels.iter().enumerate() {
        coords[a as usize] = if x < q {
            format!(".r {x}")
        } else {
            format!(".sr (-{})", x - q)
        };
    }
    let coords = coords.join(", ");
    writeln!(
        trace,
        r#"
namespace Exchange{i}
open WeylLib.Topo.DoubleRep.Dihedral
def coord (a : Label) : DihedralGroup {q} := (#[{coords}] : Array (DihedralGroup {q}))[a.id.val]!
def back : DihedralGroup {q} → Label
  | .r a => ⟨(#{labels:?} : Array (Fin {size}))[a.val]!⟩
  | .sr a => ⟨(#{labels:?} : Array (Fin {size}))[{q} + (-a).val]!⟩
def chart : Label ≃* DihedralGroup {q} where
  toFun := coord
  invFun := back
  left_inv := by unfold Function.LeftInverse; decide +kernel
  right_inv := by
    have r : ∀ a, coord (back (.r a)) = .r a := by decide +kernel
    have s : ∀ a, coord (back (.sr a)) = .sr a := by decide +kernel
    rintro (a | a)
    · exact r a
    · exact s a
  map_mul' := by decide +kernel
def image (i : I) := (#{p:?} : Array (Fin {rank}))[i.val]!
def lift := (fourier {q}).pull chart
theorem braidedLift : lift.functor.IsEquivalence ∧ Nonempty lift.functor.Braided :=
  ⟨inferInstance, ⟨inferInstance⟩⟩
#print axioms braidedLift
theorem phaseRoot : z ^ {step} = Complex.exp (2 * Real.pi * Complex.I / ({q} : ℂ)) := by
    unfold z
    rw [← Complex.exp_nat_mul]
    congr 1
    norm_num
    ring
theorem onSimples (R : traceTable.Realization) (i : I) :
    Nonempty (lift.functor.obj (TraceTable.simpleObject (R.labels i)) ≅
      TraceTable.simpleObject (R.labels (image i))) := by
  exact action_on_simples chart relation (by decide +kernel) valid phaseRoot image
    (by decide +kernel) R i
#print axioms onSimples
end Exchange{i}"#
    )
    .unwrap();
    names.push(format!("Exchange{i}.braidedLift"));
    names.push(format!("Exchange{i}.onSimples"));
}

/// Compose two actual braided functors, including the monoidal comparison
/// between their actions on algebra objects. The middle boundary is shared.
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
abbrev first := Exchange{left}.lift.functor
abbrev lastStep := Relabel.functor Exchange{right}.chart
abbrev composite := first ⋙ lastStep
def image (i : I) := (#{p:?} : Array (Fin {rank}))[i.val]!
theorem braidedLift : composite.IsEquivalence ∧ Nonempty composite.Braided :=
  ⟨inferInstance, ⟨inferInstance⟩⟩
#print axioms braidedLift
theorem onSimples (R : traceTable.Realization) (i : I) :
    Nonempty (composite.obj (TraceTable.simpleObject (R.labels i)) ≅
      TraceTable.simpleObject (R.labels (image i))) := by
  have h : ∀ j, image j = Exchange{right}.image (Exchange{left}.image j) := by decide +kernel
  rw [h]
  exact ⟨lastStep.mapIso (Exchange{left}.onSimples R i).some ≪≫
    (Exchange{right}.onSimples R (Exchange{left}.image i)).some⟩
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
    composite.mapMon.obj (Mon.mk Induced{a}.data.A.X)) :=
  ⟨Exchange{right}.Transport{mid}.transport.some ≪≫
    lastStep.mapMon.mapIso Exchange{left}.Transport{j}.transport.some ≪≫
    (Functor.mapMonCompIso (F := first) (G := lastStep)).symm.app _⟩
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
    Fourier(Vec<u32>),
    Twist(Cocycle),
}

struct Lift {
    change: Change,
    image: Vec<usize>,
    post: Option<(Vec<u32>, Vec<usize>)>,
}

fn discover(
    c: &ModularCategory,
    d: &DoubleCharacters,
    chars: &[RibbonElement],
    p: &[usize],
) -> Option<Lift> {
    if let Some(f) = relabel(&d.group, chars, p) {
        return Some(Lift {
            change: Change::Relabel(f),
            image: p.to_vec(),
            post: None,
        });
    }
    let fourier = dihedral_coordinates(d, c).and_then(|labels| {
        let image = fourier_image(d, chars, &labels)?;
        Some((Change::Fourier(labels), image))
    });
    let twists = c.lagrangians.iter().filter_map(|a| {
        let (h, psi) = a.subgroup_witness.as_ref()?;
        let (twist, image) = d.cocycle_image(h, psi)?;
        Some((Change::Twist(twist), image))
    });
    for (change, image) in fourier.into_iter().chain(twists) {
        let mut post = None;
        if image != p {
            let mut last = vec![p.len(); p.len()];
            for (&a, &b) in image.iter().zip(p) {
                last[a] = b;
            }
            if last.contains(&p.len()) {
                continue;
            }
            let Some(f) = relabel(&d.group, chars, &last) else {
                continue;
            };
            post = Some((f, last));
        }
        return Some(Lift {
            change,
            image,
            post,
        });
    }
    None
}

pub(super) fn append(
    category: &ModularCategory,
    witnesses: &Witnesses,
    claims: &[&ModularClaim],
    trace: &mut String,
    trace_names: &mut Vec<String>,
    trace_facts: &mut Vec<(usize, Fact)>,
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
        let Some(Lift {
            change,
            image,
            post,
        }) = discover(category, d, &witnesses.double_characters()?.ribbons, p)
        else {
            continue;
        };
        for import in [
            "import WeylLib.DoubleLiftScalar\n",
            "import WeylLib.DoubleAlgebraCertificate\n",
        ] {
            if !trace.contains(import) {
                trace.insert_str(0, import);
            }
        }
        let step = if post.is_some() {
            format!("{i}First")
        } else {
            i.to_string()
        };
        match &change {
            Change::Relabel(phi) => automorphism(&step, phi, p, trace, trace_names),
            Change::Fourier(labels) => fourier(&step, d.n, labels, &image, trace, trace_names),
            Change::Twist(twist) => {
                let import = "import WeylLib.DoubleLiftCocycleCertificate\n";
                if !trace.contains(import) {
                    trace.insert_str(0, import);
                }
                cocycle(&step, d.n, twist, &image, trace, trace_names);
            }
        }
        trace_facts.push((i, Fact::Lift));

        let action = transport::Action {
            claim: &step,
            image: &image,
            change: &change,
        };
        let mut transported = action.append(category, &d.group, claims, trace, trace_names)?;
        if let Some((phi, last)) = post {
            let step = format!("{i}Last");
            automorphism(&step, &phi, &last, trace, trace_names);
            let relabel = transport::Action {
                claim: &step,
                image: &last,
                change: &Change::Relabel(phi),
            };
            transported &= relabel.append(category, &d.group, claims, trace, trace_names)?;
            compose(
                category,
                claims,
                (&i.to_string(), action.claim, &step),
                (p, &image),
                transported,
                trace,
                trace_names,
            );
        }
        if transported {
            trace_facts.push((i, Fact::Transport));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lean::LeanProject;

    fn witnesses(c: &ModularCategory) -> Witnesses {
        Witnesses::new(c, &super::super::Table::of_category(c)).unwrap()
    }

    #[test]
    fn small_nonabelian_boundary_exchanges() {
        for group in [FinGroup::dihedral(5), FinGroup::alternating(4)] {
            let c = ModularCategory::from_quantum_double(group).unwrap();
            let duality = c.verify_duality("exchange", None).unwrap();
            let claim = ModularClaim::Symmetry(duality.perm);
            let mut facts = vec![];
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
        let mut facts = vec![];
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
theorem rejectIdentity : ¬ (∀ i b t, Dihedral.exchange Exchange0.chart data labelEquiv
    phi 2 i b t = data.χ i b t) := by decide +kernel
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
