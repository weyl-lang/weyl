//! From subgroup witnesses and simple characters to Lagrangian algebras.
//! The certificate shares the labelling and character table of double_trace.
use super::{Fact, ModularCategory, ModularClaim};
use std::fmt::Write;
use weyl_topo::condensation::{GroupBoundaryKind, ModularOrigin, VerifiedLagrangian};
use weyl_topo::double::DoubleCharacters;

pub(super) fn append(
    category: &ModularCategory,
    claims: &[&ModularClaim],
    source: &mut String,
    names: &mut Vec<String>,
    facts: &mut crate::modular::Obligations,
) -> Result<(), String> {
    let ModularOrigin::Double(double) = &category.origin else {
        return Ok(());
    };
    let registered = super::provenance::registered(category, claims)?;
    let mut seen: Vec<(&VerifiedLagrangian, usize, bool)> = Vec::new();
    let mut hecke = false;
    for (i, claim) in claims.iter().enumerate() {
        let ModularClaim::Lagrangian(a) = claim else {
            continue;
        };
        let kind = registered
            .iter()
            .find(|entry| entry.matches(a))
            .map(|entry| entry.kind);
        let module_proof = kind.map(|kind| match kind {
            GroupBoundaryKind::Electric => (
                "VecG Label",
                "Electric.tensorEquivalence (B := data) (by intro h; exact Subtype.ext ((by decide +kernel : ∀ x : Label, member x = true → x = 1) h.val h.property))",
            ),
            GroupBoundaryKind::Magnetic => (
                "RepG Label",
                "Magnetic.tensorEquivalence (B := data) (by change ∀ x : Label, member x = true; decide +kernel)",
            ),
            GroupBoundaryKind::Hecke => {
                hecke = true;
                ("Hecke data", "Hecke.tensorEquivalence data")
            }
        });
        let (id, branching) =
            if let Some((_, id, checked)) = seen.iter().find(|(prev, ..)| prev.same_boundary(a)) {
                (*id, *checked)
            } else {
                witness(double.group.order, category.n, i, a, source, names)?;
                if let Some((target, proof)) = module_proof {
                    writeln!(
                        source,
                        r#"
namespace Induced{i}
open CategoryTheory WeylLib.Topo.DoubleRep.BoundaryData
theorem modules : Nonempty (MonoidalEquivalence data ({target})) :=
  ⟨{proof}⟩
end Induced{i}
#print axioms Induced{i}.modules"#,
                    )
                    .unwrap();
                    names.push(format!("Induced{i}.modules"));
                }
                let checked = branch_witness(i, double, a, source, names).is_some();
                seen.push((a.as_ref(), i, checked));
                (i, checked)
            };
        facts.certify(
            source,
            i,
            Fact::Algebra,
            format!("Induced{id}.multiplicities"),
            crate::modular::Context::Induced(id),
        );
        if branching {
            facts.certify(
                source,
                i,
                Fact::Branching,
                format!("Induced{id}.branching"),
                crate::modular::Context::Induced(id),
            );
        }
        if let Some(kind) = kind {
            facts.certify(
                source,
                i,
                Fact::Modules,
                format!("Induced{id}.modules"),
                crate::modular::Context::DoubleModules(id, kind),
            );
        }
    }
    if hecke {
        // For the intermediate subgroup model, audit the balanced tensor
        // description in addition to the transported monoidal equivalence.
        for law in [
            "π_balanced",
            "universal",
            "π_grade",
            "π_act",
            "π_left",
            "π_assoc",
            "π_leftUnit",
            "π_rightUnit",
        ] {
            let name = format!("WeylLib.Topo.DoubleRep.BoundaryData.Hecke.{law}");
            writeln!(source, "#print axioms {name}").unwrap();
            names.push(name);
        }
    }
    Ok(())
}

pub(super) fn witness(
    m: u32,
    n: u32,
    i: usize,
    algebra: &VerifiedLagrangian,
    source: &mut String,
    names: &mut Vec<String>,
) -> Result<(), String> {
    let (k, psi) = algebra
        .subgroup_witness
        .as_ref()
        .ok_or("missing inducing subgroup")?;
    let d = psi.den;
    let order = k.len();
    if !psi.is_cochain_on(order) || k.iter().any(|&x| x >= m) {
        return Err("malformed subgroup-cocycle witness".into());
    }
    let mut mem = vec![false; m as usize];
    // Express ψ in n·d-th roots so even noncommuting pairs may use
    // phases outside the character field. The ratio is checked in Lean.
    let mut f = vec![0u64; (m * m) as usize];
    for (x, &a) in k.iter().enumerate() {
        mem[a as usize] = true;
        for (y, &b) in k.iter().enumerate() {
            f[(a * m + b) as usize] = u64::from(n) * u64::from(psi.values[x * order + y]);
        }
    }
    let v = &algebra.multiplicities;
    writeln!(
        source,
        r#"
namespace Induced{i}
open WeylLib.Topo.DoubleRep

def member (x : Label) := (#{mem:?} : Array Bool)[x.id.val]!
def H : Subgroup Label where
  carrier := {{x | member x = true}}
  one_mem' := by decide +kernel
  mul_mem' := by decide +kernel
  inv_mem' := by decide +kernel

local instance : DecidablePred (· ∈ H) :=
  fun x => inferInstanceAs (Decidable (member x = true))

def f (a b : Label) : Nat := (#{f:?} : Array Nat)[a.id.val * {m} + b.id.val]!
def p (a b : Label) := ((f a b + {n} * {d} - f b a) % ({n} * {d})) / {d}
def v (i : I) : Nat := (#{v:?} : Array Nat)[i.val]!

theorem norm : ∀ a, a ∈ H → f 1 a = 0 := by decide +kernel
theorem cocycle : ∀ a b k, a ∈ H → b ∈ H → k ∈ H →
    (f a b + f (a*b) k) % ({n}*{d}) = (f b k + f a (b*k)) % ({n}*{d}) := by decide +kernel

noncomputable def data := BoundaryData.ofTable H {n} {d} (by decide) (by decide) f norm cocycle

theorem multiplicities :
    ∃ R : traceTable.Realization, ∀ j, data.A.multiplicity (R.labels j) = v j := by
  obtain ⟨R⟩ := realized
  exact ⟨R, BoundaryData.certify H {n} {d} (by decide) (by decide) f norm cocycle
    p (by decide +kernel) labelEquiv (phi := phi) relation (by decide +kernel)
    chi (by decide +kernel) R (by intros; rfl) v {order} (by decide +kernel)
    (by decide +kernel)⟩
end Induced{i}
#print axioms Induced{i}.multiplicities"#
    )
    .unwrap();
    names.push(format!("Induced{i}.multiplicities"));
    Ok(())
}

// Equal columns have the same profile on all bulk objects. Look for a bulk
// row isolating each profile. Lean verifies all indicators, profile sizes,
// the Gram matrix and the identification with actual simple modules.
fn branch_witness(
    i: usize,
    double: &DoubleCharacters,
    algebra: &VerifiedLagrangian,
    source: &mut String,
    names: &mut Vec<String>,
) -> Option<()> {
    let b = &algebra.boundary;
    let rows = &b.branching;
    let width = b.simple_objects.len();
    if !b.branching_complete
        || width == 0
        || rows.len() != double.n_anyons()
        || rows.iter().any(|r| r.len() != width)
    {
        return None;
    }
    let mut reps = Vec::new();
    let mut classes = Vec::with_capacity(width);
    for j in 0..width {
        let index = reps
            .iter()
            .position(|&t| rows.iter().all(|r| r[j] == r[t]))
            .unwrap_or_else(|| {
                reps.push(j);
                reps.len() - 1
            });
        classes.push(index);
    }
    let k = reps.len();
    let indicators = (0..k)
        .map(|t| {
            rows.iter().position(|r| {
                r.iter()
                    .zip(&classes)
                    .all(|(&n, &c)| n == u32::from(t == c))
            })
        })
        .collect::<Option<Vec<_>>>();
    let pointed = b.simple_dims.len() == width && b.simple_dims.iter().all(|d| d.is_one());
    let (data, proof) = if let Some(anchors) = indicators {
        let data = format!(
            r#"def anchor (t : Fin {k}) := (#{anchors:?} : Array I)[t.val]!
def cls (j : Fin {width}) := (#{classes:?} : Array (Fin {k}))[j.val]!
def profile (i : I) (t : Fin {k}) := branch i ((#{reps:?} : Array (Fin {width}))[t.val]!)"#
        );
        let small = (0..k).all(|t| classes.iter().filter(|&&x| x == t).count() <= 3);
        let proof = if small {
            "R.branching data v h branch anchor cls profile
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)"
                .to_owned()
        } else if pointed {
            // Commuting stabilizer operators give a dimension upper bound
            // that forces even a long row of identical profiles to be binary.
            let (h, mu) = algebra.subgroup_witness.as_ref()?;
            let g = &double.group;
            if !h.iter().all(|&x| h.iter().all(|&y| g.commute(x, y)))
                || !(0..g.order).all(|x| g.conjugate_subgroup(h, x) == *h)
            {
                return None;
            }
            let n = double.n;
            let d = mu.den;
            format!(
                "R.normalBranching data v h branch anchor cls profile
    (by decide +kernel) (by decide +kernel) (by decide +kernel)
    {width} ((Fintype.card_congr labelEquiv).symm.trans (Fintype.card_fin _)) (by decide +kernel)
    (TraceTable.Realization.stabilizers data ({n}*{d}) f (BoundaryData.root ({n}*{d}))
      (BoundaryData.power_root (by decide)) (by intros; rfl)
      (by decide +kernel) (by decide +kernel) (by decide +kernel))"
            )
        } else {
            return None;
        };
        (data, proof)
    } else if !pointed {
        orbit_witness(double, algebra)?
    } else {
        // A central subgroup can produce a pointed module category in which
        // some isolated rows consist of several copies of one simple. The
        // rank lower bound and all column weights are checked inside Lean.
        if k != width {
            return None;
        }
        let anchors = (0..width)
            .map(|j| {
                rows.iter()
                    .position(|r| r.iter().enumerate().all(|(l, &n)| (n != 0) == (l == j)))
            })
            .collect::<Option<Vec<_>>>()?;
        (
            format!(
                r#"def anchor (j : Fin {width}) := (#{anchors:?} : Array I)[j.val]!
def copies (j : Fin {width}) := branch (anchor j) j"#
            ),
            format!(
                "R.pointedBranching data v h branch anchor copies
    (by decide +kernel) {width} ((Fintype.card_congr labelEquiv).symm.trans (Fintype.card_fin _))
    (by decide +kernel) (by decide +kernel) (by decide +kernel)"
            ),
        )
    };
    let values = super::array(rows.iter().map(|r| format!("#{r:?}")));
    writeln!(
        source,
        r#"
namespace Induced{i}
open WeylLib.Topo.DoubleRep
local instance : DecidablePred (· ∈ data.H) :=
  fun x => inferInstanceAs (Decidable (member x = true))
def branch (i : I) (j : Fin {width}) : Nat :=
  (({values} : Array (Array Nat))[i.val]!)[j.val]!
{data}
theorem fromMultiplicity (R : traceTable.Realization)
    (h : ∀ j, data.A.multiplicity (R.labels j) = v j) : Nonempty (data.Branching R branch) :=
  {proof}
theorem branching : ∃ R : traceTable.Realization,
    (∀ j, data.A.multiplicity (R.labels j) = v j) ∧ Nonempty (data.Branching R branch) := by
  obtain ⟨R,h⟩ := multiplicities
  exact ⟨R,h,fromMultiplicity R h⟩
end Induced{i}
#print axioms Induced{i}.branching"#
    )
    .unwrap();
    names.push(format!("Induced{i}.branching"));
    Some(())
}

// Subtracting the vacuum column can expose isolated rows. For a column of
// dimension n > 1, supply n distinct left cosets in the double coset of a
// flux detected by the anchor. Lean checks them for every conjugate.
fn orbit_witness(
    double: &DoubleCharacters,
    algebra: &VerifiedLagrangian,
) -> Option<(String, String)> {
    let g = &double.group;
    let (h, _) = algebra.subgroup_witness.as_ref()?;
    let b = &algebra.boundary;
    let width = b.simple_objects.len();
    let rows = &b.branching;
    if rows.first()?.first()? != &1
        || rows[0][1..].iter().any(|&v| v != 0)
        || b.simple_dims.len() != width
    {
        return None;
    }
    let mut anchors = vec![];
    let mut dimensions = vec![];
    let mut fluxes = vec![];
    let mut moves = vec![];
    let size = g.order;
    for (j, dim) in b.simple_dims.iter().enumerate() {
        let n = dim.as_rational()?.as_u32()?;
        if n == 0 || n > size {
            return None;
        }
        let i = rows.iter().position(|r| {
            r[j] > 0
                && r.iter()
                    .enumerate()
                    .all(|(k, &x)| k == 0 || k == j || x == 0)
        })?;
        dimensions.push(n);
        anchors.push(i);
        if n == 1 {
            fluxes.push(0);
            moves.push("#[]".to_string());
            continue;
        }
        let x = *double.classes.get(double.anyons[i].class)?.first()?;
        let label = &double.anyons[i];
        if double.centralizers[label.class].table.degree(label.irrep) != 1 {
            return None;
        }
        fluxes.push(x);
        let mut block = vec![];
        for t in 0..size {
            let a = g.conjugate(x, g.inverse(t));
            let mut reps = vec![];
            for &u in h {
                if reps
                    .iter()
                    .all(|&w| !h.contains(&g.conjugate(g.multiply(u, g.inverse(w)), a)))
                {
                    reps.push(u);
                    if reps.len() == n as usize {
                        break;
                    }
                }
            }
            if reps.len() != n as usize {
                return None;
            }
            block.push(format!("#{reps:?}"));
        }
        moves.push(super::array(block));
    }
    let moves = super::array(moves);
    Some((
        format!(
            r#"def anchor (j : Fin {width}) := (#{anchors:?} : Array I)[j.val]!
def copies (j : Fin {width}) := branch (anchor j) j
def pivot (j : Fin {width}) := if j.val == 0 then 0 else branch (anchor j) 0
def degree (j : Fin {width}) := (#{dimensions:?} : Array Nat)[j.val]!
def flux (j : Fin {width}) : Label := ⟨(#{fluxes:?} : Array (Fin {size}))[j.val]!⟩
def move (j : Fin {width}) (t : Label) (k : Fin (degree j)) : Label :=
  ⟨((({moves} : Array (Array (Array (Fin {size}))))[j.val]!)[t.id.val]!)[k.val]!⟩
theorem traceSupport : ∀ j, degree j ≠ 1 → traceTable.χ (anchor j) (flux j) 1 ≠ 0 := by
  have h : ∀ j, degree j ≠ 1 → chi (anchor j) (flux j) 1 = BoundaryData.one phi := by decide +kernel
  intro j hj
  change Scalar.eval z (chi (anchor j) (flux j) 1) ≠ 0
  rw [h j hj,BoundaryData.one_eval]
  exact one_ne_zero"#
        ),
        format!(
            "R.orbitBranching data v h branch anchor copies pivot 0 degree flux move
    (by decide +kernel) {size} ((Fintype.card_congr labelEquiv).symm.trans (Fintype.card_fin _))
    (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (by decide +kernel) (by decide +kernel) traceSupport (by decide +kernel) (by decide +kernel)"
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use weyl_group::FinGroup;

    fn all_boundaries(group: FinGroup) -> (ModularCategory, super::super::Certificate) {
        let c = ModularCategory::from_quantum_double(group).unwrap();
        let claims: Vec<_> = c
            .lagrangians
            .iter()
            .cloned()
            .map(|a| ModularClaim::Lagrangian(Box::new(a)))
            .collect();
        let cases = claims.iter().collect::<Vec<_>>();
        let cert = super::super::proofs(&c, &cases).unwrap().remove(0);
        (c, cert)
    }

    #[test]
    fn nonabelian_subgroup_certificates_cover_all_classes() {
        for (group, count) in [
            (FinGroup::dihedral(5), 4),
            (FinGroup::quaternion(), 6),
            (FinGroup::alternating(4), 7),
            (
                FinGroup::direct_product(&FinGroup::symmetric(3), &FinGroup::cyclic(2)),
                12,
            ),
        ] {
            let name = group.name.clone();
            let (c, cert) = all_boundaries(group);
            assert_eq!(c.lagrangians.len(), count, "{name}");
            for (i, a) in c.lagrangians.iter().enumerate() {
                assert!(a.boundary.branching_complete);
                for f in [Fact::Algebra, Fact::Modules, Fact::Traces, Fact::Branching] {
                    assert!(cert.facts.contains(&(i, f)), "{name} {} {f:?}", a.label);
                }
            }
        }
    }

    // Check the row-recovery implications in isolation. The hypotheses are
    // explicit theorem parameters and the complete certificates apply them
    // to the proofs of realization and multiplicity generated upstream.
    #[test]
    fn kernel_recovers_large_and_non_normal_profiles() {
        let project = crate::lean::LeanProject::discover();
        if let Some(reason) = project.unavailable() {
            eprintln!("skipped: {reason}");
            return;
        }
        for (group, count) in [(FinGroup::dihedral(5), 2), (FinGroup::alternating(4), 4)] {
            let (c, cert) = all_boundaries(group);
            let (prelude, _) = cert.source.split_once("theorem valid :").unwrap();
            let mut script = prelude.to_owned();
            let mut names = vec![];
            for i in 0..c.lagrangians.len() {
                let scope = format!("namespace Induced{i}\n");
                let mut blocks = cert.source.split(&scope).skip(1);
                let (subgroup, _) = blocks
                    .next()
                    .unwrap()
                    .split_once("theorem multiplicities")
                    .unwrap();
                let branch = blocks
                    .find(|s| s.starts_with("open WeylLib.Topo.DoubleRep\nlocal instance"))
                    .unwrap();
                let (rows, _) = branch.split_once("theorem branching").unwrap();
                if !rows.contains("R.normalBranching") && !rows.contains("R.orbitBranching") {
                    continue;
                }
                let name = format!("Induced{i}.fromMultiplicity");
                writeln!(script,"{scope}{subgroup}end Induced{i}\n{scope}{rows}end Induced{i}\n#print axioms {name}").unwrap();
                names.push(name);
            }
            assert_eq!(names.len(), count);
            script.push_str("end\n");
            project.certify(&script, &names).unwrap();
        }
    }

    #[test]
    fn module_names_bind_subgroups_cocycles_and_ordinals() {
        let z = FinGroup::cyclic(2);
        let mut c = ModularCategory::from_quantum_double(FinGroup::direct_product(&z, &z)).unwrap();
        let mut cases = c.lagrangians.clone();
        let valid = cases.len();
        let order_two: Vec<_> = c
            .lagrangians
            .iter()
            .filter(|a| a.subgroup_witness.as_ref().unwrap().0.len() == 2)
            .collect();
        assert_eq!(order_two.len(), 3);

        let mut mislabeled = order_two[0].clone();
        mislabeled.boundary.name = order_two[1].boundary.name.clone();
        cases.push(mislabeled);
        let mut wrong_pair = order_two[0].clone();
        wrong_pair.subgroup_witness = order_two[1].subgroup_witness.clone();
        cases.push(wrong_pair);
        let mut forged_alias = order_two[0].clone();
        forged_alias.aliases.push("A_m".into());
        cases.push(forged_alias);
        let mut forged_label = order_two[0].clone();
        forged_label.label = order_two[2].label.clone();
        cases.push(forged_label);
        let mut twisted = c
            .lagrangians
            .iter()
            .find(|a| !a.subgroup_witness.as_ref().unwrap().1.is_trivial())
            .unwrap()
            .clone();
        let mut wrong_cocycle = c
            .lagrangians
            .iter()
            .find(|a| a.label == "A_Rep")
            .unwrap()
            .clone();
        wrong_cocycle.subgroup_witness.as_mut().unwrap().1 =
            twisted.subgroup_witness.as_ref().unwrap().1.clone();
        cases.push(wrong_cocycle);
        twisted.boundary.name = "Mod(H=4, w=[99] <= Z2xZ2)".into();
        cases.push(twisted.clone());
        twisted.boundary.name = "Rep(Z2xZ2)".into();
        cases.push(twisted);

        // The editable candidate list cannot vouch for a forged registration.
        c.lagrangians = cases;
        let claims: Vec<_> = c
            .lagrangians
            .iter()
            .cloned()
            .map(|a| ModularClaim::Lagrangian(Box::new(a)))
            .collect();
        let mut facts = crate::modular::Obligations::default();
        append(
            &c,
            &claims.iter().collect::<Vec<_>>(),
            &mut String::new(),
            &mut Vec::new(),
            &mut facts,
        )
        .unwrap();
        for (i, a) in c.lagrangians.iter().enumerate() {
            assert_eq!(
                facts.contains(&(i, Fact::Modules)),
                i < valid,
                "{}",
                a.label
            );
        }
    }
}
