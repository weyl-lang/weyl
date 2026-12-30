//! Additional witnesses for the strict pointed presentation of a cyclic double.
use super::{ModularCategory, ModularClaim, decide};
use std::fmt::Write;
use weyl_topo::condensation::CyclicCoordinates;

pub(super) fn append(
    source: &mut String,
    names: &mut Vec<String>,
    category: &ModularCategory,
    claims: &[&ModularClaim],
    cyclic: Option<&CyclicCoordinates>,
) {
    if cyclic.is_none()
        && !claims
            .iter()
            .any(|c| matches!(c, ModularClaim::Symmetry(_)))
    {
        return;
    }
    source.push_str(include_str!("../../../../lean/PointedCheck.lean"));
    if let Some(coords) = cyclic {
        let q = coords.fluxes().len();
        writeln!(
            source,
            "\ndef plane : Plane := ⟨{q}, #{:?}, #{:?}⟩",
            coords.fluxes(),
            coords.charges()
        )
        .unwrap();
        decide(
            source,
            names,
            "cyclicDouble".into(),
            "plane.presentation table",
        );
    }
    for (i, claim) in claims.iter().enumerate() {
        match claim {
            ModularClaim::Lagrangian(a) if cyclic.is_some() => {
                let v = &a.multiplicities;
                decide(
                    source,
                    names,
                    format!("algebra{i}"),
                    &format!("(plane.algebra table #{v:?} && Plane.splits table #{v:?})"),
                );
                if a.boundary.branching_complete {
                    decide(
                        source,
                        names,
                        format!("orbits{i}"),
                        &format!("Plane.orbits table #{v:?} boundary{i}"),
                    );
                }
            }
            ModularClaim::Symmetry(perm) => {
                let action = category.boundary_action(perm);
                let vectors = format!("#[{}]", super::restriction::listed(category));
                decide(
                    source,
                    names,
                    format!("boundaryAction{i}"),
                    &format!("table.boundaryAction #{perm:?} {vectors} #{action:?}"),
                );
                if cyclic.is_none() {
                    continue;
                }
                decide(
                    source,
                    names,
                    format!("transportAlgebras{i}"),
                    &format!("plane.transports table #{perm:?} {vectors}"),
                );
                let name = format!("pentagon{i}");
                writeln!(source, "theorem {name} : plane.Pentagon table #{perm:?} := plane.pentagon _ _ (by decide +kernel)\n#print axioms {name}").unwrap();
                names.push(name);
                for a in 0..category.dims.len() {
                    decide(
                        source,
                        names,
                        format!("lift{i}_{a}"),
                        &format!("plane.liftRow table #{perm:?} {a}"),
                    );
                }
            }
            _ => {}
        }
    }
}

use super::{Certificate, Fact, array, entries, entry};
use std::collections::BTreeMap;
use weyl_topo::condensation::BoundaryModuleCategory;

/// The cyclic proof is separate from the Std-only diagnostics. Its statements
/// use complex linear categories, finite gradings and actual tensor maps.
pub(super) fn proofs(
    category: &ModularCategory,
    claims: &[&ModularClaim],
    coords: &CyclicCoordinates,
    rows: &[super::ModularRow],
) -> Result<Vec<Certificate>, String> {
    let q = coords.fluxes().len();
    let n = category.n;
    let rank = category.dims.len();
    if n as usize != q
        || rank != q * q
        || category.s.len() != rank
        || category.s.iter().any(|r| r.len() != rank)
    {
        return Err("inconsistent cyclic double rank or field".into());
    }
    let fluxes = coords.fluxes();
    let charges = coords.charges();
    let products = rows
        .iter()
        .map(|r| r.pointed_products())
        .collect::<Result<Vec<_>, _>>()?;
    let product = array(products.iter().map(|row| format!("#{row:?}")));
    let inverse: Vec<_> = rows.iter().map(|r| r.dual).collect();
    let links = rows
        .iter()
        .map(|row| entries(n, &row.scaled))
        .collect::<Result<Vec<_>, _>>()?;
    let s = array(links);
    let roots = entries(n, (0..q).map(|j| &category.t[coords.index(1, j)]))?;
    let t = entries(n, &category.t)?;
    let dims = entries(n, &category.dims)?;
    let order = entry(n, &category.total_dim)?;
    let mut source = format!(
        r#"import WeylLib.Pointed
open CategoryTheory MonoidalCategory WeylLib.Pointed
open WeylLib.Topo.DoubleRep RibbonCheck
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 16384
abbrev q : ℕ := {q}
abbrev I := Fin {rank}
"#
    );
    crate::fusion::complex_field(&mut source, n);
    writeln!(
        source,
        r#"
def coords (i : I) : Lattice q :=
  (Multiplicative.ofAdd (((#{fluxes:?} : Array ℕ)[i.val / q]!) : ZMod q),
    Multiplicative.ofAdd (((#{charges:?} : Array ℕ)[i.val % q]!) : ZMod q))
abbrev P (i : I) : Z q := (charge (coords i)).obj
def prodIndex (i j : I) : I := (({product} : Array (Array I))[i.val]!)[j.val]!
def invIndex (i : I) : I := (#{inverse:?} : Array I)[i.val]!
def chart : Chart q I where
  c := Equiv.ofBijective coords (by
    apply (Fintype.bijective_iff_injective_and_card _).mpr
    exact ⟨by unfold Function.Injective; decide +kernel, by decide +kernel⟩)
  product := prodIndex
  product_eq := by decide +kernel
def links (i j : I) : Value := (({s} : Array (Array Value))[i.val]!)[j.val]!
def spins (i : I) : Value := ({t} : Array Value)[i.val]!
def dims (i : I) : Value := ({dims} : Array Value)[i.val]!
def total : Value := {order}
def values (k : ℕ) : Value := ({roots} : Array Value)[k]!
theorem measured : Measured chart phi links spins := by
  apply measuredBy values <;> decide +kernel
def realized := WeylLib.Pointed.traces relation (by decide +kernel) measured
def fusionRealized := WeylLib.Pointed.fusionPresentation chart
def dimensionRealized := WeylLib.Pointed.dimensions chart phi dims total
  (by decide +kernel) (by decide +kernel)
"#
    )
    .unwrap();
    let mut names = ["realized", "fusionRealized", "dimensionRealized"]
        .map(String::from)
        .to_vec();
    let mut facts = super::Obligations::default();
    for (name, context) in [
        ("realized", crate::modular::Context::CyclicTrace),
        ("fusionRealized", crate::modular::Context::CyclicFusion),
        (
            "dimensionRealized",
            crate::modular::Context::CyclicDimension,
        ),
    ] {
        facts.certify_many(&mut source, 0..claims.len(), Fact::Traces, name, context);
    }
    let mut supports = BTreeMap::new();
    let registered = super::provenance::registered(category, claims)?;
    for (i, claim) in claims.iter().enumerate() {
        match claim {
            ModularClaim::Lagrangian(a) => {
                let h = support(&mut source, &mut names, &mut supports, &a.multiplicities);
                facts.certify(
                    &mut source,
                    i,
                    Fact::Algebra,
                    format!("condensation{h}"),
                    crate::modular::Context::Support(h),
                );
                if a.boundary.branching_complete {
                    modules(&mut source, &mut names, i, h, rank, &a.boundary)?;
                    // A cyclic group has one subgroup of each possible order. Bind
                    // its name to the inducing pair before Lean checks that subgroup
                    // and its annihilator in the coordinate chart.
                    if let Some((subgroup, _)) = &a.subgroup_witness
                        && registered.iter().any(|r| r.matches(a))
                    {
                        let width = subgroup.len();
                        writeln!(
                            source,
                            r#"theorem identified{i} (a : I) : coords a ∈ support{h}.subgroup ↔
    q / {width} ∣ (coords a).1.toAdd.val ∧ {width} ∣ (coords a).2.toAdd.val := by
  have e : ∀ x, mult{h} x = 1 ↔
      q / {width} ∣ (coords x).1.toAdd.val ∧ {width} ∣ (coords x).2.toAdd.val := by decide +kernel
  exact (support{h}.mem a).trans (e a)"#
                        )
                        .unwrap();
                        names.push(format!("identified{i}"));
                        facts.certify(
                            &mut source,
                            i,
                            Fact::Modules,
                            format!("modules{i}"),
                            crate::modular::Context::Support(h),
                        );
                    }
                    facts.certify(
                        &mut source,
                        i,
                        Fact::Branching,
                        format!("branching{i}"),
                        crate::modular::Context::Support(h),
                    );
                }
            }
            ModularClaim::Symmetry(perm) => {
                if perm.len() != rank || perm.iter().any(|&j| j >= rank) {
                    return Err("cyclic symmetry outside the simple-object table".into());
                }
                let u = coords.coordinates(perm[coords.index(1, 0)]).1
                    * coords.coordinates(perm[coords.index(0, 1)]).0
                    % q;
                writeln!(
                    source,
                    r#"
def perm{i} (a : I) : I := (#{perm:?} : Array I)[a.val]!
def sym{i} : chart.Symmetry perm{i} where
  injective := by unfold Function.Injective; decide +kernel
  multiplicative := by decide +kernel
  u := {u}
  square := by decide +kernel
def lift{i} := WeylLib.Pointed.braidedPresentation sym{i}
"#
                )
                .unwrap();
                names.push(format!("lift{i}"));
                facts.certify(
                    &mut source,
                    i,
                    Fact::Lift,
                    format!("lift{i}"),
                    crate::modular::Context::Cyclic,
                );
                let action = category.boundary_action(perm);
                let mut transports = vec![];
                for (j, &target) in action.iter().enumerate() {
                    let Some(dst) = category.lagrangians.get(target) else {
                        continue;
                    };
                    let a = support(
                        &mut source,
                        &mut names,
                        &mut supports,
                        &category.lagrangians[j].multiplicities,
                    );
                    let b = support(&mut source, &mut names, &mut supports, &dst.multiplicities);
                    writeln!(source,r#"def transport{i}_{j} := WeylLib.Pointed.transport sym{i} support{a} support{b}
  (by decide +kernel) (by decide +kernel)"#).unwrap();
                    names.push(format!("transport{i}_{j}"));
                    transports.push((a, b));
                }
                if transports.len() == action.len() {
                    for (j, (a, b)) in transports.into_iter().enumerate() {
                        facts.certify(
                            &mut source,
                            i,
                            Fact::Transport,
                            format!("transport{i}_{j}"),
                            crate::modular::Context::CyclicTransport(a, b),
                        );
                    }
                }
            }
            _ => {}
        }
    }
    for name in &names {
        writeln!(source, "#print axioms {name}").unwrap();
    }
    super::obstruction::pointed(category, claims, &mut source, &mut names, &mut facts)?;
    super::restriction::append(category, claims, &mut source, &mut names, &mut facts)?;
    source.push_str("end\n");
    Ok(vec![Certificate::witness(source, names, facts)?])
}

fn support(
    source: &mut String,
    names: &mut Vec<String>,
    supports: &mut BTreeMap<Vec<u32>, usize>,
    v: &[u32],
) -> usize {
    if let Some(&index) = supports.get(v) {
        return index;
    }
    let k = supports.len();
    supports.insert(v.to_vec(), k);
    let elements = v
        .iter()
        .enumerate()
        .filter_map(|(i, &n)| (n == 1).then_some(i))
        .collect::<Vec<_>>();
    writeln!(
        source,
        r#"
def mult{k} (i : I) : ℕ := (#{v:?} : Array ℕ)[i.val]!
def support{k} : chart.Support mult{k} where
  id := 0
  unit := by decide +kernel
  contains := by decide +kernel
  inv := invIndex
  inverse := by decide +kernel
  inverse_mem := by decide +kernel
  closed := by decide +kernel
  isotropic := by decide +kernel
  bound := by decide +kernel
  enum x := (#{elements:?} : Array I)[x.val]!
  injective := by unfold Function.Injective; decide +kernel
  range := by decide +kernel
def condensation{k} := WeylLib.Pointed.condensation support{k}
"#
    )
    .unwrap();
    names.push(format!("condensation{k}"));
    k
}

fn modules(
    source: &mut String,
    names: &mut Vec<String>,
    i: usize,
    h: usize,
    rank: usize,
    b: &BoundaryModuleCategory,
) -> Result<(), String> {
    let size = b.simple_dims.len();
    if size == 0
        || b.simple_objects.len() != size
        || b.branching.len() != rank
        || b.branching.iter().any(|row| row.len() != size)
        || b.fusion_rules.len() != size
        || b.fusion_rules
            .iter()
            .any(|rows| rows.len() != size || rows.iter().any(|r| r.len() != size))
    {
        return Err("inconsistent pointed boundary table shape".into());
    }
    let first = |row: &Vec<u32>| {
        row.iter()
            .position(|&m| m == 1)
            .ok_or("missing image of a pointed simple")
    };
    let image = b
        .branching
        .iter()
        .map(first)
        .collect::<Result<Vec<_>, _>>()?;
    let rep = (0..size)
        .map(|j| {
            image
                .iter()
                .position(|&x| x == j)
                .ok_or("unreached boundary simple")
        })
        .collect::<Result<Vec<_>, _>>()?;
    let product = b
        .fusion_rules
        .iter()
        .flatten()
        .map(first)
        .collect::<Result<Vec<_>, _>>()?;
    let branch = array(b.branching.iter().map(|r| format!("#{r:?}")));
    let ring = array(b.fusion_rules.iter().flatten().map(|r| format!("#{r:?}")));
    writeln!(
        source,
        r#"
abbrev B{i} := Fin {size}
def image{i} (a : I) : B{i} := (#{image:?} : Array B{i})[a.val]!
def tensor{i} (x y : B{i}) : B{i} := (#{product:?} : Array B{i})[x.val*{size}+y.val]!
def branches{i} (a : I) (x : B{i}) : ℕ := (({branch} : Array (Array ℕ))[a.val]!)[x.val]!
def fusion{i} (x y z : B{i}) : ℕ :=
  (({ring} : Array (Array ℕ))[x.val*{size}+y.val]!)[z.val]!
def section{i} : support{h}.Branch image{i} tensor{i} where
  rep x := (#{rep:?} : Array I)[x.val]!
  hit := by decide +kernel
  fiber := by decide +kernel
  tensor := by decide +kernel
theorem branchEntries{i} : ∀ a x, branches{i} a x = if image{i} a = x then 1 else 0 := by
  decide +kernel
theorem fusionEntries{i} : ∀ x y z, fusion{i} x y z = if tensor{i} x y = z then 1 else 0 := by
  decide +kernel
def branching{i} := WeylLib.Pointed.Chart.Support.branching section{i} branches{i} fusion{i}
  branchEntries{i} fusionEntries{i}
def modules{i} := WeylLib.Pointed.boundary section{i} branches{i} fusion{i}
  branchEntries{i} fusionEntries{i}
"#
    )
    .unwrap();
    names.push(format!("branching{i}"));
    names.push(format!("modules{i}"));
    Ok(())
}
