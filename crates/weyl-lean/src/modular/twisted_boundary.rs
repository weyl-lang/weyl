//! Twisted doubles with monomial charges. Lean builds the simple objects in the actual
//! center of Vec_G^ω, checks S and T, and identifies the electric modules
//! via induction, the relative tensor product and all branching ranks.
//! For other pointed boundaries it checks braided subgroup multiplication
//! and computes the same data in the category of modules over that algebra.
mod lift;
mod monomial;
mod subgroup;
use super::{Certificate, Fact, ModularCategory, ModularClaim, Witnesses, entries};
use std::fmt::Write;
use weyl_num::Cyclotomic;
use weyl_topo::condensation::{ModularOrigin, VerifiedLagrangian};

/// Give each nonnegative index a fixed number of hexadecimal digits.
/// Looking up a cell then takes two primitive Nat operations in the kernel,
/// without traversing a recursively constructed array at every lookup.
fn packed(values: &[impl std::fmt::LowerHex]) -> String {
    let width = values
        .iter()
        .map(|v| format!("{v:x}").len())
        .max()
        .unwrap_or(1);
    let mut digits = String::with_capacity(width * values.len());
    for value in values.iter().rev() {
        write!(digits, "{value:0width$x}").unwrap();
    }
    if digits.is_empty() {
        digits.push('0');
    }
    let bits = width * 4;
    format!("fun i : Nat => Nat.shiftRight 0x{digits} (i * {bits}) % (2 ^ {bits})")
}

pub(super) fn with_rows(
    category: &ModularCategory,
    claims: &[&ModularClaim],
    witnesses: &Witnesses,
) -> Result<Vec<Certificate>, String> {
    let ModularOrigin::Twisted(d) = &category.origin else {
        return Ok(vec![]);
    };
    let rows = &witnesses.rows;
    let pointed = d.anyons.iter().all(|a| a.dim == 1);
    let size = d.group.order;
    let rank = d.n_anyons();
    let n = category.n;
    if (pointed && rank != size as usize * size as usize)
        || category.total_dim != Cyclotomic::from_i64(n, size.into())
        || category.dims.len() != rank
        || category
            .dims
            .iter()
            .zip(&d.anyons)
            .any(|(x, a)| *x != Cyclotomic::from_i64(n, a.dim.into()))
        || category.s.len() != rank
        || category.s.iter().any(|row| row.len() != rank)
        || category.t.len() != rank
    {
        return Err("inconsistent twisted double tables".into());
    }
    let roots: Vec<_> = (0..n).map(|k| Cyclotomic::root(n, i64::from(k))).collect();
    let mut source = String::from(if pointed {
        "import WeylLib.TwistedBoundary\n"
    } else {
        "import WeylLib.TwistedMonomialBoundary\nimport Mathlib.Tactic.FinCases\n"
    });
    super::double_trace::prelude(&mut source, &d.group, n);
    writeln!(
        source,
        r#"open CategoryTheory MonoidalCategory WeylLib.Cohomology
open WeylLib.Cohomology.TwistedDouble
abbrev I := Fin {rank}
def phases := {}
def links : Array Value := {}
def spins : Array Value := {}"#,
        packed(&d.omega.values),
        entries(n, rows.iter().flat_map(|row| &row.scaled))?,
        entries(n, &category.t)?
    )
    .unwrap();
    let mut fluxes = Vec::new();
    let mut characters = Vec::new();
    let mut products = Vec::new();
    if pointed {
        let ribbons = &witnesses.double_characters()?.ribbons;
        for (i, a) in d.anyons.iter().enumerate() {
            let g = d.classes[a.class][0];
            fluxes.push(g);
            for x in 0..size {
                let value = ribbons[i].coefficient(x, g);
                characters.push(
                    roots.iter().position(|z| z == &value).ok_or(
                        "projective character is not a root of unity in the specified field",
                    )?,
                );
            }
            products.extend(rows[i].pointed_products()?);
        }
        writeln!(
            source,
            r#"def fluxes := {}
def chars := {}
def products := {}
def data : PointedData Label I where
  phase a b c := phases ((a.id.val * {size} + b.id.val) * {size} + c.id.val) * {}
  flux i := ⟨Fin.ofNat {size} (fluxes i.val)⟩
  χ i x := chars (i.val * {size} + x.id.val)
  S i j := links[i.val * {rank} + j.val]!
  T i := spins[i.val]!
  product i j := Fin.ofNat {rank} (products (i.val * {rank} + j.val))"#,
            packed(&fluxes),
            packed(&characters),
            packed(&products),
            n / d.omega.den
        )
        .unwrap();
    } else if !monomial::append(d, rows, &roots, &mut source)? {
        return Ok(vec![]);
    }
    let checks = if pointed {
        "constructor <;> decide +kernel"
    } else {
        source.push_str("set_option Elab.async false\n");
        monomial::check_rows(&mut source, rank, n);
        "constructor <;> first | exact linkRows | decide +kernel"
    };
    writeln!(
        source,
        r#"theorem valid : data.Valid {n} phi := by
  {checks}
def zeta := Units.mk0 z (Complex.exp_ne_zero _)
theorem primitive : IsPrimitiveRoot (zeta:ℂ) {n} := Complex.isPrimitiveRoot_exp {n} (by decide)
theorem pos : 0 < phi.length := by decide +kernel
abbrev w := valid.twist primitive
abbrev X : I → TwistedDouble w := valid.X primitive"#
    )
    .unwrap();
    if pointed {
        source.push_str(
            r#"theorem realized : data.Realization z X :=
  valid.realized primitive relation pos (by
    rw [← Fintype.card_congr labelEquiv]; decide +kernel)
"#,
        );
    } else {
        source.push_str(
            r#"theorem realized : data.Realization z X fusion :=
  valid.realized primitive relation pos (by
    rw [← Fintype.card_congr labelEquiv]; decide +kernel) fusion rankRows
"#,
        );
    }
    source.push_str("#print axioms realized\n");
    let mut names = vec!["realized".into()];
    let mut facts: Vec<_> = (0..claims.len()).map(|i| (i, Fact::Traces)).collect();
    for (i, claim) in claims.iter().enumerate() {
        let ModularClaim::Lagrangian(a) = claim else {
            continue;
        };
        if a.multiplicities.len() != rank || a.quantum_dim != category.total_dim {
            return Err("invalid twisted boundary vector".into());
        }
        if a.multiplicities
            .iter()
            .zip(&d.anyons)
            .any(|(&v, a)| v != if a.class == 0 { a.dim } else { 0 })
        {
            if pointed
                && let Some(witness) =
                    subgroup::Witness::find(d, a, &products, &fluxes, &characters)?
            {
                if !source.starts_with("import WeylLib.TwistedSubgroupModules") {
                    source.insert_str(0, "import WeylLib.TwistedSubgroupModules\n");
                }
                witness.write(&mut source, i, n, a)?;
                names.push(format!("Subgroup{i}.multiplicity"));
                names.push(format!("Subgroup{i}.modules"));
                facts.extend([(i, Fact::Algebra), (i, Fact::Modules), (i, Fact::Branching)]);
            }
            continue;
        }
        writeln!(
            source,
            r#"def mult{i} (j : I) := (#{:?} : Array Nat)[j.val]!
theorem electric{i} : ∀ j, Module.finrank ℂ (X j ⟶ (Electric.algebra w).X) = mult{i} j :=
  valid.electric primitive mult{i} (by decide +kernel)
#print axioms electric{i}"#,
            a.multiplicities
        )
        .unwrap();
        names.push(format!("electric{i}"));
        facts.push((i, Fact::Algebra));

        let boundary = &a.boundary;
        let group = weyl_group::canonical_group_name(&d.group.name);
        if boundary.name != format!("Vec_omega({group})") || !boundary.branching_complete {
            continue;
        }
        if !source.contains("import WeylLib.TwistedBoundaryMonoidal\n") {
            source.insert_str(0, "import WeylLib.TwistedBoundaryMonoidal\n");
        }
        let (branches, rules) = boundary_tables(a, size as usize)?;
        writeln!(
            source,
            r#"def branch{i} (j : I) (g : Label) : Nat :=
  (#{branches:?} : Array Nat)[j.val * {size} + g.id.val]!
def fusion{i} (g h k : Label) : Nat :=
  (#{rules:?} : Array Nat)[(g.id.val * {size} + h.id.val) * {size} + k.id.val]!
theorem modules{i} : Electric.Concrete X branch{i} fusion{i} :=
  (valid.boundary primitive branch{i} fusion{i} (by decide +kernel) (by decide +kernel)).concrete
#print axioms modules{i}"#
        )
        .unwrap();
        names.push(format!("modules{i}"));
        facts.push((i, Fact::Modules));
        facts.push((i, Fact::Branching));
    }
    super::identities(rank, claims, &mut source, &mut names, &mut facts);
    if pointed {
        lift::Chart {
            d,
            category,
            flux: &fluxes,
            characters: &characters,
            products: &products,
        }
        .append(claims, &mut source, &mut names, &mut facts)?;
        super::obstruction::twisted(category, claims, &mut source, &mut names, &mut facts)?;
    } else {
        super::obstruction::monomial(category, claims, rows, &mut source, &mut names, &mut facts)?;
    }
    super::restriction::append(category, claims, &mut source, &mut names, &mut facts)?;
    source.push_str("end\n");
    Ok(vec![Certificate {
        source,
        names,
        facts,
    }])
}

fn boundary_tables(a: &VerifiedLagrangian, count: usize) -> Result<(Vec<u32>, Vec<u32>), String> {
    let boundary = &a.boundary;
    let rectangular = |rows: &[Vec<u32>], height| {
        rows.len() == height && rows.iter().all(|row| row.len() == count)
    };
    if boundary.simple_objects.len() != count
        || boundary.simple_dims.len() != count
        || boundary.simple_dims.iter().any(|x| !x.is_one())
        || boundary.non_invertible
        || boundary.algebra_multiplicities != a.multiplicities
        || !rectangular(&boundary.branching, a.multiplicities.len())
        || boundary.fusion_rules.len() != count
        || boundary.fusion_rules.iter().any(|m| !rectangular(m, count))
    {
        return Err("inconsistent pointed module data".into());
    }
    let branches = boundary
        .branching
        .iter()
        .flatten()
        .copied()
        .collect::<Vec<_>>();
    let rules = boundary
        .fusion_rules
        .iter()
        .flatten()
        .flatten()
        .copied()
        .collect::<Vec<_>>();
    Ok((branches, rules))
}

#[cfg(test)]
mod tests {
    use super::super::proofs;
    use super::*;
    use crate::lean::LeanProject;
    use weyl_group::FinGroup;

    #[test]
    fn double_semion_traces_and_electric_algebra() {
        let cat = ModularCategory::from_twisted_double(FinGroup::cyclic(2), &[1]).unwrap();
        let claim = ModularClaim::Lagrangian(Box::new(cat.lagrangians[0].clone()));
        let mut submitted = vec![0; cat.t.len()];
        submitted[0] = 1;
        submitted[cat.t.iter().position(|t| !t.is_one()).unwrap()] = 1;
        let forbidden = ModularClaim::NotLagrangian(submitted);
        let identity = ModularClaim::Symmetry((0..cat.t.len()).collect());
        let cert = proofs(&cat, &[&claim, &forbidden, &identity])
            .unwrap()
            .remove(0);
        assert!(cert.facts.contains(&(2, Fact::Lift)));
        assert!(cert.facts.contains(&(2, Fact::Transport)));
        assert!(cert.facts.contains(&(1, Fact::Obstruction)));
        assert!(cert.facts.contains(&(0, Fact::Traces)));
        assert!(cert.facts.contains(&(0, Fact::Algebra)));
        assert!(cert.facts.contains(&(0, Fact::Modules)));
        assert!(cert.facts.contains(&(0, Fact::Branching)));
        let lean = LeanProject::discover();
        if let Some(reason) = lean.unavailable() {
            eprintln!("skipped: {reason}");
            return;
        }
        lean.certify(&cert.source, &cert.names).unwrap();

        let mut altered = cat.lagrangians[0].clone();
        altered.boundary.branching[0][1] += 1;
        let bad = proofs(&cat, &[&ModularClaim::Lagrangian(Box::new(altered))])
            .unwrap()
            .remove(0);
        let error = lean.certify(&bad.source, &bad.names).unwrap_err();
        assert!(
            error.contains("decide") || error.contains("false"),
            "{error}"
        );

        // Swapping the spins at fixed flux-charge labels leaves the dimensions
        // unchanged, but the actual half-braidings cannot realize this table.
        let mut forged = cat;
        let i = forged.t.iter().position(|t| !t.is_one()).unwrap();
        let j = forged.t.iter().rposition(|t| !t.is_one()).unwrap();
        assert_ne!(forged.t[i], forged.t[j]);
        forged.t.swap(i, j);
        let bad = proofs(&forged, &[&claim]).unwrap().remove(0);
        let error = lean.certify(&bad.source, &bad.names).unwrap_err();
        assert!(
            error.contains("decide") || error.contains("false"),
            "{error}"
        );
    }

    #[test]
    fn cyclic_three_twisted_electric_modules() {
        electric_modules(FinGroup::cyclic(3), ModularClaim::NoExchange);
    }

    #[test]
    fn symmetric_three_twisted_electric_modules() {
        // Exchange the two non-vacuum electric charges of unequal dimensions.
        electric_modules(
            FinGroup::symmetric(3),
            ModularClaim::NotSymmetry(vec![0, 2, 1, 3, 4, 5, 6, 7]),
        );
    }

    fn subgroup_proof(cat: &ModularCategory) -> Certificate {
        let claims: Vec<_> = cat
            .lagrangians
            .iter()
            .skip(1)
            .map(|a| ModularClaim::Lagrangian(Box::new(a.clone())))
            .collect();
        assert!(!claims.is_empty());
        let cert = proofs(cat, &claims.iter().collect::<Vec<_>>())
            .unwrap()
            .remove(0);
        for i in 0..claims.len() {
            for fact in [Fact::Algebra, Fact::Traces, Fact::Modules, Fact::Branching] {
                assert!(
                    cert.facts.contains(&(i, fact)),
                    "claim {i}, missing {fact:?}"
                );
            }
        }
        cert
    }

    #[test]
    fn cyclic_four_twisted_subgroup_modules() {
        let cat = ModularCategory::from_twisted_double(FinGroup::cyclic(4), &[2]).unwrap();
        let cert = subgroup_proof(&cat);
        let lean = LeanProject::discover();
        if let Some(reason) = lean.unavailable() {
            eprintln!("skipped: {reason}");
            return;
        }
        lean.certify(&cert.source, &cert.names).unwrap();
    }

    #[test]
    fn klein_all_twisted_supports_have_witnesses() {
        let z = FinGroup::cyclic(2);
        let group = FinGroup::direct_product(&z, &z);
        let mut count = 0;
        for tag in 1..8 {
            let class = [tag & 1, (tag >> 1) & 1, tag >> 2];
            let cat = ModularCategory::from_twisted_double(group.clone(), &class).unwrap();
            if cat.lagrangians.len() > 1 {
                subgroup_proof(&cat);
                count += cat.lagrangians.len() - 1;
            }
        }
        // The three cyclic order-two subgroups each admit exactly three
        // nonzero twists whose restriction is trivial.
        assert_eq!(count, 9);
    }

    #[test]
    fn klein_twisted_subgroup_modules() {
        let z = FinGroup::cyclic(2);
        let group = FinGroup::direct_product(&z, &z);
        let cat = ModularCategory::from_twisted_double(group, &[1, 0, 0]).unwrap();
        let cert = subgroup_proof(&cat);
        let lean = LeanProject::discover();
        if let Some(reason) = lean.unavailable() {
            eprintln!("skipped: {reason}");
            return;
        }
        lean.certify(&cert.source, &cert.names).unwrap();
    }

    fn electric_modules(group: FinGroup, refusal: ModularClaim) {
        let cat = ModularCategory::from_twisted_double(group, &[1]).unwrap();
        let claim = ModularClaim::Lagrangian(Box::new(cat.lagrangians[0].clone()));
        let cert = proofs(&cat, &[&claim, &refusal]).unwrap().remove(0);
        assert!(cert.facts.contains(&(1, Fact::Restriction)));
        assert!(cert.facts.contains(&(0, Fact::Modules)));
        assert!(cert.facts.contains(&(0, Fact::Branching)));
        let lean = LeanProject::discover();
        if let Some(reason) = lean.unavailable() {
            eprintln!("skipped: {reason}");
            return;
        }
        lean.certify(&cert.source, &cert.names).unwrap();
    }
}
