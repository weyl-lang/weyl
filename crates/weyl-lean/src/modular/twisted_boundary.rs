//! Twisted doubles with pointed, monomial or matrix charges. Lean builds the simple objects in the actual
//! center of Vec_G^ω, checks S and T, and identifies the electric modules
//! via induction, the relative tensor product and all branching ranks.
//! For other pointed boundaries it checks braided subgroup multiplication
//! and computes the same data in the category of modules over that algebra.
mod duality;
mod emit;
mod gauge;
mod intertwiner;
mod lift;
mod matrix;
mod monomial;
mod stabilizer;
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

use emit::DualEncoding;
pub(super) use emit::Emit;
use weyl_topo::{
    lift::{self as search, is_permutation},
    twisted_double::TwistedCharacters,
};
/// Which realization theorem the twisted-double Lean file emits for `X`.
#[derive(Clone, Copy)]
pub(super) enum RealizationForm {
    Pointed,
    MonomialIntrinsic(u32),
    MatrixSpectrum,
    FullFusion,
}
fn valid(source: &mut String, n: u32, checks: &str) {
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
}
pub(super) fn with_rows(
    category: &ModularCategory,
    claims: &[&ModularClaim],
    witnesses: &Witnesses,
) -> Result<Vec<Certificate>, String> {
    certificate(category, claims, witnesses, BasisChoice::Auto)
}

fn channels(rows: &[super::ModularRow]) -> String {
    let rank = rows.len();
    let mut channels = vec![0; rank.pow(3)];
    for (i, row) in rows.iter().enumerate() {
        for (j, product) in row.products.iter().enumerate() {
            for &(k, m) in product {
                channels[(i * rank + j) * rank + k] = m;
            }
        }
    }
    packed(&channels)
}

enum BasisChoice {
    Auto,
    /// Exercise the general basis on small examples even when inducing lines exist.
    #[cfg(test)]
    Matrix,
}

fn certificate(
    category: &ModularCategory,
    claims: &[&ModularClaim],
    witnesses: &Witnesses,
    choice: BasisChoice,
) -> Result<Vec<Certificate>, String> {
    let ModularOrigin::Twisted(d) = &category.origin else {
        return Ok(vec![]);
    };
    let rows = &witnesses.rows;
    let pointed = d.anyons.iter().all(|a| a.dim == 1);
    let size = d.group.order;
    let rank = d.n_anyons();
    let n = category.n;
    if n != d.n
        || (pointed && rank != size as usize * size as usize)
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
        valid(&mut source, n, "constructor <;> decide +kernel");
        let chart = lift::Chart {
            d,
            category,
            flux: &fluxes,
            characters: &characters,
            products: &products,
        };
        let (mut names, mut facts) = boundaries(
            &mut source,
            d,
            category,
            claims,
            RealizationForm::Pointed,
            "",
            Some(&chart),
        )?;
        chart.append(claims, &mut source, &mut names, &mut facts)?;
        super::obstruction::twisted(category, claims, &mut source, &mut names, &mut facts)?;
        finish(category, claims, source, names, facts)
    } else if matches!(choice, BasisChoice::Auto)
        && let Some(table) = search::monomial::induce(d, &roots)?
    {
        monomial::append(d, rows, &table, &mut source);
        non_pointed(d, category, claims, rows, &table, source)
    } else {
        let table = search::Matrix::induce(d)?;
        matrix::append(d, rows, &mut source, &table);
        non_pointed(d, category, claims, rows, &table, source)
    }
}
fn non_pointed<P: Emit>(
    d: &TwistedCharacters,
    category: &ModularCategory,
    claims: &[&ModularClaim],
    rows: &[super::ModularRow],
    table: &P,
    mut source: String,
) -> Result<Vec<Certificate>, String> {
    let symmetry_only = !claims.is_empty()
        && claims
            .iter()
            .all(|c| matches!(c, ModularClaim::Symmetry(_)));
    source.push_str("set_option Elab.async false\n");
    let bulk = P::realize(&mut source, d, symmetry_only);
    let (mut names, mut facts) =
        boundaries(&mut source, d, category, claims, bulk, P::EXTRA, None)?;
    gauge::append(
        d,
        category,
        table,
        claims,
        &mut source,
        &mut names,
        &mut facts,
    )?;
    stabilizer::append(d, table, claims, &mut source, &mut names, &mut facts);
    duality::append(
        d,
        category,
        table,
        claims,
        &mut source,
        &mut names,
        &mut facts,
    )?;
    super::obstruction::non_pointed::<P>(
        category,
        claims,
        rows,
        &mut source,
        &mut names,
        &mut facts,
    )?;
    finish(category, claims, source, names, facts)
}
fn boundaries(
    source: &mut String,
    d: &TwistedCharacters,
    category: &ModularCategory,
    claims: &[&ModularClaim],
    realization: RealizationForm,
    extra: &str,
    chart: Option<&lift::Chart>,
) -> Result<(Vec<String>, super::Obligations), String> {
    let (size, n, rank) = (d.group.order, d.n, d.n_anyons());
    let (fact, proof, channels) = match realization {
        RealizationForm::MatrixSpectrum => (Fact::Spectrum, "spectrum", ""),
        RealizationForm::Pointed => (Fact::Traces, "realized", ""),
        RealizationForm::MonomialIntrinsic(_) => (Fact::Traces, "intrinsic", ""),
        RealizationForm::FullFusion => (Fact::Traces, "realized", " fusion rankRows"),
    };
    let context = crate::modular::Context::Twisted(realization);
    let statement = super::required_proposition(fact, context, 0);
    writeln!(
        source,
        r#"theorem realized : {statement} :=
  valid.{proof} primitive relation pos (by
    rw [← Fintype.card_congr labelEquiv]; decide +kernel){channels}
#print axioms realized"#
    )
    .unwrap();
    let mut names = vec!["realized".into()];
    let mut facts = super::Obligations::default();
    facts.certify_many(source, 0..claims.len(), fact, "realized", context);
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
            if let Some(chart) = chart
                && let Some(witness) =
                    subgroup::Witness::find(d, a, chart.products, chart.flux, chart.characters)?
            {
                if !source.starts_with("import WeylLib.TwistedSubgroupModules") {
                    source.insert_str(0, "import WeylLib.TwistedSubgroupModules\n");
                }
                witness.write(source, i, n, a)?;
                names.push(format!("Subgroup{i}.multiplicity"));
                names.push(format!("Subgroup{i}.modules"));
                facts.certify(
                    source,
                    i,
                    Fact::Algebra,
                    format!("Subgroup{i}.multiplicity"),
                    crate::modular::Context::Subgroup,
                );
                facts.certify(
                    source,
                    i,
                    Fact::Modules,
                    format!("Subgroup{i}.modules"),
                    crate::modular::Context::Subgroup,
                );
                facts.certify(
                    source,
                    i,
                    Fact::Branching,
                    format!("Subgroup{i}.modules"),
                    crate::modular::Context::Subgroup,
                );
            } else {
                facts.skipped.push((
                    i,
                    super::SkipReason::Other(
                        "non-electric twisted boundary has no subgroup module witness".into(),
                    ),
                ));
            }
            continue;
        }
        let electric_proof = format!("valid.electric primitive{extra} mult{i} (by decide +kernel)");
        writeln!(
            source,
            r#"def mult{i} (j : I) := (#{:?} : Array Nat)[j.val]!
theorem electric{i} : ∀ j, Module.finrank ℂ (X j ⟶ (Electric.algebra w).X) = mult{i} j :=
  {electric_proof}
#print axioms electric{i}"#,
            a.multiplicities
        )
        .unwrap();
        names.push(format!("electric{i}"));
        facts.certify(
            source,
            i,
            Fact::Algebra,
            format!("electric{i}"),
            crate::modular::Context::Electric,
        );

        let boundary = &a.boundary;
        let group = weyl_group::canonical_group_name(&d.group.name);
        if boundary.name != format!("Vec_omega({group})") || !boundary.branching_complete {
            continue;
        }
        if !source.contains("import WeylLib.TwistedBoundaryMonoidal\n") {
            source.insert_str(0, "import WeylLib.TwistedBoundaryMonoidal\n");
        }
        let (branches, rules) = boundary_tables(a, size as usize)?;
        let boundary_proof = format!(
            "(valid.boundary primitive{extra} branch{i} fusion{i} (by decide +kernel) (by decide +kernel)).concrete"
        );
        writeln!(
            source,
            r#"def branch{i} (j : I) (g : Label) : Nat :=
  (#{branches:?} : Array Nat)[j.val * {size} + g.id.val]!
def fusion{i} (g h k : Label) : Nat :=
  (#{rules:?} : Array Nat)[(g.id.val * {size} + h.id.val) * {size} + k.id.val]!
theorem modules{i} : Electric.Concrete X branch{i} fusion{i} :=
  {boundary_proof}
#print axioms modules{i}"#
        )
        .unwrap();
        names.push(format!("modules{i}"));
        facts.certify(
            source,
            i,
            Fact::Modules,
            format!("modules{i}"),
            crate::modular::Context::Electric,
        );
        facts.certify(
            source,
            i,
            Fact::Branching,
            format!("modules{i}"),
            crate::modular::Context::Electric,
        );
    }
    super::identities(
        category,
        claims,
        source,
        &mut names,
        &mut facts,
        "fixedLift",
    );
    Ok((names, facts))
}
fn finish(
    category: &ModularCategory,
    claims: &[&ModularClaim],
    mut source: String,
    mut names: Vec<String>,
    mut facts: super::Obligations,
) -> Result<Vec<Certificate>, String> {
    super::restriction::append(category, claims, &mut source, &mut names, &mut facts)?;
    source.push_str("end\n");
    Ok(vec![Certificate::witness(source, names, facts)?])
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
    fn mismatched_twisted_order_is_rejected_before_encoding() {
        use super::super::Table;
        let mut cat = ModularCategory::from_twisted_double(FinGroup::cyclic(2), &[1]).unwrap();
        let witnesses = Witnesses::new(&cat, &Table::of_category(&cat)).unwrap();
        cat.n += 1;
        assert!(
            matches!(with_rows(&cat, &[], &witnesses), Err(err) if err.contains("inconsistent twisted double"))
        );
    }

    #[test]
    fn stabilizer_emits_only_complete_refusals() {
        let cat = ModularCategory::from_twisted_double(FinGroup::symmetric(3), &[1]).unwrap();
        let ModularOrigin::Twisted(d) = &cat.origin else {
            unreachable!()
        };
        let roots = (0..d.n)
            .map(|k| Cyclotomic::root(d.n, i64::from(k)))
            .collect::<Vec<_>>();
        let table = search::monomial::induce(d, &roots).unwrap().unwrap();
        let rank = d.n_anyons();
        let mut p = (0..rank).collect::<Vec<_>>();
        let id = ModularClaim::NotSymmetry(p.clone());
        let mut source = String::new();
        let mut names = vec![];
        let mut facts = crate::modular::Obligations::default();
        stabilizer::append(d, &table, &[&id], &mut source, &mut names, &mut facts);
        assert!(source.is_empty() && names.is_empty() && facts.is_empty());
        let invalid = ModularClaim::Symmetry(vec![0; rank]);
        gauge::append(
            d,
            &cat,
            &table,
            &[&invalid],
            &mut source,
            &mut names,
            &mut facts,
        )
        .unwrap();
        assert!(source.is_empty() && names.is_empty() && facts.is_empty());
        // No automorphism can exchange transpositions and three-cycles.
        let index = |class| d.anyons.iter().position(|a| a.class == class).unwrap();
        p.swap(index(1), index(2));
        let negative = ModularClaim::NotSymmetry(p);
        stabilizer::append(
            d,
            &table,
            &[&id, &negative],
            &mut source,
            &mut names,
            &mut facts,
        );
        assert_eq!(source.matches("theorem spells").count(), 1);
        assert_eq!(names, ["Refused1.excluded"]);
        assert_eq!(
            facts.iter().copied().collect::<Vec<_>>(),
            [(1, Fact::Restriction)]
        );
        let cert = proofs(&cat, &[&negative]).unwrap().remove(0);
        assert!(cert.source.contains("namespace Refused0"));
        assert!(!cert.source.contains("theorem notInduced0"));
    }

    /// The transposition fixes every flux sector. At the identity automorphism
    /// every unchanged one-dimensional charge has shift zero, so an exclusion
    /// requires a comparison involving the two-dimensional pure charge.
    #[test]
    fn stabilizer_uses_higher_dimensional_trace() {
        let cat = ModularCategory::from_twisted_double(FinGroup::symmetric(3), &[1]).unwrap();
        let ModularOrigin::Twisted(d) = &cat.origin else {
            unreachable!()
        };
        let mut p = (0..d.n_anyons()).collect::<Vec<_>>();
        let two = d
            .anyons
            .iter()
            .position(|a| a.class == 0 && a.dim == 2)
            .unwrap();
        let sign = d
            .anyons
            .iter()
            .enumerate()
            .find(|(i, a)| *i != 0 && a.class == 0 && a.dim == 1)
            .unwrap()
            .0;
        p.swap(sign, two);
        let claim = ModularClaim::NotSymmetry(p);
        let cert = proofs(&cat, &[&claim]).unwrap().remove(0);
        assert!(cert.names.contains(&"Refused0.excluded".into()));
        assert!(cert.facts.contains(&(0, Fact::Restriction)));
        let lean = LeanProject::discover();
        if let Some(reason) = lean.unavailable() {
            eprintln!("skipped: {reason}");
            return;
        }
        lean.certify(&cert.source, &cert.names).unwrap();
    }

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

    fn nontrivial_st_symmetries(cat: &ModularCategory, limit: usize) -> Vec<Vec<usize>> {
        fn dfs(
            cat: &ModularCategory,
            i: usize,
            limit: usize,
            perm: &mut Vec<usize>,
            used: &mut Vec<bool>,
            out: &mut Vec<Vec<usize>>,
        ) {
            if out.len() >= limit {
                return;
            }
            let rank = cat.t.len();
            if i == rank {
                if perm.iter().enumerate().any(|(a, &b)| a != b) {
                    out.push(perm.clone());
                }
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
                dfs(cat, i + 1, limit, perm, used, out);
                used[j] = false;
                if out.len() >= limit {
                    return;
                }
            }
        }
        let rank = cat.t.len();
        let mut perm = vec![0; rank];
        let mut used = vec![false; rank];
        used[0] = true;
        let mut out = Vec::new();
        dfs(cat, 1, limit, &mut perm, &mut used, &mut out);
        out
    }

    fn matrix_actions(group: FinGroup, class: &[u32], expected: [usize; 3]) {
        let cat = ModularCategory::from_twisted_double(group, class).unwrap();
        let claims: Vec<_> = nontrivial_st_symmetries(&cat, usize::MAX)
            .into_iter()
            .map(ModularClaim::Symmetry)
            .collect();
        let rows = Witnesses::new(&cat, &super::super::Table::of_category(&cat)).unwrap();
        let cert = certificate(
            &cat,
            &claims.iter().collect::<Vec<_>>(),
            &rows,
            BasisChoice::Matrix,
        )
        .unwrap()
        .remove(0);
        assert!(cert.source.contains("def data : MatrixData"));
        let mut counts = [0; 3];
        for i in 0..claims.len() {
            assert!(cert.facts.contains(&(i, Fact::Spectrum)));
            assert!(!cert.facts.contains(&(i, Fact::Traces)));
            let dual = cert.names.contains(&format!("Duality{i}.onSimples"));
            let gauge = cert.names.contains(&format!("Exchange{i}.onSimples"));
            let refused = cert.names.contains(&format!("Refused{i}.excluded"));
            assert_eq!(u8::from(dual) + u8::from(gauge) + u8::from(refused), 1);
            assert_eq!(cert.facts.contains(&(i, Fact::Lift)), dual || gauge);
            assert_eq!(cert.facts.contains(&(i, Fact::Transport)), dual || gauge);
            assert_eq!(cert.facts.contains(&(i, Fact::Restriction)), refused);
            counts[if gauge {
                0
            } else if dual {
                1
            } else {
                2
            }] += 1;
        }
        assert_eq!(counts, expected);
        let lean = LeanProject::discover();
        if let Some(reason) = lean.unavailable() {
            eprintln!("skipped: {reason}");
            return;
        }
        let start = std::time::Instant::now();
        lean.certify(&cert.source, &cert.names).unwrap();
        eprintln!("certified matrix {class:?} {:?}", start.elapsed());
    }

    #[test]
    fn incomplete_search_never_marks_a_refusal() {
        use super::super::{Table, report};
        let cat = ModularCategory::from_twisted_double(FinGroup::symmetric(3), &[3]).unwrap();
        let rows = Witnesses::new(&cat, &Table::of_category(&cat)).unwrap();
        // Moves the vacuum to nonzero flux. Gauge search exhausts, the
        // stabilizer does not apply and the matrix extension is unsupported.
        let ModularOrigin::Twisted(d) = &cat.origin else {
            unreachable!()
        };
        let mut p: Vec<_> = (0..d.n_anyons()).collect();
        p.swap(0, d.anyons.iter().position(|a| a.class != 0).unwrap());
        let claim = ModularClaim::Symmetry(p);
        for choice in [BasisChoice::Auto, BasisChoice::Matrix] {
            let cert = certificate(&cat, &[&claim], &rows, choice)
                .unwrap()
                .remove(0);
            let facts = cert.facts.iter().map(|&(_, f)| f).collect();
            let result = report::checked(&cat, &claim, &facts);
            assert!(!result.is_complete());
            assert!(!facts.contains(&Fact::Restriction));
            assert!(result.open.iter().all(|s| !s.contains("refuted")));
        }
    }

    #[test]
    fn matrix_actions_s3() {
        matrix_actions(FinGroup::symmetric(3), &[3], [0, 1, 0]);
    }

    #[test]
    fn matrix_actions_a4() {
        matrix_actions(FinGroup::alternating(4), &[1], [3, 0, 4]);
    }

    #[test]
    fn lagrangian_and_matrix_axioms() {
        let lean = LeanProject::discover();
        if let Some(reason) = lean.unavailable() {
            eprintln!("skipped: {reason}");
            return;
        }
        let mut source = String::from(
            "import WeylLib.TwistedElectricOrbit\nimport WeylLib.TwistedMonomialSpectrum\nimport WeylLib.TwistedMatrixDuality\n",
        );
        let names = [
            "inverse_linear_monoidal",
            "moduleEquivalence_of_image",
            "image_of_free_lift",
            "inductionLift_equivalence",
            "full_of_detection",
            "equivalence_of_full",
            "image_of_moduleEquivalence",
            "electric_orbit_iff",
            "MonomialData.Valid.intrinsic",
            "Electric.moduleEquivalence",
            "Electric.recognize",
            "electric_of_free_lift",
            "MatrixObjectData.timesRoot_eval",
            "inverse_sends_electric",
            "gauge_difference",
            "MonomialData.Diagonal.trace_eval",
            "MonomialData.Refusal.not_gauge",
            "MonomialData.Diagonal.excluded",
            "MonomialData.excluded",
            "MatrixData.excluded",
            "MatrixData.Valid.spectrum",
            "MatrixData.turn_eval",
            "MatrixData.GaugeLift.onSimples",
            "MatrixData.Duality.onSimples",
        ]
        .map(|name| format!("WeylLib.Cohomology.TwistedDouble.{name}"));
        let mut names = names.to_vec();
        names.extend(
            [
                "CondensableAlgebra.mono_of_unit_ne_zero",
                "CondensableAlgebra.constrain_swap",
                "CondensableAlgebra.insert_swap",
                "CondensableAlgebra.cross_generator",
                "CondensableAlgebra.swap_natural",
                "CondensableAlgebra.insert_natural",
                "CondensableAlgebra.detect",
                "Central.swap_mu",
                "Central.loop_unit",
                "Central.pull_loop",
                "FusionCategory.chain_eq",
                "FusionCategory.chain_nat",
                "FusionCategory.full_of_unit",
            ]
            .map(|name| format!("WeylLib.Topo.{name}")),
        );
        names.extend(
            [
                "from_image",
                "to_image",
                "cross_natural",
                "on_image",
                "forward_image",
                "forward",
                "cross_map",
                "swap_comp",
                "check",
                "tensor_on_image",
                "unit_on_image",
            ]
            .map(|name| format!("WeylLib.Topo.Central.Presentation.{name}")),
        );
        names.extend(
            [
                "tensor_hom",
                "unit_eq",
                "action_natural",
                "assoc_eq",
                "assoc_tensor",
                "unit_iff",
                "assoc_iff",
                "linear_iff",
                "right",
                "move_right",
                "move_left",
                "balanced",
                "factor",
                "lift_factor",
                "quotient_epi",
                "linear",
                "tensor_factor",
                "factorPost",
                "comparison_assoc",
            ]
            .map(|name| format!("WeylLib.Topo.CondensableAlgebra.Transport.{name}")),
        );
        for name in &names {
            writeln!(source, "#print axioms {name}").unwrap();
        }
        lean.certify(&source, &names).unwrap();
    }

    #[test]
    fn order_eight_twisted_census() {
        let lean = LeanProject::discover();
        let unavailable = lean.unavailable();
        if let Some(reason) = &unavailable {
            eprintln!("kernel skipped: {reason}");
        }
        for group in [FinGroup::dihedral(4), FinGroup::quaternion()] {
            let h3 = weyl_topo::GroupCohomology::compute(&group, 3).unwrap();
            let orders = h3.invariants();
            let count = orders.iter().product::<u32>();
            assert_eq!(count, if orders.len() == 3 { 16 } else { 8 });
            for mut code in (1..count).chain([0]) {
                let class: Vec<_> = orders
                    .iter()
                    .map(|m| {
                        let digit = code % m;
                        code /= m;
                        digit
                    })
                    .collect();
                let cat = ModularCategory::from_twisted_double(group.clone(), &class).unwrap();
                let claims: Vec<_> = nontrivial_st_symmetries(&cat, usize::MAX)
                    .into_iter()
                    .map(ModularClaim::Symmetry)
                    .collect();
                let refs = claims.iter().collect::<Vec<_>>();
                let cert = proofs(&cat, &refs).unwrap().remove(0);
                let mut counts = [0; 4];
                for (i, claim) in claims.iter().enumerate() {
                    let lifted = cert.facts.contains(&(i, Fact::Lift));
                    let refused = cert.facts.contains(&(i, Fact::Restriction));
                    assert!(!(lifted && refused));
                    // At zero twist the ordinary double uses words. Classify
                    // their net action by preservation of the electric sector.
                    let dual = match (&cat.origin, claim) {
                        (ModularOrigin::Double(d), ModularClaim::Symmetry(p)) => p
                            .iter()
                            .enumerate()
                            .any(|(a, &b)| d.anyons[a].class == 0 && d.anyons[b].class != 0),
                        _ => cert.names.contains(&format!("Duality{i}.onSimples")),
                    };
                    assert!(!dual || lifted);
                    counts[if dual {
                        1
                    } else if lifted {
                        0
                    } else if refused {
                        2
                    } else {
                        3
                    }] += 1;
                }
                eprintln!("census {class:?} {} {counts:?}", claims.len());
                assert_eq!(counts[3], 0, "open action at {class:?}");
                assert!(!claims.is_empty());
                if unavailable.is_none() {
                    let start = std::time::Instant::now();
                    lean.certify(&cert.source, &cert.names)
                        .unwrap_or_else(|err| panic!("class {class:?}: {err}"));
                    eprintln!("certified {class:?} {:?}", start.elapsed());
                }
            }
        }
    }

    #[test]
    fn non_pointed_twisted_double_gauge_lift_and_transport() {
        let a4 = ModularCategory::from_twisted_double(FinGroup::alternating(4), &[1]).unwrap();
        assert!(!a4.is_pointed());
        assert_eq!(a4.lagrangians.len(), 1);
        let a4_syms = nontrivial_st_symmetries(&a4, 32);
        assert!(
            !a4_syms.is_empty(),
            "expected nontrivial S,T symmetry of D^omega(A_4)"
        );
        let a4_claims: Vec<_> = a4_syms
            .iter()
            .map(|p| ModularClaim::Symmetry(p.clone()))
            .collect();
        let a4_refs: Vec<_> = a4_claims.iter().collect();
        let all_a4 = proofs(&a4, &a4_refs).unwrap().remove(0);
        assert!(all_a4.facts.contains(&(0, Fact::Traces)));
        assert!(!all_a4.facts.contains(&(0, Fact::Spectrum)));
        let a4_lifted: Vec<_> = (0..a4_syms.len())
            .filter(|&i| all_a4.facts.contains(&(i, Fact::Lift)))
            .collect();
        eprintln!(
            "A4: lifted {}/{} symmetries ({a4_lifted:?})",
            a4_lifted.len(),
            a4_syms.len()
        );
        assert!(
            !a4_lifted.is_empty(),
            "A4 lifted 0/{}: {:?}",
            a4_syms.len(),
            all_a4.facts
        );
        assert_eq!(a4_lifted.len(), 3);
        for &i in &a4_lifted {
            assert!(all_a4.facts.contains(&(i, Fact::Transport)));
        }
        let refused = |cert: &Certificate, count: usize| -> Vec<usize> {
            (0..count)
                .filter(|&i| cert.facts.contains(&(i, Fact::Restriction)))
                .collect()
        };
        // Every remaining permutation is refuted by the stabilizer theorem.
        let a4_refused = refused(&all_a4, a4_syms.len());
        eprintln!("A4: refuted {a4_refused:?}");
        assert_eq!(a4_refused.len(), 4);
        assert!(a4_refused.iter().all(|i| !a4_lifted.contains(i)));

        let d4 = ModularCategory::from_twisted_double(FinGroup::dihedral(4), &[1, 0, 0]).unwrap();
        assert!(!d4.is_pointed());
        assert_eq!(d4.lagrangians.len(), 1);
        let d4_syms = nontrivial_st_symmetries(&d4, 32);
        assert!(
            !d4_syms.is_empty(),
            "expected nontrivial S,T symmetry of D^omega(D_4)"
        );
        let d4_claims: Vec<_> = d4_syms
            .iter()
            .map(|p| ModularClaim::Symmetry(p.clone()))
            .collect();
        let d4_refs: Vec<_> = d4_claims.iter().collect();
        let d4_cert = proofs(&d4, &d4_refs).unwrap().remove(0);
        let d4_lifted: Vec<_> = (0..d4_syms.len())
            .filter(|&i| d4_cert.facts.contains(&(i, Fact::Lift)))
            .collect();
        let d4_transported: Vec<_> = (0..d4_syms.len())
            .filter(|&i| d4_cert.facts.contains(&(i, Fact::Transport)))
            .collect();
        eprintln!("D4: lifted {d4_lifted:?} of {} symmetries", d4_syms.len());
        assert!(!d4_lifted.is_empty());
        assert_eq!(d4_lifted, d4_transported);
        // The other two exchange a pure charge with an object of nontrivial flux, so
        // they do not fix the electric algebra. They come from bimodule categories whose
        // kernel is the center.
        assert_eq!((d4_syms.len(), d4_lifted.len()), (3, 3));
        for name in ["Duality1.onSimples", "Duality2.onSimples"] {
            assert!(d4_cert.names.iter().any(|n| n == name));
        }
        assert!(refused(&d4_cert, d4_syms.len()).is_empty());
        for cert in [&all_a4, &d4_cert] {
            assert!(cert.names.iter().any(|n| n == "listedElectric"));
        }

        let lean = LeanProject::discover();
        if let Some(reason) = lean.unavailable() {
            eprintln!("skipped: {reason}");
            return;
        }
        lean.certify(&d4_cert.source, &d4_cert.names).unwrap();
        // The three gauge lifts of `D^ω(A₄)` and the four refutations, in one file with the realization at n = 36.
        lean.certify(&all_a4.source, &all_a4.names).unwrap();
    }

    /// `D^ω(S₃)` with `ω` pulled back from `ℤ₂` has two Lagrangian algebras. No gauge
    /// automorphism exchanges them, but a bimodule category over `ℤ₂` with the self-dual
    /// kernel `ℤ₃` does.
    #[test]
    fn non_pointed_twisted_double_boundary_exchange() {
        let cat = ModularCategory::from_twisted_double(FinGroup::symmetric(3), &[3]).unwrap();
        assert!(!cat.is_pointed());
        let syms = nontrivial_st_symmetries(&cat, 32);
        assert_eq!(syms.len(), 1);
        let electric = &cat.lagrangians[0].multiplicities;
        let image: Vec<u32> = (0..cat.t.len())
            .map(|j| electric[syms[0].iter().position(|&k| k == j).unwrap()])
            .collect();
        assert_ne!(electric, &image);
        let claim = ModularClaim::Symmetry(syms[0].clone());
        let cert = proofs(&cat, &[&claim]).unwrap().remove(0);
        assert!(cert.facts.contains(&(0, Fact::Lift)), "{:?}", cert.facts);
        assert!(cert.facts.contains(&(0, Fact::Transport)));
        for name in ["braidedLift", "onSimples", "transport"] {
            assert!(cert.names.contains(&format!("Duality0.{name}")));
        }
        let lean = LeanProject::discover();
        if let Some(reason) = lean.unavailable() {
            eprintln!("skipped: {reason}");
            return;
        }
        lean.certify(&cert.source, &cert.names).unwrap();
    }

    /// Every nontrivial symmetry of `D^ω(D₅)` with `ω` of order two lifts: one through a gauge
    /// automorphism and two through bimodule categories.
    #[test]
    fn non_pointed_twisted_double_duality_lifts() {
        let cat = ModularCategory::from_twisted_double(FinGroup::dihedral(5), &[5]).unwrap();
        assert!(!cat.is_pointed());
        let syms = nontrivial_st_symmetries(&cat, 64);
        assert_eq!(syms.len(), 3);
        let claims: Vec<_> = syms
            .iter()
            .map(|p| ModularClaim::Symmetry(p.clone()))
            .collect();
        let cert = proofs(&cat, &claims.iter().collect::<Vec<_>>())
            .unwrap()
            .remove(0);
        for i in 0..syms.len() {
            assert!(cert.facts.contains(&(i, Fact::Lift)), "{:?}", cert.facts);
        }
        for name in ["Duality1.onSimples", "Duality2.onSimples"] {
            assert!(cert.names.iter().any(|n| n == name), "{:?}", cert.names);
        }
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
