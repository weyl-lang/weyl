//! Check candidate obstructions against the realized simple objects. Each
//! refusal quantifies over all Lagrangian algebras with those multiplicities.
use super::{Fact, ModularCategory, ModularClaim};
use std::fmt::Write;
use weyl_num::{Rational, rational::negative_direction};

#[derive(Clone, Copy)]
enum Realization {
    Twisted,
    Pointed,
}

fn append(
    kind: Realization,
    category: &ModularCategory,
    claims: &[&ModularClaim],
    source: &mut String,
    names: &mut Vec<String>,
    facts: &mut crate::modular::Obligations,
) -> Result<(), String> {
    let mut first = true;
    for (i, claim) in claims.iter().enumerate() {
        let ModularClaim::NotLagrangian(v) = claim else {
            continue;
        };
        if v.len() != category.t.len() {
            return Err("wrong number of proposed multiplicities".into());
        }
        if first {
            source.insert_str(0, "import WeylLib.PointedObstruction\n");
            first = false;
        }
        let family = match kind {
            Realization::Twisted => "X",
            Realization::Pointed => "P",
        };
        writeln!(
            source,
            r#"def candidate{i} (a : I) : ℕ := (#{v:?} : Array Nat)[a.val]!
theorem exclude{i} : ¬ ∃ A, WeylLib.Topo.BoundaryObstruction.Occurs {family} candidate{i} A := by
"#
        )
        .unwrap();
        if let Some(j) = category.nonboson(v) {
            writeln!(source, "  apply WeylLib.Topo.BoundaryObstruction.statistics {family} candidate{i} ({j} : I) (by decide +kernel)").unwrap();
            match kind {
                Realization::Twisted => writeln!(
                    source,
                    r#"    (realized.square {j}) (realized.braid {j})
  rw [← valid.spin {j}, (Scalar.product _ relation pos _ _ (by decide +kernel)).2,
    PointedData.one_eval, mul_one, PointedData.power_eval]
  exact primitive.pow_ne_one_of_pos_of_lt (by decide +kernel) (valid.bounded {j} _)"#
                ),
                Realization::Pointed => writeln!(
                    source,
                    r#"    (by infer_instance) (self_braid (coords {j}))
  intro h
  have eq : (coords {j}).2.toAdd * (coords {j}).1.toAdd = 0 := by
    apply WeylLib.Pointed.root_injective
    rw [WeylLib.Pointed.root_zero]
    exact Units.ext h
  exact (by decide +kernel : (coords {j}).2.toAdd * (coords {j}).1.toAdd ≠ 0) eq"#
                ),
            }
            .unwrap();
        } else {
            let witnesses = match kind {
                Realization::Twisted => {
                    "realized.simple realized.dimension realized.complete realized.distinct data.product realized.fusion"
                }
                Realization::Pointed => {
                    "(fun _ => inferInstance) dimensionRealized.2.1 realized.2.2.1 realized.2.2.2 prodIndex fusionRealized.2.2.2"
                }
            };
            writeln!(source, "  exact WeylLib.Topo.BoundaryObstruction.pointed {family} candidate{i} inferInstance\n    {witnesses} (0 : I) (by decide +kernel) (by decide +kernel)").unwrap();
        }
        writeln!(source, "#print axioms exclude{i}").unwrap();
        names.push(format!("exclude{i}"));
        facts.typed(
            source,
            [i],
            Fact::Obstruction,
            format!("exclude{i}"),
            &format!("¬ ∃ A, WeylLib.Topo.BoundaryObstruction.Occurs {family} candidate{i} A"),
        );
    }
    Ok(())
}

pub(super) fn twisted(
    category: &ModularCategory,
    claims: &[&ModularClaim],
    source: &mut String,
    names: &mut Vec<String>,
    facts: &mut crate::modular::Obligations,
) -> Result<(), String> {
    append(Realization::Twisted, category, claims, source, names, facts)
}

enum GramDefect {
    Entry(usize, usize),
    Direction(Vec<Rational>),
}

impl GramDefect {
    fn proof(self, candidate: &str) -> String {
        match self {
            Self::Entry(j, k) => format!(
                "realized.not_occurs_of_product unitChannels {candidate} {j} {k} (by decide +kernel)"
            ),
            Self::Direction(x) => {
                let a = super::array(x.iter().map(ToString::to_string));
                format!(
                    "realized.not_occurs_of_gram unitChannels {candidate}\n    (fun j => ({a} : Array ℚ)[j.val]!) (by decide +kernel)"
                )
            }
        }
    }
}

/// Removing the regular simple module leaves a Gram matrix of the other
/// branches. It has nonnegative entries and is positive semidefinite.
fn gram_defect(rows: &[super::ModularRow], v: &[u32]) -> Option<GramDefect> {
    let mut residual = Vec::with_capacity(v.len() * v.len());
    for (j, &vj) in v.iter().enumerate() {
        let mut available = vec![0u128; v.len()];
        for (row, &vk) in rows.iter().zip(v) {
            for &(i, n) in &row.products[j] {
                available[i] += u128::from(n) * u128::from(vk);
            }
        }
        for (i, &vi) in v.iter().enumerate() {
            let regular = u128::from(vi) * u128::from(vj);
            if available[i] < regular {
                return Some(GramDefect::Entry(i, j));
            }
            residual.push(Rational::from_bigint((available[i] - regular).into()));
        }
    }
    negative_direction(v.len(), &residual).map(GramDefect::Direction)
}

/// Exclusions from the realized simple objects of a non-pointed twisted double,
/// presented by monomial charges or (`matrices`) by matrices.
pub(super) fn monomial(
    category: &ModularCategory,
    claims: &[&ModularClaim],
    rows: &[super::ModularRow],
    matrices: bool,
    source: &mut String,
    names: &mut Vec<String>,
    facts: &mut crate::modular::Obligations,
) -> Result<(), String> {
    let mut first = true;
    for (i, claim) in claims.iter().enumerate() {
        let ModularClaim::NotLagrangian(v) = claim else {
            continue;
        };
        let d = category
            .object_dimension(v)
            .ok_or("wrong number of proposed multiplicities")?;
        let proof = if v.first() != Some(&1) {
            format!("realized.not_occurs_of_vacuum unitChannels candidate{i} (by decide +kernel)")
        } else if let Some(j) = category.nonboson(v) {
            if matrices {
                let k = (1..category.n)
                    .find(|&k| weyl_num::Cyclotomic::root(category.n, k.into()) == category.t[j])
                    .ok_or("spin is not a root of unity in the specified field")?;
                format!(
                    "realized.not_occurs_of_phase candidate{i} {j} (by decide +kernel) primitive relation pos {k} (by decide +kernel) (by decide +kernel) (by decide +kernel)"
                )
            } else {
                format!(
                    "realized.not_occurs_of_phase candidate{i} {j} (by decide +kernel) valid primitive relation pos (by decide +kernel)"
                )
            }
        } else if d != category.total_dim {
            format!(
                "realized.not_occurs_of_dimension unitChannels candidate{i} (by decide +kernel)"
            )
        } else if let Some(defect) = gram_defect(rows, v) {
            defect.proof(&format!("candidate{i}"))
        } else {
            // No conclusion follows just from absence in a boundary list.
            continue;
        };
        if first {
            source.insert_str(
                0,
                if matrices {
                    "import WeylLib.TwistedMatrixObstruction\n"
                } else {
                    "import WeylLib.TwistedMonomialObstruction\n"
                },
            );
            source.push_str(
                "theorem unitChannels : ∀ j : I, fusion 0 j j = 1 := by decide +kernel\n",
            );
            first = false;
        }
        writeln!(
            source,
            r#"def candidate{i} (a : I) : ℕ := (#{v:?} : Array Nat)[a.val]!
theorem exclude{i} : ¬ ∃ A, WeylLib.Topo.BoundaryObstruction.Occurs X candidate{i} A :=
  {proof}
#print axioms exclude{i}"#
        )
        .unwrap();
        names.push(format!("exclude{i}"));
        facts.typed(
            source,
            [i],
            Fact::Obstruction,
            format!("exclude{i}"),
            &format!("¬ ∃ A, WeylLib.Topo.BoundaryObstruction.Occurs X candidate{i} A"),
        );
    }
    Ok(())
}

pub(super) fn pointed(
    category: &ModularCategory,
    claims: &[&ModularClaim],
    source: &mut String,
    names: &mut Vec<String>,
    facts: &mut crate::modular::Obligations,
) -> Result<(), String> {
    append(Realization::Pointed, category, claims, source, names, facts)
}

/// These proofs are quantified over all realizations of the character and
/// Hom tables. The same file supplies a witness of their nonemptiness.
pub(super) fn untwisted(
    category: &ModularCategory,
    claims: &[&ModularClaim],
    source: &mut String,
    names: &mut Vec<String>,
    facts: &mut crate::modular::Obligations,
) -> Result<(), String> {
    let mut first = true;
    for (i, claim) in claims.iter().enumerate() {
        let ModularClaim::NotLagrangian(v) = claim else {
            continue;
        };
        let d = category
            .object_dimension(v)
            .ok_or("wrong number of proposed multiplicities")?;
        let bad_vacuum = v.first() != Some(&1);
        let spin = category.nonboson(v).and_then(|j| {
            (1..category.n)
                .find(|&k| weyl_num::Cyclotomic::root(category.n, k.into()) == category.t[j])
                .map(|k| (j, k))
        });
        let mut row = None;
        let mut product = None;
        if !bad_vacuum && d == category.total_dim && spin.is_none() {
            if let Some((j, residual)) = category.s_residual(v) {
                let inverse = (&category.total_dim * &residual)
                    .inv()
                    .ok_or("noninvertible S residual")?;
                row = Some((j, crate::ribbon::value(&inverse)));
            } else if let Some(pair) = category.unsupported_product(v) {
                product = Some(pair);
            } else {
                continue;
            }
        }
        if first {
            source.insert_str(0, "import WeylLib.DoubleInvariance\n");
            first = false;
        }
        writeln!(source, r#"def candidate{i} (a : I) : ℕ := (#{v:?} : Array Nat)[a.val]!
theorem exclude{i} (R : traceTable.Realization) : ¬ ∃ A,
    WeylLib.Topo.BoundaryObstruction.Occurs (fun i => TraceTable.simpleObject (R.labels i)) candidate{i} A := by"#).unwrap();
        if bad_vacuum {
            source.push_str("  exact WeylLib.Topo.BoundaryObstruction.vacuum _ _ (vacuum_object R).some (by decide +kernel)\n");
        } else if let Some((j, k)) = spin {
            writeln!(source, r#"  exact TraceInput.not_occurs_of_phase data R candidate{i} {j} (by decide +kernel)
    (Complex.isPrimitiveRoot_exp {} (by decide)) relation (by decide +kernel) {k}
    (by decide +kernel) (by decide +kernel) (by decide +kernel)"#, category.n).unwrap();
        } else if let Some((j, inverse)) = row {
            writeln!(
                source,
                r#"  exact TraceInput.not_occurs_of_row data R candidate{i} {j} labelEquiv relation
    (by decide +kernel) (by decide +kernel) {inverse}
    (by decide +kernel) (by decide +kernel)"#
            )
            .unwrap();
        } else if let Some((j, k)) = product {
            writeln!(
                source,
                r#"  exact R.not_occurs_of_product candidate{i} {j} {k}
    (by decide +kernel) (by decide +kernel) (by decide +kernel)"#
            )
            .unwrap();
        } else {
            writeln!(
                source,
                r#"  apply WeylLib.Topo.BoundaryObstruction.dimension _ _ inferInstance R.labels
    (fun _ => CategoryTheory.Iso.refl _) (fun i => (dims i : ℝ)) R.dim_eq
  exact_mod_cast (by decide +kernel : (∑ i, candidate{i} i * dims i)^2 ≠ ∑ i, dims i ^ 2)"#
            )
            .unwrap();
        }
        writeln!(source, "#print axioms exclude{i}").unwrap();
        names.push(format!("exclude{i}"));
        facts.typed(source, [i], Fact::Obstruction, format!("exclude{i}"), &format!("∀ R : traceTable.Realization, ¬ ∃ A, WeylLib.Topo.BoundaryObstruction.Occurs (fun j => TraceTable.simpleObject (R.labels j)) candidate{i} A"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{Table, proofs};
    use super::*;
    use crate::lean::LeanProject;
    use weyl_group::FinGroup;
    use weyl_topo::condensation::ModularOrigin;

    fn gram_sample(cat: &ModularCategory) -> (Vec<u32>, GramDefect) {
        let rows = Table::of_category(cat).rows().unwrap();
        let ModularOrigin::Twisted(d) = &cat.origin else {
            unreachable!()
        };
        let mut v = vec![0; rows.len()];
        v[0] = 1;
        // A self-dual transposition flux has no transposition summand in
        // its square, yet tensoring by the standard charge can return it.
        let j = d.anyons.iter().position(|a| a.dim == 3).unwrap();
        v[j] = 1;
        let defect = gram_defect(&rows, &v).unwrap();
        assert!(matches!(defect, GramDefect::Direction(_)));
        for a in &cat.lagrangians {
            assert!(gram_defect(&rows, &a.multiplicities).is_none());
        }
        (v, defect)
    }

    #[test]
    fn twisted_s3_gram_separates_nonnegative_entries() {
        let cat = ModularCategory::from_twisted_double(FinGroup::symmetric(3), &[1]).unwrap();
        gram_sample(&cat);
    }

    #[test]
    fn twisted_s3_categorical_refusals() {
        let cat = ModularCategory::from_twisted_double(FinGroup::symmetric(3), &[1]).unwrap();
        let ModularOrigin::Twisted(d) = &cat.origin else {
            unreachable!()
        };
        let rank = d.anyons.len();
        let sign = (1..rank)
            .find(|&i| d.anyons[i].class == 0 && d.anyons[i].dim == 1)
            .unwrap();
        let mut unit = vec![0; rank];
        unit[0] = 1;
        let mut spin = unit.clone();
        let j = (1..rank)
            .find(|&i| d.anyons[i].dim == 3 && !cat.t[i].is_one())
            .unwrap();
        spin[j] = 1;
        spin[d
            .anyons
            .iter()
            .position(|a| a.class == 0 && a.dim == 2)
            .unwrap()] = 1;
        assert_eq!(cat.object_dimension(&spin).unwrap(), cat.total_dim);
        // The sign charge is bosonic. Although its square lands in the
        // support, five copies would require 25 channels into a single unit.
        let mut excess = unit.clone();
        excess[sign] = 5;
        assert_eq!(cat.object_dimension(&excess).unwrap(), cat.total_dim);
        assert!(cat.nonboson(&excess).is_none());
        assert!(cat.unsupported_product(&excess).is_none());
        assert!(cat.s_residual(&excess).is_some());
        let claims = [
            vec![0; rank],
            unit,
            spin,
            excess,
            cat.lagrangians[0].multiplicities.clone(),
        ]
        .map(ModularClaim::NotLagrangian);
        let mut cert = proofs(&cat, &claims.iter().collect::<Vec<_>>())
            .unwrap()
            .remove(0);
        for i in 0..4 {
            assert!(cert.facts.contains(&(i, Fact::Obstruction)));
        }
        assert!(!cert.facts.contains(&(4, Fact::Obstruction)));
        // Exercise the independent Gram obstruction even where a spin
        // refusal would normally be selected first. Keep the local group
        // instance in scope until this theorem has been checked as well.
        let (v, defect) = gram_sample(&cat);
        let end = cert.source.strip_suffix("end\n").unwrap().len();
        cert.source.truncate(end);
        writeln!(
            cert.source,
            r#"def gramVector (a : I) : ℕ := (#{v:?} : Array Nat)[a.val]!
theorem excludeGram : ¬ ∃ A, WeylLib.Topo.BoundaryObstruction.Occurs X gramVector A :=
  {}
#print axioms excludeGram
end"#,
            defect.proof("gramVector")
        )
        .unwrap();
        cert.names.push("excludeGram".into());
        let lean = LeanProject::discover();
        if let Some(reason) = lean.unavailable() {
            eprintln!("skipped: {reason}");
            return;
        }
        lean.certify(&cert.source, &cert.names).unwrap();
    }
}
