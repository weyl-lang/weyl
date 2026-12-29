//! Connect the finite search to induced actions of braided linear equivalences.
//! A proposed map needs one violated condition. Exhaustive search uses
//! a faithful alphabet with checked inverses for all symbol differences.
use super::{Fact, ModularCategory, ModularClaim, array};
use crate::ribbon::value;
use std::fmt::Write;
use weyl_num::Cyclotomic;
use weyl_topo::condensation::ModularOrigin;

pub(super) fn listed(category: &ModularCategory) -> String {
    category
        .lagrangians
        .iter()
        .map(|a| format!("#{:?}", a.multiplicities))
        .collect::<Vec<_>>()
        .join(",")
}

/// Pick one entry that the proposed permutation changes. The generated
/// theorem compares the actual labels at that index, so a modified map
/// cannot reuse this witness even when its length and range still match.
fn mismatch(
    category: &ModularCategory,
    map: &[usize],
    i: usize,
    turn: &str,
    link: &str,
) -> Option<(String, String, String, Cyclotomic)> {
    let t = &category.t;
    let s = &category.s;
    for (j, &p) in map.iter().enumerate() {
        if t[p] != t[j] {
            return Some((
                format!("{turn} (proposed{i} {j})"),
                format!("{turn} {j}"),
                format!("2.2.1 {j}"),
                &t[p] - &t[j],
            ));
        }
    }
    for (j, &p) in map.iter().enumerate() {
        for (k, &q) in map.iter().enumerate() {
            if s[p][q] != s[j][k] {
                return Some((
                    format!("{link} (proposed{i} {j}) (proposed{i} {k})"),
                    format!("{link} {j} {k}"),
                    format!("2.2.2 {j} {k}"),
                    &(&s[p][q] - &s[j][k]) * &category.total_dim,
                ));
            }
        }
    }
    None
}

pub(super) fn append(
    category: &ModularCategory,
    claims: &[&ModularClaim],
    source: &mut String,
    names: &mut Vec<String>,
    facts: &mut crate::modular::Obligations,
) -> Result<(), String> {
    if !claims.iter().enumerate().any(|(i, c)| {
        matches!(c, ModularClaim::NotSymmetry(_) | ModularClaim::NoExchange)
            && !facts.contains(&(i, Fact::Restriction))
    }) {
        return Ok(());
    }
    let rank = category.dims.len();
    let cyclic = category.cyclic_order().is_some();
    let chiral;
    let presentation = match &category.origin {
        ModularOrigin::Double(_) if cyclic => {
            r#"def labelModel :=
  Symmetry.ofTwisted P (fun _ => inferInstance) realized.2.2.1 realized.2.2.2
    (Symmetry.unit_of_fusion P realized.2.2.1 (fun i => by
      have h := fusionRealized.2.2.2 0 i
      rw [show chart.product 0 i = i from (by decide +kernel : ∀ j, chart.product 0 j = j) i] at h
      exact h))
    realized.2.1 realized.1"#
        }
        ModularOrigin::Double(_) => {
            r#"variable (R : traceTable.Realization)
def labelModel := Symmetry.ofDouble R (vacuum_object R)"#
        }
        ModularOrigin::Twisted(d) if d.anyons.iter().all(|a| a.dim == 1) => {
            r#"def labelModel :=
  Symmetry.ofTwisted X realized.simple realized.complete realized.distinct
    (Symmetry.unit_of_fusion X realized.complete (fun i => by
      have h := realized.fusion 0 i
      rw [show data.product 0 i = i from (by decide +kernel : ∀ j, data.product 0 j = j) i] at h
      exact h))
    realized.spin realized.link"#
        }
        ModularOrigin::Twisted(_) => {
            r#"def labelModel :=
  Symmetry.ofTwisted X realized.simple realized.complete realized.distinct
    (Symmetry.unit_of_channels X realized.simple realized.complete (fun i =>
      (realized.channels 0 i i).trans ((by decide +kernel : ∀ j, fusion 0 j j = 1) i)))
    realized.spin realized.link"#
        }
        ModularOrigin::Chiral(data) => {
            source.insert_str(0, "import WeylLib.ChiralRestriction\n");
            chiral = format!(
                r#"open RibbonCheck
abbrev side := {}
abbrev I := Fin (side * side)
abbrev ProductFamily := Symbols.Family (Fin side × Fin side)
local instance labelCategory : ModularCategory ProductFamily := presentation.M
def turns := Input.turnValue (r := side) W
def pairs := Input.linkValue (r := side) W
def labelModel := Input.flatten (r := side) W z presentation.data"#,
                data.simples()
            );
            chiral.as_str()
        }
    };
    let double = !cyclic && matches!(category.origin, ModularOrigin::Double(_));
    let model = if double {
        "(labelModel R)"
    } else {
        "labelModel"
    };
    let (turn, link) = if cyclic {
        ("spins", "links")
    } else if matches!(category.origin, ModularOrigin::Chiral(_)) {
        ("turns", "pairs")
    } else {
        ("data.T", "data.S")
    };
    source.insert_str(0, "import WeylLib.SymmetryObstruction\n");
    writeln!(
        source,
        "open CategoryTheory MonoidalCategory WeylLib.Topo\n{presentation}"
    )
    .unwrap();
    let exhaustive = claims
        .iter()
        .any(|claim| matches!(claim, ModularClaim::NoExchange));
    if exhaustive {
        encode(source, category, turn, link)?;
    }
    let mut exchange = false;
    for (i, claim) in claims.iter().enumerate() {
        let (name, context) = match claim {
            ModularClaim::NotSymmetry(map)
                if !facts.contains(&(i, Fact::Restriction))
                    && map.len() == rank
                    && map.iter().all(|&a| a < rank) =>
            {
                writeln!(
                    source,
                    r#"def proposed{i} (k : I) := (#{map:?} : Array I)[k.val]!
theorem notInduced{i} : {model}.Excluded proposed{i} :="#
                )
                .unwrap();
                if exhaustive {
                    writeln!(
                        source,
                        "  Symmetry.refuses {model} encoded proposed{i} (by decide +kernel)"
                    )
                    .unwrap();
                } else if map.first() == Some(&0)
                    && map
                        .iter()
                        .copied()
                        .collect::<std::collections::BTreeSet<_>>()
                        .len()
                        == rank
                    && let Some((a, b, projection, difference)) =
                        mismatch(category, map, i, turn, link)
                {
                    let inv = difference.inv().ok_or("cannot separate modular entries")?;
                    writeln!(
                        source,
                        r#"  by
    intro F _ _ _ _ act
    exact Symmetry.separate relation (by decide +kernel) ({a}) ({b}) {}
      (by decide +kernel) (({model}.necessary F act).{projection})"#,
                        value(&inv)
                    )
                    .unwrap();
                } else {
                    writeln!(
                        source,
                        "  Symmetry.invalid_labels {model} proposed{i} (by decide +kernel)"
                    )
                    .unwrap();
                }
                (
                    format!("notInduced{i}"),
                    crate::modular::Context::Excluded(double),
                )
            }
            ModularClaim::NoExchange => {
                if exchange {
                    facts.certify(
                        source,
                        i,
                        Fact::Restriction,
                        "fixesListed",
                        crate::modular::Context::Fixed(double),
                    );
                    continue;
                }
                exchange = true;
                writeln!(
                    source,
                    r#"def boundaryVectors : List (Array Nat) := [{}]
theorem fixesListed : {model}.Fixed boundaryVectors :=
  Symmetry.fixed {model} encoded (by decide +kernel)"#,
                    listed(category)
                )
                .unwrap();
                (
                    "fixesListed".to_owned(),
                    crate::modular::Context::Fixed(double),
                )
            }
            _ => continue,
        };
        facts.certify(source, i, Fact::Restriction, &name, context);
        writeln!(source, "#print axioms {name}").unwrap();
        names.push(name);
    }
    Ok(())
}

fn encode(
    source: &mut String,
    category: &ModularCategory,
    turn: &str,
    link: &str,
) -> Result<(), String> {
    let rank = category.dims.len();
    let mut alphabet = Vec::new();
    let mut code = |x: Cyclotomic| {
        if let Some(id) = alphabet.iter().position(|y| *y == x) {
            return id;
        }
        alphabet.push(x);
        alphabet.len() - 1
    };
    let t = category
        .t
        .iter()
        .cloned()
        .map(&mut code)
        .collect::<Vec<_>>();
    let s = category
        .s
        .iter()
        .flatten()
        .map(|a| code(a * &category.total_dim))
        .collect::<Vec<_>>();
    let count = alphabet.len();
    let mut inverses = Vec::new();
    for a in &alphabet {
        for b in &alphabet {
            inverses.push(if a == b {
                "[]".into()
            } else {
                value(&(a - b).inv().ok_or("cannot separate modular entries")?)
            });
        }
    }
    writeln!(
        source,
        r#"abbrev SymbolId := Fin {count}
def symbolValue (k : SymbolId) := ({} : Array Value)[k.val]!
def inverseDifference (i j : SymbolId) := ({} : Array Value)[i.val * {count} + j.val]!
def signatureData : ModularCheck.ExchangeData SymbolId where
  n := {rank}
  t i := (#{t:?} : Array SymbolId)[i]!
  s i j := (#{s:?} : Array SymbolId)[i * {rank} + j]!
def encoded : Symmetry.Encodes (fun i : I => Scalar.eval z ({turn} i))
    (fun i j => Scalar.eval z ({link} i j)) signatureData where
  value k := Scalar.eval z (symbolValue k)
  inj := Symmetry.faithful relation (by decide +kernel) symbolValue inverseDifference
    (by decide +kernel) (by decide +kernel)
  rank := rfl
  spin i := congrArg (Scalar.eval z)
    ((by decide +kernel : ∀ j : I, {turn} j = symbolValue (signatureData.t j.val)) i)
  link i j := congrArg (Scalar.eval z)
    ((by decide +kernel : ∀ a b : I, {link} a b = symbolValue (signatureData.s a.val b.val)) i j)
"#,
        array(alphabet.iter().map(value)),
        array(inverses)
    )
    .unwrap();
    Ok(())
}
