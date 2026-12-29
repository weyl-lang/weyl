//! Construct the simples of an untwisted double from graded action matrices.
//! The proof identifies the supplied character, dimension, S, T and fusion
//! tables with categorical traces and Hom dimensions in DoubleRep.
use super::{Certificate, Fact, ModularCategory, ModularClaim, ModularRow, Witnesses, array};
use crate::fusion::{action_cells, complex_field};
use crate::ribbon::value;
use std::fmt::Write;
use weyl_num::Cyclotomic;
use weyl_topo::condensation::ModularOrigin;

pub(super) fn prelude(source: &mut String, group: &weyl_group::FinGroup, n: u32) {
    source.push_str(
        "open WeylLib.Topo.DoubleRep RibbonCheck\nnoncomputable section\nset_option maxHeartbeats 8000000\nset_option maxRecDepth 16384\n",
    );
    complex_field(source, n);
    group_label(source, group);
}

fn packed_nat(values: &[u32]) -> String {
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

pub(super) fn group_label(source: &mut String, group: &weyl_group::FinGroup) {
    let size = group.order;
    writeln!(
        source,
        r#"structure Label where
  id : Fin {size}
  deriving DecidableEq
def labelEquiv : Fin {size} ≃ Label := ⟨Label.mk, Label.id, fun _ => rfl, fun _ => rfl⟩
local instance : Fintype Label := Fintype.ofEquiv _ labelEquiv
def opTable := {}
def revTable := {}
def op (x y : Label) : Label := ⟨Fin.ofNat {size} (opTable (x.id.val * {size} + y.id.val))⟩
def rev (x : Label) : Label := ⟨Fin.ofNat {size} (revTable x.id.val)⟩
local instance : Group Label := @Group.ofLeftAxioms Label ⟨op⟩ ⟨rev⟩ ⟨⟨0⟩⟩
  (by decide +kernel) (by decide +kernel) (by decide +kernel)
"#,
        packed_nat(&group.mul),
        packed_nat(&group.inv)
    )
    .unwrap();
}

pub(super) fn with_rows(
    category: &ModularCategory,
    claims: &[&ModularClaim],
    witnesses: &Witnesses,
) -> Result<Vec<Certificate>, String> {
    let ModularOrigin::Double(double) = &category.origin else {
        return Ok(vec![]);
    };
    let group = &double.group;
    let size = group.order;
    if category.cyclic_order().is_some() {
        return Ok(vec![]);
    }
    let n = category.n;
    let rank = category.dims.len();
    if n == 0
        || n != double.n
        || double.n_anyons() != rank
        || category.total_dim != Cyclotomic::from_i64(n, size.into())
    {
        return Err("inconsistent double dimensions or cyclotomic order".into());
    }
    let mut dims = Vec::new();
    let mut fluxes = Vec::new();
    let mut actions = Vec::new();
    let chars = witnesses.double_characters()?;
    let rows = &witnesses.rows;
    for (i, d) in category.dims.iter().enumerate() {
        let module = double.module(i)?;
        if d != &Cyclotomic::from_i64(n, module.dim as i64) {
            return Err(format!(
                "dimension of simple {i} disagrees with its graded action"
            ));
        }
        dims.push(module.dim);
        fluxes.push(format!("#{:?}", module.flux));
        // DoubleRep uses a right action. Conjugate the left matrices so that
        // their traces at the inverse argument agree with the input characters.
        actions.push(array(action_cells(&module, n, |x| value(&x.conj()))));
    }
    let links = array(rows.iter().flat_map(|row| row.scaled.iter().map(value)));
    let fusion = array(rows.iter().map(ModularRow::products_source));
    let supports = &chars.pairs;
    let fibers = &chars.fibers;
    let algebra = claims
        .iter()
        .any(|c| matches!(c, ModularClaim::Lagrangian(_)));
    let mut source = String::from("import WeylLib.DoubleTraceCertificate\n");
    if algebra {
        source.push_str("import WeylLib.DoubleAlgebraCertificate\n");
    }
    prelude(&mut source, group, n);
    writeln!(
        source,
        r#"abbrev I := Fin {rank}
def dims (i : I) : Nat := (#{dims:?} : Array Nat)[i.val]!
def fluxes : Array (Array (Fin {size})) := {}
def actions : Array (Array Value) := {}
def characters : Array (Array (Array Value)) := {}
def chi (i : I) (a t : Label) := ((characters[i.val]!)[a.id.val]!)[t.id.val]!
def links : Array Value := {links}
def spins : Array Value := {}
def fusion : Array (Array (List (I × Nat))) := {fusion}
def pairs : Array (List (Fin {size} × Fin {size})) := {supports}
def fibers : Array (Array (List (Fin {size}))) := {fibers}
def data : TraceInput Label {rank} where
  d := dims
  flux i j := ⟨(fluxes[i.val]!)[j.val]!⟩
  cell i g j k := (actions[i.val]!)[(g.id.val * dims i + k.val) * dims i + j.val]!
  χ := chi
  S i j := links[i.val * {rank} + j.val]!
  T i := spins[i.val]!
  channels i j := (fusion[i.val]!)[j.val]!
  pairs i := (pairs[i.val]!).map (fun p => (⟨p.1⟩, ⟨p.2⟩))
  fibers i t := ((fibers[i.val]!)[t.id.val]!).map Label.mk
def traceTable : TraceTable Label I := data.table z
theorem valid : data.Valid labelEquiv phi := by
  constructor <;> decide +kernel
theorem realized : Nonempty traceTable.Realization :=
  TraceInput.Valid.realized relation (by decide +kernel) valid
#print axioms realized
open CategoryTheory MonoidalCategory in
theorem vacuum_object : ∀ R : traceTable.Realization,
    Nonempty (TraceTable.simpleObject (R.labels 0) ≅ 𝟙_ (WeylLib.Topo.DoubleRep Label)) := by
  intro R
  exact R.vacuum 0 (by decide +kernel)
#print axioms vacuum_object"#,
        array(fluxes),
        array(actions),
        chars.nested(),
        array(category.t.iter().map(value)),
    )
    .unwrap();
    let mut names = vec!["realized".to_string(), "vacuum_object".to_string()];
    let mut facts = super::Obligations::default();
    facts.certify_many(
        &mut source,
        0..claims.len(),
        Fact::Traces,
        "realized",
        crate::modular::Context::Double,
    );
    super::double_algebra::append(category, claims, &mut source, &mut names, &mut facts)?;
    super::obstruction::untwisted(category, claims, &mut source, &mut names, &mut facts)?;
    super::double_lift::append(
        category,
        witnesses,
        claims,
        &mut source,
        &mut names,
        &mut facts,
    )?;
    super::restriction::append(category, claims, &mut source, &mut names, &mut facts)?;
    source.push_str("end\n");
    Ok(vec![Certificate::witness(source, names, facts)?])
}

#[cfg(test)]
mod tests {
    use super::super::proofs;
    use super::*;
    use crate::lean::LeanProject;
    use weyl_group::FinGroup;

    #[test]
    fn complete_double_trace() {
        let mut category = ModularCategory::from_quantum_double(FinGroup::symmetric(3)).unwrap();
        let mut claims = category
            .lagrangians
            .iter()
            .cloned()
            .map(|a| ModularClaim::Lagrangian(Box::new(a)))
            .collect::<Vec<_>>();
        assert_eq!(claims.len(), 4);
        claims.push(ModularClaim::NotLagrangian(vec![1, 0, 0, 0, 1, 0, 0, 0]));
        claims.push(ModularClaim::NotLagrangian(vec![0; 8]));
        // Correct total dimension with a nontrivial twist, then a bosonic
        // vector of correct dimension failing only S-invariance.
        claims.push(ModularClaim::NotLagrangian(vec![1, 0, 1, 0, 1, 0, 0, 0]));
        claims.push(ModularClaim::NotLagrangian(vec![1, 5, 0, 0, 0, 0, 0, 0]));
        // Average of the two modular vectors A+B+2C and A+B+2D. The
        // product C ⊗ D has no output among the proposed summands.
        claims.push(ModularClaim::NotLagrangian(vec![1, 1, 1, 0, 0, 1, 0, 0]));
        // The two electric charges have identical twists but different
        // dimensions, so exchanging them violates only the S test.
        let duality = claims.len();
        assert_eq!(category.t[1], category.t[2]);
        assert_ne!(category.s[0][1], category.s[0][2]);
        claims.push(ModularClaim::NotSymmetry(vec![0, 2, 1, 3, 4, 5, 6, 7]));
        let cases = claims.iter().collect::<Vec<_>>();
        let certificate = proofs(&category, &cases).unwrap().remove(0);
        for i in 0..category.lagrangians.len() {
            assert!(certificate.facts.contains(&(i, Fact::Traces)));
            assert!(certificate.facts.contains(&(i, Fact::Algebra)));
            assert!(certificate.facts.contains(&(i, Fact::Modules)));
            assert!(certificate.facts.contains(&(i, Fact::Branching)));
        }
        assert!(certificate.facts.contains(&(duality, Fact::Restriction)));
        for i in category.lagrangians.len()..duality {
            assert!(certificate.facts.contains(&(i, Fact::Obstruction)));
        }
        assert!(
            certificate
                .source
                .contains("TraceInput.not_occurs_of_phase")
        );
        assert!(certificate.source.contains("TraceInput.not_occurs_of_row"));
        assert!(certificate.names.iter().any(|n| n == "vacuum_object"));
        assert!(certificate.source.contains("R.not_occurs_of_product"));
        let project = LeanProject::discover();
        if let Some(reason) = project.unavailable() {
            eprintln!("skipped: {reason}");
            return;
        }
        let (table, names) = super::super::category_source(&category, &cases[4..]).unwrap();
        project.certify(&table, &names).unwrap();
        project
            .certify(&certificate.source, &certificate.names)
            .unwrap();

        // Conjugation interchanges the two nonreal twists. It preserves the
        // multiset of spins, but no longer matches the given labelled actions.
        let spins = category.t.iter().map(Cyclotomic::conj).collect::<Vec<_>>();
        let j = spins
            .iter()
            .zip(&category.t)
            .position(|(s, t)| s != t)
            .unwrap();
        category.t = spins;
        let wrong = proofs(&category, &[]).unwrap().remove(0);
        let (inputs, _) = wrong.source.split_once("theorem valid :").unwrap();
        // Prove rejection in the kernel. A timeout or an elaboration failure
        // would provide no evidence that the altered twists are inconsistent.
        let rejection = format!(
            r#"{inputs}
theorem rejected : ¬ data.Valid labelEquiv phi := by
  intro witness
  have h := witness.kink {j}
  revert h
  decide +kernel
#print axioms rejected
end
"#
        );
        project
            .certify(&rejection, &["rejected".to_string()])
            .unwrap();
    }
}
