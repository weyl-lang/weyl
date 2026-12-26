//! F/R coordinates for the chiral input of a doubled category.
use super::phase::{Coordinates, Phases, Product};
use super::{Certificate, Fact, ModularCategory, ModularClaim, array, entries, entry, fraction};
use crate::fusion::complex_field;
use std::collections::BTreeMap;
use std::fmt::Write;
use weyl_num::{Cyclotomic, cyclotomic_polynomial};
use weyl_topo::{FusionData, condensation::ModularOrigin};

pub(super) fn table(category: &ModularCategory, data: &FusionData) -> Result<String, String> {
    let n = data.n;
    // Read candidate dimensions and twists along (a, 1). Lean checks them
    // against the original F and R symbols and all doubled rows.
    let r = data.simples();
    if r == 0 || data.has_multiplicities() {
        return Err("expected nonempty multiplicity-free chiral data".into());
    }
    let dims = entries(n, category.dims.iter().step_by(r))?;
    let twists = entries(n, category.t.iter().step_by(r))?;
    let braiding = |a, b, c| entry(n, &data.r(a, b, c, 0, 0).map_err(|e| e.to_string())?);
    let mut zigzags = Vec::new();
    let mut channels = Vec::new();
    for a in 0..data.simples() {
        let b = data.dual(a);
        let unit = (0, 0, 0);
        let f = data.f(a, b, a, a, unit, unit);
        let (den, numerator) = fraction(n, &f)?;
        zigzags.push(format!("({b},{den},{numerator})"));
        let mut row = Vec::new();
        for b in 0..data.simples() {
            let mut terms = Vec::new();
            for &c in data.product(a, b) {
                let r = braiding(a, b, c)?;
                let t = braiding(b, a, c)?;
                terms.push(format!("({c},{r},{t})"));
            }
            row.push(format!("[{}]", terms.join(",")));
        }
        channels.push(array(row));
    }
    Ok(format!(
        "def chiral : Chiral := ⟨{dims}, {twists}, {}, {}⟩\n",
        array(zigzags),
        array(channels)
    ))
}

/// The integer reducer and the categorical trace use the same specified root.
fn field(source: &mut String, n: u32) {
    complex_field(source, n);
    let phi = cyclotomic_polynomial(n);
    writeln!(
        source,
        r#"def p : WeylLib.Chiral.Polynomial := ⟨{}, {:?}⟩
theorem root : Scalar.eval z p.lower + z ^ p.lower.length = 0 := by
  rw [show p.lower = phi by decide +kernel]
  exact relation"#,
        phi[0],
        &phi[1..phi.len() - 1]
    )
    .unwrap();
}

/// The kernel performs numeral division directly. Compact arrays avoid
/// expanding hundreds of nested array pushes for each F-symbol lookup.
fn pack(values: Vec<String>) -> Result<String, String> {
    let mut entries = Vec::new();
    let mut digits = String::new();
    for value in values.into_iter().rev() {
        let slot = entries.iter().position(|x| x == &value).unwrap_or_else(|| {
            entries.push(value);
            entries.len() - 1
        });
        let byte = u8::try_from(slot).map_err(|_| "chiral coefficient index exceeds one byte")?;
        write!(digits, "{byte:02x}").unwrap();
    }
    Ok(format!("⟨{},0x{digits}⟩", array(entries)))
}

fn coordinates(category: &ModularCategory, data: &FusionData) -> Result<String, String> {
    let r = data.simples();
    let n = data.n;
    let mut source = String::from(
        "import WeylLib.ChiralCertificate\nopen WeylLib.Chiral WeylLib.Topo.DoubleRep\nnoncomputable section\nset_option maxHeartbeats 16000000\nset_option maxRecDepth 16384\nset_option synthInstance.maxSize 10000\n",
    );
    field(&mut source, n);
    let mut numbers = BTreeMap::<Cyclotomic, String>::new();
    let mut symbol = |c: Cyclotomic| {
        let id = numbers.len();
        numbers.entry(c).or_insert_with(|| format!("v{id}")).clone()
    };
    let normalizers = category
        .dims
        .iter()
        .step_by(r)
        .map(|d| {
            (&category.total_dim * d)
                .inv()
                .ok_or("zero chiral dimension")
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut dual_channels = Vec::new();
    let mut fusion = Vec::new();
    let mut braid = Vec::new();
    let mut forward = Vec::new();
    let mut inverse = Vec::new();
    for a in 0..r {
        for b in 0..r {
            let weight = &category.dims[a * r] * &category.dims[b * r];
            for (c, normalizer) in normalizers.iter().enumerate() {
                let allowed = data.multiplicity(a, b, c) == 1;
                let value = data.r(a, b, c, 0, 0).map_err(|e| e.to_string())?;
                let split = if allowed {
                    &weight * normalizer
                } else {
                    Cyclotomic::zero(n)
                };
                fusion.push(allowed);
                dual_channels.push((value.conj(), split));
                braid.push(symbol(value));
                for d in 0..r {
                    for e in 0..r {
                        for f in 0..r {
                            let left = (e, 0, 0);
                            let right = (f, 0, 0);
                            forward.push(symbol(data.f(a, b, c, d, left, right)));
                            inverse.push(symbol(data.f_inverse(a, b, c, d, right, left)));
                        }
                    }
                }
            }
        }
    }
    let mut caps = Vec::new();
    let unit = (0, 0, 0);
    for a in 0..r {
        let cap = data
            .f(a, a, a, a, unit, unit)
            .inv()
            .ok_or("vanishing zigzag coefficient")?;
        caps.push(symbol(cap));
    }
    let caps = array(caps);
    let dims = array(category.dims.iter().step_by(r).cloned().map(&mut symbol));
    let twists = array(category.t.iter().step_by(r).cloned().map(&mut symbol));
    let mut reverse = Vec::new();
    let mut section = Vec::new();
    for (rev, split) in dual_channels {
        reverse.push(symbol(rev));
        section.push(symbol(split));
    }
    let reverse = array(reverse);
    let section = array(section);
    let bulk_dims = array(category.dims.iter().cloned().map(&mut symbol));
    let bulk_spins = array(category.t.iter().cloned().map(&mut symbol));
    let links = array(
        category
            .s
            .iter()
            .flatten()
            .map(|v| v * &category.total_dim)
            .map(&mut symbol),
    );
    let order = symbol(category.total_dim.clone());
    for (v, name) in &numbers {
        let (den, terms) = fraction(n, v)?;
        writeln!(
            source,
            "def {name} : Entry p := ⟨{terms}, rfl, {den}, by decide⟩"
        )
        .unwrap();
    }
    writeln!(
        source,
        "def raw : Input p {r} := ⟨#{fusion:?}, {}, {}, {}, {dims}, {twists}, {caps}⟩",
        pack(forward)?,
        pack(inverse)?,
        array(braid)
    )
    .unwrap();
    writeln!(
        source,
        "def W : Witness p := ⟨{reverse},{section},{bulk_dims},{bulk_spins},{links},{order}⟩"
    )
    .unwrap();
    writeln!(source, "theorem units : raw.UnitChecks := by decide +kernel\ntheorem allowedF : raw.SupportF := by decide +kernel\ntheorem allowedG : raw.Support := by decide +kernel").unwrap();
    for a in 0..r {
        writeln!(
            source,
            "theorem mixed{a} : raw.MixedPentagon {a} := by decide +kernel"
        )
        .unwrap();
    }
    writeln!(source, "theorem recoupling : (raw.symbols z).Recoupling :=\n  raw.recoupling root units allowedF allowedG (by\n    intro a\n    fin_cases a").unwrap();
    for a in 0..r {
        writeln!(source, "    · exact mixed{a}").unwrap();
    }
    writeln!(source, "  )").unwrap();
    for a in 0..r {
        writeln!(
            source,
            "theorem inv{a} : raw.InverseCheck {a} := by decide +kernel"
        )
        .unwrap();
    }
    writeln!(source,"theorem inverses : (raw.symbols z).Inverses := raw.inverses root (by\n  intro a\n  fin_cases a").unwrap();
    for a in 0..r {
        writeln!(source, "  · exact inv{a}").unwrap();
    }
    source.push_str(")\ntheorem splitting : raw.SplitCheck W := by decide +kernel\n");
    source.push_str("theorem ribbon : raw.RibbonCheck W := by decide +kernel\n");
    for assoc in ["F", "G"] {
        for a in 0..r {
            writeln!(
                source,
                "theorem pent{assoc}{a} : raw.PentagonCheck raw.{assoc} {a} := by decide +kernel"
            )
            .unwrap();
        }
        writeln!(source,"theorem pent{assoc} : ∀ a, raw.PentagonCheck raw.{assoc} a := by\n  intro a\n  fin_cases a").unwrap();
        for a in 0..r {
            writeln!(source, "  · exact pent{assoc}{a}").unwrap();
        }
        // Inverting the actual crossing reverses its source labels. On
        // the dual associator the forward braiding is instead the dual B.
        for (tag, braid) in [("R", "raw.R"), ("B", "(Input.rev W)")] {
            let braid = if matches!((assoc, tag), ("F", "B") | ("G", "R")) {
                format!("(Function.swap {braid})")
            } else {
                braid.to_owned()
            };
            writeln!(source,"theorem hex{assoc}{tag} : raw.HexagonCheck raw.{assoc} {braid} := by decide +kernel").unwrap();
        }
    }
    source.push_str("theorem trData : raw.TraceCheck W := by decide +kernel\n");
    for a in 0..r {
        writeln!(
            source,
            "theorem link{a} : raw.LinkCheck W {a} := by decide +kernel"
        )
        .unwrap();
    }
    source.push_str("theorem allLinks : ∀ a, raw.LinkCheck W a := by\n  intro a\n  fin_cases a\n");
    for a in 0..r {
        writeln!(source, "  · exact link{a}").unwrap();
    }
    source.push_str(r#"theorem coherence : (raw.symbols z).Coherent (fun a b c => Entry.eval z (Input.rev W a b c)) :=
  raw.coherent W root recoupling inverses ribbon pentF pentG hexFR hexFB hexGR hexGB
theorem traces : raw.Realizes W z := raw.realize W root coherence trData allLinks
theorem bimodule : (raw.symbols z).Section (fun a b c => Entry.eval z (Input.sectionAt W a b c)) :=
  raw.bimodule W root splitting
"#);
    writeln!(
        source,
        r#"theorem dimCheck : raw.DimensionCheck {n} := by decide +kernel
theorem turnCheck : raw.TurnCheck W {n} := by decide +kernel
theorem primitive : IsPrimitiveRoot z {n} := Complex.isPrimitiveRoot_exp {n} (by decide)
theorem positive : (raw.symbols z).Positive :=
  raw.positive root (by norm_num [z]) dimCheck
def over := Symbols.Coherent.first coherence (raw.supportF allowedF)
def pairedBraid := Symbols.Coherent.double coherence (raw.supportF allowedF)
def rotation := raw.rotation W root primitive turnCheck traces
def pairedRotation := Symbols.Rotation.paired over rotation
  (by simp [Input.symbols,turnCheck.1])
def presentation := Symbols.Realization.presentation traces pairedBraid pairedRotation positive
def algebra := Symbols.Diag.lagrangian coherence over pairedBraid positive bimodule
def boundary := Symbols.Diag.boundary coherence over pairedBraid positive bimodule
"#
    )
    .unwrap();
    Ok(source)
}

/// In the self-dual pointed case, coordinates split into a diagonal
/// and the complementary second factor. Extending in this basis keeps
/// the proposed tensorator trivial on any preserved diagonal.
fn pointed_lift(data: &FusionData, image: &[usize]) -> Option<(Product, Vec<usize>, Phases)> {
    let r = data.simples();
    let rank = r * r;
    if image.len() != rank || image.iter().copied().eq(0..rank) {
        return None;
    }
    let mut preimage = vec![usize::MAX; rank];
    for (i, &j) in image.iter().enumerate() {
        let slot = preimage.get_mut(j)?;
        if *slot != usize::MAX {
            return None;
        }
        *slot = i;
    }
    let n = u64::from(data.n);
    let mut prod = vec![vec![0; r]; r];
    let mut logs = vec![vec![0; r]; r];
    let exponent = |x: Cyclotomic| (0..n).find(|&k| Cyclotomic::root(data.n, k as i64) == x);
    for a in 0..r {
        for b in 0..r {
            let &[c] = data.product(a, b) else {
                return None;
            };
            prod[a][b] = c;
            logs[a][b] = exponent(data.r(a, b, c, 0, 0).ok()?)?;
        }
    }
    let mut f = vec![vec![vec![0; r]; r]; r];
    for a in 0..r {
        for b in 0..r {
            for c in 0..r {
                let i = prod[a][b];
                let j = prod[b][c];
                f[a][b][c] = exponent(data.f(a, b, c, prod[i][c], (i, 0, 0), (j, 0, 0)))?;
            }
        }
    }

    // (x,y) = (x,x) + (0,x+y). The second factor has larger generator
    // indices, hence its word comes first in descending order.
    let coords = Coordinates::new(&prod)?;
    let offset = coords.generators.len() - 1;
    let generators = coords
        .generators
        .iter()
        .map(|&i| i * (r + 1))
        .chain(coords.generators.iter().skip(1).copied())
        .collect();
    let words = (0..rank)
        .map(|i| {
            let (x, y) = (i / r, i % r);
            coords.words[prod[x][y]]
                .iter()
                .map(|&k| k + offset)
                .chain(coords.words[x].iter().copied())
                .collect()
        })
        .collect();
    let bulk = (0..rank)
        .map(|a| {
            (0..rank)
                .map(|b| prod[a / r][b / r] * r + prod[a % r][b % r])
                .collect()
        })
        .collect();
    let crossing = |a: usize, b: usize| (logs[a / r][b / r] + n - logs[a % r][b % r]) % n;
    let assoc =
        |a: usize, b: usize, c: usize| (f[a / r][b / r][c / r] + n - f[a % r][b % r][c % r]) % n;
    let table = Coordinates { generators, words }.tensorator(
        &bulk,
        n,
        |a, b| (crossing(a, b) + n - crossing(preimage[a], preimage[b])) % n,
        |a, b, c| (assoc(preimage[a], preimage[b], preimage[c]) + n - assoc(a, b, c)) % n,
    );
    Some((prod, preimage, table))
}

fn append_lift(
    category: &ModularCategory,
    data: &FusionData,
    image: &[usize],
    index: usize,
    source: &mut String,
    names: &mut Vec<String>,
    facts: &mut Vec<(usize, Fact)>,
) {
    let Some((prod, preimage, table)) = pointed_lift(data, image) else {
        return;
    };
    if !source.starts_with("import WeylLib.ChiralLiftCertificate\n") {
        source.insert_str(0, "import WeylLib.ChiralLiftCertificate\n");
    }
    let r = prod.len();
    let prod = array(prod.iter().map(|row| format!("#{row:?}")));
    let table = array(table.iter().map(|row| format!("#{row:?}")));
    writeln!(
        source,
        r#"def chart{index} : PointAction {r} where
  product i j := (({prod} : Array (Array (Fin {r})))[i.val]!)[j.val]!
  image i := (#{image:?} : Array (Fin ({r}*{r})))[i.val]!
  preimage i := (#{preimage:?} : Array (Fin ({r}*{r})))[i.val]!
  angle i j := (({table} : Array (Array Nat))[i.val]!)[j.val]!
theorem liftCheck{index} : chart{index}.Checks raw W := by decide +kernel"#
    )
    .unwrap();
    for a in 0..r * r {
        writeln!(source, "theorem path{index}_{a} : chart{index}.Associative raw (Input.pairIndex {a}) := by decide +kernel").unwrap();
    }
    writeln!(
        source,
        r#"theorem paths{index} : ∀ a, chart{index}.Associative raw a := by
  intro a
  obtain ⟨i,rfl⟩ := (Input.pairIndex (r := {r})).surjective a
  fin_cases i"#
    )
    .unwrap();
    for a in 0..r * r {
        writeln!(source, "  · exact path{index}_{a}").unwrap();
    }
    let args = format!("raw W root primitive pairedBraid liftCheck{index} paths{index}");
    writeln!(source, "def lifted{index} := chart{index}.action {args}").unwrap();
    names.push(format!("lifted{index}"));
    facts.push((index, Fact::Lift));
    if (0..r).all(|i| image[i * (r + 1)].is_multiple_of(r + 1)) {
        let listed = super::restriction::listed(category);
        writeln!(source, r#"theorem listed{index} :
    ∀ v ∈ ([{listed}] : List (Array Nat)), v.size = {r} * {r} ∧
      ∀ i : Fin {r} × Fin {r}, Input.multiplicity v i = if i.1 = i.2 then 1 else 0 :=
  by decide +kernel
theorem keeps{index} : chart{index}.Diagonal p := by decide +kernel
def transported{index} :=
  (chart{index}.preserves {args} keeps{index}).transport over pairedBraid coherence positive bimodule"#).unwrap();
        names.push(format!("listed{index}"));
        names.push(format!("transported{index}"));
        facts.push((index, Fact::Transport));
    }
}

pub(super) fn proofs(
    category: &ModularCategory,
    claims: &[&ModularClaim],
) -> Result<Vec<Certificate>, String> {
    let ModularOrigin::Chiral(data) = &category.origin else {
        return Ok(vec![]);
    };
    if claims.is_empty()
        || data.has_multiplicities()
        || data.simples() == 0
        || data.simples() > 4
        || (0..data.simples()).any(|a| data.dual(a) != a)
    {
        return Ok(vec![]);
    }
    let r = data.simples();
    if category.dims.len() != r * r || category.t.len() != r * r {
        return Err("chiral double has the wrong number of simple labels".into());
    }
    let mut source = coordinates(category, data)?;
    let mut names = vec!["presentation".into(), "algebra".into(), "boundary".into()];
    let mut facts = Vec::new();
    // Select the form of the obstruction witness. Lean checks this
    // square condition and dimension one before applying the bound.
    let pointed = category.is_pointed();
    let n = data.n;
    if claims
        .iter()
        .any(|claim| matches!(claim, ModularClaim::NotLagrangian(_)))
    {
        if pointed {
            source.push_str("theorem pointedCheck : raw.PointedCheck := by decide +kernel\n");
        } else {
            writeln!(source, "theorem uniquenessCheck : raw.UniquenessCheck W {n} := by decide +kernel\ndef rigidDiagonal := raw.uniqueness W root primitive traces positive uniquenessCheck").unwrap();
        }
    }
    for (index, claim) in claims.iter().enumerate() {
        facts.push((index, Fact::Traces));
        match claim {
            ModularClaim::Lagrangian(algebra) if algebra.boundary.branching_complete => {
                let k = &algebra.multiplicities;
                let b = &algebra.boundary;
                let branch = b.branching.iter().flatten().collect::<Vec<_>>();
                let fusion = b
                    .fusion_rules
                    .iter()
                    .flatten()
                    .flatten()
                    .collect::<Vec<_>>();
                writeln!(
                    source,
                    r#"def K{index} : Array Nat := #{k:?}
def B{index} : Array Nat := #{branch:?}
def M{index} : Array Nat := #{fusion:?}
theorem checked{index} : raw.BoundaryCheck K{index} B{index} M{index} := by decide +kernel
theorem certified{index} : Symbols.Diag.Verified coherence over pairedBraid positive bimodule
    (Input.multiplicity K{index}) (Input.coefficient B{index}) (Input.coefficient M{index}) :=
  raw.certified W K{index} B{index} M{index} traces over pairedBraid positive bimodule checked{index}"#
                )
                .unwrap();
                names.push(format!("certified{index}"));
                facts.extend([
                    (index, Fact::Algebra),
                    (index, Fact::Modules),
                    (index, Fact::Branching),
                ]);
            }
            ModularClaim::NotLagrangian(k) => {
                writeln!(source, "def K{index} : Array Nat := #{k:?}").unwrap();
                if pointed {
                    writeln!(
                        source,
                        r#"theorem bad{index} : K{index}.size = {r} * {r} ∧ ¬ raw.PointedRequirements W K{index} {n} := by decide +kernel
def obstruction{index} := raw.excludePointed W K{index} root primitive traces pairedBraid positive pointedCheck bad{index}"#
                    ).unwrap();
                } else {
                    writeln!(
                        source,
                        r#"theorem bad{index} : Input.NotDiagonal (r := {r}) K{index} := by decide +kernel
def obstruction{index} := raw.exclude W K{index} traces pairedBraid positive rigidDiagonal bad{index}"#
                    ).unwrap();
                }
                names.push(format!("obstruction{index}"));
                facts.push((index, Fact::Obstruction));
            }
            ModularClaim::Symmetry(image) if pointed => {
                append_lift(
                    category,
                    data,
                    image,
                    index,
                    &mut source,
                    &mut names,
                    &mut facts,
                );
            }
            _ => {}
        }
    }
    for name in &names {
        writeln!(source, "#print axioms {name}").unwrap();
    }
    if claims
        .iter()
        .any(|c| matches!(c, ModularClaim::Symmetry(_)))
    {
        // Keep the same row-major order as Input.flatten and the branching
        // matrix. The identity fixes the full algebra, including its splitting.
        writeln!(
            source,
            r#"namespace ChiralAction
abbrev I := Fin ({r} * {r})
local instance : WeylLib.Topo.ModularCategory (Symbols.Family (Fin {r} × Fin {r})) :=
  presentation.M
abbrev X (i : I) := Symbols.point (finProdFinEquiv.symm i : Fin {r} × Fin {r})"#
        )
        .unwrap();
        let prior = names.len();
        super::identities(r * r, claims, &mut source, &mut names, &mut facts);
        for name in &mut names[prior..] {
            name.insert_str(0, "ChiralAction.");
        }
        source.push_str("end ChiralAction\n");
    }
    super::restriction::append(category, claims, &mut source, &mut names, &mut facts)?;
    source.push_str("end\n");
    Ok(vec![Certificate {
        source,
        names,
        facts,
    }])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lean::LeanProject;
    use weyl_topo::condensation::CandidateError;

    fn example(data: FusionData, extra: Option<usize>) -> Certificate {
        let c = ModularCategory::from_chiral_double("chiral", data).unwrap();
        let pos = ModularClaim::Lagrangian(Box::new(c.lagrangians[0].clone()));
        let mut k = vec![0; c.dims.len()];
        k[0] = 1;
        if let Some(i) = extra {
            k[i] = 1;
        }
        let neg = ModularClaim::NotLagrangian(k);
        let proof = proofs(&c, &[&pos, &neg]).unwrap().pop().unwrap();
        assert_eq!(
            proof.facts,
            [
                (0, Fact::Traces),
                (0, Fact::Algebra),
                (0, Fact::Modules),
                (0, Fact::Branching),
                (1, Fact::Traces),
                (1, Fact::Obstruction)
            ]
        );
        proof
    }

    #[test]
    fn diagonal_and_chiral_obstructions() {
        let project = LeanProject::discover();
        for (data, extra) in [
            (FusionData::semion(), None),
            (FusionData::fibonacci(), Some(2)),
            (FusionData::ising(), Some(6)),
        ] {
            let proof = example(data, extra);
            if let Some(reason) = project.unavailable() {
                eprintln!("skipped kernel check: {reason}");
                continue;
            }
            project.certify(&proof.source, &proof.names).unwrap();
        }
    }

    #[test]
    fn all_builtin_simple_actions_and_transport() {
        let project = LeanProject::discover();
        for data in [
            FusionData::semion(),
            FusionData::fibonacci(),
            FusionData::ising(),
        ] {
            let r = data.simples();
            let c = ModularCategory::from_chiral_double("chiral", data).unwrap();
            let labels = (0..r * r).collect::<Vec<_>>();
            let left = c.anyon_names[1].clone();
            let right = c.anyon_names[r].clone();
            let id = c
                .verify_duality("id", Some(&[(left.clone(), left.clone())]))
                .unwrap();
            assert_eq!(id.perm, labels);
            let id = ModularClaim::Symmetry(id.perm);
            let flip = [(left.clone(), right.clone()), (right, left)];
            let Err(CandidateError::Refuted(_, ModularClaim::NotSymmetry(swap))) =
                c.verify_duality("flip", Some(&flip))
            else {
                panic!("swapping the two chiral generators must violate twist")
            };
            let wrong = ModularClaim::NotSymmetry(swap);
            let mut proof = proofs(&c, &[&id, &wrong, &id]).unwrap().pop().unwrap();
            for fact in [Fact::Lift, Fact::Transport] {
                assert!(proof.facts.contains(&(0, fact)));
                assert!(proof.facts.contains(&(2, fact)));
            }
            assert!(proof.facts.contains(&(1, Fact::Restriction)));

            // Exhaust all braided linear actions using the actual categorical
            // traces. An injective vector distinguishes every pair of labels,
            // even when several labels have identical twists (Ising).
            proof
                .source
                .truncate(proof.source.strip_suffix("end\n").unwrap().len());
            writeln!(
                proof.source,
                r#"theorem allLabelsFixed : labelModel.Fixed [#{labels:?}] :=
  Symmetry.fixed labelModel encoded (by decide +kernel)
#print axioms allLabelsFixed
end"#
            )
            .unwrap();
            proof.names.push("allLabelsFixed".into());
            if project.unavailable().is_none() {
                project.certify(&proof.source, &proof.names).unwrap();
            }
        }
    }

    #[test]
    fn asymmetric_braiding_and_other_pointed_boundaries() {
        let c =
            ModularCategory::from_chiral_double("toric", FusionData::abelian_double(2)).unwrap();
        let mut claims = vec![
            ModularClaim::Lagrangian(Box::new(c.lagrangians[0].clone())),
            ModularClaim::Symmetry(c.verify_duality("id", Some(&[])).unwrap().perm),
        ];
        // Simultaneous electric/magnetic exchange preserves the diagonal,
        // but requires a nontrivial tensorator in this asymmetric gauge.
        let flip = [0, 2, 1, 3];
        let mapping = c
            .anyon_names
            .iter()
            .enumerate()
            .map(|(i, x)| {
                (
                    x.clone(),
                    c.anyon_names[4 * flip[i / 4] + flip[i % 4]].clone(),
                )
            })
            .collect::<Vec<_>>();
        let exchange = c.verify_duality("EM", Some(&mapping)).unwrap();
        let submit = |items: &[usize]| {
            let anyons = items
                .iter()
                .map(|&i| (c.anyon_names[i].as_str(), 1))
                .collect::<Vec<_>>();
            c.verify_condensation(&anyons)
        };
        for invalid in [
            [0, 1, 2, 3], // a fermion
            [0, 1, 2, 5], // all bosons but not closed under fusion
            [0, 1, 1, 1], // an invertible summand repeated
        ] {
            let Err(CandidateError::Refuted(_, claim @ ModularClaim::NotLagrangian(_))) =
                submit(&invalid)
            else {
                panic!("expected a negative claim for {invalid:?}")
            };
            claims.push(claim);
        }
        // Independent copies of the magnetic subgroup give a second
        // isotropic support. Its omission from the catalog is no obstruction.
        let other = [0, 1, 4, 5];
        assert!(matches!(
            submit(&other),
            Err(CandidateError::Undetermined(_))
        ));
        let mut k = vec![0; c.t.len()];
        for i in other {
            k[i] = 1;
        }
        claims.push(ModularClaim::Symmetry(exchange.perm));
        let refs = claims.iter().collect::<Vec<_>>();
        let mut proof = proofs(&c, &refs).unwrap().pop().unwrap();
        for (index, fact) in [
            (0, Fact::Algebra),
            (0, Fact::Modules),
            (0, Fact::Branching),
            (1, Fact::Lift),
            (1, Fact::Transport),
            (2, Fact::Obstruction),
            (3, Fact::Obstruction),
            (4, Fact::Obstruction),
            (5, Fact::Lift),
            (5, Fact::Transport),
        ] {
            assert!(proof.facts.contains(&(index, fact)));
        }
        writeln!(
            proof.source,
            r#"theorem otherSupport : raw.PointedRequirements W #{k:?} 2 := by decide +kernel
#print axioms otherSupport"#
        )
        .unwrap();
        proof.names.push("otherSupport".into());
        let project = LeanProject::discover();
        if let Some(reason) = project.unavailable() {
            eprintln!("skipped kernel check: {reason}");
            return;
        }
        project.certify(&proof.source, &proof.names).unwrap();
    }

    #[test]
    fn equal_dimension_refusals() {
        let project = LeanProject::discover();
        // For Semion the two off-diagonal choices have maximal dimension.
        // For Ising the three fermion pairs also have maximal dimension
        // and trivial spin, but violate the invertible-channel bound.
        for (data, vectors) in [
            (
                FusionData::semion(),
                vec![vec![1, 1, 0, 0], vec![1, 0, 1, 0]],
            ),
            (FusionData::ising(), vec![vec![1, 0, 0, 0, 0, 0, 0, 0, 3]]),
        ] {
            let c = ModularCategory::from_chiral_double("chiral", data).unwrap();
            let cases = vectors
                .into_iter()
                .map(ModularClaim::NotLagrangian)
                .collect::<Vec<_>>();
            let claims = cases.iter().collect::<Vec<_>>();
            let proof = proofs(&c, &claims).unwrap().pop().unwrap();
            for index in 0..cases.len() {
                assert!(proof.facts.contains(&(index, Fact::Obstruction)));
            }
            if project.unavailable().is_none() {
                project.certify(&proof.source, &proof.names).unwrap();
            }
        }
    }

    #[test]
    fn tampered_categorical_witnesses_rejected() {
        let project = LeanProject::discover();
        if let Some(reason) = project.unavailable() {
            eprintln!("skipped: {reason}");
            return;
        }
        let proof = example(FusionData::fibonacci(), Some(2));
        // Test rejection in the kernel without forcing Lean to render a
        // counterexample for a deeply nested dependent universal quantifier.
        let (prelude, _) = proof.source.split_once("theorem checked0").unwrap();
        let mut source = prelude.to_owned();
        let mut names = Vec::new();
        for (i, proposition) in [
            "Input.InverseCheck (r := 2) (p := p) { raw with inverse := ⟨#[],0⟩ } 1",
            "raw.SplitCheck { W with split := #[] }",
            "Input.DimensionCheck (r := 2) (p := p) { raw with dims := #[] } 10",
            "raw.TurnCheck { W with spins := #[] } 10",
            "raw.LinkCheck { W with links := #[] } 1",
            "raw.BoundaryCheck K0 (B0.set! 0 0) M0",
            "Input.NotDiagonal (r := 2) K0",
            "raw.UniquenessCheck { W with reverse := #[] } 10",
        ]
        .iter()
        .enumerate()
        {
            let name = format!("reject{i}");
            writeln!(
                source,
                "theorem {name} : ¬ ({proposition}) := by decide +kernel\n#print axioms {name}"
            )
            .unwrap();
            names.push(name);
        }
        source.push_str("end\n");
        project.certify(&source, &names).unwrap();
    }
}
