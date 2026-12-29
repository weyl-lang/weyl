//! General matrix projective representations for twisted doubles (`WeylLib.TwistedMatrix`).
//!
//! When a centralizer projective irrep has no inducing one-dimensional character (as occurs
//! starting at order 24, e.g. `C₂ × A₄`), this module builds exact cyclotomic action matrices
//! via Dixon's method (`weyl_topo::irrep::MatrixIrrep::construct`) and induces them to `G`.
#[cfg(test)]
use super::super::Certificate;
use super::super::ModularRow;
#[cfg(test)]
use super::super::entries;
use super::packed;
use std::fmt::Write;
use weyl_num::Cyclotomic;
use weyl_topo::{irrep::MatrixIrrep, twisted_double::TwistedCharacters};

pub(super) struct InducedObject {
    pub dim: usize,
    pub fluxes: Vec<u32>,
    /// `act[x][row][col]` for `x ∈ 0..|G|`, `row, col ∈ 0..dim`.
    pub act: Vec<Vec<Vec<Cyclotomic>>>,
}

/// Induce a centralizer projective irrep (monomial or non-monomial) to an exact
/// cyclotomic matrix representation of the twisted double `D^ω(G)`.
pub(super) fn induce_object(d: &TwistedCharacters, i: usize) -> Result<InducedObject, String> {
    let a = &d.anyons[i];
    let z = &d.centralizers[a.class];
    let irrep = z.irreps[a.irrep];
    let rep = MatrixIrrep::construct(&z.extension, &z.table, irrep)?;
    let group = &d.group;
    let size = group.order as usize;
    let n = d.n;
    let den = d.omega.den;
    let scale = n / den;
    let g = z.representative;
    let reps: Vec<u32> = group
        .left_cosets(&z.elements)
        .into_iter()
        .map(|x| group.inverse(x))
        .collect();
    let deg = rep.degree;
    let dim = reps.len() * deg;
    if dim != a.dim as usize {
        return Err("incorrect induced projective dimension".into());
    }

    let mut factor = vec![(0usize, 0usize); size];
    for (s, &u) in reps.iter().enumerate() {
        for (k, &h) in z.elements.iter().enumerate() {
            factor[group.multiply(h, u) as usize] = (s, k);
        }
    }

    let mut fluxes = Vec::with_capacity(dim);
    for &t in &reps {
        let f = group.conjugate(g, group.inverse(t));
        for _ in 0..deg {
            fluxes.push(f);
        }
    }

    let zero = Cyclotomic::zero(n);
    let mut act = vec![vec![vec![zero.clone(); dim]; dim]; size];
    for x in 0..group.order {
        for (r, &t) in reps.iter().enumerate() {
            let (s, k) = factor[group.multiply(t, x) as usize];
            let correction = d.theta(g, t, x) - d.theta(g, z.elements[k], reps[s]);
            let phase = Cyclotomic::root(n, i64::from(scale) * correction);
            let mat = &rep.matrices[(k as u32 * den) as usize];
            for alpha in 0..deg {
                for beta in 0..deg {
                    act[x as usize][r * deg + alpha][s * deg + beta] = &phase * &mat[alpha][beta];
                }
            }
        }
    }

    Ok(InducedObject { dim, fluxes, act })
}

#[cfg(test)]
fn packed_slices(size: usize, values: &[u32]) -> String {
    let slice_len = size * size;
    let width = values
        .iter()
        .map(|v| format!("{v:x}").len())
        .max()
        .unwrap_or(1);
    let bits = width * 4;
    let mut unique: Vec<String> = Vec::new();
    let mut slice_idx: Vec<usize> = Vec::with_capacity(size);
    for a in 0..size {
        let chunk = &values[a * slice_len..(a + 1) * slice_len];
        let hex = if chunk.iter().all(|&v| v == 0) {
            "0".to_string()
        } else {
            let mut digits = String::with_capacity(width * slice_len);
            for value in chunk.iter().rev() {
                write!(digits, "{value:0width$x}").unwrap();
            }
            format!("0x{digits}")
        };
        let pos = if let Some(p) = unique.iter().position(|s| s == &hex) {
            p
        } else {
            unique.push(hex);
            unique.len() - 1
        };
        slice_idx.push(pos);
    }
    let idx_table = packed(&slice_idx);
    let mut branches = String::new();
    for (k, hex) in unique.iter().enumerate() {
        if hex == "0" {
            writeln!(branches, "  | {k} => 0").unwrap();
        } else {
            writeln!(
                branches,
                "  | {k} => Nat.shiftRight {hex} ((b * {size} + c) * {bits}) % (2 ^ {bits})"
            )
            .unwrap();
        }
    }
    format!("fun a b c : Nat => match ({idx_table}) a with\n{branches}  | _ => 0")
}

/// Emit a standalone Lean certificate for a single simple object of `D^ω(G)`
/// (used for certifying individual non-monomial projective irreps even when the full
/// category exceeds the default kernel work budget).
#[cfg(test)]
pub(super) fn single_object_certificate(
    d: &TwistedCharacters,
    i: usize,
    spin: &Cyclotomic,
) -> Result<Certificate, String> {
    let obj = induce_object(d, i)?;
    let size = d.group.order;
    let n = d.n;
    let scale = n / d.omega.den;
    let dim = obj.dim;
    let flat_mats: Vec<&Cyclotomic> = obj
        .act
        .iter()
        .flat_map(|m| m.iter().flat_map(|row| row.iter()))
        .collect();
    let mut source = String::from("import WeylLib.TwistedMatrix\nimport Mathlib.Tactic.FinCases\n");
    super::super::double_trace::prelude(&mut source, &d.group, n);
    writeln!(
        source,
        r#"open CategoryTheory MonoidalCategory WeylLib.Cohomology
open WeylLib.Cohomology.TwistedDouble
def phases := {}
def fluxes := {}
def mats : Array Value := {}
def spinVal : Value := {}
def data : MatrixObjectData Label where
  phase a b c := phases a.id.val b.id.val c.id.val * {scale}
  dim := {dim}
  flux k := ⟨Fin.ofNat {size} (fluxes k.val)⟩
  act x i j := mats[(x.id.val * {dim} + i.val) * {dim} + j.val]!
  T := spinVal
set_option Elab.async false"#,
        packed_slices(size as usize, &d.omega.values),
        packed(&obj.fluxes),
        entries(n, flat_mats)?,
        super::super::entry(n, spin)?
    )
    .unwrap();

    writeln!(
        source,
        "abbrev cocycleAt (a : Label) := ∀ b c d, (data.phase b c d + data.phase a (b * c) d + data.phase a b c) % {n} = (data.phase (a * b) c d + data.phase a b (c * d)) % {n}"
    )
    .unwrap();
    for a in 0..size {
        writeln!(
            source,
            "theorem cocycleAt{a} : cocycleAt ⟨{a}⟩ := by decide +kernel"
        )
        .unwrap();
    }
    writeln!(
        source,
        "theorem cocycleAll : ∀ a, cocycleAt a := by\n  rintro ⟨a⟩\n  fin_cases a"
    )
    .unwrap();
    for a in 0..size {
        writeln!(source, "  · exact cocycleAt{a}").unwrap();
    }

    writeln!(
        source,
        "abbrev projAt (x : Label) := ∀ y i j, Scalar.dot phi (fun k => data.act x i k) (fun k => data.act y k j) = MatrixObjectData.timesRoot phi (data.thetaExp {n} (data.flux i) x y) (data.act (x * y) i j)"
    )
    .unwrap();
    for x in 0..size {
        writeln!(
            source,
            "theorem projAt{x} : projAt ⟨{x}⟩ := by decide +kernel"
        )
        .unwrap();
    }
    writeln!(
        source,
        "theorem projAll : ∀ x, projAt x := by\n  rintro ⟨x⟩\n  fin_cases x"
    )
    .unwrap();
    for x in 0..size {
        writeln!(source, "  · exact projAt{x}").unwrap();
    }

    writeln!(
        source,
        r#"theorem valid : data.Valid labelEquiv {n} phi where
  posN := by decide
  normalized := by decide +kernel
  cocycle := cocycleAll
  positive := by decide
  lengths := by decide +kernel
  preserves := by decide +kernel
  one := by decide +kernel
  projective := projAll
  spin := by decide +kernel
  simple := by decide +kernel
def zeta := Units.mk0 z (Complex.exp_ne_zero _)
theorem primitive : IsPrimitiveRoot (zeta : ℂ) {n} := Complex.isPrimitiveRoot_exp {n} (by decide)
theorem pos : 0 < phi.length := by decide +kernel
theorem simpleObj : Simple (valid.X primitive relation pos) :=
  valid.simple_obj primitive relation pos
theorem spinObj : rotation (valid.X primitive relation pos) = Scalar.eval z data.T • 𝟙 _ :=
  valid.spin_eq primitive relation pos
#print axioms simpleObj
#print axioms spinObj
end"#
    )
    .unwrap();
    Ok(Certificate {
        source,
        names: vec!["simpleObj".into(), "spinObj".into()],
        facts: Default::default(),
    })
}

/// Emit `MatrixData` declarations for an entire twisted double category when any
/// projective centralizer irrep lacks a monomial inducing line.
pub(super) fn append(
    d: &TwistedCharacters,
    rows: &[ModularRow],
    source: &mut String,
) -> Result<Vec<InducedObject>, String> {
    let mut objects = Vec::new();
    let rank = d.n_anyons();
    let size = d.group.order as usize;
    let n = d.n;
    let scale = n / d.omega.den;
    let mut dims = Vec::with_capacity(rank);
    let mut flux_offsets = Vec::with_capacity(rank);
    let mut mat_offsets = Vec::with_capacity(rank);
    let mut fluxes = Vec::new();
    let mut mats = Vec::new();

    for i in 0..rank {
        let obj = induce_object(d, i)
            .map_err(|e| format!("no exact matrices for simple object {i}: {e}"))?;
        dims.push(obj.dim);
        flux_offsets.push(fluxes.len());
        mat_offsets.push(mats.len());
        fluxes.extend_from_slice(&obj.fluxes);
        for m in &obj.act {
            for row in m {
                mats.extend_from_slice(row);
            }
        }
        objects.push(obj);
    }

    // A dense table contains many repeated zeroes and roots of unity. Keep
    // just one literal per distinct scalar to avoid elaborating huge arrays.
    let mut dictionary = std::collections::BTreeMap::new();
    let mut unique = Vec::new();
    let mut indices = Vec::with_capacity(mats.len());
    for entry in &mats {
        let index = dictionary.entry(entry).or_insert_with(|| {
            let index = unique.len();
            unique.push(crate::ribbon::value(entry));
            index
        });
        indices.push(*index);
    }
    let mut channels = vec![0u32; rank.pow(3)];
    for (i, row) in rows.iter().enumerate() {
        for (j, product) in row.products.iter().enumerate() {
            for &(k, m) in product {
                channels[(i * rank + j) * rank + k] = m;
            }
        }
    }

    writeln!(
        source,
        r#"def dims := {}
def fluxOffsets := {}
def matOffsets := {}
def fluxes := {}
def scalars : Array Value := #[{}]
def matIndex := {}
def channels := {}
def fusion (i j k : I) := channels ((i.val * {rank} + j.val) * {rank} + k.val)
def data : MatrixData Label I where
  phase a b c := phases ((a.id.val * {size} + b.id.val) * {size} + c.id.val) * {scale}
  dim a := dims a.val
  flux a k := ⟨Fin.ofNat {size} (fluxes (fluxOffsets a.val + k.val))⟩
  act a x i j := scalars[matIndex (matOffsets a.val + (x.id.val * dims a.val + i.val) * dims a.val + j.val)]!
  S i j := links[i.val * {rank} + j.val]!
  T i := spins[i.val]!"#,
        packed(&dims),
        packed(&flux_offsets),
        packed(&mat_offsets),
        packed(&fluxes),
        unique.join(","),
        packed(&indices),
        packed(&channels)
    )
    .unwrap();
    Ok(objects)
}

pub(super) fn check_rows(source: &mut String, rank: usize, size: u32, n: u32, fusion: bool) {
    writeln!(
        source,
        "abbrev cocycleAt (a : Label) := ∀ b c d, (data.phase b c d + data.phase a (b * c) d + data.phase a b c) % {n} = (data.phase (a * b) c d + data.phase a b (c * d)) % {n}"
    )
    .unwrap();
    for a in 0..size {
        writeln!(
            source,
            "theorem cocycleAt{a} : cocycleAt ⟨{a}⟩ := by decide +kernel"
        )
        .unwrap();
    }
    writeln!(
        source,
        "theorem cocycleAll : ∀ a, cocycleAt a := by\n  rintro ⟨a⟩\n  fin_cases a"
    )
    .unwrap();
    for a in 0..size {
        writeln!(source, "  · exact cocycleAt{a}").unwrap();
    }

    for (name, body) in [
        ("objRow", format!("(data.obj i).Valid labelEquiv {n} phi")),
        (
            "distinctRow",
            format!(
                "∀ j, i ≠ j → (data.obj i).diagTrace labelEquiv {n} phi (data.obj j) = MatrixObjectData.zeroVal phi"
            ),
        ),
        (
            "linkRow",
            format!("∀ j, data.link {n} phi i j = data.S i j"),
        ),
        (
            "rankRow",
            format!(
                "∀ j, i ≤ j → ∀ k, data.fusionTrace labelEquiv {n} phi i j k = MatrixObjectData.natVal phi ({size} * fusion i j k) ∧ fusion i j k = fusion j i k"
            ),
        ),
    ] {
        if name == "rankRow" && !fusion {
            continue;
        }
        writeln!(source, "abbrev {name} (i : I) := {body}").unwrap();
        for i in 0..rank {
            if name == "objRow" {
                writeln!(source, "abbrev obj{i} := data.obj {i}
abbrev proj{i} (x : Label) := ∀ y a b, Scalar.dot phi (fun r => obj{i}.act x a r) (fun r => obj{i}.act y r b) =
    MatrixObjectData.timesRoot phi (obj{i}.thetaExp {n} (obj{i}.flux a) x y) (obj{i}.act (x * y) a b)").unwrap();
                for g in 0..size {
                    writeln!(
                        source,
                        "theorem proj{i}_{g} : proj{i} ⟨{g}⟩ := by decide +kernel"
                    )
                    .unwrap();
                }
                writeln!(
                    source,
                    "theorem proj{i}All : ∀ x, proj{i} x := by\n  rintro ⟨x⟩\n  fin_cases x"
                )
                .unwrap();
                for g in 0..size {
                    writeln!(source, "  · exact proj{i}_{g}").unwrap();
                }
                writeln!(source,"theorem {name}{i} : {name} {i} := by refine ⟨by decide, by decide +kernel, cocycleAll, by decide, by decide +kernel, by decide +kernel, by decide +kernel, proj{i}All, by decide +kernel, by decide +kernel⟩").unwrap();
            } else if name == "distinctRow" && size >= 10 {
                for j in 0..rank {
                    writeln!(source, "theorem distinct{i}_{j} : ({i} : I) ≠ {j} → (data.obj {i}).diagTrace labelEquiv {n} phi (data.obj {j}) = MatrixObjectData.zeroVal phi := by decide +kernel").unwrap();
                }
                writeln!(
                    source,
                    "theorem {name}{i} : {name} {i} := by\n  intro j\n  fin_cases j"
                )
                .unwrap();
                for j in 0..rank {
                    writeln!(source, "  · exact distinct{i}_{j}").unwrap();
                }
            } else {
                writeln!(
                    source,
                    "theorem {name}{i} : {name} {i} := by decide +kernel"
                )
                .unwrap();
            }
        }
        writeln!(
            source,
            "theorem {name}s : ∀ i, {name} i := by\n  intro i\n  fin_cases i"
        )
        .unwrap();
        for i in 0..rank {
            writeln!(source, "  · exact {name}{i}").unwrap();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lean::LeanProject;
    use weyl_group::FinGroup;
    use weyl_topo::{GroupCohomology, NCocycle, twisted_double::TwistedQuantumDouble};

    /// Construct the order-24 non-monomial cup-product double `D^ω(C₂ × A₄)`, induce exact
    /// cyclotomic matrices for ALL 42 anyons (including all 6 non-monomial 2D projective
    /// irreps), and certify a non-monomial simple object in the Lean kernel with axiom audit.
    #[test]
    fn order_24_non_monomial_projective_irrep_certified_in_lean() {
        let c2 = FinGroup::cyclic(2);
        let a4 = FinGroup::alternating(4);
        let g = FinGroup::direct_product(&c2, &a4);
        assert_eq!(g.order, 24);
        let h2_a4 = GroupCohomology::compute(&a4, 2).unwrap();
        let beta = h2_a4.cocycle(&[1]);
        assert_eq!(beta.den, 2);

        let n = 24usize;
        let mut values = vec![0u32; n * n * n];
        for x in 0..n {
            let a = (x / 12) as u32;
            for y in 0..n {
                let h = (y % 12) as u32;
                for z in 0..n {
                    let k = (z % 12) as u32;
                    values[(x * n + y) * n + z] = (a * beta.value(&[h, k])) % 2;
                }
            }
        }
        let omega = NCocycle {
            order: 24,
            degree: 3,
            den: 2,
            values,
        };
        assert!(omega.is_cocycle(&g));
        let d = TwistedQuantumDouble::new(g, omega).unwrap();
        assert_eq!(d.n_anyons(), 42);

        // Verify ALL 42 anyons induce cleanly into exact cyclotomic matrices,
        // including the 6 genuinely non-monomial 2D projective irreps.
        let mut non_monomial_idx = None;
        for i in 0..d.n_anyons() {
            let obj = induce_object(&d, i).unwrap();
            assert_eq!(obj.dim, d.anyons[i].dim as usize);
            if non_monomial_idx.is_none()
                && d.anyons[i].dim == 2
                && d.centralizers[d.anyons[i].class].elements.len() == 24
            {
                non_monomial_idx = Some(i);
            }
        }
        let idx = non_monomial_idx.expect("non-monomial 2D projective irrep of C2 x A4");
        let cert = single_object_certificate(&d, idx, &d.t[idx]).unwrap();

        let lean = LeanProject::discover();
        if let Some(reason) = lean.unavailable() {
            eprintln!("skipped: {reason}");
            return;
        }
        lean.certify(&cert.source, &cert.names).unwrap();
    }

    /// The production certificate of `D^ω(S₃) [3]` (`rank = 8, n = 12`) with the matrix
    /// presentation in place of the monomial one: realization, distinctness, links, fusion
    /// traces, the electric boundary with its modules, the identity lift, a refused
    /// exchange and three excluded boundary vectors.
    #[test]
    fn full_matrix_category_certified_in_lean() {
        use super::super::super::{Fact, ModularCategory, ModularClaim, Table, Witnesses};

        let cat = ModularCategory::from_twisted_double(FinGroup::symmetric(3), &[3]).unwrap();
        let rank = cat.t.len();
        let lagrangian = ModularClaim::Lagrangian(Box::new(cat.lagrangians[0].clone()));
        let identity = ModularClaim::Symmetry((0..rank).collect());
        // Exchange the two non-vacuum electric charges of unequal dimensions.
        let exchange = ModularClaim::NotSymmetry(vec![0, 2, 1, 3, 4, 5, 6, 7]);
        // No vacuum, a simple object with nontrivial spin, and too small a dimension.
        let mut spin = vec![0; rank];
        spin[0] = 1;
        spin[cat.t.iter().position(|t| !t.is_one()).unwrap()] = 1;
        let mut unit = vec![0; rank];
        unit[0] = 1;
        let excluded = [vec![0; rank], spin, unit].map(ModularClaim::NotLagrangian);
        let mut claims = vec![&lagrangian, &identity, &exchange];
        claims.extend(&excluded);
        let w = Witnesses::new(&cat, &Table::of_category(&cat)).unwrap();
        let cert = super::super::certificate(&cat, &claims, &w, true)
            .unwrap()
            .remove(0);
        assert!(cert.source.contains("data : MatrixData Label I"));
        for fact in [Fact::Traces, Fact::Algebra, Fact::Modules, Fact::Branching] {
            assert!(cert.facts.contains(&(0, fact)), "{fact:?}");
        }
        assert!(cert.facts.contains(&(1, Fact::Lift)));
        assert!(cert.facts.contains(&(1, Fact::Transport)));
        assert!(cert.facts.contains(&(2, Fact::Restriction)));
        for i in 3..6 {
            assert!(cert.facts.contains(&(i, Fact::Obstruction)), "claim {i}");
        }
        for proof in [
            "not_occurs_of_vacuum",
            "not_occurs_of_phase",
            "not_occurs_of_dimension",
        ] {
            assert!(
                cert.source.contains(&format!("realized.{proof} ")),
                "{proof}"
            );
        }

        let lean = LeanProject::discover();
        if let Some(reason) = lean.unavailable() {
            eprintln!("skipped: {reason}");
            return;
        }
        lean.certify(&cert.source, &cert.names).unwrap();
    }
}
