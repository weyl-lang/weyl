use super::super::ModularRow;
use super::packed;
use std::fmt::Write;
use weyl_topo::lift::Monomial;
use weyl_topo::twisted_double::TwistedCharacters;
pub(super) fn append(
    d: &TwistedCharacters,
    rows: &[ModularRow],
    table: &Monomial,
    source: &mut String,
) {
    let rank = d.n_anyons();
    let size = d.group.order;
    let scale = d.n / d.omega.den;
    let Monomial {
        dims,
        offsets,
        fluxes,
        targets,
        chars,
    } = table;
    writeln!(
        source,
        r#"def dims := {}
def offsets := {}
def fluxes := {}
def targets := {}
def chars := {}
def channels := {}
def fusion (i j k : I) := channels ((i.val * {rank} + j.val) * {rank} + k.val)
def data : MonomialData Label I where
  phase a b c := phases ((a.id.val * {size} + b.id.val) * {size} + c.id.val) * {scale}
  dim a := dims a.val
  flux a i := ⟨Fin.ofNat {size} (fluxes (offsets a.val + i.val))⟩
  target a i x := targets ((offsets a.val + i.val) * {size} + x.id.val)
  χ a i x := chars ((offsets a.val + i.val) * {size} + x.id.val)
  S i j := links[i.val * {rank} + j.val]!
  T i := spins[i.val]!"#,
        packed(dims),
        packed(offsets),
        packed(fluxes),
        packed(targets),
        packed(chars),
        super::channels(rows)
    )
    .unwrap();
}

/// An entire fusion cube is expensive to reduce in a single kernel call.
/// Each row is a separate declaration, so the reduction cache is bounded.
pub(super) fn check_rows(source: &mut String, rank: usize, n: u32, fusion: bool) {
    for (name, body) in [
        (
            "linkRow",
            format!("∀ j, data.link {n} phi i j = data.S i j"),
        ),
        (
            "rankRow",
            format!(
                "∀ j, i ≤ j → ∀ k, data.rank {n} i j k = fusion i j k ∧ fusion i j k = fusion j i k"
            ),
        ),
    ] {
        if name == "rankRow" && !fusion {
            continue;
        }
        writeln!(source, "abbrev {name} (i : I) := {body}").unwrap();
        for i in 0..rank {
            writeln!(
                source,
                "theorem {name}{i} : {name} {i} := by decide +kernel"
            )
            .unwrap();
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
