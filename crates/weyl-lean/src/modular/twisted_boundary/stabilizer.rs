//! Search for finite refutations of permutations that fix S, T and the pure
//! charges but are not found among the gauge lifts. By the stabilizer theorem
//! (`WeylLib.TwistedDoubleStabilizer`) such a permutation must come from a gauge
//! automorphism `(e, η)`. One contradiction is recorded for every tuple of images
//! of a generating set, and Lean checks all of them.
use super::Presentation;
use super::{Fact, ModularClaim, packed};
use std::collections::VecDeque;
use std::fmt::Write;
use weyl_group::FinGroup;
use weyl_num::Cyclotomic;
use weyl_topo::twisted_double::TwistedCharacters;

/// Larger searches leave the claim open.
const MAX_TUPLES: usize = 4096;

/// A generating tuple of minimal length, with a word for every element.
fn words(g: &FinGroup) -> Option<(Vec<u32>, Vec<Vec<usize>>)> {
    let size = g.order as usize;
    let mut count = 1;
    for length in 0.. {
        if count > MAX_TUPLES {
            return None;
        }
        for code in 0..count {
            let gens = digits(code, size, length);
            let mut word: Vec<Option<Vec<usize>>> = vec![None; size];
            word[0] = Some(vec![]);
            let mut queue = VecDeque::from([0u32]);
            let mut found = 1;
            while let Some(x) = queue.pop_front() {
                for (i, &a) in gens.iter().enumerate() {
                    let y = g.multiply(x, a);
                    if word[y as usize].is_none() {
                        let mut next = word[x as usize].clone().unwrap();
                        next.push(i);
                        word[y as usize] = Some(next);
                        queue.push_back(y);
                        found += 1;
                    }
                }
            }
            if found == size {
                return Some((gens, word.into_iter().map(Option::unwrap).collect()));
            }
        }
        count *= size;
    }
    None
}

/// Base-`size` digits, most significant first, as read by the generated `reason`.
fn digits(code: usize, size: usize, length: usize) -> Vec<u32> {
    let mut out = vec![0; length];
    let mut rest = code;
    for slot in out.iter_mut().rev() {
        *slot = (rest % size) as u32;
        rest /= size;
    }
    out
}

struct Blocks<'a> {
    group: &'a FinGroup,
    table: Presentation<'a>,
    n: u32,
}

impl Blocks<'_> {
    fn trace(&self, i: usize, c: u32, h: u32) -> Cyclotomic {
        let mut sum = Cyclotomic::zero(self.n);
        for (k, &flux) in self.table.fluxes(i).iter().enumerate() {
            if flux != c {
                continue;
            }
            match self.table {
                Presentation::Monomial(t) => {
                    let at = (t.offsets[i] + k) * self.group.order as usize + h as usize;
                    if t.targets[at] == k {
                        sum = &sum + &Cyclotomic::root(self.n, i64::from(t.chars[at]));
                    }
                }
                Presentation::Matrix(t) => sum = &sum + &t[i].act[h as usize][k][k],
            }
        }
        sum
    }

    fn has_flux(&self, i: usize, c: u32) -> bool {
        self.table.fluxes(i).contains(&c)
    }

    /// `[kind, a, b, c, d]`, decoded by the generated `reason`.
    fn refusal(&self, p: &[usize], f: &[u32]) -> Option<([usize; 5], String)> {
        let size = self.group.order;
        let at = |x: u32| f[x as usize];
        for x in 0..size {
            for y in 0..size {
                if at(self.group.multiply(x, y)) != self.group.multiply(at(x), at(y)) {
                    return Some(([0, x as usize, y as usize, 0, 0], "[]".into()));
                }
            }
        }
        for x in 0..size {
            for y in 0..x {
                if at(x) == at(y) {
                    return Some(([1, x as usize, y as usize, 0, 0], "[]".into()));
                }
            }
        }
        for (i, &j) in p.iter().enumerate() {
            for c in 0..size {
                if self.has_flux(i, c) && !self.has_flux(j, at(c)) {
                    return Some(([2, i, c as usize, 0, 0], "[]".into()));
                }
            }
        }
        for c in 0..size {
            for h in 0..size {
                if self.group.multiply(c, h) != self.group.multiply(h, c) {
                    continue;
                }
                let mut first = None;
                for (i, &j) in p.iter().enumerate() {
                    if !self.has_flux(i, c) {
                        continue;
                    }
                    let a = self.trace(i, c, h);
                    let b = self.trace(j, at(c), at(h));
                    if a.is_zero() && b.is_zero() {
                        continue;
                    }
                    if let Some((k, x, y)) = &first {
                        let difference: Cyclotomic = &(x * &b) - &(&a * y);
                        if let Some(u) = difference.inv() {
                            return Some((
                                [3, *k, i, c as usize, h as usize],
                                crate::ribbon::value(&u),
                            ));
                        }
                    } else {
                        first = Some((i, a, b));
                    }
                }
            }
        }
        None
    }

    /// One refusal per tuple of images, or nothing when some tuple has none.
    fn search(
        &self,
        p: &[usize],
        words: &[Vec<usize>],
        length: usize,
    ) -> Option<Vec<([usize; 5], String)>> {
        let size = self.group.order as usize;
        (0..size.pow(length as u32))
            .map(|code| {
                let images = digits(code, size, length);
                let f: Vec<u32> = words
                    .iter()
                    .map(|w| w.iter().fold(0, |x, &i| self.group.multiply(x, images[i])))
                    .collect();
                self.refusal(p, &f)
            })
            .collect()
    }
}

/// Called after the lift search. A permutation without a complete set of refusals
/// stays open, and so does one that moves a pure charge to an object with flux.
pub(super) fn append(
    d: &TwistedCharacters,
    table: Presentation<'_>,
    claims: &[&ModularClaim],
    source: &mut String,
    names: &mut Vec<String>,
    facts: &mut crate::modular::Obligations,
) {
    let rank = d.n_anyons();
    let size = d.group.order;
    let n = d.n;
    let blocks = Blocks {
        group: &d.group,
        table,
        n,
    };
    let pure = |i: usize| (0..size).all(|c| c == 0 || !blocks.has_flux(i, c));
    let mut chosen = None;
    let mut imported = false;
    for (claim_idx, claim) in claims.iter().enumerate() {
        let (ModularClaim::Symmetry(p) | ModularClaim::NotSymmetry(p)) = claim else {
            continue;
        };
        if !super::is_permutation(p, rank)
            || facts.contains(&(claim_idx, Fact::Lift))
            || (0..rank).any(|i| pure(i) && !pure(p[i]))
        {
            continue;
        }
        let Some((gens, word)) = chosen.get_or_insert_with(|| words(&d.group)) else {
            return;
        };
        let Some(refusals) = blocks.search(p, word, gens.len()) else {
            continue;
        };
        if !imported {
            imported = true;
            source.insert_str(
                0,
                match table {
                    Presentation::Monomial(_) => "import WeylLib.TwistedDoubleStabilizerCheck\n",
                    Presentation::Matrix(_) => "import WeylLib.TwistedMatrixLift\n",
                },
            );
            writeln!(
                source,
                r#"def generators : List Label := ({gens:?} : List Nat).map fun g => ⟨Fin.ofNat {size} g⟩
def word (g : Label) : List Nat := (#{word:?} : Array (List Nat))[g.id.val]!
theorem spells : ∀ g, MonomialData.spell generators (word g) = g := by decide +kernel"#
            )
            .unwrap();
        }
        let excluded = match table {
            Presentation::Monomial(_) => "MonomialData.excluded",
            Presentation::Matrix(_) => "MatrixData.excluded",
        };
        let inverses = refusals
            .iter()
            .map(|r| r.1.as_str())
            .collect::<Vec<_>>()
            .join(",");
        let column = |k: usize| packed(&refusals.iter().map(|r| r.0[k]).collect::<Vec<_>>());
        writeln!(
            source,
            r#"
namespace Refused{claim_idx}
def image (i : I) := (#{p:?} : Array I)[i.val]!
def kind := {}
def one := {}
def two := {}
def three := {}
def four := {}
def inverses : Array Value := #[{inverses}]
def reason (l : List Label) : MonomialData.Refusal Label I :=
  let at' := l.foldl (fun a g => a * {size} + g.id.val) 0
  let element (k : Nat) : Label := ⟨Fin.ofNat {size} k⟩
  match kind at' with
  | 0 => .product (element (one at')) (element (two at'))
  | 1 => .collision (element (one at')) (element (two at'))
  | 2 => .flux (Fin.ofNat {rank} (one at')) (element (two at'))
  | _ => .phase (Fin.ofNat {rank} (one at')) (Fin.ofNat {rank} (two at'))
      (element (three at')) (element (four at')) inverses[at']!
theorem excluded (F : TwistedDouble w ⥤ TwistedDouble w) [F.IsEquivalence] [F.Braided]
    [F.Additive] [Functor.Linear ℂ F] : ¬ WeylLib.Topo.Symmetry.Acts X F image :=
  {excluded} valid primitive relation pos realized.complete image (by decide +kernel)
    generators word spells reason (by decide +kernel) F
#print axioms excluded
end Refused{claim_idx}"#,
            column(0),
            column(1),
            column(2),
            column(3),
            column(4)
        )
        .unwrap();
        names.push(format!("Refused{claim_idx}.excluded"));
        facts.bind(
            claim_idx,
            Fact::Restriction,
            format!("Refused{claim_idx}.excluded"),
        );
    }
}
