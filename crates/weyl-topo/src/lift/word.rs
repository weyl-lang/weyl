use super::{Search, SkipReason, automorphisms, partial, visit_maps};
use crate::condensation::ModularCategory;
use crate::{Cocycle, RibbonElement, double::DoubleCharacters};
use partial::Splitting;
use std::collections::{BTreeSet, VecDeque};
use weyl_group::FinGroup;
/// An automorphism of the input group that induces the permutation `p`.
fn relabel(g: &FinGroup, rows: &[RibbonElement], p: &[usize]) -> Option<Vec<u32>> {
    let matches = |a: u32, b: u32, x: u32, y: u32| {
        p.iter()
            .enumerate()
            .all(|(i, &j)| rows[i].coefficient(x, a) == rows[j].coefficient(y, b))
    };
    let mut found = None;
    visit_maps(g, &matches, &mut |f| {
        found = Some(f);
        true
    });
    found
}

/// The most group automorphisms read off as generators of the word search.
const MAX_AUTOMORPHISMS: usize = 1024;
/// The most permutations of simple objects the word search reaches.
const MAX_WORD_IMAGES: usize = 4096;

/// One automorphism for every nontrivial permutation of the simple objects that group
/// automorphisms induce. Exceeding [`MAX_AUTOMORPHISMS`] skips the whole list.
pub fn relabellings(d: &DoubleCharacters, rows: &[RibbonElement]) -> Search<Vec<Step>> {
    relabellings_with_limit(d, rows, MAX_AUTOMORPHISMS)
}

fn relabellings_with_limit(
    d: &DoubleCharacters,
    rows: &[RibbonElement],
    limit: usize,
) -> Search<Vec<Step>> {
    let mut steps: Vec<Step> = Vec::new();
    let maps = match automorphisms(&d.group, limit, |_, _, _, _| true) {
        Search::Skipped(r) => return Search::Skipped(r),
        Search::Found(m) => m,
        Search::Exhausted => return Search::Exhausted,
    };
    for f in maps {
        let image = rows
            .iter()
            .map(|row| {
                let mut out = RibbonElement::zero(d.n);
                for (x, a, value) in row.terms() {
                    out.add_term(f[x as usize], f[a as usize], value);
                }
                rows.iter().position(|r| *r == out)
            })
            .collect::<Option<Vec<_>>>();
        if let Some(image) = image
            && image.iter().enumerate().any(|(i, &j)| i != j)
            && steps.iter().all(|s| s.image != image)
        {
            steps.push(Step {
                change: Change::Relabel(f),
                image,
            });
        }
    }
    Search::Found(steps)
}
pub enum Change {
    Relabel(Vec<u32>),
    Fourier(Splitting),
    Twist(Cocycle),
}

/// A braided autoequivalence with its permutation of the simple objects.
pub struct Step {
    pub change: Change,
    pub image: Vec<usize>,
}

/// Braided autoequivalences whose composite induces a permutation: the distinct factors,
/// and the word in them, first applied first.
pub struct Lift {
    pub steps: Vec<Step>,
    pub word: Vec<usize>,
}

/// A shortest word inducing `p` among available generators. If relabellings exceed
/// the limit, try Fourier transforms and twists alone and report an incomplete miss.
pub fn discover(
    c: &ModularCategory,
    d: &DoubleCharacters,
    chars: &[RibbonElement],
    p: &[usize],
) -> Search<Lift> {
    discover_with_limit(c, d, chars, p, MAX_AUTOMORPHISMS)
}

fn discover_with_limit(
    c: &ModularCategory,
    d: &DoubleCharacters,
    chars: &[RibbonElement],
    p: &[usize],
    limit: usize,
) -> Search<Lift> {
    if chars.len() != d.n_anyons() || !super::is_permutation(p, chars.len()) {
        return Search::Exhausted;
    }
    if let Some(f) = relabel(&d.group, chars, p) {
        return Search::Found(Lift {
            steps: vec![Step {
                change: Change::Relabel(f),
                image: p.to_vec(),
            }],
            word: vec![0],
        });
    }
    let (splittings, pairing_limit) = partial::splittings(&d.group, d.n);
    let fourier = splittings.into_iter().filter_map(|split| {
        let image = split.image(d, chars)?;
        Some(Step {
            change: Change::Fourier(split),
            image,
        })
    });
    let twists = c.lagrangians.iter().filter_map(|a| {
        let (h, psi) = a.subgroup_witness.as_ref()?;
        let (twist, image) = d.cocycle_image(h, psi)?;
        Some(Step {
            change: Change::Twist(twist),
            image,
        })
    });
    let mut generators: Vec<Step> = fourier.chain(twists).collect();
    if generators.is_empty() {
        return Search::missing(pairing_limit);
    }
    let skipped = match relabellings_with_limit(d, chars, limit) {
        Search::Found(m) => {
            generators.extend(m);
            None
        }
        Search::Skipped(r) => Some(r),
        Search::Exhausted => None,
    };
    let word = match shortest_word(&generators, p) {
        Search::Found(w) => w,
        Search::Skipped(r) => return Search::Skipped(r),
        Search::Exhausted => return Search::missing(skipped.or(pairing_limit)),
    };
    let mut used = word.clone();
    used.sort_unstable();
    used.dedup();
    let word = word
        .iter()
        .map(|g| used.binary_search(g).expect("a letter of the word"))
        .collect();
    let steps = generators
        .into_iter()
        .enumerate()
        .filter(|(g, _)| used.binary_search(g).is_ok())
        .map(|(_, step)| step)
        .collect();
    Search::Found(Lift { steps, word })
}

/// `second ∘ first` as permutations.
pub fn then(first: &[usize], second: &[usize]) -> Vec<usize> {
    first.iter().map(|&a| second[a]).collect()
}

/// Breadth-first search for a nonempty word in `generators` whose composite is `p`.
fn shortest_word(generators: &[Step], p: &[usize]) -> Search<Vec<usize>> {
    let mut limit = None;
    let identity: Vec<usize> = (0..p.len()).collect();
    let mut seen = BTreeSet::from([identity.clone()]);
    let mut queue = VecDeque::from([(identity, Vec::new())]);
    while let Some((image, word)) = queue.pop_front() {
        for (g, step) in generators.iter().enumerate() {
            let next = then(&image, &step.image);
            let mut longer: Vec<usize> = word.clone();
            longer.push(g);
            if next == p {
                return Search::Found(longer);
            }
            if seen.len() >= MAX_WORD_IMAGES && !seen.contains(&next) {
                limit = Some(SkipReason::Other("word image limit".into()));
            } else if seen.insert(next.clone()) {
                queue.push_back((next, longer));
            }
        }
    }
    Search::missing(limit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::condensation::ModularOrigin;

    #[test]
    fn skipped_relabellings_still_allow_fourier_words() {
        let c = ModularCategory::from_quantum_double(FinGroup::symmetric(3)).unwrap();
        let ModularOrigin::Double(d) = &c.origin else {
            unreachable!()
        };
        let chars = d.creating_rows();
        let mut p = partial::splittings(&d.group, d.n).0[0]
            .image(d, &chars)
            .unwrap();
        let Search::Found(lift) = discover_with_limit(&c, d, &chars, &p, 1) else {
            panic!("missing Fourier lift")
        };
        assert!(matches!(lift.steps[0].change, Change::Fourier(_)));
        p.swap(0, 1);
        assert!(matches!(
            discover_with_limit(&c, d, &chars, &p, 1),
            Search::Skipped(SkipReason::AutomorphismLimit(1))
        ));
    }
}
