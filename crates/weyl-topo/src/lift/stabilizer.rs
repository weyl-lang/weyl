use super::{Presentation, Search, SkipReason};
use crate::twisted_double::TwistedCharacters;
use std::collections::VecDeque;
use weyl_group::FinGroup;
use weyl_num::Cyclotomic;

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

/// Base-`size` digits, most significant first.
fn digits(code: usize, size: usize, length: usize) -> Vec<u32> {
    let mut out = vec![0; length];
    let mut rest = code;
    for slot in out.iter_mut().rev() {
        *slot = (rest % size) as u32;
        rest /= size;
    }
    out
}

struct Blocks<'a, P> {
    group: &'a FinGroup,
    table: &'a P,
    n: u32,
}

impl<P: Presentation> Blocks<'_, P> {
    fn trace(&self, i: usize, c: u32, h: u32) -> Cyclotomic {
        let mut sum = Cyclotomic::zero(self.n);
        for (k, &flux) in self.table.fluxes(i).iter().enumerate() {
            if flux != c {
                continue;
            }
            sum = &sum
                + &self
                    .table
                    .diagonal(self.n, self.group.order as usize, i, k, h as usize);
        }
        sum
    }

    fn has_flux(&self, i: usize, c: u32) -> bool {
        self.table.fluxes(i).contains(&c)
    }

    fn refusal(&self, p: &[usize], f: &[u32]) -> Option<Conflict> {
        let size = self.group.order;
        let at = |x: u32| f[x as usize];
        for x in 0..size {
            for y in 0..size {
                if at(self.group.multiply(x, y)) != self.group.multiply(at(x), at(y)) {
                    return Some(Conflict::Product(x, y));
                }
            }
        }
        for x in 0..size {
            for y in 0..x {
                if at(x) == at(y) {
                    return Some(Conflict::Collision(x, y));
                }
            }
        }
        for (i, &j) in p.iter().enumerate() {
            for c in 0..size {
                if self.has_flux(i, c) && !self.has_flux(j, at(c)) {
                    return Some(Conflict::Flux { simple: i, flux: c });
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
                            return Some(Conflict::Trace {
                                first: *k,
                                second: i,
                                flux: c,
                                element: h,
                                inverse: u,
                            });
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
    fn search(&self, p: &[usize], words: &[Vec<usize>], length: usize) -> Option<Vec<Conflict>> {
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

/// A proposed map fails to preserve multiplication, injectivity, flux
/// support, or proportionality of two traces in the same flux block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Conflict {
    Product(u32, u32),
    Collision(u32, u32),
    Flux {
        simple: usize,
        flux: u32,
    },
    Trace {
        first: usize,
        second: usize,
        flux: u32,
        element: u32,
        inverse: Cyclotomic,
    },
}

pub struct StabilizerRefusal<P> {
    pub generators: Vec<u32>,
    pub words: Vec<Vec<usize>>,
    pub conflicts: Vec<Conflict>,
    presentation: std::marker::PhantomData<P>,
}
/// A complete obstruction requires a contradiction for every generator tuple.
pub fn refusal<P: Presentation>(
    d: &TwistedCharacters,
    table: &P,
    p: &[usize],
) -> Search<StabilizerRefusal<P>> {
    let blocks = Blocks {
        group: &d.group,
        table,
        n: d.n,
    };
    let pure = |i| table.fluxes(i).iter().all(|&x| x == 0);
    if !super::is_permutation(p, d.n_anyons())
        || p.iter().enumerate().any(|(i, &j)| pure(i) && !pure(j))
    {
        return Search::Exhausted;
    }
    let Some((generators, words)) = words(&d.group) else {
        return Search::Skipped(SkipReason::StabilizerLimit(MAX_TUPLES));
    };
    let Some(conflicts) = blocks.search(p, &words, generators.len()) else {
        return Search::Exhausted;
    };
    Search::Found(StabilizerRefusal {
        generators,
        words,
        conflicts,
        presentation: std::marker::PhantomData,
    })
}
