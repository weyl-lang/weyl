//! Exact witness search for symmetries of finite group doubles.
mod duality;
mod gauge;
mod intertwiner;
pub mod matrix;
pub mod monomial;
pub mod partial;
pub mod residue;
mod stabilizer;
pub mod word;
use crate::twisted_double::TwistedCharacters;
pub use duality::{Bimodule, BimoduleWitness, dualities};
pub use gauge::{GaugeSearch, GaugeWitness};
pub use matrix::{InducedObject, Matrix};
pub use monomial::Monomial;
pub use stabilizer::{Conflict, StabilizerRefusal, refusal};
use weyl_group::FinGroup;
use weyl_num::Cyclotomic;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SkipReason {
    PairingLimit(u64),
    IntertwinerLevelLimit(u32),
    AutomorphismLimit(usize),
    CocycleLimit(usize),
    RootExtensionUnsupported { step: u32 },
    StabilizerLimit(usize),
    Other(String),
}

impl std::fmt::Display for SkipReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PairingLimit(n) => write!(f, "pairing search limited to {n} matrices"),
            Self::IntertwinerLevelLimit(n) => {
                write!(f, "intertwiner search limited to root level {n}")
            }
            Self::AutomorphismLimit(n) => write!(f, "automorphism limit of {n} exceeded"),
            Self::CocycleLimit(n) => write!(f, "cocycle class limit of {n} exceeded"),
            Self::RootExtensionUnsupported { step } => {
                write!(f, "unsupported root extension of step {step}")
            }
            Self::StabilizerLimit(n) => write!(f, "stabilizer search limit of {n} exceeded"),
            Self::Other(reason) => f.write_str(reason),
        }
    }
}
/// Only Found carries evidence. In particular Exhausted is local to a family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Search<W> {
    Found(W),
    Exhausted,
    Skipped(SkipReason),
}
impl<W> Search<W> {
    pub fn found(self) -> Option<W> {
        if let Self::Found(w) = self {
            Some(w)
        } else {
            None
        }
    }
    fn missing(reason: Option<SkipReason>) -> Self {
        reason.map_or(Self::Exhausted, Self::Skipped)
    }
}
pub type PermutationAction = (Vec<usize>, Vec<usize>, Vec<u64>);
/// The action type depends on the basis. Monomial objects use permutations
/// and exponents, whereas matrix objects use exact cyclotomic entries.
/// A presentation must be induced from the same double passed to the search.
pub trait Presentation: Sized {
    type GaugeAction;
    type DualityAction;
    fn fluxes(&self, i: usize) -> &[u32];
    fn diagonal(&self, n: u32, size: usize, i: usize, k: usize, h: usize) -> Cyclotomic;
    fn supports_step(&self, step: u64) -> Result<(), SkipReason>;
    fn gauge_action(
        &self,
        d: &TwistedCharacters,
        p: &[usize],
        e: &[u32],
        eta: &[u64],
        step: u64,
    ) -> Search<Self::GaugeAction>;
    fn duality_action(
        &self,
        d: &TwistedCharacters,
        p: &[usize],
        b: &Bimodule,
    ) -> Option<Self::DualityAction>;
}
impl Presentation for Monomial {
    type GaugeAction = PermutationAction;
    type DualityAction = Vec<Vec<u64>>;
    fn fluxes(&self, i: usize) -> &[u32] {
        &self.fluxes[self.offsets[i]..][..self.dims[i] as usize]
    }
    fn diagonal(&self, n: u32, size: usize, i: usize, k: usize, h: usize) -> Cyclotomic {
        let at = (self.offsets[i] + k) * size + h;
        if self.targets[at] == k {
            Cyclotomic::root(n, self.chars[at].into())
        } else {
            Cyclotomic::zero(n)
        }
    }
    fn supports_step(&self, _: u64) -> Result<(), SkipReason> {
        Ok(())
    }
    fn gauge_action(
        &self,
        d: &TwistedCharacters,
        p: &[usize],
        e: &[u32],
        eta: &[u64],
        step: u64,
    ) -> Search<Self::GaugeAction> {
        gauge::solve_monomial_action(d, self, p, e, eta, d.n.into(), step)
            .map_or(Search::Exhausted, Search::Found)
    }
    fn duality_action(
        &self,
        d: &TwistedCharacters,
        p: &[usize],
        b: &Bimodule,
    ) -> Option<Self::DualityAction> {
        b.transformations(d, self, p)
    }
}
impl Presentation for Matrix {
    type GaugeAction = Vec<Vec<Cyclotomic>>;
    type DualityAction = Vec<Vec<Cyclotomic>>;
    fn fluxes(&self, i: usize) -> &[u32] {
        &self.0[i].fluxes
    }
    fn diagonal(&self, _: u32, _: usize, i: usize, k: usize, h: usize) -> Cyclotomic {
        self.0[i].act[h][k][k].clone()
    }
    fn supports_step(&self, step: u64) -> Result<(), SkipReason> {
        if step == 1 {
            Ok(())
        } else {
            Err(SkipReason::RootExtensionUnsupported {
                step: u32::try_from(step)
                    .map_err(|_| SkipReason::Other("extension step exceeds u32".into()))?,
            })
        }
    }
    fn gauge_action(
        &self,
        d: &TwistedCharacters,
        p: &[usize],
        e: &[u32],
        eta: &[u64],
        step: u64,
    ) -> Search<Self::GaugeAction> {
        if let Err(reason) = self.supports_step(step) {
            return Search::Skipped(reason);
        }
        p.iter()
            .enumerate()
            .map(|(i, &j)| intertwiner::gauge(d.n, &self.0[i], &self.0[j], e, eta))
            .collect::<Option<Vec<_>>>()
            .map_or(Search::Exhausted, Search::Found)
    }
    fn duality_action(
        &self,
        d: &TwistedCharacters,
        p: &[usize],
        b: &Bimodule,
    ) -> Option<Self::DualityAction> {
        p.iter()
            .enumerate()
            .map(|(i, &j)| b.matrix_transformation(d.n, &self.0[i], &self.0[j]))
            .collect()
    }
}
pub fn is_permutation(p: &[usize], rank: usize) -> bool {
    let mut seen = vec![false; rank];
    p.len() == rank
        && p.iter()
            .all(|&j| j < rank && !std::mem::replace(&mut seen[j], true))
}

/// Enumerate maps satisfying the pair predicate, returning no partial list on overflow.
pub fn automorphisms(
    g: &FinGroup,
    cap: usize,
    matches: impl Fn(u32, u32, u32, u32) -> bool,
) -> Search<Vec<Vec<u32>>> {
    let mut maps = vec![];
    if visit_maps(g, &matches, &mut |f| {
        if maps.len() == cap {
            return true;
        }
        maps.push(f);
        false
    }) {
        return Search::Skipped(SkipReason::AutomorphismLimit(cap));
    }
    if maps.is_empty() {
        Search::Exhausted
    } else {
        Search::Found(maps)
    }
}
/// Visit the automorphisms of the input group whose every pair of assigned elements
/// satisfies `matches`, until `visit` returns `true`. Each partial map forces all products
/// in its domain, which prevents factorial enumeration.
fn visit_maps(
    g: &FinGroup,
    matches: &impl Fn(u32, u32, u32, u32) -> bool,
    visit: &mut impl FnMut(Vec<u32>) -> bool,
) -> bool {
    let mut image = vec![g.order; g.order as usize];
    image[0] = 0;
    matches(0, 0, 0, 0) && extend(g, matches, image, visit)
}

fn extend(
    g: &FinGroup,
    matches: &impl Fn(u32, u32, u32, u32) -> bool,
    f: Vec<u32>,
    visit: &mut impl FnMut(Vec<u32>) -> bool,
) -> bool {
    let Some(a) = (0..g.order).find(|&x| f[x as usize] == g.order) else {
        return visit(f);
    };
    'image: for b in 1..g.order {
        if f.contains(&b) || g.element_order(a) != g.element_order(b) {
            continue;
        }
        let mut next = f.clone();
        let mut todo = vec![(a, b)];
        while let Some((x, y)) = todo.pop() {
            if next[x as usize] == y {
                continue;
            }
            if next[x as usize] != g.order || next.contains(&y) {
                continue 'image;
            }
            next[x as usize] = y;
            for (t, &u) in next.iter().enumerate().filter(|(_, u)| **u != g.order) {
                let t = t as u32;
                if !matches(x, y, t, u) || !matches(t, u, x, y) {
                    continue 'image;
                }
                todo.push((g.multiply(x, t), g.multiply(y, u)));
                todo.push((g.multiply(t, x), g.multiply(u, y)));
            }
        }
        if extend(g, matches, next, visit) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests;
