//! Modular data and Verlinde coefficients.
use crate::{RibbonElement, double::DoubleAnyon};
use std::collections::BTreeMap;
use weyl_group::FinGroup;
use weyl_group::character::multiplicity;
use weyl_num::{Cyclotomic, Rational};

/// Least transporting element for each flux in a sorted conjugacy class.
pub(crate) fn transversal(group: &FinGroup, class: &[u32]) -> Vec<u32> {
    class
        .iter()
        .map(|&g| {
            (0..group.order)
                .find(|&p| group.conjugate(class[0], p) == g)
                .expect("conjugate to the representative")
        })
        .collect()
}

/// One centralizer element and its conjugate at the indicated flux.
pub(crate) struct CharacterColumn {
    pub local: u32,
    pub element: u32,
    pub conjugator: u32,
    pub flux: u32,
    pub holonomy: u32,
}

/// Induce a block of ordinary or projective character rows at once.
/// The coset representatives, commuting pairs and any transport phase
/// are shared by every charge over the same conjugacy class.
pub(crate) fn character_rows<'a>(
    group: &FinGroup,
    n: u32,
    classes: &[Vec<u32>],
    anyons: &[DoubleAnyon],
    centralizer: impl Fn(usize) -> &'a [u32],
    mut fill: impl FnMut(CharacterColumn, &[DoubleAnyon], &mut [RibbonElement]),
) -> Vec<RibbonElement> {
    let mut rows = vec![RibbonElement::zero(n); anyons.len()];
    let mut tail = rows.as_mut_slice();
    for charges in anyons.chunk_by(|a, b| a.class == b.class) {
        let (block, remaining) = tail.split_at_mut(charges.len());
        tail = remaining;
        let id = charges[0].class;
        let class = &classes[id];
        let elements = centralizer(id);
        for (&flux, p) in class.iter().zip(transversal(group, class)) {
            for (local, &element) in elements.iter().enumerate() {
                let column = CharacterColumn {
                    local: local as u32,
                    element,
                    conjugator: p,
                    flux,
                    holonomy: group.conjugate(element, p),
                };
                fill(column, charges, block);
            }
        }
    }
    rows
}

/// Both doubles have the same trace formulas after transporting their
/// characters. A row is indexed by (holonomy, flux). The inverse Hopf link
/// pairs it with the reversed coordinates of the other row.
pub(crate) fn trace_matrices(
    n: u32,
    order: u32,
    anyons: &[DoubleAnyon],
    rows: &[RibbonElement],
) -> (Vec<Vec<Cyclotomic>>, Vec<Cyclotomic>) {
    let rank = anyons.len();
    assert_eq!(rows.len(), rank);
    let mut pairs = BTreeMap::<_, Vec<_>>::new();
    let mut t = Vec::with_capacity(rank);
    for (i, row) in rows.iter().enumerate() {
        let mut trace = Cyclotomic::zero(n);
        for (h, g, value) in row.terms() {
            pairs.entry((h, g)).or_default().push((i, value));
            if g == h {
                trace = &trace + value;
            }
        }
        let norm = Rational::new_i64(1, i64::from(anyons[i].dim)).expect("positive dimension");
        t.push(trace.scale(&norm));
    }
    let mut s = vec![vec![Cyclotomic::zero(n); rank]; rank];
    for (&(h, g), left) in &pairs {
        if let Some(right) = pairs.get(&(g, h)) {
            for &(i, x) in left {
                // Interchanging the two coordinates transposes the sum.
                // Row indices in each support are increasing.
                let start = right.partition_point(|&(j, _)| j < i);
                for &(j, y) in &right[start..] {
                    s[i][j] = &s[i][j] + &(x * y);
                }
            }
        }
    }
    let norm = Rational::new_i64(1, i64::from(order)).expect("nonempty group");
    for i in 0..rank {
        let (previous, rest) = s.split_at_mut(i);
        let (lower, upper) = rest[0].split_at_mut(i);
        for (x, row) in lower.iter_mut().zip(previous) {
            x.clone_from(&row[i]);
        }
        for x in upper {
            *x = x.conj().scale(&norm);
        }
    }
    (s, t)
}

fn row(n: u32, s: &[Vec<Cyclotomic>], index: usize) -> Option<&[Cyclotomic]> {
    let values = s.get(index)?;
    (n != 0 && values.len() == s.len() && values.iter().all(|c| c.order() == n)).then_some(values)
}

/// The charge conjugate of `i` under a normalized `S`: the `j` with `(S²)_{ij} = 1`.
pub fn conjugate(n: u32, s: &[Vec<Cyclotomic>], i: usize) -> Option<usize> {
    let first = row(n, s, i)?;
    let mut square = vec![Cyclotomic::zero(n); s.len()];
    for (k, x) in first.iter().enumerate() {
        for (cell, y) in square.iter_mut().zip(row(n, s, k)?) {
            *cell = &*cell + &(x * y);
        }
    }
    let at = square.iter().position(Cyclotomic::is_one)?;
    square
        .iter()
        .enumerate()
        .all(|(j, v)| j == at || v.is_zero())
        .then_some(at)
}

/// Project a row of values S_i S_j / S_0 against the conjugate of S_k.
/// Whole tables reuse both vectors across products and output channels.
pub fn verlinde_projection(product: &[Cyclotomic], conjugate: &[Cyclotomic]) -> Option<u32> {
    let n = product.first()?.order();
    if product.len() != conjugate.len() {
        return None;
    }
    let mut sum = Cyclotomic::zero(n);
    for (x, y) in product.iter().zip(conjugate) {
        if x.order() != n || y.order() != n {
            return None;
        }
        if !x.is_zero() && !y.is_zero() {
            sum = &sum + &(x * y);
        }
    }
    sum.as_rational()?.as_u32()
}

/// The fusion multiplicity `N_{ij}^k` of a normalized `S` from the Verlinde formula.
pub fn verlinde(n: u32, s: &[Vec<Cyclotomic>], i: usize, j: usize, k: usize) -> Option<u32> {
    let (x, y, z, vacuum) = (row(n, s, i)?, row(n, s, j)?, row(n, s, k)?, row(n, s, 0)?);
    let product: Vec<_> = (0..s.len())
        .map(|l| Some(&(&x[l] * &y[l]) * &vacuum[l].inv()?))
        .collect::<Option<_>>()?;
    let dual: Vec<_> = z.iter().map(Cyclotomic::conj).collect();
    verlinde_projection(&product, &dual)
}

pub struct ModularData<'a> {
    pub n: u32,
    pub order: u32,
    pub anyons: &'a [DoubleAnyon],
    pub s: &'a [Vec<Cyclotomic>],
    pub t: &'a [Cyclotomic],
}
impl ModularData<'_> {
    /// The charge conjugate of anyon `i`: the anyon `j` with `(S²)_{ij} = 1`.
    pub fn conjugate(&self, i: usize) -> Option<usize> {
        conjugate(self.n, self.s, i)
    }

    /// The fusion multiplicity `N_{ij}^k` from the Verlinde formula.
    pub fn fusion(&self, i: usize, j: usize, k: usize) -> Option<u32> {
        verlinde(self.n, self.s, i, j, k)
    }

    pub(crate) fn multiplicities<'a>(
        &self,
        g: &weyl_group::FinGroup,
        subgroup: &[u32],
        cocycle: &crate::Cocycle,
        centralizer: impl Fn(usize) -> (u32, &'a [u32]),
        character: impl Fn(&DoubleAnyon, u32) -> &'a Cyclotomic,
    ) -> Result<Vec<u32>, String> {
        if !g.is_subgroup(subgroup) {
            return Err("the given subset is not a valid sorted subgroup".to_string());
        }
        let sub_group = g.subgroup(subgroup);
        if !cocycle.is_cocycle(&sub_group) {
            return Err("the cocycle is not valid on this subgroup".to_string());
        }
        let local = |x: u32| subgroup.binary_search(&x).ok().map(|i| i as u32);
        let inverses: Vec<_> = g
            .left_cosets(subgroup)
            .into_iter()
            .map(|x| g.inverse(x))
            .collect();
        let mut out = Vec::with_capacity(self.anyons.len());
        // All charges over a given flux restrict the same fixed-coset character.
        for charges in self.anyons.chunk_by(|x, y| x.class == y.class) {
            let (a, elements) = centralizer(charges[0].class);
            let support: Vec<_> = inverses
                .iter()
                .filter_map(|&x| local(g.conjugate(a, x)).map(|h| (x, h)))
                .collect();
            let mut restriction = Vec::with_capacity(elements.len());
            for &zeta in elements {
                let mut fixed = Cyclotomic::zero(self.n);
                for &(x, h) in &support {
                    let Some(k) = local(g.conjugate(zeta, x)) else {
                        continue;
                    };
                    let phase = Cyclotomic::root_of_unity(
                        self.n,
                        i64::from(cocycle.commutator_phase(h, k)),
                        cocycle.den,
                    )
                    .ok_or_else(|| {
                        format!(
                            "the cocycle takes a value outside Q(ζ_{}) on a commuting pair",
                            self.n
                        )
                    })?;
                    fixed = &fixed + &phase;
                }
                restriction.push(fixed);
            }
            for anyon in charges {
                let irrep = elements.iter().map(|&z| character(anyon, z));
                let value = multiplicity(self.n, irrep, &restriction)
                    .ok_or("a multiplicity is not representable as a non-negative u32")?;
                out.push(value);
            }
        }
        Ok(out)
    }
}
