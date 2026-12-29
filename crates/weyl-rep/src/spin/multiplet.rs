//! Exact SU(2) decomposition without square roots. Each independent highest
//! weight generates one ladder. Equal lowering depth identifies the magnetic
//! indices of different copies, even when their highest weights differ in norm.
use super::Doublets;
use std::collections::BTreeMap;
use weyl_canonical::{CRational as C, Coefficient, FermiWord, Poly};

pub type Ket<F = C> = BTreeMap<u64, F>;
pub type Ladder = Vec<Ket>;
pub type Basis = BTreeMap<u32, Vec<Ladder>>;

pub fn add_scaled<F: Coefficient>(target: &mut Ket<F>, v: &Ket, factor: &F) {
    if factor.is_zero() {
        return;
    }
    for (&s, value) in v {
        let r = target.entry(s).or_insert_with(F::zero);
        *r = r.plus(&factor.times_scalar(value));
        if r.is_zero() {
            target.remove(&s);
        }
    }
}

pub fn act<F: Coefficient>(op: &Poly<FermiWord, F>, v: &Ket) -> Ket<F> {
    let mut out = Ket::new();
    for (&state, amplitude) in v {
        for (s, value) in op.apply(state) {
            let entry = out.entry(s).or_insert_with(F::zero);
            *entry = entry.plus(&value.times_scalar(amplitude));
        }
    }
    out.retain(|_, c| !c.is_zero());
    out
}

fn inner<F: Coefficient>(a: &Ket, b: &Ket<F>) -> F {
    a.iter()
        .filter_map(|(i, c)| b.get(i).map(|v| v.times_scalar(&c.conj())))
        .fold(F::zero(), |x, y| x.plus(&y))
}

fn component<F: Coefficient>(v: &Ket, image: &Ket<F>) -> F {
    inner(v, image).times_scalar(&inner(v, v).inv().expect("nonzero basis vector"))
}

/// Subtract projections onto an orthogonal family. Do not normalize away the
/// rational gauge: the squared norms are part of the representation.
pub fn residual<'a>(mut v: Ket, basis: impl IntoIterator<Item = &'a Ket>) -> Ket {
    for b in basis {
        let coeff = -component(b, &v);
        add_scaled(&mut v, b, &coeff);
    }
    v
}

/// At weight m the orthogonal complement of descendants from higher
/// weights is ker S⁺. Check closure, ladder lengths and dimension explicitly.
pub fn decompose(spin: &Doublets, states: &[Ket]) -> Result<Basis, String> {
    spin.check()?;
    let mut weights = BTreeMap::<i64, Vec<Ket>>::new();
    let mut rank = 0;
    for v in states {
        let mut v = v.clone();
        v.retain(|_, c| !c.is_zero());
        let m = spin.two_sz(*v.keys().next().ok_or("empty ket")?);
        if v.keys().any(|&s| spin.two_sz(s) != m) {
            return Err("input basis mixes spin weights".into());
        }
        // A redundant generator cannot compensate for a missing descendant.
        let independent = weights.entry(m).or_default();
        let remainder = residual(v, independent.iter());
        if !remainder.is_empty() {
            independent.push(remainder);
            rank += 1;
        }
    }
    let (plus, minus) = (spin.s_plus(), spin.s_minus());
    let mut basis = Basis::new();
    let mut count = 0;
    for (m, vectors) in weights.into_iter().rev() {
        let mut at_weight = vec![];
        for (&j, ladders) in &basis {
            let delta = i64::from(j) - m;
            if delta % 2 == 0 {
                at_weight.extend(ladders.iter().filter_map(|l| l.get((delta / 2) as usize)));
            }
        }
        let mut new = vec![];
        for v in vectors {
            let top = residual(
                v,
                at_weight
                    .iter()
                    .copied()
                    .chain(new.iter().map(|l: &Ladder| &l[0])),
            );
            if top.is_empty() {
                continue;
            }
            if m < 0 || !act(&plus, &top).is_empty() {
                return Err("ground space is not closed under SU(2)".into());
            }
            let mut ladder = vec![top];
            for k in 0..m as usize {
                let next = act(&minus, &ladder[k]);
                if next.is_empty() {
                    return Err("incomplete spin ladder".into());
                }
                ladder.push(next);
            }
            if !act(&minus, &ladder[m as usize]).is_empty() {
                return Err("invalid spin ladder".into());
            }
            count += ladder.len();
            new.push(ladder);
        }
        if !new.is_empty() {
            basis.insert(m as u32, new);
        }
    }
    if count != rank {
        return Err("spin ladders do not exhaust the manifold".into());
    }
    Ok(basis)
}

/// The matrix unit (j,a,b) sends the kth descendant of b to the kth
/// descendant of a, and annihilates the other ladders. Thus the sum of
/// squared multiplicities is both the number of units and the commutant
/// dimension. Test every column in the ambient space, including leakage.
pub fn resolve<F: Coefficient>(
    basis: &Basis,
    op: &Poly<FermiWord, F>,
) -> Result<BTreeMap<u32, Vec<Vec<F>>>, String> {
    let mut blocks = BTreeMap::new();
    for (&j, ladders) in basis {
        let mut block = vec![vec![F::zero(); ladders.len()]; ladders.len()];
        for (b, source) in ladders.iter().enumerate() {
            for (k, v) in source.iter().enumerate() {
                let mut image = act(op, v);
                for (a, target) in ladders.iter().enumerate() {
                    if k == 0 {
                        block[a][b] = component(&target[0], &image);
                    }
                    add_scaled(&mut image, &target[k], &block[a][b].negated());
                }
                if !image.is_empty() {
                    return Err(format!(
                        "reconstruction failed or leaked at 2S={j}, copy {b}, lowering depth {k}"
                    ));
                }
            }
        }
        blocks.insert(j, block);
    }
    Ok(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use weyl_canonical::{FermiPoly, OperatorAlgebra};

    #[test]
    fn redundant_vectors_do_not_fill_missing_ladder_states() {
        let spin = Doublets(vec![(0, 1)]);
        let up = Ket::from([(1, C::one())]);
        let down = Ket::from([(2, C::one())]);
        let twice_up = Ket::from([(1, C::from_i64(2))]);
        assert!(decompose(&spin, &[up.clone(), up.clone()]).is_err());
        assert!(decompose(&spin, &[up.clone(), twice_up.clone()]).is_err());
        let basis = decompose(&spin, &[up, twice_up, down]).unwrap();
        assert_eq!(basis[&1].len(), 1);
    }

    #[test]
    fn multiple_copies_have_independent_matrix_units() {
        let spin = Doublets(vec![(0, 1), (2, 3)]);
        let states = (0..4)
            .map(|i| Ket::from([(1 << i, C::one())]))
            .collect::<Vec<_>>();
        let basis = decompose(&spin, &states).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                let unit = FermiPoly::hop(2 * i, 2 * j).add(&FermiPoly::hop(2 * i + 1, 2 * j + 1));
                let b = resolve(&basis, &unit).unwrap();
                for (r, row) in b[&1].iter().enumerate() {
                    for (c, v) in row.iter().enumerate() {
                        assert_eq!(
                            v,
                            &C::from_i64(i64::from((r, c) == (i as usize, j as usize)))
                        );
                    }
                }
            }
        }
        assert!(resolve(&basis, &spin.s_z()).is_err());
        assert!(resolve(&basis, &FermiPoly::hop(4, 0)).is_err());
        assert!(decompose(&spin, &states[..1]).is_err());
    }
}
