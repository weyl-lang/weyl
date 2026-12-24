use std::collections::BTreeSet;

use super::poly::{Monomial, Poly};

/// Limits on a Gröbner basis computation.
#[derive(Debug, Clone, Copy)]
pub struct GroebnerLimits {
    pub max_reductions: usize,
    pub wall_ms: u64,
}

impl Default for GroebnerLimits {
    fn default() -> Self {
        Self {
            max_reductions: 200_000,
            wall_ms: 600_000,
        }
    }
}

fn s_polynomial(f: &Poly, g: &Poly) -> Poly {
    let (fm, fc) = f.leading().expect("basis elements are nonzero");
    let (gm, gc) = g.leading().expect("basis elements are nonzero");
    let lcm = fm.lcm(gm);
    let mut out = Poly::zero(f.order(), f.vars());
    out.sub_multiple(
        &-&fc.inv().expect("nonzero"),
        &fm.quotient_of(&lcm).expect("divides"),
        f,
    );
    out.sub_multiple(
        &gc.inv().expect("nonzero"),
        &gm.quotient_of(&lcm).expect("divides"),
        g,
    );
    out
}

/// Check that `basis` is a Gröbner basis of an ideal containing `generators`: every
/// generator reduces to zero and so does every S-polynomial (Buchberger's criterion).
pub fn verify_groebner(basis: &[Poly], generators: &[Poly]) -> Result<(), String> {
    for (i, g) in generators.iter().enumerate() {
        if !g.normal_form(basis).is_zero() {
            return Err(format!("generator {i} does not reduce to zero"));
        }
    }
    for i in 0..basis.len() {
        for j in i + 1..basis.len() {
            if !s_polynomial(&basis[i], &basis[j])
                .normal_form(basis)
                .is_zero()
            {
                return Err(format!(
                    "the S-polynomial of basis elements {i} and {j} does not reduce to zero"
                ));
            }
        }
    }
    Ok(())
}

/// The Krull dimension of the variety, read off the leading monomials: the largest set of
/// variables in which no leading monomial lives. `None` for the unit ideal.
pub fn dimension(basis: &[Poly], vars: usize) -> Option<usize> {
    let leads: Vec<&Monomial> = basis
        .iter()
        .map(|g| g.leading().expect("nonzero").0)
        .collect();
    if leads.iter().any(|m| m.is_one()) {
        return None;
    }
    if leads.is_empty() {
        return Some(vars);
    }
    // Each leading monomial requires at least one variable from its support to be excluded
    // from the independent set (minimum hitting set over `supports`).
    let mut supports: Vec<Vec<usize>> = leads
        .iter()
        .map(|m| {
            m.0.iter()
                .enumerate()
                .filter_map(|(i, &e)| (e > 0).then_some(i))
                .collect()
        })
        .collect();
    supports.sort_by_key(Vec::len);
    fn min_hitting_set(clauses: &[Vec<usize>], excluded: usize, best: &mut usize) {
        if excluded >= *best {
            return;
        }
        let Some(clause) = clauses.first() else {
            *best = excluded;
            return;
        };
        for &v in clause {
            let rest: Vec<Vec<usize>> = clauses
                .iter()
                .skip(1)
                .filter(|c| !c.contains(&v))
                .cloned()
                .collect();
            min_hitting_set(&rest, excluded + 1, best);
        }
    }
    let mut min_excluded = vars;
    min_hitting_set(&supports, 0, &mut min_excluded);
    Some(vars - min_excluded)
}

/// The monomials outside the leading-term ideal, for a zero-dimensional ideal: a basis of
/// the quotient algebra, in increasing order.
pub fn standard_monomials(basis: &[Poly], vars: usize) -> Vec<Monomial> {
    standard_within(basis, vars, &(0..vars).collect::<Vec<_>>())
}

/// The monomials in the unknowns `within` that no leading monomial divides, when there
/// are finitely many.
pub(super) fn standard_within(basis: &[Poly], vars: usize, within: &[usize]) -> Vec<Monomial> {
    let leads: Vec<&Monomial> = basis
        .iter()
        .map(|g| g.leading().expect("nonzero").0)
        .collect();
    let mut out = Vec::new();
    let mut seen: BTreeSet<Monomial> = BTreeSet::new();
    let mut frontier = vec![Monomial::one(vars)];
    while let Some(m) = frontier.pop() {
        if leads.iter().any(|l| l.divides(&m)) || !seen.insert(m.clone()) {
            continue;
        }
        for i in within {
            frontier.push(m.mul(&Monomial::var(vars, *i)));
        }
        out.push(m);
    }
    out.sort();
    out
}

pub(super) fn small_basis(generators: &[Poly], limits: GroebnerLimits) -> Option<Vec<Poly>> {
    if limits.max_reductions == 0
        || generators.first()?.vars() > 5
        || generators.len() > 36
        || generators.iter().map(Poly::len).sum::<usize>() > 135
        || generators.iter().any(|g| g.degree() > 2)
    {
        return None;
    }
    let mut basis: Vec<Poly> = Vec::new();
    let mut pairs: BTreeSet<(u32, usize, usize)> = BTreeSet::new();
    let mut reductions = 0;
    let push = |basis: &mut Vec<Poly>, pairs: &mut BTreeSet<(u32, usize, usize)>, f: Poly| {
        let j = basis.len();
        let lm = f.leading().expect("nonzero").0.clone();
        for (i, g) in basis.iter().enumerate() {
            let gm = g.leading().expect("nonzero").0;
            let coprime = gm.0.iter().zip(&lm.0).all(|(&a, &b)| a == 0 || b == 0);
            if !coprime {
                pairs.insert((gm.lcm(&lm).degree(), i, j));
            }
        }
        basis.push(f);
    };
    let mut inputs: Vec<&Poly> = generators.iter().filter(|g| !g.is_zero()).collect();
    inputs.sort_by(|a, b| a.leading().map(|l| l.0).cmp(&b.leading().map(|l| l.0)));
    for g in inputs {
        let r = g.normal_form(&basis);
        if !r.is_zero() {
            push(&mut basis, &mut pairs, r.monic());
        }
    }
    while let Some((_, i, j)) = pairs.pop_first() {
        let lcm = basis[i]
            .leading()
            .expect("nonzero")
            .0
            .lcm(basis[j].leading().expect("nonzero").0);
        let pending = |a: usize, b: usize| {
            let (a, b) = (a.min(b), a.max(b));
            pairs.iter().any(|(_, x, y)| (*x, *y) == (a, b))
        };
        let redundant = (0..basis.len()).any(|k| {
            k != i
                && k != j
                && basis[k].leading().expect("nonzero").0.divides(&lcm)
                && !pending(i, k)
                && !pending(j, k)
        });
        if redundant {
            continue;
        }
        reductions += 1;
        if reductions > limits.max_reductions.min(128) {
            return None;
        }
        let r = s_polynomial(&basis[i], &basis[j]).normal_form(&basis);
        if r.degree() > 6 || r.len() > 135 {
            return None;
        }
        if !r.is_zero() {
            push(&mut basis, &mut pairs, r.monic());
        }
    }
    Some(reduce_basis(basis))
}

fn reduce_basis(basis: Vec<Poly>) -> Vec<Poly> {
    let leads: Vec<Monomial> = basis
        .iter()
        .map(|g| g.leading().expect("nonzero").0.clone())
        .collect();
    let mut minimal: Vec<Poly> = Vec::new();
    for (i, g) in basis.iter().enumerate() {
        let dominated = leads
            .iter()
            .enumerate()
            .any(|(j, m)| j != i && m.divides(&leads[i]) && (*m != leads[i] || j < i));
        if !dominated {
            minimal.push(g.clone());
        }
    }
    let mut out: Vec<Poly> = (0..minimal.len())
        .map(|i| {
            let others: Vec<Poly> = minimal
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, g)| g.clone())
                .collect();
            minimal[i].normal_form(&others).monic()
        })
        .collect();
    out.sort_by(|a, b| a.leading().map(|l| l.0).cmp(&b.leading().map(|l| l.0)));
    out
}
