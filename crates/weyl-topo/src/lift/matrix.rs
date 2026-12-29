use crate::{irrep::MatrixIrrep, twisted_double::TwistedCharacters};
use weyl_num::Cyclotomic;

pub struct InducedObject {
    pub dim: usize,
    pub fluxes: Vec<u32>,
    /// `act[x][row][col]` for `x ∈ 0..|G|`, `row, col ∈ 0..dim`.
    pub act: Vec<Vec<Vec<Cyclotomic>>>,
}

/// Induce a centralizer projective irrep (monomial or non-monomial) to an exact
/// cyclotomic matrix representation of the twisted double `D^ω(G)`.
pub fn induce_object(d: &TwistedCharacters, i: usize) -> Result<InducedObject, String> {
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

pub struct Matrix(pub Vec<InducedObject>);

impl Matrix {
    pub fn induce(d: &TwistedCharacters) -> Result<Self, String> {
        (0..d.n_anyons())
            .map(|i| {
                induce_object(d, i)
                    .map_err(|e| format!("no exact matrices for simple object {i}: {e}"))
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Self)
    }
}
