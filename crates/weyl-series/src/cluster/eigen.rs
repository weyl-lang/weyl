//! Degenerate perturbation theory via the secular equation over ℚ[[x]].
//!
//! For a real symmetric polynomial matrix the eigenvalues are real analytic
//! near zero. Replacing the unknown tail above order K by zero affects each
//! ordered eigenvalue by O(x^(K+1)) (Weyl's inequality). We can thus use the
//! **full** determinant of that polynomial matrix, including terms up to d K.
//! Truncating the determinant at K before resolving degeneracies loses data.

use weyl_num::{
    Cyclotomic, Rational as Q,
    roots::{UniPoly, roots_in_field},
};

type Matrix = Vec<Vec<Q>>;
/// A certified series, or a diagnostic for one unresolved branch.
pub type Branch = Result<Vec<Q>, String>;
type Secular = Vec<Vec<Q>>; // [power of x][power of energy]

/// Exact branches `[band][order]` of a real symmetric Bloch series
/// `[order][row][column]`, ascending for infinitesimal positive coupling.
/// Retains multiplicities, including bands indistinguishable to this order.
/// Use [`eigen_branches`] to recover rational bands of a mixed spectrum.
pub fn eigen_series(coeffs: &[Matrix]) -> Result<Vec<Vec<Q>>, String> {
    eigen_branches(coeffs)?.into_iter().collect()
}

/// Like [`eigen_series`], with an individual diagnostic at the position of
/// each band whose next coefficient could not be certified rational.
pub fn eigen_branches(coeffs: &[Matrix]) -> Result<Vec<Branch>, String> {
    let d = coeffs.first().map_or(0, Vec::len);
    if d == 0 {
        return Err("an empty Bloch series has no spectrum".into());
    }
    for (k, h) in coeffs.iter().enumerate() {
        if h.len() != d || h.iter().any(|row| row.len() != d) {
            return Err(format!("expected a {d}×{d} Bloch matrix at order {k}"));
        }
        for (i, row) in h.iter().enumerate() {
            if row[..i].iter().enumerate().any(|(j, a)| *a != h[j][i]) {
                return Err(format!("non-Hermitian Bloch matrix at order {k}"));
            }
        }
    }
    if d == 1 {
        return Ok(vec![Ok(coeffs.iter().map(|h| h[0][0].clone()).collect())]);
    }
    let mut bands = vec![Ok(Vec::with_capacity(coeffs.len())); d];
    split(secular(coeffs), &mut bands, coeffs.len() - 1)?;
    Ok(bands)
}

/// Realification preserves the spectrum with doubled multiplicity. Check the
/// pairing before projecting back, including unresolved irrational branches.
pub fn hermitian_branches(
    h: &[Vec<Vec<weyl_canonical::CRational>>],
) -> Result<Vec<Branch>, String> {
    let d = h.first().map_or(0, Vec::len);
    if d == 0
        || h.iter()
            .any(|a| a.len() != d || a.iter().any(|r| r.len() != d))
    {
        return Err("expected a nonempty series of square matrices of equal size".into());
    }
    let complex = h.iter().flatten().flatten().any(|z| !z.is_real());
    let n = if complex { 2 * d } else { d };
    let mut coefficients = vec![vec![vec![Q::zero(); n]; n]; h.len()];
    for (a, b) in h.iter().zip(&mut coefficients) {
        for (i, row) in a.iter().enumerate() {
            for (j, z) in row.iter().enumerate() {
                b[i][j] = z.re.clone();
                if complex {
                    b[i + d][j + d] = z.re.clone();
                    b[i + d][j] = z.im.clone();
                    b[i][j + d] = -z.im.clone();
                }
            }
        }
    }
    let bands = eigen_branches(&coefficients)?;
    if !complex {
        return Ok(bands);
    }
    if bands.as_chunks::<2>().0.iter().any(|[a, b]| a != b) {
        return Err("unresolved conjugate pair in realified Bloch spectrum".into());
    }
    Ok(bands.into_iter().step_by(2).collect())
}

// Faddeev–LeVerrier over ℚ[x]. After step j, M_j has degree at most j K.
// c_j = -tr(H M_{j-1})/j, M_j = H M_{j-1} + c_j I, M_0 = I.
fn secular(h: &[Matrix]) -> Secular {
    let d = h[0].len();
    let zero = vec![vec![Q::zero(); d]; d];
    let mut m = vec![zero.clone()];
    for (i, row) in m[0].iter_mut().enumerate() {
        row[i] = Q::one();
    }
    let mut p = vec![vec![Q::zero(); d + 1]; d * (h.len() - 1) + 1];
    p[0][d] = Q::one();
    for j in 1..=d {
        let mut product = vec![zero.clone(); m.len() + h.len() - 1];
        for (a, ha) in h.iter().enumerate() {
            for (b, mb) in m.iter().enumerate() {
                for (left, out) in ha.iter().zip(&mut product[a + b]) {
                    for (v, right) in left.iter().zip(mb).filter(|(v, _)| !v.is_zero()) {
                        for (entry, w) in out.iter_mut().zip(right) {
                            if !w.is_zero() {
                                *entry = &*entry + &(v * w);
                            }
                        }
                    }
                }
            }
        }
        let scale = Q::new_i64(-1, j as i64).expect("positive matrix dimension");
        for (k, hk) in product.iter_mut().enumerate() {
            let trace = hk
                .iter()
                .enumerate()
                .fold(Q::zero(), |t, (i, r)| &t + &r[i]);
            let c = &trace * &scale;
            for (i, row) in hk.iter_mut().enumerate() {
                row[i] = &row[i] + &c;
            }
            p[k][d - j] = c;
        }
        m = product;
    }
    p
}

fn rational_roots(p: &[Q]) -> Vec<Q> {
    if p.len() == 2 {
        return vec![-(&p[0] / &p[1])];
    }
    let polynomial = UniPoly::new(
        1,
        p.iter()
            .cloned()
            .map(|v| Cyclotomic::from_rational(1, v))
            .collect(),
    );
    // Only use individually verified roots. Failure to recover a root is
    // never interpreted as proof of irrationality.
    roots_in_field(&polynomial)
        .roots
        .iter()
        .filter_map(Cyclotomic::as_rational)
        .collect()
}

// In-place Taylor shift f(z) -> f(a + z) by repeated synthetic division.
fn translate(row: &mut [Q], a: &Q) {
    if !a.is_zero() {
        for first in 0..row.len() - 1 {
            for i in (first..row.len() - 1).rev() {
                row[i] = &row[i] + &(a * &row[i + 1]);
            }
        }
    }
}

// The roots of P(0,z) are the next coefficients of exactly this block.
// For a root a of multiplicity m, P(x,a+x z)/x^m has a degree-m constant
// row: the secular equation in the still degenerate subspace. The remaining
// factors are units and need no explicit eigenvector normalization.
fn split(p: Secular, bands: &mut [Branch], remaining: usize) -> Result<(), String> {
    let n = bands.len();
    if p[0][n].is_zero() || p[0][n + 1..].iter().any(|v| !v.is_zero()) {
        return Err("unresolved degeneracy in the Bloch secular equation".into());
    }
    let mut resolved = vec![false; n];
    for a in rational_roots(&p[0][..=n]) {
        let mut row = p[0][..=n].to_vec();
        translate(&mut row, &a);
        let m = row.iter().take_while(|c| c.is_zero()).count();
        // All roots are real, so Descartes' sign variation is the exact
        // count of strictly larger roots, including irrational branches.
        let signs: Vec<_> = row
            .iter()
            .filter(|v| !v.is_zero())
            .map(|v| *v < Q::zero())
            .collect();
        let end = n - signs.windows(2).filter(|pair| pair[0] != pair[1]).count();
        if m == 0 || m > end || resolved[end - m..end].contains(&true) {
            return Err("inconsistent multiplicities in the Bloch spectrum".into());
        }
        resolved[end - m..end].fill(true);
        let block = &mut bands[end - m..end];
        for band in &mut *block {
            band.as_mut().expect("unsplit branch").push(a.clone());
        }
        if remaining > 0 {
            // Future divisions remove at most m powers of x per step.
            let mut next = vec![vec![Q::zero(); p[0].len()]; m * (remaining - 1) + 1];
            for (k, coeff) in p.iter().take(m * remaining + 1).enumerate() {
                let mut shifted = coeff.clone();
                translate(&mut shifted, &a);
                for (j, value) in shifted.into_iter().enumerate() {
                    if value.is_zero() {
                        continue;
                    }
                    let power = (k + j)
                        .checked_sub(m)
                        .ok_or("nonanalytic Bloch splitting")?;
                    if let Some(out) = next.get_mut(power) {
                        out[j] = value;
                    }
                }
            }
            split(next, block, remaining - 1)?;
        }
    }
    for (band, found) in bands.iter_mut().zip(resolved) {
        if !found {
            let k = band.as_ref().expect("unsplit branch").len();
            *band = Err(format!(
                "Bloch eigenvalue at order {k} has no certified rational root in a degree-{n} block; use numerical diagonalization"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix<const D: usize>(rows: [[i64; D]; D]) -> Matrix {
        rows.into_iter()
            .map(|r| r.into_iter().map(Q::from_i64).collect())
            .collect()
    }

    #[test]
    fn inequivalent_sites() {
        // 2 ± sqrt(1 + x²).
        let mut h = vec![matrix([[0; 2]; 2]); 5];
        h[0] = matrix([[1, 0], [0, 3]]);
        h[1] = matrix([[0, 1], [1, 0]]);
        let q = |v| Q::new_i64(v, 8).unwrap();
        assert_eq!(
            eigen_series(&h).unwrap(),
            [
                vec![q(8), q(0), q(-4), q(0), q(1)],
                vec![q(24), q(0), q(4), q(0), q(-1)],
            ]
        );
    }

    #[test]
    fn virtual_transitions_split_a_degenerate_pair() {
        // One dark state and 1 ± sqrt(1 + 2x²).
        let mut h = vec![matrix([[0; 3]; 3]); 5];
        h[0][2][2] = Q::from_i64(2);
        h[1] = matrix([[0, 0, 1], [0, 0, 1], [1, 1, 0]]);
        let q = |v| Q::new_i64(v, 2).unwrap();
        assert_eq!(
            eigen_series(&h).unwrap(),
            [
                vec![q(0), q(0), q(-2), q(0), q(1)],
                vec![q(0); 5],
                vec![q(4), q(0), q(2), q(0), q(-1)],
            ]
        );
    }

    #[test]
    fn lieb_flat_band_and_degenerate_corner() {
        let mut h = vec![matrix([[0; 3]; 3]); 4];
        assert_eq!(eigen_series(&h).unwrap(), vec![vec![Q::zero(); 4]; 3]);
        h[1] = matrix([[0, 2, 2], [2, 0, 0], [2, 0, 0]]);
        let bands = eigen_branches(&h).unwrap();
        assert!(bands[0].is_err() && bands[2].is_err());
        assert_eq!(bands[1], Ok(vec![Q::zero(); 4]));
        assert!(eigen_series(&h).unwrap_err().contains("order 1"));
        h[1] = matrix([[0, 3, 4], [3, 0, 0], [4, 0, 0]]);
        let five = Q::from_i64(5);
        let exact = eigen_series(&h).unwrap();
        assert_eq!(exact[2][1], five);
        assert_eq!(exact[0][1], -five);
    }

    #[test]
    fn rejects_invalid_coefficients() {
        assert!(eigen_series(&[]).is_err());
        let h = matrix([[1, 0], [0, 2]]);
        assert!(eigen_series(&[h.clone(), matrix([[1]])]).is_err());
        assert!(eigen_series(&[h, matrix([[1, 1], [0, 0]])]).is_err());
    }
}
