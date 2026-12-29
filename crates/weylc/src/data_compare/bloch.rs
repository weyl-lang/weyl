//! Evaluate directed Bloch amplitudes in the same order as the exact series.
//! Realification [[Re H, -Im H], [Im H, Re H]] duplicates each eigenvalue,
//! including its multiplicity, so energy rank b starts at real rank 2b.
use super::predict::Harmonic;
use weyl_oracle::ed::jacobi;

pub(super) struct Bloch(Vec<Vec<f64>>);

impl Bloch {
    pub(super) fn new(dim: usize) -> Self {
        Self(vec![vec![0.0; 2 * dim]; 2 * dim])
    }

    pub(super) fn add(&mut self, h: &Harmonic, k: [f64; 2], value: f64) {
        let m = &mut self.0;
        let Some([a, b]) = h.basis else {
            let common = value * h.factor(k);
            for (i, row) in m.iter_mut().enumerate() {
                row[i] += common;
            }
            return;
        };
        // Hermiticity is checked coefficient by coefficient in cluster.
        // Build the lower triangle from the upper so it is bitwise conjugate
        // even if the two displacement lists have different summation orders.
        if a > b {
            return;
        }
        let d = m.len() / 2;
        let phase = k[0] * f64::from(h.delta[0]) + k[1] * f64::from(h.delta[1]);
        let (sin, cos) = phase.sin_cos();
        let (re, im) = if h.imaginary {
            (value * sin, value * cos)
        } else {
            (value * cos, -value * sin)
        };
        m[a][b] += re;
        m[a + d][b + d] += re;
        if a != b {
            m[b][a] += re;
            m[b + d][a + d] += re;
            m[a][b + d] -= im;
            m[b + d][a] -= im;
            m[a + d][b] += im;
            m[b][a + d] += im;
        }
    }

    /// A solver failure gives the existing non-finite prediction diagnostic.
    pub(super) fn energy(self, band: usize) -> (f64, f64) {
        if self.0.iter().flatten().any(|x| !x.is_finite()) {
            return (f64::NAN, f64::NAN);
        }
        jacobi(self.0).map_or((f64::NAN, f64::NAN), |(e, _, residual)| {
            (e[2 * band], residual)
        })
    }

    /// Hellmann–Feynman on a simple eigenvalue. At a crossing, diagonalize
    /// the derivative restricted to the *whole* degenerate eigenspace and take
    /// the right derivative of the ordered band, independent of basis choice.
    pub(super) fn slope(self, derivative: Self, band: usize) -> f64 {
        let dm = derivative.0;
        if dm.iter().chain(&self.0).flatten().any(|x| !x.is_finite()) {
            return f64::NAN;
        }
        let Ok((e, v, residual)) = jacobi(self.0) else {
            return f64::NAN;
        };
        let rank = 2 * band;
        let scale = e.iter().map(|x| x.abs()).fold(0.0, f64::max);
        let tol = 2.0 * residual + 8.0 * f64::EPSILON * scale * e.len() as f64;
        // Always retain the pair representing a single complex eigenvector.
        let mut first = rank;
        let mut end = rank + 2;
        while first >= 2 && e[rank] - e[first - 2] <= tol {
            first -= 2;
        }
        while end < e.len() && e[end] - e[rank] <= tol {
            end += 2;
        }
        let mut projected = vec![vec![0.0; end - first]; end - first];
        for j in first..end {
            let image: Vec<f64> = dm
                .iter()
                .map(|row| row.iter().zip(&v).map(|(a, r)| a * r[j]).sum())
                .collect();
            for i in first..=j {
                let item: f64 = image.iter().zip(&v).map(|(a, r)| a * r[i]).sum();
                projected[i - first][j - first] = item;
                projected[j - first][i - first] = item;
            }
        }
        jacobi(projected).map_or(f64::NAN, |(s, _, _)| s[rank - first])
    }
}
