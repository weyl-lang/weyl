//! Linear spin waves in the Néel phase, Coldea et al. (2001), Eq. (2).
#[derive(Clone)]
pub(super) struct SpinWave {
    pub vars: Vec<String>,
    pub z: f64,
    pub coefficients: Vec<[f64; 4]>,
}

impl SpinWave {
    // θ = (hopping magnitude, positive energy unit). Return the energy and
    // its gradient. Negative A is an unstable Néel branch even when A² ≥ B².
    pub fn evaluate(
        &self,
        point: &[f64],
        [x, y]: [f64; 2],
        count: usize,
    ) -> Option<(f64, [f64; 2])> {
        let &[t, u] = point else { return None };
        if u <= 0. || t < 0. {
            return None;
        }
        let r = t / u;
        let (h, k) = (x.cos(), y.cos());
        let ab = |[j, j2, j3, c]: [f64; 4]| {
            let nn = j - c / 2.;
            [
                nn - (j2 - c / 4.) * (1. - h * k)
                    - j3 * (1. - ((2. * x).cos() + (2. * y).cos()) / 2.),
                nn * (h + k) / 2.,
            ]
        };
        // Horner evaluation of dimensionless A,B and their r derivatives.
        let (mut a, mut b, mut da, mut db) = (0., 0., 0., 0.);
        for &row in self.coefficients.iter().take(count).rev() {
            let [p, q] = ab(row);
            da = da * r + a;
            db = db * r + b;
            a = a * r + p;
            b = b * r + q;
        }
        if !a.is_finite() || !b.is_finite() || a < b.abs() {
            return None;
        }
        let root = ((a - b) * (a + b)).sqrt();
        let scale = 2. * self.z;
        let dt = if root == 0. {
            0.
        } else {
            scale * (a * da - b * db) / root
        };
        let value = u * scale * root;
        let du = scale * root - r * dt;
        (value.is_finite() && dt.is_finite() && du.is_finite()).then_some((value, [dt, du]))
    }
}
