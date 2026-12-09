//! epCUT: the flow-equation transformation for an unperturbed spectrum that is not
//! equidistant (the alternative named by `E0412`).
//!
//! pCUT needs every excitation energy of `H₀` to be an integer multiple of one quantum,
//! so a continuous coupling `J` in `H₀` is out of its reach. Here the energies are
//! elements of an exact ordered field `F` — ℚ, or ℚ(J) with signs taken on a
//! [`Chamber`] of `J` — and the perturbation is split as `V = Σ_d T_d` by the energy
//! `d ∈ F` each part adds, `[H₀, T_d] = d · T_d`. The quasiparticle-conserving generator
//! gives the same Knetter–Uhrig equation as in pCUT with the integers replaced by `F`:
//!
//! ```text
//! ∂_ℓ F(ℓ; m) = −|M(m)| F(ℓ; m) + Σ_{m = (m₁, m₂)} [sgn M(m₁) − sgn M(m₂)] F(ℓ; m₁) F(ℓ; m₂)
//! ```
//!
//! with `M(m)` the sum of a sequence. Its solutions are finite sums of
//! `c · ℓ^p · e^{−μℓ}` with `c, μ ∈ F`, integrated here in closed form, so the
//! coefficients `C(m) = lim_{ℓ→∞} F(ℓ; m)` of the effective Hamiltonian
//! `H_eff = H₀ + Σ_k x^k Σ_{M(m) = 0} C(m) T(m)` are exact elements of `F`: rational
//! functions of `J`, valid on the whole chamber.
//!
//! A sign that is not constant on the chamber — two energies crossing, a resonance
//! `μ = |M|` at one value of `J` — is an error naming the wall; the chamber has to be
//! split there. Nothing here is numerical.

pub mod field;

use std::collections::HashMap;
use std::fmt;

pub use field::{Chamber, FlowField, RatFn};

/// Why an epCUT computation stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EpcutError {
    /// A quantity whose sign the flow depends on has none on the whole chamber.
    Wall(String),
    /// A term that grows with `ℓ` survived: the flow does not converge.
    Divergent(String),
    /// The data are not a perturbation problem this module handles.
    Shape(String),
}

impl fmt::Display for EpcutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Wall(why) => write!(f, "the chamber crosses a wall: {why}"),
            Self::Divergent(why) => write!(f, "the flow does not converge: {why}"),
            Self::Shape(why) => f.write_str(why),
        }
    }
}

impl std::error::Error for EpcutError {}

/// One term `coeff · ℓ^p · e^{−mu·ℓ}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Term<F> {
    pub p: u32,
    pub mu: F,
    pub coeff: F,
}

/// A finite sum of [`Term`]s, sorted by `(mu, p)` with zero terms dropped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Flow<F> {
    terms: Vec<Term<F>>,
}

impl<F: FlowField> Flow<F> {
    pub fn zero() -> Self {
        Self { terms: Vec::new() }
    }

    /// `e^{−mu·ℓ}`.
    pub fn exp(mu: F) -> Self {
        Self {
            terms: vec![Term {
                p: 0,
                mu,
                coeff: F::one(),
            }],
        }
    }

    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn terms(&self) -> &[Term<F>] {
        &self.terms
    }

    fn from_terms(mut terms: Vec<Term<F>>) -> Self {
        terms.sort_by(|a, b| a.mu.cmp(&b.mu).then(a.p.cmp(&b.p)));
        let mut out: Vec<Term<F>> = Vec::with_capacity(terms.len());
        for term in terms {
            match out.last_mut() {
                Some(last) if last.mu == term.mu && last.p == term.p => {
                    last.coeff = last.coeff.add(&term.coeff)
                }
                _ => out.push(term),
            }
        }
        out.retain(|t| !t.coeff.is_zero());
        Self { terms: out }
    }

    pub fn add(&self, rhs: &Self) -> Self {
        Self::from_terms(self.terms.iter().chain(&rhs.terms).cloned().collect())
    }

    pub fn scale(&self, by: &F) -> Self {
        Self::from_terms(
            self.terms
                .iter()
                .map(|t| Term {
                    p: t.p,
                    mu: t.mu.clone(),
                    coeff: t.coeff.mul(by),
                })
                .collect(),
        )
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        let mut out = Vec::with_capacity(self.terms.len() * rhs.terms.len());
        for a in &self.terms {
            for b in &rhs.terms {
                out.push(Term {
                    p: a.p + b.p,
                    mu: a.mu.add(&b.mu),
                    coeff: a.coeff.mul(&b.coeff),
                });
            }
        }
        Self::from_terms(out)
    }

    /// The value at `ℓ = 0`.
    pub fn at_zero(&self) -> F {
        self.terms
            .iter()
            .filter(|t| t.p == 0)
            .fold(F::zero(), |acc, t| acc.add(&t.coeff))
    }

    /// `lim_{ℓ→∞}`: every term must decay, or be constant.
    pub fn limit(&self, order: &F::Order) -> Result<F, EpcutError> {
        let mut out = F::zero();
        for t in &self.terms {
            if t.mu.is_zero() {
                if t.p > 0 {
                    return Err(EpcutError::Divergent(format!(
                        "a term ({}) · ℓ^{} without decay",
                        t.coeff, t.p
                    )));
                }
                out = out.add(&t.coeff);
            } else if t.mu.sign(order).map_err(EpcutError::Wall)? < 0 {
                return Err(EpcutError::Divergent(format!(
                    "a term growing like e^(({}) ℓ)",
                    t.mu.neg()
                )));
            }
        }
        Ok(out)
    }

    /// The solution of `F′ + a·F = self`, `F(0) = 0`, in closed form.
    ///
    /// A group of terms with `mu = a` is resonant and gains a power of `ℓ`; any other
    /// group is integrated by the downward recurrence
    /// `c_r = (b_r + (r+1) c_{r+1}) / (mu − a)`, giving `−Σ c_r ℓ^r e^{−mu ℓ} + c_0 e^{−aℓ}`.
    /// `mu − a` must be nonzero on the whole chamber.
    pub fn integrate(&self, a: &F, order: &F::Order) -> Result<Self, EpcutError> {
        let mut raw: Vec<Term<F>> = Vec::with_capacity(self.terms.len() * 2);
        let mut i = 0;
        while i < self.terms.len() {
            let mu = &self.terms[i].mu;
            let start = i;
            while i < self.terms.len() && self.terms[i].mu == *mu {
                i += 1;
            }
            let group = &self.terms[start..i];
            let alpha = mu.sub(a);
            if alpha.is_zero() {
                for t in group {
                    let inv = F::from_i64(i64::from(t.p) + 1)
                        .inv()
                        .expect("a positive integer");
                    raw.push(Term {
                        p: t.p + 1,
                        mu: a.clone(),
                        coeff: t.coeff.mul(&inv),
                    });
                }
                continue;
            }
            // Nonzero as an element of the field; it must not vanish inside the chamber.
            alpha
                .sign(order)
                .map_err(|why| EpcutError::Wall(format!("resonance: {why}")))?;
            let inv = alpha.inv().expect("nonzero");
            let p_max = group.last().expect("nonempty group").p;
            let mut c = F::zero();
            for r in (0..=p_max).rev() {
                let b = group
                    .iter()
                    .find(|t| t.p == r)
                    .map_or_else(F::zero, |t| t.coeff.clone());
                c = b.add(&c.mul(&F::from_i64(i64::from(r) + 1))).mul(&inv);
                raw.push(Term {
                    p: r,
                    mu: mu.clone(),
                    coeff: c.neg(),
                });
            }
            raw.push(Term {
                p: 0,
                mu: a.clone(),
                coeff: c,
            });
        }
        Ok(Self::from_terms(raw))
    }
}

/// The flow functions of sequences of energy increments, memoised.
pub struct Solver<F: FlowField> {
    order: F::Order,
    memo: HashMap<Vec<F>, Flow<F>>,
}

impl<F: FlowField> Solver<F> {
    pub fn new(order: F::Order) -> Self {
        Self {
            order,
            memo: HashMap::new(),
        }
    }

    fn sign(&self, x: &F) -> Result<i8, EpcutError> {
        x.sign(&self.order).map_err(EpcutError::Wall)
    }

    /// `F(ℓ; m)` for the sequence `m`.
    pub fn flow(&mut self, seq: &[F]) -> Result<Flow<F>, EpcutError> {
        if seq.is_empty() {
            return Ok(Flow::exp(F::zero()));
        }
        if let Some(known) = self.memo.get(seq) {
            return Ok(known.clone());
        }
        let total = seq.iter().fold(F::zero(), |acc, x| acc.add(x));
        let a = if self.sign(&total)? < 0 {
            total.neg()
        } else {
            total
        };
        let out = if seq.len() == 1 {
            Flow::exp(a)
        } else {
            let mut rhs = Flow::zero();
            for split in 1..seq.len() {
                let (left, right) = seq.split_at(split);
                let m_left = left.iter().fold(F::zero(), |acc, x| acc.add(x));
                let m_right = right.iter().fold(F::zero(), |acc, x| acc.add(x));
                let weight = i64::from(self.sign(&m_left)?) - i64::from(self.sign(&m_right)?);
                if weight == 0 {
                    continue;
                }
                let f_left = self.flow(left)?;
                if f_left.is_zero() {
                    continue;
                }
                let f_right = self.flow(right)?;
                rhs = rhs.add(&f_left.mul(&f_right).scale(&F::from_i64(weight)));
            }
            rhs.integrate(&a, &self.order)?
        };
        self.memo.insert(seq.to_vec(), out.clone());
        Ok(out)
    }

    /// `C(m) = lim_{ℓ→∞} F(ℓ; m)`: zero unless the sequence conserves the energy of `H₀`.
    pub fn coefficient(&mut self, seq: &[F]) -> Result<F, EpcutError> {
        let total = seq.iter().fold(F::zero(), |acc, x| acc.add(x));
        if !total.is_zero() {
            return Ok(F::zero());
        }
        let flow = self.flow(seq)?;
        flow.limit(&self.order)
    }
}

/// A square matrix over the coefficient field, row-major.
pub type Matrix<F> = Vec<Vec<F>>;

fn mat_mul<F: FlowField>(a: &Matrix<F>, b: &Matrix<F>) -> Matrix<F> {
    let n = a.len();
    let mut out = vec![vec![F::zero(); n]; n];
    for (i, row) in a.iter().enumerate() {
        for (k, x) in row.iter().enumerate() {
            if x.is_zero() {
                continue;
            }
            for (j, y) in b[k].iter().enumerate() {
                if !y.is_zero() {
                    out[i][j] = out[i][j].add(&x.mul(y));
                }
            }
        }
    }
    out
}

/// The effective Hamiltonian of `H₀ + x·V` for `H₀ = diag(levels)`, order by order:
/// entry `k − 1` of the result is the coefficient of `x^k`, a matrix that commutes with
/// `H₀` (it connects only states of equal unperturbed energy). `V` is split into the
/// parts `T_d` that add the energy `d`; order `k` is `Σ C(d₁…d_k) T_{d₁} ⋯ T_{d_k}` over
/// the sequences that add up to zero.
pub fn effective_hamiltonian<F: FlowField>(
    levels: &[F],
    v: &Matrix<F>,
    max_order: u32,
    order: &F::Order,
) -> Result<Vec<Matrix<F>>, EpcutError> {
    let n = levels.len();
    if v.len() != n || v.iter().any(|row| row.len() != n) {
        return Err(EpcutError::Shape(format!(
            "the perturbation is not a {n} × {n} matrix"
        )));
    }
    // T_d by the energy difference of row and column.
    let mut increments: Vec<F> = Vec::new();
    let mut parts: Vec<Matrix<F>> = Vec::new();
    for i in 0..n {
        for j in 0..n {
            if v[i][j].is_zero() {
                continue;
            }
            let d = levels[i].sub(&levels[j]);
            let at = increments.iter().position(|x| *x == d).unwrap_or_else(|| {
                increments.push(d);
                parts.push(vec![vec![F::zero(); n]; n]);
                parts.len() - 1
            });
            parts[at][i][j] = v[i][j].clone();
        }
    }
    let mut solver = Solver::new(order.clone());
    let mut out = Vec::with_capacity(max_order as usize);
    for k in 1..=max_order as usize {
        let mut total = vec![vec![F::zero(); n]; n];
        if !parts.is_empty() {
            // Depth-first over sequences, carrying the partial product T_{d₁}⋯T_{d_j}.
            let mut choice = vec![0usize; k];
            let mut products: Vec<Matrix<F>> = Vec::with_capacity(k);
            let mut depth = 0;
            loop {
                if depth == k {
                    let seq: Vec<F> = choice.iter().map(|c| increments[*c].clone()).collect();
                    let c = solver.coefficient(&seq)?;
                    if !c.is_zero() {
                        let product = products.last().expect("k ≥ 1");
                        for i in 0..n {
                            for j in 0..n {
                                if !product[i][j].is_zero() {
                                    total[i][j] = total[i][j].add(&c.mul(&product[i][j]));
                                }
                            }
                        }
                    }
                } else if choice[depth] < parts.len() {
                    let next = match products.last() {
                        None => parts[choice[depth]].clone(),
                        Some(prefix) => mat_mul(prefix, &parts[choice[depth]]),
                    };
                    // A vanishing prefix contributes nothing below it.
                    if next.iter().any(|row| row.iter().any(|x| !x.is_zero())) {
                        products.push(next);
                        depth += 1;
                        if depth < k {
                            choice[depth] = 0;
                        }
                        continue;
                    }
                    choice[depth] += 1;
                    continue;
                }
                // Backtrack.
                if depth == 0 {
                    break;
                }
                depth -= 1;
                products.pop();
                choice[depth] += 1;
            }
        }
        out.push(total);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use weyl_num::Rational;

    use super::*;
    use crate::flow::solve_flow_sequence;

    fn q(n: i64, d: i64) -> Rational {
        Rational::new_i64(n, d).unwrap()
    }

    /// On integer energies the flow functions are those of pCUT, term by term.
    #[test]
    fn integer_energies_reproduce_pcut() {
        let mut solver: Solver<Rational> = Solver::new(());
        let alphabet = [-2i32, -1, 1, 2];
        let mut checked = 0;
        for len in 1..=5usize {
            let mut idx = vec![0usize; len];
            loop {
                let seq: Vec<i32> = idx.iter().map(|i| alphabet[*i]).collect();
                let reference = solve_flow_sequence(&seq);
                let ours = solver
                    .flow(&seq.iter().map(|m| q(i64::from(*m), 1)).collect::<Vec<_>>())
                    .unwrap();
                assert_eq!(ours.terms().len(), reference.terms().len(), "{seq:?}");
                for t in reference.terms() {
                    let same = ours
                        .terms()
                        .iter()
                        .find(|u| u.p == t.p && u.mu == q(i64::from(t.q), 1))
                        .unwrap_or_else(|| panic!("{seq:?}"));
                    assert_eq!(same.coeff, t.coeff, "{seq:?}");
                }
                if seq.iter().sum::<i32>() == 0 {
                    assert_eq!(
                        solver
                            .coefficient(
                                &seq.iter().map(|m| q(i64::from(*m), 1)).collect::<Vec<_>>()
                            )
                            .unwrap(),
                        reference.limit_l_inf()
                    );
                }
                checked += 1;
                let mut at = 0;
                while at < len && idx[at] == alphabet.len() - 1 {
                    idx[at] = 0;
                    at += 1;
                }
                if at == len {
                    break;
                }
                idx[at] += 1;
            }
        }
        assert_eq!(checked, 4 + 16 + 64 + 256 + 1024);
    }

    /// Rayleigh–Schrödinger perturbation theory for a nondegenerate level, by the textbook
    /// recursion with the reduced resolvent: an independent code path.
    fn rayleigh_schroedinger<F: FlowField>(
        levels: &[F],
        v: &Matrix<F>,
        state: usize,
        max_order: usize,
    ) -> Vec<F> {
        let n = levels.len();
        let apply = |x: &[F]| -> Vec<F> {
            (0..n)
                .map(|i| (0..n).fold(F::zero(), |acc, j| acc.add(&v[i][j].mul(&x[j]))))
                .collect()
        };
        let mut psi: Vec<Vec<F>> = vec![
            (0..n)
                .map(|i| if i == state { F::one() } else { F::zero() })
                .collect(),
        ];
        let mut energies: Vec<F> = Vec::new();
        for order in 1..=max_order {
            let v_psi = apply(&psi[order - 1]);
            energies.push(v_psi[state].clone());
            // |ψ_n⟩ = R (V|ψ_{n−1}⟩ − Σ_{k=1}^{n} E_k |ψ_{n−k}⟩), R = Q / (E₀ − H₀)
            let mut next = v_psi;
            for k in 1..=order {
                for (i, x) in next.iter_mut().enumerate() {
                    *x = x.sub(&energies[k - 1].mul(&psi[order - k][i]));
                }
            }
            for (i, x) in next.iter_mut().enumerate() {
                *x = if i == state {
                    F::zero()
                } else {
                    x.mul(&levels[state].sub(&levels[i]).inv().unwrap())
                };
            }
            psi.push(next);
        }
        energies
    }

    fn j() -> RatFn {
        RatFn::symbol()
    }

    fn c(n: i64, d: i64) -> RatFn {
        RatFn::from_rational(&q(n, d))
    }

    /// Two different gaps, 1 and J: the spectrum {0, 1, J, 1 + J} is not equidistant for
    /// any J in the chamber, and the energy series is exact in ℚ(J).
    #[test]
    fn two_gaps_agree_with_rayleigh_schroedinger() {
        let levels = vec![c(0, 1), c(1, 1), j(), c(1, 1).add(&j())];
        let entries = [[0, 1, 2, 3], [1, 0, -1, 2], [2, -1, 1, 1], [3, 2, 1, -2]];
        let v: Matrix<RatFn> = entries
            .iter()
            .map(|row| row.iter().map(|x| c(*x, 1)).collect())
            .collect();
        let chamber = Chamber::new(q(1, 1), q(2, 1)).unwrap();
        let h_eff = effective_hamiltonian(&levels, &v, 5, &chamber).unwrap();
        for state in 0..4 {
            let expected = rayleigh_schroedinger(&levels, &v, state, 5);
            assert_eq!(expected.len(), h_eff.len(), "state {state}: order count");
            for (k, (matrix, e)) in h_eff.iter().zip(&expected).enumerate() {
                assert_eq!(&matrix[state][state], e, "state {state}, order {}", k + 1);
            }
        }
        // The spectrum is nondegenerate, so the effective Hamiltonian is diagonal.
        for matrix in &h_eff {
            for (i, row) in matrix.iter().enumerate() {
                assert!(row.iter().enumerate().all(|(k, x)| k == i || x.is_zero()));
            }
        }
        // Second order by hand: E₂ = −1/1 − 4/J − 9/(1 + J).
        let by_hand = c(-1, 1)
            .sub(&c(4, 1).mul(&j().inv().unwrap()))
            .sub(&c(9, 1).mul(&c(1, 1).add(&j()).inv().unwrap()));
        assert_eq!(h_eff[1][0][0], by_hand);
        // The coefficients are functions of J: at J = 3/2 they are the rational computation.
        let at = q(3, 2);
        let levels_q: Vec<Rational> = levels.iter().map(|l| l.eval(&at).unwrap()).collect();
        let v_q: Matrix<Rational> = entries
            .iter()
            .map(|row| row.iter().map(|x| q(*x, 1)).collect())
            .collect();
        let h_q = effective_hamiltonian(&levels_q, &v_q, 5, &()).unwrap();
        for (h_eff_order, h_q_order) in h_eff.iter().zip(&h_q) {
            for (i, (h_eff_row, h_q_row)) in h_eff_order.iter().zip(h_q_order).enumerate() {
                assert_eq!(h_eff_row[i].eval(&at).unwrap(), h_q_row[i]);
            }
        }
    }

    /// A chamber that contains a level crossing is refused, with the wall named.
    #[test]
    fn a_level_crossing_inside_the_chamber_is_a_wall() {
        let levels = vec![c(0, 1), c(1, 1), j()];
        let v: Matrix<RatFn> = vec![
            vec![c(0, 1), c(1, 1), c(1, 1)],
            vec![c(1, 1), c(0, 1), c(1, 1)],
            vec![c(1, 1), c(1, 1), c(0, 1)],
        ];
        let crossing = Chamber::new(q(1, 2), q(3, 2)).unwrap();
        let Err(EpcutError::Wall(why)) = effective_hamiltonian(&levels, &v, 3, &crossing) else {
            panic!("J = 1 is a crossing")
        };
        assert_eq!(
            why,
            "1 + (-1)*J vanishes at J = 1, inside the chamber (1/2, 3/2)"
        );
        // On either side the computation goes through, with different results.
        let below = effective_hamiltonian(&levels, &v, 3, &Chamber::new(q(1, 2), q(1, 1)).unwrap())
            .unwrap();
        let above = effective_hamiltonian(&levels, &v, 3, &Chamber::new(q(1, 1), q(3, 2)).unwrap())
            .unwrap();
        for side in [&below, &above] {
            let expected = rayleigh_schroedinger(&levels, &v, 0, 3);
            for (side_order, expected_order) in side.iter().zip(&expected) {
                assert_eq!(side_order[0][0], *expected_order);
            }
        }
    }

    /// A degenerate level: the effective Hamiltonian acts inside it, is symmetric for a
    /// symmetric perturbation, and its second order is the Schrieffer–Wolff formula.
    #[test]
    fn a_degenerate_level_gets_an_effective_matrix() {
        // Levels {0, 0, J, 2}: a doublet coupled to two different excited levels.
        let levels = vec![c(0, 1), c(0, 1), j(), c(2, 1)];
        let entries = [[0, 0, 1, 2], [0, 0, 3, -1], [1, 3, 0, 1], [2, -1, 1, 0]];
        let v: Matrix<RatFn> = entries
            .iter()
            .map(|row| row.iter().map(|x| c(*x, 1)).collect())
            .collect();
        let chamber = Chamber::new(q(2, 1), q(3, 1)).unwrap();
        let h_eff = effective_hamiltonian(&levels, &v, 4, &chamber).unwrap();
        for matrix in &h_eff {
            for (i, row) in matrix.iter().enumerate() {
                for (k, x) in row.iter().enumerate() {
                    assert_eq!(x, &matrix[k][i], "symmetric");
                    if levels[i] != levels[k] {
                        assert!(x.is_zero(), "block diagonal");
                    }
                }
            }
        }
        // (H₂)_{ab} = −Σ_n V_{an} V_{nb} / E_n on the doublet.
        for (a, row) in h_eff[1].iter().enumerate().take(2) {
            for (b, actual) in row.iter().enumerate().take(2) {
                let mut expected = c(0, 1);
                for (n, level_n) in levels.iter().enumerate().skip(2) {
                    expected = expected.sub(&v[a][n].mul(&v[n][b]).mul(&level_n.inv().unwrap()));
                }
                assert_eq!(actual, &expected);
            }
        }
        // Third order on the doublet, by the standard formula with the level shift
        // absent (the doublet has no first-order splitting here):
        // (H₃)_{ab} = Σ_{n,m} V_{an} V_{nm} V_{mb} / (E_n E_m).
        for (a, row) in h_eff[2].iter().enumerate().take(2) {
            for (b, actual) in row.iter().enumerate().take(2) {
                let mut expected = c(0, 1);
                for (n, level_n) in levels.iter().enumerate().skip(2) {
                    for (m, level_m) in levels.iter().enumerate().skip(2) {
                        let term = v[a][n]
                            .mul(&v[n][m])
                            .mul(&v[m][b])
                            .mul(&level_n.mul(level_m).inv().unwrap());
                        expected = expected.add(&term);
                    }
                }
                assert_eq!(actual, &expected);
            }
        }
    }
}
