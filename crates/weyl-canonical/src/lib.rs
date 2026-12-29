//! Canonical normal-form operator algebras: Pauli, Majorana, CAR and CCR words, and the
//! polynomial algebra [`Poly`] over any of them; `Spin<S>` words and ℤ_N parafermions.

pub mod algebra;
pub mod boson;
pub mod fermion;
pub mod finite;
pub mod krylov;
pub mod opalg;
pub mod parafermion;
pub mod pauli;
pub mod scalar;
pub mod spin;
pub mod sym_rat;
pub mod symplectic;

pub use algebra::{Grade, GradedAlgebra, Phase, WordBuf};
pub use boson::{BoseFactor, BosePoly, BoseWord};
pub use fermion::{FermiPoly, FermiWord, MajoranaAlgebra, MajoranaPoly, MajoranaWord};
pub use opalg::{Coefficient, Monomial, OperatorAlgebra, ParamWord, Poly, Tensor};
pub use parafermion::{
    MAX_PARAFERMION_ORDER, ParaPoly, ParaWord, ParafermionPoly, ParafermionWord,
    gauss_to_cyclotomic, parafermion_field,
};
pub use pauli::{PauliAlgebra, PauliAxis, PauliPoly, PauliWord};
pub use scalar::CRational;
pub use spin::{MAX_TWO_S, SpinComponent, SpinFactor, SpinPoly, SpinWord};
pub use sym_rat::{LinearForm, MultiPoly, SymRatFunc};
pub use symplectic::{
    GeneratorRelation, SymplecticElimination, SymplecticError, SymplecticVec,
    f2_gaussian_elimination,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pauli_single_site_multiplication_table() {
        let x = PauliWord::single(0, PauliAxis::X);
        let y = PauliWord::single(0, PauliAxis::Y);
        let z = PauliWord::single(0, PauliAxis::Z);
        let id = PauliWord::identity();

        assert_eq!(x.mul_word(&x), (Phase::One, id.clone()));
        assert_eq!(y.mul_word(&y), (Phase::One, id.clone()));
        assert_eq!(z.mul_word(&z), (Phase::One, id.clone()));

        assert_eq!(x.mul_word(&y), (Phase::I, z.clone()));
        assert_eq!(y.mul_word(&z), (Phase::I, x.clone()));
        assert_eq!(z.mul_word(&x), (Phase::I, y.clone()));

        assert_eq!(y.mul_word(&x), (Phase::MinusI, z.clone()));
        assert_eq!(z.mul_word(&y), (Phase::MinusI, x.clone()));
        assert_eq!(x.mul_word(&z), (Phase::MinusI, y.clone()));
    }

    #[test]
    fn pauli_multi_site_commutation_associativity_and_adjoint() {
        // Toric code check: A_v = X0 X1 X2 X3, B_p = Z1 Z2 Z4 Z5 overlap on {1, 2} -> commute!
        let (p_a, a_v) = PauliWord::from_factors([
            (3, PauliAxis::X),
            (0, PauliAxis::X),
            (2, PauliAxis::X),
            (1, PauliAxis::X),
        ]);
        let (p_b, b_p) = PauliWord::from_factors([
            (1, PauliAxis::Z),
            (2, PauliAxis::Z),
            (4, PauliAxis::Z),
            (5, PauliAxis::Z),
        ]);
        assert_eq!(p_a, Phase::One);
        assert_eq!(p_b, Phase::One);
        assert!(a_v.commutes_with(&b_p));

        // P_i = Z0 Z1 Z2 and X0 overlap only on site 0 -> anticommute!
        let (_, p_i) =
            PauliWord::from_factors([(0, PauliAxis::Z), (1, PauliAxis::Z), (2, PauliAxis::Z)]);
        let x_0 = PauliWord::single(0, PauliAxis::X);
        assert!(!p_i.commutes_with(&x_0));

        // Verify associativity (a_v * b_p) * p_i == a_v * (b_p * p_i)
        let (p1, ab) = a_v.mul_word(&b_p);
        let (p2, ab_c) = ab.mul_word(&p_i);
        let (p3, bc) = b_p.mul_word(&p_i);
        let (p4, a_bc) = a_v.mul_word(&bc);
        assert_eq!(p1 * p2, p3 * p4);
        assert_eq!(ab_c, a_bc);

        // Verify adjoint is Hermitian
        let mut buf = WordBuf::new();
        assert_eq!(PauliAlgebra::adjoint(&ab_c, &mut buf), Phase::One);
        assert_eq!(buf.as_slice(), ab_c.as_ref());
        assert_eq!(PauliAlgebra::grade(&ab_c), Grade::Even);
    }

    #[test]
    fn pauli_matches_dense_matrix_multiplication() {
        // 2-qubit dense matrix cross-check (4x4 complex matrices represented as (re, im) i32)
        type C = (i32, i32);
        let cmul = |a: C, b: C| -> C { (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0) };
        let cadd = |a: C, b: C| -> C { (a.0 + b.0, a.1 + b.1) };

        let to_mat = |w: &PauliWord, phase: Phase| -> [[C; 4]; 4] {
            let p_c: C = match phase {
                Phase::One => (1, 0),
                Phase::I => (0, 1),
                Phase::MinusOne => (-1, 0),
                Phase::MinusI => (0, -1),
            };
            let mut axes = [None; 2];
            for (s, ax) in w.entries() {
                axes[s as usize] = Some(ax);
            }
            let single = |ax: Option<PauliAxis>, r: usize, c: usize| -> C {
                match ax {
                    None => {
                        if r == c {
                            (1, 0)
                        } else {
                            (0, 0)
                        }
                    }
                    Some(PauliAxis::X) => {
                        if r != c {
                            (1, 0)
                        } else {
                            (0, 0)
                        }
                    }
                    Some(PauliAxis::Y) => match (r, c) {
                        (0, 1) => (0, -1),
                        (1, 0) => (0, 1),
                        _ => (0, 0),
                    },
                    Some(PauliAxis::Z) => match (r, c) {
                        (0, 0) => (1, 0),
                        (1, 1) => (-1, 0),
                        _ => (0, 0),
                    },
                }
            };
            let mut m = [[(0, 0); 4]; 4];
            for (r, row) in m.iter_mut().enumerate() {
                for (c, cell) in row.iter_mut().enumerate() {
                    let v0 = single(axes[0], r >> 1, c >> 1);
                    let v1 = single(axes[1], r & 1, c & 1);
                    *cell = cmul(p_c, cmul(v0, v1));
                }
            }
            m
        };

        let (_, w1) = PauliWord::from_factors([(0, PauliAxis::X), (1, PauliAxis::Y)]);
        let (_, w2) = PauliWord::from_factors([(0, PauliAxis::Z), (1, PauliAxis::X)]);
        let (ph, w3) = w1.mul_word(&w2);

        let m1 = to_mat(&w1, Phase::One);
        let m2 = to_mat(&w2, Phase::One);
        let mut prod = [[(0, 0); 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                let mut sum = (0, 0);
                for k in 0..4 {
                    sum = cadd(sum, cmul(m1[r][k], m2[k][c]));
                }
                prod[r][c] = sum;
            }
        }
        assert_eq!(prod, to_mat(&w3, ph));
    }

    // ------------------------------------------------------------------
    // Dense-matrix property tests on up to 6 qubits (64 × 64 complex).
    // ------------------------------------------------------------------

    type C = (i64, i64);

    fn cmul(a: C, b: C) -> C {
        (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
    }

    fn phase_c(phase: Phase) -> C {
        match phase {
            Phase::One => (1, 0),
            Phase::I => (0, 1),
            Phase::MinusOne => (-1, 0),
            Phase::MinusI => (0, -1),
        }
    }

    fn single_entry(ax: Option<PauliAxis>, r: usize, c: usize) -> C {
        match ax {
            None => {
                if r == c {
                    (1, 0)
                } else {
                    (0, 0)
                }
            }
            Some(PauliAxis::X) => {
                if r != c {
                    (1, 0)
                } else {
                    (0, 0)
                }
            }
            Some(PauliAxis::Y) => match (r, c) {
                (0, 1) => (0, -1),
                (1, 0) => (0, 1),
                _ => (0, 0),
            },
            Some(PauliAxis::Z) => match (r, c) {
                (0, 0) => (1, 0),
                (1, 1) => (-1, 0),
                _ => (0, 0),
            },
        }
    }

    /// Dense `2^n × 2^n` matrix of `phase · word`, row-major.
    fn dense(word: &PauliWord, phase: Phase, n: usize) -> Vec<C> {
        let dim = 1usize << n;
        let mut axes = vec![None; n];
        for (s, ax) in word.entries() {
            axes[s as usize] = Some(ax);
        }
        let pc = phase_c(phase);
        let mut m = vec![(0, 0); dim * dim];
        for r in 0..dim {
            for c in 0..dim {
                let mut v = pc;
                for (q, ax) in axes.iter().enumerate() {
                    let e = single_entry(*ax, (r >> q) & 1, (c >> q) & 1);
                    if e == (0, 0) {
                        v = (0, 0);
                        break;
                    }
                    v = cmul(v, e);
                }
                m[r * dim + c] = v;
            }
        }
        m
    }

    fn matmul(a: &[C], b: &[C], dim: usize) -> Vec<C> {
        let mut out = vec![(0, 0); dim * dim];
        for r in 0..dim {
            for k in 0..dim {
                let x = a[r * dim + k];
                if x == (0, 0) {
                    continue;
                }
                for c in 0..dim {
                    let y = cmul(x, b[k * dim + c]);
                    let slot = &mut out[r * dim + c];
                    slot.0 += y.0;
                    slot.1 += y.1;
                }
            }
        }
        out
    }

    fn dagger(a: &[C], dim: usize) -> Vec<C> {
        let mut out = vec![(0, 0); dim * dim];
        for r in 0..dim {
            for c in 0..dim {
                let v = a[c * dim + r];
                out[r * dim + c] = (v.0, -v.1);
            }
        }
        out
    }

    fn combine(a: &[C], b: &[C], sign: i64) -> Vec<C> {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x.0 + sign * y.0, x.1 + sign * y.1))
            .collect()
    }

    fn scale(a: &[C], k: i64) -> Vec<C> {
        a.iter().map(|x| (x.0 * k, x.1 * k)).collect()
    }

    fn random_word(rng: &mut weyl_num::DetRng, n: usize) -> (Phase, PauliWord) {
        let n_factors = 1 + rng.gen_range(2 * n as u64) as usize;
        let factors: Vec<(u32, PauliAxis)> = (0..n_factors)
            .map(|_| {
                let site = rng.gen_range(n as u64) as u32;
                let axis = match rng.gen_range(3) {
                    0 => PauliAxis::X,
                    1 => PauliAxis::Y,
                    _ => PauliAxis::Z,
                };
                (site, axis)
            })
            .collect();
        PauliWord::from_factors(factors)
    }

    #[test]
    fn random_products_commutators_and_adjoints_match_dense_matrices() {
        let mut rng = weyl_num::DetRng::from_u64(0xD0C5_EED5);
        let mut cases = 0;
        for case in 0..240u64 {
            let n = 1 + (case % 6) as usize;
            let dim = 1usize << n;

            // A product of several random words against the dense product.
            let n_words = 2 + rng.gen_range(4) as usize;
            let words: Vec<(Phase, PauliWord)> =
                (0..n_words).map(|_| random_word(&mut rng, n)).collect();
            let mut acc_phase = words[0].0;
            let mut acc_word = words[0].1.clone();
            let mut acc_dense = dense(&words[0].1, words[0].0, n);
            for (ph, w) in &words[1..] {
                let (p, prod) = acc_word.mul_word(w);
                acc_phase = acc_phase * *ph * p;
                acc_word = prod;
                acc_dense = matmul(&acc_dense, &dense(w, *ph, n), dim);
            }
            assert_eq!(
                acc_dense,
                dense(&acc_word, acc_phase, n),
                "product, case {case}"
            );

            // Commutator and anticommutator of the first two words.
            let (pa, a) = &words[0];
            let (pb, b) = &words[1];
            let da = dense(a, *pa, n);
            let db = dense(b, *pb, n);
            let ab = matmul(&da, &db, dim);
            let ba = matmul(&db, &da, dim);
            let (p_ab, w_ab) = a.mul_word(b);
            let ab_alg = dense(&w_ab, *pa * *pb * p_ab, n);
            let zero = vec![(0, 0); dim * dim];
            if a.commutes_with(b) {
                assert_eq!(combine(&ab, &ba, -1), zero, "commutator, case {case}");
                assert_eq!(
                    combine(&ab, &ba, 1),
                    scale(&ab_alg, 2),
                    "anticommutator, case {case}"
                );
            } else {
                assert_eq!(combine(&ab, &ba, 1), zero, "anticommutator, case {case}");
                assert_eq!(
                    combine(&ab, &ba, -1),
                    scale(&ab_alg, 2),
                    "commutator, case {case}"
                );
            }

            // Adjoint: (phase · w)† = conj(phase) · w†.
            let (p_adj, w_adj) = acc_word.adjoint_word();
            let conj = match acc_phase {
                Phase::I => Phase::MinusI,
                Phase::MinusI => Phase::I,
                other => other,
            };
            assert_eq!(
                dagger(&acc_dense, dim),
                dense(&w_adj, conj * p_adj, n),
                "adjoint, case {case}"
            );
            cases += 1;
        }
        assert!(cases >= 200);
    }
}
