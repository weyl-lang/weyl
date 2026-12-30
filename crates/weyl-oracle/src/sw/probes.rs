//! Reconstruct the canonical change of basis from the microscopic Hamiltonian.
//! The solver uses operator commutators. Here we solve U H = H_eff U
//! entry by entry and enforce that log U has no within-energy-block part.
use super::*;

fn accumulate(out: &mut Matrix, x: &Matrix, scalar: u64, p: u64) {
    for (a, &b) in out.iter_mut().zip(x) {
        *a = add(*a, mul(b, scalar, p), p);
    }
}

fn frame(h: &[Matrix], n: usize, p: u64) -> Vec<Matrix> {
    let order = h.len() - 1;
    let zero = vec![0; n * n];
    let mut u = vec![zero.clone(); order + 1];
    let mut effective = u.clone();
    for j in 0..n {
        u[0][j * n + j] = 1;
    }
    effective[0] = h[0].clone();
    for k in 1..=order {
        let mut residual = h[k].clone();
        for j in 1..k {
            accumulate(&mut residual, &matmul(&u[j], &h[k - j], n, p), 1, p);
            accumulate(
                &mut residual,
                &matmul(&effective[j], &u[k - j], n, p),
                p - 1,
                p,
            );
        }
        // log(I+X) = X - X²/2 + ... . Higher powers at degree k use
        // only coefficients already fixed at smaller degrees.
        let mut x = u[..=k].to_vec();
        x[0] = zero.clone();
        let mut power = x.clone();
        let mut diagonal_part = zero.clone();
        for r in 2..=k {
            power = manifold::series_mul(&power, &x, n, k, p);
            let inv = pow(r as u64, p - 2, p);
            accumulate(
                &mut diagonal_part,
                &power[k],
                if r % 2 == 0 { inv } else { p - inv },
                p,
            );
        }
        for a in 0..n {
            for b in 0..n {
                let j = a * n + b;
                let gap = add(h[0][a * n + a], (p - h[0][b * n + b]) % p, p);
                if gap == 0 {
                    u[k][j] = diagonal_part[j];
                    effective[k][j] = residual[j];
                } else {
                    u[k][j] = mul(residual[j], pow(gap, p - 2, p), p);
                }
            }
        }
    }
    u
}

pub(super) fn check(
    layout: &Layout,
    effective: &EffectiveHamiltonian,
    perm: &[usize],
    rays: &[Vec<u64>],
    primes: &[u64],
    report: &mut SwSpectrumReport,
) -> Result<(), Verdict> {
    let model = layout.model;
    if model.dressed_probes.is_empty() && effective.dressed.is_empty() {
        return Ok(());
    }
    let unknown = |reason: &str| Verdict::Inconclusive {
        cause: crate::InconclusiveCause::Unsupported,
        reason: reason.into(),
    };
    if layout.bits > 6 || effective.order > 10 {
        return Err(unknown(
            "dressed observable verification exceeds the dense matrix budget",
        ));
    }
    let states: Vec<_> = (0..1u64 << layout.bits)
        .filter(|&s| layout.valid(s))
        .collect();
    let n = states.len();
    let order = effective.order as usize;
    if n == 0 || model.dressed_probes.len() != effective.dressed.len() {
        return Err(unknown(
            "dressed observable inventory does not match the physical model",
        ));
    }
    for &p in primes {
        let i = imaginary_unit(p).ok_or_else(|| unknown("no imaginary unit"))?;
        let build = |terms: &[FermiTerm]| {
            block_matrix(terms, &states, layout, p, i).map_err(|e| match e {
                BlockError::BadPrime => unknown("noninvertible observable coefficient"),
                BlockError::LeavesBlock(state) => fail(
                    &effective.name,
                    "observable leaves physical encoding".into(),
                    None,
                    OracleCounterexample::SwBlockViolation {
                        violation: "observable_leakage".into(),
                        monomial: None,
                        order: None,
                        block_dim: n,
                        state_bits: Some(format!("{state:#b}")),
                        prime: p,
                    },
                ),
            })
        };
        let h0 = build(&model.h0)?;
        let basis = if h0
            .iter()
            .enumerate()
            .all(|(j, &a)| j % (n + 1) == 0 || a == 0)
        {
            None
        } else {
            Some(eigen::Eigenbasis::of(&h0, n, p).ok_or_else(|| {
                unknown("no splitting field for the dressed observable reference")
            })?)
        };
        let build = |terms: &[FermiTerm]| {
            build(terms).map(|m| match &basis {
                Some(b) => b.conjugate(&m, p),
                None => m,
            })
        };
        let h0 = build(&model.h0)?;
        for ray in rays {
            let mut h = vec![vec![0; n * n]; order + 1];
            h[0] = h0.clone();
            for (e, terms) in perturbation_terms(model) {
                let (d, c) = ray_term(&e, ray, p);
                if d <= order {
                    accumulate(&mut h[d], &build(terms)?, c, p);
                }
            }
            let u = frame(&h, n, p);
            let mapped: Vec<_> = perm.iter().map(|&j| ray[j]).collect();
            let evaluate = |terms: &weyl_sir::SwTermSeries, point: &[u64]| {
                let mut out = vec![vec![0; n * n]; order + 1];
                for (e, ops) in terms {
                    if e.len() != point.len() {
                        return Err(unknown("incorrect probe exponent arity"));
                    }
                    let (d, c) = ray_term(e, point, p);
                    if d <= order {
                        accumulate(&mut out[d], &build(ops)?, c, p);
                    }
                }
                Ok(out)
            };
            for (name, terms) in &model.dressed_probes {
                let got = effective
                    .dressed
                    .get(name)
                    .ok_or_else(|| unknown("missing dressed observable"))?;
                let lhs = manifold::series_mul(&u, &evaluate(terms, ray)?, n, order, p);
                let rhs = manifold::series_mul(&evaluate(got, &mapped)?, &u, n, order, p);
                for (d, (a, b)) in lhs.iter().zip(&rhs).enumerate() {
                    report.comparisons += 1;
                    if let Some(j) = a.iter().zip(b).position(|(x, y)| x != y) {
                        return Err(fail(
                            name,
                            format!(
                                "U O ≠ O_eff U at ({}, {}) on ray {ray:?} modulo {p}",
                                j / n,
                                j % n
                            ),
                            Some(d as u32),
                            OracleCounterexample::CoefficientMismatch {
                                observable: name.to_string(),
                                order: d as u32,
                                delta: None,
                                got: b[j].to_string(),
                                expected: a[j].to_string(),
                                difference: format!("{} mod {p}", add(b[j], (p - a[j]) % p, p)),
                            },
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}
