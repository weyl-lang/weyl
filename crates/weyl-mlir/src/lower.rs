//! Lowering of verified TIR kernels to MLIR.
//!
//! Each kernel becomes one function over constant tables:
//!
//! * `MatVec` → `@name(in: memref<?xf64>, out: memref<?xf64>)`, the matrix-free action
//!   `out = H · in` in the sector basis. A Pauli term moves a basis state to
//!   `ket ^ xmask` and multiplies by `±c`, the sign being the parity of the bits of
//!   `ket` under the term's `Z`/`Y` mask; the image row of every column is tabulated once
//!   per distinct `xmask`.
//! * `SeriesTable` → `@name(x: f64) -> f64` by Horner's rule.
//! * `MultiSeriesTable` → `@name(xs: memref<?xf64>) -> f64`, term by term.
//!
//! The floating-point operations are emitted in the order the TIR reference evaluators
//! perform them, so the two agree bit for bit; the tests check this with the
//! interpreter.

use std::collections::BTreeMap;

use thiserror::Error;
use weyl_canonical::{PauliAxis, Phase};
use weyl_tir::{Precision, TirKernel};

use crate::ir::{Builder, CmpI, Module, Type};

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LowerError {
    #[error("`{0}` is not a valid function name")]
    Name(String),
    #[error(
        "double-double kernels are not lowered: the MLIR subset here has no double-double arithmetic"
    )]
    DoubleDouble,
    #[error(
        "the sector basis has {0} qubits; basis states are stored as 64-bit words with a sign bit to spare"
    )]
    TooManyQubits(u32),
}

fn check_name(name: &str) -> Result<(), LowerError> {
    let ok = !name.is_empty()
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !name.starts_with(|c: char| c.is_ascii_digit());
    if ok {
        Ok(())
    } else {
        Err(LowerError::Name(name.to_string()))
    }
}

/// The module with the function `name` computing `kernel`.
pub fn lower(kernel: &TirKernel, name: &str) -> Result<Module, LowerError> {
    lower_all(&[(name, kernel)])
}

/// One module with a function per kernel, under the given names.
pub fn lower_all(kernels: &[(&str, &TirKernel)]) -> Result<Module, LowerError> {
    let mut b = Builder::new();
    for (i, (name, kernel)) in kernels.iter().enumerate() {
        check_name(name)?;
        // Tables are named after their function, so a name that is a prefix-table of
        // another would collide; distinct function names are required.
        if kernels[..i].iter().any(|(other, _)| other == name) {
            return Err(LowerError::Name(format!("{name} (used twice)")));
        }
        lower_into(&mut b, kernel, name)?;
    }
    Ok(b.finish())
}

fn lower_into(b: &mut Builder, kernel: &TirKernel, name: &str) -> Result<(), LowerError> {
    match kernel {
        TirKernel::MatVec {
            basis,
            terms,
            precision,
        } => {
            if *precision == Precision::DoubleDouble {
                return Err(LowerError::DoubleDouble);
            }
            if basis.n_qubits > 63 {
                return Err(LowerError::TooManyQubits(basis.n_qubits));
            }
            let dim = basis.dim();
            let index_of: BTreeMap<u64, usize> = basis
                .states
                .iter()
                .enumerate()
                .map(|(i, s)| (*s, i))
                .collect();
            // Per term: the flip mask's table, the sign mask and the signed coefficient.
            let mut flips: Vec<u64> = Vec::new();
            let (mut groups, mut masks, mut coeffs) = (Vec::new(), Vec::new(), Vec::new());
            for term in terms {
                let (mut xmask, mut zmask) = (0u64, 0u64);
                let mut phase = term.phase;
                for (site, axis) in term.word.entries() {
                    match axis {
                        PauliAxis::X => xmask |= 1 << site,
                        PauliAxis::Y => {
                            // Y|b⟩ = i (−1)^b |1−b⟩
                            xmask |= 1 << site;
                            zmask |= 1 << site;
                            phase = phase * Phase::I;
                        }
                        PauliAxis::Z => zmask |= 1 << site,
                    }
                }
                let sign = match phase {
                    Phase::One => 1.0,
                    Phase::MinusOne => -1.0,
                    // An imaginary matrix element: no contribution to a real kernel.
                    _ => continue,
                };
                let group = flips.iter().position(|m| *m == xmask).unwrap_or_else(|| {
                    flips.push(xmask);
                    flips.len() - 1
                });
                groups.push(group as i64);
                masks.push(zmask as i64);
                coeffs.push(sign * term.coeff.to_f64());
            }
            let n_terms = coeffs.len();
            let mut perm: Vec<i64> = Vec::with_capacity(flips.len() * dim);
            for xmask in &flips {
                perm.extend(
                    basis
                        .states
                        .iter()
                        .map(|ket| index_of.get(&(ket ^ xmask)).map_or(-1, |row| *row as i64)),
                );
            }
            let table = |suffix: &str| format!("{name}_{suffix}");
            if dim > 0 && n_terms > 0 {
                b.global_i64(
                    &table("states"),
                    basis.states.iter().map(|s| *s as i64).collect(),
                );
                b.global_i64(&table("perm"), perm);
                b.global_i64(&table("group"), groups);
                b.global_i64(&table("mask"), masks);
                b.global_f64(&table("coeff"), &coeffs);
            }
            let vector = Type::dyn_memref(Type::F64);
            b.func(name, &[vector.clone(), vector], &[], &[], |b, args| {
                let (input, output) = (args[0], args[1]);
                let zero = b.f64(0.0);
                b.for_n(dim as u64, |b, i| b.store(zero, output, i));
                if dim == 0 || n_terms == 0 {
                    return Vec::new();
                }
                let states = b.get_global(&table("states"));
                let perm = b.get_global(&table("perm"));
                let group = b.get_global(&table("group"));
                let mask = b.get_global(&table("mask"));
                let coeff = b.get_global(&table("coeff"));
                let dim_index = b.index(dim as i64);
                let (zero_i, one_i) = (b.i64(0), b.i64(1));
                b.for_n(n_terms as u64, |b, t| {
                    let c = b.load(coeff, t);
                    let minus_c = b.un("arith.negf", c);
                    let m = b.load(mask, t);
                    let g = b.load(group, t);
                    let g = b.cast("arith.index_cast", g, Type::Index);
                    let base = b.bin("arith.muli", g, dim_index);
                    b.for_n(dim as u64, |b, col| {
                        let at = b.bin("arith.addi", base, col);
                        let row = b.load(perm, at);
                        let inside = b.cmpi(CmpI::Sge, row, zero_i);
                        b.if_then(inside, |b| {
                            let row = b.cast("arith.index_cast", row, Type::Index);
                            let ket = b.load(states, col);
                            let under = b.bin("arith.andi", ket, m);
                            let count = b.un("math.ctpop", under);
                            let parity = b.bin("arith.andi", count, one_i);
                            let odd = b.cmpi(CmpI::Eq, parity, one_i);
                            let weight = b.select(odd, minus_c, c);
                            let amplitude = b.load(input, col);
                            let delta = b.bin("arith.mulf", weight, amplitude);
                            let old = b.load(output, row);
                            let new = b.bin("arith.addf", old, delta);
                            b.store(new, output, row);
                        });
                    });
                });
                Vec::new()
            });
        }
        TirKernel::SeriesTable { coeffs, .. } => {
            let n = coeffs.len();
            let table = format!("{name}_coeff");
            if n > 0 {
                b.global_f64(
                    &table,
                    &coeffs.iter().map(|c| c.to_f64()).collect::<Vec<_>>(),
                );
            }
            b.func(name, &[Type::F64], &[Type::F64], &[], |b, args| {
                let x = args[0];
                let cell = b.alloca(Type::F64, 1);
                let first = b.index(0);
                let zero = b.f64(0.0);
                b.store(zero, cell, first);
                if n > 0 {
                    let coeff = b.get_global(&table);
                    let last = b.index(n as i64 - 1);
                    b.for_n(n as u64, |b, i| {
                        let at = b.bin("arith.subi", last, i);
                        let c = b.load(coeff, at);
                        let acc = b.load(cell, first);
                        let scaled = b.bin("arith.mulf", acc, x);
                        let next = b.bin("arith.addf", scaled, c);
                        b.store(next, cell, first);
                    });
                }
                vec![b.load(cell, first)]
            });
        }
        TirKernel::MultiSeriesTable { vars, terms, .. } => {
            let (n_vars, n_terms) = (vars.len(), terms.len());
            let (coeff_table, exp_table) = (format!("{name}_coeff"), format!("{name}_exp"));
            if n_terms > 0 {
                b.global_f64(
                    &coeff_table,
                    &terms.iter().map(|(_, c)| c.to_f64()).collect::<Vec<_>>(),
                );
                if n_vars > 0 {
                    b.global_i64(
                        &exp_table,
                        terms
                            .iter()
                            .flat_map(|(e, _)| e.iter().map(|k| i64::from(*k)))
                            .collect(),
                    );
                }
            }
            b.func(
                name,
                &[Type::dyn_memref(Type::F64)],
                &[Type::F64],
                &[],
                |b, args| {
                    let xs = args[0];
                    // Cell 0 accumulates the sum, cell 1 the monomial of the current term.
                    let cells = b.alloca(Type::F64, 2);
                    let (sum, product) = (b.index(0), b.index(1));
                    let (zero, one) = (b.f64(0.0), b.f64(1.0));
                    b.store(zero, cells, sum);
                    if n_terms > 0 {
                        let coeff = b.get_global(&coeff_table);
                        let exps = (n_vars > 0).then(|| b.get_global(&exp_table));
                        let width = b.index(n_vars as i64);
                        let from = b.index(0);
                        b.for_n(n_terms as u64, |b, t| {
                            b.store(one, cells, product);
                            if let Some(exps) = exps {
                                let row = b.bin("arith.muli", t, width);
                                b.for_n(n_vars as u64, |b, v| {
                                    let at = b.bin("arith.addi", row, v);
                                    let power = b.load(exps, at);
                                    let power = b.cast("arith.index_cast", power, Type::Index);
                                    let x = b.load(xs, v);
                                    b.for_range(from, power, |b, _| {
                                        let p = b.load(cells, product);
                                        let p = b.bin("arith.mulf", p, x);
                                        b.store(p, cells, product);
                                    });
                                });
                            }
                            let c = b.load(coeff, t);
                            let p = b.load(cells, product);
                            let value = b.bin("arith.mulf", c, p);
                            let acc = b.load(cells, sum);
                            let acc = b.bin("arith.addf", acc, value);
                            b.store(acc, cells, sum);
                        });
                    }
                    vec![b.load(cells, sum)]
                },
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use weyl_canonical::PauliWord;
    use weyl_num::Rational;
    use weyl_tir::{PauliTerm, SectorBasis};
    use weyl_types::Err as ErrGrade;

    use super::*;
    use crate::interp::{Buffer, Interpreter, RtValue};
    use crate::parse::parse_module;
    use crate::verify::verify;

    /// The printed module parses back to itself and verifies.
    fn checked(kernel: &TirKernel, name: &str) -> Module {
        let module = lower(kernel, name).unwrap();
        verify(&module).unwrap();
        let text = module.print();
        let reparsed = parse_module(&text).unwrap();
        assert_eq!(reparsed, module);
        assert_eq!(reparsed.print(), text);
        module
    }

    fn word(spec: &[(u32, PauliAxis)]) -> PauliWord {
        PauliWord::from_factors(spec.iter().copied()).1
    }

    fn term(num: i64, den: i64, phase: Phase, spec: &[(u32, PauliAxis)]) -> PauliTerm {
        PauliTerm {
            coeff: Rational::new_i64(num, den).unwrap(),
            phase,
            word: word(spec),
        }
    }

    fn run_matvec(module: &Module, name: &str, input: &[f64]) -> Vec<f64> {
        let mut it = Interpreter::new(module);
        let input_handle = it.add_buffer(Buffer::F64(input.to_vec()));
        let output_handle = it.add_buffer(Buffer::F64(vec![f64::NAN; input.len()]));
        let returned = it
            .call(
                name,
                &[
                    RtValue::MemRef(input_handle),
                    RtValue::MemRef(output_handle),
                ],
            )
            .unwrap();
        assert!(returned.is_empty());
        it.f64_buffer(output_handle).to_vec()
    }

    fn vector(dim: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..dim)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
            })
            .collect()
    }

    #[test]
    fn matvec_agrees_with_the_reference_bit_for_bit() {
        use PauliAxis::{X, Y, Z};
        // A transverse-field Ising chain with a YY coupling and a term with an odd
        // number of Y (imaginary, so it contributes nothing to the real kernel).
        let terms = vec![
            term(-1, 1, Phase::One, &[(0, Z), (1, Z)]),
            term(-1, 1, Phase::One, &[(1, Z), (2, Z)]),
            term(-1, 3, Phase::One, &[(0, X)]),
            term(-1, 3, Phase::One, &[(1, X)]),
            term(2, 7, Phase::MinusOne, &[(2, X)]),
            term(5, 11, Phase::One, &[(0, Y), (2, Y)]),
            term(1, 2, Phase::One, &[(1, Y)]),
            term(3, 5, Phase::I, &[(0, Y), (1, Z)]),
        ];
        let full = TirKernel::MatVec {
            basis: SectorBasis::full(3),
            terms: terms.clone(),
            precision: Precision::F64,
        };
        let module = checked(&full, "h_full");
        for seed in 1..5 {
            let v = vector(8, seed);
            let expected = full.apply_matvec_f64(&v).unwrap();
            let got = run_matvec(&module, "h_full", &v);
            assert_eq!(
                got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
        }
        // A sector: the even-parity states. Terms that leave it are dropped there.
        let even = TirKernel::MatVec {
            basis: SectorBasis {
                n_qubits: 3,
                label: "even".to_string(),
                states: vec![0b000, 0b011, 0b101, 0b110],
            },
            terms,
            precision: Precision::F64,
        };
        let module = checked(&even, "h_even");
        let v = vector(4, 9);
        assert_eq!(
            run_matvec(&module, "h_even", &v),
            even.apply_matvec_f64(&v).unwrap()
        );
        // No terms: the zero operator.
        let empty = TirKernel::MatVec {
            basis: SectorBasis::full(2),
            terms: Vec::new(),
            precision: Precision::F64,
        };
        assert_eq!(
            run_matvec(&checked(&empty, "h_zero"), "h_zero", &[1.0, 2.0, 3.0, 4.0]),
            [0.0; 4]
        );
    }

    #[test]
    fn series_agree_with_the_reference() {
        let series = TirKernel::SeriesTable {
            var: "x".to_string(),
            coeffs: [(-1, 1), (0, 1), (-1, 4), (3, 64), (-7, 512)]
                .iter()
                .map(|(n, d)| Rational::new_i64(*n, *d).unwrap())
                .collect(),
            err: ErrGrade::exact(),
        };
        let module = checked(&series, "e0");
        for x in [0.0, 0.1, -0.37, 1.5] {
            let mut it = Interpreter::new(&module);
            let got = it.call("e0", &[RtValue::F64(x)]).unwrap();
            assert_eq!(got, [RtValue::F64(series.eval_series_f64(x).unwrap())]);
        }
        let empty = TirKernel::SeriesTable {
            var: "x".to_string(),
            coeffs: Vec::new(),
            err: ErrGrade::exact(),
        };
        let module = checked(&empty, "nothing");
        assert_eq!(
            Interpreter::new(&module)
                .call("nothing", &[RtValue::F64(2.0)])
                .unwrap(),
            [RtValue::F64(0.0)]
        );

        let multi = TirKernel::multi_series(
            vec!["x".to_string(), "y".to_string()],
            vec![
                (vec![0, 0], Rational::new_i64(-1, 1).unwrap()),
                (vec![2, 0], Rational::new_i64(-1, 4).unwrap()),
                (vec![1, 3], Rational::new_i64(5, 9).unwrap()),
            ],
            ErrGrade::exact(),
        );
        let TirKernel::MultiSeriesTable { terms, .. } = &multi else {
            panic!()
        };
        let module = checked(&multi, "e_xy");
        let (x, y) = (0.3f64, -1.25f64);
        let mut expected = 0.0;
        for (exps, c) in terms {
            let mut p = 1.0;
            for (value, power) in [x, y].iter().zip(exps) {
                for _ in 0..*power {
                    p *= value;
                }
            }
            expected += c.to_f64() * p;
        }
        let mut it = Interpreter::new(&module);
        let xs = it.add_buffer(Buffer::F64(vec![x, y]));
        assert_eq!(
            it.call("e_xy", &[RtValue::MemRef(xs)]).unwrap(),
            [RtValue::F64(expected)]
        );
    }

    #[test]
    fn what_is_not_lowered_is_refused() {
        let dd = TirKernel::MatVec {
            basis: SectorBasis::full(1),
            terms: Vec::new(),
            precision: Precision::DoubleDouble,
        };
        assert_eq!(lower(&dd, "h"), Err(LowerError::DoubleDouble));
        assert!(matches!(lower(&dd, "2h"), Err(LowerError::Name(_))));
        assert!(matches!(lower(&dd, "h-1"), Err(LowerError::Name(_))));
    }

    #[test]
    fn the_verifier_and_interpreter_reject_broken_modules() {
        let series = TirKernel::SeriesTable {
            var: "x".to_string(),
            coeffs: vec![Rational::new_i64(1, 2).unwrap()],
            err: ErrGrade::exact(),
        };
        let module = lower(&series, "f").unwrap();
        // A type error introduced in the text is caught by the verifier.
        let text = module.print();
        assert!(text.contains("\"arith.mulf\""));
        let broken = text.replacen("\"arith.mulf\"", "\"arith.muli\"", 1);
        let parsed = parse_module(&broken).unwrap();
        assert!(verify(&parsed).is_err());
        // Garbage does not parse, and an unknown function cannot be called.
        assert!(parse_module("%0 = \"arith.constant\"(").is_err());
        assert!(Interpreter::new(&module).call("g", &[]).is_err());
        assert!(Interpreter::new(&module).call("f", &[]).is_err());
    }
}
