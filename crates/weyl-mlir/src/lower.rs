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

use crate::ir::{Attr, Builder, CmpI, Module, Type, ValueId};

#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum MatVecOrder {
    #[default]
    TermsFirst,
    RowsFirst,
}

#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum PermutationStorage {
    #[default]
    Table,
    Compute,
}

/// Loop interchange preserves each output element's term accumulation order.
/// Computing a permutation trades lookup work for the dense permutation table.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct LoweringOptions {
    pub tensor_plan: Option<weyl_tir::tensor::TensorPlan>,
    pub matvec_order: MatVecOrder,
    pub permutation: PermutationStorage,
}

const ROWS_FIRST: &str = "weyl.rows_first";
const COMPUTE_PERM: &str = "weyl.compute_permutation";

impl LoweringOptions {
    fn function_attrs(&self) -> Vec<(&'static str, Attr)> {
        let mut attrs = Vec::new();
        if self.matvec_order == MatVecOrder::RowsFirst {
            attrs.push((ROWS_FIRST, Attr::Unit));
        }
        if self.permutation == PermutationStorage::Compute {
            attrs.push((COMPUTE_PERM, Attr::Unit));
        }
        attrs
    }

    #[cfg(feature = "melior")]
    pub(crate) fn from_function(op: &crate::ir::Op) -> Self {
        Self {
            tensor_plan: None,
            matvec_order: if op.attr(ROWS_FIRST).is_some() {
                MatVecOrder::RowsFirst
            } else {
                MatVecOrder::TermsFirst
            },
            permutation: if op.attr(COMPUTE_PERM).is_some() {
                PermutationStorage::Compute
            } else {
                PermutationStorage::Table
            },
        }
    }
}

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
    #[error("invalid numerical kernel: {0}")]
    Shape(String),
}

/// Symbols with this prefix belong to the generated module, never to a kernel.
const TABLE_PREFIX: &str = "__weyl_tbl_";

/// The global holding table `suffix` of function `name`. The length of `name` is
/// spelled out, so `(name, suffix)` is recovered from the symbol and no two tables
/// share one; the reserved prefix keeps every table apart from every function.
fn table_name(name: &str, suffix: &str) -> String {
    format!("{TABLE_PREFIX}{}_{name}_{suffix}", name.len())
}

fn check_name(name: &str) -> Result<(), LowerError> {
    let ok = !name.is_empty()
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !name.starts_with(|c: char| c.is_ascii_digit())
        && !name.starts_with(TABLE_PREFIX)
        && !name.contains("__");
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
    lower_with_options(kernels, LoweringOptions::default())
}

pub fn lower_with_options(
    kernels: &[(&str, &TirKernel)],
    options: LoweringOptions,
) -> Result<Module, LowerError> {
    lower_each(kernels, &vec![options; kernels.len()])
}
pub fn lower_each(
    kernels: &[(&str, &TirKernel)],
    options: &[LoweringOptions],
) -> Result<Module, LowerError> {
    validate_names(kernels)?;
    if options.len() != kernels.len() {
        return Err(LowerError::Shape("one lowering per kernel required".into()));
    }
    let mut b = Builder::new();
    for ((name, kernel), option) in kernels.iter().zip(options) {
        lower_into(&mut b, kernel, name, option.clone())?;
    }
    Ok(b.finish())
}

pub(crate) fn validate_names(kernels: &[(&str, &TirKernel)]) -> Result<(), LowerError> {
    for (i, (name, _)) in kernels.iter().enumerate() {
        check_name(name)?;
        // Each function's tables live under its own name in a reserved namespace, so
        // distinct function names are all that is required.
        if kernels[..i].iter().any(|(other, _)| other == name) {
            return Err(LowerError::Name(format!("{name} (used twice)")));
        }
    }
    Ok(())
}

fn lower_into(
    b: &mut Builder,
    kernel: &TirKernel,
    name: &str,
    options: LoweringOptions,
) -> Result<(), LowerError> {
    kernel
        .validate_numerical_shape()
        .map_err(LowerError::Shape)?;
    match kernel {
        TirKernel::Tensor(program) => {
            let (planned, schedules) = options
                .tensor_plan
                .unwrap_or_default()
                .resolve(program)
                .map_err(LowerError::Shape)?;
            crate::tensor::lower(b, &planned, name, &schedules)
        }
        TirKernel::AffineMap(map) => {
            let rows = map.rows.len();
            let mut pointers = vec![0i64];
            let mut columns = Vec::new();
            let mut coefficients = Vec::new();
            for row in &map.rows {
                for (column, value) in row {
                    columns.push(*column as i64);
                    coefficients.push(value.to_f64());
                }
                pointers.push(columns.len() as i64);
            }
            let table = |suffix: &str| table_name(name, suffix);
            if rows > 0 {
                b.global_f64(
                    &table("offset"),
                    &map.offset.iter().map(|v| v.to_f64()).collect::<Vec<_>>(),
                );
                if !columns.is_empty() {
                    b.global_i64(&table("rows"), pointers);
                    b.global_i64(&table("columns"), columns.clone());
                    b.global_f64(&table("values"), &coefficients);
                }
            }
            let vector = Type::dyn_memref(Type::F64);
            b.func(name, &[vector.clone(), vector], &[], &[], |b, args| {
                if rows == 0 {
                    return Vec::new();
                }
                let offset = b.get_global(&table("offset"));
                let sparse = (!columns.is_empty()).then(|| {
                    (
                        b.get_global(&table("rows")),
                        b.get_global(&table("columns")),
                        b.get_global(&table("values")),
                    )
                });
                let cell = b.alloca(Type::F64, 1);
                let first = b.index(0);
                b.for_n(rows as u64, |b, row| {
                    let initial = b.load(offset, row);
                    b.store(initial, cell, first);
                    if let Some((pointers, columns, values)) = sparse {
                        let one = b.index(1);
                        let next = b.bin("arith.addi", row, one);
                        let start = b.load(pointers, row);
                        let end = b.load(pointers, next);
                        let start = b.cast("arith.index_cast", start, Type::Index);
                        let end = b.cast("arith.index_cast", end, Type::Index);
                        b.for_range(start, end, |b, entry| {
                            let column = b.load(columns, entry);
                            let column = b.cast("arith.index_cast", column, Type::Index);
                            let x = b.load(args[0], column);
                            let coefficient = b.load(values, entry);
                            let product = b.bin("arith.mulf", coefficient, x);
                            let sum = b.load(cell, first);
                            let sum = b.bin("arith.addf", sum, product);
                            b.store(sum, cell, first);
                        });
                    }
                    let sum = b.load(cell, first);
                    b.store(sum, args[1], row);
                });
                Vec::new()
            });
        }
        TirKernel::MatVec {
            basis,
            terms,
            precision,
        } => {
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
            // Per term: flip mask group, Z/Y sign mask, phase and rational coefficient.
            let mut flips: Vec<u64> = Vec::new();
            let (mut groups, mut masks) = (Vec::new(), Vec::new());
            let (mut coeffs_re, mut coeffs_im) = (Vec::new(), Vec::new());
            let (mut coeffs_hi, mut coeffs_lo) = (Vec::new(), Vec::new());
            let (mut coeffs_im_hi, mut coeffs_im_lo) = (Vec::new(), Vec::new());
            let mut is_complex = false;
            for term in terms {
                if term.coeff.is_zero() {
                    continue;
                }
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
                let c_f64 = term.coeff.to_f64();
                let (re, im) = match phase {
                    Phase::One => (c_f64, 0.0),
                    Phase::MinusOne => (-c_f64, 0.0),
                    Phase::I => {
                        is_complex = true;
                        (0.0, c_f64)
                    }
                    Phase::MinusI => {
                        is_complex = true;
                        (0.0, -c_f64)
                    }
                };
                // Exact magnitude split into a double-double, placed on the real or
                // imaginary axis with the sign of the phase.
                let (hi, lo) = rational_to_dd(&term.coeff, Phase::One);
                let (re_dd, im_dd) = match phase {
                    Phase::One => ((hi, lo), (0.0, 0.0)),
                    Phase::MinusOne => ((-hi, -lo), (0.0, 0.0)),
                    Phase::I => ((0.0, 0.0), (hi, lo)),
                    Phase::MinusI => ((0.0, 0.0), (-hi, -lo)),
                };
                let group = flips.iter().position(|m| *m == xmask).unwrap_or_else(|| {
                    flips.push(xmask);
                    flips.len() - 1
                });
                groups.push(group as i64);
                masks.push(zmask as i64);
                coeffs_re.push(re);
                coeffs_im.push(im);
                coeffs_hi.push(re_dd.0);
                coeffs_lo.push(re_dd.1);
                coeffs_im_hi.push(im_dd.0);
                coeffs_im_lo.push(im_dd.1);
            }
            let n_terms = coeffs_re.len();
            let mut perm: Vec<i64> = Vec::new();
            for xmask in flips
                .iter()
                .filter(|_| options.permutation == PermutationStorage::Table)
            {
                perm.extend(
                    basis
                        .states
                        .iter()
                        .map(|ket| index_of.get(&(ket ^ xmask)).map_or(-1, |row| *row as i64)),
                );
            }
            let table = |suffix: &str| table_name(name, suffix);
            if dim > 0 && n_terms > 0 {
                b.global_i64(
                    &table("states"),
                    basis.states.iter().map(|s| *s as i64).collect(),
                );
                match options.permutation {
                    PermutationStorage::Table => b.global_i64(&table("perm"), perm),
                    PermutationStorage::Compute => {
                        b.global_i64(&table("flips"), flips.iter().map(|v| *v as i64).collect())
                    }
                }
                b.global_i64(&table("group"), groups);
                b.global_i64(&table("mask"), masks);
                if *precision == Precision::DoubleDouble {
                    b.global_f64(&table("coeff_hi"), &coeffs_hi);
                    b.global_f64(&table("coeff_lo"), &coeffs_lo);
                    if is_complex {
                        b.global_f64(&table("coeff_im_hi"), &coeffs_im_hi);
                        b.global_f64(&table("coeff_im_lo"), &coeffs_im_lo);
                    }
                } else if is_complex {
                    b.global_f64(&table("coeff_re"), &coeffs_re);
                    b.global_f64(&table("coeff_im"), &coeffs_im);
                } else {
                    b.global_f64(&table("coeff"), &coeffs_re);
                }
            }
            let vector = Type::dyn_memref(Type::F64);
            let full_basis = (dim as u64 == (1u64 << basis.n_qubits))
                && basis
                    .states
                    .iter()
                    .enumerate()
                    .all(|(i, state)| *state == i as u64);

            let attrs = options.function_attrs();
            if *precision == Precision::DoubleDouble && is_complex {
                // Complex DoubleDouble MatVec:
                // (in_re_hi, in_re_lo, in_im_hi, in_im_lo, out_re_hi, out_re_lo, out_im_hi, out_im_lo).
                b.func(name, &vec![vector; 8], &[], &attrs, |b, args| {
                    let input = [(args[0], args[1]), (args[2], args[3])];
                    let output = [(args[4], args[5]), (args[6], args[7])];
                    let zero = b.f64(0.0);
                    b.for_n(dim as u64, |b, i| {
                        for &(hi, lo) in &output {
                            b.store(zero, hi, i);
                            b.store(zero, lo, i);
                        }
                    });
                    if dim == 0 || n_terms == 0 {
                        return Vec::new();
                    }
                    let states = b.get_global(&table("states"));
                    let perm = (options.permutation == PermutationStorage::Table)
                        .then(|| b.get_global(&table("perm")));
                    let flips = (options.permutation == PermutationStorage::Compute)
                        .then(|| b.get_global(&table("flips")));
                    let group = b.get_global(&table("group"));
                    let mask = b.get_global(&table("mask"));
                    let coeff = [
                        (
                            b.get_global(&table("coeff_hi")),
                            b.get_global(&table("coeff_lo")),
                        ),
                        (
                            b.get_global(&table("coeff_im_hi")),
                            b.get_global(&table("coeff_im_lo")),
                        ),
                    ];
                    let dim_index = b.index(dim as i64);
                    let (zero_i, one_i) = (b.i64(0), b.i64(1));
                    let lookup_cell =
                        (flips.is_some() && !full_basis).then(|| b.alloca(Type::I64, 1));
                    let first = b.index(0);
                    let emit = |b: &mut Builder, t: ValueId, index: ValueId| {
                        let c = coeff.map(|(hi, lo)| (b.load(hi, t), b.load(lo, t)));
                        let m = b.load(mask, t);
                        let g = b.load(group, t);
                        let g = b.cast("arith.index_cast", g, Type::Index);
                        let mapped = emit_mapped_index(
                            b,
                            MappedIndexContext {
                                perm,
                                flips,
                                states,
                                full_basis,
                                lookup_cell,
                                first,
                                dim,
                                dim_index,
                            },
                            g,
                            index,
                        );
                        let inside = b.cmpi(CmpI::Sge, mapped, zero_i);
                        b.if_then(inside, |b| {
                            let mapped = b.cast("arith.index_cast", mapped, Type::Index);
                            let (col, row) = match options.matvec_order {
                                MatVecOrder::TermsFirst => (index, mapped),
                                MatVecOrder::RowsFirst => (mapped, index),
                            };
                            let ket = b.load(states, col);
                            let under = b.bin("arith.andi", ket, m);
                            let count = b.un("math.ctpop", under);
                            let parity = b.bin("arith.andi", count, one_i);
                            let odd = b.cmpi(CmpI::Eq, parity, one_i);
                            let w = c.map(|(hi, lo)| {
                                let neg_hi = b.un("arith.negf", hi);
                                let neg_lo = b.un("arith.negf", lo);
                                (b.select(odd, neg_hi, hi), b.select(odd, neg_lo, lo))
                            });
                            let a = input.map(|(hi, lo)| (b.load(hi, col), b.load(lo, col)));
                            // (w_re + i w_im)(a_re + i a_im), every product and sum in DD.
                            let wr_ar = emit_dd_mul(b, w[0], a[0]);
                            let wi_ai = emit_dd_mul(b, w[1], a[1]);
                            let neg_wi_ai =
                                (b.un("arith.negf", wi_ai.0), b.un("arith.negf", wi_ai.1));
                            let d_re = emit_dd_add(b, wr_ar, neg_wi_ai);
                            let wr_ai = emit_dd_mul(b, w[0], a[1]);
                            let wi_ar = emit_dd_mul(b, w[1], a[0]);
                            let d_im = emit_dd_add(b, wr_ai, wi_ar);
                            for (&(hi, lo), d) in output.iter().zip([d_re, d_im]) {
                                let old = (b.load(hi, row), b.load(lo, row));
                                let (new_hi, new_lo) = emit_dd_add(b, old, d);
                                b.store(new_hi, hi, row);
                                b.store(new_lo, lo, row);
                            }
                        });
                    };
                    match options.matvec_order {
                        MatVecOrder::TermsFirst => b.for_n(n_terms as u64, |b, t| {
                            b.for_n(dim as u64, |b, col| emit(b, t, col))
                        }),
                        MatVecOrder::RowsFirst => b.for_n(dim as u64, |b, row| {
                            b.for_n(n_terms as u64, |b, t| emit(b, t, row))
                        }),
                    }
                    Vec::new()
                });
            } else if *precision == Precision::DoubleDouble {
                // DoubleDouble MatVec: (in_hi, in_lo, out_hi, out_lo) using Knuth TwoSum + Dekker TwoProd.
                b.func(
                    name,
                    &[vector.clone(), vector.clone(), vector.clone(), vector],
                    &[],
                    &attrs,
                    |b, args| {
                        let (in_hi, in_lo, out_hi, out_lo) = (args[0], args[1], args[2], args[3]);
                        let zero = b.f64(0.0);
                        b.for_n(dim as u64, |b, i| {
                            b.store(zero, out_hi, i);
                            b.store(zero, out_lo, i);
                        });
                        if dim == 0 || n_terms == 0 {
                            return Vec::new();
                        }
                        let states = b.get_global(&table("states"));
                        let perm = (options.permutation == PermutationStorage::Table)
                            .then(|| b.get_global(&table("perm")));
                        let flips = (options.permutation == PermutationStorage::Compute)
                            .then(|| b.get_global(&table("flips")));
                        let group = b.get_global(&table("group"));
                        let mask = b.get_global(&table("mask"));
                        let coeff_hi = b.get_global(&table("coeff_hi"));
                        let coeff_lo = b.get_global(&table("coeff_lo"));
                        let dim_index = b.index(dim as i64);
                        let (zero_i, one_i) = (b.i64(0), b.i64(1));
                        let lookup_cell =
                            (flips.is_some() && !full_basis).then(|| b.alloca(Type::I64, 1));
                        let first = b.index(0);
                        let emit = |b: &mut Builder, t: ValueId, index: ValueId| {
                            let c_hi = b.load(coeff_hi, t);
                            let c_lo = b.load(coeff_lo, t);
                            let neg_c_hi = b.un("arith.negf", c_hi);
                            let neg_c_lo = b.un("arith.negf", c_lo);
                            let m = b.load(mask, t);
                            let g = b.load(group, t);
                            let g = b.cast("arith.index_cast", g, Type::Index);
                            let mapped = emit_mapped_index(
                                b,
                                MappedIndexContext {
                                    perm,
                                    flips,
                                    states,
                                    full_basis,
                                    lookup_cell,
                                    first,
                                    dim,
                                    dim_index,
                                },
                                g,
                                index,
                            );
                            let inside = b.cmpi(CmpI::Sge, mapped, zero_i);
                            b.if_then(inside, |b| {
                                let mapped = b.cast("arith.index_cast", mapped, Type::Index);
                                let (col, row) = match options.matvec_order {
                                    MatVecOrder::TermsFirst => (index, mapped),
                                    MatVecOrder::RowsFirst => (mapped, index),
                                };
                                let ket = b.load(states, col);
                                let under = b.bin("arith.andi", ket, m);
                                let count = b.un("math.ctpop", under);
                                let parity = b.bin("arith.andi", count, one_i);
                                let odd = b.cmpi(CmpI::Eq, parity, one_i);
                                let w_hi = b.select(odd, neg_c_hi, c_hi);
                                let w_lo = b.select(odd, neg_c_lo, c_lo);
                                let a_hi = b.load(in_hi, col);
                                let a_lo = b.load(in_lo, col);
                                let (d_hi, d_lo) = emit_dd_mul(b, (w_hi, w_lo), (a_hi, a_lo));
                                let old_hi = b.load(out_hi, row);
                                let old_lo = b.load(out_lo, row);
                                let (new_hi, new_lo) =
                                    emit_dd_add(b, (old_hi, old_lo), (d_hi, d_lo));
                                b.store(new_hi, out_hi, row);
                                b.store(new_lo, out_lo, row);
                            });
                        };
                        match options.matvec_order {
                            MatVecOrder::TermsFirst => b.for_n(n_terms as u64, |b, t| {
                                b.for_n(dim as u64, |b, col| emit(b, t, col))
                            }),
                            MatVecOrder::RowsFirst => b.for_n(dim as u64, |b, row| {
                                b.for_n(n_terms as u64, |b, t| emit(b, t, row))
                            }),
                        }
                        Vec::new()
                    },
                );
            } else if is_complex {
                // Complex F64 MatVec: (in_re, in_im, out_re, out_im).
                b.func(
                    name,
                    &[vector.clone(), vector.clone(), vector.clone(), vector],
                    &[],
                    &attrs,
                    |b, args| {
                        let (in_re, in_im, out_re, out_im) = (args[0], args[1], args[2], args[3]);
                        let zero = b.f64(0.0);
                        b.for_n(dim as u64, |b, i| {
                            b.store(zero, out_re, i);
                            b.store(zero, out_im, i);
                        });
                        if dim == 0 || n_terms == 0 {
                            return Vec::new();
                        }
                        let states = b.get_global(&table("states"));
                        let perm = (options.permutation == PermutationStorage::Table)
                            .then(|| b.get_global(&table("perm")));
                        let flips = (options.permutation == PermutationStorage::Compute)
                            .then(|| b.get_global(&table("flips")));
                        let group = b.get_global(&table("group"));
                        let mask = b.get_global(&table("mask"));
                        let coeff_re = b.get_global(&table("coeff_re"));
                        let coeff_im = b.get_global(&table("coeff_im"));
                        let dim_index = b.index(dim as i64);
                        let (zero_i, one_i) = (b.i64(0), b.i64(1));
                        let lookup_cell =
                            (flips.is_some() && !full_basis).then(|| b.alloca(Type::I64, 1));
                        let first = b.index(0);
                        let emit = |b: &mut Builder, t: ValueId, index: ValueId| {
                            let c_re = b.load(coeff_re, t);
                            let c_im = b.load(coeff_im, t);
                            let neg_c_re = b.un("arith.negf", c_re);
                            let neg_c_im = b.un("arith.negf", c_im);
                            let m = b.load(mask, t);
                            let g = b.load(group, t);
                            let g = b.cast("arith.index_cast", g, Type::Index);
                            let mapped = emit_mapped_index(
                                b,
                                MappedIndexContext {
                                    perm,
                                    flips,
                                    states,
                                    full_basis,
                                    lookup_cell,
                                    first,
                                    dim,
                                    dim_index,
                                },
                                g,
                                index,
                            );
                            let inside = b.cmpi(CmpI::Sge, mapped, zero_i);
                            b.if_then(inside, |b| {
                                let mapped = b.cast("arith.index_cast", mapped, Type::Index);
                                let (col, row) = match options.matvec_order {
                                    MatVecOrder::TermsFirst => (index, mapped),
                                    MatVecOrder::RowsFirst => (mapped, index),
                                };
                                let ket = b.load(states, col);
                                let under = b.bin("arith.andi", ket, m);
                                let count = b.un("math.ctpop", under);
                                let parity = b.bin("arith.andi", count, one_i);
                                let odd = b.cmpi(CmpI::Eq, parity, one_i);
                                let w_re = b.select(odd, neg_c_re, c_re);
                                let w_im = b.select(odd, neg_c_im, c_im);
                                let a_re = b.load(in_re, col);
                                let a_im = b.load(in_im, col);
                                // (w_re + i w_im) * (a_re + i a_im)
                                let wr_ar = b.bin("arith.mulf", w_re, a_re);
                                let wi_ai = b.bin("arith.mulf", w_im, a_im);
                                let d_re = b.bin("arith.subf", wr_ar, wi_ai);
                                let wr_ai = b.bin("arith.mulf", w_re, a_im);
                                let wi_ar = b.bin("arith.mulf", w_im, a_re);
                                let d_im = b.bin("arith.addf", wr_ai, wi_ar);
                                let old_re = b.load(out_re, row);
                                let old_im = b.load(out_im, row);
                                let new_re = b.bin("arith.addf", old_re, d_re);
                                let new_im = b.bin("arith.addf", old_im, d_im);
                                b.store(new_re, out_re, row);
                                b.store(new_im, out_im, row);
                            });
                        };
                        match options.matvec_order {
                            MatVecOrder::TermsFirst => b.for_n(n_terms as u64, |b, t| {
                                b.for_n(dim as u64, |b, col| emit(b, t, col))
                            }),
                            MatVecOrder::RowsFirst => b.for_n(dim as u64, |b, row| {
                                b.for_n(n_terms as u64, |b, t| emit(b, t, row))
                            }),
                        }
                        Vec::new()
                    },
                );
            } else {
                // Real F64 MatVec: (input, output).
                b.func(name, &[vector.clone(), vector], &[], &attrs, |b, args| {
                    let (input, output) = (args[0], args[1]);
                    let zero = b.f64(0.0);
                    b.for_n(dim as u64, |b, i| b.store(zero, output, i));
                    if dim == 0 || n_terms == 0 {
                        return Vec::new();
                    }
                    let states = b.get_global(&table("states"));
                    let perm = (options.permutation == PermutationStorage::Table)
                        .then(|| b.get_global(&table("perm")));
                    let flips = (options.permutation == PermutationStorage::Compute)
                        .then(|| b.get_global(&table("flips")));
                    let group = b.get_global(&table("group"));
                    let mask = b.get_global(&table("mask"));
                    let coeff = b.get_global(&table("coeff"));
                    let dim_index = b.index(dim as i64);
                    let (zero_i, one_i) = (b.i64(0), b.i64(1));
                    let lookup_cell =
                        (flips.is_some() && !full_basis).then(|| b.alloca(Type::I64, 1));
                    let first = b.index(0);
                    let emit = |b: &mut Builder, t: ValueId, index: ValueId| {
                        let c = b.load(coeff, t);
                        let minus_c = b.un("arith.negf", c);
                        let m = b.load(mask, t);
                        let g = b.load(group, t);
                        let g = b.cast("arith.index_cast", g, Type::Index);
                        let mapped = emit_mapped_index(
                            b,
                            MappedIndexContext {
                                perm,
                                flips,
                                states,
                                full_basis,
                                lookup_cell,
                                first,
                                dim,
                                dim_index,
                            },
                            g,
                            index,
                        );
                        let inside = b.cmpi(CmpI::Sge, mapped, zero_i);
                        b.if_then(inside, |b| {
                            let mapped = b.cast("arith.index_cast", mapped, Type::Index);
                            let (col, row) = match options.matvec_order {
                                MatVecOrder::TermsFirst => (index, mapped),
                                MatVecOrder::RowsFirst => (mapped, index),
                            };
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
                    };
                    match options.matvec_order {
                        MatVecOrder::TermsFirst => b.for_n(n_terms as u64, |b, t| {
                            b.for_n(dim as u64, |b, col| emit(b, t, col))
                        }),
                        MatVecOrder::RowsFirst => b.for_n(dim as u64, |b, row| {
                            b.for_n(n_terms as u64, |b, t| emit(b, t, row))
                        }),
                    }
                    Vec::new()
                });
            }
        }
        TirKernel::SeriesTable { coeffs, .. } => {
            let n = coeffs.len();
            let table = table_name(name, "coeff");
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
        TirKernel::MultiSeriesTable { vars, terms, .. }
        | TirKernel::OperatorSeries { vars, terms, .. } => {
            let (n_vars, n_terms) = (vars.len(), terms.len());
            let (coeff_table, exp_table) = (table_name(name, "coeff"), table_name(name, "exp"));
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

struct MappedIndexContext {
    perm: Option<ValueId>,
    flips: Option<ValueId>,
    states: ValueId,
    full_basis: bool,
    lookup_cell: Option<ValueId>,
    first: ValueId,
    dim: usize,
    dim_index: ValueId,
}

fn emit_mapped_index(
    b: &mut Builder,
    cx: MappedIndexContext,
    g: ValueId,
    index: ValueId,
) -> ValueId {
    if let Some(perm) = cx.perm {
        let base = b.bin("arith.muli", g, cx.dim_index);
        let at = b.bin("arith.addi", base, index);
        b.load(perm, at)
    } else {
        let flip = b.load(cx.flips.expect("computed permutation"), g);
        let state = b.load(cx.states, index);
        let target = b.bin("arith.xori", state, flip);
        if cx.full_basis {
            target
        } else {
            let cell = cx.lookup_cell.expect("sector lookup cell");
            let missing = b.i64(-1);
            b.store(missing, cell, cx.first);
            b.for_n(cx.dim as u64, |b, candidate| {
                let state = b.load(cx.states, candidate);
                let same = b.cmpi(CmpI::Eq, state, target);
                b.if_then(same, |b| {
                    let found = b.cast("arith.index_cast", candidate, Type::I64);
                    b.store(found, cell, cx.first);
                });
            });
            b.load(cell, cx.first)
        }
    }
}

/// Knuth TwoSum: exact `(s, e)` with `s + e = a + b`.
fn emit_two_sum(b: &mut Builder, a: ValueId, rhs: ValueId) -> (ValueId, ValueId) {
    let s = b.bin("arith.addf", a, rhs);
    let bb = b.bin("arith.subf", s, a);
    let s_minus_bb = b.bin("arith.subf", s, bb);
    let err_a = b.bin("arith.subf", a, s_minus_bb);
    let err_b = b.bin("arith.subf", rhs, bb);
    let e = b.bin("arith.addf", err_a, err_b);
    (s, e)
}

/// Double-double addition: `(a_hi, a_lo) + (b_hi, b_lo)`.
fn emit_dd_add(
    b: &mut Builder,
    (a_hi, a_lo): (ValueId, ValueId),
    (b_hi, b_lo): (ValueId, ValueId),
) -> (ValueId, ValueId) {
    let (s, e) = emit_two_sum(b, a_hi, b_hi);
    let (t, f) = emit_two_sum(b, a_lo, b_lo);
    let c = b.bin("arith.addf", e, t);
    let (v_hi, v_lo) = emit_two_sum(b, s, c);
    let w = b.bin("arith.addf", f, v_lo);
    emit_two_sum(b, v_hi, w)
}

/// Exact FMA TwoProd: `(p, err)` with `p + err = a * b`, avoiding Dekker splitter overflow.
fn emit_two_prod_dekker(b: &mut Builder, a: ValueId, rhs: ValueId) -> (ValueId, ValueId) {
    let p = b.bin("arith.mulf", a, rhs);
    let neg_p = b.un("arith.negf", p);
    let err = b.value("math.fma", &[a, rhs, neg_p], Type::F64, &[]);
    (p, err)
}

/// Double-double multiplication: `(a_hi, a_lo) * (b_hi, b_lo)`.
fn emit_dd_mul(
    b: &mut Builder,
    (a_hi, a_lo): (ValueId, ValueId),
    (b_hi, b_lo): (ValueId, ValueId),
) -> (ValueId, ValueId) {
    let (p, e) = emit_two_prod_dekker(b, a_hi, b_hi);
    let ah_bl = b.bin("arith.mulf", a_hi, b_lo);
    let al_bh = b.bin("arith.mulf", a_lo, b_hi);
    let cross = b.bin("arith.addf", ah_bl, al_bh);
    let e2 = b.bin("arith.addf", e, cross);
    emit_two_sum(b, p, e2)
}

/// Split an exact rational coefficient into a double-double `(hi, lo)` pair.
fn rational_to_dd(r: &weyl_num::Rational, phase: Phase) -> (f64, f64) {
    let sign = match phase {
        Phase::MinusOne => -1.0,
        _ => 1.0,
    };
    let hi = r.to_f64();
    // Compute exact remainder `r - hi` in rational arithmetic to capture bits 54..106.
    let lo = if let Some(hi_rat) = f64_to_exact_rational(hi) {
        (r.clone() - hi_rat).to_f64()
    } else {
        0.0
    };
    (sign * hi, sign * lo)
}

fn f64_to_exact_rational(x: f64) -> Option<weyl_num::Rational> {
    if !x.is_finite() {
        return None;
    }
    if x == 0.0 {
        return Some(weyl_num::Rational::zero());
    }
    let bits = x.to_bits();
    let sign = if (bits >> 63) != 0 { -1i64 } else { 1i64 };
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mant, exp) = if exp_bits == 0 {
        (frac as i64, 1 - 1023 - 52)
    } else {
        ((frac | (1u64 << 52)) as i64, exp_bits - 1023 - 52)
    };
    let signed_mant = weyl_num::Rational::from_i64(sign * mant);
    if exp >= 0 {
        let shift = num_bigint::BigInt::from(1u8) << (exp as usize);
        Some(signed_mant * weyl_num::Rational::new(shift, num_bigint::BigInt::from(1u8)).ok()?)
    } else {
        let denom = num_bigint::BigInt::from(1u8) << ((-exp) as usize);
        Some(signed_mant * weyl_num::Rational::new(num_bigint::BigInt::from(1u8), denom).ok()?)
    }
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
        // A transverse-field Ising chain with real YY and iYZ contributions.
        let terms = vec![
            term(-1, 1, Phase::One, &[(0, Z), (1, Z)]),
            term(-1, 1, Phase::One, &[(1, Z), (2, Z)]),
            term(-1, 3, Phase::One, &[(0, X)]),
            term(-1, 3, Phase::One, &[(1, X)]),
            term(2, 7, Phase::MinusOne, &[(2, X)]),
            term(5, 11, Phase::One, &[(0, Y), (2, Y)]),
            term(3, 5, Phase::I, &[(0, Y), (1, Z)]),
        ];
        let full = TirKernel::MatVec {
            basis: SectorBasis::full(3),
            terms: terms.clone(),
            precision: Precision::F64,
        };
        let imaginary = TirKernel::MatVec {
            basis: SectorBasis::full(3),
            terms: vec![term(1, 2, Phase::One, &[(1, Y)])],
            precision: Precision::F64,
        };
        let _ = checked(&imaginary, "imaginary");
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
                states: vec![0b110, 0b000, 0b101, 0b011],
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
        let computed = lower_with_options(
            &[("h_even", &even)],
            LoweringOptions {
                tensor_plan: None,
                matvec_order: MatVecOrder::RowsFirst,
                permutation: PermutationStorage::Compute,
            },
        )
        .unwrap();
        crate::verify::verify(&computed).unwrap();
        assert!(computed.global("h_even_perm").is_none());
        assert_eq!(
            run_matvec(&computed, "h_even", &v),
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
        assert!(lower(&dd, "h").is_ok());
        assert!(matches!(lower(&dd, "2h"), Err(LowerError::Name(_))));
        assert!(matches!(lower(&dd, "h-1"), Err(LowerError::Name(_))));
    }

    #[test]
    fn complex_and_double_double_matvec_lower_and_execute() {
        use weyl_canonical::{PauliAxis, PauliWord};
        use weyl_tir::PauliTerm;

        // 1. Complex MatVec: H = σ^y on 1 qubit ([[0, -i], [i, 0]]).
        let complex_kernel = TirKernel::MatVec {
            basis: SectorBasis::full(1),
            terms: vec![PauliTerm {
                coeff: Rational::from_i64(1),
                phase: Phase::One,
                word: PauliWord::single(0, PauliAxis::Y),
            }],
            precision: Precision::F64,
        };
        let cmod = checked(&complex_kernel, "h_y");
        let mut it = Interpreter::new(&cmod);
        // Apply Y to |0⟩ = (1 + 0i, 0 + 0i) -> i|1⟩ = (0 + 0i, 0 + 1i).
        let in_re = it.add_buffer(Buffer::F64(vec![1.0, 0.0]));
        let in_im = it.add_buffer(Buffer::F64(vec![0.0, 0.0]));
        let out_re = it.add_buffer(Buffer::F64(vec![0.0, 0.0]));
        let out_im = it.add_buffer(Buffer::F64(vec![0.0, 0.0]));
        it.call(
            "h_y",
            &[
                RtValue::MemRef(in_re),
                RtValue::MemRef(in_im),
                RtValue::MemRef(out_re),
                RtValue::MemRef(out_im),
            ],
        )
        .unwrap();
        assert_eq!(it.f64_buffer(out_re), &[0.0, 0.0]);
        assert_eq!(it.f64_buffer(out_im), &[0.0, 1.0]);

        // 2. DoubleDouble MatVec: H = (1/3) Z + 10^16 I - 10^16 I preserves 1/3 with >100-bit precision.
        let dd_kernel = TirKernel::MatVec {
            basis: SectorBasis::full(1),
            terms: vec![
                PauliTerm {
                    coeff: Rational::from_i64(1_000_000_000_000_000),
                    phase: Phase::One,
                    word: PauliWord::identity(),
                },
                PauliTerm {
                    coeff: Rational::new_i64(1, 3).unwrap(),
                    phase: Phase::One,
                    word: PauliWord::single(0, PauliAxis::Z),
                },
                PauliTerm {
                    coeff: Rational::from_i64(-1_000_000_000_000_000),
                    phase: Phase::One,
                    word: PauliWord::identity(),
                },
            ],
            precision: Precision::DoubleDouble,
        };
        let ddmod = checked(&dd_kernel, "h_dd");
        let mut it = Interpreter::new(&ddmod);
        let in_hi = it.add_buffer(Buffer::F64(vec![1.0, 1.0]));
        let in_lo = it.add_buffer(Buffer::F64(vec![0.0, 0.0]));
        let out_hi = it.add_buffer(Buffer::F64(vec![0.0, 0.0]));
        let out_lo = it.add_buffer(Buffer::F64(vec![0.0, 0.0]));
        it.call(
            "h_dd",
            &[
                RtValue::MemRef(in_hi),
                RtValue::MemRef(in_lo),
                RtValue::MemRef(out_hi),
                RtValue::MemRef(out_lo),
            ],
        )
        .unwrap();
        // Plain f64 would lose ~15 digits of 1/3 when adding +1e15 then -1e15;
        // DoubleDouble retains full accuracy!
        let v0 = it.f64_buffer(out_hi)[0] + it.f64_buffer(out_lo)[0];
        let v1 = it.f64_buffer(out_hi)[1] + it.f64_buffer(out_lo)[1];
        assert!((v0 - 1.0 / 3.0).abs() < 1e-15, "v0 = {v0}");
        assert!((v1 + 1.0 / 3.0).abs() < 1e-15, "v1 = {v1}");

        // 3. Complex DoubleDouble MatVec: H = (1/3) Y + 2^20 I − 2^20 I on
        // a = (1, i): Y a = (1, i), so H a = (1/3, i/3). The partial sum 2^20 + 1/3
        // keeps 1/3 to 2^-86 in double-double; plain f64 would keep only 2^-33.
        let complex_dd = TirKernel::MatVec {
            basis: SectorBasis::full(1),
            terms: vec![
                PauliTerm {
                    coeff: Rational::from_i64(1 << 20),
                    phase: Phase::One,
                    word: PauliWord::identity(),
                },
                PauliTerm {
                    coeff: Rational::new_i64(1, 3).unwrap(),
                    phase: Phase::One,
                    word: PauliWord::single(0, PauliAxis::Y),
                },
                PauliTerm {
                    coeff: Rational::from_i64(1 << 20),
                    phase: Phase::MinusOne,
                    word: PauliWord::identity(),
                },
            ],
            precision: Precision::DoubleDouble,
        };
        let module = checked(&complex_dd, "h_cdd");
        let mut it = Interpreter::new(&module);
        let planes = [
            vec![1.0, 0.0],
            vec![0.0, 0.0],
            vec![0.0, 1.0],
            vec![0.0, 0.0],
        ];
        let mut args: Vec<RtValue> = planes
            .into_iter()
            .map(|p| RtValue::MemRef(it.add_buffer(Buffer::F64(p))))
            .collect();
        let outputs: Vec<_> = (0..4)
            .map(|_| it.add_buffer(Buffer::F64(vec![f64::NAN; 2])))
            .collect();
        args.extend(outputs.iter().map(|o| RtValue::MemRef(*o)));
        it.call("h_cdd", &args).unwrap();
        let third = weyl_num::dd::Dd::from_rational(&Rational::new_i64(1, 3).unwrap());
        let value = |plane: usize, i: usize| {
            (
                it.f64_buffer(outputs[2 * plane])[i],
                it.f64_buffer(outputs[2 * plane + 1])[i],
            )
        };
        for (plane, i) in [(0, 0), (1, 1)] {
            let (hi, lo) = value(plane, i);
            assert_eq!(hi, third.hi, "plane {plane} row {i}");
            assert!(
                (lo - third.lo).abs() < 1e-25,
                "plane {plane} row {i}: lo {lo}"
            );
        }
        for (plane, i) in [(0, 1), (1, 0)] {
            let (hi, lo) = value(plane, i);
            assert_eq!(hi + lo, 0.0, "plane {plane} row {i}");
        }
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

    /// Intermediates of a staged contraction live in the caller's scratch buffer, so
    /// the lowered function allocates nothing and agrees with the reference.
    #[test]
    fn tensor_intermediates_use_caller_scratch_without_allocation() {
        let program = weyl_tir::tensor::MpoApply {
            left_bond: 2,
            right_bond: 3,
            physical: 2,
            mpo_left: 2,
            mpo_right: 3,
        }
        .program()
        .unwrap();
        assert!(program.steps.len() > 2);
        let scratch_len = program.scratch_len().unwrap();
        assert!(scratch_len > 0);
        let module = checked(&TirKernel::Tensor(program.clone()), "t");
        fn allocates(ops: &[crate::ir::Op]) -> bool {
            ops.iter().any(|op| {
                matches!(op.name.as_str(), "memref.alloc" | "memref.dealloc")
                    || op.regions.iter().any(|r| allocates(&r.ops))
            })
        }
        assert!(!allocates(&module.ops));
        let input = vector(program.input_len().unwrap(), 7);
        let mut it = Interpreter::new(&module);
        let i = it.add_buffer(Buffer::F64(input.clone()));
        let o = it.add_buffer(Buffer::F64(vec![f64::NAN; program.output_len().unwrap()]));
        let s = it.add_buffer(Buffer::F64(vec![f64::NAN; scratch_len]));
        it.call(
            "t",
            &[RtValue::MemRef(i), RtValue::MemRef(o), RtValue::MemRef(s)],
        )
        .unwrap();
        assert_eq!(it.f64_buffer(o), program.evaluate(&input).unwrap());
    }

    /// Tables of one kernel never collide with another kernel or its tables, even
    /// when a name is another's name plus a table suffix.
    #[test]
    fn table_globals_never_collide_with_kernel_names() {
        let series = |c: i64| TirKernel::SeriesTable {
            var: "x".to_string(),
            coeffs: vec![Rational::new_i64(c, 1).unwrap()],
            err: ErrGrade::exact(),
        };
        let (a, b) = (series(1), series(2));
        let module = lower_all(&[("k", &a), ("k_coeff", &b)]).unwrap();
        verify(&module).unwrap();
        let names: Vec<_> = module
            .ops
            .iter()
            .filter_map(|op| op.str_attr("sym_name"))
            .collect();
        let unique: std::collections::BTreeSet<_> = names.iter().collect();
        assert_eq!(unique.len(), names.len(), "{names:?}");
        assert!(lower(&a, "__weyl_tbl_1_k_coeff").is_err());
    }
}
