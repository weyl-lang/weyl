//! Cranelift JIT backend for TIR `MatVec` kernels (`weyl-jit-clif`).
//!
//! A [`TirKernel::MatVec`] over the full computational basis of `n` qubits is a sum of
//! Pauli words with real coefficients. Row `b` of its action is
//!
//! ```text
//! out[b] = Σ_t  c_t · s_t(b ⊕ f_t) · in[b ⊕ f_t]
//! ```
//!
//! where `f_t` is the word's flip mask (its `X` and `Y` sites) and `s_t(k) = ±1` is its
//! phase on the ket `k`: the word's own phase, a factor `i` per `Y`, and a sign for every
//! `Y` or `Z` site set in `k`. The generated function is that loop with every mask and
//! coefficient a constant: one load, one population count and one multiply-add per term.
//!
//! Terms are added in the kernel's order with plain IEEE operations, so the compiled
//! kernel returns bit for bit what the reference interpreter
//! ([`TirKernel::apply_matvec_f64`]) returns, on any number of threads. In double-double
//! precision the generated arithmetic is the sum and product of [`weyl_num::dd::Dd`].

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlags, Value, types};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module, default_libcall_names};
use thiserror::Error;
use weyl_canonical::{PauliAxis, Phase};
use weyl_num::dd::Dd;
use weyl_tir::{Precision, TirKernel};

#[derive(Debug, Error)]
pub enum JitError {
    #[error("kernel variant is not JIT-compilable")]
    UnsupportedKernel,
    #[error("the kernel's basis is a sector of the {0}-qubit space; only full bases are compiled")]
    SectorBasis(u32),
    #[error("{0} qubits exceed the 62 a compiled index holds")]
    TooManyQubits(u32),
    #[error("a real-valued kernel cannot compile a matrix with imaginary terms")]
    Complex,
    #[error("invalid TIR kernel: {0}")]
    InvalidKernel(String),
    #[error("Cranelift: {0}")]
    Codegen(String),
}

/// One Pauli word as the generated loop sees it.
#[derive(Debug, Clone, PartialEq)]
struct Term {
    coeff: Dd,
    flip: i64,
    sign_mask: i64,
}

/// A `MatVec` kernel compiled to native code (supports both full and sector-reduced bases).
pub struct CompiledMatVec {
    basis_dim: usize,
    precision: Precision,
    /// Words that contribute (those with a real phase and a nonzero coefficient).
    n_terms: usize,
    /// Backing tables for sector-reduced bases (`states` and per-term `perm`); empty for full basis.
    states: Vec<i64>,
    perm: Vec<i64>,
    /// `fn(input, output, states, perm, start, end)`: rows `start..end`.
    entry: unsafe extern "C" fn(*const f64, *mut f64, *const i64, *const i64, i64, i64),
    /// Owns the executable memory `entry` points into.
    module: Option<JITModule>,
}

impl std::fmt::Debug for CompiledMatVec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledMatVec")
            .field("basis_dim", &self.basis_dim)
            .field("precision", &self.precision)
            .field("n_terms", &self.n_terms)
            .finish_non_exhaustive()
    }
}

// The generated function reads its input, writes disjoint rows of its output, and
// touches no other state, so calls on different row ranges may run concurrently.
unsafe impl Send for CompiledMatVec {}
unsafe impl Sync for CompiledMatVec {}

impl Drop for CompiledMatVec {
    fn drop(&mut self) {
        if let Some(module) = self.module.take() {
            // SAFETY: `entry` is the only pointer into the module's code and dies with
            // `self`; no call can be in flight while `self` is being dropped.
            unsafe { module.free_memory() };
        }
    }
}

/// Rows per unit of parallel work.
const ROWS_PER_TASK: usize = 1 << 14;

impl CompiledMatVec {
    /// Basis dimension fixed when this kernel was compiled.
    pub fn basis_dim(&self) -> usize {
        self.basis_dim
    }

    /// Floating-point precision fixed when this kernel was compiled.
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// Number of contributing Pauli terms compiled into this kernel.
    pub fn n_terms(&self) -> usize {
        self.n_terms
    }

    /// Run the kernel over all rows, in parallel when the basis is large.
    fn run(&self, input: *const f64, output: *mut f64) {
        let dim = self.basis_dim;
        let workers = if dim < 1 << 17 {
            1
        } else {
            std::thread::available_parallelism()
                .map_or(1, |w| w.get())
                .min(dim.div_ceil(ROWS_PER_TASK))
        };
        let states_ptr = self.states.as_ptr();
        let perm_ptr = self.perm.as_ptr();
        if workers <= 1 {
            // SAFETY: the callers below guarantee `input` and `output` hold `dim`
            // elements of this kernel's precision and do not overlap.
            unsafe { (self.entry)(input, output, states_ptr, perm_ptr, 0, dim as i64) };
            return;
        }
        let piece = dim.div_ceil(workers);
        let (input, output, states_p, perm_p) = (
            input as usize,
            output as usize,
            states_ptr as usize,
            perm_ptr as usize,
        );
        std::thread::scope(|scope| {
            for w in 0..workers {
                let (start, end) = (w * piece, ((w + 1) * piece).min(dim));
                let entry = self.entry;
                scope.spawn(move || {
                    // SAFETY: as above; the row ranges of the workers are disjoint.
                    unsafe {
                        entry(
                            input as *const f64,
                            output as *mut f64,
                            states_p as *const i64,
                            perm_p as *const i64,
                            start as i64,
                            end as i64,
                        )
                    };
                });
            }
        });
    }

    /// `output = H · input` for a kernel compiled at `f64` precision.
    ///
    /// # Panics
    /// If the kernel is not `f64` or a slice does not have the basis dimension.
    pub fn apply_f64(&self, input: &[f64], output: &mut [f64]) {
        assert_eq!(self.precision, Precision::F64, "kernel precision");
        assert_eq!(input.len(), self.basis_dim, "input length");
        assert_eq!(output.len(), self.basis_dim, "output length");
        self.run(input.as_ptr(), output.as_mut_ptr());
    }

    /// `output = H · input` for a kernel compiled at double-double precision.
    ///
    /// # Panics
    /// If the kernel is not double-double or a slice does not have the basis dimension.
    pub fn apply_dd(&self, input: &[Dd], output: &mut [Dd]) {
        assert_eq!(self.precision, Precision::DoubleDouble, "kernel precision");
        assert_eq!(input.len(), self.basis_dim, "input length");
        assert_eq!(output.len(), self.basis_dim, "output length");
        // `Dd` is `repr(C)` with fields `hi`, `lo`: a slice of them is a slice of pairs.
        self.run(input.as_ptr().cast(), output.as_mut_ptr().cast());
    }
}

/// Basis metadata extracted from a [`TirKernel::MatVec`].
struct LoweredBasis {
    dim: usize,
    full: bool,
    states: Vec<i64>,
    perm: Vec<i64>,
}

/// The contributing words of a kernel as flip mask, sign mask and signed coefficient.
fn lower_terms(kernel: &TirKernel) -> Result<(LoweredBasis, Precision, Vec<Term>), JitError> {
    kernel
        .validate_numerical_shape()
        .map_err(JitError::InvalidKernel)?;
    let TirKernel::MatVec {
        basis,
        terms,
        precision,
    } = kernel
    else {
        return Err(JitError::UnsupportedKernel);
    };
    let n = basis.n_qubits;
    if n > 62 {
        return Err(JitError::TooManyQubits(n));
    }
    let full = basis.states.len() as u64 == 1u64 << n
        && basis.states.iter().enumerate().all(|(i, &s)| s == i as u64);
    let mut out = Vec::new();
    for term in terms {
        let (mut flip, mut sign_mask) = (0i64, 0i64);
        let mut phase = term.phase;
        for (site, axis) in term.word.entries() {
            let bit = 1i64 << site;
            match axis {
                PauliAxis::X => flip |= bit,
                PauliAxis::Z => sign_mask |= bit,
                PauliAxis::Y => {
                    // Y|k⟩ = i (−1)^k |k ⊕ 1⟩.
                    flip |= bit;
                    sign_mask |= bit;
                    phase = phase * Phase::I;
                }
            }
        }
        if term.coeff.is_zero() {
            continue;
        }
        // Lower F64 coefficients directly via exact IEEE-754 `Rational::to_f64` so the f64
        // JIT matches the TIR reference interpreter bit-for-bit; use `Dd::from_rational`
        // for DoubleDouble kernels.
        let mut coeff = match precision {
            Precision::F64 => Dd::from_f64(term.coeff.to_f64()),
            Precision::DoubleDouble => Dd::from_rational(&term.coeff),
        };
        if !coeff.hi.is_finite() || !coeff.lo.is_finite() {
            return Err(JitError::Codegen(format!(
                "non-finite lowered coefficient for rational {}",
                term.coeff
            )));
        }
        match phase {
            Phase::One => {}
            Phase::MinusOne => coeff = -coeff,
            // A real interface must not silently discard an imaginary word; use
            // `compile_complex_matvec` for kernels with imaginary Pauli terms.
            _ => return Err(JitError::Complex),
        }
        if coeff.hi == 0.0 {
            continue;
        }
        out.push(Term {
            coeff,
            flip,
            sign_mask,
        });
    }
    let dim = basis.states.len();
    let (states, perm) = if full {
        (Vec::new(), Vec::new())
    } else {
        let index_of: std::collections::BTreeMap<u64, i64> = basis
            .states
            .iter()
            .enumerate()
            .map(|(i, &s)| (s, i as i64))
            .collect();
        let states: Vec<i64> = basis.states.iter().map(|&s| s as i64).collect();
        let mut perm = Vec::with_capacity(out.len() * dim);
        for t in &out {
            let flip = t.flip as u64;
            for &s in &basis.states {
                perm.push(index_of.get(&(s ^ flip)).copied().unwrap_or(-1));
            }
        }
        (states, perm)
    };
    Ok((
        LoweredBasis {
            dim,
            full,
            states,
            perm,
        },
        *precision,
        out,
    ))
}

/// Double-double building blocks, emitted instruction for instruction as in `weyl_num::dd`.
struct DdOps;

impl DdOps {
    fn two_sum(b: &mut FunctionBuilder, x: Value, y: Value) -> (Value, Value) {
        let s = b.ins().fadd(x, y);
        let bb = b.ins().fsub(s, x);
        let t1 = b.ins().fsub(s, bb);
        let t2 = b.ins().fsub(x, t1);
        let t3 = b.ins().fsub(y, bb);
        (s, b.ins().fadd(t2, t3))
    }

    fn quick_two_sum(b: &mut FunctionBuilder, x: Value, y: Value) -> (Value, Value) {
        let s = b.ins().fadd(x, y);
        let t = b.ins().fsub(s, x);
        (s, b.ins().fsub(y, t))
    }

    fn add(b: &mut FunctionBuilder, x: (Value, Value), y: (Value, Value)) -> (Value, Value) {
        let (s1, s2) = Self::two_sum(b, x.0, y.0);
        let (t1, t2) = Self::two_sum(b, x.1, y.1);
        let s2 = b.ins().fadd(s2, t1);
        let (s1, s2) = Self::quick_two_sum(b, s1, s2);
        let s2 = b.ins().fadd(s2, t2);
        Self::quick_two_sum(b, s1, s2)
    }

    fn mul(b: &mut FunctionBuilder, x: (Value, Value), y: (Value, Value)) -> (Value, Value) {
        let p1 = b.ins().fmul(x.0, y.0);
        let neg_p1 = b.ins().fneg(p1);
        let p2 = b.ins().fma(x.0, y.0, neg_p1);
        let c1 = b.ins().fmul(x.0, y.1);
        let c2 = b.ins().fmul(x.1, y.0);
        let cross = b.ins().fadd(c1, c2);
        let p2 = b.ins().fadd(p2, cross);
        Self::quick_two_sum(b, p1, p2)
    }
}

/// JIT-compile a [`TirKernel::MatVec`] over a full or sector-reduced basis.
pub fn compile_matvec(kernel: &TirKernel) -> Result<CompiledMatVec, JitError> {
    let (basis, precision, terms) = lower_terms(kernel)?;
    let codegen = |e: &dyn std::fmt::Display| JitError::Codegen(e.to_string());

    let mut flags = settings::builder();
    flags.set("opt_level", "speed").map_err(|e| codegen(&e))?;
    flags
        .set("use_colocated_libcalls", "false")
        .map_err(|e| codegen(&e))?;
    flags.set("is_pic", "false").map_err(|e| codegen(&e))?;
    let isa = cranelift_native::builder()
        .map_err(|e| codegen(&e))?
        .finish(settings::Flags::new(flags))
        .map_err(|e| codegen(&e))?;
    let mut module = JITModule::new(JITBuilder::with_isa(isa, default_libcall_names()));

    let ptr = module.target_config().pointer_type();
    let mut ctx = module.make_context();
    for ty in [ptr, ptr, ptr, ptr, types::I64, types::I64] {
        ctx.func.signature.params.push(AbiParam::new(ty));
    }
    let id = module
        .declare_function("matvec", Linkage::Export, &ctx.func.signature)
        .map_err(|e| codegen(&e))?;

    let dd = precision == Precision::DoubleDouble;
    // log₂ of the bytes per element.
    let shift = if dd { 4 } else { 3 };
    let mem = MemFlags::trusted();
    let mut fb_ctx = FunctionBuilderContext::new();
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
        let entry = b.create_block();
        let header = b.create_block();
        let body = b.create_block();
        let exit = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.append_block_param(header, types::I64);

        b.switch_to_block(entry);
        b.seal_block(entry);
        let params = b.block_params(entry).to_vec();
        let (input, output, states_p, perm_p, start, end) = (
            params[0], params[1], params[2], params[3], params[4], params[5],
        );
        b.ins().jump(header, &[start]);

        b.switch_to_block(header);
        let row = b.block_params(header)[0];
        let more = b.ins().icmp(IntCC::SignedLessThan, row, end);
        b.ins().brif(more, body, &[], exit, &[]);

        b.switch_to_block(body);
        b.seal_block(body);
        let zero = b.ins().f64const(0.0);
        let mut acc = (zero, zero);
        for (ti, t) in terms.iter().enumerate() {
            if basis.full {
                // Fast path: full computational basis (ket == col == row ^ flip).
                let ket = if t.flip == 0 {
                    row
                } else {
                    b.ins().bxor_imm(row, t.flip)
                };
                let sign_bit = if t.sign_mask == 0 {
                    None
                } else {
                    let masked = b.ins().band_imm(ket, t.sign_mask);
                    let count = b.ins().popcnt(masked);
                    Some(b.ins().ishl_imm(count, 63))
                };
                let offset = b.ins().ishl_imm(ket, shift);
                let offset = if ptr == types::I64 {
                    offset
                } else {
                    b.ins().ireduce(ptr, offset)
                };
                let addr = b.ins().iadd(input, offset);
                let signed = |b: &mut FunctionBuilder, v: Value| match sign_bit {
                    None => v,
                    Some(bit) => {
                        let bits = b.ins().bitcast(types::I64, MemFlags::new(), v);
                        let bits = b.ins().bxor(bits, bit);
                        b.ins().bitcast(types::F64, MemFlags::new(), bits)
                    }
                };
                let hi = b.ins().load(types::F64, mem, addr, 0);
                let hi = signed(&mut b, hi);
                let c_hi = b.ins().f64const(t.coeff.hi);
                if dd {
                    let lo = b.ins().load(types::F64, mem, addr, 8);
                    let lo = signed(&mut b, lo);
                    let c_lo = b.ins().f64const(t.coeff.lo);
                    let product = DdOps::mul(&mut b, (c_hi, c_lo), (hi, lo));
                    acc = DdOps::add(&mut b, acc, product);
                } else {
                    let product = b.ins().fmul(c_hi, hi);
                    acc.0 = b.ins().fadd(acc.0, product);
                }
            } else {
                // Sector-reduced basis: look up `col = perm[ti * dim + row]`.
                let base_idx = (ti * basis.dim) as i64;
                let perm_idx = b.ins().iadd_imm(row, base_idx);
                let perm_off = b.ins().ishl_imm(perm_idx, 3);
                let perm_off = if ptr == types::I64 {
                    perm_off
                } else {
                    b.ins().ireduce(ptr, perm_off)
                };
                let perm_addr = b.ins().iadd(perm_p, perm_off);
                let col = b.ins().load(types::I64, mem, perm_addr, 0);
                let zero_i = b.ins().iconst(types::I64, 0);
                let valid = b.ins().icmp(IntCC::SignedGreaterThanOrEqual, col, zero_i);
                let hit_blk = b.create_block();
                let cont_blk = b.create_block();
                b.append_block_param(cont_blk, types::F64);
                b.append_block_param(cont_blk, types::F64);
                b.ins().brif(valid, hit_blk, &[], cont_blk, &[acc.0, acc.1]);

                b.switch_to_block(hit_blk);
                b.seal_block(hit_blk);
                let col_off_i64 = b.ins().ishl_imm(col, 3);
                let col_off_i64 = if ptr == types::I64 {
                    col_off_i64
                } else {
                    b.ins().ireduce(ptr, col_off_i64)
                };
                let ket_addr = b.ins().iadd(states_p, col_off_i64);
                let ket = b.ins().load(types::I64, mem, ket_addr, 0);
                let sign_bit = if t.sign_mask == 0 {
                    None
                } else {
                    let masked = b.ins().band_imm(ket, t.sign_mask);
                    let count = b.ins().popcnt(masked);
                    Some(b.ins().ishl_imm(count, 63))
                };
                let in_off = b.ins().ishl_imm(col, shift);
                let in_off = if ptr == types::I64 {
                    in_off
                } else {
                    b.ins().ireduce(ptr, in_off)
                };
                let addr = b.ins().iadd(input, in_off);
                let signed = |b: &mut FunctionBuilder, v: Value| match sign_bit {
                    None => v,
                    Some(bit) => {
                        let bits = b.ins().bitcast(types::I64, MemFlags::new(), v);
                        let bits = b.ins().bxor(bits, bit);
                        b.ins().bitcast(types::F64, MemFlags::new(), bits)
                    }
                };
                let hi = b.ins().load(types::F64, mem, addr, 0);
                let hi = signed(&mut b, hi);
                let c_hi = b.ins().f64const(t.coeff.hi);
                let next_acc = if dd {
                    let lo = b.ins().load(types::F64, mem, addr, 8);
                    let lo = signed(&mut b, lo);
                    let c_lo = b.ins().f64const(t.coeff.lo);
                    let product = DdOps::mul(&mut b, (c_hi, c_lo), (hi, lo));
                    DdOps::add(&mut b, acc, product)
                } else {
                    let product = b.ins().fmul(c_hi, hi);
                    (b.ins().fadd(acc.0, product), acc.1)
                };
                b.ins().jump(cont_blk, &[next_acc.0, next_acc.1]);

                b.switch_to_block(cont_blk);
                b.seal_block(cont_blk);
                let p = b.block_params(cont_blk);
                acc = (p[0], p[1]);
            }
        }
        let offset = b.ins().ishl_imm(row, shift);
        let offset = if ptr == types::I64 {
            offset
        } else {
            b.ins().ireduce(ptr, offset)
        };
        let addr = b.ins().iadd(output, offset);
        b.ins().store(mem, acc.0, addr, 0);
        if dd {
            b.ins().store(mem, acc.1, addr, 8);
        }
        let next = b.ins().iadd_imm(row, 1);
        b.ins().jump(header, &[next]);
        b.seal_block(header);

        b.switch_to_block(exit);
        b.seal_block(exit);
        b.ins().return_(&[]);
        b.finalize();
    }
    module
        .define_function(id, &mut ctx)
        .map_err(|e| JitError::Codegen(format!("{e:?}")))?;
    module.clear_context(&mut ctx);
    module.finalize_definitions().map_err(|e| codegen(&e))?;
    let code = module.get_finalized_function(id);
    // SAFETY: `code` is the entry of the function defined above with the signature
    // `(ptr, ptr, ptr, ptr, i64, i64)` in the target's C calling convention, and
    // the module that owns it is kept alive in the returned handle.
    let entry = unsafe {
        std::mem::transmute::<
            *const u8,
            unsafe extern "C" fn(*const f64, *mut f64, *const i64, *const i64, i64, i64),
        >(code)
    };
    Ok(CompiledMatVec {
        basis_dim: basis.dim,
        precision,
        n_terms: terms.len(),
        states: basis.states,
        perm: basis.perm,
        entry,
        module: Some(module),
    })
}

/// A complex-valued `MatVec` kernel compiled to native code (supports full and sector bases).
pub struct CompiledComplexMatVec {
    basis_dim: usize,
    n_terms: usize,
    states: Vec<i64>,
    perm: Vec<i64>,
    /// `fn(in_re, in_im, out_re, out_im, states, perm, start, end)`.
    entry: unsafe extern "C" fn(
        *const f64,
        *const f64,
        *mut f64,
        *mut f64,
        *const i64,
        *const i64,
        i64,
        i64,
    ),
    module: Option<JITModule>,
}

unsafe impl Send for CompiledComplexMatVec {}
unsafe impl Sync for CompiledComplexMatVec {}

impl Drop for CompiledComplexMatVec {
    fn drop(&mut self) {
        if let Some(module) = self.module.take() {
            unsafe { module.free_memory() };
        }
    }
}

impl CompiledComplexMatVec {
    /// Basis dimension fixed when this kernel was compiled.
    pub fn basis_dim(&self) -> usize {
        self.basis_dim
    }

    /// Number of contributing Pauli terms compiled into this kernel.
    pub fn n_terms(&self) -> usize {
        self.n_terms
    }

    pub fn apply_f64(&self, in_re: &[f64], in_im: &[f64], out_re: &mut [f64], out_im: &mut [f64]) {
        assert_eq!(in_re.len(), self.basis_dim);
        assert_eq!(in_im.len(), self.basis_dim);
        assert_eq!(out_re.len(), self.basis_dim);
        assert_eq!(out_im.len(), self.basis_dim);
        unsafe {
            (self.entry)(
                in_re.as_ptr(),
                in_im.as_ptr(),
                out_re.as_mut_ptr(),
                out_im.as_mut_ptr(),
                self.states.as_ptr(),
                self.perm.as_ptr(),
                0,
                self.basis_dim as i64,
            );
        }
    }
}

/// JIT-compile a complex [`TirKernel::MatVec`] (supporting `Phase::I`/`MinusI` and sector bases).
pub fn compile_complex_matvec(kernel: &TirKernel) -> Result<CompiledComplexMatVec, JitError> {
    kernel
        .validate_numerical_shape()
        .map_err(JitError::InvalidKernel)?;
    let TirKernel::MatVec {
        basis,
        terms,
        precision,
    } = kernel
    else {
        return Err(JitError::UnsupportedKernel);
    };
    if *precision != Precision::F64 {
        return Err(JitError::InvalidKernel(
            "complex JIT matvec only supports f64 precision".to_string(),
        ));
    }
    let n = basis.n_qubits;
    if n > 62 {
        return Err(JitError::TooManyQubits(n));
    }
    let dim = basis.states.len();
    let mut lowered: Vec<(f64, f64, i64, i64)> = Vec::new();
    for term in terms {
        if term.coeff.is_zero() {
            continue;
        }
        let (mut flip, mut sign_mask) = (0i64, 0i64);
        let mut phase = term.phase;
        for (site, axis) in term.word.entries() {
            let bit = 1i64 << site;
            match axis {
                PauliAxis::X => flip |= bit,
                PauliAxis::Z => sign_mask |= bit,
                PauliAxis::Y => {
                    flip |= bit;
                    sign_mask |= bit;
                    phase = phase * Phase::I;
                }
            }
        }
        let c = term.coeff.to_f64();
        let (re, im) = match phase {
            Phase::One => (c, 0.0),
            Phase::MinusOne => (-c, 0.0),
            Phase::I => (0.0, c),
            Phase::MinusI => (0.0, -c),
        };
        lowered.push((re, im, flip, sign_mask));
    }
    let index_of: std::collections::BTreeMap<u64, i64> = basis
        .states
        .iter()
        .enumerate()
        .map(|(i, &s)| (s, i as i64))
        .collect();
    let states: Vec<i64> = basis.states.iter().map(|&s| s as i64).collect();
    let mut perm = Vec::with_capacity(lowered.len() * dim);
    for &(_, _, flip, _) in &lowered {
        for &s in &basis.states {
            perm.push(index_of.get(&(s ^ (flip as u64))).copied().unwrap_or(-1));
        }
    }

    let codegen = |e: &dyn std::fmt::Display| JitError::Codegen(e.to_string());
    let mut flags = settings::builder();
    flags.set("opt_level", "speed").map_err(|e| codegen(&e))?;
    flags
        .set("use_colocated_libcalls", "false")
        .map_err(|e| codegen(&e))?;
    flags.set("is_pic", "false").map_err(|e| codegen(&e))?;
    let isa = cranelift_native::builder()
        .map_err(|e| codegen(&e))?
        .finish(settings::Flags::new(flags))
        .map_err(|e| codegen(&e))?;
    let mut module = JITModule::new(JITBuilder::with_isa(isa, default_libcall_names()));

    let ptr = module.target_config().pointer_type();
    let mut ctx = module.make_context();
    for ty in [ptr, ptr, ptr, ptr, ptr, ptr, types::I64, types::I64] {
        ctx.func.signature.params.push(AbiParam::new(ty));
    }
    let id = module
        .declare_function("complex_matvec", Linkage::Export, &ctx.func.signature)
        .map_err(|e| codegen(&e))?;

    let mem = MemFlags::trusted();
    let mut fb_ctx = FunctionBuilderContext::new();
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
        let entry = b.create_block();
        let header = b.create_block();
        let body = b.create_block();
        let exit = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.append_block_param(header, types::I64);

        b.switch_to_block(entry);
        b.seal_block(entry);
        let p = b.block_params(entry).to_vec();
        let (in_re, in_im, out_re, out_im, states_p, perm_p, start, end) =
            (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]);
        b.ins().jump(header, &[start]);

        b.switch_to_block(header);
        let row = b.block_params(header)[0];
        let more = b.ins().icmp(IntCC::SignedLessThan, row, end);
        b.ins().brif(more, body, &[], exit, &[]);

        b.switch_to_block(body);
        b.seal_block(body);
        let zero = b.ins().f64const(0.0);
        let mut acc_re = zero;
        let mut acc_im = zero;
        for (ti, &(c_re_val, c_im_val, _, sign_mask)) in lowered.iter().enumerate() {
            let perm_idx = b.ins().iadd_imm(row, (ti * dim) as i64);
            let perm_off = b.ins().ishl_imm(perm_idx, 3);
            let perm_off = if ptr == types::I64 {
                perm_off
            } else {
                b.ins().ireduce(ptr, perm_off)
            };
            let perm_addr = b.ins().iadd(perm_p, perm_off);
            let col = b.ins().load(types::I64, mem, perm_addr, 0);
            let zero_i = b.ins().iconst(types::I64, 0);
            let valid = b.ins().icmp(IntCC::SignedGreaterThanOrEqual, col, zero_i);
            let hit_blk = b.create_block();
            let cont_blk = b.create_block();
            b.append_block_param(cont_blk, types::F64);
            b.append_block_param(cont_blk, types::F64);
            b.ins()
                .brif(valid, hit_blk, &[], cont_blk, &[acc_re, acc_im]);

            b.switch_to_block(hit_blk);
            b.seal_block(hit_blk);
            let col_off = b.ins().ishl_imm(col, 3);
            let col_off = if ptr == types::I64 {
                col_off
            } else {
                b.ins().ireduce(ptr, col_off)
            };
            let ket_addr = b.ins().iadd(states_p, col_off);
            let ket = b.ins().load(types::I64, mem, ket_addr, 0);
            let sign_bit = if sign_mask == 0 {
                None
            } else {
                let masked = b.ins().band_imm(ket, sign_mask);
                let count = b.ins().popcnt(masked);
                Some(b.ins().ishl_imm(count, 63))
            };
            let signed = |b: &mut FunctionBuilder, v: Value| match sign_bit {
                None => v,
                Some(bit) => {
                    let bits = b.ins().bitcast(types::I64, MemFlags::new(), v);
                    let bits = b.ins().bxor(bits, bit);
                    b.ins().bitcast(types::F64, MemFlags::new(), bits)
                }
            };
            let re_addr = b.ins().iadd(in_re, col_off);
            let im_addr = b.ins().iadd(in_im, col_off);
            let raw_re = b.ins().load(types::F64, mem, re_addr, 0);
            let a_re = signed(&mut b, raw_re);
            let raw_im = b.ins().load(types::F64, mem, im_addr, 0);
            let a_im = signed(&mut b, raw_im);
            let w_re = b.ins().f64const(c_re_val);
            let w_im = b.ins().f64const(c_im_val);
            // (w_re + i w_im) * (a_re + i a_im)
            let p1 = b.ins().fmul(w_re, a_re);
            let p2 = b.ins().fmul(w_im, a_im);
            let d_re = b.ins().fsub(p1, p2);
            let p3 = b.ins().fmul(w_re, a_im);
            let p4 = b.ins().fmul(w_im, a_re);
            let d_im = b.ins().fadd(p3, p4);
            let n_re = b.ins().fadd(acc_re, d_re);
            let n_im = b.ins().fadd(acc_im, d_im);
            b.ins().jump(cont_blk, &[n_re, n_im]);

            b.switch_to_block(cont_blk);
            b.seal_block(cont_blk);
            let bp = b.block_params(cont_blk);
            acc_re = bp[0];
            acc_im = bp[1];
        }
        let row_off = b.ins().ishl_imm(row, 3);
        let row_off = if ptr == types::I64 {
            row_off
        } else {
            b.ins().ireduce(ptr, row_off)
        };
        let out_re_addr = b.ins().iadd(out_re, row_off);
        let out_im_addr = b.ins().iadd(out_im, row_off);
        b.ins().store(mem, acc_re, out_re_addr, 0);
        b.ins().store(mem, acc_im, out_im_addr, 0);
        let next = b.ins().iadd_imm(row, 1);
        b.ins().jump(header, &[next]);
        b.seal_block(header);

        b.switch_to_block(exit);
        b.seal_block(exit);
        b.ins().return_(&[]);
        b.finalize();
    }
    module
        .define_function(id, &mut ctx)
        .map_err(|e| JitError::Codegen(format!("{e:?}")))?;
    module.clear_context(&mut ctx);
    module.finalize_definitions().map_err(|e| codegen(&e))?;
    let code = module.get_finalized_function(id);
    let entry = unsafe {
        std::mem::transmute::<
            *const u8,
            unsafe extern "C" fn(
                *const f64,
                *const f64,
                *mut f64,
                *mut f64,
                *const i64,
                *const i64,
                i64,
                i64,
            ),
        >(code)
    };
    Ok(CompiledComplexMatVec {
        basis_dim: dim,
        n_terms: lowered.len(),
        states,
        perm,
        entry,
        module: Some(module),
    })
}

/// A JIT-compiled [`TirKernel::SeriesTable`] evaluator (Horner's rule in native code).
pub struct CompiledSeries {
    pub degree: usize,
    entry: unsafe extern "C" fn(f64) -> f64,
    module: Option<JITModule>,
}

unsafe impl Send for CompiledSeries {}
unsafe impl Sync for CompiledSeries {}

impl Drop for CompiledSeries {
    fn drop(&mut self) {
        if let Some(module) = self.module.take() {
            unsafe { module.free_memory() };
        }
    }
}

impl CompiledSeries {
    pub fn eval(&self, x: f64) -> f64 {
        unsafe { (self.entry)(x) }
    }
}

/// JIT-compile a [`TirKernel::SeriesTable`] using Horner's rule.
pub fn compile_series(kernel: &TirKernel) -> Result<CompiledSeries, JitError> {
    kernel
        .validate_numerical_shape()
        .map_err(JitError::InvalidKernel)?;
    let TirKernel::SeriesTable { coeffs, .. } = kernel else {
        return Err(JitError::UnsupportedKernel);
    };
    let codegen = |e: &dyn std::fmt::Display| JitError::Codegen(e.to_string());
    let mut flags = settings::builder();
    flags.set("opt_level", "speed").map_err(|e| codegen(&e))?;
    flags
        .set("use_colocated_libcalls", "false")
        .map_err(|e| codegen(&e))?;
    flags.set("is_pic", "false").map_err(|e| codegen(&e))?;
    let isa = cranelift_native::builder()
        .map_err(|e| codegen(&e))?
        .finish(settings::Flags::new(flags))
        .map_err(|e| codegen(&e))?;
    let mut module = JITModule::new(JITBuilder::with_isa(isa, default_libcall_names()));

    let mut ctx = module.make_context();
    ctx.func.signature.params.push(AbiParam::new(types::F64));
    ctx.func.signature.returns.push(AbiParam::new(types::F64));
    let id = module
        .declare_function("series_eval", Linkage::Export, &ctx.func.signature)
        .map_err(|e| codegen(&e))?;

    let mut fb_ctx = FunctionBuilderContext::new();
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        b.seal_block(entry);
        let x = b.block_params(entry)[0];
        let mut acc = b.ins().f64const(0.0);
        for c in coeffs.iter().rev() {
            let cf = b.ins().f64const(c.to_f64());
            let prod = b.ins().fmul(acc, x);
            acc = b.ins().fadd(prod, cf);
        }
        b.ins().return_(&[acc]);
        b.finalize();
    }
    module
        .define_function(id, &mut ctx)
        .map_err(|e| JitError::Codegen(format!("{e:?}")))?;
    module.clear_context(&mut ctx);
    module.finalize_definitions().map_err(|e| codegen(&e))?;
    let code = module.get_finalized_function(id);
    let entry = unsafe { std::mem::transmute::<*const u8, unsafe extern "C" fn(f64) -> f64>(code) };
    Ok(CompiledSeries {
        degree: coeffs.len().saturating_sub(1),
        entry,
        module: Some(module),
    })
}

#[cfg(test)]
mod tests {
    use weyl_canonical::PauliWord;
    use weyl_num::Rational;
    use weyl_tir::{PauliTerm, SectorBasis};
    use weyl_types::Err;

    use super::*;

    /// A deterministic sequence of test values in (−1, 1).
    fn values(n: usize, mut seed: u64) -> Vec<f64> {
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 11) as f64 / (1u64 << 52) as f64 - 1.0
            })
            .collect()
    }

    fn term(c: (i64, i64), phase: Phase, factors: &[(u32, PauliAxis)]) -> PauliTerm {
        let (p, word) = PauliWord::from_factors(factors.iter().copied());
        PauliTerm {
            coeff: Rational::new_i64(c.0, c.1).unwrap(),
            phase: phase * p,
            word,
        }
    }

    /// A mix of every axis, a word with two `Y`s (real), one with a single `Y` and an
    /// imaginary phase (real again), and the identity.
    fn kernel(n: u32, precision: Precision) -> TirKernel {
        use PauliAxis::{X, Y, Z};
        TirKernel::MatVec {
            basis: SectorBasis::full(n),
            terms: vec![
                term((-1, 1), Phase::One, &[(0, Z), (1, Z), (2, Z)]),
                term((1, 3), Phase::One, &[(1, X)]),
                term((-2, 7), Phase::One, &[(0, X), (3, X), (2, Z)]),
                term((5, 11), Phase::MinusOne, &[(1, Y), (4, Y)]),
                term((3, 13), Phase::I, &[(2, Y), (0, Z)]),
                term((1, 5), Phase::One, &[]),
                term((7, 3), Phase::One, &[(n - 1, X), (0, Z)]),
            ],
            precision,
        }
    }

    #[test]
    fn compiled_kernel_matches_the_interpreter_bit_for_bit() {
        // Small enough for one thread, and large enough for several.
        for n in [5u32, 18] {
            let k = kernel(n, Precision::F64);
            let compiled = compile_matvec(&k).unwrap();
            assert_eq!(compiled.basis_dim, 1 << n);
            assert_eq!(compiled.n_terms, 7);
            let input = values(1 << n, 0x9E37_79B9_7F4A_7C15);
            let mut out = vec![0.0; 1 << n];
            compiled.apply_f64(&input, &mut out);
            let reference = k.apply_matvec_f64(&input).unwrap();
            assert!(
                out.iter()
                    .zip(&reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "n = {n}"
            );
        }
    }

    #[test]
    fn double_double_kernel_matches_dd_arithmetic_bit_for_bit() {
        let n = 6u32;
        let k = kernel(n, Precision::DoubleDouble);
        let compiled = compile_matvec(&k).unwrap();
        let (hi, lo) = (values(1 << n, 7), values(1 << n, 11));
        let input: Vec<Dd> = hi
            .iter()
            .zip(&lo)
            .map(|(h, l)| Dd::from_f64(*h) + Dd::from_f64(l * 1e-17))
            .collect();
        let mut out = vec![Dd::ZERO; 1 << n];
        compiled.apply_dd(&input, &mut out);

        // The same sum in `Dd`, term by term in kernel order.
        let (_, _, terms) = lower_terms(&k).unwrap();
        for (row, got) in out.iter().enumerate() {
            let mut acc = Dd::ZERO;
            for t in &terms {
                let ket = row ^ t.flip as usize;
                let v = input[ket];
                let v = if (ket as i64 & t.sign_mask).count_ones() % 2 == 1 {
                    -v
                } else {
                    v
                };
                acc = acc + t.coeff * v;
            }
            assert_eq!(
                (got.hi.to_bits(), got.lo.to_bits()),
                (acc.hi.to_bits(), acc.lo.to_bits()),
                "row {row}"
            );
        }
        // And it carries more than a double: against the f64 kernel the low word matters.
        assert!(out.iter().any(|d| d.lo != 0.0));
    }

    #[test]
    fn imaginary_words_are_refused_like_the_reference() {
        use PauliAxis::Y;
        let k = TirKernel::MatVec {
            basis: SectorBasis::full(4),
            terms: vec![term((9, 2), Phase::One, &[(3, Y)])],
            precision: Precision::F64,
        };
        assert!(matches!(compile_matvec(&k), Err(JitError::Complex)));
        assert!(k.apply_matvec_f64(&[0.0; 16]).is_none());
        // A zero coefficient contributes nothing, so its phase does not matter.
        let zero = TirKernel::MatVec {
            basis: SectorBasis::full(4),
            terms: vec![term((0, 1), Phase::One, &[(3, Y)])],
            precision: Precision::F64,
        };
        assert_eq!(compile_matvec(&zero).unwrap().n_terms, 0);
    }

    #[test]
    fn kernels_that_cannot_be_compiled_are_refused() {
        let series = TirKernel::SeriesTable {
            var: "x".into(),
            coeffs: vec![],
            err: Err::exact(),
        };
        assert!(matches!(
            compile_matvec(&series),
            Err(JitError::UnsupportedKernel)
        ));
        let sector = TirKernel::MatVec {
            basis: SectorBasis {
                n_qubits: 3,
                label: "even".into(),
                states: vec![0, 3, 5, 6],
            },
            terms: vec![
                term((1, 1), Phase::One, &[(0, PauliAxis::X), (1, PauliAxis::X)]),
                term((1, 2), Phase::One, &[(2, PauliAxis::Z)]),
            ],
            precision: Precision::F64,
        };
        let compiled_sector = compile_matvec(&sector).unwrap();
        let input = [1.0, -2.0, 0.5, 3.0];
        let mut out_sector = vec![0.0; 4];
        compiled_sector.apply_f64(&input, &mut out_sector);
        assert_eq!(out_sector, sector.apply_matvec_f64(&input).unwrap());

        // Complex Pauli MatVec (σ^y on 1 qubit: Y|0⟩ = i|1⟩, Y|1⟩ = -i|0⟩).
        let complex = TirKernel::MatVec {
            basis: SectorBasis::full(1),
            terms: vec![term((1, 1), Phase::One, &[(0, PauliAxis::Y)])],
            precision: Precision::F64,
        };
        let compiled_c = compile_complex_matvec(&complex).unwrap();
        let (mut out_re, mut out_im) = (vec![0.0; 2], vec![0.0; 2]);
        compiled_c.apply_f64(&[1.0, 0.0], &[0.0, 0.0], &mut out_re, &mut out_im);
        assert_eq!(out_re, [0.0, 0.0]);
        assert_eq!(out_im, [0.0, 1.0]);

        // SeriesTable JIT compilation: 1 + 2x + 3x^2 at x = 0.5 -> 2.75.
        let poly = TirKernel::SeriesTable {
            var: "x".into(),
            coeffs: vec![
                Rational::from_i64(1),
                Rational::from_i64(2),
                Rational::from_i64(3),
            ],
            err: Err::exact(),
        };
        let compiled_s = compile_series(&poly).unwrap();
        assert_eq!(compiled_s.eval(0.5), 2.75);

        // An empty operator is the zero map.
        let empty = TirKernel::MatVec {
            basis: SectorBasis::full(2),
            terms: vec![],
            precision: Precision::F64,
        };
        let compiled = compile_matvec(&empty).unwrap();
        let mut out = vec![1.0; 4];
        compiled.apply_f64(&[1.0, 2.0, 3.0, 4.0], &mut out);
        assert_eq!(out, [0.0; 4]);
    }
}
