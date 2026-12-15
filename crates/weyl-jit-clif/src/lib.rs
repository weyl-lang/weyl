//! Cranelift JIT backend for TIR kernels (`weyl-jit-clif`).
//!
//! Every numerical [`TirKernel`] compiles to native code:
//!
//! * [`TirKernel::MatVec`] over a full or sector-reduced basis of up to 64 qubits, real or
//!   complex, in `f64` or double-double precision ([`compile_matvec`]);
//! * [`TirKernel::Tensor`] contraction programs ([`compile_tensor`]);
//! * [`TirKernel::AffineMap`] ([`compile_affine`]);
//! * [`TirKernel::SeriesTable`], [`TirKernel::MultiSeriesTable`] and
//!   [`TirKernel::OperatorSeries`] evaluators ([`compile_series`]).
//!
//! A `MatVec` row `b` is
//!
//! ```text
//! out[b] = Σ_t  c_t · s_t(k_t) · in[k_t],    k_t = b ⊕ f_t
//! ```
//!
//! where `f_t` is the word's flip mask (its `X` and `Y` sites) and `s_t(k)` its phase on
//! the ket `k`: the word's own phase, a factor `i` per `Y`, and a sign for every `Y` or `Z`
//! site set in `k`. The generated function is that loop with every mask and coefficient a
//! constant: one load, one population count and one multiply-add per term and plane.
//!
//! Buffers are planar, as [`TirKernel::matvec_planes`] fixes them and the MLIR backend
//! uses them: `[v]` for real `f64`, `[re, im]` for complex `f64`, `[hi, lo]` for real
//! double-double and `[re_hi, re_lo, im_hi, im_lo]` for complex double-double.
//!
//! Terms are added in the kernel's order with plain IEEE operations, so a real `f64`
//! kernel returns bit for bit what the reference interpreter
//! ([`TirKernel::apply_matvec_f64`]) returns, on any number of threads; double-double
//! arithmetic is the sum and product of [`weyl_num::dd::Dd`]. The tensor, affine and series
//! kernels perform the operations of their reference evaluators in the same order.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlags, Type, Value, types};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module, default_libcall_names};
use thiserror::Error;
use weyl_canonical::{PauliAxis, Phase};
use weyl_num::dd::Dd;
use weyl_tir::{Precision, TirKernel};

#[derive(Debug, Error)]
pub enum JitError {
    #[error("kernel variant is not JIT-compilable by this entry point")]
    UnsupportedKernel,
    #[error("invalid TIR kernel: {0}")]
    InvalidKernel(String),
    #[error("wrong buffer: {0}")]
    Buffer(String),
    #[error("Cranelift: {0}")]
    Codegen(String),
}

fn codegen(e: impl std::fmt::Display) -> JitError {
    JitError::Codegen(e.to_string())
}

/// Executable memory of one compiled function; freed on drop.
struct Code {
    module: Option<JITModule>,
}

impl Drop for Code {
    fn drop(&mut self) {
        if let Some(module) = self.module.take() {
            // SAFETY: the entry pointer into this module lives in the same handle as
            // `self` and dies with it; no call can be in flight during the drop.
            unsafe { module.free_memory() };
        }
    }
}

/// A module for the host, the context of its one function with `params(pointer type)` →
/// `returns`, and the pointer type.
fn new_function(
    name: &str,
    params: &dyn Fn(Type) -> Vec<Type>,
    returns: &[Type],
) -> Result<(JITModule, cranelift_codegen::Context, FuncId, Type), JitError> {
    let mut flags = settings::builder();
    flags.set("opt_level", "speed").map_err(codegen)?;
    flags
        .set("use_colocated_libcalls", "false")
        .map_err(codegen)?;
    flags.set("is_pic", "false").map_err(codegen)?;
    let isa = cranelift_native::builder()
        .map_err(codegen)?
        .finish(settings::Flags::new(flags))
        .map_err(codegen)?;
    let mut module = JITModule::new(JITBuilder::with_isa(isa, default_libcall_names()));
    let ptr = module.target_config().pointer_type();
    let mut ctx = module.make_context();
    for ty in params(ptr) {
        ctx.func.signature.params.push(AbiParam::new(ty));
    }
    for ty in returns {
        ctx.func.signature.returns.push(AbiParam::new(*ty));
    }
    let id = module
        .declare_function(name, Linkage::Export, &ctx.func.signature)
        .map_err(codegen)?;
    Ok((module, ctx, id, ptr))
}

/// Define, finalize and return the entry address of the function built in `ctx`.
fn finish(
    mut module: JITModule,
    mut ctx: cranelift_codegen::Context,
    id: FuncId,
) -> Result<(Code, *const u8), JitError> {
    module
        .define_function(id, &mut ctx)
        .map_err(|e| JitError::Codegen(format!("{e:?}")))?;
    module.clear_context(&mut ctx);
    module.finalize_definitions().map_err(codegen)?;
    let entry = module.get_finalized_function(id);
    Ok((
        Code {
            module: Some(module),
        },
        entry,
    ))
}

/// `base + (index << shift)` as a pointer.
fn element(b: &mut FunctionBuilder, ptr: Type, base: Value, index: Value, shift: i64) -> Value {
    let offset = b.ins().ishl_imm(index, shift);
    let offset = if ptr == types::I64 {
        offset
    } else {
        b.ins().ireduce(ptr, offset)
    };
    b.ins().iadd(base, offset)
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

// ---------------------------------------------------------------------------------------
// MatVec
// ---------------------------------------------------------------------------------------

/// One Pauli word as the generated loop sees it: `coeff` carries the sign of a real
/// phase, and `imaginary` a further factor `i`.
#[derive(Debug, Clone, PartialEq)]
struct Term {
    coeff: Dd,
    imaginary: bool,
    flip: i64,
    sign_mask: i64,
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
    // A full basis is the identity enumeration; at 64 qubits it cannot be held.
    let full = n < 64
        && basis.states.len() as u64 == 1u64 << n
        && basis.states.iter().enumerate().all(|(i, &s)| s == i as u64);
    let mut out = Vec::new();
    for term in terms {
        if term.coeff.is_zero() {
            continue;
        }
        let (mut flip, mut sign_mask) = (0u64, 0u64);
        let mut phase = term.phase;
        for (site, axis) in term.word.entries() {
            let bit = 1u64 << site;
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
        // Lower F64 coefficients via exact IEEE-754 `Rational::to_f64` so the f64 JIT
        // matches the TIR reference interpreter bit for bit; `Dd::from_rational` for
        // double-double kernels.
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
        if matches!(phase, Phase::MinusOne | Phase::MinusI) {
            coeff = -coeff;
        }
        if coeff.hi == 0.0 {
            continue;
        }
        out.push(Term {
            coeff,
            imaginary: matches!(phase, Phase::I | Phase::MinusI),
            // The masks are bit patterns; site 63 is the sign bit.
            flip: flip as i64,
            sign_mask: sign_mask as i64,
        });
    }
    let dim = basis.states.len();
    let (states, perm) = if full {
        (Vec::new(), Vec::new())
    } else {
        let index_of: std::collections::HashMap<u64, i64> = basis
            .states
            .iter()
            .enumerate()
            .map(|(i, &s)| (s, i as i64))
            .collect();
        let states: Vec<i64> = basis.states.iter().map(|&s| s as i64).collect();
        let len = out
            .len()
            .checked_mul(dim)
            .ok_or_else(|| JitError::InvalidKernel("sector table size overflow".into()))?;
        let mut perm = Vec::with_capacity(len);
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

/// `fn(buffers, states, perm, start, end)`: rows `start..end`; `buffers` holds the input
/// planes followed by the output planes.
type MatVecEntry = unsafe extern "C" fn(*const *mut f64, *const i64, *const i64, i64, i64);

/// A `MatVec` kernel compiled to native code.
pub struct CompiledMatVec {
    basis_dim: usize,
    precision: Precision,
    complex: bool,
    /// Words that contribute (those with a nonzero coefficient).
    n_terms: usize,
    /// Backing tables for sector-reduced bases; empty for the full basis.
    states: Vec<i64>,
    perm: Vec<i64>,
    entry: MatVecEntry,
    _code: Code,
}

impl std::fmt::Debug for CompiledMatVec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledMatVec")
            .field("basis_dim", &self.basis_dim)
            .field("precision", &self.precision)
            .field("complex", &self.complex)
            .field("n_terms", &self.n_terms)
            .finish_non_exhaustive()
    }
}

// The generated function reads its input, writes disjoint rows of its output, and
// touches no other state, so calls on different row ranges may run concurrently.
unsafe impl Send for CompiledMatVec {}
unsafe impl Sync for CompiledMatVec {}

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

    /// Whether the kernel has imaginary terms and so complex buffers.
    pub fn is_complex(&self) -> bool {
        self.complex
    }

    /// `dim`-long planes per buffer, as [`TirKernel::matvec_planes`].
    pub fn planes(&self) -> usize {
        let dd = usize::from(self.precision == Precision::DoubleDouble);
        (1 + usize::from(self.complex)) << dd
    }

    /// Number of contributing Pauli terms compiled into this kernel.
    pub fn n_terms(&self) -> usize {
        self.n_terms
    }

    /// Run the kernel over all rows, in parallel when the basis is large.
    ///
    /// # Safety
    /// `buffers` holds `2 · planes` pointers to `basis_dim` doubles each; the output
    /// planes do not overlap any other plane.
    unsafe fn run(&self, buffers: &[*mut f64]) {
        debug_assert_eq!(buffers.len(), 2 * self.planes());
        let dim = self.basis_dim;
        let workers = if dim < 1 << 17 {
            1
        } else {
            std::thread::available_parallelism()
                .map_or(1, |w| w.get())
                .min(dim.div_ceil(ROWS_PER_TASK))
        };
        let (states, perm) = (self.states.as_ptr(), self.perm.as_ptr());
        if workers <= 1 {
            // SAFETY: per this function's contract.
            unsafe { (self.entry)(buffers.as_ptr(), states, perm, 0, dim as i64) };
            return;
        }
        let piece = dim.div_ceil(workers);
        let (buffers, states, perm) = (buffers.as_ptr() as usize, states as usize, perm as usize);
        std::thread::scope(|scope| {
            for w in 0..workers {
                let (start, end) = (w * piece, ((w + 1) * piece).min(dim));
                let entry = self.entry;
                scope.spawn(move || {
                    // SAFETY: as above; the row ranges of the workers are disjoint and
                    // the pointer array outlives the scope.
                    unsafe {
                        entry(
                            buffers as *const *mut f64,
                            states as *const i64,
                            perm as *const i64,
                            start as i64,
                            end as i64,
                        )
                    };
                });
            }
        });
    }

    /// `outputs = H · inputs` on planar buffers, `planes` of each.
    pub fn apply_planes(
        &self,
        inputs: &[&[f64]],
        outputs: &mut [&mut [f64]],
    ) -> Result<(), JitError> {
        let planes = self.planes();
        if inputs.len() != planes || outputs.len() != planes {
            return Err(JitError::Buffer(format!(
                "the kernel takes {planes} input and {planes} output planes"
            )));
        }
        if inputs
            .iter()
            .map(|p| p.len())
            .chain(outputs.iter().map(|p| p.len()))
            .any(|len| len != self.basis_dim)
        {
            return Err(JitError::Buffer(format!(
                "every plane holds {} values",
                self.basis_dim
            )));
        }
        let mut pointers: Vec<*mut f64> = inputs.iter().map(|p| p.as_ptr().cast_mut()).collect();
        pointers.extend(outputs.iter_mut().map(|p| p.as_mut_ptr()));
        // SAFETY: the lengths are checked above, and the borrows keep the outputs
        // exclusive.
        unsafe { self.run(&pointers) };
        Ok(())
    }

    /// `H · input` for the flat planar layout (`planes · dim` values).
    pub fn apply(&self, input: &[f64]) -> Result<Vec<f64>, JitError> {
        let dim = self.basis_dim;
        if input.len() != dim * self.planes() {
            return Err(JitError::Buffer(format!(
                "the input holds {} values",
                dim * self.planes()
            )));
        }
        let mut output = vec![0.0; input.len()];
        let inputs: Vec<&[f64]> = input.chunks(dim.max(1)).collect();
        let mut outputs: Vec<&mut [f64]> = output.chunks_mut(dim.max(1)).collect();
        if dim == 0 {
            return Ok(output);
        }
        self.apply_planes(&inputs, &mut outputs)?;
        Ok(output)
    }

    /// `output = H · input` for a real kernel compiled at `f64` precision.
    ///
    /// # Panics
    /// If the kernel is not real `f64` or a slice does not have the basis dimension.
    pub fn apply_f64(&self, input: &[f64], output: &mut [f64]) {
        assert_eq!(self.planes(), 1, "real f64 kernel");
        self.apply_planes(&[input], &mut [output])
            .expect("buffer lengths");
    }

    /// `out = H · in` for a complex kernel compiled at `f64` precision.
    ///
    /// # Panics
    /// If the kernel is not complex `f64` or a slice does not have the basis dimension.
    pub fn apply_complex_f64(
        &self,
        in_re: &[f64],
        in_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
    ) {
        assert!(
            self.complex && self.precision == Precision::F64,
            "complex f64 kernel"
        );
        self.apply_planes(&[in_re, in_im], &mut [out_re, out_im])
            .expect("buffer lengths");
    }

    /// `output = H · input` for a real kernel compiled at double-double precision.
    ///
    /// # Panics
    /// If the kernel is not real double-double or a slice does not have the basis dimension.
    pub fn apply_dd(&self, input: &[Dd], output: &mut [Dd]) {
        assert!(
            !self.complex && self.precision == Precision::DoubleDouble,
            "real double-double kernel"
        );
        assert_eq!(output.len(), self.basis_dim, "output length");
        let (hi, lo) = split(input);
        let (mut out_hi, mut out_lo) = (vec![0.0; output.len()], vec![0.0; output.len()]);
        self.apply_planes(&[&hi, &lo], &mut [&mut out_hi, &mut out_lo])
            .expect("buffer lengths");
        join(&out_hi, &out_lo, output);
    }

    /// `out = H · in` for a complex kernel compiled at double-double precision.
    ///
    /// # Panics
    /// If the kernel is not complex double-double or a slice does not have the basis
    /// dimension.
    pub fn apply_complex_dd(
        &self,
        in_re: &[Dd],
        in_im: &[Dd],
        out_re: &mut [Dd],
        out_im: &mut [Dd],
    ) {
        assert!(
            self.complex && self.precision == Precision::DoubleDouble,
            "complex double-double kernel"
        );
        assert_eq!(out_re.len(), self.basis_dim, "output length");
        assert_eq!(out_im.len(), self.basis_dim, "output length");
        let ((re_hi, re_lo), (im_hi, im_lo)) = (split(in_re), split(in_im));
        let n = self.basis_dim;
        let mut out = [vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        let [a, b, c, d] = &mut out;
        self.apply_planes(
            &[&re_hi, &re_lo, &im_hi, &im_lo],
            &mut [&mut a[..], &mut b[..], &mut c[..], &mut d[..]],
        )
        .expect("buffer lengths");
        join(&out[0], &out[1], out_re);
        join(&out[2], &out[3], out_im);
    }
}

fn split(values: &[Dd]) -> (Vec<f64>, Vec<f64>) {
    values.iter().map(|d| (d.hi, d.lo)).unzip()
}

fn join(hi: &[f64], lo: &[f64], out: &mut [Dd]) {
    for ((o, h), l) in out.iter_mut().zip(hi).zip(lo) {
        *o = Dd { hi: *h, lo: *l };
    }
}

/// JIT-compile a [`TirKernel::MatVec`] over a full or sector-reduced basis, real or
/// complex, in either precision.
pub fn compile_matvec(kernel: &TirKernel) -> Result<CompiledMatVec, JitError> {
    let (basis, precision, terms) = lower_terms(kernel)?;
    let complex = terms.iter().any(|t| t.imaginary);
    let dd = precision == Precision::DoubleDouble;
    // Components (re, im) and words per component (hi, lo).
    let components = 1 + usize::from(complex);
    let words = 1 + usize::from(dd);
    let planes = components * words;

    let (module, mut ctx, id, ptr) = new_function(
        "matvec",
        &|ptr| vec![ptr, ptr, ptr, types::I64, types::I64],
        &[],
    )?;
    let ptr_bytes = ptr.bytes() as i32;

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
        let (buffers, states_p, perm_p, start, end) =
            (params[0], params[1], params[2], params[3], params[4]);
        let plane_ptrs: Vec<Value> = (0..2 * planes)
            .map(|p| b.ins().load(ptr, mem, buffers, p as i32 * ptr_bytes))
            .collect();
        let (inputs, outputs) = plane_ptrs.split_at(planes);
        b.ins().jump(header, &[start]);

        b.switch_to_block(header);
        let row = b.block_params(header)[0];
        let more = b.ins().icmp(IntCC::SignedLessThan, row, end);
        b.ins().brif(more, body, &[], exit, &[]);

        b.switch_to_block(body);
        b.seal_block(body);
        let zero = b.ins().f64const(0.0);
        // Per component: (hi, lo); `lo` stays zero in f64.
        let mut acc: Vec<(Value, Value)> = vec![(zero, zero); components];
        for (ti, t) in terms.iter().enumerate() {
            // `col`: the input index; `ket`: the basis state whose bits set the sign.
            let (col, ket, cont) = if basis.full {
                let ket = if t.flip == 0 {
                    row
                } else {
                    b.ins().bxor_imm(row, t.flip)
                };
                (ket, ket, None)
            } else {
                let perm_idx = b.ins().iadd_imm(row, (ti * basis.dim) as i64);
                let perm_addr = element(&mut b, ptr, perm_p, perm_idx, 3);
                let col = b.ins().load(types::I64, mem, perm_addr, 0);
                let valid = b.ins().icmp_imm(IntCC::SignedGreaterThanOrEqual, col, 0);
                let hit = b.create_block();
                let cont = b.create_block();
                for _ in 0..2 * components {
                    b.append_block_param(cont, types::F64);
                }
                let carried: Vec<Value> = acc.iter().flat_map(|&(h, l)| [h, l]).collect();
                b.ins().brif(valid, hit, &[], cont, &carried);
                b.switch_to_block(hit);
                b.seal_block(hit);
                let ket_addr = element(&mut b, ptr, states_p, col, 3);
                let ket = b.ins().load(types::I64, mem, ket_addr, 0);
                (col, ket, Some(cont))
            };
            let sign_bit = if t.sign_mask == 0 {
                None
            } else {
                let masked = b.ins().band_imm(ket, t.sign_mask);
                let count = b.ins().popcnt(masked);
                Some(b.ins().ishl_imm(count, 63))
            };
            // The signed input of each component.
            let mut value: Vec<(Value, Value)> = Vec::with_capacity(components);
            for c in 0..components {
                let load = |w: usize, b: &mut FunctionBuilder| {
                    let addr = element(b, ptr, inputs[c * words + w], col, 3);
                    let v = b.ins().load(types::F64, mem, addr, 0);
                    match sign_bit {
                        None => v,
                        Some(bit) => {
                            let bits = b.ins().bitcast(types::I64, MemFlags::new(), v);
                            let bits = b.ins().bxor(bits, bit);
                            b.ins().bitcast(types::F64, MemFlags::new(), bits)
                        }
                    }
                };
                let hi = load(0, &mut b);
                let lo = if dd { load(1, &mut b) } else { zero };
                value.push((hi, lo));
            }
            let c_hi = b.ins().f64const(t.coeff.hi);
            let c_lo = b.ins().f64const(t.coeff.lo);
            let product = |b: &mut FunctionBuilder, v: (Value, Value)| {
                if dd {
                    DdOps::mul(b, (c_hi, c_lo), v)
                } else {
                    (b.ins().fmul(c_hi, v.0), zero)
                }
            };
            let negate = |b: &mut FunctionBuilder, v: (Value, Value)| {
                if dd {
                    (b.ins().fneg(v.0), b.ins().fneg(v.1))
                } else {
                    (b.ins().fneg(v.0), zero)
                }
            };
            // c·a for a real word; i·c·a = (−c·a_im, c·a_re) for an imaginary one.
            let deltas: Vec<(Value, Value)> = if !t.imaginary {
                value.iter().map(|&v| product(&mut b, v)).collect()
            } else {
                let re = product(&mut b, value[1]);
                let re = negate(&mut b, re);
                let im = product(&mut b, value[0]);
                vec![re, im]
            };
            let next: Vec<(Value, Value)> = acc
                .iter()
                .zip(&deltas)
                .map(|(&a, &d)| {
                    if dd {
                        DdOps::add(&mut b, a, d)
                    } else {
                        (b.ins().fadd(a.0, d.0), zero)
                    }
                })
                .collect();
            match cont {
                None => acc = next,
                Some(cont) => {
                    let carried: Vec<Value> = next.iter().flat_map(|&(h, l)| [h, l]).collect();
                    b.ins().jump(cont, &carried);
                    b.switch_to_block(cont);
                    b.seal_block(cont);
                    let p = b.block_params(cont).to_vec();
                    acc = p.chunks(2).map(|w| (w[0], w[1])).collect();
                }
            }
        }
        for (c, &(hi, lo)) in acc.iter().enumerate() {
            let addr = element(&mut b, ptr, outputs[c * words], row, 3);
            b.ins().store(mem, hi, addr, 0);
            if dd {
                let addr = element(&mut b, ptr, outputs[c * words + 1], row, 3);
                b.ins().store(mem, lo, addr, 0);
            }
        }
        let next = b.ins().iadd_imm(row, 1);
        b.ins().jump(header, &[next]);
        b.seal_block(header);

        b.switch_to_block(exit);
        b.seal_block(exit);
        b.ins().return_(&[]);
        b.finalize();
    }
    let (code, entry) = finish(module, ctx, id)?;
    // SAFETY: `entry` is the function defined above with the signature
    // `(ptr, ptr, ptr, i64, i64)` in the target's C calling convention, and the module
    // that owns it is kept alive in the returned handle.
    let entry = unsafe { std::mem::transmute::<*const u8, MatVecEntry>(entry) };
    Ok(CompiledMatVec {
        basis_dim: basis.dim,
        precision,
        complex,
        n_terms: terms.len(),
        states: basis.states,
        perm: basis.perm,
        entry,
        _code: code,
    })
}

// ---------------------------------------------------------------------------------------
// Tensor and affine kernels
// ---------------------------------------------------------------------------------------

/// `fn(input, output, scratch)`.
type BufferEntry = unsafe extern "C" fn(*const f64, *mut f64, *mut f64);

/// A tensor contraction program or affine map compiled to native code.
pub struct CompiledBuffers {
    input_len: usize,
    output_len: usize,
    scratch_len: usize,
    entry: BufferEntry,
    _code: Code,
}

unsafe impl Send for CompiledBuffers {}
unsafe impl Sync for CompiledBuffers {}

impl CompiledBuffers {
    pub fn input_len(&self) -> usize {
        self.input_len
    }

    pub fn output_len(&self) -> usize {
        self.output_len
    }

    /// The kernel's result on `input`.
    pub fn apply(&self, input: &[f64]) -> Result<Vec<f64>, JitError> {
        let mut output = vec![0.; self.output_len];
        let mut scratch = vec![0.; self.scratch_len];
        self.apply_into(input, &mut output, &mut scratch)?;
        Ok(output)
    }

    pub fn scratch_len(&self) -> usize {
        self.scratch_len
    }

    pub fn apply_into(
        &self,
        input: &[f64],
        output: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), JitError> {
        if input.len() != self.input_len
            || output.len() != self.output_len
            || scratch.len() < self.scratch_len
        {
            return Err(JitError::Buffer(format!(
                "expected {} inputs, {} outputs and at least {} scratch values",
                self.input_len, self.output_len, self.scratch_len
            )));
        }
        // SAFETY: the buffers have the lengths the function was generated for.
        unsafe { (self.entry)(input.as_ptr(), output.as_mut_ptr(), scratch.as_mut_ptr()) };
        Ok(())
    }
}

fn buffer_function() -> Result<(JITModule, cranelift_codegen::Context, FuncId, Type), JitError> {
    new_function("kernel", &|ptr| vec![ptr; 3], &[])
}

fn finish_buffers(
    module: JITModule,
    ctx: cranelift_codegen::Context,
    id: FuncId,
    lens: (usize, usize, usize),
) -> Result<CompiledBuffers, JitError> {
    let (code, entry) = finish(module, ctx, id)?;
    // SAFETY: the function has the signature `(ptr, ptr, ptr)` in the C convention, and
    // its module lives in the returned handle.
    let entry = unsafe { std::mem::transmute::<*const u8, BufferEntry>(entry) };
    Ok(CompiledBuffers {
        input_len: lens.0,
        output_len: lens.1,
        scratch_len: lens.2,
        entry,
        _code: code,
    })
}

/// Nested counted loops over `levels` (`(counter, trip count)`, outermost first), with
/// `inner` emitted in the innermost body.
fn emit_loops(
    b: &mut FunctionBuilder,
    levels: &[(Variable, i64)],
    inner: &mut dyn FnMut(&mut FunctionBuilder),
) {
    let Some((&(var, trips), rest)) = levels.split_first() else {
        inner(b);
        return;
    };
    let zero = b.ins().iconst(types::I64, 0);
    b.def_var(var, zero);
    let header = b.create_block();
    let body = b.create_block();
    let exit = b.create_block();
    b.ins().jump(header, &[]);
    b.switch_to_block(header);
    let i = b.use_var(var);
    let more = b.ins().icmp_imm(IntCC::SignedLessThan, i, trips);
    b.ins().brif(more, body, &[], exit, &[]);
    b.switch_to_block(body);
    b.seal_block(body);
    emit_loops(b, rest, inner);
    let i = b.use_var(var);
    let next = b.ins().iadd_imm(i, 1);
    b.def_var(var, next);
    b.ins().jump(header, &[]);
    b.seal_block(header);
    b.switch_to_block(exit);
    b.seal_block(exit);
}

#[derive(Clone, Copy)]
struct Level {
    trips: i64,
    strides: [i64; 3],
}

/// Base pointers of the left operand, right operand and output, each with a constant
/// element offset folded into the memory access.
#[derive(Clone, Copy)]
struct Place {
    base: [Value; 3],
    offset: [i64; 3],
}

impl Place {
    fn shifted(self, step: [i64; 3], times: i64) -> Self {
        let mut offset = self.offset;
        for x in 0..3 {
            offset[x] += step[x] * times;
        }
        Self { offset, ..self }
    }
}

/// Merges adjacent levels the three tensors traverse as one strided run, which keeps
/// the visiting order.
fn fused(levels: impl IntoIterator<Item = Level>) -> Vec<Level> {
    let mut out: Vec<Level> = Vec::new();
    for level in levels {
        if level.trips == 1 {
            continue;
        }
        if let Some(last) = out.last_mut()
            && (0..3).all(|x| last.strides[x] == level.strides[x] * level.trips)
        {
            last.trips *= level.trips;
            last.strides = level.strides;
            continue;
        }
        out.push(level);
    }
    out
}

/// Fully unrolls the innermost levels while their combined trip count stays small.
fn unrolled(levels: Vec<Level>) -> Vec<(Level, bool)> {
    let mut inner = 1;
    let mut flags = vec![false; levels.len()];
    for (flag, level) in flags.iter_mut().zip(&levels).rev() {
        if inner * level.trips > 8 {
            break;
        }
        inner *= level.trips;
        *flag = true;
    }
    levels.into_iter().zip(flags).collect()
}

type Emit<'a> = dyn FnMut(&mut TensorEmitter, &mut FunctionBuilder, Place) + 'a;

struct TensorEmitter {
    ptr: Type,
    next: u32,
    scalar: MemFlags,
    vector: MemFlags,
}

impl TensorEmitter {
    fn var(&mut self, b: &mut FunctionBuilder, ty: Type) -> Variable {
        let v = Variable::from_u32(self.next);
        self.next += 1;
        b.declare_var(v, ty);
        v
    }

    fn address(&self, b: &mut FunctionBuilder, place: Place, x: usize, extra: i64) -> (Value, i32) {
        let bytes = (place.offset[x] + extra) * 8;
        match i32::try_from(bytes) {
            Ok(offset) => (place.base[x], offset),
            Err(_) => (b.ins().iadd_imm(place.base[x], bytes), 0),
        }
    }

    fn load(&self, b: &mut FunctionBuilder, ty: Type, place: Place, x: usize, at: i64) -> Value {
        let (base, offset) = self.address(b, place, x, at);
        let flags = if ty == types::F64 {
            self.scalar
        } else {
            self.vector
        };
        b.ins().load(ty, flags, base, offset)
    }

    fn store(&self, b: &mut FunctionBuilder, value: Value, place: Place, at: i64, vector: bool) {
        let (base, offset) = self.address(b, place, 2, at);
        let flags = if vector { self.vector } else { self.scalar };
        b.ins().store(flags, value, base, offset);
    }

    /// `trips` copies of `body`, each advanced by `step` elements: unrolled with constant
    /// offsets, or a counted loop over strength-reduced pointers.
    fn repeat(
        &mut self,
        b: &mut FunctionBuilder,
        trips: i64,
        step: [i64; 3],
        place: Place,
        unroll: bool,
        body: &mut Emit,
    ) {
        if trips <= 0 {
            return;
        }
        if trips == 1 || unroll {
            for i in 0..trips {
                body(self, b, place.shifted(step, i));
            }
            return;
        }
        let mut pointers = [None; 3];
        for x in 0..3 {
            if step[x] != 0 {
                let v = self.var(b, self.ptr);
                let start = match place.offset[x] {
                    0 => place.base[x],
                    offset => b.ins().iadd_imm(place.base[x], offset * 8),
                };
                b.def_var(v, start);
                pointers[x] = Some(v);
            }
        }
        let counter = self.var(b, types::I64);
        let zero = b.ins().iconst(types::I64, 0);
        b.def_var(counter, zero);
        let header = b.create_block();
        let block = b.create_block();
        let exit = b.create_block();
        b.ins().jump(header, &[]);
        b.switch_to_block(header);
        let i = b.use_var(counter);
        let more = b.ins().icmp_imm(IntCC::SignedLessThan, i, trips);
        b.ins().brif(more, block, &[], exit, &[]);
        b.switch_to_block(block);
        b.seal_block(block);
        let mut inner = place;
        for x in 0..3 {
            if let Some(v) = pointers[x] {
                inner.base[x] = b.use_var(v);
                inner.offset[x] = 0;
            }
        }
        body(self, b, inner);
        for x in 0..3 {
            if let Some(v) = pointers[x] {
                let p = b.use_var(v);
                let p = b.ins().iadd_imm(p, step[x] * 8);
                b.def_var(v, p);
            }
        }
        let i = b.use_var(counter);
        let next = b.ins().iadd_imm(i, 1);
        b.def_var(counter, next);
        b.ins().jump(header, &[]);
        b.seal_block(header);
        b.switch_to_block(exit);
        b.seal_block(exit);
    }

    fn nest(
        &mut self,
        b: &mut FunctionBuilder,
        levels: &[(Level, bool)],
        place: Place,
        body: &mut Emit,
    ) {
        match levels.split_first() {
            None => body(self, b, place),
            Some((&(level, unroll), rest)) => self.repeat(
                b,
                level.trips,
                level.strides,
                place,
                unroll,
                &mut |e, b, p| e.nest(b, rest, p, body),
            ),
        }
    }

    /// Full blocks of `size` coordinates in a loop, then the remainder block.
    fn blocks(
        &mut self,
        b: &mut FunctionBuilder,
        place: Place,
        dim: i64,
        size: i64,
        step: [i64; 3],
        body: &mut dyn FnMut(&mut Self, &mut FunctionBuilder, Place, i64),
    ) {
        let stride = step.map(|s| s * size);
        let full = dim / size;
        self.repeat(b, full, stride, place, false, &mut |e, b, p| {
            body(e, b, p, size)
        });
        if dim % size > 0 {
            body(self, b, place.shifted(stride, full), dim % size);
        }
    }

    /// `rows` × `lanes` output elements summed in registers over the reduction levels,
    /// lanes paired into two-wide vectors.
    #[allow(clippy::too_many_arguments)]
    fn tile(
        &mut self,
        b: &mut FunctionBuilder,
        place: Place,
        rows: i64,
        lanes: i64,
        row: [i64; 3],
        lane: [i64; 3],
        reduction: &[(Level, bool)],
    ) {
        let groups: Vec<(i64, bool)> = (0..lanes).step_by(2).map(|j| (j, j + 1 < lanes)).collect();
        let zero = b.ins().f64const(0.0);
        let zeros = b.ins().splat(types::F64X2, zero);
        let mut sums = Vec::new();
        for _ in 0..rows {
            let mut row_sums = Vec::new();
            for &(_, pair) in &groups {
                let (ty, init) = if pair {
                    (types::F64X2, zeros)
                } else {
                    (types::F64, zero)
                };
                let v = self.var(b, ty);
                b.def_var(v, init);
                row_sums.push(v);
            }
            sums.push(row_sums);
        }
        self.nest(b, reduction, place, &mut |e, b, p| {
            let mut operands: [Vec<Vec<Value>>; 2] = [Vec::new(), Vec::new()];
            for (x, values) in operands.iter_mut().enumerate() {
                let distinct = if row[x] == 0 { 1 } else { rows };
                for r in 0..distinct {
                    let at = r * row[x];
                    let step = lane[x];
                    let row_values: Vec<Value> = if step == 0 {
                        let v = e.load(b, types::F64, p, x, at);
                        let splat = groups
                            .iter()
                            .any(|g| g.1)
                            .then(|| b.ins().splat(types::F64X2, v));
                        groups
                            .iter()
                            .map(|g| if g.1 { splat.unwrap() } else { v })
                            .collect()
                    } else {
                        groups
                            .iter()
                            .map(|&(j, pair)| {
                                let at = at + j * step;
                                if !pair {
                                    e.load(b, types::F64, p, x, at)
                                } else if step == 1 {
                                    e.load(b, types::F64X2, p, x, at)
                                } else {
                                    let low = e.load(b, types::F64, p, x, at);
                                    let high = e.load(b, types::F64, p, x, at + step);
                                    let v = b.ins().scalar_to_vector(types::F64X2, low);
                                    b.ins().insertlane(v, high, 1)
                                }
                            })
                            .collect()
                    };
                    values.push(row_values);
                }
            }
            for (r, row_sums) in sums.iter().enumerate() {
                for (g, &sum) in row_sums.iter().enumerate() {
                    let left = &operands[0][if operands[0].len() == 1 { 0 } else { r }];
                    let right = &operands[1][if operands[1].len() == 1 { 0 } else { r }];
                    let product = b.ins().fmul(left[g], right[g]);
                    let s = b.use_var(sum);
                    let s = b.ins().fadd(s, product);
                    b.def_var(sum, s);
                }
            }
        });
        for (r, row_sums) in sums.iter().enumerate() {
            for (&(j, pair), &sum) in groups.iter().zip(row_sums) {
                let at = r as i64 * row[2] + j * lane[2];
                let s = b.use_var(sum);
                if !pair {
                    self.store(b, s, place, at, false);
                } else if lane[2] == 1 {
                    self.store(b, s, place, at, true);
                } else {
                    for k in 0..2u8 {
                        let v = b.ins().extractlane(s, k);
                        self.store(b, v, place, at + i64::from(k) * lane[2], false);
                    }
                }
            }
        }
    }
}

/// JIT-compile a [`TirKernel::Tensor`] contraction program: input tensors back to back,
/// intermediate results in the scratch buffer, the last result in the output. Each step
/// runs its [`weyl_tir::tensor::StepSchedule`].
pub fn compile_tensor(kernel: &TirKernel) -> Result<CompiledBuffers, JitError> {
    let TirKernel::Tensor(program) = kernel else {
        return Err(JitError::UnsupportedKernel);
    };
    compile_tensor_with_schedules(
        kernel,
        &program.schedules().map_err(JitError::InvalidKernel)?,
    )
}
pub fn compile_tensor_with_schedules(
    kernel: &TirKernel,
    schedules: &[weyl_tir::tensor::StepSchedule],
) -> Result<CompiledBuffers, JitError> {
    kernel
        .validate_numerical_shape()
        .map_err(JitError::InvalidKernel)?;
    let TirKernel::Tensor(program) = kernel else {
        return Err(JitError::UnsupportedKernel);
    };
    let invalid = JitError::InvalidKernel;
    let shapes = program.shapes().map_err(invalid)?;
    program.validate_schedules(schedules).map_err(invalid)?;
    let input_len = program.input_len().map_err(invalid)?;
    let output_len = program.output_len().map_err(invalid)?;
    let scratch_len = program.scratch_len().map_err(invalid)?;
    let dims: Vec<i64> = program.axes.iter().map(|a| a.dimension as i64).collect();
    let strides = |axes: &[usize]| -> Vec<i64> {
        program
            .strides(axes)
            .into_iter()
            .map(|s| s as i64)
            .collect()
    };

    let (module, mut ctx, id, ptr) = buffer_function()?;
    let mut vector = MemFlags::new();
    vector.set_notrap();
    let mut emitter = TensorEmitter {
        ptr,
        next: 0,
        scalar: MemFlags::trusted(),
        vector,
    };
    let mut fb_ctx = FunctionBuilderContext::new();
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        b.seal_block(entry);
        let p = b.block_params(entry).to_vec();
        let (input, output, scratch) = (p[0], p[1], p[2]);

        let mut bases = Vec::new();
        let mut offset = 0usize;
        for tensor in &program.inputs {
            bases.push(b.ins().iadd_imm(input, (offset * 8) as i64));
            offset += program.elements(&tensor.axes).map_err(invalid)?;
        }
        let mut scratch_offset = 0usize;
        for (i, step) in program.steps.iter().enumerate() {
            if i + 1 == program.steps.len() {
                bases.push(output);
            } else {
                bases.push(b.ins().iadd_imm(scratch, (scratch_offset * 8) as i64));
                scratch_offset += program.elements(&step.output.axes).map_err(invalid)?;
            }
        }

        for (si, ((step, shape), schedule)) in
            program.steps.iter().zip(&shapes).zip(schedules).enumerate()
        {
            let s = [
                strides(&shape.left.axes),
                strides(&shape.right.axes),
                strides(&shape.output.axes),
            ];
            let level = |a: usize| Level {
                trips: dims[a],
                strides: [s[0][a], s[1][a], s[2][a]],
            };
            let outer: Vec<(Level, bool)> = fused(schedule.outer.iter().map(|&a| level(a)))
                .into_iter()
                .map(|l| (l, false))
                .collect();
            let reduction = unrolled(fused(shape.reduction.iter().map(|&a| level(a))));
            let block = |tile: Option<weyl_tir::tensor::Tile>| {
                tile.map_or((1, 1, [0; 3]), |t| {
                    (dims[t.axis], t.size as i64, level(t.axis).strides)
                })
            };
            let (row_dim, m, row) = block(schedule.row);
            let (lane_dim, n, lane) = block(schedule.lane);
            let start = Place {
                base: [
                    bases[step.left],
                    bases[step.right],
                    bases[program.inputs.len() + si],
                ],
                offset: [0; 3],
            };
            emitter.nest(&mut b, &outer, start, &mut |e, b, p| {
                e.blocks(b, p, row_dim, m, row, &mut |e, b, p, rows| {
                    e.blocks(b, p, lane_dim, n, lane, &mut |e, b, p, lanes| {
                        e.tile(b, p, rows, lanes, row, lane, &reduction)
                    })
                })
            });
        }
        b.ins().return_(&[]);
        b.finalize();
    }
    finish_buffers(module, ctx, id, (input_len, output_len, scratch_len))
}

/// JIT-compile a [`TirKernel::AffineMap`]: `output[r] = offset[r] + Σ a[r][c] · input[c]`,
/// summed in column order.
pub fn compile_affine(kernel: &TirKernel) -> Result<CompiledBuffers, JitError> {
    kernel
        .validate_numerical_shape()
        .map_err(JitError::InvalidKernel)?;
    let TirKernel::AffineMap(map) = kernel else {
        return Err(JitError::UnsupportedKernel);
    };
    let (module, mut ctx, id, _) = buffer_function()?;
    let mem = MemFlags::trusted();
    let mut fb_ctx = FunctionBuilderContext::new();
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        b.seal_block(entry);
        let p = b.block_params(entry).to_vec();
        let (input, output) = (p[0], p[1]);
        for (r, (row, offset)) in map.rows.iter().zip(&map.offset).enumerate() {
            let mut sum = b.ins().f64const(offset.to_f64());
            for (column, value) in row {
                let x = b.ins().load(types::F64, mem, input, (*column * 8) as i32);
                let a = b.ins().f64const(value.to_f64());
                let product = b.ins().fmul(a, x);
                sum = b.ins().fadd(sum, product);
            }
            b.ins().store(mem, sum, output, (r * 8) as i32);
        }
        b.ins().return_(&[]);
        b.finalize();
    }
    if map.inputs.len().max(map.outputs.len()) > i32::MAX as usize / 8 {
        return Err(JitError::InvalidKernel("affine map too large".into()));
    }
    finish_buffers(module, ctx, id, (map.inputs.len(), map.outputs.len(), 0))
}

// ---------------------------------------------------------------------------------------
// Series
// ---------------------------------------------------------------------------------------

/// A JIT-compiled series evaluator: a univariate [`TirKernel::SeriesTable`] (Horner's
/// rule) or a multivariate [`TirKernel::MultiSeriesTable`] / [`TirKernel::OperatorSeries`]
/// coefficient (the ordered monomial sum of [`TirKernel::eval_multi_series_f64`]).
pub struct CompiledSeries {
    /// Number of variables the evaluator reads.
    pub arity: usize,
    entry: unsafe extern "C" fn(*const f64) -> f64,
    _code: Code,
}

unsafe impl Send for CompiledSeries {}
unsafe impl Sync for CompiledSeries {}

impl CompiledSeries {
    /// The series at `point` (one value per variable).
    pub fn eval_at(&self, point: &[f64]) -> Result<f64, JitError> {
        if point.len() != self.arity {
            return Err(JitError::Buffer(format!(
                "the series takes {} variables",
                self.arity
            )));
        }
        // SAFETY: `point` holds the `arity` values the function reads.
        Ok(unsafe { (self.entry)(point.as_ptr()) })
    }

    /// A univariate series at `x`.
    ///
    /// # Panics
    /// If the series is not univariate.
    pub fn eval(&self, x: f64) -> f64 {
        self.eval_at(&[x]).expect("univariate series")
    }
}

/// Exponents above this are a counted loop rather than unrolled multiplications.
const UNROLL: u32 = 16;

/// JIT-compile a series kernel.
pub fn compile_series(kernel: &TirKernel) -> Result<CompiledSeries, JitError> {
    kernel
        .validate_numerical_shape()
        .map_err(JitError::InvalidKernel)?;
    let (module, mut ctx, id, _) = new_function("series", &|ptr| vec![ptr], &[types::F64])?;
    let mem = MemFlags::trusted();
    let mut fb_ctx = FunctionBuilderContext::new();
    let arity;
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        b.seal_block(entry);
        let point = b.block_params(entry)[0];
        let result = match kernel {
            TirKernel::SeriesTable { coeffs, .. } => {
                arity = 1;
                let x = b.ins().load(types::F64, mem, point, 0);
                let mut acc = b.ins().f64const(0.0);
                for c in coeffs.iter().rev() {
                    let cf = b.ins().f64const(c.to_f64());
                    let prod = b.ins().fmul(acc, x);
                    acc = b.ins().fadd(prod, cf);
                }
                acc
            }
            TirKernel::MultiSeriesTable { vars, terms, .. }
            | TirKernel::OperatorSeries { vars, terms, .. } => {
                arity = vars.len();
                if arity > i32::MAX as usize / 8 {
                    return Err(JitError::InvalidKernel("too many series variables".into()));
                }
                let xs: Vec<Value> = (0..arity)
                    .map(|i| b.ins().load(types::F64, mem, point, (i * 8) as i32))
                    .collect();
                let product = Variable::from_u32(0);
                let counter = Variable::from_u32(1);
                b.declare_var(product, types::F64);
                b.declare_var(counter, types::I64);
                let mut sum = b.ins().f64const(0.0);
                for (exponents, coefficient) in terms {
                    let one = b.ins().f64const(1.0);
                    b.def_var(product, one);
                    for (&exponent, &x) in exponents.iter().zip(&xs) {
                        if exponent <= UNROLL {
                            for _ in 0..exponent {
                                let p = b.use_var(product);
                                let p = b.ins().fmul(p, x);
                                b.def_var(product, p);
                            }
                        } else {
                            emit_loops(&mut b, &[(counter, i64::from(exponent))], &mut |b| {
                                let p = b.use_var(product);
                                let p = b.ins().fmul(p, x);
                                b.def_var(product, p);
                            });
                        }
                    }
                    let c = b.ins().f64const(coefficient.to_f64());
                    let p = b.use_var(product);
                    let term = b.ins().fmul(c, p);
                    sum = b.ins().fadd(sum, term);
                }
                sum
            }
            _ => return Err(JitError::UnsupportedKernel),
        };
        b.ins().return_(&[result]);
        b.finalize();
    }
    let (code, entry) = finish(module, ctx, id)?;
    // SAFETY: the function has the signature `(ptr) -> f64` in the C convention, and its
    // module lives in the returned handle.
    let entry =
        unsafe { std::mem::transmute::<*const u8, unsafe extern "C" fn(*const f64) -> f64>(entry) };
    Ok(CompiledSeries {
        arity,
        entry,
        _code: code,
    })
}

// ---------------------------------------------------------------------------------------
// Any kernel
// ---------------------------------------------------------------------------------------

/// Any [`TirKernel`] compiled to native code.
pub enum Compiled {
    MatVec(CompiledMatVec),
    Buffers(CompiledBuffers),
    Series(CompiledSeries),
}

impl Compiled {
    /// The kernel on a flat input, in the buffer layout of [`weyl_tir::KernelExport`]:
    /// `MatVec` planes, tensor inputs back to back, affine inputs, or a series point;
    /// a series returns one value.
    pub fn apply(&self, input: &[f64]) -> Result<Vec<f64>, JitError> {
        match self {
            Self::MatVec(k) => k.apply(input),
            Self::Buffers(k) => k.apply(input),
            Self::Series(k) => Ok(vec![k.eval_at(input)?]),
        }
    }
}

/// JIT-compile any numerical [`TirKernel`].
pub fn compile(kernel: &TirKernel) -> Result<Compiled, JitError> {
    Ok(match kernel {
        TirKernel::MatVec { .. } => Compiled::MatVec(compile_matvec(kernel)?),
        TirKernel::Tensor(_) => Compiled::Buffers(compile_tensor(kernel)?),
        TirKernel::AffineMap(_) => Compiled::Buffers(compile_affine(kernel)?),
        TirKernel::SeriesTable { .. }
        | TirKernel::MultiSeriesTable { .. }
        | TirKernel::OperatorSeries { .. } => Compiled::Series(compile_series(kernel)?),
    })
}

#[cfg(test)]
mod tests {
    use weyl_canonical::PauliWord;
    use weyl_num::Rational;
    use weyl_tir::tensor::{Axis, Contraction, Tensor, TensorProgram};
    use weyl_tir::{PauliTerm, SectorBasis, affine::AffineMap};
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

    fn dds(n: usize, seed: u64) -> Vec<Dd> {
        values(n, seed)
            .iter()
            .zip(values(n, seed ^ 0xABCD))
            .map(|(h, l)| Dd::from_f64(*h) + Dd::from_f64(l * 1e-17))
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

    /// A Hermitian kernel with imaginary words: single `Y`s and an `X Y` string.
    fn complex_kernel(basis: SectorBasis, precision: Precision) -> TirKernel {
        use PauliAxis::{X, Y, Z};
        TirKernel::MatVec {
            basis,
            terms: vec![
                term((1, 3), Phase::One, &[(0, Y)]),
                term((-2, 7), Phase::One, &[(1, X), (2, Y)]),
                term((5, 11), Phase::One, &[(0, Z), (1, Z)]),
                term((3, 13), Phase::MinusOne, &[(2, Y), (0, Z)]),
                term((1, 5), Phase::One, &[]),
            ],
            precision,
        }
    }

    /// The same sum in `Dd`, term by term in kernel order, over complex planes.
    fn dd_reference(k: &TirKernel, states: &[u64], re: &[Dd], im: &[Dd]) -> (Vec<Dd>, Vec<Dd>) {
        let (_, _, terms) = lower_terms(k).unwrap();
        let index: std::collections::HashMap<u64, usize> =
            states.iter().enumerate().map(|(i, &s)| (s, i)).collect();
        let mut out = (vec![Dd::ZERO; states.len()], vec![Dd::ZERO; states.len()]);
        for (row, &b) in states.iter().enumerate() {
            let (mut acc_re, mut acc_im) = (Dd::ZERO, Dd::ZERO);
            for t in &terms {
                let ket = b ^ t.flip as u64;
                let Some(&col) = index.get(&ket) else {
                    continue;
                };
                let sign = |v: Dd| {
                    if (ket & t.sign_mask as u64).count_ones() % 2 == 1 {
                        -v
                    } else {
                        v
                    }
                };
                let (ar, ai) = (sign(re[col]), sign(im[col]));
                let (dr, di) = if t.imaginary {
                    (-(t.coeff * ai), t.coeff * ar)
                } else {
                    (t.coeff * ar, t.coeff * ai)
                };
                acc_re = acc_re + dr;
                acc_im = acc_im + di;
            }
            out.0[row] = acc_re;
            out.1[row] = acc_im;
        }
        out
    }

    fn bits(v: &[Dd]) -> Vec<(u64, u64)> {
        v.iter().map(|d| (d.hi.to_bits(), d.lo.to_bits())).collect()
    }

    #[test]
    fn compiled_kernel_matches_the_interpreter_bit_for_bit() {
        // Small enough for one thread, and large enough for several.
        for n in [5u32, 18] {
            let k = kernel(n, Precision::F64);
            let compiled = compile_matvec(&k).unwrap();
            assert_eq!(compiled.basis_dim, 1 << n);
            assert_eq!(compiled.n_terms, 7);
            assert_eq!(compiled.planes(), 1);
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
        assert_eq!(compiled.planes(), 2);
        let input = dds(1 << n, 7);
        let mut out = vec![Dd::ZERO; 1 << n];
        compiled.apply_dd(&input, &mut out);
        let states: Vec<u64> = (0..1u64 << n).collect();
        let zero = vec![Dd::ZERO; 1 << n];
        let (reference, _) = dd_reference(&k, &states, &input, &zero);
        assert_eq!(bits(&out), bits(&reference));
        // And it carries more than a double: against the f64 kernel the low word matters.
        assert!(out.iter().any(|d| d.lo != 0.0));
        // The flat planar layout is the same computation.
        let flat: Vec<f64> = input
            .iter()
            .map(|d| d.hi)
            .chain(input.iter().map(|d| d.lo))
            .collect();
        let flat_out = compiled.apply(&flat).unwrap();
        assert_eq!(
            flat_out[..1 << n],
            out.iter().map(|d| d.hi).collect::<Vec<_>>()[..]
        );
    }

    #[test]
    fn complex_kernels_match_their_reference_in_both_precisions() {
        let n = 4u32;
        let sector = SectorBasis {
            n_qubits: n,
            label: "sample".into(),
            states: vec![0, 1, 2, 3, 5, 6, 9, 12, 15],
        };
        for basis in [SectorBasis::full(n), sector] {
            let states = basis.states.clone();
            let dim = states.len();
            // Double-double: bit for bit against `Dd`.
            let k = complex_kernel(basis.clone(), Precision::DoubleDouble);
            let compiled = compile_matvec(&k).unwrap();
            assert!(compiled.is_complex());
            assert_eq!(compiled.planes(), k.matvec_planes().unwrap());
            let (re, im) = (dds(dim, 3), dds(dim, 5));
            let (mut out_re, mut out_im) = (vec![Dd::ZERO; dim], vec![Dd::ZERO; dim]);
            compiled.apply_complex_dd(&re, &im, &mut out_re, &mut out_im);
            let (ref_re, ref_im) = dd_reference(&k, &states, &re, &im);
            assert_eq!(bits(&out_re), bits(&ref_re));
            assert_eq!(bits(&out_im), bits(&ref_im));

            // f64: the same sum in doubles.
            let k = complex_kernel(basis, Precision::F64);
            let compiled = compile_matvec(&k).unwrap();
            assert_eq!(compiled.planes(), 2);
            let (re, im) = (values(dim, 3), values(dim, 5));
            let (mut out_re, mut out_im) = (vec![0.0; dim], vec![0.0; dim]);
            compiled.apply_complex_f64(&re, &im, &mut out_re, &mut out_im);
            let lift = |v: &[f64]| v.iter().map(|x| Dd::from_f64(*x)).collect::<Vec<_>>();
            let (ref_re, ref_im) = dd_reference(&k, &states, &lift(&re), &lift(&im));
            for (got, want) in out_re
                .iter()
                .chain(&out_im)
                .zip(ref_re.iter().chain(&ref_im))
            {
                assert!((got - want.to_f64()).abs() < 1e-15, "{got} vs {want:?}");
            }
        }

        // σ^y on one qubit: Y|0⟩ = i|1⟩, Y|1⟩ = −i|0⟩.
        let y = TirKernel::MatVec {
            basis: SectorBasis::full(1),
            terms: vec![term((1, 1), Phase::One, &[(0, PauliAxis::Y)])],
            precision: Precision::F64,
        };
        let compiled = compile_matvec(&y).unwrap();
        let (mut out_re, mut out_im) = (vec![0.0; 2], vec![0.0; 2]);
        compiled.apply_complex_f64(&[1.0, 0.0], &[0.0, 0.0], &mut out_re, &mut out_im);
        assert_eq!(out_re, [0.0, 0.0]);
        assert_eq!(out_im, [0.0, 1.0]);
        assert!(y.apply_matvec_f64(&[0.0; 2]).is_none());
        assert!(compile_matvec(&y).unwrap().apply(&[0.0; 3]).is_err());
    }

    #[test]
    fn sixty_four_qubit_sectors_compile() {
        use PauliAxis::{X, Z};
        let top = 1u64 << 63;
        let basis = SectorBasis {
            n_qubits: 64,
            label: "edge".into(),
            states: vec![0, 1, top, top | 1],
        };
        let k = TirKernel::MatVec {
            basis: basis.clone(),
            terms: vec![
                term((1, 2), Phase::One, &[(63, X)]),
                term((1, 3), Phase::One, &[(63, Z), (0, Z)]),
                term((1, 1), Phase::One, &[(62, X)]),
            ],
            precision: Precision::F64,
        };
        let compiled = compile_matvec(&k).unwrap();
        let input = [1.0, 2.0, 3.0, 4.0];
        let mut out = [0.0; 4];
        compiled.apply_f64(&input, &mut out);
        assert_eq!(out.to_vec(), k.apply_matvec_f64(&input).unwrap());
        // X₆₃ swaps 0 ↔ 2⁶³ and 1 ↔ 2⁶³+1; Z₆₃Z₀ is +1, −1, −1, +1.
        assert_eq!(
            out,
            [1.5 + 1.0 / 3.0, 2.0 - 2.0 / 3.0, 0.5 - 1.0, 1.0 + 4.0 / 3.0]
        );
    }

    #[test]
    fn zero_coefficients_and_empty_operators_contribute_nothing() {
        let zero = TirKernel::MatVec {
            basis: SectorBasis::full(4),
            terms: vec![term((0, 1), Phase::One, &[(3, PauliAxis::Y)])],
            precision: Precision::F64,
        };
        let compiled = compile_matvec(&zero).unwrap();
        assert_eq!((compiled.n_terms(), compiled.planes()), (0, 1));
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

    #[test]
    fn tensor_programs_match_the_evaluator_bit_for_bit() {
        let axis = |name: &str, dimension| Axis {
            name: name.into(),
            dimension,
        };
        let tensor = |name: &str, axes: &[usize]| Tensor {
            name: name.into(),
            axes: axes.to_vec(),
        };
        // T[i,l] = Σ_{j,k} A[i,j,k] B[k,j] ; then U[l,i] = Σ T[i,m] C[m,l] (a transpose).
        let program = TensorProgram {
            name: "chain".into(),
            axes: vec![
                axis("i", 3),
                axis("j", 4),
                axis("k", 5),
                axis("m", 2),
                axis("l", 3),
            ],
            inputs: vec![
                tensor("A", &[0, 1, 2]),
                tensor("B", &[2, 1, 3]),
                tensor("C", &[3, 4]),
            ],
            steps: vec![
                Contraction {
                    left: 0,
                    right: 1,
                    output: tensor("T", &[0, 3]),
                },
                Contraction {
                    left: 3,
                    right: 2,
                    output: tensor("U", &[4, 0]),
                },
            ],
            err: Err::exact(),
        };
        let k = TirKernel::Tensor(program.clone());
        let compiled = compile_tensor(&k).unwrap();
        let input = values(program.input_len().unwrap(), 17);
        let mut got = vec![f64::NAN; compiled.output_len()];
        let mut scratch = vec![f64::NAN; compiled.scratch_len()];
        compiled.apply_into(&input, &mut got, &mut scratch).unwrap();
        let want = program.evaluate(&input).unwrap();
        assert_eq!(
            got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert!(compiled.apply(&input[1..]).is_err());
        assert!(matches!(
            compile_matvec(&k),
            Err(JitError::UnsupportedKernel)
        ));
    }

    #[test]
    fn affine_maps_and_series_match_their_evaluators_bit_for_bit() {
        let r = |n, d| Rational::new_i64(n, d).unwrap();
        let map = AffineMap {
            name: "map".into(),
            parameters: Default::default(),
            inputs: vec!["x".into(), "y".into(), "z".into()],
            outputs: vec!["u".into(), "v".into()],
            rows: vec![
                [(0, r(1, 3)), (2, r(-5, 7))].into_iter().collect(),
                [(1, r(2, 9))].into_iter().collect(),
            ],
            offset: vec![r(1, 10), r(-3, 11)],
            err: Err::exact(),
            sdp: None,
        };
        let input = values(3, 23);
        let got = compile(&TirKernel::AffineMap(map.clone()))
            .unwrap()
            .apply(&input)
            .unwrap();
        assert_eq!(got, map.evaluate(&input).unwrap());

        // 1 + 2x + 3x² at x = 1/2.
        let poly = TirKernel::SeriesTable {
            var: "x".into(),
            coeffs: vec![r(1, 1), r(2, 1), r(3, 1)],
            err: Err::exact(),
        };
        assert_eq!(compile_series(&poly).unwrap().eval(0.5), 2.75);
        assert_eq!(
            compile_series(&poly).unwrap().eval(0.3),
            poly.eval_series_f64(0.3).unwrap()
        );

        // Multivariate, with an exponent past the unrolled range.
        let multi = TirKernel::multi_series(
            vec!["a".into(), "b".into()],
            [
                (vec![0, 0], r(1, 3)),
                (vec![1, 2], r(-2, 5)),
                (vec![40, 1], r(7, 3)),
                (vec![3, 0], r(1, 7)),
            ],
            Err::exact(),
        );
        let compiled = compile_series(&multi).unwrap();
        assert_eq!(compiled.arity, 2);
        for point in [[0.9, -0.7], [1.01, 0.3]] {
            assert_eq!(
                compiled.eval_at(&point).unwrap().to_bits(),
                multi.eval_multi_series_f64(&point).unwrap().to_bits()
            );
        }
        assert!(compiled.eval_at(&[1.0]).is_err());
    }
}

#[cfg(test)]
mod mpo;
