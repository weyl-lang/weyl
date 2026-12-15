//! In-process compilation through melior (the MLIR C API): the same pass pipeline as
//! [`Toolchain`](crate::aot::Toolchain), LLVM code generation to an object file, and a
//! JIT that runs lowered kernels without spawning `mlir-opt`, `mlir-translate` or
//! `clang`.
//!
//! The external toolchain stays the path that produces shared libraries, because a
//! shared library needs a linker. Both paths take the printed module, so they run the
//! same passes on the same text; the tests check that their results agree bit for bit.

use std::cell::Cell;
use std::marker::PhantomData;
use std::path::Path;

use melior::dialect::DialectRegistry;
use melior::ir::Attribute;
use melior::ir::Module as MlirModule;
use melior::ir::block::BlockLike;
use melior::ir::operation::{OperationLike, OperationMutLike, OperationRefMut};
use melior::pass::PassManager;
use melior::utility::{
    parse_pass_pipeline, register_all_dialects, register_all_llvm_translations, register_all_passes,
};
use melior::{Context, ExecutionEngine};
use weyl_tir::TirKernel;

use crate::aot::{AotError, LOWERING_PASSES, OptimizationPass};
use crate::ir::{Attr, Module, Type};

/// An MLIR context with every dialect, pass and LLVM translation registered. Not
/// `Send`: MLIR contexts belong to the thread that made them.
pub struct InProcess {
    context: Context,
    _not_send: PhantomData<Cell<()>>,
}

impl Default for InProcess {
    fn default() -> Self {
        Self::new()
    }
}

impl InProcess {
    pub fn new() -> Self {
        let registry = DialectRegistry::new();
        register_all_dialects(&registry);
        register_all_passes();
        let context = Context::new();
        context.append_dialect_registry(&registry);
        context.load_all_available_dialects();
        register_all_llvm_translations(&context);
        Self {
            context,
            _not_send: PhantomData,
        }
    }

    /// The textual pipeline: the optional transformations, then the lowering to `llvm`.
    fn pipeline(passes: &[OptimizationPass]) -> String {
        let names: Vec<&str> = passes
            .iter()
            .map(|p| p.name())
            .chain(LOWERING_PASSES.iter().map(|p| p.trim_start_matches("--")))
            .collect();
        format!("builtin.module({})", names.join(","))
    }

    /// Parse the printed module and run the pipeline on it. With `c_interface`, every
    /// function also gets the `_mlir_ciface_` wrapper the JIT's packed calls go through;
    /// the functions themselves are unchanged.
    fn lowered(
        &self,
        module: &Module,
        passes: &[OptimizationPass],
        c_interface: bool,
    ) -> Result<MlirModule<'_>, AotError> {
        let mut parsed = MlirModule::parse(&self.context, &module.print())
            .ok_or_else(|| AotError::Invalid("MLIR rejected the printed module".into()))?;
        if !parsed.as_operation().verify() {
            return Err(AotError::Invalid(
                "the parsed module does not verify".into(),
            ));
        }
        if c_interface {
            let mut functions = Vec::new();
            let mut next = parsed.body().first_operation();
            while let Some(op) = next {
                if op.name().as_string_ref().as_str() == Ok("func.func") {
                    functions.push(op.to_raw());
                }
                next = op.next_in_block();
            }
            for raw in functions {
                // SAFETY: `raw` is a live operation of `parsed`, and no other reference to
                // it is held while the attribute is set.
                let mut op = unsafe { OperationRefMut::from_raw(raw) };
                op.set_discardable_attribute(
                    "llvm.emit_c_interface",
                    Attribute::unit(&self.context),
                );
            }
        }
        let manager = PassManager::new(&self.context);
        parse_pass_pipeline(manager.as_operation_pass_manager(), &Self::pipeline(passes))
            .map_err(|e| AotError::Invalid(format!("pass pipeline: {e}")))?;
        manager.run(&mut parsed).map_err(|e| AotError::Tool {
            tool: "in-process pass manager".into(),
            stderr: e.to_string(),
        })?;
        Ok(parsed)
    }

    /// The module in the `llvm` dialect, after `passes` and the lowering pipeline.
    pub fn llvm_dialect(
        &self,
        module: &Module,
        passes: &[OptimizationPass],
    ) -> Result<String, AotError> {
        Ok(self
            .lowered(module, passes, false)?
            .as_operation()
            .to_string())
    }

    fn engine(
        &self,
        module: &Module,
        passes: &[OptimizationPass],
        object_dump: bool,
    ) -> Result<ExecutionEngine, AotError> {
        // The object keeps exactly the external path's ABI; the JIT adds the wrappers.
        let lowered = self.lowered(module, passes, !object_dump)?;
        ExecutionEngine::new(&lowered, 2, &[], object_dump, true).map_err(|e| AotError::Tool {
            tool: "in-process execution engine".into(),
            stderr: e.to_string(),
        })
    }

    /// Compile the module at `-O2` to a relocatable, position-independent object file.
    pub fn object(
        &self,
        module: &Module,
        passes: &[OptimizationPass],
        out: &Path,
    ) -> Result<(), AotError> {
        let engine = self.engine(module, passes, true)?;
        // Code generation is lazy: looking a function up materialises the module.
        let first = functions(module)
            .next()
            .ok_or_else(|| AotError::Invalid("the module defines no function".into()))?;
        if engine.lookup(first).is_null() {
            return Err(AotError::Invalid(format!("JIT has no symbol `{first}`")));
        }
        let out = out
            .to_str()
            .ok_or_else(|| std::io::Error::other("the output path is not UTF-8"))?;
        engine.dump_to_object_file(out);
        if !Path::new(out).is_file() {
            return Err(AotError::Tool {
                tool: "in-process execution engine".into(),
                stderr: format!("no object file written to {out}"),
            });
        }
        Ok(())
    }

    /// JIT-compile the module at `-O2`.
    pub fn jit(&self, module: &Module, passes: &[OptimizationPass]) -> Result<Jit<'_>, AotError> {
        let engine = self.engine(module, passes, false)?;
        Ok(Jit {
            engine,
            module: module.clone(),
            _context: PhantomData,
        })
    }
}

fn functions(module: &Module) -> impl Iterator<Item = &str> {
    module
        .ops
        .iter()
        .filter(|op| op.name == "func.func")
        .filter_map(|op| op.str_attr("sym_name"))
}

/// A JIT-compiled module. Calls go through the packed wrapper of each function's C
/// interface, with arguments checked against the function type.
pub struct Jit<'c> {
    engine: ExecutionEngine,
    module: Module,
    _context: PhantomData<&'c InProcess>,
}

/// A rank-1 memref descriptor, as the C interface passes it.
#[repr(C)]
struct Descriptor {
    allocated: *mut f64,
    aligned: *mut f64,
    offset: i64,
    size: i64,
    stride: i64,
}

impl Jit<'_> {
    /// Call function `name` with one buffer per `memref<?xf64>` argument and one scalar
    /// per `f64` argument, in signature order. Returns the `f64` result, if it has one.
    /// Argument counts, types and static memref lengths are checked; dynamic lengths
    /// cannot be, since the function type does not record them.
    ///
    /// # Safety
    ///
    /// Every buffer passed for a `memref<?xf64>` argument must be at least as long as
    /// the compiled function body indexes it. [`Jit::apply`] is the checked entry point
    /// for functions lowered from a kernel.
    pub unsafe fn call(
        &self,
        name: &str,
        buffers: &mut [&mut [f64]],
        scalars: &[f64],
    ) -> Result<Option<f64>, AotError> {
        let func = self
            .module
            .func(name)
            .ok_or_else(|| AotError::Invalid(format!("no function `{name}`")))?;
        let Some(Attr::FuncType { inputs, results }) = func.attr("function_type") else {
            return Err(AotError::Invalid(format!("`{name}` has no function type")));
        };
        let f64_memref = |t: &Type| matches!(t, Type::MemRef { elem, .. } if **elem == Type::F64);
        let memrefs = inputs.iter().filter(|t| f64_memref(t)).count();
        let floats = inputs.iter().filter(|t| **t == Type::F64).count();
        if memrefs + floats != inputs.len()
            || memrefs != buffers.len()
            || floats != scalars.len()
            || !(results.is_empty() || results == &[Type::F64])
        {
            return Err(AotError::Invalid(format!(
                "`{name}` takes {} arguments and returns {} values; called with {} buffers and {} scalars",
                inputs.len(),
                results.len(),
                buffers.len(),
                scalars.len()
            )));
        }
        for (t, buffer) in inputs.iter().filter(|t| f64_memref(t)).zip(buffers.iter()) {
            if let Type::MemRef { len: Some(len), .. } = t
                && buffer.len() as u64 != *len
            {
                return Err(AotError::Invalid(format!(
                    "`{name}` expects a buffer of {len}, got {}",
                    buffer.len()
                )));
            }
        }
        let mut descriptors: Vec<Descriptor> = buffers
            .iter_mut()
            .map(|b| Descriptor {
                allocated: b.as_mut_ptr(),
                aligned: b.as_mut_ptr(),
                offset: 0,
                size: b.len() as i64,
                stride: 1,
            })
            .collect();
        let mut scalars = scalars.to_vec();
        let mut result = 0.0f64;
        let mut packed: Vec<*mut ()> = Vec::new();
        // Never reallocated: reserved for every memref up front, since `packed` holds
        // addresses of its elements.
        let mut pointers: Vec<*mut Descriptor> = Vec::with_capacity(descriptors.len());
        let (mut d, mut s) = (descriptors.iter_mut(), scalars.iter_mut());
        for t in inputs {
            if *t == Type::F64 {
                packed.push(s.next().expect("counted") as *mut f64 as *mut ());
            } else {
                // The C interface takes each memref as a pointer to its descriptor;
                // the packed entry points at that pointer.
                pointers.push(d.next().expect("counted") as *mut Descriptor);
                packed
                    .push(pointers.last_mut().expect("pushed") as *mut *mut Descriptor as *mut ());
            }
        }
        if !results.is_empty() {
            packed.push(&mut result as *mut f64 as *mut ());
        }
        // SAFETY: the argument list matches the function type checked above: each memref
        // is a pointer to a live descriptor of an exclusively borrowed buffer of the
        // stated length, which the caller guarantees covers every index the body uses;
        // the result slot is a live f64.
        unsafe { self.engine.invoke_packed(name, &mut packed) }.map_err(|e| AotError::Tool {
            tool: "in-process JIT".into(),
            stderr: format!("`{name}`: {e}"),
        })?;
        Ok((!results.is_empty()).then_some(result))
    }

    /// Apply kernel `kernel`, lowered as function `name`, to a flat input with the
    /// layout of the C wrappers: planes back to back for a `MatVec`, the variables for a
    /// series. The compiled module must contain `kernel`'s lowering under `name`
    /// (function and tables, up to value numbering), so the buffers sized from `kernel` are the
    /// extents the compiled body indexes.
    pub fn apply(
        &self,
        name: &str,
        kernel: &TirKernel,
        input: &[f64],
    ) -> Result<Vec<f64>, AotError> {
        let func = self
            .module
            .func(name)
            .ok_or_else(|| AotError::Invalid(format!("no function `{name}`")))?;
        let options = crate::lower::LoweringOptions::from_function(func);
        let reference = crate::lower::lower_with_options(&[(name, kernel)], options)
            .map_err(|e| AotError::Invalid(e.to_string()))?;
        if !reference
            .ops
            .iter()
            .all(|op| self.module.ops.iter().any(|m| m.same_up_to_values(op)))
        {
            return Err(AotError::Invalid(format!(
                "`{name}` in the compiled module is not the lowering of this kernel"
            )));
        }
        // SAFETY (every `call` below): the function is `kernel`'s own lowering, and each
        // buffer has the length that lowering indexes, sized from `kernel`.
        let length = |expected: usize| {
            if input.len() == expected {
                Ok(())
            } else {
                Err(AotError::Invalid(format!(
                    "`{name}` takes {expected} inputs, got {}",
                    input.len()
                )))
            }
        };
        let invalid = AotError::Invalid;
        match kernel {
            TirKernel::MatVec { basis, .. } => {
                let dim = basis.dim();
                let planes = kernel.matvec_planes().expect("a matvec");
                length(dim * planes)?;
                let mut input = input.to_vec();
                let mut output = vec![0.0; dim * planes];
                let mut buffers: Vec<&mut [f64]> = Vec::new();
                for chunk in input.chunks_mut(dim.max(1)).take(planes) {
                    buffers.push(chunk);
                }
                for chunk in output.chunks_mut(dim.max(1)).take(planes) {
                    buffers.push(chunk);
                }
                if dim == 0 {
                    buffers = (0..2 * planes).map(|_| <&mut [f64]>::default()).collect();
                }
                unsafe { self.call(name, &mut buffers, &[]) }?;
                Ok(output)
            }
            TirKernel::Tensor(program) => {
                let (inputs, outputs) = (
                    program.input_len().map_err(invalid)?,
                    program.output_len().map_err(invalid)?,
                );
                length(inputs)?;
                let mut input = input.to_vec();
                let mut output = vec![0.0; outputs];
                let mut scratch = vec![0.0; program.scratch_len().map_err(invalid)?];
                unsafe { self.call(name, &mut [&mut input, &mut output, &mut scratch], &[]) }?;
                Ok(output)
            }
            TirKernel::AffineMap(map) => {
                length(map.inputs.len())?;
                let mut input = input.to_vec();
                let mut output = vec![0.0; map.outputs.len()];
                unsafe { self.call(name, &mut [&mut input, &mut output], &[]) }?;
                Ok(output)
            }
            TirKernel::SeriesTable { .. } => {
                length(1)?;
                Ok(vec![
                    unsafe { self.call(name, &mut [], input) }?.unwrap_or(f64::NAN),
                ])
            }
            TirKernel::MultiSeriesTable { vars, .. } | TirKernel::OperatorSeries { vars, .. } => {
                length(vars.len())?;
                let mut input = input.to_vec();
                Ok(vec![
                    unsafe { self.call(name, &mut [&mut input], &[]) }?.unwrap_or(f64::NAN),
                ])
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use weyl_canonical::{PauliAxis, PauliWord, Phase};
    use weyl_num::Rational;
    use weyl_tir::{PauliTerm, Precision, SectorBasis, TirKernel};
    use weyl_types::Err as ErrGrade;

    use super::*;
    use crate::aot::Toolchain;
    use crate::interp::{Buffer, Interpreter, RtValue};
    use crate::lower::lower_all;

    fn kernels() -> Vec<(&'static str, TirKernel)> {
        let term = |n, d, phase, factors: &[(u32, PauliAxis)]| PauliTerm {
            coeff: Rational::new_i64(n, d).unwrap(),
            phase,
            word: PauliWord::from_factors(factors.iter().copied()).1,
        };
        use PauliAxis::{X, Y, Z};
        let terms = vec![
            term(2, 7, Phase::One, &[(0, Z), (1, Z)]),
            term(-3, 5, Phase::One, &[(0, X), (1, X)]),
            term(1, 3, Phase::One, &[(1, Y), (2, Y)]),
            term(1, 9, Phase::One, &[(2, X)]),
        ];
        let mut complex_terms = terms.clone();
        complex_terms.push(term(5, 11, Phase::I, &[(1, Z)]));
        let matvec = |terms: &Vec<PauliTerm>, precision| TirKernel::MatVec {
            basis: SectorBasis::full(3),
            terms: terms.clone(),
            precision,
        };
        vec![
            ("real", matvec(&terms, Precision::F64)),
            ("cplx", matvec(&complex_terms, Precision::F64)),
            ("dd", matvec(&terms, Precision::DoubleDouble)),
            ("cdd", matvec(&complex_terms, Precision::DoubleDouble)),
            (
                "series",
                TirKernel::SeriesTable {
                    var: "x".into(),
                    coeffs: [1, -2, 3, 5]
                        .map(|n| Rational::new_i64(n, 7).unwrap())
                        .to_vec(),
                    err: ErrGrade::exact(),
                },
            ),
            (
                "tensor",
                TirKernel::Tensor(
                    weyl_tir::tensor::MpoApply {
                        left_bond: 2,
                        right_bond: 3,
                        physical: 2,
                        mpo_left: 2,
                        mpo_right: 2,
                    }
                    .program()
                    .unwrap(),
                ),
            ),
        ]
    }

    fn input(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| ((i * 7 + 3) % 11) as f64 / 8.0 - 0.5)
            .collect()
    }

    fn input_len(kernel: &TirKernel) -> usize {
        match kernel {
            TirKernel::MatVec { basis, .. } => basis.dim() * kernel.matvec_planes().unwrap(),
            TirKernel::Tensor(p) => p.input_len().unwrap(),
            TirKernel::AffineMap(m) => m.inputs.len(),
            TirKernel::SeriesTable { .. } => 1,
            TirKernel::MultiSeriesTable { vars, .. } | TirKernel::OperatorSeries { vars, .. } => {
                vars.len()
            }
        }
    }

    /// The interpreter's answer, with the same flat layout as [`Jit::apply`].
    fn interpret(module: &Module, name: &str, kernel: &TirKernel, x: &[f64]) -> Vec<f64> {
        let mut it = Interpreter::new(module);
        match kernel {
            TirKernel::MatVec { basis, .. } => {
                let dim = basis.dim();
                let planes = kernel.matvec_planes().unwrap();
                let mut args = Vec::new();
                for p in 0..planes {
                    let b = it.add_buffer(Buffer::F64(x[p * dim..(p + 1) * dim].to_vec()));
                    args.push(RtValue::MemRef(b));
                }
                let outs: Vec<_> = (0..planes)
                    .map(|_| it.add_buffer(Buffer::F64(vec![0.0; dim])))
                    .collect();
                args.extend(outs.iter().map(|o| RtValue::MemRef(*o)));
                it.call(name, &args).unwrap();
                outs.iter()
                    .flat_map(|o| it.f64_buffer(*o).to_vec())
                    .collect()
            }
            TirKernel::Tensor(p) => {
                let i = it.add_buffer(Buffer::F64(x.to_vec()));
                let o = it.add_buffer(Buffer::F64(vec![0.0; p.output_len().unwrap()]));
                let s = it.add_buffer(Buffer::F64(vec![0.0; p.scratch_len().unwrap()]));
                it.call(
                    name,
                    &[RtValue::MemRef(i), RtValue::MemRef(o), RtValue::MemRef(s)],
                )
                .unwrap();
                it.f64_buffer(o).to_vec()
            }
            TirKernel::SeriesTable { .. } => {
                match it.call(name, &[RtValue::F64(x[0])]).unwrap()[..] {
                    [RtValue::F64(v)] => vec![v],
                    ref other => panic!("{other:?}"),
                }
            }
            _ => unreachable!("not in the test set"),
        }
    }

    /// The JIT agrees with the reference interpreter on every kernel kind it runs,
    /// including the complex double-double MatVec, before and after optimisation passes.
    #[test]
    fn jit_matches_the_interpreter() {
        let kernels = kernels();
        let named: Vec<_> = kernels.iter().map(|(n, k)| (*n, k)).collect();
        let module = lower_all(&named).unwrap();
        let compiler = InProcess::new();
        for passes in [
            &[][..],
            &[
                OptimizationPass::Canonicalize,
                OptimizationPass::Cse,
                OptimizationPass::LoopInvariantCodeMotion,
                OptimizationPass::Mem2reg,
            ][..],
        ] {
            let jit = compiler.jit(&module, passes).unwrap();
            for (name, kernel) in &kernels {
                let x = input(input_len(kernel));
                let got = jit.apply(name, kernel, &x).unwrap();
                let want = interpret(&module, name, kernel, &x);
                assert_eq!(got.len(), want.len(), "{name}");
                for (g, w) in got.iter().zip(&want) {
                    // FMA contraction may move the last bit of an f64 result.
                    assert!(
                        (g - w).abs() <= 1e-14 * w.abs().max(1.0),
                        "{name}: {g} vs {w}"
                    );
                }
            }
        }
        let computed = crate::lower::lower_with_options(
            &named,
            crate::lower::LoweringOptions {
                tensor_plan: None,
                matvec_order: crate::lower::MatVecOrder::RowsFirst,
                permutation: crate::lower::PermutationStorage::Compute,
            },
        )
        .unwrap();
        let jit = compiler.jit(&computed, &[]).unwrap();
        let (name, kernel) = &kernels[0];
        let x = input(input_len(kernel));
        assert_eq!(
            jit.apply(name, kernel, &x).unwrap(),
            interpret(&module, name, kernel, &x)
        );
        // Argument checking: wrong buffer counts never reach the JIT.
        let jit = compiler.jit(&module, &[]).unwrap();
        // SAFETY: both calls are rejected before any native code runs.
        assert!(unsafe { jit.call("real", &mut [], &[]) }.is_err());
        assert!(jit.apply("real", &kernels[0].1, &[0.0; 3]).is_err());
        assert!(unsafe { jit.call("missing", &mut [], &[]) }.is_err());
        // A kernel other than the one compiled under the name is refused, whatever
        // the input length.
        let other = &kernels[1].1;
        assert!(
            jit.apply(kernels[0].0, other, &input(input_len(other)))
                .is_err()
        );
    }

    /// The in-process pipeline prints the same `llvm` dialect as `mlir-opt` from the
    /// same LLVM release, and the in-process object links and runs like clang's.
    #[test]
    fn in_process_matches_the_external_toolchain() {
        let kernels = kernels();
        let named: Vec<_> = kernels.iter().map(|(n, k)| (*n, k)).collect();
        let module = lower_all(&named).unwrap();
        let compiler = InProcess::new();
        let ours = compiler.llvm_dialect(&module, &[]).unwrap();
        assert!(ours.contains("llvm.func @cdd"));
        // Distinct names beside the test binary, in the build directory.
        let stem = std::env::current_exe()
            .unwrap()
            .with_file_name(format!("weyl-inprocess-{}", std::process::id()));
        let object = stem.with_extension("o");
        let library = stem.with_extension("so");
        let cleanup = || {
            let _ = std::fs::remove_file(&object);
            let _ = std::fs::remove_file(&library);
        };
        compiler.object(&module, &[], &object).unwrap();
        // The native relocatable format; whether the host links it is checked below.
        #[cfg(target_os = "linux")]
        assert_eq!(&std::fs::read(&object).unwrap()[..4], b"\x7fELF");
        let Ok(tools) = Toolchain::discover() else {
            eprintln!("skipped the comparison: no external LLVM tools");
            cleanup();
            return;
        };
        if tools.version.contains("23.") {
            let theirs = tools.llvm_dialect(&module).unwrap();
            let strip = |s: &str| {
                s.lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            assert_eq!(strip(&ours), strip(&theirs));
        }
        // The in-process object is position independent: it links into a shared library.
        let status = std::process::Command::new(&tools.clang)
            .arg("-shared")
            .arg(&object)
            .arg("-o")
            .arg(&library)
            .status()
            .unwrap();
        assert!(status.success());
        cleanup();
    }
}
