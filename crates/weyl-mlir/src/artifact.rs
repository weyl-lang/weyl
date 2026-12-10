//! Native artifacts with checked C entry points and machine-readable kernel metadata.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
pub use weyl_tir::KernelExport;
use weyl_tir::TirKernel;

use crate::aot::{AotError, Toolchain};
use crate::lower::{LoweringOptions, lower_with_options};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactKind {
    Object,
    Shared,
}

/// Optimization preserves expression ordering and does not enable fast math.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompileOptions {
    pub optimization: Optimization,
    #[serde(default)]
    pub lowering: LoweringOptions,
    #[serde(default)]
    pub loops: LoopOptions,
    #[serde(default)]
    pub passes: Vec<crate::aot::OptimizationPass>,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LoopOptions {
    #[default]
    Automatic,
    Scalar,
    Unroll,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub enum Optimization {
    O0,
    O1,
    #[default]
    O2,
    O3,
}

impl Optimization {
    fn flag(self) -> &'static str {
        match self {
            Self::O0 => "-O0",
            Self::O1 => "-O1",
            Self::O2 => "-O2",
            Self::O3 => "-O3",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub kind: ArtifactKind,
    pub options: CompileOptions,
    pub kernels: Vec<KernelExport>,
    pub resources: Resources,
}

/// Storage represented in the generated IR, before LLVM's own elimination and
/// register allocation. The live invocation excludes code pages and host runtime.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Resources {
    pub ir_operations: usize,
    pub constant_bytes: u64,
    pub largest_invocation_bytes: u64,
}

impl Resources {
    pub fn kernel_storage_bytes(self) -> u64 {
        self.constant_bytes + self.largest_invocation_bytes
    }
}

fn resources(module: &crate::ir::Module, kernels: &[(&str, &TirKernel)]) -> Resources {
    use crate::ir::{Attr, Op, Type};
    fn stack(ops: &[Op]) -> u64 {
        ops.iter()
            .map(|op| {
                let own = if op.name == "memref.alloca" {
                    op.results
                        .iter()
                        .map(|r| match &r.ty {
                            Type::MemRef { len, .. } => len.unwrap_or(0) * 8,
                            _ => 0,
                        })
                        .sum()
                } else {
                    0
                };
                own + op.regions.iter().map(|r| stack(&r.ops)).sum::<u64>()
            })
            .sum()
    }
    let constant_bytes = module
        .ops
        .iter()
        .filter(|op| op.name == "memref.global")
        .flat_map(|op| op.attrs.values())
        .map(|a| match a {
            Attr::DenseInt { values, .. } => values.len() as u64 * 8,
            Attr::DenseFloat(values) => values.len() as u64 * 8,
            _ => 0,
        })
        .sum();
    // All tensor kernels share one TLS scratch array sized to the largest scratch_len in
    // the artifact, which stays resident on the calling thread alongside any subsequent call.
    let shared_tls_bytes = kernels
        .iter()
        .filter_map(|(_, kernel)| match kernel {
            TirKernel::Tensor(program) => program.scratch_len().ok().map(|n| n as u64 * 8),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let largest_invocation_bytes = kernels
        .iter()
        .map(|(name, kernel)| {
            let buffers = match kernel {
                TirKernel::Tensor(program) => {
                    (program.input_len().unwrap() as u64 + program.output_len().unwrap() as u64) * 8
                }
                TirKernel::AffineMap(map) => {
                    (map.inputs.len() as u64 + map.outputs.len() as u64) * 8
                }
                TirKernel::MatVec { basis, .. } => {
                    // One f64 per buffer element: 2 buffers (real), 4 (complex or DD), 8 (complex DD).
                    let buffers = module
                        .func(name)
                        .and_then(|f| match f.attr("function_type") {
                            Some(Attr::FuncType { inputs, .. }) => Some(inputs.len() as u64),
                            _ => None,
                        })
                        .unwrap_or(2);
                    basis.dim() as u64 * buffers * 8
                }
                TirKernel::SeriesTable { .. } => 16,
                TirKernel::MultiSeriesTable { vars, .. }
                | TirKernel::OperatorSeries { vars, .. } => (vars.len() as u64 + 1) * 8,
            };
            buffers
                + shared_tls_bytes
                + module
                    .func(name)
                    .map_or(0, |f| f.regions.iter().map(|r| stack(&r.ops)).sum())
        })
        .max()
        .unwrap_or(0);
    Resources {
        ir_operations: module.op_count(),
        constant_bytes,
        largest_invocation_bytes,
    }
}

pub struct Artifact {
    pub binary: PathBuf,
    pub header: PathBuf,
    pub manifest: PathBuf,
}

static NEXT: AtomicU64 = AtomicU64::new(0);

/// A uniquely named directory, created without clobbering a stale one of the same name
/// (process ids are reused) and removed with everything in it when dropped.
#[derive(Debug)]
pub struct Scratch(PathBuf);
impl Scratch {
    /// A new directory `{parent}/.weyl-build-{pid}-{n}`.
    pub fn new(parent: &Path) -> Result<Self, std::io::Error> {
        Self::with_prefix(parent, ".weyl-build")
    }

    /// A new directory `{parent}/{prefix}-{pid}-{n}`, skipping names that already exist.
    pub fn with_prefix(parent: &Path, prefix: &str) -> Result<Self, std::io::Error> {
        loop {
            let path = parent.join(format!(
                "{prefix}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match std::fs::create_dir(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
    }

    pub fn path(&self) -> &Path {
        &self.0
    }

    /// Keep the directory: it is no longer removed on drop.
    pub fn keep(self) -> PathBuf {
        let this = std::mem::ManuallyDrop::new(self);
        // SAFETY: `this` is never dropped, so the path is moved out exactly once.
        unsafe { std::ptr::read(&this.0) }
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
fn command(command: &mut Command) -> Result<(), AotError> {
    let output = command.output()?;
    if output.status.success() {
        return Ok(());
    }
    Err(AotError::Tool {
        tool: command.get_program().to_string_lossy().into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    })
}

/// Compile all kernels to one artifact. Public functions use caller-owned, disjoint
/// buffers and return 0, -1 (null pointer), or -3 (wrong length). Both buffers must
/// remain valid for the duration of the call. Kernel code never allocates: tensor
/// intermediates use a fixed-size thread-local buffer of the artifact, which the
/// C runtime reserves once per thread on that thread's first call (lazily, for a
/// shared library loaded with `dlopen`), never per invocation.
pub fn compile(
    tools: &Toolchain,
    kernels: &[(&str, &TirKernel)],
    output: &Path,
    kind: ArtifactKind,
    options: CompileOptions,
) -> Result<Artifact, AotError> {
    if kernels.is_empty() {
        return Err(AotError::Invalid("no numerical kernels to compile".into()));
    }
    // Validate public names before embedding them in C source.
    crate::lower::validate_names(kernels).map_err(|e| AotError::Invalid(e.to_string()))?;
    if kernels
        .iter()
        .any(|(name, _)| name.starts_with("__") || name.starts_with("weyl_raw_"))
    {
        return Err(AotError::Invalid("reserved native symbol prefix".into()));
    }
    let raw_names: Vec<_> = kernels
        .iter()
        .map(|(name, _)| format!("weyl_raw_{name}"))
        .collect();
    let raw: Vec<_> = raw_names
        .iter()
        .zip(kernels)
        .map(|(name, (_, k))| (name.as_str(), *k))
        .collect();
    let module =
        lower_with_options(&raw, options.lowering).map_err(|e| AotError::Invalid(e.to_string()))?;
    let resources = resources(&module, &raw);
    let llvm = tools.llvm_ir_with_passes(&module, &options.passes)?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let scratch = Scratch::new(parent)?;
    let ir = scratch.0.join("kernels.ll");
    let shim = scratch.0.join("entry.c");
    let mut header = String::from(
        "/* Generated Weyl numerical interface. Buffers are caller-owned and disjoint.\n * Returns 0 on success, -1 for null, -3 for wrong length. */\n#pragma once\n#include <stddef.h>\n#ifdef __cplusplus\nextern \"C\" {\n#endif\n",
    );
    let mut c = String::from("#include <stddef.h>\n#include <stdint.h>\n");
    let max_tensor_scratch = kernels
        .iter()
        .filter_map(|(_, k)| match k {
            TirKernel::Tensor(p) => p.scratch_len().ok(),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    if max_tensor_scratch > 0 {
        writeln!(
            c,
            "static _Thread_local double __weyl_tensor_scratch[{max_tensor_scratch}];"
        )
        .unwrap();
    }
    let mut exports = Vec::new();
    for ((symbol, kernel), raw) in kernels.iter().zip(&raw_names) {
        let func = module.func(raw).ok_or_else(|| {
            AotError::Invalid(format!("lowered module is missing symbol `{raw}`"))
        })?;
        let (fn_inputs, fn_results) = match func.attr("function_type") {
            Some(crate::ir::Attr::FuncType { inputs, results }) => {
                (inputs.as_slice(), results.as_slice())
            }
            _ => {
                return Err(AotError::Invalid(format!(
                    "lowered function `{raw}` is missing a function_type"
                )));
            }
        };
        let (input_len, output_len, call) = match kernel {
            TirKernel::Tensor(program) => {
                let input_len = program.input_len().unwrap();
                let output_len = program.output_len().unwrap();
                let scratch_len = program.scratch_len().unwrap();
                if fn_inputs.len() != 3 || !fn_results.is_empty() {
                    return Err(AotError::Invalid(format!(
                        "tensor kernel `{symbol}` lowered to unexpected signature"
                    )));
                }
                let memref = "double *, double *, int64_t, int64_t, int64_t";
                writeln!(c, "extern void {raw}({memref}, {memref}, {memref});").unwrap();
                let scratch = if scratch_len == 0 {
                    "(double *)0"
                } else {
                    "__weyl_tensor_scratch"
                };
                (
                    input_len,
                    output_len,
                    format!(
                        "{raw}((double *)input, (double *)input, 0, {input_len}, 1, output, output, 0, {output_len}, 1, {scratch}, {scratch}, 0, {scratch_len}, 1);"
                    ),
                )
            }
            TirKernel::AffineMap(map) => {
                let (input_len, output_len) = (map.inputs.len(), map.outputs.len());
                if fn_inputs.len() != 2 || !fn_results.is_empty() {
                    return Err(AotError::Invalid(format!(
                        "affine kernel `{symbol}` lowered to unexpected signature"
                    )));
                }
                let memref = "double *, double *, int64_t, int64_t, int64_t";
                writeln!(c, "extern void {raw}({memref}, {memref});").unwrap();
                (
                    input_len,
                    output_len,
                    format!(
                        "{raw}((double *)input, (double *)input, 0, {input_len}, 1, output, output, 0, {output_len}, 1);"
                    ),
                )
            }
            TirKernel::MatVec { basis, .. } => {
                let dim = basis.dim();
                let memref = "double *, double *, int64_t, int64_t, int64_t";
                // Real: (in, out); complex or DD: 2 + 2 planes; complex DD: 4 + 4 planes.
                // The flat C buffers hold the planes back to back.
                let planes = fn_inputs.len() / 2;
                if !matches!(fn_inputs.len(), 2 | 4 | 8) || !fn_results.is_empty() {
                    return Err(AotError::Invalid(format!(
                        "matvec kernel `{symbol}` lowered to unsupported signature ({} inputs, {} results)",
                        fn_inputs.len(),
                        fn_results.len()
                    )));
                }
                let len = dim.checked_mul(planes).ok_or_else(|| {
                    AotError::Invalid(format!("matvec `{symbol}` buffer length overflow"))
                })?;
                let params = vec![memref; fn_inputs.len()].join(", ");
                writeln!(c, "extern void {raw}({params});").unwrap();
                let mut call = String::from("double *in = (double *)input;");
                let mut args = Vec::new();
                for (buffer, plane) in ["in", "output"]
                    .iter()
                    .flat_map(|b| (0..planes).map(move |p| (*b, p)))
                {
                    args.push(format!(
                        "{buffer} + {offset}, {buffer} + {offset}, 0, {dim}, 1",
                        offset = plane * dim
                    ));
                }
                call.push_str(&format!(" {raw}({});", args.join(", ")));
                (len, len, call)
            }
            TirKernel::SeriesTable { .. } => {
                if fn_inputs != [crate::ir::Type::F64] || fn_results != [crate::ir::Type::F64] {
                    return Err(AotError::Invalid(format!(
                        "series kernel `{symbol}` lowered to unsupported signature for C wrapper"
                    )));
                }
                writeln!(c, "extern double {raw}(double);").unwrap();
                (1, 1, format!("output[0] = {raw}(input[0]);"))
            }
            TirKernel::MultiSeriesTable { vars, .. } | TirKernel::OperatorSeries { vars, .. } => {
                let input_len = vars.len();
                if fn_inputs.len() != 1 || fn_results != [crate::ir::Type::F64] {
                    return Err(AotError::Invalid(format!(
                        "multi-series kernel `{symbol}` lowered to unsupported signature for C wrapper"
                    )));
                }
                let memref = "double *, double *, int64_t, int64_t, int64_t";
                writeln!(c, "extern double {raw}({memref});").unwrap();
                (
                    input_len,
                    1,
                    format!(
                        "output[0] = {raw}((double *)input, (double *)input, 0, {input_len}, 1);"
                    ),
                )
            }
        };
        let declaration = format!(
            "int {symbol}(const double *input, size_t input_len, double *output, size_t output_len)"
        );
        writeln!(header, "{declaration};").unwrap();
        writeln!(c, "{declaration} {{\n if (input_len != {input_len} || output_len != {output_len}) return -3;\n if ((input_len && !input) || (output_len && !output)) return -1;\n {call}\n return 0;\n}}").unwrap();
        exports.push(KernelExport {
            symbol: (*symbol).into(),
            input_len,
            output_len,
            kernel: (*kernel).clone(),
        });
    }
    header.push_str("#ifdef __cplusplus\n}\n#endif\n");
    std::fs::write(&ir, llvm)?;
    std::fs::write(&shim, c)?;
    let ir_object = scratch.0.join("kernels.o");
    let shim_object = scratch.0.join("entry.o");
    for (source, object) in [(&ir, &ir_object), (&shim, &shim_object)] {
        let loop_flags: &[&str] = match options.loops {
            LoopOptions::Automatic => &[],
            LoopOptions::Scalar => &["-fno-vectorize", "-fno-slp-vectorize", "-fno-unroll-loops"],
            LoopOptions::Unroll => &["-funroll-loops"],
        };
        tools.execute(
            Command::new(&tools.clang)
                .arg(source)
                .args(loop_flags)
                .args([
                    "-c",
                    "-fPIC",
                    "-ffp-contract=off",
                    options.optimization.flag(),
                ])
                .arg("-o")
                .arg(object),
            &[],
        )?;
    }
    let binary = scratch.0.join("artifact");
    let mut link = Command::new(&tools.clang);
    link.arg(&ir_object)
        .arg(&shim_object)
        .arg("-o")
        .arg(&binary);
    match kind {
        ArtifactKind::Object => {
            link.args(["-r", "-nostdlib"]);
        }
        ArtifactKind::Shared => {
            link.args(["-shared", "-lm"]);
        }
    }
    tools.execute(&mut link, &[])?;
    // Preserve the binary extension in sidecar names so object and shared outputs
    // can coexist in one output directory.
    let sidecar = |suffix: &str| {
        let mut name = output.as_os_str().to_os_string();
        name.push(suffix);
        PathBuf::from(name)
    };
    let header_path = sidecar(".h");
    let manifest_path = sidecar(".json");
    let manifest = Manifest {
        kind,
        options,
        kernels: exports,
        resources,
    };
    let json =
        serde_json::to_vec_pretty(&manifest).map_err(|e| AotError::Invalid(e.to_string()))?;
    let header_src = scratch.0.join("header");
    let manifest_src = scratch.0.join("manifest");
    std::fs::write(&header_src, header)?;
    std::fs::write(&manifest_src, json)?;
    publish_artifact_files(&[
        (&header_src, &header_path),
        (&manifest_src, &manifest_path),
        (&binary, output),
    ])?;
    Ok(Artifact {
        binary: output.into(),
        header: header_path,
        manifest: manifest_path,
    })
}

/// Publish an artifact's `(source, destination)` file set with pre-flight directory checks.
pub fn publish_artifact_files(pairs: &[(&Path, &Path)]) -> std::io::Result<()> {
    for &(_, dst) in pairs {
        if dst.is_dir() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::IsADirectory,
                format!("artifact destination `{}` is a directory", dst.display()),
            ));
        }
    }
    for &(src, dst) in pairs {
        std::fs::rename(src, dst)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use weyl_canonical::{PauliAxis, PauliWord, Phase};
    use weyl_num::Rational;
    use weyl_tir::{PauliTerm, Precision, SectorBasis};
    use weyl_types::Err;

    #[test]
    fn native_artifacts_are_callable_through_the_generated_header() {
        let tools = Toolchain::discover().expect("native artifact test requires LLVM tools");
        let scratch = Scratch::new(&std::env::temp_dir()).unwrap();
        let q = |n| Rational::new_i64(n, 1).unwrap();
        let series = TirKernel::SeriesTable {
            var: "x".into(),
            coeffs: vec![q(1), q(2), q(3)],
            err: Err::exact(),
        };
        let multi = TirKernel::MultiSeriesTable {
            vars: vec!["x".into(), "y".into()],
            terms: vec![(vec![1, 2], q(2)), (vec![0, 0], q(1))],
            err: Err::exact(),
        };
        let matvec = TirKernel::MatVec {
            basis: SectorBasis::full(1),
            terms: vec![PauliTerm {
                coeff: q(2),
                phase: Phase::One,
                word: PauliWord::from_factors([(0, PauliAxis::X)]).1,
            }],
            precision: Precision::F64,
        };
        let kernels = [("series", &series), ("multi", &multi), ("matvec", &matvec)];
        for (name, kind) in [
            ("kernels.o", ArtifactKind::Object),
            ("kernels.so", ArtifactKind::Shared),
        ] {
            let mut options = CompileOptions::default();
            if matches!(kind, ArtifactKind::Shared) {
                options.lowering = LoweringOptions {
                    matvec_order: crate::lower::MatVecOrder::RowsFirst,
                    permutation: crate::lower::PermutationStorage::Compute,
                };
                options.loops = LoopOptions::Unroll;
                options.passes = vec![
                    crate::aot::OptimizationPass::Canonicalize,
                    crate::aot::OptimizationPass::Cse,
                    crate::aot::OptimizationPass::LoopInvariantCodeMotion,
                    crate::aot::OptimizationPass::Mem2reg,
                ];
            }
            let artifact = compile(&tools, &kernels, &scratch.0.join(name), kind, options).unwrap();
            let manifest: Manifest =
                serde_json::from_slice(&std::fs::read(&artifact.manifest).unwrap()).unwrap();
            assert_eq!(manifest.kernels[1].kernel, multi);
            let driver = scratch.0.join("caller.c");
            std::fs::write(
                &driver,
                format!(
                    r#"
#include "{name}.h"
int main(void) {{
    double x[2] = {{2, 3}}, y[2] = {{0, 0}};
    if (series(x, 1, y, 1) || y[0] != 17) return 1;
    if (multi(x, 2, y, 1) || y[0] != 37) return 2;
    if (matvec(x, 2, y, 2) || y[0] != 6 || y[1] != 4) return 3;
    if (matvec(x, 1, y, 2) != -3) return 4;
    if (matvec(0, 2, y, 2) != -1) return 5;
    return 0;
}}
"#
                ),
            )
            .unwrap();
            let exe = scratch.0.join("caller");
            command(
                Command::new(&tools.clang)
                    .arg(&driver)
                    .arg(&artifact.binary)
                    .args(["-lm", "-o"])
                    .arg(&exe),
            )
            .unwrap();
            command(&mut Command::new(exe)).unwrap();
        }
    }
}
