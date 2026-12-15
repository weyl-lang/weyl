//! Native artifacts with checked C entry points and machine-readable kernel metadata.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};
pub use weyl_tir::KernelExport;
use weyl_tir::TirKernel;

use crate::aot::{AotError, Toolchain};
use crate::lower::{LoweringOptions, lower_each};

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
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    #[schemars(skip)]
    pub tensor_plans: std::collections::BTreeMap<usize, weyl_tir::tensor::TensorPlan>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub policy: Vec<KernelPolicy>,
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

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KernelPolicy {
    pub target: String,
    pub dimensions: Vec<usize>,
    pub nonzeros: usize,
    pub lowering: LoweringOptions,
}
impl CompileOptions {
    pub fn lowerings(
        &self,
        kernels: &[(&str, &TirKernel)],
    ) -> Result<Vec<LoweringOptions>, AotError> {
        let mut lowerings: Vec<LoweringOptions> = if self.policy.is_empty() {
            vec![self.lowering.clone(); kernels.len()]
        } else {
            if kernels.len() != self.policy.len() {
                return Err(AotError::Invalid("policy arity".into()));
            }
            let mut out = Vec::new();
            for ((_, k), v) in kernels.iter().zip(&self.policy) {
                let expected = KernelPolicy::for_kernel(k, v.target.clone(), v.lowering.clone());
                if expected.dimensions != v.dimensions
                    || expected.nonzeros != v.nonzeros
                    || v.target.is_empty()
                    || !v
                        .target
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"_-.:+".contains(&b))
                {
                    return Err(AotError::Invalid("invalid dispatch guard".into()));
                }
                out.push(v.lowering.clone());
            }
            out
        };
        for (&index, plan) in &self.tensor_plans {
            if !matches!(kernels.get(index), Some((_, TirKernel::Tensor(_))))
                || !self.policy.is_empty()
            {
                return Err(AotError::Invalid("invalid indexed tensor plan".into()));
            }
            lowerings[index].tensor_plan = Some(plan.clone());
        }

        Ok(lowerings)
    }
}

impl KernelPolicy {
    pub fn for_kernel(k: &TirKernel, target: String, lowering: LoweringOptions) -> Self {
        let (dimensions, nonzeros) = match k {
            TirKernel::Tensor(p) => (
                p.axes.iter().map(|a| a.dimension).collect(),
                p.input_len().unwrap_or(0),
            ),
            TirKernel::MatVec { basis, terms, .. } => (vec![basis.dim()], terms.len()),
            TirKernel::AffineMap(m) => (
                vec![m.inputs.len(), m.outputs.len()],
                m.rows.iter().map(|row| row.len()).sum(),
            ),
            TirKernel::SeriesTable { coeffs, .. } => (
                vec![coeffs.len()],
                coeffs.iter().filter(|v| !v.is_zero()).count(),
            ),
            TirKernel::MultiSeriesTable { vars, terms, .. }
            | TirKernel::OperatorSeries { vars, terms, .. } => (vec![vars.len()], terms.len()),
        };
        Self {
            target,
            dimensions,
            nonzeros,
            lowering,
        }
    }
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

pub fn resources(module: &crate::ir::Module, kernels: &[(&str, &TirKernel)]) -> Resources {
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

#[derive(Debug)]
pub struct Scratch(tempfile::TempDir);
impl Scratch {
    pub fn new(parent: &Path) -> std::io::Result<Self> {
        Self::with_prefix(parent, ".weyl-build")
    }
    pub fn with_prefix(parent: &Path, prefix: &str) -> std::io::Result<Self> {
        tempfile::Builder::new()
            .prefix(&format!("{prefix}-"))
            .tempdir_in(parent)
            .map(Self)
    }
    pub fn path(&self) -> &Path {
        self.0.path()
    }
    pub fn keep(self) -> PathBuf {
        self.0.keep()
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
    let lowerings = options.lowerings(kernels)?;
    let planned = kernels
        .iter()
        .zip(&lowerings)
        .map(
            |((_, kernel), lowering)| match (kernel, &lowering.tensor_plan) {
                (TirKernel::Tensor(p), Some(plan)) => plan
                    .resolve(p)
                    .map(|(q, _)| Some(TirKernel::Tensor(q)))
                    .map_err(AotError::Invalid),
                _ => Ok(None),
            },
        )
        .collect::<Result<Vec<_>, _>>()?;
    let exports: Vec<_> = kernels
        .iter()
        .zip(&planned)
        .map(|(&(name, k), q)| (name, q.as_ref().unwrap_or(k)))
        .collect();
    let kernels = exports.as_slice();
    let raw_names: Vec<_> = kernels
        .iter()
        .map(|(name, _)| format!("weyl_raw_{name}"))
        .collect();
    let raw: Vec<_> = raw_names
        .iter()
        .zip(kernels)
        .map(|(name, (_, k))| (name.as_str(), *k))
        .collect();
    let module = lower_each(&raw, &lowerings).map_err(|e| AotError::Invalid(e.to_string()))?;
    let resources = resources(&module, &raw);
    let llvm = tools.llvm_ir_with_passes(&module, &options.passes)?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let scratch = Scratch::new(parent)?;
    let ir = scratch.path().join("kernels.ll");
    let shim = scratch.path().join("entry.c");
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
    if !options.policy.is_empty() {
        let dispatch = "int weyl_dispatch(const char *target, const size_t *dims, size_t rank, size_t nonzeros, const double *input, size_t input_len, double *output, size_t output_len)";
        writeln!(header, "{dispatch};").unwrap();
        writeln!(
            c,
            "#include <string.h>\n{dispatch} {{\n if (!target || (rank && !dims)) return -1;"
        )
        .unwrap();
        for (i, (v, k)) in options.policy.iter().zip(&exports).enumerate() {
            if options.policy[..i].iter().any(|p| {
                p.target == v.target && p.dimensions == v.dimensions && p.nonzeros == v.nonzeros
            }) {
                return Err(AotError::Invalid("ambiguous dispatch guard".into()));
            }
            write!(
                c,
                " if (rank == {} && nonzeros == {} && !strcmp(target, \"{}\")",
                v.dimensions.len(),
                v.nonzeros,
                v.target
            )
            .unwrap();
            for (j, d) in v.dimensions.iter().enumerate() {
                write!(c, " && dims[{j}] == {d}").unwrap();
            }
            writeln!(
                c,
                ") return {}(input,input_len,output,output_len);",
                k.symbol
            )
            .unwrap();
        }
        writeln!(c, " return -3;\n}}").unwrap();
    }
    header.push_str("#ifdef __cplusplus\n}\n#endif\n");
    std::fs::write(&ir, llvm)?;
    std::fs::write(&shim, c)?;
    let ir_object = scratch.path().join("kernels.o");
    let shim_object = scratch.path().join("entry.o");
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
    let binary = scratch.path().join("artifact");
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
    let header_src = scratch.path().join("header");
    let manifest_src = scratch.path().join("manifest");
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
                    tensor_plan: None,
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
            let artifact =
                compile(&tools, &kernels, &scratch.path().join(name), kind, options).unwrap();
            let manifest: Manifest =
                serde_json::from_slice(&std::fs::read(&artifact.manifest).unwrap()).unwrap();
            assert_eq!(manifest.kernels[1].kernel, multi);
            let driver = scratch.path().join("caller.c");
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
            let exe = scratch.path().join("caller");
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
