//! Ahead-of-time compilation of emitted modules with an installed LLVM toolchain.
//!
//! The pipeline is the standard one, run as external processes (a process
//! boundary is preferred to linking LLVM): `mlir-opt` lowers the `scf`, `memref`, `math`,
//! `arith` and `func` dialects to the `llvm` dialect, `mlir-translate` prints LLVM IR,
//! and `clang` compiles it to an object file or a shared library.
//!
//! Calling convention of the result (the MLIR C ABI): an `f64` is a `double`; a rank-1
//! `memref<?xf64>` argument is five arguments
//! `(double *allocated, double *aligned, int64_t offset, int64_t size, int64_t stride)`.
//!
//! Nothing that comes back from the toolchain is trusted as a value: the compiled code
//! is a numerical backend, and its outputs are compared with the interpreter in the
//! tests.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use thiserror::Error;

use crate::ir::Module;
use crate::verify::verify;

#[derive(Debug, Error)]
pub enum AotError {
    #[error("no `{0}` on PATH or under /usr/lib/llvm-*/bin (also tried the versioned name)")]
    Missing(&'static str),
    #[error("the module does not verify: {0}")]
    Invalid(String),
    #[error("`{tool}` failed: {stderr}")]
    Tool { tool: String, stderr: String },
    #[error("i/o: {0}")]
    Io(#[from] std::io::Error),
}

/// The passes that take the emitted dialects to the `llvm` dialect.
pub const LOWERING_PASSES: &[&str] = &[
    "--convert-scf-to-cf",
    "--expand-strided-metadata",
    "--finalize-memref-to-llvm",
    "--convert-math-to-llvm",
    "--convert-arith-to-llvm",
    "--convert-func-to-llvm",
    "--convert-cf-to-llvm",
    "--reconcile-unrealized-casts",
];

/// The external programs of one LLVM installation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Toolchain {
    pub mlir_opt: PathBuf,
    pub mlir_translate: PathBuf,
    pub clang: PathBuf,
    /// The first line of `mlir-opt --version` that names a version.
    pub version: String,
}

fn runs(path: &Path) -> bool {
    Command::new(path)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// The LLVM `bin` directories to look in, newest version first.
fn llvm_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<(u32, PathBuf)> = std::fs::read_dir("/usr/lib")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            let version = name.strip_prefix("llvm-")?.parse().ok()?;
            Some((version, entry.path().join("bin")))
        })
        .collect();
    dirs.sort_by_key(|(version, _)| std::cmp::Reverse(*version));
    dirs.into_iter().map(|(_, dir)| dir).collect()
}

impl Toolchain {
    /// Find `mlir-opt`, `mlir-translate` and `clang` of one installation: a directory
    /// `/usr/lib/llvm-N/bin` that has all three, else the plain names on `PATH`.
    pub fn discover() -> Result<Self, AotError> {
        let mut candidates: Vec<[PathBuf; 3]> = llvm_dirs()
            .into_iter()
            .map(|dir| {
                [
                    dir.join("mlir-opt"),
                    dir.join("mlir-translate"),
                    dir.join("clang"),
                ]
            })
            .collect();
        candidates.push(["mlir-opt".into(), "mlir-translate".into(), "clang".into()]);
        for [mlir_opt, mlir_translate, clang] in candidates {
            if runs(&mlir_opt) && runs(&mlir_translate) && runs(&clang) {
                let out = Command::new(&mlir_opt).arg("--version").output()?;
                let version = String::from_utf8_lossy(&out.stdout)
                    .lines()
                    .find(|l| l.contains("version"))
                    .unwrap_or("")
                    .trim()
                    .to_string();
                return Ok(Self {
                    mlir_opt,
                    mlir_translate,
                    clang,
                    version,
                });
            }
        }
        for (path, name) in [
            ("mlir-opt", "mlir-opt"),
            ("mlir-translate", "mlir-translate"),
        ] {
            if !runs(Path::new(path)) {
                return Err(AotError::Missing(name));
            }
        }
        Err(AotError::Missing("clang"))
    }

    fn pipe(tool: &Path, args: &[&str], input: &str) -> Result<String, AotError> {
        let mut child = Command::new(tool)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        // Write on another thread: the tool may fill its output pipe before it has read
        // all of its input.
        let mut stdin = child.stdin.take().expect("piped");
        let text = input.to_string();
        let writer = std::thread::spawn(move || stdin.write_all(text.as_bytes()));
        let out = child.wait_with_output()?;
        let _ = writer.join();
        if !out.status.success() {
            return Err(AotError::Tool {
                tool: tool.display().to_string(),
                stderr: String::from_utf8_lossy(&out.stderr).trim().to_string(),
            });
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    /// The module in the `llvm` dialect, as `mlir-opt` prints it. This also is the check
    /// that the emitted text is MLIR the real tools accept.
    pub fn llvm_dialect(&self, module: &Module) -> Result<String, AotError> {
        verify(module).map_err(|e| AotError::Invalid(e.to_string()))?;
        Self::pipe(&self.mlir_opt, LOWERING_PASSES, &module.print())
    }

    /// The module as LLVM IR.
    pub fn llvm_ir(&self, module: &Module) -> Result<String, AotError> {
        let lowered = self.llvm_dialect(module)?;
        Self::pipe(&self.mlir_translate, &["--mlir-to-llvmir"], &lowered)
    }

    fn clang(&self, module: &Module, out: &Path, mode: &[&str]) -> Result<(), AotError> {
        let ir = self.llvm_ir(module)?;
        let mut args = vec![
            "-x",
            "ir",
            "-",
            "-O2",
            "-fPIC",
            "-Wno-override-module",
            "-o",
        ];
        let out = out
            .to_str()
            .ok_or_else(|| std::io::Error::other("the output path is not UTF-8"))?;
        args.push(out);
        args.extend_from_slice(mode);
        Self::pipe(&self.clang, &args, &ir).map(|_| ())
    }

    /// Compile the module to a relocatable object file.
    pub fn object(&self, module: &Module, out: &Path) -> Result<(), AotError> {
        self.clang(module, out, &["-c"])
    }

    /// Compile the module to a shared library exporting its functions.
    pub fn shared_library(&self, module: &Module, out: &Path) -> Result<(), AotError> {
        self.clang(module, out, &["-shared"])
    }
}

#[cfg(test)]
mod tests {
    use weyl_canonical::{PauliAxis, PauliWord, Phase};
    use weyl_num::Rational;
    use weyl_tir::{PauliTerm, Precision, SectorBasis, TirKernel};
    use weyl_types::Err as ErrGrade;

    use super::*;
    use crate::interp::{Buffer, Interpreter, RtValue};
    use crate::lower::lower;

    fn toolchain() -> Option<Toolchain> {
        match Toolchain::discover() {
            Ok(t) => Some(t),
            Err(e) => {
                eprintln!("skipped: {e}");
                None
            }
        }
    }

    /// A fresh directory under the system temporary directory, removed on drop.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("weyl-mlir-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Link `driver` (C source) against the object of `module`, run it, and return the
    /// 64-bit patterns it prints, one hexadecimal word per line.
    fn run_native(tools: &Toolchain, module: &Module, driver: &str, tag: &str) -> Vec<u64> {
        let scratch = Scratch::new(tag);
        let object = scratch.0.join("kernel.o");
        tools.object(module, &object).unwrap();
        let source = scratch.0.join("driver.c");
        std::fs::write(&source, driver).unwrap();
        let exe = scratch.0.join("driver");
        let status = Command::new(&tools.clang)
            .args([
                source.as_os_str(),
                object.as_os_str(),
                "-O0".as_ref(),
                "-lm".as_ref(),
                "-o".as_ref(),
                exe.as_os_str(),
            ])
            .output()
            .unwrap();
        assert!(
            status.status.success(),
            "{}",
            String::from_utf8_lossy(&status.stderr)
        );
        let out = Command::new(&exe).output().unwrap();
        assert!(out.status.success());
        String::from_utf8(out.stdout)
            .unwrap()
            .lines()
            .map(|l| u64::from_str_radix(l.trim(), 16).unwrap())
            .collect()
    }

    const PRINT_BITS: &str = "#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\n\
        static void show(double x) { uint64_t b; memcpy(&b, &x, 8); printf(\"%016llx\\n\", (unsigned long long)b); }\n";

    fn c_array(values: &[f64]) -> String {
        // Hexadecimal floating literals carry every bit.
        let items: Vec<String> = values
            .iter()
            .map(|v| {
                let bits = v.to_bits();
                format!("u2d(0x{bits:016x}ull)")
            })
            .collect();
        format!("{{{}}}", items.join(", "))
    }

    #[test]
    fn the_real_tools_accept_the_emitted_text() {
        let Some(tools) = toolchain() else { return };
        assert!(tools.version.contains("version"), "{}", tools.version);
        let series = TirKernel::SeriesTable {
            var: "x".to_string(),
            coeffs: vec![
                Rational::new_i64(1, 2).unwrap(),
                Rational::new_i64(-3, 7).unwrap(),
            ],
            err: ErrGrade::exact(),
        };
        let module = lower(&series, "f").unwrap();
        let lowered = tools.llvm_dialect(&module).unwrap();
        assert!(
            lowered.contains("llvm.func @f") && !lowered.contains("scf.for"),
            "{lowered}"
        );
        let ir = tools.llvm_ir(&module).unwrap();
        assert!(ir.contains("define double @f(double"), "{ir}");
    }

    #[test]
    fn compiled_matvec_matches_the_interpreter_bit_for_bit() {
        use PauliAxis::{X, Y, Z};
        let Some(tools) = toolchain() else { return };
        let term = |n: i64, d: i64, spec: &[(u32, PauliAxis)]| PauliTerm {
            coeff: Rational::new_i64(n, d).unwrap(),
            phase: Phase::One,
            word: PauliWord::from_factors(spec.iter().copied()).1,
        };
        let n_qubits = 6;
        let mut terms = Vec::new();
        for i in 0..n_qubits {
            terms.push(term(-1, 1, &[(i, Z), ((i + 1) % n_qubits, Z)]));
            terms.push(term(-1, 3, &[(i, X)]));
            terms.push(term(2, 7, &[(i, Y), ((i + 2) % n_qubits, Y)]));
        }
        let kernel = TirKernel::MatVec {
            basis: SectorBasis::full(n_qubits),
            terms,
            precision: Precision::F64,
        };
        let module = lower(&kernel, "h").unwrap();
        let dim = 1usize << n_qubits;
        let mut state = 7u64;
        let input: Vec<f64> = (0..dim)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
            })
            .collect();
        let mut it = Interpreter::new(&module);
        let (a, b) = (
            it.add_buffer(Buffer::F64(input.clone())),
            it.add_buffer(Buffer::F64(vec![0.0; dim])),
        );
        it.call("h", &[RtValue::MemRef(a), RtValue::MemRef(b)])
            .unwrap();
        let expected: Vec<u64> = it.f64_buffer(b).iter().map(|x| x.to_bits()).collect();
        assert_eq!(it.f64_buffer(b), kernel.apply_matvec_f64(&input).unwrap());

        let driver = format!(
            "{PRINT_BITS}static double u2d(uint64_t b) {{ double x; memcpy(&x, &b, 8); return x; }}\n\
             void h(double *, double *, int64_t, int64_t, int64_t, double *, double *, int64_t, int64_t, int64_t);\n\
             int main(void) {{\n  double in[{dim}] = {};\n  double out[{dim}];\n  \
             h(in, in, 0, {dim}, 1, out, out, 0, {dim}, 1);\n  for (int i = 0; i < {dim}; i++) show(out[i]);\n  return 0;\n}}\n",
            c_array(&input)
        );
        assert_eq!(run_native(&tools, &module, &driver, "matvec"), expected);
    }

    #[test]
    fn compiled_series_match_the_interpreter() {
        let Some(tools) = toolchain() else { return };
        let series = TirKernel::SeriesTable {
            var: "x".to_string(),
            coeffs: [(-1, 1), (0, 1), (-1, 4), (3, 64), (-7, 512), (11, 4096)]
                .iter()
                .map(|(n, d)| Rational::new_i64(*n, *d).unwrap())
                .collect(),
            err: ErrGrade::exact(),
        };
        let module = lower(&series, "e0").unwrap();
        let points = [0.0, 0.1, -0.37, 1.5, 3.25];
        let expected: Vec<u64> = points
            .iter()
            .map(|x| {
                match Interpreter::new(&module)
                    .call("e0", &[RtValue::F64(*x)])
                    .unwrap()[0]
                {
                    RtValue::F64(v) => v.to_bits(),
                    other => panic!("{other:?}"),
                }
            })
            .collect();
        let driver = format!(
            "{PRINT_BITS}static double u2d(uint64_t b) {{ double x; memcpy(&x, &b, 8); return x; }}\n\
             double e0(double);\nint main(void) {{\n  double xs[{}] = {};\n  for (int i = 0; i < {}; i++) show(e0(xs[i]));\n  return 0;\n}}\n",
            points.len(),
            c_array(&points),
            points.len()
        );
        assert_eq!(run_native(&tools, &module, &driver, "series"), expected);

        // A shared library exports the function.
        let scratch = Scratch::new("shared");
        let lib = scratch.0.join("libe0.so");
        tools.shared_library(&module, &lib).unwrap();
        assert!(std::fs::metadata(&lib).unwrap().len() > 0);
    }

    #[test]
    fn a_module_that_does_not_verify_is_not_sent_to_the_tools() {
        let Some(tools) = toolchain() else { return };
        let series = TirKernel::SeriesTable {
            var: "x".to_string(),
            coeffs: vec![Rational::new_i64(1, 2).unwrap()],
            err: ErrGrade::exact(),
        };
        let text =
            lower(&series, "f")
                .unwrap()
                .print()
                .replacen("\"arith.mulf\"", "\"arith.muli\"", 1);
        let broken = crate::parse::parse_module(&text).unwrap();
        assert!(matches!(
            tools.llvm_dialect(&broken),
            Err(AotError::Invalid(_))
        ));
    }
}
