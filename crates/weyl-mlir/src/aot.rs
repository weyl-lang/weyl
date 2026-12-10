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
use std::sync::mpsc;
use std::time::{Duration, Instant};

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
    #[error("native compilation exceeded its time budget")]
    Deadline,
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

/// Semantics-preserving MLIR transformations available to compiler plans.
/// Contracts: https://mlir.llvm.org/docs/Passes/
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OptimizationPass {
    Canonicalize,
    Cse,
    LoopInvariantCodeMotion,
    Mem2reg,
}

impl OptimizationPass {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Canonicalize => "canonicalize",
            Self::Cse => "cse",
            Self::LoopInvariantCodeMotion => "loop-invariant-code-motion",
            Self::Mem2reg => "mem2reg",
        }
    }
}

/// The external programs of one LLVM installation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Toolchain {
    pub mlir_opt: PathBuf,
    pub mlir_translate: PathBuf,
    pub clang: PathBuf,
    /// The first line of `mlir-opt --version` that names a version.
    pub version: String,
    pub deadline: Option<Instant>,
    /// False inside a driver-owned process group, whose supervisor owns teardown.
    pub isolate_tools: bool,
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

/// Read a pipe to its end on a detached thread, delivering the bytes through a channel.
fn read_to_end_async<R: std::io::Read + Send + 'static>(
    mut pipe: R,
) -> mpsc::Receiver<std::io::Result<Vec<u8>>> {
    let (send, receive) = mpsc::channel();
    std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = send.send(pipe.read_to_end(&mut bytes).map(|_| bytes));
    });
    receive
}

impl Toolchain {
    /// Select tools explicitly; their execution reports missing tools or failures.
    pub fn in_directory(dir: &Path) -> Self {
        Self {
            mlir_opt: dir.join("mlir-opt"),
            mlir_translate: dir.join("mlir-translate"),
            clang: dir.join("clang"),
            version: String::new(),
            deadline: None,
            isolate_tools: true,
        }
    }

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
                    deadline: None,
                    isolate_tools: true,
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

    pub(crate) fn execute(&self, command: &mut Command, input: &[u8]) -> Result<Vec<u8>, AotError> {
        if self.deadline.is_some_and(|d| Instant::now() >= d) {
            return Err(AotError::Deadline);
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            if self.isolate_tools {
                command.process_group(0);
            }
        }
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        // Write on another thread: the tool may fill its output pipe before it has read
        // all of its input.
        // Every pipe thread reports through a channel rather than a join: a grandchild
        // (clang's linker, say) can inherit the pipes and keep them open after the direct
        // child is killed or exits, and waiting for end of file would outlast the deadline.
        let mut stdin = child.stdin.take().expect("piped");
        let text = input.to_vec();
        let (send, writer) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = send.send(stdin.write_all(&text).map(|()| Vec::new()));
        });
        let stdout = child.stdout.take().expect("piped");
        let stderr = child.stderr.take().expect("piped");
        let reader = read_to_end_async(stdout);
        let errors = read_to_end_async(stderr);
        // The child is observed without being reaped, so its PID (the group id) stays
        // reserved and `terminate` cannot signal an unrelated process that reused it.
        loop {
            match exited_unreaped(&mut child) {
                Ok(true) => break,
                Ok(false) => {}
                Err(error) => {
                    self.terminate(&mut child);
                    let _ = child.wait();
                    return Err(error.into());
                }
            }
            if self.deadline.is_some_and(|d| Instant::now() >= d) {
                self.terminate(&mut child);
                child.wait()?;
                return Err(AotError::Deadline);
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let (Some(stdout), Some(stderr), Some(written)) = (
            self.collect(&reader, &mut child),
            self.collect(&errors, &mut child),
            self.collect(&writer, &mut child),
        ) else {
            child.wait()?;
            return Err(AotError::Deadline);
        };
        let status = child.wait()?;
        let (stdout, stderr) = (stdout?, stderr?);
        if !status.success() {
            return Err(AotError::Tool {
                tool: command.get_program().to_string_lossy().into_owned(),
                stderr: String::from_utf8_lossy(&stderr).trim().to_string(),
            });
        }
        written?;
        Ok(stdout)
    }

    /// Kill the tool (which must not have been reaped yet): its whole process group when
    /// it has one of its own, else the
    /// direct child, whose descendants the driver's supervisor tears down.
    fn terminate(&self, child: &mut std::process::Child) {
        #[cfg(unix)]
        if self.isolate_tools {
            // SAFETY: the child leads its own new process group. Terminating the group
            // also stops clang's linker and closes inherited output pipes.
            unsafe {
                libc::kill(-(child.id() as i32), libc::SIGKILL);
            }
        }
        let _ = child.kill();
    }

    /// One reader's bytes, waiting no longer than the deadline. `None` once the deadline
    /// passes, after killing the tool; a reader still blocked then is left to finish when
    /// its pipe closes.
    fn collect(
        &self,
        output: &mpsc::Receiver<std::io::Result<Vec<u8>>>,
        child: &mut std::process::Child,
    ) -> Option<std::io::Result<Vec<u8>>> {
        let received = match self.deadline {
            None => output
                .recv()
                .map_err(|_| mpsc::RecvTimeoutError::Disconnected),
            Some(d) => output.recv_timeout(d.saturating_duration_since(Instant::now())),
        };
        match received {
            Ok(bytes) => Some(bytes),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                Some(Err(std::io::Error::other("tool pipe thread panicked")))
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                self.terminate(child);
                None
            }
        }
    }

    fn pipe(&self, tool: &Path, args: &[&str], input: &str) -> Result<String, AotError> {
        let bytes = self.execute(Command::new(tool).args(args), input.as_bytes())?;
        String::from_utf8(bytes).map_err(|e| AotError::Invalid(e.to_string()))
    }

    /// The module in the `llvm` dialect, as `mlir-opt` prints it. This also is the check
    /// that the emitted text is MLIR the real tools accept.
    pub fn llvm_dialect(&self, module: &Module) -> Result<String, AotError> {
        verify(module).map_err(|e| AotError::Invalid(e.to_string()))?;
        self.pipe(&self.mlir_opt, LOWERING_PASSES, &module.print())
    }

    /// The module as LLVM IR.
    pub fn llvm_ir(&self, module: &Module) -> Result<String, AotError> {
        let lowered = self.llvm_dialect(module)?;
        self.pipe(&self.mlir_translate, &["--mlir-to-llvmir"], &lowered)
    }

    /// Run a bounded, typed sequence before the required LLVM lowering pipeline.
    pub fn llvm_ir_with_passes(
        &self,
        module: &Module,
        passes: &[OptimizationPass],
    ) -> Result<String, AotError> {
        if passes.is_empty() {
            return self.llvm_ir(module);
        }
        if passes.len() > 16 {
            return Err(AotError::Invalid(
                "at most 16 optimization passes are allowed".into(),
            ));
        }
        verify(module).map_err(|e| AotError::Invalid(e.to_string()))?;
        let names = passes
            .iter()
            .map(|pass| pass.name())
            .collect::<Vec<_>>()
            .join(",");
        let pipeline = format!("--pass-pipeline=builtin.module(func.func({names}))");
        let optimized = self.pipe(&self.mlir_opt, &[&pipeline], &module.print())?;
        let lowered = self.pipe(&self.mlir_opt, LOWERING_PASSES, &optimized)?;
        self.pipe(&self.mlir_translate, &["--mlir-to-llvmir"], &lowered)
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
        self.pipe(&self.clang, &args, &ir).map(|_| ())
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

/// Whether `child` has exited, observed without reaping it on Unix (`WNOWAIT`), so its PID
/// stays reserved until the caller's `wait`.
fn exited_unreaped(child: &mut std::process::Child) -> std::io::Result<bool> {
    #[cfg(unix)]
    {
        // SAFETY: `waitid` writes only into `info`; `WNOWAIT` leaves the child waitable.
        let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
        loop {
            let rc = unsafe {
                libc::waitid(
                    libc::P_PID,
                    child.id() as libc::id_t,
                    &mut info,
                    libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
                )
            };
            if rc == 0 {
                break;
            }
            let error = std::io::Error::last_os_error();
            if error.kind() != std::io::ErrorKind::Interrupted {
                return Err(error);
            }
        }
        // `waitid` succeeded, so `info` is initialised (zero if still running).
        #[cfg(any(target_os = "linux", target_os = "android"))]
        // SAFETY: as above; Linux exposes the field through an accessor.
        let pid = unsafe { info.si_pid() };
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let pid = info.si_pid;
        Ok(pid != 0)
    }
    #[cfg(not(unix))]
    {
        Ok(child.try_wait()?.is_some())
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

    /// A tool whose grandchild keeps the output pipes open must not outlast the deadline,
    /// whether or not the tool runs in a process group of its own.
    #[cfg(unix)]
    #[test]
    fn a_grandchild_holding_the_pipes_does_not_outlast_the_deadline() {
        for isolate_tools in [false, true] {
            let mut tools = Toolchain::in_directory(Path::new("/nonexistent"));
            tools.isolate_tools = isolate_tools;
            tools.deadline = Some(Instant::now() + Duration::from_millis(300));
            let started = Instant::now();
            let mut command = Command::new("sh");
            command.args(["-c", "sleep 5 & sleep 5"]);
            let result = tools.execute(&mut command, b"");
            assert!(matches!(result, Err(AotError::Deadline)), "{result:?}");
            assert!(
                started.elapsed() < Duration::from_secs(3),
                "isolate_tools = {isolate_tools}: {:?}",
                started.elapsed()
            );
        }
        // The direct child exits at once, but its grandchild holds stdout open.
        let mut tools = Toolchain::in_directory(Path::new("/nonexistent"));
        tools.isolate_tools = false;
        tools.deadline = Some(Instant::now() + Duration::from_millis(300));
        let started = Instant::now();
        let mut command = Command::new("sh");
        command.args(["-c", "sleep 5 &"]);
        let result = tools.execute(&mut command, b"");
        assert!(matches!(result, Err(AotError::Deadline)), "{result:?}");
        assert!(started.elapsed() < Duration::from_secs(3));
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
