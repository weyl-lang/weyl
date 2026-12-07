//! Invocation of AOT shared libraries produced by `weylc compile`.

use crate::{FfiError, Kernels};
use libloading::Library;
use serde::Deserialize;
use std::path::Path;
use weyl_tir::{KernelExport, TirKernel};

type Entry = unsafe extern "C" fn(*const f64, usize, *mut f64, usize) -> i32;

#[derive(Deserialize)]
struct Manifest {
    kind: String,
    kernels: Vec<KernelExport>,
}

/// Holds the library open for the entire lifetime of all its callable functions.
pub struct NativeKernels {
    _library: Library,
    exports: Vec<KernelExport>,
    functions: Vec<Entry>,
}

fn error(message: impl ToString) -> FfiError {
    FfiError::Backend {
        backend: "native",
        message: message.to_string(),
    }
}

impl NativeKernels {
    /// Load a trusted native artifact and its generated JSON sidecar.
    ///
    /// # Safety
    /// The binary must be a Weyl-generated library whose functions implement the
    /// generated calling convention and sizes. Loading runs native initializers;
    /// callers must trust both files as executable code.
    pub unsafe fn load(binary: &Path, metadata: &Path) -> Result<Self, FfiError> {
        let manifest: Manifest =
            serde_json::from_slice(&std::fs::read(metadata).map_err(error)?).map_err(error)?;
        if manifest.kind != "shared" {
            return Err(error("loading requires a shared library"));
        }
        let path = std::fs::canonicalize(binary).map_err(error)?;
        // SAFETY: the caller promises this is trusted native code.
        let library = unsafe { Library::new(path) }.map_err(error)?;
        let mut functions = Vec::new();
        for export in &manifest.kernels {
            // SAFETY: caller promises the artifact implements the generated ABI.
            let entry = unsafe { library.get::<Entry>(export.symbol.as_bytes()) }.map_err(error)?;
            functions.push(*entry);
        }
        Ok(Self {
            _library: library,
            exports: manifest.kernels,
            functions,
        })
    }

    pub fn len(&self) -> usize {
        self.exports.len()
    }
    pub fn is_empty(&self) -> bool {
        self.exports.is_empty()
    }
    pub fn export(&self, index: usize) -> Result<&KernelExport, FfiError> {
        self.exports.get(index).ok_or(FfiError::Index {
            index,
            len: self.len(),
        })
    }
    pub fn describe(&self, index: usize) -> Result<String, FfiError> {
        let export = self.export(index)?;
        Kernels::new(vec![export.kernel.clone()]).describe(0)
    }
    pub fn call(&self, index: usize, input: &[f64]) -> Result<Vec<f64>, FfiError> {
        let mut output = vec![0.0; self.export(index)?.output_len];
        self.call_into(index, input, &mut output)?;
        Ok(output)
    }

    /// Invoke without allocation, for repeated numerical execution.
    pub fn call_into(
        &self,
        index: usize,
        input: &[f64],
        output: &mut [f64],
    ) -> Result<(), FfiError> {
        let export = self.export(index)?;
        if input.len() != export.input_len {
            return Err(FfiError::Length {
                expected: export.input_len,
                found: input.len(),
            });
        }
        if output.len() != export.output_len {
            return Err(FfiError::Length {
                expected: export.output_len,
                found: output.len(),
            });
        }
        // SAFETY: load established the callable signature; buffers are disjoint,
        // live, and match the generated metadata. The library is still owned here.
        let status = unsafe {
            (self.functions[index])(
                input.as_ptr(),
                input.len(),
                output.as_mut_ptr(),
                output.len(),
            )
        };
        if status != 0 {
            return Err(error(format!("{} returned {status}", export.symbol)));
        }
        Ok(())
    }

    /// Use compiled matvecs to supply a dense matrix to the chosen numerical solver.
    pub fn spectrum(&self, index: usize, backend: &str) -> Result<Vec<f64>, FfiError> {
        let export = self.export(index)?;
        let TirKernel::MatVec {
            basis, precision, ..
        } = &export.kernel
        else {
            return Err(error("spectrum requires a matvec kernel"));
        };
        let n = basis.dim();
        if *precision != weyl_tir::Precision::F64 || export.input_len != n || export.output_len != n
        {
            return Err(error(
                "native dense real spectrum requires an f64 real matvec kernel (paired complex or double-double layouts are not supported)",
            ));
        }
        let mut matrix = vec![
            0.0;
            n.checked_mul(n)
                .ok_or_else(|| error("matrix size overflow"))?
        ];
        let mut unit = vec![0.0; n];
        for j in 0..n {
            unit[j] = 1.0;
            let column = self.call(index, &unit)?;
            unit[j] = 0.0;
            for (i, value) in column.into_iter().enumerate() {
                matrix[i * n + j] = value;
            }
        }
        crate::dense::check_symmetric(n, &matrix)?;
        let solver = crate::dense::solver(backend)?;
        solver.eigenvalues(n, &matrix)
    }
}
