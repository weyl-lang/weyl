//! The C interface declared in `include/weyl.h`.
//!
//! Every function checks its pointers, converts errors to codes or messages, and
//! catches panics: nothing unwinds into foreign code.

use std::ffi::{CStr, CString, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};

use weyl_tir::TirKernel;

use crate::{FfiError, Kernels};

/// Bumped on every incompatible change to `include/weyl.h`. Version 2 changed the
/// `weyl_kernel_apply` signature to take separate input and output lengths.
pub const WEYL_ABI_VERSION: u32 = 2;

pub const WEYL_E_NULL: c_int = -1;
pub const WEYL_E_KIND: c_int = -2;
pub const WEYL_E_LENGTH: c_int = -3;
pub const WEYL_E_PRECISION: c_int = -4;
pub const WEYL_E_INDEX: c_int = -5;
pub const WEYL_E_PANIC: c_int = -6;

/// The opaque handle of the C interface.
#[allow(non_camel_case_types)]
pub struct weyl_kernels(Kernels);

#[allow(non_camel_case_types)]
pub struct weyl_neural_runtime(weyl_neural_rt::Runtime);

fn neural_error(error: *mut *mut c_char, message: &str) {
    if !error.is_null() {
        // SAFETY: neural entry points require writable error storage when non-null.
        unsafe { *error = to_c(message) };
    }
}

/// Load a neural runtime, including its optional configured reference command.
/// # Safety
/// `json` must be null or NUL-terminated; `error` null or valid for a pointer write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weyl_neural_from_json(
    json: *const c_char,
    error: *mut *mut c_char,
) -> *mut weyl_neural_runtime {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<_, String> {
        if json.is_null() {
            return Err("null neural runtime JSON".into());
        }
        // SAFETY: caller promises a NUL-terminated input.
        let text = unsafe { CStr::from_ptr(json) }
            .to_str()
            .map_err(|error| error.to_string())?;
        weyl_neural_rt::Runtime::from_json(text).map_err(|error| error.to_string())
    }));
    match result {
        Ok(Ok(runtime)) => Box::into_raw(Box::new(weyl_neural_runtime(runtime))),
        Ok(Err(message)) => {
            neural_error(error, &message);
            std::ptr::null_mut()
        }
        Err(_) => {
            neural_error(error, "neural runtime panicked");
            std::ptr::null_mut()
        }
    }
}

/// Evaluate one configuration. Returned JSON includes uncertainty and provenance.
/// # Safety
/// `runtime` must be null or a live handle; `configuration` null or NUL-terminated;
/// `error` null or valid for a pointer write. Free returned text with `weyl_string_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weyl_neural_evaluate_json(
    runtime: *const weyl_neural_runtime,
    configuration: *const c_char,
    error: *mut *mut c_char,
) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<_, String> {
        if runtime.is_null() || configuration.is_null() {
            return Err("null neural handle or configuration".into());
        }
        // SAFETY: caller promises a live handle and a NUL-terminated input.
        let (runtime, text) = unsafe { (&*runtime, CStr::from_ptr(configuration)) };
        let configuration =
            serde_json::from_slice(text.to_bytes()).map_err(|error| error.to_string())?;
        let evaluation = runtime
            .0
            .evaluate(&configuration)
            .map_err(|error| error.to_string())?;
        serde_json::to_string(&evaluation).map_err(|error| error.to_string())
    }));
    match result {
        Ok(Ok(text)) => to_c(&text),
        Ok(Err(message)) => {
            neural_error(error, &message);
            std::ptr::null_mut()
        }
        Err(_) => {
            neural_error(error, "neural evaluation panicked");
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// `runtime` must be null or an owned handle returned by `weyl_neural_from_json`, freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weyl_neural_free(runtime: *mut weyl_neural_runtime) {
    if !runtime.is_null() {
        // SAFETY: caller transfers ownership of the handle.
        drop(unsafe { Box::from_raw(runtime) });
    }
}

fn code(error: &FfiError) -> c_int {
    match error {
        FfiError::Index { .. } => WEYL_E_INDEX,
        FfiError::Kind { .. } => WEYL_E_KIND,
        FfiError::Length { .. } => WEYL_E_LENGTH,
        FfiError::Precision => WEYL_E_PRECISION,
        FfiError::Json(_) | FfiError::NotSymmetric { .. } | FfiError::Backend { .. } => WEYL_E_KIND,
    }
}

fn guarded(body: impl FnOnce() -> Result<(), c_int>) -> c_int {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(())) => 0,
        Ok(Err(code)) => code,
        Err(_) => WEYL_E_PANIC,
    }
}

fn to_c(text: &str) -> *mut c_char {
    CString::new(text.replace('\0', " ")).map_or(std::ptr::null_mut(), CString::into_raw)
}

#[unsafe(no_mangle)]
pub extern "C" fn weyl_abi_version() -> u32 {
    WEYL_ABI_VERSION
}

/// # Safety
/// `json` must be null or a NUL-terminated string; `error` null or valid for a write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weyl_kernels_from_json(
    json: *const c_char,
    error: *mut *mut c_char,
) -> *mut weyl_kernels {
    let report = |message: &str| {
        if !error.is_null() {
            // SAFETY: the caller promises that a non-null `error` can be written.
            unsafe { *error = to_c(message) };
        }
        std::ptr::null_mut()
    };
    if json.is_null() {
        return report("the JSON text is a null pointer");
    }
    // SAFETY: non-null and NUL-terminated by the caller's promise.
    let text = unsafe { CStr::from_ptr(json) };
    let parsed = catch_unwind(|| {
        text.to_str()
            .map_err(|e| e.to_string())
            .and_then(|t| Kernels::from_json(t).map_err(|e| e.to_string()))
    });
    match parsed {
        Ok(Ok(kernels)) => Box::into_raw(Box::new(weyl_kernels(kernels))),
        Ok(Err(message)) => report(&message),
        Err(_) => report("an internal error was caught at the boundary"),
    }
}

/// # Safety
/// `kernels` must be null or a handle from [`weyl_kernels_from_json`] not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weyl_kernels_free(kernels: *mut weyl_kernels) {
    if !kernels.is_null() {
        // SAFETY: a live handle from `Box::into_raw`, by the caller's promise.
        drop(unsafe { Box::from_raw(kernels) });
    }
}

/// # Safety
/// `text` must be null or a string returned by this library and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weyl_string_free(text: *mut c_char) {
    if !text.is_null() {
        // SAFETY: from `CString::into_raw`, by the caller's promise.
        drop(unsafe { CString::from_raw(text) });
    }
}

/// # Safety
/// `kernels` must be null or a live handle.
unsafe fn handle<'a>(kernels: *const weyl_kernels) -> Result<&'a Kernels, c_int> {
    // SAFETY: null or live, by the caller's promise.
    unsafe { kernels.as_ref() }.map(|k| &k.0).ok_or(WEYL_E_NULL)
}

/// # Safety
/// `kernels` must be null or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weyl_kernels_len(kernels: *const weyl_kernels) -> usize {
    // SAFETY: forwarded promise.
    unsafe { handle(kernels) }.map_or(0, Kernels::len)
}

/// # Safety
/// `kernels` must be null or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weyl_kernel_kind(kernels: *const weyl_kernels, index: usize) -> c_int {
    // SAFETY: forwarded promise.
    match unsafe { handle(kernels) }.and_then(|k| k.get(index).map_err(|e| code(&e))) {
        Ok(TirKernel::MatVec { .. }) => 0,
        Ok(TirKernel::AffineMap(_)) => 3,
        Ok(TirKernel::Tensor(_)) => 4,
        Ok(TirKernel::SeriesTable { .. }) => 1,
        Ok(TirKernel::MultiSeriesTable { .. } | TirKernel::OperatorSeries { .. }) => 2,
        Err(code) => code,
    }
}

/// # Safety
/// `kernels` must be null or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weyl_kernel_size(kernels: *const weyl_kernels, index: usize) -> usize {
    // SAFETY: forwarded promise.
    unsafe { handle(kernels) }
        .ok()
        .and_then(|k| k.size(index).ok())
        .unwrap_or(0)
}

/// # Safety
/// `kernels` must be null or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weyl_kernel_describe(
    kernels: *const weyl_kernels,
    index: usize,
) -> *mut c_char {
    // SAFETY: forwarded promise.
    let Ok(kernels) = (unsafe { handle(kernels) }) else {
        return std::ptr::null_mut();
    };
    match catch_unwind(AssertUnwindSafe(|| kernels.describe(index))) {
        Ok(Ok(text)) => to_c(&text),
        _ => std::ptr::null_mut(),
    }
}

/// # Safety
/// `kernels` must be null or a live handle; `value` null or valid for a write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weyl_kernel_eval(
    kernels: *const weyl_kernels,
    index: usize,
    x: f64,
    value: *mut f64,
) -> c_int {
    guarded(|| {
        // SAFETY: forwarded promise.
        let kernels = unsafe { handle(kernels) }?;
        if value.is_null() {
            return Err(WEYL_E_NULL);
        }
        let result = kernels.eval(index, x).map_err(|e| code(&e))?;
        // SAFETY: non-null and writable by the caller's promise.
        unsafe { *value = result };
        Ok(())
    })
}

/// # Safety
/// `kernels` must be null or a live handle; `point` null or valid for `len` reads;
/// `value` null or valid for a write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weyl_kernel_eval_at(
    kernels: *const weyl_kernels,
    index: usize,
    point: *const f64,
    len: usize,
    value: *mut f64,
) -> c_int {
    guarded(|| {
        // SAFETY: forwarded promise.
        let kernels = unsafe { handle(kernels) }?;
        if value.is_null() || (point.is_null() && len > 0) {
            return Err(WEYL_E_NULL);
        }
        // SAFETY: `len` readable numbers by the caller's promise.
        let point = if len == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(point, len) }
        };
        let result = kernels.eval_at(index, point).map_err(|e| code(&e))?;
        // SAFETY: non-null and writable by the caller's promise.
        unsafe { *value = result };
        Ok(())
    })
}

/// # Safety
/// `kernels` must be null or a live handle; `input` and `output` null or valid for
/// `input_len` reads and `output_len` writes respectively, and not overlapping.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weyl_kernel_apply(
    kernels: *const weyl_kernels,
    index: usize,
    input: *const f64,
    input_len: usize,
    output: *mut f64,
    output_len: usize,
) -> c_int {
    guarded(|| {
        // SAFETY: forwarded promise.
        let kernels = unsafe { handle(kernels) }?;
        if (input.is_null() && input_len > 0) || (output.is_null() && output_len > 0) {
            return Err(WEYL_E_NULL);
        }
        // SAFETY: `input_len` readable numbers by the caller's promise.
        let input = if input_len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(input, input_len) }
        };
        let result = kernels.apply(index, input).map_err(|e| code(&e))?;
        if result.len() != output_len {
            return Err(WEYL_E_LENGTH);
        }
        if output_len > 0 {
            // SAFETY: `output_len` writable numbers by the caller's promise.
            unsafe { std::slice::from_raw_parts_mut(output, output_len) }.copy_from_slice(&result);
        }
        Ok(())
    })
}
