//! HDF5 export through the library's C API (1.10 or later: 64-bit identifiers).
//!
//! [`File`] writes groups, `f64`/`u64`/`i64`/`u32`/`u8` datasets of any shape, UTF-8
//! text datasets and scalar string attributes, and reads them back. [`Kernels::write_hdf5`] lays out
//! compiled kernels in it: one group per kernel with its kind, description and error
//! grade as attributes, its full TIR JSON as the UTF-8 byte dataset `tir_json` (it grows
//! with the kernel, past what an object header holds as an attribute), and its numbers
//! as datasets — the basis states and Pauli terms of a matvec kernel, the coefficients
//! of a series (each exact rational also as `f64`), the exponent matrix of a
//! multivariate series. The `f64` values are numerical data; the exact values stay in
//! `tir_json`.

use std::cell::Cell;
use std::ffi::{CString, c_char, c_int, c_uint, c_void};
use std::path::Path;
use std::sync::{Mutex, MutexGuard, OnceLock};

use weyl_canonical::PauliAxis;
use weyl_tir::TirKernel;

use crate::{FfiError, Kernels};

#[allow(non_camel_case_types)]
type hid_t = i64;
#[allow(non_camel_case_types)]
type herr_t = c_int;
#[allow(non_camel_case_types)]
type hsize_t = u64;

const H5P_DEFAULT: hid_t = 0;
const H5S_ALL: hid_t = 0;
const H5F_ACC_RDONLY: c_uint = 0x0000;
const H5F_ACC_TRUNC: c_uint = 0x0002;
const H5S_SCALAR: c_int = 0;
const H5S_SIMPLE: c_int = 1;
const H5S_NULL: c_int = 2;
const H5T_INTEGER: c_int = 0;
const H5T_FLOAT: c_int = 1;
const H5T_STRING: c_int = 3;
const H5T_SGN_NONE: c_int = 0;

unsafe extern "C" {
    fn H5open() -> herr_t;
    fn H5Eset_auto2(stack: hid_t, func: *const c_void, data: *mut c_void) -> herr_t;
    fn H5Fcreate(name: *const c_char, flags: c_uint, fcpl: hid_t, fapl: hid_t) -> hid_t;
    fn H5Fopen(name: *const c_char, flags: c_uint, fapl: hid_t) -> hid_t;
    fn H5Fclose(file: hid_t) -> herr_t;
    fn H5Gcreate2(loc: hid_t, name: *const c_char, lcpl: hid_t, gcpl: hid_t, gapl: hid_t) -> hid_t;
    fn H5Gclose(group: hid_t) -> herr_t;
    fn H5Screate(class: c_int) -> hid_t;
    fn H5Screate_simple(rank: c_int, dims: *const hsize_t, maxdims: *const hsize_t) -> hid_t;
    fn H5Sget_simple_extent_ndims(space: hid_t) -> c_int;
    fn H5Sget_simple_extent_dims(space: hid_t, dims: *mut hsize_t, maxdims: *mut hsize_t) -> c_int;
    fn H5Sclose(space: hid_t) -> herr_t;
    fn H5Dcreate2(
        loc: hid_t,
        name: *const c_char,
        dtype: hid_t,
        space: hid_t,
        lcpl: hid_t,
        dcpl: hid_t,
        dapl: hid_t,
    ) -> hid_t;
    fn H5Dopen2(loc: hid_t, name: *const c_char, dapl: hid_t) -> hid_t;
    fn H5Dget_space(dataset: hid_t) -> hid_t;
    fn H5Dwrite(
        dataset: hid_t,
        mem_type: hid_t,
        mem_space: hid_t,
        file_space: hid_t,
        xfer: hid_t,
        buf: *const c_void,
    ) -> herr_t;
    fn H5Dread(
        dataset: hid_t,
        mem_type: hid_t,
        mem_space: hid_t,
        file_space: hid_t,
        xfer: hid_t,
        buf: *mut c_void,
    ) -> herr_t;
    fn H5Dclose(dataset: hid_t) -> herr_t;
    fn H5Tcopy(dtype: hid_t) -> hid_t;
    fn H5Tset_size(dtype: hid_t, size: usize) -> herr_t;
    fn H5Tget_size(dtype: hid_t) -> usize;
    fn H5Tclose(dtype: hid_t) -> herr_t;
    fn H5Tget_class(dtype: hid_t) -> c_int;
    fn H5Tget_sign(dtype: hid_t) -> c_int;
    fn H5Tis_variable_str(dtype: hid_t) -> c_int;
    fn H5Dget_type(dataset: hid_t) -> hid_t;
    fn H5Acreate2(
        loc: hid_t,
        name: *const c_char,
        dtype: hid_t,
        space: hid_t,
        acpl: hid_t,
        aapl: hid_t,
    ) -> hid_t;
    fn H5Aopen_by_name(
        loc: hid_t,
        object: *const c_char,
        name: *const c_char,
        aapl: hid_t,
        lapl: hid_t,
    ) -> hid_t;
    fn H5Aget_type(attr: hid_t) -> hid_t;
    fn H5Aget_space(attr: hid_t) -> hid_t;
    fn H5Sget_simple_extent_type(space: hid_t) -> c_int;
    fn H5Awrite(attr: hid_t, mem_type: hid_t, buf: *const c_void) -> herr_t;
    fn H5Aread(attr: hid_t, mem_type: hid_t, buf: *mut c_void) -> herr_t;
    fn H5Aclose(attr: hid_t) -> herr_t;
    static H5T_NATIVE_DOUBLE_g: hid_t;
    static H5T_NATIVE_ULLONG_g: hid_t;
    static H5T_NATIVE_LLONG_g: hid_t;
    static H5T_NATIVE_UINT_g: hid_t;
    static H5T_NATIVE_UCHAR_g: hid_t;
    static H5T_C_S1_g: hid_t;
}

fn failure(message: impl Into<String>) -> FfiError {
    FfiError::Backend {
        backend: "hdf5",
        message: message.into(),
    }
}

/// A file path as HDF5 receives it: its bytes on Unix, so no name is altered.
fn path_name(path: &Path) -> Result<CString, FfiError> {
    #[cfg(unix)]
    let bytes = std::os::unix::ffi::OsStrExt::as_bytes(path.as_os_str()).to_vec();
    #[cfg(not(unix))]
    let bytes = path
        .to_str()
        .ok_or_else(|| failure(format!("the path {} is not Unicode", path.display())))?
        .as_bytes()
        .to_vec();
    CString::new(bytes)
        .map_err(|_| failure(format!("the path {} contains a NUL byte", path.display())))
}

fn name(text: &str) -> Result<CString, FfiError> {
    CString::new(text).map_err(|_| failure(format!("the name {text:?} contains a NUL byte")))
}

fn check(id: i64, what: &str) -> Result<i64, FfiError> {
    if id < 0 {
        Err(failure(format!("{what} failed")))
    } else {
        Ok(id)
    }
}

/// Enter the library: initialize it once, silence its error printing on this thread
/// (the error stack is per thread; failures are reported as `Err`), and hold the
/// process-wide lock for the caller's duration. HDF5 builds without thread safety are
/// common, so every call into it is serialized here.
fn enter() -> Result<MutexGuard<'static, ()>, FfiError> {
    static LOCK: Mutex<()> = Mutex::new(());
    static INIT: OnceLock<herr_t> = OnceLock::new();
    thread_local! {
        static SILENT: Cell<bool> = const { Cell::new(false) };
    }
    // No HDF5 state is left half-changed by a panic in Rust code, so a poisoned lock
    // is still usable.
    let guard = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    // SAFETY: `H5open` takes no arguments; `H5Eset_auto2` takes the default stack and a
    // null handler. Both run under the lock.
    let status = *INIT.get_or_init(|| unsafe { H5open() });
    check(i64::from(status), "initializing HDF5")?;
    if !SILENT.get() {
        unsafe {
            H5Eset_auto2(0, std::ptr::null(), std::ptr::null_mut());
        }
        SILENT.set(true);
    }
    Ok(guard)
}

mod sealed {
    pub trait Sealed {}
}

/// The element types this module writes. Sealed: [`File::dataset`] and [`File::read`]
/// hand slices of `T` to the library as `T::native()`, so only primitives whose layout
/// is that native type may implement it.
pub trait Element: Copy + Default + sealed::Sealed {
    fn native() -> hid_t;
    /// The HDF5 type class and signedness, so reads never convert across them.
    const CLASS: c_int;
    const SIGNED: bool;
}

macro_rules! element {
    ($t:ty, $g:ident, $class:ident, $signed:expr) => {
        impl sealed::Sealed for $t {}
        impl Element for $t {
            const CLASS: c_int = $class;
            const SIGNED: bool = $signed;
            fn native() -> hid_t {
                // SAFETY: a global the library sets in `H5open`, which `init` ran.
                unsafe { $g }
            }
        }
    };
}
element!(f64, H5T_NATIVE_DOUBLE_g, H5T_FLOAT, true);
element!(u64, H5T_NATIVE_ULLONG_g, H5T_INTEGER, false);
element!(i64, H5T_NATIVE_LLONG_g, H5T_INTEGER, true);
element!(u32, H5T_NATIVE_UINT_g, H5T_INTEGER, false);
element!(u8, H5T_NATIVE_UCHAR_g, H5T_INTEGER, false);

/// An open HDF5 file. Dropping it closes the file and ignores any failure of the final
/// flush; a writer finishes with [`File::close`] to learn whether the data reached it.
pub struct File {
    id: hid_t,
}

impl Drop for File {
    fn drop(&mut self) {
        let _serial = enter();
        // SAFETY: `id` is an open file this value owns.
        unsafe {
            H5Fclose(self.id);
        }
    }
}

/// A closer for one identifier.
struct Handle(hid_t, unsafe extern "C" fn(hid_t) -> herr_t);

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: the identifier is open and owned here; the closer matches its kind.
        unsafe {
            (self.1)(self.0);
        }
    }
}

impl File {
    /// Close the file, flushing everything written to it, and report a failure — a full
    /// disk or an exhausted quota surfaces here, not in the earlier writes.
    pub fn close(self) -> Result<(), FfiError> {
        let id = self.id;
        std::mem::forget(self);
        let _serial = enter()?;
        // SAFETY: `id` is an open file this value owned; `forget` keeps `Drop` from
        // closing it a second time.
        check(i64::from(unsafe { H5Fclose(id) }), "closing the file").map(|_| ())
    }

    /// Create (or truncate) a file.
    pub fn create(path: &Path) -> Result<Self, FfiError> {
        let _serial = enter()?;
        let path_c = path_name(path)?;
        // SAFETY: a NUL-terminated path and default property lists.
        let id = unsafe { H5Fcreate(path_c.as_ptr(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT) };
        Ok(Self {
            id: check(id, &format!("creating {}", path.display()))?,
        })
    }

    /// Open a file to read.
    pub fn open(path: &Path) -> Result<Self, FfiError> {
        let _serial = enter()?;
        let path_c = path_name(path)?;
        // SAFETY: as above.
        let id = unsafe { H5Fopen(path_c.as_ptr(), H5F_ACC_RDONLY, H5P_DEFAULT) };
        Ok(Self {
            id: check(id, &format!("opening {}", path.display()))?,
        })
    }

    /// Create a group at an absolute or relative path (its parent must exist).
    pub fn group(&self, path: &str) -> Result<(), FfiError> {
        let _serial = enter()?;
        let c = name(path)?;
        // SAFETY: an open file, a NUL-terminated name, default property lists.
        let id = unsafe { H5Gcreate2(self.id, c.as_ptr(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT) };
        let _group = Handle(check(id, &format!("creating group {path}"))?, H5Gclose);
        Ok(())
    }

    /// Write a dataset of the given shape (row-major).
    pub fn dataset<T: Element>(
        &self,
        path: &str,
        shape: &[usize],
        data: &[T],
    ) -> Result<(), FfiError> {
        let _serial = enter()?;
        let count = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d));
        if count != Some(data.len()) {
            return Err(FfiError::Length {
                expected: count.unwrap_or(usize::MAX),
                found: data.len(),
            });
        }
        let dims: Vec<hsize_t> = shape.iter().map(|&d| d as hsize_t).collect();
        let rank = c_int::try_from(dims.len()).map_err(|_| failure("too many dimensions"))?;
        let c = name(path)?;
        // SAFETY: `dims` has `rank` entries; the dataset is written from `data`, whose
        // length is the product of the dimensions, in the matching native type.
        unsafe {
            let space = Handle(
                check(
                    H5Screate_simple(rank, dims.as_ptr(), std::ptr::null()),
                    "creating a dataspace",
                )?,
                H5Sclose,
            );
            let dataset = Handle(
                check(
                    H5Dcreate2(
                        self.id,
                        c.as_ptr(),
                        T::native(),
                        space.0,
                        H5P_DEFAULT,
                        H5P_DEFAULT,
                        H5P_DEFAULT,
                    ),
                    &format!("creating dataset {path}"),
                )?,
                H5Dclose,
            );
            if data.is_empty() {
                return Ok(());
            }
            check(
                i64::from(H5Dwrite(
                    dataset.0,
                    T::native(),
                    H5S_ALL,
                    H5S_ALL,
                    H5P_DEFAULT,
                    data.as_ptr().cast(),
                )),
                &format!("writing dataset {path}"),
            )?;
        }
        Ok(())
    }

    /// Read a dataset: its shape and its elements, row-major.
    pub fn read<T: Element>(&self, path: &str) -> Result<(Vec<usize>, Vec<T>), FfiError> {
        let _serial = enter()?;
        let c = name(path)?;
        // SAFETY: the buffer is sized from the dataset's own extent before reading.
        unsafe {
            let dataset = Handle(
                check(
                    H5Dopen2(self.id, c.as_ptr(), H5P_DEFAULT),
                    &format!("opening {path}"),
                )?,
                H5Dclose,
            );
            let stored = Handle(
                check(H5Dget_type(dataset.0), "reading a dataset type")?,
                H5Tclose,
            );
            let (class, size) = (H5Tget_class(stored.0), H5Tget_size(stored.0));
            let signed = class != H5T_INTEGER || H5Tget_sign(stored.0) != H5T_SGN_NONE;
            // Same class and signedness, no narrowing: reading never loses information.
            if class != T::CLASS || signed != T::SIGNED || size > std::mem::size_of::<T>() {
                return Err(failure(format!(
                    "{path} holds {size}-byte elements of class {class} (signed: {signed}), \
                     which do not read losslessly as {}",
                    std::any::type_name::<T>()
                )));
            }
            let space = Handle(
                check(H5Dget_space(dataset.0), "reading a dataspace")?,
                H5Sclose,
            );
            // A null and a scalar dataspace both have rank 0, with no element and one;
            // a shape of rank 0 here always means one element, so a null space has no
            // shape to read as.
            match H5Sget_simple_extent_type(space.0) {
                H5S_SCALAR | H5S_SIMPLE => {}
                H5S_NULL => {
                    return Err(failure(format!(
                        "{path} has a null dataspace: it holds no elements and no shape"
                    )));
                }
                _ => return Err(failure(format!("{path} has no simple extent"))),
            }
            let rank = H5Sget_simple_extent_ndims(space.0);
            if rank < 0 {
                return Err(failure(format!("{path} has no simple extent")));
            }
            let mut dims = vec![0 as hsize_t; rank as usize];
            if H5Sget_simple_extent_dims(space.0, dims.as_mut_ptr(), std::ptr::null_mut()) < 0 {
                return Err(failure(format!("reading the extent of {path}")));
            }
            let too_large = || failure(format!("{path} is too large to read into memory"));
            let shape = dims
                .iter()
                .map(|&d| usize::try_from(d).map_err(|_| too_large()))
                .collect::<Result<Vec<usize>, _>>()?;
            let count = shape
                .iter()
                .try_fold(1usize, |count, &d| count.checked_mul(d))
                .filter(|count| {
                    count
                        .checked_mul(size_of::<T>())
                        .is_some_and(|b| b <= isize::MAX as usize)
                })
                .ok_or_else(too_large)?;
            let mut data = vec![T::default(); count];
            if count > 0 {
                check(
                    i64::from(H5Dread(
                        dataset.0,
                        T::native(),
                        H5S_ALL,
                        H5S_ALL,
                        H5P_DEFAULT,
                        data.as_mut_ptr().cast(),
                    )),
                    &format!("reading {path}"),
                )?;
            }
            Ok((shape, data))
        }
    }

    /// Write UTF-8 text as a one-dimensional `u8` dataset: unlike an attribute, it has
    /// no size limit.
    pub fn text(&self, path: &str, value: &str) -> Result<(), FfiError> {
        self.dataset(path, &[value.len()], value.as_bytes())
    }

    /// Read a dataset written by [`File::text`].
    pub fn read_text(&self, path: &str) -> Result<String, FfiError> {
        let (shape, bytes) = self.read::<u8>(path)?;
        if shape.len() != 1 {
            return Err(failure(format!(
                "{path} is not a one-dimensional byte dataset"
            )));
        }
        String::from_utf8(bytes).map_err(|_| failure(format!("{path} is not UTF-8")))
    }

    /// Attach a string attribute to the object at `object` (`"/"` for the file).
    pub fn attribute(&self, object: &str, key: &str, value: &str) -> Result<(), FfiError> {
        let _serial = enter()?;
        let (object_c, key_c) = (name(object)?, name(key)?);
        let group = self.open_object(object, &object_c)?;
        // SAFETY: a fixed-size string type of exactly the value's length (at least 1),
        // written from the value's bytes.
        unsafe {
            let dtype = Handle(
                check(H5Tcopy(H5T_C_S1_g), "copying the string type")?,
                H5Tclose,
            );
            check(
                i64::from(H5Tset_size(dtype.0, value.len().max(1))),
                "sizing the string type",
            )?;
            let space = Handle(
                check(H5Screate(H5S_SCALAR), "creating a scalar space")?,
                H5Sclose,
            );
            let attribute = Handle(
                check(
                    H5Acreate2(
                        group.0,
                        key_c.as_ptr(),
                        dtype.0,
                        space.0,
                        H5P_DEFAULT,
                        H5P_DEFAULT,
                    ),
                    &format!("creating attribute {key} on {object}"),
                )?,
                H5Aclose,
            );
            let mut bytes = value.as_bytes().to_vec();
            if bytes.is_empty() {
                bytes.push(0);
            }
            check(
                i64::from(H5Awrite(attribute.0, dtype.0, bytes.as_ptr().cast())),
                &format!("writing attribute {key}"),
            )?;
        }
        Ok(())
    }

    /// Read a string attribute.
    pub fn read_attribute(&self, object: &str, key: &str) -> Result<String, FfiError> {
        let _serial = enter()?;
        let (object_c, key_c) = (name(object)?, name(key)?);
        // SAFETY: the buffer is sized from the attribute's own type.
        unsafe {
            let attribute = Handle(
                check(
                    H5Aopen_by_name(
                        self.id,
                        object_c.as_ptr(),
                        key_c.as_ptr(),
                        H5P_DEFAULT,
                        H5P_DEFAULT,
                    ),
                    &format!("opening attribute {key} on {object}"),
                )?,
                H5Aclose,
            );
            let dtype = Handle(
                check(H5Aget_type(attribute.0), "reading an attribute type")?,
                H5Tclose,
            );
            if H5Tget_class(dtype.0) != H5T_STRING || H5Tis_variable_str(dtype.0) != 0 {
                return Err(failure(format!(
                    "attribute {key} on {object} is not a fixed-length string"
                )));
            }
            // `H5Aread` fills every element of the attribute's space; the buffer
            // holds exactly one.
            let space = Handle(
                check(H5Aget_space(attribute.0), "reading an attribute space")?,
                H5Sclose,
            );
            if H5Sget_simple_extent_type(space.0) != H5S_SCALAR {
                return Err(failure(format!(
                    "attribute {key} on {object} is not a scalar string"
                )));
            }
            let size = H5Tget_size(dtype.0);
            let mut bytes = vec![0u8; size];
            check(
                i64::from(H5Aread(attribute.0, dtype.0, bytes.as_mut_ptr().cast())),
                &format!("reading attribute {key}"),
            )?;
            while bytes.last() == Some(&0) {
                bytes.pop();
            }
            String::from_utf8(bytes).map_err(|_| failure(format!("attribute {key} is not UTF-8")))
        }
    }

    fn open_object(&self, object: &str, object_c: &CString) -> Result<Handle, FfiError> {
        unsafe extern "C" {
            fn H5Oopen(loc: hid_t, name: *const c_char, lapl: hid_t) -> hid_t;
            fn H5Oclose(object: hid_t) -> herr_t;
        }
        // SAFETY: an open file and a NUL-terminated path.
        let id = unsafe { H5Oopen(self.id, object_c.as_ptr(), H5P_DEFAULT) };
        Ok(Handle(check(id, &format!("opening {object}"))?, H5Oclose))
    }
}

impl Kernels {
    /// Write every kernel to an HDF5 file, one group `/kernel_<i>` each.
    pub fn write_hdf5(&self, path: &Path) -> Result<(), FfiError> {
        let file = File::create(path)?;
        file.attribute("/", "format", "weyl kernels")?;
        file.attribute("/", "kernels", &self.len().to_string())?;
        for index in 0..self.len() {
            let kernel = self.get(index)?;
            let group = format!("/kernel_{index}");
            file.group(&group)?;
            file.attribute(&group, "kind", crate::kind(kernel))?;
            file.attribute(&group, "description", &self.describe(index)?)?;
            file.text(
                &format!("{group}/tir_json"),
                &serde_json::to_string(kernel).expect("kernels serialize"),
            )?;
            match kernel {
                TirKernel::MatVec {
                    basis,
                    terms,
                    precision,
                } => {
                    file.attribute(&group, "n_qubits", &basis.n_qubits.to_string())?;
                    file.attribute(&group, "precision", &format!("{precision:?}"))?;
                    file.dataset(
                        &format!("{group}/basis_states"),
                        &[basis.states.len()],
                        &basis.states,
                    )?;
                    let coefficients: Vec<f64> = terms.iter().map(|t| t.coeff.to_f64()).collect();
                    let phases: Vec<u32> = terms.iter().map(|t| t.phase as u32).collect();
                    let mut offsets = vec![0u64];
                    let (mut sites, mut axes) = (Vec::new(), Vec::new());
                    for term in terms {
                        for (site, axis) in term.word.entries() {
                            sites.push(site);
                            axes.push(match axis {
                                PauliAxis::X => 1u32,
                                PauliAxis::Y => 2,
                                PauliAxis::Z => 3,
                            });
                        }
                        offsets.push(sites.len() as u64);
                    }
                    file.dataset(
                        &format!("{group}/term_coefficients"),
                        &[terms.len()],
                        &coefficients,
                    )?;
                    file.dataset(&format!("{group}/term_phases"), &[terms.len()], &phases)?;
                    file.dataset(&format!("{group}/term_offsets"), &[offsets.len()], &offsets)?;
                    file.dataset(&format!("{group}/term_sites"), &[sites.len()], &sites)?;
                    file.dataset(&format!("{group}/term_axes"), &[axes.len()], &axes)?;
                    file.attribute(
                        &group,
                        "term_layout",
                        "term t is coefficient[t] · i^phase[t] · Π_{o in offsets[t]..offsets[t+1]} σ^{axes[o]}_{sites[o]}, axes 1=X 2=Y 3=Z",
                    )?;
                }
                TirKernel::SeriesTable { var, coeffs, err } => {
                    file.attribute(&group, "variable", var)?;
                    file.attribute(&group, "error", &err.to_string())?;
                    let values: Vec<f64> = coeffs.iter().map(|c| c.to_f64()).collect();
                    file.dataset(&format!("{group}/coefficients"), &[values.len()], &values)?;
                }
                TirKernel::MultiSeriesTable { vars, terms, err }
                | TirKernel::OperatorSeries {
                    vars, terms, err, ..
                } => {
                    file.attribute(&group, "variables", &vars.join(","))?;
                    file.attribute(&group, "error", &err.to_string())?;
                    let exponents: Vec<u32> =
                        terms.iter().flat_map(|(e, _)| e.iter().copied()).collect();
                    let values: Vec<f64> = terms.iter().map(|(_, c)| c.to_f64()).collect();
                    file.dataset(
                        &format!("{group}/exponents"),
                        &[terms.len(), vars.len()],
                        &exponents,
                    )?;
                    file.dataset(&format!("{group}/coefficients"), &[values.len()], &values)?;
                }
                TirKernel::AffineMap(map) => {
                    file.attribute(&group, "error", &map.err.to_string())?;
                    file.attribute(&group, "inputs", &map.inputs.join(","))?;
                }
                TirKernel::Tensor(_) => {}
            }
        }
        file.close()
    }
}

/// Write named vectors (spectra, states, sweeps) as one-dimensional datasets in a new
/// file, with string attributes on the root.
pub fn write_vectors(
    path: &Path,
    vectors: &[(&str, &[f64])],
    attributes: &[(&str, &str)],
) -> Result<(), FfiError> {
    let file = File::create(path)?;
    for (key, value) in attributes {
        file.attribute("/", key, value)?;
    }
    for (key, data) in vectors {
        file.dataset(&format!("/{key}"), &[data.len()], data)?;
    }
    file.close()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dataset of rank 0 over a dataspace of `class`, holding `value` when scalar.
    fn rank_zero(file: &File, path: &str, class: c_int, value: f64) {
        let _serial = enter().unwrap();
        let c = name(path).unwrap();
        // SAFETY: an open file, a NUL-terminated name, and one element for a scalar.
        unsafe {
            let space = Handle(
                check(H5Screate(class), "creating a space").unwrap(),
                H5Sclose,
            );
            let dataset = Handle(
                check(
                    H5Dcreate2(
                        file.id,
                        c.as_ptr(),
                        f64::native(),
                        space.0,
                        H5P_DEFAULT,
                        H5P_DEFAULT,
                        H5P_DEFAULT,
                    ),
                    "creating a dataset",
                )
                .unwrap(),
                H5Dclose,
            );
            if class == H5S_SCALAR {
                let buffer = [value];
                check(
                    i64::from(H5Dwrite(
                        dataset.0,
                        f64::native(),
                        H5S_ALL,
                        H5S_ALL,
                        H5P_DEFAULT,
                        buffer.as_ptr().cast(),
                    )),
                    "writing a scalar",
                )
                .unwrap();
            }
        }
    }

    /// A scalar reads as one element of shape `[]`; a null dataspace, also of rank 0,
    /// has no element and is an error rather than a made-up zero.
    #[test]
    fn a_null_dataspace_is_not_read_as_a_scalar() {
        let path = std::path::PathBuf::from(env!("OUT_DIR"))
            .join(format!("rank-zero-{}.h5", std::process::id()));
        let file = File::create(&path).unwrap();
        rank_zero(&file, "/scalar", H5S_SCALAR, 2.5);
        rank_zero(&file, "/null", H5S_NULL, 0.0);
        assert_eq!(file.read::<f64>("/scalar").unwrap(), (vec![], vec![2.5]));
        let message = file.read::<f64>("/null").unwrap_err().to_string();
        assert!(message.contains("null dataspace"), "{message}");
        drop(file);
        std::fs::remove_file(path).unwrap();
    }
}
