//! [`File`] writes groups, `f64`/`u64`/`i64`/`u32`/`u8` datasets of any shape, UTF-8
//! text datasets and scalar string attributes, and reads them back. [`Kernels::write_hdf5`] lays out
//! compiled kernels in it: one group per kernel with its kind, description and error
//! grade as attributes, its full TIR JSON as the UTF-8 byte dataset `tir_json` (it grows
//! with the kernel, past what an object header holds as an attribute), and its numbers
//! as datasets — the basis states and Pauli terms of a matvec kernel, the coefficients
//! of a series (each exact rational also as `f64`), the exponent matrix of a
//! multivariate series. The `f64` values are numerical data; the exact values stay in
//! `tir_json`.

use hdf5_metno::{H5Type, types::VarLenUnicode};
use std::path::Path;

use weyl_canonical::PauliAxis;
use weyl_tir::TirKernel;

use crate::{FfiError, Kernels};

fn failure(message: impl Into<String>) -> FfiError {
    FfiError::Backend {
        backend: "hdf5",
        message: message.into(),
    }
}

impl From<hdf5_metno::Error> for FfiError {
    fn from(e: hdf5_metno::Error) -> Self {
        failure(e.to_string())
    }
}

pub trait Element: H5Type + Copy + Default {}
impl Element for f64 {}
impl Element for i64 {}
impl Element for u64 {}
impl Element for u32 {}
impl Element for u8 {}

#[derive(Debug)]
pub struct File(hdf5_metno::File);

impl File {
    pub fn close(self) -> Result<(), FfiError> {
        Ok(self.0.close()?)
    }
    pub fn create(path: &Path) -> Result<Self, FfiError> {
        Ok(Self(hdf5_metno::File::create(path)?))
    }
    pub fn open(path: &Path) -> Result<Self, FfiError> {
        Ok(Self(hdf5_metno::File::open(path)?))
    }
    pub fn group(&self, path: &str) -> Result<(), FfiError> {
        self.0.create_group(path)?;
        Ok(())
    }
    pub fn dataset<T: Element>(
        &self,
        path: &str,
        shape: &[usize],
        data: &[T],
    ) -> Result<(), FfiError> {
        let count = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d));
        if count != Some(data.len()) {
            return Err(FfiError::Length {
                expected: count.unwrap_or(usize::MAX),
                found: data.len(),
            });
        }
        self.0
            .new_dataset::<T>()
            .shape(shape)
            .create(path)?
            .write_raw(data)?;
        Ok(())
    }
    pub fn read<T: Element>(&self, path: &str) -> Result<(Vec<usize>, Vec<T>), FfiError> {
        use hdf5_metno::types::TypeDescriptor::{Float, Integer, Unsigned};
        let dataset = self.0.dataset(path)?;
        let space = dataset.space()?;
        if space.is_null() {
            return Err(failure(format!("{path} has a null dataspace")));
        }
        let stored = dataset.dtype()?.to_descriptor()?;
        let requested = T::type_descriptor();
        if !matches!(
            (&stored, &requested),
            (Float(_), Float(_)) | (Integer(_), Integer(_)) | (Unsigned(_), Unsigned(_))
        ) || stored.size() > requested.size()
        {
            return Err(failure(format!(
                "{path} holds {stored}, which does not read losslessly as {requested}"
            )));
        }
        Ok((dataset.shape(), dataset.read_raw::<T>()?))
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
        let value = value
            .parse::<VarLenUnicode>()
            .map_err(|e| failure(e.to_string()))?;
        self.location(object)?
            .new_attr::<VarLenUnicode>()
            .create(key)?
            .write_scalar(&value)?;
        Ok(())
    }
    pub fn read_attribute(&self, object: &str, key: &str) -> Result<String, FfiError> {
        Ok(self
            .location(object)?
            .attr(key)?
            .read_scalar::<VarLenUnicode>()?
            .to_string())
    }
    fn location(&self, path: &str) -> Result<hdf5_metno::Location, FfiError> {
        Ok(self.0.open_by_token(self.0.loc_info_by_name(path)?.token)?)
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
                    if let TirKernel::OperatorSeries { operator, .. } = kernel {
                        file.text(
                            &format!("{group}/operator"),
                            &serde_json::to_string(operator).map_err(|e| failure(e.to_string()))?,
                        )?;
                    }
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
                TirKernel::SparseMatrix {
                    label,
                    basis_kind,
                    dim,
                    entries,
                    precision,
                } => {
                    file.attribute(&group, "label", label)?;
                    file.attribute(&group, "basis_kind", &format!("{basis_kind:?}"))?;
                    file.attribute(&group, "dim", &dim.to_string())?;
                    file.attribute(&group, "entries_kind", entries.kind_label())?;
                    file.attribute(&group, "precision", &format!("{precision:?}"))?;
                    let rows: Vec<u64> = entries.iter_f64().map(|(r, _, _)| r as u64).collect();
                    let cols: Vec<u64> = entries.iter_f64().map(|(_, c, _)| c as u64).collect();
                    let values: Vec<f64> = entries.iter_f64().map(|(_, _, v)| v).collect();
                    file.dataset(&format!("{group}/rows"), &[rows.len()], &rows)?;
                    file.dataset(&format!("{group}/cols"), &[cols.len()], &cols)?;
                    file.dataset(&format!("{group}/values"), &[values.len()], &values)?;
                }
                TirKernel::AffineMap(map) => {
                    file.attribute(&group, "error", &map.err.to_string())?;
                    file.attribute(&group, "inputs", &map.inputs.join(","))?;
                    file.attribute(&group, "outputs", &map.outputs.join(","))?;
                    let offset: Vec<_> = map.offset.iter().map(|x| x.to_f64()).collect();
                    let mut pointers = vec![0u64];
                    let mut columns = Vec::new();
                    let mut values = Vec::new();
                    for row in &map.rows {
                        for (&col, coefficient) in row {
                            columns.push(col as u64);
                            values.push(coefficient.to_f64());
                        }
                        pointers.push(values.len() as u64);
                    }
                    file.dataset(&format!("{group}/row_ptr"), &[pointers.len()], &pointers)?;
                    file.dataset(
                        &format!("{group}/column_indices"),
                        &[columns.len()],
                        &columns,
                    )?;
                    file.dataset(&format!("{group}/values"), &[values.len()], &values)?;
                    file.dataset(&format!("{group}/offset"), &[offset.len()], &offset)?;
                }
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

    /// A scalar reads as one element of shape `[]`; a null dataspace, also of rank 0,
    /// has no element and is an error rather than a made-up zero.
    #[test]
    fn a_null_dataspace_is_not_read_as_a_scalar() {
        let path = std::path::PathBuf::from(env!("OUT_DIR"))
            .join(format!("rank-zero-{}.h5", std::process::id()));
        let file = File::create(&path).unwrap();
        file.dataset("/scalar", &[], &[2.5f64]).unwrap();
        file.0
            .new_dataset::<f64>()
            .shape(hdf5_metno::Extents::Null)
            .create("/null")
            .unwrap();
        assert_eq!(file.read::<f64>("/scalar").unwrap(), (vec![], vec![2.5]));
        let message = file.read::<f64>("/null").unwrap_err().to_string();
        assert!(message.contains("null dataspace"), "{message}");
        drop(file);
        std::fs::remove_file(path).unwrap();
    }
}
