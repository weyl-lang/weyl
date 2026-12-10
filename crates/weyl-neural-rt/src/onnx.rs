//! Atomic networks evaluated by ONNX Runtime.
//!
//! An ONNX atomic network stands in for a dense [`Network`](crate::Network) of one
//! species. Its graph has one input `descriptor` of `float64[n, width]` — the scaled
//! descriptors of `n` atoms — and two outputs: `energy` of `float64[n]` (or `[n, 1]`)
//! and `gradient` of `float64[n, width]`, the derivative of every atom's energy in its
//! own input. ONNX Runtime does not differentiate, so the gradient is part of the
//! contract (an exporter emits it next to the energy); forces then follow by the same
//! chain rule through the descriptor as for a dense network.
//!
//! ONNX Runtime is loaded at run time (feature `onnx`): from `ORT_DYLIB_PATH` when it
//! is set, otherwise the system's `libonnxruntime`. Without the feature, or without the
//! library, loading a model is an error, never a silent fallback.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::NeuralError;

/// An atomic network in an ONNX file.
#[derive(Clone, Serialize, Deserialize)]
pub struct OnnxNetwork {
    /// The model file.
    pub onnx: PathBuf,
    #[serde(skip)]
    session: Arc<Mutex<Option<Loaded>>>,
}

impl std::fmt::Debug for OnnxNetwork {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxNetwork")
            .field("onnx", &self.onnx)
            .finish()
    }
}

impl PartialEq for OnnxNetwork {
    fn eq(&self, other: &Self) -> bool {
        self.onnx == other.onnx
            && (!self.onnx.as_os_str().is_empty() || Arc::ptr_eq(&self.session, &other.session))
    }
}

fn error(e: impl std::fmt::Display) -> NeuralError {
    NeuralError::Format(format!("ONNX Runtime: {e}"))
}

#[cfg(feature = "onnx")]
struct Loaded(ort::session::Session);

#[cfg(not(feature = "onnx"))]
struct Loaded;

impl OnnxNetwork {
    /// A network read from `path` when it is first used.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            onnx: path.into(),
            session: Arc::new(Mutex::new(None)),
        }
    }

    /// A network over a session built in memory (for example with ONNX Runtime's model
    /// editor). It has no file and does not serialize to anything loadable.
    #[cfg(feature = "onnx")]
    pub fn from_session(session: ort::session::Session) -> Result<Self, NeuralError> {
        validate(&session)?;
        Ok(Self {
            onnx: PathBuf::new(),
            session: Arc::new(Mutex::new(Some(Loaded(session)))),
        })
    }

    /// Load the model (once) and check its interface.
    pub fn check(&self) -> Result<(), NeuralError> {
        self.with_session(crate::Deadline(None), |_| Ok(()))
    }

    #[cfg(feature = "onnx")]
    fn with_session<T>(
        &self,
        deadline: crate::Deadline,
        run: impl FnOnce(&mut ort::session::Session) -> Result<T, NeuralError>,
    ) -> Result<T, NeuralError> {
        let poisoned = || error("a previous evaluation panicked");
        let mut slot = if let Some(limit) = deadline.0 {
            loop {
                deadline.check()?;
                match self.session.try_lock() {
                    Ok(slot) => break slot,
                    Err(std::sync::TryLockError::Poisoned(_)) => return Err(poisoned()),
                    Err(std::sync::TryLockError::WouldBlock) => {
                        std::thread::sleep(
                            limit
                                .saturating_duration_since(std::time::Instant::now())
                                .min(std::time::Duration::from_millis(1)),
                        );
                    }
                }
            }
        } else {
            self.session.lock().map_err(|_| poisoned())?
        };
        if slot.is_none() {
            if self.onnx.as_os_str().is_empty() {
                return Err(error("the network names no model file"));
            }
            let session = ort::session::Session::builder(environment()?)
                .map_err(error)?
                .with_intra_threads(1)
                .map_err(error)?
                .commit_from_file(&self.onnx)
                .map_err(|e| error(format!("{}: {e}", self.onnx.display())))?;
            validate(&session)?;
            *slot = Some(Loaded(session));
        }
        run(&mut slot.as_mut().expect("loaded above").0)
    }

    #[cfg(not(feature = "onnx"))]
    fn with_session<T>(
        &self,
        _: crate::Deadline,
        _: impl FnOnce(&mut ()) -> Result<T, NeuralError>,
    ) -> Result<T, NeuralError> {
        let _ = &self.session;
        Err(error(format!(
            "`{}` needs ONNX Runtime, and this build has no `onnx` feature",
            self.onnx.display()
        )))
    }

    /// Every atom's energy and its gradient in the input.
    pub fn evaluate(&self, inputs: &[&[f64]]) -> Result<Vec<(f64, Vec<f64>)>, NeuralError> {
        self.evaluate_until(inputs, crate::Deadline(None))
    }
    pub(super) fn evaluate_until(
        &self,
        inputs: &[&[f64]],
        deadline: crate::Deadline,
    ) -> Result<Vec<(f64, Vec<f64>)>, NeuralError> {
        let Some(width) = inputs.first().map(|x| x.len()) else {
            return Ok(Vec::new());
        };
        if inputs.iter().any(|x| x.len() != width) {
            return Err(NeuralError::Shape(
                "descriptors of different widths".to_string(),
            ));
        }
        self.with_session(deadline, |session| run(session, inputs, width, deadline))
    }
}

#[cfg(feature = "onnx")]
fn run(
    session: &mut ort::session::Session,
    inputs: &[&[f64]],
    width: usize,
    deadline: crate::Deadline,
) -> Result<Vec<(f64, Vec<f64>)>, NeuralError> {
    use ort::value::Tensor;
    let n = inputs.len();
    let flat: Vec<f64> = inputs.iter().flat_map(|x| x.iter().copied()).collect();
    let tensor = Tensor::<f64>::from_array(([n, width], flat)).map_err(error)?;
    let options = ort::session::RunOptions::new().map_err(error)?;
    deadline.check()?;
    let outputs = if let Some(limit) = deadline.0 {
        std::thread::scope(|scope| {
            let (done, wait) = std::sync::mpsc::channel::<()>();
            let opts = &options;
            scope.spawn(move || {
                if matches!(
                    wait.recv_timeout(limit.saturating_duration_since(std::time::Instant::now())),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout)
                ) {
                    let _ = opts.terminate();
                }
            });
            let result = session.run_with_options(ort::inputs!["descriptor" => tensor], &options);
            drop(done);
            result
        })
    } else {
        session.run(ort::inputs!["descriptor" => tensor])
    }
    .map_err(error)?;
    let (energy_shape, energy) = outputs["energy"]
        .try_extract_tensor::<f64>()
        .map_err(error)?;
    let (gradient_shape, gradient) = outputs["gradient"]
        .try_extract_tensor::<f64>()
        .map_err(error)?;
    let energy_ok = matches!(**energy_shape, [a] if a == n as i64)
        || matches!(**energy_shape, [a, 1] if a == n as i64);
    if !energy_ok || **gradient_shape != [n as i64, width as i64] {
        return Err(error(format!(
            "for {n} atoms of width {width} the model returned energy {energy_shape} and gradient {gradient_shape}"
        )));
    }
    Ok((0..n)
        .map(|i| (energy[i], gradient[i * width..(i + 1) * width].to_vec()))
        .collect())
}

#[cfg(not(feature = "onnx"))]
fn run(
    _: &mut (),
    _: &[&[f64]],
    _: usize,
    _: crate::Deadline,
) -> Result<Vec<(f64, Vec<f64>)>, NeuralError> {
    unreachable!("no session exists without the `onnx` feature")
}

/// The interface of an atomic network: input `descriptor`, outputs `energy` and
/// `gradient`, all `float64`.
#[cfg(feature = "onnx")]
fn validate(session: &ort::session::Session) -> Result<(), NeuralError> {
    use ort::value::{TensorElementType, ValueType};
    let float64 = |t: &ValueType| {
        matches!(
            t,
            ValueType::Tensor {
                ty: TensorElementType::Float64,
                ..
            }
        )
    };
    let find = |outlets: &[ort::value::Outlet], name: &str| {
        outlets
            .iter()
            .find(|o| o.name() == name)
            .is_some_and(|o| float64(o.dtype()))
    };
    if session.inputs().len() != 1
        || !find(session.inputs(), "descriptor")
        || !find(session.outputs(), "energy")
        || !find(session.outputs(), "gradient")
    {
        return Err(error(
            "an atomic network takes float64 `descriptor` and returns float64 `energy` and `gradient`",
        ));
    }
    Ok(())
}

/// The process's ONNX Runtime environment, loading the library on first use.
#[cfg(feature = "onnx")]
pub fn environment() -> Result<&'static ort::environment::Environment, NeuralError> {
    use std::sync::OnceLock;
    static ENVIRONMENT: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();
    ENVIRONMENT
        .get_or_init(|| {
            let path = std::env::var_os("ORT_DYLIB_PATH")
                .filter(|p| !p.is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    format!(
                        "{}onnxruntime{}",
                        std::env::consts::DLL_PREFIX,
                        std::env::consts::DLL_SUFFIX
                    )
                    .into()
                });
            ort::init_from(&path)
                .map_err(|e| format!("cannot load {}: {e}", path.display()))?
                .with_name("weyl-neural-rt")
                .build()
                .map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(error)
}
