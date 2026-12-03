//! Neural potentials behind the error lattice.
//!
//! A *molecular configuration* — species and Cartesian positions — is the continuous
//! degree of freedom this crate adds. Its energy and forces are predicted by a
//! committee of small neural networks over symmetry-function descriptors
//! ([`model`]), fitted elsewhere or by [`train`].
//!
//! Three rules, enforced by the types here:
//!
//! 1. **Only epistemic.** A prediction is an [`Evaluation`] whose static grade is
//!    `Err::epistemic` with the source `NeuralPotential { model }`. There is no
//!    constructor of an exact grade from a network output, so nothing computed here can
//!    reach the exact layer (the non-interference theorem of the design).
//! 2. **Measured uncertainty.** The spread of the committee is carried as a
//!    [`RuntimeUncertainty`]: the variance and the members' values.
//! 3. **Gated.** [`Runtime::evaluate`] applies a [`Gate`]: the committee must agree
//!    within thresholds and the configuration must lie inside the range of descriptors
//!    seen in training. A violation follows the rule of `require … otherwise …`: with
//!    a fallback (a reference potential) the fallback answers and the result says so;
//!    without one it is a hard error. A doubtful prediction is never returned as if it
//!    were fine.
//!
//! Everything is plain Rust and deterministic: no ONNX runtime, no foreign code.

pub mod delivery;
pub mod model;
pub mod reference;
pub mod train;

use serde::{Deserialize, Serialize};
use weyl_types::{EpiKind, EpiMethod, EpiSource, Err, RuntimeUncertainty};

pub use delivery::{
    BatchEvaluation, GateQuantity, ModelUnits, RuntimeSpec, SampleResult, SurfaceGatePolicy,
    parse_threshold, parse_threshold_with_unit,
};
pub use model::{Activation, Committee, Descriptor, Network, Prediction};

/// A molecular configuration: one species index and one position per atom.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Configuration {
    pub species: Vec<usize>,
    /// Cartesian coordinates, in the length unit of the model.
    pub positions: Vec<[f64; 3]>,
}

impl Configuration {
    pub fn new(species: Vec<usize>, positions: Vec<[f64; 3]>) -> Result<Self, NeuralError> {
        if species.len() != positions.len() {
            return Err(NeuralError::Shape(format!(
                "{} species for {} positions",
                species.len(),
                positions.len()
            )));
        }
        if positions.iter().flatten().any(|x| !x.is_finite()) {
            return Err(NeuralError::Shape("a coordinate is not finite".to_string()));
        }
        Ok(Self { species, positions })
    }

    pub fn atoms(&self) -> usize {
        self.species.len()
    }
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum NeuralError {
    #[error("{0}")]
    Shape(String),
    #[error("not a model file: {0}")]
    Format(String),
    /// The gate was violated and there is no fallback (`require` without `otherwise`).
    #[error(
        "the neural potential `{model}` is not trusted here and there is no fallback: {reason}"
    )]
    Rejected { model: String, reason: Violation },
    #[error("the fallback `{name}` failed: {message}")]
    Fallback { name: String, message: String },
}

/// Thresholds of the confidence gate. Energies and forces are in the model's units.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Gate {
    /// The largest accepted standard deviation of the committee's energy, per atom.
    pub max_energy_sigma_per_atom: f64,
    /// The largest accepted standard deviation of any force component.
    pub max_force_sigma: f64,
    /// How far outside the training range a descriptor component may lie, in units of
    /// the width of that range.
    pub domain_margin: f64,
    /// An energy-spread violation is a hard error even when a fallback is configured
    /// (`require uncertainty of E < …` without `otherwise`).
    #[serde(default)]
    pub hard_energy: bool,
    /// A force-spread violation is a hard error even when a fallback is configured.
    #[serde(default)]
    pub hard_force: bool,
}

impl Gate {
    pub fn check(&self) -> Result<(), NeuralError> {
        if [
            self.max_energy_sigma_per_atom,
            self.max_force_sigma,
            self.domain_margin,
        ]
        .iter()
        .any(|value| value.is_nan() || *value < 0.0)
        {
            return Err(NeuralError::Format(
                "confidence thresholds must be nonnegative and not NaN".into(),
            ));
        }
        Ok(())
    }
}

/// Why a prediction was not trusted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Violation {
    EnergySpread {
        sigma_per_atom: f64,
        threshold: f64,
    },
    ForceSpread {
        sigma: f64,
        threshold: f64,
        atom: usize,
    },
    /// A descriptor component outside the range seen in training: extrapolation.
    OutOfDomain {
        atom: usize,
        component: usize,
        value: f64,
        low: f64,
        high: f64,
    },
}

impl std::fmt::Display for Violation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Violation::EnergySpread {
                sigma_per_atom,
                threshold,
            } => {
                write!(
                    f,
                    "the committee's energies spread by {sigma_per_atom:.3e} per atom, above {threshold:.3e}"
                )
            }
            Violation::ForceSpread {
                sigma,
                threshold,
                atom,
            } => write!(
                f,
                "the committee's forces on atom {atom} spread by {sigma:.3e}, above {threshold:.3e}"
            ),
            Violation::OutOfDomain {
                atom,
                component,
                value,
                low,
                high,
            } => {
                write!(
                    f,
                    "descriptor {component} of atom {atom} is {value:.4}, outside the training range [{low:.4}, {high:.4}]"
                )
            }
        }
    }
}

/// Who answered.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Provenance {
    /// The committee, within the gate.
    Neural,
    /// The fallback, because the gate was violated.
    Fallback { name: String, reason: Violation },
}

/// An energy with forces, its static error grade and its measured uncertainty.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Evaluation {
    pub energy: f64,
    /// `−∂E/∂r` for every atom.
    pub forces: Vec<[f64; 3]>,
    /// Never exact: the source is the network, or the fallback under its own name.
    pub err: Err,
    pub uncertainty: RuntimeUncertainty,
    pub provenance: Provenance,
}

/// A reference that answers when the network is not trusted: an analytic potential, an
/// ab-initio code behind a process boundary, a table.
pub trait Reference: Send + Sync {
    fn name(&self) -> &str;
    /// Energy and forces.
    fn evaluate(&self, configuration: &Configuration) -> Result<(f64, Vec<[f64; 3]>), String>;
    /// Deadline-aware references may interrupt their work; the default checks
    /// synchronous references before and after evaluation.
    fn evaluate_until(
        &self,
        configuration: &Configuration,
        deadline: Option<std::time::Instant>,
    ) -> Result<(f64, Vec<[f64; 3]>), String> {
        let expired = || deadline.is_some_and(|limit| std::time::Instant::now() >= limit);
        if expired() {
            return Err("reference action deadline exhausted".into());
        }
        let result = self.evaluate(configuration)?;
        if expired() {
            return Err("reference action deadline exhausted".into());
        }
        Ok(result)
    }
}

/// A committee with its gate and, optionally, a fallback.
pub struct Runtime {
    pub committee: Committee,
    pub gate: Gate,
    pub fallback: Option<Box<dyn Reference>>,
}

/// The gate's count of what it let through.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tally {
    pub neural: usize,
    pub fallback: usize,
    pub rejected: usize,
}

impl Runtime {
    /// The static grade of everything the committee returns.
    pub fn grade(&self) -> Err {
        Err::epistemic(EpiKind::from_source(
            EpiSource::NeuralPotential {
                model: self.committee.name.clone(),
            },
            EpiMethod::JointEnsemble,
        ))
    }

    /// What the gate has against a prediction, if anything; the first of energy spread,
    /// force spread, extrapolation.
    pub fn violation(
        &self,
        configuration: &Configuration,
        prediction: &Prediction,
    ) -> Option<Violation> {
        if let Some((atom, component, value, low, high)) = self
            .committee
            .out_of_domain(configuration, self.gate.domain_margin)
        {
            return Some(Violation::OutOfDomain {
                atom,
                component,
                value,
                low,
                high,
            });
        }
        let atoms = configuration.atoms().max(1) as f64;
        let sigma_per_atom = prediction.energy_variance.sqrt() / atoms;
        if sigma_per_atom.is_nan() || sigma_per_atom > self.gate.max_energy_sigma_per_atom {
            return Some(Violation::EnergySpread {
                sigma_per_atom,
                threshold: self.gate.max_energy_sigma_per_atom,
            });
        }
        let worst = prediction
            .force_variance
            .iter()
            .enumerate()
            .flat_map(|(atom, v)| v.iter().map(move |x| (atom, x.sqrt())))
            .fold((0usize, 0.0f64), |acc, (atom, s)| {
                if s.is_nan() || s > acc.1 {
                    (atom, s)
                } else {
                    acc
                }
            });
        if worst.1.is_nan() || worst.1 > self.gate.max_force_sigma {
            return Some(Violation::ForceSpread {
                sigma: worst.1,
                threshold: self.gate.max_force_sigma,
                atom: worst.0,
            });
        }
        None
    }

    /// Energy and forces of a configuration, through the gate.
    pub fn evaluate(&self, configuration: &Configuration) -> Result<Evaluation, NeuralError> {
        self.evaluate_until(configuration, None)
    }

    pub fn evaluate_until(
        &self,
        configuration: &Configuration,
        deadline: Option<std::time::Instant>,
    ) -> Result<Evaluation, NeuralError> {
        let check_deadline = || {
            if deadline.is_some_and(|limit| std::time::Instant::now() >= limit) {
                Err(NeuralError::Shape(
                    "neural action deadline exhausted".into(),
                ))
            } else {
                Ok(())
            }
        };
        check_deadline()?;
        self.gate.check()?;
        let prediction = self.committee.predict(configuration)?;
        check_deadline()?;
        if !prediction.energy.is_finite()
            || !prediction.energy_variance.is_finite()
            || prediction
                .forces
                .iter()
                .flatten()
                .chain(prediction.force_variance.iter().flatten())
                .any(|value| !value.is_finite())
        {
            return Err(NeuralError::Shape(
                "committee produced a non-finite energy, force, or uncertainty".into(),
            ));
        }
        let Some(reason) = self.violation(configuration, &prediction) else {
            return Ok(Evaluation {
                energy: prediction.energy,
                forces: prediction.forces,
                err: self.grade(),
                uncertainty: RuntimeUncertainty {
                    sigma2: Some(prediction.energy_variance),
                    ensemble: Some(prediction.members),
                },
                provenance: Provenance::Neural,
            });
        };
        let hard = match reason {
            Violation::EnergySpread { .. } => self.gate.hard_energy,
            Violation::ForceSpread { .. } => self.gate.hard_force,
            Violation::OutOfDomain { .. } => false,
        };
        let fallback = if hard { None } else { self.fallback.as_ref() };
        let Some(fallback) = fallback else {
            return Err(NeuralError::Rejected {
                model: self.committee.name.clone(),
                reason,
            });
        };
        let (energy, forces) =
            fallback
                .evaluate_until(configuration, deadline)
                .map_err(|message| NeuralError::Fallback {
                    name: fallback.name().to_string(),
                    message,
                })?;
        if !energy.is_finite()
            || forces.len() != configuration.atoms()
            || forces.iter().flatten().any(|value| !value.is_finite())
        {
            return Err(NeuralError::Fallback {
                name: fallback.name().to_string(),
                message: "reference must return finite energy and one finite force vector per atom"
                    .into(),
            });
        }
        Ok(Evaluation {
            energy,
            forces,
            // The fallback is an outside source too: its value enters as epistemic under
            // its own name, with no committee spread to report.
            err: Err::epistemic(EpiKind::from_source(
                EpiSource::External(fallback.name().to_string()),
                EpiMethod::ConservativeBound,
            )),
            uncertainty: RuntimeUncertainty::default(),
            provenance: Provenance::Fallback {
                name: fallback.name().to_string(),
                reason,
            },
        })
    }

    /// Evaluate many configurations and count who answered; a rejection is counted and
    /// reported in place.
    pub fn evaluate_all(
        &self,
        configurations: &[Configuration],
    ) -> (Vec<Result<Evaluation, NeuralError>>, Tally) {
        let mut tally = Tally::default();
        let results = configurations
            .iter()
            .map(|c| {
                let result = self.evaluate(c);
                match &result {
                    Ok(Evaluation {
                        provenance: Provenance::Neural,
                        ..
                    }) => tally.neural += 1,
                    Ok(_) => tally.fallback += 1,
                    Err(_) => tally.rejected += 1,
                }
                result
            })
            .collect();
        (results, tally)
    }
}
