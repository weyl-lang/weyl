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
//! Dense networks are plain Rust and deterministic. A species' network may instead be
//! an ONNX model evaluated by ONNX Runtime ([`onnx`], feature `onnx`); the same three
//! rules apply to it.

pub mod delivery;
pub mod equivariant;
mod graph;
pub mod model;
pub mod onnx;
pub mod reference;
pub mod train;

use serde::{Deserialize, Serialize};
use weyl_types::{EpiKind, EpiMethod, EpiSource, Err, RuntimeUncertainty};

pub use delivery::{
    BatchEvaluation, GateQuantity, ModelUnits, RuntimeSpec, SampleResult, SurfaceGatePolicy,
    parse_threshold, parse_threshold_with_unit,
};
pub use equivariant::{
    EquivariantBasis, EquivariantCommittee, EquivariantNetwork, Irrep, MessageLayer, Parity,
    real_clebsch_gordan, real_spherical_harmonics,
};
pub use model::{
    Activation, Angular, Atomic, Committee, Descriptor, DescriptorCommittee, Network, Prediction,
};
pub use onnx::OnnxNetwork;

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

    /// The geometry every model evaluates and every fit accepts: one species per position,
    /// finite coordinates and no two atoms at the same point.
    pub fn check_geometry(&self) -> Result<(), NeuralError> {
        self.geometry_until(Deadline(None))
    }

    fn geometry_until(&self, deadline: Deadline) -> Result<(), NeuralError> {
        if self.species.len() != self.positions.len() {
            return Err(NeuralError::Shape(
                "species and positions differ in length".to_string(),
            ));
        }
        if self.positions.iter().flatten().any(|x| !x.is_finite()) {
            return Err(NeuralError::Shape("a coordinate is not finite".to_string()));
        }
        for i in 0..self.atoms() {
            deadline.check()?;
            for j in 0..i {
                // Distinct points so close that the squared distance underflows coincide
                // for every distance-based model too.
                let (a, b) = (self.positions[i], self.positions[j]);
                if (0..3).map(|k| (a[k] - b[k]) * (a[k] - b[k])).sum::<f64>() == 0.0 {
                    return Err(NeuralError::Shape(format!("atoms {j} and {i} coincide")));
                }
            }
        }
        Ok(())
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
    /// The largest accepted standard deviation of the committee's energy, per atom. This
    /// and the other configured fields form the base gate; surface `require` policies add
    /// their own thresholds below and never change it.
    pub max_energy_sigma_per_atom: f64,
    /// The largest accepted standard deviation of any force component.
    pub max_force_sigma: f64,
    /// How far outside the training range a descriptor component may lie, in units of
    /// the width of that range.
    pub domain_margin: f64,
    /// A violation of `max_energy_sigma_per_atom` is a hard error even when a fallback is
    /// configured.
    #[serde(default)]
    pub hard_energy: bool,
    /// A violation of `max_force_sigma` is a hard error even when a fallback is configured.
    #[serde(default)]
    pub hard_force: bool,
    /// Tightest hard energy-spread threshold from surface `require` declarations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hard_energy_sigma_per_atom: Option<f64>,
    /// Tightest soft energy-spread threshold from surface `require … otherwise …` declarations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soft_energy_sigma_per_atom: Option<f64>,
    /// Tightest hard force-spread threshold from surface `require` declarations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hard_force_sigma: Option<f64>,
    /// Tightest soft force-spread threshold from surface `require … otherwise …` declarations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soft_force_sigma: Option<f64>,
    /// Per-axis `(x, y, z)` hard force-component thresholds (for `F_x`, `F_y`, `F_z`).
    #[serde(default, skip_serializing_if = "is_all_none")]
    pub hard_force_axis_sigma: [Option<f64>; 3],
    /// Per-axis `(x, y, z)` soft force-component thresholds (for `F_x`, `F_y`, `F_z`).
    #[serde(default, skip_serializing_if = "is_all_none")]
    pub soft_force_axis_sigma: [Option<f64>; 3],
}

fn is_all_none(arr: &[Option<f64>; 3]) -> bool {
    arr.iter().all(Option::is_none)
}

impl Gate {
    pub fn check(&self) -> Result<(), NeuralError> {
        let extras = [
            self.hard_energy_sigma_per_atom,
            self.soft_energy_sigma_per_atom,
            self.hard_force_sigma,
            self.soft_force_sigma,
        ]
        .into_iter()
        .chain(self.hard_force_axis_sigma)
        .chain(self.soft_force_axis_sigma)
        .flatten();
        if [
            self.max_energy_sigma_per_atom,
            self.max_force_sigma,
            self.domain_margin,
        ]
        .into_iter()
        .chain(extras)
        .any(|value| value.is_nan() || value < 0.0)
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
    SpreadUnavailable,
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
            Violation::SpreadUnavailable => write!(
                f,
                "estimating committee spread requires at least two members"
            ),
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

#[derive(Clone, Copy, Default)]
struct Deadline(Option<std::time::Instant>);

impl Deadline {
    fn check(self) -> Result<(), NeuralError> {
        if self.0.is_some_and(|t| std::time::Instant::now() >= t) {
            Err(NeuralError::Shape(
                "neural action deadline exhausted".into(),
            ))
        } else {
            Ok(())
        }
    }
}

impl Runtime {
    /// The static grade of everything the committee returns.
    pub fn grade(&self) -> Err {
        Err::epistemic(EpiKind::from_source(
            EpiSource::NeuralPotential {
                model: self.committee.name().to_string(),
            },
            EpiMethod::JointEnsemble,
        ))
    }

    /// What the gate has against a prediction, if anything; the first of hard violations,
    /// extrapolation, soft energy spread, soft force spread.
    pub fn violation(
        &self,
        configuration: &Configuration,
        prediction: &Prediction,
    ) -> Option<Violation> {
        self.violation_with_hardness(configuration, prediction, Deadline(None))
            .map(|(v, _)| v)
    }

    fn violation_with_hardness(
        &self,
        configuration: &Configuration,
        prediction: &Prediction,
        deadline: Deadline,
    ) -> Option<(Violation, bool)> {
        if prediction.members.len() < 2 {
            let gate = &self.gate;
            let hard = (gate.hard_energy && gate.max_energy_sigma_per_atom.is_finite())
                || (gate.hard_force && gate.max_force_sigma.is_finite())
                || gate.hard_energy_sigma_per_atom.is_some()
                || gate.hard_force_sigma.is_some()
                || gate.hard_force_axis_sigma.iter().any(Option::is_some);
            if hard
                || gate.max_energy_sigma_per_atom.is_finite()
                || gate.max_force_sigma.is_finite()
                || gate.soft_energy_sigma_per_atom.is_some()
                || gate.soft_force_sigma.is_some()
                || gate.soft_force_axis_sigma.iter().any(Option::is_some)
            {
                return Some((Violation::SpreadUnavailable, hard));
            }
        }
        let ood = self
            .committee
            .out_of_domain_until(configuration, self.gate.domain_margin, deadline)
            .map(
                |(atom, component, value, low, high)| Violation::OutOfDomain {
                    atom,
                    component,
                    value,
                    low,
                    high,
                },
            );
        let atoms = configuration.atoms().max(1) as f64;
        let sigma_per_atom = prediction.energy_variance.sqrt() / atoms;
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

        // Hard violations must never be masked by a simultaneous soft violation.
        // Surface `require ... < threshold` policies use strict `<` (so equality violates).
        if let Some(threshold) = self.gate.hard_energy_sigma_per_atom
            && (sigma_per_atom.is_nan() || sigma_per_atom >= threshold)
        {
            return Some((
                Violation::EnergySpread {
                    sigma_per_atom,
                    threshold,
                },
                true,
            ));
        }
        // The configured gate is checked on its own: a looser surface policy never hides it.
        if self.gate.hard_energy
            && (sigma_per_atom.is_nan() || sigma_per_atom > self.gate.max_energy_sigma_per_atom)
        {
            return Some((
                Violation::EnergySpread {
                    sigma_per_atom,
                    threshold: self.gate.max_energy_sigma_per_atom,
                },
                true,
            ));
        }
        for (axis, thresh_opt) in self.gate.hard_force_axis_sigma.iter().enumerate() {
            if let Some(threshold) = *thresh_opt {
                let axis_worst = prediction
                    .force_variance
                    .iter()
                    .enumerate()
                    .map(|(atom, v)| (atom, v[axis].sqrt()))
                    .fold((0usize, 0.0f64), |acc, (atom, s)| {
                        if s.is_nan() || s > acc.1 {
                            (atom, s)
                        } else {
                            acc
                        }
                    });
                if axis_worst.1.is_nan() || axis_worst.1 >= threshold {
                    return Some((
                        Violation::ForceSpread {
                            sigma: axis_worst.1,
                            threshold,
                            atom: axis_worst.0,
                        },
                        true,
                    ));
                }
            }
        }
        if let Some(threshold) = self.gate.hard_force_sigma
            && (worst.1.is_nan() || worst.1 >= threshold)
        {
            return Some((
                Violation::ForceSpread {
                    sigma: worst.1,
                    threshold,
                    atom: worst.0,
                },
                true,
            ));
        }
        if self.gate.hard_force && (worst.1.is_nan() || worst.1 > self.gate.max_force_sigma) {
            return Some((
                Violation::ForceSpread {
                    sigma: worst.1,
                    threshold: self.gate.max_force_sigma,
                    atom: worst.0,
                },
                true,
            ));
        }

        if let Some(v) = ood {
            return Some((v, false));
        }
        if let Some(threshold) = self.gate.soft_energy_sigma_per_atom
            && (sigma_per_atom.is_nan() || sigma_per_atom >= threshold)
        {
            return Some((
                Violation::EnergySpread {
                    sigma_per_atom,
                    threshold,
                },
                false,
            ));
        }
        // The configured gate, when not hard, is a soft one beside any surface policy.
        if sigma_per_atom.is_nan() || sigma_per_atom > self.gate.max_energy_sigma_per_atom {
            return Some((
                Violation::EnergySpread {
                    sigma_per_atom,
                    threshold: self.gate.max_energy_sigma_per_atom,
                },
                false,
            ));
        }
        for (axis, thresh_opt) in self.gate.soft_force_axis_sigma.iter().enumerate() {
            if let Some(threshold) = *thresh_opt {
                let axis_worst = prediction
                    .force_variance
                    .iter()
                    .enumerate()
                    .map(|(atom, v)| (atom, v[axis].sqrt()))
                    .fold((0usize, 0.0f64), |acc, (atom, s)| {
                        if s.is_nan() || s > acc.1 {
                            (atom, s)
                        } else {
                            acc
                        }
                    });
                if axis_worst.1.is_nan() || axis_worst.1 >= threshold {
                    return Some((
                        Violation::ForceSpread {
                            sigma: axis_worst.1,
                            threshold,
                            atom: axis_worst.0,
                        },
                        false,
                    ));
                }
            }
        }
        if let Some(threshold) = self.gate.soft_force_sigma
            && (worst.1.is_nan() || worst.1 >= threshold)
        {
            return Some((
                Violation::ForceSpread {
                    sigma: worst.1,
                    threshold,
                    atom: worst.0,
                },
                false,
            ));
        }
        if worst.1.is_nan() || worst.1 > self.gate.max_force_sigma {
            return Some((
                Violation::ForceSpread {
                    sigma: worst.1,
                    threshold: self.gate.max_force_sigma,
                    atom: worst.0,
                },
                false,
            ));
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
        let limit = Deadline(deadline);
        limit.check()?;
        self.gate.check()?;
        let prediction = self.committee.predict_until(configuration, limit)?;
        limit.check()?;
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
        let violation = self.violation_with_hardness(configuration, &prediction, limit);
        limit.check()?;
        let Some((reason, hard)) = violation else {
            return Ok(Evaluation {
                energy: prediction.energy,
                forces: prediction.forces,
                err: self.grade(),
                uncertainty: RuntimeUncertainty {
                    sigma2: (prediction.members.len() >= 2).then_some(prediction.energy_variance),
                    ensemble: Some(prediction.members),
                },
                provenance: Provenance::Neural,
            });
        };
        let fallback = if hard { None } else { self.fallback.as_ref() };
        let Some(fallback) = fallback else {
            return Err(NeuralError::Rejected {
                model: self.committee.name().to_string(),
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
