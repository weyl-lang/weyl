//! Serializable runtime policy and batch results for foreign callers.

use crate::reference::CommandReference;
use crate::{Committee, Configuration, Evaluation, Gate, NeuralError, Runtime, Tally};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuntimeSpec {
    pub committee: Committee,
    pub gate: Gate,
    #[serde(default)]
    pub fallback: Option<CommandReference>,
    /// The committee's units, needed to convert thresholds written with units.
    #[serde(default)]
    pub units: Option<ModelUnits>,
}

impl RuntimeSpec {
    pub fn from_json(text: &str) -> Result<Self, NeuralError> {
        let spec: Self =
            serde_json::from_str(text).map_err(|error| NeuralError::Format(error.to_string()))?;
        spec.check()?;
        Ok(spec)
    }

    pub fn check(&self) -> Result<(), NeuralError> {
        self.committee.check()?;
        self.gate.check()?;
        if let Some(command) = &self.fallback {
            command.check().map_err(NeuralError::Format)?;
        }
        if let Some(units) = &self.units {
            if energy_in_ev(&units.energy).is_none() {
                return Err(NeuralError::Format(format!(
                    "unknown model energy unit `{}`",
                    units.energy
                )));
            }
            if length_in_angstrom(&units.length).is_none() {
                return Err(NeuralError::Format(format!(
                    "unknown model length unit `{}`",
                    units.length
                )));
            }
        }
        Ok(())
    }

    pub fn build(self) -> Result<Runtime, NeuralError> {
        self.check()?;
        Ok(Runtime {
            committee: self.committee,
            gate: self.gate,
            fallback: self
                .fallback
                .map(|command| Box::new(command) as Box<dyn crate::Reference>),
        })
    }

    /// Apply a `.weyl` surface `require uncertainty of <target> < <threshold> [otherwise <action>]`
    /// policy to this runtime spec's confidence [`Gate`].
    ///
    /// The threshold is converted from its written unit to the model's [`ModelUnits`]
    /// (a unit with no declared model units is an error, never a guess). `otherwise <action>`
    /// must name the configured fallback; without `otherwise` a violation of this quantity
    /// is a hard error even when a fallback exists for other gates.
    pub fn apply_surface_gate(&mut self, policy: &SurfaceGatePolicy) -> Result<(), NeuralError> {
        let bad = |why: String| {
            NeuralError::Format(format!("`require uncertainty of {}`: {why}", policy.target))
        };
        if !policy.threshold.is_finite() || policy.threshold < 0.0 {
            return Err(bad(format!("invalid threshold {}", policy.threshold)));
        }
        let threshold = match &policy.unit {
            None => policy.threshold,
            Some(unit) => {
                let model = self.units.as_ref().ok_or_else(|| {
                    bad(format!(
                        "the threshold is in `{unit}` but the runtime declares no model `units`"
                    ))
                })?;
                policy.threshold * unit_factor(policy.quantity, unit, model).map_err(bad)?
            }
        };
        if threshold.is_nan() || threshold < 0.0 {
            return Err(bad(
                "confidence thresholds must be nonnegative and not NaN".into()
            ));
        }
        let is_hard = match &policy.otherwise {
            Some(action) => match &self.fallback {
                Some(command) if command.name == *action => false,
                Some(command) => {
                    return Err(bad(format!(
                        "`otherwise {action}` names no configured fallback (the runtime's is `{}`)",
                        command.name
                    )));
                }
                None => {
                    return Err(bad(format!(
                        "`otherwise {action}` but the runtime has no fallback"
                    )));
                }
            },
            None => true,
        };
        match (policy.quantity, is_hard) {
            (GateQuantity::Energy, true) => {
                self.gate.hard_energy = true;
                self.gate.hard_energy_sigma_per_atom = Some(
                    self.gate
                        .hard_energy_sigma_per_atom
                        .map_or(threshold, |prev| prev.min(threshold)),
                );
            }
            (GateQuantity::Energy, false) => {
                self.gate.soft_energy_sigma_per_atom = Some(
                    self.gate
                        .soft_energy_sigma_per_atom
                        .map_or(threshold, |prev| prev.min(threshold)),
                );
            }
            (GateQuantity::Force, true) => {
                if let Some(axis) = policy.component {
                    if axis >= 3 {
                        return Err(bad(format!(
                            "invalid force axis component {axis} (expected 0, 1, or 2)"
                        )));
                    }
                    self.gate.hard_force_axis_sigma[axis] = Some(
                        self.gate.hard_force_axis_sigma[axis]
                            .map_or(threshold, |prev| prev.min(threshold)),
                    );
                } else {
                    self.gate.hard_force = true;
                    self.gate.hard_force_sigma = Some(
                        self.gate
                            .hard_force_sigma
                            .map_or(threshold, |prev| prev.min(threshold)),
                    );
                }
            }
            (GateQuantity::Force, false) => {
                if let Some(axis) = policy.component {
                    if axis >= 3 {
                        return Err(bad(format!(
                            "invalid force axis component {axis} (expected 0, 1, or 2)"
                        )));
                    }
                    self.gate.soft_force_axis_sigma[axis] = Some(
                        self.gate.soft_force_axis_sigma[axis]
                            .map_or(threshold, |prev| prev.min(threshold)),
                    );
                } else {
                    self.gate.soft_force_sigma = Some(
                        self.gate
                            .soft_force_sigma
                            .map_or(threshold, |prev| prev.min(threshold)),
                    );
                }
            }
        }
        // Keep the top-level summary thresholds equal to the tightest applied surface policy.
        match policy.quantity {
            GateQuantity::Energy => {
                let tightest = [
                    self.gate.hard_energy_sigma_per_atom,
                    self.gate.soft_energy_sigma_per_atom,
                ]
                .into_iter()
                .flatten()
                .reduce(f64::min);
                if let Some(t) = tightest {
                    self.gate.max_energy_sigma_per_atom = t;
                }
            }
            GateQuantity::Force => {
                let tightest = [self.gate.hard_force_sigma, self.gate.soft_force_sigma]
                    .into_iter()
                    .flatten()
                    .reduce(f64::min);
                if let Some(t) = tightest {
                    self.gate.max_force_sigma = t;
                }
            }
        }
        self.gate.check()
    }
}

/// The units the committee's energies and positions are in, e.g. `eV` and `Å`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelUnits {
    pub energy: String,
    pub length: String,
}

/// Which spread a surface gate bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateQuantity {
    /// Committee energy spread, per atom.
    Energy,
    /// Largest committee force-component spread.
    Force,
}

/// A parsed `.weyl` surface `require uncertainty of <target> < <threshold> [otherwise <action>]` gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceGatePolicy {
    pub target: String,
    /// The quantity `target` was resolved to by its declared dimension.
    pub quantity: GateQuantity,
    /// Optional Cartesian force axis (`0 = x`, `1 = y`, `2 = z`) for component gates like `F_x`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub component: Option<usize>,
    /// The threshold in `unit` (model units when `unit` is `None`).
    pub threshold: f64,
    pub unit: Option<String>,
    pub otherwise: Option<String>,
}

fn energy_in_ev(unit: &str) -> Option<f64> {
    Some(match unit {
        "eV" | "ev" => 1.0,
        "meV" => 1e-3,
        "μeV" | "ueV" => 1e-6,
        "Ha" | "hartree" | "Eh" => 27.211_386_245_988,
        "Ry" | "rydberg" => 13.605_693_122_994,
        "kcal/mol" => 0.043_364_104_3,
        "kJ/mol" => 0.010_364_269_9,
        _ => return None,
    })
}

fn length_in_angstrom(unit: &str) -> Option<f64> {
    Some(match unit {
        "Å" | "Angstrom" | "angstrom" | "A" => 1.0,
        "nm" => 10.0,
        "pm" => 0.01,
        "bohr" | "a0" | "a₀" => 0.529_177_210_903,
        _ => return None,
    })
}

/// Factor converting a threshold written in `unit` into the model's units.
fn unit_factor(quantity: GateQuantity, unit: &str, model: &ModelUnits) -> Result<f64, String> {
    let model_e = energy_in_ev(&model.energy)
        .ok_or_else(|| format!("unknown model energy unit `{}`", model.energy))?;
    let model_l = length_in_angstrom(&model.length)
        .ok_or_else(|| format!("unknown model length unit `{}`", model.length))?;
    let unit = unit.trim();
    match quantity {
        // The energy gate is per atom: `eV/atom` and bare `eV` both mean per atom.
        GateQuantity::Energy => {
            let e = unit.strip_suffix("/atom").unwrap_or(unit).trim();
            energy_in_ev(e)
                .map(|f| f / model_e)
                .ok_or_else(|| format!("`{unit}` is not an energy (per atom) unit"))
        }
        GateQuantity::Force => {
            let (e, l) = unit
                .rsplit_once('/')
                .ok_or_else(|| format!("`{unit}` is not a force unit (energy/length)"))?;
            let fe =
                energy_in_ev(e.trim()).ok_or_else(|| format!("`{e}` is not an energy unit"))?;
            let fl = length_in_angstrom(l.trim())
                .ok_or_else(|| format!("`{l}` is not a length unit"))?;
            Ok((fe / model_e) / (fl / model_l))
        }
    }
}

/// Split a threshold such as `2.5 × 10⁻⁴ eV/Å` into its value and unit. `None` if the
/// numeric part does not parse, or anything other than a unit follows it.
pub fn parse_threshold_with_unit(raw: &str) -> Option<(f64, Option<String>)> {
    let value = parse_threshold(raw)?;
    let numeric = |tok: &str| {
        tok.chars().all(|c| {
            c.is_ascii_digit()
                || is_superscript(c)
                || matches!(c, '.' | '+' | '-' | 'e' | 'E' | '*' | '^' | '×' | '·' | '−')
        })
    };
    let rest: Vec<&str> = raw.split_whitespace().skip_while(|t| numeric(t)).collect();
    match rest.as_slice() {
        [] => Some((value, None)),
        [unit] if !unit.chars().any(|c| c.is_ascii_digit()) || unit.contains('/') => {
            Some((value, Some((*unit).to_string())))
        }
        _ => None,
    }
}

/// Parse a numeric uncertainty threshold from `.weyl` surface syntax, supporting ASCII
/// (`1e-3`, `0.005`) and Unicode scientific notation (`10⁻³`, `2.5 × 10⁻⁴ eV/atom`).
pub fn parse_threshold(raw: &str) -> Option<f64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    // Strip trailing unit tokens (anything after whitespace once the numeric expression ends).
    // First normalize Unicode superscripts and multiplication signs.
    let mut normalized = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '×' | '·' => normalized.push('*'),
            '−' => normalized.push('-'),
            '⁻' | '⁺' | '⁰' | '¹' | '²' | '³' | '⁴' | '⁵' | '⁶' | '⁷' | '⁸' | '⁹' =>
            {
                normalized.push('^');
                normalized.push(superscript_to_ascii(c));
                while let Some(&next) = chars.peek() {
                    if is_superscript(next) {
                        normalized.push(superscript_to_ascii(next));
                        chars.next();
                    } else {
                        break;
                    }
                }
            }
            _ => normalized.push(c),
        }
    }
    // Take leading expression tokens (number, optional `* 10^exp`).
    let compact: String = normalized
        .split_whitespace()
        .take_while(|tok| {
            tok.chars()
                .all(|c| c.is_ascii_digit() || matches!(c, '.' | '+' | '-' | 'e' | 'E' | '*' | '^'))
        })
        .collect();
    if compact.is_empty() {
        return None;
    }
    if let Some((lhs, rhs)) = compact.split_once('*') {
        let a = parse_power_or_f64(lhs)?;
        let b = parse_power_or_f64(rhs)?;
        Some(a * b)
    } else {
        parse_power_or_f64(&compact)
    }
}

fn parse_power_or_f64(s: &str) -> Option<f64> {
    if let Some((base, exp)) = s.split_once('^') {
        let b: f64 = base.parse().ok()?;
        let e: f64 = exp.parse().ok()?;
        Some(b.powf(e))
    } else {
        s.parse::<f64>().ok()
    }
}

fn is_superscript(c: char) -> bool {
    matches!(
        c,
        '⁻' | '⁺' | '⁰' | '¹' | '²' | '³' | '⁴' | '⁵' | '⁶' | '⁷' | '⁸' | '⁹'
    )
}

fn superscript_to_ascii(c: char) -> char {
    match c {
        '⁻' => '-',
        '⁺' => '+',
        '⁰' => '0',
        '¹' => '1',
        '²' => '2',
        '³' => '3',
        '⁴' => '4',
        '⁵' => '5',
        '⁶' => '6',
        '⁷' => '7',
        '⁸' => '8',
        '⁹' => '9',
        other => other,
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum SampleResult {
    Accepted { evaluation: Evaluation },
    Rejected { error: String },
}

#[derive(Debug, Serialize, Deserialize)]
pub struct BatchEvaluation {
    pub results: Vec<SampleResult>,
    pub tally: Tally,
}

impl Runtime {
    pub fn from_json(text: &str) -> Result<Self, NeuralError> {
        RuntimeSpec::from_json(text)?.build()
    }

    pub fn evaluate_batch(&self, configurations: &[Configuration]) -> BatchEvaluation {
        let (results, tally) = self.evaluate_all(configurations);
        BatchEvaluation {
            tally,
            results: results
                .into_iter()
                .map(|result| match result {
                    Ok(evaluation) => SampleResult::Accepted { evaluation },
                    Err(error) => SampleResult::Rejected {
                        error: error.to_string(),
                    },
                })
                .collect(),
        }
    }
}
