//! Fixed neural workloads and the scheduler's configuration selection.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use weyl_neural_rt::{
    Configuration, GateQuantity, NeuralError, RuntimeSpec, SurfaceGatePolicy,
    parse_threshold_with_unit,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeuralJob {
    pub runtime: RuntimeSpec,
    pub configurations: Vec<Configuration>,
    /// `.weyl` source whose `require uncertainty of …` gates configure `runtime`; applied
    /// (and cleared) when the job is loaded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gates: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct NeuralPlan {
    /// Configuration indices in evaluation order; empty selects the entire input batch.
    pub indices: Vec<usize>,
}

/// Extract `require uncertainty of <target> < <threshold> [otherwise <action>]` gates
/// from `.weyl` surface syntax via the frontend parser and elaborator.
///
/// Fails closed: an unparsable threshold, or a target that is not a declared energy or
/// force (`given E : energy`, `given F : force`; a component `F_x` resolves through `F`),
/// is an error rather than a skipped or guessed gate. Targets are declared with their
/// epistemic source, e.g. `given E : energy ± σ from neural potential M`.
pub fn extract_surface_gates(weyl_source: &str) -> Result<Vec<SurfaceGatePolicy>, String> {
    let file = weyl_syntax::FileId(0);
    let parsed = weyl_syntax::parse(weyl_source, file);
    let elab = weyl_hir::elaborate(&parsed.syntax(), file);
    if let Some(error) = parsed
        .diagnostics
        .iter()
        .chain(&elab.diagnostics)
        .find(|d| d.severity == weyl_syntax::Severity::Error)
    {
        return Err(format!("the gate source does not check: {}", error.message));
    }
    let energy = weyl_types::DimVec::from_arr([1, 0, 0, 0]);
    let force = weyl_types::DimVec::from_arr([1, -1, 0, 0]);
    let quantity_of = |name: &str| {
        elab.module.items.iter().find_map(|(_, item)| match item {
            weyl_hir::Item::Given(decl) if decl.names.iter().any(|n| n == name) => {
                match &decl.identity {
                    weyl_hir::GivenIdentity::Physical { strict, .. } if strict.dim == energy => {
                        Some(GateQuantity::Energy)
                    }
                    weyl_hir::GivenIdentity::Physical { strict, .. } if strict.dim == force => {
                        Some(GateQuantity::Force)
                    }
                    _ => None,
                }
            }
            _ => None,
        })
    };
    let mut policies = Vec::new();
    for (_, item) in elab.module.items.iter() {
        let weyl_hir::Item::Require(req) = item else {
            continue;
        };
        let weyl_hir::RequireKind::Uncertainty {
            target,
            threshold,
            otherwise,
        } = &req.kind
        else {
            continue;
        };
        let (value, unit) = parse_threshold_with_unit(threshold).ok_or_else(|| {
            format!("`require uncertainty of {target}`: cannot read the threshold `{threshold}`")
        })?;
        let (base, component) = match target.rsplit_once('_') {
            Some((b, "x")) => (b, Some(0)),
            Some((b, "y")) => (b, Some(1)),
            Some((b, "z")) => (b, Some(2)),
            _ => (target.as_str(), None),
        };
        let quantity = quantity_of(target)
            .or_else(|| quantity_of(base))
            .ok_or_else(|| {
                format!(
                    "`require uncertainty of {target}`: the target is not a declared energy or force"
                )
            })?;
        policies.push(SurfaceGatePolicy {
            target: target.to_string(),
            quantity,
            component: if quantity == GateQuantity::Force {
                component
            } else {
                None
            },
            threshold: value,
            unit,
            otherwise: otherwise.clone(),
        });
    }
    Ok(policies)
}

impl NeuralJob {
    /// Apply all `require uncertainty of ... otherwise ...` gates declared in a `.weyl`
    /// source file to this job's neural runtime spec. Returns the number of gates applied.
    pub fn apply_weyl_gates(&mut self, weyl_source: &str) -> Result<usize, NeuralError> {
        let gates = extract_surface_gates(weyl_source).map_err(NeuralError::Format)?;
        for g in &gates {
            self.runtime.apply_surface_gate(g)?;
        }
        Ok(gates.len())
    }

    pub fn summary(&self) -> Value {
        let committee = &self.runtime.committee;
        json!({
            "model": committee.name, "species": committee.species,
            "members": committee.members.len(), "gate": self.runtime.gate,
            "parameters": committee.members.iter().flatten().map(|network|
                network.weights.iter().flatten().map(Vec::len).sum::<usize>()
                    + network.biases.iter().map(Vec::len).sum::<usize>()).sum::<usize>(),
            "configurations": self.configurations.iter().enumerate().map(|(index,c)|
                json!({"index": index, "atoms": c.atoms(), "species": c.species})).collect::<Vec<_>>(),
            "fallback": self.runtime.fallback.as_ref().map(|command| &command.name),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRC: &str = "model neural_gate_demo\n\
        given E : energy ± σ from neural potential demo\n\
        given F : force ± σ from neural potential demo\n\
        require uncertainty of E < 10⁻³ eV/atom otherwise fallback_dft\n\
        require uncertainty of F_x < 2.5 × 10⁻⁴\n";

    fn spec(fallback: bool) -> RuntimeSpec {
        let mut spec: RuntimeSpec =
            serde_json::from_str(include_str!("../../../examples/neural_runtime.json")).unwrap();
        spec.units = Some(weyl_neural_rt::ModelUnits {
            energy: "meV".into(),
            length: "Å".into(),
        });
        if fallback {
            spec.fallback.as_mut().unwrap().name = "fallback_dft".into();
        } else {
            spec.fallback = None;
        }
        spec
    }

    #[test]
    fn surface_require_otherwise_parses_and_configures_gate() {
        let gates = extract_surface_gates(SRC).unwrap();
        assert_eq!(gates.len(), 2);
        assert_eq!(gates[0].quantity, GateQuantity::Energy);
        assert!((gates[0].threshold - 1e-3).abs() < 1e-12);
        assert_eq!(gates[0].unit.as_deref(), Some("eV/atom"));
        assert_eq!(gates[0].otherwise.as_deref(), Some("fallback_dft"));
        assert_eq!(gates[1].quantity, GateQuantity::Force);
        assert_eq!(gates[1].component, Some(0));
        assert_eq!(gates[1].unit, None);
        assert_eq!(gates[1].otherwise, None);

        let mut runtime = spec(true);
        for g in &gates {
            runtime.apply_surface_gate(g).unwrap();
        }
        // 10⁻³ eV/atom in a meV model is 1 meV/atom.
        assert!((runtime.gate.soft_energy_sigma_per_atom.unwrap() - 1.0).abs() < 1e-9);
        // The configured gate is left as it was.
        assert!((runtime.gate.max_energy_sigma_per_atom - 0.05).abs() < 1e-12);
        // `F_x` configures only the x-axis hard gate without tightening `F_y`/`F_z`.
        assert!((runtime.gate.hard_force_axis_sigma[0].unwrap() - 2.5e-4).abs() < 1e-15);
        assert!(runtime.gate.hard_force_axis_sigma[1].is_none());
        assert!(runtime.gate.hard_force_axis_sigma[2].is_none());
        // The fallback stays for energy.
        assert!(runtime.fallback.is_some());
        assert!(!runtime.gate.hard_energy);
    }

    #[test]
    fn surface_gates_fail_closed() {
        let bad_threshold = "model m\ngiven E : energy ± σ\nrequire uncertainty of E < small\n";
        assert!(extract_surface_gates(bad_threshold).is_err());
        let unknown_target = "model m\ngiven E : energy ± σ\nrequire uncertainty of Q < 1e-3\n";
        assert!(extract_surface_gates(unknown_target).is_err());
        let wrong_dim = "model m\ngiven L : length ± σ\nrequire uncertainty of L < 1e-3\n";
        assert!(extract_surface_gates(wrong_dim).is_err());
        // `otherwise` must name the configured fallback.
        let gates = extract_surface_gates(SRC).unwrap();
        assert!(spec(false).apply_surface_gate(&gates[0]).is_err());
        let mut renamed = gates[0].clone();
        renamed.otherwise = Some("other".into());
        assert!(spec(true).apply_surface_gate(&renamed).is_err());
        // A unit without declared model units is refused.
        let mut no_units = spec(true);
        no_units.units = None;
        assert!(no_units.apply_surface_gate(&gates[0]).is_err());
        let mut wrong_unit = gates[1].clone();
        wrong_unit.unit = Some("eV".into());
        assert!(spec(true).apply_surface_gate(&wrong_unit).is_err());
    }
}
