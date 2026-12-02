//! Fixed neural workloads and the scheduler's configuration selection.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use weyl_neural_rt::{Configuration, RuntimeSpec};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeuralJob {
    pub runtime: RuntimeSpec,
    pub configurations: Vec<Configuration>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct NeuralPlan {
    /// Configuration indices in evaluation order; empty selects the entire input batch.
    pub indices: Vec<usize>,
}

impl NeuralJob {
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
