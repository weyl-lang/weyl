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
