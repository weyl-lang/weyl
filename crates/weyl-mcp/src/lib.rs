//! MCP sandbox protocol schemas, action envelopes, telemetry records, and budget limits
//! (`weyl-mcp`, pure library).
//!
//! This crate holds the strongly typed `weyl.action/v1` and `weyl.telemetry/v1` schemas,
//! the session budget, and the replay log. The server itself (`weylc mcp`) lives in
//! `weylc`, which owns the Pass Manager behind [`ActionHandler`].

pub mod replay;
pub mod server;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use weyl_sir::plan::DeriveGraph;
use weyl_syntax::Diagnostic;
use weyl_types::Err;

pub const ACTION_SCHEMA: &str = "weyl.action/v1";
pub const TELEMETRY_SCHEMA: &str = "weyl.telemetry/v1";

/// Resource budget governing a compiler / LLM sandbox session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SessionBudget {
    pub cpu_hours: f64,
    pub wall_minutes: u64,
    /// Exact remaining wall time of an admitted action.
    #[serde(skip)]
    pub action_wall_ms: Option<u64>,
    pub max_mem_gb: u32,
    pub max_actions: u32,
    /// Disk the session may occupy with caches and spilled chunks.
    #[serde(default = "default_disk_gb")]
    pub max_disk_gb: u32,
}

impl SessionBudget {
    pub fn wall_ms(&self) -> u64 {
        self.action_wall_ms
            .unwrap_or_else(|| self.wall_minutes.saturating_mul(60_000))
    }
}

fn default_disk_gb() -> u32 {
    64
}

impl Default for SessionBudget {
    fn default() -> Self {
        Self {
            cpu_hours: 1.0,
            wall_minutes: 15,
            action_wall_ms: None,
            max_mem_gb: 16,
            max_actions: 64,
            max_disk_gb: default_disk_gb(),
        }
    }
}

/// What one action may spend. Unset limits default to what the session
/// has left.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ActionBudget {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_hours: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_minutes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_mem_gb: Option<u32>,
}

/// A single scheduled pass step inside an [`ActionEnvelope`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlannedStep {
    pub node: String,
    pub params: serde_json::Value,
}

/// Kind of sandboxed LLM action (no write access to KIR terms or coefficients; Invariant 1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum ActionKind {
    #[serde(rename = "schedule.submit", alias = "schedule_submit")]
    ScheduleSubmit,
    #[serde(rename = "rewrite.propose", alias = "rewrite_propose")]
    RewritePropose,
    #[serde(rename = "lean.tool", alias = "lean_tool")]
    LeanTool,
}

fn action_schema_spec(_: &mut schemars::r#gen::SchemaGenerator) -> schemars::schema::Schema {
    schemars::schema::SchemaObject {
        instance_type: Some(schemars::schema::InstanceType::String.into()),
        enum_values: Some(vec![serde_json::Value::String(ACTION_SCHEMA.to_string())]),
        metadata: Some(Box::new(schemars::schema::Metadata {
            description: Some(format!("Action envelope schema (`{ACTION_SCHEMA}`).")),
            ..Default::default()
        })),
        ..Default::default()
    }
    .into()
}

/// Sandboxed action envelope (`weyl.action/v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ActionEnvelope {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub targets: Vec<String>,
    #[schemars(schema_with = "action_schema_spec")]
    pub schema: String,
    pub kind: ActionKind,
    pub graph: String,
    #[serde(default)]
    pub plan: Vec<PlannedStep>,
    /// Logged for human review only; never parsed by the compiler.
    #[serde(default)]
    pub rationale: Option<String>,
    pub budget: ActionBudget,
}

impl ActionEnvelope {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != ACTION_SCHEMA {
            return Err(format!(
                "unsupported action schema `{}`, expected `{ACTION_SCHEMA}`",
                self.schema
            ));
        }
        if self
            .budget
            .cpu_hours
            .is_some_and(|c| !c.is_finite() || c < 0.0)
        {
            return Err("the action's CPU budget is not a nonnegative number".to_string());
        }
        match self.kind {
            ActionKind::ScheduleSubmit if self.plan.is_empty() && self.targets.is_empty() => {
                Err("a schedule.submit action needs at least one planned step".to_string())
            }
            ActionKind::RewritePropose if !self.plan.is_empty() => {
                Err("a rewrite.propose action carries no plan".to_string())
            }
            ActionKind::LeanTool if self.plan.len() != 1 => {
                Err("a lean.tool action carries exactly one tool step".to_string())
            }
            _ => Ok(()),
        }
    }
}

/// IR statistics reported inside [`TelemetryRecord`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct IrStats {
    pub layer: String,
    pub terms_peak: u64,
    pub bytes_peak: u64,
    pub spill_bytes: u64,
    pub clusters: u32,
}

/// Timing breakdown inside [`TelemetryRecord`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TimingStats {
    #[serde(rename = "wall", alias = "wall_ms")]
    pub wall_ms: u64,
    #[serde(rename = "normalize", alias = "normalize_ms")]
    pub normalize_ms: u64,
}

/// Oracle outcome summary included in [`TelemetryRecord`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OracleTelemetry {
    pub kind: String,
    pub verdict: String,
    pub observable: String,
    pub residual_slope: Option<f64>,
    pub expected_slope: Option<f64>,
    pub first_bad_order: Option<u32>,
    /// The two sectors of an ED comparison: momentum and symmetry eigenvalues of the
    /// vacuum and of the excitation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sectors: Option<serde_json::Value>,
    /// `"f64"` or `"double-double"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision: Option<String>,
    #[serde(default, rename = "size_L", skip_serializing_if = "Option::is_none")]
    pub size_l: Option<u32>,
    /// Per observable and ray: direction, fit window, fitted and expected slope, status,
    /// and how the finite size was handled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comparisons: Option<serde_json::Value>,
    /// The control of the oracle's stabilizer reduction against the unreduced microscopic
    /// Hamiltonian on a small ring: sizes, sector energies both ways, and whether they agree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unreduced_control: Option<serde_json::Value>,
    /// ED solves, cache hits and stage timings for this pass invocation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ed_work: Option<serde_json::Value>,
    /// Concrete original-space counterexample witness when the oracle rejects a derivation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counterexample: Option<serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CompilerObligation {
    pub id: String,
    pub node: String,
    pub kind: String,
    pub summary: String,
    pub needed_fact: String,
    pub suggested_tools: Vec<String>,
}
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum QueryRequest {
    RewriteCheck {
        candidate: serde_json::Value,
    },
    PlanPreview {
        node: String,
        #[serde(default)]
        params: serde_json::Value,
    },
    ExplainDecision {
        run_id: Option<String>,
    },
    ListObligations {
        run_id: Option<String>,
    },
}
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum QueryResponse {
    RewriteCheck {
        accepted: bool,
        counterexample: Option<serde_json::Value>,
        model_cost_delta: i64,
        rules: serde_json::Value,
        remarks: serde_json::Value,
    },
    PlanPreview {
        node: String,
        estimate: serde_json::Value,
    },
    ExplainDecision {
        run_id: Option<String>,
        remarks: Vec<serde_json::Value>,
        obligations: Vec<CompilerObligation>,
    },
    ListObligations {
        run_id: Option<String>,
        obligations: Vec<CompilerObligation>,
    },
    Refused {
        code: String,
        reason: String,
    },
}
/// Structured telemetry record (`weyl.telemetry`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TelemetryRecord {
    /// Stable within the source's derivation graph. Used internally when
    /// replaying obligations, even when several nodes have the same pass.
    #[serde(skip)]
    pub graph_node: Option<u32>,
    /// Comparison order inferred from the expansion at this attempt, before any retry.
    #[serde(skip)]
    pub inferred_order: Option<u32>,
    /// Requested expansion orders and slices at this attempt, excluding resource limits.
    #[serde(skip)]
    pub expansion_scope: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub obligations: Vec<CompilerObligation>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remarks: Vec<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(with = "Vec<serde_json::Value>")]
    pub verifications: Vec<weyl_types::verdict::VerificationRecord>,
    pub schema: String,
    pub run_id: String,
    pub node: String,
    pub status: String,
    pub ir: IrStats,
    pub timing_ms: TimingStats,
    /// The node's error tag: `{ "trunc": …, "epi": … }`.
    pub err: serde_json::Value,
    pub oracle: Option<OracleTelemetry>,
    /// Deterministic hints generated solely by compiler rules (never by LLM).
    pub hints: Vec<String>,
}

impl TelemetryRecord {
    pub fn done(
        run_id: impl Into<String>,
        node: impl Into<String>,
        err: &Err,
        wall_ms: u64,
    ) -> Self {
        Self {
            graph_node: None,
            inferred_order: None,
            expansion_scope: None,
            schema: TELEMETRY_SCHEMA.to_string(),
            obligations: vec![],
            remarks: vec![],
            verifications: vec![],
            run_id: run_id.into(),
            node: node.into(),
            status: "done".to_string(),
            ir: IrStats {
                layer: "SIR".to_string(),
                ..Default::default()
            },
            timing_ms: TimingStats {
                wall_ms,
                normalize_ms: 0,
            },
            err: err_value(err),
            oracle: None,
            hints: Vec::new(),
        }
    }
}

/// An error tag as telemetry JSON.
pub fn err_value(err: &Err) -> serde_json::Value {
    serde_json::to_value(err).unwrap_or(serde_json::Value::Null)
}

/// Callback boundary allowing `weylc` to plug its Pass Manager behind `weyl-mcp`
/// without reversing crate layer direction.
pub trait ActionHandler {
    fn inspect_graph(&self) -> &DeriveGraph;
    fn submit_action(&mut self, action: ActionEnvelope)
    -> Result<Vec<TelemetryRecord>, Diagnostic>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_and_telemetry_json_schemas_generate_cleanly() {
        let action_schema = schemars::schema_for!(ActionEnvelope);
        let telemetry_schema = schemars::schema_for!(TelemetryRecord);
        assert!(
            serde_json::to_string(&action_schema)
                .unwrap()
                .contains("ActionEnvelope")
        );
        assert!(
            serde_json::to_string(&telemetry_schema)
                .unwrap()
                .contains("TelemetryRecord")
        );

        let env = ActionEnvelope {
            targets: Vec::new(),
            schema: ACTION_SCHEMA.into(),
            kind: ActionKind::ScheduleSubmit,
            graph: "toric_boundary@m0".into(),
            plan: vec![],
            rationale: Some("baseline M0 check".into()),
            budget: ActionBudget::default(),
        };
        // An empty plan schedules nothing.
        assert!(env.validate().is_err());

        // The reference example action parses as written.
        let text = r#"{
          "schema": "weyl.action/v1",
          "kind": "schedule.submit",
          "graph": "toric_boundary@a1b2c3",
          "plan": [
            { "node": "pcut.coeffs", "params": { "max_order": 12 } },
            { "node": "oracle.free_fermion", "params": {} }
          ],
          "rationale": "order 10 passed; push to 12 before attempting Stage B",
          "budget": { "cpu_hours": 4, "wall_minutes": 30 }
        }"#;
        let env: ActionEnvelope = serde_json::from_str(text).unwrap();
        assert!(env.validate().is_ok());
        assert_eq!(env.kind, ActionKind::ScheduleSubmit);
        assert_eq!(env.budget.wall_minutes, Some(30));
        assert_eq!(env.budget.max_mem_gb, None);

        let unversioned: ActionEnvelope =
            serde_json::from_str(&text.replace("weyl.action/v1", "weyl.action")).unwrap();
        assert!(unversioned.validate().is_err());
    }
}
