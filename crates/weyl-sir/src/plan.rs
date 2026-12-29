//! Derivation dataflow shared by compiler passes and protocol clients.
use crate::arena::{Arena, Idx};
use serde::{Deserialize, Serialize};
use smol_str::SmolStr;
use weyl_types::Err;

pub type NodeId = Idx<PassNode>;

/// Kind of value flowing along an edge in [`DeriveGraph`].
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ValueKind {
    Model,
    EffectiveOp,
    Series,
    Estimate,
    Verdict,
    /// Edge from a threshold gate to the node that runs when the gate is violated.
    Fallback,
}

/// Execution state of a pass node in [`DeriveGraph`].
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum NodeState {
    #[default]
    Pending,
    Running,
    Done,
    Failed,
}

/// A single node in the derivation dataflow DAG.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PassNode {
    pub pass: SmolStr,
    pub label: SmolStr,
    pub params: serde_json::Value,
    pub out_err: Err,
    pub state: NodeState,
}

/// Topologically ordered derivation DAG over `expand`, `estimate`, and `compare` statements.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeriveGraph {
    pub nodes: Arena<PassNode>,
    pub edges: Vec<(NodeId, NodeId, ValueKind)>,
}

impl DeriveGraph {
    pub fn add_node(&mut self, node: PassNode) -> NodeId {
        self.nodes.alloc(node)
    }

    pub fn add_edge(&mut self, from: NodeId, to: NodeId, kind: ValueKind) {
        self.edges.push((from, to, kind));
    }
}
