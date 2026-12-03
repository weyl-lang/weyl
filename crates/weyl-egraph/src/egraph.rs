//! Equality saturation over local operator words, on the `egg` e-graph.
//!
//! The term language is the one SIR local operators live in: single-site Pauli factors,
//! ordered products of them, and products scaled by a power of `i`. `egg` provides the
//! e-graph, congruence closure, the saturation loop and extraction; this module supplies
//! the language, the three rewrites of the Pauli algebra and the cost that picks the
//! normal form. Saturation is bounded by an iteration count and a node quota and has no
//! time limit, and `egg` is built with its `deterministic` feature, so the same input
//! always produces the same graph, the same extraction and the same trace.
//!
//! Nothing here is trusted: every rewrite found is re-checked by [`crate::proof`].

use std::fmt;
use std::str::FromStr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use egg::{
    Applier, CostFunction, Extractor, Language, PatternAst, Rewrite, Runner, SearchMatches,
    Searcher, SimpleScheduler, StopReason, Subst, Symbol, Var, define_language,
};
use smol_str::SmolStr;
use weyl_canonical::{PauliAxis, Phase};
use weyl_types::CellOffset;

/// Identifier of an e-class.
pub use egg::Id;

/// A lattice site inside a template: cell offset plus sublattice.
pub type SiteKey = (CellOffset, SmolStr);

/// A single-site Pauli factor.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Factor {
    pub site: SiteKey,
    pub axis: PauliAxis,
}

impl fmt::Display for Factor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let axis = match self.axis {
            PauliAxis::X => 'X',
            PauliAxis::Y => 'Y',
            PauliAxis::Z => 'Z',
        };
        let [dx, dy] = self.site.0.0;
        write!(f, "{axis}@{dx},{dy},{}", self.site.1)
    }
}

impl FromStr for Factor {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let bad = || format!("`{s}` is not a Pauli factor (expected e.g. `X@0,1,h`)");
        let (axis, site) = s.split_once('@').ok_or_else(bad)?;
        let axis = match axis {
            "X" => PauliAxis::X,
            "Y" => PauliAxis::Y,
            "Z" => PauliAxis::Z,
            _ => return Err(bad()),
        };
        let mut parts = site.splitn(3, ',');
        let mut coord = || {
            parts
                .next()
                .and_then(|p| p.parse::<i32>().ok())
                .ok_or_else(bad)
        };
        let (dx, dy) = (coord()?, coord()?);
        let sublattice = parts.next().ok_or_else(bad)?;
        Ok(Self {
            site: (CellOffset::new(dx, dy), SmolStr::new(sublattice)),
            axis,
        })
    }
}

define_language! {
    /// E-node of the local-operator SIR language.
    ///
    /// - `Word`: ordered product of factor/word classes (the empty word is the identity).
    /// - `I1`, `I2`, `I3`: `i`, `−1` and `−i` times the operator of a class.
    /// - `Adj`: Hermitian adjoint `x†`.
    /// - `Comm` / `AntiComm`: commutator `[a, b]` and anticommutator `{a, b}`.
    /// - `Zero`: exact zero operator.
    /// - `Factor`: one Pauli factor.
    pub enum ENode {
        "word" = Word(Box<[Id]>),
        "i" = I1(Id),
        "neg" = I2(Id),
        "neg-i" = I3(Id),
        "adj" = Adj(Id),
        "comm" = Comm([Id; 2]),
        "anticomm" = AntiComm([Id; 2]),
        "zero" = Zero,
        Factor(Factor),
    }
}

/// `i^k` times the class `child`, `k ∈ 1..4`.
fn scaled(k: u8, child: Id) -> ENode {
    match k & 3 {
        1 => ENode::I1(child),
        2 => ENode::I2(child),
        3 => ENode::I3(child),
        _ => unreachable!("i⁰ is not a node"),
    }
}

fn scale_of(node: &ENode) -> Option<(u8, Id)> {
    match node {
        ENode::I1(c) => Some((1, *c)),
        ENode::I2(c) => Some((2, *c)),
        ENode::I3(c) => Some((3, *c)),
        _ => None,
    }
}

type Graph = egg::EGraph<ENode, ()>;

/// Bounds that guarantee termination.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct Limits {
    pub max_iterations: usize,
    pub max_nodes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_iterations: 64,
            max_nodes: 20_000,
        }
    }
}

/// One rewrite application recorded while saturating.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Applied {
    pub rule: &'static str,
    pub from: Id,
    pub to: Id,
}

pub const RULE_PAULI_MUL: &str = "pauli-mul";
pub const RULE_SORT_DISJOINT: &str = "sort-disjoint";
pub const RULE_PHASE_FLATTEN: &str = "phase-flatten";
pub const RULE_WORD_FLATTEN: &str = "word-flatten";
pub const RULE_PHASE_PULL: &str = "phase-pull";
pub const RULE_ADJ_EVAL: &str = "adj-eval";
pub const RULE_COMM_EVAL: &str = "comm-eval";
pub const RULE_ZERO_ABSORB: &str = "zero-absorb";

/// Matches every class that holds a word or a scaled word; the applier does the rest.
struct Composite;

impl Searcher<ENode, ()> for Composite {
    fn search_eclass_with_limit(
        &self,
        egraph: &Graph,
        eclass: Id,
        _limit: usize,
    ) -> Option<SearchMatches<'_, ENode>> {
        egraph[eclass]
            .nodes
            .iter()
            .any(|n| !matches!(n, ENode::Factor(_)))
            .then(|| SearchMatches {
                eclass,
                substs: vec![Subst::default()],
                ast: None,
            })
    }

    fn vars(&self) -> Vec<Var> {
        Vec::new()
    }
}

/// One of the three rewrites of the Pauli algebra, applied to every node of a class.
struct PauliRule {
    rule: &'static str,
    trace: Arc<Mutex<Vec<Applied>>>,
}

fn factor_of(egraph: &Graph, id: Id) -> Option<Factor> {
    egraph[id].nodes.iter().find_map(|n| match n {
        ENode::Factor(f) => Some(f.clone()),
        _ => None,
    })
}

impl PauliRule {
    /// The classes this rule equates with `class` through `node`.
    fn targets(&self, egraph: &mut Graph, node: &ENode) -> Vec<Id> {
        let mut out = Vec::new();
        match (self.rule, node) {
            (RULE_PAULI_MUL | RULE_SORT_DISJOINT, ENode::Word(children)) => {
                for i in 0..children.len().saturating_sub(1) {
                    let (Some(a), Some(b)) = (
                        factor_of(egraph, children[i]),
                        factor_of(egraph, children[i + 1]),
                    ) else {
                        continue;
                    };
                    if self.rule == RULE_PAULI_MUL && a.site == b.site {
                        // Same-site product: σᵃσᵃ = 1, σᵃσᵇ = ±i σᶜ.
                        let (phase, prod) = a.axis.mul(b.axis);
                        let mut rest: Vec<Id> = children[..i].to_vec();
                        if let Some(axis) = prod {
                            rest.push(egraph.add(ENode::Factor(Factor {
                                site: a.site.clone(),
                                axis,
                            })));
                        }
                        rest.extend_from_slice(&children[i + 2..]);
                        let word = egraph.add(ENode::Word(rest.into_boxed_slice()));
                        out.push(if phase == Phase::One {
                            word
                        } else {
                            egraph.add(scaled(phase.quarter_turns(), word))
                        });
                    } else if self.rule == RULE_SORT_DISJOINT && a.site > b.site {
                        // Factors on different sites commute: move towards sorted order.
                        let mut swapped = children.to_vec();
                        swapped.swap(i, i + 1);
                        out.push(egraph.add(ENode::Word(swapped.into_boxed_slice())));
                    }
                }
            }
            (RULE_PHASE_FLATTEN, _) => {
                let Some((k, child)) = scale_of(node) else {
                    return out;
                };
                // i^k · (i^q · w) = i^{k+q} · w.
                let inner: Vec<(u8, Id)> =
                    egraph[child].nodes.iter().filter_map(scale_of).collect();
                for (q, d) in inner {
                    let total = (k + q) & 3;
                    out.push(if total == 0 {
                        egraph.find(d)
                    } else {
                        egraph.add(scaled(total, d))
                    });
                }
            }
            (RULE_WORD_FLATTEN, ENode::Word(children)) => {
                // Flatten nested Word([...]) inside a Word.
                for (i, &c) in children.iter().enumerate() {
                    let inner_words: Vec<Box<[Id]>> = egraph[c]
                        .nodes
                        .iter()
                        .filter_map(|n| match n {
                            ENode::Word(ws) => Some(ws.clone()),
                            _ => None,
                        })
                        .collect();
                    for ws in inner_words {
                        let mut flat = Vec::with_capacity(children.len() - 1 + ws.len());
                        flat.extend_from_slice(&children[..i]);
                        flat.extend_from_slice(&ws);
                        flat.extend_from_slice(&children[i + 1..]);
                        out.push(egraph.add(ENode::Word(flat.into_boxed_slice())));
                    }
                }
            }
            (RULE_PHASE_PULL, ENode::Word(children)) => {
                // Pull scalar phase `i^k` out of a factor position in a Word.
                for (i, &c) in children.iter().enumerate() {
                    let scaled_children: Vec<(u8, Id)> =
                        egraph[c].nodes.iter().filter_map(scale_of).collect();
                    for (k, inner) in scaled_children {
                        let mut next = children.to_vec();
                        next[i] = inner;
                        let w = egraph.add(ENode::Word(next.into_boxed_slice()));
                        out.push(egraph.add(scaled(k, w)));
                    }
                }
            }
            (RULE_ADJ_EVAL, ENode::Adj(child)) => {
                let nodes: Vec<ENode> = egraph[*child].nodes.clone();
                for n in nodes {
                    match n {
                        // Pauli generators are Hermitian: (σ^a)† = σ^a.
                        ENode::Factor(_) => out.push(egraph.find(*child)),
                        // (x†)† = x.
                        ENode::Adj(inner) => out.push(egraph.find(inner)),
                        // 0† = 0.
                        ENode::Zero => out.push(egraph.add(ENode::Zero)),
                        // (i^k · w)† = (-i)^k · w† = i^{(4-k)%4} · w†.
                        ENode::I1(inner) | ENode::I2(inner) | ENode::I3(inner) => {
                            let (k, _) = scale_of(&n).unwrap();
                            let conj_k = (4 - k) & 3;
                            let adj_inner = egraph.add(ENode::Adj(inner));
                            out.push(if conj_k == 0 {
                                adj_inner
                            } else {
                                egraph.add(scaled(conj_k, adj_inner))
                            });
                        }
                        // (a₁ · ... · aₙ)† = aₙ† · ... · a₁†.
                        ENode::Word(ws) => {
                            let rev: Vec<Id> = ws
                                .iter()
                                .rev()
                                .map(|&w| egraph.add(ENode::Adj(w)))
                                .collect();
                            out.push(egraph.add(ENode::Word(rev.into_boxed_slice())));
                        }
                        _ => {}
                    }
                }
            }
            (RULE_COMM_EVAL, ENode::Comm([a, b])) => {
                if egraph.find(*a) == egraph.find(*b) {
                    out.push(egraph.add(ENode::Zero));
                } else if let (Some(wa), Some(wb)) =
                    (word_factors(egraph, *a), word_factors(egraph, *b))
                {
                    // Two Pauli words commute iff they overlap on an even number of
                    // different-axis sites.
                    if pauli_words_commute(&wa, &wb) {
                        out.push(egraph.add(ENode::Zero));
                    }
                }
            }
            (RULE_COMM_EVAL, ENode::AntiComm([a, b])) => {
                if let (Some(wa), Some(wb)) = (word_factors(egraph, *a), word_factors(egraph, *b))
                    && !pauli_words_commute(&wa, &wb)
                {
                    out.push(egraph.add(ENode::Zero));
                }
            }
            (RULE_ZERO_ABSORB, node) => match node {
                ENode::I1(c) | ENode::I2(c) | ENode::I3(c) | ENode::Adj(c)
                    if egraph[*c].nodes.iter().any(|n| matches!(n, ENode::Zero)) =>
                {
                    out.push(egraph.add(ENode::Zero));
                }
                ENode::Word(ws)
                    if ws
                        .iter()
                        .any(|&c| egraph[c].nodes.iter().any(|n| matches!(n, ENode::Zero))) =>
                {
                    out.push(egraph.add(ENode::Zero));
                }
                ENode::Comm([a, b]) | ENode::AntiComm([a, b])
                    if egraph[*a].nodes.iter().any(|n| matches!(n, ENode::Zero))
                        || egraph[*b].nodes.iter().any(|n| matches!(n, ENode::Zero)) =>
                {
                    out.push(egraph.add(ENode::Zero));
                }
                _ => {}
            },
            _ => {}
        }
        out
    }
}

fn word_factors(egraph: &Graph, id: Id) -> Option<Vec<Factor>> {
    for n in &egraph[id].nodes {
        match n {
            ENode::Factor(f) => return Some(vec![f.clone()]),
            ENode::Word(ws) => {
                let mut out = Vec::with_capacity(ws.len());
                let mut ok = true;
                for &w in ws.iter() {
                    if let Some(f) = factor_of(egraph, w) {
                        out.push(f);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    return Some(out);
                }
            }
            _ => {}
        }
    }
    None
}

fn pauli_words_commute(a: &[Factor], b: &[Factor]) -> bool {
    let mut anticomm_count = 0usize;
    for fa in a {
        for fb in b {
            if fa.site == fb.site && fa.axis != fb.axis {
                anticomm_count += 1;
            }
        }
    }
    anticomm_count.is_multiple_of(2)
}

impl Applier<ENode, ()> for PauliRule {
    fn apply_one(
        &self,
        egraph: &mut Graph,
        eclass: Id,
        _subst: &Subst,
        _searcher_ast: Option<&PatternAst<ENode>>,
        _rule_name: Symbol,
    ) -> Vec<Id> {
        let nodes: Vec<ENode> = egraph[eclass].nodes.clone();
        let mut changed = Vec::new();
        for node in &nodes {
            for target in self.targets(egraph, node) {
                let from = egraph.find(eclass);
                if egraph.union(from, target) {
                    self.trace
                        .lock()
                        .expect("the trace is only locked here")
                        .push(Applied {
                            rule: self.rule,
                            from,
                            to: target,
                        });
                    changed.push(egraph.find(eclass));
                }
            }
        }
        changed
    }
}

/// Shortest word first, ties broken by the order of the factors, then by the phase.
struct WordCost;

impl CostFunction<ENode> for WordCost {
    /// `(length, word, quarter turns)`.
    type Cost = (usize, Vec<Factor>, u8);

    fn cost<C>(&mut self, enode: &ENode, mut costs: C) -> Self::Cost
    where
        C: FnMut(Id) -> Self::Cost,
    {
        match enode {
            ENode::Zero => (0, vec![], 0),
            ENode::Factor(f) => (1, vec![f.clone()], 0),
            ENode::Word(children) => {
                let word: Vec<Factor> = children.iter().flat_map(|&c| costs(c).1).collect();
                (word.len(), word, 0)
            }
            ENode::Adj(child) => {
                let (len, word, phase) = costs(*child);
                (len + 100, word, phase)
            }
            ENode::Comm([a, b]) | ENode::AntiComm([a, b]) => {
                let (la, mut wa, pa) = costs(*a);
                let (lb, wb, pb) = costs(*b);
                wa.extend(wb);
                (la + lb + 200, wa, (pa + pb) & 3)
            }
            _ => {
                let (k, child) = scale_of(enode).expect("the remaining nodes are scaled words");
                let (len, word, phase) = costs(child);
                (len, word, (phase + k) & 3)
            }
        }
    }
}

/// What a class extracts to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Extracted {
    /// The class contains `0`.
    Zero,
    /// `i^k · word`; the empty word is the identity.
    Word(Phase, Vec<Factor>),
}

impl Extracted {
    /// The scaled word, or `None` for zero.
    pub fn word(self) -> Option<(Phase, Vec<Factor>)> {
        match self {
            Self::Zero => None,
            Self::Word(phase, word) => Some((phase, word)),
        }
    }
}

/// The e-graph of one template's local operator.
#[derive(Debug, Default, Clone)]
pub struct EGraph {
    graph: Graph,
    pub applied: Vec<Applied>,
    /// Whether saturation stopped because a bound was hit rather than at a fixpoint.
    pub truncated: bool,
}

impl EGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn n_nodes(&self) -> usize {
        self.graph.total_number_of_nodes()
    }

    /// Canonical representative of a class.
    pub fn find(&self, id: Id) -> Id {
        self.graph.find(id)
    }

    /// Insert a node, returning the class it belongs to.
    pub fn add(&mut self, node: ENode) -> Id {
        self.graph.add(node)
    }

    pub fn add_factor(&mut self, factor: Factor) -> Id {
        self.graph.add(ENode::Factor(factor))
    }

    /// Insert the ordered product of `factors`.
    pub fn add_word(&mut self, factors: &[Factor]) -> Id {
        let children: Vec<Id> = factors.iter().map(|f| self.add_factor(f.clone())).collect();
        self.graph.add(ENode::Word(children.into_boxed_slice()))
    }

    /// Run the rule set to a fixpoint or until a bound is hit.
    pub fn saturate(&mut self, limits: Limits) {
        let trace = Arc::new(Mutex::new(std::mem::take(&mut self.applied)));
        let rules: Vec<Rewrite<ENode, ()>> = [
            RULE_PAULI_MUL,
            RULE_SORT_DISJOINT,
            RULE_PHASE_FLATTEN,
            RULE_WORD_FLATTEN,
            RULE_PHASE_PULL,
            RULE_ADJ_EVAL,
            RULE_COMM_EVAL,
            RULE_ZERO_ABSORB,
        ]
        .into_iter()
        .map(|rule| {
            let applier = PauliRule {
                rule,
                trace: Arc::clone(&trace),
            };
            Rewrite::new(rule, Composite, applier).expect("the rules bind no variables")
        })
        .collect();
        let mut graph = std::mem::take(&mut self.graph);
        graph.rebuild();
        let runner = Runner::<ENode, ()>::default()
            .with_egraph(graph)
            .with_iter_limit(limits.max_iterations)
            .with_node_limit(limits.max_nodes)
            // Wall-clock limits would make the result depend on the machine.
            .with_time_limit(Duration::from_secs(u64::from(u32::MAX)))
            .with_scheduler(SimpleScheduler)
            .run(&rules);
        self.truncated |= !matches!(runner.stop_reason, Some(StopReason::Saturated));
        self.graph = runner.egraph;
        drop(rules);
        self.applied = std::mem::take(&mut *trace.lock().expect("the appliers are gone"));
    }

    /// Cheapest representative of a class: the shortest word, ties broken by sorted order,
    /// together with the power of `i` multiplying it. A class proved equal to `0` (a vanishing
    /// commutator, say) extracts as [`Extracted::Zero`], never as the empty word: the empty
    /// word is the identity.
    pub fn extract(&self, id: Id) -> Option<Extracted> {
        let class = self.graph.find(id);
        let nodes = &self.graph[class].nodes;
        if nodes.iter().any(|n| matches!(n, ENode::Zero)) {
            return Some(Extracted::Zero);
        }
        // A class of a bare factor is not a word.
        nodes
            .iter()
            .any(|n| !n.is_leaf() || matches!(n, ENode::Word(_)))
            .then(|| {
                let (_, word, k) = Extractor::new(&self.graph, WordCost).find_best_cost(class);
                Extracted::Word(Phase::from_quarter_turns(k), word)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(x: i32, sub: &str, axis: PauliAxis) -> Factor {
        Factor {
            site: (CellOffset::new(x, 0), SmolStr::new(sub)),
            axis,
        }
    }

    #[test]
    fn squares_cancel_and_disjoint_factors_sort() {
        let mut g = EGraph::new();
        let id = g.add_word(&[
            f(1, "h", PauliAxis::Z),
            f(0, "h", PauliAxis::X),
            f(0, "h", PauliAxis::X),
            f(0, "d", PauliAxis::Z),
        ]);
        g.saturate(Limits::default());
        assert!(!g.truncated);
        let (phase, word) = g.extract(id).unwrap().word().unwrap();
        assert_eq!(phase, Phase::One);
        assert_eq!(word, vec![f(0, "d", PauliAxis::Z), f(1, "h", PauliAxis::Z)]);
        assert!(g.applied.iter().any(|a| a.rule == RULE_PAULI_MUL));
        assert!(g.applied.iter().any(|a| a.rule == RULE_SORT_DISJOINT));
    }

    #[test]
    fn same_site_products_carry_their_phase() {
        // X·Y = iZ, and (X·Y)·(X·Y) on the same site = (iZ)(iZ) = −1.
        let mut g = EGraph::new();
        let xy = g.add_word(&[f(0, "h", PauliAxis::X), f(0, "h", PauliAxis::Y)]);
        let xyxy = g.add_word(&[
            f(0, "h", PauliAxis::X),
            f(0, "h", PauliAxis::Y),
            f(0, "h", PauliAxis::X),
            f(0, "h", PauliAxis::Y),
        ]);
        g.saturate(Limits::default());
        assert_eq!(
            g.extract(xy).unwrap().word().unwrap(),
            (Phase::I, vec![f(0, "h", PauliAxis::Z)])
        );
        assert_eq!(
            g.extract(xyxy).unwrap(),
            Extracted::Word(Phase::MinusOne, vec![])
        );
    }

    #[test]
    fn equal_operators_end_in_the_same_class_and_bounds_terminate() {
        let mut g = EGraph::new();
        let a = g.add_word(&[
            f(2, "h", PauliAxis::X),
            f(0, "u", PauliAxis::Z),
            f(1, "h", PauliAxis::Y),
        ]);
        let b = g.add_word(&[
            f(1, "h", PauliAxis::Y),
            f(2, "h", PauliAxis::X),
            f(0, "u", PauliAxis::Z),
        ]);
        g.saturate(Limits::default());
        assert_eq!(g.find(a), g.find(b));

        // A tiny quota stops saturation early and reports it.
        let mut small = EGraph::new();
        let word: Vec<Factor> = (0..7).rev().map(|x| f(x, "h", PauliAxis::X)).collect();
        small.add_word(&word);
        small.saturate(Limits {
            max_iterations: 2,
            max_nodes: 16,
        });
        assert!(small.truncated);
    }

    #[test]
    fn expanded_sir_rules_handle_adjoint_commutator_and_zero() {
        let mut g = EGraph::new();
        // (i · X_0 Y_0)† = (-i) · (Y_0 X_0) = (-i)(-i Z_0) = -Z_0.
        let xy = g.add_word(&[f(0, "h", PauliAxis::X), f(0, "h", PauliAxis::Y)]);
        let i_xy = g.add(ENode::I1(xy));
        let adj = g.add(ENode::Adj(i_xy));
        // [X_0, Z_1] = 0 and {X_0, Z_0} = 0.
        let x0 = g.add_word(&[f(0, "h", PauliAxis::X)]);
        let z0 = g.add_word(&[f(0, "h", PauliAxis::Z)]);
        let z1 = g.add_word(&[f(1, "h", PauliAxis::Z)]);
        let comm = g.add(ENode::Comm([x0, z1]));
        let anticomm = g.add(ENode::AntiComm([x0, z0]));
        let zero = g.add(ENode::Zero);

        g.saturate(Limits::default());
        assert_eq!(
            g.extract(adj).unwrap(),
            Extracted::Word(Phase::MinusOne, vec![f(0, "h", PauliAxis::Z)])
        );
        assert_eq!(g.find(comm), g.find(zero));
        assert_eq!(g.find(anticomm), g.find(zero));
        // A vanishing bracket extracts as zero, not as the identity (the empty word).
        assert_eq!(g.extract(comm), Some(Extracted::Zero));
        assert_eq!(g.extract(anticomm), Some(Extracted::Zero));
        assert_ne!(g.extract(comm), Some(Extracted::Word(Phase::One, vec![])));
    }
}
