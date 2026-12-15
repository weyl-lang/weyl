//! String diagrams and their rewriting.
//!
//! A diagram is a morphism of a free (braided) monoidal category on a signature: wires
//! are objects, nodes are generating morphisms. It is stored in *layers*, each one a
//! node with the wires that pass to its left and right; the open hypergraph of the
//! design (wires as hyperedges' endpoints, nodes with ordered ports) is the view
//! [`Diagram::hypergraph`].
//!
//! What may be done to a diagram is a short list of [`Step`]s, and nothing else:
//!
//! * `Exchange`: two consecutive layers whose nodes share no wire change order (the
//!   interchange law). A node never changes its horizontal position relative to a wire,
//!   so the steps are sound in every monoidal category, braided or not;
//! * `Rule`: an occurrence of one side of a rule, between any wires, is replaced by the
//!   other side. Rules are the axioms of the theory at hand and, for a braided
//!   signature, the instances of the braiding's own laws produced by
//!   [`Signature::braid_rules`] (the braiding and its inverse cancel; every generator
//!   and every crossing slides through a crossing).
//!
//! A [`Proof`] is a start diagram and a list of steps. [`Proof::replay`] is the only
//! judge of a proof inside this crate: it re-executes every step by exact matching.
//! [`search`] finds proofs by bidirectional breadth-first search, and anyone else (a
//! language model included) may propose the steps instead. In *general mode* the
//! replayed chain is exported to Lean by `weyl-lean`, one equation of
//! `MonoidalCategory` per step; in *instance mode* ([`Instance`]) a diagram is
//! evaluated exactly in a fusion category given by its `F` and `R` symbols.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};

use weyl_num::Cyclotomic;
use weyl_topo::fusion::{FusionData, FusionError, Morphism, Simple};
use weyl_topo::{FinGroup, QuantumDouble};

/// An object of the signature, by index.
pub type Obj = u32;

/// A generating morphism.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Generator {
    pub name: String,
    pub dom: Vec<Obj>,
    pub cod: Vec<Obj>,
}

/// Objects and generating morphisms of a free monoidal category.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Signature {
    pub objects: Vec<String>,
    pub generators: Vec<Generator>,
    /// Whether the category is braided: crossings are then available as nodes.
    pub braided: bool,
}

/// A node of a diagram.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Node {
    /// A generator of the signature.
    Box(usize),
    /// A crossing `x ⊗ y → y ⊗ x`: the braiding `β_{x,y}`, or with `inverse` the
    /// inverse of `β_{y,x}`.
    Braid { x: Obj, y: Obj, inverse: bool },
}

/// A node between wires.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Layer {
    pub left: Vec<Obj>,
    pub node: Node,
    pub right: Vec<Obj>,
}

/// A morphism in layered form; the first layer is applied first.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Diagram {
    pub dom: Vec<Obj>,
    pub layers: Vec<Layer>,
}

/// The open hypergraph of a diagram.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hypergraph {
    /// The type of every wire.
    pub wires: Vec<Obj>,
    /// Every node with its input and output wires, in port order.
    pub nodes: Vec<(Node, Vec<usize>, Vec<usize>)>,
    pub inputs: Vec<usize>,
    pub outputs: Vec<usize>,
}

impl Signature {
    pub fn dom(&self, node: Node) -> Vec<Obj> {
        match node {
            Node::Box(g) => self.generators[g].dom.clone(),
            Node::Braid { x, y, .. } => vec![x, y],
        }
    }

    pub fn cod(&self, node: Node) -> Vec<Obj> {
        match node {
            Node::Box(g) => self.generators[g].cod.clone(),
            Node::Braid { x, y, .. } => vec![y, x],
        }
    }

    pub fn object(&self, name: &str) -> Option<Obj> {
        self.objects
            .iter()
            .position(|o| o == name)
            .map(|i| i as Obj)
    }

    pub fn generator(&self, name: &str) -> Option<usize> {
        self.generators.iter().position(|g| g.name == name)
    }

    /// The identity on a list of wires.
    pub fn identity(&self, wires: &[Obj]) -> Diagram {
        Diagram {
            dom: wires.to_vec(),
            layers: Vec::new(),
        }
    }

    /// A single node.
    pub fn node(&self, node: Node) -> Diagram {
        Diagram {
            dom: self.dom(node),
            layers: vec![Layer {
                left: Vec::new(),
                node,
                right: Vec::new(),
            }],
        }
    }

    /// The codomain of a diagram.
    pub fn codomain(&self, diagram: &Diagram) -> Vec<Obj> {
        match diagram.layers.last() {
            None => diagram.dom.clone(),
            Some(layer) => layer
                .left
                .iter()
                .copied()
                .chain(self.cod(layer.node))
                .chain(layer.right.iter().copied())
                .collect(),
        }
    }

    /// The wires before every layer, and after the last.
    pub fn boundaries(&self, diagram: &Diagram) -> Vec<Vec<Obj>> {
        let mut out = vec![diagram.dom.clone()];
        for layer in &diagram.layers {
            out.push(
                layer
                    .left
                    .iter()
                    .copied()
                    .chain(self.cod(layer.node))
                    .chain(layer.right.iter().copied())
                    .collect(),
            );
        }
        out
    }

    /// Whether every layer starts from the wires the previous one ends on, and uses
    /// only what the signature has.
    pub fn check(&self, diagram: &Diagram) -> Result<(), String> {
        let mut wires = diagram.dom.clone();
        for (i, layer) in diagram.layers.iter().enumerate() {
            match layer.node {
                Node::Box(g) if g >= self.generators.len() => {
                    return Err(format!("layer {i} uses an unknown generator"));
                }
                Node::Braid { .. } if !self.braided => {
                    return Err(format!(
                        "layer {i} is a crossing, but the signature is not braided"
                    ));
                }
                _ => {}
            }
            let expected: Vec<Obj> = layer
                .left
                .iter()
                .copied()
                .chain(self.dom(layer.node))
                .chain(layer.right.iter().copied())
                .collect();
            if expected != wires {
                return Err(format!(
                    "layer {i} does not start from the wires it is given"
                ));
            }
            wires = layer
                .left
                .iter()
                .copied()
                .chain(self.cod(layer.node))
                .chain(layer.right.iter().copied())
                .collect();
        }
        if wires.iter().any(|o| *o as usize >= self.objects.len()) {
            return Err("an unknown object".to_string());
        }
        Ok(())
    }

    /// `first` followed by `second`.
    pub fn compose(&self, first: &Diagram, second: &Diagram) -> Result<Diagram, String> {
        if self.codomain(first) != second.dom {
            return Err(format!(
                "cannot compose: {} is not {}",
                self.show_wires(&self.codomain(first)),
                self.show_wires(&second.dom)
            ));
        }
        Ok(Diagram {
            dom: first.dom.clone(),
            layers: first.layers.iter().chain(&second.layers).cloned().collect(),
        })
    }

    /// `left ⊗ diagram ⊗ right` for identities `left`, `right`.
    pub fn whisker(&self, left: &[Obj], diagram: &Diagram, right: &[Obj]) -> Diagram {
        Diagram {
            dom: left
                .iter()
                .chain(&diagram.dom)
                .chain(right)
                .copied()
                .collect(),
            layers: diagram
                .layers
                .iter()
                .map(|layer| Layer {
                    left: left.iter().chain(&layer.left).copied().collect(),
                    node: layer.node,
                    right: layer.right.iter().chain(right).copied().collect(),
                })
                .collect(),
        }
    }

    /// `a ⊗ b`, with the nodes of `a` first.
    pub fn tensor(&self, a: &Diagram, b: &Diagram) -> Diagram {
        let first = self.whisker(&[], a, &b.dom);
        let second = self.whisker(&self.codomain(a), b, &[]);
        Diagram {
            dom: first.dom,
            layers: first.layers.into_iter().chain(second.layers).collect(),
        }
    }

    /// The open hypergraph: one wire per strand segment, nodes with ordered ports.
    pub fn hypergraph(&self, diagram: &Diagram) -> Hypergraph {
        let mut wires: Vec<Obj> = diagram.dom.clone();
        let inputs: Vec<usize> = (0..wires.len()).collect();
        let mut current = inputs.clone();
        let mut nodes = Vec::new();
        for layer in &diagram.layers {
            let (l, m) = (layer.left.len(), self.dom(layer.node).len());
            let ins: Vec<usize> = current[l..l + m].to_vec();
            let outs: Vec<usize> = self
                .cod(layer.node)
                .into_iter()
                .map(|o| {
                    wires.push(o);
                    wires.len() - 1
                })
                .collect();
            current.splice(l..l + m, outs.iter().copied());
            nodes.push((layer.node, ins, outs));
        }
        Hypergraph {
            wires,
            nodes,
            inputs,
            outputs: current,
        }
    }

    pub fn show_wires(&self, wires: &[Obj]) -> String {
        if wires.is_empty() {
            return "1".to_string();
        }
        wires
            .iter()
            .map(|o| self.objects[*o as usize].as_str())
            .collect::<Vec<_>>()
            .join(" ⊗ ")
    }

    pub fn show_node(&self, node: Node) -> String {
        match node {
            Node::Box(g) => self.generators[g].name.clone(),
            Node::Braid {
                x,
                y,
                inverse: false,
            } => format!(
                "β[{},{}]",
                self.objects[x as usize], self.objects[y as usize]
            ),
            Node::Braid {
                x,
                y,
                inverse: true,
            } => format!(
                "β⁻¹[{},{}]",
                self.objects[x as usize], self.objects[y as usize]
            ),
        }
    }

    /// A diagram as text: layers separated by `;`.
    pub fn show(&self, diagram: &Diagram) -> String {
        if diagram.layers.is_empty() {
            return format!("id[{}]", self.show_wires(&diagram.dom));
        }
        diagram
            .layers
            .iter()
            .map(|layer| {
                let mut parts: Vec<String> = layer
                    .left
                    .iter()
                    .map(|o| self.objects[*o as usize].clone())
                    .collect();
                parts.push(self.show_node(layer.node));
                parts.extend(
                    layer
                        .right
                        .iter()
                        .map(|o| self.objects[*o as usize].clone()),
                );
                parts.join(" ⊗ ")
            })
            .collect::<Vec<_>>()
            .join(" ; ")
    }

    /// The crossing of the wire `x` leftwards over the wires `over`:
    /// `over ⊗ x → x ⊗ over`, one crossing per wire.
    fn cross_left(&self, over: &[Obj], x: Obj, inverse: bool) -> Diagram {
        let mut layers = Vec::new();
        for j in (0..over.len()).rev() {
            layers.push(Layer {
                left: over[..j].to_vec(),
                node: Node::Braid {
                    x: over[j],
                    y: x,
                    inverse,
                },
                right: over[j + 1..].to_vec(),
            });
        }
        Diagram {
            dom: over.iter().copied().chain([x]).collect(),
            layers,
        }
    }

    /// The crossing of the wire `x` rightwards: `x ⊗ over → over ⊗ x`.
    fn cross_right(&self, x: Obj, over: &[Obj], inverse: bool) -> Diagram {
        let mut layers = Vec::new();
        for j in 0..over.len() {
            layers.push(Layer {
                left: over[..j].to_vec(),
                node: Node::Braid {
                    x,
                    y: over[j],
                    inverse,
                },
                right: over[j + 1..].to_vec(),
            });
        }
        Diagram {
            dom: [x].into_iter().chain(over.iter().copied()).collect(),
            layers,
        }
    }

    /// The laws of the braiding as rules, instantiated on this signature: the braiding
    /// and its inverse cancel, and every generator and every crossing slides through a
    /// crossing (naturality; for a crossing this is the Yang–Baxter equation).
    pub fn braid_rules(&self) -> Vec<Rule> {
        let mut out = Vec::new();
        if !self.braided {
            return out;
        }
        let objects = 0..self.objects.len() as Obj;
        for x in objects.clone() {
            for y in objects.clone() {
                let (xn, yn) = (&self.objects[x as usize], &self.objects[y as usize]);
                for inverse in [false, true] {
                    // β then the inverse of β, and the inverse first.
                    let first = self.node(Node::Braid { x, y, inverse });
                    let second = self.node(Node::Braid {
                        x: y,
                        y: x,
                        inverse: !inverse,
                    });
                    out.push(Rule {
                        name: format!("braid_cancel{}[{xn},{yn}]", if inverse { "'" } else { "" }),
                        lhs: self.compose(&first, &second).expect("composable"),
                        rhs: self.identity(&[x, y]),
                        origin: Origin::BraidCancel { x, y, inverse },
                    });
                }
            }
        }
        let mut nodes: Vec<Node> = (0..self.generators.len()).map(Node::Box).collect();
        for x in objects.clone() {
            for y in objects.clone() {
                nodes.extend([false, true].map(|inverse| Node::Braid { x, y, inverse }));
            }
        }
        for node in nodes {
            let (dom, cod) = (self.dom(node), self.cod(node));
            let body = self.node(node);
            for x in objects.clone() {
                let xn = &self.objects[x as usize];
                for inverse in [false, true] {
                    let tick = if inverse { "'" } else { "" };
                    // The strand starts on the right and passes to the left.
                    let lhs = self
                        .compose(
                            &self.whisker(&[], &body, &[x]),
                            &self.cross_left(&cod, x, inverse),
                        )
                        .expect("composable");
                    let rhs = self
                        .compose(
                            &self.cross_left(&dom, x, inverse),
                            &self.whisker(&[x], &body, &[]),
                        )
                        .expect("composable");
                    out.push(Rule {
                        name: format!("slide_left{tick}[{},{xn}]", self.show_node(node)),
                        lhs,
                        rhs,
                        origin: Origin::Naturality {
                            node,
                            strand: x,
                            from_right: true,
                            inverse,
                        },
                    });
                    // The strand starts on the left and passes to the right.
                    let lhs = self
                        .compose(
                            &self.whisker(&[x], &body, &[]),
                            &self.cross_right(x, &cod, inverse),
                        )
                        .expect("composable");
                    let rhs = self
                        .compose(
                            &self.cross_right(x, &dom, inverse),
                            &self.whisker(&[], &body, &[x]),
                        )
                        .expect("composable");
                    out.push(Rule {
                        name: format!("slide_right{tick}[{},{xn}]", self.show_node(node)),
                        lhs,
                        rhs,
                        origin: Origin::Naturality {
                            node,
                            strand: x,
                            from_right: false,
                            inverse,
                        },
                    });
                }
            }
        }
        out
    }
}

/// Where a rule comes from; this decides how its Lean counterpart is justified.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Origin {
    /// An axiom of the theory: a hypothesis of the exported theorem.
    Axiom,
    /// `β ≫ β⁻¹ = 1`.
    BraidCancel { x: Obj, y: Obj, inverse: bool },
    /// Naturality of the braiding in the node, for a strand crossing from one side.
    Naturality {
        node: Node,
        strand: Obj,
        from_right: bool,
        inverse: bool,
    },
}

/// An equation between diagrams with the same boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rule {
    pub name: String,
    pub lhs: Diagram,
    pub rhs: Diagram,
    pub origin: Origin,
}

impl Rule {
    pub fn axiom(
        signature: &Signature,
        name: &str,
        lhs: Diagram,
        rhs: Diagram,
    ) -> Result<Self, String> {
        signature.check(&lhs)?;
        signature.check(&rhs)?;
        if lhs.dom != rhs.dom || signature.codomain(&lhs) != signature.codomain(&rhs) {
            return Err(format!(
                "the two sides of `{name}` have different boundaries"
            ));
        }
        Ok(Self {
            name: name.to_string(),
            lhs,
            rhs,
            origin: Origin::Axiom,
        })
    }
}

/// One permitted change of a diagram.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Step {
    /// Swap the layers `at` and `at + 1`, whose nodes share no wire.
    Exchange { at: usize },
    /// Replace the occurrence of a side of `rule` that starts at layer `at`, with
    /// `left` wires to its left, by the other side. `reversed` reads the rule from
    /// right to left.
    Rule {
        rule: usize,
        reversed: bool,
        at: usize,
        left: usize,
    },
}

impl Step {
    /// The step that undoes this one.
    pub fn inverse(self) -> Self {
        match self {
            Step::Exchange { at } => Step::Exchange { at },
            Step::Rule {
                rule,
                reversed,
                at,
                left,
            } => Step::Rule {
                rule,
                reversed: !reversed,
                at,
                left,
            },
        }
    }
}

/// What a step did, in the terms the Lean export needs: the layers `at..at + before`
/// of the old diagram, all between `left` wires on the left and `right` on the right,
/// became `after` layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Focus {
    pub at: usize,
    pub before: usize,
    pub after: usize,
    pub left: Vec<Obj>,
    pub right: Vec<Obj>,
}

/// Apply a step, or say why it does not apply.
pub fn apply(
    signature: &Signature,
    rules: &[Rule],
    diagram: &Diagram,
    step: Step,
) -> Result<(Diagram, Focus), String> {
    match step {
        Step::Exchange { at } => {
            let (Some(first), Some(second)) = (diagram.layers.get(at), diagram.layers.get(at + 1))
            else {
                return Err(format!(
                    "there are no layers {at} and {} to exchange",
                    at + 1
                ));
            };
            let (f_dom, f_cod) = (signature.dom(first.node), signature.cod(first.node));
            let (g_dom, g_cod) = (signature.dom(second.node), signature.cod(second.node));
            let (new_first, new_second, left, right);
            if second.left.len() >= first.left.len() + f_cod.len() {
                // The second node lies to the right of the first.
                let mid = &second.left[first.left.len() + f_cod.len()..];
                new_first = Layer {
                    left: first
                        .left
                        .iter()
                        .chain(&f_dom)
                        .chain(mid)
                        .copied()
                        .collect(),
                    node: second.node,
                    right: second.right.clone(),
                };
                new_second = Layer {
                    left: first.left.clone(),
                    node: first.node,
                    right: mid
                        .iter()
                        .chain(&g_cod)
                        .chain(&second.right)
                        .copied()
                        .collect(),
                };
                left = first.left.clone();
                right = second.right.clone();
            } else if second.left.len() + g_dom.len() <= first.left.len() {
                // The second node lies to the left of the first.
                let mid = &first.left[second.left.len() + g_dom.len()..];
                new_first = Layer {
                    left: second.left.clone(),
                    node: second.node,
                    right: mid
                        .iter()
                        .chain(&f_dom)
                        .chain(&first.right)
                        .copied()
                        .collect(),
                };
                new_second = Layer {
                    left: second
                        .left
                        .iter()
                        .chain(&g_cod)
                        .chain(mid)
                        .copied()
                        .collect(),
                    node: first.node,
                    right: first.right.clone(),
                };
                left = second.left.clone();
                right = first.right.clone();
            } else {
                return Err(format!(
                    "the nodes of layers {at} and {} share a wire",
                    at + 1
                ));
            }
            let mut layers = diagram.layers.clone();
            layers[at] = new_first;
            layers[at + 1] = new_second;
            Ok((
                Diagram {
                    dom: diagram.dom.clone(),
                    layers,
                },
                Focus {
                    at,
                    before: 2,
                    after: 2,
                    left,
                    right,
                },
            ))
        }
        Step::Rule {
            rule,
            reversed,
            at,
            left,
        } => {
            let rule = rules
                .get(rule)
                .ok_or_else(|| format!("there is no rule {rule}"))?;
            let boundaries = signature.boundaries(diagram);
            let wires = boundaries
                .get(at)
                .ok_or_else(|| format!("there is no layer boundary {at}"))?;
            apply_rule_with_wires(signature, rule, reversed, diagram, at, left, wires)
        }
    }
}

/// Check whether `source` whiskered by `(context_left, context_right)` matches
/// `diagram.layers[at..at + source.layers.len()]` without allocating a whiskered `Diagram`.
fn matches_whiskered(
    diagram: &Diagram,
    at: usize,
    context_left: &[Obj],
    source: &Diagram,
    context_right: &[Obj],
) -> bool {
    let count = source.layers.len();
    if diagram.layers.len() < at + count {
        return false;
    }
    let cl = context_left.len();
    let cr = context_right.len();
    for (dl, sl) in diagram.layers[at..at + count].iter().zip(&source.layers) {
        if dl.node != sl.node
            || dl.left.len() != cl + sl.left.len()
            || dl.right.len() != sl.right.len() + cr
        {
            return false;
        }
        if dl.left[..cl] != *context_left
            || dl.left[cl..] != sl.left[..]
            || dl.right[..sl.right.len()] != sl.right[..]
            || dl.right[sl.right.len()..] != *context_right
        {
            return false;
        }
    }
    true
}

fn apply_rule_with_wires(
    signature: &Signature,
    rule: &Rule,
    reversed: bool,
    diagram: &Diagram,
    at: usize,
    left: usize,
    wires: &[Obj],
) -> Result<(Diagram, Focus), String> {
    let (source, target) = if reversed {
        (&rule.rhs, &rule.lhs)
    } else {
        (&rule.lhs, &rule.rhs)
    };
    let width = source.dom.len();
    if left + width > wires.len() || wires[left..left + width] != source.dom[..] {
        return Err(format!(
            "`{}` does not occur at layer {at} after {left} wires",
            rule.name
        ));
    }
    let context_left = &wires[..left];
    let context_right = &wires[left + width..];
    if !matches_whiskered(diagram, at, context_left, source, context_right) {
        return Err(format!(
            "`{}` does not occur at layer {at} after {left} wires",
            rule.name
        ));
    }
    let count = source.layers.len();
    let context_left_vec = context_left.to_vec();
    let context_right_vec = context_right.to_vec();
    let replacement = signature.whisker(&context_left_vec, target, &context_right_vec);
    let mut layers = Vec::with_capacity(diagram.layers.len() - count + replacement.layers.len());
    layers.extend_from_slice(&diagram.layers[..at]);
    layers.extend(replacement.layers);
    layers.extend_from_slice(&diagram.layers[at + count..]);
    Ok((
        Diagram {
            dom: diagram.dom.clone(),
            layers,
        },
        Focus {
            at,
            before: count,
            after: target.layers.len(),
            left: context_left_vec,
            right: context_right_vec,
        },
    ))
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Proof {
    pub start: Diagram,
    pub steps: Vec<Step>,
}

impl Proof {
    /// Re-execute the proof. Returns every diagram of the chain, the start included,
    /// and what each step did.
    pub fn replay(
        &self,
        signature: &Signature,
        rules: &[Rule],
    ) -> Result<(Vec<Diagram>, Vec<Focus>), String> {
        signature.check(&self.start)?;
        let mut chain = vec![self.start.clone()];
        let mut foci = Vec::with_capacity(self.steps.len());
        for (i, step) in self.steps.iter().enumerate() {
            let (next, focus) = apply(signature, rules, chain.last().expect("nonempty"), *step)
                .map_err(|e| format!("step {i}: {e}"))?;
            signature
                .check(&next)
                .map_err(|e| format!("step {i} produced an ill-formed diagram: {e}"))?;
            chain.push(next);
            foci.push(focus);
        }
        Ok((chain, foci))
    }

    /// Whether the proof is valid and ends at `goal`.
    pub fn proves(
        &self,
        signature: &Signature,
        rules: &[Rule],
        goal: &Diagram,
    ) -> Result<(), String> {
        let (chain, _) = self.replay(signature, rules)?;
        if chain.last() == Some(goal) {
            Ok(())
        } else {
            Err("the proof does not end at the goal".to_string())
        }
    }
}

/// Bounds of [`search`].
#[derive(Debug, Clone, Copy)]
pub struct SearchLimits {
    /// Diagrams examined, both directions together.
    pub max_states: usize,
    /// Layers a diagram may have beyond the larger of the two ends.
    pub slack: usize,
    /// Whether a rule may be applied towards a side that has no layers, i.e. whether
    /// material may be created out of plain wires.
    pub insertions: bool,
}

impl Default for SearchLimits {
    fn default() -> Self {
        Self {
            max_states: 200_000,
            slack: 4,
            insertions: false,
        }
    }
}

/// Why no proof came out of [`search`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SearchFailure {
    /// Every diagram reachable within the bounds was examined: there is no proof
    /// within them (there may be one outside).
    Exhausted { states: usize },
    /// The state budget ran out.
    Budget { states: usize },
    /// The two sides do not have the same boundary.
    Boundary,
    /// A chain was reconstructed but did not replay to the goal; it is discarded
    /// (fail closed) rather than returned unchecked.
    Unverified { error: String },
}

fn neighbours(
    signature: &Signature,
    rules: &[Rule],
    allowed: &[usize],
    diagram: &Diagram,
    limits: SearchLimits,
    max_layers: usize,
) -> Vec<(Step, Diagram)> {
    let mut out = Vec::new();
    for at in 0..diagram.layers.len().saturating_sub(1) {
        if let Ok((next, _)) = apply(signature, rules, diagram, Step::Exchange { at }) {
            out.push((Step::Exchange { at }, next));
        }
    }
    let boundaries = signature.boundaries(diagram);
    for &rule in allowed {
        for reversed in [false, true] {
            let (source, target) = if reversed {
                (&rules[rule].rhs, &rules[rule].lhs)
            } else {
                (&rules[rule].lhs, &rules[rule].rhs)
            };
            if source.layers.is_empty() && !limits.insertions {
                continue;
            }
            if diagram.layers.len() + target.layers.len() > max_layers + source.layers.len() {
                continue;
            }
            for (at, wires) in boundaries.iter().enumerate() {
                if at + source.layers.len() > diagram.layers.len() {
                    break;
                }
                // The first node of the source fixes where it can sit.
                let lefts: Vec<usize> = match source.layers.first() {
                    Some(first) => {
                        let layer = &diagram.layers[at];
                        if layer.node != first.node || layer.left.len() < first.left.len() {
                            continue;
                        }
                        vec![layer.left.len() - first.left.len()]
                    }
                    None => (0..=wires.len().saturating_sub(source.dom.len())).collect(),
                };
                for left in lefts {
                    let step = Step::Rule {
                        rule,
                        reversed,
                        at,
                        left,
                    };
                    if let Ok((next, _)) = apply_rule_with_wires(
                        signature,
                        &rules[rule],
                        reversed,
                        diagram,
                        at,
                        left,
                        wires,
                    ) {
                        out.push((step, next));
                    }
                }
            }
        }
    }
    out
}

/// Search for a proof of `lhs = rhs` using exchanges and the rules listed in `allowed`
/// (indices into `rules`; all of them if `None`), from both ends at once.
pub fn search(
    signature: &Signature,
    rules: &[Rule],
    allowed: Option<&[usize]>,
    lhs: &Diagram,
    rhs: &Diagram,
    limits: SearchLimits,
) -> Result<Proof, SearchFailure> {
    if lhs.dom != rhs.dom || signature.codomain(lhs) != signature.codomain(rhs) {
        return Err(SearchFailure::Boundary);
    }
    let everything: Vec<usize> = (0..rules.len()).collect();
    let allowed = allowed.unwrap_or(&everything);
    let max_layers = lhs.layers.len().max(rhs.layers.len()) + limits.slack;
    // For every diagram seen from one end: the step that led to it and where from.
    type Seen = HashMap<Diagram, Option<(Step, Diagram)>>;
    let mut seen: [Seen; 2] = [
        HashMap::from([(lhs.clone(), None)]),
        HashMap::from([(rhs.clone(), None)]),
    ];
    let mut queues = [VecDeque::from([lhs.clone()]), VecDeque::from([rhs.clone()])];
    let path = |seen: &Seen, mut at: Diagram| -> Vec<Step> {
        let mut steps = Vec::new();
        while let Some(Some((step, parent))) = seen.get(&at) {
            steps.push(*step);
            at = parent.clone();
        }
        steps.reverse();
        steps
    };
    let finish = |seen: &[Seen; 2], meet: &Diagram| -> Proof {
        let mut steps = path(&seen[0], meet.clone());
        // The steps from the right end lead to the meeting point; undo them in reverse.
        steps.extend(
            path(&seen[1], meet.clone())
                .into_iter()
                .rev()
                .map(Step::inverse),
        );
        Proof {
            start: lhs.clone(),
            steps,
        }
    };
    if limits.max_states == 0 || (limits.max_states == 1 && lhs != rhs) {
        return Err(SearchFailure::Budget {
            states: limits.max_states,
        });
    }
    if lhs == rhs {
        return Ok(finish(&seen, lhs));
    }
    let mut states = 2;
    loop {
        // Expand the smaller frontier.
        let side = match (queues[0].is_empty(), queues[1].is_empty()) {
            (true, true) => return Err(SearchFailure::Exhausted { states }),
            (true, false) => 1,
            (false, true) => 0,
            (false, false) => usize::from(queues[1].len() < queues[0].len()),
        };
        let current = queues[side].pop_front().expect("nonempty");
        for (step, next) in neighbours(signature, rules, allowed, &current, limits, max_layers) {
            if seen[side].contains_key(&next) {
                continue;
            }
            let meets = seen[1 - side].contains_key(&next);
            if !meets && states >= limits.max_states {
                return Err(SearchFailure::Budget { states });
            }
            seen[side].insert(next.clone(), Some((step, current.clone())));
            if meets {
                return Ok(finish(&seen, &next));
            }
            states += 1;
            queues[side].push_back(next);
        }
    }
}

fn binary_proof(
    sig: &Signature,
    rules: &[Rule],
    allowed: Option<&[usize]>,
    [start, goal]: [&Diagram; 2],
    limits: SearchLimits,
) -> Option<Proof> {
    let node = start.layers.first()?.node;
    let Node::Box(g) = node else { return None };
    let op = sig.generators.get(g)?;
    if op.dom.len() != 2
        || op.cod.len() != 1
        || start.dom != goal.dom
        || start.layers.len() != goal.layers.len()
        || start
            .layers
            .iter()
            .chain(&goal.layers)
            .any(|l| l.node != node)
    {
        return None;
    }
    let associativity = || {
        let product = sig.node(node);
        let left = sig
            .compose(&sig.whisker(&[], &product, &op.cod), &product)
            .ok()?;
        let right = sig
            .compose(&sig.whisker(&op.cod, &product, &[]), &product)
            .ok()?;
        rules.iter().enumerate().find_map(|(id, rule)| {
            if allowed.is_some_and(|ids| !ids.contains(&id)) {
                return None;
            }
            if rule.lhs == left && rule.rhs == right {
                Some((id, false))
            } else if rule.lhs == right && rule.rhs == left {
                Some((id, true))
            } else {
                None
            }
        })
    };
    let gaps = |d: &Diagram| {
        let mut remaining: Vec<_> = (1..d.dom.len()).collect();
        d.layers
            .iter()
            .map(|layer| {
                let i = layer.left.len();
                (i < remaining.len()).then(|| remaining.remove(i))
            })
            .collect::<Option<Vec<_>>>()
    };
    let mut order = gaps(start)?;
    let mut positions: Vec<_> = start.layers.iter().map(|l| l.left.len()).collect();
    let mut steps = Vec::new();
    let mut assoc = None;
    for (dest, gap) in gaps(goal)?.into_iter().enumerate() {
        let src = dest + order[dest..].iter().position(|&x| x == gap)?;
        for at in (dest..src).rev() {
            if steps.len() + 1 >= limits.max_states {
                return None;
            }
            let (a, b) = (positions[at], positions[at + 1]);
            if a == b || a == b + 1 {
                let (rule, flipped) = match assoc {
                    Some(pair) => pair,
                    None => *assoc.insert(associativity()?),
                };
                steps.push(Step::Rule {
                    rule,
                    reversed: (a > b) ^ flipped,
                    at,
                    left: b,
                });
            } else {
                steps.push(Step::Exchange { at });
            }
            let left_first = order[at] < order[at + 1];
            positions[at] = b + usize::from(left_first);
            positions[at + 1] = a - usize::from(!left_first);
            order.swap(at, at + 1);
        }
    }
    let proof = Proof {
        start: start.clone(),
        steps,
    };
    proof.proves(sig, rules, goal).ok()?;
    Some(proof)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Guidance {
    Atg,
    Position,
    Diameter,
}

impl Guidance {
    fn choose(sig: &Signature, ends: [&Diagram; 2]) -> Self {
        let both_sides = ends.iter().any(|d| {
            d.layers.iter().any(|l| !l.left.is_empty())
                && d.layers.iter().any(|l| !l.right.is_empty())
        });
        if !both_sides {
            return Self::Position;
        }
        let [a, b] = ends.map(|d| Self::Atg.profile(sig, d));
        if a.iter().zip(b).any(|(&x, y)| (x == 6) != (y == 6)) {
            Self::Atg
        } else {
            Self::Diameter
        }
    }

    fn profile(self, sig: &Signature, diagram: &Diagram) -> Vec<u8> {
        let half_perimeter = match self {
            Self::Atg => [0, 3, 4, 6],
            Self::Diameter => [0, 3, 4, 5],
            Self::Position => return Vec::new(),
        };
        let mut live: Vec<_> = (0..diagram.dom.len()).collect();
        let mut visits = vec![0u8; live.len()];
        for layer in &diagram.layers {
            let left = layer.left.len();
            let right = live.len() - layer.right.len();
            for &wire in &live[..left] {
                visits[wire] |= 1;
            }
            for &wire in &live[right..] {
                visits[wire] |= 2;
            }
            let outputs = match layer.node {
                Node::Box(g) => sig.generators[g].cod.len(),
                Node::Braid { .. } => 2,
            };
            let first = visits.len();
            visits.resize(first + outputs, 0);
            live.splice(left..right, first..visits.len());
        }
        for mask in &mut visits {
            *mask = half_perimeter[*mask as usize];
        }
        visits
    }

    fn distance(self, sig: &Signature, d: &Diagram, goal: &Diagram, target: &[u8]) -> usize {
        if matches!(self, Self::Position) {
            return d.layers.len().abs_diff(goal.layers.len())
                + d.layers
                    .iter()
                    .zip(&goal.layers)
                    .map(|(a, b)| {
                        a.left.len().abs_diff(b.left.len())
                            + a.right.len().abs_diff(b.right.len())
                            + usize::from(a.node != b.node)
                    })
                    .sum::<usize>();
        }
        let structural = d.layers.len().abs_diff(goal.layers.len())
            + d.layers
                .iter()
                .zip(&goal.layers)
                .filter(|(a, b)| a != b)
                .count();
        let weights = self.profile(sig, d);
        let geometry: usize = weights
            .iter()
            .zip(target)
            .map(|(a, b)| a.abs_diff(*b) as usize)
            .sum();
        structural + geometry + weights.len().abs_diff(target.len()) * 6
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strategy {
    BinaryMerges,
    EGraph(Guidance),
}

impl std::fmt::Display for Strategy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::BinaryMerges => "direct binary merges",
            Self::EGraph(Guidance::Position) => "e-graph with layer displacement",
            Self::EGraph(Guidance::Diameter) => "e-graph with strand diameter",
            Self::EGraph(Guidance::Atg) => "e-graph with ATG half-perimeter",
        })
    }
}

pub fn search_adaptive(
    signature: &Signature,
    rules: &[Rule],
    allowed: Option<&[usize]>,
    ends: [&Diagram; 2],
    limits: SearchLimits,
    force_egraph: bool,
) -> (Strategy, Result<Proof, SearchFailure>) {
    if !force_egraph
        && limits.max_states > 0
        && let Some(proof) = binary_proof(signature, rules, allowed, ends, limits)
    {
        return (Strategy::BinaryMerges, Ok(proof));
    }
    let guidance = Guidance::choose(signature, ends);
    let result = saturate(signature, rules, allowed, ends, limits, guidance);
    (Strategy::EGraph(guidance), result.map(|(proof, _)| proof))
}

egg::define_language! {
    enum Fragment {
        Frame(usize),
        "then" = Then([egg::Id; 2]),
        "between" = Between([egg::Id; 3]),
        Atom(usize),
    }
}

struct Congruence {
    graph: egg::EGraph<Fragment, ()>,
    leaves: Vec<Diagram>,
    atoms: HashMap<Diagram, usize>,
    reasons: Vec<Step>,
}

impl Congruence {
    fn new() -> Self {
        Self {
            graph: egg::EGraph::default()
                .with_explanations_enabled()
                .without_explanation_length_optimization(),
            leaves: Vec::new(),
            atoms: HashMap::new(),
            reasons: Vec::new(),
        }
    }

    fn intern(&mut self, d: Diagram) -> usize {
        let index = *self.atoms.entry(d.clone()).or_insert_with(|| {
            self.leaves.push(d);
            self.leaves.len() - 1
        });
        index
    }
    fn atom(&mut self, d: Diagram) -> egg::Id {
        let index = self.intern(d);
        self.graph.add_uncanonical(Fragment::Atom(index))
    }

    fn frame(&mut self, wires: &[Obj]) -> egg::Id {
        let i = self.intern(Diagram {
            dom: wires.to_vec(),
            layers: vec![],
        });
        self.graph.add_uncanonical(Fragment::Frame(i))
    }
    fn term(&mut self, sig: &Signature, dom: &[Obj], layers: &[Layer]) -> egg::Id {
        if layers.is_empty() {
            return self.atom(Diagram {
                dom: dom.to_vec(),
                layers: vec![],
            });
        }
        if let [layer] = layers {
            let atom = self.atom(Diagram {
                dom: sig.dom(layer.node),
                layers: vec![Layer {
                    left: vec![],
                    node: layer.node,
                    right: vec![],
                }],
            });
            if layer.left.is_empty() && layer.right.is_empty() {
                return atom;
            }
            let l = self.frame(&layer.left);
            let r = self.frame(&layer.right);
            return self.graph.add_uncanonical(Fragment::Between([l, atom, r]));
        }
        let mid = layers.len() / 2;
        let first = self.term(sig, dom, &layers[..mid]);
        let layer = &layers[mid];
        let wires: Vec<_> = layer
            .left
            .iter()
            .copied()
            .chain(sig.dom(layer.node))
            .chain(layer.right.iter().copied())
            .collect();
        let second = self.term(sig, &wires, &layers[mid..]);
        self.graph.add_uncanonical(Fragment::Then([first, second]))
    }

    fn expose(
        &mut self,
        sig: &Signature,
        d: &Diagram,
        root: egg::Id,
        focus: &Focus,
        len: usize,
    ) -> egg::Id {
        let at = focus.at;
        let end = at + len;
        let wires = sig.boundaries(d);
        let l = focus.left.len();
        let r = focus.right.len();
        let local: Vec<_> = d.layers[at..end]
            .iter()
            .map(|layer| Layer {
                node: layer.node,
                left: layer.left[l..].to_vec(),
                right: layer.right[..layer.right.len() - r].to_vec(),
            })
            .collect();
        let fragment = self.term(sig, &wires[at][l..wires[at].len() - r], &local);
        let mut context = fragment;
        if l + r > 0 {
            let left = self.frame(&focus.left);
            let right = self.frame(&focus.right);
            context = self
                .graph
                .add_uncanonical(Fragment::Between([left, fragment, right]));
        }
        if at > 0 {
            let prefix = self.term(sig, &d.dom, &d.layers[..at]);
            context = self
                .graph
                .add_uncanonical(Fragment::Then([prefix, context]));
        }
        if end < d.layers.len() {
            let suffix = self.term(sig, &wires[end], &d.layers[end..]);
            context = self
                .graph
                .add_uncanonical(Fragment::Then([context, suffix]));
        }
        self.graph.union_trusted(root, context, "context");
        fragment
    }

    fn merge(
        &mut self,
        sig: &Signature,
        ends: [(&Diagram, egg::Id); 2],
        step: Step,
        focus: &Focus,
    ) {
        let [(a, x), (b, y)] = ends;
        let from = self.expose(sig, a, x, focus, focus.before);
        let to = self.expose(sig, b, y, focus, focus.after);
        let local = match step {
            Step::Exchange { .. } => Step::Exchange { at: 0 },
            Step::Rule { rule, reversed, .. } => Step::Rule {
                rule,
                reversed,
                at: 0,
                left: 0,
            },
        };
        if self
            .graph
            .union_trusted(from, to, self.reasons.len().to_string())
        {
            self.reasons.push(local);
        }
        self.graph.rebuild();
    }

    fn collect(
        &self,
        term: &egg::FlatTerm<Fragment>,
        at: usize,
        left: usize,
        steps: &mut Vec<Step>,
    ) -> usize {
        if let Some(label) = term.forward_rule.or(term.backward_rule)
            && let Ok(index) = label.as_str().parse::<usize>()
        {
            let step = match self.reasons[index] {
                Step::Exchange { .. } => Step::Exchange { at },
                Step::Rule { rule, reversed, .. } => Step::Rule {
                    rule,
                    reversed,
                    at,
                    left,
                },
            };
            steps.push(if term.backward_rule.is_some() {
                step.inverse()
            } else {
                step
            });
        }
        match term.node {
            Fragment::Frame(_) => 0,
            Fragment::Atom(i) => self.leaves[i].layers.len(),
            Fragment::Then(_) => {
                let n = self.collect(&term.children[0], at, left, steps);
                n + self.collect(&term.children[1], at + n, left, steps)
            }
            Fragment::Between(_) => {
                let Fragment::Frame(i) = term.children[0].node else {
                    unreachable!()
                };
                self.collect(
                    &term.children[1],
                    at,
                    left + self.leaves[i].dom.len(),
                    steps,
                )
            }
        }
    }

    fn explain(&mut self, a: egg::Id, b: egg::Id) -> Vec<Step> {
        let mut explanation = self.graph.explain_id_equivalence(a, b);
        let mut steps = Vec::new();
        for term in explanation.make_flat_explanation() {
            self.collect(term, 0, 0, &mut steps);
        }
        steps
    }
}

pub fn search_egraph(
    signature: &Signature,
    rules: &[Rule],
    allowed: Option<&[usize]>,
    lhs: &Diagram,
    rhs: &Diagram,
    limits: SearchLimits,
) -> Result<Proof, SearchFailure> {
    search_adaptive(signature, rules, allowed, [lhs, rhs], limits, true).1
}

fn saturate(
    signature: &Signature,
    rules: &[Rule],
    allowed: Option<&[usize]>,
    ends: [&Diagram; 2],
    limits: SearchLimits,
    guidance: Guidance,
) -> Result<(Proof, usize), SearchFailure> {
    let [lhs, rhs] = ends;
    if lhs.dom != rhs.dom || signature.codomain(lhs) != signature.codomain(rhs) {
        return Err(SearchFailure::Boundary);
    }
    if limits.max_states == 0 || (limits.max_states == 1 && lhs != rhs) {
        return Err(SearchFailure::Budget {
            states: limits.max_states,
        });
    }
    if lhs == rhs {
        return Ok((
            Proof {
                start: lhs.clone(),
                steps: Vec::new(),
            },
            1,
        ));
    }
    let everything: Vec<usize> = (0..rules.len()).collect();
    let allowed = allowed.unwrap_or(&everything);
    let max_layers = lhs.layers.len().max(rhs.layers.len()) + limits.slack;

    let mut classes = Congruence::new();
    let mut roots: Vec<_> = ends
        .iter()
        .map(|d| classes.term(signature, &d.dom, &d.layers))
        .collect();
    let mut diagrams: Vec<Diagram> = vec![lhs.clone(), rhs.clone()];
    let mut id_of: HashMap<Diagram, usize> =
        HashMap::from([(lhs.clone(), 0usize), (rhs.clone(), 1usize)]);
    let mut profiles = None;
    let mut shallow = VecDeque::from([(0, 1), (1, 0)]);
    let mut ranked = BinaryHeap::new();
    while let Some((u, goal)) = shallow
        .pop_front()
        .or_else(|| ranked.pop().map(|Reverse((_, id, goal))| (id, goal)))
    {
        for (step, next) in neighbours(signature, rules, allowed, &diagrams[u], limits, max_layers)
        {
            let v = if let Some(&existing) = id_of.get(&next) {
                existing
            } else {
                if diagrams.len() >= limits.max_states {
                    return Err(SearchFailure::Budget {
                        states: diagrams.len(),
                    });
                }
                let id = diagrams.len();
                diagrams.push(next.clone());
                id_of.insert(next, id);
                roots.push(classes.term(signature, &diagrams[id].dom, &diagrams[id].layers));
                if u < 2 {
                    shallow.push_back((id, goal));
                } else {
                    let targets = profiles
                        .get_or_insert_with(|| ends.map(|d| guidance.profile(signature, d)));
                    let score =
                        guidance.distance(signature, &diagrams[id], ends[goal], &targets[goal]);
                    ranked.push(Reverse((score, id, goal)));
                }
                id
            };
            let (_, focus) = apply(signature, rules, &diagrams[u], step)
                .map_err(|error| SearchFailure::Unverified { error })?;
            classes.merge(
                signature,
                [(&diagrams[u], roots[u]), (&diagrams[v], roots[v])],
                step,
                &focus,
            );
            if classes.graph.find(roots[0]) == classes.graph.find(roots[1]) {
                let proof = Proof {
                    start: lhs.clone(),
                    steps: classes.explain(roots[0], roots[1]),
                };
                proof
                    .proves(signature, rules, rhs)
                    .map_err(|error| SearchFailure::Unverified { error })?;
                return Ok((proof, diagrams.len()));
            }
        }
    }
    Err(SearchFailure::Exhausted {
        states: diagrams.len(),
    })
}

// ---------------------------------------------------------------------------------------
// Instance mode
// ---------------------------------------------------------------------------------------

/// A morphism between tensor products of direct sums of simple objects: its components,
/// keyed by the summand chosen on every wire of the domain and of the codomain.
pub type Value = BTreeMap<(Vec<usize>, Vec<usize>), Morphism>;

/// An interpretation of a signature in a fusion category: every object is a direct sum
/// of simple objects, every generator a morphism given by its components.
#[derive(Debug, Clone)]
pub struct Instance {
    pub name: String,
    pub data: FusionData,
    /// For every object of the signature: its simple summands.
    pub objects: Vec<Vec<Simple>>,
    /// For every generator: its nonzero components.
    pub boxes: Vec<Value>,
}

fn choices(sizes: &[usize]) -> Vec<Vec<usize>> {
    sizes.iter().fold(vec![Vec::new()], |acc, size| {
        acc.iter()
            .flat_map(|prefix| (0..*size).map(move |i| prefix.iter().copied().chain([i]).collect()))
            .collect()
    })
}

impl Instance {
    fn simples(&self, wires: &[Obj], choice: &[usize]) -> Vec<Simple> {
        wires
            .iter()
            .zip(choice)
            .map(|(o, i)| self.objects[*o as usize][*i])
            .collect()
    }

    fn sizes(&self, wires: &[Obj]) -> Vec<usize> {
        wires
            .iter()
            .map(|o| self.objects[*o as usize].len())
            .collect()
    }

    fn add(&self, into: &mut Value, key: (Vec<usize>, Vec<usize>), morphism: Morphism) {
        if morphism.blocks.is_empty() {
            return;
        }
        match into.remove(&key) {
            None => {
                into.insert(key, morphism);
            }
            Some(mut old) => {
                let zero = Cyclotomic::zero(self.data.n);
                for (charge, block) in morphism.blocks {
                    match old.blocks.get_mut(&charge) {
                        None => {
                            old.blocks.insert(charge, block);
                        }
                        Some(known) => {
                            for (row, add) in known.iter_mut().zip(&block) {
                                for (x, y) in row.iter_mut().zip(add) {
                                    *x = &*x + y;
                                }
                            }
                            if known.iter().flatten().all(|x| *x == zero) {
                                old.blocks.remove(&charge);
                            }
                        }
                    }
                }
                if !old.blocks.is_empty() {
                    into.insert(key, old);
                }
            }
        }
    }

    fn node_value(&self, signature: &Signature, node: Node) -> Result<Value, FusionError> {
        match node {
            Node::Box(g) => Ok(self.boxes[g].clone()),
            Node::Braid { x, y, inverse } => {
                let mut out = Value::new();
                for i in 0..self.objects[x as usize].len() {
                    for j in 0..self.objects[y as usize].len() {
                        let (a, b) = (self.objects[x as usize][i], self.objects[y as usize][j]);
                        let _ = signature;
                        self.add(
                            &mut out,
                            (vec![i, j], vec![j, i]),
                            self.data.braid(a, b, inverse)?,
                        );
                    }
                }
                Ok(out)
            }
        }
    }

    /// The exact value of a diagram.
    pub fn evaluate(&self, signature: &Signature, diagram: &Diagram) -> Result<Value, FusionError> {
        let mut value = Value::new();
        for choice in choices(&self.sizes(&diagram.dom)) {
            let identity = self.data.identity(&self.simples(&diagram.dom, &choice));
            value.insert((choice.clone(), choice), identity);
        }
        for layer in &diagram.layers {
            let node = self.node_value(signature, layer.node)?;
            let mut next = Value::new();
            let (l, m) = (layer.left.len(), signature.dom(layer.node).len());
            for ((from, middle), first) in &value {
                for ((node_from, node_to), component) in &node {
                    if middle[l..l + m] != node_from[..] {
                        continue;
                    }
                    let left = self.simples(&layer.left, &middle[..l]);
                    let right = self.simples(&layer.right, &middle[l + m..]);
                    let placed = self.data.whisker(&left, component, &right)?;
                    let to: Vec<usize> = middle[..l]
                        .iter()
                        .chain(node_to)
                        .chain(&middle[l + m..])
                        .copied()
                        .collect();
                    self.add(
                        &mut next,
                        (from.clone(), to),
                        self.data.compose(first, &placed)?,
                    );
                }
            }
            value = next;
        }
        Ok(value)
    }

    /// The rules that do not hold in this interpretation.
    pub fn violated(
        &self,
        signature: &Signature,
        rules: &[Rule],
    ) -> Result<Vec<String>, FusionError> {
        let mut out = Vec::new();
        for rule in rules {
            if self.evaluate(signature, &rule.lhs)? != self.evaluate(signature, &rule.rhs)? {
                out.push(rule.name.clone());
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------------------
// Text
// ---------------------------------------------------------------------------------------

/// A statement to prove.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Theorem {
    pub name: String,
    pub lhs: Diagram,
    pub rhs: Diagram,
    /// Rules the search is restricted to (`by r1, r2`); all rules if empty.
    pub using: Vec<String>,
}

/// A theory read from text: signature, axioms, statements and interpretations.
#[derive(Debug, Clone, Default)]
pub struct Theory {
    pub name: String,
    pub signature: Signature,
    /// The axioms, followed by the laws of the braiding if the signature is braided.
    pub rules: Vec<Rule>,
    pub theorems: Vec<Theorem>,
    pub instances: Vec<Instance>,
}

struct TermParser<'a> {
    signature: &'a Signature,
    tokens: Vec<String>,
    at: usize,
}

fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut word = String::new();
    for ch in text.chars() {
        if ch.is_whitespace() || "();*⊗,[]".contains(ch) {
            if !word.is_empty() {
                out.push(std::mem::take(&mut word));
            }
            if !ch.is_whitespace() {
                out.push(if ch == '⊗' {
                    "*".to_string()
                } else {
                    ch.to_string()
                });
            }
        } else {
            word.push(ch);
        }
    }
    if !word.is_empty() {
        out.push(word);
    }
    out
}

impl TermParser<'_> {
    fn peek(&self) -> Option<&str> {
        self.tokens.get(self.at).map(String::as_str)
    }

    fn expect(&mut self, token: &str) -> Result<(), String> {
        if self.peek() == Some(token) {
            self.at += 1;
            Ok(())
        } else {
            Err(format!(
                "expected `{token}`, found `{}`",
                self.peek().unwrap_or("end of line")
            ))
        }
    }

    fn sequence(&mut self) -> Result<Diagram, String> {
        let mut out = self.product()?;
        while self.peek() == Some(";") {
            self.at += 1;
            let next = self.product()?;
            out = self.signature.compose(&out, &next)?;
        }
        Ok(out)
    }

    fn product(&mut self) -> Result<Diagram, String> {
        let mut out = self.atom()?;
        while self.peek() == Some("*") {
            self.at += 1;
            let next = self.atom()?;
            out = self.signature.tensor(&out, &next);
        }
        Ok(out)
    }

    fn object(&mut self) -> Result<Obj, String> {
        let token = self.peek().ok_or("expected an object")?.to_string();
        self.at += 1;
        self.signature
            .object(&token)
            .ok_or_else(|| format!("`{token}` is not an object"))
    }

    fn atom(&mut self) -> Result<Diagram, String> {
        let token = self.peek().ok_or("expected a diagram")?.to_string();
        self.at += 1;
        match token.as_str() {
            "(" => {
                let inner = self.sequence()?;
                self.expect(")")?;
                Ok(inner)
            }
            "1" => Ok(self.signature.identity(&[])),
            "braid" | "unbraid" => {
                if !self.signature.braided {
                    return Err("crossings need a `braided` theory".to_string());
                }
                self.expect("[")?;
                let x = self.object()?;
                self.expect(",")?;
                let y = self.object()?;
                self.expect("]")?;
                Ok(self.signature.node(Node::Braid {
                    x,
                    y,
                    inverse: token == "unbraid",
                }))
            }
            name => {
                if let Some(o) = self.signature.object(name) {
                    Ok(self.signature.identity(&[o]))
                } else if let Some(g) = self.signature.generator(name) {
                    Ok(self.signature.node(Node::Box(g)))
                } else {
                    Err(format!("`{name}` is neither an object nor a generator"))
                }
            }
        }
    }
}

/// Parse a diagram: `;` composes, `*` (or `⊗`) tensors, an object name is its identity,
/// `1` the empty diagram, `braid[X, Y]` and `unbraid[X, Y]` the crossings.
pub fn parse_diagram(signature: &Signature, text: &str) -> Result<Diagram, String> {
    let mut parser = TermParser {
        signature,
        tokens: tokenize(text),
        at: 0,
    };
    let out = parser.sequence()?;
    match parser.peek() {
        None => Ok(out),
        Some(extra) => Err(format!("unexpected `{extra}`")),
    }
}

/// An element of `Q(ζ_n)`: a sum of terms `[±][p[/q]][*][z[^k]]`, `z` being `ζ_n`.
pub fn parse_cyclotomic(n: u32, text: &str) -> Result<Cyclotomic, String> {
    let compact: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.is_empty() {
        return Err("expected a number".to_string());
    }
    let mut total = Cyclotomic::zero(n);
    let mut terms: Vec<String> = Vec::new();
    let mut previous = None;
    for ch in compact.chars() {
        // A sign starts a new term unless it is the sign of an exponent.
        if (ch == '+' || ch == '-') && previous.is_some_and(|p| p != '^') {
            terms.push(String::new());
        }
        if terms.is_empty() {
            terms.push(String::new());
        }
        terms.last_mut().expect("nonempty").push(ch);
        previous = Some(ch);
    }
    for term in terms {
        let (sign, body) = match term.strip_prefix('-') {
            Some(rest) => (-1i64, rest),
            None => (1, term.strip_prefix('+').unwrap_or(&term)),
        };
        let (number, root) = match body.find('z') {
            Some(at) => (body[..at].trim_end_matches('*'), Some(&body[at + 1..])),
            None => (body, None),
        };
        let (p, q) = match number.split_once('/') {
            Some((p, q)) => (p, q),
            None => (number, "1"),
        };
        let p: i64 = if p.is_empty() {
            1
        } else {
            p.parse().map_err(|_| format!("`{term}` is not a number"))?
        };
        let q: i64 = q.parse().map_err(|_| format!("`{term}` is not a number"))?;
        let rational = weyl_num::Rational::new_i64(sign * p, q)
            .map_err(|_| format!("`{term}` divides by zero"))?;
        let power: i64 = match root {
            None => 0,
            Some("") => 1,
            Some(rest) => rest
                .strip_prefix('^')
                .and_then(|k| k.parse().ok())
                .ok_or_else(|| format!("`{term}` is not a number"))?,
        };
        total = &total + &Cyclotomic::root(n, power).scale(&rational);
    }
    Ok(total)
}

fn category(text: &str) -> Result<FusionData, String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let order = |w: Option<&&str>| -> Result<u32, String> {
        w.and_then(|w| w.parse().ok())
            .filter(|n| (1..=64).contains(n))
            .ok_or_else(|| "expected an order between 1 and 64".to_string())
    };
    match words.first().copied() {
        Some("fibonacci") => Ok(FusionData::fibonacci()),
        Some("ising") => Ok(FusionData::ising()),
        Some("semion") => Ok(FusionData::semion()),
        Some("cyclic") => Ok(FusionData::cyclic(order(words.get(1))?)),
        Some("double") if words.get(1).is_some_and(|w| w.parse::<u32>().is_ok()) => {
            Ok(FusionData::abelian_double(order(words.get(1))?))
        }
        Some(kind @ ("double" | "rep")) => {
            let name = words[1..].join(" ");
            let group = FinGroup::named(&name).ok_or_else(|| {
                format!("`{name}` is not a known group; examples: S3, D4, Q8, A4, Z2 x Z2")
            })?;
            let double = QuantumDouble::new(group)?;
            if kind == "double" {
                double.fusion_data()
            } else {
                double.charge_fusion_data()
            }
        }
        other => Err(format!(
            "unknown category `{}`; known: fibonacci, ising, semion, cyclic N, double N, double GROUP, rep GROUP",
            other.unwrap_or("")
        )),
    }
}

/// Read a theory. The format is line-based; `#` and `--` start comments:
///
/// ```text
/// theory Monoid [braided]
/// object A B
/// generator mu : A A -> A
/// generator eta : -> A
/// rule assoc : (mu * A) ; mu = (A * mu) ; mu
/// theorem t : ((mu * A) ; mu) * A ; mu = … [by assoc, unit]
/// instance toric in double 2
///   A = 1 + e
///   mu : 1 e -> e = 1
///   mu : τ τ -> τ τ | τ | 0 1 = 1/2*z^2
/// ```
///
/// A component line gives one matrix entry of a generator between simple summands: the
/// total charge and the row and column (comb states of the codomain and the domain) may
/// be left out when the component is a single number.
///
/// The categories are `fibonacci`, `ising`, `semion`, `cyclic N`, `double N` (the double
/// of `Z_N` with the anyons named `e`, `m`, …), and for a finite group by name (`S3`,
/// `D4`, `Q8`, `A4`, `Z2 x Z2`) `double GROUP` and `rep GROUP`: the quantum double and
/// the representation category, with `F` and `R` computed from the group. Their simple
/// objects are `1` and `c<class>r<irrep>`, flux class and charge by index. Where a
/// fusion multiplicity exceeds one the comb states also run over the vertices, in
/// lexicographic order.
pub fn parse_theory(text: &str) -> Result<Theory, String> {
    let mut theory = Theory::default();
    let mut axioms_done = false;
    let mut pending: Option<(String, FusionData, Vec<String>)> = None;
    let finish_rules = |theory: &mut Theory, done: &mut bool| {
        if !*done {
            *done = true;
            let builtin = theory.signature.braid_rules();
            theory.rules.extend(builtin);
        }
    };
    let close = |theory: &mut Theory,
                 pending: &mut Option<(String, FusionData, Vec<String>)>|
     -> Result<(), String> {
        if let Some((name, data, lines)) = pending.take() {
            let instance = parse_instance(&theory.signature, &name, data, &lines)
                .map_err(|e| format!("instance {name}: {e}"))?;
            theory.instances.push(instance);
        }
        Ok(())
    };
    for (number, raw) in text.lines().enumerate() {
        let line = raw
            .split('#')
            .next()
            .unwrap_or("")
            .split("--")
            .next()
            .unwrap_or("");
        if line.trim().is_empty() {
            continue;
        }
        let at = |e: String| format!("line {}: {e}", number + 1);
        if raw.starts_with(char::is_whitespace)
            && let Some(open) = pending.as_mut()
        {
            open.2.push(line.trim().to_string());
            continue;
        }
        close(&mut theory, &mut pending).map_err(at)?;
        let line = line.trim();
        let (keyword, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let rest = rest.trim();
        let named = |rest: &str| -> Result<(String, String), String> {
            let (name, body) = rest.split_once(':').ok_or("expected `name : …`")?;
            Ok((name.trim().to_string(), body.trim().to_string()))
        };
        match keyword {
            "theory" => {
                let mut words = rest.split_whitespace();
                theory.name = words
                    .next()
                    .ok_or_else(|| at("expected a name".to_string()))?
                    .to_string();
                theory.signature.braided = words.next() == Some("braided");
            }
            "object" => {
                for name in rest.split_whitespace() {
                    if theory.signature.object(name).is_some() {
                        return Err(at(format!("object `{name}` is declared twice")));
                    }
                    theory.signature.objects.push(name.to_string());
                }
            }
            "generator" => {
                if axioms_done {
                    return Err(at(
                        "generators must come before the first theorem".to_string()
                    ));
                }
                let (name, body) = named(rest).map_err(at)?;
                let (dom, cod) = body
                    .split_once("->")
                    .or_else(|| body.split_once('→'))
                    .ok_or_else(|| at("expected `dom -> cod`".to_string()))?;
                let wires = |text: &str| -> Result<Vec<Obj>, String> {
                    text.split_whitespace()
                        .filter(|w| *w != "*" && *w != "⊗" && *w != "1")
                        .map(|w| {
                            theory
                                .signature
                                .object(w)
                                .ok_or_else(|| format!("`{w}` is not an object"))
                        })
                        .collect()
                };
                let generator = Generator {
                    name: name.clone(),
                    dom: wires(dom).map_err(at)?,
                    cod: wires(cod).map_err(at)?,
                };
                if theory.signature.generator(&name).is_some()
                    || theory.signature.object(&name).is_some()
                {
                    return Err(at(format!("`{name}` is declared twice")));
                }
                theory.signature.generators.push(generator);
            }
            "rule" => {
                if axioms_done {
                    return Err(at("rules must come before the first theorem".to_string()));
                }
                let (name, body) = named(rest).map_err(at)?;
                let (lhs, rhs) = body
                    .split_once('=')
                    .ok_or_else(|| at("expected `lhs = rhs`".to_string()))?;
                let lhs = parse_diagram(&theory.signature, lhs).map_err(at)?;
                let rhs = parse_diagram(&theory.signature, rhs).map_err(at)?;
                let rule = Rule::axiom(&theory.signature, &name, lhs, rhs).map_err(at)?;
                theory.rules.push(rule);
            }
            "theorem" => {
                finish_rules(&mut theory, &mut axioms_done);
                let (name, body) = named(rest).map_err(at)?;
                let (statement, using) = match body.rsplit_once(" by ") {
                    Some((statement, using)) => (
                        statement,
                        using
                            .split(',')
                            .map(|r| r.trim().to_string())
                            .filter(|r| !r.is_empty())
                            .collect(),
                    ),
                    None => (body.as_str(), Vec::new()),
                };
                let (lhs, rhs) = statement
                    .split_once('=')
                    .ok_or_else(|| at("expected `lhs = rhs`".to_string()))?;
                let lhs = parse_diagram(&theory.signature, lhs).map_err(at)?;
                let rhs = parse_diagram(&theory.signature, rhs).map_err(at)?;
                if lhs.dom != rhs.dom
                    || theory.signature.codomain(&lhs) != theory.signature.codomain(&rhs)
                {
                    return Err(at(format!(
                        "the two sides of `{name}` have different boundaries"
                    )));
                }
                for rule in &using {
                    if !theory.rules.iter().any(|r| r.name == *rule) {
                        return Err(at(format!("`{rule}` is not a rule")));
                    }
                }
                theory.theorems.push(Theorem {
                    name,
                    lhs,
                    rhs,
                    using,
                });
            }
            "instance" => {
                finish_rules(&mut theory, &mut axioms_done);
                let (name, of) = rest
                    .split_once(" in ")
                    .ok_or_else(|| at("expected `instance NAME in CATEGORY`".to_string()))?;
                pending = Some((
                    name.trim().to_string(),
                    category(of).map_err(at)?,
                    Vec::new(),
                ));
            }
            other => return Err(at(format!("unknown declaration `{other}`"))),
        }
    }
    close(&mut theory, &mut pending)?;
    finish_rules(&mut theory, &mut axioms_done);
    Ok(theory)
}

fn parse_instance(
    signature: &Signature,
    name: &str,
    data: FusionData,
    lines: &[String],
) -> Result<Instance, String> {
    let simple = |word: &str| -> Result<Simple, String> {
        data.names.iter().position(|n| n == word).ok_or_else(|| {
            format!(
                "`{word}` is not a simple object; they are {}",
                data.names.join(", ")
            )
        })
    };
    let mut objects: Vec<Option<Vec<Simple>>> = vec![None; signature.objects.len()];
    // For every generator: its blocks by summands and total charge.
    type Blocks = BTreeMap<(Vec<usize>, Vec<usize>), BTreeMap<Simple, Vec<Vec<Cyclotomic>>>>;
    let mut boxes: Vec<Blocks> = vec![BTreeMap::new(); signature.generators.len()];
    for line in lines {
        let (head, value) = line
            .rsplit_once('=')
            .ok_or_else(|| format!("`{line}`: expected `… = …`"))?;
        if let Some((generator, component)) = head.split_once(':') {
            let g = signature
                .generator(generator.trim())
                .ok_or_else(|| format!("`{}` is not a generator", generator.trim()))?;
            let mut parts = component.split('|');
            let arrow = parts.next().unwrap_or("");
            let (from, to) = arrow
                .split_once("->")
                .or_else(|| arrow.split_once('→'))
                .ok_or_else(|| format!("`{line}`: expected `dom -> cod`"))?;
            // Summands are named by their simple object; they must be distinct per object.
            let summands =
                |text: &str, wires: &[Obj]| -> Result<(Vec<usize>, Vec<Simple>), String> {
                    let words: Vec<&str> = text.split_whitespace().collect();
                    if words.len() != wires.len() {
                        return Err(format!(
                            "`{line}`: expected {} simple objects, found {}",
                            wires.len(),
                            words.len()
                        ));
                    }
                    let mut index = Vec::new();
                    let mut simples = Vec::new();
                    for (word, o) in words.iter().zip(wires) {
                        let s = simple(word)?;
                        let known = objects[*o as usize].as_ref().ok_or_else(|| {
                            format!(
                                "object `{}` must be given before the generators",
                                signature.objects[*o as usize]
                            )
                        })?;
                        index.push(known.iter().position(|x| *x == s).ok_or_else(|| {
                            format!(
                                "`{word}` is not a summand of `{}`",
                                signature.objects[*o as usize]
                            )
                        })?);
                        simples.push(s);
                    }
                    Ok((index, simples))
                };
            let (from_index, from_simples) = summands(from, &signature.generators[g].dom)?;
            let (to_index, to_simples) = summands(to, &signature.generators[g].cod)?;
            let charge = match parts.next() {
                Some(word) => simple(word.trim())?,
                None => {
                    let possible: Vec<Simple> = (0..data.simples())
                        .filter(|c| {
                            !data.states(&from_simples, *c).is_empty()
                                && !data.states(&to_simples, *c).is_empty()
                        })
                        .collect();
                    match possible[..] {
                        [only] => only,
                        [] => {
                            return Err(format!(
                                "`{line}`: there is no morphism between these objects"
                            ));
                        }
                        _ => {
                            return Err(format!(
                                "`{line}`: several total charges are possible; name one after `|`"
                            ));
                        }
                    }
                }
            };
            let (rows, cols) = (
                data.states(&to_simples, charge).len(),
                data.states(&from_simples, charge).len(),
            );
            if rows == 0 || cols == 0 {
                return Err(format!(
                    "`{line}`: there is no morphism of this total charge"
                ));
            }
            let (row, col) = match parts.next() {
                Some(position) => {
                    let numbers: Vec<usize> = position
                        .split_whitespace()
                        .map(|w| {
                            w.parse()
                                .map_err(|_| format!("`{line}`: expected `row column`"))
                        })
                        .collect::<Result<_, _>>()?;
                    match numbers[..] {
                        [row, col] if row < rows && col < cols => (row, col),
                        _ => return Err(format!("`{line}`: the block is {rows} × {cols}")),
                    }
                }
                None if rows == 1 && cols == 1 => (0, 0),
                None => {
                    return Err(format!(
                        "`{line}`: the block is {rows} × {cols}; give `| charge | row column`"
                    ));
                }
            };
            let block = boxes[g]
                .entry((from_index, to_index))
                .or_default()
                .entry(charge)
                .or_insert_with(|| vec![vec![Cyclotomic::zero(data.n); cols]; rows]);
            block[row][col] = parse_cyclotomic(data.n, value)?;
        } else {
            let o = signature
                .object(head.trim())
                .ok_or_else(|| format!("`{}` is not an object", head.trim()))?;
            let summands: Vec<Simple> = value
                .split('+')
                .map(|w| simple(w.trim()))
                .collect::<Result<_, _>>()?;
            let mut sorted = summands.clone();
            sorted.sort_unstable();
            sorted.dedup();
            if sorted.len() != summands.len() {
                return Err(format!(
                    "`{}` has a repeated summand; multiplicities are not supported in this format",
                    head.trim()
                ));
            }
            objects[o as usize] = Some(summands);
        }
    }
    let objects: Vec<Vec<Simple>> = objects
        .into_iter()
        .enumerate()
        .map(|(o, value)| {
            value.ok_or_else(|| format!("object `{}` is not interpreted", signature.objects[o]))
        })
        .collect::<Result<_, _>>()?;
    let mut values = Vec::with_capacity(boxes.len());
    for (g, components) in boxes.into_iter().enumerate() {
        let generator = &signature.generators[g];
        let mut value = Value::new();
        for ((from, to), blocks) in components {
            let simples = |wires: &[Obj], index: &[usize]| -> Vec<Simple> {
                wires
                    .iter()
                    .zip(index)
                    .map(|(o, i)| objects[*o as usize][*i])
                    .collect()
            };
            let morphism = data
                .morphism(
                    &simples(&generator.dom, &from),
                    &simples(&generator.cod, &to),
                    blocks,
                )
                .map_err(|e| format!("{}: {e}", generator.name))?;
            if !morphism.blocks.is_empty() {
                value.insert((from, to), morphism);
            }
        }
        values.push(value);
    }
    Ok(Instance {
        name: name.to_string(),
        data,
        objects,
        boxes: values,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MONOID: &str = "
theory Monoid
object A
generator mu : A A -> A
generator eta : -> A
rule assoc : (mu * A) ; mu = (A * mu) ; mu
rule unit_left : (eta * A) ; mu = A
rule unit_right : (A * eta) ; mu = A
theorem four : ((mu * A) ; mu) * A ; mu = A * (A * mu ; mu) ; mu
theorem two_units : (eta * eta) ; mu = eta
theorem wrong : A * eta = eta * A
";

    #[test]
    fn congruence_lifts_one_merge_through_repeated_tensor_and_serial_contexts() {
        let theory = parse_theory(
            "
theory Repeated
object A
generator f : A -> A
generator g : A -> A
rule replace : f = g
theorem repeated : (f * A) ; (f * A) ; (A * f) = (g * A) ; (g * A) ; (A * g)
",
        )
        .unwrap();
        let goal = &theory.theorems[0];
        let proof = search_egraph(
            &theory.signature,
            &theory.rules,
            None,
            &goal.lhs,
            &goal.rhs,
            SearchLimits {
                max_states: 4,
                slack: 0,
                insertions: false,
            },
        )
        .unwrap();
        assert_eq!(proof.steps.len(), 3);
        proof
            .proves(&theory.signature, &theory.rules, &goal.rhs)
            .unwrap();
    }

    #[test]
    fn geometric_search_preserves_the_proof_boundary() {
        let theory = parse_theory(MONOID).unwrap();
        let sig = &theory.signature;
        let d = parse_diagram(sig, "(mu * A * mu) ; (mu * A) ; mu").unwrap();
        assert_eq!(Guidance::Atg.profile(sig, &d)[2], 6);
        let nested = parse_diagram(sig, "(((mu * A) ; mu) * A ; mu) * A ; mu").unwrap();
        let (strategy, result) = search_adaptive(
            sig,
            &theory.rules,
            Some(&[0]),
            [&d, &nested],
            SearchLimits::default(),
            true,
        );
        assert_eq!(strategy, Strategy::EGraph(Guidance::Atg));
        result.unwrap().proves(sig, &theory.rules, &nested).unwrap();
        let mu = parse_diagram(sig, "mu").unwrap();
        let a = sig.identity(&[0]);
        let four = &theory.theorems[0];
        let mut lhs = four.lhs.clone();
        let mut rhs = four.rhs.clone();
        for _ in 4..8 {
            lhs = sig.compose(&sig.tensor(&lhs, &a), &mu).unwrap();
            rhs = sig.compose(&sig.tensor(&a, &rhs), &mu).unwrap();
        }
        let prove = |allowed| {
            search_egraph(
                sig,
                &theory.rules,
                allowed,
                &lhs,
                &rhs,
                SearchLimits {
                    slack: 0,
                    max_states: 200,
                    ..SearchLimits::default()
                },
            )
        };
        assert!(matches!(
            prove(Some(&[])),
            Err(SearchFailure::Exhausted { .. })
        ));
        let limited = |max_states| {
            search_adaptive(
                sig,
                &theory.rules,
                Some(&[0]),
                [&lhs, &rhs],
                SearchLimits {
                    max_states,
                    ..SearchLimits::default()
                },
                false,
            )
        };
        assert!(matches!(limited(21).1, Err(SearchFailure::Budget { .. })));
        let (strategy, result) = limited(22);
        assert_eq!(strategy, Strategy::BinaryMerges);
        assert_eq!(result.unwrap().steps.len(), 21);
        prove(Some(&[0]))
            .unwrap()
            .proves(sig, &theory.rules, &rhs)
            .unwrap();
    }

    #[test]
    fn layered_form_and_hypergraph() {
        let theory = parse_theory(MONOID).unwrap();
        let sig = &theory.signature;
        let d = parse_diagram(sig, "(mu * mu) ; mu").unwrap();
        assert_eq!(sig.show(&d), "mu ⊗ A ⊗ A ; A ⊗ mu ; mu");
        assert_eq!((d.dom.len(), sig.codomain(&d).len()), (4, 1));
        let graph = sig.hypergraph(&d);
        assert_eq!((graph.wires.len(), graph.nodes.len()), (7, 3));
        assert_eq!(graph.nodes[2].1, [graph.nodes[0].2[0], graph.nodes[1].2[0]]);
        assert_eq!(graph.outputs, graph.nodes[2].2);
        // Exchange moves the right node first; the hypergraph does not change.
        let (swapped, focus) = apply(sig, &theory.rules, &d, Step::Exchange { at: 0 }).unwrap();
        assert_eq!(sig.show(&swapped), "A ⊗ A ⊗ mu ; mu ⊗ A ; mu");
        assert_eq!((focus.left.len(), focus.right.len()), (0, 0));
        let relabel = |g: Hypergraph| {
            g.nodes
                .iter()
                .map(|(n, i, o)| (*n, i.len(), o.len()))
                .collect::<Vec<_>>()
        };
        assert_eq!(relabel(sig.hypergraph(&swapped)), relabel(graph));
        // Nodes that share a wire do not exchange; ill-formed input is rejected.
        assert!(apply(sig, &theory.rules, &d, Step::Exchange { at: 1 }).is_err());
        assert!(parse_diagram(sig, "mu ; mu").is_err());
        assert!(parse_diagram(sig, "braid[A, A]").is_err());
    }

    #[test]
    fn proofs_are_found_and_replayed() {
        let theory = parse_theory(MONOID).unwrap();
        let sig = &theory.signature;
        let four = &theory.theorems[0];
        let proof = search(
            sig,
            &theory.rules,
            None,
            &four.lhs,
            &four.rhs,
            SearchLimits::default(),
        )
        .unwrap();
        proof.proves(sig, &theory.rules, &four.rhs).unwrap();
        assert!(
            proof
                .steps
                .iter()
                .filter(|s| matches!(s, Step::Rule { .. }))
                .count()
                >= 2
        );
        // A tampered proof does not replay.
        let mut bad = proof.clone();
        bad.steps.pop();
        assert!(bad.proves(sig, &theory.rules, &four.rhs).is_err());
        let mut bad = proof.clone();
        bad.steps.insert(
            0,
            Step::Rule {
                rule: 1,
                reversed: false,
                at: 0,
                left: 0,
            },
        );
        assert!(bad.replay(sig, &theory.rules).is_err());
        // η ⊗ η ; μ = η by either unit law.
        let two = &theory.theorems[1];
        let proof = search(
            sig,
            &theory.rules,
            None,
            &two.lhs,
            &two.rhs,
            SearchLimits::default(),
        )
        .unwrap();
        proof.proves(sig, &theory.rules, &two.rhs).unwrap();
        // A statement with different sides is not proved: the search ends without one.
        let wrong = &theory.theorems[2];
        let limits = SearchLimits {
            max_states: 3000,
            ..SearchLimits::default()
        };
        assert!(search(sig, &theory.rules, None, &wrong.lhs, &wrong.rhs, limits).is_err());
        // With insertions allowed, A = (η ⊗ A) ; μ is found from the left.
        let lhs = parse_diagram(sig, "mu").unwrap();
        let rhs = parse_diagram(sig, "(eta * A * A) ; (mu * A) ; mu").unwrap();
        let limits = SearchLimits {
            insertions: true,
            ..SearchLimits::default()
        };
        search(sig, &theory.rules, None, &lhs, &rhs, limits)
            .unwrap()
            .proves(sig, &theory.rules, &rhs)
            .unwrap();
    }

    #[test]
    fn braided_laws_hold_in_every_built_in_category() {
        // One object, one vertex-like generator: every law of the braiding produced for
        // the signature holds when the object is a simple object of a braided category.
        let text = "theory Braids braided\nobject X Y\ngenerator f : X -> Y Y\n";
        let theory = parse_theory(text).unwrap();
        assert!(theory.rules.len() > 20);
        for (data, x, y) in [
            (FusionData::fibonacci(), 1, 1),
            (FusionData::ising(), 2, 1),
            (FusionData::semion(), 0, 1),
        ] {
            // f : x → y ⊗ y is the splitting vertex where it exists.
            let Ok(split) = data.split(x, y, y) else {
                panic!("no vertex")
            };
            let instance = Instance {
                name: "test".to_string(),
                objects: vec![vec![x], vec![y]],
                boxes: vec![Value::from([((vec![0], vec![0, 0]), split)])],
                data,
            };
            assert_eq!(
                instance.violated(&theory.signature, &theory.rules).unwrap(),
                Vec::<String>::new()
            );
        }
    }

    #[test]
    fn braided_laws_hold_in_group_categories_with_multiplicities() {
        // In Rep(A₄) the vertex 3 → 3 ⊗ 3 is a vector of a two-dimensional space; in
        // D(S₃) a flux of dimension 2 splits into two of its own kind.
        let double = QuantumDouble::new(FinGroup::symmetric(3)).unwrap();
        let flux = (0..8)
            .find(|a| double.anyons[*a].dim == 2 && double.anyons[*a].class != 0)
            .unwrap();
        let flux = double.simple_name(flux);
        let text = format!(
            "theory Braids braided
object X
generator f : X -> X X
instance a4 in rep A4
  X = c0r3
  f : c0r3 -> c0r3 c0r3 | c0r3 | 0 0 = 1
  f : c0r3 -> c0r3 c0r3 | c0r3 | 1 0 = 2 - z
instance s3 in double S3
  X = {flux}
  f : {flux} -> {flux} {flux} = 1
"
        );
        let theory = parse_theory(&text).unwrap();
        assert!(theory.instances[0].data.has_multiplicities());
        for instance in &theory.instances {
            assert_eq!(
                instance.violated(&theory.signature, &theory.rules).unwrap(),
                Vec::<String>::new(),
                "{}",
                instance.name
            );
        }
        // The two vertices of Rep(A₄) are told apart by the braiding: it is not a scalar
        // on them, since 3 occurs in the symmetric and in the exterior square.
        let sig = &theory.signature;
        let a4 = &theory.instances[0];
        let twisted = a4
            .evaluate(sig, &parse_diagram(sig, "f ; braid[X,X]").unwrap())
            .unwrap();
        let plain = a4.evaluate(sig, &parse_diagram(sig, "f").unwrap()).unwrap();
        let again = a4
            .evaluate(
                sig,
                &parse_diagram(sig, "f ; braid[X,X] ; braid[X,X]").unwrap(),
            )
            .unwrap();
        assert_ne!(twisted, plain);
        assert_eq!(again, plain);
        assert!(
            parse_theory("theory T\nobject A\ninstance i in double M11\n")
                .unwrap_err()
                .contains("not a known group")
        );
    }

    #[test]
    fn yang_baxter_is_derived_from_naturality() {
        let theory = parse_theory("theory B braided\nobject X\n").unwrap();
        let sig = &theory.signature;
        let lhs = parse_diagram(
            sig,
            "(braid[X,X] * X) ; (X * braid[X,X]) ; (braid[X,X] * X)",
        )
        .unwrap();
        let rhs = parse_diagram(
            sig,
            "(X * braid[X,X]) ; (braid[X,X] * X) ; (X * braid[X,X])",
        )
        .unwrap();
        let proof = search(
            sig,
            &theory.rules,
            None,
            &lhs,
            &rhs,
            SearchLimits::default(),
        )
        .unwrap();
        proof.proves(sig, &theory.rules, &rhs).unwrap();
        assert_eq!(proof.steps.len(), 1);
        // And it holds exactly in Fibonacci, where the two orders of two crossings differ.
        let instance = Instance {
            name: "fib".to_string(),
            data: FusionData::fibonacci(),
            objects: vec![vec![1]],
            boxes: Vec::new(),
        };
        assert_eq!(
            instance.evaluate(sig, &lhs).unwrap(),
            instance.evaluate(sig, &rhs).unwrap()
        );
        let a = parse_diagram(sig, "(braid[X,X] * X) ; (X * braid[X,X])").unwrap();
        let b = parse_diagram(sig, "(X * braid[X,X]) ; (braid[X,X] * X)").unwrap();
        assert_ne!(
            instance.evaluate(sig, &a).unwrap(),
            instance.evaluate(sig, &b).unwrap()
        );
    }

    #[test]
    fn a_commutative_algebra_in_the_toric_code() {
        // A = 1 ⊕ e in D(Z₂) with all structure constants 1: an associative, unital,
        // commutative algebra (the electric Lagrangian algebra). With m in place of e
        // and the product of e-type signs it stays one; 1 ⊕ em (a fermion) is not
        // commutative.
        let text = |b: &str, braided_commutative: &str| {
            format!(
                "theory Algebra braided
object A
generator mu : A A -> A
generator eta : -> A
rule assoc : (mu * A) ; mu = (A * mu) ; mu
rule unit_left : (eta * A) ; mu = A
rule unit_right : (A * eta) ; mu = A
{braided_commutative}
theorem unit_twice : (eta * eta) ; mu = eta
instance toric in double 2
  A = 1 + {b}
  eta : -> 1 = 1
  mu : 1 1 -> 1 = 1
  mu : 1 {b} -> {b} = 1
  mu : {b} 1 -> {b} = 1
  mu : {b} {b} -> 1 = 1
"
            )
        };
        let commutative = "rule comm : braid[A,A] ; mu = mu";
        for boson in ["e", "m"] {
            let theory = parse_theory(&text(boson, commutative)).unwrap();
            let instance = &theory.instances[0];
            assert_eq!(
                instance.objects,
                [vec![
                    0,
                    instance.data.names.iter().position(|n| n == boson).unwrap()
                ]]
            );
            assert_eq!(
                instance.violated(&theory.signature, &theory.rules).unwrap(),
                Vec::<String>::new(),
                "{boson}"
            );
        }
        let theory = parse_theory(&text("em", commutative)).unwrap();
        assert_eq!(
            theory.instances[0]
                .violated(&theory.signature, &theory.rules)
                .unwrap(),
            ["comm"]
        );
        // The value of μ ∘ β on the fermion channel is −1 times that of μ.
        let sig = &theory.signature;
        let twisted = theory.instances[0]
            .evaluate(sig, &parse_diagram(sig, "braid[A,A] ; mu").unwrap())
            .unwrap();
        let plain = theory.instances[0]
            .evaluate(sig, &parse_diagram(sig, "mu").unwrap())
            .unwrap();
        let key = (vec![1, 1], vec![0]);
        assert_eq!(
            twisted[&key].blocks[&0][0][0],
            -&plain[&key].blocks[&0][0][0]
        );
    }

    #[test]
    fn numbers_and_errors_in_the_text_format() {
        let half = weyl_num::Rational::new_i64(1, 2).unwrap();
        assert_eq!(
            parse_cyclotomic(8, "1/2*z + 1/2*z^-1").unwrap(),
            (&Cyclotomic::root(8, 1) + &Cyclotomic::root(8, -1)).scale(&half)
        );
        assert_eq!(parse_cyclotomic(4, "-z").unwrap(), -&Cyclotomic::root(4, 1));
        assert_eq!(
            parse_cyclotomic(4, "3 - 2z^3").unwrap(),
            &Cyclotomic::from_i64(4, 3)
                - &Cyclotomic::root(4, 3).scale(&weyl_num::Rational::from_i64(2))
        );
        assert!(parse_cyclotomic(4, "one").is_err());
        for (bad, message) in [
            (
                "theory T\nobject A\ngenerator f : A -> B\n",
                "`B` is not an object",
            ),
            (
                "theory T\nobject A\ngenerator f : A -> A A\nrule r : f = A\n",
                "different boundaries",
            ),
            (
                "theory T\nobject A\ntheorem t : A = A by nothing\n",
                "is not a rule",
            ),
            (
                "theory T\nobject A\ninstance i in fibonacci\n  A = 1 + 1\n",
                "repeated summand",
            ),
            (
                "theory T\nobject A\ninstance i in fibonacci\n  A = σ\n",
                "is not a simple object",
            ),
            (
                "theory T\nobject A\ngenerator f : A A -> A A\ninstance i in fibonacci\n  A = τ\n  f : τ τ -> τ τ = 1\n",
                "several total charges",
            ),
            (
                "theory T\nobject A\ninstance i in nowhere\n",
                "unknown category",
            ),
        ] {
            let error = parse_theory(bad).unwrap_err();
            assert!(error.contains(message), "{error}");
        }
    }
}
