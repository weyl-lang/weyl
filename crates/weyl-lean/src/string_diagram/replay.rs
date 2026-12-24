use super::{Diagram, Layer, Obj, Rule, Signature};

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

pub(super) fn apply_rule_with_wires(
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

impl Step {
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
