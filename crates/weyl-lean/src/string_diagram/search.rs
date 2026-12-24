use super::replay::apply_rule_with_wires;
use super::{Diagram, Node, Proof, Rule, Signature, Step, apply};
use std::collections::{HashMap, VecDeque};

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

pub fn search(
    signature: &Signature,
    rules: &[Rule],
    allowed: Option<&[usize]>,
    lhs: &Diagram,
    rhs: &Diagram,
    limits: SearchLimits,
) -> Result<Option<Proof>, String> {
    if lhs.dom != rhs.dom || signature.codomain(lhs) != signature.codomain(rhs) {
        return Err("diagram boundary mismatch".into());
    }
    if limits.max_states == 0 || (limits.max_states == 1 && lhs != rhs) {
        return Ok(None);
    }
    if lhs == rhs {
        return Ok(Some(Proof {
            start: lhs.clone(),
            steps: Vec::new(),
        }));
    }
    if allowed.is_some_and(|ids| ids.iter().any(|&id| id >= rules.len())) {
        return Err("unknown diagram rule".into());
    }
    if let Some(proof) = binary_proof(signature, rules, allowed, [lhs, rhs], limits) {
        return Ok(Some(proof));
    }
    let everything: Vec<usize> = (0..rules.len()).collect();
    let allowed = allowed.unwrap_or(&everything);
    let max_layers = lhs.layers.len().max(rhs.layers.len()) + limits.slack;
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
    let mut states = 2;
    loop {
        let side = match (queues[0].is_empty(), queues[1].is_empty()) {
            (true, true) => return Ok(None),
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
                return Ok(None);
            }
            seen[side].insert(next.clone(), Some((step, current.clone())));
            if meets {
                let proof = finish(&seen, &next);
                proof.proves(signature, rules, rhs)?;
                return Ok(Some(proof));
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
