use super::{Diagram, Node, Obj, Rule, Signature};
use std::collections::BTreeMap;
use weyl_num::Cyclotomic;
use weyl_topo::fusion::{FusionData, FusionError, Morphism, Simple};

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
