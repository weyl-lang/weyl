mod instance;
mod parse;
mod replay;
mod search;

pub use instance::{Instance, Value};
pub use parse::{certified_theory, parse_cyclotomic, parse_diagram, parse_theory};
pub use replay::{Focus, Proof, Step, apply};
pub use search::{SearchLimits, search};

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

#[cfg(test)]
mod tests {
    use super::*;
    use weyl_group::FinGroup;
    use weyl_num::Cyclotomic;
    use weyl_topo::{QuantumDouble, fusion::FusionData};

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
    fn layered_form_and_exchange() {
        let theory = parse_theory(MONOID).unwrap();
        let sig = &theory.signature;
        let d = parse_diagram(sig, "(mu * mu) ; mu").unwrap();
        assert_eq!(sig.show(&d), "mu ⊗ A ⊗ A ; A ⊗ mu ; mu");
        assert_eq!((d.dom.len(), sig.codomain(&d).len()), (4, 1));
        let (swapped, focus) = apply(sig, &theory.rules, &d, Step::Exchange { at: 0 }).unwrap();
        assert_eq!(sig.show(&swapped), "A ⊗ A ⊗ mu ; mu ⊗ A ; mu");
        assert_eq!((focus.left.len(), focus.right.len()), (0, 0));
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
        .unwrap()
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
        .unwrap()
        .unwrap();
        proof.proves(sig, &theory.rules, &two.rhs).unwrap();
        // A statement with different sides is not proved: the search ends without one.
        let wrong = &theory.theorems[2];
        let limits = SearchLimits {
            max_states: 3000,
            ..SearchLimits::default()
        };
        assert!(
            search(sig, &theory.rules, None, &wrong.lhs, &wrong.rhs, limits)
                .unwrap()
                .is_none()
        );
        // With insertions allowed, A = (η ⊗ A) ; μ is found from the left.
        let lhs = parse_diagram(sig, "mu").unwrap();
        let rhs = parse_diagram(sig, "(eta * A * A) ; (mu * A) ; mu").unwrap();
        let limits = SearchLimits {
            insertions: true,
            ..SearchLimits::default()
        };
        search(sig, &theory.rules, None, &lhs, &rhs, limits)
            .unwrap()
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
        let theory = certified_theory(&text).unwrap();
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
        .unwrap()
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
