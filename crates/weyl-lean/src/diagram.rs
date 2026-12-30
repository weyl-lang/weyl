//! String-diagram derivations as Lean theorems (general mode).
//!
//! A replayed [`Proof`] becomes one theorem about an arbitrary (braided) monoidal
//! category `C`: the objects and generators of the signature are variables, the axioms
//! of the theory are hypotheses, and the statement is the equation between the first
//! and the last diagram. Its proof is a `calc` chain with three lines per step:
//!
//! 1. regroup the diagram so that the part the step touches stands alone between its
//!    wires (`monoidal`: only associators, unitors and the functoriality of whiskering);
//! 2. rewrite that part (`rw` with a hypothesis, with `whisker_exchange`, or with a law
//!    of the braiding proved on the spot from Mathlib's naturality lemmas);
//! 3. flatten back to the layered form (`monoidal`).
//!
//! A diagram with wires `X₁ … X_k → Y₁ … Y_m` and layers `L_i ⊗ f_i ⊗ R_i` is written
//! `𝟙 (X₁ ⊗ … ⊗ X_k) ⊗≫ L₁ ◁ f₁ ▷ R₁ ⊗≫ … ⊗≫ 𝟙 (Y₁ ⊗ … ⊗ Y_m)`, tensor products nested
//! to the right and `⊗≫` supplying the coherence isomorphisms in between.
//!
//! Nothing here is trusted: the text is checked by Lean, and the axioms the theorem
//! depends on are read back and compared with the standard ones.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use crate::string_diagram::{
    Diagram, Focus, Layer, Node, Obj, Origin, Proof, Rule, Signature, Step,
};

use crate::lean::LeanProject;

/// A Lean file stating and proving one diagram equation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagramExport {
    /// The name of the theorem in the file.
    pub theorem: String,
    pub source: String,
    /// How the Lean names correspond to the theory's, for a human reader.
    pub legend: Vec<(String, String)>,
}

fn identifier(prefix: &str, name: &str) -> String {
    let mut out = String::from(prefix);
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            let _ = write!(out, "_u{:04X}", ch as u32);
        }
    }
    out
}

struct Names<'a> {
    signature: &'a Signature,
    unit: &'a str,
    objects: Vec<String>,
    generators: Vec<String>,
}

impl Names<'_> {
    fn tensor(&self, wires: &[Obj]) -> String {
        match wires {
            [] => self.unit.to_string(),
            [one] => self.objects[*one as usize].clone(),
            many => format!(
                "({})",
                many.iter()
                    .map(|o| self.objects[*o as usize].as_str())
                    .collect::<Vec<_>>()
                    .join(" ⊗ ")
            ),
        }
    }

    fn node(&self, node: Node) -> String {
        match node {
            Node::Box(g) => self.generators[g].clone(),
            Node::Braid {
                x,
                y,
                inverse: false,
            } => format!(
                "(β_ {} {}).hom",
                self.objects[x as usize], self.objects[y as usize]
            ),
            Node::Braid {
                x,
                y,
                inverse: true,
            } => format!(
                "(β_ {} {}).inv",
                self.objects[y as usize], self.objects[x as usize]
            ),
        }
    }

    fn layer(&self, layer: &Layer) -> String {
        format!(
            "({} ◁ {} ▷ {})",
            self.tensor(&layer.left),
            self.node(layer.node),
            self.tensor(&layer.right)
        )
    }

    /// The layered normal form of a diagram.
    fn diagram(&self, diagram: &Diagram) -> String {
        let mut parts = vec![format!("𝟙 {}", self.atom(&diagram.dom))];
        parts.extend(diagram.layers.iter().map(|l| self.layer(l)));
        parts.push(format!(
            "𝟙 {}",
            self.atom(&self.signature.codomain(diagram))
        ));
        parts.join(" ⊗≫ ")
    }

    /// A tensor product as an argument.
    fn atom(&self, wires: &[Obj]) -> String {
        match wires {
            [] => format!("({})", self.unit),
            _ => self.tensor(wires),
        }
    }

    /// The diagram with the layers `at..at + count` replaced by `inner` between the
    /// wires `left` and `right`.
    fn focused(
        &self,
        diagram: &Diagram,
        at: usize,
        count: usize,
        left: &[Obj],
        inner: &str,
        right: &[Obj],
    ) -> String {
        let mut parts = vec![format!("𝟙 {}", self.atom(&diagram.dom))];
        parts.extend(diagram.layers[..at].iter().map(|l| self.layer(l)));
        parts.push(format!(
            "({} ◁ ({inner}) ▷ {})",
            self.tensor(left),
            self.tensor(right)
        ));
        parts.extend(diagram.layers[at + count..].iter().map(|l| self.layer(l)));
        parts.push(format!(
            "𝟙 {}",
            self.atom(&self.signature.codomain(diagram))
        ));
        parts.join(" ⊗≫ ")
    }
}

/// The proof of a law of the braiding in normal form.
fn builtin_proof(names: &Names, rule: &Rule) -> Result<String, String> {
    let sig = names.signature;
    let (lhs, rhs) = (names.diagram(&rule.lhs), names.diagram(&rule.rhs));
    let ends = (
        names.atom(&rule.lhs.dom),
        names.atom(&sig.codomain(&rule.lhs)),
    );
    let chain = |first: &str, second: &str, expand: &str, lemma: &str| {
        format!(
            "by\n    calc {lhs}\n        = 𝟙 {} ⊗≫ ({first}) ⊗≫ 𝟙 {} := by\n          {expand}monoidal\n      _ = 𝟙 {} ⊗≫ ({second}) ⊗≫ 𝟙 {} := by rw [{lemma}]\n      _ = {rhs} := by\n          {expand}monoidal",
            ends.0, ends.1, ends.0, ends.1
        )
    };
    match &rule.origin {
        Origin::Axiom => Err(format!(
            "`{}` is an axiom, not a law of the braiding",
            rule.name
        )),
        Origin::BraidCancel { x, y, inverse } => {
            let (xn, yn) = (&names.objects[*x as usize], &names.objects[*y as usize]);
            let (first, lemma) = if *inverse {
                (
                    format!("(β_ {yn} {xn}).inv ≫ (β_ {yn} {xn}).hom"),
                    "Iso.inv_hom_id",
                )
            } else {
                (
                    format!("(β_ {xn} {yn}).hom ≫ (β_ {xn} {yn}).inv"),
                    "Iso.hom_inv_id",
                )
            };
            Ok(chain(
                &first,
                &format!("𝟙 {}", names.atom(&[*x, *y])),
                "",
                lemma,
            ))
        }
        Origin::Naturality {
            node,
            strand,
            from_right,
            inverse,
        } => {
            let f = names.node(*node);
            let (a, b) = (names.atom(&sig.dom(*node)), names.atom(&sig.cod(*node)));
            let x = &names.objects[*strand as usize];
            let (first, second, lemma, expand) = match (from_right, inverse) {
                (true, false) => (
                    format!("{f} ▷ {x} ≫ (β_ {b} {x}).hom"),
                    format!("(β_ {a} {x}).hom ≫ {x} ◁ {f}"),
                    "braiding_naturality_left",
                    "braiding_tensor_left_hom, braiding_tensorUnit_left",
                ),
                (true, true) => (
                    format!("{f} ▷ {x} ≫ (β_ {x} {b}).inv"),
                    format!("(β_ {x} {a}).inv ≫ {x} ◁ {f}"),
                    "braiding_inv_naturality_left",
                    "braiding_tensor_right_inv, braiding_inv_tensorUnit_right",
                ),
                (false, false) => (
                    format!("{x} ◁ {f} ≫ (β_ {x} {b}).hom"),
                    format!("(β_ {x} {a}).hom ≫ {f} ▷ {x}"),
                    "braiding_naturality_right",
                    "braiding_tensor_right_hom, braiding_tensorUnit_right",
                ),
                (false, true) => (
                    format!("{x} ◁ {f} ≫ (β_ {b} {x}).inv"),
                    format!("(β_ {a} {x}).inv ≫ {f} ▷ {x}"),
                    "braiding_inv_naturality_right",
                    "braiding_tensor_left_inv, braiding_inv_tensorUnit_left",
                ),
            };
            Ok(chain(
                &first,
                &second,
                &format!("try simp only [{expand}]\n          "),
                lemma,
            ))
        }
    }
}

/// State and prove, in Lean, that the first diagram of `proof` equals its last.
pub fn export_proof(
    signature: &Signature,
    rules: &[Rule],
    name: &str,
    proof: &Proof,
) -> Result<DiagramExport, String> {
    let (chain, foci) = proof.replay(signature, rules)?;
    let mut legend = Vec::new();
    let mut taken = BTreeSet::new();
    let mut fresh =
        |prefix: &str, name: &str, what: &str, legend: &mut Vec<(String, String)>| -> String {
            let mut candidate = identifier(prefix, name);
            while !taken.insert(candidate.clone()) {
                candidate.push('\'');
            }
            legend.push((candidate.clone(), format!("{what} {name}")));
            candidate
        };
    let names = Names {
        signature,
        unit: "𝟙_ C",
        objects: signature
            .objects
            .iter()
            .map(|o| fresh("X_", o, "object", &mut legend))
            .collect(),
        generators: signature
            .generators
            .iter()
            .map(|g| fresh("g_", &g.name, "generator", &mut legend))
            .collect(),
    };
    let hypotheses: Vec<Option<String>> = rules
        .iter()
        .map(|rule| {
            matches!(rule.origin, Origin::Axiom)
                .then(|| fresh("h_", &rule.name, "rule", &mut legend))
        })
        .collect();
    let theorem = identifier("diagram_", name);

    let mut out = String::new();
    out.push_str("import Mathlib.Tactic.CategoryTheory.Monoidal.Basic\nimport Mathlib.CategoryTheory.Monoidal.Braided.Basic\nimport WeylLib.CoreDiagramBridge\n\n");
    out.push_str("set_option linter.unusedSimpArgs false\nset_option linter.unusedVariables false\nset_option linter.unusedSectionVars false\n\n");
    out.push_str("open CategoryTheory MonoidalCategory BraidedCategory\nopen WeylLib.CoreDiagramBridge (MatCat)\n\nuniverse v u\n\n");
    for (lean, weyl) in &legend {
        let _ = writeln!(out, "-- {lean} : {weyl}");
    }
    let _ = write!(
        out,
        "\ntheorem {theorem} {{C : Type u}} [Category.{{v}} C] [MonoidalCategory C]"
    );
    if signature.braided {
        out.push_str(" [BraidedCategory C]");
    }
    if !names.objects.is_empty() {
        let _ = write!(out, "\n    ({} : C)", names.objects.join(" "));
    }
    for (g, generator) in signature.generators.iter().enumerate() {
        let _ = write!(
            out,
            "\n    ({} : {} ⟶ {})",
            names.generators[g],
            names.atom(&generator.dom),
            names.atom(&generator.cod)
        );
    }
    for (rule, hypothesis) in rules.iter().zip(&hypotheses) {
        if let Some(h) = hypothesis {
            let _ = write!(
                out,
                "\n    ({h} :\n      {}\n        = {})",
                names.diagram(&rule.lhs),
                names.diagram(&rule.rhs)
            );
        }
    }
    let (first, last) = (
        chain.first().expect("nonempty"),
        chain.last().expect("nonempty"),
    );
    let _ = write!(
        out,
        " :\n    {}\n      = {} := by\n",
        names.diagram(first),
        names.diagram(last)
    );
    if proof.steps.is_empty() {
        out.push_str("  rfl\n");
    } else {
        // The laws of the braiding that the proof uses, each proved once.
        let used: BTreeSet<usize> = proof
            .steps
            .iter()
            .filter_map(|s| match s {
                Step::Rule { rule, .. } if hypotheses[*rule].is_none() => Some(*rule),
                _ => None,
            })
            .collect();
        for rule in &used {
            let _ = writeln!(
                out,
                "  have b_{rule} :\n      {}\n        = {} := {}",
                names.diagram(&rules[*rule].lhs),
                names.diagram(&rules[*rule].rhs),
                builtin_proof(&names, &rules[*rule])?
            );
        }
        // One exchange lemma per exchange step.
        for (i, (step, focus)) in proof.steps.iter().zip(&foci).enumerate() {
            if let Step::Exchange { at } = step {
                let (_, _, lemma) = exchange(&names, &chain[i], *at, focus);
                let _ = writeln!(out, "  have e_{i} := {lemma}");
            }
        }
        out.push_str("  calc ");
        for (i, (step, focus)) in proof.steps.iter().zip(&foci).enumerate() {
            let (before, after) = (&chain[i], &chain[i + 1]);
            let (inner_before, inner_after, rewrite) = match step {
                Step::Exchange { at } => {
                    let (b, a, _) = exchange(&names, before, *at, focus);
                    (b, a, format!("e_{i}"))
                }
                Step::Rule { rule, reversed, .. } => {
                    let (lhs, rhs) = (
                        names.diagram(&rules[*rule].lhs),
                        names.diagram(&rules[*rule].rhs),
                    );
                    let h = hypotheses[*rule]
                        .clone()
                        .unwrap_or_else(|| format!("b_{rule}"));
                    if *reversed {
                        (rhs, lhs, format!("← {h}"))
                    } else {
                        (lhs, rhs, h)
                    }
                }
            };
            let middle_before = names.focused(
                before,
                focus.at,
                focus.before,
                &focus.left,
                &inner_before,
                &focus.right,
            );
            let middle_after = names.focused(
                after,
                focus.at,
                focus.after,
                &focus.left,
                &inner_after,
                &focus.right,
            );
            let head = if i == 0 {
                names.diagram(before)
            } else {
                "_".to_string()
            };
            let indent = if i == 0 { "" } else { "    " };
            let _ = writeln!(
                out,
                "{indent}{head}\n        = {middle_before} := by monoidal"
            );
            let _ = writeln!(out, "    _ = {middle_after} := by rw [{rewrite}]");
            let _ = writeln!(out, "    _ = {} := by monoidal", names.diagram(after));
        }
    }
    let _ = writeln!(out, "\n#print axioms {theorem}");

    let hilbert_names = Names {
        signature,
        unit: "𝟙_ MatCat",
        objects: names.objects.clone(),
        generators: names.generators.clone(),
    };
    let hilbert_theorem = format!("{theorem}_hilbert");
    let _ = write!(out, "\ntheorem {hilbert_theorem}");
    if !hilbert_names.objects.is_empty() {
        let _ = write!(out, "\n    ({} : MatCat)", hilbert_names.objects.join(" "));
    }
    for (g, generator) in signature.generators.iter().enumerate() {
        let _ = write!(
            out,
            "\n    ({} : {} ⟶ {})",
            hilbert_names.generators[g],
            hilbert_names.atom(&generator.dom),
            hilbert_names.atom(&generator.cod)
        );
    }
    for (rule, hypothesis) in rules.iter().zip(&hypotheses) {
        if let Some(h) = hypothesis {
            let _ = write!(
                out,
                "\n    ({h} :\n      {}\n        = {})",
                hilbert_names.diagram(&rule.lhs),
                hilbert_names.diagram(&rule.rhs)
            );
        }
    }
    let _ = write!(
        out,
        " :\n    {}\n      = {} :=\n  {theorem} (C := WeylLib.CoreDiagramBridge.MatCat)",
        hilbert_names.diagram(first),
        hilbert_names.diagram(last)
    );
    for obj in &hilbert_names.objects {
        let _ = write!(out, " {obj}");
    }
    for gen_name in &hilbert_names.generators {
        let _ = write!(out, " {gen_name}");
    }
    for h in hypotheses.iter().flatten() {
        let _ = write!(out, " {h}");
    }
    let _ = writeln!(out, "\n\n#print axioms {hilbert_theorem}");

    Ok(DiagramExport {
        theorem,
        source: out,
        legend,
    })
}

/// For the exchange of layers `at`, `at + 1` of `diagram`: the two layers with the
/// common wires removed, before and after, and the instance of `whisker_exchange` that
/// turns the first into the second.
fn exchange(
    names: &Names,
    diagram: &Diagram,
    at: usize,
    focus: &Focus,
) -> (String, String, String) {
    let sig = names.signature;
    let (first, second) = (&diagram.layers[at], &diagram.layers[at + 1]);
    // The node that stands to the left, the wires between the two nodes, the other node.
    let left_first = second.left.len() >= first.left.len() + sig.cod(first.node).len();
    let (f, g, mid) = if left_first {
        (
            first.node,
            second.node,
            &second.left[first.left.len() + sig.cod(first.node).len()..],
        )
    } else {
        (
            second.node,
            first.node,
            &first.left[second.left.len() + sig.dom(second.node).len()..],
        )
    };
    let _ = focus;
    let (fe, ge, m) = (names.node(f), names.node(g), names.atom(mid));
    let tensor_m = |wires: &[Obj]| format!("({} ⊗ {m})", names.atom(wires));
    // whisker_exchange (f ▷ M) g : (A ⊗ M) ◁ g ≫ (f ▷ M) ▷ Z = (f ▷ M) ▷ Y ≫ (B ⊗ M) ◁ g
    let g_first = format!(
        "{} ◁ {ge} ≫ ({fe} ▷ {m}) ▷ {}",
        tensor_m(&sig.dom(f)),
        names.atom(&sig.cod(g))
    );
    let f_first = format!(
        "({fe} ▷ {m}) ▷ {} ≫ {} ◁ {ge}",
        names.atom(&sig.dom(g)),
        tensor_m(&sig.cod(f))
    );
    let lemma = format!("whisker_exchange ({fe} ▷ {m}) {ge}");
    if left_first {
        (f_first, g_first, format!("({lemma}).symm"))
    } else {
        (g_first, f_first, lemma)
    }
}

/// Have Lean check an exported proof. Returns the axioms the theorem depends on, all of
/// them standard; an error is Lean's first complaint or the list of foreign axioms.
pub fn check_proof(project: &LeanProject, export: &DiagramExport) -> Result<Vec<String>, String> {
    let audited = [export.theorem.clone(), format!("{}_hilbert", export.theorem)];
    project
        .certified_output(&export.source, &audited)?
        .axioms_of(&export.theorem)
        .ok_or_else(|| format!("missing axiom report for {}", export.theorem))
}

#[cfg(test)]
mod tests {
    use crate::string_diagram::{SearchLimits, parse_diagram, parse_theory, search};

    use super::*;

    fn prove(text: &str, limits: SearchLimits) -> Vec<(DiagramExport, usize)> {
        let theory = parse_theory(text).unwrap();
        theory
            .theorems
            .iter()
            .map(|t| {
                let proof = search(
                    &theory.signature,
                    &theory.rules,
                    None,
                    &t.lhs,
                    &t.rhs,
                    limits,
                )
                .unwrap()
                .unwrap();
                proof
                    .proves(&theory.signature, &theory.rules, &t.rhs)
                    .unwrap();
                (
                    export_proof(&theory.signature, &theory.rules, &t.name, &proof).unwrap(),
                    proof.steps.len(),
                )
            })
            .collect()
    }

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
theorem interchange : (mu * A * A) ; (A * mu) = (A * A * mu) ; (mu * A)
theorem trivial : mu = mu
";

    #[test]
    fn the_export_names_everything_and_states_the_endpoints() {
        let exports = prove(MONOID, SearchLimits::default());
        let (four, steps) = &exports[0];
        assert!(*steps >= 2);
        assert_eq!(four.theorem, "diagram_four");
        assert!(four.source.contains("(g_mu : (X_A ⊗ X_A) ⟶ X_A)"));
        assert!(four.source.contains("(g_eta : (𝟙_ C) ⟶ X_A)"));
        assert!(four.source.contains("(h_assoc :"));
        assert!(!four.source.contains("BraidedCategory C]"));
        assert!(four.source.contains("import WeylLib.CoreDiagramBridge"));
        assert!(four.source.contains("theorem diagram_four_hilbert"));
        assert!(four.source.contains("WeylLib.CoreDiagramBridge.MatCat"));
        assert!(four.source.contains("#print axioms diagram_four"));
        assert!(four.source.contains("#print axioms diagram_four_hilbert"));
        assert!(crate::lean::forbidden_word(&four.source).is_none());
        assert!(exports[3].0.source.contains("rfl"));
        // Names that are not Lean identifiers are encoded.
        assert_eq!(identifier("X_", "τ'"), "X__u03C4_u0027");
    }

    #[test]
    fn lean_accepts_the_exported_chains() {
        let project = LeanProject::discover();
        if let Some(why) = project.unavailable() {
            eprintln!("skipped: {why}");
            return;
        }
        for (export, _) in prove(MONOID, SearchLimits::default()) {
            let axioms = check_proof(&project, &export)
                .unwrap_or_else(|e| panic!("{}: {e}\n{}", export.theorem, export.source));
            assert!(
                axioms
                    .iter()
                    .all(|a| ["propext", "Classical.choice", "Quot.sound"].contains(&a.as_str())),
                "{axioms:?}"
            );
        }
        // Braided: Yang–Baxter, a crossing undone, and commutativity carried through a
        // product (μ ∘ β = μ gives μ ∘ (μ ⊗ A) ∘ (β ⊗ A) = μ ∘ (μ ⊗ A)).
        let braided = "
theory Commutative braided
object A B
generator mu : A A -> A
generator f : A -> B B
rule comm : braid[A,A] ; mu = mu
theorem yang_baxter : (braid[A,B] * A) ; (B * braid[A,A]) ; (braid[B,A] * A) = (A * braid[B,A]) ; (braid[A,A] * B) ; (A * braid[A,B])
theorem undo : (A * braid[A,B]) ; (A * unbraid[B,A]) ; (mu * B) = mu * B
theorem twisted_product : (braid[A,A] * A) ; (mu * A) ; mu = (mu * A) ; mu
theorem slide_vertex : (f * A) ; (B * braid[B,A]) ; (braid[B,A] * B) = braid[A,A] ; (A * f)
theorem slide_under : (A * f) ; (unbraid[A,B] * B) ; (B * unbraid[A,B]) = unbraid[A,A] ; (f * A)
";
        for (export, steps) in prove(braided, SearchLimits::default()) {
            assert!(steps >= 1);
            check_proof(&project, &export)
                .unwrap_or_else(|e| panic!("{}: {e}\n{}", export.theorem, export.source));
        }
    }

    #[test]
    fn lean_rejects_a_chain_with_a_wrong_hypothesis() {
        let project = LeanProject::discover();
        if project.unavailable().is_some() {
            return;
        }
        // Export a correct proof, then weaken the associativity hypothesis in the text:
        // the rewrite no longer applies and Lean says so.
        let (export, _) = prove(MONOID, SearchLimits::default()).remove(0);
        let theory = parse_theory(MONOID).unwrap();
        let wrong = parse_diagram(&theory.signature, "(A * mu) ; mu").unwrap();
        let names = Names {
            signature: &theory.signature,
            unit: "𝟙_ C",
            objects: vec!["X_A".to_string()],
            generators: vec!["g_mu".to_string(), "g_eta".to_string()],
        };
        let lhs = names.diagram(&theory.rules[0].lhs);
        let tampered = DiagramExport {
            source: export.source.replacen(
                &format!("(h_assoc :\n      {lhs}"),
                &format!("(h_assoc :\n      {}", names.diagram(&wrong)),
                1,
            ),
            ..export.clone()
        };
        assert_ne!(tampered.source, export.source);
        assert!(check_proof(&project, &tampered).is_err());
    }
}
