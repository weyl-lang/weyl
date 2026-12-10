//! The state side: states, sets of states and functionals on states built from a
//! Hamiltonian-context term. `ω` is first-class (`Ty::State`); a response records the
//! state and the Hamiltonian it is stationary for, a moment cone is the set of states
//! stationary under `H` in a sector, and a correlator is a functional `ω(O…)`.
//! Theory morphisms (`scaling_limit`) live in `morphism`. Grades are synthesized
//! from the inputs.
use super::Elaborator;
use super::symmetry::TensorQuantity;
use crate::hir::{Expr, ExprId, GivenDecl, GivenIdentity, Item, ItemId, StateExpr};
use smol_str::SmolStr;
use weyl_syntax::{DiagCode, Diagnostic, Span, SyntaxElement, SyntaxKind, SyntaxNode, TokenKind};
use weyl_types::{
    CovTy, Err, ErrLattice, FunctionalTy, Herm, Kind, Quantity, Reciprocity, ResponsePart, Slot,
    StateTy, TensorTy, Ty, Typed,
};

pub(super) fn carrier(desc: &str) -> Option<(Kind, Ty)> {
    let ty = match desc {
        "amplitude" => CovTy::Amplitude,
        "loop integral" => CovTy::LoopIntegral,
        "ibp relation" => CovTy::IbpRelation,
        "correlator" => return Some((Kind::State, Ty::Functional(FunctionalTy::Correlator))),
        _ => return None,
    };
    Some((Kind::Covariant, Ty::Cov(ty)))
}

pub(super) fn response_clause(desc: &str) -> Option<&str> {
    std::iter::once(desc)
        .chain(desc.match_indices(',').map(|(at, _)| &desc[at + 1..]))
        .map(str::trim)
        .find(|clause| clause.split_whitespace().take(2).eq(["response", "of"]))
}

/// The part of a response a description clause names: `T-odd part` or `T-even part`.
fn part_clause(clause: &str) -> Option<ResponsePart> {
    match clause.trim() {
        "T-odd part" | "𝒯-odd part" => Some(ResponsePart::TOdd),
        "T-even part" | "𝒯-even part" => Some(ResponsePart::TEven),
        _ => None,
    }
}

/// The part a declaration names in one of its comma-separated clauses.
pub(super) fn declared_part(desc: &str) -> Option<ResponsePart> {
    desc.split(',').find_map(part_clause)
}

/// The response clause of a declaration, with a part clause written before it
/// (`charge conductivity, T-even part, response of …`) moved after it.
pub(super) fn response_declaration(desc: &str) -> Option<String> {
    let clause = response_clause(desc)?;
    let before = &desc[..desc.len() - clause.len()];
    let mut out = clause.to_owned();
    if let Some(part) = before
        .split(',')
        .map(str::trim)
        .find(|c| part_clause(c).is_some())
    {
        out.push_str(", ");
        out.push_str(part);
    }
    Some(out)
}

/// How a response observable relates to the observable whose field drives it, by their
/// canonical physical identity.
fn reciprocity(a: &Observable, b: &Observable) -> Reciprocity {
    match (a.key.as_str(), b.key.as_str()) {
        (x, y) if x == y => Reciprocity::Same,
        ("electric polarization", "electric current")
        | ("electric current", "electric polarization") => Reciprocity::Derivative,
        _ => Reciprocity::Unrelated,
    }
}

struct Observable {
    name: SmolStr,
    /// The physical identity: aliases of one observable share it, and a declared name
    /// with a physical description takes that description's.
    key: SmolStr,
    tensor: TensorTy,
    fixed: Option<u8>,
    err: Err,
}

fn physical_observable(name: &str) -> Option<Observable> {
    // The field in a Kubo response is the vector potential, `E = −∂ₜA`, which couples to
    // the electric current: "electric field" names the current as the driven observable.
    let (key, tensor, fixed) = match name {
        "electric current" | "charge current" | "electric field" => {
            ("electric current", TensorTy::current(), None)
        }
        "spin current" => ("spin current", TensorTy::spin_current(), None),
        "x-spin current" => ("spin current", TensorTy::spin_current(), Some(0)),
        "y-spin current" => ("spin current", TensorTy::spin_current(), Some(1)),
        "z-spin current" => ("spin current", TensorTy::spin_current(), Some(2)),
        "magnetization" | "spin density" | "spin polarization" => {
            ("spin density", TensorTy::spin(), None)
        }
        "electric polarization" => (name, TensorTy::new([Slot::Polar]), None),
        "orbital moment" => (name, TensorTy::new([Slot::Axial]), None),
        _ => return None,
    };
    Some(Observable {
        name: key.into(),
        key: key.into(),
        tensor,
        fixed,
        err: Err::exact(),
    })
}

impl Elaborator {
    fn observable(&self, name: &str) -> Option<Observable> {
        let Some(info) = self.module.symbols.get(name) else {
            // Free indices label tensor slots. An explicitly declared name such
            // as J_a takes precedence over indexing an observable named J.
            if let Some((base, indices)) = name.rsplit_once('_')
                && !indices.is_empty()
                && indices.chars().all(char::is_alphabetic)
            {
                let observable = self.observable(base)?;
                return (indices.chars().count() == observable.tensor.slots.len())
                    .then_some(observable);
            }
            return physical_observable(name);
        };
        let typed = self.module.types.named_types.get(name);
        let err = typed.map_or_else(Err::exact, |t| t.err.clone());
        if let Item::Given(g) = &self.module.items[info.item] {
            let desc = match &g.identity {
                GivenIdentity::Physical { description, .. } | GivenIdentity::Other(description) => {
                    Some(description.as_str())
                }
                _ => None,
            };
            if let Some(mut observable) = desc.and_then(physical_observable) {
                observable.name = name.into();
                observable.err = err;
                return Some(observable);
            }
        }
        let tensor = if let Some(q) = self.tensor_quantities.iter().find(|q| q.name == name) {
            let Quantity::Expectation(tensor) = &q.quantity else {
                return None;
            };
            tensor.clone()
        } else if let Some(op) = typed.and_then(|t| t.ty.as_op()) {
            TensorTy::from_strict(&self.module.interner.get_op(op).reps.spacetime)
        } else if matches!(&self.module.items[info.item], Item::Given(GivenDecl {
            identity: GivenIdentity::Other(desc), ..
        }) if desc == "operator")
        {
            TensorTy::scalar()
        } else if typed.is_some_and(|t| matches!(t.ty, Ty::Scalar(_))) || info.is_generator {
            self.module
                .types
                .named_strict
                .get(name)
                .map(TensorTy::from_strict)
                .unwrap_or_else(TensorTy::scalar)
        } else {
            return None;
        };
        Some(Observable {
            name: name.into(),
            key: name.into(),
            tensor,
            fixed: None,
            err,
        })
    }

    /// Type the response of `a` to the field coupling to `b` in `state`, and register it
    /// as a tensor quantity for the selection rules.
    fn response_quantity(
        &mut self,
        name: &SmolStr,
        description: &str,
        a: Observable,
        b: Observable,
        state: &str,
        part: ResponsePart,
    ) -> Result<Typed, String> {
        let Some(declared) = self.symmetric_states.iter().rev().find(|st| {
            st.name == state
                && self
                    .module
                    .symbols
                    .get(&st.group)
                    .is_some_and(|group| group.kind == Kind::Group)
        }) else {
            return Err(format!(
                "response requires a state invariant under a declared group, got `{state}`"
            ));
        };
        let hamiltonian = declared.equilibrium_of.clone();
        let mut fixed = Vec::new();
        if let Some(axis) = a.fixed {
            fixed.push((0, axis));
        }
        if let Some(axis) = b.fixed {
            fixed.push((a.tensor.slots.len(), axis));
        }
        let quantity = Quantity::Response {
            reciprocity: reciprocity(&a, &b),
            part,
            response: a.tensor,
            field: b.tensor,
        };
        self.tensor_quantities.push(TensorQuantity {
            name: name.clone(),
            base: name.split('_').next().unwrap_or(name).into(),
            state: state.into(),
            fixed,
            quantity: quantity.clone(),
            description: description.into(),
        });
        Ok(Typed::new(
            Ty::Functional(FunctionalTy::Response {
                quantity,
                state: state.into(),
                hamiltonian,
            }),
            a.err.join(&b.err),
        ))
    }

    /// `given χ : response of J to F in ρ`. A declaration has no operand expressions,
    /// so the operands are declared or physical names.
    fn response(&mut self, name: &SmolStr, clause: &str) -> Result<Typed, String> {
        let mut clauses = clause.split(',');
        let head = clauses.next().unwrap_or_default().trim();
        let mut part = ResponsePart::Full;
        for extra in clauses {
            part = part_clause(extra).ok_or_else(|| {
                format!(
                    "unknown response clause `{}`; expected `T-odd part` or `T-even part`",
                    extra.trim()
                )
            })?;
        }
        let parsed = head
            .strip_prefix("response of ")
            .and_then(|rest| rest.split_once(" to "))
            .and_then(|(a, rest)| rest.rsplit_once(" in ").map(|(b, state)| (a, b, state)));
        let (observable, field, state) = parsed.ok_or("expected `response of J to F in ρ`")?;
        let a = self
            .observable(observable)
            .ok_or_else(|| format!("unknown response observable `{observable}`"))?;
        let b = self
            .observable(field)
            .ok_or_else(|| format!("unknown coupled observable `{field}`"))?;
        self.response_quantity(name, clause, a, b, state, part)
    }

    pub(super) fn elaborate_response_given(&mut self, id: ItemId, span: Span) {
        let Item::Given(GivenDecl {
            names,
            identity: GivenIdentity::Response { clause },
            ..
        }) = self.module.items[id].clone()
        else {
            return;
        };
        let clause = clause.split_whitespace().collect::<Vec<_>>().join(" ");
        for name in names {
            match self.response(&name, &clause) {
                Ok(t) => self.module.types.set_item(id, name, t),
                Err(msg) => self.construction_error(msg, span),
            }
        }
    }

    pub(super) fn construction_error(&mut self, msg: String, span: Span) {
        self.diagnostics.push(
            Diagnostic::error(DiagCode::E0101, msg)
                .with_primary_label(span, "ill-typed state construction or theory morphism"),
        );
    }

    /// A term operand in its source formalism: a declared name keeps its declared type;
    /// any other expression is elaborated by the ordinary rules.
    fn operand_term(&mut self, node: &SyntaxNode) -> Result<(ExprId, Typed), String> {
        let text = operand_text(node);
        let span = node.span(self.file);
        if let Some(typed) = self.module.types.named_types.get(text.as_str()).cloned() {
            let id = self.alloc_expr(Expr::ScalarRef(text.into()), span);
            self.module.types.set_expr(id, typed.clone());
            return Ok((id, typed));
        }
        let inner = node
            .children()
            .into_iter()
            .next()
            .filter(|n| n.kind() != SyntaxKind::NameRef)
            .ok_or_else(|| format!("unknown name `{text}`"))?;
        // Indices on a construction operand label tensor slots; they are not summed.
        let tracking = std::mem::replace(&mut self.track_free_indices, false);
        let id = self.elaborate_expr(&inner);
        self.track_free_indices = tracking;
        let typed = self
            .module
            .types
            .get_expr(id)
            .cloned()
            .ok_or_else(|| format!("`{text}` has no type"))?;
        Ok((id, typed))
    }

    /// A response operand: a declared or physical observable by name, or an operator or
    /// scalar expression whose tensor structure comes from its strict indices.
    fn operand_observable(&mut self, node: &SyntaxNode) -> Result<(ExprId, Observable), String> {
        let text = operand_text(node);
        if let Some(observable) = self.observable(&text) {
            let span = node.span(self.file);
            let expr = if physical_observable(&text).is_some()
                && self.module.symbols.get(&text).is_none()
            {
                Expr::Phrase(text)
            } else {
                Expr::ScalarRef(text.as_str().into())
            };
            let id = self.alloc_expr(expr, span);
            if let Some(typed) = self
                .module
                .types
                .named_types
                .get(observable.name.as_str())
                .cloned()
            {
                self.module.types.set_expr(id, typed);
            }
            return Ok((id, observable));
        }
        let (id, typed) = self
            .operand_term(node)
            .map_err(|_| format!("unknown observable `{text}`"))?;
        let tensor = if let Some(op) = typed.ty.as_op() {
            TensorTy::from_strict(&self.module.interner.get_op(op).reps.spacetime)
        } else if matches!(typed.ty, Ty::Scalar(_)) {
            TensorTy::from_strict(&self.strict_of(id))
        } else {
            return Err(format!("`{text}` is not an observable"));
        };
        Ok((
            id,
            Observable {
                name: text.as_str().into(),
                key: text.into(),
                tensor,
                fixed: None,
                err: typed.err,
            },
        ))
    }

    fn moment_cone(&self, h: &str, typed: &Typed, sector: &str) -> Result<Typed, String> {
        if !self
            .module
            .symbols
            .get(sector)
            .is_some_and(|s| s.kind == Kind::Sector)
        {
            return Err(format!("unknown sector `{sector}`"));
        }
        let op = typed
            .ty
            .as_op()
            .map(|id| self.module.interner.get_op(id))
            .or_else(|| typed.ty.as_model().map(|m| &m.op))
            .filter(|op| op.herm == Herm::Herm)
            .ok_or_else(|| format!("moment_cone requires a Hermitian Hamiltonian, got `{h}`"))?;
        Ok(Typed::new(
            Ty::States(StateTy {
                algebra: Some(op.alg),
                stationary: Some(h.into()),
                sector: Some(sector.into()),
                ..StateTy::default()
            }),
            typed.err.clone(),
        ))
    }

    fn construction(&mut self, node: &SyntaxNode, name: &SmolStr) -> Result<(Expr, Typed), String> {
        let elements = node.significant_children();
        let mut head = String::new();
        let mut parts = Vec::new();
        for element in &elements {
            match element {
                SyntaxElement::Token(t) if parts.is_empty() && t.kind() != TokenKind::KwOf => {
                    head.push_str(t.text());
                }
                SyntaxElement::Token(t) => parts.push(Part::Word(t.text())),
                SyntaxElement::Node(n) if n.kind() == SyntaxKind::BridgeOperand => {
                    parts.push(Part::Operand(n));
                }
                SyntaxElement::Node(_) => {
                    return Err("malformed state construction or theory morphism".into());
                }
            }
        }
        // Names of declared sectors, states, families, and Lean theorems.
        let name_of = |n: &SyntaxNode| {
            let text = operand_text(n);
            (!text.contains(' ')).then_some(text)
        };
        use Part::{Operand as O, Word as W};
        match (head.as_str(), parts.as_slice()) {
            ("moment_cone", [W("of"), O(h), W("in"), W("sector"), O(s)]) => {
                let sector = name_of(s).ok_or("a sector is named by an identifier")?;
                let (hamiltonian, typed) = self.operand_term(h)?;
                let typed = self.moment_cone(&operand_text(h), &typed, &sector)?;
                Ok((
                    Expr::State(StateExpr::MomentCone {
                        hamiltonian,
                        sector: sector.into(),
                    }),
                    typed,
                ))
            }
            ("response", [W("of"), O(a), W("to"), O(b), W("in"), O(st)]) => {
                let state = name_of(st).ok_or("a state is named by an identifier")?;
                let (observable, a) = self.operand_observable(a)?;
                let (field, b) = self.operand_observable(b)?;
                let description = node
                    .trimmed_text()
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ");
                let typed =
                    self.response_quantity(name, &description, a, b, &state, ResponsePart::Full)?;
                Ok((
                    Expr::State(StateExpr::Response {
                        observable,
                        field,
                        state: state.into(),
                    }),
                    typed,
                ))
            }
            ("fourier" | "inverse_fourier", [W("of"), O(h)]) => {
                use crate::hir::FourierDirection::{ToMomentum, ToReal};
                let direction = if head == "fourier" {
                    ToMomentum
                } else {
                    ToReal
                };
                let source = name_of(h).ok_or("expected a named quadratic Hamiltonian")?;
                let (morphism, typed) = self.fourier_morphism(name, &source, direction)?;
                Ok((Expr::Morphism(morphism), typed))
            }
            ("scaling_limit", [W("of"), O(m), rest @ ..]) => {
                let model = name_of(m).ok_or("a lattice model is named by an identifier")?;
                let (morphism, typed) = self.scaling_limit_morphism(&model, rest)?;
                Ok((Expr::Morphism(morphism), typed))
            }
            _ => Err(format!(
                "invalid state construction or theory morphism `{}`",
                node.trimmed_text()
            )),
        }
    }

    /// `moment_cone …`, `response …` (state side) or `scaling_limit …` (theory morphism).
    pub(super) fn elaborate_construction(&mut self, node: &SyntaxNode, name: &SmolStr) -> ExprId {
        let span = node.span(self.file);
        match self.construction(node, name) {
            Ok((expr, typed)) => {
                let id = self.alloc_expr(expr, span);
                self.module.types.set_expr(id, typed);
                id
            }
            Err(msg) => {
                self.construction_error(msg, span);
                self.alloc_expr(Expr::Phrase(node.trimmed_text()), span)
            }
        }
    }
}

pub(super) enum Part<'a> {
    Word(&'a str),
    Operand(&'a SyntaxNode),
}

/// Operand source text without comments, with whitespace runs collapsed.
pub(super) fn operand_text(node: &SyntaxNode) -> String {
    let raw: String = node
        .descendants_tokens()
        .iter()
        .filter(|t| t.kind() != TokenKind::Comment)
        .map(|t| t.text().to_owned())
        .collect();
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ElaborateResult, elaborate_with_scaling_proofs};
    use weyl_syntax::{FileId, parse};

    fn check(src: &str) -> ElaborateResult {
        let parsed = parse(src, FileId(0));
        assert!(parsed.is_ok(), "{:?}", parsed.diagnostics);
        // Model the verifier boundary. Only this particular proposition is proven.
        elaborate_with_scaling_proofs(&parsed.syntax(), FileId(0), |data, theorem| {
            data == "Critical.Ising" && theorem == "IsingLimit"
        })
    }

    fn state_of<'a>(result: &'a ElaborateResult, name: &str) -> &'a StateExpr {
        let body = result
            .module
            .items
            .iter()
            .find_map(|(_, item)| match item {
                Item::Define(d) if d.name == name => Some(d.body),
                _ => None,
            })
            .expect("definition");
        let Expr::State(state) = &result.module.exprs[body] else {
            panic!("`{name}` is not a state construction")
        };
        state
    }

    fn name_at(result: &ElaborateResult, id: ExprId) -> String {
        match &result.module.exprs[id] {
            Expr::ScalarRef(name) => name.to_string(),
            Expr::Phrase(text) => text.clone(),
            other => panic!("unexpected operand {other:?}"),
        }
    }

    #[test]
    fn moment_cone_resolves_algebra_hamiltonian_and_sector() {
        let src = "given Λ : square lattice\ngiven σ : qubit on edges(Λ)\n\
                   define H ≔ σᶻ_l\ngiven S : sector\ndefine K ≔ moment_cone of H in sector S";
        let result = check(src);
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        let types = &result.module.types.named_types;
        let Ty::States(cone) = &types["K"].ty else {
            panic!("expected cone")
        };
        assert_eq!(
            (cone.stationary.as_deref(), cone.sector.as_deref()),
            (Some("H"), Some("S"))
        );
        assert!(!cone.equilibrium);
        assert_eq!(
            cone.algebra.unwrap(),
            result
                .module
                .interner
                .get_op(types["H"].ty.as_op().unwrap())
                .alg
        );
        let StateExpr::MomentCone {
            hamiltonian,
            sector,
        } = state_of(&result, "K")
        else {
            panic!("expected cone construction")
        };
        assert_eq!(
            (name_at(&result, *hamiltonian).as_str(), sector.as_str()),
            ("H", "S")
        );
        assert!(types["K"].err.is_exact());
        for invalid in [
            src.replace("in sector S", "in sector Λ"),
            src.replace("of H", "of S"),
        ] {
            assert!(
                check(&invalid)
                    .diagnostics
                    .iter()
                    .any(|d| d.code == DiagCode::E0101)
            );
        }
    }

    #[test]
    fn declared_response_observables_select_by_identity_and_representation() {
        let src = "given G : spin group generated by [𝒯_s ‖ 𝒯_r]\n\
                   given ρ : equilibrium state invariant under G\n\
                   given J_a, F_b : polar vector, T-odd\n\
                   given χ_ij : response of J_a to F_b in ρ\n\
                   define κ_ij ≔ response of J_a to J_a in ρ\n\
                   claim χ_[xy] : allowed\nclaim κ_[xy] = 0";
        let result = check(src);
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        for (name, same) in [
            ("χ_ij", Reciprocity::Unrelated),
            ("κ_ij", Reciprocity::Same),
        ] {
            let t = &result.module.types.named_types[name];
            let Ty::Functional(FunctionalTy::Response {
                quantity: Quantity::Response { reciprocity, .. },
                state,
                hamiltonian,
            }) = &t.ty
            else {
                panic!("expected response")
            };
            assert_eq!(*reciprocity, same);
            assert_eq!((state.as_str(), hamiltonian), ("ρ", &None));
            assert!(t.err.is_exact());
        }
        let indexed = src
            .replace("given J_a, F_b", "given J, F")
            .replace("to J_a", "to J_b");
        let indexed = check(&indexed);
        assert!(indexed.diagnostics.is_empty(), "{:?}", indexed.diagnostics);
        assert!(
            check(&src.replace("χ_[xy] : allowed", "χ_[xy] = 0"))
                .diagnostics
                .iter()
                .any(|d| d.code == DiagCode::E0530)
        );
        for invalid in [
            src.replace("to F_b", "to Missing"),
            src.replace("in ρ", "in Missing"),
        ] {
            assert!(
                check(&invalid)
                    .diagnostics
                    .iter()
                    .any(|d| d.code == DiagCode::E0101)
            );
        }
    }

    #[test]
    fn response_resolves_a_defined_operator_and_retains_its_grade() {
        let result = check(
            "given G : spin group generated by [E ‖ E]\n\
            given ρ : equilibrium state invariant under G\ngiven σ : qubit on edges(Λ)\n\
            given p : energy ± σ from instrument\ndefine J ≔ p σᶻ_l\n\
            R ≔ response of J to electric field in ρ",
        );
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        let types = &result.module.types.named_types;
        assert!(matches!(
            &types["R"].ty,
            Ty::Functional(FunctionalTy::Response { .. })
        ));
        let Ty::State(rho) = &types["ρ"].ty else {
            panic!("declared state is not a state")
        };
        assert!(rho.equilibrium && rho.invariant.as_deref() == Some("G"));
        let StateExpr::Response {
            observable,
            field,
            state,
        } = state_of(&result, "R")
        else {
            panic!("expected response construction")
        };
        assert_eq!(
            (
                name_at(&result, *observable).as_str(),
                name_at(&result, *field).as_str(),
                state.as_str()
            ),
            ("J", "electric field", "ρ")
        );
        assert_eq!(types["R"].err, types["p"].err);
        assert!(!types["R"].err.is_exact());
    }

    #[test]
    fn carrier_declarations_round_trip_and_require_explicit_constructions() {
        let result = check(
            "given A : amplitude\ngiven I : loop integral\n\
            given B : IBP relation\ngiven G : correlator\ndefine X ≔ G * A",
        );
        assert!(result.diagnostics.iter().any(|d| d.code == DiagCode::E0101));
        for (name, expected) in [
            ("A", Ty::Cov(CovTy::Amplitude)),
            ("I", Ty::Cov(CovTy::LoopIntegral)),
            ("B", Ty::Cov(CovTy::IbpRelation)),
            ("G", Ty::Functional(FunctionalTy::Correlator)),
        ] {
            let t = &result.module.types.named_types[name];
            assert_eq!(t.ty, expected);
            let data = serde_json::to_string(t).unwrap();
            assert_eq!(serde_json::from_str::<Typed>(&data).unwrap(), *t);
        }
    }
}
