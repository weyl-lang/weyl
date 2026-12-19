//! Tensor-network programs: `StringNetPEPS`, `GInjectivePEPS`, `LUCircuit` and the claims
//! about them, read from the declarations of a module.
//!
//! [`recognise`] gives every statement its meaning as a [`TensorStatement`]; the exact
//! contractions that decide the claims are run by the compiler driver.

use std::collections::BTreeSet;

use smol_str::SmolStr;
use weyl_syntax::{DiagCode, Diagnostic, Span};

use crate::cohomology_model::applied;
use crate::elaborate::incremental::ModelSteps;
use crate::hir::{
    ClaimKind, DefineDecl, DefinitionForm, FusionCategoryExpr, GivenIdentity, HirModule, Item,
    LatticeCell, LatticeGeometry, LatticeSpec, LatticeSurface, Operator, Property, Script, Term,
};
use crate::lattice::Extent;

/// A fusion category as a tensor-network statement names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Category {
    Fibonacci,
    /// `Vec(G)`.
    Pointed(SmolStr),
    /// `Vec_G^ω`: `Vec(G)` with the associator of the generator of `H³(G, U(1))`.
    Twisted(SmolStr),
    /// A category declared under this name.
    Named(SmolStr),
}

impl std::fmt::Display for Category {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fibonacci => f.write_str("Fibonacci"),
            Self::Pointed(group) => write!(f, "Vec({group})"),
            Self::Twisted(group) => write!(f, "Vec_{group}^ω"),
            Self::Named(name) => f.write_str(name),
        }
    }
}

/// A matrix product operator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mpo {
    /// One defined under this name.
    Named(SmolStr),
    /// `O[τ]`: the member of a family at a simple object.
    Member { family: SmolStr, label: SmolStr },
}

impl std::fmt::Display for Mpo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Named(name) => f.write_str(name),
            Self::Member { family, label } => write!(f, "{family}[{label}]"),
        }
    }
}

/// An operator on the qubits of a circuit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LocalOperator {
    /// One defined under this name.
    Named(SmolStr),
    Sum(Vec<LocalOperator>),
    Product(Vec<LocalOperator>),
    /// `scale(2, X(0))`.
    Scale(i64, Box<LocalOperator>),
    /// `CNOT(0, 1)`: a gate on the sites listed.
    Gate {
        name: SmolStr,
        sites: Vec<u32>,
    },
}

impl std::fmt::Display for LocalOperator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let joined = |f: &mut std::fmt::Formatter<'_>, parts: &[LocalOperator], by: &str| {
            for (at, part) in parts.iter().enumerate() {
                if at > 0 {
                    f.write_str(by)?;
                }
                write!(f, "{part}")?;
            }
            Ok(())
        };
        match self {
            Self::Named(name) => f.write_str(name),
            Self::Sum(terms) => joined(f, terms, " + "),
            Self::Product(factors) => joined(f, factors, " * "),
            Self::Scale(by, operator) => write!(f, "scale({by}, {operator})"),
            Self::Gate { name, sites } => {
                let sites: Vec<String> = sites.iter().map(u32::to_string).collect();
                write!(f, "{name}({})", sites.join(", "))
            }
        }
    }
}

/// A topological phase named by its anyon theory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Phase {
    /// `D(G)`.
    Double(SmolStr),
    /// `D^ω(G)`.
    TwistedDouble(SmolStr),
}

impl std::fmt::Display for Phase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Double(group) => write!(f, "D({group})"),
            Self::TwistedDouble(group) => write!(f, "D^ω({group})"),
        }
    }
}

/// What `O… pulls through A` is claimed of.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pulled {
    /// `O_a`: every member of the family.
    Family(SmolStr),
    One(Mpo),
}

impl std::fmt::Display for Pulled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Family(family) => write!(f, "{family}_a"),
            Self::One(mpo) => write!(f, "{mpo}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorClaim {
    PullsThrough {
        operator: Pulled,
        tensor: SmolStr,
    },
    GInjective(SmolStr),
    /// `O_a O_b = Σ_c N_ab^c O_c` of the family `O`.
    MpoFusion(SmolStr),
    /// `PEPS(𝒞) is ground state of LevinWen(𝒟, Λ)`.
    GroundState {
        state: Category,
        hamiltonian: Category,
        lattice: SmolStr,
    },
    /// `class of MPO(𝒞) in H³(G, U(1)) = [k]`.
    Class {
        category: Category,
        group: SmolStr,
        class: Vec<u32>,
    },
    /// `cylinder degeneracy of A with boundaries K, K′ = n`, or the `double coset rank`.
    BoundaryRank {
        degeneracy: bool,
        tensor: SmolStr,
        boundaries: [SmolStr; 2],
        expected: usize,
    },
    Inequivalent(Phase, Phase),
    /// `U : depth d unitary`.
    Depth {
        circuit: SmolStr,
        depth: u32,
    },
    /// `U H U† = H′`.
    Conjugation {
        circuit: SmolStr,
        operator: LocalOperator,
        image: LocalOperator,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorStatement {
    Category {
        name: SmolStr,
        category: Category,
    },
    /// A honeycomb lattice on a torus.
    Torus {
        name: SmolStr,
        circumference: u32,
        height: u32,
    },
    /// `A, O ≔ StringNetPEPS(𝒞)`: the tensor and its family of MPOs.
    Peps {
        tensor: SmolStr,
        mpos: SmolStr,
        category: Category,
    },
    GInjective {
        name: SmolStr,
        group: SmolStr,
    },
    /// `perturb(O[τ], 2)`.
    Perturbed {
        name: SmolStr,
        mpo: Mpo,
        scale: i64,
    },
    Circuit {
        name: SmolStr,
        layers: Vec<Vec<LocalOperator>>,
    },
    /// `K ≔ {0, 1}`: a boundary subgroup by the labels of its elements.
    Subgroup {
        name: SmolStr,
        elements: Vec<u32>,
    },
    Operator {
        name: SmolStr,
        operator: LocalOperator,
    },
    Claim(TensorClaim),
}

/// The tensor-network statements of a module.
#[derive(Debug, Clone, Default)]
pub struct TensorModel {
    pub active: bool,
    pub statements: Vec<(TensorStatement, Span)>,
    pub diagnostics: Vec<Diagnostic>,
}

/// A term as one word, the way a tensor or a group is named: `A_ds`, `ℤ₂×ℤ₂`.
fn spelled(term: &Term) -> SmolStr {
    term.to_string()
        .split_whitespace()
        .collect::<String>()
        .into()
}

fn signed(term: &Term) -> Option<i64> {
    match term {
        Term::Negate(inner) => Some(-i64::try_from(inner.integer()?).ok()?),
        _ => i64::try_from(term.integer()?).ok(),
    }
}

fn label(term: &Term) -> Option<u32> {
    u32::try_from(term.integer()?).ok()
}

/// `X_a`: the family `X` and its index `a`.
fn indexed(term: &Term) -> Option<(SmolStr, &Term)> {
    let Term::Scripted { base, scripts } = term else {
        return None;
    };
    let (Script::Sub(index), rest) = scripts.split_last()? else {
        return None;
    };
    let [index] = index.as_slice() else {
        return None;
    };
    let family = if rest.is_empty() {
        spelled(base)
    } else {
        spelled(&Term::Scripted {
            base: base.clone(),
            scripts: rest.to_vec(),
        })
    };
    Some((family, index))
}

fn phase(term: &Term) -> Result<Phase, String> {
    if let Some([group]) = applied(term, "D") {
        return Ok(Phase::Double(spelled(group)));
    }
    if let Term::Apply {
        head,
        square: false,
        args,
    } = term
        && let Term::Scripted { base, scripts } = head.as_ref()
        && base.is_name("D")
        && matches!(scripts.as_slice(), [Script::Sup(twist)] if matches!(twist.as_slice(), [t] if t.is_name("ω")))
        && let [group] = args.as_slice()
    {
        return Ok(Phase::TwistedDouble(spelled(group)));
    }
    Err(format!("unknown phase {term}"))
}

#[derive(Debug, Default, Clone)]
struct Reader {
    categories: BTreeSet<SmolStr>,
    families: BTreeSet<SmolStr>,
    mpos: BTreeSet<SmolStr>,
    circuits: BTreeSet<SmolStr>,
}

impl Reader {
    /// The names `self` has that `before` lacks.
    fn since(&self, before: &Self) -> Self {
        let new = |now: &BTreeSet<SmolStr>, then: &BTreeSet<SmolStr>| {
            now.difference(then).cloned().collect()
        };
        Self {
            categories: new(&self.categories, &before.categories),
            families: new(&self.families, &before.families),
            mpos: new(&self.mpos, &before.mpos),
            circuits: new(&self.circuits, &before.circuits),
        }
    }

    fn absorb(&mut self, names: Self) {
        self.categories.extend(names.categories);
        self.families.extend(names.families);
        self.mpos.extend(names.mpos);
        self.circuits.extend(names.circuits);
    }
}

/// What reading one statement gives: its tensor-network statements or why each is
/// rejected, and the names it declares.
type Read = (Vec<Result<TensorStatement, String>>, Reader);

impl Reader {
    fn category(&self, term: &Term) -> Option<Category> {
        match term {
            Term::Name(name) => Some(match name.as_str() {
                "Fibonacci" => Category::Fibonacci,
                _ => Category::Named(name.clone()),
            }),
            Term::Scripted { base, scripts } if base.is_name("Vec") => match scripts.as_slice() {
                [Script::Sub(group), Script::Sup(twist)] if matches!(twist.as_slice(), [t] if t.is_name("ω")) =>
                {
                    let [group] = group.as_slice() else {
                        return None;
                    };
                    Some(Category::Twisted(match group {
                        Term::Set(inner) | Term::Paren(inner) if inner.len() == 1 => {
                            spelled(&inner[0])
                        }
                        _ => spelled(group),
                    }))
                }
                _ => None,
            },
            _ => match applied(term, "Vec") {
                Some([group]) => Some(Category::Pointed(spelled(group))),
                _ => None,
            },
        }
    }

    /// Whether `term` names a category rather than an operator.
    fn is_category(&self, term: &Term) -> bool {
        match self.category(term) {
            Some(Category::Named(name)) => self.categories.contains(&name),
            Some(_) => true,
            None => false,
        }
    }

    fn mpo(&self, term: &Term) -> Result<Mpo, String> {
        let name = spelled(term);
        if self.mpos.contains(&name) {
            return Ok(Mpo::Named(name));
        }
        if let Term::Apply {
            head,
            square: true,
            args,
        } = term
            && let [label] = args.as_slice()
        {
            return Ok(Mpo::Member {
                family: spelled(head),
                label: spelled(label),
            });
        }
        match indexed(term) {
            Some((family, label)) => Ok(Mpo::Member {
                family,
                label: spelled(label),
            }),
            None => Err("write an MPO as O[label]".into()),
        }
    }

    fn operator(&self, term: &Term) -> Result<LocalOperator, String> {
        match term {
            Term::Name(name) => Ok(LocalOperator::Named(name.clone())),
            Term::Paren(inner) if inner.len() == 1 => self.operator(&inner[0]),
            Term::Binary {
                operator: Operator::Add,
                lhs,
                rhs,
            } => {
                let mut terms = match self.operator(lhs)? {
                    LocalOperator::Sum(terms) => terms,
                    other => vec![other],
                };
                terms.push(self.operator(rhs)?);
                Ok(LocalOperator::Sum(terms))
            }
            Term::Binary {
                operator: Operator::Star,
                lhs,
                rhs,
            } => {
                let mut factors = match self.operator(lhs)? {
                    LocalOperator::Product(factors) => factors,
                    other => vec![other],
                };
                factors.push(self.operator(rhs)?);
                Ok(LocalOperator::Product(factors))
            }
            Term::Apply {
                head,
                square: false,
                args,
            } => {
                if head.is_name("scale") {
                    let [by, operator] = args.as_slice() else {
                        return Err("scale(coefficient, operator) expects two arguments".into());
                    };
                    let by = signed(by).ok_or("scale coefficient must be an integer")?;
                    return Ok(LocalOperator::Scale(by, Box::new(self.operator(operator)?)));
                }
                let name = head
                    .name()
                    .ok_or_else(|| format!("unknown local operator {term}"))?;
                let sites = args
                    .iter()
                    .map(|site| label(site).ok_or_else(|| format!("invalid site {site}")))
                    .collect::<Result<_, _>>()?;
                Ok(LocalOperator::Gate {
                    name: name.into(),
                    sites,
                })
            }
            _ => Err(format!("unknown local operator {term}")),
        }
    }

    fn given(
        &mut self,
        name: &SmolStr,
        identity: &GivenIdentity,
    ) -> Result<TensorStatement, String> {
        match identity {
            GivenIdentity::FusionCategory { category, .. } => {
                self.categories.insert(name.clone());
                Ok(TensorStatement::Category {
                    name: name.clone(),
                    category: match category {
                        FusionCategoryExpr::Fibonacci => Category::Fibonacci,
                        FusionCategoryExpr::Pointed(factors) => {
                            Category::Pointed(GivenIdentity::topo_group_name(factors))
                        }
                        FusionCategoryExpr::Named(other) => Category::Named(other.clone()),
                    },
                })
            }
            GivenIdentity::Lattice(LatticeSpec {
                cell: Some(LatticeCell::Honeycomb),
                geometry:
                    LatticeGeometry::Extended {
                        surface: Some(LatticeSurface::Torus),
                        circumference,
                        height,
                        ..
                    },
                ..
            }) => {
                let positive = |what: &str, extent: &Option<Extent>| match extent {
                    Some(Extent::Fixed(n)) => u32::try_from(*n)
                        .ok()
                        .filter(|n| *n > 0)
                        .ok_or("torus circumference and height must be positive".to_string()),
                    _ => Err(format!("expected an integer torus {what}")),
                };
                Ok(TensorStatement::Torus {
                    name: name.clone(),
                    circumference: positive("circumference", circumference)?,
                    height: positive("height", height)?,
                })
            }
            other => Err(format!(
                "unsupported tensor declaration: `{name}` is {}",
                other.noun()
            )),
        }
    }

    fn define(&mut self, decl: &DefineDecl) -> Result<TensorStatement, String> {
        let names: Vec<SmolStr> = decl.heads.iter().map(spelled).collect();
        let value = match &decl.form {
            DefinitionForm::Circuit { layers } => {
                let [name] = names.as_slice() else {
                    return Err("only StringNetPEPS binds two names".into());
                };
                let layers = layers
                    .iter()
                    .map(|layer| layer.iter().map(|gate| self.operator(gate)).collect())
                    .collect::<Result<_, _>>()?;
                self.circuits.insert(name.clone());
                return Ok(TensorStatement::Circuit {
                    name: name.clone(),
                    layers,
                });
            }
            DefinitionForm::Expression(value) => value,
            _ => return Err("expected a tensor definition using ≔ or :=".into()),
        };
        if let Some(arguments) = applied(value, "StringNetPEPS") {
            let ([tensor, mpos], [category]) = (names.as_slice(), arguments) else {
                return Err("write define A, O ≔ StringNetPEPS(category)".into());
            };
            if tensor == mpos {
                return Err("write define A, O ≔ StringNetPEPS(category)".into());
            }
            let category = self
                .category(category)
                .ok_or_else(|| format!("unknown fusion category {category}"))?;
            self.families.insert(mpos.clone());
            return Ok(TensorStatement::Peps {
                tensor: tensor.clone(),
                mpos: mpos.clone(),
                category,
            });
        }
        let [name] = names.as_slice() else {
            return Err("only StringNetPEPS binds two names".into());
        };
        let name = name.clone();
        if let Some(arguments) = applied(value, "GInjectivePEPS") {
            let [group] = arguments else {
                return Err("write GInjectivePEPS(group)".into());
            };
            return Ok(TensorStatement::GInjective {
                name,
                group: spelled(group),
            });
        }
        if let Some(arguments) = applied(value, "perturb") {
            let [mpo, scale] = arguments else {
                return Err("write perturb(O[label], integer scale)".into());
            };
            let mpo = self.mpo(mpo)?;
            let scale = signed(scale).ok_or("MPO scale must be an integer")?;
            self.mpos.insert(name.clone());
            return Ok(TensorStatement::Perturbed { name, mpo, scale });
        }
        if let Term::Set(elements) = value {
            let elements = elements
                .iter()
                .map(|element| label(element).ok_or("subgroup labels must be integers"))
                .collect::<Result<_, _>>()?;
            return Ok(TensorStatement::Subgroup { name, elements });
        }
        if self.is_category(value)
            && let Some(category) = self.category(value)
        {
            self.categories.insert(name.clone());
            return Ok(TensorStatement::Category { name, category });
        }
        Ok(TensorStatement::Operator {
            name,
            operator: self.operator(value)?,
        })
    }

    /// `O_a O_b = Σ_c N_ab^c O_c`: the family `O`.
    fn fusion(&self, lhs: &Term, rhs: &Term) -> Option<SmolStr> {
        let Term::Product(factors) = lhs else {
            return None;
        };
        let [a, b] = factors.as_slice() else {
            return None;
        };
        let ((family, a), (same, b)) = (indexed(a)?, indexed(b)?);
        let Term::Big {
            product: false,
            binders,
            body: Some(body),
        } = rhs
        else {
            return None;
        };
        let ([c], Term::Product(body)) = (binders.as_slice(), body.as_ref()) else {
            return None;
        };
        let [Term::Scripted { scripts, .. }, member] = body.as_slice() else {
            return None;
        };
        let [Script::Sub(lower), Script::Sup(upper)] = scripts.as_slice() else {
            return None;
        };
        let (member_family, member_index) = indexed(member)?;
        let pair = format!("{a}{b}");
        (family == same
            && member_family == family
            && self.families.contains(&family)
            && member_index == c
            && matches!(upper.as_slice(), [upper] if upper == c)
            && matches!(lower.as_slice(), [lower] if lower.is_name(&pair)))
        .then_some(family)
    }

    fn claim(&self, clause: &ClaimKind) -> Result<TensorClaim, String> {
        let unsupported = || format!("unsupported tensor-network claim: {clause}");
        match clause {
            ClaimKind::PullThrough { operator, tensor } => Ok(TensorClaim::PullsThrough {
                operator: match indexed(operator) {
                    Some((family, _))
                        if self.families.contains(&family)
                            && !self.mpos.contains(&spelled(operator)) =>
                    {
                        Pulled::Family(family)
                    }
                    _ => Pulled::One(self.mpo(operator)?),
                },
                tensor: tensor.clone(),
            }),
            ClaimKind::Property {
                targets,
                properties,
            } => match (targets.as_slice(), properties.as_slice()) {
                ([target], [Property::GInjective]) => Ok(TensorClaim::GInjective(spelled(target))),
                ([target], [Property::DepthUnitary(depth)]) => Ok(TensorClaim::Depth {
                    circuit: spelled(target),
                    depth: *depth,
                }),
                _ => Err(unsupported()),
            },
            ClaimKind::GroundState { state, of } => {
                let Some([state]) = applied(state, "PEPS") else {
                    return Err("expected PEPS(category)".into());
                };
                let Some([hamiltonian, lattice]) = applied(of, "LevinWen") else {
                    return Err("expected LevinWen(category, lattice)".into());
                };
                let category = |term: &Term| {
                    self.category(term)
                        .ok_or_else(|| format!("unknown fusion category {term}"))
                };
                Ok(TensorClaim::GroundState {
                    state: category(state)?,
                    hamiltonian: category(hamiltonian)?,
                    lattice: spelled(lattice),
                })
            }
            ClaimKind::Class {
                of,
                cohomology,
                class,
            } => {
                let Some([category]) = applied(of, "MPO") else {
                    return Err("expected MPO(category)".into());
                };
                if cohomology.degree != 3 {
                    return Err("expected class of MPO(category) in H³(G, U(1)) = [k]".into());
                }
                Ok(TensorClaim::Class {
                    category: self
                        .category(category)
                        .ok_or_else(|| format!("unknown fusion category {category}"))?,
                    group: cohomology.group_name().into(),
                    class: class
                        .iter()
                        .map(|coordinate| {
                            coordinate
                                .parse()
                                .map_err(|_| "invalid class coordinate".to_string())
                        })
                        .collect::<Result<_, _>>()?,
                })
            }
            ClaimKind::Degeneracy {
                tensor,
                boundaries,
                value,
            }
            | ClaimKind::CosetRank {
                tensor,
                boundaries,
                value,
            } => Ok(TensorClaim::BoundaryRank {
                degeneracy: matches!(clause, ClaimKind::Degeneracy { .. }),
                tensor: tensor.clone(),
                boundaries: boundaries.clone(),
                expected: value
                    .parse()
                    .map_err(|_| format!("expected nonnegative integer, got {value}"))?,
            }),
            ClaimKind::Inequivalence { lhs, rhs } => {
                Ok(TensorClaim::Inequivalent(phase(lhs)?, phase(rhs)?))
            }
            ClaimKind::Equation {
                lhs,
                rhs,
                approx: false,
                ..
            } => {
                if let Some(family) = self.fusion(lhs, rhs) {
                    return Ok(TensorClaim::MpoFusion(family));
                }
                if let Term::Product(factors) = lhs
                    && let [
                        Term::Name(circuit),
                        inner @ ..,
                        Term::Scripted { base, scripts },
                    ] = factors.as_slice()
                    && self.circuits.contains(circuit)
                    && base.is_name(circuit)
                    && matches!(scripts.as_slice(), [Script::Dagger])
                    && !inner.is_empty()
                {
                    let mut conjugated = inner
                        .iter()
                        .map(|factor| self.operator(factor))
                        .collect::<Result<Vec<_>, _>>()?;
                    let operator = match conjugated.len() {
                        1 => conjugated.remove(0),
                        _ => LocalOperator::Product(conjugated),
                    };
                    return Ok(TensorClaim::Conjugation {
                        circuit: circuit.clone(),
                        operator,
                        image: self.operator(rhs)?,
                    });
                }
                Err(unsupported())
            }
            _ => Err(unsupported()),
        }
    }
}

/// Whether a term builds a tensor network.
fn builds_tensor(term: &Term) -> bool {
    term.contains(&|inner| {
        applied(inner, "StringNetPEPS").is_some() || applied(inner, "GInjectivePEPS").is_some()
    })
}

/// Read the tensor-network statements of a program, one step per statement; a statement
/// the edit did not reach, read against the same declared names, keeps what it read and
/// declared.
pub(crate) fn recognise(declared: &HirModule, steps: &mut ModelSteps) -> TensorModel {
    let mut out = TensorModel {
        active: declared.statements().any(|(item, _)| match item {
            Item::Define(decl) => match &decl.form {
                DefinitionForm::Circuit { .. } => true,
                DefinitionForm::Expression(term) => builds_tensor(term),
                _ => false,
            },
            Item::Claim(decl) => decl
                .clauses
                .iter()
                .any(|clause| matches!(clause, ClaimKind::Inequivalence { .. })),
            _ => false,
        }),
        ..Default::default()
    };
    if !out.active {
        return out;
    }
    let mut reader = Reader::default();
    for (id, item, span) in declared.items_in_order() {
        let stamp = format!("{item:?}{reader:?}");
        let (read, names) =
            match steps.recall::<Read>(("tensor", Some(id), 0), &[id], false, &stamp) {
                Some(read) => read,
                None => {
                    let before = reader.clone();
                    let read = reader.read(item);
                    let step = (read, reader.since(&before));
                    steps.record(("tensor", Some(id), 0), stamp, &step);
                    step
                }
            };
        reader.absorb(names);
        for statement in read {
            match statement {
                Ok(statement) => out.statements.push((statement, span)),
                Err(reason) => out.diagnostics.push(
                    Diagnostic::error(DiagCode::E0373, reason)
                        .with_primary_label(span, "exact tensor/LU check"),
                ),
            }
        }
    }
    out
}

impl Reader {
    fn read(&mut self, item: &Item) -> Vec<Result<TensorStatement, String>> {
        match item {
            Item::Given(decl) => decl
                .names
                .iter()
                .map(|name| self.given(name, &decl.identity))
                .collect(),
            Item::Define(decl) => vec![self.define(decl)],
            Item::Claim(decl) => decl
                .clauses
                .iter()
                .map(|clause| self.claim(clause).map(TensorStatement::Claim))
                .collect(),
            other => vec![Err(format!(
                "unsupported tensor-network statement: {}",
                other.noun()
            ))],
        }
    }
}
