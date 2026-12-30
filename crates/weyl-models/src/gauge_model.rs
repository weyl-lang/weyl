//! Lattice models on `Qudit<G>` for a finite group `G` given as a parameter.
//!
//! A program that declares `given G : finite group` and a basis of `ℂ[G]` on the edges of
//! an oriented lattice defines its operators from ket-bras, products over the edges at a
//! vertex, group averages and holonomy projectors. This module reads those definitions,
//! and prepares diagnostics for the editor before Lean runs:
//!
//! * **by rule**, for every `G` at once, where a typing rule applies (a group average of a
//!   representation is a projector; a sum of distinct `|k⟩⟨k|` is a projector);
//! * **on finite instances** named by a `check … for G = S₃, K ∈ subgroups(S₃)` statement,
//!   where the evaluator builds the operators in the normal form `L^h δ_k`.
//!
//! These diagnostics do not authorize proofs. The compiler translates the submitted
//! matrices separately and audits certificates for supported claims in Lean.

use std::cell::Cell as Flag;
use std::collections::{BTreeMap, BTreeSet};

use smol_str::SmolStr;

use weyl_group::group::GroupTerm;
use weyl_group::{FinGroup, QuditOp};
use weyl_num::{Cyclotomic, Rational};
use weyl_syntax::{DiagCode, Diagnostic, Span};
use weyl_topo::gauge::GaugeLattice;

use crate::cohomology_model::{applied, boundary_construction, construction, vertex_construction};
use crate::hir::{
    CellSet, ClaimKind, Declarations, DefineDecl, DefinitionForm, FamilyIndex, GivenIdentity,
    GroupRange, Item, ItemId, Operator, Relation, Script, Term as Written, TheoremDecl,
    TheoremStep,
};
use crate::steps::ModelSteps;

// ---------------------------------------------------------------------------------------
// Syntax
// ---------------------------------------------------------------------------------------

/// The kind of cell a family is indexed by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellKind {
    Vertex,
    Edge,
    Plaquette,
}

impl CellKind {
    fn noun(self) -> &'static str {
        match self {
            Self::Vertex => "vertex",
            Self::Edge => "edge",
            Self::Plaquette => "plaquette",
        }
    }
}

/// What a superscript says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Sup {
    /// A declared group or subgroup: part of the name (`A_v^K`).
    Label(String),
    /// A group element: the argument of a family (`A_v^g`).
    Arg(GroupTerm),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Binder {
    /// `g ∈ G`, `k ∈ K`.
    Element { var: String, domain: String },
    /// `v ∈ ∂Λ`, `v ∉ ∂Λ`, or a bare cell variable.
    Cell {
        var: String,
        on_boundary: Option<bool>,
    },
}

/// An operator expression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expr {
    Num(u64),
    /// `1/|N|`.
    InvCard(String),
    /// `|a⟩⟨b|` on the edge the expression is applied to.
    KetBra(GroupTerm, GroupTerm),
    Ref {
        base: String,
        sup: Option<Sup>,
        sub: Option<String>,
    },
    Sum {
        binders: Vec<Binder>,
        body: Box<Expr>,
    },
    /// `∏_{l out of v}` or `∏_{l into v}`.
    Prod {
        var: String,
        outgoing: bool,
        of: String,
        body: Box<Expr>,
    },
    Mul(Vec<Expr>),
    /// Terms with their signs (`true` for minus).
    Add(Vec<(bool, Expr)>),
    /// `projector onto holonomy(∂p) = 1`.
    Holonomy(String),
    Commutator(Box<Expr>, Box<Expr>),
}

/// The declared names an expression may refer to.
#[derive(Debug, Clone, Default)]
pub struct Names {
    pub group: String,
    pub subgroups: Vec<String>,
    pub lattice: Option<String>,
    pub boundary: Option<String>,
}

impl Names {
    fn is_domain(&self, name: &str) -> bool {
        name == self.group || self.subgroups.iter().any(|s| s == name)
    }
}

/// The group element a run of factors spells; names are checked where they are used.
fn read_group_product(factors: &[Written]) -> Result<GroupTerm, String> {
    GroupTerm::read_product(factors, &|_| Ok(()), &|| {
        "expected a group element".to_string()
    })
}

fn read_reference(base: &str, scripts: &[Script], names: &Names) -> Result<Expr, String> {
    let (mut sup, mut sub) = (None, None);
    for script in scripts {
        match script {
            Script::Sub(_) if sub.is_some() => {
                return Err(format!("`{base}` has two subscripts"));
            }
            Script::Sub(entries) => match entries.as_slice() {
                [Written::Name(cell)] => sub = Some(cell.to_string()),
                _ => return Err("expected a cell index after `_`".to_string()),
            },
            Script::Sup(_) if sup.is_some() => {
                return Err(format!("`{base}` has two superscripts"));
            }
            Script::Sup(entries) => {
                sup = Some(match entries.as_slice() {
                    [Written::Name(name)] if names.is_domain(name) => Sup::Label(name.to_string()),
                    entries => Sup::Arg(read_group_product(entries)?),
                });
            }
            Script::Dagger => return Err("expected an operator".to_string()),
        }
    }
    Ok(Expr::Ref {
        base: base.to_string(),
        sup,
        sub,
    })
}

fn read_binders(entries: &[Written], names: &Names) -> Result<Vec<Binder>, String> {
    let mut out = Vec::new();
    for binder in Written::binders(entries) {
        let mut vars = Vec::new();
        for variable in &binder.variables {
            vars.push(
                variable
                    .name()
                    .ok_or("expected a summation variable")?
                    .to_string(),
            );
        }
        let (inside, domain) = match binder.range {
            None => {
                out.extend(vars.into_iter().map(|var| Binder::Cell {
                    var,
                    on_boundary: None,
                }));
                continue;
            }
            Some((Relation::In, domain)) => (true, domain),
            Some((Relation::NotIn, domain)) => (false, domain),
            Some(_) => return Err("expected `}`".to_string()),
        };
        let domain = domain.name().ok_or("expected what the sum runs over")?;
        if names.is_domain(domain) {
            if !inside {
                return Err(format!(
                    "a sum over the complement of `{domain}` is not supported"
                ));
            }
            out.extend(vars.into_iter().map(|var| Binder::Element {
                var,
                domain: domain.to_string(),
            }));
        } else if names.boundary.as_deref() == Some(domain) {
            out.extend(vars.into_iter().map(|var| Binder::Cell {
                var,
                on_boundary: Some(inside),
            }));
        } else if names.lattice.as_deref() == Some(domain) && inside {
            out.extend(vars.into_iter().map(|var| Binder::Cell {
                var,
                on_boundary: None,
            }));
        } else {
            return Err(format!(
                "`{domain}` is not a declared group, subgroup, lattice or boundary"
            ));
        }
    }
    Ok(out)
}

/// The factors of a product, through juxtaposition and the product signs.
fn flatten_product<'t>(term: &'t Written, out: &mut Vec<&'t Written>) {
    match term {
        Written::Product(factors) => factors.iter().for_each(|f| flatten_product(f, out)),
        Written::Binary {
            operator: Operator::Dot | Operator::Star,
            lhs,
            rhs,
        } => {
            flatten_product(lhs, out);
            flatten_product(rhs, out);
        }
        other => out.push(other),
    }
}

fn read_factors(written: &[&Written], names: &Names, out: &mut Vec<Expr>) -> Result<(), String> {
    let mut at = 0;
    while at < written.len() {
        let factor = written[at];
        at += 1;
        out.push(match factor {
            Written::Number(_) => Expr::Num(factor.integer().ok_or("a number is too large")?),
            Written::Binary {
                operator: Operator::Divide,
                lhs,
                rhs,
            } if lhs.integer() == Some(1) => {
                let mut rest = Vec::new();
                flatten_product(rhs, &mut rest);
                let name = match rest.first() {
                    Some(Written::Norm(inside)) => match inside.as_slice() {
                        [Written::Name(name)] => name,
                        _ => return Err("expected a group or subgroup".to_string()),
                    },
                    _ => return Err("expected `|` in `1/|G|`".to_string()),
                };
                if !names.is_domain(name) {
                    return Err(format!(
                        "`{name}` in `1/|{name}|` is not a declared group or subgroup"
                    ));
                }
                out.push(Expr::InvCard(name.to_string()));
                read_factors(&rest[1..], names, out)?;
                continue;
            }
            Written::Braket {
                bra: None,
                operator: None,
                ket: Some(ket),
            } => {
                let Some(Written::Braket {
                    bra: Some(bra),
                    operator: None,
                    ket: None,
                }) = written.get(at)
                else {
                    return Err("expected `⟨` (a ket needs its bra)".to_string());
                };
                at += 1;
                Expr::KetBra(read_group_product(ket)?, read_group_product(bra)?)
            }
            Written::Big {
                product: false,
                binders,
                body,
            } => Expr::Sum {
                binders: read_binders(binders, names)?,
                body: Box::new(read_term(
                    body.as_deref().ok_or("expected an operator")?,
                    names,
                )?),
            },
            Written::Big {
                product: true,
                binders,
                body,
            } => {
                let words: Vec<&Written> = binders.iter().flat_map(Written::factors).collect();
                let (var, outgoing, of) = match words.as_slice() {
                    [var, out, of, vertex] if out.is_word("out") && of.is_word("of") => {
                        (var, true, vertex)
                    }
                    [var, into, vertex] if into.is_word("into") => (var, false, vertex),
                    _ => {
                        return Err("a product runs over `l out of v` or `l into v`".to_string());
                    }
                };
                let mut inside = Vec::new();
                flatten_product(body.as_deref().ok_or("expected an operator")?, &mut inside);
                let mut body = Vec::new();
                read_factors(&inside[..1], names, &mut body)?;
                out.push(Expr::Prod {
                    var: var.name().ok_or("expected an edge variable")?.to_string(),
                    outgoing,
                    of: of.name().ok_or("expected a vertex")?.to_string(),
                    body: Box::new(body.pop().ok_or("expected an operator")?),
                });
                read_factors(&inside[1..], names, out)?;
                continue;
            }
            Written::Paren(inner) if inner.len() == 1 => read_expr(&inner[0], names)?,
            Written::Bracket { args, anti: false } => match args.as_slice() {
                [a, b] => Expr::Commutator(
                    Box::new(read_expr(a, names)?),
                    Box::new(read_expr(b, names)?),
                ),
                _ => return Err("expected `,` in a commutator".to_string()),
            },
            Written::Name(base) => read_reference(base, &[], names)?,
            Written::Scripted { base, scripts } => match &**base {
                Written::Name(base) => read_reference(base, scripts, names)?,
                _ => return Err("expected an operator".to_string()),
            },
            _ => return Err("expected an operator".to_string()),
        });
    }
    Ok(())
}

fn read_term(term: &Written, names: &Names) -> Result<Expr, String> {
    let mut written = Vec::new();
    flatten_product(term, &mut written);
    let mut factors = Vec::new();
    read_factors(&written, names, &mut factors)?;
    Ok(if factors.len() == 1 {
        factors.pop().expect("one factor")
    } else {
        Expr::Mul(factors)
    })
}

/// The operator expression a term spells.
pub fn read_expr(term: &Written, names: &Names) -> Result<Expr, String> {
    fn signed<'t>(term: &'t Written, negative: bool, out: &mut Vec<(bool, &'t Written)>) {
        match term {
            Written::Binary {
                operator: Operator::Add,
                lhs,
                rhs,
            } => {
                signed(lhs, negative, out);
                signed(rhs, negative, out);
            }
            Written::Binary {
                operator: Operator::Subtract,
                lhs,
                rhs,
            } => {
                signed(lhs, negative, out);
                signed(rhs, !negative, out);
            }
            Written::Negate(inner) => signed(inner, !negative, out),
            other => out.push((negative, other)),
        }
    }
    let mut written = Vec::new();
    signed(term, false, &mut written);
    let mut items = Vec::new();
    for (negative, term) in written {
        items.push((negative, read_term(term, names)?));
    }
    Ok(if items.len() == 1 && !items[0].0 {
        items.pop().expect("one term").1
    } else {
        Expr::Add(items)
    })
}

/// The operator the right-hand side of a definition spells.
pub fn read_body(form: &DefinitionForm, names: &Names) -> Result<Expr, String> {
    match form {
        DefinitionForm::Expression(term) => read_expr(term, names),
        DefinitionForm::Projector { onto, value } => {
            let around = match applied(onto, "holonomy") {
                Some([around]) => around.name(),
                _ => return Err("expected `projector onto holonomy(∂p) = 1`".to_string()),
            };
            let plaquette = around
                .and_then(|name| name.strip_prefix('∂'))
                .ok_or("the holonomy is taken around a plaquette: `holonomy(∂p)`")?;
            let projector = Expr::Holonomy(plaquette.to_string());
            match value {
                Written::Binary {
                    operator: Operator::Dot,
                    lhs,
                    rhs,
                } if lhs.integer() == Some(1) => {
                    Ok(Expr::Mul(vec![projector, read_expr(rhs, names)?]))
                }
                _ if value.integer() == Some(1) => Ok(projector),
                _ => {
                    Err("expected `1` (only the trivial holonomy has a projector here)".to_string())
                }
            }
        }
        _ => Err("expected an operator".to_string()),
    }
}

/// The reference the head of a definition or the target of a claim spells.
fn read_head(term: &Written, names: &Names) -> Result<Expr, String> {
    match term {
        Written::Name(base) => read_reference(base, &[], names),
        Written::Scripted { base, scripts } => match &**base {
            Written::Name(base) => read_reference(base, scripts, names),
            _ => Err("expected the name of an operator".to_string()),
        },
        _ => Err("expected the name of an operator".to_string()),
    }
}

fn collect_names(term: &Written, out: &mut BTreeSet<String>) {
    if let Written::Name(name) | Written::Word(name) = term {
        out.insert(name.to_string());
    }
    for part in term.parts() {
        collect_names(part, out);
    }
}

/// `n_a(K)`: the multiplicity of the anyon `a` in the boundary algebra of `K`.
fn multiplicity<'t>(term: &'t Written, anyon: &str) -> Option<&'t str> {
    let Written::Apply {
        head,
        square: false,
        args,
    } = term
    else {
        return None;
    };
    let Written::Scripted { base, scripts } = &**head else {
        return None;
    };
    let indexed = matches!(
        scripts.as_slice(),
        [Script::Sub(entries)] if matches!(entries.as_slice(), [index] if index.is_name(anyon))
    );
    match args.as_slice() {
        [subgroup] if base.is_name("n") && indexed => subgroup.name(),
        _ => None,
    }
}

/// Whether a term is `Σ_a n_a(K) n_a(K′)` for the two given subgroups.
fn is_boundary_pairing(term: &Written, first: &str, second: &str) -> bool {
    let Written::Big {
        product: false,
        binders,
        body: Some(body),
    } = term
    else {
        return false;
    };
    let ([binder], [left, right]) = (binders.as_slice(), body.factors()) else {
        return false;
    };
    binder.name().is_some_and(|anyon| {
        multiplicity(left, anyon) == Some(first) && multiplicity(right, anyon) == Some(second)
    })
}

// ---------------------------------------------------------------------------------------
// The program
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DefSup {
    None,
    /// `L₊^g`: a family over group elements.
    Param(String),
    /// `A_v^K`: the name carries a declared subgroup.
    Label(String),
}

#[derive(Debug, Clone)]
pub struct Def {
    pub base: String,
    pub sup: DefSup,
    /// The cell index and its kind; `None` for single-edge operators and for totals.
    pub cell: Option<(String, CellKind)>,
    /// Whether the family exists on the boundary only (`for v ∈ vertices(∂Λ)`).
    pub boundary_only: bool,
    pub body: Expr,
    pub span: Span,
}

impl Def {
    /// The name as written in the definition.
    pub fn head(&self) -> String {
        let mut out = self.base.clone();
        if let Some((var, _)) = &self.cell {
            out.push('_');
            out.push_str(var);
        }
        match &self.sup {
            DefSup::None => {}
            DefSup::Param(p) | DefSup::Label(p) => {
                out.push('^');
                out.push_str(p);
            }
        }
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Property {
    Unitary,
    Projector,
    Hermitian,
}

#[derive(Debug, Clone)]
pub enum Claim {
    Property {
        target: usize,
        property: Property,
    },
    /// `g ↦ A_v^g : representation of G`.
    Representation {
        target: usize,
    },
    /// `all terms of H commute`.
    TermsCommute {
        hamiltonian: usize,
    },
    /// `∂Λ condenses 𝒜(K) : Lagrangian algebra of 𝒞`.
    Condenses {
        subgroup: String,
        hamiltonian: usize,
        family: Option<usize>,
    },
    /// `dim ground space on a cylinder with boundaries K, K′ = Σ_a n_a(K) n_a(K′)`.
    CylinderDimension {
        hamiltonian: usize,
    },
}

/// How a claim is supported.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Basis {
    /// A typing rule: holds for every group, given the premises.
    Rule { rule: String, premises: Vec<usize> },
    /// No general rule applies; only the finite instances below support it.
    InstancesOnly,
}

#[derive(Debug, Clone)]
pub struct ClaimReport {
    pub text: String,
    pub basis: Basis,
    /// Instances that passed the finite diagnostic checks.
    pub verified: Vec<String>,
    pub failure: Option<String>,
    pub span: Span,
}

/// `theorem for all G, K : lhs = rhs` between operators.
#[derive(Debug, Clone)]
pub struct OpTheorem {
    pub name: String,
    pub lhs: Expr,
    /// `None` for `= 0`.
    pub rhs: Option<Expr>,
    pub falsify: Vec<String>,
    pub text: String,
    pub span: Span,
}

#[derive(Debug, Clone, Default)]
pub struct GaugeProgram {
    pub names: Names,
    /// Whether a basis of `ℂ[G]` on the edges is declared.
    pub has_dof: bool,
    /// The declared topological order `(name, group)`.
    pub topo: Option<(String, String)>,
    pub defs: Vec<Def>,
    /// Gauged fixed points and the vertex action on which their boundary depends.
    bulk_actions: std::collections::BTreeMap<String, String>,
    pub model_types: std::collections::BTreeMap<String, weyl_types::ModelTy>,
    pub orders: std::collections::BTreeMap<String, crate::modular_order::ModularOrder>,
    pub constructions: Vec<crate::hir::Construct>,
    pub claims: Vec<(Claim, ClaimReport)>,
    /// The groups named by `check all claims for G = …`.
    pub instances: Vec<String>,
    pub theorems: Vec<OpTheorem>,
    /// Whether the program has a lattice model over the group parameter, which this
    /// module reads in place of the Pauli front end.
    pub active: bool,
    pub diagnostics: Vec<Diagnostic>,
}

impl GaugeProgram {
    /// Whether the program has a lattice model at all.
    pub fn is_empty(&self) -> bool {
        self.defs.is_empty() && self.claims.is_empty() && self.theorems.is_empty()
    }

    pub fn find(&self, base: &str, sup: &Option<Sup>) -> Option<usize> {
        self.defs.iter().position(|d| {
            d.base == base
                && match (&d.sup, sup) {
                    (DefSup::None, None) => true,
                    (DefSup::Param(_), Some(Sup::Arg(_))) => true,
                    (DefSup::Label(a), Some(Sup::Label(b))) => a == b,
                    _ => false,
                }
        })
    }

    /// The kind of cell `var` stands for in `expr`, from how it is used.
    pub fn cell_kind(&self, var: &str, expr: &Expr) -> Option<CellKind> {
        match expr {
            Expr::Num(_) | Expr::InvCard(_) | Expr::KetBra(..) => None,
            Expr::Holonomy(p) => (p == var).then_some(CellKind::Plaquette),
            Expr::Ref { base, sup, sub } => {
                if sub.as_deref() != Some(var) {
                    return None;
                }
                let def = &self.defs[self.find(base, sup)?];
                Some(def.cell.as_ref().map_or(CellKind::Edge, |(_, kind)| *kind))
            }
            Expr::Sum { body, .. } => self.cell_kind(var, body),
            Expr::Prod {
                var: edge,
                of,
                body,
                ..
            } => {
                if of == var {
                    Some(CellKind::Vertex)
                } else if edge == var {
                    Some(CellKind::Edge)
                } else {
                    self.cell_kind(var, body)
                }
            }
            Expr::Mul(items) => items.iter().find_map(|e| self.cell_kind(var, e)),
            Expr::Add(items) => items.iter().find_map(|(_, e)| self.cell_kind(var, e)),
            Expr::Commutator(a, b) => self.cell_kind(var, a).or_else(|| self.cell_kind(var, b)),
        }
    }

    /// Check that every name in `expr` is bound and every reference fits its definition.
    fn resolve(
        &self,
        expr: &Expr,
        elems: &mut Vec<String>,
        cells: &mut Vec<(String, CellKind)>,
        on_edge: bool,
    ) -> Result<(), String> {
        fn group_vars(t: &GroupTerm, out: &mut Vec<String>) {
            match t {
                GroupTerm::Var(v) => out.push(v.clone()),
                GroupTerm::One => {}
                GroupTerm::Mul(a, b) => {
                    group_vars(a, out);
                    group_vars(b, out);
                }
                GroupTerm::Inv(a) => group_vars(a, out),
            }
        }
        let check_group = |t: &GroupTerm, elems: &[String]| -> Result<(), String> {
            let mut vars = Vec::new();
            group_vars(t, &mut vars);
            match vars.iter().find(|v| !elems.contains(v)) {
                Some(v) => Err(format!("`{v}` is not a group element in scope")),
                None => Ok(()),
            }
        };
        match expr {
            Expr::Num(_) | Expr::InvCard(_) => Ok(()),
            Expr::KetBra(a, b) => {
                if !on_edge {
                    return Err(
                        "a ket-bra acts on one edge; apply it to an edge, as in `T^k_l`"
                            .to_string(),
                    );
                }
                check_group(a, elems)?;
                check_group(b, elems)
            }
            Expr::Holonomy(p) => match cells.iter().rev().find(|(v, _)| v == p) {
                Some((_, CellKind::Plaquette)) => Ok(()),
                Some((_, kind)) => Err(format!(
                    "`{p}` is a {}, and a holonomy goes around a plaquette",
                    kind.noun()
                )),
                None => Err(format!("`{p}` is not a plaquette in scope")),
            },
            Expr::Ref { base, sup, sub } => {
                let index = self.find(base, sup).ok_or_else(|| {
                    let mut name = base.clone();
                    match sup {
                        Some(Sup::Label(l)) => name.push_str(&format!("^{l}")),
                        Some(Sup::Arg(_)) => name.push_str("^g"),
                        None => {}
                    }
                    format!("`{name}` is not defined")
                })?;
                let def = &self.defs[index];
                if let Some(Sup::Arg(arg)) = sup {
                    check_group(arg, elems)?;
                }
                match (&def.cell, sub) {
                    (Some((_, kind)), Some(var)) => {
                        match cells.iter().rev().find(|(v, _)| v == var) {
                            Some((_, bound)) if bound == kind => Ok(()),
                            Some((_, bound)) => Err(format!(
                                "`{}` is indexed by a {}, but `{var}` is a {}",
                                def.head(),
                                kind.noun(),
                                bound.noun()
                            )),
                            None => Err(format!("`{var}` is not a cell in scope")),
                        }
                    }
                    (Some((_, kind)), None) => {
                        Err(format!("`{}` needs a {} index", def.head(), kind.noun()))
                    }
                    (None, Some(var)) => match cells.iter().rev().find(|(v, _)| v == var) {
                        Some((_, CellKind::Edge)) => Ok(()),
                        Some((_, bound)) => Err(format!(
                            "`{}` acts on an edge, but `{var}` is a {}",
                            def.head(),
                            bound.noun()
                        )),
                        None => Err(format!("`{var}` is not an edge in scope")),
                    },
                    (None, None) => {
                        if self.acts_on_edge(&def.body) && !on_edge {
                            Err(format!(
                                "`{}` acts on one edge; write which, as in `{}_l`",
                                def.head(),
                                def.head()
                            ))
                        } else {
                            Ok(())
                        }
                    }
                }
            }
            Expr::Sum { binders, body } => {
                let (n_elems, n_cells) = (elems.len(), cells.len());
                for binder in binders {
                    match binder {
                        Binder::Element { var, .. } => elems.push(var.clone()),
                        Binder::Cell { var, .. } => {
                            let kind = self.cell_kind(var, body).ok_or_else(|| {
                                format!(
                                    "cannot tell what kind of cell `{var}` is: it indexes nothing"
                                )
                            })?;
                            cells.push((var.clone(), kind));
                        }
                    }
                }
                let result = self.resolve(body, elems, cells, on_edge);
                elems.truncate(n_elems);
                cells.truncate(n_cells);
                result
            }
            Expr::Prod { var, of, body, .. } => {
                match cells.iter().rev().find(|(v, _)| v == of) {
                    Some((_, CellKind::Vertex)) => {}
                    Some((_, kind)) => {
                        return Err(format!(
                            "`{of}` is a {}, and edges go out of a vertex",
                            kind.noun()
                        ));
                    }
                    None => return Err(format!("`{of}` is not a vertex in scope")),
                }
                cells.push((var.clone(), CellKind::Edge));
                let result = self.resolve(body, elems, cells, on_edge);
                cells.pop();
                result
            }
            Expr::Mul(items) => items
                .iter()
                .try_for_each(|e| self.resolve(e, elems, cells, on_edge)),
            Expr::Add(items) => items
                .iter()
                .try_for_each(|(_, e)| self.resolve(e, elems, cells, on_edge)),
            Expr::Commutator(a, b) => {
                self.resolve(a, elems, cells, on_edge)?;
                self.resolve(b, elems, cells, on_edge)
            }
        }
    }

    /// Whether an expression contains a bare ket-bra, and so needs an edge to act on.
    fn acts_on_edge(&self, expr: &Expr) -> bool {
        match expr {
            Expr::KetBra(..) => true,
            Expr::Num(_) | Expr::InvCard(_) | Expr::Holonomy(_) => false,
            Expr::Ref { base, sup, sub } => {
                sub.is_none()
                    && self.find(base, sup).is_some_and(|i| {
                        self.defs[i].cell.is_none() && self.acts_on_edge(&self.defs[i].body)
                    })
            }
            Expr::Sum { body, .. } | Expr::Prod { body, .. } => self.acts_on_edge(body),
            Expr::Mul(items) => items.iter().any(|e| self.acts_on_edge(e)),
            Expr::Add(items) => items.iter().any(|(_, e)| self.acts_on_edge(e)),
            Expr::Commutator(a, b) => self.acts_on_edge(a) || self.acts_on_edge(b),
        }
    }
}

// ---------------------------------------------------------------------------------------
// Evaluation on a finite instance
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Cell {
    Vertex(u32),
    Edge(u32),
    Plaquette(u32),
}

/// The subgroup each subgroup parameter stands for, as sorted elements.
pub type Assignment = Vec<(String, Vec<u32>)>;

/// A finite group, a finite lattice and a choice of the subgroup parameters.
struct Instance<'a> {
    program: &'a GaugeProgram,
    group: &'a FinGroup,
    n: u32,
    lattice: &'a GaugeLattice,
    /// For each boundary component of the lattice: the subgroup parameters there, if it
    /// is a boundary of the model. A component without is a cut through the bulk, and
    /// vertices on it carry no terms.
    components: Vec<Option<Assignment>>,
    /// Set when an evaluation looked a subgroup up.
    used_subgroup: Flag<bool>,
}

#[derive(Clone, Default)]
struct Env {
    elems: Vec<(String, u32)>,
    cells: Vec<(String, Cell)>,
    /// The edge a bare ket-bra acts on.
    edge: Option<u32>,
    /// The boundary component whose subgroup parameters are in force.
    component: usize,
}

impl Instance<'_> {
    fn component_of(&self, cell: Cell) -> Option<usize> {
        match cell {
            Cell::Vertex(v) => self.lattice.vertex_boundary[v as usize],
            Cell::Edge(e) => self.lattice.edge_boundary[e as usize],
            Cell::Plaquette(_) => None,
        }
    }

    /// Whether a cell is on a boundary of the model.
    fn on_boundary(&self, cell: Cell) -> bool {
        self.component_of(cell)
            .is_some_and(|b| self.components[b].is_some())
    }

    /// Whether a cell is on a cut: its neighbourhood is not all there.
    fn on_cut(&self, cell: Cell) -> bool {
        self.component_of(cell)
            .is_some_and(|b| self.components[b].is_none())
    }

    /// The cells of a kind a family is defined on.
    fn cells(&self, kind: CellKind, on_boundary: Option<bool>) -> Vec<Cell> {
        let all: Vec<Cell> = match kind {
            CellKind::Vertex => (0..self.lattice.n_vertices as u32)
                .map(Cell::Vertex)
                .collect(),
            CellKind::Edge => (0..self.lattice.edges.len() as u32)
                .map(Cell::Edge)
                .collect(),
            CellKind::Plaquette => (0..self.lattice.plaquettes.len() as u32)
                .map(Cell::Plaquette)
                .collect(),
        };
        all.into_iter()
            .filter(|c| !(matches!(c, Cell::Vertex(_)) && self.on_cut(*c)))
            .filter(|c| on_boundary.is_none_or(|want| self.on_boundary(*c) == want))
            .collect()
    }

    fn domain(&self, name: &str, env: &Env) -> Result<Vec<u32>, String> {
        if name == self.program.names.group {
            return Ok((0..self.group.order).collect());
        }
        self.used_subgroup.set(true);
        let assignment = self.components[env.component]
            .as_ref()
            .or_else(|| self.components.iter().flatten().next())
            .ok_or_else(|| format!("no boundary gives `{name}` a value"))?;
        assignment
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, elements)| elements.clone())
            .ok_or_else(|| format!("`{name}` has no value in this instance"))
    }

    fn element(&self, t: &GroupTerm, env: &Env) -> Result<u32, String> {
        Ok(match t {
            GroupTerm::One => 0,
            GroupTerm::Var(v) => {
                env.elems
                    .iter()
                    .rev()
                    .find(|(n, _)| n == v)
                    .ok_or_else(|| format!("`{v}` is not a group element in scope"))?
                    .1
            }
            GroupTerm::Mul(a, b) => self
                .group
                .multiply(self.element(a, env)?, self.element(b, env)?),
            GroupTerm::Inv(a) => self.group.inverse(self.element(a, env)?),
        })
    }

    fn cell(&self, var: &str, env: &Env) -> Result<Cell, String> {
        env.cells
            .iter()
            .rev()
            .find(|(n, _)| n == var)
            .map(|(_, c)| *c)
            .ok_or_else(|| format!("`{var}` is not a cell in scope"))
    }

    fn scalar(&self, value: Rational) -> QuditOp {
        QuditOp::identity(self.n).scale(&Cyclotomic::from_rational(self.n, value))
    }

    /// The operator a definition stands for at a cell and a group element.
    fn apply(
        &self,
        index: usize,
        cell: Option<Cell>,
        arg: Option<u32>,
        outer: &Env,
    ) -> Result<QuditOp, String> {
        let def = &self.program.defs[index];
        let mut env = Env {
            component: outer.component,
            ..Env::default()
        };
        if let (DefSup::Param(p), Some(g)) = (&def.sup, arg) {
            env.elems.push((p.clone(), g));
        }
        match (&def.cell, cell) {
            (Some((var, _)), Some(c)) => {
                if self.on_cut(c) && matches!(c, Cell::Vertex(_)) {
                    return Err(format!(
                        "`{}` is evaluated at a vertex outside the lattice",
                        def.head()
                    ));
                }
                if def.boundary_only && !self.on_boundary(c) {
                    return Err(format!(
                        "`{}` is defined on the boundary only, and is used at a {} in the bulk",
                        def.head(),
                        match c {
                            Cell::Vertex(_) => "vertex",
                            Cell::Edge(_) => "edge",
                            Cell::Plaquette(_) => "plaquette",
                        }
                    ));
                }
                if let Some(b) = self
                    .component_of(c)
                    .filter(|b| self.components[*b].is_some())
                {
                    env.component = b;
                }
                env.cells.push((var.clone(), c));
            }
            (None, Some(Cell::Edge(e))) => {
                if let Some(b) =
                    self.lattice.edge_boundary[e as usize].filter(|b| self.components[*b].is_some())
                {
                    env.component = b;
                }
                env.edge = Some(e);
            }
            (None, None) => env.edge = outer.edge,
            _ => {
                return Err(format!(
                    "`{}` is applied to the wrong kind of cell",
                    def.head()
                ));
            }
        }
        self.eval(&def.body, &mut env)
    }

    fn eval(&self, expr: &Expr, env: &mut Env) -> Result<QuditOp, String> {
        let g = self.group;
        Ok(match expr {
            Expr::Num(k) => self.scalar(Rational::from_u64(*k)),
            Expr::InvCard(name) => {
                let size = self.domain(name, env)?.len() as i64;
                self.scalar(Rational::new_i64(1, size).map_err(|e| e.to_string())?)
            }
            Expr::KetBra(a, b) => {
                let edge = env.edge.ok_or("a ket-bra is not applied to an edge")?;
                let (a, b) = (self.element(a, env)?, self.element(b, env)?);
                // |a⟩⟨b| = L^{a b⁻¹} δ_b.
                QuditOp::left(g, self.n, edge, g.multiply(a, g.inverse(b)))
                    .mul(g, &QuditOp::delta(self.n, edge, b))
            }
            Expr::Holonomy(p) => match self.cell(p, env)? {
                Cell::Plaquette(p) => self.lattice.plaquette_term(g, self.n, p as usize),
                _ => return Err(format!("`{p}` is not a plaquette")),
            },
            Expr::Ref { base, sup, sub } => {
                let index = self
                    .program
                    .find(base, sup)
                    .ok_or_else(|| format!("`{base}` is not defined"))?;
                let arg = match sup {
                    Some(Sup::Arg(t)) => Some(self.element(t, env)?),
                    _ => None,
                };
                let cell = sub.as_ref().map(|var| self.cell(var, env)).transpose()?;
                self.apply(index, cell, arg, env)?
            }
            Expr::Sum { binders, body } => {
                let mut total = QuditOp::zero(self.n);
                self.for_each(binders, body, env, &mut |inst, env| {
                    total = total.add(g, &inst.eval(body, env)?);
                    Ok(())
                })?;
                total
            }
            Expr::Prod {
                var,
                outgoing,
                of,
                body,
            } => {
                let Cell::Vertex(v) = self.cell(of, env)? else {
                    return Err(format!("`{of}` is not a vertex"));
                };
                let mut product = QuditOp::identity(self.n);
                for (e, (from, to)) in self.lattice.edges.iter().enumerate() {
                    if (if *outgoing { *from } else { *to }) == v {
                        env.cells.push((var.clone(), Cell::Edge(e as u32)));
                        let factor = self.eval(body, env);
                        env.cells.pop();
                        product = product.mul(g, &factor?);
                    }
                }
                product
            }
            Expr::Mul(items) => {
                let mut product = QuditOp::identity(self.n);
                for item in items {
                    product = product.mul(g, &self.eval(item, env)?);
                }
                product
            }
            Expr::Add(items) => {
                let mut total = QuditOp::zero(self.n);
                for (negative, item) in items {
                    let value = self.eval(item, env)?;
                    total = if *negative {
                        total.sub(g, &value)
                    } else {
                        total.add(g, &value)
                    };
                }
                total
            }
            Expr::Commutator(a, b) => {
                let (a, b) = (self.eval(a, env)?, self.eval(b, env)?);
                // Operators on disjoint sets of edges commute; no product is needed.
                if a.sites().iter().all(|site| !b.sites().contains(site)) {
                    QuditOp::zero(a.order())
                } else {
                    a.commutator(g, &b)
                }
            }
        })
    }

    /// Run `f` for every assignment of the binders.
    fn for_each(
        &self,
        binders: &[Binder],
        body: &Expr,
        env: &mut Env,
        f: &mut dyn FnMut(&Self, &mut Env) -> Result<(), String>,
    ) -> Result<(), String> {
        let Some((first, rest)) = binders.split_first() else {
            return f(self, env);
        };
        match first {
            Binder::Element { var, domain } => {
                for x in self.domain(domain, env)? {
                    env.elems.push((var.clone(), x));
                    let result = self.for_each(rest, body, env, f);
                    env.elems.pop();
                    result?;
                }
            }
            Binder::Cell { var, on_boundary } => {
                let kind = self
                    .program
                    .cell_kind(var, body)
                    .ok_or_else(|| format!("cannot tell what kind of cell `{var}` is"))?;
                for cell in self.cells(kind, *on_boundary) {
                    env.cells.push((var.clone(), cell));
                    let result = self.for_each(rest, body, env, f);
                    env.cells.pop();
                    result?;
                }
            }
        }
        Ok(())
    }

    /// The cells a definition is evaluated on.
    fn cells_of(&self, def: &Def) -> Vec<Option<Cell>> {
        match &def.cell {
            Some((_, kind)) => self
                .cells(*kind, def.boundary_only.then_some(true))
                .into_iter()
                .map(Some)
                .collect(),
            // A single-edge operator is the same on every edge; one is enough.
            None if self.program.acts_on_edge(&def.body) => vec![Some(Cell::Edge(0))],
            None => vec![None],
        }
    }

    fn arguments(&self, def: &Def) -> Vec<Option<u32>> {
        match def.sup {
            DefSup::Param(_) => (0..self.group.order).map(Some).collect(),
            _ => vec![None],
        }
    }

    /// The terms of a Hamiltonian: every summand of its outermost sums over cells, with a
    /// label, its sign, and the cell it sits on.
    fn terms(
        &self,
        expr: &Expr,
        negative: bool,
        env: &mut Env,
        out: &mut Vec<Term>,
    ) -> Result<(), String> {
        match expr {
            Expr::Add(items) => {
                for (minus, item) in items {
                    self.terms(item, negative ^ *minus, env, out)?;
                }
                Ok(())
            }
            Expr::Sum { binders, body }
                if binders.iter().all(|b| matches!(b, Binder::Cell { .. })) =>
            {
                let mut inner: Result<(), String> = Ok(());
                self.for_each(binders, body, env, &mut |inst, env| {
                    inner = inst.terms(body, negative, env, out);
                    inner.clone()
                })
            }
            Expr::Ref {
                base,
                sup: None,
                sub: None,
            } if self
                .program
                .find(base, &None)
                .is_some_and(|i| self.program.defs[i].cell.is_none()) =>
            {
                // A Hamiltonian written as a sum of named parts.
                let index = self.program.find(base, &None).expect("just found");
                self.terms(&self.program.defs[index].body.clone(), negative, env, out)
            }
            other => {
                self.used_subgroup.set(false);
                let op = self.eval(other, env)?;
                let cell = env.cells.last().map(|(_, c)| *c);
                let label = match (other, cell) {
                    (Expr::Ref { base, sup, .. }, Some(c)) => {
                        let name = self
                            .program
                            .find(base, sup)
                            .map_or(base.clone(), |i| self.program.defs[i].head());
                        format!("{name} at {c:?}")
                    }
                    _ => format!("term {}", out.len() + 1),
                };
                out.push(Term {
                    label,
                    negative,
                    cell,
                    op,
                    depends_on_subgroup: self.used_subgroup.get(),
                });
                Ok(())
            }
        }
    }
}

struct Term {
    label: String,
    negative: bool,
    cell: Option<Cell>,
    op: QuditOp,
    depends_on_subgroup: bool,
}

fn overlap(a: &QuditOp, b: &QuditOp) -> bool {
    a.sites().iter().any(|s| b.sites().contains(s))
}

fn subgroup_name(elements: &[u32]) -> String {
    format!("{elements:?}")
}

// ---------------------------------------------------------------------------------------
// Checking claims
// ---------------------------------------------------------------------------------------

/// The window of the half-plane the local claims are checked on: three columns around
/// and three rows up, so that every pair of overlapping terms of a nearest-neighbour
/// model occurs. Ring 0 is the boundary; ring 3 is a cut.
pub const WINDOW: (u32, u32) = (3, 3);

impl GaugeProgram {
    /// The typing rule that supports a claim for every group, if one applies.
    fn rule_for(&self, claim: &Claim) -> Basis {
        let Claim::Property {
            target,
            property: Property::Projector,
        } = claim
        else {
            return Basis::InstancesOnly;
        };
        let def = &self.defs[*target];
        let single = |body: &Expr| -> Option<Basis> {
            match body {
                Expr::Holonomy(_) => Some(Basis::Rule {
                    rule: "a projector onto a set of configurations, by construction".to_string(),
                    premises: Vec::new(),
                }),
                // 1/|N| Σ_{g ∈ N} R^g with g ↦ R^g a representation.
                Expr::Mul(items) => match items.as_slice() {
                    [Expr::InvCard(n), Expr::Sum { binders, body }] => {
                        match (binders.as_slice(), body.as_ref()) {
                            (
                                [Binder::Element { var, domain }],
                                Expr::Ref {
                                    base,
                                    sup: Some(Sup::Arg(GroupTerm::Var(arg))),
                                    ..
                                },
                            ) if domain == n && arg == var => {
                                let family = self.find(base, &Some(Sup::Arg(GroupTerm::One)))?;
                                let premise = self.claims.iter().position(
                                    |(c, _)| matches!(c, Claim::Representation { target } if *target == family),
                                )?;
                                let unitary = self.claims.iter().position(|(c, _)| {
                                    matches!(c, Claim::Property { target, property: Property::Unitary } if *target == family)
                                })?;
                                Some(Basis::Rule {
                                    rule: format!(
                                        "the average of the unitary representation `{}` over `{n}` is a Hermitian projector",
                                        self.defs[family].head()
                                    ),
                                    premises: vec![premise, unitary],
                                })
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                },
                // Σ_{k ∈ N} T^k with T^h = |h⟩⟨h|.
                Expr::Sum { binders, body } => {
                    match (binders.as_slice(), body.as_ref()) {
                        (
                            [Binder::Element { var, .. }],
                            Expr::Ref {
                                base,
                                sup: Some(Sup::Arg(GroupTerm::Var(arg))),
                                ..
                            },
                        ) if arg == var => {
                            let family =
                                &self.defs[self.find(base, &Some(Sup::Arg(GroupTerm::One)))?];
                            let DefSup::Param(p) = &family.sup else {
                                return None;
                            };
                            let diagonal = matches!(
                                &family.body,
                                Expr::KetBra(GroupTerm::Var(a), GroupTerm::Var(b)) if a == p && b == p
                            );
                            diagonal.then(|| Basis::Rule {
                            rule: format!("a sum of the orthogonal projectors `{}` over distinct elements", family.head()),
                            premises: Vec::new(),
                        })
                        }
                        _ => None,
                    }
                }
                _ => None,
            }
        };
        single(&def.body).unwrap_or(Basis::InstancesOnly)
    }

    /// Vary only the parameters a statement reads. Unused parameters get
    /// the first subgroup so the evaluator retains its complete environment.
    fn assignments(&self, all: &[Vec<u32>], mentioned: Option<&[String]>) -> Vec<Assignment> {
        let mut out: Vec<Assignment> = vec![Vec::new()];
        for name in &self.names.subgroups {
            let choices = if mentioned.is_some_and(|used| !used.contains(name)) {
                &all[..1]
            } else {
                all
            };
            out = out
                .into_iter()
                .flat_map(|prefix| {
                    choices.iter().map(move |s| {
                        let mut next = prefix.clone();
                        next.push((name.clone(), s.clone()));
                        next
                    })
                })
                .collect();
        }
        out
    }

    /// The assignments a theorem has to be checked on: every subgroup for a parameter
    /// its statement mentions, a single one for a parameter it does not depend on.
    fn assignments_for(&self, theorem: &OpTheorem, group: &FinGroup) -> Vec<Assignment> {
        let mut mentioned = Vec::new();
        self.subgroups_in(&theorem.lhs, &mut mentioned);
        if let Some(rhs) = &theorem.rhs {
            self.subgroups_in(rhs, &mut mentioned);
        }
        self.assignments(&group.subgroups(), Some(&mentioned))
    }

    fn describe(group: &str, assignment: &[(String, Vec<u32>)]) -> String {
        let mut out = group.to_string();
        for (name, elements) in assignment {
            out.push_str(&format!(", {name} = {}", subgroup_name(elements)));
        }
        out
    }

    /// Check one local claim on one instance. `Ok(true)` if the check looked at a
    /// subgroup parameter, so that other choices of it need their own check.
    fn check_local(
        &self,
        claim: &Claim,
        inst: &Instance<'_>,
        done: &mut BTreeSet<(String, String)>,
    ) -> Result<bool, String> {
        let g = inst.group;
        inst.used_subgroup.set(false);
        match claim {
            Claim::Property { target, property } => {
                let def = &self.defs[*target];
                for cell in inst.cells_of(def) {
                    for arg in inst.arguments(def) {
                        let op = inst.apply(*target, cell, arg, &Env::default())?;
                        // The editor needs a counterexample for this property
                        // alone. The Lean certificate verifies the full claim.
                        let holds = match property {
                            Property::Unitary => op.is_unitary(g),
                            Property::Projector => op.is_projector(g),
                            Property::Hermitian => op.is_hermitian(g),
                        };
                        if !holds {
                            return Err(format!(
                                "`{}` is not {} (at {cell:?}{})",
                                def.head(),
                                match property {
                                    Property::Unitary => "unitary",
                                    Property::Projector => "a projector",
                                    Property::Hermitian => "hermitian",
                                },
                                arg.map_or(String::new(), |x| format!(", group element {x}"))
                            ));
                        }
                    }
                }
            }
            Claim::Representation { target } => {
                let def = &self.defs[*target];
                for cell in inst.cells_of(def) {
                    let ops: Vec<QuditOp> = (0..g.order)
                        .map(|x| inst.apply(*target, cell, Some(x), &Env::default()))
                        .collect::<Result<_, _>>()?;
                    if ops[0] != QuditOp::identity(inst.n) {
                        return Err(format!(
                            "`{}` at the identity is not the identity operator",
                            def.head()
                        ));
                    }
                    for x in 0..g.order {
                        for y in 0..g.order {
                            if ops[x as usize].mul(g, &ops[y as usize])
                                != ops[g.multiply(x, y) as usize]
                            {
                                return Err(format!(
                                    "`{}` is not multiplicative: elements {x} and {y} at {cell:?}",
                                    def.head()
                                ));
                            }
                        }
                    }
                }
            }
            Claim::TermsCommute { hamiltonian } => {
                let mut terms = Vec::new();
                inst.terms(
                    &self.defs[*hamiltonian].body,
                    false,
                    &mut Env::default(),
                    &mut terms,
                )?;
                let mut any_dependent = false;
                for (i, a) in terms.iter().enumerate() {
                    any_dependent |= a.depends_on_subgroup;
                    for b in &terms[i + 1..] {
                        if !overlap(&a.op, &b.op) {
                            continue;
                        }
                        let independent = !a.depends_on_subgroup && !b.depends_on_subgroup;
                        let key = (a.label.clone(), b.label.clone());
                        if independent && done.contains(&key) {
                            continue;
                        }
                        if !a.op.commutes_with(g, &b.op) {
                            return Err(format!("{} and {} do not commute", a.label, b.label));
                        }
                        if independent {
                            done.insert(key);
                        }
                    }
                }
                inst.used_subgroup.set(any_dependent);
            }
            Claim::Condenses { .. } | Claim::CylinderDimension { .. } => {
                unreachable!("not a local claim")
            }
        }
        Ok(inst.used_subgroup.get())
    }

    /// Whether an expression, with its definitions unfolded, sums over cells of the lattice.
    pub fn has_cell_sum(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Ref { base, sup, .. } => self
                .find(base, sup)
                .is_some_and(|i| self.has_cell_sum(&self.defs[i].body)),
            Expr::Sum { binders, body } => {
                binders.iter().any(|b| matches!(b, Binder::Cell { .. })) || self.has_cell_sum(body)
            }
            Expr::Prod { body, .. } => self.has_cell_sum(body),
            Expr::Mul(items) => items.iter().any(|e| self.has_cell_sum(e)),
            Expr::Add(items) => items.iter().any(|(_, e)| self.has_cell_sum(e)),
            Expr::Commutator(a, b) => self.has_cell_sum(a) || self.has_cell_sum(b),
            Expr::Num(_) | Expr::InvCard(_) | Expr::KetBra(..) | Expr::Holonomy(_) => false,
        }
    }

    /// Identify the total lattice operator used by an implicit boundary or cylinder claim.
    fn lattice_hamiltonian(&self) -> Result<usize, String> {
        fn references(expr: &Expr, refs: &mut BTreeSet<String>) {
            match expr {
                Expr::Ref {
                    base,
                    sub: None,
                    sup: None,
                } => {
                    refs.insert(base.clone());
                }
                Expr::Mul(es) => es.iter().for_each(|e| references(e, refs)),
                Expr::Add(es) => es.iter().for_each(|(_, e)| references(e, refs)),
                Expr::Sum { body, .. } | Expr::Prod { body, .. } => references(body, refs),
                Expr::Commutator(a, b) => {
                    references(a, refs);
                    references(b, refs);
                }
                _ => {}
            }
        }
        let mut refs = BTreeSet::new();
        for def in &self.defs {
            references(&def.body, &mut refs);
        }
        let mut totals = self.defs.iter().enumerate().filter(|(_, def)| {
            def.cell.is_none()
                && def.sup == DefSup::None
                && !refs.contains(&def.base)
                && self.has_cell_sum(&def.body)
        });
        match (totals.next(), totals.next()) {
            (Some((index, _)), None) => Ok(index),
            (None, _) => Err("the program defines no total lattice Hamiltonian".into()),
            _ => Err("multiple lattice Hamiltonians are defined. Select one with `under H`".into()),
        }
    }

    /// Vertex action selected by a boundary claim without an explicit family.
    pub fn boundary_action(&self) -> Option<usize> {
        self.claims
            .iter()
            .find_map(|(c, _)| match c {
                Claim::Representation { target } => Some(*target),
                _ => None,
            })
            .or_else(|| {
                let mut actions = self.bulk_actions.values();
                let first = actions.next()?;
                if actions.next().is_some() {
                    return None;
                }
                self.find(first, &Some(Sup::Arg(GroupTerm::One)))
            })
    }

    /// The subgroup the microscopic boundary terms realize: the elements the edge terms
    /// allow, and the gauge transformations the vertex terms contain.
    fn microscopic_boundary(
        &self,
        inst: &Instance<'_>,
        hamiltonian: usize,
    ) -> Result<Vec<u32>, String> {
        let family = self.boundary_action()
            .ok_or("no family is claimed to be a representation of the group, so the gauge transformations are not identified")?;
        self.boundary_subgroup(inst, hamiltonian, family)
    }

    fn boundary_subgroup(
        &self,
        inst: &Instance<'_>,
        hamiltonian: usize,
        family: usize,
    ) -> Result<Vec<u32>, String> {
        let g = inst.group;
        let mut terms = Vec::new();
        inst.terms(
            &self.defs[hamiltonian].body,
            false,
            &mut Env::default(),
            &mut terms,
        )?;
        let minus_one = Cyclotomic::from_rational(inst.n, Rational::from_i64(-1));
        let mut net_by_cell: std::collections::BTreeMap<Cell, QuditOp> =
            std::collections::BTreeMap::new();
        for t in &terms {
            let Some(cell) = t.cell else { continue };
            if !inst.on_boundary(cell) {
                continue;
            }
            let signed = if t.negative {
                t.op.scale(&minus_one)
            } else {
                t.op.clone()
            };
            net_by_cell
                .entry(cell)
                .and_modify(|acc| *acc = acc.add(g, &signed))
                .or_insert(signed);
        }
        net_by_cell.retain(|_, op| !op.is_zero());
        let (vertex_cell, vertex_op) = net_by_cell
            .iter()
            .find(|(c, _)| matches!(c, Cell::Vertex(_)))
            .ok_or("the Hamiltonian has no nonzero vertex term on the boundary")?;
        let (&Cell::Edge(e), edge_op) = net_by_cell
            .iter()
            .find(|(c, _)| matches!(c, Cell::Edge(_)))
            .ok_or("the Hamiltonian has no nonzero edge term on the boundary")?
        else {
            unreachable!("filtered")
        };
        let allowed: Vec<u32> = (0..g.order)
            .filter(|k| !edge_op.mul(g, &QuditOp::delta(inst.n, e, *k)).is_zero())
            .collect();
        let mut gauged = Vec::new();
        for x in 0..g.order {
            let transformation =
                inst.apply(family, Some(*vertex_cell), Some(x), &Env::default())?;
            if transformation.mul(g, vertex_op) == *vertex_op {
                gauged.push(x);
            }
        }
        if allowed != gauged {
            return Err(format!(
                "the boundary edge terms allow the elements {allowed:?}, but the boundary vertex terms contain the gauge transformations {gauged:?}: the two do not describe one subgroup"
            ));
        }
        Ok(gauged)
    }

    /// Run every instance check and record the outcome on the claims.
    /// Check every claim on every instance; a claim of statement `items[i]` that the edit
    /// did not reach keeps its previous outcome.
    pub(crate) fn verify(&mut self, steps: &mut ModelSteps, items: &[Option<ItemId>]) {
        let bases: Vec<Basis> = self.claims.iter().map(|(c, _)| self.rule_for(c)).collect();
        for ((_, report), basis) in self.claims.iter_mut().zip(bases) {
            report.basis = basis;
        }
        if self.claims.is_empty() || self.instances.is_empty() {
            return;
        }
        let window = GaugeLattice::cylinder(WINDOW.0, WINDOW.1);
        let smallest = GaugeLattice::cylinder(1, 1);
        let mut outcomes: Vec<(Vec<String>, Option<String>)> =
            vec![(Vec::new(), None); self.claims.len()];
        let mut keys = Vec::with_capacity(self.claims.len());
        for (index, (claim, _)) in self.claims.iter().enumerate() {
            let item = items.get(index).copied().flatten();
            let nth = items[..index].iter().filter(|i| **i == item).count();
            let stamp = self.inputs_of(claim);
            let reads: Vec<ItemId> = item.into_iter().collect();
            let recalled =
                item.and_then(|_| steps.recall(("gauge", item, nth), &reads, false, &stamp));
            keys.push(match recalled {
                Some(outcome) => {
                    outcomes[index] = outcome;
                    None
                }
                None => Some((("gauge", item, nth), stamp)),
            });
        }
        for name in &self.instances {
            let Some(group) = FinGroup::named(name) else {
                continue;
            };
            let n = group.exponent();
            let subgroups = group.subgroups();
            let assignments = self.assignments(&subgroups, None);
            let double = std::cell::OnceCell::new();
            let theory = || {
                double
                    .get_or_init(|| crate::modular_order::DoubleTopoTheory::new(group.clone()))
                    .as_ref()
                    .map_err(|diag| diag.message.clone())
            };
            // All cylinder pairs use the same subgroup data, independent
            // of the chosen boundary at the opposite end of the cylinder.
            let mut multiplicities = BTreeMap::new();
            let mut boundary = |k: &[u32]| {
                multiplicities
                    .entry(k.to_vec())
                    .or_insert_with(|| theory()?.boundary_multiplicities(k))
                    .clone()
            };
            for (index, (claim, _)) in self.claims.iter().enumerate() {
                if keys[index].is_none() || outcomes[index].1.is_some() {
                    continue;
                }
                let mut done = BTreeSet::new();
                let mut result: Result<(), String> = Ok(());
                let mut independent = false;
                for assignment in &assignments {
                    let label = Self::describe(name, assignment);
                    let inst = Instance {
                        program: self,
                        group: &group,
                        n,
                        lattice: &window,
                        components: vec![Some(assignment.clone()), None],
                        used_subgroup: Flag::new(false),
                    };
                    let step: Result<(), String> = match claim {
                        Claim::Property { .. }
                        | Claim::Representation { .. }
                        | Claim::TermsCommute { .. } => {
                            if independent {
                                Ok(())
                            } else {
                                self.check_local(claim, &inst, &mut done)
                                    .map(|dependent| independent = !dependent)
                            }
                        }
                        Claim::Condenses {
                            subgroup,
                            hamiltonian,
                            family,
                        } => (|| {
                            let declared = assignment
                                .iter()
                                .find(|(n, _)| n == subgroup)
                                .map(|(_, e)| e.clone())
                                .ok_or_else(|| {
                                    format!("`{subgroup}` is not a declared subgroup")
                                })?;
                            crate::modular_order::verify_double_boundary(
                                theory()?,
                                &declared,
                                || match family {
                                    Some(index) => {
                                        self.boundary_subgroup(&inst, *hamiltonian, *index)
                                    }
                                    None => self.microscopic_boundary(&inst, *hamiltonian),
                                },
                            )
                            .map_err(|(code, msg)| format!("{code}:{msg}"))
                        })(),
                        Claim::CylinderDimension { hamiltonian } => (|| {
                            let Some((first, _)) = assignment.first() else {
                                return Err(
                                    "the boundaries of the cylinder need a declared subgroup"
                                        .to_string(),
                                );
                            };
                            let k = &assignment[0].1;
                            for other in &subgroups {
                                let mut top = assignment.clone();
                                top[0] = (first.clone(), other.clone());
                                let cylinder = Instance {
                                    program: self,
                                    group: &group,
                                    n,
                                    lattice: &smallest,
                                    components: vec![Some(assignment.clone()), Some(top)],
                                    used_subgroup: Flag::new(false),
                                };
                                let mut terms = Vec::new();
                                cylinder.terms(
                                    &self.defs[*hamiltonian].body,
                                    false,
                                    &mut Env::default(),
                                    &mut terms,
                                )?;
                                let mut product = QuditOp::identity(n);
                                for (i, term) in terms.iter().enumerate() {
                                    if !term.negative || !term.op.is_projector(&group) {
                                        return Err(format!(
                                            "the ground space is computed for H = −Σ of commuting projectors, and {} is not such a term",
                                            term.label
                                        ));
                                    }
                                    if terms[i + 1..]
                                        .iter()
                                        .any(|t| !term.op.commutes_with(&group, &t.op))
                                    {
                                        return Err(format!(
                                            "{} does not commute with the other terms on the cylinder",
                                            term.label
                                        ));
                                    }
                                    product = product.mul(&group, &term.op);
                                }
                                let sites: Vec<u32> = (0..smallest.edges.len() as u32).collect();
                                let trace = product.trace(&group, &sites);
                                let dimension = trace
                                    .as_rational()
                                    .filter(Rational::is_integer)
                                    .ok_or_else(|| format!("the trace of the ground-space projector is {trace}, not an integer"))?
                                    .to_string();
                                let (a, b) = (boundary(k)?, boundary(other)?);
                                let predicted: u64 = a
                                    .iter()
                                    .zip(&b)
                                    .map(|(x, y)| u64::from(*x) * u64::from(*y))
                                    .sum();
                                if dimension != predicted.to_string() {
                                    return Err(format!(
                                        "with boundaries {} and {}: the operators give dimension {dimension}, and Σ_a n_a n_a′ = {predicted}",
                                        subgroup_name(k),
                                        subgroup_name(other)
                                    ));
                                }
                            }
                            Ok(())
                        })(),
                    };
                    if let Err(reason) = step {
                        result = Err(format!("on {label}: {reason}"));
                        break;
                    }
                }
                match result {
                    Ok(()) => outcomes[index].0.push(format!(
                        "{name}{}",
                        if assignments.len() > 1 && !independent {
                            format!(" (all {} choices of the subgroup)", assignments.len())
                        } else {
                            String::new()
                        }
                    )),
                    Err(reason) => outcomes[index].1 = Some(reason),
                }
            }
        }
        for (key, outcome) in keys.into_iter().zip(&outcomes) {
            if let Some((key, stamp)) = key {
                steps.record(key, stamp, outcome);
            }
        }
        for ((_, report), (verified, failure)) in self.claims.iter_mut().zip(outcomes) {
            report.verified = verified;
            if let Some(reason) = failure {
                let (code, message) = match reason.split_once("E0372:") {
                    Some((head, tail)) => (DiagCode::E0372, format!("{head}{tail}")),
                    None => match reason.split_once("E0373:") {
                        Some((head, tail)) => (DiagCode::E0373, format!("{head}{tail}")),
                        None => (DiagCode::E0303, reason.clone()),
                    },
                };
                self.diagnostics.push(
                    Diagnostic::error(code, format!("claim `{}` fails {message}", report.text))
                        .with_primary_label(report.span, "this claim"),
                );
                report.failure = Some(message);
            }
        }
    }

    /// Everything checking `claim` reads: the claim, the instances, the declared names
    /// and actions, the name of every operator, which fixes what a reference finds, and
    /// the operators it reaches through its targets and the references of their bodies.
    fn inputs_of(&self, claim: &Claim) -> String {
        fn bases(expr: &Expr, out: &mut Vec<String>) {
            match expr {
                Expr::Ref { base, .. } => out.push(base.clone()),
                Expr::Sum { body, .. } | Expr::Prod { body, .. } => bases(body, out),
                Expr::Mul(items) => items.iter().for_each(|e| bases(e, out)),
                Expr::Add(items) => items.iter().for_each(|(_, e)| bases(e, out)),
                Expr::Commutator(a, b) => {
                    bases(a, out);
                    bases(b, out);
                }
                Expr::Num(_) | Expr::InvCard(_) | Expr::KetBra(..) | Expr::Holonomy(_) => {}
            }
        }
        let mut pending: Vec<usize> = match claim {
            Claim::Property { target, .. } | Claim::Representation { target } => vec![*target],
            Claim::TermsCommute { hamiltonian } | Claim::CylinderDimension { hamiltonian } => {
                vec![*hamiltonian]
            }
            Claim::Condenses {
                hamiltonian,
                family,
                ..
            } => std::iter::once(*hamiltonian).chain(*family).collect(),
        };
        let mut reached = BTreeSet::new();
        while let Some(index) = pending.pop() {
            let Some(def) = self.defs.get(index) else {
                continue;
            };
            if !reached.insert(index) {
                continue;
            }
            let mut named = Vec::new();
            bases(&def.body, &mut named);
            pending.extend((0..self.defs.len()).filter(|j| named.contains(&self.defs[*j].base)));
        }
        let directory: Vec<_> = self
            .defs
            .iter()
            .map(|d| (&d.base, &d.sup, &d.cell, d.boundary_only))
            .collect();
        let bodies: Vec<_> = reached.iter().map(|i| (i, &self.defs[*i].body)).collect();
        format!(
            "{claim:?}{:?}{:?}{}{:?}{:?}{directory:?}{bodies:?}",
            self.instances, self.names, self.has_dof, self.topo, self.bulk_actions
        )
    }

    /// The subgroup parameters an expression mentions.
    pub fn subgroups_in(&self, expr: &Expr, out: &mut Vec<String>) {
        let mut note = |name: &String| {
            if *name != self.names.group && !out.contains(name) {
                out.push(name.clone());
            }
        };
        match expr {
            Expr::InvCard(name) => note(name),
            Expr::Ref { base, sup, .. } => {
                if let Some(Sup::Label(l)) = sup {
                    note(l);
                }
                if let Some(i) = self.find(base, sup) {
                    self.subgroups_in(&self.defs[i].body, out);
                }
            }
            Expr::Sum { binders, body } => {
                for binder in binders {
                    if let Binder::Element { domain, .. } = binder {
                        note(domain);
                    }
                }
                self.subgroups_in(body, out);
            }
            Expr::Prod { body, .. } => self.subgroups_in(body, out),
            Expr::Mul(items) => items.iter().for_each(|e| self.subgroups_in(e, out)),
            Expr::Add(items) => items.iter().for_each(|(_, e)| self.subgroups_in(e, out)),
            Expr::Commutator(a, b) => {
                self.subgroups_in(a, out);
                self.subgroups_in(b, out);
            }
            Expr::Num(_) | Expr::KetBra(..) | Expr::Holonomy(_) => {}
        }
    }

    /// Evaluate an operator theorem on every assignment on this lattice.
    pub fn theorem_cases(
        &self,
        theorem: &OpTheorem,
        group: &FinGroup,
        lattice: &GaugeLattice,
    ) -> Result<Vec<OpCase>, String> {
        let n = group.exponent();
        let components = lattice
            .vertex_boundary
            .iter()
            .flatten()
            .max()
            .map_or(0, |b| b + 1);
        let mut cases = Vec::new();
        for assignment in self.assignments_for(theorem, group) {
            let inst = Instance {
                program: self,
                group,
                n,
                lattice,
                components: vec![Some(assignment.clone()); components],
                used_subgroup: Flag::new(false),
            };
            cases.extend(self.cases(theorem, &inst, &assignment)?);
        }
        Ok(cases)
    }

    /// The free cells and group elements of a theorem's statement.
    pub fn free_of(&self, theorem: &OpTheorem) -> (Vec<(String, CellKind, bool)>, Vec<String>) {
        let mut cells: Vec<(String, CellKind, bool)> = Vec::new();
        let mut elems: Vec<String> = Vec::new();
        self.free(&theorem.lhs, &mut cells, &mut elems);
        if let Some(rhs) = &theorem.rhs {
            self.free(rhs, &mut cells, &mut elems);
        }
        (cells, elems)
    }

    /// The statement of a theorem on every assignment of its free cells and elements.
    fn cases(
        &self,
        theorem: &OpTheorem,
        inst: &Instance<'_>,
        assignment: &[(String, Vec<u32>)],
    ) -> Result<Vec<OpCase>, String> {
        let (cells, elems) = self.free_of(theorem);
        let domains: Vec<Vec<Cell>> = cells
            .iter()
            .map(|(_, kind, boundary)| inst.cells(*kind, boundary.then_some(true)))
            .collect();
        let sizes: Vec<usize> = domains
            .iter()
            .map(Vec::len)
            .chain(elems.iter().map(|_| inst.group.order as usize))
            .collect();
        let mut out = Vec::new();
        if sizes.contains(&0) {
            return Ok(out);
        }
        let mut choice = vec![0usize; sizes.len()];
        'all: loop {
            let mut env = Env::default();
            for (i, (var, _, _)) in cells.iter().enumerate() {
                env.cells.push((var.clone(), domains[i][choice[i]]));
            }
            for (i, var) in elems.iter().enumerate() {
                env.elems
                    .push((var.clone(), choice[cells.len() + i] as u32));
            }
            let lhs = inst.eval(&theorem.lhs, &mut env)?;
            let holds = match &theorem.rhs {
                None => lhs.is_zero(),
                Some(rhs) => lhs == inst.eval(rhs, &mut env)?,
            };
            out.push(OpCase {
                assignment: assignment.to_vec(),
                cells: env.cells.clone(),
                elems: env.elems.clone(),
                holds,
            });
            for (i, c) in choice.iter_mut().enumerate() {
                *c += 1;
                if *c < sizes[i] {
                    continue 'all;
                }
                *c = 0;
            }
            break;
        }
        Ok(out)
    }

    /// Search the instances of an operator theorem for a counterexample.
    pub fn falsify(&self, theorem: &OpTheorem) -> Result<Option<String>, String> {
        let window = GaugeLattice::cylinder(WINDOW.0, WINDOW.1);
        for name in &theorem.falsify {
            let group = FinGroup::named(name)
                .ok_or_else(|| format!("`{name}` is not a known finite group"))?;
            let n = group.exponent();
            for assignment in self.assignments_for(theorem, &group) {
                let inst = Instance {
                    program: self,
                    group: &group,
                    n,
                    lattice: &window,
                    components: vec![Some(assignment.clone()), None],
                    used_subgroup: Flag::new(false),
                };
                if let Some(case) = self
                    .cases(theorem, &inst, &assignment)?
                    .into_iter()
                    .find(|c| !c.holds)
                {
                    return Ok(Some(format!(
                        "{} with {}",
                        Self::describe(name, &assignment),
                        case.describe()
                    )));
                }
            }
        }
        Ok(None)
    }

    /// The free cell indices (with whether a boundary-only family uses them) and free
    /// group elements of an expression.
    fn free(
        &self,
        expr: &Expr,
        cells: &mut Vec<(String, CellKind, bool)>,
        elems: &mut Vec<String>,
    ) {
        fn vars(t: &GroupTerm, out: &mut Vec<String>) {
            match t {
                GroupTerm::Var(v) => {
                    if !out.contains(v) {
                        out.push(v.clone());
                    }
                }
                GroupTerm::One => {}
                GroupTerm::Mul(a, b) => {
                    vars(a, out);
                    vars(b, out);
                }
                GroupTerm::Inv(a) => vars(a, out),
            }
        }
        match expr {
            Expr::Ref { base, sup, sub } => {
                if let Some(Sup::Arg(t)) = sup {
                    vars(t, elems);
                }
                let Some(def) = self.find(base, sup).map(|i| &self.defs[i]) else {
                    return;
                };
                if let Some(var) = sub {
                    let kind = def.cell.as_ref().map_or(CellKind::Edge, |(_, k)| *k);
                    match cells.iter_mut().find(|(v, _, _)| v == var) {
                        Some(entry) => entry.2 |= def.boundary_only,
                        None => cells.push((var.clone(), kind, def.boundary_only)),
                    }
                }
            }
            Expr::Mul(items) => items.iter().for_each(|e| self.free(e, cells, elems)),
            Expr::Add(items) => items.iter().for_each(|(_, e)| self.free(e, cells, elems)),
            Expr::Commutator(a, b) => {
                self.free(a, cells, elems);
                self.free(b, cells, elems);
            }
            // Closed forms inside a theorem statement bind their own variables.
            Expr::Sum { .. }
            | Expr::Prod { .. }
            | Expr::Num(_)
            | Expr::InvCard(_)
            | Expr::KetBra(..)
            | Expr::Holonomy(_) => {}
        }
    }
}

// ---------------------------------------------------------------------------------------
// Reading the program
// ---------------------------------------------------------------------------------------

/// The finite-group declarations a lattice gauge model is read against.
pub(crate) struct GroupDeclarations {
    groups: Vec<String>,
    subgroups: Vec<(String, String)>,
    instance: Option<(String, Span)>,
}

/// The group declarations of a program, when it declares a finite group or gauges a named
/// one on an oriented lattice; a program without them states no lattice gauge model.
pub(crate) fn selected(declared: &Declarations) -> Option<GroupDeclarations> {
    let mut groups = Vec::new();
    let mut subgroups = Vec::new();
    let mut instance = None;
    let mut oriented = false;
    for (decl, span) in declared.givens() {
        let names = decl.names.iter().map(SmolStr::to_string);
        match &decl.identity {
            GivenIdentity::FiniteGroup { instance: fixed } => {
                if let Some(factors) = fixed {
                    instance = Some((GivenIdentity::topo_group_name(factors).to_string(), span));
                }
                groups.extend(names);
            }
            GivenIdentity::Subgroup { of } => {
                subgroups.extend(names.map(|n| (n, of.to_string())));
            }
            GivenIdentity::Lattice(spec) => oriented |= spec.oriented,
            _ => {}
        }
    }
    if groups.is_empty() && oriented {
        for (item, span) in declared.statements() {
            if let Item::Define(decl) = item
                && let DefinitionForm::Expression(body) = &decl.form
                && let Some([symmetry, ..]) = construction(body, "gauge")
                && let Some(name) = symmetry.name()
                && FinGroup::named(name).is_some()
            {
                groups.push(name.to_owned());
                instance = Some((name.to_owned(), span));
                break;
            }
        }
    }
    (!groups.is_empty()).then_some(GroupDeclarations {
        groups,
        subgroups,
        instance,
    })
}

/// The lattice gauge model of a program with the group declarations `groups`.
pub(crate) fn elaborate(
    declared: &Declarations,
    groups: GroupDeclarations,
    steps: &mut ModelSteps,
) -> GaugeProgram {
    analyze_instance(
        declared,
        &groups.groups,
        &groups.subgroups,
        groups.instance,
        steps,
    )
}

fn error(code: DiagCode, span: Span, message: String) -> Diagnostic {
    Diagnostic::error(code, message).with_primary_label(span, "here")
}

/// Every name the program writes, which a generated definition must not take.
fn written_names(declared: &Declarations) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for (item, _) in declared.statements() {
        match item {
            Item::Given(decl) => names.extend(decl.names.iter().map(SmolStr::to_string)),
            Item::Define(decl) => {
                for head in &decl.heads {
                    collect_names(head, &mut names);
                }
                collect_names(&decl.form.written(), &mut names);
            }
            Item::Claim(decl) => {
                for clause in &decl.clauses {
                    match clause {
                        ClaimKind::Property { targets, .. } => {
                            for target in targets {
                                collect_names(target, &mut names);
                            }
                        }
                        ClaimKind::Representation { family, .. } => {
                            collect_names(family, &mut names);
                        }
                        ClaimKind::Commutation { of, under } => {
                            names.insert(of.to_string());
                            names.extend(under.iter().map(SmolStr::to_string));
                        }
                        ClaimKind::CylinderSpace { under, .. }
                        | ClaimKind::Condenses { under, .. } => {
                            names.extend(under.iter().map(SmolStr::to_string));
                        }
                        _ => {}
                    }
                }
            }
            Item::Theorem(theorem) => {
                for claim in theorem.claims() {
                    for equation in &claim.conclusions {
                        collect_names(&equation.lhs, &mut names);
                        collect_names(&equation.rhs, &mut names);
                    }
                }
            }
            _ => {}
        }
    }
    names
}

/// The program read from the declarations other than claims, checks and theorems; a
/// step over all of them, since a definition takes the generated names and the operator
/// indices the earlier ones leave.
fn read_declarations(
    declared: &Declarations,
    groups: &[String],
    subgroups: &[(String, String)],
    instance: &Option<(String, Span)>,
) -> GaugeProgram {
    let mut program = GaugeProgram::default();
    let Some(group) = groups.first() else {
        return program;
    };
    if let Some((name, origin)) = instance {
        if FinGroup::named(name).is_none() {
            program.diagnostics.push(
                Diagnostic::error(DiagCode::E0370, format!("unknown finite group {name}"))
                    .with_primary_label(*origin, "group declaration"),
            );
        } else {
            program.instances.push(name.clone());
        }
    }
    program.names.group = group.clone();
    program.names.subgroups = subgroups
        .iter()
        .filter(|(_, of)| of == group)
        .map(|(n, _)| n.clone())
        .collect();

    let mut unknown_kinds: Vec<(Span, String, &'static str)> = Vec::new();
    for (decl, span) in declared.givens() {
        for name in &decl.names {
            match &decl.identity {
                GivenIdentity::Lattice(spec) => {
                    if !spec.oriented {
                        program.diagnostics.push(
                            error(
                                DiagCode::E0370,
                                span,
                                format!("the lattice `{name}` carries `Qudit<{group}>` on its edges and needs an orientation"),
                            )
                            .with_help(format!("write `given {name} : oriented square lattice …`"))
                            .with_note("for a non-abelian group, reversing an edge inverts its label"),
                        );
                    }
                    program.names.lattice = Some(name.to_string());
                }
                GivenIdentity::Boundary { host, .. } => {
                    if program.names.lattice.as_deref() != Some(host.as_str()) {
                        program.diagnostics.push(error(
                            DiagCode::E0101,
                            span,
                            format!("`{host}` is not a declared lattice"),
                        ));
                    }
                    program.names.boundary = Some(name.to_string());
                }
                GivenIdentity::EdgeBasis {
                    group: declared, ..
                } => {
                    if declared != group {
                        program.diagnostics.push(
                            error(
                                DiagCode::E0370,
                                span,
                                format!(
                                    "`{declared}` in the edge space is not a declared finite group"
                                ),
                            )
                            .with_help(format!("write `given {declared} : finite group`")),
                        );
                    }
                    program.has_dof = true;
                }
                GivenIdentity::Qudit {
                    group: declared, ..
                } => {
                    if declared != group {
                        program.diagnostics.push(
                            error(
                                DiagCode::E0370,
                                span,
                                format!(
                                    "`{declared}` in `Qudit<{declared}>` is not a declared finite group"
                                ),
                            )
                            .with_help(format!("write `given {declared} : finite group`")),
                        );
                    }
                    program.has_dof = true;
                }
                GivenIdentity::TopoOrder { group: of, .. } => {
                    let of = GivenIdentity::topo_group_name(of);
                    if of == group.as_str() {
                        program.topo = Some((name.to_string(), of.to_string()));
                    } else {
                        program.diagnostics.push(error(
                            DiagCode::E0101,
                            span,
                            format!(
                                "`{name}` is not the quantum double `D({group})` of the declared group"
                            ),
                        ));
                    }
                }
                GivenIdentity::FiniteGroup { .. }
                | GivenIdentity::Subgroup { .. }
                | GivenIdentity::Dataset { .. }
                | GivenIdentity::RibbonCoefficients { .. } => {}
                other => unknown_kinds.push((span, name.to_string(), other.noun())),
            }
        }
    }

    let reserved = written_names(declared);
    let mut orders = crate::cohomology_model::Context::default();
    let mut matter: BTreeMap<String, Written> = BTreeMap::new();
    let fixed_group = instance
        .as_ref()
        .and_then(|(name, _)| FinGroup::named(name));
    if let Some(g) = &fixed_group {
        orders.groups.insert(group.clone(), g.clone());
    }
    for (item, span) in declared.statements() {
        let Item::Define(decl) = item else {
            continue;
        };
        let [head] = decl.heads.as_slice() else {
            program.diagnostics.push(error(
                DiagCode::E0002,
                span,
                "expected `define NAME ≔ operator`".to_string(),
            ));
            continue;
        };
        let name = head.to_string();
        let body = match &decl.form {
            DefinitionForm::Expression(body) => Some(body),
            _ => None,
        };
        let names_order = |body: &Written| {
            construction(body, "stack").is_some()
                || construction(body, "condense").is_some()
                || applied(body, "D").is_some()
                || matches!(
                    body,
                    Written::Binary {
                        operator: Operator::BoxTimes,
                        ..
                    }
                )
                || body
                    .name()
                    .is_some_and(|known| orders.orders.contains_key(known))
        };
        let result = if matter.contains_key(&name)
            || orders.orders.contains_key(&name)
            || orders.algebras.contains_key(&name)
            || program.defs.iter().any(|d| d.base == name)
        {
            Err((DiagCode::E0101, format!("duplicate definition {name}")))
        } else if let Some(body) =
            body.filter(|b| applied(b, "𝒜").is_some() || applied(b, "Fun").is_some())
        {
            orders.algebras.insert(name.clone(), body.clone());
            Ok(())
        } else if let Some(body) = body.filter(|b| construction(b, "paramagnet").is_some()) {
            match vertex_construction(body) {
                Some((false, site)) if program.names.lattice.as_deref() == Some(site) => {
                    matter.insert(name.clone(), body.clone());
                    Ok(())
                }
                _ => Err((
                    DiagCode::E0101,
                    "paramagnet requires vertices of the declared lattice".into(),
                )),
            }
        } else if let Some(body) = body.filter(|b| names_order(b)) {
            orders
                .order(body)
                .map(|order| {
                    orders.orders.insert(name.clone(), order);
                })
                .map_err(|msg| (DiagCode::E0101, msg))
        } else {
            program
                .define_surface(
                    decl,
                    span,
                    &reserved,
                    &orders,
                    &matter,
                    instance.as_ref().map(|(g, _)| g.as_str()),
                )
                .and_then(|()| {
                    if program.bulk_actions.contains_key(&name)
                        && let Some(g) = &fixed_group
                    {
                        let order = crate::modular_order::ModularOrder::double(g.clone())
                            .map_err(|msg| (DiagCode::E0101, msg))?;
                        orders.orders.insert(name.clone(), order);
                        orders.edge_models.insert(name.clone());
                    }
                    Ok(())
                })
        };
        if let Err((code, msg)) = result {
            program
                .diagnostics
                .push(error(code, span, format!("in `define {name}`: {msg}")));
        }
    }
    program.orders = orders.orders;
    if !program.defs.is_empty() && !program.has_dof {
        program.diagnostics.push(
            Diagnostic::error(
                DiagCode::E0370,
                format!("the operators act on `Qudit<{group}>`, but no edge space is declared"),
            )
            .with_primary_label(program.defs[0].span, "first operator")
            .with_help(format!(
                "write `given |g⟩ : basis of ℂ[{group}] on edges(Λ) for g ∈ {group}`"
            )),
        );
    }

    program.active = program.has_dof || program.names.lattice.is_some() || !program.defs.is_empty();
    if program.active {
        for (span, name, kind) in unknown_kinds {
            program.diagnostics.push(error(
                DiagCode::E0101,
                span,
                format!(
                    "`{name}` is {kind}, not a kind a model over the group parameter `{group}` uses"
                ),
            ));
        }
        for (item, span) in declared.statements() {
            let what = match item {
                Item::Expand(_) => "expand",
                Item::Estimate(_) | Item::Infer(_) => "estimate",
                Item::Compare(_) => "compare",
                Item::Require(_) => "require",
                _ => continue,
            };
            program.diagnostics.push(error(
                DiagCode::E0002,
                span,
                format!("`{what}` is not available in a model over the group parameter `{group}`"),
            ));
        }
    }
    program
}

/// Whether the declarations step of the program reads `item`.
fn declares(item: &Item) -> bool {
    !matches!(item, Item::Claim(_) | Item::Check(_) | Item::Theorem(_))
}

fn analyze_instance(
    declared: &Declarations,
    groups: &[String],
    subgroups: &[(String, String)],
    instance: Option<(String, Span)>,
    steps: &mut ModelSteps,
) -> GaugeProgram {
    let reads: Vec<ItemId> = declared
        .items
        .iter()
        .filter(|(_, item)| declares(item))
        .map(|(id, _)| id)
        .collect();
    let stamp = format!(
        "{reads:?}{:?}{groups:?}{subgroups:?}{instance:?}",
        written_names(declared)
    );
    let mut program = steps.step(("gauge", None, 0), &reads, true, stamp, || {
        read_declarations(declared, groups, subgroups, &instance)
    });
    let Some(group) = groups.first() else {
        return program;
    };
    let fixed_group = instance
        .as_ref()
        .and_then(|(name, _)| FinGroup::named(name));
    if program.active {
        for (item, span) in declared.statements() {
            let Item::Claim(decl) = item else {
                continue;
            };
            for clause in &decl.clauses {
                match program.read_claim(clause) {
                    Ok(claims) => {
                        for claim in claims {
                            let text = match &claim {
                                Claim::Property { target, property } => format!(
                                    "{} : {}",
                                    program.defs[*target].head(),
                                    match property {
                                        Property::Unitary => "unitary",
                                        Property::Projector => "projector",
                                        Property::Hermitian => "hermitian",
                                    }
                                ),
                                _ => clause.to_string(),
                            };
                            program.claims.push((
                                claim,
                                ClaimReport {
                                    text,
                                    basis: Basis::InstancesOnly,
                                    verified: Vec::new(),
                                    failure: None,
                                    span,
                                },
                            ));
                        }
                    }
                    Err((code, reason)) => program.diagnostics.push(error(
                        code,
                        span,
                        format!("in claim `{clause}`: {reason}"),
                    )),
                }
            }
        }
        program.read_checks_and_theorems(declared, group);
    }
    if let (Some(fixed), Some((_, origin))) = (fixed_group, &instance)
        && program
            .instances
            .iter()
            .any(|name| FinGroup::named(name).is_none_or(|g| g.mul != fixed.mul))
    {
        let check = declared
            .statements()
            .filter_map(|(item, span)| matches!(item, Item::Check(_)).then_some(span))
            .last();
        program.diagnostics.push(error(
            DiagCode::E0370,
            check.unwrap_or(*origin),
            format!(
                "check uses a different group from the declared {group} = {}",
                fixed.name
            ),
        ));
    }
    let mut unique = BTreeSet::new();
    program.instances.retain(|g| unique.insert(g.clone()));
    let items: Vec<Option<ItemId>> = program
        .claims
        .iter()
        .map(|(_, report)| {
            declared
                .spans
                .iter()
                .find(|(_, span)| **span == report.span)
                .map(|(id, _)| *id)
        })
        .collect();
    program.verify(steps, &items);
    program
}

impl GaugeProgram {
    /// The instances the `check` statements name, and the theorems about the lattice
    /// operators: those whose quantifier lists declared names without kinds
    /// (`for all G, K : …`).
    fn read_checks_and_theorems(&mut self, declared: &Declarations, group: &str) {
        for (item, span) in declared.statements() {
            match item {
                Item::Check(check) => {
                    let mut found = false;
                    let mut named = Vec::new();
                    let mut ambient = Vec::new();
                    for binding in &check.instances {
                        if let Some(names) = binding.groups_of(group) {
                            named.extend(names.iter().cloned());
                            found = true;
                        } else if let GroupRange::SubgroupsOf(of) = &binding.range
                            && self.names.subgroups.iter().any(|k| *k == binding.name)
                        {
                            ambient.push((binding, of));
                        } else {
                            self.diagnostics.push(error(
                                DiagCode::E0002,
                                span,
                                format!("`{binding}` does not name an instance"),
                            ));
                        }
                    }
                    for (binding, of) in ambient {
                        if of.as_str() == group {
                            continue;
                        }
                        let Some(fixed) = FinGroup::named(of) else {
                            self.diagnostics.push(error(
                                DiagCode::E0370,
                                span,
                                format!("in `{binding}`: `{of}` is neither `{group}` nor a known finite group"),
                            ));
                            continue;
                        };
                        if let Some(other) = named
                            .iter()
                            .find(|n| FinGroup::named(n).is_some_and(|g| g.mul != fixed.mul))
                        {
                            self.diagnostics.push(error(
                                DiagCode::E0370,
                                span,
                                format!(
                                    "in `{binding}`: `{}` ranges over the subgroups of `{group}`, which is {other} here, not {of}",
                                    binding.name
                                ),
                            ));
                        }
                    }
                    self.instances.extend(named);
                    if !found {
                        self.diagnostics.push(error(
                            DiagCode::E0002,
                            span,
                            format!("the check names no instance of `{group}`"),
                        ));
                    }
                    if let Some(bad) = self.instances.iter().find(|n| FinGroup::named(n).is_none())
                    {
                        self.diagnostics.push(error(
                            DiagCode::E0002,
                            span,
                            format!("`{bad}` is not a known finite group"),
                        ));
                        self.instances.retain(|n| FinGroup::named(n).is_some());
                    }
                }
                Item::Theorem(theorem) => {
                    // A statement that is not about lattice operators is left to the
                    // ribbon theorem reader.
                    if let Some(theorem) = self.operator_theorem(theorem, group, span) {
                        self.theorems.push(theorem);
                    }
                }
                _ => {}
            }
        }
    }

    fn operator_theorem(
        &self,
        theorem: &TheoremDecl,
        group: &str,
        span: Span,
    ) -> Option<OpTheorem> {
        let declared = |name: &str| name == group || self.names.subgroups.iter().any(|k| k == name);
        if theorem
            .params
            .iter()
            .any(|p| p.kind.is_some() || !declared(&p.name))
        {
            return None;
        }
        let [TheoremStep::Claim(claim)] = theorem.steps.as_slice() else {
            return None;
        };
        let [equation] = claim.conclusions.as_slice() else {
            return None;
        };
        if claim.elements.is_some() || !claim.hypotheses.is_empty() {
            return None;
        }
        let lhs = read_expr(&equation.lhs, &self.names).ok()?;
        let rhs = match equation.rhs.integer() {
            Some(0) => None,
            _ => Some(read_expr(&equation.rhs, &self.names).ok()?),
        };
        let mut cells = Vec::new();
        let mut elems = Vec::new();
        self.free(&lhs, &mut cells, &mut elems);
        if let Some(rhs) = &rhs {
            self.free(rhs, &mut cells, &mut elems);
        }
        let mut scope: Vec<(String, CellKind)> =
            cells.iter().map(|(v, k, _)| (v.clone(), *k)).collect();
        self.resolve(&lhs, &mut elems.clone(), &mut scope, false)
            .ok()?;
        if let Some(rhs) = &rhs {
            self.resolve(rhs, &mut elems.clone(), &mut scope, false)
                .ok()?;
        }
        let falsify = match &theorem.falsify {
            None => Vec::new(),
            Some(binding) => match (&binding.range, binding.name == group) {
                (GroupRange::AnyOf(names), true) => names.clone(),
                _ => return None,
            },
        };
        if falsify.iter().any(|n| FinGroup::named(n).is_none()) {
            return None;
        }
        Some(OpTheorem {
            name: theorem.name.as_ref().map_or_else(
                || format!("theorem_{}", self.theorems.len() + 1),
                ToString::to_string,
            ),
            lhs,
            rhs,
            falsify,
            text: equation.text.clone(),
            span,
        })
    }

    fn define_surface(
        &mut self,
        decl: &DefineDecl,
        span: Span,
        reserved: &BTreeSet<String>,
        orders: &crate::cohomology_model::Context,
        matter: &BTreeMap<String, Written>,
        instance: Option<&str>,
    ) -> Result<(), (DiagCode, String)> {
        let err = |e: String| (DiagCode::E0101, e);
        let [head] = decl.heads.as_slice() else {
            return Err(err("a construction defines one name".into()));
        };
        let name = head.to_string();
        let lattice = self.names.lattice.clone().unwrap_or_default();
        let group = self.names.group.clone();
        let mut definitions = Vec::new();
        let mut emit = |base: &str,
                        param: Option<&String>,
                        cell: Option<(&str, CellKind)>,
                        boundary_only,
                        body,
                        text: String| {
            let def = Def {
                base: base.into(),
                sup: param.cloned().map_or(DefSup::None, DefSup::Param),
                cell: cell.map(|(v, k)| (v.to_string(), k)),
                boundary_only,
                body,
                span,
            };
            definitions.push((def, text));
        };
        let reference = |base: &str, sub: &str, arg: Option<&String>| Expr::Ref {
            base: base.into(),
            sub: Some(sub.into()),
            sup: arg.map(|a| Sup::Arg(GroupTerm::var(a))),
        };
        let sum = |binder, body| Expr::Sum {
            binders: vec![binder],
            body: Box::new(body),
        };
        let elements = |var: &str, domain: &str| Binder::Element {
            var: var.into(),
            domain: domain.into(),
        };
        let cells = |var: &str, on_boundary| Binder::Cell {
            var: var.into(),
            on_boundary,
        };
        let average = |domain: &str, element: &String, vertex: &str| {
            Expr::Mul(vec![
                Expr::InvCard(domain.into()),
                sum(
                    elements(element, domain),
                    reference(vertex, "v", Some(element)),
                ),
            ])
        };
        let v = Some(("v", CellKind::Vertex));
        let fresh = |base: &str| {
            let mut id = format!("{name}{base}");
            while reserved.contains(&id)
                || self.defs.iter().any(|d| d.base == id)
                || id == group
                || self.names.subgroups.contains(&id)
            {
                id.push('′');
            }
            id
        };
        let body = match &decl.form {
            DefinitionForm::Expression(body) => Some(body),
            _ => None,
        };
        let kind;
        let source;
        let mut action = None;
        let mut verify_boundary = None;
        if let Some(body) = body
            && let Some(parts) = construction(body, "gauge")
        {
            kind = "gauge";
            let (symmetry, model) = match parts {
                [symmetry, word, model] if word.is_word("in") => (symmetry, model),
                _ => return Err(err("expected gauge G in M".into())),
            };
            let model = model.unparenthesized();
            let declared = model.name().and_then(|m| matter.get(m));
            source = declared.map_or_else(
                || body.to_string(),
                |matter| format!("gauge {symmetry} in ({matter})"),
            );
            let model = declared.unwrap_or(model);
            if !symmetry.is_name(&group)
                || lattice.is_empty()
                || vertex_construction(model) != Some((false, lattice.as_str()))
            {
                return Err(err(format!(
                    "expected the on-site {group} paramagnet on vertices({lattice})"
                )));
            }
            let left = fresh("Left");
            let right = fresh("Right");
            let vertex = fresh("Action");
            let star = fresh("Star");
            let flux = fresh("Flux");
            let element = fresh("Element");
            let label = fresh("Label");
            let bulk_vertices = self
                .names
                .boundary
                .as_ref()
                .map_or("v".to_owned(), |b| format!("{{v ∉ {b}}}"));
            let g = GroupTerm::var(&element);
            let h = GroupTerm::var(&label);
            let translation = |image| sum(elements(&label, &group), Expr::KetBra(image, h.clone()));
            emit(
                &left,
                Some(&element),
                None,
                false,
                translation(g.clone().times(h.clone())),
                format!("Σ_{{{label} ∈ {group}}} |{element} {label}⟩⟨{label}|"),
            );
            emit(
                &right,
                Some(&element),
                None,
                false,
                translation(h.clone().times(g.inv())),
                format!("Σ_{{{label} ∈ {group}}} |{label} {element}⁻¹⟩⟨{label}|"),
            );
            let prod = |base: &str, outgoing| Expr::Prod {
                var: "l".into(),
                outgoing,
                of: "v".into(),
                body: Box::new(reference(base, "l", Some(&element))),
            };
            emit(
                &vertex,
                Some(&element),
                v,
                false,
                Expr::Mul(vec![prod(&left, true), prod(&right, false)]),
                format!("∏_{{l out of v}} {left}^{element}_l · ∏_{{l into v}} {right}^{element}_l"),
            );
            emit(
                &star,
                None,
                v,
                false,
                average(&group, &element, &vertex),
                format!("1/|{group}| Σ_{{{element} ∈ {group}}} {vertex}_v^{element}"),
            );
            emit(
                &flux,
                None,
                Some(("p", CellKind::Plaquette)),
                false,
                Expr::Holonomy("p".into()),
                "projector onto holonomy(∂p) = 1".into(),
            );
            emit(
                &name,
                None,
                None,
                false,
                Expr::Add(vec![
                    (
                        true,
                        sum(
                            cells("v", self.names.boundary.as_ref().map(|_| false)),
                            reference(&star, "v", None),
                        ),
                    ),
                    (true, sum(cells("p", None), reference(&flux, "p", None))),
                ]),
                format!("− Σ_{bulk_vertices} {star}_v − Σ_p {flux}_p"),
            );
            action = Some(vertex);
        } else if let Some(body) = body
            && let Some(parsed) = boundary_construction(body)
        {
            kind = "boundary";
            let [bulk, boundary, algebra] = parsed.map_err(err)?;
            let boundary = boundary
                .name()
                .filter(|b| self.names.boundary.as_deref() == Some(*b))
                .ok_or_else(|| err(format!("unknown boundary {boundary}")))?;
            let algebra = algebra
                .name()
                .and_then(|a| orders.algebras.get(a))
                .unwrap_or(algebra);
            let subgroup = match applied(algebra, "𝒜") {
                Some([subgroup]) => subgroup.name(),
                _ => None,
            }
            .filter(|k| self.names.subgroups.iter().any(|n| n == *k))
            .ok_or_else(|| {
                (
                    DiagCode::E0372,
                    format!("expected 𝒜(K) for a declared subgroup of {group}"),
                )
            })?;
            let vertex = bulk
                .name()
                .and_then(|b| self.bulk_actions.get(b))
                .ok_or_else(|| err(format!("{bulk} is not a gauged D({group}) fixed point")))?;
            source = body.to_string();
            let star = fresh("Star");
            let delta = fresh("Delta");
            let edge = fresh("Edge");
            let element = fresh("Element");
            emit(
                &star,
                None,
                v,
                true,
                average(subgroup, &element, vertex),
                format!(
                    "1/|{subgroup}| Σ_{{{element} ∈ {subgroup}}} {vertex}_v^{element} for v ∈ vertices({boundary})"
                ),
            );
            let g = GroupTerm::var(&element);
            emit(
                &delta,
                Some(&element),
                None,
                false,
                Expr::KetBra(g.clone(), g),
                format!("|{element}⟩⟨{element}|"),
            );
            emit(
                &edge,
                None,
                Some(("l", CellKind::Edge)),
                true,
                sum(
                    elements(&element, subgroup),
                    reference(&delta, "l", Some(&element)),
                ),
                format!(
                    "Σ_{{{element} ∈ {subgroup}}} {delta}^{element}_l for l ∈ edges({boundary})"
                ),
            );
            emit(
                &name,
                None,
                None,
                false,
                Expr::Add(vec![
                    (
                        false,
                        sum(cells("v", Some(true)), reference(&star, "v", None)),
                    ),
                    (
                        false,
                        sum(cells("l", Some(true)), reference(&edge, "l", None)),
                    ),
                ]),
                format!("Σ_{{v ∈ {boundary}}} {star}_v + Σ_{{l ∈ {boundary}}} {edge}_l"),
            );
            verify_boundary = Some((subgroup.to_owned(), vertex.clone()));
        } else {
            return self
                .define_core(head, &decl.form, decl.family.as_ref(), span)
                .map(|_| ())
                .map_err(err);
        }
        let expansion = definitions
            .iter()
            .map(|(def, rhs)| format!("define {} ≔ {rhs}", def.head()))
            .collect::<Vec<_>>()
            .join("\n");
        let start = self.defs.len();
        for (def, _) in definitions {
            if let Err(e) = self.insert_def(def) {
                self.defs.truncate(start);
                return Err(err(e));
            }
        }
        if let Some(vertex) = action {
            let symmetry = weyl_types::ModelGroup::Named {
                symbol: group.as_str().into(),
                instance: instance.map(Into::into),
            };
            let matter = weyl_types::ModelTy {
                lattice: lattice.as_str().into(),
                algebra: weyl_types::ModelAlgebra::VertexRegular(symmetry.clone()),
                symmetry: Some(weyl_types::ModelSymmetry::OnSite(symmetry.clone())),
                topo: None,
                condensates: Vec::new(),
                op: weyl_types::hermitian_op_skeleton(),
            };
            let model = weyl_types::rule_gauge(
                &matter,
                &symmetry,
                weyl_types::hermitian_op_skeleton(),
                span,
            )
            .map_err(|d| (DiagCode::E0101, d.message))?;
            self.model_types.insert(name.as_str().into(), model);
            self.bulk_actions.insert(name.clone(), vertex);
            self.has_dof = true;
        }
        if let Some((subgroup, vertex)) = verify_boundary {
            let family = self
                .find(&vertex, &Some(Sup::Arg(GroupTerm::One)))
                .expect("generated vertex action");
            self.claims.push((
                Claim::Condenses {
                    subgroup,
                    hamiltonian: self.defs.len() - 1,
                    family: Some(family),
                },
                ClaimReport {
                    text: source.clone(),
                    basis: Basis::InstancesOnly,
                    verified: Vec::new(),
                    failure: None,
                    span,
                },
            ));
        }
        self.constructions.push(crate::hir::Construct {
            name: name.into(),
            kind: kind.into(),
            source,
            expansion,
            span,
        });
        Ok(())
    }

    fn define_core(
        &mut self,
        head: &Written,
        form: &DefinitionForm,
        family: Option<&FamilyIndex>,
        span: Span,
    ) -> Result<usize, String> {
        let parsed = (|| -> Result<Def, String> {
            let Expr::Ref { base, sup, sub } = read_head(head, &self.names)? else {
                unreachable!("a reference")
            };
            let sup = match sup {
                None => DefSup::None,
                Some(Sup::Label(l)) => DefSup::Label(l),
                Some(Sup::Arg(GroupTerm::Var(p))) => DefSup::Param(p),
                Some(Sup::Arg(_)) => {
                    return Err("the superscript of a definition is a name".to_string());
                }
            };
            let body = read_body(form, &self.names)?;
            let mut boundary_only = false;
            let mut cell = None;
            if let Some(family) = family {
                let var = family.var.as_str();
                if sub.as_deref() != Some(var) {
                    return Err(format!(
                        "`for {var} ∈ …` restricts an index the definition does not have"
                    ));
                }
                let Some(set) = family.cells.as_ref().filter(|set| set.cells.is_some()) else {
                    let set = family.cells.as_ref().map_or_else(
                        || format!("{{{}}}", family.labels.join(", ")),
                        ToString::to_string,
                    );
                    return Err(format!(
                        "`{set}` is not a set of cells: write `vertices(…)`, `edges(…)` or `plaquettes(…)`"
                    ));
                };
                let kind = match set.cells {
                    Some(CellSet::Vertices) => CellKind::Vertex,
                    Some(CellSet::Edges) => CellKind::Edge,
                    Some(CellSet::Plaquettes) => CellKind::Plaquette,
                    _ => return Err(format!("`{set}` is not a kind of cell")),
                };
                let of = set.lattice.as_str();
                if self.names.boundary.as_deref() == Some(of) {
                    boundary_only = true;
                } else if self.names.lattice.as_deref() != Some(of) {
                    return Err(format!("`{of}` is not a declared lattice or boundary"));
                }
                cell = Some((var.to_string(), kind));
            } else if let Some(var) = &sub {
                let kind = self.cell_kind(var, &body).ok_or_else(|| {
                    format!(
                        "cannot tell what kind of cell `{var}` is; add `for {var} ∈ vertices(…)`"
                    )
                })?;
                cell = Some((var.clone(), kind));
            }
            let def = Def {
                base,
                sup,
                cell,
                boundary_only,
                body,
                span,
            };
            Ok(def)
        })();
        self.insert_def(parsed?)
    }

    fn insert_def(&mut self, def: Def) -> Result<usize, String> {
        let mut elems: Vec<String> = match &def.sup {
            DefSup::Param(p) => vec![p.clone()],
            _ => Vec::new(),
        };
        let mut cells: Vec<(String, CellKind)> = def.cell.iter().cloned().collect();
        self.resolve(&def.body, &mut elems, &mut cells, def.cell.is_none())?;
        if self.defs.iter().any(|d| {
            d.base == def.base
                && (d.sup == def.sup
                    || matches!((&d.sup, &def.sup), (DefSup::Param(_), DefSup::Param(_))))
        }) {
            return Err(format!("{} is defined twice", def.head()));
        }
        self.defs.push(def);
        Ok(self.defs.len() - 1)
    }

    fn family(&self, term: &Written) -> Result<usize, (DiagCode, String)> {
        let Expr::Ref { base, sup, .. } =
            read_head(term, &self.names).map_err(|e| (DiagCode::E0002, e))?
        else {
            unreachable!("a reference")
        };
        self.find(&base, &sup)
            .ok_or_else(|| (DiagCode::E0101, format!("`{term}` is not defined")))
    }

    fn read_claim(&self, clause: &ClaimKind) -> Result<Vec<Claim>, (DiagCode, String)> {
        let hamiltonian = |name: &str| -> Result<usize, (DiagCode, String)> {
            self.defs
                .iter()
                .position(|d| d.base == name && d.sup == DefSup::None && d.cell.is_none())
                .ok_or_else(|| {
                    (
                        DiagCode::E0101,
                        format!("`{name}` is not a defined Hamiltonian"),
                    )
                })
        };
        let select = |under: &Option<SmolStr>| {
            if let Some(name) = under {
                let index = hamiltonian(name)?;
                if !self.has_cell_sum(&self.defs[index].body) {
                    return Err((
                        DiagCode::E0101,
                        format!("`{name}` must sum over lattice cells"),
                    ));
                }
                Ok(index)
            } else {
                self.lattice_hamiltonian().map_err(|e| (DiagCode::E0101, e))
            }
        };
        match clause {
            ClaimKind::Commutation { of, under: None } => Ok(vec![Claim::TermsCommute {
                hamiltonian: hamiltonian(of)?,
            }]),
            ClaimKind::Commutation { .. } => Err((
                DiagCode::E0002,
                "expected `all terms of H commute`".to_string(),
            )),
            ClaimKind::CylinderSpace {
                boundaries: [a, b],
                dimension,
                under,
            } => {
                if !self.names.subgroups.iter().any(|k| k == a.as_str()) {
                    return Err((DiagCode::E0372, format!("`{a}` is not a declared subgroup")));
                }
                if !is_boundary_pairing(dimension, a, b) {
                    return Err((
                        DiagCode::E0002,
                        format!(
                            "the dimension is compared with `Σ_a n_a({a}) n_a({b})`, the pairing of the two boundary algebras"
                        ),
                    ));
                }
                Ok(vec![Claim::CylinderDimension {
                    hamiltonian: select(under)?,
                }])
            }
            ClaimKind::Condenses {
                boundary,
                condensate,
                lagrangian_of,
                place,
                under,
            } => {
                if boundary
                    .name()
                    .is_none_or(|b| self.names.boundary.as_deref() != Some(b))
                {
                    return Err((
                        DiagCode::E0101,
                        format!("`{boundary}` is not a declared boundary"),
                    ));
                }
                let (Some(of), None) = (lagrangian_of, place) else {
                    return Err((
                        DiagCode::E0002,
                        "expected `: Lagrangian algebra of 𝒞`".to_string(),
                    ));
                };
                let subgroup = match applied(condensate, "𝒜") {
                    Some([subgroup]) => subgroup.name(),
                    _ => None,
                }
                .ok_or((
                    DiagCode::E0002,
                    "the condensed algebra is written `𝒜(K)` for a subgroup `K`".to_string(),
                ))?;
                if !self.names.subgroups.iter().any(|k| k == subgroup) {
                    return Err((
                        DiagCode::E0372,
                        format!(
                            "`{subgroup}` is not a declared subgroup, so `𝒜({subgroup})` is not one of the algebras built from (H, ω)"
                        ),
                    ));
                }
                match &self.topo {
                    Some((name, _)) if name == of.as_str() => {}
                    _ => {
                        return Err((
                            DiagCode::E0101,
                            format!("`{of}` is not a declared topological order"),
                        ));
                    }
                }
                Ok(vec![Claim::Condenses {
                    subgroup: subgroup.to_string(),
                    hamiltonian: select(under)?,
                    family: None,
                }])
            }
            ClaimKind::Representation {
                element,
                family,
                group,
            } => {
                if !matches!(group.as_slice(), [of] if *of == self.names.group) {
                    return Err((
                        DiagCode::E0101,
                        format!("`{}` is not the declared group", group.join(" × ")),
                    ));
                }
                let target = self.family(family)?;
                match &self.defs[target].sup {
                    DefSup::Param(_) => {}
                    _ => {
                        return Err((
                            DiagCode::E0101,
                            format!("`{family}` does not depend on `{element}`"),
                        ));
                    }
                }
                Ok(vec![Claim::Representation { target }])
            }
            ClaimKind::Property {
                targets,
                properties,
            } => {
                let mut kinds = Vec::new();
                for property in properties {
                    kinds.push(match property {
                        crate::hir::Property::Unitary => Property::Unitary,
                        crate::hir::Property::Projector => Property::Projector,
                        crate::hir::Property::Hermitian => Property::Hermitian,
                        other => {
                            return Err((
                                DiagCode::E0002,
                                format!(
                                    "`{other}` is not a property of operators (unitary, projector, hermitian)"
                                ),
                            ));
                        }
                    });
                }
                let mut claims = Vec::new();
                for target in targets {
                    let target = self.family(target)?;
                    claims.extend(
                        kinds
                            .iter()
                            .map(|&property| Claim::Property { target, property }),
                    );
                }
                Ok(claims)
            }
            _ => Err((DiagCode::E0002, "expected `NAME : property`".to_string())),
        }
    }
}

/// One assignment of the free variables of an operator theorem, with the kernel's verdict.
#[derive(Debug, Clone)]
pub struct OpCase {
    pub assignment: Assignment,
    pub cells: Vec<(String, Cell)>,
    pub elems: Vec<(String, u32)>,
    pub holds: bool,
}

impl OpCase {
    fn describe(&self) -> String {
        self.cells
            .iter()
            .map(|(v, c)| format!("{v} = {c:?}"))
            .chain(self.elems.iter().map(|(v, x)| format!("{v} = element {x}")))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

pub fn render(program: &GaugeProgram) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    for c in &program.constructions {
        let _ = writeln!(out, "{} ≔ {}", c.name, c.source);
    }
    for (name, order) in &program.orders {
        let _ = writeln!(
            out,
            "{name} : {}, {} anyons",
            order.description(),
            order.rank()
        );
    }
    for (index, (_, report)) in program.claims.iter().enumerate() {
        let _ = writeln!(out, "claim {}: {}", index + 1, report.text);
        match &report.basis {
            Basis::Rule { rule, premises } => {
                let _ = write!(out, "  for every {}: {rule}", program.names.group);
                if !premises.is_empty() {
                    let list: Vec<String> = premises
                        .iter()
                        .map(|p| format!("claim {}", p + 1))
                        .collect();
                    let _ = write!(out, " (given {})", list.join(", "));
                }
                let _ = writeln!(out);
            }
            Basis::InstancesOnly => {
                let _ = writeln!(
                    out,
                    "  for every {}: not established here; a general statement needs a theorem",
                    program.names.group
                );
            }
        }
        match (&report.failure, report.verified.is_empty()) {
            (Some(reason), _) => {
                let _ = writeln!(out, "  FAILS {reason}");
            }
            (None, false) => {
                let _ = writeln!(out, "  computed exactly on: {}", report.verified.join("; "));
            }
            (None, true) => {
                let _ = writeln!(
                    out,
                    "  not computed on any instance (no `check all claims for …`)"
                );
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use weyl_syntax::FileId;

    fn names() -> Names {
        Names {
            group: "G".to_string(),
            subgroups: vec!["K".to_string()],
            lattice: Some("Λ".to_string()),
            boundary: Some("∂Λ".to_string()),
        }
    }

    fn body(text: &str, names: &Names) -> Result<Expr, String> {
        let file = FileId(0);
        let source = format!("define X ≔ {text}");
        let parsed = weyl_syntax::parse(&source, file);
        let form = parsed
            .syntax()
            .children()
            .iter()
            .find_map(weyl_syntax::ast::statement::definition)
            .map(|d| crate::hir::definition_form(&d.body))
            .ok_or("no definition")?;
        read_body(&form, names)
    }

    #[test]
    fn expressions_read() {
        let n = names();
        assert_eq!(
            body("Σ_{h ∈ G} |g h⟩⟨h|", &n).unwrap(),
            Expr::Sum {
                binders: vec![Binder::Element {
                    var: "h".into(),
                    domain: "G".into()
                }],
                body: Box::new(Expr::KetBra(
                    GroupTerm::var("g").times(GroupTerm::var("h")),
                    GroupTerm::var("h")
                )),
            }
        );
        let Expr::Mul(items) = body("∏_{l out of v} L₊^g_l · ∏_{l into v} L₋^g_l", &n).unwrap()
        else {
            panic!("a product of two products")
        };
        assert!(matches!(&items[0], Expr::Prod { outgoing: true, of, .. } if of == "v"));
        assert!(matches!(
            &items[1],
            Expr::Prod {
                outgoing: false,
                ..
            }
        ));
        assert_eq!(
            body("A_v^K", &n).unwrap(),
            Expr::Ref {
                base: "A".into(),
                sup: Some(Sup::Label("K".into())),
                sub: Some("v".into())
            }
        );
        let Expr::Add(terms) = body("− Σ_{v ∉ ∂Λ} A_v − Σ_p B_p − Σ_{l ∈ ∂Λ} T_l^K", &n).unwrap()
        else {
            panic!("a sum of terms")
        };
        assert_eq!(terms.len(), 3);
        assert!(terms.iter().all(|(negative, _)| *negative));
        assert_eq!(
            body("projector onto holonomy(∂p) = 1", &n).unwrap(),
            Expr::Holonomy("p".into())
        );
        assert!(matches!(
            body("[A_v^K, T_l^K]", &n).unwrap(),
            Expr::Commutator(..)
        ));
        assert!(body("|g⟩", &n).is_err());
        assert!(body("Σ_{h ∈ M} |h⟩⟨h|", &n).is_err());
    }

    #[test]
    fn ket_bras_are_the_shift_operators() {
        let group = FinGroup::symmetric(3);
        let n = group.exponent();
        let program = GaugeProgram {
            names: names(),
            ..GaugeProgram::default()
        };
        let lattice = GaugeLattice::cylinder(1, 1);
        let inst = Instance {
            program: &program,
            group: &group,
            n,
            lattice: &lattice,
            components: vec![None, None],
            used_subgroup: Flag::new(false),
        };
        let left = body("Σ_{h ∈ G} |g h⟩⟨h|", &program.names).unwrap();
        let right = body("Σ_{h ∈ G} |h g⁻¹⟩⟨h|", &program.names).unwrap();
        for x in 0..group.order {
            let mut env = Env {
                elems: vec![("g".to_string(), x)],
                edge: Some(2),
                ..Env::default()
            };
            assert_eq!(
                inst.eval(&left, &mut env).unwrap(),
                QuditOp::left(&group, n, 2, x)
            );
            assert_eq!(
                inst.eval(&right, &mut env).unwrap(),
                QuditOp::right(&group, n, 2, x)
            );
        }
    }
}
