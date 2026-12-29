//! Micro-expansion of the high-level constructions.
//!
//! `gauge`, `boundary terms`, `dual`, `duality`, `stack`, `couple`, `condense` and `integrate out` are
//! derived forms: each has a fixed expansion into core terms. This module computes that
//! expansion as structured definitions and expressions checked by the ordinary
//! elaborator, so the constructions add nothing to the trusted base. The types the rules of
//! `weyl_types::combinators` assign are compared against the types of the expansion
//! (theorem 6); a disagreement is an internal compiler error. The user's source is never
//! rewritten: the expansion only exists for checking and for `weylc explain --expand`.

use std::collections::{BTreeMap, BTreeSet};

use crate::hir::{CellSet, CondensationPlace, DomainExpr};
use native::{Core, Factor, Plan, Step};
use smol_str::SmolStr;
use weyl_canonical::PauliAxis;
use weyl_group::{AbelianDouble, AnyonTheory, FinGroup};
use weyl_syntax::ast::SiteSet;
use weyl_syntax::{DiagCode, Diagnostic, FileId, Span};
use weyl_types::{
    AbelianTheory, FixedPointCondition, GradeSet, Herm, ModelAlgebra, ModelGroup, ModelSymmetry,
    ModelTy, OpTy, PauliString, Translations, check_admissible, check_bond_isomorphism,
    check_op_admissible, hermitian_op_skeleton, rule_boundary_terms, rule_couple, rule_dual,
    rule_dual_op, rule_gauge, rule_stack,
};

use crate::elaborate::get_op_ty;
use crate::elaborate::morphism::{ParsedModelMorphism, model_morphism};
use crate::hir::{
    ClaimDecl, DefineDecl, DefinitionForm, FamilyIndex, GivenIdentity, HirModule, Item,
    LatticeGeometry, LatticeSurface, Link, Operand, OperandShape, Operator, TheoryMorphism,
};
use crate::query;
use weyl_models::modular_order::ModularOrder;
use weyl_types::combinators::ToricLayer;

pub use weyl_sir::hir::{Construct, parse_double};
/// Type of a model-valued definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub name: SmolStr,
    pub ty: ModelTy,
    /// Whether the rule's type was confirmed against the expansion (theorem 6).
    pub admissible: bool,
}

/// A topological order computed by `condense … in …` or `⊠`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopoDef {
    pub name: SmolStr,
    pub description: String,
    pub anyons: Vec<SmolStr>,
}

/// A bare quantum double and an infix Deligne product also produce an order
/// when no prefix construction appears elsewhere in the file.
pub(crate) fn needs_expansion(declared: &HirModule) -> bool {
    macros::has_parameterized_defs(declared)
        || !declared.stray_constructions.is_empty()
        || declared.statements().any(|(item, _)| match item {
            Item::Claim(decl) => decl.operands.iter().any(Operand::has_construction),
            Item::Define(decl) => decl.written.as_ref().is_some_and(|written| {
                let body = &written.body;
                let text: String = body.text.split_whitespace().collect();
                body.has_construction()
                    || decl.heads.len() == 1
                        && (text
                            .strip_prefix("D(")
                            .and_then(|s| s.strip_suffix(')'))
                            .and_then(FinGroup::named)
                            .is_some()
                            || body.contains(&|operand| {
                                operand.shape == OperandShape::Binary(Some(Operator::BoxTimes))
                            }))
            }),
            _ => false,
        })
}

/// Whether a `duality` construction is written anywhere in `operand`.
fn nested_duality(operand: &Operand) -> bool {
    operand.contains(&|inner| {
        matches!(&inner.shape, OperandShape::Construction { head, .. } if head == "duality")
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Fam {
    Star(SmolStr),
    Plaquette(SmolStr),
    Matter(SmolStr, Box<ModelTy>),
    Polarized(SmolStr, bool),
    /// Truncated plaquettes on the dangling edges of a boundary.
    Rough(SmolStr),
    /// `σˣ` on the dangling edges of a boundary.
    DanglingX(SmolStr),
    /// A core expression kept as written.
    Core,
}

#[derive(Debug, Clone)]
struct MTerm {
    sign: i64,
    coeff: Vec<Factor>,
    fam: Fam,
    expr: Core,
    /// Core text of the summed family (`Σ_v A_v`) or the parenthesised core expression.
    text: String,
    /// Family definition the term refers to, for the grade prediction.
    family: Option<SmolStr>,
}

#[derive(Debug, Clone)]
struct ModelVal {
    terms: Vec<MTerm>,
    layers: Vec<ToricLayer>,
    ty: ModelTy,
    kind: &'static str,
}

impl ModelVal {
    fn only_matter(&self) -> bool {
        self.terms.iter().all(|t| matches!(t.fam, Fam::Matter(..)))
    }

    fn product_type(&self, span: Span) -> Result<ModelTy, Box<Diagnostic>> {
        let mut ty = self.ty.clone();
        for term in self.terms.iter().skip(usize::from(self.only_matter())) {
            if let Fam::Matter(_, layer) = &term.fam {
                ty = rule_stack(&ty, layer, span)?;
            }
        }
        Ok(ty)
    }
}

/// An element of a bond algebra that is not a model: the conclusion of `Dual-Op`. It has an
/// operator type and claims no fixed-point topological order.
#[derive(Debug, Clone)]
struct OpVal {
    terms: Vec<MTerm>,
    ty: OpTy,
    lattice: SmolStr,
    /// Core definition of the operand whose type `Dual-Op` carries over, when it is only known
    /// after the expansion is type-checked (a core operand of a declared duality).
    operand_def: Option<SmolStr>,
}

/// A declared bond-algebra isomorphism `Duality(𝔅 → 𝔅′)`, given on generators:
/// `define D ≔ duality g₁ ↦ g₁′, g₂ ↦ g₂′ for i ∈ cells(∂Λ)`.
#[derive(Debug, Clone)]
struct DualityVal {
    pairs: Vec<DualPair>,
    index: String,
    domain: String,
}

#[derive(Debug, Clone)]
struct DualPair {
    /// Summand of the generator with its index renamed to `#` and families unfolded.
    key: String,
    source: String,
    image: String,
    /// Generated families `Dsrcₖ_i ≔ gₖ` and `Dimgₖ_i ≔ gₖ′`, typed by the core.
    src_family: String,
    img_family: String,
}

#[derive(Debug, Clone)]
struct MatterVal {
    sign: i64,
    coeff: Vec<Factor>,
    ty: ModelTy,
}

#[derive(Debug, Clone)]
enum Val {
    Model(ModelVal),
    Op(OpVal),
    Matter(MatterVal),
    Topo(AbelianTheory),
    Modular(ModularOrder),
    /// `integrate out S in M to O(…)`.
    Integrate {
        method: &'static str,
        around: String,
        of: String,
        order: String,
    },
    Core(Factor),
    /// A construction that was rejected; the diagnostic is already recorded.
    Failed,
}

#[derive(Debug, Clone)]
struct BoundaryGiven {
    /// `(prefix, index)` of the dangling edges, e.g. `("d", "i")`.
    dangling: Option<(String, String)>,
}

#[derive(Debug, Clone)]
struct Chunk {
    out_start: u32,
    out_end: u32,
    /// Start of the copied text in the original source, or `None` for generated text.
    copied_from: Option<u32>,
    origin: Span,
}

/// Result of expanding every construction of a source file.
#[derive(Debug, Clone)]
pub struct Expansion {
    pub source: String,
    pub constructs: Vec<Construct>,
    pub topo_defs: Vec<TopoDef>,
    pub modular_orders: BTreeMap<SmolStr, ModularOrder>,
    pub diagnostics: Vec<Diagnostic>,
    pub(crate) plan: Plan,
    pub(crate) macro_root: Option<weyl_syntax::SyntaxNode>,
    macro_chunks: Vec<Chunk>,
    models: Vec<(SmolStr, ModelVal, Span)>,
    ops: Vec<(SmolStr, OpVal, Span)>,
    dualities: Vec<(SmolStr, DualityVal, Span)>,
    /// Original statement start → model map.
    pub(crate) morphisms: BTreeMap<u32, TheoryMorphism>,
    /// The definitions written `integrate out S in M`, whose method the preconditions choose.
    pub(crate) integrations: BTreeSet<SmolStr>,
}

struct Expander {
    /// The integrations whose unperturbed part fails the preconditions of pCUT.
    without_pcut: BTreeSet<SmolStr>,
    integrations: BTreeSet<SmolStr>,
    file: FileId,
    source: String,
    out: String,
    plan: Plan,
    statement: Span,
    origin: Span,
    diagnostics: Vec<Diagnostic>,
    constructs: Vec<Construct>,
    topo_defs: Vec<TopoDef>,
    // Environment read from the givens and definitions.
    lattices: BTreeMap<SmolStr, bool>,
    boundaries: BTreeMap<SmolStr, BoundaryGiven>,
    field: Option<SmolStr>,
    has_topo_given: bool,
    small_params: Vec<SmolStr>,
    used_names: Vec<String>,
    /// Normalised right-hand side → full left-hand name of existing family definitions.
    family_defs: BTreeMap<String, String>,
    models: BTreeMap<SmolStr, ModelVal>,
    model_order: Vec<(SmolStr, ModelVal, Span)>,
    ops: BTreeMap<SmolStr, OpVal>,
    op_order: Vec<(SmolStr, OpVal, Span)>,
    dualities: BTreeMap<SmolStr, DualityVal>,
    duality_order: Vec<(SmolStr, DualityVal, Span)>,
    /// Family base name → `(index, body, domain)` of every family definition.
    family_bodies: BTreeMap<String, (String, String, String)>,
    /// Right-hand sides of core definitions, for decomposing an operand into summed families.
    core_defs: BTreeMap<SmolStr, Operand>,
    morphisms: BTreeMap<u32, TheoryMorphism>,
    matters: BTreeMap<SmolStr, MatterVal>,
    topos: BTreeMap<SmolStr, AbelianTheory>,
    modular_orders: BTreeMap<SmolStr, ModularOrder>,
    // Lines for explain only. The checker consumes plan.before and plan.after.
    pre_lines: Vec<String>,
    post_lines: Vec<String>,
    /// `anyon ↔ stabilizer = −1` entries for a generated topological-order declaration.
    excitation_map: Vec<(usize, String, String)>,
    gauge_fields: Vec<SmolStr>,
    current_name: SmolStr,
    hidden_counter: u32,
}

fn normalise(text: &str) -> String {
    text.replace('∈', "in").split_whitespace().collect()
}

/// The index domain of a family as the expansion spells it: `cells(∂Λ)`, `{↑, ↓}`.
fn domain_text(family: &FamilyIndex) -> String {
    match &family.cells {
        Some(set) => set.to_string(),
        None => format!("{{{}}}", family.labels.join(", ")),
    }
}

/// Rename the index `from` to `to` wherever it occurs as a whole identifier.
fn rename_index(text: &str, from: &str, to: &str) -> String {
    let is_ident = |c: char| c.is_alphanumeric() || c == '′';
    let mut out = String::with_capacity(text.len());
    let mut word = String::new();
    let flush = |word: &mut String, out: &mut String| {
        out.push_str(if word == from { to } else { word });
        word.clear();
    };
    for c in text.chars() {
        if is_ident(c) {
            word.push(c);
        } else {
            flush(&mut word, &mut out);
            out.push(c);
        }
    }
    flush(&mut word, &mut out);
    out
}

/// Translate a summand (index written `#`) so its smallest index offset is zero: under
/// `Σ_i` over a translation-invariant domain, `σˣ_{d_{i+1}}` and `σˣ_{d_i}` sum to the same.
fn normalise_shift(text: &str) -> String {
    let text = text.replace("{#}", "#");
    // Occurrences: (byte range, offset), `#` or `{#+k}` / `{#-k}` / `{#−k}`.
    let mut occ: Vec<(usize, usize, i64)> = Vec::new();
    for (pos, _) in text.match_indices('#') {
        let braced = text[..pos].ends_with('{');
        let rest = &text[pos + 1..];
        let (sign, after) = if let Some(r) = rest.strip_prefix('+') {
            (1, r)
        } else if let Some(r) = rest.strip_prefix('-').or_else(|| rest.strip_prefix('−')) {
            (-1, r)
        } else {
            (0, rest)
        };
        let digits: String = after.chars().take_while(char::is_ascii_digit).collect();
        if braced && sign != 0 && !digits.is_empty() && after[digits.len()..].starts_with('}') {
            let k: i64 = digits.parse().unwrap_or(0);
            let end = pos + 1 + (rest.len() - after.len()) + digits.len() + 1;
            occ.push((pos - 1, end, sign * k));
        } else {
            occ.push((pos, pos + 1, 0));
        }
    }
    let Some(min) = occ.iter().map(|o| o.2).min() else {
        return text;
    };
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    for (start, end, k) in occ {
        out.push_str(&text[cursor..start]);
        match k - min {
            0 => out.push('#'),
            d => out.push_str(&format!("{{#+{d}}}")),
        }
        cursor = end;
    }
    out.push_str(&text[cursor..]);
    out
}

/// `Σ_i body` or `Σ_{i ∈ …} body` → `(i, body)`, looking through one pair of parentheses.
fn split_sum(text: &str) -> Option<(String, String)> {
    let mut t = text.trim();
    if let Some(inner) = t.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
        t = inner.trim();
    }
    let rest = t.strip_prefix("Σ_")?;
    let (index, body) = if let Some(braced) = rest.strip_prefix('{') {
        let close = braced.find('}')?;
        let binder = &braced[..close];
        let index = binder
            .split(|c: char| c == '∈' || c.is_whitespace())
            .next()?
            .to_string();
        (index, braced[close + 1..].to_string())
    } else {
        let end = rest.find(|c: char| c.is_whitespace()).unwrap_or(rest.len());
        (rest[..end].to_string(), rest[end..].to_string())
    };
    let body = body.trim();
    (!index.is_empty() && !body.is_empty()).then(|| (index, body.to_string()))
}

fn parse_anyon_set(text: &str) -> Vec<SmolStr> {
    text.trim()
        .trim_start_matches('{')
        .trim_end_matches('}')
        .split(',')
        .map(|s| SmolStr::new(s.trim()))
        .filter(|s| !s.is_empty())
        .collect()
}

fn render_terms(terms: &[MTerm]) -> String {
    if terms.is_empty() {
        return "0".to_string();
    }
    let mut out = String::new();
    for (k, t) in terms.iter().enumerate() {
        match (k, t.sign < 0) {
            (0, true) => out.push_str("− "),
            (0, false) => {}
            (_, true) => out.push_str(" − "),
            (_, false) => out.push_str(" + "),
        }
        for c in &t.coeff {
            out.push_str(&c.text);
            out.push(' ');
        }
        out.push_str(&t.text);
    }
    out
}

/// Terms of a boundary chain's bond algebra (`KW(∂Λ)`): they carry no bulk Hamiltonian.
fn is_boundary_term(fam: &Fam) -> bool {
    matches!(fam, Fam::Rough(_) | Fam::DanglingX(_))
}

fn scale_op(mut o: OpVal, scalars: &[Factor]) -> OpVal {
    for t in &mut o.terms {
        t.coeff.splice(0..0, scalars.iter().cloned());
    }
    o
}

/// `a ± b` where `a` is a bond-algebra operator; a model operand is erased to its terms.
fn add_op(mut a: OpVal, b: Val, sign: i64) -> OpVal {
    let terms = match b {
        Val::Op(o) => o.terms,
        Val::Model(m) => m.terms,
        Val::Core(core) => vec![MTerm {
            sign: 1,
            coeff: Vec::new(),
            fam: Fam::Core,
            text: format!("({})", core.text),
            expr: core.expr,
            family: None,
        }],
        _ => Vec::new(),
    };
    a.terms.extend(terms.into_iter().map(|mut t| {
        t.sign *= sign;
        t
    }));
    a
}

fn anyon_set_text(names: &[SmolStr]) -> String {
    let names: Vec<&str> = names.iter().map(SmolStr::as_str).collect();
    format!("{{{}}}", names.join(", "))
}

mod admissible;
mod duality;
mod eval;
mod macros;
pub(crate) mod native;
mod stmts;

fn remap_span_through(chunks: &[Chunk], span: Span) -> Span {
    let Some(chunk) = chunks
        .iter()
        .find(|c| c.out_start <= span.start && span.start < c.out_end)
        .or_else(|| chunks.iter().rev().find(|c| c.out_end <= span.start))
    else {
        return span;
    };
    match chunk.copied_from {
        Some(orig) => {
            let start = orig + span.start.saturating_sub(chunk.out_start);
            let end = orig + span.end.min(chunk.out_end).saturating_sub(chunk.out_start);
            Span::new(span.file, start, end.max(start))
        }
        None => chunk.origin,
    }
}

/// Expand declarations into a plan. Only the independent macro stage uses source substitution.
pub fn expand(
    source: &str,
    file: FileId,
    declared: &HirModule,
    without_pcut: &BTreeSet<SmolStr>,
) -> Expansion {
    let macro_stage = macros::expand_macros(source, file, declared);
    let (active_source, active_declared_owned);
    let mut macro_root = None;
    let mut macro_parse_diags = Vec::new();
    let active_declared = if let Some(ref stage) = macro_stage {
        active_source = stage.source.as_str();
        let parsed = &stage.parsed;
        macro_root = Some(parsed.syntax());
        macro_parse_diags = parsed.diagnostics.clone();
        active_declared_owned = crate::elaborate::declarations(&parsed.syntax(), file).module;
        &active_declared_owned
    } else {
        active_source = source;
        declared
    };
    let mut expansion = Expander {
        without_pcut: without_pcut.clone(),
        integrations: BTreeSet::new(),
        file,
        source: active_source.to_string(),
        out: String::new(),
        plan: Plan::default(),
        statement: Span::dummy(),
        origin: Span::dummy(),
        diagnostics: Vec::new(),
        constructs: Vec::new(),
        topo_defs: Vec::new(),
        lattices: BTreeMap::new(),
        boundaries: BTreeMap::new(),
        field: None,
        has_topo_given: false,
        small_params: Vec::new(),
        used_names: Vec::new(),
        family_defs: BTreeMap::new(),
        models: BTreeMap::new(),
        model_order: Vec::new(),
        ops: BTreeMap::new(),
        op_order: Vec::new(),
        dualities: BTreeMap::new(),
        duality_order: Vec::new(),
        family_bodies: BTreeMap::new(),
        core_defs: BTreeMap::new(),
        morphisms: BTreeMap::new(),
        matters: BTreeMap::new(),
        topos: BTreeMap::new(),
        modular_orders: BTreeMap::new(),
        pre_lines: Vec::new(),
        post_lines: Vec::new(),
        excitation_map: Vec::new(),
        gauge_fields: Vec::new(),
        current_name: SmolStr::default(),
        hidden_counter: 0,
    }
    .run(active_declared);
    if let Some(stage) = macro_stage {
        let mut constructs = stage.constructs;
        constructs.extend(expansion.constructs.into_iter().map(|mut c| {
            c.span = remap_span_through(&stage.chunks, c.span);
            c
        }));
        expansion.constructs = constructs;
        for (_, _, sp) in &mut expansion.models {
            *sp = remap_span_through(&stage.chunks, *sp);
        }
        for (_, _, sp) in &mut expansion.ops {
            *sp = remap_span_through(&stage.chunks, *sp);
        }
        for (_, _, sp) in &mut expansion.dualities {
            *sp = remap_span_through(&stage.chunks, *sp);
        }
        let mut diagnostics = stage.diagnostics;
        expansion.macro_root = macro_root;
        expansion.diagnostics.extend(macro_parse_diags);
        diagnostics.extend(expansion.diagnostics.into_iter().map(|mut d| {
            for l in &mut d.labels {
                l.span = remap_span_through(&stage.chunks, l.span);
            }
            for s in &mut d.reasoning {
                if let Some(sp) = s.span {
                    s.span = Some(remap_span_through(&stage.chunks, sp));
                }
            }
            d
        }));
        expansion.diagnostics = diagnostics;
        expansion.macro_chunks = stage.chunks;
    }
    expansion
}
