//! Micro-expansion of the high-level constructions.
//!
//! `gauge`, `boundary terms`, `dual`, `stack`, `couple`, `condense` and `integrate out` are
//! derived forms: each has a fixed expansion into core terms. This module computes that
//! expansion as core source text, which is then parsed and type-checked by the ordinary
//! elaborator, so the constructions add nothing to the trusted base. The types the rules of
//! `weyl_types::combinators` assign are compared against the types of the expansion
//! (theorem 6); a disagreement is an internal compiler error. The user's source is never
//! rewritten: the expansion only exists for checking and for `weylc explain --expand`.

use std::collections::BTreeMap;

use smol_str::SmolStr;
use weyl_syntax::{
    DiagCode, Diagnostic, FileId, Span, SyntaxElement, SyntaxKind, SyntaxNode, TokenKind,
};
use weyl_topo::{AbelianDouble, AnyonTheory, FinGroup};
use weyl_types::{
    AbelianTheory, GradeSet, Herm, ModelTy, OpTy, check_admissible, hermitian_op_skeleton,
    rule_boundary_terms, rule_couple, rule_dual, rule_gauge, rule_stack,
};

use crate::elaborate::get_op_ty;
use crate::elaborate::morphism::model_morphism;
use crate::hir::{HirModule, TheoryMorphism};
use crate::query;

/// One high-level construction of the source and what it expands to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Construct {
    /// Name it is bound to, or the statement it appears in.
    pub name: SmolStr,
    /// `gauge`, `boundary`, `dual`, `stack`, `couple`, `condense`, `integrate`, `paramagnet`.
    pub kind: SmolStr,
    /// The construction as written.
    pub source: String,
    /// The core terms it stands for.
    pub expansion: String,
    pub span: Span,
}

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

/// Whether the tree contains a high-level construction.
pub fn has_combinators(node: &SyntaxNode) -> bool {
    node.kind() == SyntaxKind::CombinatorExpr || node.children().iter().any(has_combinators)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Fam {
    Star,
    Plaquette,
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
    coeff: Vec<String>,
    fam: Fam,
    /// Core text of the summed family (`Σ_v A_v`) or the parenthesised core expression.
    text: String,
    /// Family definition the term refers to, for the grade prediction.
    family: Option<SmolStr>,
}

#[derive(Debug, Clone)]
struct ModelVal {
    terms: Vec<MTerm>,
    ty: ModelTy,
    theory: Option<AbelianTheory>,
    kind: &'static str,
}

#[derive(Debug, Clone)]
struct MatterVal {
    sign: i64,
    coeff: Vec<String>,
    ty: ModelTy,
}

#[derive(Debug, Clone)]
enum Val {
    Model(ModelVal),
    Matter(MatterVal),
    Topo(AbelianTheory),
    /// `integrate out S in M to O(…)`.
    Integrate {
        around: String,
        of: String,
        order: String,
    },
    Core(String),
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
    pub diagnostics: Vec<Diagnostic>,
    chunks: Vec<Chunk>,
    models: Vec<(SmolStr, ModelVal, Span)>,
    /// Byte offset (`out.len()` at emission time) of the generated core definition → original
    /// model map. Relies on the invariant that reparsed statement nodes in `source` carry no
    /// leading trivia, so each statement's start offset matches `out.len()` when emitted.
    pub(crate) morphisms: BTreeMap<u32, TheoryMorphism>,
}

struct Expander {
    file: FileId,
    out: String,
    chunks: Vec<Chunk>,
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
    morphisms: BTreeMap<u32, TheoryMorphism>,
    matters: BTreeMap<SmolStr, MatterVal>,
    topos: BTreeMap<SmolStr, AbelianTheory>,
    // Generated text waiting to be placed.
    pre_lines: Vec<String>,
    post_lines: Vec<String>,
    /// `anyon ↔ stabilizer = −1` entries for a generated topological-order declaration.
    excitation_map: Vec<(String, String)>,
    topo_name: Option<String>,
    current_name: SmolStr,
    hidden_counter: u32,
}

fn normalise(text: &str) -> String {
    text.replace('∈', "in").split_whitespace().collect()
}

fn subscript_digits(text: &str) -> Option<u32> {
    let mut n = 0u32;
    let mut any = false;
    for c in text.chars() {
        let d = match c {
            '₀'..='₉' => c as u32 - '₀' as u32,
            '0'..='9' => c as u32 - '0' as u32,
            '_' | '{' | '}' => continue,
            _ => return None,
        };
        n = n.checked_mul(10)?.checked_add(d)?;
        any = true;
    }
    any.then_some(n)
}

/// The finite abelian group `ℤ₂`, `ℤ₂ × ℤ₄`, … written inside `D(…)`.
pub fn parse_abelian_group(text: &str) -> Option<FinGroup> {
    let compact: String = text.split_whitespace().collect();
    let mut group: Option<FinGroup> = None;
    for factor in compact.split('×') {
        let n = subscript_digits(
            factor
                .strip_prefix('ℤ')
                .or_else(|| factor.strip_prefix('Z'))?,
        )?;
        if !(2..=64).contains(&n) {
            return None;
        }
        let cyclic = FinGroup::cyclic(n);
        group = Some(match group {
            None => cyclic,
            Some(g) => FinGroup::direct_product(&g, &cyclic),
        });
    }
    group
}

/// `D(ℤ₂)`, `D(ℤ₂ × ℤ₄)`: the quantum double of a finite abelian group.
pub fn parse_double(text: &str) -> Option<AbelianTheory> {
    let compact: String = text.split_whitespace().collect();
    let inner = compact.strip_prefix("D(")?.strip_suffix(')')?;
    let double = AbelianDouble::from_group(parse_abelian_group(inner)?);
    Some(AbelianTheory::from_theory(compact, &double))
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
            out.push_str(c);
            out.push(' ');
        }
        out.push_str(&t.text);
    }
    out
}

fn anyon_set_text(names: &[SmolStr]) -> String {
    let names: Vec<&str> = names.iter().map(SmolStr::as_str).collect();
    format!("{{{}}}", names.join(", "))
}

impl Expander {
    fn error(&mut self, span: Span, rule: &str, message: String) {
        self.diagnostics.push(
            Diagnostic::error(DiagCode::E0101, message.clone())
                .with_primary_label(span, format!("`{rule}` cannot be applied here"))
                .with_reasoning(rule, Some(span), message),
        );
    }

    fn push_generated(&mut self, text: &str, origin: Span) {
        let start = self.out.len() as u32;
        self.out.push_str(text);
        self.chunks.push(Chunk {
            out_start: start,
            out_end: self.out.len() as u32,
            copied_from: None,
            origin,
        });
    }

    fn push_copied(&mut self, text: &str, orig_start: u32) {
        let start = self.out.len() as u32;
        self.out.push_str(text);
        self.chunks.push(Chunk {
            out_start: start,
            out_end: self.out.len() as u32,
            copied_from: Some(orig_start),
            origin: Span::new(self.file, orig_start, orig_start + text.len() as u32),
        });
    }

    fn fresh_name(&mut self, base: &str) -> String {
        let mut name = base.to_string();
        while self.used_names.contains(&name) {
            name.push('g');
        }
        self.used_names.push(name.clone());
        name
    }

    // ---- environment ----------------------------------------------------------------

    fn scan(&mut self, root: &SyntaxNode) {
        for stmt in root.children() {
            let text = stmt.trimmed_text();
            match stmt.kind() {
                SyntaxKind::GivenStmt => {
                    let body = text.trim_start_matches("given").trim();
                    let Some((names, desc)) = body.split_once(':') else {
                        continue;
                    };
                    let names: Vec<SmolStr> = names
                        .split(',')
                        .map(|n| SmolStr::new(n.trim()))
                        .filter(|n| !n.is_empty())
                        .collect();
                    for n in &names {
                        self.used_names.push(n.to_string());
                    }
                    let lower = desc.to_lowercase();
                    let Some(first) = names.first().cloned() else {
                        continue;
                    };
                    if lower.contains("lattice") {
                        self.lattices.insert(first, lower.contains("torus"));
                    } else if lower.contains("boundary") || lower.contains("termination") {
                        let dangling = desc.split_once("dangling edges").and_then(|(_, rest)| {
                            let token = rest.split_whitespace().next()?;
                            let (prefix, index) = token.split_once('_')?;
                            Some((prefix.to_string(), index.to_string()))
                        });
                        self.boundaries.insert(first, BoundaryGiven { dangling });
                    } else if lower.contains("qubit") {
                        self.field = Some(first);
                    } else if lower.contains("topological order") {
                        self.has_topo_given = true;
                    } else if lower.contains("small parameter") {
                        self.small_params.extend(names);
                    }
                }
                SyntaxKind::DefineStmt => {
                    let body = text.trim_start_matches("define").trim();
                    let Some((lhs, rhs)) = body.split_once('≔').or_else(|| body.split_once(":="))
                    else {
                        continue;
                    };
                    let lhs = lhs.trim().to_string();
                    let base = lhs.split('_').next().unwrap_or(&lhs).to_string();
                    self.used_names.push(base);
                    self.used_names.push(lhs.clone());
                    self.family_defs.entry(normalise(rhs)).or_insert(lhs);
                }
                _ => {}
            }
        }
    }

    fn ensure_field(&mut self) -> SmolStr {
        if let Some(f) = &self.field {
            return f.clone();
        }
        let lattice = self
            .lattices
            .keys()
            .next()
            .cloned()
            .unwrap_or_else(|| SmolStr::new("Λ"));
        let name = SmolStr::new(self.fresh_name("σ"));
        self.pre_lines
            .push(format!("given  {name} : qubit on edges({lattice})"));
        self.field = Some(name.clone());
        name
    }

    /// Full name (`A_v`) of the family with this definition, generating it if needed.
    fn ensure_family(&mut self, base: &str, index: &str, body: &str, domain: &str) -> String {
        let rhs = format!("{body} for {index} ∈ {domain}");
        if let Some(existing) = self.family_defs.get(&normalise(&rhs)) {
            return existing.clone();
        }
        let base = self.fresh_name(base);
        let full = format!("{base}_{index}");
        self.pre_lines.push(format!("define {full} ≔ {rhs}"));
        self.family_defs.insert(normalise(&rhs), full.clone());
        full
    }

    fn family_term(&mut self, fam: Fam, sign: i64, coeff: Vec<String>, lattice: &str) -> MTerm {
        let field = self.ensure_field();
        let (full, index) = match &fam {
            Fam::Star => (
                self.ensure_family(
                    "A",
                    "v",
                    &format!("∏_{{l ∋ v}} {field}ˣ_l"),
                    &format!("vertices({lattice})"),
                ),
                "v",
            ),
            Fam::Plaquette => (
                self.ensure_family(
                    "B",
                    "p",
                    &format!("∏_{{l ∈ ∂p}} {field}ᶻ_l"),
                    &format!("plaquettes({lattice})"),
                ),
                "p",
            ),
            _ => unreachable!("only bulk stabilizers are generated here"),
        };
        MTerm {
            sign,
            coeff,
            fam,
            text: format!("Σ_{index} {full}"),
            family: Some(SmolStr::new(full)),
        }
    }

    // ---- evaluation -----------------------------------------------------------------

    fn eval(&mut self, node: &SyntaxNode) -> Val {
        let text = node.trimmed_text();
        match node.kind() {
            SyntaxKind::CombinatorExpr => {
                let before = self.diagnostics.len();
                let val = self.eval_combinator(node);
                let head = node
                    .significant_children()
                    .into_iter()
                    .find_map(|e| match e {
                        SyntaxElement::Token(t) => Some(t.text().to_string()),
                        SyntaxElement::Node(_) => None,
                    })
                    .unwrap_or_default();
                let expansion = match &val {
                    Val::Model(m) => render_terms(&m.terms),
                    Val::Matter(m) => format!(
                        "{}{} Σ_v τˣ_v  (matter on vertices; realised on the lattice after gauging)",
                        if m.sign < 0 { "− " } else { "" },
                        m.coeff.join(" ")
                    ),
                    Val::Topo(t) => format!("topological order {} with {} anyons", t.name, t.dim()),
                    Val::Integrate { around, of, order } => {
                        format!("pCUT of {of} around {around} to {order}")
                    }
                    Val::Core(t) => t.clone(),
                    Val::Failed => "⟨rejected⟩".to_string(),
                };
                self.constructs.push(Construct {
                    name: self.current_name.clone(),
                    kind: SmolStr::new(head),
                    source: text,
                    expansion,
                    span: node.span(self.file),
                });
                if self.diagnostics.len() > before {
                    Val::Failed
                } else {
                    val
                }
            }
            SyntaxKind::ParenExpr => {
                let children = node.children();
                if children.len() == 1 {
                    match self.eval(&children[0]) {
                        Val::Core(_) => Val::Core(text),
                        other => other,
                    }
                } else {
                    Val::Core(text)
                }
            }
            SyntaxKind::UnaryExpr => {
                let negative = node
                    .significant_children()
                    .iter()
                    .any(|e| matches!(e, SyntaxElement::Token(t) if t.kind() == TokenKind::Minus));
                let Some(inner) = node.children().first().cloned() else {
                    return Val::Core(text);
                };
                match self.eval(&inner) {
                    Val::Model(mut m) if negative => {
                        m.terms.iter_mut().for_each(|t| t.sign = -t.sign);
                        Val::Model(m)
                    }
                    Val::Matter(mut m) if negative => {
                        m.sign = -m.sign;
                        Val::Matter(m)
                    }
                    Val::Core(_) => Val::Core(text),
                    other => other,
                }
            }
            SyntaxKind::BinaryExpr => self.eval_binary(node),
            SyntaxKind::JuxtaposeExpr => {
                if let Some(theory) = parse_double(&text) {
                    return Val::Topo(theory);
                }
                let children = node.children();
                let Some((last, scalars)) = children.split_last() else {
                    return Val::Core(text);
                };
                let scalar_texts: Vec<String> = scalars.iter().map(|n| n.trimmed_text()).collect();
                // Only `scalar … scalar model` is a scaled model.
                if scalars.iter().any(has_combinators) {
                    return Val::Core(text);
                }
                match self.eval(last) {
                    Val::Model(m) => Val::Model(self.scale_model(m, &scalar_texts)),
                    Val::Matter(mut m) => {
                        m.coeff.splice(0..0, scalar_texts);
                        Val::Matter(m)
                    }
                    Val::Failed => Val::Failed,
                    _ => Val::Core(text),
                }
            }
            SyntaxKind::PostfixAtom | SyntaxKind::NameRef => {
                let name = SmolStr::new(&text);
                if let Some(m) = self.models.get(&name) {
                    Val::Model(m.clone())
                } else if let Some(m) = self.matters.get(&name) {
                    Val::Matter(m.clone())
                } else if let Some(t) = self.topos.get(&name) {
                    Val::Topo(t.clone())
                } else {
                    Val::Core(text)
                }
            }
            _ => Val::Core(text),
        }
    }

    /// Multiply a model by scalar factors. Away from unit coefficient a boundary refinement
    /// is no longer claimed: it only holds where the term dominates.
    fn scale_model(&self, mut m: ModelVal, scalars: &[String]) -> ModelVal {
        for t in &mut m.terms {
            t.coeff.splice(0..0, scalars.iter().cloned());
        }
        if !scalars.is_empty() {
            m.kind = "scaled";
        }
        m
    }

    fn eval_binary(&mut self, node: &SyntaxNode) -> Val {
        let text = node.trimmed_text();
        let children = node.children();
        let op = node
            .significant_children()
            .into_iter()
            .find_map(|e| match e {
                SyntaxElement::Token(t) => Some(t.kind()),
                SyntaxElement::Node(_) => None,
            });
        let (Some(op), [lhs, rhs]) = (op, children.as_slice()) else {
            return Val::Core(text);
        };
        let span = node.span(self.file);
        let (l, r) = (self.eval(lhs), self.eval(rhs));
        if matches!(l, Val::Failed) || matches!(r, Val::Failed) {
            return Val::Failed;
        }
        match op {
            TokenKind::Plus | TokenKind::Minus => {
                let sign = if op == TokenKind::Minus { -1 } else { 1 };
                match (l, r) {
                    (Val::Model(a), Val::Model(b)) => Val::Model(self.add_model(a, b, sign)),
                    (Val::Model(a), Val::Core(b)) => Val::Model(self.add_core(a, &b, sign, false)),
                    (Val::Core(a), Val::Model(b)) => {
                        let mut flipped = b;
                        flipped.terms.iter_mut().for_each(|t| t.sign *= sign);
                        Val::Model(self.add_core(flipped, &a, 1, true))
                    }
                    _ => Val::Core(text),
                }
            }
            TokenKind::Cdot | TokenKind::Star => match (l, r) {
                (Val::Core(s), Val::Model(m)) | (Val::Model(m), Val::Core(s)) => {
                    Val::Model(self.scale_model(m, &[s]))
                }
                (Val::Core(s), Val::Matter(mut m)) | (Val::Matter(mut m), Val::Core(s)) => {
                    m.coeff.insert(0, s);
                    Val::Matter(m)
                }
                _ => Val::Core(text),
            },
            TokenKind::BoxTimes => match (l, r) {
                (Val::Topo(a), Val::Topo(b)) => Val::Topo(a.deligne(&b)),
                (Val::Model(a), Val::Model(b)) => self.stack_models(a, b, span),
                _ => {
                    self.error(
                        span,
                        "Stack",
                        "`⊠` combines two models or two topological orders".to_string(),
                    );
                    Val::Failed
                }
            },
            _ => Val::Core(text),
        }
    }

    /// The fixed-point condition that switches a term off: `p = 0` for a small parameter in
    /// its coefficient, otherwise the term itself set to zero.
    fn off_condition(&self, coeff_text: &str, what: &str) -> SmolStr {
        match self.small_params.iter().find(|p| {
            coeff_text
                .split(|c: char| c.is_whitespace() || "()·*".contains(c))
                .any(|w| w == p.as_str())
        }) {
            Some(p) => SmolStr::new(format!("{p} = 0")),
            None => SmolStr::new(format!("{what} = 0")),
        }
    }

    fn add_model(&mut self, mut a: ModelVal, b: ModelVal, sign: i64) -> ModelVal {
        let scaled = b.terms.iter().any(|t| !t.coeff.is_empty());
        for (bdy, anyons) in &b.ty.condensates {
            let existing = a.ty.condensates.iter().find(|(x, _)| x == bdy).cloned();
            match existing {
                // A unit-strength fixed-point term on a boundary without one refines the type.
                None if !scaled => a.ty.condensates.push((bdy.clone(), anyons.clone())),
                Some((_, same)) if same == *anyons && !scaled => {}
                // A competing or weak boundary term: the phase is claimed only where it is off.
                _ => {
                    let coeff = b
                        .terms
                        .first()
                        .map(|t| t.coeff.join(" "))
                        .unwrap_or_default();
                    let cond = self.off_condition(&coeff, &render_terms(&b.terms));
                    if let Some(topo) = &mut a.ty.topo
                        && !topo.fixed_point.contains(&cond)
                    {
                        topo.fixed_point.push(cond);
                    }
                }
            }
        }
        if a.theory.is_none() {
            a.theory = b.theory.clone();
            if a.ty.topo.is_none() {
                a.ty.topo = b.ty.topo.clone();
            }
        }
        a.terms.extend(b.terms.into_iter().map(|mut t| {
            t.sign *= sign;
            t
        }));
        a.kind = "sum";
        a
    }

    fn add_core(&mut self, mut a: ModelVal, core: &str, sign: i64, front: bool) -> ModelVal {
        let cond = self.off_condition(core, core);
        if let Some(topo) = &mut a.ty.topo
            && !topo.fixed_point.contains(&cond)
        {
            topo.fixed_point.push(cond);
        }
        // The symmetry shrinks to the stabilizer of the added term, which is not computed.
        a.ty.symmetry = None;
        let term = MTerm {
            sign,
            coeff: Vec::new(),
            fam: Fam::Core,
            text: format!("({core})"),
            family: None,
        };
        if front {
            a.terms.insert(0, term);
        } else {
            a.terms.push(term);
        }
        a.kind = "sum";
        a
    }

    fn sublattices(&self, m: &ModelVal) -> Vec<String> {
        let mut out = Vec::new();
        for t in &m.terms {
            let subs: Vec<String> = match &t.fam {
                Fam::Star | Fam::Plaquette => vec!["edges".to_string()],
                Fam::Rough(b) => vec![format!("dangling({b})"), "edges".to_string()],
                Fam::DanglingX(b) => vec![format!("dangling({b})")],
                Fam::Core => vec!["edges".to_string()],
            };
            for s in subs {
                if !out.contains(&s) {
                    out.push(s);
                }
            }
        }
        out
    }

    fn stack_models(&mut self, a: ModelVal, b: ModelVal, span: Span) -> Val {
        // A tensor product needs independent degrees of freedom.
        let (sa, sb) = (self.sublattices(&a), self.sublattices(&b));
        if let Some(shared) = sa.iter().find(|s| sb.contains(s)) {
            self.error(
                span,
                "Stack",
                format!(
                    "the stacked models share the degrees of freedom on `{shared}`, so their algebras do not form a tensor product; candidates: `couple … by …` for one system with both sets of terms, or models on different site sets"
                ),
            );
            return Val::Failed;
        }
        match rule_stack(&a.ty, &b.ty, span) {
            Ok(ty) => {
                let theory = match (&a.theory, &b.theory) {
                    (Some(x), Some(y)) => Some(x.deligne(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x.clone()),
                    (None, None) => None,
                };
                let mut terms = a.terms;
                terms.extend(b.terms);
                Val::Model(ModelVal {
                    terms,
                    ty,
                    theory,
                    kind: "stack",
                })
            }
            Err(d) => {
                self.diagnostics.push(d);
                Val::Failed
            }
        }
    }

    fn eval_combinator(&mut self, node: &SyntaxNode) -> Val {
        let span = node.span(self.file);
        let operands = node.children();
        let head = node
            .significant_children()
            .into_iter()
            .find_map(|e| match e {
                SyntaxElement::Token(t) => Some(t.text().to_string()),
                SyntaxElement::Node(_) => None,
            })
            .unwrap_or_default();
        match head.as_str() {
            "paramagnet" => {
                let site_set = operands
                    .first()
                    .map(|n| n.trimmed_text())
                    .unwrap_or_default();
                let compact: String = site_set.split_whitespace().collect();
                let Some(lattice) = compact
                    .strip_prefix("vertices(")
                    .and_then(|s| s.strip_suffix(')'))
                else {
                    self.error(
                        span,
                        "Paramagnet",
                        format!("a paramagnet lives on `vertices(Λ)`, not on `{site_set}`"),
                    );
                    return Val::Failed;
                };
                if !self.lattices.contains_key(lattice) {
                    self.error(span, "Paramagnet", format!("unknown lattice `{lattice}`"));
                    return Val::Failed;
                }
                Val::Matter(MatterVal {
                    sign: -1,
                    coeff: Vec::new(),
                    ty: ModelTy {
                        lattice: SmolStr::new(lattice),
                        alg: weyl_types::AlgId(0),
                        algebra: SmolStr::new(format!("Qubit on vertices({lattice})")),
                        symmetry: Some(SmolStr::new("ℤ₂")),
                        topo: None,
                        condensates: Vec::new(),
                        op: hermitian_op_skeleton(),
                    },
                })
            }
            "gauge" => self.eval_gauge(&operands, span),
            "boundary" => self.eval_boundary(&operands, span),
            "dual" => self.eval_dual(&operands, span),
            "stack" => {
                let args = operands.first().map(|n| n.children()).unwrap_or_default();
                let mut vals: Vec<Val> = args.iter().map(|n| self.eval(n)).collect();
                if vals.len() < 2 {
                    self.error(
                        span,
                        "Stack",
                        "`stack` takes at least two arguments".to_string(),
                    );
                    return Val::Failed;
                }
                let mut acc = vals.remove(0);
                for next in vals {
                    acc = match (acc, next) {
                        (Val::Topo(a), Val::Topo(b)) => Val::Topo(a.deligne(&b)),
                        (Val::Model(a), Val::Model(b)) => self.stack_models(a, b, span),
                        (Val::Failed, _) | (_, Val::Failed) => Val::Failed,
                        _ => {
                            self.error(
                                span,
                                "Stack",
                                "`stack` combines models with models, or topological orders with topological orders".to_string(),
                            );
                            Val::Failed
                        }
                    };
                }
                acc
            }
            "couple" => self.eval_couple(&operands, span),
            "condense" => {
                let [set, theory] = operands.as_slice() else {
                    self.error(span, "Condense", "expected `condense A in 𝒞`".to_string());
                    return Val::Failed;
                };
                let algebra = parse_anyon_set(&set.trimmed_text());
                match self.eval(theory) {
                    Val::Topo(t) => match t.condense(&algebra) {
                        Ok(result) => Val::Topo(result),
                        Err(e) => {
                            self.diagnostics.push(
                                Diagnostic::error(
                                    DiagCode::E0360,
                                    format!(
                                        "{} is not a condensable algebra of {}: {e}",
                                        anyon_set_text(&algebra),
                                        t.name
                                    ),
                                )
                                .with_primary_label(span, "cannot be condensed"),
                            );
                            Val::Failed
                        }
                    },
                    Val::Failed => Val::Failed,
                    _ => {
                        self.error(
                            span,
                            "Condense",
                            format!("`{}` is not a topological order", theory.trimmed_text()),
                        );
                        Val::Failed
                    }
                }
            }
            "integrate" => {
                let [around, of, order] = operands.as_slice() else {
                    self.error(
                        span,
                        "Expand",
                        "expected `integrate out S in M to O(xⁿ)`".to_string(),
                    );
                    return Val::Failed;
                };
                Val::Integrate {
                    around: around.trimmed_text(),
                    of: of.trimmed_text(),
                    order: order.trimmed_text(),
                }
            }
            other => {
                self.error(span, "Construct", format!("unknown construction `{other}`"));
                Val::Failed
            }
        }
    }

    fn eval_gauge(&mut self, operands: &[SyntaxNode], span: Span) -> Val {
        let (Some(group), Some(matter)) = (operands.first(), operands.get(1)) else {
            self.error(span, "Gauge", "expected `gauge G in M`".to_string());
            return Val::Failed;
        };
        let group_text: String = group.trimmed_text().split_whitespace().collect();
        if !matches!(group_text.as_str(), "ℤ₂" | "Z₂" | "Z2" | "ℤ_2") {
            self.error(
                span,
                "Gauge",
                format!(
                    "gauging `{group_text}` needs `Qudit⟨{group_text}⟩` on edges; the lattice algebras of Phase 1 are qubits, so only ℤ₂ can be gauged"
                ),
            );
            return Val::Failed;
        }
        let matter_val = match self.eval(matter) {
            Val::Matter(m) => m,
            Val::Failed => return Val::Failed,
            Val::Model(m) => {
                // Already a gauge theory: no global on-site symmetry is left to gauge.
                let d = rule_gauge(&m.ty, "ℤ₂", hermitian_op_skeleton(), span);
                if let Err(d) = d {
                    self.diagnostics.push(d);
                } else {
                    self.error(
                        span,
                        "Gauge",
                        "the model has no matter field to gauge".to_string(),
                    );
                }
                return Val::Failed;
            }
            _ => {
                self.error(
                    span,
                    "Gauge",
                    format!(
                        "`{}` is not a model with an on-site ℤ₂ symmetry",
                        matter.trimmed_text()
                    ),
                );
                return Val::Failed;
            }
        };
        let ty = match rule_gauge(&matter_val.ty, "ℤ₂", hermitian_op_skeleton(), span) {
            Ok(ty) => ty,
            Err(d) => {
                self.diagnostics.push(d);
                return Val::Failed;
            }
        };
        let lattice = ty.lattice.to_string();
        let flux: Vec<String> = operands
            .get(2)
            .map(|n| vec![n.trimmed_text()])
            .unwrap_or_default();
        let star = self.family_term(
            Fam::Star,
            matter_val.sign,
            matter_val.coeff.clone(),
            &lattice,
        );
        let plaquette = self.family_term(Fam::Plaquette, -1, flux, &lattice);
        let (a, b) = (
            star.family.clone().unwrap_or_default(),
            plaquette.family.clone().unwrap_or_default(),
        );
        self.note_excitation("e", &a);
        self.note_excitation("m", &b);
        self.topo_name.get_or_insert_with(|| "D(ℤ₂)".to_string());
        Val::Model(ModelVal {
            terms: vec![star, plaquette],
            ty,
            theory: parse_double("D(ℤ₂)"),
            kind: "gauge",
        })
    }

    fn note_excitation(&mut self, anyon: &str, family: &str) {
        let entry = (anyon.to_string(), family.to_string());
        if !self.excitation_map.contains(&entry) {
            self.excitation_map.push(entry);
        }
    }

    fn eval_boundary(&mut self, operands: &[SyntaxNode], span: Span) -> Val {
        let [bulk_node, bdy_node, set_node] = operands else {
            self.error(
                span,
                "BoundaryTerms",
                "expected `boundary terms of M at ∂Λ condensing A`".to_string(),
            );
            return Val::Failed;
        };
        let bulk = match self.eval(bulk_node) {
            Val::Model(m) => m,
            Val::Failed => return Val::Failed,
            _ => {
                self.error(
                    span,
                    "BoundaryTerms",
                    format!("`{}` is not a model", bulk_node.trimmed_text()),
                );
                return Val::Failed;
            }
        };
        let boundary = SmolStr::new(bdy_node.trimmed_text());
        let Some(given) = self.boundaries.get(&boundary).cloned() else {
            let known: Vec<&str> = self.boundaries.keys().map(SmolStr::as_str).collect();
            self.error(
                span,
                "BoundaryTerms",
                format!(
                    "`{boundary}` is not a declared boundary (declared: {})",
                    if known.is_empty() {
                        "none".to_string()
                    } else {
                        known.join(", ")
                    }
                ),
            );
            return Val::Failed;
        };
        let algebra = parse_anyon_set(&set_node.trimmed_text());
        let Some(theory) = bulk.theory.clone() else {
            self.error(
                span,
                "BoundaryTerms",
                "the model has no topological order whose anyons could condense".to_string(),
            );
            return Val::Failed;
        };
        let ty = match rule_boundary_terms(
            &bulk.ty,
            &theory,
            &boundary,
            &algebra,
            hermitian_op_skeleton(),
            span,
        ) {
            Ok(ty) => ty,
            Err(d) => {
                self.diagnostics.push(d);
                return Val::Failed;
            }
        };
        if theory.dim() != 4 {
            self.error(
                span,
                "BoundaryTerms",
                format!(
                    "no lattice convention is fixed for boundaries of {}; write the boundary stabilizers term by term",
                    theory.name
                ),
            );
            return Val::Failed;
        }
        let field = self.ensure_field();
        let condenses_e = algebra.iter().any(|a| a == "e");
        let term = match (&given.dangling, condenses_e) {
            (Some((d, i)), true) => {
                let full = self.ensure_family(
                    "P",
                    i,
                    &format!("{field}ᶻ_{{{d}_{i}}} {field}ᶻ_{{h_{i}}} {field}ᶻ_{{{d}_{{{i}+1}}}}"),
                    &format!("cells({boundary})"),
                );
                self.note_excitation("m", &full);
                MTerm {
                    sign: 1,
                    coeff: Vec::new(),
                    fam: Fam::Rough(boundary.clone()),
                    text: format!("Σ_{i} {full}"),
                    family: Some(SmolStr::new(full)),
                }
            }
            (Some((d, i)), false) => MTerm {
                sign: 1,
                coeff: Vec::new(),
                fam: Fam::DanglingX(boundary.clone()),
                text: format!("Σ_{i} {field}ˣ_{{{d}_{i}}}"),
                family: None,
            },
            (None, true) => {
                self.error(
                    span,
                    "BoundaryTerms",
                    format!(
                        "`{boundary}` has no dangling edges, so the terms condensing {} are not determined; candidates: declare it `with dangling edges d_i`, or write the truncated plaquettes term by term",
                        anyon_set_text(&algebra)
                    ),
                );
                return Val::Failed;
            }
            (None, false) => {
                // A smooth termination is already the m-condensing fixed point: the truncated
                // stars of the bulk are its boundary terms, and nothing has to be added.
                let lattice = bulk.ty.lattice.to_string();
                self.family_term(Fam::Star, 1, vec!["0".to_string()], &lattice)
            }
        };

        // Theorem 6 for the refinement: T-Bdy derives the condensate of the expansion.
        self.hidden_counter += 1;
        let fix = self.fresh_name(&format!("Hfix{}", self.hidden_counter));
        let bulk_text = if self.models.contains_key(bulk_node.trimmed_text().as_str()) {
            bulk_node.trimmed_text()
        } else {
            format!("({})", render_terms(&bulk.terms))
        };
        self.post_lines.push(format!(
            "define {fix} ≔ {bulk_text} − ({})",
            render_terms(std::slice::from_ref(&term))
        ));
        self.post_lines.push(format!(
            "claim  {boundary} condenses {} at fixed point of {fix}",
            anyon_set_text(&algebra)
        ));
        Val::Model(ModelVal {
            terms: vec![term],
            ty,
            theory: Some(theory),
            kind: "boundary",
        })
    }

    fn eval_dual(&mut self, operands: &[SyntaxNode], span: Span) -> Val {
        let [model_node, duality_node] = operands else {
            self.error(span, "Dual", "expected `dual of M under D`".to_string());
            return Val::Failed;
        };
        let model = match self.eval(model_node) {
            Val::Model(m) => m,
            Val::Failed => return Val::Failed,
            _ => {
                self.error(
                    span,
                    "Dual",
                    format!("`{}` is not a model", model_node.trimmed_text()),
                );
                return Val::Failed;
            }
        };
        let duality: String = duality_node.trimmed_text().split_whitespace().collect();
        let arg = duality
            .split_once('(')
            .and_then(|(_, rest)| rest.strip_suffix(')'))
            .unwrap_or("");
        let lattice = model.ty.lattice.to_string();
        let mut terms = Vec::with_capacity(model.terms.len());
        let mut in_domain = true;
        if duality.starts_with("KW(") {
            // Kramers–Wannier on the boundary chain: bond terms ↔ site terms.
            let boundary = SmolStr::new(arg);
            let Some(given) = self.boundaries.get(&boundary).cloned() else {
                self.error(span, "Dual", format!("`{arg}` is not a declared boundary"));
                return Val::Failed;
            };
            let Some((d, i)) = given.dangling else {
                self.error(
                    span,
                    "Dual",
                    format!("`{arg}` carries no boundary chain: it has no dangling edges"),
                );
                return Val::Failed;
            };
            let field = self.ensure_field();
            for t in &model.terms {
                match &t.fam {
                    Fam::Rough(b) if *b == boundary => terms.push(MTerm {
                        fam: Fam::DanglingX(boundary.clone()),
                        text: format!("Σ_{i} {field}ˣ_{{{d}_{i}}}"),
                        family: None,
                        ..t.clone()
                    }),
                    Fam::DanglingX(b) if *b == boundary => {
                        let full = self.ensure_family(
                            "P",
                            &i,
                            &format!(
                                "{field}ᶻ_{{{d}_{i}}} {field}ᶻ_{{h_{i}}} {field}ᶻ_{{{d}_{{{i}+1}}}}"
                            ),
                            &format!("cells({boundary})"),
                        );
                        terms.push(MTerm {
                            fam: Fam::Rough(boundary.clone()),
                            text: format!("Σ_{i} {full}"),
                            family: Some(SmolStr::new(full)),
                            ..t.clone()
                        });
                    }
                    _ => in_domain = false,
                }
            }
        } else if duality.starts_with("EM(") {
            // Electric–magnetic duality: stars ↔ plaquettes, on a lattice without boundary.
            if self.lattices.get(arg).copied() != Some(true) {
                self.error(
                    span,
                    "Dual",
                    format!(
                        "`EM({arg})` needs a self-dual lattice: `{arg}` is not a torus, and its boundaries are not exchanged by e ↔ m"
                    ),
                );
                return Val::Failed;
            }
            for t in &model.terms {
                match &t.fam {
                    Fam::Star => terms.push(self.family_term(
                        Fam::Plaquette,
                        t.sign,
                        t.coeff.clone(),
                        &lattice,
                    )),
                    Fam::Plaquette => {
                        terms.push(self.family_term(Fam::Star, t.sign, t.coeff.clone(), &lattice))
                    }
                    _ => in_domain = false,
                }
            }
        } else {
            self.error(
                span,
                "Dual",
                format!(
                    "unknown duality `{duality}`; candidates: `KW(∂Λ)` on a boundary chain, `EM(Λ)` on a torus"
                ),
            );
            return Val::Failed;
        }
        match rule_dual(
            &model.ty,
            &duality,
            in_domain,
            hermitian_op_skeleton(),
            model.ty.topo.clone(),
            span,
        ) {
            Ok(ty) => Val::Model(ModelVal {
                terms,
                ty,
                theory: model.theory,
                kind: "dual",
            }),
            Err(d) => {
                self.diagnostics.push(d);
                Val::Failed
            }
        }
    }

    fn eval_couple(&mut self, operands: &[SyntaxNode], span: Span) -> Val {
        let Some((v_node, model_nodes)) = operands.split_last() else {
            self.error(span, "Couple", "expected `couple M₁, M₂ by V`".to_string());
            return Val::Failed;
        };
        if model_nodes.is_empty() {
            self.error(span, "Couple", "expected `couple M₁, M₂ by V`".to_string());
            return Val::Failed;
        }
        let mut acc: Option<ModelVal> = None;
        for node in model_nodes {
            let m = match self.eval(node) {
                Val::Model(m) => m,
                Val::Failed => return Val::Failed,
                _ => {
                    self.error(
                        span,
                        "Couple",
                        format!("`{}` is not a model", node.trimmed_text()),
                    );
                    return Val::Failed;
                }
            };
            acc = Some(match acc {
                None => m,
                // One system carrying the terms of both models.
                Some(a) => self.add_model(a, m, 1),
            });
        }
        let model = acc.expect("at least one model operand");
        // The coupling is hoisted into a definition so T-Ham checks its premises.
        let v_text = v_node.trimmed_text();
        let v_name = if v_node.kind() == SyntaxKind::ParenExpr || v_text.contains(' ') {
            self.hidden_counter += 1;
            let name = self.fresh_name(&format!("Vc{}", self.hidden_counter));
            self.pre_lines.push(format!("define {name} ≔ {v_text}"));
            name
        } else {
            v_text.clone()
        };
        self.post_lines
            .push(format!("claim  {v_name} : Hermitian, local"));
        let ty = match rule_couple(
            &model.ty,
            &hermitian_op_skeleton(),
            &v_name,
            None,
            i32::MAX,
            span,
        ) {
            Ok(ty) => ty,
            Err(d) => {
                self.diagnostics.push(d);
                return Val::Failed;
            }
        };
        let mut terms = model.terms;
        terms.push(MTerm {
            sign: 1,
            coeff: Vec::new(),
            fam: Fam::Core,
            text: v_name,
            family: None,
        });
        Val::Model(ModelVal {
            terms,
            ty,
            theory: model.theory,
            kind: "couple",
        })
    }

    // ---- statements -----------------------------------------------------------------

    fn flush_lines(&mut self, lines: Vec<String>, origin: Span) {
        if lines.is_empty() {
            return;
        }
        if !self.out.is_empty() && !self.out.ends_with('\n') {
            self.push_generated("\n", origin);
        }
        for line in lines {
            self.push_generated(&format!("{line}\n"), origin);
        }
    }

    /// Replace a statement by generated text, keeping its trailing line break.
    fn replace_stmt(&mut self, stmt: &SyntaxNode, text: &str) {
        let original = stmt.text();
        let trailing = &original[original.trim_end().len()..];
        let span = stmt.span(self.file);
        self.push_generated(&format!("{text}{trailing}"), span);
    }

    fn copy_stmt(&mut self, stmt: &SyntaxNode) {
        let (start, _) = stmt.text_range();
        self.push_copied(&stmt.text(), start);
    }

    fn define_parts(stmt: &SyntaxNode) -> Option<(String, SyntaxNode)> {
        let mut seen_assign = false;
        let mut lhs = String::new();
        for elem in stmt.children_with_tokens() {
            match elem {
                SyntaxElement::Token(t) if t.kind() == TokenKind::ColonEq => seen_assign = true,
                SyntaxElement::Token(t) if !seen_assign && !t.kind().is_trivia() => {
                    if t.kind() != TokenKind::KwDefine {
                        lhs.push_str(t.text());
                    }
                }
                SyntaxElement::Node(n) if !seen_assign => lhs.push_str(&n.trimmed_text()),
                SyntaxElement::Node(n) if seen_assign => return Some((lhs, n)),
                _ => {}
            }
        }
        None
    }

    /// The condensation claim a model type makes about its own definition, if its fixed
    /// point can be stated as parameter values.
    fn refinement_claims(&self, name: &str, m: &ModelVal) -> Vec<String> {
        let Some(topo) = &m.ty.topo else {
            return Vec::new();
        };
        if topo.fixed_point.iter().any(|c| !self.is_param_condition(c)) {
            return Vec::new();
        }
        m.ty.condensates
            .iter()
            .map(|(bdy, anyons)| {
                if topo.fixed_point.is_empty() {
                    format!(
                        "claim  {bdy} condenses {} at fixed point of {name}",
                        anyon_set_text(anyons)
                    )
                } else {
                    let point: Vec<&str> = topo.fixed_point.iter().map(SmolStr::as_str).collect();
                    format!(
                        "claim  {bdy} condenses {} at {} in {name}",
                        anyon_set_text(anyons),
                        point.join(", ")
                    )
                }
            })
            .collect()
    }

    fn is_param_condition(&self, cond: &str) -> bool {
        cond.strip_suffix(" = 0")
            .is_some_and(|p| self.small_params.iter().any(|s| s == p))
    }

    fn define_stmt(&mut self, stmt: &SyntaxNode) {
        let span = stmt.span(self.file);
        let Some((lhs, rhs)) = Self::define_parts(stmt) else {
            self.copy_stmt(stmt);
            return;
        };
        let name = SmolStr::new(&lhs);
        self.current_name = name.clone();
        let constructed = has_combinators(stmt);
        let before = self.diagnostics.len();
        let map = model_morphism(&rhs);
        // The core elaborator resolves abstract models. Concrete models must still
        // pass the gauge or bond-algebra rule and produce their microscopic terms.
        if let Some(parsed) = &map
            && !parsed.requires_expansion
            && let Some(src) = parsed.map.source_name()
            && !self.models.contains_key(src)
            && !self.matters.contains_key(src)
        {
            self.copy_stmt(stmt);
            return;
        }
        let val = self.eval(&rhs);
        let pre = std::mem::take(&mut self.pre_lines);
        self.flush_lines(pre, span);
        match val {
            Val::Model(m) => {
                if let Some(parsed) = map {
                    self.morphisms.insert(self.out.len() as u32, parsed.map);
                }
                if constructed {
                    self.replace_stmt(stmt, &format!("define {lhs} ≔ {}", render_terms(&m.terms)));
                } else {
                    self.copy_stmt(stmt);
                }
                // A composite definition states its own fixed point; a single construction
                // already queued the claim for its refinement.
                if m.kind == "sum" {
                    let claims = self.refinement_claims(&lhs, &m);
                    self.post_lines.extend(claims);
                }
                self.models.insert(name.clone(), m.clone());
                self.model_order.push((name, m, span));
            }
            Val::Matter(m) => {
                self.replace_stmt(
                    stmt,
                    &format!(
                        "-- {lhs} : matter model on {} with on-site ℤ₂ symmetry (realised on the lattice after gauging)",
                        m.ty.algebra
                    ),
                );
                self.matters.insert(name, m);
            }
            Val::Topo(t) => {
                let anyons: Vec<SmolStr> = t
                    .anyons()
                    .iter()
                    .map(|&a| SmolStr::new(t.anyon_name(a)))
                    .collect();
                let listed: Vec<&str> = anyons.iter().map(SmolStr::as_str).collect();
                self.replace_stmt(
                    stmt,
                    &format!(
                        "-- {lhs} : topological order {} with anyons {{{}}}",
                        t.name,
                        listed.join(", ")
                    ),
                );
                self.topo_defs.push(TopoDef {
                    name: name.clone(),
                    description: t.name.to_string(),
                    anyons,
                });
                self.topos.insert(name, t);
            }
            Val::Integrate { around, of, order } => {
                self.replace_stmt(
                    stmt,
                    &format!("expand {lhs} ≔ pCUT of {of} around {around} to {order}"),
                );
            }
            Val::Core(_) | Val::Failed => {
                if constructed && self.diagnostics.len() == before {
                    self.error(
                        span,
                        "Construct",
                        "this construction cannot be used inside a larger core expression"
                            .to_string(),
                    );
                }
                if constructed {
                    self.post_lines.clear();
                    self.replace_stmt(stmt, &format!("-- {lhs} : construction rejected"));
                } else {
                    self.copy_stmt(stmt);
                }
            }
        }
    }

    /// Rewrite the constructions inside a claim; an equation between two topological orders
    /// is decided here.
    fn claim_stmt(&mut self, stmt: &SyntaxNode) {
        let span = stmt.span(self.file);
        self.current_name = SmolStr::new("claim");
        let mut sides: Vec<SyntaxNode> = Vec::new();
        for child in stmt.children() {
            if child.kind() == SyntaxKind::Clause {
                sides.extend(child.children());
            } else {
                sides.push(child);
            }
        }
        let before = self.diagnostics.len();
        let vals: Vec<(SyntaxNode, Val)> = sides
            .into_iter()
            .filter(has_combinators)
            .map(|n| {
                let v = self.eval(&n);
                (n, v)
            })
            .collect();
        let pre = std::mem::take(&mut self.pre_lines);
        self.flush_lines(pre, span);

        // `claim 𝒞₁ = 𝒞₂` between topological orders: equality up to relabelling of anyons.
        let all_sides: Vec<Val> = stmt
            .children()
            .into_iter()
            .flat_map(|c| {
                if c.kind() == SyntaxKind::Clause {
                    c.children()
                } else {
                    vec![c]
                }
            })
            .map(
                |n| match vals.iter().find(|(m, _)| m.text_range() == n.text_range()) {
                    Some((_, v)) => v.clone(),
                    None => self.eval(&n),
                },
            )
            .collect();
        if let [Val::Topo(a), Val::Topo(b)] = all_sides.as_slice() {
            if a.is_isomorphic(b) {
                self.replace_stmt(
                    stmt,
                    &format!(
                        "-- verified: {} ≅ {} as braided fusion categories",
                        a.name, b.name
                    ),
                );
            } else {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0340,
                        format!(
                            "{} and {} are different topological orders ({} and {} anyons; fusion rules or spins differ)",
                            a.name,
                            b.name,
                            a.dim(),
                            b.dim()
                        ),
                    )
                    .with_primary_label(span, "not equivalent"),
                );
                self.replace_stmt(stmt, "-- claim rejected");
            }
            return;
        }
        if self.diagnostics.len() > before {
            self.post_lines.clear();
            self.replace_stmt(stmt, "-- claim rejected");
            return;
        }

        // Splice the expansions into the statement text.
        let (stmt_start, _) = stmt.text_range();
        let original = stmt.text();
        let mut cursor = 0usize;
        for (node, val) in &vals {
            let (s, e) = node.text_range();
            let (s, e) = ((s - stmt_start) as usize, (e - stmt_start) as usize);
            let Val::Model(m) = val else { continue };
            self.push_copied(&original[cursor..s], stmt_start + cursor as u32);
            let node_text = &original[s..e];
            let kept = node_text.trim_end().len();
            self.push_generated(
                &format!("({}){}", render_terms(&m.terms), &node_text[kept..]),
                node.span(self.file),
            );
            cursor = e;
        }
        self.push_copied(&original[cursor..], stmt_start + cursor as u32);
    }

    fn run(mut self, root: &SyntaxNode) -> Expansion {
        self.scan(root);
        let whole = root.span(self.file);
        for elem in root.children_with_tokens() {
            match elem {
                SyntaxElement::Token(t) => {
                    let (start, _) = t.text_range();
                    self.push_copied(t.text(), start);
                }
                SyntaxElement::Node(stmt) => {
                    let post = std::mem::take(&mut self.post_lines);
                    self.flush_lines(post, stmt.span(self.file));
                    match stmt.kind() {
                        SyntaxKind::DefineStmt => self.define_stmt(&stmt),
                        SyntaxKind::ClaimStmt => self.claim_stmt(&stmt),
                        _ if has_combinators(&stmt) => {
                            self.error(
                                stmt.span(self.file),
                                "Construct",
                                "high-level constructions are written in `define` and `claim` statements".to_string(),
                            );
                            self.copy_stmt(&stmt);
                        }
                        _ => self.copy_stmt(&stmt),
                    }
                }
            }
        }
        let post = std::mem::take(&mut self.post_lines);
        self.flush_lines(post, whole);

        // The excitation map the constructions carry in their types.
        if !self.has_topo_given
            && let Some(theory) = self.topo_name.clone()
        {
            let mut by_anyon: Vec<(String, Vec<String>)> = Vec::new();
            for (anyon, family) in &self.excitation_map {
                match by_anyon.iter_mut().find(|(a, _)| a == anyon) {
                    Some((_, fams)) => fams.push(format!("{family} = −1")),
                    None => by_anyon.push((anyon.clone(), vec![format!("{family} = −1")])),
                }
            }
            let map: Vec<String> = by_anyon
                .iter()
                .map(|(a, fams)| format!("{a} ↔ {}", fams.join(" or ")))
                .collect();
            let name = self.fresh_name("𝒞");
            self.flush_lines(
                vec![format!(
                    "given  {name} : topological order {theory} with {}",
                    map.join(", ")
                )],
                whole,
            );
        }

        Expansion {
            source: self.out,
            constructs: self.constructs,
            topo_defs: self.topo_defs,
            diagnostics: self.diagnostics,
            chunks: self.chunks,
            models: self.model_order,
            morphisms: self.morphisms,
        }
    }
}

/// Expand every construction of `root` into core source text.
pub fn expand(root: &SyntaxNode, file: FileId) -> Expansion {
    Expander {
        file,
        out: String::new(),
        chunks: Vec::new(),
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
        morphisms: BTreeMap::new(),
        matters: BTreeMap::new(),
        topos: BTreeMap::new(),
        pre_lines: Vec::new(),
        post_lines: Vec::new(),
        excitation_map: Vec::new(),
        topo_name: None,
        current_name: SmolStr::default(),
        hidden_counter: 0,
    }
    .run(root)
}

impl Expansion {
    pub(crate) fn model_names(&self) -> Vec<SmolStr> {
        self.models
            .iter()
            .map(|(name, _, _)| name.clone())
            .collect()
    }

    /// Map a span of the expanded text back to the user's source.
    pub fn remap(&self, span: Span) -> Span {
        let Some(chunk) = self
            .chunks
            .iter()
            .find(|c| c.out_start <= span.start && span.start < c.out_end)
            .or_else(|| self.chunks.iter().rev().find(|c| c.out_end <= span.start))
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

    /// Move every span of a diagnostic from the expansion back to the user's source.
    pub fn remap_diagnostic(&self, mut d: Diagnostic) -> Diagnostic {
        for label in &mut d.labels {
            label.span = self.remap(label.span);
        }
        for step in &mut d.reasoning {
            step.span = step.span.map(|s| self.remap(s));
        }
        d
    }

    /// Theorem 6: give every model definition its `Model[…]` type and compare the erased type
    /// with the type the core rules assigned to the expansion.
    pub fn check_admissibility(&self, hir: &mut HirModule, diagnostics: &mut Vec<Diagnostic>) {
        let mut infos = Vec::new();
        for (name, model, span) in &self.models {
            let Some(expansion) = query::define_body(hir, name).and_then(|b| get_op_ty(hir, b))
            else {
                // The expansion did not type-check; the core diagnostics already say why.
                continue;
            };
            // The rule's conclusion: a Hermitian operator graded by its families.
            let mut predicted: OpTy = expansion.clone();
            predicted.herm = Herm::Herm;
            let family_grades: Option<Vec<GradeSet>> = model
                .terms
                .iter()
                .map(|t| {
                    let fam = t.family.as_ref()?;
                    let base = fam.split('_').next().unwrap_or(fam);
                    let body =
                        query::define_body(hir, fam).or_else(|| query::define_body(hir, base))?;
                    get_op_ty(hir, body).map(|op| op.reps.pauli)
                })
                .collect();
            if let Some(grades) = family_grades
                && let Some((first, rest)) = grades.split_first()
            {
                predicted.reps.pauli = rest.iter().fold(first.clone(), |acc, g| acc.union(g));
            }
            let mut ty = model.ty.clone();
            ty.op = predicted;
            let admissible = match check_admissible(model.kind, &ty, &expansion, *span) {
                Ok(()) => true,
                Err(d) => {
                    diagnostics.push(d);
                    false
                }
            };
            infos.push(ModelInfo {
                name: name.clone(),
                ty,
                admissible,
            });
        }
        hir.models = infos;
        hir.constructs = self.constructs.clone();
        hir.topo_defs = self.topo_defs.clone();
        hir.expanded_source = Some(self.source.clone());
    }
}
