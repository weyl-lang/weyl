use super::*;
use crate::query::Revision;
use std::{any::Any, collections::BTreeSet, ops::Range, sync::Arc};

#[derive(Default)]
pub(crate) struct ItemGraph {
    pub previous: Option<Arc<ElaborateResult>>,
    pub revision: Revision,
    pub catalog_revision: Revision,
    pub changed: FxHashMap<ItemId, Revision>,
    pub layout: FxHashMap<ItemId, Revision>,
    pub hits: u64,
    pub runs: u64,
    /// Whether this revision's declarations went through [`Self::prepare`].
    pub prepared: bool,
    keys: FxHashMap<ItemId, Vec<(TokenKind, String)>>,
    definitions: FxHashMap<ItemId, Definition>,
    /// The declarations of the previous revision: their symbols and statement spans.
    declared: Option<Declared>,
    /// Whether the previous result kept the item ids of its declarations.
    direct: bool,
    dirty: BTreeSet<ItemId>,
    moved: BTreeSet<ItemId>,
    /// The steps the model families took in the previous revision.
    pub models: ModelSteps,
}

/// A step of a model family: the model, the statement it reads and the step's index
/// among those of the statement; `None` for a step over several statements.
pub type StepKey = (&'static str, Option<ItemId>, usize);

/// The outcome of each step a model family took in the previous revision, which the next
/// revision takes again only when the edit reached a statement the step reads, or, for an
/// outcome that carries spans, moved one. Without a revision to compare with, every step
/// runs.
#[derive(Default)]
pub struct ModelSteps {
    previous: FxHashMap<StepKey, (String, Arc<dyn Any + Send + Sync>)>,
    next: FxHashMap<StepKey, (String, Arc<dyn Any + Send + Sync>)>,
    dirty: Option<BTreeSet<ItemId>>,
    moved: BTreeSet<ItemId>,
    /// The steps the last revision took afresh, in order.
    pub ran: Vec<StepKey>,
    pub hits: u64,
}

impl ModelSteps {
    /// Start a revision whose edit reached the statements `dirty` and moved `moved`.
    fn begin(&mut self, dirty: &BTreeSet<ItemId>, moved: &BTreeSet<ItemId>) {
        self.previous = std::mem::take(&mut self.next);
        self.dirty = Some(dirty.clone());
        self.moved = moved.clone();
        self.ran.clear();
        self.hits = 0;
    }

    /// The previous outcome of step `key`, if the edit reached none of the statements
    /// `reads`, nor moved one when the outcome is `placed` at their spans, and the step's
    /// inputs read the same `stamp`; it is kept for the next revision.
    pub fn recall<T: Clone + Send + Sync + 'static>(
        &mut self,
        key: StepKey,
        reads: &[ItemId],
        placed: bool,
        stamp: &str,
    ) -> Option<T> {
        let dirty = self.dirty.as_ref()?;
        if reads
            .iter()
            .any(|id| dirty.contains(id) || placed && self.moved.contains(id))
        {
            return None;
        }
        let (seen, value) = self.previous.get(&key)?;
        let found = value.downcast_ref::<T>().filter(|_| seen == stamp)?.clone();
        let kept = self.previous.get(&key).cloned()?;
        self.next.insert(key, kept);
        self.hits += 1;
        Some(found)
    }

    /// Keep the outcome of step `key`, just taken, for the next revision.
    pub fn record<T: Clone + Send + Sync + 'static>(
        &mut self,
        key: StepKey,
        stamp: String,
        value: &T,
    ) {
        self.ran.push(key);
        if self.dirty.is_some() {
            self.next.insert(key, (stamp, Arc::new(value.clone())));
        }
    }

    /// Step `key`: its previous outcome when [`Self::recall`] finds one, else `compute`.
    pub fn step<T: Clone + Send + Sync + 'static>(
        &mut self,
        key: StepKey,
        reads: &[ItemId],
        placed: bool,
        stamp: String,
        compute: impl FnOnce() -> T,
    ) -> T {
        if let Some(value) = self.recall(key, reads, placed, &stamp) {
            return value;
        }
        let value = compute();
        self.record(key, stamp, &value);
        value
    }
}
/// The symbols of a revision's declarations and the spans of their statements.
type Declared = (Vec<(SmolStr, ItemId)>, FxHashMap<ItemId, Span>);
struct Definition {
    text: String,
    offset: u32,
    exprs: Range<u32>,
    ops: Range<u32>,
}
/// Whether a declaration sets context that items consult without naming it: the
/// geometry, the fields, the units, the topological order, the symmetries, the groups and
/// subgroups a claim is checked over, and the instances it is checked on.
fn ambient(item: &Item) -> bool {
    match item {
        Item::Units(_) | Item::Check(_) => true,
        Item::Define(d) => d.domain.is_some(),
        Item::Given(g) => !matches!(
            g.identity,
            GivenIdentity::Carrier(_)
                | GivenIdentity::Operator
                | GivenIdentity::Sector
                | GivenIdentity::TensorQuantity { .. }
                | GivenIdentity::Observable { .. }
                | GivenIdentity::PositiveInteger
                | GivenIdentity::Integer
                | GivenIdentity::RealNumber
                | GivenIdentity::SmallParameter
                | GivenIdentity::FusionCategory { .. }
                | GivenIdentity::RibbonCoefficients { .. }
        ),
        _ => false,
    }
}
impl ItemGraph {
    /// Find the declarations an edit reaches: the edited ones and, transitively, every
    /// declaration that names one of them. An edit to an ambient declaration, or to the
    /// set of names, reaches all of them.
    pub(super) fn prepare(&mut self, elab: &Elaborator) {
        self.prepared = true;
        let previous = self.previous.as_deref().filter(|_| self.direct);
        let mut dirty = BTreeSet::new();
        let mut consumers: FxHashMap<ItemId, Vec<ItemId>> = Default::default();
        let mut globals = BTreeSet::new();
        let old_keys = std::mem::take(&mut self.keys);
        let module = &elab.module;
        let mut symbols: Vec<(SmolStr, ItemId)> = module
            .symbols
            .entries
            .iter()
            .map(|(n, s)| (n.clone(), s.item))
            .collect();
        for (id, item) in module.items.iter() {
            if let Item::Define(d) = item
                && d.heads.len() > 1
            {
                symbols.extend(d.heads.iter().map(|head| {
                    let name: String = head.to_string().split_whitespace().collect();
                    (SmolStr::new(name), id)
                }));
            }
        }
        let spans: FxHashMap<ItemId, Span> = module
            .spans
            .items
            .iter()
            .map(|(id, span)| (*id, *span))
            .collect();
        let old = self.declared.replace((symbols, spans));
        let (symbols, spans) = self.declared.as_ref().expect("just set");
        let names: FxHashMap<&str, ItemId> =
            symbols.iter().map(|(n, id)| (n.as_str(), *id)).collect();
        let longest = names.keys().map(|n| n.len()).max().unwrap_or(0);
        let mut environment = old.as_ref().is_none_or(|(s, _)| s != symbols);
        for (stmt, item) in &elab.stmt_item_ids {
            let Some(id) = *item else { continue };
            let key: Vec<_> = stmt
                .descendants_tokens()
                .into_iter()
                .filter(|t| !t.kind().is_trivia())
                .map(|t| (t.kind(), t.text().to_owned()))
                .collect();
            if self
                .definitions
                .get(&id)
                .is_some_and(|d| d.text != stmt.text())
            {
                self.layout.insert(id, self.revision);
            }
            if old_keys.get(&id) != Some(&key) {
                dirty.insert(id);
            }
            let mut start = 0;
            while start < key.len() {
                let mut written = String::new();
                let mut found = None;
                for (end, (_, token)) in key.iter().enumerate().skip(start) {
                    written.push_str(token);
                    if written.len() > longest {
                        break;
                    }
                    if let Some(&named) = names.get(written.as_str()) {
                        found = Some((end, named));
                    }
                }
                match found {
                    Some((end, named)) => {
                        if named != id {
                            consumers.entry(named).or_default().push(id);
                        }
                        start = end + 1;
                    }
                    None => start += 1,
                }
            }
            if let Some(prev) = previous
                && let Some(Item::Define(d)) = prev.module.items.get(id)
            {
                let mut names = BTreeSet::new();
                crate::query::collect_refs(&prev.module, d.body, &mut names);
                for name in names {
                    if let Some(s) = module.symbols.get(&name) {
                        consumers.entry(s.item).or_default().push(id);
                    }
                }
            }
            if ambient(&module.items[id]) {
                globals.insert(id);
            }
            self.keys.insert(id, key);
        }
        let mut stack: Vec<_> = dirty.iter().copied().collect();
        while let Some(parent) = stack.pop() {
            for &child in consumers.get(&parent).into_iter().flatten() {
                if dirty.insert(child) {
                    stack.push(child)
                }
            }
        }
        environment |= !globals.is_disjoint(&dirty);
        if environment {
            self.catalog_revision = self.revision;
            dirty.extend(self.keys.keys().copied());
        }
        for id in &dirty {
            self.definitions.remove(id);
        }
        self.moved = self
            .keys
            .keys()
            .copied()
            .filter(|id| {
                dirty.contains(id)
                    || old
                        .as_ref()
                        .is_none_or(|(_, before)| before.get(id) != spans.get(id))
            })
            .collect();
        self.models.begin(&dirty, &self.moved);
        self.dirty = dirty;
    }
    /// Record which items of `result` the edit reached. `origin` maps the span of a result
    /// item to the span of the statement it was elaborated from; `direct` says whether
    /// `result` keeps the item ids of the declarations.
    pub(super) fn commit(
        &mut self,
        result: &HirModule,
        direct: bool,
        origin: impl Fn(Span) -> Span,
    ) {
        let declared = self.declared.as_ref().map(|(_, spans)| spans);
        let any = !self.dirty.is_empty();
        for (&id, &span) in &result.spans.items {
            let span = origin(span);
            let sources: Vec<ItemId> = if direct {
                vec![id]
            } else {
                declared
                    .into_iter()
                    .flatten()
                    .filter(|(_, s)| s.start <= span.start && span.end <= s.end)
                    .map(|(id, _)| *id)
                    .collect()
            };
            let reached = |set: &BTreeSet<ItemId>| {
                if sources.is_empty() {
                    any
                } else {
                    sources.iter().any(|s| set.contains(s))
                }
            };
            if reached(&self.dirty) {
                self.changed.insert(id, self.revision);
            }
            if reached(&self.moved) || reached(&self.dirty) {
                self.layout.insert(id, self.revision);
            }
        }
        self.changed.retain(|id, _| result.items.get(*id).is_some());
        self.layout.retain(|id, _| result.items.get(*id).is_some());
        if !direct {
            self.definitions.clear();
        }
        self.direct = direct;
    }
    pub(super) fn families(&self) -> Option<Vec<crate::hir::FamilyTemplates>> {
        if self.catalog_revision == self.revision {
            return None;
        }
        self.previous.as_ref().map(|p| p.module.families.clone())
    }
    pub(super) fn define(&mut self, elab: &mut Elaborator, stmt: &SyntaxNode, id: ItemId) {
        let start = elab.module.exprs.len() as u32;
        let ops = elab.module.interner.len() as u32;
        let mark = elab.diagnostics.len();
        let text = stmt.text();
        let offset = stmt.text_range().0;
        if let Some(cache) = self.definitions.get(&id)
            && cache.text == text
            && let Some(prev) = &self.previous
            && let Item::Define(d) = &prev.module.items[id]
        {
            elab.restore(d, id, cache, &prev.module, offset);
            self.hits += 1;
        } else {
            elab.elaborate_define(stmt, id);
            self.runs += 1;
        }
        let m = &elab.module;
        if let Item::Define(d) = &m.items[id]
            && !d.is_function
            && (start..m.exprs.len() as u32).contains(&d.body.into_raw())
            && !m.band_structures.contains_key(&d.name)
            && !m.real_space_hoppings.contains_key(&d.name)
            && !m.morphisms.contains_key(&d.name)
            && m.types
                .get_item(id)
                .is_some_and(|t| t.ty.is_op() || matches!(t.ty, Ty::Scalar(_)))
            && elab.diagnostics.len() == mark
            && (start..m.exprs.len() as u32).all(|i| {
                m.spans
                    .exprs
                    .get(&ExprId::from_raw(i))
                    .is_some_and(|s| s.start >= offset && s.end <= stmt.text_range().1)
                    && !matches!(
                        m.exprs[ExprId::from_raw(i)],
                        Expr::Morphism(_) | Expr::State(_) | Expr::Written(_)
                    )
            })
        {
            self.definitions.insert(
                id,
                Definition {
                    text,
                    offset,
                    exprs: start..m.exprs.len() as u32,
                    ops: ops..m.interner.len() as u32,
                },
            );
        } else {
            self.definitions.remove(&id);
        }
    }
}
impl Elaborator {
    fn restore(
        &mut self,
        d: &DefineDecl,
        id: ItemId,
        cache: &Definition,
        old: &HirModule,
        offset: u32,
    ) {
        let base = self.module.exprs.len() as u32;
        let shift = |i: ExprId| ExprId::from_raw(base + (i.into_raw() - cache.exprs.start));
        for i in cache.ops.clone() {
            self.module
                .interner
                .intern_op(old.interner.get_op(OpTyId(i)).clone());
        }
        let retype = |mut ty: Typed, m: &mut HirModule| {
            if let Some(op) = ty.ty.as_op() {
                ty.ty = Ty::op(m.interner.intern_op(old.interner.get_op(op).clone()));
            }
            ty
        };
        for i in cache.exprs.clone() {
            let from = ExprId::from_raw(i);
            let mut expr = old.exprs[from].clone();
            match &mut expr {
                Expr::Sum { body: x, .. }
                | Expr::Prod { body: x, .. }
                | Expr::Act { on: x, .. }
                | Expr::Pow { base: x, .. }
                | Expr::Adjoint(x)
                | Expr::Neg(x)
                | Expr::Braket { op: Some(x), .. } => *x = shift(*x),
                Expr::Mul(a, b)
                | Expr::Div(a, b)
                | Expr::Add(a, b)
                | Expr::Sub(a, b)
                | Expr::Comm { lhs: a, rhs: b, .. } => {
                    *a = shift(*a);
                    *b = shift(*b);
                }
                Expr::Scale(s, x) => {
                    *x = shift(*x);
                    let mut scalar = s;
                    while let ScalarExpr::Neg(inner) = scalar {
                        scalar = inner;
                    }
                    if let ScalarExpr::Expr(e) = scalar {
                        *e = shift(*e)
                    }
                }
                Expr::Call { args, .. } => {
                    for x in args {
                        *x = shift(*x)
                    }
                }
                _ => {}
            }
            let mut span = old.spans.exprs[&from];
            span.start = offset + (span.start - cache.offset);
            span.end = offset + (span.end - cache.offset);
            let to = self.alloc_expr(expr, span);
            if let Some(t) = old.types.get_expr(from) {
                let typed = retype(t.clone(), &mut self.module);
                self.module.types.set_expr(to, typed);
            }
            if let Some(s) = old.types.strict.get(&from) {
                self.module.types.strict.insert(to, s.clone());
            }
        }
        let body = shift(d.body);
        if let Item::Define(decl) = &mut self.module.items[id] {
            decl.body = body;
        }
        self.define_exprs.insert(d.name.clone(), body);
        let typed = retype(old.types.item_types[&id].clone(), &mut self.module);
        self.module.types.set_item(id, d.name.clone(), typed);
        let strict = self.strict_of(body);
        self.module
            .types
            .named_strict
            .insert(d.name.clone(), strict);
        self.register_family(d, body);
    }
}
