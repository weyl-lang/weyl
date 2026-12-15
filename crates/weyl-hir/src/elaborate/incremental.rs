use super::*;
use crate::query::Revision;
use std::{collections::BTreeSet, ops::Range, sync::Arc};

#[derive(Default)]
pub(crate) struct ItemGraph {
    pub previous: Option<Arc<ElaborateResult>>,
    pub revision: Revision,
    pub catalog_revision: Revision,
    pub changed: FxHashMap<ItemId, Revision>,
    pub layout: FxHashMap<ItemId, Revision>,
    pub hits: u64,
    pub runs: u64,
    keys: FxHashMap<ItemId, Vec<(TokenKind, String)>>,
    definitions: FxHashMap<ItemId, Definition>,
}
struct Definition {
    text: String,
    offset: u32,
    exprs: Range<u32>,
    ops: Range<u32>,
}
impl ItemGraph {
    pub(super) fn prepare(&mut self, elab: &Elaborator) {
        let previous = self.previous.as_deref();
        let mut dirty = BTreeSet::new();
        let mut consumers: FxHashMap<ItemId, Vec<ItemId>> = Default::default();
        let mut globals = BTreeSet::new();
        let old_keys = std::mem::take(&mut self.keys);
        let module = &elab.module;
        let mut environment = previous.is_none_or(|p| {
            p.module.items.len() != module.items.len()
                || p.module
                    .symbols
                    .entries
                    .iter()
                    .map(|(n, s)| (n, s.item))
                    .ne(module.symbols.entries.iter().map(|(n, s)| (n, s.item)))
        });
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
            for (_, token) in &key {
                if let Some(s) = module.symbols.get(token) {
                    consumers.entry(s.item).or_default().push(id);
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
            if matches!(&module.items[id], Item::Given(_))
                || matches!(&module.items[id],Item::Define(d) if d.domain.is_some())
                || (!matches!(&module.items[id], Item::Define(_)) && dirty.contains(&id))
            {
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
        for &id in self.keys.keys() {
            if dirty.contains(&id) {
                self.changed.insert(id, self.revision);
                self.definitions.remove(&id);
            }
            if dirty.contains(&id)
                || previous
                    .is_none_or(|p| p.module.spans.items.get(&id) != module.spans.items.get(&id))
            {
                self.layout.insert(id, self.revision);
            }
        }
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
                        Expr::Morphism(_) | Expr::State(_) | Expr::Phrase(_)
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
