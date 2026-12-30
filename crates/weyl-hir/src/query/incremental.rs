use super::*;

// =============================================================================
// Memoized query interface
// =============================================================================

/// Memoized type queries over one elaborated module.
pub struct TypeDb<'a> {
    hir: &'a HirModule,
    diagnostics: &'a [Diagnostic],
    theory: AbelianTopoTheory,
    syndrome_cache: RefCell<FxHashMap<(OpTyId, RegionClassId), AnyonCharge>>,
    conserved_cache: RefCell<FxHashMap<ItemId, Arc<ConservedSet>>>,
    check_cache: RefCell<FxHashMap<ItemId, Arc<[Diagnostic]>>>,
}

impl<'a> TypeDb<'a> {
    pub fn new(hir: &'a HirModule, diagnostics: &'a [Diagnostic]) -> Self {
        Self {
            hir,
            diagnostics,
            theory: theory_of(hir),
            syndrome_cache: RefCell::default(),
            conserved_cache: RefCell::default(),
            check_cache: RefCell::default(),
        }
    }

    pub fn hir(&self) -> &'a HirModule {
        self.hir
    }

    /// Inferred type and error grade of an expression.
    pub fn type_of(&self, e: ExprId) -> Result<Typed, Diagnostic> {
        self.hir.types.get_expr(e).cloned().ok_or_else(|| {
            let span = self
                .hir
                .spans
                .exprs
                .get(&e)
                .copied()
                .unwrap_or(Span::dummy());
            Diagnostic::error(DiagCode::E0101, "expression has no inferred type")
                .with_primary_label(span, "untyped expression")
        })
    }

    /// Anyon charge of operator type `op` placed on the representative of `region`.
    ///
    /// Fails when a fusion along the way has no unique channel, rather than guessing one.
    pub fn syndrome(
        &self,
        op: OpTyId,
        region: RegionClassId,
    ) -> Result<AnyonCharge, SyndromeError> {
        if let Some(hit) = self.syndrome_cache.borrow().get(&(op, region)) {
            return Ok(hit.clone());
        }
        let grade = &self.hir.interner.get_op(op).reps.pauli;
        let charge = match synth_syndrome(&self.hir.catalog, &self.theory, grade, region)? {
            ChargeSet::Single(c) => c,
            // A mixed operator has no single charge; report the fusion of its branches.
            ChargeSet::Mixed(list) => list.iter().try_fold(AnyonCharge::trivial(), |acc, c| {
                acc.fuse_in(&self.theory, c)
            })?,
        };
        self.syndrome_cache
            .borrow_mut()
            .insert((op, region), charge.clone());
        Ok(charge)
    }

    /// `Cons(H)` for the Hamiltonian defined by item `h`.
    pub fn conserved(&self, h: ItemId) -> Arc<ConservedSet> {
        if let Some(hit) = self.conserved_cache.borrow().get(&h) {
            return Arc::clone(hit);
        }
        let set = match &self.hir.items[h] {
            Item::Define(d) => conserved(self.hir, &self.hir.catalog, &self.theory, &d.name).0,
            _ => ConservedSet::default(),
        };
        let set = Arc::new(set);
        self.conserved_cache
            .borrow_mut()
            .insert(h, Arc::clone(&set));
        set
    }

    /// Diagnostics attributed to one item: those whose primary label lies inside it.
    pub fn check_item(&self, item: ItemId) -> Arc<[Diagnostic]> {
        if let Some(hit) = self.check_cache.borrow().get(&item) {
            return Arc::clone(hit);
        }
        let diags: Vec<Diagnostic> = match self.hir.spans.items.get(&item) {
            Some(span) => self
                .diagnostics
                .iter()
                .filter(|d| {
                    d.labels.iter().any(|l| {
                        l.primary
                            && l.span.file == span.file
                            && l.span.start >= span.start
                            && l.span.end <= span.end
                    })
                })
                .cloned()
                .collect(),
            None => Vec::new(),
        };
        let diags: Arc<[Diagnostic]> = diags.into();
        self.check_cache
            .borrow_mut()
            .insert(item, Arc::clone(&diags));
        diags
    }

    /// Whether an expression is an operator, as opposed to a scalar or series.
    pub fn is_operator(&self, e: ExprId) -> bool {
        self.hir.types.get_expr(e).is_some_and(|t| t.ty.is_op())
    }
}

// =============================================================================
// Cross-edit incremental query database (Salsa-style revisions + early cutoff)
// =============================================================================

/// Monotonically increasing database revision number.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Revision(pub u64);

/// Execution counters for [`IncrementalDb`], useful for diagnostics and testing early cutoff.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QueryStats {
    pub item_runs: u64,
    pub item_hits: u64,
    /// Steps of a model family taken, and taken from the previous revision.
    pub model_runs: u64,
    pub model_hits: u64,
    pub parse_runs: u64,
    pub elaborate_runs: u64,
    pub early_cutoffs: u64,
    pub cache_hits: u64,
}

#[derive(Debug, Clone)]
struct InputEntry {
    text: Arc<str>,
    changed_at: Revision,
}

#[derive(Debug, Clone)]
struct MemoEntry<T> {
    value: T,
    /// Structural fingerprint used for early-cutoff comparison across revisions.
    fingerprint: u64,
    /// Fingerprint of the significant tokens *with their byte offsets*.
    layout_fingerprint: u64,
    verified_at: Revision,
    /// Last revision at which the value changed structurally (ignoring source positions).
    changed_at: Revision,
    /// Last revision at which the value changed at all, spans included.
    layout_changed_at: Revision,
}

/// Per-item memo table of the incremental database.
type ItemMemo<T> = RefCell<FxHashMap<(weyl_syntax::FileId, ItemId), MemoEntry<T>>>;

/// Cross-edit incremental query database (A.4 / A.6).
///
/// Tracks per-file input revisions, memoizes `parse`, `elaborate`, `syndrome`, `conserved`,
/// and `check_item` queries, and performs Salsa-style **early cutoff** on two axes:
///
/// - *structure* (`changed_at`): the significant-token stream. An edit to comments or
///   formatting leaves it unchanged, so span-free queries (`syndrome`, `conserved`) are
///   reused without recomputation.
/// - *layout* (`layout_changed_at`): the same tokens with their byte offsets. Elaboration
///   and `check_item` carry source spans, so they are recomputed whenever a significant token
///   moves; an edit that only touches text after the last significant token (or whitespace
///   that shifts nothing) reuses them as well. Cached diagnostics never point at stale spans.
///   A program written with constructions elaborates to its expansion, which keeps the
///   comments of the source, so its elaboration is reused only while the text is unchanged.
pub struct IncrementalDb {
    items: RefCell<FxHashMap<weyl_syntax::FileId, crate::elaborate::incremental::ItemGraph>>,
    revision: Revision,
    inputs: FxHashMap<weyl_syntax::FileId, InputEntry>,
    parse_memo: RefCell<FxHashMap<weyl_syntax::FileId, MemoEntry<Arc<weyl_syntax::Parse>>>>,
    elab_memo:
        RefCell<FxHashMap<weyl_syntax::FileId, MemoEntry<Arc<crate::elaborate::ElaborateResult>>>>,
    syndrome_memo:
        RefCell<FxHashMap<(weyl_syntax::FileId, OpTyId, RegionClassId), MemoEntry<AnyonCharge>>>,
    conserved_memo: ItemMemo<Arc<ConservedSet>>,
    check_memo: ItemMemo<Arc<[Diagnostic]>>,
    proofs: ProofEnv,
    stats: RefCell<QueryStats>,
}

/// The host elaboration consults, and the revision of what the host answers from (the
/// proof library behind `scaling_limit … by theorem`). That can change while every
/// source file stays the same, so it is an input of its own.
struct ProofEnv {
    host: crate::Host,
    revision: String,
    changed_at: Revision,
}

impl Default for IncrementalDb {
    fn default() -> Self {
        Self::new()
    }
}

impl IncrementalDb {
    pub fn new() -> Self {
        Self {
            revision: Revision(1),
            items: Default::default(),
            inputs: FxHashMap::default(),
            parse_memo: RefCell::default(),
            elab_memo: RefCell::default(),
            syndrome_memo: RefCell::default(),
            conserved_memo: RefCell::default(),
            check_memo: RefCell::default(),
            proofs: ProofEnv {
                host: crate::Host::default(),
                revision: String::new(),
                changed_at: Revision(0),
            },
            stats: RefCell::default(),
        }
    }

    /// Install the host and the revision of what it answers from. Elaborations made
    /// under another revision are recomputed.
    ///
    /// Returns `true` if the revision changed and bumped the database revision.
    pub fn set_host(&mut self, host: crate::Host, revision: impl Into<String>) -> bool {
        let revision = revision.into();
        let first = self.proofs.changed_at == Revision(0);
        self.proofs.host = host;
        if !first && self.proofs.revision == revision {
            return false;
        }
        self.revision = Revision(self.revision.0 + 1);
        self.proofs.revision = revision;
        self.proofs.changed_at = self.revision;
        true
    }

    pub fn revision(&self) -> Revision {
        self.revision
    }

    pub fn stats(&self) -> QueryStats {
        self.stats.borrow().clone()
    }

    /// Update (or insert) the source text of `file`.
    ///
    /// Returns `true` if the text actually changed and bumped the database revision.
    pub fn set_source(&mut self, file: weyl_syntax::FileId, text: impl Into<Arc<str>>) -> bool {
        let text: Arc<str> = text.into();
        if let Some(prev) = self.inputs.get(&file)
            && prev.text == text
        {
            return false;
        }
        self.revision = Revision(self.revision.0 + 1);
        self.inputs.insert(
            file,
            InputEntry {
                text,
                changed_at: self.revision,
            },
        );
        true
    }

    /// Incremental parse query with significant-token early cutoff.
    pub fn parse_file(&self, file: weyl_syntax::FileId) -> Arc<weyl_syntax::Parse> {
        let rev = self.revision;
        let input = self
            .inputs
            .get(&file)
            .expect("IncrementalDb::parse_file called for unregistered FileId");

        if let Some(entry) = self.parse_memo.borrow_mut().get_mut(&file) {
            if entry.verified_at == rev {
                self.stats.borrow_mut().cache_hits += 1;
                return Arc::clone(&entry.value);
            }
            if input.changed_at <= entry.verified_at {
                entry.verified_at = rev;
                self.stats.borrow_mut().cache_hits += 1;
                return Arc::clone(&entry.value);
            }
        }

        self.stats.borrow_mut().parse_runs += 1;
        let parsed = Arc::new(weyl_syntax::parse(&input.text, file));
        let (fp, layout_fp) = parse_fingerprint(&parsed);

        let mut memo = self.parse_memo.borrow_mut();
        if let Some(prev) = memo.get_mut(&file)
            && prev.fingerprint == fp
        {
            // Early cutoff: significant token stream and syntax diagnostics are unchanged.
            prev.value = Arc::clone(&parsed);
            prev.verified_at = rev;
            if prev.layout_fingerprint != layout_fp {
                prev.layout_fingerprint = layout_fp;
                prev.layout_changed_at = rev;
            }
            self.stats.borrow_mut().early_cutoffs += 1;
            return parsed;
        }
        memo.insert(
            file,
            MemoEntry {
                value: Arc::clone(&parsed),
                fingerprint: fp,
                layout_fingerprint: layout_fp,
                verified_at: rev,
                changed_at: rev,
                layout_changed_at: rev,
            },
        );
        parsed
    }

    /// `(structure, layout)` revisions at which the parse of `file` last changed.
    fn parse_changed_at(&self, file: weyl_syntax::FileId) -> (Revision, Revision) {
        let _ = self.parse_file(file);
        self.parse_memo
            .borrow()
            .get(&file)
            .map(|e| (e.changed_at, e.layout_changed_at))
            .unwrap_or((self.revision, self.revision))
    }

    /// Incremental elaboration query.
    ///
    /// Elaboration is a function of the significant-token stream, and its result carries
    /// spans; it is reused only while no significant token has moved. When the tokens moved but
    /// did not change, it is re-run for fresh spans, yet keeps its structural `changed_at`, so
    /// span-free downstream queries still hit their memos.
    pub fn elaborate_file(
        &self,
        file: weyl_syntax::FileId,
    ) -> Arc<crate::elaborate::ElaborateResult> {
        let rev = self.revision;
        let (dep_changed, dep_layout) = self.parse_changed_at(file);
        let (dep_changed, dep_layout) = (
            dep_changed.max(self.proofs.changed_at),
            dep_layout.max(self.proofs.changed_at),
        );

        let text_changed = self.inputs.get(&file).map_or(rev, |input| input.changed_at);
        let mut structural_since = None;
        if let Some(entry) = self.elab_memo.borrow_mut().get_mut(&file) {
            if entry.verified_at == rev {
                self.stats.borrow_mut().cache_hits += 1;
                return Arc::clone(&entry.value);
            }
            let verbatim = entry.value.module.expanded_source.is_some();
            if dep_layout <= entry.verified_at && (!verbatim || text_changed <= entry.verified_at) {
                entry.verified_at = rev;
                self.stats.borrow_mut().cache_hits += 1;
                return Arc::clone(&entry.value);
            }
            if dep_changed <= entry.verified_at {
                structural_since = Some(entry.changed_at);
            }
        }

        let parsed = self.parse_file(file);
        self.stats.borrow_mut().elaborate_runs += 1;
        let mut items = self.items.borrow_mut();
        let graph = items.entry(file).or_default();
        if self.proofs.changed_at > graph.revision {
            *graph = Default::default();
        }
        graph.revision = rev;
        graph.hits = 0;
        graph.runs = 0;
        graph.prepared = false;
        let elab = Arc::new(crate::elaborate::elaborate_incremental(
            &parsed.syntax(),
            file,
            self.proofs.host,
            Some(graph),
        ));
        self.stats.borrow_mut().item_runs += graph.runs;
        self.stats.borrow_mut().item_hits += graph.hits;
        self.stats.borrow_mut().model_runs += graph.models.ran.len() as u64;
        self.stats.borrow_mut().model_hits += graph.models.hits;
        if !graph.prepared {
            *graph = Default::default();
        }
        if let Some(prev) = graph.previous.as_ref() {
            let a = &prev.module.catalog;
            let b = &elab.module.catalog;
            if a.families != b.families
                || a.region_rep_y != b.region_rep_y
                || a.ref_height_w != b.ref_height_w
            {
                graph.catalog_revision = rev;
            }
            self.syndrome_memo.borrow_mut().retain(|(f, op, _), entry| {
                *f != file
                    || (entry.verified_at >= graph.catalog_revision
                        && (op.0 as usize) < elab.module.interner.len()
                        && prev.module.interner.get_op(*op).reps.pauli
                            == elab.module.interner.get_op(*op).reps.pauli)
            });
            for (&(f, id), memo) in self.check_memo.borrow().iter() {
                if f == file
                    && elab.module.items.get(id).is_some()
                    && (!memo.value.is_empty() || !elab.diagnostics.is_empty())
                {
                    let now = TypeDb::new(&elab.module, &elab.diagnostics).check_item(id);
                    if memo.value != now {
                        graph.layout.insert(id, rev);
                    }
                }
            }
        }
        if elab.has_transient_host_result {
            *graph = Default::default();
            self.check_memo.borrow_mut().retain(|(f, _), _| *f != file);
            self.syndrome_memo
                .borrow_mut()
                .retain(|(f, _, _), _| *f != file);
            self.elab_memo.borrow_mut().remove(&file);
            return elab;
        }
        graph.previous = Some(elab.clone());
        let mut memo = self.elab_memo.borrow_mut();
        memo.insert(
            file,
            MemoEntry {
                value: Arc::clone(&elab),
                fingerprint: 0,
                layout_fingerprint: 0,
                verified_at: rev,
                changed_at: structural_since.unwrap_or(rev),
                layout_changed_at: rev,
            },
        );
        elab
    }

    /// `(structure, layout)` revisions at which the elaboration of `file` last changed.
    /// A transient elaboration must also bypass the dependent query memos.
    fn elab_changed_at(
        &self,
        file: weyl_syntax::FileId,
    ) -> Result<(Revision, Revision), Arc<crate::ElaborateResult>> {
        let elab = self.elaborate_file(file);
        self.elab_memo
            .borrow()
            .get(&file)
            .map(|e| (e.changed_at, e.layout_changed_at))
            .ok_or(elab)
    }

    /// Incremental `type_of` query.
    pub fn type_of(&self, file: weyl_syntax::FileId, e: ExprId) -> Result<Typed, Diagnostic> {
        let elab = self.elaborate_file(file);
        TypeDb::new(&elab.module, &elab.diagnostics).type_of(e)
    }

    /// Incremental `syndrome` query, memoized across revisions.
    pub fn syndrome(
        &self,
        file: weyl_syntax::FileId,
        op: OpTyId,
        region: RegionClassId,
    ) -> Result<AnyonCharge, SyndromeError> {
        let rev = self.revision;
        // Charges carry no spans: only a structural change invalidates them.
        let (changed, _) = match self.elab_changed_at(file) {
            Ok(revisions) => revisions,
            Err(elab) => return TypeDb::new(&elab.module, &elab.diagnostics).syndrome(op, region),
        };
        let dep_changed = self
            .items
            .borrow()
            .get(&file)
            .filter(|g| g.revision != Revision(0))
            .map_or(changed, |g| g.catalog_revision);
        let key = (file, op, region);

        if let Some(entry) = self.syndrome_memo.borrow_mut().get_mut(&key)
            && dep_changed <= entry.verified_at
        {
            entry.verified_at = rev;
            self.stats.borrow_mut().cache_hits += 1;
            return Ok(entry.value.clone());
        }

        let elab = self.elaborate_file(file);
        let charge = TypeDb::new(&elab.module, &elab.diagnostics).syndrome(op, region)?;
        self.syndrome_memo.borrow_mut().insert(
            key,
            MemoEntry {
                value: charge.clone(),
                fingerprint: 0,
                layout_fingerprint: 0,
                verified_at: rev,
                changed_at: rev,
                layout_changed_at: rev,
            },
        );
        Ok(charge)
    }

    /// Incremental `conserved` query, memoized across revisions.
    pub fn conserved(&self, file: weyl_syntax::FileId, h: ItemId) -> Arc<ConservedSet> {
        let rev = self.revision;
        // `Cons(H)` carries no spans: only a structural change invalidates it.
        let (changed, _) = match self.elab_changed_at(file) {
            Ok(revisions) => revisions,
            Err(elab) => return TypeDb::new(&elab.module, &elab.diagnostics).conserved(h),
        };
        let dep_changed = self
            .items
            .borrow()
            .get(&file)
            .and_then(|g| g.changed.get(&h).map(|r| (*r).max(g.catalog_revision)))
            .unwrap_or(changed);
        let key = (file, h);

        if let Some(entry) = self.conserved_memo.borrow_mut().get_mut(&key)
            && dep_changed <= entry.verified_at
        {
            entry.verified_at = rev;
            self.stats.borrow_mut().cache_hits += 1;
            return Arc::clone(&entry.value);
        }

        let elab = self.elaborate_file(file);
        let set = TypeDb::new(&elab.module, &elab.diagnostics).conserved(h);
        self.conserved_memo.borrow_mut().insert(
            key,
            MemoEntry {
                value: Arc::clone(&set),
                fingerprint: 0,
                layout_fingerprint: 0,
                verified_at: rev,
                changed_at: rev,
                layout_changed_at: rev,
            },
        );
        set
    }

    /// Incremental `check_item` query, memoized across revisions.
    pub fn check_item(&self, file: weyl_syntax::FileId, item: ItemId) -> Arc<[Diagnostic]> {
        let rev = self.revision;
        // Diagnostics carry spans: any layout change invalidates them.
        let (_, changed) = match self.elab_changed_at(file) {
            Ok(revisions) => revisions,
            Err(elab) => return TypeDb::new(&elab.module, &elab.diagnostics).check_item(item),
        };
        let dep_changed = self
            .items
            .borrow()
            .get(&file)
            .and_then(|g| g.layout.get(&item))
            .copied()
            .unwrap_or(changed);
        let key = (file, item);

        if let Some(entry) = self.check_memo.borrow_mut().get_mut(&key)
            && dep_changed <= entry.verified_at
        {
            entry.verified_at = rev;
            self.stats.borrow_mut().cache_hits += 1;
            return Arc::clone(&entry.value);
        }

        let elab = self.elaborate_file(file);
        let diags = TypeDb::new(&elab.module, &elab.diagnostics).check_item(item);
        self.check_memo.borrow_mut().insert(
            key,
            MemoEntry {
                value: Arc::clone(&diags),
                fingerprint: 0,
                layout_fingerprint: 0,
                verified_at: rev,
                changed_at: rev,
                layout_changed_at: rev,
            },
        );
        diags
    }
}

/// Fingerprints of a parsed file for [`IncrementalDb`]: `(structure, layout)`.
///
/// The structural one hashes the CST shape, significant tokens and line breaks but ignores
/// whitespace, comments and repeated blank lines, so formatting/comment edits trigger early
/// cutoff; the layout one also hashes each significant token's offset and the
/// syntax diagnostics' spans, so it changes exactly when a span-carrying result would.
fn parse_fingerprint(parsed: &weyl_syntax::Parse) -> (u64, u64) {
    use std::hash::{Hash, Hasher};
    use weyl_syntax::cst::SyntaxElement;
    use weyl_syntax::token::TokenKind;
    enum Visit {
        Enter(SyntaxElement),
        Exit,
    }
    let mut h = rustc_hash::FxHasher::default();
    let mut layout = rustc_hash::FxHasher::default();
    // Pre-order walk hashing every node kind (with its end), every significant token,
    // and line breaks (a run of blank lines counts once): statement boundaries depend on
    // newlines and the CST shape, so neither may be invisible to early cutoff. The layout
    // takes the range of every node below the root too, since a statement's span runs
    // through the comment that ends it.
    // Line breaks before the first significant token separate nothing.
    let mut last_newline = false;
    let mut seen_token = false;
    let mut stack = vec![Visit::Enter(SyntaxElement::Node(parsed.syntax()))];
    while let Some(visit) = stack.pop() {
        match visit {
            Visit::Exit => 0xFFu8.hash(&mut h),
            Visit::Enter(SyntaxElement::Node(node)) => {
                1u8.hash(&mut h);
                node.kind().hash(&mut h);
                if node.kind() != weyl_syntax::SyntaxKind::SourceFile {
                    node.text_range().hash(&mut layout);
                }
                stack.push(Visit::Exit);
                stack.extend(
                    node.children_with_tokens()
                        .into_iter()
                        .rev()
                        .map(Visit::Enter),
                );
            }
            Visit::Enter(SyntaxElement::Token(tok)) => {
                if tok.kind() == TokenKind::Newline {
                    if seen_token && !last_newline {
                        2u8.hash(&mut h);
                        last_newline = true;
                    }
                } else if !tok.kind().is_trivia() {
                    3u8.hash(&mut h);
                    tok.kind().hash(&mut h);
                    tok.text().hash(&mut h);
                    tok.text_range().hash(&mut layout);
                    last_newline = false;
                    seen_token = true;
                }
            }
        }
    }
    parsed.diagnostics.len().hash(&mut h);
    for d in &parsed.diagnostics {
        d.code.hash(&mut h);
        d.message.hash(&mut h);
        format!("{:?}", d.labels).hash(&mut layout);
    }
    let structure = h.finish();
    structure.hash(&mut layout);
    (structure, layout.finish())
}

#[cfg(test)]
mod tests {
    use weyl_syntax::{FileId, parse};

    use super::{parse_fingerprint, try_poly_pow};
    use crate::sir::ParamPoly;
    use weyl_num::Rational;

    fn structure(src: &str) -> u64 {
        parse_fingerprint(&parse(src, FileId(0))).0
    }

    #[test]
    fn line_breaks_are_part_of_the_structural_fingerprint() {
        let two = "define A ≔ x\ndefine B ≔ y\n";
        assert_eq!(
            structure(two),
            structure("define A ≔ x\n\n\ndefine B ≔ y\n")
        );
        assert_eq!(
            structure(two),
            structure("define A ≔ x   -- note\ndefine B ≔ y\n")
        );
        assert_ne!(structure(two), structure("define A ≔ x define B ≔ y\n"));
        assert_eq!(
            structure(two),
            structure("-- a note\n\ndefine A ≔ x\ndefine B ≔ y\n")
        );
    }

    #[test]
    fn huge_powers_are_refused_rather_than_expanded() {
        let x_plus_one = weyl_sir::poly_normalize(vec![
            (
                std::collections::BTreeMap::from([("x".into(), 1)]),
                Rational::one(),
            ),
            (std::collections::BTreeMap::new(), Rational::one()),
        ]);
        let cube = try_poly_pow(x_plus_one.clone(), 3).expect("a small power expands");
        assert_eq!(cube.terms.len(), 4);
        assert!(try_poly_pow(x_plus_one, u64::MAX).is_none());
        // Nested small powers: each level is within the exponent limit, the value is not.
        let two = ParamPoly::constant(Rational::from_i64(2));
        let level = try_poly_pow(two, 4096).expect("2^4096 fits");
        assert!(try_poly_pow(level, 4096).is_none());
        // A unit monomial stays one term, but its exponent still overflows.
        assert!(try_poly_pow(ParamPoly::linear("x", Rational::one()), u64::MAX).is_none());
        assert_eq!(
            try_poly_pow(ParamPoly::constant(-Rational::one()), u64::MAX),
            Some(ParamPoly::constant(-Rational::one()))
        );
    }

    fn module(src: &str) -> crate::HirModule {
        crate::elaborate(&parse(src, FileId(0)).syntax(), FileId(0)).module
    }

    #[test]
    fn shared_definitions_are_substituted_once() {
        // `a_k ≔ a_{k-1} + a_{k-1}` doubles at every step: expanded per reference it
        // would take `2³⁰` steps; substituted once per definition it is immediate.
        let mut src = String::from("define a0 ≔ x\n");
        for k in 1..=30 {
            src.push_str(&format!("define a{k} ≔ a{} + a{}\n", k - 1, k - 1));
        }
        let poly = super::define_poly(&module(&src), "a30").expect("a polynomial");
        let mut two_30 = Rational::one();
        for _ in 0..30 {
            two_30 = two_30 * Rational::from_i64(2);
        }
        assert_eq!(poly, ParamPoly::linear("x", two_30));
    }

    #[test]
    fn written_quotients_and_sums_stay_within_the_coefficient_bound() {
        // Each `/ 2^4096` adds 4096 bits to the denominator: the fourth passes the bound.
        let mut src = String::from("define q0 ≔ x\n");
        for k in 1..=5 {
            src.push_str(&format!("define q{k} ≔ q{} / 2^4096\n", k - 1));
        }
        let hir = module(&src);
        assert!(super::define_poly(&hir, "q3").is_some());
        assert!(super::define_poly(&hir, "q4").is_none());
        // A sum keeps the bound too: each term is `2^16383`, within it; their sum is not.
        let hir = module("define s ≔ (2^4095)^4 * 8 + (2^4095)^4 * 8\n");
        assert!(super::define_poly(&hir, "s").is_none());
    }
}

#[test]
fn incremental_transitive_definition_edit() {
    let mut db = IncrementalDb::new();
    let file = weyl_syntax::FileId(0);
    let source = "model graph\ngiven Λ : square lattice on a cylinder (circumference L, height W)\ngiven σ : qubit on edges(Λ)\ndefine A ≔ σˣ_{d_i}\ndefine B ≔ A + A\ndefine C ≔ σᶻ_{d_i}\ndefine D ≔ C + C\n";
    db.set_source(file, source);
    let before = db.elaborate_file(file);
    let id = before.module.symbols.get("D").unwrap().item;
    let memo = db.conserved(file, id);
    let stats = db.stats();
    let edit = source.replace("σˣ_{d_i}", "σᶻ_{d_i} + σˣ_{d_i}");
    db.set_source(file, edit.clone());
    let after = db.elaborate_file(file);
    let batch = crate::elaborate(&weyl_syntax::parse(&edit, file).syntax(), file);
    assert_eq!(after.diagnostics, batch.diagnostics);
    assert_eq!(format!("{:?}", after.module), format!("{:?}", batch.module));
    assert_eq!(db.stats().item_runs - stats.item_runs, 2);
    assert!(Arc::ptr_eq(&memo, &db.conserved(file, id)));
}

#[cfg(test)]
fn reached(db: &IncrementalDb, file: weyl_syntax::FileId) -> Vec<SmolStr> {
    let elab = db.elaborate_file(file);
    let items = db.items.borrow();
    let graph = &items[&file];
    let mut names: Vec<SmolStr> = elab
        .module
        .items
        .iter()
        .filter(|(id, _)| graph.changed.get(id) == Some(&db.revision))
        .map(|(id, item)| match item {
            Item::Define(d) => d.name.clone(),
            Item::Claim(_) => SmolStr::new(format!("claim {}", elab.module.spans.items[&id].start)),
            other => SmolStr::new(other.noun()),
        })
        .collect();
    names.sort();
    names
}

#[test]
fn incremental_claim_edit_reruns_no_definition() {
    let mut db = IncrementalDb::new();
    let file = weyl_syntax::FileId(0);
    let source = "model graph\ngiven Λ : square lattice on a cylinder (circumference L, height W)\ngiven σ : qubit on edges(Λ)\ndefine A ≔ σˣ_{d_i}\ndefine B ≔ A + A\nclaim B : Hermitian\n";
    db.set_source(file, source);
    let before = db.elaborate_file(file);
    let id = before.module.symbols.get("B").unwrap().item;
    let memo = db.conserved(file, id);
    let stats = db.stats();
    let edit = source.replace("claim B : Hermitian", "claim A : Hermitian");
    db.set_source(file, edit.clone());
    let after = db.elaborate_file(file);
    let batch = crate::elaborate(&weyl_syntax::parse(&edit, file).syntax(), file);
    assert_eq!(after.diagnostics, batch.diagnostics);
    assert_eq!(format!("{:?}", after.module), format!("{:?}", batch.module));
    assert_eq!(db.stats().item_runs - stats.item_runs, 0);
    assert_eq!(reached(&db, file).len(), 1);
    assert!(Arc::ptr_eq(&memo, &db.conserved(file, id)));
}

#[test]
fn incremental_model_family_edit_reaches_its_dependents_only() {
    let mut db = IncrementalDb::new();
    let file = weyl_syntax::FileId(0);
    let source = include_str!("../../../../examples/string_net_peps_mpo.weyl");
    db.set_source(file, source);
    let before = db.elaborate_file(file);
    assert!(matches!(
        before.module.family,
        crate::ModelFamily::Tensor(_)
    ));
    let id = before.module.symbols.get("A_g").unwrap().item;
    let memo = db.conserved(file, id);
    let edit = source.replace("define K ≔ {0}", "define K ≔ {0,1}");
    db.set_source(file, edit.clone());
    let after = db.elaborate_file(file);
    let batch = crate::elaborate(&weyl_syntax::parse(&edit, file).syntax(), file);
    assert_eq!(after.diagnostics, batch.diagnostics);
    assert_eq!(format!("{:?}", after.module), format!("{:?}", batch.module));
    let hit = reached(&db, file);
    assert_eq!(hit.len(), 3, "{hit:?}");
    assert!(hit.contains(&SmolStr::new("K")), "{hit:?}");
    assert!(Arc::ptr_eq(&memo, &db.conserved(file, id)));

    let source = include_str!("../../../../examples/double_semion_czx.weyl");
    db.set_source(file, source);
    let before = db.elaborate_file(file);
    assert!(matches!(
        before.module.family,
        crate::ModelFamily::Cohomology(_)
    ));
    let edit = source.replace("claim ω ~ ω", "claim ω ~ 0");
    db.set_source(file, edit.clone());
    let after = db.elaborate_file(file);
    let batch = crate::elaborate(&weyl_syntax::parse(&edit, file).syntax(), file);
    assert_eq!(after.diagnostics, batch.diagnostics);
    assert_eq!(format!("{:?}", after.module), format!("{:?}", batch.module));
    let hit = reached(&db, file);
    assert_eq!(hit.len(), 1, "{hit:?}");
}

#[cfg(test)]
fn model_steps_after(
    db: &mut IncrementalDb,
    source: &str,
    edit: &str,
) -> (Vec<weyl_models::steps::StepKey>, u64, Vec<Diagnostic>) {
    let file = weyl_syntax::FileId(0);
    db.set_source(file, source);
    db.elaborate_file(file);
    db.set_source(file, edit);
    let after = db.elaborate_file(file);
    let batch = crate::elaborate(&weyl_syntax::parse(edit, file).syntax(), file);
    assert_eq!(after.diagnostics, batch.diagnostics, "{edit}");
    let (module, expected) = (format!("{:?}", after.module), format!("{:?}", batch.module));
    let split = module
        .char_indices()
        .zip(expected.chars())
        .find(|((_, a), b)| a != b)
        .map_or(module.len().min(expected.len()), |((at, _), _)| at);
    let from = module.floor_char_boundary(split.saturating_sub(300));
    assert!(
        module == expected,
        "{edit}\nincremental …{}\nbatch …{}",
        &module[from..module.floor_char_boundary(split + 300)],
        &expected[expected.floor_char_boundary(from)..expected.floor_char_boundary(split + 300)],
    );
    let items = db.items.borrow();
    let steps = &items[&file].models;
    (steps.ran.clone(), steps.hits, after.diagnostics.clone())
}

#[cfg(test)]
fn model_step_names(ran: &[weyl_models::steps::StepKey], model: &str) -> Vec<bool> {
    ran.iter()
        .filter(|(m, _, _)| *m == model)
        .map(|(_, item, _)| item.is_some())
        .collect()
}

#[test]
fn incremental_claim_edit_retakes_only_the_claims_step() {
    let mut db = IncrementalDb::new();
    let source = include_str!("../../../../examples/fibonacci_string_net.weyl");
    let edit = source.replace("dim ground space of H = 4", "dim ground space of H = 5");
    let (ran, hits, _) = model_steps_after(&mut db, source, &edit);
    assert_eq!(model_step_names(&ran, "string-net"), [true], "{ran:?}");
    assert!(hits >= 3, "{ran:?} {hits}");

    let source = include_str!("../../../../examples/double_semion_czx.weyl");
    let edit = source.replace("claim ω ~ ω", "claim ω ~ 0");
    let (ran, _, _) = model_steps_after(&mut db, source, &edit);
    assert_eq!(model_step_names(&ran, "cohomology"), [true], "{ran:?}");

    let source = include_str!("../../../../examples/quantum_double_boundary.weyl");
    let edit = source.replace(
        "claim  A_v, B_p, A_v^K, T_l^K : projector",
        "claim  A_v, B_p, A_v^K, T_l^K : unitary  ",
    );
    let (ran, hits, _) = model_steps_after(&mut db, source, &edit);
    let gauge = model_step_names(&ran, "gauge");
    assert!(
        !gauge.is_empty() && gauge.iter().all(|claim| *claim),
        "{ran:?}"
    );
    assert!(hits > 1, "{ran:?} {hits}");

    let source = include_str!("../../../../examples/string_net_peps_mpo.weyl");
    let edit = source.replace("claim A_g : G-injective", "claim A_g : G-injectivf");
    let (ran, _, _) = model_steps_after(&mut db, source, &edit);
    assert_eq!(model_step_names(&ran, "tensor"), [true], "{ran:?}");
}

#[test]
fn incremental_definition_edit_retakes_the_declarations_and_its_claims() {
    let mut db = IncrementalDb::new();
    let source = include_str!("../../../../examples/quantum_double_boundary.weyl");
    let edit = source.replace("define T^h  ≔ |h⟩⟨h|", "define T^h  ≔ |h⟩⟨h⁻¹|");
    let (ran, hits, _) = model_steps_after(&mut db, source, &edit);
    let gauge = model_step_names(&ran, "gauge");
    assert_eq!(gauge.first(), Some(&false), "{ran:?}");
    let file = weyl_syntax::FileId(0);
    let elab = db.elaborate_file(file);
    let start = edit.find("claim  A_v^g").unwrap() as u32;
    let unitary = elab
        .module
        .spans
        .items
        .iter()
        .find(|(_, span)| span.start == start)
        .map(|(id, _)| *id);
    assert!(unitary.is_some());
    assert!(!ran.iter().any(|(_, item, _)| *item == unitary), "{ran:?}");
    assert!(hits > 0, "{ran:?}");
}

#[test]
fn incremental_edit_of_what_a_claim_reads_without_naming_it_retakes_the_claim() {
    let mut db = IncrementalDb::new();
    let source = include_str!("../../../../examples/quantum_double_boundary.weyl");
    let edit = source.replace("A_v^K − Σ_{l ∈ ∂Λ} T_l^K", "A_v^K + Σ_{l ∈ ∂Λ} T_l^K");
    let (ran, _, diagnostics) = model_steps_after(&mut db, source, &edit);
    assert!(!diagnostics.is_empty(), "{ran:?}");
    assert!(model_step_names(&ran, "gauge").len() > 1, "{ran:?}");

    let source = include_str!("../../../../examples/double_semion_czx.weyl");
    let edit = source.replace("define H_spt ≔ SPT(ℤ₂, ω)", "define H_spt ≔ {1}");
    let (_, _, diagnostics) = model_steps_after(&mut db, source, &edit);
    assert!(!diagnostics.is_empty());

    let source = include_str!("../../../../examples/string_net_peps_mpo.weyl");
    let edit = source.replace("define A, O ≔", "define A, P ≔");
    let (_, _, diagnostics) = model_steps_after(&mut db, source, &edit);
    assert!(!diagnostics.is_empty());
}

#[test]
fn incremental_model_elaboration_agrees_with_batch_after_any_statement_edit() {
    let examples = [
        include_str!("../../../../examples/fibonacci_string_net.weyl"),
        include_str!("../../../../examples/fibonacci_string_net_invalid.weyl"),
        include_str!("../../../../examples/double_semion_czx.weyl"),
        include_str!("../../../../examples/double_semion_invalid_boundary.weyl"),
        include_str!("../../../../examples/string_net_peps_mpo.weyl"),
        include_str!("../../../../examples/peps_pulling_through_invalid.weyl"),
        include_str!("../../../../examples/toric_gauge_combinators.weyl"),
    ]
    .map(String::from);
    let gauge = include_str!("../../../../examples/quantum_double_boundary.weyl")
        .replace("G = S₃, K ∈ subgroups(S₃)", "G = ℤ₂, K ∈ subgroups(ℤ₂)");
    let checked = crate::elaborate(
        &weyl_syntax::parse(&gauge, weyl_syntax::FileId(0)).syntax(),
        weyl_syntax::FileId(0),
    );
    let claims = &checked.module.gauge().unwrap().claims;
    assert!(!claims.is_empty() && claims.iter().all(|(_, r)| !r.verified.is_empty()));
    for source in examples.into_iter().chain([gauge]) {
        let mut db = IncrementalDb::new();
        let lines: Vec<&str> = source.lines().collect();
        let mut edits = Vec::new();
        for (at, line) in lines.iter().enumerate() {
            let with = |line: String| {
                let mut edited = lines.clone();
                edited[at] = &line;
                edited.join("\n") + "\n"
            };
            edits.push(with(String::new()));
            if let Some((i, digit)) = line.char_indices().find(|(_, c)| c.is_ascii_digit()) {
                let other = if digit == '1' { '2' } else { '1' };
                edits.push(with(format!("{}{other}{}", &line[..i], &line[i + 1..])));
                edits.push(with(format!("{}{digit}0{}", &line[..i], &line[i + 1..])));
            }
            if let Some(i) = line.rfind('−') {
                edits.push(with(format!(
                    "{}+{}",
                    &line[..i],
                    &line[i + '−'.len_utf8()..]
                )));
            }
            if let Some(head) = line.strip_prefix("define ")
                && let Some((names, _)) = head.split_once('≔')
            {
                edits.push(with(format!("define Z{head}")));
                for (i, _) in names.match_indices(", ") {
                    edits.push(with(format!("define {}, Z{}", &head[..i], &head[i + 2..])));
                }
                edits.push(with(format!("define {names}≔ {{1}}")));
            }
        }
        for edit in edits {
            model_steps_after(&mut db, &source, &edit);
        }
    }
}
