use crate::hir::ItemId;
use rustc_hash::FxHashMap;
use std::{any::Any, collections::BTreeSet, sync::Arc};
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
    pub fn begin(&mut self, dirty: &BTreeSet<ItemId>, moved: &BTreeSet<ItemId>) {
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
