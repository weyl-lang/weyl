//! Pass outputs with producer metadata kept out of serialized reports.
use super::{CriticalSlice, Estimate, NamedSeries};
use serde::Serialize;
use smol_str::SmolStr;
use std::{
    borrow::Borrow,
    collections::{BTreeMap, BTreeSet},
    ops::{Deref, DerefMut},
};
use weyl_hir::NodeId;
use weyl_num::Rational;
use weyl_oracle::Verdict;
use weyl_tir::TirKernel;

#[derive(Debug, Clone, Serialize)]
#[serde(transparent)]
pub struct Table<T> {
    items: Vec<T>,
    #[serde(skip)]
    owners: Vec<Option<NodeId>>,
}

impl<T: PartialEq> PartialEq for Table<T> {
    fn eq(&self, other: &Self) -> bool {
        self.items == other.items
    }
}
impl<T> Default for Table<T> {
    fn default() -> Self {
        Self {
            items: vec![],
            owners: vec![],
        }
    }
}
impl<T> Deref for Table<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.items
    }
}
impl<T> DerefMut for Table<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.items
    }
}
impl<'a, T> IntoIterator for &'a Table<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
impl<'a, T> IntoIterator for &'a mut Table<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl<T> Table<T> {
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    pub fn clear(&mut self) {
        self.items.clear();
        self.owners.clear();
    }
    pub fn as_slice(&self) -> &[T] {
        &self.items
    }
    pub fn push_owned(&mut self, owner: Option<NodeId>, value: T) {
        self.items.push(value);
        self.owners.push(owner);
    }
    fn extend_owned(&mut self, owner: Option<NodeId>, values: impl IntoIterator<Item = T>) {
        for value in values {
            self.push_owned(owner, value);
        }
    }
    pub fn retain_owned(&mut self, mut keep: impl FnMut(Option<NodeId>, &T) -> bool) {
        let mut index = 0;
        let mut kept = 0;
        self.items.retain(|item| {
            let owner = self.owners[index];
            index += 1;
            if !keep(owner, item) {
                return false;
            }
            self.owners[kept] = owner;
            kept += 1;
            true
        });
        self.owners.truncate(kept);
    }
    pub fn invalidate(&mut self, stale: &BTreeSet<NodeId>) {
        self.retain_owned(|owner, _| !owner.is_some_and(|id| stale.contains(&id)));
    }
    fn clone_owned_from(&mut self, previous: &Self, include: impl Fn(NodeId) -> bool)
    where
        T: Clone,
    {
        self.clear();
        for (&owner, value) in previous.owners.iter().zip(&previous.items) {
            if owner.is_some_and(&include) {
                self.push_owned(owner, value.clone());
            }
        }
    }
    pub(super) fn owned_by(&self, id: NodeId) -> impl Iterator<Item = &T> {
        self.owners
            .iter()
            .zip(&self.items)
            .filter_map(move |(owner, value)| (*owner == Some(id)).then_some(value))
    }
    pub(super) fn first_owned(&self, id: NodeId) -> &[T] {
        self.owners
            .iter()
            .position(|o| *o == Some(id))
            .map_or(&[], |i| &self.items[i..=i])
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(transparent)]
pub struct OwnedMap<K, T> {
    entries: BTreeMap<K, T>,
    #[serde(skip)]
    owners: BTreeMap<K, Option<NodeId>>,
}
impl<K, T> Default for OwnedMap<K, T> {
    fn default() -> Self {
        Self {
            entries: BTreeMap::new(),
            owners: BTreeMap::new(),
        }
    }
}
impl<K, T> Deref for OwnedMap<K, T> {
    type Target = BTreeMap<K, T>;
    fn deref(&self) -> &Self::Target {
        &self.entries
    }
}
impl<'a, K, T> IntoIterator for &'a OwnedMap<K, T> {
    type Item = (&'a K, &'a T);
    type IntoIter = std::collections::btree_map::Iter<'a, K, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter()
    }
}
impl<K: Ord + Clone, T> OwnedMap<K, T> {
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn insert_owned(&mut self, owner: Option<NodeId>, key: K, value: T) -> Option<T> {
        self.owners.insert(key.clone(), owner);
        self.entries.insert(key, value)
    }
    fn extend_owned(&mut self, owner: Option<NodeId>, values: impl IntoIterator<Item = (K, T)>) {
        for (key, value) in values {
            self.insert_owned(owner, key, value);
        }
    }
    pub fn remove<Q: Ord + ?Sized>(&mut self, key: &Q) -> Option<T>
    where
        K: Borrow<Q>,
    {
        self.owners.remove(key);
        self.entries.remove(key)
    }
    fn retain(&mut self, keep: impl Fn(&K, &T) -> bool) {
        self.entries.retain(|k, v| keep(k, v));
        self.owners.retain(|k, _| self.entries.contains_key(k));
    }
    pub fn invalidate(&mut self, stale: &BTreeSet<NodeId>) {
        self.owners.retain(|k, owner| {
            if owner.is_some_and(|id| stale.contains(&id)) {
                self.entries.remove(k);
                false
            } else {
                true
            }
        });
    }
    fn clone_owned_from(&mut self, previous: &Self, include: impl Fn(NodeId) -> bool)
    where
        T: Clone,
    {
        self.entries.clear();
        self.owners.clear();
        for (key, &owner) in &previous.owners {
            if owner.is_some_and(&include) {
                self.insert_owned(owner, key.clone(), previous[key].clone());
            }
        }
    }
}

#[derive(Debug, Default, Serialize)]
pub struct Artifacts {
    #[serde(skip)]
    pub tir_kernels: Table<TirKernel>,
    /// Every computed series under the name the program gave it.
    pub series: Table<NamedSeries>,
    #[serde(skip)]
    pub double_rings: OwnedMap<SmolStr, Vec<weyl_oracle::quantum_double::DoubleRingSubmission>>,
    /// Extrapolated numbers with their measured spread.
    pub estimates: Table<Estimate>,
    /// Stage B critical analyses at fixed `J` and small parameters, failed ones included.
    pub critical: Table<CriticalSlice>,
    pub verdicts: Table<(String, Verdict)>,
    /// Unified typed verification records across all oracles and proof backends.
    #[serde(skip_serializing_if = "Table::is_empty")]
    pub verifications: Table<weyl_types::verdict::VerificationRecord>,
    /// Effective Hamiltonians of the program's Schrieffer–Wolff expansions.
    pub effective: Table<weyl_hir::sir::SwEffective>,
    /// Projected SW models including their embedding and parameter domain.
    #[serde(skip_serializing_if = "OwnedMap::is_empty")]
    pub spin_manifolds: OwnedMap<SmolStr, weyl_series::spin_manifold::Manifold>,
    /// Exact spin-1 exchange coefficients indexed by the source expansion.
    #[serde(skip_serializing_if = "OwnedMap::is_empty")]
    pub spin_exchange: OwnedMap<SmolStr, crate::sw_exchange::Exchange>,
    /// The finite clusters behind each lattice expansion, which the SW oracles check.
    #[serde(skip)]
    pub sw_clusters:
        OwnedMap<SmolStr, Vec<(weyl_hir::FermiSwModel, weyl_hir::EffectiveHamiltonian)>>,
    /// Linked-cluster plan metadata emitted by `sw.expand` (kept out of `PassNode::params`).
    #[serde(skip)]
    pub sw_cluster_plans: OwnedMap<SmolStr, serde_json::Value>,
    /// One-particle metadata emitted by `sw.expand` (kept out of `PassNode::params`).
    #[serde(skip)]
    pub sw_one_particle: OwnedMap<SmolStr, serde_json::Value>,
    /// Anti-Hermitian SW generators `S` emitted by `sw.expand` for Lean algebraic certification.
    #[serde(skip)]
    pub sw_generators: OwnedMap<SmolStr, weyl_hir::sir::SwTermSeries>,
    /// Cluster-evaluation metadata emitted by `cluster.eval` (kept out of `PassNode::params`).
    #[serde(skip)]
    pub cluster_metadata: OwnedMap<SmolStr, serde_json::Value>,
    /// Achieved expansion orders keyed by expansion name (kept out of `PassNode::params`).
    #[serde(skip)]
    pub reached_orders: OwnedMap<SmolStr, u32>,
    /// Band-branch diagnostics emitted by `cluster.eval` (kept out of `PassNode::params`).
    #[serde(skip)]
    pub band_diagnostics: Table<String>,
    #[serde(skip_serializing_if = "OwnedMap::is_empty")]
    pub symbolic_observables: OwnedMap<String, weyl_hir::sir::Symbolic<weyl_canonical::SymRatFunc>>,
    pub observables: OwnedMap<String, Rational>,
    pub spectral_errors: Table<weyl_oracle::sw::SpectralError>,
    /// Every comparison of a prediction with a data set that was carried out.
    pub data_comparisons: Table<crate::data_compare::DataComparison>,
    pub inferences: Table<crate::data_compare::Inference>,
    pub model_comparisons: Table<crate::data_compare::ModelComparison>,
    #[serde(skip)]
    pub(crate) spin_waves: OwnedMap<String, crate::sw_observables::wave::Wave>,
    #[serde(skip)]
    pub mapping_errors: OwnedMap<String, weyl_types::Err>,

    /// Parameters before executors replace requested orders with reached orders.
    #[serde(skip)]
    pub(super) expansion_inputs: BTreeMap<NodeId, serde_json::Value>,
    #[serde(skip)]
    active_owner: Option<NodeId>,
}

impl Artifacts {
    /// Direct executor calls outside the scheduler publish with no owner.
    pub fn set_owner(&mut self, owner: Option<NodeId>) {
        self.active_owner = owner;
    }

    /// A fallback changes the plan, invalidating the snapshot for future reuse.
    pub fn invalidate(&mut self, stale: &BTreeSet<NodeId>) {
        let Self {
            tir_kernels,
            series,
            double_rings,
            estimates,
            critical,
            verdicts,
            verifications,
            effective,
            spin_manifolds,
            spin_exchange,
            sw_clusters,
            sw_cluster_plans,
            sw_one_particle,
            sw_generators,
            cluster_metadata,
            reached_orders,
            band_diagnostics,
            symbolic_observables,
            spin_waves,
            mapping_errors,
            observables,
            spectral_errors,
            data_comparisons,
            inferences,
            model_comparisons,
            expansion_inputs,
            active_owner: _,
        } = self;
        expansion_inputs.clear();
        tir_kernels.invalidate(stale);
        series.invalidate(stale);
        double_rings.invalidate(stale);
        estimates.invalidate(stale);
        critical.invalidate(stale);
        verdicts.invalidate(stale);
        verifications.invalidate(stale);
        effective.invalidate(stale);
        spin_manifolds.invalidate(stale);
        spin_exchange.invalidate(stale);
        sw_clusters.invalidate(stale);
        sw_cluster_plans.invalidate(stale);
        sw_one_particle.invalidate(stale);
        sw_generators.invalidate(stale);
        cluster_metadata.invalidate(stale);
        reached_orders.invalidate(stale);
        band_diagnostics.invalidate(stale);
        symbolic_observables.invalidate(stale);
        spin_waves.invalidate(stale);
        mapping_errors.invalidate(stale);
        observables.invalidate(stale);
        spectral_errors.invalidate(stale);
        data_comparisons.invalidate(stale);
        inferences.invalidate(stale);
        model_comparisons.invalidate(stale);
    }

    /// Copy only rows produced by the validated expansion nodes. Downstream
    /// passes will recompute their outputs and coefficient coverage.
    pub fn reuse_expansions_from(&mut self, previous: &Self) {
        let Self {
            tir_kernels,
            series,
            double_rings,
            estimates,
            critical,
            verdicts,
            verifications,
            effective,
            spin_manifolds,
            spin_exchange,
            sw_clusters,
            sw_cluster_plans,
            sw_one_particle,
            sw_generators,
            cluster_metadata,
            reached_orders,
            band_diagnostics,
            symbolic_observables,
            spin_waves,
            mapping_errors,
            observables,
            spectral_errors,
            data_comparisons,
            inferences,
            model_comparisons,
            expansion_inputs: _,
            active_owner: _,
        } = self;
        let expansion = |id| previous.expansion_inputs.contains_key(&id);
        tir_kernels.clone_owned_from(&previous.tir_kernels, expansion);
        series.clone_owned_from(&previous.series, expansion);
        double_rings.clone_owned_from(&previous.double_rings, expansion);
        estimates.clone_owned_from(&previous.estimates, expansion);
        critical.clone_owned_from(&previous.critical, expansion);
        verdicts.clone_owned_from(&previous.verdicts, expansion);
        verifications.clone_owned_from(&previous.verifications, expansion);
        effective.clone_owned_from(&previous.effective, expansion);
        spin_manifolds.clone_owned_from(&previous.spin_manifolds, expansion);
        spin_exchange.clone_owned_from(&previous.spin_exchange, expansion);
        sw_clusters.clone_owned_from(&previous.sw_clusters, expansion);
        sw_cluster_plans.clone_owned_from(&previous.sw_cluster_plans, expansion);
        sw_one_particle.clone_owned_from(&previous.sw_one_particle, expansion);
        sw_generators.clone_owned_from(&previous.sw_generators, expansion);
        cluster_metadata.clone_owned_from(&previous.cluster_metadata, expansion);
        reached_orders.clone_owned_from(&previous.reached_orders, expansion);
        band_diagnostics.clone_owned_from(&previous.band_diagnostics, expansion);
        symbolic_observables.clone_owned_from(&previous.symbolic_observables, expansion);
        spin_waves.clone_owned_from(&previous.spin_waves, expansion);
        mapping_errors.clone_owned_from(&previous.mapping_errors, expansion);
        observables.clone_owned_from(&previous.observables, expansion);
        spectral_errors.clone_owned_from(&previous.spectral_errors, expansion);
        data_comparisons.clone_owned_from(&previous.data_comparisons, expansion);
        inferences.clone_owned_from(&previous.inferences, expansion);
        model_comparisons.clone_owned_from(&previous.model_comparisons, expansion);
        for row in series {
            row.coefficient_coverage.clear();
        }
    }

    pub fn remove_operator(&mut self, name: &str) {
        self.effective.retain_owned(|_, e| e.name() != name);
        self.tir_kernels.retain_owned(
            |_, k| !matches!(k, TirKernel::OperatorSeries {operator,..} if operator.source == name),
        );
        self.sw_clusters.remove(name);
        self.sw_cluster_plans.remove(name);
        self.sw_one_particle.remove(name);
        self.sw_generators.remove(name);
        self.reached_orders.remove(name);
        self.spin_exchange.remove(name);
        self.spin_manifolds.retain(|_, m| m.source != name);
    }

    pub(crate) fn push_critical(&mut self, value: CriticalSlice) {
        self.critical.push_owned(self.active_owner, value);
    }
    pub(crate) fn push_data_comparison(&mut self, value: crate::data_compare::DataComparison) {
        self.data_comparisons.push_owned(self.active_owner, value);
    }
    pub(crate) fn push_effective(&mut self, value: weyl_hir::sir::SwEffective) {
        self.effective.push_owned(self.active_owner, value);
    }
    pub(crate) fn push_estimate(&mut self, value: Estimate) {
        self.estimates.push_owned(self.active_owner, value);
    }
    pub(crate) fn push_inference(&mut self, value: crate::data_compare::Inference) {
        self.inferences.push_owned(self.active_owner, value);
    }
    pub(crate) fn insert_mapping_error(&mut self, key: String, value: weyl_types::Err) {
        self.mapping_errors
            .insert_owned(self.active_owner, key, value);
    }
    pub(crate) fn push_model_comparison(&mut self, value: crate::data_compare::ModelComparison) {
        self.model_comparisons.push_owned(self.active_owner, value);
    }
    pub(crate) fn extend_observables(
        &mut self,
        values: impl IntoIterator<Item = (String, Rational)>,
    ) {
        self.observables.extend_owned(self.active_owner, values);
    }
    pub(super) fn insert_double_rings(
        &mut self,
        key: SmolStr,
        rings: Vec<weyl_oracle::quantum_double::DoubleRingSubmission>,
    ) {
        self.double_rings
            .insert_owned(self.active_owner, key, rings);
    }
    pub(crate) fn push_series(&mut self, value: NamedSeries) {
        self.series.push_owned(self.active_owner, value);
    }
    pub(crate) fn extend_spectral_errors(
        &mut self,
        values: impl IntoIterator<Item = weyl_oracle::sw::SpectralError>,
    ) {
        self.spectral_errors.extend_owned(self.active_owner, values);
    }
    pub(crate) fn insert_spin_exchange(
        &mut self,
        key: SmolStr,
        value: crate::sw_exchange::Exchange,
    ) {
        self.spin_exchange
            .insert_owned(self.active_owner, key, value);
    }
    pub(crate) fn extend_spin_manifolds(
        &mut self,
        values: impl IntoIterator<Item = (SmolStr, weyl_series::spin_manifold::Manifold)>,
    ) {
        self.spin_manifolds.extend_owned(self.active_owner, values);
    }
    pub(crate) fn extend_spin_waves(
        &mut self,
        values: impl IntoIterator<Item = (String, crate::sw_observables::wave::Wave)>,
    ) {
        self.spin_waves.extend_owned(self.active_owner, values);
    }
    pub(crate) fn insert_sw_clusters(
        &mut self,
        key: SmolStr,
        value: Vec<(weyl_hir::FermiSwModel, weyl_hir::EffectiveHamiltonian)>,
    ) {
        self.sw_clusters.insert_owned(self.active_owner, key, value);
    }
    pub(crate) fn insert_sw_cluster_plan(&mut self, key: SmolStr, value: serde_json::Value) {
        self.sw_cluster_plans
            .insert_owned(self.active_owner, key, value);
    }
    pub(crate) fn insert_sw_one_particle(&mut self, key: SmolStr, value: serde_json::Value) {
        self.sw_one_particle
            .insert_owned(self.active_owner, key, value);
    }
    pub(crate) fn insert_sw_generator(&mut self, key: SmolStr, value: weyl_hir::sir::SwTermSeries) {
        self.sw_generators
            .insert_owned(self.active_owner, key, value);
    }
    pub(crate) fn insert_cluster_metadata(&mut self, key: SmolStr, value: serde_json::Value) {
        self.cluster_metadata
            .insert_owned(self.active_owner, key, value);
    }
    pub(crate) fn insert_reached_order(&mut self, key: SmolStr, value: u32) {
        self.reached_orders
            .insert_owned(self.active_owner, key, value);
    }
    pub(crate) fn extend_band_diagnostics(&mut self, values: impl IntoIterator<Item = String>) {
        self.band_diagnostics
            .extend_owned(self.active_owner, values);
    }
    pub(crate) fn extend_symbolic_observables(
        &mut self,
        values: impl IntoIterator<Item = (String, weyl_hir::sir::Symbolic<weyl_canonical::SymRatFunc>)>,
    ) {
        self.symbolic_observables
            .extend_owned(self.active_owner, values);
    }
    pub(crate) fn extend_tir_kernels(&mut self, values: impl IntoIterator<Item = TirKernel>) {
        self.tir_kernels.extend_owned(self.active_owner, values);
    }
    pub(crate) fn push_tir_kernel(&mut self, value: TirKernel) {
        self.tir_kernels.push_owned(self.active_owner, value);
    }
    pub(crate) fn extend_verdicts(&mut self, values: impl IntoIterator<Item = (String, Verdict)>) {
        self.verdicts.extend_owned(self.active_owner, values);
    }
    pub(crate) fn push_verdict(&mut self, value: (String, Verdict)) {
        self.verdicts.push_owned(self.active_owner, value);
    }
    pub fn push_verification(&mut self, value: weyl_types::verdict::VerificationRecord) {
        self.verifications.push_owned(self.active_owner, value);
    }
    pub fn extend_verifications(
        &mut self,
        values: impl IntoIterator<Item = weyl_types::verdict::VerificationRecord>,
    ) {
        self.verifications.extend_owned(self.active_owner, values);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuse_and_invalidation_track_owned_rows_and_maps() {
        let report = crate::CompileSession::from_source(
            "spin.weyl",
            include_str!("../../../../examples/spin_symbolic_sw.weyl"),
        )
        .run_pipeline()
        .unwrap();
        let mut outputs = Artifacts::default();
        let stale = NodeId::from_raw(0);
        let live = NodeId::from_raw(1);
        outputs
            .expansion_inputs
            .insert(stale, serde_json::json!({}));
        for (id, key) in [(stale, "old"), (live, "live")] {
            outputs.set_owner(Some(id));
            outputs.push_verdict((key.into(), Verdict::Pass));
            outputs.push_verification(Verdict::Pass.to_record(
                key,
                weyl_oracle::VerifierKind::FreeFermion,
                "oracle.free_fermion",
            ));
            outputs.insert_double_rings(key.into(), vec![]);
            outputs.extend_spin_manifolds([(key.into(), report.spin_manifolds["M"].clone())]);
            outputs.insert_spin_exchange(
                key.into(),
                crate::sw_exchange::Exchange::Unavailable { reason: key.into() },
            );
            outputs.insert_sw_clusters(key.into(), vec![]);
            outputs.extend_symbolic_observables([(
                key.into(),
                report.symbolic_observables["T4"].clone(),
            )]);
            outputs.extend_spin_waves([(
                key.into(),
                crate::sw_observables::wave::Wave {
                    source: key.into(),
                    vars: vec![],
                    z: Rational::zero(),
                    coefficients: vec![],
                },
            )]);
            outputs.insert_mapping_error(key.into(), weyl_types::Err::exact());
            outputs.extend_observables([
                (key.into(), Rational::zero()),
                ("replaced".into(), Rational::one()),
            ]);
        }
        outputs.set_owner(None);
        outputs.push_verdict(("direct".into(), Verdict::Pass));
        let mut reused = Artifacts::default();
        reused.reuse_expansions_from(&outputs);
        assert_eq!(reused.verdicts.len(), 1);
        assert_eq!(reused.verdicts[0].0, "old");
        assert_eq!(reused.verifications.len(), 1);
        assert_eq!(reused.verifications[0].subject, "old");
        assert_eq!(reused.sw_clusters.len(), 1);
        assert!(reused.sw_clusters.contains_key("old"));
        assert_eq!(reused.double_rings.len(), 1);
        assert!(reused.double_rings.contains_key("old"));
        reused.invalidate(&BTreeSet::from([stale]));
        assert!(reused.double_rings.is_empty());
        assert!(reused.sw_clusters.is_empty());
        assert!(reused.verdicts.is_empty());
        assert!(reused.verifications.is_empty());

        outputs.invalidate(&BTreeSet::from([stale]));
        assert!(outputs.expansion_inputs.is_empty());
        assert_eq!(
            outputs
                .verdicts
                .iter()
                .map(|v| v.0.as_str())
                .collect::<Vec<_>>(),
            ["live", "direct"]
        );
        for keys in [
            outputs
                .spin_manifolds
                .keys()
                .map(SmolStr::as_str)
                .collect::<Vec<_>>(),
            outputs.spin_exchange.keys().map(SmolStr::as_str).collect(),
            outputs.sw_clusters.keys().map(SmolStr::as_str).collect(),
            outputs.double_rings.keys().map(SmolStr::as_str).collect(),
            outputs
                .symbolic_observables
                .keys()
                .map(String::as_str)
                .collect(),
            outputs.spin_waves.keys().map(String::as_str).collect(),
            outputs.mapping_errors.keys().map(String::as_str).collect(),
        ] {
            assert_eq!(keys, ["live"]);
        }
        assert_eq!(
            outputs
                .observables
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            ["live", "replaced"]
        );
        let json = serde_json::to_value(&outputs).unwrap();
        assert_eq!(json["spin_exchange"]["live"]["reason"], "live");
        assert!(json["spin_manifolds"]["live"].is_object());
        assert!(json["symbolic_observables"]["live"].is_object());
        for key in [
            "spin_waves",
            "sw_clusters",
            "mapping_errors",
            "active_owner",
            "expansion_inputs",
        ] {
            assert!(json.get(key).is_none());
        }
        outputs.invalidate(&BTreeSet::from([live]));
        assert_eq!(outputs.verdicts.len(), 1);
        assert_eq!(outputs.verdicts[0].0, "direct");
        assert!(outputs.observables.is_empty());
    }
}
