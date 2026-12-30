//! Perturbative series expansion interfaces (`Expansion`, pCUT, cluster expansion)
//! for the perturbative expansions.
//!
//! - [`flow`]: exact Knetter–Uhrig flow-equation integrator over finite sums
//!   $\sum a_{p,q} l^p e^{-ql}$ with the mandatory `q == 0 => p == 0` convergence check.
//! - [`pcut`]: layered memoized, symmetry-reduced coefficient solver for
//!   $C(m)$ up to arbitrary order plus the deterministic `WEYLPCUT` disk cache.
//!
//! - [`cluster`]: exact vacuum-energy and one-particle hopping evaluation of the pCUT
//!   effective Hamiltonian on a translation-invariant strip (stabilizer-basis action,
//!   dynamic ΔQ routing, linked chain segments, per-order prior-bound prime plans and CRT
//!   reconstruction). This is what `cluster.eval` runs.
//! - [`pade`]: exact dlog-Padé families for critical points and exponents.
//!
//! - [`kir`]: the same amplitudes cluster by cluster as KIR term streams
//!   ([`Expansion::evaluate_on_cluster`]), summed by `weyl-cas` in the prime fields and
//!   reconstructed to ℚ.
//! - [`fault`]: fault injection for the mutation tests.

pub mod cluster;
pub mod epcut;
pub mod fault;
pub mod flow;
pub mod jlimit;
pub mod kir;
pub mod pade;
pub mod pcut;
pub mod quantum_double;
pub mod slice;
pub mod spin_manifold;
pub mod sw;
pub mod sw_lattice;
pub mod sw_model;
pub mod sw_particle;

use std::path::Path;

use serde::{Deserialize, Serialize};
use weyl_cas::TermSink;
use weyl_num::{BoundInputs, Field, NumError, PrimePlan, PriorBound, Rational};
use weyl_sir::SirModel;
use weyl_syntax::Diagnostic;
use weyl_types::Trunc;

pub use flow::{
    FlowDivergenceError, FlowFunc, FlowTerm, integrate_flow_ode, integrate_zero_mode_limit,
    solve_flow_sequence,
};
pub use pcut::{
    PcutCacheError, PcutError, apply_energy_scale, cache_key, canonical_delta_q,
    compute_pcut_tables, decode_cache, encode_cache, energy_rescale_factor, load_cache_file,
    save_cache_file,
};

/// Options controlling a perturbative expansion pass.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpandOpts {
    pub max_order: u32,
    pub energy_quantum: u32,
    pub allowed_delta_q: Vec<i32>,
    pub target_trunc: Trunc,
}

impl Default for ExpandOpts {
    fn default() -> Self {
        Self {
            max_order: 2,
            energy_quantum: 2,
            allowed_delta_q: vec![-2, 0, 2],
            target_trunc: Trunc::box_trunc(&[("x", 3)]),
        }
    }
}

/// Static plan produced by [`Expansion::prepare`] before cluster evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpansionPlan {
    pub model_name: String,
    pub max_order: u32,
    pub n_clusters: usize,
    pub estimated_sequences: u64,
    pub out_trunc: Trunc,
}

/// Exact rational pCUT coefficient table $C(m)$ for a given perturbative order.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoeffTable {
    pub order: u32,
    pub entries: Vec<(Vec<i32>, Rational)>,
}

impl CoeffTable {
    /// Look up $C(m)$ (returns zero for sequences absent from the table).
    pub fn get(&self, m: &[i32]) -> Rational {
        self.entries
            .binary_search_by(|(k, _)| k.as_slice().cmp(m))
            .map(|idx| self.entries[idx].1.clone())
            .unwrap_or_else(|_| Rational::zero())
    }

    /// Number of nonzero $C(m)$ entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the table carries no nonzero coefficient.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Physical coefficients $C(m)\,\varepsilon_0^{1-k}$.
    pub fn physical(&self, energy_quantum: u32) -> CoeffTable {
        let scale = energy_rescale_factor(energy_quantum, self.order);
        CoeffTable {
            order: self.order,
            entries: self
                .entries
                .iter()
                .map(|(m, c)| (m.clone(), c * &scale))
                .collect(),
        }
    }
}

/// Connected finite cluster on which linked-cluster evaluation is performed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cluster {
    pub id: u32,
    pub length: u32,
    pub sites: Vec<u32>,
    pub embedding_factor: i64,
}

/// Target observable extracted on a cluster.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Observable {
    GroundStateEnergy,
    OneParticleHopping { delta: i32 },
    EffectiveHamiltonian,
}

/// Core perturbative expansion interface.
pub trait Expansion {
    fn prepare(&mut self, model: &SirModel, opts: &ExpandOpts)
    -> Result<ExpansionPlan, Diagnostic>;
    fn coefficients(&self, order: u32) -> &CoeffTable;
    fn evaluate_on_cluster<F: Field>(
        &self,
        c: &Cluster,
        obs: Observable,
        sink: &mut dyn TermSink<F>,
    );
}

/// Knetter–Uhrig pCUT expansion backed by the exact flow-equation solver
/// ([`compute_pcut_tables`]) with optional deterministic disk caching.
///
/// Conventions: the flow runs on $\tilde H = Q + V/\varepsilon_0$,
/// $T(m) = T_{m_1}\cdots T_{m_k}$ acts with the **rightmost** $T_{m_k}$ first, and the
/// physical order-$k$ coefficient is $C(m)\,\varepsilon_0^{1-k}$ (see [`CoeffTable::physical`]).
#[derive(Debug, Clone)]
pub struct PcutExpansion {
    allowed_delta_q: Vec<i32>,
    tables: Vec<CoeffTable>,
    /// The model bound for cluster evaluation ([`PcutExpansion::bind`]).
    context: Option<Box<kir::ClusterContext>>,
}

/// Session-owned coefficient tables and recurrence layers, shared by all model slices.
#[derive(Default)]
pub struct PcutTableCache {
    entries: std::collections::BTreeMap<Vec<i32>, (PcutExpansion, pcut::FlowWorkspace)>,
}

impl std::fmt::Debug for PcutTableCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map()
            .entries(
                self.entries
                    .iter()
                    .map(|(dq, (exp, _))| (dq, exp.max_order())),
            )
            .finish()
    }
}

impl PcutTableCache {
    /// Return a table covering the requested order and its source. Disk persistence is
    /// best effort; computed coefficients remain available even when a write fails.
    pub fn get(
        &mut self,
        selection: &[i32],
        order: u32,
        dir: Option<&Path>,
    ) -> (&PcutExpansion, &'static str) {
        let dq = canonical_delta_q(selection);
        let (exp, flows) = self.entries.entry(dq.clone()).or_insert_with(|| {
            (
                PcutExpansion {
                    allowed_delta_q: dq.clone(),
                    tables: Vec::new(),
                    context: None,
                },
                Default::default(),
            )
        });
        if exp.tables.len() > order as usize {
            return (exp, "memory");
        }
        let path = dir.map(|dir| dir.join(cache_key(&dq, order)));
        if let Some(path) = &path
            && let Ok((rule, tables)) = load_cache_file(path)
            && rule == dq
            && tables.len() == order as usize + 1
        {
            exp.tables = tables;
            return (exp, "persisted");
        }
        exp.tables
            .extend(flows.extend(&dq, order, exp.tables.len()));
        if let Some(path) = path {
            let _ = save_cache_file(&path, &dq, &exp.tables);
        }
        (exp, "computed")
    }
}

impl Default for PcutExpansion {
    fn default() -> Self {
        Self::new()
    }
}

impl PcutExpansion {
    /// Stage A default: $n \in \{-2, 0, 2\}$ up to second order.
    pub fn new() -> Self {
        Self::with_order(&[-2, 0, 2], 2)
    }

    /// Compute exact tables for orders `0..=max_order` over `allowed_delta_q`.
    pub fn with_order(allowed_delta_q: &[i32], max_order: u32) -> Self {
        let dq = canonical_delta_q(allowed_delta_q);
        let tables = compute_pcut_tables(&dq, max_order);
        Self {
            allowed_delta_q: dq,
            tables,
            context: None,
        }
    }

    /// Load tables from `cache_dir/<cache_key>` when present and valid, otherwise
    /// compute them and atomically persist the canonical byte encoding.
    pub fn load_or_compute(
        cache_dir: &Path,
        allowed_delta_q: &[i32],
        max_order: u32,
    ) -> Result<Self, PcutError> {
        let dq = canonical_delta_q(allowed_delta_q);
        let path = cache_dir.join(cache_key(&dq, max_order));
        if path.exists()
            && let Ok((cached_dq, tables)) = load_cache_file(&path)
            && cached_dq == dq
            && tables.len() == max_order as usize + 1
        {
            return Ok(Self {
                allowed_delta_q: dq,
                tables,
                context: None,
            });
        }
        let exp = Self::with_order(&dq, max_order);
        save_cache_file(&path, &dq, &exp.tables)?;
        Ok(exp)
    }

    pub fn allowed_delta_q(&self) -> &[i32] {
        &self.allowed_delta_q
    }

    /// A-priori reconstruction bound for order `order` on chain-segment clusters of at most
    /// `order + 1` sites with `local_terms` perturbation operators per site
    ///. Computed from the whole order-`k` table before any expansion runs.
    pub fn prior_bound(
        &self,
        order: u32,
        energy_quantum: u32,
        local_terms: u32,
    ) -> Result<PriorBound, NumError> {
        let table = self
            .tables
            .get(order as usize)
            .ok_or(NumError::EmptyResidues)?;
        let coeffs: Vec<Rational> = table.entries.iter().map(|(_, c)| c.clone()).collect();
        let inputs = BoundInputs::chain_clusters(order, energy_quantum, order + 1, local_terms);
        PriorBound::for_order(&coeffs, &inputs)
    }

    /// The primes that make reconstruction unique at every order up to `max_order`.
    pub fn prime_plan(
        &self,
        max_order: u32,
        energy_quantum: u32,
        local_terms: u32,
    ) -> Result<(PrimePlan, Vec<PriorBound>), NumError> {
        let mut bounds = Vec::new();
        let mut best: Option<PrimePlan> = None;
        for k in 0..=max_order.min(self.max_order()) {
            let bound = self.prior_bound(k, energy_quantum, local_terms)?;
            let plan = bound.prime_plan()?;
            if best.as_ref().is_none_or(|b| plan.len() > b.len()) {
                best = Some(plan);
            }
            bounds.push(bound);
        }
        best.map(|plan| (plan, bounds))
            .ok_or(NumError::EmptyResidues)
    }

    pub fn max_order(&self) -> u32 {
        self.tables.len().saturating_sub(1) as u32
    }

    pub fn tables(&self) -> &[CoeffTable] {
        &self.tables
    }

    /// These tables with the sign of one `C(m)` flipped, or `None` if `m` has no entry.
    /// This is the first mutation of the test suite; nothing but mutation tests calls it.
    pub fn with_flipped_sign(&self, m: &[i32]) -> Option<Self> {
        let mut out = self.clone();
        let table = out
            .tables
            .iter_mut()
            .find(|t| t.order as usize == m.len())?;
        let index = table
            .entries
            .binary_search_by(|(k, _)| k.as_slice().cmp(m))
            .ok()?;
        table.entries[index].1 = -table.entries[index].1.clone();
        Some(out)
    }

    /// Describe a prepared prefix of these tables.
    pub fn plan(&self, model: &SirModel, opts: &ExpandOpts) -> ExpansionPlan {
        let n_clusters = (opts.max_order as usize) + 1;
        let est: u64 = self
            .tables
            .iter()
            .take(opts.max_order as usize + 1)
            .map(|t| t.entries.len() as u64)
            .sum();
        ExpansionPlan {
            model_name: model.name.clone(),
            max_order: opts.max_order,
            n_clusters,
            estimated_sequences: est,
            out_trunc: opts.target_trunc.clone(),
        }
    }

    /// Canonical `WEYLPCUT` v1 byte encoding of the current tables.
    pub fn encode(&self) -> Vec<u8> {
        encode_cache(&self.allowed_delta_q, &self.tables)
    }
}

impl Expansion for PcutExpansion {
    fn prepare(
        &mut self,
        model: &SirModel,
        opts: &ExpandOpts,
    ) -> Result<ExpansionPlan, Diagnostic> {
        let dq = canonical_delta_q(&opts.allowed_delta_q);
        if dq != self.allowed_delta_q || self.max_order() < opts.max_order {
            *self = Self::with_order(&dq, opts.max_order);
        }
        Ok(self.plan(model, opts))
    }

    fn coefficients(&self, order: u32) -> &CoeffTable {
        self.tables.get(order as usize).unwrap_or(&self.tables[0])
    }

    /// Push `c.embedding_factor` times the amplitudes of `obs` on the cluster `c`, one
    /// coefficient per term (the image of the exact value in `F`).
    ///
    /// # Panics
    /// If no model is bound ([`PcutExpansion::bind`]) or the model cannot be expanded on
    /// the cluster. The trait gives this method no way to report an error, and a silent
    /// empty stream would read as a vanishing observable; use
    /// [`PcutExpansion::stream_cluster_in`] to handle the error instead.
    fn evaluate_on_cluster<F: Field>(
        &self,
        c: &Cluster,
        obs: Observable,
        sink: &mut dyn TermSink<F>,
    ) {
        if let Err(e) = self.stream_cluster_in(c, obs, sink) {
            panic!(
                "cluster evaluation failed on cluster {} ({} cells): {e}",
                c.id, c.length
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use weyl_sir::{Geometry, SirModel};

    use super::*;

    fn toric_model() -> SirModel {
        SirModel {
            systems: vec![],
            duality: None,
            conserved_axes: vec![],
            name: "toric".into(),
            geometry: Geometry {
                lattice_name: "Λ".into(),
                description: "cylinder".into(),
                boundaries: vec![],
                lattice: None,
            },
            terms: vec![],
            topo: None,
            fermi: Vec::new(),
        }
    }

    #[test]
    fn growing_table_cache_matches_direct_tables_and_serves_shorter_orders() {
        let mut cache = PcutTableCache::default();
        for rule in [&[-2, 0, 2][..], &[-1, 0, 2], &[-1, 0, 1, 2, -2]] {
            let orders: &[u32] = if rule == [-2, 0, 2] {
                &[4, 8, 9]
            } else {
                &[2, 4, 5]
            };
            for &order in orders {
                let (grown, _) = cache.get(rule, order, None);
                assert_eq!(grown.tables, compute_pcut_tables(rule, order));
            }
            let (prefix, source) = cache.get(&canonical_delta_q(rule), 2, None);
            assert_eq!(source, "memory");
            assert_eq!(prefix.max_order(), *orders.last().unwrap());
        }
    }

    #[test]
    fn pcut_exposes_second_order_coefficient_contract() {
        let mut exp = PcutExpansion::new();
        let plan = exp.prepare(&toric_model(), &ExpandOpts::default()).unwrap();
        assert_eq!(plan.max_order, 2);
        let c2 = exp.coefficients(2);
        assert_eq!(c2.get(&[-2, 2]), Rational::new_i64(-1, 2).unwrap());
        assert_eq!(c2.get(&[2, -2]), Rational::new_i64(1, 2).unwrap());
        assert_eq!(c2.get(&[0, 0]), Rational::zero());
        // Physical rescaling ε₀^{1-k}: order 2 → × 1/2.
        assert_eq!(
            c2.physical(2).get(&[-2, 2]),
            Rational::new_i64(-1, 4).unwrap()
        );
    }

    #[test]
    fn second_order_minus_one_over_n_for_general_n() {
        for n in 1..=4 {
            let exp = PcutExpansion::with_order(&[-n, 0, n], 2);
            assert_eq!(
                exp.coefficients(2).get(&[-n, n]),
                Rational::new_i64(-1, n as i64).unwrap()
            );
        }
    }

    #[test]
    fn prepare_recomputes_for_requested_order() {
        let mut exp = PcutExpansion::new();
        let opts = ExpandOpts {
            max_order: 6,
            ..Default::default()
        };
        exp.prepare(&toric_model(), &opts).unwrap();
        assert_eq!(exp.max_order(), 6);
        assert!(!exp.coefficients(6).is_empty());
        // Odd orders with n ∈ {-2,0,2} are nonzero only through n = 0 insertions.
        assert!(!exp.coefficients(5).is_empty());
    }

    #[test]
    fn disk_cache_roundtrip_is_byte_identical() {
        let scratch = tempfile::tempdir().unwrap();
        let dir = scratch.path();
        let first = PcutExpansion::load_or_compute(dir, &[2, 0, -2], 6).unwrap();
        let path = dir.join(cache_key(&[-2, 0, 2], 6));
        let bytes_on_disk = std::fs::read(&path).unwrap();
        assert_eq!(bytes_on_disk, first.encode());
        let second = PcutExpansion::load_or_compute(dir, &[-2, 0, 2], 6).unwrap();
        assert_eq!(second.tables(), first.tables());
        assert_eq!(second.encode(), bytes_on_disk);
    }
}
