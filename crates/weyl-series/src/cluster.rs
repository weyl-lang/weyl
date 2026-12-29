//! Vacuum-energy cluster evaluation of a pCUT effective Hamiltonian on a finite periodic
//! strip.
//!
//! The SIR templates are placed on a ring of `L_c` unit cells and `W_c + 1` rows, chosen
//! large enough that no sequence of at most `k_max` perturbation operators can wrap
//! around the ring or reach the opposite end. On this strip the pCUT vacuum energy
//!
//! $$E_0 = E_{\mathrm{ref}} + \sum_{k\ge 1} x^k \sum_{|m|=k,\,M(m)=0}
//!       C(m)\,\varepsilon_0^{1-k}\,\langle 0|T_{m_1}\cdots T_{m_k}|0\rangle$$
//!
//! is exactly `L_c` times the per-cell vacuum energy order by order (linked-cluster
//! theorem). Operators act on stabilizer basis states $|s,\ell\rangle$ through the
//! canonical tableau of $H_0$ ([`DeltaQRule`]); $T_n$ keeps exactly the transitions whose
//! dynamic $\Delta Q$ equals $n$, so no static assumption about the selection rule enters.
//!
//! Evaluation runs over a trie of the reversed sequences of the order-`k` coefficient
//! table, so the operator action on a shared suffix (the operators applied first) is
//! computed once. The first operator is pinned to cell `0` (translation invariance divides
//! the ring sum by `L_c`), and states that cannot return to the vacuum within the remaining
//! steps are pruned with exact breadth-first distances. The order-`k` output is recovered
//! from its residues modulo the primes fixed a priori by [`PriorBound`].

pub mod eigen;
mod graph;
mod kir_eval;
pub use kir_eval::{KirVacuum, vacuum_energy_by_kir};

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use num_bigint::BigInt;
use num_traits::{One, ToPrimitive};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use smallvec::{SmallVec, smallvec};
use smol_str::SmolStr;
use weyl_canonical::{CRational, PauliWord, Phase};
use weyl_group::{DeltaQRule, HamiltonianTerm};
use weyl_num::{
    BoundInputs, NumError, PrimePlan, PriorBound, Rational, mod_inv_u64, mul_mod_u64,
    reconstruct_with_denominator,
};
use weyl_sir::lattice::{Lattice, Topology};
use weyl_sir::{ParamPoly, SirModel};

use crate::PcutExpansion;

/// Why a model could not be evaluated on a finite strip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClusterError {
    /// The lattice or a template lies outside what strip instantiation supports.
    Unsupported(String),
    /// A template coefficient is not of the form the expansion requires.
    Coefficient {
        template: SmolStr,
        reason: String,
    },
    /// The unperturbed Hamiltonian is not a commuting, frustration-free stabilizer sum.
    Stabilizer(String),
    /// The model's dynamics depend on a symbolic integer parameter.
    ParameterDependence(String),
    /// A transition changes `Q` by an amount the coefficient tables do not cover.
    SelectionRule {
        delta_q: i64,
        allowed: Vec<i32>,
    },
    /// The perturbation mixes degenerate vacua of the finite strip.
    Degenerate(String),
    /// Exact arithmetic overflowed a bound fixed before the expansion.
    Overflow(String),
    /// The search needs more memory than the evaluation was given.
    Memory {
        needed_bytes: u64,
        limit_bytes: u64,
    },
    /// The term-stream kernel failed (malformed stream or spill I/O).
    Stream(String),
    Num(NumError),
}

impl fmt::Display for ClusterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(s) => write!(f, "strip instantiation unsupported: {s}"),
            Self::Memory {
                needed_bytes,
                limit_bytes,
            } => write!(
                f,
                "the state search needs about {} MiB, more than the {} MiB it was given",
                needed_bytes >> 20,
                limit_bytes >> 20
            ),
            Self::Stream(s) => write!(f, "term stream: {s}"),
            Self::Coefficient { template, reason } => {
                write!(f, "coefficient of template `{template}`: {reason}")
            }
            Self::Stabilizer(s) => write!(f, "unperturbed Hamiltonian: {s}"),
            Self::ParameterDependence(s) => write!(f, "parameter dependence: {s}"),
            Self::SelectionRule { delta_q, allowed } => write!(
                f,
                "a perturbation step changes Q by {delta_q}, outside the coefficient tables' rule {allowed:?}"
            ),
            Self::Degenerate(s) => write!(f, "degenerate vacuum: {s}"),
            Self::Overflow(s) => write!(f, "exact arithmetic bound exceeded: {s}"),
            Self::Num(e) => write!(f, "reconstruction: {e}"),
        }
    }
}

impl std::error::Error for ClusterError {}

impl From<NumError> for ClusterError {
    fn from(e: NumError) -> Self {
        Self::Num(e)
    }
}

/// The only one-particle band, or why there is not exactly one; `name` spells a band.
fn single_band<K: Ord, M>(
    mut bands: BTreeMap<K, M>,
    epsilon_0: i64,
    roles: &ParamRoles,
    name: impl Fn(&K) -> String,
) -> Result<(K, M), ClusterError> {
    match (bands.pop_first(), bands.is_empty()) {
        (Some(band), true) => Ok(band),
        (None, _) => Err(ClusterError::Unsupported(format!(
            "no unperturbed term that the perturbation toggles has a single violation of energy ε₀ = {epsilon_0} for every value of {:?}; there is no one-particle band",
            roles.integers
        ))),
        (Some((first, _)), false) => Err(ClusterError::Unsupported(format!(
            "several one-particle bands of energy ε₀ ({}); the single-band formula does not apply",
            std::iter::once(&first)
                .chain(bands.keys())
                .map(name)
                .collect::<Vec<_>>()
                .join(", ")
        ))),
    }
}

/// How each symbolic parameter of the model enters the expansion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParamRoles {
    /// The expansion variables (`x`, or `x, κ₁, κ₂`); every perturbation term must be
    /// linear in exactly one of them.
    pub vars: Vec<SmolStr>,
    /// Small parameters set to zero for this expansion (`κ₁ = κ₂ = 0`).
    pub zeroed: Vec<SmolStr>,
    /// Positive-integer parameters (`J`).
    pub integers: Vec<SmolStr>,
    /// The values the integer parameters are fixed at. `None`: the series must not depend
    /// on them, which is proven before anything is expanded.
    #[serde(default)]
    pub fixed: Option<BTreeMap<SmolStr, i64>>,
}

impl ParamRoles {
    /// A single expansion variable with every integer parameter left symbolic.
    pub fn single(var: &str, zeroed: &[&str], integers: &[&str]) -> Self {
        Self {
            vars: vec![SmolStr::new(var)],
            zeroed: zeroed.iter().map(SmolStr::new).collect(),
            integers: integers.iter().map(SmolStr::new).collect(),
            fixed: None,
        }
    }

    fn describe_vars(&self) -> String {
        self.vars
            .iter()
            .map(SmolStr::as_str)
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// One perturbation operator `coeff · phase · word` anchored at unit cell `cell`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StripOp {
    pub template: SmolStr,
    /// Index into [`ParamRoles::vars`] of the variable this operator is linear in.
    pub var: usize,
    pub cell: i32,
    /// Row of the anchor.
    pub row: i32,
    pub coeff: Rational,
    pub phase: Phase,
    pub word: PauliWord,
}

/// The model on a ring of `lc` cells with rows `0..=wc` at one parameter assignment.
#[derive(Debug, Clone)]
pub struct StripModel {
    pub lc: i32,
    pub wc: i32,
    pub n_qubits: usize,
    pub h0: Vec<HamiltonianTerm>,
    /// Template of each `h0` term, for diagnostics.
    pub h0_templates: Vec<SmolStr>,
    /// Unit cell and row at which each `h0` term is anchored.
    pub h0_cells: Vec<(i32, i32)>,
    pub v: Vec<StripOp>,
}

/// Strip dimensions sufficient for an expansion through `max_order`.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StripSize {
    pub lc: i32,
    pub wc: i32,
}

use weyl_sir::lattice::{Reach, region_distance};
fn reach_of(sir: &SirModel, roles: &ParamRoles) -> Reach {
    let mut reach = Reach::default();
    for t in &sir.terms {
        if t.tags.is_unperturbed || mentions(&t.coeff, &roles.vars) {
            reach.include(
                t.orbit.region_class,
                t.local.factors.iter().map(|f| f.offset),
                t.tags.is_unperturbed,
            );
        }
    }
    reach
}
impl StripSize {
    /// Smallest strip on which order-`max_order` vacuum energies equal the infinite-ring ones.
    ///
    /// A product of `k` perturbation operators that each span `s_V` cells covers at most
    /// `k · s_V` cells, and an `H₀` term it excites reaches `e_H` cells further: with
    /// `L_c > k · s_V + e_H` no cluster meets its own periodic image. Vertically, the strip
    /// keeps the perturbed rows of each end `k · h_V + 2 e_H + 2` rows apart.
    pub fn for_order(sir: &SirModel, roles: &ParamRoles, max_order: u32) -> Self {
        let k = i64::from(max_order.max(1));
        let r = reach_of(sir, roles);
        Self {
            lc: r.cells(k),
            wc: r.rows(k),
        }
    }
}

fn mentions(p: &ParamPoly, vars: &[SmolStr]) -> bool {
    p.terms
        .iter()
        .any(|(m, _)| vars.iter().any(|v| m.contains_key(v)))
}

/// Value of `coeff` at `assign`, split by the exponents of the expansion variables.
///
/// Monomials containing a zeroed parameter vanish. Unless the integer parameters are fixed,
/// they may enter each monomial at most linearly, which makes every evaluated quantity
/// affine in each of them.
fn evaluate_poly(
    template: &SmolStr,
    coeff: &ParamPoly,
    roles: &ParamRoles,
    assign: &BTreeMap<SmolStr, i64>,
) -> Result<BTreeMap<Vec<u32>, Rational>, ClusterError> {
    let mut out: BTreeMap<Vec<u32>, Rational> = BTreeMap::new();
    'mono: for (mono, c) in &coeff.terms {
        let mut exps = vec![0u32; roles.vars.len()];
        let mut int_degree = 0u32;
        let mut value = c.clone();
        for (v, &e) in mono {
            if let Some(i) = roles.vars.iter().position(|x| x == v) {
                exps[i] = e;
            } else if roles.zeroed.contains(v) {
                continue 'mono;
            } else if roles.integers.contains(v) {
                int_degree += e;
                let n = assign.get(v).copied().unwrap_or(1);
                for _ in 0..e {
                    value = &value * &Rational::from_i64(n);
                }
            } else {
                return Err(ClusterError::Coefficient {
                    template: template.clone(),
                    reason: format!(
                        "parameter `{v}` is neither an expansion variable, a zeroed small parameter, nor a positive integer"
                    ),
                });
            }
        }
        if int_degree > 1 && roles.fixed.is_none() {
            return Err(ClusterError::Coefficient {
                template: template.clone(),
                reason: "integer parameters enter a monomial nonlinearly".to_string(),
            });
        }
        let slot = out.entry(exps).or_insert_with(Rational::zero);
        *slot = slot.clone() + value;
    }
    out.retain(|_, c| !c.is_zero());
    Ok(out)
}

/// Whether the templates of `sir` can sit on a ring of `lc` cells of the chain `lattice`.
///
/// Every template must sum over one site variable in the bulk, and a chain of a declared
/// number of sites must hold the ring: on a shorter one the clusters of the expansion wrap
/// around it and the series is not that of the chain.
fn check_chain(
    sir: &SirModel,
    lattice: &Lattice,
    lc: i32,
    rows: Option<i32>,
) -> Result<(), ClusterError> {
    lattice
        .check_extent(lc, rows)
        .map_err(ClusterError::Unsupported)?;
    for t in &sir.terms {
        weyl_sir::lattice::check_bulk_template(
            &t.name,
            t.orbit.region_class,
            t.local.factors.iter().map(|f| f.sublattice.as_str()),
        )
        .map_err(ClusterError::Unsupported)?;
    }
    Ok(())
}

fn neg_phase(p: Phase) -> Phase {
    p * Phase::MinusOne
}

impl StripModel {
    /// Place every SIR template on the strip at the parameter assignment `assign`.
    ///
    /// A region-specific template sits on its own row; a bulk template sits on every row
    /// where all its sites exist and no same-named region template already sits.
    pub fn instantiate(
        sir: &SirModel,
        lattice: &Lattice,
        roles: &ParamRoles,
        assign: &BTreeMap<SmolStr, i64>,
        size: StripSize,
    ) -> Result<Self, ClusterError> {
        // A torus or a plane stands for the infinite lattice: a box periodic in both
        // directions, large enough that no cluster of the expansion meets its own image.
        let periodic = lattice.topology != Topology::Cylinder && !lattice.chain;
        lattice
            .check_connectivity()
            .map_err(ClusterError::Unsupported)?;
        let open = lattice
            .open_chain_length()
            .map_err(ClusterError::Unsupported)?;
        let lc = open.unwrap_or(size.lc);
        let chain = lattice.bulk_orbit();
        let wc = if lattice.chain { 0 } else { size.wc };
        if chain {
            check_chain(sir, lattice, lc, periodic.then_some(wc.saturating_add(1)))?;
        }
        let rows_mod = i64::from(wc) + 1;
        // On a chain every site variable names the one vertex of a cell, so a site is told
        // apart by the field alone.
        let slot = |label: &SmolStr| -> SmolStr {
            if chain {
                SmolStr::new(label.split_once('·').map_or("", |(_, field)| field))
            } else {
                label.clone()
            }
        };
        let exists = |label: &SmolStr, y: i32| {
            if chain {
                periodic || y == 0
            } else {
                lattice.site_exists(label, y, wc)
            }
        };
        let labels: Vec<SmolStr> = if chain {
            let mut fields: Vec<SmolStr> = sir
                .terms
                .iter()
                .flat_map(|t| t.local.factors.iter().map(|f| slot(&f.sublattice)))
                .collect();
            fields.sort();
            fields.dedup();
            fields
        } else {
            lattice.edge_sublattices()
        };
        let mut index: BTreeMap<(i32, i32, SmolStr), u32> = BTreeMap::new();
        for x in 0..lc {
            for y in 0..=wc {
                for l in &labels {
                    if chain || lattice.site_exists(l, y, wc) {
                        let id = index.len() as u32;
                        index.insert((x, y, l.clone()), id);
                    }
                }
            }
        }

        let row_of = |class: u32| -> Option<i32> {
            region_distance(class).map(|r| match r {
                Ok(d) => d,
                Err(d) => wc - d,
            })
        };
        let mut specific_rows: BTreeMap<SmolStr, Vec<i32>> = BTreeMap::new();
        for t in &sir.terms {
            if let Some(row) = row_of(t.orbit.region_class.0) {
                specific_rows.entry(t.name.clone()).or_default().push(row);
            }
        }

        let mut h0 = Vec::new();
        let mut h0_templates = Vec::new();
        let mut h0_cells = Vec::new();
        let mut v = Vec::new();
        for t in &sir.terms {
            let fits = |y: i32| {
                t.local.factors.iter().all(|f| {
                    i32::try_from(i64::from(y) + i64::from(f.offset.0[1]))
                        .is_ok_and(|ys| exists(&f.sublattice, ys))
                })
            };
            let rows: Vec<i32> = match row_of(t.orbit.region_class.0) {
                Some(row) => {
                    if !fits(row) {
                        return Err(ClusterError::Unsupported(format!(
                            "template `{}` does not fit its row {row}",
                            t.name
                        )));
                    }
                    vec![row]
                }
                None => (0..=wc)
                    .filter(|&y| {
                        fits(y)
                            && !specific_rows
                                .get(&t.name)
                                .is_some_and(|rows| rows.contains(&y))
                    })
                    .collect(),
            };
            let values = evaluate_poly(&t.name, &t.coeff, roles, assign)?;
            if t.tags.is_unperturbed {
                if values.keys().any(|e| e.iter().any(|&x| x > 0)) {
                    return Err(ClusterError::Coefficient {
                        template: t.name.clone(),
                        reason: format!("unperturbed term depends on `{}`", roles.describe_vars()),
                    });
                }
            } else if !mentions(&t.coeff, &roles.vars) {
                // Perturbations in zeroed parameters only: absent from this expansion.
                if values.is_empty() {
                    continue;
                }
                return Err(ClusterError::Coefficient {
                    template: t.name.clone(),
                    reason: "a perturbation term carries no small parameter".to_string(),
                });
            } else if values
                .keys()
                .any(|e| e.iter().filter(|&&x| x == 1).count() != 1 || e.iter().any(|&x| x > 1))
            {
                return Err(ClusterError::Coefficient {
                    template: t.name.clone(),
                    reason: format!(
                        "the perturbation must be linear in `{}`",
                        roles.describe_vars()
                    ),
                });
            }
            let Some(value) = values.values().next() else {
                continue;
            };
            // Canonicalize same-site Pauli products before wrapping onto the ring so
            // repeated factors at the same original site are combined rather than
            // misdiagnosed as periodic self-overlap.
            let mut site_axes: BTreeMap<
                (weyl_types::CellOffset, SmolStr),
                weyl_canonical::PauliAxis,
            > = BTreeMap::new();
            let mut local_phase = Phase::One;
            for f in &t.local.factors {
                let skey = (f.offset, slot(&f.sublattice));
                match site_axes.get(&skey).copied() {
                    None => {
                        site_axes.insert(skey, f.axis);
                    }
                    Some(prev) => {
                        let (p, prod) = prev.mul(f.axis);
                        local_phase = local_phase * p;
                        match prod {
                            Some(axis) => {
                                site_axes.insert(skey, axis);
                            }
                            None => {
                                site_axes.remove(&skey);
                            }
                        }
                    }
                }
            }
            for &y in &rows {
                for x in 0..lc {
                    if lattice.open_chain()
                        && site_axes
                            .keys()
                            .any(|(offset, _)| !(0..lc).contains(&x.saturating_add(offset.0[0])))
                    {
                        continue;
                    }
                    let mut factors = Vec::with_capacity(site_axes.len());
                    for ((offset, sublattice), &axis) in &site_axes {
                        let y_site = i64::from(y) + i64::from(offset.0[1]);
                        let y_site = if periodic {
                            y_site.rem_euclid(rows_mod)
                        } else {
                            y_site
                        };
                        let y_site = i32::try_from(y_site).map_err(|_| {
                            ClusterError::Unsupported(format!(
                                "template `{}` vertical coordinate overflows",
                                t.name
                            ))
                        })?;
                        let key = (
                            (i64::from(x) + i64::from(offset.0[0])).rem_euclid(i64::from(lc))
                                as i32,
                            y_site,
                            sublattice.clone(),
                        );
                        let Some(&q) = index.get(&key) else {
                            return Err(ClusterError::Unsupported(format!(
                                "template `{}` reaches a missing site {key:?}",
                                t.name
                            )));
                        };
                        factors.push((q, axis));
                    }
                    let (wrap_phase, word) = PauliWord::from_factors(factors);
                    let phase = local_phase * wrap_phase;
                    if word.weight() != site_axes.len() {
                        return Err(ClusterError::Unsupported(format!(
                            "template `{}` overlaps its periodic image on {lc} cells by {} rows",
                            t.name,
                            wc + 1
                        )));
                    }
                    if t.tags.is_unperturbed {
                        // H₀ = −Σ w G with w > 0: a coefficient c gives w = |c| and G = ∓P.
                        if !value.is_integer() {
                            return Err(ClusterError::Coefficient {
                                template: t.name.clone(),
                                reason: format!(
                                    "unperturbed coefficient {value} is not an integer"
                                ),
                            });
                        }
                        let c = value.numer().to_i64().ok_or_else(|| {
                            ClusterError::Overflow(format!("coefficient of `{}`", t.name))
                        })?;
                        let (phase, weight) = if c < 0 {
                            (phase, c.unsigned_abs())
                        } else {
                            (neg_phase(phase), c.unsigned_abs())
                        };
                        h0.push(HamiltonianTerm {
                            phase,
                            word,
                            weight,
                        });
                        h0_templates.push(t.name.clone());
                        h0_cells.push((x, y));
                    } else {
                        for (exps, coefficient) in &values {
                            let var = exps
                                .iter()
                                .position(|&x| x == 1)
                                .expect("linear perturbation");
                            v.push(StripOp {
                                template: t.name.clone(),
                                var,
                                cell: x,
                                row: y,
                                coeff: coefficient.clone(),
                                phase,
                                word: word.clone(),
                            });
                        }
                    }
                }
            }
        }
        if v.is_empty() {
            return Err(ClusterError::Unsupported(format!(
                "no perturbation term is linear in `{}`",
                roles.describe_vars()
            )));
        }
        Ok(Self {
            lc,
            wc,
            n_qubits: index.len(),
            h0,
            h0_templates,
            h0_cells,
            v,
        })
    }
}

// =============================================================================
// Bit-packed stabilizer dynamics
// =============================================================================

/// A basis state: `[syndrome | logical]` bits, then one tag word no operator flips.
type Key = SmallVec<[u64; 3]>;

/// Tag-word bit set once an operator anchored in cell `0` has acted (see
/// [`Dynamics::compact`]).
const USED_CELL_ZERO: u64 = 1 << 63;
/// First tag-word bit of the per-operator marks of [`Marks::Each`], which run up to bit 63.
const MARK_SHIFT: u32 = EXP_SHIFT + EXP_BITS * MAX_VARS as u32;
/// Operators a [`Marks::Each`] view can tell apart.
const MAX_MARKED: usize = (64 - MARK_SHIFT) as usize;

/// Which operators of a [`Dynamics::compact`] view leave a trace in the tag word, so that a
/// search can count only the sequences that use them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Marks {
    None,
    /// Operators anchored in cell `0` set [`USED_CELL_ZERO`].
    CellZero,
    /// The `i`-th selected operator sets bit `MARK_SHIFT + i`; at most [`MAX_MARKED`].
    Each,
}

impl Marks {
    /// The tag-word bits a sequence that uses every marked operator of `n_ops` carries.
    fn required(self, n_ops: usize) -> u64 {
        match self {
            Marks::None => 0,
            Marks::CellZero => USED_CELL_ZERO,
            Marks::Each => (0..n_ops).fold(0, |acc, i| acc | 1 << (MARK_SHIFT + i as u32)),
        }
    }
}
/// Tag-word layout below that bit: the root a state descends from in bits `0..16`, then
/// one [`EXP_BITS`]-wide counter per expansion variable holding how many operators linear
/// in that variable have acted (used only when there are several variables).
const EXP_SHIFT: u32 = 16;
const EXP_BITS: u32 = 6;
const MAX_VARS: usize = 6;
const EXP_MASK: u64 = ((1u64 << (EXP_BITS * MAX_VARS as u32)) - 1) << EXP_SHIFT;

/// The tag-word bits of the monomial with exponents `exps`.
fn pack_exponents(exps: &[u32]) -> u64 {
    exps.iter().enumerate().fold(0, |acc, (i, &e)| {
        acc | u64::from(e) << (EXP_SHIFT + EXP_BITS * i as u32)
    })
}

/// Every exponent vector of `n_vars` variables with total degree `k`, in descending
/// lexicographic order (pure powers of the first variable first).
fn monomials(n_vars: usize, k: u32) -> Vec<Vec<u32>> {
    fn go(left: usize, k: u32, prefix: &mut Vec<u32>, out: &mut Vec<Vec<u32>>) {
        if left == 1 {
            prefix.push(k);
            out.push(prefix.clone());
            prefix.pop();
            return;
        }
        for e in (0..=k).rev() {
            prefix.push(e);
            go(left - 1, k - e, prefix, out);
            prefix.pop();
        }
    }
    let mut out = Vec::new();
    go(n_vars.max(1), k, &mut Vec::new(), &mut out);
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Gauss {
    re: i128,
    im: i128,
}

impl Gauss {
    /// `self · i^q · n`, or `None` on overflow.
    fn times(self, q: u8, n: i128) -> Option<Self> {
        let (re, im) = match q & 3 {
            0 => (self.re, self.im),
            1 => (self.im.checked_neg()?, self.re),
            2 => (self.re.checked_neg()?, self.im.checked_neg()?),
            _ => (self.im, self.re.checked_neg()?),
        };
        Some(Self {
            re: re.checked_mul(n)?,
            im: im.checked_mul(n)?,
        })
    }

    fn add(self, o: Self) -> Option<Self> {
        Some(Self {
            re: self.re.checked_add(o.re)?,
            im: self.im.checked_add(o.im)?,
        })
    }

    fn is_zero(self) -> bool {
        self.re == 0 && self.im == 0
    }
}

fn pack(bits: &[bool], words: usize, offset: usize, out: &mut [u64]) {
    debug_assert!(out.len() >= words);
    for (i, &b) in bits.iter().enumerate() {
        if b {
            let j = offset + i;
            out[j / 64] |= 1u64 << (j % 64);
        }
    }
}

#[inline(always)]
fn parity_and(a: &[u64], b: &[u64]) -> u32 {
    let mut acc = 0u64;
    for (&x, &y) in a.iter().zip(b) {
        acc ^= x & y;
    }
    acc.count_ones() & 1
}

/// One perturbation operator in the tableau basis, bit-packed over `[syndrome | logical]`.
#[derive(Debug, Clone)]
struct PackedOp {
    cell: i32,
    /// Tag-word increment recording the variable this operator is linear in; zero when
    /// there is a single expansion variable.
    exponent: u64,
    /// Integer numerator of the coefficient over the common denominator.
    num: i128,
    /// Quarter turns of the decomposition phase.
    phase: u8,
    /// Destabilizer and logical-X flips.
    flip: Key,
    /// Sign mask: stabilizer bits against the syndrome, logical-Z bits against the logicals.
    sign: Key,
    /// `H₀` terms whose excitation this operator toggles: `(dep mask, sign flip, cost)`.
    affected: Vec<usize>,
    /// Tag-word bits acting with this operator sets (see [`Marks`]).
    marks: u64,
}

#[derive(Debug, Clone)]
struct PackedTerm {
    /// Index into [`StripModel::h0`].
    term_index: usize,
    dep: Key,
    sign_flip: bool,
    cost: i64,
}

/// The strip's dynamics, ready for the vacuum-amplitude search.
#[derive(Debug, Clone)]
struct Dynamics {
    words: usize,
    rank: usize,
    n_logical: usize,
    ops: Vec<PackedOp>,
    terms: Vec<PackedTerm>,
    denominator: i128,
    epsilon_0: i64,
    e_ref: i64,
}

impl Dynamics {
    fn new(strip: &StripModel, n_vars: usize) -> Result<(Self, DeltaQRule), ClusterError> {
        if n_vars > MAX_VARS {
            return Err(ClusterError::Unsupported(format!(
                "{n_vars} expansion variables (at most {MAX_VARS})"
            )));
        }
        let rule = DeltaQRule::from_weighted_terms(strip.n_qubits, &strip.h0)
            .map_err(ClusterError::Stabilizer)?;
        let tab = rule.tableau();
        let rank = tab.rank();
        // One spare word after the state bits: no operator touches it, so a search can tag
        // each state with the root it descends from.
        let words = (rank + tab.n_logical()).div_ceil(64) + 1;
        if rule.energy_q(&rule.zero_state()) != 0 {
            return Err(ClusterError::Stabilizer(
                "the terms cannot all be satisfied at once (frustrated)".to_string(),
            ));
        }

        let mut denominator = BigInt::one();
        for op in &strip.v {
            let d = BigInt::from(op.coeff.denom().clone());
            denominator = num_integer::Integer::lcm(&denominator, &d);
        }
        let denominator = denominator
            .to_i128()
            .ok_or_else(|| ClusterError::Overflow("perturbation denominators".to_string()))?;

        let terms: Vec<PackedTerm> = rule
            .terms()
            .iter()
            .map(|rel| {
                let mut dep = smallvec![0u64; words];
                pack(&rel.dep_mask, words, 0, &mut dep);
                PackedTerm {
                    term_index: rel.term_index,
                    dep,
                    sign_flip: rel.sign_flip,
                    cost: rel.cost,
                }
            })
            .collect();

        let fault = crate::fault::armed();
        // A lost generator is counted among those some perturbation operator flips.
        let lost_generator = match fault {
            Some(crate::fault::Fault::MissingGenerator(nth)) => {
                let mut flipped = vec![false; rank];
                for op in &strip.v {
                    let dec = tab.decompose_phased(op.phase, &op.word);
                    for (slot, bit) in flipped.iter_mut().zip(&dec.destabilizer_bits) {
                        *slot |= *bit;
                    }
                }
                flipped
                    .iter()
                    .enumerate()
                    .filter(|(_, f)| **f)
                    .map(|(i, _)| i)
                    .nth(nth)
            }
            _ => None,
        };
        let mut ops = Vec::with_capacity(strip.v.len());
        for op in &strip.v {
            let mut dec = match fault {
                Some(crate::fault::Fault::PauliPhaseEntry) => {
                    weyl_canonical::symplectic::fault::with_wrong_zx_entry(|| {
                        tab.decompose_phased(op.phase, &op.word)
                    })
                }
                _ => tab.decompose_phased(op.phase, &op.word),
            };
            if let Some(bit) = lost_generator.and_then(|g| dec.destabilizer_bits.get_mut(g)) {
                *bit = false;
            }
            let mut flip = smallvec![0u64; words];
            pack(&dec.destabilizer_bits, words, 0, &mut flip);
            pack(&dec.logical_x_bits, words, rank, &mut flip);
            let mut sign = smallvec![0u64; words];
            pack(&dec.stabilizer_bits, words, 0, &mut sign);
            pack(&dec.logical_z_bits, words, rank, &mut sign);
            if dec.logical_x_bits.iter().any(|&b| b) && dec.destabilizer_bits.iter().all(|&b| !b) {
                return Err(ClusterError::Degenerate(format!(
                    "`{}` acts within the ground space of the strip",
                    op.template
                )));
            }
            let affected = terms
                .iter()
                .enumerate()
                .filter(|(_, t)| parity_and(&t.dep, &flip) == 1)
                .map(|(i, _)| i)
                .collect();
            let scale = BigInt::from(denominator) / BigInt::from(op.coeff.denom().clone());
            let num = (op.coeff.numer() * scale)
                .to_i128()
                .ok_or_else(|| ClusterError::Overflow("perturbation numerator".to_string()))?;
            ops.push(PackedOp {
                cell: op.cell,
                exponent: if n_vars > 1 {
                    1u64 << (EXP_SHIFT + EXP_BITS * op.var as u32)
                } else {
                    0
                },
                num,
                phase: dec.phase.quarter_turns(),
                flip,
                sign,
                affected,
                marks: 0,
            });
        }
        Ok((
            Self {
                words,
                rank,
                n_logical: tab.n_logical(),
                ops,
                terms,
                denominator,
                epsilon_0: rule.epsilon_0(),
                e_ref: rule.e_ref(),
            },
            rule,
        ))
    }

    fn zero_key(&self) -> Key {
        smallvec![0u64; self.words]
    }

    /// `s` with its tag word set to `tag`.
    fn tagged(&self, s: &[u64], tag: u64) -> Key {
        let mut out = Key::from_slice(s);
        out[self.words - 1] = tag;
        out
    }

    /// The same dynamics restricted to the operators `ops`, in coordinates where `base` is
    /// the zero state and only the bits those operators can flip are kept.
    ///
    /// Bits no selected operator flips are constant along every path from `base`; their
    /// effect on signs and on which terms are excited is folded into the operators' phases
    /// and the terms' sign flips. `H₀` terms no selected operator toggles are dropped. The
    /// operators `marks` selects leave their bits in the tag word of every state they
    /// produce.
    fn compact(&self, base: &[u64], ops: &[usize], marks: Marks) -> (Dynamics, Projection) {
        let state_words = self.words - 1;
        let mut active_mask = vec![0u64; state_words];
        for &o in ops {
            for (m, f) in active_mask.iter_mut().zip(self.ops[o].flip.iter()) {
                *m |= f;
            }
        }
        let active: Vec<usize> = (0..self.rank + self.n_logical)
            .filter(|&j| active_mask[j / 64] >> (j % 64) & 1 == 1)
            .collect();
        let rank = active.iter().filter(|&&j| j < self.rank).count();
        let words = active.len().div_ceil(64) + 1;
        let gather = |mask: &[u64]| -> Key {
            let mut out: Key = smallvec![0u64; words];
            for (i, &j) in active.iter().enumerate() {
                if mask[j / 64] >> (j % 64) & 1 == 1 {
                    out[i / 64] |= 1u64 << (i % 64);
                }
            }
            out
        };
        let mut term_map: Vec<Option<usize>> = vec![None; self.terms.len()];
        let mut terms = Vec::new();
        for &o in ops {
            for &t in &self.ops[o].affected {
                if term_map[t].is_none() {
                    term_map[t] = Some(terms.len());
                    let term = &self.terms[t];
                    terms.push(PackedTerm {
                        term_index: term.term_index,
                        dep: gather(&term.dep),
                        sign_flip: self.excited(t, base),
                        cost: term.cost,
                    });
                }
            }
        }
        let ops = ops
            .iter()
            .enumerate()
            .map(|(i, &o)| {
                let op = &self.ops[o];
                let base_sign = parity_and(&op.sign[..state_words], &base[..state_words]) as u8;
                PackedOp {
                    cell: op.cell,
                    exponent: op.exponent,
                    num: op.num,
                    phase: (op.phase + 2 * base_sign) & 3,
                    flip: gather(&op.flip),
                    sign: gather(&op.sign),
                    affected: op
                        .affected
                        .iter()
                        .map(|&t| term_map[t].expect("affected term kept"))
                        .collect(),
                    marks: match marks {
                        Marks::None => 0,
                        Marks::CellZero if op.cell == 0 => USED_CELL_ZERO,
                        Marks::CellZero => 0,
                        Marks::Each => 1 << (MARK_SHIFT + i as u32),
                    },
                }
            })
            .collect();
        (
            Dynamics {
                words,
                rank,
                n_logical: active.len() - rank,
                ops,
                terms,
                denominator: self.denominator,
                epsilon_0: self.epsilon_0,
                e_ref: self.e_ref,
            },
            Projection {
                active,
                active_mask,
                base: Key::from_slice(&base[..state_words]),
                words,
            },
        )
    }

    fn excited(&self, t: usize, s: &[u64]) -> bool {
        let term = &self.terms[t];
        term.sign_flip ^ (parity_and(&term.dep, s) == 1)
    }

    /// `ΔQ` of applying operator `o` to `|s⟩`.
    fn delta_q(&self, o: usize, s: &[u64]) -> i64 {
        let mut dq = 0i64;
        for &t in &self.ops[o].affected {
            let c = self.terms[t].cost;
            dq += if self.excited(t, s) { -c } else { c };
        }
        dq
    }

    /// Whether operators `a` and `b` act on each other: they anticommute, or they toggle a
    /// common `H₀` term (so the `ΔQ` of one depends on whether the other has acted).
    fn interacts(&self, a: usize, b: usize) -> bool {
        let (x, y) = (&self.ops[a], &self.ops[b]);
        parity_and(&x.flip, &y.sign) != parity_and(&y.flip, &x.sign)
            || x.affected.iter().any(|t| y.affected.contains(t))
    }

    /// Syndrome and logical flips, followed by the root/monomial tag update, written into `out`.
    #[inline]
    fn next_state_into(&self, op: &PackedOp, s: &[u64], out: &mut Key) {
        let bare = self.words - 1;
        let tag = (s[bare] | op.marks) + op.exponent;
        out.resize(self.words, 0);
        for i in 0..bare {
            out[i] = s[i] ^ op.flip[i];
        }
        out[bare] = tag;
    }

    fn is_vacuum_syndrome(&self, s: &[u64]) -> bool {
        let full = self.rank / 64;
        let mask = (1u64 << (self.rank % 64)) - 1;
        s[..full].iter().all(|&w| w == 0) && s[full] & mask == 0
    }

    /// Only syndrome bits affect distance to a seed in the projected search.
    fn syndrome_part(&self, s: &[u64]) -> Key {
        let mut key = Key::from_slice(&s[..self.rank.div_ceil(64)]);
        let tail = self.rank % 64;
        if tail != 0 {
            *key.last_mut().unwrap() &= (1u64 << tail) - 1;
        }
        key
    }

    /// The basis state (logical bits zero) in which exactly the `H₀` term `t` is excited,
    /// if the stabilizer relations allow a single excitation of it.
    fn single_excitation(&self, t: usize) -> Option<Key> {
        // Solve dep · s = e_t over GF(2); rows are the terms, augmented by the target bit.
        let n = self.rank;
        let w = self.words;
        let mut rows: Vec<(Vec<u64>, bool)> = self
            .terms
            .iter()
            .enumerate()
            .map(|(i, term)| (term.dep.to_vec(), (i == t) ^ term.sign_flip))
            .collect();
        let mut pivots: Vec<(usize, usize)> = Vec::new();
        let mut r = 0;
        for col in 0..n {
            let bit = |row: &Vec<u64>| row[col / 64] >> (col % 64) & 1 == 1;
            let Some(p) = (r..rows.len()).find(|&i| bit(&rows[i].0)) else {
                continue;
            };
            rows.swap(r, p);
            let (pr, pb) = rows[r].clone();
            for (i, row) in rows.iter_mut().enumerate() {
                if i != r && bit(&row.0) {
                    for k in 0..w {
                        row.0[k] ^= pr[k];
                    }
                    row.1 ^= pb;
                }
            }
            pivots.push((r, col));
            r += 1;
        }
        if rows[r..].iter().any(|(_, b)| *b) {
            return None;
        }
        let mut s = smallvec![0u64; w];
        for (row, col) in pivots {
            if rows[row].1 {
                s[col / 64] |= 1u64 << (col % 64);
            }
        }
        Some(s)
    }
}

/// The change of coordinates made by [`Dynamics::compact`].
struct Projection {
    /// Full-layout bit of each compact bit.
    active: Vec<usize>,
    active_mask: Vec<u64>,
    base: Key,
    words: usize,
}

impl Projection {
    /// The compact key (tag zero) of a full-layout state, or `None` when the state differs
    /// from the base in a bit the selected operators never flip, so that no path reaches it.
    fn project(&self, full: &[u64]) -> Option<Key> {
        let mut out: Key = smallvec![0u64; self.words];
        for (w, mask) in self.active_mask.iter().enumerate() {
            if (full[w] ^ self.base[w]) & !mask != 0 {
                return None;
            }
        }
        for (i, &j) in self.active.iter().enumerate() {
            if (full[j / 64] ^ self.base[j / 64]) >> (j % 64) & 1 == 1 {
                out[i / 64] |= 1u64 << (i % 64);
            }
        }
        Some(out)
    }
}

/// Graph distances to a set of seed states under single operators of a cluster, on states
/// with their logical bits dropped, complete for every state at distance at most `radius`.
///
/// Dropping the logical bits can only shorten a distance, so pruning with it never discards
/// a state that could still reach a seed or one of its logical images.
struct Ball {
    dist: FxHashMap<Key, u32>,
    radius: u32,
}

impl Ball {
    fn build(dyn_: &Dynamics, seeds: &[Key], want: u32, cap: usize) -> Self {
        // XOR commutes with projection onto the syndrome bits. Operators with
        // identical projected flips therefore give the same distance-graph edge.
        let mut flips: Vec<_> = dyn_
            .ops
            .iter()
            .map(|op| dyn_.syndrome_part(&op.flip))
            .collect();
        flips.sort_unstable();
        flips.dedup();
        let mut dist: FxHashMap<Key, u32> = FxHashMap::default();
        let mut frontier: Vec<Key> = Vec::new();
        for s in seeds {
            let seed = dyn_.syndrome_part(s);
            if dist.insert(seed.clone(), 0).is_none() {
                frontier.push(seed);
            }
        }
        let mut radius = 0;
        while radius < want {
            let mut next = Vec::new();
            for s in &frontier {
                for flip in &flips {
                    let mut key = s.clone();
                    for (word, flip) in key.iter_mut().zip(flip) {
                        *word ^= flip;
                    }
                    if let std::collections::hash_map::Entry::Vacant(slot) = dist.entry(key) {
                        next.push(slot.key().clone());
                        slot.insert(radius + 1);
                    }
                }
                if dist.len() > cap {
                    // Level `radius + 1` is incomplete; keep only what is exact.
                    dist.retain(|_, d| *d <= radius);
                    return Self { dist, radius };
                }
            }
            radius += 1;
            frontier = next;
            if frontier.is_empty() {
                radius = want;
            }
        }
        Self { dist, radius }
    }

    /// Whether `s` provably needs more than `remaining` operators to reach a seed.
    fn too_far(&self, dyn_: &Dynamics, s: &[u64], remaining: u32) -> bool {
        // All stored distances are at most radius. A larger allowance cannot prune.
        if remaining > self.radius {
            return false;
        }
        let words = dyn_.rank.div_ceil(64);
        let found = if dyn_.n_logical == 0 || dyn_.rank.is_multiple_of(64) {
            self.dist.get(&s[..words])
        } else {
            self.dist.get(&dyn_.syndrome_part(s))
        };
        found.is_none_or(|&distance| distance > remaining)
    }
}

// =============================================================================
// Trie of reversed coefficient sequences
// =============================================================================

struct TrieNode {
    children: Vec<(i32, usize)>,
    /// `D_k · C(m) · ε₀^{1−k} mod p_i` for the sequence ending here.
    leaf: Option<Vec<u64>>,
}

fn build_trie(
    entries: &[(Vec<i32>, Rational)],
    scale: &Rational,
    bound: &PriorBound,
    moduli: &[u64],
) -> Result<Vec<TrieNode>, ClusterError> {
    let mut nodes = vec![TrieNode {
        children: Vec::new(),
        leaf: None,
    }];
    for (m, c) in entries {
        let mut at = 0;
        for &n in m.iter().rev() {
            at = match nodes[at].children.iter().find(|(k, _)| *k == n) {
                Some(&(_, child)) => child,
                None => {
                    nodes.push(TrieNode {
                        children: Vec::new(),
                        leaf: None,
                    });
                    let child = nodes.len() - 1;
                    nodes[at].children.push((n, child));
                    child
                }
            };
        }
        let s = c * scale;
        let residues = moduli
            .iter()
            .map(|&p| bound.scaled_residue(&s, p))
            .collect::<Result<Vec<_>, _>>()?;
        nodes[at].leaf = Some(residues);
    }
    Ok(nodes)
}

fn residue_i128(v: i128, p: u64) -> u64 {
    v.rem_euclid(p as i128) as u64
}

/// Work counters of one evaluation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalStats {
    pub trie_nodes: u64,
    pub transitions: u64,
    pub states_peak: u64,
    pub ball_states: u64,
    pub ball_radius: u32,
    pub wall_ms_per_order: Vec<u64>,
    /// Terms pushed through the term-stream kernel ([`Shard::ByClusterLength`]).
    #[serde(default)]
    pub stream_terms: u64,
    /// Bytes of sorted runs the term-stream kernel spilled.
    #[serde(default)]
    pub spill_bytes: u64,
    /// Time spent normalizing term streams.
    #[serde(default)]
    pub normalize_ms: u64,
    /// Clusters evaluated (one-particle block).
    #[serde(default)]
    pub segments: u32,
}

impl EvalStats {
    /// Add the work counters of a part of the evaluation (not its per-order timings).
    pub fn absorb(&mut self, part: &EvalStats) {
        self.trie_nodes += part.trie_nodes;
        self.transitions += part.transitions;
        self.states_peak = self.states_peak.max(part.states_peak);
        self.ball_states = self.ball_states.max(part.ball_states);
        self.ball_radius = self.ball_radius.max(part.ball_radius);
        self.stream_terms += part.stream_terms;
        self.spill_bytes += part.spill_bytes;
        self.normalize_ms += part.normalize_ms;
        self.segments += part.segments;
    }
}

/// How the per-order work of the one-particle block is cut up. Every choice gives the
/// same series; they differ in peak memory and in what can run side by side.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Shard {
    /// One search per order on the shortest segment, counting only the operator sequences
    /// that use its first cell: the difference of the two segments in one pass.
    #[default]
    Linked,
    /// One shard per cluster length: the segment and the segment a cell
    /// shorter are evaluated separately, streamed as KIR terms with weights `+1` and `−1`,
    /// and subtracted by the term-stream kernel in the prime fields.
    ByClusterLength,
}

/// Scheduling choices of an evaluation. None of them changes a coefficient.
#[derive(Debug, Clone, Default)]
pub struct EvalOpts {
    /// Stop at the last complete order once this instant has passed.
    pub deadline: Option<Instant>,
    /// Reconstruct every order from at least this many primes (never fewer than the
    /// a-priori bound requires, and never fewer than [`weyl_num::MIN_PRIMES`]).
    pub min_primes: usize,
    pub shard: Shard,
    /// Memory the state search and the term-stream kernel may use; beyond it the search
    /// fails with [`ClusterError::Memory`] and the kernel spills.
    pub mem_bytes: Option<u64>,
    /// Worker threads; default: all cores.
    pub threads: Option<usize>,
    /// Where the term-stream kernel spills sorted runs.
    pub spill: Option<std::path::PathBuf>,
    /// Evaluate every translation class without point-group orbit reduction (control check).
    pub unreduced: bool,
}

impl EvalOpts {
    pub fn until(deadline: Option<Instant>) -> Self {
        Self {
            deadline,
            ..Self::default()
        }
    }

    pub(crate) fn workers(&self) -> usize {
        self.threads
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
            .max(1)
    }
}

/// Which block of the effective Hamiltonian is being evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// `⟨0|H_eff|0⟩` per unit cell of a ring: the first operator is pinned to cell 0
    /// (translation invariance).
    Vacuum,
    /// `⟨0|H_eff|0⟩` of an open cluster of operators, every operator free.
    VacuumCluster,
    /// `⟨δ|H_eff|0⟩` between one-particle states.
    OneParticle,
}

/// Residues of the accumulated matrix elements, and the work done to get them.
struct Acc {
    /// `[target · n_primes + prime]`.
    re: Vec<u64>,
    im: Vec<u64>,
    /// Final states outside the target set: residues of their amplitudes (real, then
    /// imaginary). A nonzero entry means `H_eff` leaves the block being evaluated.
    stray: FxHashMap<Key, Vec<u64>>,
    stats: EvalStats,
}

impl Acc {
    fn new(len: usize) -> Self {
        Self {
            re: vec![0; len],
            im: vec![0; len],
            stray: FxHashMap::default(),
            stats: EvalStats::default(),
        }
    }

    fn merge(&mut self, other: Acc, moduli: &[u64]) {
        let np = moduli.len();
        for (i, (r, m)) in other.re.iter().zip(&other.im).enumerate() {
            let p = moduli[i % np];
            self.re[i] = (self.re[i] + r) % p;
            self.im[i] = (self.im[i] + m) % p;
        }
        for (k, v) in other.stray {
            match self.stray.get_mut(&k) {
                Some(mine) => {
                    for (i, x) in v.iter().enumerate() {
                        let p = moduli[i % np];
                        mine[i] = (mine[i] + x) % p;
                    }
                }
                None => {
                    self.stray.insert(k, v);
                }
            }
        }
        self.stats.trie_nodes += other.stats.trie_nodes;
        self.stats.transitions += other.stats.transitions;
        self.stats.states_peak = self.stats.states_peak.max(other.stats.states_peak);
    }
}

/// A subtree of the search handed to a worker thread.
struct Task {
    node: usize,
    depth: u32,
    states: FxHashMap<Key, Gauss>,
}

/// One recursive position in the trie and the live state maps it owns.
struct SearchState<'a> {
    node: usize,
    depth: u32,
    states: &'a FxHashMap<Key, Gauss>,
    live: u64,
}

struct Search<'a> {
    dyn_: &'a Dynamics,
    ball: &'a Ball,
    trie: &'a [TrieNode],
    order: u32,
    allowed: &'a [i32],
    moduli: &'a [u64],
    targets: &'a FxHashMap<Key, usize>,
    mode: Mode,
    deadline: Option<Instant>,
    timed_out: &'a AtomicBool,
    /// Depth at which subtrees are queued instead of searched.
    split_depth: u32,
    workers: usize,
    /// Bytes all workers together may hold in live state maps.
    mem_limit: Option<u64>,
    /// Count only final states whose tag word carries all of these bits; the others are
    /// neither targets nor strays.
    required: u64,
    /// One more than the largest target index.
    slots: usize,
    /// Index of each monomial of this order by its tag-word bits; a single entry `0 → 0`
    /// when there is one expansion variable.
    monos: &'a FxHashMap<u64, usize>,
}

impl Search<'_> {
    /// Bytes one state of a level's map takes: key words, amplitude, table overhead.
    fn state_bytes(&self) -> u64 {
        self.dyn_.words as u64 * 8 + 32 + 24
    }

    fn run(
        &self,
        acc: &mut Acc,
        state: SearchState<'_>,
        mut queue: Option<&mut Vec<Task>>,
    ) -> Result<(), ClusterError> {
        let SearchState {
            node,
            depth,
            states,
            live,
        } = state;
        if self.timed_out.load(Ordering::Relaxed) {
            return Ok(());
        }
        acc.stats.trie_nodes += 1;
        if acc.stats.trie_nodes.is_multiple_of(256)
            && self.deadline.is_some_and(|d| Instant::now() > d)
        {
            self.timed_out.store(true, Ordering::Relaxed);
            return Ok(());
        }
        let np = self.moduli.len();
        if let Some(leaf) = &self.trie[node].leaf {
            let tag_word = self.dyn_.words - 1;
            let n_mono = self.monos.len();
            for (s, amp) in states {
                // Targets are keyed without the monomial; it selects the output slot.
                let exps = s[tag_word] & EXP_MASK;
                let found = if exps == 0 {
                    self.targets.get(s)
                } else {
                    let mut bare = s.clone();
                    bare[tag_word] &= !EXP_MASK;
                    self.targets.get(&bare)
                };
                match found {
                    Some(&ti) => {
                        let mi = *self.monos.get(&exps).expect("monomial of this order");
                        for (i, &p) in self.moduli.iter().enumerate() {
                            let j = (ti * n_mono + mi) * np + i;
                            acc.re[j] =
                                (acc.re[j] + mul_mod_u64(leaf[i], residue_i128(amp.re, p), p)) % p;
                            acc.im[j] =
                                (acc.im[j] + mul_mod_u64(leaf[i], residue_i128(amp.im, p), p)) % p;
                        }
                    }
                    None if s[tag_word] & self.required != self.required => {}
                    None => {
                        let slot = acc
                            .stray
                            .entry(s.clone())
                            .or_insert_with(|| vec![0; 2 * np]);
                        for (i, &p) in self.moduli.iter().enumerate() {
                            slot[i] =
                                (slot[i] + mul_mod_u64(leaf[i], residue_i128(amp.re, p), p)) % p;
                            slot[np + i] = (slot[np + i]
                                + mul_mod_u64(leaf[i], residue_i128(amp.im, p), p))
                                % p;
                        }
                    }
                }
            }
        }
        let children = &self.trie[node].children;
        if children.is_empty() {
            return Ok(());
        }
        let remaining = self.order.saturating_sub(depth + 1);
        // Each transition is computed once and routed to the child whose `T_n` keeps it.
        let mut next: Vec<FxHashMap<Key, Gauss>> = vec![FxHashMap::default(); children.len()];
        let mut scratch = Key::with_capacity(self.dyn_.words);
        for (s, amp) in states {
            for (o, op) in self.dyn_.ops.iter().enumerate() {
                if self.mode == Mode::Vacuum && depth == 0 && op.cell != 0 {
                    continue;
                }
                acc.stats.transitions += 1;
                // Route on ΔQ first: most transitions have no child and need no new state.
                let dq = self.dyn_.delta_q(o, s);
                let Some(slot) = children.iter().position(|&(n, _)| i64::from(n) == dq) else {
                    if !self.allowed.iter().any(|&a| i64::from(a) == dq) {
                        return Err(ClusterError::SelectionRule {
                            delta_q: dq,
                            allowed: self.allowed.to_vec(),
                        });
                    }
                    continue;
                };
                self.dyn_.next_state_into(op, s, &mut scratch);
                if self.mode != Mode::OneParticle
                    && self.dyn_.is_vacuum_syndrome(&scratch)
                    && scratch[..self.dyn_.words - 1].iter().any(|&w| w != 0)
                {
                    return Err(ClusterError::Degenerate(
                        "an operator sequence connects the vacuum to another ground state of the strip".to_string(),
                    ));
                }
                // After the last operator `Q` is back at its initial value, so every state
                // that arrives is a final state of the block or a stray: nothing to prune.
                if remaining > 0 && self.ball.too_far(self.dyn_, &scratch, remaining) {
                    continue;
                }
                let unused = self.required & !scratch[self.dyn_.words - 1];
                if unused.count_ones() > remaining {
                    continue;
                }
                let q = (op.phase + 2 * parity_and(&op.sign, s) as u8) & 3;
                let contrib = amp
                    .times(q, op.num)
                    .ok_or_else(|| ClusterError::Overflow("amplitude".to_string()))?;
                if let Some(entry) = next[slot].get_mut(&scratch) {
                    *entry = entry
                        .add(contrib)
                        .ok_or_else(|| ClusterError::Overflow("amplitude".to_string()))?;
                } else {
                    next[slot].insert(scratch.clone(), contrib);
                }
            }
        }
        // All sibling maps coexist initially. Each recursive search releases its map on
        // return, while maps handed to the queue stay alive and remain accounted for.
        let state_bytes = self.state_bytes();
        let mut held = live + next.iter().map(|m| m.len() as u64).sum::<u64>() * state_bytes;
        for (slot, mut states) in next.into_iter().enumerate() {
            let before = states.len() as u64;
            states.retain(|_, a| !a.is_zero());
            held -= (before - states.len() as u64) * state_bytes;
            if states.is_empty() {
                continue;
            }
            if let Some(limit) = self.mem_limit {
                let needed = held.saturating_mul(self.workers as u64);
                if needed > limit {
                    return Err(ClusterError::Memory {
                        needed_bytes: needed,
                        limit_bytes: limit,
                    });
                }
            }
            acc.stats.states_peak = acc.stats.states_peak.max(states.len() as u64);
            if depth + 1 == self.split_depth
                && let Some(tasks) = queue.as_deref_mut()
            {
                tasks.push(Task {
                    node: children[slot].1,
                    depth: depth + 1,
                    states,
                });
                continue;
            }
            self.run(
                acc,
                SearchState {
                    node: children[slot].1,
                    depth: depth + 1,
                    states: &states,
                    live: held,
                },
                queue.as_deref_mut(),
            )?;
            held -= states.len() as u64 * state_bytes;
            if self.timed_out.load(Ordering::Relaxed) {
                return Ok(());
            }
        }
        Ok(())
    }

    /// Search the whole trie from `roots`. The top of the trie is expanded on this thread and
    /// its subtrees are distributed over worker threads; residues add commutatively, so the
    /// result does not depend on the number of threads. `None` when the deadline passed.
    fn evaluate(&self, roots: &FxHashMap<Key, Gauss>) -> Result<Option<Acc>, ClusterError> {
        let len = self.slots * self.monos.len() * self.moduli.len();
        let mut acc = Acc::new(len);
        let mut tasks = Vec::new();
        self.run(
            &mut acc,
            SearchState {
                node: 0,
                depth: 0,
                states: roots,
                live: 0,
            },
            Some(&mut tasks),
        )?;
        if !tasks.is_empty() {
            let workers = self.workers.min(tasks.len());
            let cursor = AtomicUsize::new(0);
            // Start the largest frontiers first. Keep the trie order as the
            // error priority so scheduling cannot change the reported failure.
            let mut order: Vec<_> = (0..tasks.len()).collect();
            order.sort_by_key(|&i| std::cmp::Reverse(tasks[i].states.len()));
            let order = &order;
            let tasks = &tasks;
            let cursor = &cursor;
            let parts: Vec<(Acc, Option<(usize, ClusterError)>)> = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        scope.spawn(move || {
                            let mut part = Acc::new(len);
                            let mut first_err: Option<(usize, ClusterError)> = None;
                            loop {
                                let next = cursor.fetch_add(1, Ordering::Relaxed);
                                let Some(&i) = order.get(next) else { break };
                                let task = &tasks[i];
                                let live = task.states.len() as u64 * self.state_bytes();
                                if let Err(e) = self.run(
                                    &mut part,
                                    SearchState {
                                        node: task.node,
                                        depth: task.depth,
                                        states: &task.states,
                                        live,
                                    },
                                    None,
                                ) && first_err.as_ref().is_none_or(|(j, _)| i < *j)
                                {
                                    first_err = Some((i, e));
                                }
                            }
                            (part, first_err)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("cluster worker panicked"))
                    .collect()
            });
            let mut first_err: Option<(usize, ClusterError)> = None;
            for (part, err) in parts {
                acc.merge(part, self.moduli);
                if let Some((i, e)) = err
                    && first_err.as_ref().is_none_or(|(j, _)| i < *j)
                {
                    first_err = Some((i, e));
                }
            }
            if let Some((_, e)) = first_err {
                return Err(e);
            }
        }
        Ok((!self.timed_out.load(Ordering::Relaxed)).then_some(acc))
    }
}

/// The strip the expansion runs on, with what was established about the integer parameters.
struct Prepared {
    /// `models[0]` is the strip the expansion runs on.
    models: Vec<(StripModel, Dynamics)>,
    e_ref: Vec<(BTreeMap<SmolStr, i64>, i64)>,
    /// Cost in quanta of every `H₀` term at each of [`test_assignments`]: what tells a
    /// particle that costs one quantum for every value of the integers from one that does
    /// so only at the value being evaluated.
    costs_by_assignment: Vec<Vec<i64>>,
    /// Upper bound on `(number of operators) · (largest numerator)`: every amplitude of
    /// order `k` is at most this to the power `k`.
    per_factor: num_bigint::BigUint,
    n_vars: usize,
}

fn prepare(
    sir: &SirModel,
    lattice: &Lattice,
    roles: &ParamRoles,
    size: StripSize,
    max_order: u32,
) -> Result<Prepared, ClusterError> {
    prepare_within(sir, lattice, roles, size, max_order, usize::MAX)
}

/// [`prepare`] for evaluations that never search more than `cluster_ops` operators at once,
/// which is what bounds the number of paths.
fn prepare_within(
    sir: &SirModel,
    lattice: &Lattice,
    roles: &ParamRoles,
    size: StripSize,
    max_order: u32,
    cluster_ops: usize,
) -> Result<Prepared, ClusterError> {
    let n_vars = roles.vars.len();
    if max_order >= 1 << EXP_BITS {
        return Err(ClusterError::Unsupported(format!(
            "order {max_order} (at most {})",
            (1u32 << EXP_BITS) - 1
        )));
    }
    let assignments = test_assignments(roles);
    let mut tested = Vec::new();
    for a in &assignments {
        let strip = StripModel::instantiate(sir, lattice, roles, a, size)?;
        let (dyn_, _) = Dynamics::new(&strip, n_vars)?;
        tested.push((strip, dyn_));
    }
    let costs_by_assignment: Vec<Vec<i64>> = tested
        .iter()
        .map(|(_, d)| d.terms.iter().map(|t| t.cost).collect())
        .collect();
    let (models, e_ref) = match &roles.fixed {
        // Fixed integers: expand at that point; nothing needs to be independent of them.
        Some(at) => {
            let strip = StripModel::instantiate(sir, lattice, roles, at, size)?;
            let (dyn_, _) = Dynamics::new(&strip, n_vars)?;
            let e_ref = vec![(at.clone(), dyn_.e_ref)];
            (vec![(strip, dyn_)], e_ref)
        }
        None => {
            for (i, a) in assignments.iter().enumerate().skip(1) {
                check_parameter_independence(roles, &tested[0], &tested[i], a)?;
            }
            let e_ref = assignments
                .iter()
                .zip(&tested)
                .map(|(a, (_, d))| (a.clone(), d.e_ref))
                .collect();
            (tested, e_ref)
        }
    };
    let dyn_ = &models[0].1;
    let max_num = dyn_
        .ops
        .iter()
        .map(|o| o.num.unsigned_abs())
        .max()
        .unwrap_or(1);
    // Every amplitude is a sum of at most n_ops^k paths of modulus max_num^k.
    let per_factor = num_bigint::BigUint::from(dyn_.ops.len().min(cluster_ops) as u64)
        * num_bigint::BigUint::from(max_num);
    if per_factor.bits() * u64::from(max_order) >= 120 {
        return Err(ClusterError::Overflow(format!(
            "amplitudes up to ({per_factor})^{max_order} exceed 120 bits"
        )));
    }
    Ok(Prepared {
        models,
        e_ref,
        costs_by_assignment,
        per_factor,
        n_vars,
    })
}

/// The strip the selection rule is read off: the model on the strip of a second-order
/// expansion, at the integer values of `roles` (its fixed point, or the base assignment).
pub fn selection_strip(
    sir: &SirModel,
    lattice: &Lattice,
    roles: &ParamRoles,
) -> Result<StripModel, ClusterError> {
    let size = StripSize::for_order(sir, roles, 2);
    let at = roles
        .fixed
        .clone()
        .unwrap_or_else(|| test_assignments(roles).swap_remove(0));
    StripModel::instantiate(sir, lattice, roles, &at, size)
}

/// The weight of an `H₀` term of [`selection_strip`] as a function of the positive-integer
/// parameters: `constant + Σ_i linear[i] · integers[i]`, relative to the phase the term
/// has on that strip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffineWeight {
    pub constant: i64,
    pub linear: Vec<i64>,
}

fn signed_weights(strip: &StripModel, base: &StripModel) -> Result<Vec<i64>, ClusterError> {
    let differs = || {
        ClusterError::ParameterDependence(
            "the unperturbed terms change with an integer parameter".to_string(),
        )
    };
    if strip.h0.len() != base.h0.len() {
        return Err(differs());
    }
    strip
        .h0
        .iter()
        .zip(&base.h0)
        .map(|(term, reference)| {
            let weight = i64::try_from(term.weight)
                .map_err(|_| ClusterError::Overflow("an unperturbed weight".to_string()))?;
            if term.word != reference.word {
                Err(differs())
            } else if term.phase == reference.phase {
                Ok(weight)
            } else if term.phase == reference.phase.neg() {
                Ok(-weight)
            } else {
                Err(differs())
            }
        })
        .collect()
}

/// [`selection_strip`] with the weight of every `H₀` term as a function of the
/// positive-integer parameters `roles.integers`. With the integers fixed by the expansion
/// the weights are constants. Otherwise every monomial of an unperturbed coefficient must
/// be of total degree at most one in the integers, so that the weights are affine and are
/// determined by the strips with all integers at one and with one of them at two; the strip
/// with all integers at three is compared with what they predict.
pub fn selection_weights(
    sir: &SirModel,
    lattice: &Lattice,
    roles: &ParamRoles,
) -> Result<(StripModel, Vec<AffineWeight>), ClusterError> {
    let strip = selection_strip(sir, lattice, roles)?;
    let own = signed_weights(&strip, &strip)?;
    let constant = |weights: Vec<i64>, n: usize| {
        weights
            .into_iter()
            .map(|constant| AffineWeight {
                constant,
                linear: vec![0; n],
            })
            .collect()
    };
    if roles.fixed.is_some() || roles.integers.is_empty() {
        let n = roles.integers.len();
        return Ok((strip, constant(own, n)));
    }
    for t in &sir.terms {
        for (mono, _) in &t.coeff.terms {
            if mono
                .keys()
                .any(|v| roles.zeroed.contains(v) || roles.vars.contains(v))
            {
                continue;
            }
            let degree: u32 = roles
                .integers
                .iter()
                .map(|p| mono.get(p).copied().unwrap_or(0))
                .sum();
            if degree > 1 {
                return Err(ClusterError::Coefficient {
                    template: t.name.clone(),
                    reason: "the unperturbed weight is not affine in the integer parameters"
                        .to_string(),
                });
            }
        }
    }
    let size = StripSize::for_order(sir, roles, 2);
    let overflow = || ClusterError::Overflow("an unperturbed weight".to_string());
    let mut weights = constant(own.clone(), roles.integers.len());
    for (i, assignment) in test_assignments(roles).iter().enumerate().skip(1) {
        let shifted = StripModel::instantiate(sir, lattice, roles, assignment, size)?;
        for (weight, (at_two, at_one)) in weights
            .iter_mut()
            .zip(signed_weights(&shifted, &strip)?.iter().zip(&own))
        {
            let slope = at_two.checked_sub(*at_one).ok_or_else(overflow)?;
            weight.linear[i - 1] = slope;
            weight.constant = weight.constant.checked_sub(slope).ok_or_else(overflow)?;
        }
    }
    let threes: BTreeMap<SmolStr, i64> = roles.integers.iter().map(|p| (p.clone(), 3)).collect();
    let at_three = StripModel::instantiate(sir, lattice, roles, &threes, size)?;
    for (weight, actual) in weights.iter().zip(signed_weights(&at_three, &strip)?) {
        let predicted = weight
            .linear
            .iter()
            .try_fold(weight.constant, |acc, b| acc.checked_add(b.checked_mul(3)?))
            .ok_or_else(overflow)?;
        if predicted != actual {
            return Err(ClusterError::ParameterDependence(
                "an unperturbed weight is not affine in the integer parameters".to_string(),
            ));
        }
    }
    Ok((strip, weights))
}

/// Every change of `H₀` a single perturbation operator can cause, as a function of the
/// positive-integer parameters `roles.integers`: twice a signed sum of the weights of
/// [`selection_weights`] over the terms the operator toggles.
pub fn affine_energy_changes(
    sir: &SirModel,
    lattice: &Lattice,
    roles: &ParamRoles,
) -> Result<Vec<AffineWeight>, ClusterError> {
    let (strip, weights) = selection_weights(sir, lattice, roles)?;
    let (dyn_, _) = Dynamics::new(&strip, roles.vars.len())?;
    let overflow = || ClusterError::Overflow("a change of the unperturbed energy".to_string());
    let n = roles.integers.len();
    let mut out = std::collections::BTreeSet::new();
    for op in &dyn_.ops {
        let mut sums = std::collections::BTreeSet::from([(0i64, vec![0i64; n])]);
        for &t in &op.affected {
            let weight = &weights[dyn_.terms[t].term_index];
            let mut next = std::collections::BTreeSet::new();
            for (constant, linear) in &sums {
                for sign in [2i64, -2] {
                    let step = |a: i64, b: i64| {
                        sign.checked_mul(b)
                            .and_then(|b| a.checked_add(b))
                            .ok_or_else(overflow)
                    };
                    next.insert((
                        step(*constant, weight.constant)?,
                        linear
                            .iter()
                            .zip(&weight.linear)
                            .map(|(a, b)| step(*a, *b))
                            .collect::<Result<Vec<_>, _>>()?,
                    ));
                }
            }
            sums = next;
        }
        out.extend(sums);
    }
    Ok(out
        .into_iter()
        .map(|(constant, linear)| AffineWeight { constant, linear })
        .collect())
}

/// The energy quantum `ε₀` of the unperturbed Hamiltonian on [`selection_strip`].
pub fn energy_quantum(
    sir: &SirModel,
    lattice: &Lattice,
    roles: &ParamRoles,
) -> Result<i64, ClusterError> {
    let strip = selection_strip(sir, lattice, roles)?;
    let (dyn_, _) = Dynamics::new(&strip, roles.vars.len())?;
    Ok(dyn_.epsilon_0)
}

/// Every `ΔQ` a single perturbation operator of the model can cause. This is the
/// selection rule the pCUT coefficient tables must cover, read off [`selection_strip`]
/// rather than assumed.
pub fn delta_q_values(
    sir: &SirModel,
    lattice: &Lattice,
    roles: &ParamRoles,
) -> Result<Vec<i32>, ClusterError> {
    let strip = selection_strip(sir, lattice, roles)?;
    let (dyn_, _) = Dynamics::new(&strip, roles.vars.len())?;
    let mut out = std::collections::BTreeSet::new();
    for op in &dyn_.ops {
        // Each toggled term changes Q by ± its cost.
        let mut sums = vec![0i64];
        for &t in &op.affected {
            let c = dyn_.terms[t].cost;
            sums = sums.iter().flat_map(|s| [s + c, s - c]).collect();
            sums.sort_unstable();
            sums.dedup();
        }
        for s in sums {
            out.insert(i32::try_from(s).map_err(|_| ClusterError::Overflow("ΔQ".to_string()))?);
        }
    }
    Ok(out.into_iter().collect())
}

/// The `ΔQ` of a model as physical energies affine in one positive-integer parameter of
/// `H₀`, for the `J → ∞` reconstruction ([`crate::jlimit`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntegerFamily {
    pub param: SmolStr,
    /// Every `ΔQ` a single perturbation operator can cause, as `a + b·param`.
    pub delta_q: Vec<crate::jlimit::LinForm>,
    /// The excitation energy `2w_t` of every `H₀` term the perturbation can toggle.
    pub term_energies: Vec<crate::jlimit::LinForm>,
}

/// Read [`IntegerFamily`] off the strip instantiated at `param = 1, 2, 3` (the other
/// integers at `roles.fixed`). Everything but the `H₀` weights must be the same at the three
/// points (so the amplitudes do not depend on `param`), and every weight the perturbation
/// can excite must be affine in `param`: the SIR coefficients are polynomials affine in each
/// integer parameter, and the third point checks it.
pub fn integer_family(
    sir: &SirModel,
    lattice: &Lattice,
    roles: &ParamRoles,
    param: &str,
) -> Result<IntegerFamily, ClusterError> {
    use crate::jlimit::LinForm;
    if !roles.integers.iter().any(|p| p == param) {
        return Err(ClusterError::Unsupported(format!(
            "`{param}` is not a positive-integer parameter of the model"
        )));
    }
    // The three-point checks below only sample: a coefficient `(param − 1)(param − 2)(param − 3)`
    // agrees with a constant there. Affinity in `param`, and the perturbation's independence
    // of it, are therefore read off the symbolic coefficients first.
    for t in &sir.terms {
        for (mono, _) in &t.coeff.terms {
            if mono.keys().any(|v| roles.zeroed.contains(v)) {
                continue;
            }
            let degree = mono.get(param).copied().unwrap_or(0);
            if degree == 0 {
                continue;
            }
            if mono.keys().any(|v| roles.vars.contains(v)) {
                return Err(ClusterError::ParameterDependence(format!(
                    "the perturbation coefficient of `{}` contains `{param}`; the `{param} → ∞` limit needs the perturbation independent of it",
                    t.name
                )));
            }
            if degree > 1 {
                return Err(ClusterError::Coefficient {
                    template: t.name.clone(),
                    reason: format!("the unperturbed weight is not affine in `{param}`"),
                });
            }
        }
    }
    let size = StripSize::for_order(sir, roles, 2);
    let mut at = roles.fixed.clone().unwrap_or_default();
    for p in &roles.integers {
        at.entry(p.clone()).or_insert(1);
    }
    let mut points = Vec::new();
    for j in 1..=3i64 {
        at.insert(SmolStr::new(param), j);
        let mut r = roles.clone();
        r.fixed = Some(at.clone());
        let strip = StripModel::instantiate(sir, lattice, &r, &at, size)?;
        let (dyn_, _) = Dynamics::new(&strip, roles.vars.len())?;
        points.push((strip, dyn_));
    }
    let (s1, d1) = &points[0];
    let dep = |what: &str| {
        ClusterError::ParameterDependence(format!(
            "{what} changes with `{param}`; the `{param} → ∞` limit needs the perturbation independent of it"
        ))
    };
    for (s, d) in &points[1..] {
        if s.v != s1.v {
            return Err(dep("a perturbation coefficient"));
        }
        if s.h0.len() != s1.h0.len()
            || s.h0
                .iter()
                .zip(&s1.h0)
                .any(|(a, b)| a.phase != b.phase || a.word != b.word)
            || d.terms.len() != d1.terms.len()
        {
            return Err(dep("an unperturbed term"));
        }
    }
    let touched: Vec<bool> = (0..d1.terms.len())
        .map(|t| d1.ops.iter().any(|op| op.affected.contains(&t)))
        .collect();
    let mut energy = vec![LinForm::ZERO; d1.terms.len()];
    let mut term_energies = Vec::new();
    for (t, &hit) in touched.iter().enumerate() {
        if !hit {
            continue;
        }
        let e: Vec<i64> = points
            .iter()
            .map(|(_, d)| d.epsilon_0 * d.terms[t].cost)
            .collect();
        let b = e[1] - e[0];
        if e[2] - e[1] != b {
            return Err(ClusterError::Coefficient {
                template: s1.h0_templates[d1.terms[t].term_index].clone(),
                reason: format!("the unperturbed weight is not affine in `{param}`"),
            });
        }
        let f = LinForm::new(e[0] - b, b);
        if f.sign_large() <= 0 {
            return Err(ClusterError::Coefficient {
                template: s1.h0_templates[d1.terms[t].term_index].clone(),
                reason: format!("the unperturbed weight turns non-positive for large `{param}`"),
            });
        }
        energy[t] = f;
        term_energies.push(f);
    }
    let mut out = std::collections::BTreeSet::new();
    for op in &d1.ops {
        let mut sums = vec![LinForm::ZERO];
        for &t in &op.affected {
            let c = energy[t];
            sums = sums
                .iter()
                .flat_map(|s| {
                    [
                        LinForm::new(s.a + c.a, s.b + c.b),
                        LinForm::new(s.a - c.a, s.b - c.b),
                    ]
                })
                .collect();
            sums.sort_unstable();
            sums.dedup();
        }
        out.extend(sums);
    }
    term_energies.sort_unstable();
    term_energies.dedup();
    Ok(IntegerFamily {
        param: SmolStr::new(param),
        delta_q: out.into_iter().collect(),
        term_energies,
    })
}

/// One order's exactly reconstructed matrix elements: `values[target · n_mono + monomial]`
/// is the coefficient of that monomial in the element to that target.
struct OrderOutput {
    imaginary: BTreeMap<usize, Rational>,
    values: Vec<Rational>,
    stats: EvalStats,
}

/// Everything one order needs that does not depend on the block or cluster evaluated: the
/// a-priori bound, the primes it fixes, and the trie of weighted coefficient sequences.
struct OrderPlan {
    k: u32,
    bound: PriorBound,
    moduli: Vec<u64>,
    trie: Vec<TrieNode>,
    /// The monomials of total degree `k` in the expansion variables.
    monomials: Vec<Vec<u32>>,
    mono_index: FxHashMap<u64, usize>,
    workers: usize,
    mem_limit: Option<u64>,
}

/// Block-specific inputs to one order's evaluation.
struct OrderInput<'a> {
    dyn_: &'a Dynamics,
    tables: &'a PcutExpansion,
    ball: &'a Ball,
    roots: &'a FxHashMap<Key, Gauss>,
    targets: &'a FxHashMap<Key, usize>,
    mode: Mode,
    required: u64,
    deadline: Option<Instant>,
}

impl OrderPlan {
    /// The bound counts paths over every operator of the strip, so it covers any cluster.
    fn new(
        prep: &Prepared,
        tables: &PcutExpansion,
        k: u32,
        opts: &EvalOpts,
    ) -> Result<Self, ClusterError> {
        let dyn_ = &prep.models[0].1;
        let eps =
            u32::try_from(dyn_.epsilon_0).map_err(|_| ClusterError::Overflow("ε₀".to_string()))?;
        let dk_den = num_bigint::BigUint::from(dyn_.denominator.unsigned_abs());
        let table = &tables.tables()[k as usize];
        let coeffs: Vec<Rational> = table.entries.iter().map(|(_, c)| c.clone()).collect();
        let inputs = BoundInputs {
            order: k,
            energy_quantum: eps,
            paths_per_sequence: prep.per_factor.pow(k),
            embeddings: num_bigint::BigUint::one(),
            weight_sum: num_bigint::BigUint::one(),
            weight_denominator: dk_den.pow(k),
        };
        let bound = PriorBound::for_order(&coeffs, &inputs)?;
        let plan: PrimePlan = bound.prime_plan_at_least(opts.min_primes)?;
        let moduli = plan.moduli();
        let scale = crate::energy_rescale_factor(eps, k);
        let trie = build_trie(&table.entries, &scale, &bound, &moduli)?;
        let monomials = monomials(prep.n_vars, k);
        let mono_index = if prep.n_vars > 1 {
            monomials
                .iter()
                .enumerate()
                .map(|(i, e)| (pack_exponents(e), i))
                .collect()
        } else {
            std::iter::once((0u64, 0usize)).collect()
        };
        Ok(Self {
            k,
            bound,
            moduli,
            trie,
            monomials,
            mono_index,
            workers: opts.workers(),
            mem_limit: opts.mem_bytes,
        })
    }

    /// Evaluate `Σ_m C(m) ε₀^{1−k} ⟨target|T(m)|roots⟩` for every target, with `T_n` built
    /// from the operators of `dyn_` (a [`Dynamics::compact`] view), and reconstruct each
    /// value exactly. `None` when the deadline passed.
    fn run(&self, input: OrderInput<'_>) -> Result<Option<OrderOutput>, ClusterError> {
        let slots = input.targets.len();
        self.run_sparse(input, slots, false)
    }

    /// [`OrderPlan::run`] for target indices that need not be dense in `0..slots`.
    fn run_sparse(
        &self,
        input: OrderInput<'_>,
        slots: usize,
        complex: bool,
    ) -> Result<Option<OrderOutput>, ClusterError> {
        let OrderInput {
            dyn_,
            tables,
            ball,
            roots,
            targets,
            mode,
            required,
            deadline,
        } = input;
        let k = self.k;
        let moduli = &self.moduli;
        let timed_out = AtomicBool::new(false);
        let search = Search {
            dyn_,
            ball,
            trie: &self.trie,
            order: k,
            allowed: tables.allowed_delta_q(),
            moduli,
            targets,
            mode,
            deadline,
            timed_out: &timed_out,
            split_depth: if k >= 6 { 4 } else { u32::MAX },
            workers: self.workers,
            mem_limit: self.mem_limit,
            required,
            slots,
            monos: &self.mono_index,
        };
        let Some(acc) = search.evaluate(roots)? else {
            return Ok(None);
        };
        if acc.stray.values().any(|v| v.iter().any(|&r| r != 0)) {
            return Err(ClusterError::Degenerate(match mode {
                Mode::Vacuum | Mode::VacuumCluster => format!(
                    "at order {k} the effective Hamiltonian connects the vacuum to another state of the same energy"
                ),
                Mode::OneParticle => format!(
                    "at order {k} the effective Hamiltonian takes a one-particle state out of its band; the single-band formula does not apply"
                ),
            }));
        }

        // Residues of D_k · value: the amplitudes carry a factor denominator^k.
        let np = moduli.len();
        let finish = |acc: &[u64]| -> Result<Rational, ClusterError> {
            let residues: Vec<(u64, u64)> = acc
                .iter()
                .zip(moduli)
                .map(|(&r, &p)| {
                    let d = residue_i128(dyn_.denominator, p);
                    let inv = mod_inv_u64(d, p).ok_or_else(|| {
                        ClusterError::Overflow(format!(
                            "the coefficient denominator {} vanishes modulo the prime {p}",
                            dyn_.denominator
                        ))
                    })?;
                    let mut inv_k = 1u64;
                    for _ in 0..k {
                        inv_k = mul_mod_u64(inv_k, inv, p);
                    }
                    // D_k includes denominator^k, so D_k · e_k = Σ (D_k s_m) · amp / den^k.
                    Ok((mul_mod_u64(r, inv_k, p), p))
                })
                .collect::<Result<_, ClusterError>>()?;
            Ok(reconstruct_with_denominator(
                &residues,
                &self.bound.denominator,
            )?)
        };
        let n_out = slots * self.monomials.len();
        let mut imaginary = BTreeMap::new();
        let mut values = vec![Rational::zero(); n_out];
        for (j, value) in values.iter_mut().enumerate() {
            // Most outputs are never reached; their residues are all zero.
            let re_res = &acc.re[j * np..(j + 1) * np];
            let im_res = &acc.im[j * np..(j + 1) * np];
            if im_res.iter().any(|&r| r != 0) {
                let im = finish(im_res)?;
                if complex {
                    imaginary.insert(j, im);
                } else if matches!(mode, Mode::OneParticle) {
                    return Err(ClusterError::Unsupported(format!(
                        "the real single-band segment method cannot represent an order-{k} hopping with imaginary part {im}"
                    )));
                } else {
                    return Err(ClusterError::Stabilizer(format!(
                        "an order-{k} vacuum matrix element has imaginary part {im}; the perturbation is not Hermitian"
                    )));
                }
            }
            if re_res.iter().any(|&r| r != 0) {
                *value = finish(re_res)?;
            }
        }
        Ok(Some(OrderOutput {
            imaginary,
            values,
            stats: acc.stats,
        }))
    }
}

/// Per-cell vacuum energy series of a model on a strip, with everything needed to audit it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VacuumSeries {
    /// The expansion variables, in the order of the exponent vectors of `terms`.
    pub vars: Vec<SmolStr>,
    /// Per-cell energy coefficient of every monomial of total degree `1..=reached` (zero
    /// coefficients included), and of the constant: `E_ref / L_c` at the base assignment,
    /// the order-0 term before any observable offset.
    pub terms: BTreeMap<Vec<u32>, Rational>,
    /// The same by total degree: `per_cell[k]` is the sum of the degree-`k` coefficients,
    /// i.e. the series along the ray where all variables are equal. With one variable this
    /// is the series itself.
    pub per_cell: Vec<Rational>,
    /// Endpoint energy `e_end` of a symbolic-length open chain (`E₀(L) = L·e₀ + e_end`),
    /// by total degree, when the lattice is an open chain of symbolic length.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<Vec<Rational>>,
    /// Endpoint energy `e_end` by exponent vector, for multi-variable symbolic open chains.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub endpoint_terms: BTreeMap<Vec<u32>, Rational>,
    /// `E_ref` of the whole strip at each tested assignment of the integer parameters.
    pub e_ref: Vec<(BTreeMap<SmolStr, i64>, i64)>,
    pub strip: StripSize,
    pub n_qubits: usize,
    pub n_ops: usize,
    pub epsilon_0: i64,
    pub requested: u32,
    /// Highest order whose coefficient is complete.
    pub reached: u32,
    /// Number of primes used at each order.
    pub primes_per_order: Vec<usize>,
    /// `D_k` of each order, in decimal.
    pub denominators: Vec<String>,
    pub stats: EvalStats,
}

/// The assignments of the integer parameters at which the strip is instantiated: all set to
/// one, then each in turn set to two. Every coefficient is affine in each parameter, so
/// agreement on these points proves independence of all of them.
pub fn test_assignments(roles: &ParamRoles) -> Vec<BTreeMap<SmolStr, i64>> {
    let base: BTreeMap<SmolStr, i64> = roles.integers.iter().map(|p| (p.clone(), 1)).collect();
    let mut out = vec![base.clone()];
    for p in &roles.integers {
        let mut a = base.clone();
        a.insert(p.clone(), 2);
        out.push(a);
    }
    out
}

/// Check that the perturbation dynamics are identical at every assignment: the same
/// perturbation coefficients, the same tableau, and the same cost for every `H₀` term the
/// perturbation can excite.
fn check_parameter_independence(
    roles: &ParamRoles,
    base: &(StripModel, Dynamics),
    other: &(StripModel, Dynamics),
    assign: &BTreeMap<SmolStr, i64>,
) -> Result<(), ClusterError> {
    let (bs, bd) = base;
    let (os, od) = other;
    let fail = |what: &str| {
        Err(ClusterError::ParameterDependence(format!(
            "{what} changes between {:?} and {assign:?}; series symbolic in {:?} are not supported",
            test_assignments(roles)[0],
            roles.integers
        )))
    };
    if bs.v != os.v {
        return fail("a perturbation coefficient");
    }
    if bs.h0.len() != os.h0.len()
        || bs
            .h0
            .iter()
            .zip(&os.h0)
            .any(|(a, b)| a.phase != b.phase || a.word != b.word)
    {
        return fail("the sign of an unperturbed term");
    }
    if bd.epsilon_0 != od.epsilon_0 {
        return fail("the energy quantum ε₀");
    }
    for (i, (bt, ot)) in bs.h0.iter().zip(&os.h0).enumerate() {
        if ot.weight < bt.weight {
            return Err(ClusterError::Coefficient {
                template: bs.h0_templates[i].clone(),
                reason: "the unperturbed weight decreases with a positive-integer parameter and turns negative for large values".to_string(),
            });
        }
    }
    let touched: Vec<bool> = (0..bd.terms.len())
        .map(|t| bd.ops.iter().any(|op| op.affected.contains(&t)))
        .collect();
    for (t, &hit) in touched.iter().enumerate() {
        if hit && bd.terms[t].cost != od.terms[t].cost {
            return fail(&format!(
                "the excitation energy of a `{}` term",
                bs.h0_templates[bd.terms[t].term_index]
            ));
        }
    }
    Ok(())
}

/// Evaluate the per-cell vacuum energy through `max_order` (or until `deadline`).
///
/// Every order is reconstructed exactly from residues modulo the primes that its
/// [`PriorBound`] fixes before the order is expanded. When the deadline passes during
/// order `k`, the result stops at `reached = k − 1`; nothing partial is reported.
pub fn vacuum_energy_series(
    sir: &SirModel,
    lattice: &Lattice,
    roles: &ParamRoles,
    max_order: u32,
    tables: &PcutExpansion,
    deadline: Option<Instant>,
) -> Result<VacuumSeries, ClusterError> {
    vacuum_energy_series_with(
        sir,
        lattice,
        roles,
        max_order,
        tables,
        &EvalOpts::until(deadline),
    )
}

/// [`vacuum_energy_series`] under the scheduling choices of `opts`.
pub fn vacuum_energy_series_with(
    sir: &SirModel,
    lattice: &Lattice,
    roles: &ParamRoles,
    max_order: u32,
    tables: &PcutExpansion,
    opts: &EvalOpts,
) -> Result<VacuumSeries, ClusterError> {
    vacuum_energy_series_extending(sir, lattice, roles, max_order, tables, opts, None)
}

/// Continue a completed prefix for the same model, parameter roles and coefficient tables.
/// Strip-dependent reference energies are always taken from the target geometry.
pub fn vacuum_energy_series_extending(
    sir: &SirModel,
    lattice: &Lattice,
    roles: &ParamRoles,
    max_order: u32,
    tables: &PcutExpansion,
    opts: &EvalOpts,
    prefix: Option<VacuumSeries>,
) -> Result<VacuumSeries, ClusterError> {
    if lattice.topology != Topology::Cylinder {
        return graph::vacuum(sir, lattice, roles, max_order, tables, opts, prefix);
    }
    let deadline = opts.deadline;
    let max_order = max_order.min(tables.max_order());
    let size = StripSize::for_order(sir, roles, max_order);
    let prep = prepare(sir, lattice, roles, size, max_order)?;
    let (strip, dyn_) = &prep.models[0];
    let lc = i64::from(strip.lc);

    let all_ops: Vec<usize> = (0..dyn_.ops.len()).collect();
    let (kernel, _) = dyn_.compact(&dyn_.zero_key(), &all_ops, Marks::None);
    let zero = kernel.zero_key();
    let ball = Ball::build(&kernel, std::slice::from_ref(&zero), max_order / 2, 1 << 21);
    let stats = EvalStats {
        ball_states: ball.dist.len() as u64,
        ball_radius: ball.radius,
        ..EvalStats::default()
    };
    let mut roots = FxHashMap::default();
    roots.insert(zero.clone(), Gauss { re: 1, im: 0 });
    let mut targets = FxHashMap::default();
    targets.insert(zero, 0usize);

    let mut sum = VacuumSum::new(dyn_, lc, roles, stats)?;
    // Positive-degree coefficients are per cell on a ring already long enough
    // for that degree. A change of strip height can change the number of bulk rows.
    if let Some(old) = prefix.filter(|v| {
        OrderLog::resumable(v.reached, &v.primes_per_order, max_order, opts)
            && v.strip.wc == size.wc
            && v.epsilon_0 == dyn_.epsilon_0
    }) {
        sum.resume(old);
    }
    for k in sum.log.reached + 1..=max_order {
        if deadline.is_some_and(|d| Instant::now() > d) {
            break;
        }
        let t0 = Instant::now();
        let plan = OrderPlan::new(&prep, tables, k, opts)?;
        let Some(out) = plan.run(OrderInput {
            dyn_: &kernel,
            tables,
            ball: &ball,
            roots: &roots,
            targets: &targets,
            mode: Mode::Vacuum,
            required: 0,
            deadline,
        })?
        else {
            break;
        };
        sum.log.stats.absorb(&out.stats);
        // The first operator was pinned to one cell, so these are already per-cell values.
        sum.push(k, &plan, out.values, t0);
    }

    Ok(sum.finish(&prep, roles, size, max_order))
}

/// Displacement of a particle in unit cells, along the lattice and across its rows. On a
/// strip or a chain the second component is zero.
pub type Shift = [i32; 2];

/// Hopping amplitudes indexed by displacement, then exponent vector.
pub type HoppingTerms = BTreeMap<Shift, BTreeMap<Vec<u32>, Rational>>;

/// Directed real-space hopping, with the two components reconstructed independently.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlochEntry {
    pub real: HoppingTerms,
    pub imaginary: HoppingTerms,
}

pub type BlochMatrix = Vec<Vec<BlochEntry>>;

/// One-particle hopping amplitudes `t_δ = ⟨δ|H_eff|0⟩ − E_vac δ_{δ,0}` of a model on a
/// strip, with everything needed to audit them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HoppingSeries {
    /// The expansion variables, in the order of the exponent vectors of `terms`.
    pub vars: Vec<SmolStr>,
    /// `terms[δ]`: the nonzero coefficients of `t_δ` by monomial.
    pub terms: HoppingTerms,
    /// For two equivalent vertices the diagonal entries coincide. The hopping
    /// 0 → 1 is stored in full; 1 → 0 follows by Hermitian conjugation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub off_diagonal: Option<HoppingTerms>,
    /// Full directed matrix for general blocks. Scalar and common-diagonal
    /// two-band series keep the compact representation used by old prefixes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matrix: Option<BlochMatrix>,
    /// `hops[δ][k]`: the sum of the degree-`k` coefficients of `t_δ`, for `k = 0..=reached`
    /// (with one variable, the series itself). Every displacement the orders reached can
    /// produce is present, zero or not.
    pub hops: BTreeMap<Shift, Vec<Rational>>,
    /// The `H₀` template whose single violations are the particles, and its row.
    pub band: SmolStr,
    pub band_row: i32,
    pub strip: StripSize,
    pub n_qubits: usize,
    pub n_ops: usize,
    pub epsilon_0: i64,
    pub requested: u32,
    /// Highest order at which every `t_δ` is complete.
    pub reached: u32,
    pub primes_per_order: Vec<usize>,
    pub denominators: Vec<String>,
    pub stats: EvalStats,
}

impl HoppingSeries {
    pub fn dimension(&self) -> usize {
        self.matrix
            .as_ref()
            .map_or(1 + usize::from(self.off_diagonal.is_some()), Vec::len)
    }

    /// Expand an old compact prefix before continuing a calculation. Even if
    /// the first orders coincide the two diagonals may split at a later order.
    pub fn bloch_matrix(&self) -> BlochMatrix {
        if let Some(matrix) = &self.matrix {
            return matrix.clone();
        }
        let d = self.dimension();
        let mut m = vec![vec![BlochEntry::default(); d]; d];
        for (a, row) in m.iter_mut().enumerate() {
            row[a].real = self.terms.clone();
        }
        if let Some(b) = &self.off_diagonal {
            m[0][1].real = b.clone();
            m[1][0].real = b.iter().map(|(&[x, y], t)| ([-x, -y], t.clone())).collect();
        }
        m
    }

    /// Exact branches along the equal-coupling ray at Γ or (π,π).
    pub fn branches(&self, pi: bool) -> Result<Vec<eigen::Branch>, String> {
        let phase = CRational::from_i64(if pi { -1 } else { 1 });
        self.branches_at(
            [phase.clone(), phase],
            &vec![Rational::one(); self.vars.len()],
        )
    }

    /// Evaluate along x_i = ray_i t, with exact unit phases exp(-i k_j).
    /// General floating-point momenta belong to numerical prediction.
    pub fn branches_at(
        &self,
        phases: [CRational; 2],
        ray: &[Rational],
    ) -> Result<Vec<eigen::Branch>, String> {
        if ray.len() != self.vars.len() || phases.iter().any(|p| p * &p.conj() != CRational::one())
        {
            return Err("expected one ray component per variable and two unit Bloch phases".into());
        }
        let power = |p: &CRational, n: i32| {
            let mut z = if n < 0 { p.conj() } else { p.clone() };
            let mut n = n.unsigned_abs();
            let mut v = CRational::one();
            while n > 0 {
                if n % 2 == 1 {
                    v = &v * &z;
                }
                n /= 2;
                if n != 0 {
                    z = &z * &z;
                }
            }
            v
        };
        let d = self.dimension();
        let mut h = vec![vec![vec![CRational::zero(); d]; d]; self.reached as usize + 1];
        for (a, row) in self.bloch_matrix().iter().enumerate() {
            for (b, entry) in row.iter().enumerate() {
                for (unit, block) in [
                    (CRational::one(), &entry.real),
                    (CRational::i(), &entry.imaginary),
                ] {
                    for (&[x, y], terms) in block {
                        let phase = &unit * &(&power(&phases[0], x) * &power(&phases[1], y));
                        for (mono, v) in terms {
                            let k = mono.iter().sum::<u32>() as usize;
                            let factor = mono
                                .iter()
                                .zip(ray)
                                .fold(v.clone(), |v, (&n, r)| (0..n).fold(v, |v, _| &v * r));
                            h[k][a][b] = &h[k][a][b] + &phase.scale(&factor);
                        }
                    }
                }
            }
        }
        eigen::hermitian_branches(&h)
    }

    /// Legacy convenience for scalar or rational outer bands.
    /// Panics on an unresolved branch. Use [`Self::branches`] for a general
    /// block or [`Self::try_band_terms`] for a fallible outer-band query.
    pub fn band_terms(&self, pi: bool, upper: bool) -> BTreeMap<Vec<u32>, Rational> {
        self.try_band_terms(pi, upper)
            .expect("band has no rational Taylor series")
    }

    /// At Γ and (π,π) all Fourier phases are real. For the compact
    /// representation d ± b is polynomial even with multiple variables.
    pub fn try_band_terms(
        &self,
        pi: bool,
        upper: bool,
    ) -> Result<BTreeMap<Vec<u32>, Rational>, String> {
        if self.matrix.is_some() {
            if self.vars.len() != 1 {
                return Err("specify a coupling ray with branches_at".into());
            }
            let bands = self.branches(pi)?;
            let i = if upper { bands.len() - 1 } else { 0 };
            return Ok(bands
                .into_iter()
                .nth(i)
                .ok_or("empty spectrum")??
                .into_iter()
                .enumerate()
                .filter(|(_, c)| !c.is_zero())
                .map(|(i, c)| (vec![i as u32], c))
                .collect());
        }
        let fourier = |hops: &HoppingTerms| {
            let mut out = BTreeMap::new();
            for (&[x, y], series) in hops {
                let sign = Rational::from_i64(if pi && (x + y) % 2 != 0 { -1 } else { 1 });
                for (mono, c) in series {
                    let slot = out.entry(mono.clone()).or_insert_with(Rational::zero);
                    *slot = &*slot + &(c * &sign);
                }
            }
            out
        };
        let mut out = fourier(&self.terms);
        if let Some(block) = &self.off_diagonal {
            let b = fourier(block);
            let negative = self
                .by_order(&b)
                .into_iter()
                .find(|c| !c.is_zero())
                .is_some_and(|c| c < Rational::zero());
            let sign = Rational::from_i64(if upper == negative { -1 } else { 1 });
            for (mono, c) in b {
                let slot = out.entry(mono).or_insert_with(Rational::zero);
                *slot = &*slot + &(&c * &sign);
            }
        }
        out.retain(|_, c| !c.is_zero());
        Ok(out)
    }

    /// Sum the homogeneous coefficients at each order along the equal-coupling ray.
    pub fn by_order(&self, terms: &BTreeMap<Vec<u32>, Rational>) -> Vec<Rational> {
        let mut out = vec![Rational::zero(); self.reached as usize + 1];
        for (mono, c) in terms {
            let k = mono.iter().sum::<u32>() as usize;
            out[k] = &out[k] + c;
        }
        out
    }

    pub fn omega_zero(&self) -> Vec<Rational> {
        self.by_order(&self.omega_zero_terms())
    }

    pub fn omega_pi(&self) -> Vec<Rational> {
        self.by_order(&self.omega_pi_terms())
    }

    pub fn omega_zero_terms(&self) -> BTreeMap<Vec<u32>, Rational> {
        self.band_terms(false, false)
    }

    pub fn omega_pi_terms(&self) -> BTreeMap<Vec<u32>, Rational> {
        self.band_terms(true, false)
    }
}

/// What every completed order leaves in a series, and what a longer evaluation of the
/// same series resumes from.
struct OrderLog {
    reached: u32,
    primes_per_order: Vec<usize>,
    denominators: Vec<String>,
    stats: EvalStats,
}

impl OrderLog {
    fn new(stats: EvalStats) -> Self {
        Self {
            reached: 0,
            primes_per_order: vec![0],
            denominators: vec!["1".to_string()],
            stats,
        }
    }

    /// Whether orders `1..=reached` computed with these primes may stand in a series
    /// through `max_order` under `opts`.
    fn resumable(reached: u32, primes: &[usize], max_order: u32, opts: &EvalOpts) -> bool {
        reached <= max_order && primes.iter().skip(1).all(|&n| n >= opts.min_primes)
    }

    fn resume(&mut self, reached: u32, primes_per_order: Vec<usize>, denominators: Vec<String>) {
        self.reached = reached;
        self.primes_per_order = primes_per_order;
        self.denominators = denominators;
        self.stats.wall_ms_per_order.resize(reached as usize, 0);
    }

    /// Order `k`, begun at `start`, is complete.
    fn record(&mut self, k: u32, plan: &OrderPlan, start: Instant) {
        self.primes_per_order.push(plan.moduli.len());
        self.denominators.push(plan.bound.denominator.to_string());
        self.stats
            .wall_ms_per_order
            .push(start.elapsed().as_millis() as u64);
        self.reached = k;
    }
}

/// A per-cell vacuum energy under construction, whatever clusters its orders come from.
struct VacuumSum {
    terms: BTreeMap<Vec<u32>, Rational>,
    per_cell: Vec<Rational>,
    log: OrderLog,
}

impl VacuumSum {
    /// The series whose order 0 is `E_ref` spread over `cells`.
    fn new(
        dyn_: &Dynamics,
        cells: i64,
        roles: &ParamRoles,
        stats: EvalStats,
    ) -> Result<Self, ClusterError> {
        let constant = Rational::new(BigInt::from(dyn_.e_ref), BigInt::from(cells))?;
        Ok(Self {
            terms: BTreeMap::from([(vec![0; roles.vars.len()], constant.clone())]),
            per_cell: vec![constant],
            log: OrderLog::new(stats),
        })
    }

    /// Take the positive orders of `old`; the constant stays that of the target geometry.
    fn resume(&mut self, old: VacuumSeries) {
        let constant = std::mem::replace(&mut self.per_cell, old.per_cell);
        self.per_cell[..1].clone_from_slice(&constant[..1]);
        let positive = old
            .terms
            .into_iter()
            .filter(|(m, _)| m.iter().any(|e| *e > 0));
        self.terms.extend(positive);
        self.log
            .resume(old.reached, old.primes_per_order, old.denominators);
    }

    /// Append order `k` from its coefficients per cell, one for each monomial of `plan`.
    fn push(
        &mut self,
        k: u32,
        plan: &OrderPlan,
        values: impl IntoIterator<Item = Rational>,
        start: Instant,
    ) {
        let mut total = Rational::zero();
        for (mono, value) in plan.monomials.iter().zip(values) {
            total = &total + &value;
            self.terms.insert(mono.clone(), value);
        }
        self.per_cell.push(total);
        self.log.record(k, plan, start);
    }

    fn finish(
        self,
        prep: &Prepared,
        roles: &ParamRoles,
        strip: StripSize,
        requested: u32,
    ) -> VacuumSeries {
        let (model, dyn_) = &prep.models[0];
        VacuumSeries {
            vars: roles.vars.clone(),
            terms: self.terms,
            per_cell: self.per_cell,
            endpoint: None,
            endpoint_terms: BTreeMap::new(),
            e_ref: prep.e_ref.clone(),
            strip,
            n_qubits: model.n_qubits,
            n_ops: dyn_.ops.len(),
            epsilon_0: dyn_.epsilon_0,
            requested,
            reached: self.log.reached,
            primes_per_order: self.log.primes_per_order,
            denominators: self.log.denominators,
            stats: self.log.stats,
        }
    }
}

/// One-particle hopping amplitudes under construction.
struct HoppingSum {
    terms: BTreeMap<Shift, BTreeMap<Vec<u32>, Rational>>,
    hops: BTreeMap<Shift, Vec<Rational>>,
    log: OrderLog,
}

impl HoppingSum {
    /// Order 0: `H_eff = E_ref + ε₀ Q`, and `Q = 1` on the band.
    fn new(epsilon_0: i64, roles: &ParamRoles) -> Self {
        let level = Rational::from_i64(epsilon_0);
        let constant = BTreeMap::from([(vec![0; roles.vars.len()], level.clone())]);
        Self {
            terms: BTreeMap::from([([0, 0], constant)]),
            hops: BTreeMap::from([([0, 0], vec![level])]),
            log: OrderLog::new(EvalStats::default()),
        }
    }

    fn resume(&mut self, old: HoppingSeries) {
        self.terms = old.terms;
        self.hops = old.hops;
        self.log
            .resume(old.reached, old.primes_per_order, old.denominators);
    }

    /// Add the order-`k` coefficient of `mono` in `t_shift`.
    fn add(&mut self, k: u32, shift: Shift, mono: &[u32], value: Rational) {
        let series = self.hops.entry(shift).or_default();
        series.resize(k as usize + 1, Rational::zero());
        series[k as usize] = &series[k as usize] + &value;
        self.terms
            .entry(shift)
            .or_default()
            .insert(mono.to_vec(), value);
    }

    /// The series, with every displacement to full length. `H_eff` is Hermitian and its
    /// matrix elements are real, so `t_δ = t_{−δ}` is required.
    fn finish(
        mut self,
        prep: &Prepared,
        roles: &ParamRoles,
        strip: StripSize,
        requested: u32,
        (band, band_row): (SmolStr, i32),
    ) -> Result<HoppingSeries, ClusterError> {
        for series in self.hops.values_mut() {
            series.resize(self.log.reached as usize + 1, Rational::zero());
        }
        let empty = BTreeMap::new();
        for (d, series) in &self.terms {
            let back = [-d[0], -d[1]];
            if self.terms.get(&back).unwrap_or(&empty) != series {
                return Err(ClusterError::Stabilizer(format!(
                    "t_{d:?} ≠ t_{back:?}: the effective Hamiltonian is not Hermitian on the band"
                )));
            }
        }
        let (model, dyn_) = &prep.models[0];
        Ok(HoppingSeries {
            vars: roles.vars.clone(),
            terms: self.terms,
            hops: self.hops,
            off_diagonal: None,
            matrix: None,
            band,
            band_row,
            strip,
            n_qubits: model.n_qubits,
            n_ops: dyn_.ops.len(),
            epsilon_0: dyn_.epsilon_0,
            requested,
            reached: self.log.reached,
            primes_per_order: self.log.primes_per_order,
            denominators: self.log.denominators,
            stats: self.log.stats,
        })
    }
}

/// Evaluate the one-particle hopping amplitudes through `max_order` (or until `deadline`).
///
/// The particles are the single violations of the one `H₀` template that costs exactly one
/// quantum `ε₀` at every value of the integer parameters.
///
/// Linked-cluster evaluation on chain segments. On a segment `C` (a set of
/// perturbation operators) the reduced amplitude
/// `t_{p→q}(C) = ⟨q|H_eff(C)|p⟩ − δ_{pq} ⟨0|H_eff(C)|0⟩` is additive over disconnected
/// unions, so only connected operator sets contribute to it. `k` operators that each
/// interact over at most `g` cells span at most `n = (k − 1) g + 1` anchor cells, and an
/// operator set of span `w ≤ n` lies in `n − w + 1` segments of length `n` and `n − w` of
/// length `n − 1`. Hence, with `S_ℓ(δ) = Σ_p t_{p→p+δ}` on one segment of length `ℓ`,
/// `t_δ = S_n(δ) − S_{n−1}(δ)`. The shorter segment is the longer one without its cell-`0`
/// operators, so the difference is the sum over operator sequences on the long segment that
/// use a cell-`0` operator at least once: one search, in which states remember whether
/// such an operator has acted. The same difference of the segments' vacuum energies must
/// reproduce the per-cell energy of `vacuum`, which was computed on a ring instead; this
/// is checked at every order.
pub fn one_particle_series(
    sir: &SirModel,
    lattice: &Lattice,
    roles: &ParamRoles,
    max_order: u32,
    tables: &PcutExpansion,
    vacuum: &VacuumSeries,
    deadline: Option<Instant>,
) -> Result<HoppingSeries, ClusterError> {
    one_particle_series_with(
        sir,
        lattice,
        roles,
        max_order,
        tables,
        vacuum,
        &EvalOpts::until(deadline),
    )
}

/// [`one_particle_series`] under the scheduling choices of `opts`.
pub fn one_particle_series_with(
    sir: &SirModel,
    lattice: &Lattice,
    roles: &ParamRoles,
    max_order: u32,
    tables: &PcutExpansion,
    vacuum: &VacuumSeries,
    opts: &EvalOpts,
) -> Result<HoppingSeries, ClusterError> {
    one_particle_series_extending(sir, lattice, roles, max_order, tables, vacuum, opts, None)
}

/// Extend the linked hopping series for the same model, roles and tables.
#[allow(clippy::too_many_arguments)]
pub fn one_particle_series_extending(
    sir: &SirModel,
    lattice: &Lattice,
    roles: &ParamRoles,
    max_order: u32,
    tables: &PcutExpansion,
    vacuum: &VacuumSeries,
    opts: &EvalOpts,
    prefix: Option<HoppingSeries>,
) -> Result<HoppingSeries, ClusterError> {
    if lattice.open_chain() {
        return Err(ClusterError::Unsupported(
            "momentum dispersion requires a translation-invariant chain".into(),
        ));
    }
    let max_order = max_order.min(vacuum.reached);
    if lattice.topology != Topology::Cylinder
        || (lattice.chain
            && prefix
                .as_ref()
                .is_some_and(|h| h.matrix.is_some() || h.off_diagonal.is_some()))
    {
        return graph::hopping(sir, lattice, roles, max_order, tables, vacuum, opts, prefix);
    }
    one_particle_impl(
        OneParticleContext {
            sir,
            lattice,
            roles,
            tables,
            opts,
        },
        max_order,
        Some(vacuum),
        None,
        prefix,
    )
    .map(|(series, _)| series)
}

/// The vacuum energy and the hopping amplitudes through `max_order` from clusters of the
/// operator graph (connected sets of perturbation operators) instead of strips and
/// segments. It is how lattices that are periodic in every direction are evaluated, and
/// on a chain it gives the same series as [`vacuum_energy_series`] and
/// [`one_particle_series`] by another decomposition.
pub fn operator_cluster_series(
    sir: &SirModel,
    lattice: &Lattice,
    roles: &ParamRoles,
    max_order: u32,
    tables: &PcutExpansion,
    opts: &EvalOpts,
) -> Result<(VacuumSeries, HoppingSeries), ClusterError> {
    let vacuum = graph::vacuum(sir, lattice, roles, max_order, tables, opts, None)?;
    let hopping = graph::hopping(
        sir,
        lattice,
        roles,
        vacuum.reached,
        tables,
        &vacuum,
        opts,
        None,
    )?;
    Ok((vacuum, hopping))
}

/// The effective Hamiltonian on one chain cluster: an open segment of `cells` unit cells,
/// with only the perturbation operators anchored in it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentAmplitudes {
    pub cells: u32,
    pub vars: Vec<SmolStr>,
    /// `⟨vac|H_eff|vac⟩` of the cluster by monomial, orders `1..=reached` (the degree of a
    /// monomial is its order).
    pub vacuum: BTreeMap<Vec<u32>, Rational>,
    /// `S(δ) = Σ_p [⟨p+δ|H_eff|p⟩ − δ_{δ,0} ⟨vac|H_eff|vac⟩]` over the band cells `p` of the
    /// cluster, by displacement and monomial, orders `1..=reached`.
    pub hopping: BTreeMap<i32, BTreeMap<Vec<u32>, Rational>>,
    pub reached: u32,
    /// Per order `k = 1..=reached`: the a-priori bound of the amplitudes, i.e. their common
    /// denominator `D_k` and the bound `N_k` on `|D_k · amplitude|`.
    pub bounds: Vec<PriorBound>,
}

/// Evaluate [`SegmentAmplitudes`] through `max_order`.
pub fn segment_amplitudes(
    sir: &SirModel,
    lattice: &Lattice,
    roles: &ParamRoles,
    max_order: u32,
    tables: &PcutExpansion,
    cells: u32,
) -> Result<SegmentAmplitudes, ClusterError> {
    if cells == 0 {
        return Err(ClusterError::Unsupported(
            "a cluster of no cells".to_string(),
        ));
    }
    let (series, extra) = one_particle_impl(
        OneParticleContext {
            sir,
            lattice,
            roles,
            tables,
            opts: &EvalOpts::default(),
        },
        max_order,
        None,
        Some(cells as i32),
        None,
    )?;
    let mut hopping: BTreeMap<i32, _> = series
        .terms
        .into_iter()
        .map(|(d, by_monomial)| (d[0], by_monomial))
        .collect();
    // Order 0 is H₀ itself (E_ref + ε₀ Q), not a cluster contribution.
    for by_monomial in hopping.values_mut() {
        by_monomial.retain(|mono, _| mono.iter().any(|e| *e > 0));
    }
    hopping.retain(|_, by_monomial| !by_monomial.is_empty());
    Ok(SegmentAmplitudes {
        cells,
        vars: roles.vars.clone(),
        vacuum: extra.vacuum,
        hopping,
        reached: series.reached,
        bounds: extra.bounds,
    })
}

/// One order on one segment: the vacuum energy by monomial index, and the reduced band
/// amplitudes by displacement and monomial index.
pub(crate) struct SegmentOrder {
    pub(crate) vacuum: Vec<Rational>,
    pub(crate) hops: BTreeMap<(i32, usize), Rational>,
    pub(crate) stats: EvalStats,
}

/// What [`one_particle_impl`] computes besides the hopping series.
#[derive(Debug, Default)]
struct SegmentExtra {
    vacuum: BTreeMap<Vec<u32>, Rational>,
    bounds: Vec<PriorBound>,
}

/// Model and execution settings shared by linked and whole-segment evaluations.
struct OneParticleContext<'a> {
    sir: &'a SirModel,
    lattice: &'a Lattice,
    roles: &'a ParamRoles,
    tables: &'a PcutExpansion,
    opts: &'a EvalOpts,
}

/// The one-particle evaluation. With `whole = None` it is the linked-cluster series of
/// [`one_particle_series`]; with `whole = Some(n)` every order is evaluated on the one
/// segment of `n` cells, without the subtraction of the shorter segment.
fn one_particle_impl(
    context: OneParticleContext<'_>,
    max_order: u32,
    vacuum: Option<&VacuumSeries>,
    whole: Option<i32>,
    prefix: Option<HoppingSeries>,
) -> Result<(HoppingSeries, SegmentExtra), ClusterError> {
    let OneParticleContext {
        sir,
        lattice,
        roles,
        tables,
        opts,
    } = context;
    let deadline = opts.deadline;
    let max_order = max_order.min(tables.max_order());
    let linked = whole.is_none();
    let mut extra = SegmentExtra::default();
    let reach = reach_of(sir, roles);
    // The interaction range of the perturbation operators, measured on a probe ring long
    // enough to tell every distance up to the geometric bound apart.
    let g_bound = reach.hop().max(1);
    let g = {
        let probe = StripSize {
            lc: i32::try_from(g_bound.saturating_mul(2).saturating_add(3)).unwrap_or(i32::MAX),
            wc: reach.rows(1),
        };
        let prep = prepare(sir, lattice, roles, probe, 1)?;
        let dyn_ = &prep.models[0].1;
        let mut range = 1;
        for (a, x) in dyn_.ops.iter().enumerate() {
            if x.cell != 0 {
                continue;
            }
            for (b, y) in dyn_.ops.iter().enumerate() {
                if dyn_.interacts(a, b) {
                    range = range.max(y.cell.min(probe.lc - y.cell));
                }
            }
        }
        range
    };
    let k = i64::from(max_order.max(1));
    let n = whole.map_or_else(
        || {
            (k - 1)
                .checked_mul(i64::from(g))
                .and_then(|v| v.checked_add(1))
                .expect("strip segment overflow")
        },
        i64::from,
    );
    // `H₀` terms a segment operator can toggle are anchored in
    // `−e_hi ..= n + s_v − 2 + e_lo`.
    let last_touched = n
        .saturating_add(reach.s_v)
        .saturating_sub(2)
        .saturating_add(reach.e_hx);
    let lc = i32::try_from(
        last_touched
            .saturating_add(1)
            .saturating_add(reach.e_hx)
            .saturating_add(2)
            .max(3),
    )
    .unwrap_or(i32::MAX);
    let size = StripSize {
        lc,
        wc: reach.rows(k),
    };
    let prep = prepare(sir, lattice, roles, size, max_order)?;
    let (strip, dyn_) = &prep.models[0];
    let lc = strip.lc;

    // The interaction range assumed above must cover the actual one.
    for (a, x) in dyn_.ops.iter().enumerate() {
        if x.cell != 0 {
            continue;
        }
        for (b, y) in dyn_.ops.iter().enumerate() {
            let d = y.cell.min(lc - y.cell);
            if d > g && dyn_.interacts(a, b) {
                return Err(ClusterError::Unsupported(format!(
                    "perturbation operators {d} cells apart interact, beyond the range {g} the segments were sized for"
                )));
            }
        }
    }

    // Terms that cost exactly one quantum everywhere and can be violated alone. `cost`
    // counts quanta, so such a state has Q = 1.
    let one_quantum_everywhere =
        |t: usize| prep.costs_by_assignment.iter().all(|costs| costs[t] == 1);
    let touched_by =
        |ops: &[usize], t: usize| ops.iter().any(|&o| dyn_.ops[o].affected.contains(&t));
    // (template, row) → its members as (cell, term index, state with that term violated).
    type Bands = BTreeMap<(SmolStr, i32), Vec<(i32, usize, Key)>>;
    let mut bands: Bands = BTreeMap::new();
    let mut q1_states: Vec<(usize, Key)> = Vec::new();
    for (t, term) in dyn_.terms.iter().enumerate() {
        if term.cost != 1 {
            continue;
        }
        let Some(key) = dyn_.single_excitation(t) else {
            continue;
        };
        q1_states.push((t, key.clone()));
        if one_quantum_everywhere(t) {
            let (cell, row) = strip.h0_cells[term.term_index];
            bands
                .entry((strip.h0_templates[term.term_index].clone(), row))
                .or_default()
                .push((cell, t, key));
        }
    }
    // A band is one the perturbation moves; inert single violations are not particles.
    let all_ops: Vec<usize> = (0..dyn_.ops.len()).collect();
    bands.retain(|_, members| members.iter().any(|(_, t, _)| touched_by(&all_ops, *t)));
    // The segment kernel stores only one band. Dispatch before building any order.
    if lattice.chain
        && bands.len() > 1
        && let Some(vacuum) = vacuum
    {
        return graph::hopping(sir, lattice, roles, max_order, tables, vacuum, opts, prefix)
            .map(|series| (series, extra));
    }
    let ((band, band_row), mut members) = single_band(bands, dyn_.epsilon_0, roles, |(n, r)| {
        format!("`{n}` in row {r}")
    })?;
    members.sort_by_key(|(cell, _, _)| *cell);
    if members.len() != lc as usize
        || members
            .iter()
            .enumerate()
            .any(|(i, (c, _, _))| *c != i as i32)
    {
        return Err(ClusterError::Unsupported(format!(
            "the one-particle band `{band}` does not have exactly one state per unit cell"
        )));
    }
    let distinct: std::collections::BTreeSet<&Key> = members.iter().map(|(_, _, k)| k).collect();
    if distinct.len() != members.len() {
        return Err(ClusterError::Unsupported(format!(
            "two cells of the band `{band}` share a state"
        )));
    }

    let zero = dyn_.zero_key();
    // Position on the line through the segment: cells beyond the last one a segment
    // operator can touch are the ones to its left, seen around the ring.
    let line = |cell: i32| {
        if i64::from(cell) > last_touched {
            cell - lc
        } else {
            cell
        }
    };

    let mut sum = HoppingSum::new(dyn_.epsilon_0, roles);
    if let Some(old) = prefix.filter(|h| {
        OrderLog::resumable(h.reached, &h.primes_per_order, max_order, opts)
            && h.strip.wc == size.wc
            && h.band == band
            && h.band_row == band_row
            && h.epsilon_0 == dyn_.epsilon_0
    }) {
        sum.resume(old);
    }
    for k in sum.log.reached + 1..=max_order {
        if deadline.is_some_and(|d| Instant::now() > d) {
            break;
        }
        let t0 = Instant::now();
        let plan = OrderPlan::new(&prep, tables, k, opts)?;
        // The shortest segment that holds every connected set of `k` operators, or the
        // cluster asked for.
        let n_k = whole.unwrap_or((k as i32 - 1) * g + 1);
        let radius = (k - 1) / 2;
        let n_mono = plan.monomials.len();
        let n_cells = lc as usize;

        // The vacuum energy and the reduced band amplitudes
        // `Σ_p [⟨p+δ|H_eff|p⟩ − δ_{δ,0} E_vac]` on the operators anchored in `0..cells`.
        // With `flagged`, only sequences that use a cell-0 operator count: the difference
        // between this segment and the one a cell shorter.
        let mut complex_hop = false;
        let mut segment = |cells: i32,
                           flagged: bool|
         -> Result<Option<SegmentOrder>, ClusterError> {
            let mut work = EvalStats {
                segments: 1,
                ..EvalStats::default()
            };
            let ops: Vec<usize> = all_ops
                .iter()
                .copied()
                .filter(|&o| dyn_.ops[o].cell < cells)
                .collect();

            let marks = if flagged {
                Marks::CellZero
            } else {
                Marks::None
            };
            let (vac_kernel, _) = dyn_.compact(&zero, &ops, marks);
            let vac_zero = vac_kernel.zero_key();
            let vac_ball = Ball::build(
                &vac_kernel,
                std::slice::from_ref(&vac_zero),
                radius,
                1 << 21,
            );
            let mut vac_roots = FxHashMap::default();
            vac_roots.insert(vac_zero.clone(), Gauss { re: 1, im: 0 });
            let mut vac_targets = FxHashMap::default();
            let used = marks.required(ops.len());
            vac_targets.insert(vac_kernel.tagged(&vac_zero, used), 0usize);
            let Some(out) = plan.run(OrderInput {
                dyn_: &vac_kernel,
                tables,
                ball: &vac_ball,
                roots: &vac_roots,
                targets: &vac_targets,
                mode: Mode::VacuumCluster,
                required: used,
                deadline,
            })?
            else {
                return Ok(None);
            };
            work.absorb(&out.stats);
            let vacuum = out.values;

            // The band, in coordinates centred on its cell-0 state. Members the segment's
            // operators cannot reach from there are spectators of this segment.
            let ops: Vec<usize> = match crate::fault::armed() {
                Some(crate::fault::Fault::DropClusterLength(length)) => ops
                    .into_iter()
                    .filter(|&o| dyn_.ops[o].cell < length as i32 - 1)
                    .collect(),
                _ => ops,
            };
            let (kernel, proj) = dyn_.compact(&members[0].2, &ops, marks);
            let in_reach: Vec<(i32, bool, Key)> = members
                .iter()
                .filter_map(|(cell, t, key)| {
                    proj.project(key)
                        .map(|compact| (*cell, touched_by(&ops, *t), compact))
                })
                .collect();
            if let Some((cell, _, _)) = members
                .iter()
                .find(|(_, t, key)| touched_by(&ops, *t) && proj.project(key).is_none())
            {
                return Err(ClusterError::Unsupported(format!(
                    "the perturbation does not connect the `{band}` particle in cell {cell} to the one in cell 0"
                )));
            }
            let seeds: Vec<Key> = q1_states
                .iter()
                .filter(|(t, _)| touched_by(&ops, *t))
                .filter_map(|(_, key)| proj.project(key))
                .collect();
            let ball = Ball::build(&kernel, &seeds, radius, 1 << 21);
            work.ball_states = work.ball_states.max(ball.dist.len() as u64);
            work.ball_radius = work.ball_radius.max(ball.radius);

            // All start cells in one search: each root carries its start in the tag word,
            // which no operator clears, so amplitudes of different starts never mix.
            let starts: Vec<&(i32, bool, Key)> =
                in_reach.iter().filter(|(_, hit, _)| *hit).collect();
            let mut roots = FxHashMap::default();
            let mut targets = FxHashMap::default();
            for (pi, (_, _, key)) in starts.iter().enumerate() {
                let tag = pi as u64 + 1;
                roots.insert(kernel.tagged(key, tag), Gauss { re: 1, im: 0 });
                for (cell, _, target) in &in_reach {
                    targets.insert(
                        kernel.tagged(target, tag | used),
                        pi * n_cells + *cell as usize,
                    );
                }
            }
            // Target indices are sparse in `pi · L_c + cell`; give every index a slot.
            let slots = starts.len() * n_cells;
            let Some(out) = plan.run_sparse(
                OrderInput {
                    dyn_: &kernel,
                    tables,
                    ball: &ball,
                    roots: &roots,
                    targets: &targets,
                    mode: Mode::OneParticle,
                    required: used,
                    deadline,
                },
                slots,
                lattice.chain && linked,
            )?
            else {
                return Ok(None);
            };
            work.absorb(&out.stats);
            complex_hop |= !out.imaginary.is_empty();
            // Σ_p of the reduced amplitudes, by displacement and monomial.
            let mut hops: BTreeMap<(i32, usize), Rational> = BTreeMap::new();
            for (j, v) in out.values.iter().enumerate() {
                let (ti, mi) = (j / n_mono, j % n_mono);
                let p = starts[ti / n_cells].0;
                let q = (ti % n_cells) as i32;
                let v = if q == p { v - &vacuum[mi] } else { v.clone() };
                if v.is_zero() {
                    continue;
                }
                let slot = hops
                    .entry((line(q) - line(p), mi))
                    .or_insert_with(Rational::zero);
                *slot = &*slot + &v;
            }
            hops.retain(|_, v| !v.is_zero());
            Ok(Some(SegmentOrder {
                vacuum,
                hops,
                stats: work,
            }))
        };

        let part = if linked && opts.shard == Shard::ByClusterLength {
            // One shard per cluster length; the term-stream kernel takes the difference.
            let Some(long) = segment(n_k, false)? else {
                break;
            };
            sum.log.stats.absorb(&long.stats);
            let short = if n_k > 1 {
                let Some(short) = segment(n_k - 1, false)? else {
                    break;
                };
                sum.log.stats.absorb(&short.stats);
                Some(short)
            } else {
                None
            };
            crate::kir::subtract_shards(
                k,
                &plan.bound,
                &plan.monomials,
                opts,
                &long,
                short.as_ref(),
                &mut sum.log.stats,
            )?
        } else {
            let Some(part) = segment(n_k, linked)? else {
                break;
            };
            sum.log.stats.absorb(&part.stats);
            part
        };
        // Individual operators can carry phases even when every hop is real.
        // On the first complex amplitude, resume from the last complete real
        // order. The graph checks both conjugate directions and the vacuum.
        if complex_hop && let Some(vacuum) = vacuum {
            let old = sum.finish(&prep, roles, size, max_order, (band, band_row))?;
            return graph::hopping(
                sir,
                lattice,
                roles,
                max_order,
                tables,
                vacuum,
                opts,
                Some(old),
            )
            .map(|series| (series, extra));
        }
        let per_cell = part.vacuum;
        let order_k = part.hops;
        for (mono, value) in plan.monomials.iter().zip(&per_cell) {
            if !value.is_zero() {
                extra.vacuum.insert(mono.clone(), value.clone());
            }
            let Some(vacuum) = vacuum else {
                continue;
            };
            let ring = vacuum
                .terms
                .get(mono)
                .cloned()
                .unwrap_or_else(Rational::zero);
            if *value != ring && crate::fault::self_checks_enabled() {
                return Err(ClusterError::Stabilizer(format!(
                    "the order-{k} vacuum energy per cell at exponents {mono:?} is {value} from chain segments but {ring} from the ring; the linked-cluster subtraction is inconsistent"
                )));
            }
        }
        for ((d, mi), v) in order_k {
            if v.is_zero() {
                continue;
            }
            if d.unsigned_abs() > k * g.unsigned_abs() {
                return Err(ClusterError::Stabilizer(format!(
                    "order {k} moves the particle by {d} cells, more than {k} operators of range {g} can"
                )));
            }
            sum.add(k, [d, 0], &plan.monomials[mi], v);
        }
        extra.bounds.push(plan.bound.clone());
        sum.log.record(k, &plan, t0);
    }

    // Every displacement the reached orders can produce, zero or not.
    let range = sum.log.reached as i32 * g;
    sum.hops.retain(|d, _| d[0].abs() <= range);
    sum.terms.retain(|d, _| d[0].abs() <= range);
    for d in -range..=range {
        sum.hops.entry([d, 0]).or_default();
    }
    let series = sum.finish(&prep, roles, size, max_order, (band, band_row))?;
    Ok((series, extra))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gauss_rotation_by_quarter_turns() {
        let a = Gauss { re: 3, im: 5 };
        assert_eq!(a.times(1, 1), Some(Gauss { re: -5, im: 3 }));
        assert_eq!(a.times(2, 2), Some(Gauss { re: -6, im: -10 }));
        assert_eq!(a.times(3, 1), Some(Gauss { re: 5, im: -3 }));
        assert_eq!(
            Gauss {
                re: i128::MAX,
                im: 0
            }
            .times(0, 2),
            None
        );
    }

    #[test]
    fn assignments_vary_each_integer_once() {
        let roles = ParamRoles::single("x", &[], &["J", "K"]);
        let a = test_assignments(&roles);
        assert_eq!(a.len(), 3);
        assert_eq!(a[1]["J"], 2);
        assert_eq!(a[1]["K"], 1);
        assert_eq!(a[2]["K"], 2);
    }
}
