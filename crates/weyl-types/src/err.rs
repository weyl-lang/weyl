//! Tripartite error lattice `Err = Trunc × EpiKind`.
//!

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use smol_str::SmolStr;
use weyl_num::Rational;

/// Ordered variable set defining the ambient polynomial ring for a monomial ideal.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct VarSet {
    pub vars: Vec<SmolStr>,
}

impl VarSet {
    pub fn empty() -> Self {
        Self { vars: Vec::new() }
    }

    pub fn new(mut vars: Vec<SmolStr>) -> Self {
        vars.sort();
        vars.dedup();
        Self { vars }
    }

    pub fn len(&self) -> usize {
        self.vars.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vars.is_empty()
    }

    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.vars.binary_search_by(|v| v.as_str().cmp(name)).ok()
    }

    pub fn union(&self, other: &Self) -> Self {
        let mut combined = self.vars.clone();
        combined.extend(other.vars.iter().cloned());
        Self::new(combined)
    }
}

/// Monomial exponent vector in a fixed [`VarSet`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize)]
pub struct ExponentVector(pub SmallVec<[u32; 4]>);

impl ExponentVector {
    pub fn zero(n: usize) -> Self {
        Self(SmallVec::from_elem(0, n))
    }

    pub fn from_slice(s: &[u32]) -> Self {
        Self(SmallVec::from_slice(s))
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// True iff monomial `self` divides `other` (i.e., `self[i] <= other[i]` for all `i`).
    pub fn divides(&self, other: &Self) -> bool {
        debug_assert_eq!(self.0.len(), other.0.len());
        self.0.iter().zip(&other.0).all(|(a, b)| a <= b)
    }

    /// Monomial multiplication (componentwise addition of exponents).
    pub fn mul_mono(&self, other: &Self) -> Self {
        debug_assert_eq!(self.0.len(), other.0.len());
        Self(
            self.0
                .iter()
                .zip(&other.0)
                .map(|(a, b)| a.checked_add(*b).expect("truncation exponent overflow"))
                .collect(),
        )
    }

    /// Monomial least common multiple (componentwise maximum of exponents).
    pub fn lcm(&self, other: &Self) -> Self {
        debug_assert_eq!(self.0.len(), other.0.len());
        Self(
            self.0
                .iter()
                .zip(&other.0)
                .map(|(&a, &b)| a.max(b))
                .collect(),
        )
    }

    pub fn total_degree(&self) -> u32 {
        let sum: u64 = self.0.iter().map(|&e| u64::from(e)).sum();
        u32::try_from(sum).unwrap_or(u32::MAX)
    }
}

/// Truncation remainder monomial ideal $I$.
///
/// Order: $I \le J \iff I \subseteq J$.
/// - `Exact` = zero ideal $\emptyset$ (bottom element $\bot$).
/// - `join` = ideal sum $I + J$.
/// - `meet` = ideal intersection $I \cap J$.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
pub struct Trunc {
    pub vars: VarSet,
    generators: Vec<ExponentVector>,
    total: Option<u32>,
}

impl<'de> Deserialize<'de> for Trunc {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct RawTrunc {
            vars: VarSet,
            generators: Vec<ExponentVector>,
            total: Option<u32>,
        }
        let raw = RawTrunc::deserialize(deserializer)?;
        if !raw.vars.vars.windows(2).all(|w| w[0] < w[1]) {
            return Err(serde::de::Error::custom(
                "Trunc.vars must be strictly sorted without duplicates",
            ));
        }
        let n = raw.vars.len();
        if let Some(bad) = raw.generators.iter().find(|g| g.0.len() != n) {
            return Err(serde::de::Error::custom(format!(
                "Trunc generator length {} does not match variable count {n}",
                bad.0.len()
            )));
        }
        if let Some(order) = raw.total {
            if order == 0 || n < 2 || !raw.generators.is_empty() {
                return Err(serde::de::Error::custom("invalid total-degree ideal"));
            }
            return Ok(Self::power(raw.vars, order));
        }
        Ok(Self::from_generators(raw.vars, raw.generators))
    }
}

impl Trunc {
    /// Zero ideal (exact, no truncation remainder).
    pub fn exact() -> Self {
        Self {
            vars: VarSet::empty(),
            total: None,
            generators: Vec::new(),
        }
    }

    /// Unit ideal $\langle 1 \rangle$ (represents valuation 0 / constant term present).
    pub fn unit() -> Self {
        Self {
            vars: VarSet::empty(),
            total: None,
            generators: vec![ExponentVector::zero(0)],
        }
    }

    /// Build a canonical [`Trunc`] from a variable set and generator list (Dickson-reduced).
    pub fn from_generators(vars: VarSet, gens: Vec<ExponentVector>) -> Self {
        let reduced = dickson_reduce(gens);
        canonicalize_varset(vars, reduced)
    }

    /// Box truncation ideal $\langle x_0^{n_0}, x_1^{n_1}, \dots \rangle$.
    pub fn box_trunc(specs: &[(&str, u32)]) -> Self {
        if specs.is_empty() {
            return Self::exact();
        }
        let vars = VarSet::new(specs.iter().map(|(v, _)| SmolStr::new(*v)).collect());
        let mut gens = Vec::with_capacity(specs.len());
        for &(name, order) in specs {
            let mut exp = ExponentVector::zero(vars.len());
            if let Some(idx) = vars.index_of(name) {
                exp.0[idx] = order;
            }
            gens.push(exp);
        }
        Self::from_generators(vars, gens)
    }

    /// Total-order truncation ideal $\langle x_0^{a_0}\cdots x_{k-1}^{a_{k-1}} : \sum a_i = \text{order} \rangle$.
    ///
    /// Keeping through total order 10 corresponds to `order = 11` (first unknown order).
    pub fn total_trunc(var_names: &[&str], order: u32) -> Self {
        if var_names.is_empty() {
            return Self::exact();
        }
        if order == 0 {
            return Self::unit();
        }
        let vars = VarSet::new(var_names.iter().map(|v| SmolStr::new(*v)).collect());
        Self::power(vars, order)
    }

    fn power(vars: VarSet, order: u32) -> Self {
        if order == 0 {
            return Self::unit();
        }
        match vars.vars.as_slice() {
            [] => Self::exact(),
            [v] => Self::box_trunc(&[(v, order)]),
            _ => Self {
                vars,
                generators: Vec::new(),
                total: Some(order),
            },
        }
    }

    pub fn minimum_degree(&self) -> Option<u32> {
        self.total.or_else(|| {
            self.generators
                .iter()
                .map(ExponentVector::total_degree)
                .min()
        })
    }

    pub fn total_order(&self) -> Option<u32> {
        if self.vars.len() == 1 {
            self.minimum_degree()
        } else {
            self.total
        }
    }

    pub fn contains(&self, mono: &ExponentVector) -> bool {
        match self.total {
            Some(n) => mono.total_degree() >= n,
            None => self.generators.iter().any(|g| g.divides(mono)),
        }
    }

    pub fn is_exact(&self) -> bool {
        self.generators.is_empty() && self.total.is_none()
    }

    /// Embed this ideal into a superset [`VarSet`].
    fn embed(&self, target: &VarSet) -> Vec<ExponentVector> {
        let map: Vec<usize> = self
            .vars
            .vars
            .iter()
            .map(|v| {
                target
                    .index_of(v)
                    .expect("target must be a superset VarSet")
            })
            .collect();
        let mut expanded = Vec::new();
        let basis = if let Some(n) = self.total {
            enumerate_compositions(map.len(), 0, n, &mut vec![0; map.len()], &mut expanded);
            &expanded
        } else {
            &self.generators
        };
        basis
            .iter()
            .map(|g| {
                let mut out = ExponentVector::zero(target.len());
                for (old_i, &exp) in g.0.iter().enumerate() {
                    out.0[map[old_i]] = exp;
                }
                out
            })
            .collect()
    }

    /// Ideal inclusion $I \subseteq J$: every generator of `self` is divisible by some generator of `other`.
    pub fn leq(&self, other: &Self) -> bool {
        if let Some(n) = other.total_order() {
            let indices: Vec<_> = self
                .vars
                .vars
                .iter()
                .enumerate()
                .filter_map(|(i, v)| other.vars.index_of(v).map(|_| i))
                .collect();
            if let Some(m) = self.total {
                return indices.len() == self.vars.len() && m >= n;
            }
            return self
                .generators
                .iter()
                .all(|g| indices.iter().map(|&i| u64::from(g.0[i])).sum::<u64>() >= u64::from(n));
        }
        if self.is_exact() || other.is_unit() {
            return true;
        }
        if other.is_exact() {
            return false;
        }
        if let Some(n) = self.total {
            let mut upper = ExponentVector::zero(other.vars.len());
            for v in &self.vars.vars {
                let Some(i) = other.vars.index_of(v) else {
                    return false;
                };
                upper.0[i] = n;
            }
            let mut boxes = vec![upper];
            while let Some(bound) = boxes.pop() {
                if bound.total_degree() < n {
                    continue;
                }
                let Some(g) = other.generators.iter().find(|g| g.divides(&bound)) else {
                    return false;
                };
                for (i, &e) in g.0.iter().enumerate() {
                    if e > 0 {
                        let mut smaller = bound.clone();
                        smaller.0[i] = e - 1;
                        boxes.push(smaller);
                    }
                }
            }
            return true;
        }
        let unified = self.vars.union(&other.vars);
        let a = self.embed(&unified);
        let b = other.embed(&unified);
        a.iter().all(|ga| b.iter().any(|gb| gb.divides(ga)))
    }

    /// Ideal sum $I + J$ (least upper bound / join in the distributive lattice).
    pub fn join(&self, other: &Self) -> Self {
        if self.leq(other) {
            return other.clone();
        }
        if other.leq(self) {
            return self.clone();
        }
        let unified = self.vars.union(&other.vars);
        let mut gens = self.embed(&unified);
        gens.extend(other.embed(&unified));
        Self::from_generators(unified, gens)
    }

    /// Ideal intersection $I \cap J$ (greatest lower bound / meet in the distributive lattice).
    pub fn meet(&self, other: &Self) -> Self {
        if self.leq(other) {
            return self.clone();
        }
        if other.leq(self) {
            return other.clone();
        }
        let unified = self.vars.union(&other.vars);
        let a = self.embed(&unified);
        let b = other.embed(&unified);
        let mut gens = Vec::with_capacity(a.len() * b.len());
        for ga in &a {
            for gb in &b {
                gens.push(ga.lcm(gb));
            }
        }
        Self::from_generators(unified, gens)
    }

    /// Ideal product $I \cdot J$.
    pub fn mul_ideal(&self, other: &Self) -> Self {
        if self.is_unit() {
            return other.clone();
        }
        if other.is_unit() {
            return self.clone();
        }
        if self.vars == other.vars
            && let (Some(a), Some(b)) = (self.total, other.total)
        {
            return Self::power(
                self.vars.clone(),
                a.checked_add(b).expect("truncation exponent overflow"),
            );
        }
        if self.is_exact() || other.is_exact() {
            return Self::exact();
        }
        let unified = self.vars.union(&other.vars);
        let a = self.embed(&unified);
        let b = other.embed(&unified);
        let mut gens = Vec::with_capacity(a.len() * b.len());
        for ga in &a {
            for gb in &b {
                gens.push(ga.mul_mono(gb));
            }
        }
        Self::from_generators(unified, gens)
    }

    /// Shift truncation remainder downward by a divisor's valuation:
    /// dividing `O(x^n)` by a quantity of valuation `x^k` yields `O(x^{n-k})` (saturating at 0).
    pub fn div_by_valuation(&self, val: &Valuation) -> Self {
        if self.is_exact() || val.has_constant_term() || val.support_ideal.is_exact() {
            return self.clone();
        }
        if let Some(n) = self.total {
            let divisor = &val.support_ideal;
            let indices: Vec<_> = divisor
                .vars
                .vars
                .iter()
                .enumerate()
                .filter_map(|(i, v)| self.vars.index_of(v).map(|_| i))
                .collect();
            let shift = if indices.is_empty() {
                0
            } else {
                divisor.total.unwrap_or_else(|| {
                    divisor
                        .generators
                        .iter()
                        .map(|g| {
                            indices
                                .iter()
                                .fold(0u32, |sum, &i| sum.saturating_add(g.0[i]))
                        })
                        .max()
                        .unwrap_or(0)
                })
            };
            return Self::power(self.vars.clone(), n.saturating_sub(shift));
        }
        let unified = self.vars.union(&val.support_ideal.vars);
        let a = self.embed(&unified);
        let d = val.support_ideal.embed(&unified);
        let mut gens = Vec::with_capacity(a.len() * d.len());
        for ga in &a {
            for gd in &d {
                let shifted: smallvec::SmallVec<[u32; 4]> =
                    ga.0.iter()
                        .zip(gd.0.iter())
                        .map(|(&ea, &ed)| ea.saturating_sub(ed))
                        .collect();
                gens.push(ExponentVector(shifted));
            }
        }
        Self::from_generators(unified, gens)
    }

    /// Formal derivative with respect to `var`: drops the exponent of `var` by 1.
    pub fn derivative(&self, var: &str) -> Self {
        let Some(idx) = self.vars.index_of(var) else {
            return self.clone();
        };
        if let Some(n) = self.total {
            return Self::power(self.vars.clone(), n - 1);
        }
        let mut gens = Vec::new();
        for g in &self.generators {
            if g.0[idx] > 0 {
                let mut next = g.clone();
                next.0[idx] -= 1;
                gens.push(next);
            } else {
                gens.push(g.clone());
            }
        }
        Self::from_generators(self.vars.clone(), gens)
    }

    /// Formal substitution `var = 0`: drops generators containing `var`.
    pub fn substitute_zero(&self, var: &str) -> Self {
        let Some(idx) = self.vars.index_of(var) else {
            return self.clone();
        };
        let mut new_vars = self.vars.vars.clone();
        new_vars.remove(idx);
        if let Some(n) = self.total {
            return Self::power(VarSet { vars: new_vars }, n);
        }
        let mut gens = Vec::new();
        for g in &self.generators {
            if g.0[idx] == 0 {
                let mut next = g.0.clone();
                next.remove(idx);
                gens.push(ExponentVector(next));
            }
        }
        Self::from_generators(VarSet { vars: new_vars }, gens)
    }

    /// Project out an extrapolated variable `var` for `estimate ... in var`:
    /// generators involving `var` are absorbed into the epistemic source, while any
    /// truncation ideal in the remaining variables is preserved.
    pub fn extrapolate_var(&self, var: &str) -> Self {
        self.substitute_zero(var)
    }

    /// Lowest total degree of any remainder generator involving `var`.
    ///
    /// For a total-order ideal $O((x_1, \dots)^n)$ this is `n`; for a box or mixed
    /// ideal such as $O(t^5, h^2)$ this returns `5` for `t` rather than `2`.
    pub fn order_of(&self, var: &str) -> Option<u32> {
        let idx = self.vars.index_of(var)?;
        if let Some(n) = self.total {
            return Some(n);
        }
        self.generators
            .iter()
            .filter(|g| g.0[idx] > 0)
            .map(ExponentVector::total_degree)
            .min()
    }

    /// True iff this ideal is the unit ideal $\langle 1 \rangle$ (contains the constant monomial $1$).
    pub fn is_unit(&self) -> bool {
        self.generators
            .iter()
            .any(|g| g.0.iter().all(|&exp| exp == 0))
    }
}

impl Default for Trunc {
    fn default() -> Self {
        Self::exact()
    }
}

impl fmt::Display for Trunc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_exact() {
            return write!(f, "exact");
        }
        let mut expanded = Vec::new();
        let generators = if let Some(n) = self.total {
            let mut count = 1u64;
            for i in 1..self.vars.len() as u64 {
                count = count * (u64::from(n) + i) / i;
                if count > 32 {
                    return write!(f, "O(({})^{n})", self.vars.vars.join(", "));
                }
            }
            let mut powers = vec![0; self.vars.len()];
            enumerate_compositions(powers.len(), 0, n, &mut powers, &mut expanded);
            &expanded
        } else {
            &self.generators
        };
        write!(f, "O(")?;
        for (i, g) in generators.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            let mut printed = false;
            for (v_idx, &exp) in g.0.iter().enumerate() {
                if exp == 0 {
                    continue;
                }
                if printed {
                    write!(f, "·")?;
                }
                if exp == 1 {
                    write!(f, "{}", self.vars.vars[v_idx])?;
                } else {
                    write!(f, "{}^{}", self.vars.vars[v_idx], exp)?;
                }
                printed = true;
            }
            if !printed {
                write!(f, "1")?;
            }
        }
        write!(f, ")")
    }
}

/// Remove redundant generators (any element divisible by another) and sort canonically.
fn dickson_reduce(mut gens: Vec<ExponentVector>) -> Vec<ExponentVector> {
    gens.sort();
    gens.dedup();
    let mut minimal: Vec<ExponentVector> = Vec::with_capacity(gens.len());
    for g in gens {
        if minimal.iter().any(|m| m.divides(&g)) {
            continue;
        }
        minimal.retain(|m| !g.divides(m));
        minimal.push(g);
    }
    minimal.sort();
    minimal
}

/// Prune variables that have exponent 0 in every generator so ideal equality is canonical.
fn canonicalize_varset(vars: VarSet, gens: Vec<ExponentVector>) -> Trunc {
    if gens.is_empty() {
        return Trunc::exact();
    }
    let keep: Vec<usize> = (0..vars.len())
        .filter(|&i| gens.iter().any(|g| g.0[i] > 0))
        .collect();
    if keep.len() == vars.len() {
        if vars.len() > 1
            && let Some(n) = gens.first().map(ExponentVector::total_degree)
            && gens.iter().all(|g| g.total_degree() == n)
        {
            let mut count = 1u128;
            for i in 1..vars.len() as u128 {
                count = count * (u128::from(n) + i) / i;
                if count > gens.len() as u128 {
                    break;
                }
            }
            if count == gens.len() as u128 {
                return Trunc::power(vars, n);
            }
        }
        return Trunc {
            vars,
            total: None,
            generators: gens,
        };
    }
    let new_vars = VarSet {
        vars: keep.iter().map(|&i| vars.vars[i].clone()).collect(),
    };
    let new_gens: Vec<ExponentVector> = gens
        .into_iter()
        .map(|g| ExponentVector(keep.iter().map(|&i| g.0[i]).collect()))
        .collect();
    Trunc::from_generators(new_vars, new_gens)
}

fn enumerate_compositions(
    k: usize,
    idx: usize,
    rem: u32,
    cur: &mut [u32],
    out: &mut Vec<ExponentVector>,
) {
    if idx + 1 == k {
        cur[idx] = rem;
        out.push(ExponentVector::from_slice(cur));
        return;
    }
    for v in 0..=rem {
        cur[idx] = v;
        enumerate_compositions(k, idx + 1, rem - v, cur, out);
    }
}

/// Epistemic uncertainty source tag (static type component).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum EpiSource {
    ExternalInference {
        backend: String,
        seed: u64,
        samples: u64,
    },
    ObservableMapping {
        mapping: String,
        conditions: String,
        errors: String,
    },
    PadeSpread {
        family: String,
    },
    TruncationAt {
        var: SmolStr,
        order: u32,
    },
    MonteCarlo {
        samples: u64,
    },
    NeuralPotential {
        model: String,
    },
    FloatingPoint {
        input: String,
        accumulation: String,
    },
    External(String),
    /// Explicit boson occupation truncation `n ≤ max_occupation`.
    BosonTruncation {
        field: String,
        max_occupation: u16,
    },
    /// Continuum extrapolation without a proof of convergence.
    ScalingLimit,
    /// Physical interaction or idealization explicitly omitted by the model
    /// (e.g. interchain coupling, phonons, spin-orbit coupling).
    ModelOmission(ModelOmission),
}

/// A physical interaction or idealization a model leaves out.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ModelOmission {
    pub name: SmolStr,
    pub detail: String,
    /// Its nominal size, in the units of the model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<Rational>,
}

impl ModelOmission {
    pub fn budget_entry(&self) -> BudgetEntry {
        let Self {
            name,
            detail,
            scale,
        } = self;
        BudgetEntry {
            source: BudgetSource::ModelAssumption,
            detail: match scale {
                Some(s) => format!("{name} ({detail}, nominal scale {s})"),
                None => format!("{name} ({detail})"),
            },
            standing: scale.as_ref().map_or(BudgetStanding::Formal, |s| {
                BudgetStanding::Diagnostic(s.to_f64())
            }),
        }
    }
}

/// Static propagation strategy for epistemic uncertainties.
#[derive(
    Debug, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
pub enum EpiMethod {
    #[default]
    Exact,
    JointEnsemble,
    LinearizedDelta,
    ConservativeBound,
}

impl EpiMethod {
    pub fn join(self, other: Self) -> Self {
        self.max(other)
    }
}

/// Static epistemic component of [`Err`] (numeric variance is NOT part of type identity).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct EpiKind {
    pub sources: Vec<EpiSource>,
    pub method: EpiMethod,
}

impl EpiKind {
    pub fn exact() -> Self {
        Self {
            sources: Vec::new(),
            method: EpiMethod::Exact,
        }
    }

    pub fn from_source(source: EpiSource, method: EpiMethod) -> Self {
        Self {
            sources: vec![source],
            method,
        }
    }

    pub fn is_exact(&self) -> bool {
        self.sources.is_empty()
    }

    pub fn join(&self, other: &Self) -> Self {
        let mut sources = self.sources.clone();
        sources.extend(other.sources.iter().cloned());
        sources.sort();
        sources.dedup();
        let method = if sources.is_empty() {
            EpiMethod::Exact
        } else {
            self.method.join(other.method)
        };
        Self { sources, method }
    }

    pub fn leq(&self, other: &Self) -> bool {
        self.sources
            .iter()
            .all(|s| other.sources.binary_search(s).is_ok())
            && self.method <= other.method
    }
}

impl fmt::Display for EpiKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.sources.is_empty() {
            return write!(f, "none");
        }
        let labels: Vec<String> = self
            .sources
            .iter()
            .map(|s| match s {
                EpiSource::PadeSpread { family } => format!("PadeSpread({family})"),
                EpiSource::TruncationAt { var, order } => format!("TruncationAt({var}^{order})"),
                EpiSource::MonteCarlo { samples } => format!("MonteCarlo({samples})"),
                EpiSource::NeuralPotential { model } => format!("Neural({model})"),
                EpiSource::BosonTruncation {
                    field,
                    max_occupation,
                } => format!("BosonTruncation({field} ≤ {max_occupation})"),
                EpiSource::ScalingLimit => "ScalingLimit".to_string(),
                EpiSource::ModelOmission(ModelOmission {
                    name,
                    detail,
                    scale,
                }) => match scale {
                    Some(s) => format!("ModelOmission({name}: {detail}, scale ~ {s})"),
                    None => format!("ModelOmission({name}: {detail})"),
                },
                EpiSource::FloatingPoint {
                    input,
                    accumulation,
                } => format!("Roundoff({input},{accumulation})"),
                EpiSource::ExternalInference {
                    backend,
                    seed,
                    samples,
                } => format!("ExternalInference({backend}, seed={seed}, samples={samples})"),
                EpiSource::ObservableMapping {
                    mapping,
                    conditions,
                    errors,
                } => format!("{mapping} ({conditions}, {errors})"),
                EpiSource::External(name) => name.clone(),
            })
            .collect();
        write!(f, "Epi{{{}}}", labels.join(", "))
    }
}

/// Static error grade `Err = Trunc × EpiKind`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct Err {
    pub trunc: Trunc,
    pub epi: EpiKind,
}

impl Err {
    pub fn exact() -> Self {
        Self {
            trunc: Trunc::exact(),
            epi: EpiKind::exact(),
        }
    }

    pub fn perturbative(trunc: Trunc) -> Self {
        Self {
            trunc,
            epi: EpiKind::exact(),
        }
    }

    pub fn sliced_total(keep: Option<&str>, fixed: &[&str], first_unknown: u32) -> Self {
        let vars: Vec<_> = keep.into_iter().chain(fixed.iter().copied()).collect();
        let mut err = Self::perturbative(Trunc::total_trunc(&vars, first_unknown));
        for &name in fixed {
            err.epi = err.epi.join(&EpiKind::from_source(
                EpiSource::TruncationAt {
                    var: name.into(),
                    order: first_unknown,
                },
                EpiMethod::ConservativeBound,
            ));
        }
        err
    }

    pub fn epistemic(epi: EpiKind) -> Self {
        Self {
            trunc: Trunc::exact(),
            epi,
        }
    }

    pub fn is_exact(&self) -> bool {
        self.trunc.is_exact() && self.epi.is_exact()
    }
}

impl fmt::Display for Err {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.trunc.is_exact(), self.epi.is_exact()) {
            (true, true) => write!(f, "exact"),
            (false, true) => write!(f, "{}", self.trunc),
            (true, false) => write!(f, "{}", self.epi),
            (false, false) => write!(f, "{} + {}", self.trunc, self.epi),
        }
    }
}

/// Where a contribution to the error of a result comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetSource {
    ObservableMapping,
    Truncation,
    FiniteCluster,
    Extrapolation,
    Sampling,
    Backend,
    Input,
    ModelAssumption,
}

impl fmt::Display for BudgetSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ObservableMapping => "observable mapping",
            Self::Truncation => "truncation",
            Self::FiniteCluster => "finite cluster",
            Self::Extrapolation => "extrapolation",
            Self::Sampling => "sampling",
            Self::Backend => "numerical back end",
            Self::Input => "input",
            Self::ModelAssumption => "model assumption",
        })
    }
}

/// What is known about the size of a contribution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetStanding {
    /// A bound with an independent justification.
    Bound(f64),
    /// A measured number that bounds nothing: the spread of an approximant family, the
    /// discrepancy from a reference on a finite cluster.
    Diagnostic(f64),
    /// Only the form of the remainder is known.
    Formal,
}

/// One contribution to the error of a result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BudgetEntry {
    pub source: BudgetSource,
    pub detail: String,
    pub standing: BudgetStanding,
}

impl fmt::Display for BudgetEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", self.source, self.detail)?;
        match self.standing {
            BudgetStanding::Bound(b) => write!(f, " ≤ {b:.1e} (bound)"),
            BudgetStanding::Diagnostic(d) => write!(f, " ~ {d:.1e} (diagnostic, not a bound)"),
            BudgetStanding::Formal => write!(f, " (form of the remainder only)"),
        }
    }
}

impl Err {
    /// The sources of error the tag records, one entry each. A tag carries no numbers other
    /// than declared scales, so every other entry stands as [`BudgetStanding::Formal`].
    pub fn budget(&self) -> Vec<BudgetEntry> {
        let truncation = (!self.trunc.is_exact()).then(|| BudgetEntry {
            source: BudgetSource::Truncation,
            detail: self.trunc.to_string(),
            standing: BudgetStanding::Formal,
        });
        truncation
            .into_iter()
            .chain(self.epi.sources.iter().map(EpiSource::budget_entry))
            .collect()
    }
}

impl EpiSource {
    /// Whether the source is an idealization of the model itself, which every result of the
    /// model shares, and not a step of the derivation.
    pub fn idealizes_model(&self) -> bool {
        matches!(self, Self::ModelOmission(_) | Self::BosonTruncation { .. })
    }

    pub fn budget_entry(&self) -> BudgetEntry {
        let formal = |source, detail: String| BudgetEntry {
            source,
            detail,
            standing: BudgetStanding::Formal,
        };
        match self {
            EpiSource::ExternalInference {
                backend,
                seed,
                samples,
            } => formal(
                BudgetSource::Backend,
                format!("{backend} seed={seed} samples={samples}"),
            ),
            EpiSource::ObservableMapping {
                mapping,
                conditions,
                errors,
            } => formal(
                BudgetSource::ObservableMapping,
                format!("{mapping}: {conditions}, {errors}"),
            ),
            EpiSource::PadeSpread { family } => formal(BudgetSource::Extrapolation, family.clone()),
            EpiSource::BosonTruncation {
                field,
                max_occupation,
            } => formal(
                BudgetSource::Truncation,
                format!("boson occupation truncation {field} ≤ {max_occupation}"),
            ),
            EpiSource::ScalingLimit => {
                formal(BudgetSource::Extrapolation, "scaling limit".to_string())
            }
            EpiSource::ModelOmission(omission) => omission.budget_entry(),
            EpiSource::TruncationAt { var, order } => formal(
                BudgetSource::Truncation,
                format!("of the input series at {var}^{order}"),
            ),
            EpiSource::MonteCarlo { samples } => {
                formal(BudgetSource::Sampling, format!("{samples} samples"))
            }
            EpiSource::NeuralPotential { model } => {
                formal(BudgetSource::Backend, format!("neural potential {model}"))
            }
            EpiSource::FloatingPoint {
                input,
                accumulation,
            } => formal(
                BudgetSource::Backend,
                format!("roundoff, input {input}, accumulation {accumulation}"),
            ),
            EpiSource::External(name) => formal(BudgetSource::Backend, name.clone()),
        }
    }
}

/// Leading Laurent-monomial scaling of a derived parameter produced by an earlier
/// expansion (e.g. `J ~ 4 t² / U` has `exponents = { t: +2, U: -1 }`), or of a second-stage
/// expansion parameter defined as a ratio (e.g. `eps2 = h / J` has `{ h: +1, J: -1 }`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScaleLaw {
    pub var: SmolStr,
    pub exponents: BTreeMap<SmolStr, i32>,
}

/// Failure when substituting derived small-parameter scalings into a cascaded expansion
/// produces a negative power of a small parameter (invalidating naive `Trunc::join`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NegativePowerError {
    pub stage2_param: SmolStr,
    pub substituted_param: SmolStr,
    pub singular_var: SmolStr,
    pub power: i32,
}

impl fmt::Display for NegativePowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.power == 0 {
            write!(
                f,
                "cascaded expansion in `{}` substituting `{}` yields an order-1 (non-small) parameter or cyclic scaling; naive truncation join is invalid",
                self.stage2_param, self.substituted_param
            )
        } else {
            write!(
                f,
                "cascaded expansion in `{}` substituting `{}` yields negative power `{}^{}`; naive truncation join is invalid without an explicit joint power-counting law",
                self.stage2_param, self.substituted_param, self.singular_var, self.power
            )
        }
    }
}

/// Recursively resolve a parameter `var` through `law_map` / `joint_map` to primitive
/// variables, detecting cyclic substitution chains of arbitrary depth.
fn resolve_scale_var(
    var: &SmolStr,
    law_map: &BTreeMap<SmolStr, BTreeMap<SmolStr, i32>>,
    joint_map: &BTreeMap<SmolStr, BTreeMap<SmolStr, i32>>,
    visiting: &mut BTreeSet<SmolStr>,
    memo: &mut BTreeMap<SmolStr, (BTreeMap<SmolStr, i32>, Option<SmolStr>)>,
) -> Result<(BTreeMap<SmolStr, i32>, Option<SmolStr>), NegativePowerError> {
    if let Some(cached) = memo.get(var) {
        return Ok(cached.clone());
    }
    let Some(rhs) = law_map.get(var).or_else(|| joint_map.get(var)) else {
        return Ok((BTreeMap::from([(var.clone(), 1)]), None));
    };
    if !visiting.insert(var.clone()) {
        return Err(NegativePowerError {
            stage2_param: var.clone(),
            substituted_param: var.clone(),
            singular_var: var.clone(),
            power: 0,
        });
    }
    let mut acc: BTreeMap<SmolStr, i32> = BTreeMap::new();
    let mut used_sub = if law_map.contains_key(var) {
        Some(var.clone())
    } else {
        None
    };
    for (k, &pow) in rhs {
        if pow == 0 {
            continue;
        }
        let (sub_exps, inner_sub) = resolve_scale_var(k, law_map, joint_map, visiting, memo)?;
        if used_sub.is_none() {
            used_sub = inner_sub;
        }
        for (sk, &sp) in &sub_exps {
            let entry = acc.entry(sk.clone()).or_insert(0);
            *entry = entry.saturating_add(pow.saturating_mul(sp));
        }
    }
    visiting.remove(var);
    acc.retain(|_, v| *v != 0);
    let out = (acc, used_sub);
    memo.insert(var.clone(), out.clone());
    Ok(out)
}

/// Compose a first-stage truncation ideal `stage1` with a second-stage truncation ideal
/// `stage2` after substituting derived parameter scalings `substitutions` (e.g. `J ~ t^2`,
/// `eps2 = h / J`) and optional user-declared joint power-counting laws `joint_scaling`
/// (e.g. `h ~ t^3`).
///
/// Handles both explicit generator ideals and compact `Trunc::total_trunc` ideals,
/// resolves substitution chains to arbitrary depth (rejecting cycles), rejects negative
/// powers of small parameters (e.g. `h / J ~ h · t^{-2}`), and rejects order-1 (non-small)
/// substituted expansion parameters (e.g. `h ~ t^2 => h/J ~ t^0`).
pub fn compose_trunc_with_substitution(
    stage1: &Trunc,
    stage2: &Trunc,
    substitutions: &[ScaleLaw],
    joint_scaling: &[ScaleLaw],
) -> Result<Trunc, NegativePowerError> {
    let laws = |rules: &[ScaleLaw]| {
        rules
            .iter()
            .map(|law| (law.var.clone(), law.exponents.clone()))
            .collect::<BTreeMap<_, _>>()
    };
    let law_map = laws(substitutions);
    let joint_map = laws(joint_scaling);
    let mut memo = BTreeMap::new();
    let mut params = Vec::new();
    let mut small_vars = BTreeSet::new();
    let mut all_vars = BTreeSet::new();
    // Both stages use the same scaling laws. Resolve shared parameters once,
    // keeping the declaration order for diagnostics.
    for var in stage1.vars.vars.iter().chain(&stage2.vars.vars) {
        if !small_vars.insert(var.clone()) {
            continue;
        }
        let (exps, used_sub) =
            resolve_scale_var(var, &law_map, &joint_map, &mut BTreeSet::new(), &mut memo)?;
        all_vars.extend(
            exps.iter()
                .filter(|(_, pow)| **pow > 0)
                .map(|(k, _)| k.clone()),
        );
        params.push((var, exps, used_sub));
    }

    // Even a primitive introduced by a later stage is small in both stages.
    small_vars.extend(all_vars.iter().cloned());
    let mut resolved = BTreeMap::new();
    for (var, exps, used_sub) in params {
        let error = |key: &SmolStr, power| NegativePowerError {
            stage2_param: var.clone(),
            substituted_param: used_sub.clone().unwrap_or_else(|| var.clone()),
            singular_var: key.clone(),
            power,
        };
        for (k, &pow) in &exps {
            if pow < 0 && small_vars.contains(k) {
                return Err(error(k, pow));
            }
        }
        // An order-one parameter is invalid after cancellation.
        if !exps.values().any(|&p| p > 0) {
            return Err(error(var, 0));
        }
        resolved.insert(var, exps);
    }
    let var_vec: Vec<SmolStr> = all_vars.into_iter().collect();
    let var_idx: BTreeMap<&str, usize> = var_vec
        .iter()
        .enumerate()
        .map(|(i, v)| (v.as_str(), i))
        .collect();
    let var_set = VarSet {
        vars: var_vec.clone(),
    };

    let mut generators: Vec<ExponentVector> = Vec::new();
    // Expand compact `total_trunc` and apply joint/derived scaling laws to BOTH stages.
    for stage in [stage1, stage2] {
        for g in stage.embed(&stage.vars) {
            let mut v = vec![0u32; var_vec.len()];
            for (sv, &exp) in stage.vars.vars.iter().zip(g.0.iter()) {
                if exp == 0 {
                    continue;
                }
                if let Some(exps) = resolved.get(sv) {
                    for (pk, &pp) in exps {
                        if pp > 0
                            && let Some(&idx) = var_idx.get(pk.as_str())
                        {
                            v[idx] = v[idx].saturating_add(exp.saturating_mul(pp as u32));
                        }
                    }
                }
            }
            generators.push(ExponentVector(v.into()));
        }
    }

    Ok(Trunc::from_generators(var_set, generators))
}

/// Runtime uncertainty payload carried alongside numeric values (not part of static type identity).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RuntimeUncertainty {
    pub sigma2: Option<f64>,
    pub ensemble: Option<Vec<f64>>,
}

/// Lattice operations for static error grades.
pub trait ErrLattice {
    fn join(&self, other: &Self) -> Self;
    fn leq(&self, other: &Self) -> bool;
}

impl ErrLattice for Trunc {
    fn join(&self, other: &Self) -> Self {
        Trunc::join(self, other)
    }

    fn leq(&self, other: &Self) -> bool {
        Trunc::leq(self, other)
    }
}

impl ErrLattice for EpiKind {
    fn join(&self, other: &Self) -> Self {
        EpiKind::join(self, other)
    }

    fn leq(&self, other: &Self) -> bool {
        EpiKind::leq(self, other)
    }
}

impl ErrLattice for Err {
    fn join(&self, other: &Self) -> Self {
        Self {
            trunc: self.trunc.join(&other.trunc),
            epi: self.epi.join(&other.epi),
        }
    }

    fn leq(&self, other: &Self) -> bool {
        self.trunc.leq(&other.trunc) && self.epi.leq(&other.epi)
    }
}

/// Reliable lower-bound valuation ideal $\langle \vec{x}^{v} \rangle$ for a value/series
/// (used in `mul_err`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Valuation {
    /// Support ideal lower bound: `Trunc::unit()` means valuation 0 (constant term possible);
    /// `Trunc::box_trunc(&[("x", 1)])` means value is $O(x^1)$; `Trunc::exact()` means exact zero.
    pub support_ideal: Trunc,
}

impl Valuation {
    /// Valuation 0 (constant term may be non-zero).
    pub fn constant() -> Self {
        Self {
            support_ideal: Trunc::unit(),
        }
    }

    /// Valuation for an exact zero value.
    pub fn zero() -> Self {
        Self {
            support_ideal: Trunc::exact(),
        }
    }

    /// Valuation $\langle x^k \rangle$ for a univariate order-$k$ quantity.
    pub fn of_var(var: &str, order: u32) -> Self {
        if order == 0 {
            Self::constant()
        } else {
            Self {
                support_ideal: Trunc::box_trunc(&[(var, order)]),
            }
        }
    }

    pub fn from_ideal(support_ideal: Trunc) -> Self {
        Self { support_ideal }
    }

    /// True iff the valuation lower bound allows a nonzero constant term (valuation 0,
    /// i.e. `support_ideal == ⟨1⟩`). Returns `false` for exact zero or any series
    /// provably vanishing at the expansion point ($v \ge 1$).
    pub fn has_constant_term(&self) -> bool {
        self.support_ideal.is_unit()
    }
}

impl Default for Valuation {
    fn default() -> Self {
        Self::constant()
    }
}

/// Static error + valuation summary of an operand for arithmetic error propagation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValueInfo {
    pub err: Err,
    pub valuation: Valuation,
    pub is_exact_zero: bool,
}

impl ValueInfo {
    pub fn exact_nonzero() -> Self {
        Self {
            err: Err::exact(),
            valuation: Valuation::constant(),
            is_exact_zero: false,
        }
    }

    pub fn exact_zero() -> Self {
        Self {
            err: Err::exact(),
            valuation: Valuation::zero(),
            is_exact_zero: true,
        }
    }

    pub fn with_err(err: Err, valuation: Valuation) -> Self {
        Self {
            err,
            valuation,
            is_exact_zero: false,
        }
    }
}

/// Arithmetic error propagation for addition `a + b`.
///
/// Remainder ideal is $I + J$; epistemic sources take their union.
pub fn add_err(a: &ValueInfo, b: &ValueInfo) -> Err {
    Err {
        trunc: a.err.trunc.join(&b.err.trunc),
        epi: a.err.epi.join(&b.err.epi),
    }
}

/// Arithmetic error propagation for multiplication `a * b`.
///
/// Remainder ideal is $I \cdot \mathrm{Supp}(b) + J \cdot \mathrm{Supp}(a) + I \cdot J$.
/// Exact zero annihilates the truncation remainder and keeps the epistemic sources of both
/// factors; $I \cdot J$ is always preserved even when
/// known parts vanish.
pub fn mul_err(a: &ValueInfo, b: &ValueInfo) -> Err {
    let epi = a.err.epi.join(&b.err.epi);
    if (a.is_exact_zero && a.err.is_exact()) || (b.is_exact_zero && b.err.is_exact()) {
        return Err {
            trunc: Trunc::exact(),
            epi,
        };
    }
    let term1 = a.err.trunc.mul_ideal(&b.valuation.support_ideal);
    let term2 = b.err.trunc.mul_ideal(&a.valuation.support_ideal);
    let term3 = a.err.trunc.mul_ideal(&b.err.trunc);
    let trunc = term1.join(&term2).join(&term3);
    Err { trunc, epi }
}

/// Arithmetic error propagation for division `a / b`.
///
/// Unlike multiplication, dividing by a positive-valuation quantity `b` shifts the
/// truncation remainder *downward* (decreasing precision), never upward.
pub fn div_err(a: &ValueInfo, b: &ValueInfo) -> Err {
    let epi = a.err.epi.join(&b.err.epi);
    if a.is_exact_zero && a.err.is_exact() {
        return Err {
            trunc: Trunc::exact(),
            epi,
        };
    }
    let term1 = a.err.trunc.div_by_valuation(&b.valuation);
    // Form the numerator before either downward shift. Saturating a negative
    // intermediate exponent would incorrectly increase the quotient precision.
    let term2 = b
        .err
        .trunc
        .mul_ideal(&a.valuation.support_ideal)
        .div_by_valuation(&b.valuation)
        .div_by_valuation(&b.valuation);
    let term3 = a
        .err
        .trunc
        .mul_ideal(&b.err.trunc)
        .div_by_valuation(&b.valuation)
        .div_by_valuation(&b.valuation);
    let trunc = term1.join(&term2).join(&term3);
    Err { trunc, epi }
}

#[cfg(test)]
mod order_of_tests {
    use super::*;

    #[test]
    fn division_shifts_the_whole_error_numerator() {
        for v in 1..8 {
            for extra in 1..=v + 1 {
                let a = ValueInfo::with_err(Err::exact(), Valuation::of_var("x", v));
                let b = ValueInfo::with_err(
                    Err::perturbative(Trunc::box_trunc(&[("x", v + extra)])),
                    Valuation::of_var("x", v),
                );
                assert_eq!(div_err(&a, &b).trunc.order_of("x"), Some(extra));
            }
        }
    }

    #[test]
    fn order_of_isolates_the_requested_variable() {
        let box_ideal = Trunc::box_trunc(&[("t", 5), ("h", 2)]);
        assert_eq!(box_ideal.order_of("t"), Some(5));
        assert_eq!(box_ideal.order_of("h"), Some(2));
        assert_eq!(box_ideal.order_of("g"), None);

        let total = Trunc::total_trunc(&["t", "h"], 4);
        assert_eq!(total.order_of("t"), Some(4));
        assert_eq!(total.order_of("h"), Some(4));
        assert_eq!(total.order_of("g"), None);
    }
}
