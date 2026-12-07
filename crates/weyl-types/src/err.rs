//! Tripartite error lattice `Err = Trunc × EpiKind`.
//!
//! `Trunc` represents a remainder monomial ideal via its unique minimal Dickson antichain basis.

use std::fmt;

use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use smol_str::SmolStr;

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

/// Truncation remainder monomial ideal $I$ represented by its unique minimal Dickson antichain.
///
/// Order: $I \le J \iff I \subseteq J$.
/// - `Exact` = zero ideal $\emptyset$ (bottom element $\bot$).
/// - `join` = ideal sum $I + J$.
/// - `meet` = ideal intersection $I \cap J$.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
pub struct Trunc {
    pub vars: VarSet,
    pub generators: Vec<ExponentVector>,
}

impl<'de> Deserialize<'de> for Trunc {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct RawTrunc {
            vars: VarSet,
            generators: Vec<ExponentVector>,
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
        Ok(Self::from_generators(raw.vars, raw.generators))
    }
}

impl Trunc {
    /// Zero ideal (exact, no truncation remainder).
    pub fn exact() -> Self {
        Self {
            vars: VarSet::empty(),
            generators: Vec::new(),
        }
    }

    /// Unit ideal $\langle 1 \rangle$ (represents valuation 0 / constant term present).
    pub fn unit() -> Self {
        Self {
            vars: VarSet::empty(),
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
        let k = vars.len();
        let mut gens = Vec::new();
        let mut cur = vec![0u32; k];
        enumerate_compositions(k, 0, order, &mut cur, &mut gens);
        // All compositions are distinct monomials of the same total degree `order`, so
        // none divides another; skip O(N^2) `dickson_reduce`.
        gens.sort();
        canonicalize_varset(vars, gens)
    }

    pub fn is_exact(&self) -> bool {
        self.generators.is_empty()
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
        self.generators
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
        if self.generators.is_empty() {
            return true;
        }
        if other.generators.is_empty() {
            return false;
        }
        let unified = self.vars.union(&other.vars);
        let a = self.embed(&unified);
        let b = other.embed(&unified);
        a.iter().all(|ga| b.iter().any(|gb| gb.divides(ga)))
    }

    /// Ideal sum $I + J$ (least upper bound / join in the distributive lattice).
    pub fn join(&self, other: &Self) -> Self {
        let unified = self.vars.union(&other.vars);
        let mut gens = self.embed(&unified);
        gens.extend(other.embed(&unified));
        Self::from_generators(unified, gens)
    }

    /// Ideal intersection $I \cap J$ (greatest lower bound / meet in the distributive lattice).
    pub fn meet(&self, other: &Self) -> Self {
        if self.generators.is_empty() || other.generators.is_empty() {
            return Self::exact();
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
        if self.generators.is_empty() || other.generators.is_empty() {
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
        if self.generators.is_empty()
            || val.has_constant_term()
            || val.support_ideal.generators.is_empty()
        {
            return self.clone();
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
        if self.generators.is_empty() {
            return write!(f, "exact");
        }
        write!(f, "O(")?;
        for (i, g) in self.generators.iter().enumerate() {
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
        return Trunc {
            vars,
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
    Trunc {
        vars: new_vars,
        generators: dickson_reduce(new_gens),
    }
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
    External(String),
    /// Continuum extrapolation without a proof of convergence.
    ScalingLimit,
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
                EpiSource::ScalingLimit => "ScalingLimit".to_string(),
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
/// Exact zero annihilates truncation remainder; $I \cdot J$ is always preserved even when
/// known parts vanish.
pub fn mul_err(a: &ValueInfo, b: &ValueInfo) -> Err {
    if (a.is_exact_zero && a.err.is_exact()) || (b.is_exact_zero && b.err.is_exact()) {
        return Err::exact();
    }
    let term1 = a.err.trunc.mul_ideal(&b.valuation.support_ideal);
    let term2 = b.err.trunc.mul_ideal(&a.valuation.support_ideal);
    let term3 = a.err.trunc.mul_ideal(&b.err.trunc);
    let trunc = term1.join(&term2).join(&term3);
    let epi = a.err.epi.join(&b.err.epi);
    Err { trunc, epi }
}

/// Arithmetic error propagation for division `a / b`.
///
/// Unlike multiplication, dividing by a positive-valuation quantity `b` shifts the
/// truncation remainder *downward* (decreasing precision), never upward.
pub fn div_err(a: &ValueInfo, b: &ValueInfo) -> Err {
    if a.is_exact_zero && a.err.is_exact() {
        return Err::exact();
    }
    let term1 = a.err.trunc.div_by_valuation(&b.valuation);
    let b_rel = b
        .err
        .trunc
        .div_by_valuation(&b.valuation)
        .div_by_valuation(&b.valuation);
    let term2 = b_rel.mul_ideal(&a.valuation.support_ideal);
    let term3 = term1.mul_ideal(&b_rel);
    let trunc = term1.join(&term2).join(&term3);
    let epi = a.err.epi.join(&b.err.epi);
    Err { trunc, epi }
}
