//! Type rules of the high-level constructions: `Stack`, `Couple`,
//! `Gauge`, `Condense`, `BoundaryTerms` and `Dual` on `Model[Λ; 𝔄; G; 𝒞@θ]`, together with the
//! finite computations on abelian topological orders they rely on.
//!
//! These are admissible rules: they compute the type of a construction without expanding it.
//! The expander in `weyl-hir` re-checks every construction against its microscopic expansion
//! (theorem 6), so nothing here enlarges the trusted base.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use smol_str::SmolStr;
use weyl_syntax::{DiagCode, Diagnostic, Span};
use weyl_topo::{AnyonId, AnyonSubgroup, AnyonTheory, FusionResult, RootOfUnity};

use crate::ty::{GradeSet, Herm, ModelTy, OpTy, TopoIndex};

/// A finite abelian anyon theory given by its fusion group and topological spins.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AbelianTheory {
    pub name: SmolStr,
    names: Vec<SmolStr>,
    /// Row-major fusion table.
    fusion: Vec<u32>,
    spins: Vec<RootOfUnity>,
    ids: Vec<AnyonId>,
}

/// Why `condense A in 𝒞` is ill-typed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CondenseError {
    UnknownAnyon(SmolStr),
    /// The set is not closed under fusion.
    NotASubgroup,
    /// An element has non-trivial spin, so the set is not a condensable algebra.
    NotIsotropic(SmolStr),
}

impl std::fmt::Display for CondenseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownAnyon(a) => write!(f, "unknown anyon `{a}`"),
            Self::NotASubgroup => write!(f, "the anyons are not closed under fusion"),
            Self::NotIsotropic(a) => {
                write!(
                    f,
                    "`{a}` has non-trivial spin, so the set is not condensable"
                )
            }
        }
    }
}

const SUBSCRIPTS: [&str; 10] = ["₀", "₁", "₂", "₃", "₄", "₅", "₆", "₇", "₈", "₉"];

impl AbelianTheory {
    /// Copy the data of any abelian [`AnyonTheory`].
    pub fn from_theory<T: AnyonTheory>(name: impl Into<SmolStr>, theory: &T) -> Self {
        let anyons = theory.anyons().to_vec();
        let n = anyons.len();
        let index: BTreeMap<AnyonId, u32> = anyons
            .iter()
            .enumerate()
            .map(|(i, a)| (*a, i as u32))
            .collect();
        let mut fusion = vec![0u32; n * n];
        for (i, &a) in anyons.iter().enumerate() {
            for (j, &b) in anyons.iter().enumerate() {
                let c = theory
                    .fuse(a, b)
                    .unique()
                    .expect("abelian theory fuses uniquely");
                fusion[i * n + j] = index[&c];
            }
        }
        Self {
            name: name.into(),
            names: anyons
                .iter()
                .map(|&a| SmolStr::new(theory.anyon_name(a)))
                .collect(),
            fusion,
            spins: anyons.iter().map(|&a| theory.spin(a)).collect(),
            ids: (0..n as u32).map(AnyonId).collect(),
        }
    }

    /// Number of anyon types (the total quantum dimension squared, for an abelian theory).
    pub fn dim(&self) -> usize {
        self.names.len()
    }

    pub fn anyon_by_name(&self, name: &str) -> Option<AnyonId> {
        self.names
            .iter()
            .position(|n| n == name)
            .map(|i| AnyonId(i as u32))
    }

    fn fuse_idx(&self, a: u32, b: u32) -> u32 {
        self.fusion[a as usize * self.dim() + b as usize]
    }

    fn unit(&self) -> u32 {
        (0..self.dim() as u32)
            .find(|&u| (0..self.dim() as u32).all(|a| self.fuse_idx(u, a) == a))
            .expect("anyon theory has a vacuum")
    }

    fn mutual_idx(&self, a: u32, b: u32) -> RootOfUnity {
        // M(a, b) = θ(a·b) / (θ(a) θ(b)).
        self.spins[self.fuse_idx(a, b) as usize]
            .mul_phase(self.spins[a as usize].conj())
            .mul_phase(self.spins[b as usize].conj())
    }

    /// Deligne product `𝒞₁ ⊠ 𝒞₂`: pairs of anyons, fusing and twisting componentwise.
    pub fn deligne(&self, other: &Self) -> Self {
        let (n1, n2) = (self.dim(), other.dim());
        let (u1, u2) = (self.unit() as usize, other.unit() as usize);
        let layer_name = |name: &SmolStr, layer: usize| {
            let digits: String = layer
                .to_string()
                .chars()
                .map(|c| SUBSCRIPTS[c.to_digit(10).unwrap_or(0) as usize])
                .collect();
            format!("{name}{digits}")
        };
        let mut names = Vec::with_capacity(n1 * n2);
        let mut spins = Vec::with_capacity(n1 * n2);
        for a in 0..n1 {
            for b in 0..n2 {
                let label = match (a == u1, b == u2) {
                    (true, true) => "1".to_string(),
                    (false, true) => layer_name(&self.names[a], 1),
                    (true, false) => layer_name(&other.names[b], 2),
                    (false, false) => {
                        format!(
                            "{}{}",
                            layer_name(&self.names[a], 1),
                            layer_name(&other.names[b], 2)
                        )
                    }
                };
                names.push(SmolStr::new(label));
                spins.push(self.spins[a].mul_phase(other.spins[b]));
            }
        }
        let n = n1 * n2;
        let mut fusion = vec![0u32; n * n];
        for a in 0..n {
            for b in 0..n {
                let c1 = self.fuse_idx((a / n2) as u32, (b / n2) as u32) as usize;
                let c2 = other.fuse_idx((a % n2) as u32, (b % n2) as u32) as usize;
                fusion[a * n + b] = (c1 * n2 + c2) as u32;
            }
        }
        Self {
            name: SmolStr::new(format!("{} ⊠ {}", self.name, other.name)),
            names,
            fusion,
            spins,
            ids: (0..n as u32).map(AnyonId).collect(),
        }
    }

    /// Resolve anyon names to a subgroup, checking closure under fusion.
    pub fn subgroup(&self, names: &[SmolStr]) -> Result<Vec<u32>, CondenseError> {
        let mut elems = Vec::new();
        for name in names {
            let id = self
                .anyon_by_name(name)
                .ok_or_else(|| CondenseError::UnknownAnyon(name.clone()))?;
            if !elems.contains(&id.0) {
                elems.push(id.0);
            }
        }
        if !elems.contains(&self.unit()) {
            return Err(CondenseError::NotASubgroup);
        }
        for &a in &elems {
            for &b in &elems {
                if !elems.contains(&self.fuse_idx(a, b)) {
                    return Err(CondenseError::NotASubgroup);
                }
            }
        }
        elems.sort_unstable();
        Ok(elems)
    }

    /// `condense L in 𝒞` for an isotropic subgroup `L`: the theory `L^⊥ / L` (rule
    /// `Condense`). Its dimension is `dim 𝒞 / |L|²`.
    pub fn condense(&self, names: &[SmolStr]) -> Result<Self, CondenseError> {
        let l = self.subgroup(names)?;
        for &a in &l {
            if !self.spins[a as usize].is_one() {
                return Err(CondenseError::NotIsotropic(self.names[a as usize].clone()));
            }
        }
        // L^⊥: everything braiding trivially with L survives as a local excitation.
        let perp: Vec<u32> = (0..self.dim() as u32)
            .filter(|&a| l.iter().all(|&x| self.mutual_idx(a, x).is_one()))
            .collect();
        // Cosets of L inside L^⊥, each named after its first member.
        let mut coset_of: BTreeMap<u32, usize> = BTreeMap::new();
        let mut reps: Vec<u32> = Vec::new();
        for &a in &perp {
            if coset_of.contains_key(&a) {
                continue;
            }
            let idx = reps.len();
            reps.push(a);
            for &x in &l {
                coset_of.insert(self.fuse_idx(a, x), idx);
            }
        }
        // The vacuum coset is L itself.
        let unit = self.unit();
        let n = reps.len();
        let mut fusion = vec![0u32; n * n];
        for (i, &a) in reps.iter().enumerate() {
            for (j, &b) in reps.iter().enumerate() {
                fusion[i * n + j] = coset_of[&self.fuse_idx(a, b)] as u32;
            }
        }
        let names: Vec<SmolStr> = reps
            .iter()
            .map(|&a| {
                if coset_of[&a] == coset_of[&unit] {
                    SmolStr::new("1")
                } else {
                    self.names[a as usize].clone()
                }
            })
            .collect();
        let algebra: Vec<&str> = l.iter().map(|&a| self.names[a as usize].as_str()).collect();
        Ok(Self {
            name: SmolStr::new(format!(
                "condense {{{}}} in {}",
                algebra.join(", "),
                self.name
            )),
            names,
            fusion,
            spins: reps.iter().map(|&a| self.spins[a as usize]).collect(),
            ids: (0..n as u32).map(AnyonId).collect(),
        })
    }

    /// Whether `names` is a Lagrangian subgroup: isotropic with `|L|² = dim 𝒞`.
    pub fn is_lagrangian(&self, names: &[SmolStr]) -> bool {
        self.condense(names).is_ok_and(|c| c.dim() == 1)
    }

    /// Whether two theories have the same fusion rules and spins up to relabelling.
    pub fn is_isomorphic(&self, other: &Self) -> bool {
        if self.dim() != other.dim() {
            return false;
        }
        let n = self.dim();
        let mut map: Vec<Option<u32>> = vec![None; n];
        let mut used = vec![false; n];
        map[self.unit() as usize] = Some(other.unit());
        used[other.unit() as usize] = true;
        self.extend_iso(other, &mut map, &mut used)
    }

    fn extend_iso(&self, other: &Self, map: &mut Vec<Option<u32>>, used: &mut Vec<bool>) -> bool {
        let n = self.dim();
        let Some(next) = (0..n).find(|&a| map[a].is_none()) else {
            return true;
        };
        for target in 0..n as u32 {
            if used[target as usize] || self.spins[next] != other.spins[target as usize] {
                continue;
            }
            map[next] = Some(target);
            used[target as usize] = true;
            // Every product of already-mapped anyons must be respected.
            let consistent = (0..n).all(|a| {
                (0..n).all(|b| match (map[a], map[b]) {
                    (Some(fa), Some(fb)) => {
                        let c = self.fuse_idx(a as u32, b as u32) as usize;
                        let fc = other.fuse_idx(fa, fb);
                        map[c].is_none_or(|x| x == fc)
                    }
                    _ => true,
                })
            });
            if consistent && self.extend_iso(other, map, used) {
                return true;
            }
            map[next] = None;
            used[target as usize] = false;
        }
        false
    }

    /// The image of the theory under a relabelling of anyons (e.g. `e ↔ m`), if it is an
    /// automorphism of the braided structure.
    pub fn relabel(&self, swap: &[(SmolStr, SmolStr)]) -> Option<Self> {
        let mut perm: Vec<u32> = (0..self.dim() as u32).collect();
        for (a, b) in swap {
            let (ia, ib) = (self.anyon_by_name(a)?.0, self.anyon_by_name(b)?.0);
            perm[ia as usize] = ib;
            perm[ib as usize] = ia;
        }
        // Extend multiplicatively where the swap determines it (f = e·m is fixed by e ↔ m).
        let n = self.dim();
        let ok = (0..n).all(|a| {
            self.spins[a] == self.spins[perm[a] as usize]
                && (0..n).all(|b| {
                    perm[self.fuse_idx(a as u32, b as u32) as usize]
                        == self.fuse_idx(perm[a], perm[b])
                })
        });
        ok.then(|| self.clone())
    }
}

impl AnyonTheory for AbelianTheory {
    fn anyons(&self) -> &[AnyonId] {
        &self.ids
    }

    fn anyon_name(&self, a: AnyonId) -> &str {
        &self.names[a.0 as usize]
    }

    fn fuse(&self, a: AnyonId, b: AnyonId) -> FusionResult {
        FusionResult::abelian(AnyonId(self.fuse_idx(a.0, b.0)))
    }

    fn spin(&self, a: AnyonId) -> RootOfUnity {
        self.spins[a.0 as usize]
    }

    fn mutual(&self, a: AnyonId, b: AnyonId) -> RootOfUnity {
        self.mutual_idx(a.0, b.0)
    }

    fn lagrangians(&self) -> Vec<AnyonSubgroup> {
        // Bounded exhaustion over subsets generated by at most log₂ n elements.
        let n = self.dim() as u32;
        let mut found: Vec<AnyonSubgroup> = Vec::new();
        let mut frontier: Vec<Vec<u32>> = vec![vec![self.unit()]];
        let mut seen: Vec<Vec<u32>> = frontier.clone();
        while let Some(group) = frontier.pop() {
            if (group.len() * group.len()) as u32 == n
                && group.iter().all(|&a| self.spins[a as usize].is_one())
            {
                found.push(AnyonSubgroup::new(
                    group.iter().map(|&a| AnyonId(a)).collect(),
                ));
                continue;
            }
            if (group.len() * group.len()) as u32 > n {
                continue;
            }
            for g in 0..n {
                if group.contains(&g) || !self.spins[g as usize].is_one() {
                    continue;
                }
                // Close the group under fusion with the new generator.
                let mut closed = group.clone();
                let mut changed = true;
                while changed {
                    changed = false;
                    for &a in closed.clone().iter() {
                        for &b in [g].iter().chain(closed.clone().iter()) {
                            let c = self.fuse_idx(a, b);
                            if !closed.contains(&c) {
                                closed.push(c);
                                changed = true;
                            }
                        }
                    }
                }
                closed.sort_unstable();
                if !seen.contains(&closed) {
                    seen.push(closed.clone());
                    frontier.push(closed);
                }
            }
        }
        found.sort();
        found.dedup();
        found
    }
}

// =============================================================================
// Model type rules
// =============================================================================

fn rule_error(span: Span, rule: &str, msg: String) -> Diagnostic {
    Diagnostic::error(DiagCode::E0101, msg.clone())
        .with_primary_label(span, format!("`{rule}` is ill-typed here"))
        .with_reasoning(rule, Some(span), msg)
}

/// The operator type every model starts from: a Hermitian, bosonic operator whose grade and
/// support are filled in from the expansion's families.
pub fn hermitian_op_skeleton() -> OpTy {
    OpTy {
        alg: crate::ty::AlgId(0),
        grade: GradeSet::identity(),
        charge: crate::ty::ChargeSet::trivial(),
        herm: Herm::Herm,
        supp: crate::ty::SuppTemplate::default(),
        strict: crate::ty::StrictIndices::default(),
        fermion_grade: Default::default(),
        modes: false,
    }
}

/// Erase `Model[Λ; 𝔄; G; 𝒞@θ]` to the operator type it is a subtype of.
pub fn erase_model_to_op(model: &ModelTy) -> OpTy {
    model.op.clone()
}

/// `Stack`: two uncoupled systems on the same lattice. The algebra is the graded tensor
/// product, the symmetry the direct product, the topological order the Deligne product at
/// the joint fixed point.
#[allow(clippy::result_large_err)]
pub fn rule_stack(m1: &ModelTy, m2: &ModelTy, span: Span) -> Result<ModelTy, Diagnostic> {
    if m1.lattice != m2.lattice {
        return Err(rule_error(
            span,
            "Stack",
            format!(
                "stacked models live on different lattices `{}` and `{}`",
                m1.lattice, m2.lattice
            ),
        ));
    }
    let join = |a: &Option<SmolStr>, b: &Option<SmolStr>, op: &str| match (a, b) {
        (Some(x), Some(y)) => Some(SmolStr::new(format!("{x} {op} {y}"))),
        (Some(x), None) | (None, Some(x)) => Some(x.clone()),
        (None, None) => None,
    };
    let topo = match (&m1.topo, &m2.topo) {
        (Some(a), Some(b)) => Some(TopoIndex {
            theory: SmolStr::new(format!("{} ⊠ {}", a.theory, b.theory)),
            fixed_point: a
                .fixed_point
                .iter()
                .chain(&b.fixed_point)
                .cloned()
                .collect(),
        }),
        (Some(a), None) | (None, Some(a)) => Some(a.clone()),
        (None, None) => None,
    };
    let mut op = m1.op.clone();
    op.grade = m1.op.grade.union(&m2.op.grade);
    op.charge = m1.op.charge.union(&m2.op.charge);
    op.herm = m1.op.herm.intersect(m2.op.herm);
    op.supp = m1.op.supp.union(&m2.op.supp);
    Ok(ModelTy {
        lattice: m1.lattice.clone(),
        alg: m1.alg,
        algebra: SmolStr::new(format!("{} ⊗̂ {}", m1.algebra, m2.algebra)),
        symmetry: join(&m1.symmetry, &m2.symmetry, "×"),
        topo,
        condensates: m1
            .condensates
            .iter()
            .chain(&m2.condensates)
            .cloned()
            .collect(),
        op,
    })
}

/// `Couple`: add a Hermitian local coupling `V`. The symmetry shrinks to the stabilizer of
/// `V`, and the topological-order index is only claimed at `V = 0`.
#[allow(clippy::result_large_err)]
pub fn rule_couple(
    m: &ModelTy,
    v: &OpTy,
    v_name: &str,
    stabilizer: Option<SmolStr>,
    max_diam: i32,
    span: Span,
) -> Result<ModelTy, Diagnostic> {
    if v.herm != Herm::Herm {
        return Err(rule_error(
            span,
            "Couple",
            format!("coupling `{v_name}` is {}, not Hermitian", v.herm),
        ));
    }
    if v.supp.diameter() > max_diam {
        return Err(rule_error(
            span,
            "Couple",
            format!(
                "coupling `{v_name}` has support diameter {} exceeding R_max = {max_diam}",
                v.supp.diameter()
            ),
        ));
    }
    let mut op = m.op.clone();
    op.grade = m.op.grade.union(&v.grade);
    op.charge = m.op.charge.union(&v.charge);
    op.supp = m.op.supp.union(&v.supp);
    Ok(ModelTy {
        symmetry: stabilizer,
        topo: m.topo.as_ref().map(|t| TopoIndex {
            theory: t.theory.clone(),
            fixed_point: t
                .fixed_point
                .iter()
                .cloned()
                .chain([SmolStr::new(format!("{v_name} = 0"))])
                .collect(),
        }),
        // A boundary refinement proven at the fixed point does not survive the coupling.
        condensates: Vec::new(),
        op,
        ..m.clone()
    })
}

/// `Gauge`: gauge the on-site abelian symmetry `N` of a two-dimensional paramagnet. The
/// result has qubits (`Qudit⟨N⟩`) on edges, Gauss stars and flux plaquettes, the dual
/// 1-form symmetry, and topological order `D(N)` at the fixed point.
#[allow(clippy::result_large_err)]
pub fn rule_gauge(
    matter: &ModelTy,
    group: &str,
    gauged_op: OpTy,
    span: Span,
) -> Result<ModelTy, Diagnostic> {
    let Some(symmetry) = &matter.symmetry else {
        return Err(rule_error(
            span,
            "Gauge",
            format!("the model has no on-site symmetry to gauge by `{group}`"),
        ));
    };
    if symmetry != group {
        return Err(rule_error(
            span,
            "Gauge",
            format!("the model is invariant under `{symmetry}`, not `{group}`"),
        ));
    }
    if matter.topo.is_some() {
        return Err(rule_error(
            span,
            "Gauge",
            "only a trivial paramagnet (trivial anomaly class) can be gauged in Phase 1"
                .to_string(),
        ));
    }
    Ok(ModelTy {
        lattice: matter.lattice.clone(),
        alg: matter.alg,
        algebra: SmolStr::new(format!("Qudit⟨{group}⟩ on edges({})", matter.lattice)),
        // G/N is trivial; what remains is the dual 1-form symmetry N̂.
        symmetry: Some(SmolStr::new(format!("{group}^(1)"))),
        topo: Some(TopoIndex {
            theory: SmolStr::new(format!("D({group})")),
            fixed_point: Vec::new(),
        }),
        condensates: Vec::new(),
        op: gauged_op,
    })
}

/// `BoundaryTerms`: fixed-point boundary terms condensing the Lagrangian algebra `L`. The
/// result carries the refinement "condenses `L` on this boundary".
#[allow(clippy::result_large_err)]
pub fn rule_boundary_terms(
    bulk: &ModelTy,
    theory: &AbelianTheory,
    boundary: &str,
    algebra: &[SmolStr],
    terms_op: OpTy,
    span: Span,
) -> Result<ModelTy, Diagnostic> {
    if bulk.topo.is_none() {
        return Err(rule_error(
            span,
            "BoundaryTerms",
            "the model has no topological order whose anyons could condense".to_string(),
        ));
    }
    if !theory.is_lagrangian(algebra) {
        let names: Vec<&str> = algebra.iter().map(SmolStr::as_str).collect();
        return Err(Diagnostic::error(
            DiagCode::E0360,
            format!(
                "{{{}}} is not a Lagrangian subgroup of {}",
                names.join(", "),
                theory.name
            ),
        )
        .with_primary_label(span, "not a Lagrangian algebra"));
    }
    Ok(ModelTy {
        condensates: vec![(SmolStr::new(boundary), algebra.to_vec())],
        op: terms_op,
        ..bulk.clone()
    })
}

/// `Dual`: map a model through a bond-algebra isomorphism. The type only promises equal
/// spectra in the corresponding sectors; the topological order is carried through `D`.
#[allow(clippy::result_large_err)]
pub fn rule_dual(
    m: &ModelTy,
    duality: &str,
    in_domain: bool,
    dual_op: OpTy,
    dual_topo: Option<TopoIndex>,
    span: Span,
) -> Result<ModelTy, Diagnostic> {
    if !in_domain {
        return Err(rule_error(
            span,
            "Dual",
            format!("a term of the model lies outside the bond algebra of `{duality}`"),
        ));
    }
    Ok(ModelTy {
        topo: dual_topo,
        // Boundary refinements are exchanged by the duality, not preserved as stated.
        condensates: Vec::new(),
        op: dual_op,
        ..m.clone()
    })
}

/// Theorem 6 (admissibility): the type a rule synthesized, erased to an operator type, must
/// agree with the type of the expansion re-checked by the core rules.
#[allow(clippy::result_large_err)]
pub fn check_admissible(
    construct: &str,
    synthesized: &ModelTy,
    expansion: &OpTy,
    span: Span,
) -> Result<(), Diagnostic> {
    let erased = erase_model_to_op(synthesized);
    let grades = |g: &GradeSet| -> Vec<String> {
        let mut out: Vec<String> = match g {
            GradeSet::Single(x) => vec![format!("{x:?}")],
            GradeSet::Mixed(list) => list.iter().map(|x| format!("{x:?}")).collect(),
        };
        out.sort();
        out
    };
    let mut mismatches = Vec::new();
    if erased.herm != expansion.herm {
        mismatches.push(format!("hermiticity {} vs {}", erased.herm, expansion.herm));
    }
    if erased.fermion_grade != expansion.fermion_grade {
        mismatches.push("fermion parity".to_string());
    }
    if erased.alg != expansion.alg {
        mismatches.push("algebra".to_string());
    }
    if erased.strict != expansion.strict {
        mismatches.push("strict physical indices".to_string());
    }
    if grades(&erased.grade) != grades(&expansion.grade) {
        mismatches.push("grading".to_string());
    }
    if mismatches.is_empty() {
        return Ok(());
    }
    Err(Diagnostic::error(
        DiagCode::E0001,
        format!(
            "internal compiler error: the type rule for `{construct}` disagrees with its expansion ({})",
            mismatches.join("; ")
        ),
    )
    .with_primary_label(span, "high-level rule is not admissible here")
    .with_reasoning(
        "Theorem-6",
        Some(span),
        "the erased `Model[…]` type must equal the core type of the expansion".to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use weyl_topo::AbelianDouble;

    use super::*;

    fn s(names: &[&str]) -> Vec<SmolStr> {
        names.iter().map(|n| SmolStr::new(*n)).collect()
    }

    fn dz2() -> AbelianTheory {
        AbelianTheory::from_theory("D(ℤ₂)", &AbelianDouble::z2())
    }

    #[test]
    fn deligne_product_and_condensation_reproduce_the_toric_code() {
        let d = dz2();
        assert_eq!(d.dim(), 4);
        let dd = d.deligne(&d);
        assert_eq!(dd.dim(), 16);
        assert!(dd.anyon_by_name("e₁m₂").is_some());

        // condense {1, e₁e₂} in D(ℤ₂) ⊠ D(ℤ₂) ≅ D(ℤ₂): dim 16 / 2² = 4.
        let condensed = dd.condense(&s(&["1", "e₁e₂"])).unwrap();
        assert_eq!(condensed.dim(), dd.dim() / 4);
        assert!(condensed.is_isomorphic(&d));
        // The survivors are generated by e₁ (≡ e₂) and m₁m₂.
        assert!(condensed.anyon_by_name("m₁m₂").is_some());

        // A fermion cannot condense; a non-subgroup is rejected.
        assert_eq!(
            dd.condense(&s(&["1", "f₁"])),
            Err(CondenseError::NotIsotropic(SmolStr::new("f₁")))
        );
        assert_eq!(
            dd.condense(&s(&["1", "e₁", "e₂"])),
            Err(CondenseError::NotASubgroup)
        );
        assert!(matches!(
            dd.condense(&s(&["1", "q"])),
            Err(CondenseError::UnknownAnyon(_))
        ));
        // D(ℤ₂) ⊠ D(ℤ₂) is not D(ℤ₄), although both have 16 anyons.
        let dz4 = AbelianTheory::from_theory(
            "D(ℤ₄)",
            &AbelianDouble::from_group(weyl_topo::FinGroup::cyclic(4)),
        );
        assert_eq!(dz4.dim(), 16);
        assert!(!dd.is_isomorphic(&dz4));
    }

    #[test]
    fn admissibility_check_catches_a_rule_that_disagrees_with_its_expansion() {
        let model = ModelTy {
            lattice: SmolStr::new("Λ"),
            alg: crate::ty::AlgId(0),
            algebra: SmolStr::new("Qubit on edges(Λ)"),
            symmetry: None,
            topo: None,
            condensates: Vec::new(),
            op: hermitian_op_skeleton(),
        };
        let span = Span::new(weyl_syntax::FileId(0), 0, 1);
        assert!(check_admissible("gauge", &model, &hermitian_op_skeleton(), span).is_ok());
        // The expansion turned out anti-Hermitian: the rule's claim is not admissible.
        let mut expansion = hermitian_op_skeleton();
        expansion.herm = Herm::AntiHerm;
        let err = check_admissible("gauge", &model, &expansion, span).unwrap_err();
        assert!(err.message.contains("internal compiler error"));
        assert!(err.reasoning.iter().any(|r| r.rule == "Theorem-6"));
        // Stack requires one lattice; Couple requires a Hermitian coupling.
        let mut other = model.clone();
        other.lattice = SmolStr::new("Ω");
        assert!(rule_stack(&model, &other, span).is_err());
        assert!(rule_couple(&model, &expansion, "V", None, 4, span).is_err());
        let stacked = rule_stack(&model, &model, span).unwrap();
        assert_eq!(stacked.algebra, "Qubit on edges(Λ) ⊗̂ Qubit on edges(Λ)");
    }

    #[test]
    fn lagrangian_algebras_condense_to_the_trivial_theory() {
        let d = dz2();
        assert!(d.is_lagrangian(&s(&["1", "e"])));
        assert!(d.is_lagrangian(&s(&["1", "m"])));
        assert!(!d.is_lagrangian(&s(&["1", "f"])));
        assert!(!d.is_lagrangian(&s(&["1"])));
        assert_eq!(d.lagrangians().len(), 2);
        // e ↔ m is an automorphism of D(ℤ₂); e ↔ f is not (spins differ).
        assert!(
            d.relabel(&[(SmolStr::new("e"), SmolStr::new("m"))])
                .is_some()
        );
        assert!(
            d.relabel(&[(SmolStr::new("e"), SmolStr::new("f"))])
                .is_none()
        );
        // The doubled theory has six Lagrangian subgroups.
        assert_eq!(d.deligne(&d).lagrangians().len(), 6);
    }
}
