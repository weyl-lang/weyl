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
use weyl_group::{AnyonId, AnyonSubgroup, AnyonTheory, FusionResult, RootOfUnity};
use weyl_syntax::{DiagCode, Diagnostic, Span};

use crate::ty::{
    BoundaryCondensate, FixedPointCondition, GradeSet, Herm, ModelAlgebra, ModelGroup, ModelOrder,
    ModelSymmetry, ModelTy, OpTy, TopoIndex,
};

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

fn layer_name(name: &SmolStr, layer: usize) -> String {
    weyl_group::AbelianDouble::layer_label(name, layer - 1)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToricLayer {
    pub field: SmolStr,
    pub charges: Option<[SmolStr; 2]>,
}

impl ToricLayer {
    pub fn gauged(field: SmolStr) -> Self {
        Self {
            field,
            charges: Some(["e".into(), "m".into()]),
        }
    }

    pub fn product(mut left: Vec<Self>, mut right: Vec<Self>) -> Vec<Self> {
        for (side, layers) in [(1, &mut left), (2, &mut right)] {
            for layer in layers {
                if let Some(charges) = &mut layer.charges {
                    for charge in charges {
                        *charge = layer_name(charge, side).into();
                    }
                }
            }
        }
        left.extend(right);
        left
    }
}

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

fn rule_error(span: Span, rule: &str, msg: String) -> Box<Diagnostic> {
    Box::new(
        Diagnostic::error(DiagCode::E0101, msg.clone())
            .with_primary_label(span, format!("`{rule}` is ill-typed here"))
            .with_reasoning(rule, Some(span), msg),
    )
}

/// The operator type every model starts from: a Hermitian, bosonic operator whose grade and
/// support are filled in from the expansion's families.
pub fn hermitian_op_skeleton() -> OpTy {
    OpTy {
        alg: crate::ty::AlgId(0),
        supp: crate::ty::SuppTemplate::default(),
        herm: Herm::Herm,
        reps: crate::reps::Reps::trivial(),
        frame: crate::ty::OpFrame::Bare,
    }
}

/// Erase `Model[Λ; 𝔄; G; 𝒞@θ]` to the operator type it is a subtype of.
pub fn erase_model_to_op(model: &ModelTy) -> OpTy {
    model.op.clone()
}

impl ModelOrder {
    pub fn abelian_theory(&self) -> Result<AbelianTheory, String> {
        match self {
            Self::Double(group) => {
                let g = group
                    .resolve()
                    .filter(|g| g.is_abelian())
                    .ok_or_else(|| format!("expected a concrete abelian group, found {group}"))?;
                let double = weyl_group::AbelianDouble::from_group(g);
                Ok(AbelianTheory::from_theory(self.to_string(), &double))
            }
            Self::Deligne(a, b) => Ok(a.abelian_theory()?.deligne(&b.abelian_theory()?)),
            Self::Condensed { parent, algebra } => parent
                .abelian_theory()?
                .condense(algebra)
                .map_err(|e| e.to_string()),
        }
    }
}

/// A condensed model and, when one layer is polarized, its field and whether the
/// condensate is the electric one.
pub type Condensed = (ModelTy, Option<(SmolStr, bool)>);

pub fn rule_condense(
    model: &ModelTy,
    layers: &mut [ToricLayer],
    algebra: &[SmolStr],
    span: Span,
) -> Result<Condensed, Box<Diagnostic>> {
    let Some(index) = &model.topo else {
        return Err(rule_error(
            span,
            "Condense",
            "the model has no topological order".into(),
        ));
    };
    let theory = index
        .theory
        .abelian_theory()
        .map_err(|e| rule_error(span, "Condense", e))?;
    let quotient = theory.condense(algebra).map_err(|e| {
        Box::new(
            Diagnostic::error(DiagCode::E0360, e.to_string())
                .with_primary_label(span, "condensation"),
        )
    })?;
    if quotient.dim() == theory.dim() {
        return Ok((model.clone(), None));
    }
    let target = layers.iter_mut().find_map(|layer| {
        let [e, m] = layer.charges.as_ref()?;
        let electric = algebra.contains(e);
        (electric || algebra.contains(m)).then_some((layer, electric))
    });
    let Some((layer, electric)) =
        target.filter(|_| quotient.dim() * 4 == theory.dim() && model.condensates.is_empty())
    else {
        return Err(rule_error(span, "Condense", "a polarized-edge realization needs the electric or magnetic condensate of one bulk D(ℤ₂) layer".into()));
    };
    let field = layer.field.clone();
    layer.charges = None;
    let symmetry = layers
        .iter()
        .map(|l| {
            if l.charges.is_some() {
                ModelSymmetry::OneForm(ModelGroup::Z2)
            } else {
                ModelSymmetry::OnSite(ModelGroup::Z2)
            }
        })
        .reduce(ModelSymmetry::product);
    let algebra = theory
        .names
        .iter()
        .filter(|n| algebra.contains(n))
        .cloned()
        .collect();
    let ty = ModelTy {
        symmetry,
        topo: Some(TopoIndex {
            theory: ModelOrder::Condensed {
                parent: Box::new(index.theory.clone()),
                algebra,
            },
            fixed_point: index.fixed_point.clone(),
        }),
        op: hermitian_op_skeleton(),
        ..model.clone()
    };
    Ok((ty, Some((field, electric))))
}

/// `Stack`: two uncoupled systems on the same lattice. The algebra is the graded tensor
/// product, the symmetry the direct product, the topological order the Deligne product at
/// the joint fixed point.
pub fn rule_stack(m1: &ModelTy, m2: &ModelTy, span: Span) -> Result<ModelTy, Box<Diagnostic>> {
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
    let symmetry = match (&m1.symmetry, &m2.symmetry) {
        (Some(x), Some(y)) => Some(x.clone().product(y.clone())),
        (Some(x), None) | (None, Some(x)) => Some(x.clone()),
        (None, None) => None,
    };
    let topo = match (&m1.topo, &m2.topo) {
        (Some(a), Some(b)) => {
            let mut combined = TopoIndex {
                theory: ModelOrder::Deligne(Box::new(a.theory.clone()), Box::new(b.theory.clone())),
                fixed_point: a.fixed_point.clone(),
            };
            for condition in &b.fixed_point {
                combined.require(condition.clone());
            }
            Some(combined)
        }
        (Some(a), None) | (None, Some(a)) => Some(a.clone()),
        (None, None) => None,
    };
    let mut op = m1.op.clone();
    op.reps.pauli = m1.op.reps.pauli.union(&m2.op.reps.pauli);
    op.reps.anyon = m1.op.reps.anyon.union(&m2.op.reps.anyon);
    op.herm = m1.op.herm.intersect(m2.op.herm);
    op.supp = m1.op.supp.union(&m2.op.supp);
    Ok(ModelTy {
        lattice: m1.lattice.clone(),
        algebra: ModelAlgebra::Tensor(Box::new(m1.algebra.clone()), Box::new(m2.algebra.clone())),
        symmetry,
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
pub fn rule_couple(
    m: &ModelTy,
    v: &OpTy,
    v_name: &str,
    stabilizer: Option<ModelSymmetry>,
    max_diam: i32,
    span: Span,
) -> Result<ModelTy, Box<Diagnostic>> {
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
    op.reps.pauli = m.op.reps.pauli.union(&v.reps.pauli);
    op.reps.anyon = m.op.reps.anyon.union(&v.reps.anyon);
    op.supp = m.op.supp.union(&v.supp);
    Ok(ModelTy {
        symmetry: stabilizer,
        topo: m.topo.clone().map(|mut t| {
            t.require(FixedPointCondition::CouplingZero(v_name.into()));
            t
        }),
        // A boundary refinement proven at the fixed point does not survive the coupling.
        condensates: Vec::new(),
        op,
        ..m.clone()
    })
}

/// Gauge the on-site finite symmetry of a two-dimensional paramagnet. The edge
/// qudits carry vertex and plaquette projectors with fixed-point order `D(G)`.
pub fn rule_gauge(
    matter: &ModelTy,
    group: &ModelGroup,
    gauged_op: OpTy,
    span: Span,
) -> Result<ModelTy, Box<Diagnostic>> {
    let Some(symmetry) = &matter.symmetry else {
        return Err(rule_error(
            span,
            "Gauge",
            format!("the model has no on-site symmetry to gauge by `{group}`"),
        ));
    };
    if !matches!(symmetry, ModelSymmetry::OnSite(g) if g == group) {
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
            "gauging a paramagnet requires a source with trivial intrinsic topological order"
                .to_string(),
        ));
    }
    Ok(ModelTy {
        lattice: matter.lattice.clone(),
        algebra: ModelAlgebra::EdgeQudit(group.clone()),
        // Electric Wilson lines fuse as Rep(G). For abelian G they form the dual group.
        symmetry: Some(if group.resolve().is_some_and(|g| g.is_abelian()) {
            ModelSymmetry::OneForm(group.clone())
        } else {
            ModelSymmetry::Rep(group.clone())
        }),
        topo: Some(TopoIndex {
            theory: ModelOrder::Double(group.clone()),
            fixed_point: Vec::new(),
        }),
        condensates: Vec::new(),
        op: gauged_op,
    })
}

/// `BoundaryTerms`: fixed-point boundary terms condensing the Lagrangian algebra `L`. The
/// result carries the refinement "condenses `L` on this boundary".
pub fn rule_boundary_terms(
    bulk: &ModelTy,
    boundary: &str,
    algebra: &[SmolStr],
    terms_op: OpTy,
    span: Span,
) -> Result<ModelTy, Box<Diagnostic>> {
    let Some(index) = &bulk.topo else {
        return Err(rule_error(
            span,
            "BoundaryTerms",
            "the model has no topological order whose anyons could condense".to_string(),
        ));
    };
    let theory = index
        .theory
        .abelian_theory()
        .map_err(|e| rule_error(span, "BoundaryTerms", e))?;
    if !theory.is_lagrangian(algebra) {
        let names: Vec<&str> = algebra.iter().map(SmolStr::as_str).collect();
        return Err(Box::new(
            Diagnostic::error(
                DiagCode::E0360,
                format!(
                    "{{{}}} is not a Lagrangian subgroup of {}",
                    names.join(", "),
                    theory.name
                ),
            )
            .with_primary_label(span, "not a Lagrangian algebra"),
        ));
    }
    Ok(ModelTy {
        condensates: vec![BoundaryCondensate {
            boundary: boundary.into(),
            anyons: theory
                .names
                .iter()
                .filter(|n| algebra.contains(n))
                .cloned()
                .collect(),
        }],
        op: terms_op,
        ..bulk.clone()
    })
}

/// `Dual`: map a model through a bond-algebra isomorphism. The type only promises equal
/// spectra in the corresponding sectors; the topological order is carried through `D`.
pub fn rule_dual(
    m: &ModelTy,
    duality: &str,
    in_domain: bool,
    dual_op: OpTy,
    dual_topo: Option<TopoIndex>,
    span: Span,
) -> Result<ModelTy, Box<Diagnostic>> {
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

/// `Dual` on a bond-algebra operator (`Op` rather than a full `Model`), e.g.
/// `dual of (R + x S) under KW(∂Λ)`: checks bond-algebra membership and concludes the type of
/// the image from the type of the operand. A bond-algebra isomorphism preserves the adjoint
/// and the fermion grading, so `D(a)` has the hermiticity, parity and algebra of `a`; it claims
/// no `Model` fixed-point topological order. Support and Pauli grading are those of the image
/// generators and are read off the image families by the caller.
pub fn rule_dual_op(
    duality: &str,
    in_domain: bool,
    operand: &OpTy,
    span: Span,
) -> Result<OpTy, Box<Diagnostic>> {
    if !in_domain {
        return Err(rule_error(
            span,
            "Dual",
            format!("a term of the operator lies outside the bond algebra of `{duality}`"),
        ));
    }
    Ok(OpTy {
        supp: crate::ty::SuppTemplate::default(),
        ..operand.clone()
    })
}

/// A generator of a bond algebra as a phased Pauli string: `phase · ⊗ σ^{axis}` over
/// `(cell offset, site)`.
pub type PauliString = (
    weyl_canonical::Phase,
    BTreeMap<(crate::ty::CellOffset, SmolStr), weyl_canonical::PauliAxis>,
);

/// How the generators of a bond algebra are translated over their index domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Translations {
    /// Along `x` only: a boundary chain `cells(∂Λ)`.
    Chain,
    /// Along `x` and `y`: a family over the bulk of a two-dimensional lattice.
    Plane,
}

fn shifted(s: &PauliString, d: [i32; 2]) -> PauliString {
    (
        s.0,
        s.1.iter()
            .map(|((c, site), ax)| {
                (
                    (
                        crate::ty::CellOffset::new(c.0[0] + d[0], c.0[1] + d[1]),
                        site.clone(),
                    ),
                    *ax,
                )
            })
            .collect(),
    )
}

fn commute(a: &PauliString, b: &PauliString) -> bool {
    a.1.iter()
        .filter(|(k, ax)| b.1.get(*k).is_some_and(|bx| bx != *ax))
        .count()
        % 2
        == 0
}

/// Product of Pauli strings in the given order, with its phase.
fn product<'a>(factors: impl Iterator<Item = &'a PauliString>) -> PauliString {
    let mut acc: PauliString = (weyl_canonical::Phase::One, BTreeMap::new());
    for f in factors {
        acc.0 = acc.0 * f.0;
        for (site, ax) in &f.1 {
            match acc.1.get(site).copied() {
                Some(a) => {
                    let (p, c) = a.mul(*ax);
                    acc.0 = acc.0 * p;
                    match c {
                        Some(c) => {
                            acc.1.insert(site.clone(), c);
                        }
                        None => {
                            acc.1.remove(site);
                        }
                    }
                }
                None => {
                    acc.1.insert(site.clone(), *ax);
                }
            }
        }
    }
    acc
}

/// Basis of the kernel over 𝔽₂ of `instance ↦ Pauli string (mod phase)`: the multiplicative
/// relations `∏ g = phase · 1` among the instances.
fn relations(instances: &[PauliString]) -> Vec<Vec<bool>> {
    let mut slots: Vec<(crate::ty::CellOffset, SmolStr)> = Vec::new();
    for s in instances {
        for k in s.1.keys() {
            if !slots.contains(k) {
                slots.push(k.clone());
            }
        }
    }
    let n = instances.len();
    // Rows: [symplectic vector | identity], reduced on the symplectic part.
    let mut rows: Vec<Vec<bool>> = instances
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let mut row = vec![false; 2 * slots.len() + n];
            for (k, ax) in &s.1 {
                let j = slots.iter().position(|x| x == k).unwrap_or(0);
                let (x, z) = match ax {
                    weyl_canonical::PauliAxis::X => (true, false),
                    weyl_canonical::PauliAxis::Y => (true, true),
                    weyl_canonical::PauliAxis::Z => (false, true),
                };
                row[2 * j] = x;
                row[2 * j + 1] = z;
            }
            row[2 * slots.len() + i] = true;
            row
        })
        .collect();
    let width = 2 * slots.len();
    let mut pivot_row = 0;
    for col in 0..width {
        let Some(r) = (pivot_row..n).find(|&r| rows[r][col]) else {
            continue;
        };
        rows.swap(pivot_row, r);
        for r in 0..n {
            if r != pivot_row && rows[r][col] {
                let pivot = rows[pivot_row].clone();
                rows[r].iter_mut().zip(pivot).for_each(|(a, b)| *a ^= b);
            }
        }
        pivot_row += 1;
    }
    rows[pivot_row..]
        .iter()
        .map(|r| r[width..].to_vec())
        .collect()
}

fn rank(rows: &[Vec<bool>]) -> usize {
    let mut rows = rows.to_vec();
    let width = rows.first().map_or(0, Vec::len);
    let mut r = 0;
    for col in 0..width {
        let Some(p) = (r..rows.len()).find(|&i| rows[i][col]) else {
            continue;
        };
        rows.swap(r, p);
        for i in 0..rows.len() {
            if i != r && rows[i][col] {
                let pivot = rows[r].clone();
                rows[i].iter_mut().zip(pivot).for_each(|(a, b)| *a ^= b);
            }
        }
        r += 1;
    }
    r
}

/// Formation rule of `Duality(𝔅 → 𝔅′)`: the map `gₖ ↦ D(gₖ)` between translation-covariant
/// families of local Pauli generators extends to an isomorphism of bond algebras iff it
/// preserves the adjoint, every commutation relation between translated generators, and every
/// local multiplicative relation with its phase. Locality holds because every image is a finite
/// string. Relations that only close around the whole system (`∏ᵢ Zᵢ Zᵢ₊₁ = 1` on a ring)
/// are not required to match: the type only promises equal spectra sector by sector.
pub fn check_bond_isomorphism(
    duality: &str,
    labels: &[(String, String)],
    generators: &[PauliString],
    images: &[PauliString],
    translations: Translations,
    span: Span,
) -> Result<(), Box<Diagnostic>> {
    let fail = |msg: String| Err(rule_error(span, "Duality", msg));
    let reach = generators
        .iter()
        .chain(images)
        .flat_map(|s| s.1.keys().map(|(c, _)| c.0[0].abs().max(c.0[1].abs())))
        .max()
        .unwrap_or(0);
    for (k, (g, d)) in generators.iter().zip(images).enumerate() {
        if g.0.is_real() != d.0.is_real() {
            return fail(format!(
                "`{duality}` does not preserve the adjoint: `{}` is {} but its image `{}` is not",
                labels[k].0,
                if g.0.is_real() {
                    "Hermitian"
                } else {
                    "anti-Hermitian"
                },
                labels[k].1
            ));
        }
        if d.1.is_empty() {
            return fail(format!(
                "`{duality}` maps the generator `{}` to a multiple of the identity",
                labels[k].0
            ));
        }
    }
    let shifts = |r: i32| -> Vec<[i32; 2]> {
        match translations {
            Translations::Chain => (-r..=r).map(|dx| [dx, 0]).collect(),
            Translations::Plane => (-r..=r)
                .flat_map(|dx| (-r..=r).map(move |dy| [dx, dy]))
                .collect(),
        }
    };
    // Two strings of reach `≤ R` only overlap within a shift of `2R`.
    for d in shifts(2 * reach + 1) {
        for (a, (ga, da)) in generators.iter().zip(images).enumerate() {
            for (b, (gb, db)) in generators.iter().zip(images).enumerate() {
                let before = commute(ga, &shifted(gb, d));
                let after = commute(da, &shifted(db, d));
                if before != after {
                    let at = match translations {
                        Translations::Chain => format!("shifted by {}", d[0]),
                        Translations::Plane => format!("shifted by ({}, {})", d[0], d[1]),
                    };
                    return fail(format!(
                        "`{duality}` does not preserve multiplication: `{}` and `{}` {at} {} but their images `{}` and `{}` {}",
                        labels[a].0,
                        labels[b].0,
                        if before { "commute" } else { "anticommute" },
                        labels[a].1,
                        labels[b].1,
                        if after { "commute" } else { "anticommute" },
                    ));
                }
            }
        }
    }
    // Local relations: on a window larger than any relation of strings of this reach, the
    // instances must satisfy the same relations, with the same phases, before and after.
    let window = match translations {
        Translations::Chain => 4 * reach + 4,
        Translations::Plane => 2 * reach + 3,
    };
    let cells: Vec<[i32; 2]> = match translations {
        Translations::Chain => (0..window).map(|x| [x, 0]).collect(),
        Translations::Plane => (0..window)
            .flat_map(|x| (0..window).map(move |y| [x, y]))
            .collect(),
    };
    let place = |set: &[PauliString]| -> Vec<PauliString> {
        cells
            .iter()
            .flat_map(|&c| set.iter().map(move |s| shifted(s, c)))
            .collect()
    };
    let (src, dst) = (place(generators), place(images));
    let (rel_src, rel_dst) = (relations(&src), relations(&dst));
    let joint: Vec<Vec<bool>> = rel_src.iter().chain(&rel_dst).cloned().collect();
    let full = rank(&joint);
    if rank(&rel_src) < full {
        return fail(format!(
            "`{duality}` is not injective: the images satisfy a local relation the generators do not"
        ));
    }
    if rank(&rel_dst) < full {
        return fail(format!(
            "`{duality}` does not preserve multiplication: the generators satisfy a local relation the images do not"
        ));
    }
    for rel in &rel_src {
        let pick = |set: &[PauliString]| {
            product(set.iter().zip(rel).filter(|(_, b)| **b).map(|(s, _)| s)).0
        };
        if pick(&src) != pick(&dst) {
            return fail(format!(
                "`{duality}` does not preserve multiplication: a product of generators equal to a phase times the identity maps to a different phase"
            ));
        }
    }
    Ok(())
}

/// Theorem 6 (admissibility): the type a rule synthesized, erased to an operator type, must
/// agree with the type of the expansion re-checked by the core rules.
pub fn check_admissible(
    construct: &str,
    synthesized: &ModelTy,
    expansion: &OpTy,
    span: Span,
) -> Result<(), Box<Diagnostic>> {
    check_op_admissible(construct, &erase_model_to_op(synthesized), expansion, span)
}

/// Theorem 6 for a rule whose conclusion is already an operator type (`Dual-Op`): the
/// synthesized `Op` type must agree with the type of the expansion re-checked by the core rules.
pub fn check_op_admissible(
    construct: &str,
    erased: &OpTy,
    expansion: &OpTy,
    span: Span,
) -> Result<(), Box<Diagnostic>> {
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
    if erased.reps.parity != expansion.reps.parity {
        mismatches.push("fermion parity".to_string());
    }
    if erased.alg != expansion.alg {
        mismatches.push("algebra".to_string());
    }
    if erased.reps.spacetime != expansion.reps.spacetime {
        mismatches.push("strict physical indices".to_string());
    }
    if grades(&erased.reps.pauli) != grades(&expansion.reps.pauli) {
        mismatches.push("grading".to_string());
    }
    if mismatches.is_empty() {
        return Ok(());
    }
    Err(Box::new(Diagnostic::error(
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
        "the synthesized type, with `Model[…]` erased to `Op`, must equal the core type of the expansion"
            .to_string(),
    )))
}

#[cfg(test)]
mod tests {
    use weyl_canonical::{PauliAxis, Phase};
    use weyl_group::AbelianDouble;

    use crate::ty::CellOffset;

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
            &AbelianDouble::from_group(weyl_group::FinGroup::cyclic(4)),
        );
        assert_eq!(dz4.dim(), 16);
        assert!(!dd.is_isomorphic(&dz4));
    }

    #[test]
    fn admissibility_check_catches_a_rule_that_disagrees_with_its_expansion() {
        let model = ModelTy {
            lattice: SmolStr::new("Λ"),
            algebra: ModelAlgebra::EdgeQudit(ModelGroup::Z2),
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
        assert_eq!(
            stacked.algebra,
            ModelAlgebra::Tensor(
                Box::new(model.algebra.clone()),
                Box::new(model.algebra.clone())
            )
        );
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

    fn pauli(factors: &[(i32, &str, PauliAxis)]) -> PauliString {
        (
            Phase::One,
            factors
                .iter()
                .map(|&(dx, site, a)| ((CellOffset::new(dx, 0), SmolStr::new(site)), a))
                .collect(),
        )
    }

    fn check(gens: &[PauliString], imgs: &[PauliString]) -> Option<String> {
        let labels: Vec<(String, String)> = (0..gens.len())
            .map(|k| (format!("g{k}"), format!("h{k}")))
            .collect();
        check_bond_isomorphism(
            "K",
            &labels,
            gens,
            imgs,
            Translations::Chain,
            Span::default(),
        )
        .err()
        .map(|d| d.message)
    }

    #[test]
    fn bond_isomorphisms_preserve_commutation_and_relations() {
        use PauliAxis::{X, Z};
        // Kramers–Wannier on the dangling chain: Z_i Z_{i+1} ↦ X_{i+1}, X_i ↦ Z_i Z_{i+1}.
        let zz = pauli(&[(0, "d", Z), (1, "d", Z)]);
        assert!(
            check(
                &[zz.clone(), pauli(&[(0, "d", X)])],
                &[pauli(&[(1, "d", X)]), zz.clone()]
            )
            .is_none()
        );
        // Images commute where the generators do not.
        let e = check(
            &[zz.clone(), pauli(&[(0, "d", X)])],
            &[pauli(&[(0, "d", Z)]), zz.clone()],
        )
        .unwrap();
        assert!(e.contains("does not preserve multiplication"), "{}", e);
        // Distinct generators with the same image.
        let e = check(
            &[pauli(&[(0, "a", Z)]), pauli(&[(0, "b", Z)])],
            &[pauli(&[(0, "a", Z)]), pauli(&[(0, "a", Z)])],
        )
        .unwrap();
        assert!(e.contains("not injective"), "{e}");
        // `Z_a · Z_b · Z_a Z_b = 1` has no counterpart among the images.
        let e = check(
            &[
                pauli(&[(0, "a", Z)]),
                pauli(&[(0, "b", Z)]),
                pauli(&[(0, "a", Z), (0, "b", Z)]),
            ],
            &[
                pauli(&[(0, "a", Z)]),
                pauli(&[(0, "b", Z)]),
                pauli(&[(0, "c", Z)]),
            ],
        )
        .unwrap();
        assert!(e.contains("local relation"), "{e}");
        // The identity is not an image.
        let e = check(&[pauli(&[(0, "a", Z)])], &[(Phase::One, BTreeMap::new())]).unwrap();
        assert!(e.contains("identity"), "{e}");
    }
}
