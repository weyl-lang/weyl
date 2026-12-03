//! Symmetry claims decided by representation theory:
//!
//! * `claim Δ : B₁g of 4/mmm`: the irreducible representation of a function on the
//!   Brillouin zone, computed by projecting it with the character table;
//! * `claim Δ(k) = 0 on k_x = ± k_y`: the function restricted to the locus, exactly;
//! * `claim M_z = 0`, `claim σ_[xy] = 0`, `claim σˢ_xx − σˢ_yy : allowed`: components of
//!   an expectation value or a response tensor in a state invariant under a spin group,
//!   decided from the invariant subspace of the tensor (`T-Select`).
//!
//! The quantities are declared with the state they are taken in:
//!
//! ```text
//! given ρ : equilibrium state invariant under 𝒢
//! given M : magnetization in ρ
//! given σ_ij : charge conductivity, response of electric current to electric field in ρ
//! ```

use std::sync::Arc;

use smol_str::SmolStr;
use weyl_num::Rational;
use weyl_syntax::{DiagCode, Diagnostic, Span, SyntaxNode};
use weyl_topo::PointGroup;
use weyl_topo::point_group::Mat3;
use weyl_types::{LatticeHarmonic, Quantity, RepTy, Slot, TensorTy, check_irrep_claim};

use super::Elaborator;
use super::{ModeLabel, MomentumField};
use crate::hir::{
    BandStructure, ClaimDecl, ClaimKind, DomainExpr, Expr, ExprId, Item, ItemId, KFunction,
    ScalarExpr, SiteExpr,
};

/// `given ρ : equilibrium state [of H] invariant under 𝒢`.
#[derive(Debug, Clone)]
pub(super) struct DeclaredState {
    pub name: SmolStr,
    pub group: SmolStr,
    /// The Hamiltonian whose equilibrium (KMS) state it is, when declared.
    pub equilibrium_of: Option<SmolStr>,
    /// Declared as an equilibrium (KMS) state rather than merely an invariant one.
    pub equilibrium: bool,
}

impl DeclaredState {
    /// The refinement type `State<𝒜>{invariant 𝒢, KMS of H}` this declaration denotes.
    pub fn ty(&self) -> weyl_types::StateTy {
        weyl_types::StateTy {
            algebra: None,
            invariant: Some(self.group.clone()),
            stationary: self.equilibrium_of.clone(),
            equilibrium: self.equilibrium,
            sector: None,
        }
    }
}

/// A declared expectation value or response tensor.
#[derive(Debug, Clone)]
pub(super) struct TensorQuantity {
    pub name: SmolStr,
    pub base: SmolStr,
    pub quantity: Quantity,
    /// Indices fixed by the declaration (the `z` of a `z-spin conductivity`).
    pub fixed: Vec<(usize, u8)>,
    pub state: SmolStr,
    pub description: String,
}

/// Whether `h` is unchanged by the momentum part of every element of `group`.
fn momentum_invariant(f: &KFunction, group: &weyl_types::SpinGroup) -> bool {
    f.values().all(|h| {
        group
            .elements
            .iter()
            .all(|g| h.transform(&g.momentum()) == *h)
    })
}

impl BandStructure {
    /// `g H g⁻¹ = H` for every element of a spin group, when the one-particle matrix
    /// is in a form the group acts on: a single band, or two spin-½ bands with `Sᶻ`
    /// conserved (the spin-resolved bands must be exchanged as the group demands).
    pub(super) fn invariant_under(&self, group: &weyl_types::SpinGroup) -> Option<bool> {
        if self.labels.len() == 1 {
            return Some(momentum_invariant(self.entry(0, 0), group));
        }
        let up = self.spin.iter().position(|s| *s == Some(1))?;
        let down = self.spin.iter().position(|s| *s == Some(-1))?;
        if self.labels.len() != 2 || !self.conserves_spin_z() {
            return None;
        }
        let (up, down) = (self.entry(up, up), self.entry(down, down));
        let trace = k_add(up, down, 1);
        let splitting = k_add(up, down, -1);
        Some(
            momentum_invariant(&trace, group)
                && splitting.values().all(|h| group.admits_spin_splitting(h)),
        )
    }
}

/// An index bound by `Σ` around a quadratic term.
#[derive(Debug, Clone)]
struct Binder {
    name: SmolStr,
    domain: SmolStr,
}

/// The one-particle matrix accumulated from the terms of a quadratic operator.
struct Quadratic {
    field: Option<SmolStr>,
    matrix: Vec<KFunction>,
}

fn axis_of(c: char) -> Option<u8> {
    match c {
        'x' | 'ˣ' => Some(0),
        'y' | 'ʸ' => Some(1),
        'z' | 'ᶻ' => Some(2),
        _ => None,
    }
}

fn add_harmonic(out: &mut KFunction, key: String, term: LatticeHarmonic) {
    let sum = match out.get(&key) {
        Some(previous) => previous.add(&term),
        None => term,
    };
    if sum.is_zero() {
        out.remove(&key);
    } else {
        out.insert(key, sum);
    }
}

fn k_add(a: &KFunction, b: &KFunction, sign: i64) -> KFunction {
    let mut out = a.clone();
    let sign = Rational::from_i64(sign);
    for (key, f) in b {
        add_harmonic(&mut out, key.clone(), f.scale(&sign));
    }
    out
}

fn k_mul(a: &KFunction, b: &KFunction) -> KFunction {
    let mut out = KFunction::new();
    for (ka, fa) in a {
        for (kb, fb) in b {
            let mut names: Vec<&str> = ka
                .split('·')
                .chain(kb.split('·'))
                .filter(|s| !s.is_empty())
                .collect();
            names.sort_unstable();
            add_harmonic(&mut out, names.join("·"), fa.mul(fb));
        }
    }
    out
}

fn k_const(value: Rational) -> KFunction {
    if value.is_zero() {
        return KFunction::new();
    }
    [(String::new(), LatticeHarmonic::constant(value))]
        .into_iter()
        .collect()
}

/// A linear form in the components of `k`, or an integer.
enum Linear {
    Int(i32),
    Vector([i32; 3]),
}

impl Elaborator {
    /// Record `given ρ : equilibrium state invariant under 𝒢` and tensor quantities.
    /// Returns whether the declaration was one of these.
    pub(super) fn collect_symmetry_given(&mut self, names: &[SmolStr], desc: &str) -> bool {
        let lower = desc.to_lowercase();
        if names.is_empty() {
            return false;
        }
        if lower.contains("equilibrium state") || lower.contains("state invariant") {
            let Some(group) = desc
                .split("under")
                .nth(1)
                .and_then(|g| g.split_whitespace().next())
            else {
                return false;
            };
            let equilibrium_of = desc
                .split_once("state of ")
                .and_then(|(_, h)| h.split_whitespace().next())
                .map(SmolStr::new);
            self.symmetric_states
                .extend(names.iter().map(|name| DeclaredState {
                    name: name.clone(),
                    group: SmolStr::new(group),
                    equilibrium_of: equilibrium_of.clone(),
                    equilibrium: lower.contains("equilibrium"),
                }));
            return true;
        }
        if super::states::response_clause(desc).is_some() {
            return false;
        }
        let has = |word: &str| lower.contains(word);
        let (quantity, fixed) = if has("conductivity") && has("spin") {
            let axis = ['x', 'y', 'z']
                .into_iter()
                .find(|c| lower.contains(&format!("{c}-spin")))
                .and_then(axis_of);
            (
                Quantity::spin_conductivity(),
                axis.into_iter().enumerate().collect(),
            )
        } else if has("conductivity") {
            (Quantity::conductivity(), Vec::new())
        } else if has("magnetization") || has("spin density") || has("spin polarization") {
            (Quantity::Expectation(TensorTy::spin()), Vec::new())
        } else if has("electric polarization") {
            (
                Quantity::Expectation(TensorTy::new([Slot::Polar])),
                Vec::new(),
            )
        } else if has("orbital moment") {
            (
                Quantity::Expectation(TensorTy::new([Slot::Axial])),
                Vec::new(),
            )
        } else {
            return false;
        };
        let state = desc
            .rsplit_once(" in ")
            .map(|(_, s)| SmolStr::new(s.split_whitespace().next().unwrap_or("")))
            .unwrap_or_default();
        for name in names {
            self.tensor_quantities.push(TensorQuantity {
                name: name.clone(),
                base: SmolStr::new(name.split('_').next().unwrap_or(name)),
                quantity: quantity.clone(),
                fixed: fixed.clone(),
                state: state.clone(),
                description: desc.trim().to_string(),
            });
        }
        true
    }

    /// Whether `name` is a momentum variable: a declared momentum index, the parameter
    /// of a function, or a momentum bound by the quadratic form being read.
    fn is_momentum_var(&self, name: &str) -> bool {
        self.momentum_fields.values().any(|f| f.momentum == name)
            || self.momentum_binders.borrow().iter().any(|b| b == name)
            || self.module.items.iter().any(|(_, item)| {
                matches!(item, Item::Define(d) if d.is_function && d.fn_params.iter().any(|p| p == name))
            })
    }

    /// `k_x` for a momentum variable `k`: the axis it names.
    fn momentum_component(&self, name: &str) -> Option<u8> {
        let compact: String = name
            .chars()
            .filter(|c| *c != '_' && *c != '{' && *c != '}')
            .collect();
        let axis = compact.chars().last()?;
        let base = &compact[..compact.len() - axis.len_utf8()];
        (!base.is_empty() && self.is_momentum_var(base))
            .then(|| axis_of(axis))
            .flatten()
    }

    /// The one-particle matrix of `Σ_k Σ_ab h_ab(k) c†_{ka} c_{kb}` written as any sum of
    /// such terms, with fixed or summed internal labels.
    pub(super) fn band_structure(&self, root: ExprId) -> Option<BandStructure> {
        self.quadratic_form(root, Vec::new())
    }

    fn quadratic_form(&self, root: ExprId, binders: Vec<Binder>) -> Option<BandStructure> {
        let mut acc = Quadratic {
            field: None,
            matrix: Vec::new(),
        };
        let mut binders = binders;
        let saved = self.momentum_binders.borrow().len();
        let result =
            self.collect_quadratic(root, &k_const(Rational::one()), &mut binders, &mut acc);
        self.momentum_binders.borrow_mut().truncate(saved);
        result?;
        let name = acc.field?;
        let field = &self.momentum_fields[&name];
        let labels = if field.labels.is_empty() {
            vec![SmolStr::default()]
        } else {
            field.labels.clone()
        };
        let spin = (0..labels.len())
            .map(|a| field.internal.as_ref().and_then(|_| field.spin(a)))
            .collect();
        Some(BandStructure {
            field: name,
            labels,
            spin,
            matrix: acc.matrix,
        })
    }

    fn collect_quadratic(
        &self,
        id: ExprId,
        coeff: &KFunction,
        binders: &mut Vec<Binder>,
        acc: &mut Quadratic,
    ) -> Option<()> {
        let negated = || k_add(&KFunction::new(), coeff, -1);
        let is_op = |id: ExprId| self.module.types.get_expr(id).is_some_and(|t| t.ty.is_op());
        match &self.module.exprs[id] {
            Expr::Add(a, b) => {
                self.collect_quadratic(*a, coeff, binders, acc)?;
                self.collect_quadratic(*b, coeff, binders, acc)
            }
            Expr::Sub(a, b) => {
                self.collect_quadratic(*a, coeff, binders, acc)?;
                self.collect_quadratic(*b, &negated(), binders, acc)
            }
            Expr::Neg(a) => self.collect_quadratic(*a, &negated(), binders, acc),
            Expr::Scale(s, a) => {
                let c = k_mul(coeff, &self.k_scalar(s, 0)?);
                self.collect_quadratic(*a, &c, binders, acc)
            }
            Expr::Sum {
                binder,
                domain: DomainExpr::Named(domain),
                body,
            } => {
                binders.push(Binder {
                    name: binder.clone(),
                    domain: domain.clone(),
                });
                let out = self.collect_quadratic(*body, coeff, binders, acc);
                binders.pop();
                out
            }
            Expr::Mul(left, right) if !is_op(*left) => {
                // A scalar factor; momentum variables in it are read once the term is known.
                self.collect_term(*left, *right, coeff, binders, acc)
            }
            Expr::Mul(left, annihilation) => {
                let (scalar, creation) = match &self.module.exprs[*left] {
                    Expr::Scale(s, op) => (Some(Err(s.clone())), *op),
                    Expr::Mul(s, op) if !is_op(*s) => (Some(Ok(*s)), *op),
                    _ => (None, *left),
                };
                self.quadratic_term(scalar, creation, *annihilation, coeff, binders, acc)
            }
            _ => None,
        }
    }

    /// `f · O` with a scalar `f`: the operator `O` must itself be a single quadratic term.
    fn collect_term(
        &self,
        scalar: ExprId,
        op: ExprId,
        coeff: &KFunction,
        binders: &mut Vec<Binder>,
        acc: &mut Quadratic,
    ) -> Option<()> {
        if let Expr::Mul(creation, annihilation) = self.module.exprs[op]
            && matches!(self.module.exprs[creation], Expr::Adjoint(_))
        {
            return self.quadratic_term(
                Some(Ok(scalar)),
                creation,
                annihilation,
                coeff,
                binders,
                acc,
            );
        }
        let c = k_mul(coeff, &self.k_function(scalar, 0)?);
        self.collect_quadratic(op, &c, binders, acc)
    }

    fn quadratic_term(
        &self,
        scalar: Option<Result<ExprId, ScalarExpr>>,
        creation: ExprId,
        annihilation: ExprId,
        coeff: &KFunction,
        binders: &[Binder],
        acc: &mut Quadratic,
    ) -> Option<()> {
        let Expr::Adjoint(inner) = self.module.exprs[creation] else {
            return None;
        };
        let mode = |id: ExprId| match &self.module.exprs[id] {
            Expr::Gen {
                generator,
                site: SiteExpr::Var(site),
                ..
            } => Some((generator.clone(), site.clone())),
            _ => None,
        };
        let (field_c, sub_c) = mode(inner)?;
        let (field_a, sub_a) = mode(annihilation)?;
        let field: &MomentumField = self.momentum_fields.get(&field_c)?;
        if field_a != field_c || acc.field.as_ref().is_some_and(|f| *f != field_c) {
            return None;
        }
        let bound = |v: &str| binders.iter().any(|b| b.name == v);
        let (k_c, label_c) = field.split(&sub_c, bound)?;
        let (k_a, label_a) = field.split(&sub_a, bound)?;
        // Momentum is conserved: both modes carry the same summed momentum over the zone.
        let momentum = binders.iter().find(|b| b.name == k_c)?;
        if k_a != k_c || !(momentum.domain == momentum.name || momentum.domain == field.zone) {
            return None;
        }
        self.momentum_binders
            .borrow_mut()
            .push(momentum.name.clone());
        let base = match scalar {
            None => coeff.clone(),
            Some(Ok(id)) => k_mul(coeff, &self.k_function(id, 0)?),
            Some(Err(s)) => k_mul(coeff, &self.k_scalar(&s, 0)?),
        };
        // Every other summed index ranges over the internal labels.
        let internal: Vec<&Binder> = binders.iter().filter(|b| b.name != k_c).collect();
        let n = field.labels.len().max(1);
        let compact = |d: &str| d.chars().filter(|c| !c.is_whitespace()).collect::<String>();
        let full_set = format!("{{{}}}", field.labels.join(","));
        if field.internal.is_none() && !internal.is_empty()
            || internal
                .iter()
                .any(|b| !(b.domain == b.name || compact(&b.domain) == full_set))
        {
            return None;
        }
        if acc.matrix.is_empty() {
            acc.matrix = vec![KFunction::new(); n * n];
            acc.field = Some(field_c.clone());
        }
        let total = n.checked_pow(internal.len() as u32)?;
        for assignment in 0..total {
            let value = |name: &str| {
                let at = internal.iter().position(|b| b.name == name)?;
                Some(assignment / n.pow(at as u32) % n)
            };
            let index = |label: &ModeLabel| match label {
                ModeLabel::Single => Some(0),
                ModeLabel::Label(i) => Some(*i),
                ModeLabel::Var(v) => value(v),
            };
            let (a, b) = (index(&label_c)?, index(&label_a)?);
            // An internal index in the coefficient is its eigenvalue (σ = ±1 for spin-½).
            let mut term = KFunction::new();
            for (monomial, h) in &base {
                let mut sign = 1;
                let mut rest = Vec::new();
                for name in monomial.split('·').filter(|n| !n.is_empty()) {
                    match value(name) {
                        Some(label) => sign *= field.spin(label)?,
                        None => rest.push(name),
                    }
                }
                add_harmonic(
                    &mut term,
                    rest.join("·"),
                    h.scale(&Rational::from_i64(sign)),
                );
            }
            let entry = &mut acc.matrix[a * n + b];
            *entry = k_add(entry, &term, 1);
        }
        Some(())
    }

    /// `Σ_k ⟨O(k)⟩` or `⟨Σ_k O(k)⟩` with a quadratic `O`: the summed binders and `O`.
    fn summed_expectation(&self, root: ExprId) -> Option<(Vec<Binder>, ExprId)> {
        let mut binders = Vec::new();
        let mut at = root;
        while let Expr::Sum {
            binder,
            domain: DomainExpr::Named(domain),
            body,
        } = &self.module.exprs[at]
        {
            binders.push(Binder {
                name: binder.clone(),
                domain: domain.clone(),
            });
            at = *body;
        }
        let Expr::Braket {
            bra: None,
            op: Some(op),
            ket: None,
        } = &self.module.exprs[at]
        else {
            return None;
        };
        Some((binders, *op))
    }

    /// The `2Sᶻ`-density of a quadratic operator: `M = c · diag(2Sᶻ_a)` with `c ≠ 0`.
    fn spin_density(&self, root: ExprId) -> Option<(BandStructure, ExprId)> {
        let (binders, op) = self.summed_expectation(root)?;
        let form = self.quadratic_form(op, binders)?;
        let n = form.labels.len();
        let mut scale = None;
        for a in 0..n {
            for b in 0..n {
                let entry = form.entry(a, b);
                if a != b {
                    if !entry.is_empty() {
                        return None;
                    }
                    continue;
                }
                let spin = form.spin[a]?;
                let expected = scale.get_or_insert_with(|| k_add(&KFunction::new(), entry, spin));
                if expected.is_empty() || k_add(&KFunction::new(), expected, spin) != *entry {
                    return None;
                }
            }
        }
        Some((form, op))
    }

    /// Whether a declared spin density vanishes in the state it is taken in: the state is
    /// invariant under a spin group that forbids `⟨Sᶻ⟩`, and the Hamiltonian it is the
    /// equilibrium state of is invariant under that group.
    pub(super) fn spin_density_zero(&self, root: ExprId) -> Option<bool> {
        let (form, _) = self.spin_density(root)?;
        let state = self.expectation_state()?;
        let group = self.spin_groups.iter().find(|g| g.name == state.group)?;
        let hamiltonian = match &state.equilibrium_of {
            Some(h) => self.module.band_structures.get(h),
            None => {
                let mut on_field = self
                    .module
                    .band_structures
                    .values()
                    .filter(|b| b.field == form.field);
                match (on_field.next(), on_field.next()) {
                    (Some(only), None) => Some(only),
                    _ => None,
                }
            }
        };
        Some(
            hamiltonian
                .is_some_and(|h| h.field == form.field && h.invariant_under(group) == Some(true))
                && group.forbids(
                    &Quantity::Expectation(TensorTy::spin()),
                    &[(vec![2], Rational::one())],
                ),
        )
    }

    /// The state an unlabelled `⟨·⟩` is taken in: the only declared state.
    fn expectation_state(&self) -> Option<&DeclaredState> {
        match self.symmetric_states.as_slice() {
            [only] => Some(only),
            _ => None,
        }
    }

    pub(super) fn is_momentum_argument(&self, args: &[ExprId]) -> bool {
        matches!(args, [id] if matches!(&self.module.exprs[*id], Expr::ScalarRef(n) if self.is_momentum_var(n)))
    }

    /// `E_↑` for `define E_σ(k) ≔ one-particle dispersion of H`: the operator and label.
    pub(super) fn band_call(&self, name: &str) -> Option<(SmolStr, SmolStr)> {
        if let Some((h, None)) = self.band_functions.get(name) {
            return Some((h.clone(), SmolStr::default()));
        }
        let (base, label) = name.rsplit_once('_')?;
        let label = label
            .strip_prefix('{')
            .and_then(|l| l.strip_suffix('}'))
            .unwrap_or(label);
        match self.band_functions.get(base)? {
            (h, Some(_)) => Some((h.clone(), SmolStr::new(label))),
            (_, None) => None,
        }
    }

    pub(super) fn check_band_equation(&mut self, lhs: ExprId, rhs: ExprId, span: Span) -> bool {
        let harmonic_call = |id| matches!(&self.module.exprs[id], Expr::Call { args, .. } if self.is_momentum_argument(args));
        let (lhs_call, rhs_call) = (harmonic_call(lhs), harmonic_call(rhs));
        if !lhs_call && !rhs_call {
            return false;
        }
        let (left, right) = (self.k_function(lhs, 0), self.k_function(rhs, 0));
        if !(lhs_call && left.is_some() || rhs_call && right.is_some()) {
            return false;
        }
        if left != right {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0340,
                    "claimed momentum-space equality does not hold",
                )
                .with_primary_label(span, "the lattice harmonic coefficients must agree"),
            );
        }
        true
    }

    fn k_linear(&self, id: ExprId) -> Option<Linear> {
        let named = |name: &str| -> Option<Linear> {
            if let Some(axis) = self.momentum_component(name) {
                let mut v = [0; 3];
                v[axis as usize] = 1;
                return Some(Linear::Vector(v));
            }
            // A lattice constant: lengths are measured in units of it.
            match self.module.types.named_strict.get(name) {
                Some(strict) => (strict.dim == weyl_types::DimVec::from_arr([0, 1, 0, 0]))
                    .then_some(Linear::Int(1)),
                None => (!self.define_exprs.contains_key(name)).then_some(Linear::Int(1)),
            }
        };
        match &self.module.exprs[id] {
            Expr::Number(n) => i32::try_from(*n).ok().map(Linear::Int),
            Expr::ScalarRef(name) => named(name),
            Expr::Ref { name, indices, .. } => match indices.as_slice() {
                [] => named(name),
                [SiteExpr::Var(i) | SiteExpr::Raw(i)] => named(&format!("{name}_{i}")),
                _ => None,
            },
            Expr::Gen {
                generator, site, ..
            } => match site {
                SiteExpr::Var(i) | SiteExpr::Raw(i) => named(&format!("{generator}_{i}")),
                SiteExpr::Indexed { .. } => None,
            },
            Expr::Neg(inner) => Some(match self.k_linear(*inner)? {
                Linear::Int(n) => Linear::Int(-n),
                Linear::Vector(v) => Linear::Vector(v.map(|x| -x)),
            }),
            Expr::Add(a, b) | Expr::Sub(a, b) => {
                let sign = if matches!(self.module.exprs[id], Expr::Add(..)) {
                    1
                } else {
                    -1
                };
                match (self.k_linear(*a)?, self.k_linear(*b)?) {
                    (Linear::Vector(x), Linear::Vector(y)) => Some(Linear::Vector([
                        x[0] + sign * y[0],
                        x[1] + sign * y[1],
                        x[2] + sign * y[2],
                    ])),
                    (Linear::Int(x), Linear::Int(y)) => Some(Linear::Int(x + sign * y)),
                    _ => None,
                }
            }
            Expr::Mul(a, b) => match (self.k_linear(*a)?, self.k_linear(*b)?) {
                (Linear::Int(n), Linear::Vector(v)) | (Linear::Vector(v), Linear::Int(n)) => {
                    Some(Linear::Vector(v.map(|x| x * n)))
                }
                (Linear::Int(x), Linear::Int(y)) => Some(Linear::Int(x * y)),
                _ => None,
            },
            Expr::Scale(s, inner) => {
                let n = match s {
                    ScalarExpr::Int(n) => i32::try_from(*n).ok()?,
                    ScalarExpr::Var(name) => match named(name)? {
                        Linear::Int(n) => n,
                        Linear::Vector(_) => return None,
                    },
                    _ => return None,
                };
                match self.k_linear(*inner)? {
                    Linear::Int(m) => Some(Linear::Int(n * m)),
                    Linear::Vector(v) => Some(Linear::Vector(v.map(|x| x * n))),
                }
            }
            _ => None,
        }
    }

    fn k_scalar(&self, s: &ScalarExpr, depth: u32) -> Option<KFunction> {
        match s {
            ScalarExpr::Int(n) => Some(k_const(Rational::from_i64(*n))),
            ScalarExpr::Var(name) => self.k_param(name),
            ScalarExpr::Neg(inner) => {
                Some(k_add(&KFunction::new(), &self.k_scalar(inner, depth)?, -1))
            }
            ScalarExpr::Expr(id) => self.k_function(*id, depth + 1),
            ScalarExpr::ImagUnit => None,
        }
    }

    fn k_param(&self, name: &str) -> Option<KFunction> {
        if super::strict::TRANSCENDENTALS.contains(&name)
            || name == "i"
            || self.is_momentum_var(name)
            || self.momentum_component(name).is_some()
        {
            return None;
        }
        if self.units.declared_units.iter().any(|u| u == name) {
            return Some(k_const(Rational::one()));
        }
        Some([(name.to_string(), LatticeHarmonic::constant(Rational::one()))].into())
    }

    /// The expression as a trigonometric polynomial in `k` with symbolic coefficients.
    fn k_function(&self, id: ExprId, depth: u32) -> Option<KFunction> {
        if depth > 64
            || self.module.types.get_expr(id).is_some_and(|t| {
                matches!(t.ty, weyl_types::Ty::Scalar(weyl_types::ScalarTy::Complex))
            })
        {
            return None;
        }
        let d = depth + 1;
        Some(match &self.module.exprs[id] {
            Expr::Number(n) => k_const(Rational::from_i64(*n)),
            Expr::ScalarRef(name) => match self.define_exprs.get(name) {
                Some(body) if *body != id => self.k_function(*body, d)?,
                _ => self.k_param(name)?,
            },
            Expr::Ref { name, indices, .. } if indices.is_empty() => {
                match self.define_exprs.get(name) {
                    Some(body) if *body != id => self.k_function(*body, d)?,
                    _ => self.k_param(name)?,
                }
            }
            Expr::Call { callee, args } if matches!(callee.as_str(), "cos" | "sin") => {
                let [arg] = args.as_slice() else {
                    return None;
                };
                let Linear::Vector(n) = self.k_linear(*arg)? else {
                    return None;
                };
                let one = Rational::one();
                let f = if callee == "cos" {
                    LatticeHarmonic::cos(n, one)
                } else {
                    LatticeHarmonic::sin(n, one)
                };
                [(String::new(), f)].into_iter().collect()
            }
            Expr::Call { callee, args } => {
                if !self.is_momentum_argument(args) {
                    return None;
                }
                if self.module.symbols.get(callee).is_none()
                    && let Some((h, label)) = self.band_call(callee)
                {
                    return self.module.band_structures.get(&h)?.band(&label).cloned();
                }
                let body = *self.define_exprs.get(callee)?;
                self.k_function(body, d)?
            }
            Expr::Neg(inner) => k_add(&KFunction::new(), &self.k_function(*inner, d)?, -1),
            Expr::Add(a, b) => k_add(&self.k_function(*a, d)?, &self.k_function(*b, d)?, 1),
            Expr::Sub(a, b) => k_add(&self.k_function(*a, d)?, &self.k_function(*b, d)?, -1),
            Expr::Mul(a, b) => k_mul(&self.k_function(*a, d)?, &self.k_function(*b, d)?),
            Expr::Scale(s, inner) => k_mul(&self.k_scalar(s, d)?, &self.k_function(*inner, d)?),
            Expr::Pow { base, exp } if (0..=8).contains(exp) => {
                let f = self.k_function(*base, d)?;
                (0..*exp).fold(k_const(Rational::one()), |acc, _| k_mul(&acc, &f))
            }
            _ => return None,
        })
    }

    fn k_function_named(&self, name: &str) -> Option<KFunction> {
        let base = name.split('(').next().unwrap_or(name).trim();
        self.k_function(*self.define_exprs.get(base)?, 0)
    }

    /// Intercept the symmetry claims; `true` if the statement was one and is settled.
    pub(super) fn try_symmetry_claim(&mut self, stmt: &SyntaxNode, item_id: ItemId) -> bool {
        let span = stmt.span(self.file);
        let raw = super::uncommented(stmt);
        let body = raw
            .trim()
            .strip_prefix("claim")
            .unwrap_or(&raw)
            .trim()
            .to_string();
        let handled = self.little_irrep_claim(&body, span)
            || self.irrep_claim(&body, span)
            || self.node_claim(&body, span)
            || self.tensor_claim(&body, span);
        if handled {
            self.module.items[item_id] = Item::Claim(ClaimDecl {
                clauses: vec![ClaimKind::Raw(body)],
            });
        }
        handled
    }

    fn sym_error(
        &mut self,
        code: DiagCode,
        span: Span,
        message: String,
        label: &str,
        rule: &str,
        why: String,
    ) {
        self.diagnostics.push(
            Diagnostic::error(code, message)
                .with_primary_label(span, label)
                .with_reasoning(rule, Some(span), why),
        );
    }

    /// `Δ : B₁g of 4/mmm`.
    fn irrep_claim(&mut self, body: &str, span: Span) -> bool {
        let Some((target, rest)) = body.split_once(':') else {
            return false;
        };
        let Some((label, group_text)) = rest.split_once(" of ") else {
            return false;
        };
        let group_text: String = group_text.split_whitespace().collect();
        let Some(group) = PointGroup::named(&group_text) else {
            return false;
        };
        let group = Arc::new(group);
        let (target, label) = (target.trim(), label.trim());
        let Some(claimed) = RepTy::irrep(&group, label) else {
            let known = group.labels.join(", ");
            self.sym_error(
                DiagCode::E0520,
                span,
                format!(
                    "`{label}` is not an irreducible representation of {}",
                    group.name
                ),
                "unknown irrep",
                "T-Sym",
                format!("the irreps of {} are {known}", group.name),
            );
            return true;
        };
        let Some(function) = self.k_function_named(target) else {
            self.sym_error(
                DiagCode::E0520,
                span,
                format!("the representation of `{target}` cannot be determined"),
                "not a lattice harmonic",
                "T-Sym",
                "only sums and products of cos(n·k a) and sin(n·k a) with real coefficients are classified".into(),
            );
            return true;
        };
        if function.is_empty() {
            self.sym_error(
                DiagCode::E0520,
                span,
                format!("`{target}` vanishes identically and has no representation"),
                "identically zero",
                "T-Sym",
                "the zero function lies in every representation".into(),
            );
            return true;
        }
        let parts: Vec<LatticeHarmonic> = function.into_values().collect();
        self.decide_irrep(target, &parts, &group, &claimed, span);
        true
    }

    /// Check that every part of a function transforms as `claimed`.
    fn decide_irrep(
        &mut self,
        target: &str,
        parts: &[LatticeHarmonic],
        group: &Arc<PointGroup>,
        claimed: &RepTy,
        span: Span,
    ) {
        for part in parts {
            match part.irrep_content(group) {
                Some(computed) => {
                    if let Err(d) = check_irrep_claim(target, &computed, claimed, span) {
                        self.diagnostics.push(d);
                        return;
                    }
                }
                None => {
                    self.sym_error(
                        DiagCode::E0520,
                        span,
                        format!(
                            "`{target}` has a component in a complex irrep of {}",
                            group.name
                        ),
                        "complex irrep",
                        "T-Sym",
                        "real projections exist only for irreps with rational characters".into(),
                    );
                    return;
                }
            }
        }
    }

    /// `Δ : A₁g at M of 4/mmm`: how `q ↦ Δ(k₀ + q)` transforms under the little group
    /// `G_k₀`, the subduction of the representation of `Δ` from `G` to `G_k₀`. A function
    /// with no `A₁`-type component there vanishes at `k₀`.
    fn little_irrep_claim(&mut self, body: &str, span: Span) -> bool {
        let Some((target, rest)) = body.split_once(':') else {
            return false;
        };
        let Some((label, after)) = rest.split_once(" at ") else {
            return false;
        };
        let Some((point, group_text)) = after.rsplit_once(" of ") else {
            return false;
        };
        let (target, label, point) = (target.trim(), label.trim(), point.trim());
        let group_text: String = group_text.split_whitespace().collect();
        let fail = |this: &mut Self, message: String, label: &str, why: String| {
            this.sym_error(DiagCode::E0520, span, message, label, "T-Sym", why);
            true
        };
        let Some(pg) = PointGroup::named(&group_text) else {
            return fail(
                self,
                format!("`{group_text}` is not a point group"),
                "unknown point group",
                "point groups are named by their Hermann–Mauguin or Schoenflies symbol in the standard setting (`4/mmm`, `D4h`, `m-3m`, …)".into(),
            );
        };
        let Some(twice) = trim_point(point) else {
            return fail(
                self,
                format!("`{point}` is not a time-reversal-invariant momentum"),
                "unknown momentum",
                "a momentum is Γ, X = (½,0,0), Y = (0,½,0), Z = (0,0,½), M = (½,½,0), R = (½,½,½), or a triple of 0 and ½ in reciprocal-lattice coordinates".into(),
            );
        };
        let k = twice.map(|t| Rational::new_i64(i64::from(t), 2).expect("nonzero denominator"));
        let named = match weyl_rep::little::named_little_group(&pg, &k) {
            Ok(named) => named,
            Err(e) => {
                return fail(
                    self,
                    format!(
                        "the little group of {point} in {} has no standard name",
                        pg.name
                    ),
                    "unnamed little group",
                    e,
                );
            }
        };
        let group = Arc::new(named.standard.clone());
        let Some(claimed) = RepTy::irrep(&group, label) else {
            let mut why = format!(
                "G_k at {point} is {} of order {}; its irreps are {}",
                group.name,
                group.order(),
                group.labels.join(", ")
            );
            if named.relabelled() {
                why.push_str(" (with its axes relabelled to the standard setting)");
            }
            return fail(
                self,
                format!(
                    "`{label}` is not an irreducible representation of the little group {} at {point}",
                    group.name
                ),
                "unknown irrep",
                why,
            );
        };
        let Some(function) = self.k_function_named(target) else {
            return fail(
                self,
                format!("the representation of `{target}` cannot be determined"),
                "not a lattice harmonic",
                "only sums and products of cos(n·k a) and sin(n·k a) with real coefficients are classified".into(),
            );
        };
        if function.is_empty() {
            return fail(
                self,
                format!("`{target}` vanishes identically and has no representation"),
                "identically zero",
                "the zero function lies in every representation".into(),
            );
        }
        let parts: Vec<LatticeHarmonic> = function
            .values()
            .map(|f| f.around_trim(twice).transform(&named.frame))
            .collect();
        self.decide_irrep(
            &format!("{target} near {point}"),
            &parts,
            &group,
            &claimed,
            span,
        );
        true
    }

    /// `Lᵀ` for each branch `k = L s` of a locus `k_a = 0` or `k_a = ± k_b`, where the
    /// components belong to a momentum variable.
    fn locus_branches(&self, locus: &str) -> Option<Vec<Mat3>> {
        let (lhs, rhs) = locus.split_once('=')?;
        let a = self.momentum_component(lhs.trim())? as usize;
        let rhs: String = rhs.chars().filter(|c| !c.is_whitespace()).collect();
        let identity: Mat3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
        // Row a of L is `sign · e_b`: column a of Lᵀ.
        let branch = |b: Option<usize>, sign: i8| {
            let mut lt = identity;
            for row in &mut lt {
                row[a] = 0;
            }
            if let Some(b) = b {
                lt[b][a] = sign;
            }
            lt
        };
        if rhs == "0" {
            return Some(vec![branch(None, 0)]);
        }
        let (signs, component): (&[i8], &str) = if let Some(rest) = rhs.strip_prefix('±') {
            (&[1, -1], rest)
        } else if let Some(rest) = rhs.strip_prefix('−').or_else(|| rhs.strip_prefix('-')) {
            (&[-1], rest)
        } else {
            (&[1], rhs.strip_prefix('+').unwrap_or(&rhs))
        };
        let b = self.momentum_component(component)? as usize;
        (a != b).then(|| signs.iter().map(|s| branch(Some(b), *s)).collect())
    }

    /// `Δ(k) = 0 on k_x = ± k_y`.
    fn node_claim(&mut self, body: &str, span: Span) -> bool {
        let Some((equation, locus)) = body.split_once(" on ") else {
            return false;
        };
        let Some((target, rhs)) = equation.split_once('=') else {
            return false;
        };
        if rhs.trim() != "0" {
            return false;
        }
        let target = target.trim();
        let Some(function) = self.k_function_named(target) else {
            return false;
        };
        let Some(branches) = self.locus_branches(locus) else {
            self.sym_error(
                DiagCode::E0530,
                span,
                format!(
                    "the locus `{}` is not one the checker can restrict to",
                    locus.trim()
                ),
                "unsupported locus",
                "T-Select",
                "supported: a momentum component set to 0, or equated to ±, + or − another".into(),
            );
            return true;
        };
        let nonzero = function
            .values()
            .any(|f| branches.iter().any(|lt| !f.restrict(lt).is_zero()));
        if nonzero {
            self.sym_error(
                DiagCode::E0530,
                span,
                format!("`{target}` does not vanish on {}", locus.trim()),
                "nonzero on the locus",
                "T-Select",
                "the function was restricted to the locus exactly and a harmonic survives".into(),
            );
        }
        true
    }

    /// Components of a declared tensor: `M_z = 0`, `σ_[xy] = 0`, `σˢ_xx − σˢ_yy : allowed`.
    fn tensor_claim(&mut self, body: &str, span: Span) -> bool {
        let (lhs, wants_zero) = if let Some((lhs, verdict)) = body.rsplit_once(':') {
            match verdict.trim() {
                "allowed" => (lhs, false),
                "forbidden" => (lhs, true),
                _ => return false,
            }
        } else if let Some((lhs, rhs)) = body.split_once('=') {
            if rhs.trim() != "0" {
                return false;
            }
            (lhs, true)
        } else {
            return false;
        };

        let target = lhs.trim();
        // Any one-body density `Σ_k ⟨c† h c⟩`: only a spin density can be forced to vanish.
        if let Some(id) = self.define_exprs.get(target)
            && self
                .summed_expectation(*id)
                .and_then(|(binders, op)| self.quadratic_form(op, binders))
                .is_some()
        {
            let zero = self
                .module
                .types
                .get_expr(*id)
                .is_some_and(|t| t.ty == weyl_types::Ty::Zero);
            if zero != wants_zero {
                let message = if zero {
                    format!("symmetry forces it to vanish: `{target}`")
                } else {
                    format!(
                        "`{target}` is not forced to vanish by the equilibrium state and Hamiltonian"
                    )
                };
                self.diagnostics.push(
                    Diagnostic::error(DiagCode::E0530, message)
                        .with_primary_label(span, "spin-density selection rule"),
                );
            }
            return true;
        }

        // Split into signed terms.
        let mut terms: Vec<(Rational, String)> = Vec::new();
        let mut sign = 1;
        let mut current = String::new();
        let mut depth = 0;
        for c in lhs.chars() {
            match c {
                '(' | '[' => {
                    depth += 1;
                    current.push(c);
                }
                ')' | ']' => {
                    depth -= 1;
                    current.push(c);
                }
                '+' | '−' | '-' if depth == 0 => {
                    if !current.trim().is_empty() {
                        terms.push((Rational::from_i64(sign), current.trim().to_string()));
                    }
                    current.clear();
                    sign = if c == '+' { 1 } else { -1 };
                }
                _ => current.push(c),
            }
        }
        if !current.trim().is_empty() {
            terms.push((Rational::from_i64(sign), current.trim().to_string()));
        }
        if terms.is_empty() {
            return false;
        }

        let mut combination: Vec<(Vec<u8>, Rational)> = Vec::new();
        let mut subject: Option<TensorQuantity> = None;
        for (coeff, text) in &terms {
            // An optional integer factor, then `base_indices` or `baseᶻ`.
            let text = text.trim();
            let digits = text.chars().take_while(char::is_ascii_digit).count();
            let factor = text[..digits].parse::<i64>().unwrap_or(1);
            let name: String = text[digits..].split_whitespace().collect();
            let (base, indices) = match name.split_once('_') {
                Some((b, i)) => (b.to_string(), i.to_string()),
                None => {
                    let cut = name
                        .char_indices()
                        .rev()
                        .take_while(|(_, c)| matches!(c, 'ˣ' | 'ʸ' | 'ᶻ'))
                        .last();
                    match cut {
                        Some((at, _)) => (name[..at].to_string(), name[at..].to_string()),
                        None => return false,
                    }
                }
            };
            let Some(q) = self
                .tensor_quantities
                .iter()
                .find(|q| q.base == base.as_str())
                .cloned()
            else {
                return false;
            };
            if subject.as_ref().is_some_and(|s| s.base != q.base) {
                self.sym_error(
                    DiagCode::E0530,
                    span,
                    "a symmetry claim combines components of different quantities".into(),
                    "mixed quantities",
                    "T-Select",
                    "each tensor has its own invariant subspace".into(),
                );
                return true;
            }
            // `[xy]` is the antisymmetric part, `(xy)` the symmetric part.
            let inner: String = indices
                .chars()
                .filter(|c| !matches!(c, '[' | ']' | '(' | ')' | '{' | '}'))
                .collect();
            let Some(axes) = inner.chars().map(axis_of).collect::<Option<Vec<u8>>>() else {
                return false;
            };
            let weight = coeff * &Rational::from_i64(factor);
            let full = |axes: &[u8]| -> Vec<u8> {
                let mut components = axes.to_vec();
                for &(slot, axis) in &q.fixed {
                    components.insert(slot, axis);
                }
                components
            };
            if axes.len() + q.fixed.len() != q.quantity.rank() {
                self.sym_error(
                    DiagCode::E0530,
                    span,
                    format!(
                        "`{text}` has {} index(es); `{}` ({}) takes {}",
                        axes.len(),
                        q.base,
                        q.description,
                        q.quantity.rank() - q.fixed.len()
                    ),
                    "wrong number of indices",
                    "T-Select",
                    "one index per tensor slot".into(),
                );
                return true;
            }
            combination.push((full(&axes), weight.clone()));
            if (indices.starts_with('[') || indices.starts_with('(')) && axes.len() >= 2 {
                let mut swapped = axes.clone();
                let n = swapped.len();
                swapped.swap(n - 2, n - 1);
                let partner = if indices.starts_with('[') {
                    -weight
                } else {
                    weight
                };
                combination.push((full(&swapped), partner));
            }
            subject = Some(q);
        }
        let Some(q) = subject else {
            return false;
        };

        let group = self
            .symmetric_states
            .iter()
            .find(|state| state.name == q.state)
            .and_then(|state| self.spin_groups.iter().find(|g| g.name == state.group))
            .cloned();
        let Some(group) = group else {
            self.sym_error(
                DiagCode::E0530,
                span,
                format!(
                    "`{}` is not taken in a state invariant under a declared spin group",
                    q.base
                ),
                "no symmetry to select with",
                "T-Select",
                "declare `given ρ : equilibrium state invariant under 𝒢` and `… in ρ`".into(),
            );
            return true;
        };
        let forbidden = group.forbids(&q.quantity, &combination);
        let allowed_total = group.independent_components(&q.quantity);
        match (wants_zero, forbidden) {
            (true, false) => self.sym_error(
                DiagCode::E0530,
                span,
                format!("`{}` is not forced to vanish by `{}`", lhs.trim(), group.name),
                "symmetry-allowed component",
                "T-Select",
                format!(
                    "the invariant subspace of {} under the {} elements of {} has dimension {allowed_total} and this component is not orthogonal to it",
                    q.description,
                    group.order(),
                    group.name
                ),
            ),
            (false, true) => self.sym_error(
                DiagCode::E0530,
                span,
                format!("`{}` is claimed allowed, but `{}` forces it to vanish", lhs.trim(), group.name),
                "symmetry-forbidden component",
                "T-Select",
                format!(
                    "the group average of every basis tensor of {} has no weight on this component",
                    q.description
                ),
            ),
            _ => {}
        }
        true
    }
}

/// `2k₀` for a time-reversal-invariant momentum written as a letter or a triple of 0 and
/// ½ (`(½, 0, 0)`, `(1/2, 1/2, 0)`), in reciprocal-lattice coordinates.
fn trim_point(text: &str) -> Option<[i32; 3]> {
    let named = match text {
        "Γ" | "G" | "Gamma" => Some([0, 0, 0]),
        "X" => Some([1, 0, 0]),
        "Y" => Some([0, 1, 0]),
        "Z" => Some([0, 0, 1]),
        "M" => Some([1, 1, 0]),
        "R" => Some([1, 1, 1]),
        _ => None,
    };
    if named.is_some() {
        return named;
    }
    let inner = text.strip_prefix('(')?.strip_suffix(')')?;
    let entries: Vec<&str> = inner.split(',').map(str::trim).collect();
    if entries.len() != 3 {
        return None;
    }
    let mut out = [0; 3];
    for (slot, e) in out.iter_mut().zip(entries) {
        let e = e.replace('−', "-").replace('½', "1/2");
        let (neg, e) = match e.strip_prefix('-') {
            Some(rest) => (true, rest.trim().to_string()),
            None => (false, e),
        };
        let twice = match e.as_str() {
            "0" => 0,
            "1/2" => 1,
            "1" => 2,
            _ => return None,
        };
        *slot = if neg { -twice } else { twice };
    }
    Some(out)
}
