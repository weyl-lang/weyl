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
use weyl_topo::point_group::{Basis, Mat3};
use weyl_types::{LatticeHarmonic, Quantity, RepTy, Slot, TensorTy, check_irrep_claim};

use super::Elaborator;
use super::{IndexedFermion, ModeLabel};
use crate::hir::{
    BandStructure, ClaimDecl, ClaimKind, DomainExpr, Expr, ExprId, HoppingEntry, Item, ItemId,
    KFunction, RealSpaceHamiltonian, ScalarExpr, SiteExpr, add_harmonic, add_hopping,
    part_amplitude,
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

/// The Pauli components `(h₀, h)` of a one-particle matrix, and their images under
/// spin-group elements.
struct PauliForm {
    h0: KFunction,
    h: [KFunction; 3],
}

/// The image of a Pauli form under one element, with the `√3` parts of a hexagonal spin
/// fiber kept apart from the rational ones.
#[derive(Default, PartialEq)]
struct PauliImage {
    h0: KFunction,
    h: [KFunction; 3],
    root: [KFunction; 3],
}

fn k_image(f: &KFunction, action: &Mat3) -> KFunction {
    let mut out = KFunction::new();
    for (key, harmonic) in f {
        add_harmonic(&mut out, key.clone(), harmonic.transform(action));
    }
    out
}

fn k_accumulate(out: &mut KFunction, f: &KFunction, by: &Rational) {
    for (key, harmonic) in f {
        add_harmonic(out, key.clone(), harmonic.scale(by));
    }
}

impl PauliForm {
    /// `g h g⁻¹`: `h₀ ↦ h₀ ∘ g⁻¹` and `h_ν ↦ Σ_μ S_νμ (h_μ ∘ g⁻¹)`, with `S` the spin
    /// matrix of `g` (whose determinant −1 for an antilinear element is the reversal
    /// `𝒯_s` of `σ`) and `g` acting on `k` by
    /// [`weyl_types::SpinGroupElem::harmonic_action`].
    fn image(&self, group: &weyl_types::SpinGroup, g: &weyl_types::SpinGroupElem) -> PauliImage {
        let action = g.harmonic_action();
        let moved: Vec<KFunction> = self.h.iter().map(|f| k_image(f, &action)).collect();
        let spin = group.cartesian_spin(g);
        let mut out = PauliImage {
            h0: k_image(&self.h0, &action),
            ..PauliImage::default()
        };
        for (nu, row) in spin.iter().enumerate() {
            for (mu, (coeff, sqrt3)) in row.iter().enumerate() {
                if !coeff.is_zero() {
                    let target = if *sqrt3 {
                        &mut out.root[nu]
                    } else {
                        &mut out.h[nu]
                    };
                    k_accumulate(target, &moved[mu], coeff);
                }
            }
        }
        out
    }

    fn accumulate(&self, sum: &mut PauliImage, image: &PauliImage) {
        let one = Rational::one();
        k_accumulate(&mut sum.h0, &image.h0, &one);
        for nu in 0..3 {
            k_accumulate(&mut sum.h[nu], &image.h[nu], &one);
            k_accumulate(&mut sum.root[nu], &image.root[nu], &one);
        }
    }
}

impl BandStructure {
    /// Twice the Pauli components of a single band or a Hermitian spin-½ doublet:
    /// `H_↑↑ = h₀ + h_z`, `H_↓↓ = h₀ − h_z`, `H_↑↓ = h_x − i h_y`. More labels carry
    /// orbital or sublattice content whose transformation is not declared.
    fn pauli_form(&self) -> Option<PauliForm> {
        if !self.hermitian() {
            return None;
        }
        match self.labels.len() {
            1 => Some(PauliForm {
                h0: k_add(self.entry(0, 0), self.entry(0, 0), 1),
                h: Default::default(),
            }),
            2 => {
                let up = self.spin.iter().position(|s| *s == Some(1))?;
                let down = self.spin.iter().position(|s| *s == Some(-1))?;
                let (re, im) = (|a, b| self.entry(a, b), |a, b| self.imaginary_entry(a, b));
                Some(PauliForm {
                    h0: k_add(re(up, up), re(down, down), 1),
                    h: [
                        k_add(re(up, down), re(down, up), 1),
                        k_add(im(down, up), im(up, down), -1),
                        k_add(re(up, up), re(down, down), -1),
                    ],
                })
            }
            _ => None,
        }
    }

    /// Whether the dispersion is invariant under every element of `group`; `None` when
    /// that is not decided here. Off-diagonal spin terms (Rashba, Dresselhaus, `σˣ`
    /// exchange) are decided with the rest.
    pub(super) fn invariant_under(&self, group: &weyl_types::SpinGroup) -> Option<bool> {
        let form = self.pauli_form()?;
        let unchanged = PauliImage {
            h0: form.h0.clone(),
            h: form.h.clone(),
            root: Default::default(),
        };
        Some(
            group
                .elements
                .iter()
                .all(|g| form.image(group, g) == unchanged),
        )
    }

    /// Whether `⟨Σ_k c†_k M(k) c_k⟩` vanishes in every state invariant under `group`:
    /// the group average of `M` is zero. An antilinear `g` leaves the expectation of a
    /// Hermitian operator unchanged as well, `⟨g O g⁻¹⟩ = ⟨O⟩* = ⟨O⟩`. `None` when the
    /// operator is not a single band or a spin-½ doublet.
    pub(super) fn averages_to_zero(&self, group: &weyl_types::SpinGroup) -> Option<bool> {
        let form = self.pauli_form()?;
        let mut sum = PauliImage::default();
        for g in &group.elements {
            form.accumulate(&mut sum, &form.image(group, g));
        }
        Some(sum == PauliImage::default())
    }
}

/// An index bound by `Σ` around a quadratic term.
#[derive(Debug, Clone)]
struct Binder {
    name: SmolStr,
    domain: SmolStr,
}

pub(super) enum QuadraticOperator {
    Momentum(BandStructure),
    Real(RealSpaceHamiltonian),
}

impl QuadraticOperator {
    fn new(name: &SmolStr, field: &IndexedFermion, real: bool) -> Self {
        let labels = if field.labels.is_empty() {
            vec![SmolStr::default()]
        } else {
            field.labels.clone()
        };
        let spin = (0..labels.len())
            .map(|a| field.internal.as_ref().and_then(|_| field.spin(a)))
            .collect();
        let size = labels.len() * labels.len();
        if real {
            Self::Real(RealSpaceHamiltonian {
                field: name.clone(),
                labels,
                spin,
                matrix: vec![HoppingEntry::new(); size],
            })
        } else {
            Self::Momentum(BandStructure {
                field: name.clone(),
                labels,
                spin,
                matrix: vec![KFunction::new(); size],
                imaginary: vec![KFunction::new(); size],
            })
        }
    }

    fn add_entry(
        &mut self,
        at: usize,
        delta: Option<[i32; 3]>,
        key: String,
        h: LatticeHarmonic,
        imaginary: bool,
    ) -> Option<()> {
        match (self, delta) {
            (Self::Momentum(bands), None) => {
                let entries = if imaginary {
                    &mut bands.imaginary
                } else {
                    &mut bands.matrix
                };
                add_harmonic(&mut entries[at], key, h);
            }
            (Self::Real(hops), Some(delta)) => {
                for ((mode, _), weight) in h.terms() {
                    if mode != [0; 3] {
                        return None;
                    }
                    add_hopping(
                        &mut hops.matrix[at],
                        delta,
                        &key,
                        part_amplitude(weight, imaginary),
                    );
                }
            }
            _ => return None,
        }
        Some(())
    }
}

/// Resolve an affine site against the lattice's ordered primitive vectors.
fn displacement(site: &str, origin: &str, basis: &[SmolStr]) -> Option<[i32; 3]> {
    let (base, mut tail) = super::affine_site(site);
    if base != origin {
        return None;
    }
    let mut delta = [0i32; 3];
    while !tail.is_empty() {
        let sign = tail.chars().next()?;
        if !matches!(sign, '+' | '-' | '−') {
            return None;
        }
        tail = &tail[sign.len_utf8()..];
        let end = tail.find(['+', '-', '−']).unwrap_or(tail.len());
        let term = &tail[..end];
        let digits = term.bytes().take_while(u8::is_ascii_digit).count();
        let count = if digits == 0 {
            1
        } else {
            term[..digits].parse::<i32>().ok()?
        };
        let vector = &term[digits..];
        let vector = vector.strip_prefix(['*', '·']).unwrap_or(vector);
        let axis = basis.iter().position(|v| v == vector)?;
        delta[axis] = delta[axis].checked_add(if sign == '+' { count } else { -count })?;
        tail = &tail[end..];
    }
    Some(delta)
}

/// A term `[p/q][·] base_indices` (or `baseᶻ`): the factor (`None` if it does not fit
/// i64), the base and the index text; `None` if it has no indices.
fn split_term(text: &str) -> Option<(Option<Rational>, String, String)> {
    let text = text.trim();
    let digits = text
        .char_indices()
        .find(|(_, c)| !c.is_ascii_digit() && *c != '/')
        .map_or(text.len(), |(at, _)| at);
    let literal = &text[..digits];
    let factor = if literal.is_empty() {
        Some(Rational::one())
    } else {
        match literal.split_once('/') {
            Some((p, q)) => p
                .parse::<i64>()
                .ok()
                .zip(q.parse::<i64>().ok())
                .and_then(|(p, q)| Rational::new_i64(p, q).ok()),
            None => literal.parse::<i64>().ok().map(Rational::from_i64),
        }
    };
    let name: String = text[digits..]
        .trim_start_matches(['·', '*'])
        .split_whitespace()
        .collect();
    let (base, indices) = match name.split_once('_') {
        Some((b, i)) => (b.to_string(), i.to_string()),
        None => {
            let (at, _) = name
                .char_indices()
                .rev()
                .take_while(|(_, c)| matches!(c, 'ˣ' | 'ʸ' | 'ᶻ'))
                .last()?;
            (name[..at].to_string(), name[at..].to_string())
        }
    };
    (!base.is_empty()).then_some((factor, base, indices))
}

/// A bracketed run of tensor indices: `(start, len, antisymmetric)`.
type IndexGroup = (usize, usize, bool);

/// Indices such as `xy`, `{z[xy]}` or `(xy)z`: the axes, and each bracketed run —
/// `[…]` antisymmetrizes, `(…)` symmetrizes.
fn parse_indices(indices: &str) -> Option<(Vec<u8>, Vec<IndexGroup>)> {
    let mut axes = Vec::new();
    let mut groups = Vec::new();
    let mut open: Option<(usize, char)> = None;
    for c in indices.chars() {
        match c {
            '{' | '}' => {}
            '[' | '(' => {
                if open.is_some() {
                    return None;
                }
                open = Some((axes.len(), c));
            }
            ']' | ')' => {
                let (start, o) = open.take()?;
                let len = axes.len() - start;
                if (o == '[') != (c == ']') || len < 2 {
                    return None;
                }
                groups.push((start, len, o == '['));
            }
            _ => axes.push(axis_of(c)?),
        }
    }
    open.is_none().then_some((axes, groups))
}

/// All permutations of `0..n` with their parities (`±1`).
fn permutations(n: usize) -> Vec<(Vec<usize>, i64)> {
    if n == 0 {
        return vec![(Vec::new(), 1)];
    }
    let mut out = Vec::new();
    for (perm, parity) in permutations(n - 1) {
        // Insert `n − 1` at position `at`: it passes `n − 1 − at` larger-indexed entries.
        for at in 0..n {
            let mut p = perm.clone();
            p.insert(at, n - 1);
            let sign = if (n - 1 - at).is_multiple_of(2) {
                parity
            } else {
                -parity
            };
            out.push((p, sign));
        }
    }
    out
}

fn axis_of(c: char) -> Option<u8> {
    match c {
        'x' | 'ˣ' => Some(0),
        'y' | 'ʸ' => Some(1),
        'z' | 'ᶻ' => Some(2),
        _ => None,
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

/// A complex coefficient uses the same real lattice harmonics as the band checker.
#[derive(Clone, Default)]
struct ComplexFunction {
    re: KFunction,
    im: KFunction,
}

impl ComplexFunction {
    fn real(re: KFunction) -> Self {
        Self {
            re,
            im: KFunction::new(),
        }
    }

    fn add(&self, other: &Self, sign: i64) -> Self {
        Self {
            re: k_add(&self.re, &other.re, sign),
            im: k_add(&self.im, &other.im, sign),
        }
    }

    fn mul(&self, other: &Self) -> Self {
        Self {
            re: k_add(&k_mul(&self.re, &other.re), &k_mul(&self.im, &other.im), -1),
            im: k_add(&k_mul(&self.re, &other.im), &k_mul(&self.im, &other.re), 1),
        }
    }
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
            .map(|(_, s)| SmolStr::new(s.split([' ', ',']).find(|w| !w.is_empty()).unwrap_or("")))
            .unwrap_or_default();
        let quantity = match super::states::declared_part(desc) {
            Some(part) => quantity.with_part(part),
            None => quantity,
        };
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
        self.indexed_fermions.values().any(|f| f.momentum.as_deref() == Some(name))
            || self.momentum_binders.borrow().iter().any(|b| b == name)
            || self.module.items.iter().any(|(_, item)| {
                matches!(item, Item::Define(d) if d.is_function && d.fn_params.iter().any(|p| p == name))
            })
    }

    /// `k_x` for a momentum variable `k`: the lattice component it names. `k_1 a`, `k_2 a`,
    /// `k_3 a` are `k·a_i` in any basis (`a` the lattice constant); `k_x`, `k_y`, `k_z` are the same components, which
    /// are Cartesian only on a Cartesian lattice (see `cartesian_ky`).
    fn momentum_component(&self, name: &str) -> Option<u8> {
        let compact: String = name
            .chars()
            .filter(|c| *c != '_' && *c != '{' && *c != '}')
            .collect();
        let axis = compact.chars().last()?;
        let base = &compact[..compact.len() - axis.len_utf8()];
        if base.is_empty() || !self.is_momentum_var(base) {
            return None;
        }
        let component = match axis {
            '1' | '₁' => 0,
            '2' | '₂' => 1,
            '3' | '₃' => 2,
            _ => axis_of(axis)?,
        };
        if matches!(axis, 'y' | 'ʸ') {
            self.cartesian_ky.set(true);
        }
        Some(component)
    }

    /// Run `read` and report whether it named a Cartesian `k_y`, directly or through a
    /// band structure read with one; the flag of an enclosing read is kept.
    pub(super) fn reading_ky<'a, R>(&'a self, read: impl FnOnce(&'a Self) -> R) -> (R, bool) {
        let outer = self.cartesian_ky.replace(false);
        let value = read(self);
        let used = self.cartesian_ky.get();
        self.cartesian_ky.set(outer || used);
        (value, used)
    }

    /// The band structure of a defined operator, marking a Cartesian `k_y` read in it.
    fn band_structure(&self, name: &str) -> Option<&BandStructure> {
        let bands = self.module.band_structures.get(name)?;
        if self.cartesian_ky_bands.contains(name) {
            self.cartesian_ky.set(true);
        }
        Some(bands)
    }

    /// The error for a claim decided in the hexagonal basis on a function that names a
    /// Cartesian `k_y`.
    fn hexagonal_ky_error(&mut self, span: Span, target: &str, rule: &'static str) {
        self.sym_error(
            DiagCode::E0520,
            span,
            format!("`{target}` names a Cartesian `k_y`, which is not a lattice coordinate of the hexagonal basis"),
            "ambiguous momentum component",
            rule,
            "harmonics are read in lattice coordinates `k·a_i`; on the hexagonal lattice write `k_1`, `k_2`, `k_3` (`k_1 = k_x a` with x ∥ a₁)".into(),
        );
    }

    /// The one-particle matrix of `Σ_k Σ_ab h_ab(k) c†_{ka} c_{kb}` written as any sum of
    /// such terms, with fixed or summed internal labels.
    fn quadratic_form(&self, root: ExprId, binders: Vec<Binder>) -> Option<BandStructure> {
        match self.quadratic_operator(root, binders)? {
            QuadraticOperator::Momentum(bands) => Some(bands),
            QuadraticOperator::Real(hops) => Some(hops.to_momentum()),
        }
    }

    pub(super) fn defined_quadratic(&self, root: ExprId) -> Option<QuadraticOperator> {
        if let Expr::Ref { name, indices, .. } = &self.module.exprs[root]
            && indices.is_empty()
        {
            if let Some(hops) = self.module.real_space_hoppings.get(name) {
                return Some(QuadraticOperator::Real(hops.clone()));
            }
            if let Some(bands) = self.band_structure(name) {
                return Some(QuadraticOperator::Momentum(bands.clone()));
            }
        }
        self.quadratic_operator(root, Vec::new())
    }

    fn quadratic_operator(&self, root: ExprId, binders: Vec<Binder>) -> Option<QuadraticOperator> {
        let mut acc = None;
        let mut binders = binders;
        self.collect_quadratic(
            root,
            &ComplexFunction::real(k_const(Rational::one())),
            &mut binders,
            &mut acc,
        )?;
        acc
    }

    fn collect_quadratic(
        &self,
        id: ExprId,
        coeff: &ComplexFunction,
        binders: &mut Vec<Binder>,
        acc: &mut Option<QuadraticOperator>,
    ) -> Option<()> {
        let negated = || ComplexFunction::default().add(coeff, -1);
        let is_op = |id: ExprId| self.module.types.get_expr(id).is_some_and(|t| t.ty.is_op());
        match &self.module.exprs[id] {
            Expr::Ref { name, indices, .. } if binders.is_empty() && indices.is_empty() => {
                let body = *self.define_exprs.get(name)?;
                if body >= id {
                    return None;
                }
                self.collect_quadratic(body, coeff, binders, acc)
            }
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
                let c = coeff.mul(&self.quadratic_scalar(s, 0)?);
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
        coeff: &ComplexFunction,
        binders: &mut Vec<Binder>,
        acc: &mut Option<QuadraticOperator>,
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
        let c = coeff.mul(&self.quadratic_coefficient(scalar, 0)?);
        self.collect_quadratic(op, &c, binders, acc)
    }

    fn quadratic_term(
        &self,
        scalar: Option<Result<ExprId, ScalarExpr>>,
        creation: ExprId,
        annihilation: ExprId,
        coeff: &ComplexFunction,
        binders: &[Binder],
        acc: &mut Option<QuadraticOperator>,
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
        let field: &IndexedFermion = self.indexed_fermions.get(&field_c)?;
        if field_a != field_c {
            return None;
        }
        let bound = |v: &str| binders.iter().any(|b| b.name == v);
        let (k_c, label_c) = field.split(&sub_c, bound)?;
        let (k_a, label_a) = field.split(&sub_a, bound)?;
        let (coordinate, _) = super::affine_site(k_c);
        let momentum = binders.iter().find(|b| b.name == coordinate)?;
        let implicit = momentum.domain == momentum.name;
        // A sum over the field's lattice, or over an undeclared binder that is not a
        // momentum, reads the term as a real-space hop.
        let site = field.site.as_ref().filter(|site| {
            super::site_lattice(&momentum.domain) == super::site_lattice(&site.domain)
                || implicit && (site.var == coordinate || !self.is_momentum_var(coordinate))
        });
        let real = site.is_some();
        let delta = match site {
            Some(site) => {
                let hop = |s: &str| displacement(s, coordinate, &site.basis);
                let (first, last) = (hop(k_c)?, hop(k_a)?);
                let mut delta = [0; 3];
                for ((d, l), f) in delta.iter_mut().zip(last).zip(first) {
                    // The reverse hop −δ must be representable too.
                    *d = l.checked_sub(f).filter(|d| *d != i32::MIN)?;
                }
                Some(delta)
            }
            None if k_a == k_c
                && k_c == coordinate
                && (implicit || momentum.domain == field.zone) =>
            {
                None
            }
            None => return None,
        };
        let form = acc.get_or_insert_with(|| QuadraticOperator::new(&field_c, field, real));
        let same_field = match &*form {
            QuadraticOperator::Real(hops) => real && hops.field == field_c,
            QuadraticOperator::Momentum(bands) => !real && bands.field == field_c,
        };
        if !same_field {
            return None;
        }
        self.momentum_binders
            .borrow_mut()
            .push(momentum.name.clone());
        let factor = match scalar {
            None => Some(coeff.clone()),
            Some(Ok(id)) => self.quadratic_coefficient(id, 0).map(|f| coeff.mul(&f)),
            Some(Err(s)) => self.quadratic_scalar(&s, 0).map(|f| coeff.mul(&f)),
        };
        self.momentum_binders.borrow_mut().pop();
        let base = factor?;
        // Every other summed index ranges over the internal labels.
        let internal: Vec<&Binder> = binders.iter().filter(|b| b.name != coordinate).collect();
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
            for (imaginary, part) in [(false, &base.re), (true, &base.im)] {
                for (monomial, h) in part {
                    let mut sign = 1;
                    let mut rest = Vec::new();
                    for name in monomial.split('·').filter(|n| !n.is_empty()) {
                        match value(name) {
                            Some(label) => sign *= field.spin(label)?,
                            None if real
                                && (name == coordinate
                                    || !self.module.symbols.get(name).is_some_and(|s| {
                                        matches!(
                                            s.kind,
                                            weyl_types::Kind::Nat
                                                | weyl_types::Kind::Int
                                                | weyl_types::Kind::Real
                                        )
                                    })) =>
                            {
                                return None;
                            }
                            None => rest.push(name),
                        }
                    }
                    let h = h.scale(&Rational::from_i64(sign));
                    let key = rest.join("·");
                    form.add_entry(a * n + b, delta, key, h, imaginary)?;
                }
            }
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

    /// A summed expectation `Σ_k ⟨c†_k M(k) c_k⟩` of a quadratic operator.
    fn quadratic_expectation(&self, root: ExprId) -> Option<BandStructure> {
        let (binders, op) = self.summed_expectation(root)?;
        self.quadratic_form(op, binders)
    }

    /// Whether a declared quadratic expectation `Σ_k ⟨c†_k M(k) c_k⟩` vanishes in the
    /// state it is taken in: the state is the equilibrium state of a Hamiltonian
    /// invariant under a spin group, and the group average of `M(k)`, form factor and
    /// spin axis included, is zero. A d-wave `Σ_k (cos k_x − cos k_y) ⟨σᶻ_k⟩` is not the
    /// magnetization and is not forced to vanish by what forbids `⟨Sᶻ⟩`.
    /// Undecided when either side names a Cartesian `k_y` and the group acts in the
    /// hexagonal basis.
    pub(super) fn quadratic_expectation_zero(&self, root: ExprId) -> Option<bool> {
        let state = self.expectation_state()?;
        let group = self.spin_groups.iter().find(|g| g.name == state.group)?;
        let (form, form_ky) = self.reading_ky(|this| this.quadratic_expectation(root));
        let form = form?;
        let (hamiltonian, ham_ky) = self.reading_ky(|this| match &state.equilibrium_of {
            Some(h) => this.band_structure(h),
            None => {
                let mut on_field = this
                    .module
                    .band_structures
                    .iter()
                    .filter(|(_, b)| b.field == form.field);
                match (on_field.next(), on_field.next()) {
                    (Some((name, only)), None) => {
                        if this.cartesian_ky_bands.contains(name) {
                            this.cartesian_ky.set(true);
                        }
                        Some(only)
                    }
                    _ => None,
                }
            }
        });
        if (form_ky || ham_ky) && group.space_basis == Basis::Hexagonal {
            return None;
        }
        if !hamiltonian
            .is_some_and(|h| h.field == form.field && h.invariant_under(group) == Some(true))
        {
            return Some(false);
        }
        form.averages_to_zero(group)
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

    fn quadratic_scalar(&self, scalar: &ScalarExpr, depth: u32) -> Option<ComplexFunction> {
        match scalar {
            ScalarExpr::ImagUnit => Some(ComplexFunction {
                re: KFunction::new(),
                im: k_const(Rational::one()),
            }),
            ScalarExpr::Expr(id) => self.quadratic_coefficient(*id, depth + 1),
            ScalarExpr::Var(name) if self.define_exprs.contains_key(name) => {
                self.quadratic_coefficient(self.define_exprs[name], depth + 1)
            }
            ScalarExpr::Neg(s) => {
                Some(ComplexFunction::default().add(&self.quadratic_scalar(s, depth + 1)?, -1))
            }
            _ => self.k_scalar(scalar, depth).map(ComplexFunction::real),
        }
    }

    fn quadratic_coefficient(&self, id: ExprId, depth: u32) -> Option<ComplexFunction> {
        if depth > 64 {
            return None;
        }
        let child = |id| self.quadratic_coefficient(id, depth + 1);
        match &self.module.exprs[id] {
            Expr::ScalarRef(name)
                if name == "i"
                    && self.module.types.get_expr(id).is_some_and(|t| {
                        t.ty == weyl_types::Ty::Scalar(weyl_types::ScalarTy::Complex)
                    }) =>
            {
                self.quadratic_scalar(&ScalarExpr::ImagUnit, depth)
            }
            Expr::ScalarRef(name) if self.define_exprs.contains_key(name) => {
                child(self.define_exprs[name])
            }
            Expr::Neg(a) => Some(ComplexFunction::default().add(&child(*a)?, -1)),
            Expr::Add(a, b) => Some(child(*a)?.add(&child(*b)?, 1)),
            Expr::Sub(a, b) => Some(child(*a)?.add(&child(*b)?, -1)),
            Expr::Mul(a, b) => Some(child(*a)?.mul(&child(*b)?)),
            Expr::Scale(s, a) => Some(self.quadratic_scalar(s, depth)?.mul(&child(*a)?)),
            Expr::Div(a, b) => {
                let Expr::Number(denominator) = self.module.exprs[*b] else {
                    return None;
                };
                let scale = Rational::new_i64(1, denominator).ok()?;
                Some(child(*a)?.mul(&ComplexFunction::real(k_const(scale))))
            }
            _ => self.k_function(id, depth).map(ComplexFunction::real),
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
            || self.is_imaginary_unit(name)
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
                    return self.band_structure(&h)?.band(&label).cloned();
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
        let (function, reads_ky) = self.reading_ky(|this| this.k_function_named(target));
        if reads_ky && group.basis == Basis::Hexagonal {
            self.hexagonal_ky_error(span, target, "T-Sym");
            return true;
        }
        let Some(function) = function else {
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
        let Some(twice) = trim_point(point, pg.basis) else {
            let letters = match pg.basis {
                Basis::Cartesian => {
                    "Γ, X = (½,0,0), Y = (0,½,0), Z = (0,0,½), M = (½,½,0), R = (½,½,½)"
                }
                Basis::Hexagonal => "Γ, M = (½,0,0), A = (0,0,½), L = (½,0,½)",
            };
            return fail(
                self,
                format!("`{point}` is not a time-reversal-invariant momentum"),
                "unknown momentum",
                format!(
                    "a momentum of the {} lattice of {} is {letters}, or a triple of 0 and ½ in reciprocal-lattice coordinates",
                    pg.basis.name(),
                    pg.name
                ),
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
                why.push_str(" (in the frame that brings it to the standard setting)");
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
        let (function, reads_ky) = self.reading_ky(|this| this.k_function_named(target));
        if reads_ky && pg.basis == Basis::Hexagonal {
            self.hexagonal_ky_error(span, target, "T-Sym");
            return true;
        }
        let Some(function) = function else {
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

    /// Each branch `k = k₀ + L s` of a locus `k_a = 0`, `k_a = ± k_b` or the zone-boundary
    /// plane `k_a = π` (`π/a`, `π/c`, `±π`: `k·a_a = π`), as `(Lᵀ, 2k₀)` with `2k₀` in
    /// reciprocal-lattice coordinates; the components belong to a momentum variable.
    fn locus_branches(&self, locus: &str) -> Option<Vec<(Mat3, [i32; 3])>> {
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
            return Some(vec![(branch(None, 0), [0; 3])]);
        }
        // `k_a = π` and `k_a = −π` are the same plane modulo a reciprocal lattice vector;
        // `/a` divides by the lattice constant along `a_a` (lengths are in its units).
        let unsigned = rhs.trim_start_matches(['±', '+', '−', '-']);
        if let Some(per) = unsigned.strip_prefix('π')
            && (per.is_empty()
                || per
                    .strip_prefix('/')
                    .is_some_and(|l| self.is_lattice_length(l)))
        {
            let mut twice = [0; 3];
            twice[a] = 1;
            return Some(vec![(branch(None, 0), twice)]);
        }
        let (signs, component): (&[i8], &str) = if let Some(rest) = rhs.strip_prefix('±') {
            (&[1, -1], rest)
        } else if let Some(rest) = rhs.strip_prefix('−').or_else(|| rhs.strip_prefix('-')) {
            (&[-1], rest)
        } else {
            (&[1], rhs.strip_prefix('+').unwrap_or(&rhs))
        };
        let b = self.momentum_component(component)? as usize;
        (a != b).then(|| {
            signs
                .iter()
                .map(|s| (branch(Some(b), *s), [0; 3]))
                .collect()
        })
    }

    /// Whether `name` stands for a lattice constant in `π/name`: an identifier that is
    /// not a number and, if declared, is a length.
    fn is_lattice_length(&self, name: &str) -> bool {
        name.chars().next().is_some_and(char::is_alphabetic)
            && name.chars().all(char::is_alphanumeric)
            && self
                .module
                .types
                .named_strict
                .get(name)
                .is_none_or(|strict| strict.dim == weyl_types::DimVec::from_arr([0, 1, 0, 0]))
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
                "supported: a momentum component set to 0 or to the zone boundary π (`k_z = π/c`), or equated to ±, + or − another".into(),
            );
            return true;
        };
        let nonzero = function.values().any(|f| {
            branches
                .iter()
                .any(|(lt, twice)| !f.around_trim(*twice).restrict(lt).is_zero())
        });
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
        // `lhs : allowed`, `lhs : forbidden`, or the linear relation `lhs = rhs`, which
        // claims that `lhs − rhs` vanishes.
        let (lhs, rhs, wants_zero) = if let Some((lhs, verdict)) = body.rsplit_once(':') {
            match verdict.trim() {
                "allowed" => (lhs, "", false),
                "forbidden" => (lhs, "", true),
                _ => return false,
            }
        } else if let Some((lhs, rhs)) = body.split_once('=') {
            (lhs, if rhs.trim() == "0" { "" } else { rhs }, true)
        } else {
            return false;
        };

        let target = lhs.trim();
        let shown = if rhs.is_empty() {
            target.to_string()
        } else {
            format!("{target} − ({})", rhs.trim())
        };
        // Any one-body density `Σ_k ⟨c† h c⟩`: only a spin density can be forced to vanish.
        if rhs.is_empty()
            && let Some(id) = self.define_exprs.get(target)
            && self
                .summed_expectation(*id)
                .and_then(|(binders, op)| self.quadratic_form(op, binders))
                .is_some()
        {
            let zero = self
                .module
                .types
                .get_expr(*id)
                .is_some_and(|t| t.ty.is_scalar_zero() && t.err.is_exact());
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

        // Split `lhs − rhs` into signed terms.
        let mut terms: Vec<(Rational, String)> = Vec::new();
        for (side, side_sign) in [(lhs, 1i64), (rhs, -1i64)] {
            let mut sign = side_sign;
            let mut current = String::new();
            let mut depth = 0;
            for c in side.chars() {
                match c {
                    '(' | '[' | '{' => {
                        depth += 1;
                        current.push(c);
                    }
                    ')' | ']' | '}' => {
                        depth -= 1;
                        current.push(c);
                    }
                    '+' | '−' | '-' if depth == 0 => {
                        if !current.trim().is_empty() {
                            terms.push((Rational::from_i64(sign), current.trim().to_string()));
                        }
                        current.clear();
                        sign = if c == '+' { side_sign } else { -side_sign };
                    }
                    _ => current.push(c),
                }
            }
            if !current.trim().is_empty() {
                terms.push((Rational::from_i64(sign), current.trim().to_string()));
            }
        }
        if terms.is_empty() {
            return false;
        }

        // Once a term names a declared tensor, the claim is a selection rule: a term that
        // does not parse is an error, not a reason to leave the claim to other checks.
        let mentions_tensor = terms.iter().any(|(_, text)| {
            split_term(text).is_some_and(|(_, base, _)| {
                self.tensor_quantities
                    .iter()
                    .any(|q| q.base == base.as_str())
            })
        });
        let malformed = |this: &mut Self, why: String| -> bool {
            if mentions_tensor {
                this.sym_error(
                    DiagCode::E0530,
                    span,
                    format!("the selection rule `{}` is not well formed: {why}", body.trim()),
                    "malformed tensor claim",
                    "T-Select",
                    "write a linear combination of components such as `σ_xx − 1/2 σ_yy`, `σ_[xy]` or `σˢ_{z(xy)}`, then `= 0`, `= <combination>`, `: allowed` or `: forbidden`".into(),
                );
            }
            mentions_tensor
        };
        let mut combination: Vec<(Vec<u8>, Rational)> = Vec::new();
        let mut subject: Option<TensorQuantity> = None;
        for (coeff, text) in &terms {
            let Some((factor, base, indices)) = split_term(text) else {
                return malformed(
                    self,
                    format!("`{}` is not `[p/q] base_indices`", text.trim()),
                );
            };
            let Some(factor) = factor else {
                return malformed(
                    self,
                    format!(
                        "the coefficient of `{}` is not a rational `p` or `p/q` within i64",
                        text.trim()
                    ),
                );
            };
            let Some(q) = self
                .tensor_quantities
                .iter()
                .find(|q| q.base == base.as_str())
                .cloned()
            else {
                return malformed(self, format!("`{base}` is not a declared tensor quantity"));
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
            // `[xy]` is the antisymmetric part, `(xy)` the symmetric part, anywhere among
            // the indices (`σ_{z[xy]}`).
            let Some((axes, groups)) = parse_indices(&indices) else {
                return malformed(
                    self,
                    format!(
                        "`{indices}` is not a run of axes x, y, z with `[…]` or `(…)` groups of at least two"
                    ),
                );
            };
            let weight = coeff * &factor;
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
            let mut expanded = vec![(axes, weight)];
            for &(start, len, antisymmetric) in &groups {
                let perms = permutations(len);
                expanded = expanded
                    .iter()
                    .flat_map(|(axes, w)| {
                        perms.iter().map(move |(perm, parity)| {
                            let mut permuted = axes.clone();
                            for (i, &p) in perm.iter().enumerate() {
                                permuted[start + i] = axes[start + p];
                            }
                            let w = if antisymmetric && *parity < 0 {
                                -w.clone()
                            } else {
                                w.clone()
                            };
                            (permuted, w)
                        })
                    })
                    .collect();
            }
            combination.extend(expanded.iter().map(|(axes, w)| (full(axes), w.clone())));
            subject = Some(q);
        }
        let Some(q) = subject else {
            return false;
        };

        let group = self
            .symmetric_states
            .iter()
            .find(|state| state.name == q.state)
            .and_then(|state| self.spin_groups.iter().find(|g| g.name == state.group));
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
        if !group.decides(&q.quantity) {
            self.sym_error(
                DiagCode::E0530,
                span,
                format!(
                    "whether `{}` vanishes under the continuous spin rotations of `{}` is not decided",
                    shown,
                    group.name
                ),
                "undecided selection rule",
                "T-Select",
                format!(
                    "{} has too many spin indices for the finite rotation that stands for the continuous group",
                    q.description
                ),
            );
            return true;
        }
        let forbidden = group.forbids(&q.quantity, &combination);
        let allowed_total = group.independent_components(&q.quantity);
        let group_order = group.order();
        let group_name = group.name.clone();
        match (wants_zero, forbidden) {
            (true, false) => self.sym_error(
                DiagCode::E0530,
                span,
                format!("`{}` is not forced to vanish by `{}`", shown, group_name),
                "symmetry-allowed component",
                "T-Select",
                format!(
                    "the invariant subspace of {} under the {} elements of {} has dimension {allowed_total} and this component is not orthogonal to it",
                    q.description,
                    group_order,
                    group_name
                ),
            ),
            (false, true) => self.sym_error(
                DiagCode::E0530,
                span,
                format!("`{}` is claimed allowed, but `{}` forces it to vanish", shown, group_name),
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

/// `2k₀` for a time-reversal-invariant momentum written as a letter of the lattice's
/// Brillouin zone or a triple of 0 and ½ (`(½, 0, 0)`, `(1/2, 1/2, 0)`), in
/// reciprocal-lattice coordinates.
fn trim_point(text: &str, basis: Basis) -> Option<[i32; 3]> {
    let named = match (text, basis) {
        ("Γ" | "G" | "Gamma", _) => Some([0, 0, 0]),
        ("X", Basis::Cartesian) | ("M", Basis::Hexagonal) => Some([1, 0, 0]),
        ("Y", Basis::Cartesian) => Some([0, 1, 0]),
        ("Z", Basis::Cartesian) | ("A", Basis::Hexagonal) => Some([0, 0, 1]),
        ("M", Basis::Cartesian) => Some([1, 1, 0]),
        ("R", Basis::Cartesian) => Some([1, 1, 1]),
        ("L", Basis::Hexagonal) => Some([1, 0, 1]),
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
