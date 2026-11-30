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

use std::collections::BTreeMap;
use std::sync::Arc;

use smol_str::SmolStr;
use weyl_num::Rational;
use weyl_syntax::{DiagCode, Diagnostic, Span, SyntaxNode};
use weyl_topo::PointGroup;
use weyl_topo::point_group::Mat3;
use weyl_types::{LatticeHarmonic, Quantity, RepTy, Slot, TensorTy, check_irrep_claim};

use super::Elaborator;
use crate::hir::{ClaimDecl, ClaimKind, Expr, ExprId, Item, ItemId, ScalarExpr, SiteExpr};

/// A declared expectation value or response tensor.
#[derive(Debug, Clone)]
pub(super) struct TensorQuantity {
    pub base: SmolStr,
    pub quantity: Quantity,
    /// Indices fixed by the declaration (the `z` of a `z-spin conductivity`).
    pub fixed: Vec<u8>,
    pub state: SmolStr,
    pub description: String,
}

/// A function of `k` as `Σ (parameter monomial) · harmonic`.
type KFunction = BTreeMap<String, LatticeHarmonic>;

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
    for (key, f) in b {
        let f = f.scale(&Rational::from_i64(sign));
        let sum = match out.get(key) {
            Some(prev) => prev.add(&f),
            None => f,
        };
        if sum.is_zero() {
            out.remove(key);
        } else {
            out.insert(key.clone(), sum);
        }
    }
    out
}

fn k_mul(a: &KFunction, b: &KFunction) -> KFunction {
    let mut out = KFunction::new();
    for (ka, fa) in a {
        for (kb, fb) in b {
            let mut names: Vec<&str> = ka.split('·').chain(kb.split('·')).filter(|s| !s.is_empty()).collect();
            names.sort_unstable();
            let single: KFunction = [(names.join("·"), fa.mul(fb))].into_iter().collect();
            out = k_add(&out, &single, 1);
        }
    }
    out
}

fn k_const(value: Rational) -> KFunction {
    if value.is_zero() {
        return KFunction::new();
    }
    [(String::new(), LatticeHarmonic::constant(value))].into_iter().collect()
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
        let Some(name) = names.first() else {
            return false;
        };
        if lower.contains("equilibrium state") || lower.contains("state invariant") {
            let Some(group) = desc.split("under").nth(1).and_then(|g| g.split_whitespace().next())
            else {
                return false;
            };
            self.symmetric_states.push((name.clone(), SmolStr::new(group)));
            return true;
        }
        let has = |word: &str| lower.contains(word);
        let (quantity, fixed) = if has("conductivity") && has("spin") {
            let axis = ['x', 'y', 'z']
                .into_iter()
                .find(|c| lower.contains(&format!("{c}-spin")))
                .and_then(axis_of);
            (Quantity::spin_conductivity(), axis.into_iter().collect())
        } else if has("conductivity") {
            (Quantity::conductivity(), Vec::new())
        } else if has("magnetization") || has("spin density") || has("spin polarization") {
            (Quantity::Expectation(TensorTy::spin()), Vec::new())
        } else if has("electric polarization") {
            (Quantity::Expectation(TensorTy::new([Slot::Polar])), Vec::new())
        } else if has("orbital moment") {
            (Quantity::Expectation(TensorTy::new([Slot::Axial])), Vec::new())
        } else {
            return false;
        };
        let state = desc
            .rsplit_once(" in ")
            .map(|(_, s)| SmolStr::new(s.split_whitespace().next().unwrap_or("")))
            .unwrap_or_default();
        self.tensor_quantities.push(TensorQuantity {
            base: SmolStr::new(name.split('_').next().unwrap_or(name)),
            quantity,
            fixed,
            state,
            description: desc.trim().to_string(),
        });
        true
    }

    fn k_linear(&self, id: ExprId) -> Option<Linear> {
        let named = |name: &str| -> Option<Linear> {
            let compact: String = name.chars().filter(|c| *c != '_' && *c != '{' && *c != '}').collect();
            let mut chars = compact.chars();
            if chars.next() == Some('k')
                && let (Some(axis), None) = (chars.next().and_then(axis_of), chars.next())
            {
                let mut v = [0; 3];
                v[axis as usize] = 1;
                return Some(Linear::Vector(v));
            }
            // A lattice constant: lengths are measured in units of it.
            // (Declared inside the lattice description, it has no entry of its own.)
            match self.module.types.named_strict.get(name) {
                Some(strict) => (strict.dim == [0, 1, 0, 0]).then_some(Linear::Int(1)),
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
            Expr::Gen { generator, site, .. } => match site {
                SiteExpr::Var(i) | SiteExpr::Raw(i) => named(&format!("{generator}_{i}")),
                SiteExpr::Indexed { .. } => None,
            },
            Expr::Neg(inner) => Some(match self.k_linear(*inner)? {
                Linear::Int(n) => Linear::Int(-n),
                Linear::Vector(v) => Linear::Vector(v.map(|x| -x)),
            }),
            Expr::Add(a, b) | Expr::Sub(a, b) => {
                let sign = if matches!(self.module.exprs[id], Expr::Add(..)) { 1 } else { -1 };
                match (self.k_linear(*a)?, self.k_linear(*b)?) {
                    (Linear::Vector(x), Linear::Vector(y)) => {
                        Some(Linear::Vector([x[0] + sign * y[0], x[1] + sign * y[1], x[2] + sign * y[2]]))
                    }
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
            ScalarExpr::Var(name) => Some(self.k_param(name)),
            ScalarExpr::Neg(inner) => Some(k_add(&KFunction::new(), &self.k_scalar(inner, depth)?, -1)),
            ScalarExpr::Expr(id) => self.k_function(*id, depth + 1),
            ScalarExpr::ImagUnit => None,
        }
    }

    fn k_param(&self, name: &str) -> KFunction {
        // The bound variable of `f(k)` written after a function name is not a factor.
        if name == "k" || self.units.declared_units.iter().any(|u| u == name) {
            return k_const(Rational::one());
        }
        [(name.to_string(), LatticeHarmonic::constant(Rational::one()))].into_iter().collect()
    }

    /// The expression as a trigonometric polynomial in `k` with symbolic coefficients.
    fn k_function(&self, id: ExprId, depth: u32) -> Option<KFunction> {
        if depth > 64 {
            return None;
        }
        let d = depth + 1;
        // A trigonometric function without an argument the reader understands.
        if self.bare_trig(id).is_some() {
            return None;
        }
        Some(match &self.module.exprs[id] {
            Expr::Number(n) => k_const(Rational::from_i64(*n)),
            Expr::ScalarRef(name) => match self.define_exprs.get(name) {
                Some(body) if *body != id => self.k_function(*body, d)?,
                _ => self.k_param(name),
            },
            Expr::Ref { name, indices, .. } if indices.is_empty() => {
                match self.define_exprs.get(name) {
                    Some(body) if *body != id => self.k_function(*body, d)?,
                    _ => self.k_param(name),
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
            Expr::Call { callee, .. } => {
                let body = *self.define_exprs.get(callee)?;
                self.k_function(body, d)?
            }
            Expr::Neg(inner) => k_add(&KFunction::new(), &self.k_function(*inner, d)?, -1),
            Expr::Add(a, b) => k_add(&self.k_function(*a, d)?, &self.k_function(*b, d)?, 1),
            Expr::Sub(a, b) => k_add(&self.k_function(*a, d)?, &self.k_function(*b, d)?, -1),
            // In a juxtaposed product `t sin(k_x a)` reads as `(t · sin) · (k_x a)`.
            Expr::Mul(a, b) => {
                let trig = |f: &str, arg: ExprId| -> Option<KFunction> {
                    let Linear::Vector(n) = self.k_linear(arg)? else {
                        return None;
                    };
                    let one = Rational::one();
                    let h = if f == "cos" {
                        LatticeHarmonic::cos(n, one)
                    } else {
                        LatticeHarmonic::sin(n, one)
                    };
                    Some([(String::new(), h)].into_iter().collect())
                };
                if let Some(f) = self.bare_trig(*a) {
                    trig(f, *b)?
                } else if let Expr::Mul(x, f) = &self.module.exprs[*a]
                    && let Some(f) = self.bare_trig(*f)
                {
                    k_mul(&self.k_function(*x, d)?, &trig(f, *b)?)
                } else if let Expr::Scale(s, f) = &self.module.exprs[*a]
                    && let Some(f) = self.bare_trig(*f)
                {
                    k_mul(&self.k_scalar(s, d)?, &trig(f, *b)?)
                } else {
                    k_mul(&self.k_function(*a, d)?, &self.k_function(*b, d)?)
                }
            }
            Expr::Scale(s, inner) => k_mul(&self.k_scalar(s, d)?, &self.k_function(*inner, d)?),
            Expr::Pow { base, exp } if (0..=8).contains(exp) => {
                let f = self.k_function(*base, d)?;
                (0..*exp).fold(k_const(Rational::one()), |acc, _| k_mul(&acc, &f))
            }
            _ => return None,
        })
    }

    fn bare_trig(&self, id: ExprId) -> Option<&'static str> {
        let name = match &self.module.exprs[id] {
            Expr::ScalarRef(name) => name.as_str(),
            Expr::Ref { name, indices, .. } if indices.is_empty() => name.as_str(),
            _ => return None,
        };
        match name {
            "cos" => Some("cos"),
            "sin" => Some("sin"),
            _ => None,
        }
    }

    fn k_function_named(&self, name: &str) -> Option<KFunction> {
        let base = name.split('(').next().unwrap_or(name).trim();
        self.k_function(*self.define_exprs.get(base)?, 0)
    }

    /// Intercept the symmetry claims; `true` if the statement was one and is settled.
    pub(super) fn try_symmetry_claim(&mut self, stmt: &SyntaxNode, item_id: ItemId) -> bool {
        let span = stmt.span(self.file);
        let raw = stmt.trimmed_text();
        let body = raw.trim().strip_prefix("claim").unwrap_or(&raw).trim().to_string();
        let handled = self.irrep_claim(&body, span)
            || self.node_claim(&body, span)
            || self.tensor_claim(&body, span);
        if handled {
            self.module.items[item_id] = Item::Claim(ClaimDecl {
                clauses: vec![ClaimKind::Raw(body)],
            });
        }
        handled
    }

    fn sym_error(&mut self, code: DiagCode, span: Span, message: String, label: &str, rule: &str, why: String) {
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
                format!("`{label}` is not an irreducible representation of {}", group.name),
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
        for part in function.values() {
            match part.irrep_content(&group) {
                Some(computed) => {
                    if let Err(d) = check_irrep_claim(target, &computed, &claimed, span) {
                        self.diagnostics.push(d);
                        return true;
                    }
                }
                None => {
                    self.sym_error(
                        DiagCode::E0520,
                        span,
                        format!("`{target}` has a component in a complex irrep of {}", group.name),
                        "complex irrep",
                        "T-Sym",
                        "real projections exist only for irreps with rational characters".into(),
                    );
                    return true;
                }
            }
        }
        true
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
        let compact: String = locus.chars().filter(|c| !c.is_whitespace() && *c != '_').collect();
        // Lᵀ for each branch of the locus k = L s.
        let diag: Mat3 = [[1, 1, 0], [0, 0, 0], [0, 0, 1]];
        let anti: Mat3 = [[1, -1, 0], [0, 0, 0], [0, 0, 1]];
        let branches: Vec<Mat3> = match compact.as_str() {
            "kx=±ky" | "ky=±kx" => vec![diag, anti],
            "kx=ky" | "ky=kx" => vec![diag],
            "kx=−ky" | "kx=-ky" | "ky=−kx" | "ky=-kx" => vec![anti],
            "kx=0" => vec![[[0, 0, 0], [0, 1, 0], [0, 0, 1]]],
            "ky=0" => vec![[[1, 0, 0], [0, 0, 0], [0, 0, 1]]],
            "kz=0" => vec![[[1, 0, 0], [0, 1, 0], [0, 0, 0]]],
            _ => {
                self.sym_error(
                    DiagCode::E0530,
                    span,
                    format!("the locus `{}` is not one the checker can restrict to", locus.trim()),
                    "unsupported locus",
                    "T-Select",
                    "supported: k_x = ± k_y, k_x = k_y, k_x = − k_y, k_x = 0, k_y = 0, k_z = 0".into(),
                );
                return true;
            }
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
                    let cut = name.char_indices().rev().take_while(|(_, c)| matches!(c, 'ˣ' | 'ʸ' | 'ᶻ')).last();
                    match cut {
                        Some((at, _)) => (name[..at].to_string(), name[at..].to_string()),
                        None => return false,
                    }
                }
            };
            let Some(q) = self.tensor_quantities.iter().find(|q| q.base == base.as_str()).cloned() else {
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
            let inner: String = indices.chars().filter(|c| !matches!(c, '[' | ']' | '(' | ')' | '{' | '}')).collect();
            let Some(axes) = inner.chars().map(axis_of).collect::<Option<Vec<u8>>>() else {
                return false;
            };
            let weight = coeff * &Rational::from_i64(factor);
            let full = |axes: &[u8]| -> Vec<u8> { q.fixed.iter().chain(axes).copied().collect() };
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
                let partner = if indices.starts_with('[') { -weight } else { weight };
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
            .find(|(state, _)| *state == q.state)
            .and_then(|(_, group)| self.spin_groups.iter().find(|g| g.name == *group))
            .cloned();
        let Some(group) = group else {
            self.sym_error(
                DiagCode::E0530,
                span,
                format!("`{}` is not taken in a state invariant under a declared spin group", q.base),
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
