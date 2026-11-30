//! Strict physical indices and `require` gates: natural units,
//! dimensions, 𝒯/𝒫 parities, polar/axial character, symmetry invariance, `T-Select` and
//! the static halves of `require … known to O(…)` / `require uncertainty of … < …`.

use smol_str::SmolStr;
use weyl_syntax::{DiagCode, Diagnostic, Span, SyntaxNode};
use weyl_types::{
    Parity, StrictIndices, SymmetrySpec, Ty, VectorKind, check_require_epistemic,
    check_require_trunc, check_strict_add, check_symmetry_invariance, check_transcendental_arg,
    synth_select_expectation,
};

use super::Elaborator;
use crate::hir::{Expr, ExprId, GivenIdentity, Item, ItemId, RequireDecl, RequireKind};

/// Functions whose argument must be a dimensionless scalar.
pub(super) const TRANSCENDENTALS: [&str; 7] = ["cos", "sin", "tan", "exp", "log", "cosh", "sinh"];

/// Parse the physical identity written in a `given` type description, e.g.
/// `energy`, `polar vector, 𝒯-even, 𝒫-odd`, `axial vector`. `None` if it names none.
pub(super) fn parse_physical_identity(desc: &str) -> Option<StrictIndices> {
    let lower = desc.to_lowercase();
    let has_word = |w: &str| {
        lower
            .split(|c: char| !(c.is_alphanumeric() || c == '-' || c == '_'))
            .any(|tok| tok == w)
    };
    let mut found = false;
    let mut dim = [0i8; 4];
    // `[energy, length, time, charge]` exponents.
    for (word, d) in [
        ("energy", [1, 0, 0, 0]),
        ("length", [0, 1, 0, 0]),
        ("time", [0, 0, 1, 0]),
        ("charge", [0, 0, 0, 1]),
        ("frequency", [0, 0, -1, 0]),
        ("velocity", [0, 1, -1, 0]),
        ("action", [1, 0, 1, 0]),
        ("momentum", [1, -1, 1, 0]),
        ("wavevector", [0, -1, 0, 0]),
        ("dimensionless", [0, 0, 0, 0]),
    ] {
        if has_word(word) {
            dim = d;
            found = true;
            break;
        }
    }
    let vector_kind = if lower.contains("polar vector") {
        found = true;
        VectorKind::Polar
    } else if lower.contains("axial vector") {
        found = true;
        VectorKind::Axial
    } else if lower.contains("pseudoscalar") {
        found = true;
        VectorKind::PseudoScalar
    } else {
        VectorKind::Scalar
    };
    let parity = |symbols: [&str; 2]| {
        for s in symbols {
            if lower.contains(&format!("{s}-odd")) {
                return Some(Parity::Odd);
            }
            if lower.contains(&format!("{s}-even")) {
                return Some(Parity::Even);
            }
        }
        None
    };
    let mut t_parity = parity(["𝒯", "t"]);
    let mut p_parity = parity(["𝒫", "p"]);
    // A spin is an axial vector, odd under time reversal and even under inversion.
    if lower.contains("spin-½") || lower.contains("spin-1/2") {
        found = true;
        t_parity = t_parity.or(Some(Parity::Odd));
        p_parity = p_parity.or(Some(Parity::Even));
    }
    found |= t_parity.is_some() || p_parity.is_some();
    if !found {
        return None;
    }
    let vector_kind = if (lower.contains("spin-½") || lower.contains("spin-1/2"))
        && vector_kind == VectorKind::Scalar
    {
        VectorKind::Axial
    } else {
        vector_kind
    };
    Some(StrictIndices {
        dim,
        vector_kind,
        t_parity,
        p_parity,
    })
}

/// Parse `symmetry group with inversion, time reversal`.
pub(super) fn parse_symmetry(name: &SmolStr, desc: &str) -> Option<SymmetrySpec> {
    let lower = desc.to_lowercase();
    if !lower.contains("symmetry") {
        return None;
    }
    let has_inversion = lower.contains("inversion") || lower.contains("parity");
    let has_time_reversal = lower.contains("time reversal") || lower.contains("time-reversal");
    let mut generators = Vec::new();
    if has_inversion {
        generators.push(SmolStr::new("𝒫"));
    }
    if has_time_reversal {
        generators.push(SmolStr::new("𝒯"));
    }
    Some(SymmetrySpec {
        name: name.clone(),
        has_inversion,
        has_time_reversal,
        generators,
    })
}

/// The coarse view of a spin group: what the 𝒫/𝒯 rules of `StrictIndices` may assume.
/// Inversion counts if `[E ‖ 𝒫]` is an element, time reversal only if the physical
/// `[𝒯_s ‖ 𝒯_r]` is; an effective antiunitary symmetry such as `[𝒯_s C₂⊥ ‖ 𝒯_r]` does not
/// make 𝒯-odd quantities vanish and is deliberately not reported as time reversal.
pub(super) fn spin_group_pullback(group: &weyl_types::SpinGroup) -> SymmetrySpec {
    use weyl_topo::point_group::{IDENTITY, INVERSION};
    let has_inversion = group.contains(&weyl_types::SpinGroupElem::new(IDENTITY, INVERSION, false));
    let has_time_reversal = group.has_time_reversal();
    let mut generators = Vec::new();
    if has_inversion {
        generators.push(SmolStr::new("𝒫"));
    }
    if has_time_reversal {
        generators.push(SmolStr::new("𝒯"));
    }
    SymmetrySpec {
        name: group.name.clone(),
        has_inversion,
        has_time_reversal,
        generators,
    }
}

/// Indices of a plain number: dimensionless, scalar, even under 𝒯 and 𝒫.
fn plain() -> StrictIndices {
    StrictIndices::scalar_even([0, 0, 0, 0])
}

fn combine_parity(a: Option<Parity>, b: Option<Parity>) -> Option<Parity> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.combine(y)),
        _ => None,
    }
}

/// `T-Idx-Mul`: dimensions add, parities multiply, O(3) characters multiply.
pub(super) fn strict_mul(a: &StrictIndices, b: &StrictIndices) -> StrictIndices {
    let mut dim = [0i8; 4];
    for (i, d) in dim.iter_mut().enumerate() {
        *d = a.dim[i].saturating_add(b.dim[i]);
    }
    StrictIndices {
        dim,
        vector_kind: a.vector_kind.mul(b.vector_kind),
        t_parity: combine_parity(a.t_parity, b.t_parity),
        p_parity: combine_parity(a.p_parity, b.p_parity),
    }
}

fn strict_inv(a: &StrictIndices) -> StrictIndices {
    StrictIndices {
        dim: a.dim.map(i8::saturating_neg),
        ..*a
    }
}

fn strict_pow(a: &StrictIndices, exp: i32) -> StrictIndices {
    let even = exp % 2 == 0;
    StrictIndices {
        dim: a.dim.map(|d| (i32::from(d) * exp).clamp(-127, 127) as i8),
        vector_kind: if even {
            VectorKind::Scalar
        } else {
            a.vector_kind
        },
        t_parity: a.t_parity.map(|p| if even { Parity::Even } else { p }),
        p_parity: a.p_parity.map(|p| if even { Parity::Even } else { p }),
    }
}

impl Elaborator {
    /// `units ℏ = k_B = 1`: every name set to one joins the natural-unit quotient.
    pub(super) fn collect_units(&mut self, raw: &str) {
        let body = raw.trim().strip_prefix("units").unwrap_or(raw);
        for part in body.split(',') {
            let pieces: Vec<&str> = part.split('=').map(str::trim).collect();
            let Some((value, names)) = pieces.split_last() else {
                continue;
            };
            if *value != "1" {
                continue;
            }
            for name in names {
                self.units.add_unit_one(name);
            }
        }
    }

    /// Record declared physical identities and symmetry groups (pass 1).
    pub(super) fn collect_physical_givens(&mut self) {
        let givens: Vec<_> = self
            .module
            .items
            .iter()
            .filter_map(|(_, item)| match item {
                Item::Given(decl) => Some(decl.clone()),
                _ => None,
            })
            .collect();
        for decl in givens {
            match &decl.identity {
                GivenIdentity::Physical { strict, .. } => {
                    for name in &decl.names {
                        self.module.types.named_strict.insert(name.clone(), *strict);
                    }
                }
                GivenIdentity::QubitField {
                    identity: Some(strict),
                    ..
                } => {
                    for name in &decl.names {
                        self.module.types.named_strict.insert(name.clone(), *strict);
                    }
                }
                GivenIdentity::Symmetry(spec) => {
                    self.symmetries.push(spec.clone());
                }
                _ => {}
            }
        }
        // `units U = 1` for a declared quantity `U` puts its dimension in the quotient:
        // with `U : energy`, energies become pure numbers.
        for name in self.units.declared_units.clone() {
            if let Some(strict) = self.module.types.named_strict.get(&name)
                && strict.dim != [0; 4]
            {
                self.units.add_relation(strict.dim.map(i64::from));
            }
        }
    }

    /// Strict indices of an expression, computed on demand and memoized. Violations of
    /// `T-Idx-Add` and of the transcendental-argument rule are reported once, here.
    pub(super) fn strict_of(&mut self, id: ExprId) -> StrictIndices {
        if let Some(s) = self.module.types.strict.get(&id) {
            return *s;
        }
        // Operators carry their indices in the operator type.
        if let Some(op) = super::get_op_ty(&self.module, id) {
            self.module.types.strict.insert(id, op.reps.spacetime);
            return op.reps.spacetime;
        }
        let span = self
            .module
            .spans
            .exprs
            .get(&id)
            .copied()
            .unwrap_or(Span::dummy());
        let expr = self.module.exprs[id].clone();
        let out = match expr {
            Expr::ScalarRef(name) | Expr::Ref { name, .. } => self
                .module
                .types
                .named_strict
                .get(&name)
                .copied()
                .unwrap_or_else(plain),
            Expr::Neg(inner) | Expr::Adjoint(inner) => self.strict_of(inner),
            Expr::Add(a, b) | Expr::Sub(a, b) => {
                let (sa, sb) = (self.strict_of(a), self.strict_of(b));
                match check_strict_add(&self.units, &sa, &sb, span) {
                    Ok(s) => s,
                    Err(d) => {
                        self.diagnostics.push(d);
                        sa
                    }
                }
            }
            Expr::Mul(a, b) => {
                let (sa, sb) = (self.strict_of(a), self.strict_of(b));
                strict_mul(&sa, &sb)
            }
            Expr::Div(a, b) => {
                let (sa, sb) = (self.strict_of(a), self.strict_of(b));
                strict_mul(&sa, &strict_inv(&sb))
            }
            Expr::Pow { base, exp } => {
                let sb = self.strict_of(base);
                strict_pow(&sb, exp)
            }
            Expr::Call { callee, args } if TRANSCENDENTALS.contains(&callee.as_str()) => {
                for arg in args {
                    let arg_strict = self.strict_of(arg);
                    let arg_ty = self
                        .module
                        .types
                        .get_expr(arg)
                        .map(|t| t.ty.clone())
                        .unwrap_or(Ty::Scalar(weyl_types::ScalarTy::Real));
                    if let Err(d) =
                        check_transcendental_arg(&self.units, &callee, &arg_ty, &arg_strict, span)
                    {
                        self.diagnostics.push(d);
                    }
                }
                plain()
            }
            Expr::Call { callee, .. } => self
                .module
                .types
                .named_strict
                .get(&callee)
                .copied()
                .unwrap_or_else(plain),
            _ => plain(),
        };
        self.module.types.strict.insert(id, out);
        out
    }

    /// `claim H : invariant under 𝒢`: every additive term must be invariant (`E0520`). A
    /// symmetry that passes becomes available to `T-Select`.
    pub(super) fn check_invariance(&mut self, target: &str, sym_name: &str, span: Span) {
        let Some(sym) = self.symmetries.iter().find(|s| s.name == sym_name).cloned() else {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0101,
                    format!("`{sym_name}` is not a declared symmetry group"),
                )
                .with_primary_label(span, "unknown symmetry group")
                .with_help(
                    "declare it, e.g. `given 𝒢 : symmetry group with inversion, time reversal`",
                ),
            );
            return;
        };
        let Some(&root) = self.define_exprs.get(target) else {
            return;
        };
        // With an explicit action on a finite cluster the claim is decided exactly.
        if let Some(holds) = self
            .exact_spin_invariance(root, sym_name, span)
            .or_else(|| self.exact_invariance(root, sym_name, span))
        {
            if holds {
                self.verified_symmetries.push(sym);
            }
            return;
        }
        let mut summands = Vec::new();
        self.additive_summands(root, 0, &mut summands);
        let mut ok = true;
        for id in summands {
            let strict = self.strict_of(id);
            let label = self.short_term_label(self.summand_core(id));
            if let Err(d) = check_symmetry_invariance(&label, &strict, true, &sym, span) {
                self.diagnostics.push(d);
                ok = false;
            }
        }
        if ok {
            self.verified_symmetries.push(sym);
        }
    }

    fn additive_summands(&self, id: ExprId, depth: u32, out: &mut Vec<ExprId>) {
        if depth > 64 {
            return;
        }
        match &self.module.exprs[id] {
            Expr::Add(a, b) | Expr::Sub(a, b) => {
                self.additive_summands(*a, depth + 1, out);
                self.additive_summands(*b, depth + 1, out);
            }
            Expr::Neg(inner) => self.additive_summands(*inner, depth + 1, out),
            Expr::Ref { name, .. }
                if self.define_exprs.get(name).is_some_and(|&b| {
                    b != id
                        && matches!(
                            self.module.exprs[b],
                            Expr::Add(..) | Expr::Sub(..) | Expr::Neg(..) | Expr::Scale(..)
                        )
                }) =>
            {
                self.additive_summands(self.define_exprs[name], depth + 1, out);
            }
            _ => out.push(id),
        }
    }

    /// The operator inside `coeff · Σ body`, for naming a summand.
    fn summand_core(&self, id: ExprId) -> ExprId {
        match &self.module.exprs[id] {
            Expr::Scale(_, inner) => self.summand_core(*inner),
            Expr::Sum { body, .. } => self.summand_core(*body),
            _ => id,
        }
    }

    /// `T-Select` for an expectation value in a state invariant under a verified symmetry.
    pub(super) fn expectation_is_forbidden(&mut self, op: ExprId) -> bool {
        let strict = self.strict_of(op);
        // Superselection forbids the expectation when the operator is fermion-odd or no
        // branch or fusion channel of its charge contains the vacuum.
        let charge_trivial = super::get_op_ty(&self.module, op)
            .is_none_or(|o| o.reps.superselection_allows(&self.topo));
        self.verified_symmetries
            .iter()
            .any(|sym| synth_select_expectation(&strict, charge_trivial, true, sym))
    }

    /// `require Δ known to O(x¹¹)` and `require uncertainty of x_c < 10⁻³ [otherwise …]`.
    pub(super) fn elaborate_require(&mut self, stmt: &SyntaxNode, item_id: ItemId) {
        let span = stmt.span(self.file);
        let raw = stmt.trimmed_text();
        let body = raw.trim().strip_prefix("require").unwrap_or(&raw).trim();

        let kind = if let Some((target, spec)) = body.split_once("known to") {
            let target = SmolStr::new(target.split_whitespace().collect::<String>());
            let trunc = super::parse_expand_spec_trunc(spec);
            match self.module.types.named_types.get(&target).cloned() {
                Some(typed) => {
                    if let Err(d) = check_require_trunc(&target, &typed.err, &trunc, span) {
                        self.diagnostics.push(d);
                    }
                }
                None => self.unknown_require_target(&target, span),
            }
            RequireKind::Known { target, trunc }
        } else if let Some(rest) = body.strip_prefix("uncertainty of") {
            let (cond, otherwise) = match rest.split_once("otherwise") {
                Some((c, o)) => (c, Some(o.trim().to_string())),
                None => (rest, None),
            };
            let (target, threshold) = cond.split_once('<').unwrap_or((cond, ""));
            let target = SmolStr::new(target.split_whitespace().collect::<String>());
            match self.module.types.named_types.get(&target).cloned() {
                Some(typed) => {
                    if let Err(d) = check_require_epistemic(&target, &typed.err, span) {
                        self.diagnostics.push(d);
                    }
                }
                None => self.unknown_require_target(&target, span),
            }
            RequireKind::Uncertainty {
                target,
                threshold: threshold.trim().to_string(),
                otherwise,
            }
        } else {
            RequireKind::Raw
        };
        self.module.items[item_id] = Item::Require(RequireDecl { raw, kind });
    }

    fn unknown_require_target(&mut self, target: &str, span: Span) {
        self.diagnostics.push(
            Diagnostic::error(
                DiagCode::E0101,
                format!("`require` refers to `{target}`, which is not defined before it"),
            )
            .with_primary_label(span, "unknown quantity"),
        );
    }
}
