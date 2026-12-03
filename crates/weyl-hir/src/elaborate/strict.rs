//! Strict physical indices and `require` gates: natural units,
//! dimensions, 𝒯/𝒫 parities, polar/axial character, symmetry invariance, `T-Select` and
//! the static halves of `require … known to O(…)` / `require uncertainty of … < …`.

use smol_str::SmolStr;
use weyl_syntax::{DiagCode, Diagnostic, Span, SyntaxNode};
use weyl_types::{
    IndexKind, IndexRegistry, IndexVal, Parity, StrictIndices, SymmetrySpec, Ty, VectorKind,
    check_require_epistemic, check_require_trunc, check_strict_add, check_symmetry_invariance,
    check_transcendental_arg, synth_select_expectation,
};

use super::Elaborator;
use crate::hir::{Expr, ExprId, GivenIdentity, Item, ItemId, RequireDecl, RequireKind};

/// Functions whose argument must be a dimensionless scalar.
pub(super) const TRANSCENDENTALS: [&str; 7] = ["cos", "sin", "tan", "exp", "log", "cosh", "sinh"];

/// Parse the physical identity written in a `given` type description, e.g.
/// `energy`, `polar vector, 𝒯-even, 𝒫-odd`, `axial vector`. `None` if it names none.
pub(super) fn parse_physical_identity(
    desc: &str,
    registry: &IndexRegistry,
) -> Option<StrictIndices> {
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
        ("force", [1, -1, 0, 0]),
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
    // Registered base dimensions (`Θ`, `per Θ`, `Θ^2`) and open strict indices
    // (`valley 1`, `valley = 1`, `sector A`).
    let mut dim = weyl_types::DimVec::from_arr(dim);
    let tokens: Vec<&str> = lower
        .split(|c: char| c.is_whitespace() || c == ',' || c == '=' || c == '·' || c == '*')
        .filter(|t| !t.is_empty())
        .collect();
    let builtin = 4.min(registry.dim_names.len());
    for (slot, name) in registry.dim_names.iter().enumerate().skip(builtin) {
        let name = name.to_lowercase();
        for (i, tok) in tokens.iter().enumerate() {
            let Some(exp) = dim_power(tok, &name) else {
                continue;
            };
            let sign = if i > 0 && tokens[i - 1] == "per" {
                -1
            } else {
                1
            };
            dim.set(slot, dim.get(slot) + sign * exp);
            found = true;
        }
    }
    let mut extra = std::collections::BTreeMap::new();
    for (key, kind) in &registry.slots {
        let key_lower = key.to_lowercase();
        let Some(pos) = tokens.iter().position(|t| *t == key_lower) else {
            continue;
        };
        let Some(raw) = tokens.get(pos + 1) else {
            continue;
        };
        let value = match kind {
            IndexKind::Additive => raw.parse::<i32>().ok().map(IndexVal::Additive),
            IndexKind::Mod(m) if *m > 0 => raw.parse::<i64>().ok().map(|v| IndexVal::Mod {
                value: v.rem_euclid(i64::from(*m)) as u32,
                modulus: *m,
            }),
            IndexKind::Mod(_) => None,
            IndexKind::Tag => Some(IndexVal::Tag(SmolStr::new(*raw))),
        };
        if let Some(value) = value {
            extra.insert(key.clone(), value);
            found = true;
        }
    }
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
        extra,
    })
}

/// Exponent of `name` in a token `name`, `name^k`, `name²`, `name⁻¹`.
fn dim_power(tok: &str, name: &str) -> Option<i16> {
    let rest = tok.strip_prefix(name)?;
    if rest.is_empty() {
        return Some(1);
    }
    if let Some(k) = rest.strip_prefix('^') {
        return k.parse().ok();
    }
    let digits: String = rest
        .chars()
        .map(|c| match c {
            '⁻' => Some('-'),
            '⁰' => Some('0'),
            '¹' => Some('1'),
            '²' => Some('2'),
            '³' => Some('3'),
            '⁴' => Some('4'),
            '⁵' => Some('5'),
            '⁶' => Some('6'),
            '⁷' => Some('7'),
            '⁸' => Some('8'),
            '⁹' => Some('9'),
            _ => None,
        })
        .collect::<Option<String>>()?;
    digits.parse().ok()
}

/// Parse the group of `strict index ℤ`, `strict index ℤ₂`, `strict index Z_3`, `strict index tag`.
pub(super) fn parse_index_kind(rest: &str) -> Option<IndexKind> {
    let compact: String = rest.split_whitespace().collect();
    if compact == "tag" || compact == "label" {
        return Some(IndexKind::Tag);
    }
    let after = compact
        .strip_prefix('ℤ')
        .or_else(|| compact.strip_prefix('z'))?;
    let after = after.strip_prefix('_').unwrap_or(after);
    if after.is_empty() {
        return Some(IndexKind::Additive);
    }
    let digits: String = after
        .chars()
        .map(|c| match c {
            '₀'..='₉' => char::from_digit(c as u32 - '₀' as u32, 10),
            '0'..='9' => Some(c),
            _ => None,
        })
        .collect::<Option<String>>()?;
    match digits.parse::<u32>().ok()? {
        0 | 1 => None,
        m => Some(IndexKind::Mod(m)),
    }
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

/// `T-Idx-Mul`: dimensions add, parities multiply, O(3) characters multiply. Open indices
/// whose values cannot be multiplied are reported (`E0510`) rather than dropped.
pub(super) fn strict_mul(
    a: &StrictIndices,
    b: &StrictIndices,
    span: Span,
    diagnostics: &mut Vec<Diagnostic>,
) -> StrictIndices {
    a.try_mul(b).unwrap_or_else(|e| {
        diagnostics.push(
            Diagnostic::error(DiagCode::E0510, format!("{e} in a product"))
                .with_primary_label(span, "incompatible strict index"),
        );
        a.mul(b)
    })
}

fn strict_inv(a: &StrictIndices) -> StrictIndices {
    a.inv()
}

fn strict_pow(a: &StrictIndices, exp: i32) -> StrictIndices {
    a.pow(exp)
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
                        self.module
                            .types
                            .named_strict
                            .insert(name.clone(), strict.clone());
                    }
                }
                GivenIdentity::QubitField {
                    identity: Some(strict),
                    ..
                } => {
                    for name in &decl.names {
                        self.module
                            .types
                            .named_strict
                            .insert(name.clone(), strict.clone());
                    }
                }
                GivenIdentity::Lattice { description } if !self.indexed_fermions.is_empty() => {
                    if let Some((name, ty)) = description
                        .split_once("lattice constant ")
                        .and_then(|(_, clause)| clause.split(')').next()?.split_once(':'))
                        && let Some(strict) = parse_physical_identity(ty, &self.index_registry)
                    {
                        self.module
                            .types
                            .named_strict
                            .insert(name.trim().into(), strict);
                    }
                }
                GivenIdentity::Symmetry(spec) => {
                    self.symmetries.push(spec.clone());
                }
                _ => {}
            }
        }
        // The components of each declared momentum index are wavevectors.
        let wavevector = StrictIndices::with_dim([0, -1, 0, 0]);
        let mut momenta: Vec<SmolStr> = self
            .indexed_fermions
            .values()
            .filter_map(|f| f.momentum.clone())
            .collect();
        // A dispersion declaration also binds its momentum, including when the field
        // declaration introduces only the real-space coordinate.
        for (stmt, item) in &self.stmt_item_ids {
            let Some(Item::Define(decl)) = item.map(|id| &self.module.items[id]) else {
                continue;
            };
            if !decl.is_function {
                continue;
            }
            let tokens = stmt.descendants_tokens();
            let rhs = tokens
                .iter()
                .skip_while(|t| t.kind() != weyl_syntax::TokenKind::ColonEq)
                .skip(1)
                .filter(|t| !t.kind().is_trivia())
                .map(|t| t.text());
            if rhs.take(5).eq(["one", "-", "particle", "dispersion", "of"]) {
                momenta.extend(decl.fn_params.iter().cloned());
            }
        }
        for k in momenta {
            for axis in ["x", "y", "z"] {
                self.module
                    .types
                    .named_strict
                    .insert(format!("{k}_{axis}").into(), wavevector.clone());
            }
        }
        // `units U = 1` for a declared quantity `U` puts its dimension in the quotient:
        // with `U : energy`, energies become pure numbers.
        for name in self.units.declared_units.clone() {
            if let Some(strict) = self.module.types.named_strict.get(&name)
                && !strict.dim.is_zero()
            {
                self.units.add_relation_vec(strict.dim.as_i64_vec());
            }
        }
    }

    /// Strict indices of an expression, computed on demand and memoized. Violations of
    /// `T-Idx-Add` and of the transcendental-argument rule are reported once, here.
    pub(super) fn strict_of(&mut self, id: ExprId) -> StrictIndices {
        if let Some(s) = self.module.types.strict.get(&id) {
            return s.clone();
        }
        // Operators carry their indices in the operator type.
        if let Some(op) = super::get_op_ty(&self.module, id) {
            self.module
                .types
                .strict
                .insert(id, op.reps.spacetime.clone());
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
                .cloned()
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
                strict_mul(&sa, &sb, span, &mut self.diagnostics)
            }
            Expr::Div(a, b) => {
                let (sa, sb) = (self.strict_of(a), self.strict_of(b));
                strict_mul(&sa, &strict_inv(&sb), span, &mut self.diagnostics)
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
                .cloned()
                .unwrap_or_else(plain),
            _ => plain(),
        };
        self.module.types.strict.insert(id, out.clone());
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
        if let Some(bands) = self.module.band_structures.get(target)
            && let Some(group) = self.spin_groups.iter().find(|g| g.name == sym_name)
            && let Some(invariant) = bands.invariant_under(group)
        {
            if invariant {
                self.verified_symmetries.push(sym);
            } else {
                self.diagnostics.push(Diagnostic::error(DiagCode::E0520,
                    format!("the spin-resolved dispersion of {target} is not invariant under {sym_name}"))
                    .with_primary_label(span, "the transformed momentum and spin must have the same energy"));
            }
            return;
        }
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
        let spin_group = self
            .spin_groups
            .iter()
            .find(|g| g.name == sym_name)
            .cloned();
        let mut summands = Vec::new();
        self.additive_summands(root, 0, &mut summands);
        let mut ok = true;
        for id in summands {
            let strict = self.strict_of(id);
            let label = self.short_term_label(self.summand_core(id));
            // A term is invariant only if every one of its 3^rank components is fixed by
            // the group-average projector. "Some invariant component" is not enough: an
            // axial-vector term has one fixed component under spin rotations about z, yet
            // the term itself rotates.
            if let Some(group) = &spin_group {
                let tensor = weyl_types::TensorTy::from_strict(&strict);
                let qty = weyl_types::Quantity::Expectation(tensor);
                let total = 3usize.pow(qty.rank() as u32);
                let fixed = group.independent_components(&qty);
                if fixed != total {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0520,
                            format!(
                                "term `{label}` is not invariant under spin group `{sym_name}`: only {fixed} of its {total} components are fixed"
                            ),
                        )
                        .with_primary_label(span, "not invariant under spin group"),
                    );
                    ok = false;
                    continue;
                }
            }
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
            // A Cartesian component `F_x` carries the grade of its vector `F`.
            let component_of = target
                .rsplit_once('_')
                .filter(|(_, c)| matches!(*c, "x" | "y" | "z"))
                .map(|(base, _)| base);
            let typed = self
                .module
                .types
                .named_types
                .get(&target)
                .or_else(|| component_of.and_then(|b| self.module.types.named_types.get(b)))
                .cloned();
            match typed {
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
