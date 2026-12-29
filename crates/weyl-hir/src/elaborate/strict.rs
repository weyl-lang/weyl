//! Strict physical indices and `require` gates: natural units,
//! dimensions, 𝒯/𝒫 parities, polar/axial character, symmetry invariance, `T-Select` and
//! the static halves of `require … known to O(…)` / `require uncertainty of … < …`.

use smol_str::SmolStr;
use weyl_syntax::ast::{DimensionFactor, PhysicalClause, VectorSort};
use weyl_syntax::{DiagCode, Diagnostic, Span};
use weyl_types::{
    IndexKind, IndexRegistry, IndexVal, Parity, StrictIndices, SymmetrySpec, Ty, VectorKind,
    check_strict_add, check_symmetry_invariance, check_transcendental_arg,
    synth_select_expectation_with_herm,
};

use super::Elaborator;
use crate::hir::{Expr, ExprId, GivenIdentity, Item};

/// Functions whose argument must be a dimensionless scalar.
pub(super) const TRANSCENDENTALS: [&str; 7] = ["cos", "sin", "tan", "exp", "log", "cosh", "sinh"];

/// The physical identity a `given` declares, and the clauses that name none.
#[derive(Debug, Clone)]
pub(super) struct PhysicalIdentity {
    pub strict: Option<StrictIndices>,
    pub unknown_clauses: Vec<String>,
}

const BUILTIN_DIMS: [(&str, [i8; 4]); 11] = [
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
];

/// The value of a registered strict index written after its name: `valley 1`.
fn index_value(kind: &IndexKind, raw: &str) -> Option<IndexVal> {
    match kind {
        IndexKind::Additive => raw.parse::<i32>().ok().map(IndexVal::Additive),
        IndexKind::Mod(m) if *m > 0 => raw.parse::<i64>().ok().map(|v| IndexVal::Mod {
            value: v.rem_euclid(i64::from(*m)) as u32,
            modulus: *m,
        }),
        IndexKind::Mod(_) => None,
        IndexKind::Tag => Some(IndexVal::Tag(SmolStr::new(raw.to_lowercase()))),
    }
}

/// The dimension of a product of factors, each a builtin or a registered base dimension.
fn dimension(factors: &[DimensionFactor], registry: &IndexRegistry) -> Option<weyl_types::DimVec> {
    let mut dim = weyl_types::DimVec::zero();
    let builtin_count = 4.min(registry.dim_names.len());
    if factors.is_empty() {
        return None;
    }
    for factor in factors {
        let power = factor.power?;
        if let Some((_, base)) = BUILTIN_DIMS.iter().find(|(word, _)| *word == factor.word) {
            for (slot, &exponent) in base.iter().enumerate() {
                if exponent != 0 {
                    let delta = power.checked_mul(i16::from(exponent))?;
                    dim.set(slot, dim.get(slot).checked_add(delta)?);
                }
            }
        } else {
            let slot = registry
                .dim_names
                .iter()
                .enumerate()
                .skip(builtin_count)
                .find(|(_, name)| name.to_lowercase() == factor.word)
                .map(|(slot, _)| slot)?;
            dim.set(slot, dim.get(slot).checked_add(power)?);
        }
    }
    Some(dim)
}

/// The physical identity written in a `given`: `energy`, `polar vector, 𝒯-even, 𝒫-odd`,
/// `energy per Θ, valley 1`. Clauses that name no identity are reported back.
pub(super) fn physical_identity(
    clauses: &[PhysicalClause],
    registry: &IndexRegistry,
) -> PhysicalIdentity {
    let mut found = false;
    let mut dim = weyl_types::DimVec::zero();
    let mut vector_kind = VectorKind::Scalar;
    let mut t_parity = None;
    let mut p_parity = None;
    let mut is_spin = false;
    let mut extra = std::collections::BTreeMap::new();
    let mut unknown_clauses = Vec::new();
    let vector = |sort: VectorSort| match sort {
        VectorSort::Scalar => VectorKind::Scalar,
        VectorSort::Pseudoscalar => VectorKind::PseudoScalar,
        VectorSort::Polar => VectorKind::Polar,
        VectorSort::Axial => VectorKind::Axial,
    };

    for clause in clauses {
        match clause {
            PhysicalClause::Parity { time, odd } => {
                let parity = Some(if *odd { Parity::Odd } else { Parity::Even });
                if *time {
                    t_parity = parity;
                } else {
                    p_parity = parity;
                }
                found = true;
            }
            PhysicalClause::Vector(sort) => {
                vector_kind = vector(*sort);
                found = true;
            }
            PhysicalClause::Spin {
                label,
                vector: sort,
            } => {
                if label.two_s().is_some() {
                    is_spin = true;
                    found = true;
                    if let Some(sort) = sort {
                        vector_kind = vector(*sort);
                    }
                } else {
                    unknown_clauses.push(format!("spin-{}", label.0));
                }
            }
            PhysicalClause::Quantity {
                factors,
                value,
                text,
            } => {
                let indexed = match (factors.as_slice(), value) {
                    ([key], Some(raw)) => registry
                        .slots
                        .iter()
                        .find(|(k, _)| k.to_lowercase() == key.word)
                        .and_then(|(k, kind)| Some((k.clone(), index_value(kind, raw)?))),
                    _ => None,
                };
                if let Some((key, value)) = indexed {
                    extra.insert(key, value);
                    found = true;
                } else if let Some(clause_dim) =
                    dimension(factors, registry).filter(|_| value.is_none())
                {
                    dim = dim.add(&clause_dim);
                    found = true;
                } else {
                    unknown_clauses.push(text.to_string());
                }
            }
        }
    }

    if !found {
        return PhysicalIdentity {
            strict: None,
            unknown_clauses,
        };
    }

    if is_spin {
        t_parity = t_parity.or(Some(Parity::Odd));
        p_parity = p_parity.or(Some(Parity::Even));
        if vector_kind == VectorKind::Scalar {
            vector_kind = VectorKind::Axial;
        }
    }

    PhysicalIdentity {
        strict: Some(StrictIndices {
            dim,
            vector_kind,
            t_parity,
            p_parity,
            extra,
        }),
        unknown_clauses,
    }
}

/// The group of `strict index ℤ`, `strict index ℤ₂`, `strict index Z_3`, `strict index tag`.
pub(super) fn index_kind(group: &str) -> Option<IndexKind> {
    let lower = group.to_lowercase();
    if lower == "tag" || lower == "label" {
        return Some(IndexKind::Tag);
    }
    let (head, modulus) = weyl_syntax::ast::numbered(&lower)?;
    if !matches!(head.as_str(), "ℤ" | "z") {
        return None;
    }
    match modulus {
        None => Some(IndexKind::Additive),
        Some(0 | 1) => None,
        Some(m) => Some(IndexKind::Mod(m)),
    }
}

/// `symmetry group with inversion, time reversal`.
pub(super) fn symmetry_group(name: &SmolStr, inversion: bool, time_reversal: bool) -> SymmetrySpec {
    let mut generators = Vec::new();
    if inversion {
        generators.push(SmolStr::new("𝒫"));
    }
    if time_reversal {
        generators.push(SmolStr::new("𝒯"));
    }
    SymmetrySpec {
        name: name.clone(),
        has_inversion: inversion,
        has_time_reversal: time_reversal,
        generators,
    }
}

/// The coarse view of a spin group: what the 𝒫/𝒯 rules of `StrictIndices` may assume.
/// Inversion counts if `[E ‖ 𝒫]` is an element, time reversal only if the physical
/// `[𝒯_s ‖ 𝒯_r]` is; an effective antiunitary symmetry such as `[𝒯_s C₂⊥ ‖ 𝒯_r]` does not
/// make 𝒯-odd quantities vanish and is deliberately not reported as time reversal.
pub(super) fn spin_group_pullback(group: &weyl_types::SpinGroup) -> SymmetrySpec {
    use weyl_group::point_group::{IDENTITY, INVERSION};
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

/// Indices of a plain number: dimensionless, scalar, with unconstrained 𝒯 and 𝒫 parity.
fn plain() -> StrictIndices {
    StrictIndices::default()
}

/// Treat an unconstrained real scalar as parity-even when combined multiplicatively with a
/// quantity that already carries a definite 𝒯 or 𝒫 parity.
pub(super) fn fill_neutral_parity(
    mut scalar: StrictIndices,
    other: &StrictIndices,
) -> StrictIndices {
    if scalar.t_parity.is_none() && other.t_parity.is_some() {
        scalar.t_parity = Some(Parity::Even);
    }
    if scalar.p_parity.is_none() && other.p_parity.is_some() {
        scalar.p_parity = Some(Parity::Even);
    }
    scalar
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
                }
                | GivenIdentity::SpinField {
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
                GivenIdentity::Lattice(spec) if !self.indexed_fermions.is_empty() => {
                    if let Some(constant) = &spec.constant
                        && let Some(strict) = &constant.strict
                    {
                        self.module
                            .types
                            .named_strict
                            .insert(constant.name.clone(), strict.clone());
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
            for axis in ["x", "y", "z", "1", "2", "3", "₁", "₂", "₃"] {
                self.module
                    .types
                    .named_strict
                    .insert(format!("{k}_{axis}").into(), wavevector.clone());
            }
            for axis in ["₁", "₂", "₃"] {
                self.module
                    .types
                    .named_strict
                    .insert(format!("{k}{axis}").into(), wavevector.clone());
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
        // Operators and typed Zeros carry their strict indices directly.
        if let Some(op) = super::get_op_ty(&self.module, id) {
            self.module
                .types
                .strict
                .insert(id, op.reps.spacetime.clone());
            return op.reps.spacetime;
        }
        if let Some(strict) = self
            .module
            .types
            .get_expr(id)
            .and_then(|t| t.ty.zero_strict())
            .cloned()
        {
            self.module.types.strict.insert(id, strict.clone());
            return strict;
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
                .or_else(|| {
                    self.module
                        .types
                        .named_types
                        .get(&name)
                        .and_then(|t| t.ty.zero_strict())
                        .cloned()
                })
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
                let (mut sa, mut sb) = (self.strict_of(a), self.strict_of(b));
                if sa.dim.try_add(&sb.dim).is_none() {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0510,
                            "dimension exponent overflow in product",
                        )
                        .with_primary_label(span, "dimension exponent exceeds i16 range"),
                    );
                    plain()
                } else {
                    if self.is_numeric_scalar(a, false) {
                        sa = fill_neutral_parity(sa, &sb);
                    }
                    if self.is_numeric_scalar(b, false) {
                        sb = fill_neutral_parity(sb, &sa);
                    }
                    strict_mul(&sa, &sb, span, &mut self.diagnostics)
                }
            }
            Expr::Div(a, b) => {
                let (mut sa, mut sb) = (self.strict_of(a), self.strict_of(b));
                let Some(diff_dim) = sa.dim.try_sub(&sb.dim) else {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0510,
                            "dimension exponent overflow in quotient",
                        )
                        .with_primary_label(span, "dimension exponent exceeds i16 range"),
                    );
                    return plain();
                };
                if self.is_numeric_scalar(a, false) {
                    sa = fill_neutral_parity(sa, &sb);
                }
                if self.is_numeric_scalar(b, false) {
                    sb = fill_neutral_parity(sb, &sa);
                }
                // Compute quotient strict indices without negating `sb.dim` (which would
                // overflow on `i16::MIN` even for `a / a`).
                let mut sa_zero_dim = sa;
                let mut sb_zero_dim = sb;
                sa_zero_dim.dim = weyl_types::DimVec::default();
                sb_zero_dim.dim = weyl_types::DimVec::default();
                let mut out = strict_mul(
                    &sa_zero_dim,
                    &strict_inv(&sb_zero_dim),
                    span,
                    &mut self.diagnostics,
                );
                out.dim = diff_dim;
                out
            }
            Expr::Pow { base, exp } => {
                let sb = self.strict_of(base);
                if sb.dim.try_scale(exp).is_none() {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0510,
                            format!("dimension exponent overflow raising quantity to power {exp}"),
                        )
                        .with_primary_label(span, "dimension exponent exceeds i16 range"),
                    );
                    plain()
                } else {
                    strict_pow(&sb, exp)
                }
            }
            Expr::Call { callee, args } if TRANSCENDENTALS.contains(&callee.as_str()) => {
                let mut result = plain();
                for arg in args {
                    let arg_strict = self.strict_of(arg);
                    let arg_typed = if super::is_literal_zero(&self.module.exprs, arg) {
                        weyl_types::Typed::exact(Ty::scalar_zero(arg_strict.clone()))
                    } else {
                        self.module.types.get_expr(arg).cloned().unwrap_or_else(|| {
                            weyl_types::Typed::exact(Ty::Scalar(weyl_types::ScalarTy::Real))
                        })
                    };
                    match check_transcendental_arg(
                        &self.units,
                        &callee,
                        &arg_typed,
                        &arg_strict,
                        span,
                    ) {
                        Ok(out_strict) => result = out_strict,
                        Err(d) => self.diagnostics.push(d),
                    }
                }
                result
            }
            Expr::Braket {
                op: Some(op_id), ..
            } => self.strict_of(op_id),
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

    /// Whether `id` is built purely from numeric literals and the imaginary unit `i`
    /// (following scalar aliases) rather than declared couplings whose 𝒯/𝒫 parity is
    /// unspecified.
    pub(super) fn is_numeric_scalar(&self, id: ExprId, allow_imag_unit: bool) -> bool {
        let mut stack = vec![id];
        let mut seen = rustc_hash::FxHashSet::default();
        while let Some(cur) = stack.pop() {
            if !seen.insert(cur) {
                continue;
            }
            match &self.module.exprs[cur] {
                Expr::Number(_) => {}
                Expr::ScalarRef(name) if allow_imag_unit && self.is_imaginary_unit(name) => {}
                Expr::Neg(a) | Expr::Pow { base: a, .. } => stack.push(*a),
                Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) | Expr::Div(a, b) => {
                    stack.push(*a);
                    stack.push(*b);
                }
                Expr::ScalarRef(name) | Expr::Ref { name, .. } => {
                    let Some(&body) = self.define_exprs.get(name) else {
                        return false;
                    };
                    stack.push(body);
                }
                _ => return false,
            }
        }
        true
    }

    /// `claim <target> : invariant under <sym_name>`: every additive term must be invariant
    /// (`E0520`). `root` is the claimed expression when the target is not a name; a named
    /// target is checked on its definition. Returns the group when the claim is verified;
    /// the caller decides what it is verified for (only a named operator feeds `T-Select`).
    pub(super) fn check_invariance(
        &mut self,
        target: &str,
        root: Option<ExprId>,
        sym_name: &str,
        span: Span,
    ) -> Option<SymmetrySpec> {
        use weyl_syntax::{ClaimCause, ClaimFailure};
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
            return None;
        };
        let root = root.or_else(|| self.define_exprs.get(target).copied())?;
        if let Some(bands) = self.module.band_structures.get(target)
            && let Some(group) = self.spin_groups.iter().find(|g| g.name == sym_name)
        {
            // The per-term checks below see fermion bilinears as scalars and cannot follow
            // the spin and momentum they carry: undecided is the only other verdict.
            let verdict = if self.cartesian_ky_bands.contains(target)
                && group.space_basis == weyl_group::point_group::Basis::Hexagonal
            {
                None
            } else {
                bands.invariant_under(group)
            };
            match verdict {
                Some(true) => return Some(sym),
                Some(false) => self.diagnostics.push(ClaimFailure::Refuted(DiagCode::E0520).diagnostic(
                    format!("the spin-resolved dispersion of {target} is not invariant under {sym_name}"))
                    .with_primary_label(span, "the transformed momentum and spin must have the same energy")),
                None => self.diagnostics.push(ClaimFailure::Undecided(ClaimCause::SymmetryCoverage).diagnostic(
                    format!("whether the band structure of {target} is invariant under spin group {sym_name} is not decided"))
                    .with_primary_label(span, "invariance not verified")
                    .with_help("decided for a single band and for a Hermitian spin-½ doublet (↑, ↓); further labels carry orbital content whose transformation is not declared; on a hexagonal lattice momenta must be written `k_1`, `k_2`, `k_3` (lattice coordinates), not Cartesian `k_y`")),
            }
            return None;
        }
        // With an explicit action on a finite cluster the claim is decided exactly.
        if let Some(holds) = self
            .exact_spin_invariance(root, sym_name, span)
            .or_else(|| self.exact_invariance(root, sym_name, span))
        {
            return holds.ok().map(|()| sym);
        }
        // A group declared by its action on the modes (spin rotations of a doublet, or
        // generators given by their images) is decided only by that action: the coarse
        // per-term rules below know nothing of it and would pass any operator.
        let acts_on_modes = self.spin_rotations.iter().any(|(n, _)| n == sym_name)
            || self.symmetry_actions.iter().any(|a| a.group == sym_name);
        if acts_on_modes {
            self.diagnostics.push(
                ClaimFailure::Undecided(ClaimCause::NormalForm).diagnostic(format!("whether `{target}` is invariant under `{sym_name}` is not decided"),
                )
                .with_primary_label(span, "invariance not verified")
                .with_help(
                    "the action is decided exactly on a finite cluster, for an operator that is a \
                     fermion polynomial with polynomial couplings",
                ),
            );
            return None;
        }
        let spin_group = self
            .spin_groups
            .iter()
            .find(|g| g.name == sym_name)
            .cloned();
        if let Some(group) = &spin_group
            && let Some((fixed, _)) = self.spin_orbit(root, group)
        {
            if fixed {
                return Some(sym);
            }
            self.diagnostics.push(
                ClaimFailure::Refuted(DiagCode::E0520)
                    .diagnostic(format!(
                        "the spin and site action of {sym_name} changes {target}"
                    ))
                    .with_primary_label(span, "the transformed operator differs"),
            );
            return None;
        }
        let mut summands = Vec::new();
        self.additive_summands(root, &mut summands);
        let mut ok = true;
        // Time reversal maps S⁺ to −S⁻: a ladder term carries no 𝒯 parity of its own and
        // pairs with its partner, so the whole operator is compared with its image.
        if sym.has_time_reversal && self.mentions_spin_ladder(root) {
            let reversal = self.time_reversal_invariant(root);
            let message = match reversal {
                Some(true) => None,
                Some(false) => Some(format!(
                    "`{target}` is not invariant under the time reversal in `{sym_name}`: its image Θ{target}Θ⁻¹ is a different operator"
                )),
                None => Some(format!(
                    "`{target}` contains spin ladder components, whose time reversal is not decided here"
                )),
            };
            if let Some(message) = message {
                self.diagnostics.push(
                    match reversal {
                        Some(_) => ClaimFailure::Refuted(DiagCode::E0520),
                        None => ClaimFailure::Undecided(ClaimCause::SymmetryCoverage),
                    }.diagnostic(message)
                        .with_primary_label(span, "time-reversal invariance not verified")
                        .with_help("Θ S^± Θ⁻¹ = −S^∓: pair every ladder term with its partner, or write it with Sˣ, Sʸ"),
                );
                ok = false;
            }
        }
        // Whether time reversal fixes the whole operator: then an antilinear element of the
        // spin group fixes it exactly when its unitary part does.
        let time_reversal_fixed = spin_group.as_ref().is_some_and(|g| g.has_antilinear())
            && self.mentions_vector_component(root)
            && self.time_reversal_invariant(root) == Some(true);
        for id in summands {
            let strict = self.strict_of(id);
            let label = self.short_term_label(self.summand_core(id));
            // A term is invariant only if every one of its 3^rank components is fixed by
            // the group-average projector. "Some invariant component" is not enough: an
            // axial-vector term has one fixed component under spin rotations about z, yet
            // the term itself rotates.
            if let Some(group) = &spin_group {
                // The strict indices of a Cartesian component keep no axis, nor whether
                // it rotates with spin or with space, so it is decided generator by
                // generator: fixed when every element fixes each axis in its own fiber
                // (Sᶻ under spin rotations about z), undecided otherwise, since signs may
                // still cancel in a product.
                if self.mentions_vector_component(id) {
                    let monomial_fixed = self
                        .spin_component_monomial(id)
                        .is_some_and(|axes| group.fixes_spin_monomial(&axes, time_reversal_fixed));
                    if !monomial_fixed
                        && !self.vector_components_fixed(id, group, time_reversal_fixed)
                    {
                        self.diagnostics.push(
                            ClaimFailure::Undecided(ClaimCause::SymmetryCoverage).diagnostic(format!("term `{label}` is built from Cartesian components of a vector field, whose rotation under spin group `{sym_name}` is not decided"
                                ),
                            )
                            .with_primary_label(span, "invariance not verified")
                            .with_help("declare an explicit action on a finite cluster to decide it exactly"),
                        );
                        ok = false;
                        continue;
                    }
                } else {
                    let tensor = weyl_types::TensorTy::from_strict(&strict);
                    let qty = weyl_types::Quantity::Expectation(tensor);
                    let total = 3usize.pow(qty.rank() as u32);
                    if !group.decides(&qty) {
                        self.diagnostics.push(
                            ClaimFailure::Undecided(ClaimCause::SymmetryCoverage).diagnostic(format!("term `{label}` carries {} spin indices; its invariance under the continuous spin rotations of `{sym_name}` is not decided by their finite stand-in",
                                    qty.spin_rank()
                                ),
                            )
                            .with_primary_label(span, "invariance not verified"),
                        );
                        ok = false;
                        continue;
                    }
                    let fixed = group.independent_components(&qty);
                    if fixed != total {
                        self.diagnostics.push(
                        ClaimFailure::Refuted(DiagCode::E0520).diagnostic(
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
            }
            if let Err(d) = check_symmetry_invariance(&label, &strict, true, &sym, span) {
                self.diagnostics.push(d);
                ok = false;
            }
        }
        ok.then_some(sym)
    }

    /// The distinct additive terms of `root`, following references to additive
    /// definitions. Each node is visited once: a definition shared by several summands
    /// (`a₁ ≔ a₀ + a₀, a₂ ≔ a₁ + a₁, …`) contributes its terms once, not `2ⁿ` times, and a
    /// cyclic reference ends the walk. Invariance is a property of each distinct term, so
    /// neither signs nor multiplicities are kept.
    fn additive_summands(&self, root: ExprId, out: &mut Vec<ExprId>) {
        let mut seen = rustc_hash::FxHashSet::default();
        let mut stack = vec![root];
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            match &self.module.exprs[id] {
                Expr::Add(a, b) | Expr::Sub(a, b) => {
                    stack.push(*b);
                    stack.push(*a);
                }
                Expr::Neg(inner) => stack.push(*inner),
                Expr::Ref { name, .. }
                    if self.define_exprs.get(name).is_some_and(|&b| {
                        b != id
                            && matches!(
                                self.module.exprs[b],
                                Expr::Add(..) | Expr::Sub(..) | Expr::Neg(..) | Expr::Scale(..)
                            )
                    }) =>
                {
                    stack.push(self.define_exprs[name]);
                }
                _ => out.push(id),
            }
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
    pub(super) fn expectation_is_forbidden(
        &mut self,
        op: ExprId,
        state: Option<&str>,
        span: Span,
    ) -> bool {
        let strict = self.strict_of(op);
        let op_ty = super::get_op_ty(&self.module, op);
        // Superselection forbids the expectation when the operator is purely fermion-odd or no
        // branch or fusion channel of its charge contains the vacuum.
        let charge_trivial = op_ty
            .as_ref()
            .is_none_or(|o| o.reps.superselection_allows(&self.topo));
        // Superselection holds in every physical state, whatever its symmetry or the model
        // Hamiltonian: the zero depends on neither.
        if !charge_trivial {
            return true;
        }
        let op_hermitian = op_ty
            .as_ref()
            .is_none_or(|o| o.herm == weyl_types::Herm::Herm);
        let declared_groups: Vec<&str> = state
            .map(|name| {
                self.symmetric_states
                    .iter()
                    .filter(|st| st.name == name)
                    .map(|st| st.group.as_str())
                    .collect()
            })
            .unwrap_or_default();
        // The equilibrium state is that of the model Hamiltonian: only a symmetry verified
        // for that operator constrains it. Later statements may still change which operator
        // that is, so the choice is recorded and rechecked once the module is complete.
        let is_equilibrium = state.is_none_or(|name| {
            self.module.symbols.reference_state(name)
                == Some(weyl_types::prelude::ReferenceState::Equilibrium)
        });
        let equilibrium = (declared_groups.is_empty() && is_equilibrium)
            .then(|| {
                self.hamiltonian
                    .clone()
                    .or_else(|| crate::query::model_hamiltonian(&self.module))
            })
            .flatten();
        // Under a spin group the expectation value is the group average of the tensor: it
        // vanishes when the projector onto the trivial representation fixes no component.
        let without_trivial_irrep: Vec<SmolStr> = if self.mentions_vector_component(op) {
            Vec::new()
        } else {
            let qty = weyl_types::Quantity::Expectation(weyl_types::TensorTy::from_strict(&strict));
            self.spin_groups
                .iter()
                .filter(|g| g.decides(&qty) && g.independent_components(&qty) == 0)
                .map(|g| g.name.clone())
                .collect()
        };
        // A product of Cartesian spin components is one component of a spin tensor. A group
        // acting on spin alone moves no site, so it constrains that tensor at any sites.
        let mut component_forbidden: Vec<SmolStr> = match self.spin_component_monomial(op) {
            Some(axes) if !axes.is_empty() => {
                let qty = weyl_types::Quantity::Expectation(weyl_types::TensorTy::new(
                    axes.iter().map(|_| weyl_types::Slot::Spin),
                ));
                let one = [(axes, weyl_num::Rational::from_i64(1))];
                self.spin_groups
                    .iter()
                    .filter(|g| {
                        g.elements.iter().all(|e| {
                            e.space == weyl_types::SpinGroupElem::IDENTITY.space && !e.antilinear
                        }) && g.decides(&qty)
                            && g.forbids(&qty, &one)
                    })
                    .map(|g| g.name.clone())
                    .collect()
            }
            _ => Vec::new(),
        };
        component_forbidden.extend(
            self.spin_groups
                .iter()
                .filter(|g| self.spin_orbit(op, g).is_some_and(|(_, zero)| zero))
                .map(|g| g.name.clone()),
        );
        let forbidden = self.verified_symmetries.iter().any(|(target, sym)| {
            let applies = match &equilibrium {
                Some(h) => target == h,
                None => declared_groups.iter().any(|&g| g == sym.name.as_str()),
            };
            let irrep_trivial = !without_trivial_irrep.contains(&sym.name);
            applies
                && (component_forbidden.contains(&sym.name)
                    || synth_select_expectation_with_herm(
                        &strict,
                        true,
                        irrep_trivial,
                        op_hermitian,
                        sym,
                    ))
        });
        if forbidden && let Some(h) = equilibrium {
            self.equilibrium_selections.push((h, span));
        }
        forbidden
    }

    /// `T-Select` in the equilibrium state used the Hamiltonian known at that point; a
    /// later `claim … : Hermitian` or definition may make another operator the model's.
    /// A zero derived from the wrong operator's symmetry is reported (`E0530`).
    pub(super) fn recheck_equilibrium_selections(&mut self) {
        let model = crate::query::model_hamiltonian(&self.module);
        for (h, span) in std::mem::take(&mut self.equilibrium_selections) {
            if model.as_ref() == Some(&h) {
                continue;
            }
            let actual = model
                .as_deref()
                .map_or_else(|| "undetermined".to_string(), |m| format!("`{m}`"));
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0530,
                    format!(
                        "this expectation value was set to zero by a symmetry of `{h}`, but the model Hamiltonian is {actual}"
                    ),
                )
                .with_primary_label(span, "selection rule from the wrong Hamiltonian")
                .with_help("claim the model Hamiltonian `Hermitian` before the expectation values it constrains"),
            );
        }
    }
}
