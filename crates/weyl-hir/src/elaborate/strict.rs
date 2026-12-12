//! Strict physical indices and `require` gates: natural units,
//! dimensions, 𝒯/𝒫 parities, polar/axial character, symmetry invariance, `T-Select` and
//! the static halves of `require … known to O(…)` / `require uncertainty of … < …`.

use smol_str::SmolStr;
use weyl_syntax::{DiagCode, Diagnostic, Span, SyntaxNode};
use weyl_types::{
    IndexKind, IndexRegistry, IndexVal, Parity, StrictIndices, SymmetrySpec, Ty, VectorKind,
    check_require_epistemic, check_require_trunc, check_strict_add, check_symmetry_invariance,
    check_transcendental_arg, synth_select_expectation_with_herm,
};

use super::Elaborator;
use crate::hir::{Expr, ExprId, GivenIdentity, Item, ItemId, RequireDecl, RequireKind};

/// Functions whose argument must be a dimensionless scalar.
pub(super) const TRANSCENDENTALS: [&str; 7] = ["cos", "sin", "tan", "exp", "log", "cosh", "sinh"];

/// Result of parsing a physical identity description in a `given` declaration.
#[derive(Debug, Clone)]
pub(super) struct ParsedPhysicalIdentity {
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

/// The token after the first `spin-` of a lowercase description, up to a separator.
fn spin_token(lower: &str) -> Option<&str> {
    let rest = &lower[lower.find("spin-")? + "spin-".len()..];
    let end = rest
        .find(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | ')' | '('))
        .unwrap_or(rest.len());
    Some(&rest[..end])
}

/// `2S` of the first `spin-S` in a lowercase description: `spin-½`, `spin-1/2`, `spin-1`,
/// `spin-3/2`, … The whole token must be the label: `spin-1.5` is no spin-1.
pub(super) fn spin_label(lower: &str) -> Option<u16> {
    let label = spin_token(lower)?;
    let two_s = match label {
        "½" => 1,
        _ => match label.split_once('/') {
            Some((num, "2")) if num.bytes().all(|b| b.is_ascii_digit()) => {
                num.parse::<u16>().ok()?
            }
            Some(_) => return None,
            None if label.bytes().all(|b| b.is_ascii_digit()) => {
                label.parse::<u16>().ok()?.checked_mul(2)?
            }
            None => return None,
        },
    };
    (two_s >= 1).then_some(two_s)
}

/// A `spin-…` label that starts like a spin value but is not one (`spin-1.5`, `spin-3/4`,
/// `spin-0`): the declaration is diagnosed rather than read as some other spin.
pub(super) fn malformed_spin_label(lower: &str) -> Option<&str> {
    let label = spin_token(lower)?;
    (label.starts_with(|c: char| c.is_ascii_digit() || c == '½') && spin_label(lower).is_none())
        .then_some(label)
}

/// `N` of `ℤ_N` / `ℤN` / `ℤ₃` / `Z_N` in a lowercase description, `N ≥ 2`.
pub(super) fn parafermion_order(lower: &str) -> Option<u32> {
    let at = lower.find('ℤ').map(|i| i + 'ℤ'.len_utf8()).or_else(|| {
        lower
            .find("z_")
            .map(|i| i + 1)
            .filter(|&i| i == 1 || !lower.as_bytes()[i - 2].is_ascii_alphanumeric())
    })?;
    // The whole order token is the integer: `ℤ_3/2` and `ℤ_3.5` are no order.
    let token = lower[at..]
        .trim_start_matches('_')
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '(' | ')'))
        .next()?;
    let digits = token
        .chars()
        .map(|c| match c {
            '0'..='9' => Some(c),
            '₀'..='₉' => char::from_digit(c as u32 - '₀' as u32, 10),
            _ => None,
        })
        .collect::<Option<String>>()?;
    digits.parse::<u32>().ok().filter(|&n| n >= 2)
}

/// Parse the physical identity written in a `given` type description, e.g.
/// `energy`, `polar vector, 𝒯-even, 𝒫-odd`, `energy per Θ, valley 1`.
///
/// Uses a structured clause-and-token grammar rather than substring matching, and reports
/// unrecognized clauses when a physical identity contains extra unknown modifiers.
pub(super) fn parse_physical_identity_checked(
    desc: &str,
    registry: &IndexRegistry,
) -> ParsedPhysicalIdentity {
    // Strip trailing epistemic annotation (`± σ [from source]`) handled separately by the
    // error-grade parser.
    let desc = desc.split_once('±').map_or(desc, |(head, _)| head);
    let mut found = false;
    let mut dim = weyl_types::DimVec::zero();
    let mut vector_kind = VectorKind::Scalar;
    let mut t_parity = None;
    let mut p_parity = None;
    let mut is_spin = false;
    let mut extra = std::collections::BTreeMap::new();
    let mut unknown_clauses = Vec::new();

    for raw_clause in desc.split(',') {
        let clause = raw_clause.trim();
        if clause.is_empty() {
            continue;
        }
        let lower = clause.to_lowercase();
        let tokens: Vec<&str> = lower
            .split(|c: char| c.is_whitespace() || c == '=' || c == '·' || c == '*')
            .filter(|t| !t.is_empty())
            .collect();
        if tokens.is_empty() {
            continue;
        }

        // Exact parity clauses (no substring matching).
        if tokens.len() == 1 {
            match tokens[0] {
                "𝒯-odd" | "t-odd" => {
                    t_parity = Some(Parity::Odd);
                    found = true;
                    continue;
                }
                "𝒯-even" | "t-even" => {
                    t_parity = Some(Parity::Even);
                    found = true;
                    continue;
                }
                "𝒫-odd" | "p-odd" => {
                    p_parity = Some(Parity::Odd);
                    found = true;
                    continue;
                }
                "𝒫-even" | "p-even" => {
                    p_parity = Some(Parity::Even);
                    found = true;
                    continue;
                }
                "pseudoscalar" => {
                    vector_kind = VectorKind::PseudoScalar;
                    found = true;
                    continue;
                }
                "scalar" => {
                    vector_kind = VectorKind::Scalar;
                    found = true;
                    continue;
                }
                _ => {}
            }
        }

        // Vector kind phrases.
        if tokens.as_slice() == ["polar", "vector"] {
            vector_kind = VectorKind::Polar;
            found = true;
            continue;
        }
        if tokens.as_slice() == ["axial", "vector"] {
            vector_kind = VectorKind::Axial;
            found = true;
            continue;
        }

        // `spin-½`, `spin-1`, `spin-3/2`, … (optionally `on sites(Λ)`): a spin is an
        // axial, 𝒯-odd, 𝒫-even vector.
        if spin_label(tokens[0]).is_some() {
            is_spin = true;
            found = true;
            continue;
        }

        // Registered open strict index clause: `<key> [=] <val>`.
        if tokens.len() == 2
            && let Some((key, kind)) = registry
                .slots
                .iter()
                .find(|(k, _)| k.to_lowercase() == tokens[0])
        {
            let raw = tokens[1];
            let value = match kind {
                IndexKind::Additive => raw.parse::<i32>().ok().map(IndexVal::Additive),
                IndexKind::Mod(m) if *m > 0 => raw.parse::<i64>().ok().map(|v| IndexVal::Mod {
                    value: v.rem_euclid(i64::from(*m)) as u32,
                    modulus: *m,
                }),
                IndexKind::Mod(_) => None,
                IndexKind::Tag => Some(IndexVal::Tag(SmolStr::new(raw))),
            };
            if let Some(value) = value {
                extra.insert(key.clone(), value);
                found = true;
                continue;
            }
        }

        // Compound dimension expression: sequence of builtin or registered dimension factors
        // joined by `per` / `/` (negating the following factor) or multiplication.
        let mut clause_dim = weyl_types::DimVec::zero();
        let mut clause_matched = false;
        let mut clause_ok = true;
        let mut sign: i16 = 1;
        let builtin_count = 4.min(registry.dim_names.len());

        for tok in &tokens {
            if *tok == "per" || *tok == "/" {
                sign = -1;
                continue;
            }
            let mut matched_tok = false;
            for (word, d) in &BUILTIN_DIMS {
                if let Some(exp) = dim_power(tok, word) {
                    let Some(s) = sign.checked_mul(exp) else {
                        clause_ok = false;
                        break;
                    };
                    for (slot, &base_e) in d.iter().enumerate() {
                        if base_e != 0 {
                            let Some(delta) = s.checked_mul(i16::from(base_e)) else {
                                clause_ok = false;
                                break;
                            };
                            let Some(next) = clause_dim.get(slot).checked_add(delta) else {
                                clause_ok = false;
                                break;
                            };
                            clause_dim.set(slot, next);
                        }
                    }
                    if !clause_ok {
                        break;
                    }
                    matched_tok = true;
                    break;
                }
            }
            if !clause_ok {
                break;
            }
            if !matched_tok {
                for (slot, name) in registry.dim_names.iter().enumerate().skip(builtin_count) {
                    if let Some(exp) = dim_power(tok, &name.to_lowercase()) {
                        let Some(delta) = sign.checked_mul(exp) else {
                            clause_ok = false;
                            break;
                        };
                        let Some(next) = clause_dim.get(slot).checked_add(delta) else {
                            clause_ok = false;
                            break;
                        };
                        clause_dim.set(slot, next);
                        matched_tok = true;
                        break;
                    }
                }
            }
            if matched_tok {
                clause_matched = true;
                sign = 1;
            } else {
                clause_ok = false;
                break;
            }
        }

        if clause_matched && clause_ok {
            dim = dim.add(&clause_dim);
            found = true;
        } else {
            unknown_clauses.push(clause.to_string());
        }
    }

    if !found {
        return ParsedPhysicalIdentity {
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

    ParsedPhysicalIdentity {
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

/// Parse the physical identity written in a `given` type description, e.g.
/// `energy`, `polar vector, 𝒯-even, 𝒫-odd`, `axial vector`. `None` if it names none.
pub(super) fn parse_physical_identity(
    desc: &str,
    registry: &IndexRegistry,
) -> Option<StrictIndices> {
    parse_physical_identity_checked(desc, registry).strict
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
    pub(super) fn collect_units(&mut self, raw: &str, span: Span) {
        let body = raw.trim().strip_prefix("units").unwrap_or(raw);
        for part in body.split(',') {
            let pieces: Vec<&str> = part.split('=').map(str::trim).collect();
            let Some((value, names)) = pieces.split_last() else {
                continue;
            };
            if *value != "1" || names.is_empty() || names.iter().any(|s| s.is_empty()) {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!("invalid natural-unit assignment `{}`", part.trim()),
                    )
                    .with_primary_label(span, "expected a quantity set to 1")
                    .with_help("write `units U = 1` or `units ℏ = k_B = 1`"),
                );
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
                let (sa, sb) = (self.strict_of(a), self.strict_of(b));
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
                    strict_mul(&sa, &sb, span, &mut self.diagnostics)
                }
            }
            Expr::Div(a, b) => {
                let (sa, sb) = (self.strict_of(a), self.strict_of(b));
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
                && group.space_basis == weyl_topo::point_group::Basis::Hexagonal
            {
                None
            } else {
                bands.invariant_under(group)
            };
            match verdict {
                Some(true) => return Some(sym),
                Some(false) => self.diagnostics.push(Diagnostic::error(DiagCode::E0520,
                    format!("the spin-resolved dispersion of {target} is not invariant under {sym_name}"))
                    .with_primary_label(span, "the transformed momentum and spin must have the same energy")),
                None => self.diagnostics.push(Diagnostic::error(DiagCode::E0520,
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
            return holds.then_some(sym);
        }
        // A group declared by its action on the modes (spin rotations of a doublet, or
        // generators given by their images) is decided only by that action: the coarse
        // per-term rules below know nothing of it and would pass any operator.
        let acts_on_modes = self.spin_rotations.iter().any(|(n, _, _)| n == sym_name)
            || self.symmetry_actions.iter().any(|a| a.group == sym_name);
        if acts_on_modes {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0520,
                    format!("whether `{target}` is invariant under `{sym_name}` is not decided"),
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
        let mut summands = Vec::new();
        self.additive_summands(root, &mut summands);
        let mut ok = true;
        // Time reversal maps S⁺ to −S⁻: a ladder term carries no 𝒯 parity of its own and
        // pairs with its partner, so the whole operator is compared with its image.
        if sym.has_time_reversal && self.mentions_spin_ladder(root) {
            let message = match self.time_reversal_invariant(root) {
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
                    Diagnostic::error(DiagCode::E0520, message)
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
                    if !self.vector_components_fixed(id, group, time_reversal_fixed) {
                        self.diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0520,
                                format!(
                                    "term `{label}` is built from Cartesian components of a vector field, whose rotation under spin group `{sym_name}` is not decided"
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
                            Diagnostic::error(
                                DiagCode::E0520,
                                format!(
                                    "term `{label}` carries {} spin indices; its invariance under the continuous spin rotations of `{sym_name}` is not decided by their finite stand-in",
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
        let equilibrium = (declared_groups.is_empty() && matches!(state, None | Some("vac")))
            .then(|| {
                self.hamiltonian
                    .clone()
                    .or_else(|| crate::query::model_hamiltonian(&self.module))
            })
            .flatten();
        let forbidden = self.verified_symmetries.iter().any(|(target, sym)| {
            let applies = match &equilibrium {
                Some(h) => target == h,
                None => declared_groups.iter().any(|&g| g == sym.name.as_str()),
            };
            applies && synth_select_expectation_with_herm(&strict, true, true, op_hermitian, sym)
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

    /// `require Δ known to O(x¹¹)` and `require uncertainty of x_c < 10⁻³ [otherwise …]`.
    pub(super) fn elaborate_require(&mut self, stmt: &SyntaxNode, item_id: ItemId) {
        let span = stmt.span(self.file);
        let raw = stmt.trimmed_text();
        let body = raw.trim().strip_prefix("require").unwrap_or(&raw).trim();

        let kind = if let Some((target, spec)) = body.split_once("known to") {
            let target = SmolStr::new(target.split_whitespace().collect::<String>());
            let Some(trunc) = super::try_parse_expand_spec_trunc(spec) else {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0412,
                        format!(
                            "malformed truncation specification `{}` in `require`",
                            spec.trim()
                        ),
                    )
                    .with_primary_label(span, "could not parse truncation order"),
                );
                return;
            };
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
            // `x_c at J = 1, κ₁ = 1/100`: the estimate at that point, `x_c @ J = 1, κ₁ = 1/100`.
            let target = match target.split_once(" at ") {
                Some((name, clause)) => match super::parse_point_clause(clause) {
                    Ok(at) => SmolStr::new(format!(
                        "{} @ {}",
                        name.split_whitespace().collect::<String>(),
                        crate::hir::estimate_point_label(&at)
                    )),
                    Err(why) => {
                        self.diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0101,
                                format!("malformed `at` clause: {why}"),
                            )
                            .with_primary_label(span, "invalid point"),
                        );
                        return;
                    }
                },
                None => SmolStr::new(target.split_whitespace().collect::<String>()),
            };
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
