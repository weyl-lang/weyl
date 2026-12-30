//! Lowering from `weyl-syntax::ast::core` and surface `HirModule` declarations into the
//! single authoritative `weyl_core::CoreModule`, followed by static type/grade checking.

use std::collections::{BTreeMap, BTreeSet};

use smol_str::SmolStr;
use weyl_canonical::{CRational, PauliAxis};
use weyl_core::{
    AlgebraSummand, Bulk, Carrier, Coeff, CoreDerive, CoreModule, CoreRealize, CoreRelation,
    CoreRule, CoreTerm, CoreTheory, CoreTransform, CostMetric, DeriveStep, GenAlgebra, GenDecl,
    IndexArg, IndexDomain, Obj, RuleSoundness, TransformKind, check_module_with_host,
};
use weyl_syntax::ast::core::{
    CoreAxisAst, CoreCarrierAst, CoreCategoryAst, CoreCoeffAst, CoreCostMetricAst, CoreDeriveAst,
    CoreDeriveStepAst, CoreGenAlgebraAst, CoreGenDeclAst, CoreIndexArgAst, CoreIndexDomainAst,
    CoreItemAst, CoreObjAst, CoreRealizeAst, CoreRelDeclAst, CoreRuleAst, CoreSoundnessAst,
    CoreTermAst, CoreTheoryAst, CoreTransformAst, CoreTransformKindAst, read_core_items,
};
use weyl_syntax::{DiagCode, Diagnostic, FileId, Span, SyntaxNode};
use weyl_types::{EpiKind, EpiMethod, EpiSource, Err, FusionCat, FusionCatRef, Herm, Trunc};

use crate::elaborate::Host;
use crate::hir::{
    ClusterShape, CompIdx, DomainExpr, Expr, ExprId, Extent, GivenIdentity, HirModule, Item,
    LatticeGeometry, LatticeSpec, ScalarExpr, SiteExpr,
};

/// The library category a Core carrier names.
fn lower_category(ast: &CoreCategoryAst, host: &Host) -> Result<FusionCat, String> {
    let category =
        FusionCat::from_spelling(&ast.head, ast.group.as_deref()).ok_or_else(|| {
            format!(
                "unsupported fusion category `{}` (expected Fibonacci, Ising, Semion, Rep(G), or Vec(G))",
                ast.head
            )
        })?;
    // Whoever computes the category's symmetry loops knows whether it can build it.
    (host.mpo_loops)(&category)?;
    Ok(category)
}

fn lower_carrier(ast: &CoreCarrierAst, host: &Host) -> Result<Carrier, String> {
    Ok(match ast {
        CoreCarrierAst::Drinfeld { group, cocycle } => {
            if weyl_group::FinGroup::named(group).is_none() {
                return Err(format!("unsupported Drinfeld center group `{group}`"));
            }
            let group = weyl_group::canonical_group_name(group);
            Carrier::Bulk(Bulk::double(group, cocycle.clone()))
        }
        CoreCarrierAst::Double(category) => {
            Carrier::Bulk(Bulk::center(lower_category(category, host)?))
        }
        CoreCarrierAst::Fusion(category) => Carrier::Fusion(lower_category(category, host)?),
    })
}

/// Lower explicit Core declarations and surface model projections into `module.core`,
/// then validate every declared Core theory, rule, derivation, and realization.
pub fn elaborate_core_items(
    root: &SyntaxNode,
    file: FileId,
    module: &mut HirModule,
    diagnostics: &mut Vec<Diagnostic>,
    host: &Host,
) {
    let (items, _syntax_diags) = read_core_items(root, file);

    let mut core = CoreModule::default();

    // Synthesize a unified CoreTheory view of the host surface model (when declared),
    // bridging all 5 physical/topological surface model families into Core Weyl.
    if let Some(surface_theory) = synthesize_surface_theory(module, host) {
        core.theories
            .insert(surface_theory.name.clone(), surface_theory);
    }

    if items.is_empty() {
        module.core = core;
        return;
    }

    let mut item_spans: BTreeMap<String, Span> = BTreeMap::new();
    let mut raw_theories: Vec<CoreTheoryAst> = Vec::new();
    let mut standalone_rules: Vec<CoreRuleAst> = Vec::new();
    let mut standalone_transforms: Vec<CoreTransformAst> = Vec::new();
    let mut standalone_derives: Vec<CoreDeriveAst> = Vec::new();
    let mut standalone_realizations: Vec<CoreRealizeAst> = Vec::new();

    for item in items {
        match item {
            CoreItemAst::Theory(t) => {
                item_spans.insert(t.name.to_string(), t.span);
                raw_theories.push(t);
            }
            CoreItemAst::Rule(r) => {
                item_spans.insert(r.name.to_string(), r.span);
                standalone_rules.push(r);
            }
            CoreItemAst::Transform(tr) => {
                item_spans.insert(tr.name.to_string(), tr.span);
                standalone_transforms.push(tr);
            }
            CoreItemAst::Derive(d) => {
                item_spans.insert(d.name.to_string(), d.span);
                standalone_derives.push(d);
            }
            CoreItemAst::Realize(rz) => {
                item_spans.insert(rz.name.to_string(), rz.span);
                standalone_realizations.push(rz);
            }
        }
    }

    // Lower theories in declaration order, resolving `extends` inheritance cleanly.
    for raw in raw_theories {
        let taken = if raw.name == weyl_core::SURFACE_THEORY {
            Some("is the theory of the declared fields and models")
        } else {
            let declared = core.theories.contains_key(&raw.name);
            declared.then_some("is already declared")
        };
        if let Some(reason) = taken {
            diagnostics.push(
                Diagnostic::error(DiagCode::E0201, format!("theory `{}` {reason}", raw.name))
                    .with_primary_label(raw.span, "name already taken"),
            );
            continue;
        }
        let carrier = raw
            .carrier
            .as_ref()
            .and_then(|carrier| match lower_carrier(carrier, host) {
                Ok(carrier) => Some(carrier),
                Err(reason) => {
                    diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0201,
                            format!("carrier of theory `{}`: {reason}", raw.name),
                        )
                        .with_primary_label(raw.span, "invalid carrier"),
                    );
                    None
                }
            });
        let mut theory = CoreTheory {
            name: raw.name.clone(),
            carrier,
            ..Default::default()
        };

        for base_name in &raw.extends {
            if let Some(base) = core.theories.get(base_name) {
                if raw.carrier.is_none()
                    && let Some(carrier) = &base.carrier
                {
                    if theory.carrier.as_ref().is_some_and(|c| c != carrier) {
                        diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0201,
                                format!("conflicting inherited carriers in theory `{}`", raw.name),
                            )
                            .with_primary_label(raw.span, "declare the carrier explicitly"),
                        );
                    } else {
                        theory.carrier = Some(carrier.clone());
                    }
                }
                for obj in &base.objects {
                    if !theory.objects.contains(obj) {
                        theory.objects.push(obj.clone());
                    }
                }
                for (k, v) in &base.generators {
                    theory
                        .generators
                        .entry(k.clone())
                        .or_insert_with(|| v.clone());
                }
                for rel in &base.relations {
                    theory.relations.push(rel.clone());
                }
                for (k, v) in &base.defs {
                    theory.defs.entry(k.clone()).or_insert_with(|| v.clone());
                }
                for rule in &base.rules {
                    theory.rules.push(rule.clone());
                }
            } else {
                diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!(
                            "theory `{}` extends unknown base theory `{base_name}`",
                            raw.name
                        ),
                    )
                    .with_primary_label(raw.span, "unknown base theory"),
                );
            }
        }

        for obj in raw.objects {
            if !theory.objects.contains(&obj) {
                theory.objects.push(obj);
            }
        }
        for g in raw.generators {
            let decl = lower_gen_decl(&g);
            theory.generators.insert(decl.name.clone(), decl);
        }

        let gen_names: BTreeSet<SmolStr> = theory.generators.keys().cloned().collect();
        for def in raw.defs {
            if let Some(body) = checked_lowering(
                lower_term(&def.body, &gen_names, &BTreeSet::new()),
                def.span,
                diagnostics,
            ) {
                theory.defs.insert(def.name, body);
            }
        }
        for rel in raw.relations {
            theory.relations.extend(checked_lowering(
                lower_rel_decl(&rel, &gen_names),
                rel.span,
                diagnostics,
            ));
        }
        for rule in raw.rules {
            if let Some(target) = &rule.theory
                && target != &theory.name
            {
                diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0201,
                        format!(
                            "rule `{}` in theory `{}` names a different theory `{target}`",
                            rule.name, theory.name
                        ),
                    )
                    .with_primary_label(rule.span, "conflicting rule scope"),
                );
                continue;
            }
            item_spans.insert(rule.name.to_string(), rule.span);
            theory.rules.extend(checked_lowering(
                lower_rule(&rule, &gen_names),
                rule.span,
                diagnostics,
            ));
        }
        for tr in raw.transforms {
            item_spans.insert(tr.name.to_string(), tr.span);
            let lowered = lower_transform(&tr);
            theory.transforms.push(lowered.clone());
            core.global_transforms.push(lowered);
        }
        for d in raw.derives {
            item_spans.insert(d.name.to_string(), d.span);
            let Some(mut lowered) =
                checked_lowering(lower_derive(&d, &gen_names), d.span, diagnostics)
            else {
                continue;
            };
            if lowered.theory.is_empty() {
                lowered.theory = theory.name.clone();
            }
            theory.derives.push(lowered.clone());
            core.global_derives.push(lowered);
        }
        for rz in raw.realizations {
            item_spans.insert(rz.name.to_string(), rz.span);
            let target_gens = core
                .theories
                .get(&rz.target_theory)
                .map(|t| t.generators.keys().cloned().collect::<BTreeSet<_>>())
                .unwrap_or_default();
            let Some(lowered) =
                checked_lowering(lower_realize(&rz, &target_gens), rz.span, diagnostics)
            else {
                continue;
            };
            theory.realizations.push(lowered.clone());
            core.global_realizations.push(lowered);
        }

        core.theories.insert(theory.name.clone(), theory);
    }

    // Attach standalone rules, transforms, derivations, and realizations.
    for rule in standalone_rules {
        if let Some(tname) = &rule.theory {
            if let Some(theory) = core.theories.get_mut(tname) {
                let gen_names: BTreeSet<SmolStr> = theory.generators.keys().cloned().collect();
                theory.rules.extend(checked_lowering(
                    lower_rule(&rule, &gen_names),
                    rule.span,
                    diagnostics,
                ));
            } else {
                diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!("rule `{}` references unknown theory `{tname}`", rule.name),
                    )
                    .with_primary_label(rule.span, "unknown theory"),
                );
            }
        } else {
            core.global_rules.extend(checked_lowering(
                lower_rule(&rule, &BTreeSet::new()),
                rule.span,
                diagnostics,
            ));
        }
    }

    for tr in standalone_transforms {
        core.global_transforms.push(lower_transform(&tr));
    }

    for d in standalone_derives {
        let gen_names = d
            .theory
            .as_ref()
            .and_then(|tname| core.theories.get(tname))
            .map(|t| t.generators.keys().cloned().collect::<BTreeSet<_>>())
            .unwrap_or_default();
        core.global_derives.extend(checked_lowering(
            lower_derive(&d, &gen_names),
            d.span,
            diagnostics,
        ));
    }

    for rz in standalone_realizations {
        let target_gens = core
            .theories
            .get(&rz.target_theory)
            .map(|t| t.generators.keys().cloned().collect::<BTreeSet<_>>())
            .unwrap_or_default();
        core.global_realizations.extend(checked_lowering(
            lower_realize(&rz, &target_gens),
            rz.span,
            diagnostics,
        ));
    }

    // Authoritative static checking of the entire Core module.
    if let Err(errors) =
        check_module_with_host(&core, Some(&host.prove_core_equiv), host.core_carriers)
    {
        for err in errors {
            let span = item_spans
                .get(err.subject.as_str())
                .copied()
                .or_else(|| {
                    item_spans
                        .iter()
                        .find_map(|(name, sp)| err.message.contains(name.as_str()).then_some(*sp))
                })
                .unwrap_or_else(|| root.span(file));
            diagnostics.push(
                Diagnostic::error(DiagCode::E0201, format!("[{}] {}", err.code, err.message))
                    .with_primary_label(span, "core calculus check failed"),
            );
        }
    }

    module.core = core;
}

#[derive(Debug, Clone)]
enum SurfaceFieldKind {
    Qubit,
    Majorana,
    Fermion,
    Spin { two_s: u16 },
    Opaque,
}

#[derive(Debug, Clone)]
struct SurfaceLattice {
    host: SmolStr,
    n_sites: Option<i64>,
    periodic: bool,
    is_1d: bool,
    bonds: Vec<(i64, i64)>,
}

impl SurfaceLattice {
    fn from_spec(host: SmolStr, spec: &LatticeSpec) -> Self {
        let fixed = |e: &Extent| match e {
            Extent::Fixed(n) if *n >= 1 => Some(i64::from(*n)),
            _ => None,
        };
        match &spec.geometry {
            LatticeGeometry::Cluster {
                periodic,
                shape,
                size,
                ..
            } => {
                let is_periodic = *periodic == Some(true)
                    || matches!(shape, ClusterShape::Ring | ClusterShape::Torus);
                match shape {
                    ClusterShape::Chain
                    | ClusterShape::Ring
                    | ClusterShape::Dimer
                    | ClusterShape::Trimer
                    | ClusterShape::Tetramer => {
                        let n_sites = size
                            .as_ref()
                            .and_then(|(n, _)| fixed(n))
                            .or(shape.named_sites());
                        let mut bonds = Vec::new();
                        // Only materialize explicit bonds within the 64-bond lowering budget,
                        // and match `Cluster::make_bonds` (closing bond `(1, n)` only for n > 2).
                        if let Some(n) = n_sites
                            && n <= 64
                        {
                            for i in 1..n {
                                bonds.push((i, i + 1));
                            }
                            if is_periodic && n > 2 {
                                bonds.push((1, n));
                            }
                        }
                        Self {
                            host,
                            n_sites,
                            periodic: is_periodic,
                            is_1d: true,
                            bonds,
                        }
                    }
                    _ => Self {
                        host,
                        n_sites: None,
                        periodic: is_periodic,
                        is_1d: false,
                        bonds: Vec::new(),
                    },
                }
            }
            LatticeGeometry::Extended { .. } => Self {
                host,
                n_sites: None,
                periodic: true,
                is_1d: false,
                bonds: Vec::new(),
            },
        }
    }
}

struct SurfaceLowerCtx<'a> {
    hilbert: Obj,
    fields: &'a BTreeMap<SmolStr, SurfaceFieldKind>,
    field_lattices: &'a BTreeMap<SmolStr, SmolStr>,
    lattices: &'a [SurfaceLattice],
    theory: &'a CoreTheory,
}

impl SurfaceLowerCtx<'_> {
    fn lattice_for_domain(&self, domain: &DomainExpr, binder: &str) -> Option<&SurfaceLattice> {
        match domain {
            // A bare Σ_i is represented by the binder itself. Other names
            // may denote subsets, so only expand a known lattice by name.
            DomainExpr::Named(name) if name != binder => {
                self.lattices.iter().find(|l| l.host == *name)
            }
            DomainExpr::Vertices(h) | DomainExpr::Sites(h) if !h.is_empty() => {
                self.lattices.iter().find(|l| l.host == *h)
            }
            _ => match self.lattices {
                [only] => Some(only),
                _ => None,
            },
        }
    }

    fn lattice_for_field(&self, field: &str) -> Option<&SurfaceLattice> {
        let host = self.field_lattices.get(field)?;
        self.lattices.iter().find(|l| l.host == host.as_str())
    }
}

enum SiteResolution {
    Arg(IndexArg),
    OutOfOpenBounds,
    Invalid,
}

fn resolve_surface_site(
    site: &SiteExpr,
    env: &[(SmolStr, i64)],
    lattice: Option<&SurfaceLattice>,
) -> SiteResolution {
    let lookup = |name: &SmolStr| -> Option<i64> {
        env.iter()
            .rev()
            .find(|(k, _)| k == name)
            .map(|(_, v)| *v)
            .or_else(|| name.parse::<i64>().ok())
    };
    let normalize_concrete = |raw: i64, shifted: bool| -> SiteResolution {
        let Some(lat) = lattice else {
            return SiteResolution::Arg(IndexArg::Int(raw));
        };
        let Some(n) = lat.n_sites else {
            return SiteResolution::Arg(IndexArg::Int(raw));
        };
        if lat.is_1d && lat.periodic {
            let wrapped = (raw - 1).rem_euclid(n) + 1;
            SiteResolution::Arg(IndexArg::Int(wrapped))
        } else if (1..=n).contains(&raw) {
            SiteResolution::Arg(IndexArg::Int(raw))
        } else if shifted && lat.is_1d && !lat.periodic {
            SiteResolution::OutOfOpenBounds
        } else {
            SiteResolution::Invalid
        }
    };
    match site {
        SiteExpr::Var(v) | SiteExpr::Raw(v) => match lookup(v) {
            Some(k) => normalize_concrete(k, false),
            None => SiteResolution::Arg(IndexArg::Name(v.clone())),
        },
        SiteExpr::Indexed { prefix, var, delta } if prefix == var => match lookup(var) {
            Some(k) => {
                let Some(shifted) = k.checked_add(i64::from(*delta)) else {
                    return SiteResolution::Invalid;
                };
                normalize_concrete(shifted, *delta != 0)
            }
            None => {
                if *delta == 0 {
                    SiteResolution::Arg(IndexArg::Name(var.clone()))
                } else {
                    SiteResolution::Arg(IndexArg::Shift {
                        base: var.clone(),
                        delta: i64::from(*delta),
                    })
                }
            }
        },
        SiteExpr::Indexed { prefix, var, delta } => {
            if let Some(k) = lookup(var) {
                let Some(shifted) = k.checked_add(i64::from(*delta)) else {
                    return SiteResolution::Invalid;
                };
                SiteResolution::Arg(IndexArg::Name(SmolStr::new(format!("{prefix}_{shifted}"))))
            } else {
                SiteResolution::Arg(IndexArg::Name(SmolStr::new(site.display_str())))
            }
        }
    }
}

fn lookup_bound_int(env: &[(SmolStr, i64)], name: &str) -> Option<i64> {
    env.iter()
        .rev()
        .find(|(k, _)| k.as_str() == name)
        .map(|(_, v)| *v)
}

fn try_lower_crat(
    module: &HirModule,
    id: ExprId,
    env: &[(SmolStr, i64)],
    depth: usize,
) -> Option<CRational> {
    if depth > 32 {
        return None;
    }
    match &module.exprs[id] {
        Expr::Number(n) => Some(CRational::from_i64(*n)),
        Expr::Neg(a) => Some(-try_lower_crat(module, *a, env, depth + 1)?),
        Expr::Add(a, b) => {
            let la = try_lower_crat(module, *a, env, depth + 1)?;
            let lb = try_lower_crat(module, *b, env, depth + 1)?;
            Some(&la + &lb)
        }
        Expr::Sub(a, b) => {
            let la = try_lower_crat(module, *a, env, depth + 1)?;
            let lb = try_lower_crat(module, *b, env, depth + 1)?;
            Some(&la - &lb)
        }
        Expr::Mul(a, b) => {
            let la = try_lower_crat(module, *a, env, depth + 1)?;
            let lb = try_lower_crat(module, *b, env, depth + 1)?;
            Some(&la * &lb)
        }
        Expr::Div(a, b) => {
            let num = try_lower_crat(module, *a, env, depth + 1)?;
            let inv = try_lower_crat(module, *b, env, depth + 1)?.inv()?;
            Some(&num * &inv)
        }
        Expr::ScalarRef(s) => {
            if let Some(v) = lookup_bound_int(env, s) {
                Some(CRational::from_i64(v))
            } else if module.is_imaginary_unit(id) {
                Some(CRational::i())
            } else {
                None
            }
        }
        _ => None,
    }
}

fn try_lower_pure_coeff(
    module: &HirModule,
    ctx: &SurfaceLowerCtx<'_>,
    id: ExprId,
    env: &[(SmolStr, i64)],
    depth: usize,
) -> Option<Coeff> {
    if depth > 32 {
        return None;
    }
    if let Some(q) = try_lower_crat(module, id, env, depth) {
        return Some(Coeff::CRat(q));
    }
    match &module.exprs[id] {
        Expr::ScalarRef(s) => {
            if let Some(v) = lookup_bound_int(env, s) {
                Some(Coeff::from_i64(v))
            } else if ctx.theory.defs.contains_key(s) || ctx.theory.generators.contains_key(s) {
                None
            } else {
                Some(Coeff::sym(s.clone()))
            }
        }
        Expr::Neg(a) => Some(try_lower_pure_coeff(module, ctx, *a, env, depth + 1)?.neg()),
        Expr::Mul(a, b) => {
            let ca = try_lower_pure_coeff(module, ctx, *a, env, depth + 1)?;
            let cb = try_lower_pure_coeff(module, ctx, *b, env, depth + 1)?;
            Some(ca.mul(&cb))
        }
        Expr::Div(a, b) => {
            let ca = try_lower_pure_coeff(module, ctx, *a, env, depth + 1)?;
            let inv = try_lower_crat(module, *b, env, depth + 1)?.inv()?;
            Some(ca.mul(&Coeff::CRat(inv)))
        }
        _ => None,
    }
}

fn lower_surface_scalar(
    module: &HirModule,
    ctx: &SurfaceLowerCtx<'_>,
    scalar: &ScalarExpr,
    env: &[(SmolStr, i64)],
    depth: usize,
) -> Option<Coeff> {
    if depth > 32 {
        return None;
    }
    match scalar {
        ScalarExpr::Int(n) => Some(Coeff::from_i64(*n)),
        ScalarExpr::ImagUnit => Some(Coeff::imag_unit()),
        ScalarExpr::Var(s) => {
            if let Some(v) = lookup_bound_int(env, s) {
                Some(Coeff::from_i64(v))
            } else {
                Some(Coeff::sym(s.clone()))
            }
        }
        ScalarExpr::Neg(inner) => {
            Some(lower_surface_scalar(module, ctx, inner, env, depth + 1)?.neg())
        }
        ScalarExpr::Expr(id) => try_lower_pure_coeff(module, ctx, *id, env, depth + 1),
    }
}

fn lower_surface_domain(domain: &DomainExpr) -> IndexDomain {
    match domain {
        DomainExpr::Listed(sites) => {
            IndexDomain::Elements(sites.iter().copied().map(IndexArg::Int).collect())
        }
        DomainExpr::Range {
            start,
            end,
            inclusive,
        } => {
            let end_incl = if *inclusive { *end } else { *end - 1 };
            IndexDomain::Range {
                start: *start,
                end: end_incl,
            }
        }
        other => IndexDomain::Named(SmolStr::new(other.to_string())),
    }
}

fn lower_surface_expr(
    module: &HirModule,
    ctx: &SurfaceLowerCtx<'_>,
    id: ExprId,
    env: &mut Vec<(SmolStr, i64)>,
    active_lattice: Option<&SurfaceLattice>,
    depth: usize,
) -> Option<CoreTerm> {
    if depth > 96 {
        return None;
    }
    let zero_op = || CoreTerm::Zero {
        dom: ctx.hilbert.clone(),
        cod: ctx.hilbert.clone(),
    };
    match &module.exprs[id] {
        Expr::Add(a, b) => {
            let la = lower_surface_expr(module, ctx, *a, env, active_lattice, depth + 1)?;
            let lb = lower_surface_expr(module, ctx, *b, env, active_lattice, depth + 1)?;
            Some(CoreTerm::plus(la, lb))
        }
        Expr::Sub(a, b) => {
            let la = lower_surface_expr(module, ctx, *a, env, active_lattice, depth + 1)?;
            let lb = lower_surface_expr(module, ctx, *b, env, active_lattice, depth + 1)?;
            Some(CoreTerm::plus(la, CoreTerm::scale(Coeff::from_i64(-1), lb)))
        }
        Expr::Neg(a) => {
            let la = lower_surface_expr(module, ctx, *a, env, active_lattice, depth + 1)?;
            Some(CoreTerm::scale(Coeff::from_i64(-1), la))
        }
        Expr::Mul(a, b) => {
            if let Some(ca) = try_lower_pure_coeff(module, ctx, *a, env, depth + 1) {
                let lb = lower_surface_expr(module, ctx, *b, env, active_lattice, depth + 1)?;
                return Some(CoreTerm::scale(ca, lb));
            }
            if let Some(cb) = try_lower_pure_coeff(module, ctx, *b, env, depth + 1) {
                let la = lower_surface_expr(module, ctx, *a, env, active_lattice, depth + 1)?;
                return Some(CoreTerm::scale(cb, la));
            }
            let la = lower_surface_expr(module, ctx, *a, env, active_lattice, depth + 1)?;
            let lb = lower_surface_expr(module, ctx, *b, env, active_lattice, depth + 1)?;
            Some(CoreTerm::comp(la, lb))
        }
        Expr::Div(a, b) => {
            let inv = try_lower_crat(module, *b, env, depth + 1)?.inv()?;
            let la = lower_surface_expr(module, ctx, *a, env, active_lattice, depth + 1)?;
            Some(CoreTerm::scale(Coeff::CRat(inv), la))
        }
        Expr::Scale(s, inner) => {
            let coeff = lower_surface_scalar(module, ctx, s, env, depth + 1)?;
            let body = lower_surface_expr(module, ctx, *inner, env, active_lattice, depth + 1)?;
            Some(CoreTerm::scale(coeff, body))
        }
        Expr::Adjoint(inner) => {
            let body = lower_surface_expr(module, ctx, *inner, env, active_lattice, depth + 1)?;
            Some(CoreTerm::adj(body))
        }
        Expr::Comm { lhs, rhs, anti } => {
            let la = lower_surface_expr(module, ctx, *lhs, env, active_lattice, depth + 1)?;
            let lb = lower_surface_expr(module, ctx, *rhs, env, active_lattice, depth + 1)?;
            let sign = if *anti { 1 } else { -1 };
            Some(CoreTerm::plus(
                CoreTerm::comp(la.clone(), lb.clone()),
                CoreTerm::scale(Coeff::from_i64(sign), CoreTerm::comp(lb, la)),
            ))
        }
        Expr::Pow { base, exp } => {
            if *exp == 0 {
                return Some(CoreTerm::Id(ctx.hilbert.clone()));
            }
            if !(1..=32).contains(exp) {
                return None;
            }
            let lb = lower_surface_expr(module, ctx, *base, env, active_lattice, depth + 1)?;
            let mut acc = lb.clone();
            for _ in 1..*exp {
                acc = CoreTerm::comp(acc, lb.clone());
            }
            Some(acc)
        }
        Expr::Number(n) => {
            if *n == 0 {
                Some(zero_op())
            } else if *n == 1 {
                Some(CoreTerm::Id(ctx.hilbert.clone()))
            } else {
                Some(CoreTerm::scale(
                    Coeff::from_i64(*n),
                    CoreTerm::Id(ctx.hilbert.clone()),
                ))
            }
        }
        Expr::ScalarRef(name) => {
            if let Some(v) = lookup_bound_int(env, name) {
                Some(CoreTerm::scale(
                    Coeff::from_i64(v),
                    CoreTerm::Id(ctx.hilbert.clone()),
                ))
            } else if ctx.theory.defs.contains_key(name) || ctx.theory.generators.contains_key(name)
            {
                Some(CoreTerm::Var(name.clone()))
            } else if module.is_imaginary_unit(id) {
                Some(CoreTerm::scale(
                    Coeff::imag_unit(),
                    CoreTerm::Id(ctx.hilbert.clone()),
                ))
            } else {
                Some(CoreTerm::scale(
                    Coeff::sym(name.clone()),
                    CoreTerm::Id(ctx.hilbert.clone()),
                ))
            }
        }
        Expr::Ref { name, indices, .. } => {
            if indices.is_empty() {
                if ctx.theory.defs.contains_key(name) || ctx.theory.generators.contains_key(name) {
                    Some(CoreTerm::Var(name.clone()))
                } else {
                    None
                }
            } else if ctx.theory.generators.contains_key(name) {
                let lat = ctx
                    .lattice_for_field(name)
                    .or(active_lattice)
                    .or_else(|| ctx.lattices.first());
                let mut args = Vec::with_capacity(indices.len());
                for idx in indices {
                    match resolve_surface_site(idx, env, lat) {
                        SiteResolution::Arg(a) => args.push(a),
                        SiteResolution::OutOfOpenBounds => return Some(zero_op()),
                        SiteResolution::Invalid => return None,
                    }
                }
                Some(CoreTerm::Gen {
                    name: name.clone(),
                    indices: args,
                })
            } else {
                None
            }
        }
        Expr::Gen {
            generator,
            comp,
            site,
        } => {
            let kind = ctx.fields.get(generator)?;
            let lat = ctx
                .lattice_for_field(generator)
                .or(active_lattice)
                .or_else(|| ctx.lattices.first());
            let arg = match resolve_surface_site(site, env, lat) {
                SiteResolution::Arg(a) => a,
                SiteResolution::OutOfOpenBounds => return Some(zero_op()),
                SiteResolution::Invalid => return None,
            };
            let pauli_term = |axis: PauliAxis| {
                let suffix = match axis {
                    PauliAxis::X => "x",
                    PauliAxis::Y => "y",
                    PauliAxis::Z => "z",
                };
                CoreTerm::generator(format!("{generator}_{suffix}"), vec![arg.clone()])
            };
            match kind {
                SurfaceFieldKind::Qubit => match comp {
                    CompIdx::Pauli(ax) => Some(pauli_term(*ax)),
                    CompIdx::Named(c) => match c.as_str() {
                        "x" | "X" => Some(pauli_term(PauliAxis::X)),
                        "y" | "Y" => Some(pauli_term(PauliAxis::Y)),
                        "z" | "Z" => Some(pauli_term(PauliAxis::Z)),
                        "+" => Some(CoreTerm::scale(
                            Coeff::CRat(CRational::ratio(1, 2)),
                            CoreTerm::plus(
                                pauli_term(PauliAxis::X),
                                CoreTerm::scale(Coeff::imag_unit(), pauli_term(PauliAxis::Y)),
                            ),
                        )),
                        "-" | "−" => Some(CoreTerm::scale(
                            Coeff::CRat(CRational::ratio(1, 2)),
                            CoreTerm::plus(
                                pauli_term(PauliAxis::X),
                                CoreTerm::scale(
                                    Coeff::CRat(-CRational::i()),
                                    pauli_term(PauliAxis::Y),
                                ),
                            ),
                        )),
                        _ => None,
                    },
                },
                SurfaceFieldKind::Spin { two_s } => {
                    let half = Coeff::CRat(CRational::ratio(1, 2));
                    let scale_if_half = |t: CoreTerm| {
                        if *two_s == 1 {
                            CoreTerm::scale(half.clone(), t)
                        } else {
                            t
                        }
                    };
                    match comp {
                        CompIdx::Pauli(ax) => Some(scale_if_half(pauli_term(*ax))),
                        CompIdx::Named(c) => match c.as_str() {
                            "x" | "X" => Some(scale_if_half(pauli_term(PauliAxis::X))),
                            "y" | "Y" => Some(scale_if_half(pauli_term(PauliAxis::Y))),
                            "z" | "Z" => Some(scale_if_half(pauli_term(PauliAxis::Z))),
                            "+" => Some(CoreTerm::plus(
                                scale_if_half(pauli_term(PauliAxis::X)),
                                CoreTerm::scale(
                                    Coeff::imag_unit(),
                                    scale_if_half(pauli_term(PauliAxis::Y)),
                                ),
                            )),
                            "-" | "−" => Some(CoreTerm::plus(
                                scale_if_half(pauli_term(PauliAxis::X)),
                                CoreTerm::scale(
                                    Coeff::CRat(-CRational::i()),
                                    scale_if_half(pauli_term(PauliAxis::Y)),
                                ),
                            )),
                            _ => None,
                        },
                    }
                }
                SurfaceFieldKind::Majorana => {
                    Some(CoreTerm::generator(generator.clone(), vec![arg]))
                }
                SurfaceFieldKind::Fermion => {
                    Some(CoreTerm::generator(generator.clone(), vec![arg]))
                }
                SurfaceFieldKind::Opaque => Some(CoreTerm::generator(generator.clone(), vec![arg])),
            }
        }
        Expr::Sum {
            binder,
            domain,
            body,
        }
        | Expr::Prod {
            binder,
            domain,
            body,
        } => {
            let is_prod = matches!(module.exprs[id], Expr::Prod { .. });
            let accumulate = |acc: &mut Option<CoreTerm>, term: CoreTerm| {
                if !is_prod && matches!(term, CoreTerm::Zero { .. }) {
                    return;
                }
                *acc = Some(match acc.take() {
                    None => term,
                    Some(prev) if is_prod => CoreTerm::comp(prev, term),
                    Some(prev) => CoreTerm::plus(prev, term),
                });
            };
            let empty = || {
                if is_prod {
                    CoreTerm::Id(ctx.hilbert.clone())
                } else {
                    zero_op()
                }
            };
            let lat = ctx.lattice_for_domain(domain, binder);
            let inner_lat = lat.or(active_lattice);
            if let DomainExpr::Bonds { partner } = domain {
                let lat = lat?;
                if lat.bonds.is_empty() || lat.bonds.len() > 64 {
                    return None;
                }
                let mut acc: Option<CoreTerm> = None;
                for &(a, b) in &lat.bonds {
                    env.push((binder.clone(), a));
                    env.push((partner.clone(), b));
                    let term = lower_surface_expr(module, ctx, *body, env, Some(lat), depth + 1);
                    env.truncate(env.len() - 2);
                    accumulate(&mut acc, term?);
                }
                return Some(acc.unwrap_or_else(empty));
            }

            let concrete_sites: Option<Vec<i64>> = match domain {
                DomainExpr::Listed(sites) if sites.len() <= 64 => Some(sites.clone()),
                DomainExpr::Range {
                    start,
                    end,
                    inclusive,
                } => {
                    let len = i128::from(*end) + i128::from(*inclusive) - i128::from(*start);
                    if (0..=64).contains(&len) {
                        Some((0..len as i64).map(|k| start + k).collect())
                    } else {
                        None
                    }
                }
                DomainExpr::Vertices(_) | DomainExpr::Sites(_) | DomainExpr::Named(_) => lat
                    .and_then(|l| l.n_sites)
                    .filter(|&n| (1..=64).contains(&n))
                    .map(|n| (1..=n).collect()),
                _ => None,
            };

            if let Some(sites) = concrete_sites {
                let mut acc: Option<CoreTerm> = None;
                for site in sites {
                    env.push((binder.clone(), site));
                    let term = lower_surface_expr(module, ctx, *body, env, inner_lat, depth + 1);
                    env.pop();
                    accumulate(&mut acc, term?);
                }
                Some(acc.unwrap_or_else(empty))
            } else {
                let lowered_body =
                    lower_surface_expr(module, ctx, *body, env, inner_lat, depth + 1)?;
                let lowered_dom = lower_surface_domain(domain);
                Some(if is_prod {
                    CoreTerm::Prod {
                        binder: binder.clone(),
                        domain: lowered_dom,
                        body: Box::new(lowered_body),
                    }
                } else {
                    CoreTerm::Sum {
                        binder: binder.clone(),
                        domain: lowered_dom,
                        body: Box::new(lowered_body),
                    }
                })
            }
        }
        _ => None,
    }
}

/// Project declared surface physical/topological models into a unified `SurfaceModel` CoreTheory,
/// preserving algebraic generator structure and lowering `define` bodies into `SurfaceModel.defs`.
fn synthesize_surface_theory(module: &HirModule, host: &Host) -> Option<CoreTheory> {
    let mut theory = CoreTheory {
        name: SmolStr::new(weyl_core::SURFACE_THEORY),
        ..Default::default()
    };
    let hilbert = SmolStr::new("Hilbert");
    let hilbert_obj = Obj::named(hilbert.clone());
    let mut active = false;
    let mut fields: BTreeMap<SmolStr, SurfaceFieldKind> = BTreeMap::new();
    let mut field_lattices: BTreeMap<SmolStr, SmolStr> = BTreeMap::new();
    let mut lattices: Vec<SurfaceLattice> = Vec::new();
    let on_site = || vec![(SmolStr::new("site"), SmolStr::new("sites"))];
    let site_op = |name: &SmolStr, algebra: GenAlgebra| {
        GenDecl::in_algebra(name.clone(), on_site(), hilbert_obj.clone(), algebra)
    };
    // An operator of which Core knows no algebra.
    let opaque_op = |name: &SmolStr, hermitian: bool| GenDecl {
        name: name.clone(),
        index_params: on_site(),
        dom: hilbert_obj.clone(),
        cod: hilbert_obj.clone(),
        hermitian,
        unitary: false,
        algebra: None,
    };
    let axes = [
        ("x", PauliAxis::X),
        ("y", PauliAxis::Y),
        ("z", PauliAxis::Z),
    ];

    for (_, item) in module.items.iter() {
        let Item::Given(g) = item else {
            continue;
        };
        match &g.identity {
            GivenIdentity::QubitField { on_sites, .. }
            | GivenIdentity::SpinField { on_sites, .. } => {
                active = true;
                let spin = match &g.identity {
                    GivenIdentity::SpinField { two_s, .. } => Some(*two_s),
                    _ => None,
                };
                for name in &g.names {
                    fields.insert(
                        name.clone(),
                        spin.map_or(SurfaceFieldKind::Qubit, |two_s| SurfaceFieldKind::Spin {
                            two_s,
                        }),
                    );
                    field_lattices.insert(name.clone(), on_sites.lattice.clone());
                    for (suffix, axis) in axes {
                        let gname = SmolStr::new(format!("{name}_{suffix}"));
                        field_lattices.insert(gname.clone(), on_sites.lattice.clone());
                        let decl = if spin.is_none_or(|two_s| two_s == 1) {
                            let family = name.clone();
                            site_op(&gname, GenAlgebra::Pauli { family, axis })
                        } else {
                            opaque_op(&gname, true)
                        };
                        theory.generators.insert(gname, decl);
                    }
                }
            }
            GivenIdentity::MajoranaField { on_sites } => {
                active = true;
                for name in &g.names {
                    fields.insert(name.clone(), SurfaceFieldKind::Majorana);
                    field_lattices.insert(name.clone(), on_sites.lattice.clone());
                    let family = name.clone();
                    theory
                        .generators
                        .insert(name.clone(), site_op(name, GenAlgebra::Majorana { family }));
                }
            }
            GivenIdentity::FermionField { on_sites } => {
                active = true;
                for name in &g.names {
                    fields.insert(name.clone(), SurfaceFieldKind::Fermion);
                    for (gname, dagger) in [
                        (name.clone(), false),
                        (SmolStr::new(format!("{name}_dag")), true),
                    ] {
                        field_lattices.insert(gname.clone(), on_sites.lattice.clone());
                        let family = name.clone();
                        let decl = site_op(&gname, GenAlgebra::Fermion { family, dagger });
                        theory.generators.insert(gname, decl);
                    }
                }
            }
            GivenIdentity::BosonField { on_sites, .. }
            | GivenIdentity::SpaceField { on_sites, .. }
            | GivenIdentity::ParafermionField { on_sites, .. } => {
                active = true;
                for name in &g.names {
                    fields.insert(name.clone(), SurfaceFieldKind::Opaque);
                    field_lattices.insert(name.clone(), on_sites.lattice.clone());
                    theory
                        .generators
                        .insert(name.clone(), opaque_op(name, false));
                }
            }
            GivenIdentity::Qudit { .. }
            | GivenIdentity::EdgeBasis { .. }
            | GivenIdentity::StringNet { .. } => {
                active = true;
                for name in &g.names {
                    fields.insert(name.clone(), SurfaceFieldKind::Opaque);
                    theory
                        .generators
                        .insert(name.clone(), opaque_op(name, false));
                }
            }
            GivenIdentity::Lattice(spec) => {
                active = true;
                for name in &g.names {
                    if !theory.objects.contains(name) {
                        theory.objects.push(name.clone());
                    }
                    lattices.push(SurfaceLattice::from_spec(name.clone(), spec));
                }
            }
            GivenIdentity::FusionCategory { category, .. } => {
                active = true;
                for name in &g.names {
                    if !theory.objects.contains(name) {
                        theory.objects.push(name.clone());
                    }
                }
                // An unknown category is reported where the declaration is checked.
                let FusionCatRef::Known(category) = category else {
                    continue;
                };
                let Ok(loops) = (host.mpo_loops)(category) else {
                    continue;
                };
                if theory.carrier.is_none() {
                    theory.carrier = Some(Carrier::Fusion(category.clone()));
                }
                for op in loops {
                    let algebra = GenAlgebra::MpoLoop {
                        category: category.clone(),
                        simple_index: op.simple_index,
                    };
                    let Some(decl) = theory.generators.get_mut(&op.name) else {
                        theory.generators.insert(
                            op.name.clone(),
                            GenDecl {
                                name: op.name,
                                index_params: vec![],
                                dom: hilbert_obj.clone(),
                                cod: hilbert_obj.clone(),
                                hermitian: op.hermitian,
                                unitary: op.unitary,
                                algebra: Some(algebra),
                            },
                        );
                        continue;
                    };
                    // `O_1` is the identity in every category. Any other name two categories
                    // share is ambiguous and belongs to neither.
                    if op.simple_index > 0 && decl.algebra.as_ref() != Some(&algebra) {
                        decl.algebra = None;
                        decl.hermitian &= op.hermitian;
                        decl.unitary &= op.unitary;
                    }
                }
            }
            GivenIdentity::TopoOrder { .. } | GivenIdentity::FiniteGroup { .. } => {
                active = true;
                for name in &g.names {
                    if !theory.objects.contains(name) {
                        theory.objects.push(name.clone());
                    }
                }
            }
            _ => {}
        }
    }

    for (_, item) in module.items.iter() {
        let d = match item {
            Item::Expand(exp) => {
                // Core can reason about a typed operator without assuming an
                // exact equation between its truncation and the original H.
                if let Some(op) = module
                    .types
                    .named_types
                    .get(&exp.name)
                    .and_then(|typed| typed.ty.op_in(&module.interner))
                {
                    active = true;
                    theory.generators.insert(
                        exp.name.clone(),
                        GenDecl {
                            name: exp.name.clone(),
                            index_params: vec![],
                            dom: hilbert_obj.clone(),
                            cod: hilbert_obj.clone(),
                            hermitian: op.herm == Herm::Herm,
                            unitary: false,
                            algebra: None,
                        },
                    );
                }
                continue;
            }
            Item::Define(d) => d,
            _ => continue,
        };
        // Numerical series and estimates have no Hilbert-space action.
        // Keep their coefficients and their error contract in the series IR.
        if module.types.named_types.get(&d.name).is_some_and(|typed| {
            matches!(typed.ty, weyl_types::Ty::Series { .. })
                || matches!(typed.ty, weyl_types::Ty::Scalar(_)) && !typed.err.is_exact()
        }) {
            continue;
        }
        active = true;
        let lowered = if d.index_param.is_none() && d.fn_params.is_empty() && !d.is_function {
            let ctx = SurfaceLowerCtx {
                hilbert: hilbert_obj.clone(),
                fields: &fields,
                field_lattices: &field_lattices,
                lattices: &lattices,
                theory: &theory,
            };
            let mut env = Vec::new();
            lower_surface_expr(module, &ctx, d.body, &mut env, None, 0)
        } else {
            None
        };
        if let Some(term) = lowered {
            theory.defs.insert(d.name.clone(), term);
        } else {
            theory.generators.entry(d.name.clone()).or_insert_with(|| {
                let is_herm = module
                    .types
                    .named_types
                    .get(&d.name)
                    .and_then(|t| t.ty.op_in(&module.interner))
                    .is_some_and(|op| op.herm == Herm::Herm)
                    || module.hamiltonian.as_ref().is_some_and(|h| h == &d.name);
                GenDecl {
                    name: d.name.clone(),
                    index_params: if d.index_param.is_some() {
                        on_site()
                    } else {
                        vec![]
                    },
                    dom: hilbert_obj.clone(),
                    cod: hilbert_obj.clone(),
                    hermitian: is_herm,
                    unitary: false,
                    algebra: None,
                }
            });
        }
    }

    use crate::ModelFamily;
    let model_theory = match module.family {
        ModelFamily::Hamiltonian | ModelFamily::DoubleCylinder(_) => false,
        ModelFamily::Gauge(_)
        | ModelFamily::Cohomology(_)
        | ModelFamily::StringNet(_)
        | ModelFamily::Tensor(_) => true,
    };
    if model_theory || !module.modular_orders.is_empty() {
        active = true;
        for name in module.modular_orders.keys() {
            if !theory.objects.contains(name) {
                theory.objects.push(name.clone());
            }
        }
    }

    if !active {
        return None;
    }
    if !theory.objects.contains(&hilbert) {
        theory.objects.push(hilbert);
    }
    Some(theory)
}

fn lower_obj(ast: &CoreObjAst) -> Obj {
    match ast {
        CoreObjAst::Unit => Obj::Unit,
        CoreObjAst::Named(n) => Obj::Named(n.clone()),
        CoreObjAst::Tensor(a, b) => Obj::tensor(lower_obj(a), lower_obj(b)),
        CoreObjAst::DirectSum(a, b) => {
            Obj::DirectSum(Box::new(lower_obj(a)), Box::new(lower_obj(b)))
        }
        CoreObjAst::Dual(a) => Obj::Dual(Box::new(lower_obj(a))),
        CoreObjAst::Hom(a, b) => Obj::hom(lower_obj(a), lower_obj(b)),
    }
}

fn lower_coeff(ast: &CoreCoeffAst) -> Coeff {
    match ast {
        CoreCoeffAst::Int(n) => Coeff::from_i64(*n),
        CoreCoeffAst::Frac(n, d) => {
            debug_assert!(*d != 0, "zero denominator rejected by parser");
            Coeff::CRat(CRational::ratio(*n, *d))
        }
        CoreCoeffAst::ImagUnit => Coeff::CRat(CRational::i()),
        CoreCoeffAst::Sym(s) => Coeff::sym(s.clone()),
        CoreCoeffAst::Conj(inner) => lower_coeff(inner).conj(),
        CoreCoeffAst::Neg(inner) => lower_coeff(inner).neg(),
        CoreCoeffAst::Mul(a, b) => lower_coeff(a).mul(&lower_coeff(b)),
    }
}

fn lower_index_arg(ast: &CoreIndexArgAst) -> IndexArg {
    match ast {
        CoreIndexArgAst::Name(n) => IndexArg::Name(n.clone()),
        CoreIndexArgAst::Int(k) => IndexArg::Int(*k),
        CoreIndexArgAst::Shift { base, delta } => IndexArg::Shift {
            base: base.clone(),
            delta: *delta,
        },
    }
}

fn lower_index_domain(ast: &CoreIndexDomainAst) -> IndexDomain {
    match ast {
        CoreIndexDomainAst::Named(n) => IndexDomain::Named(n.clone()),
        CoreIndexDomainAst::Range { start, end } => IndexDomain::Range {
            start: *start,
            end: *end,
        },
        CoreIndexDomainAst::Elements(elems) => {
            IndexDomain::Elements(elems.iter().map(lower_index_arg).collect())
        }
    }
}

/// A Core variable has no index slots. Reject the whole declaration rather than
/// erasing an index or resolving a shadowed generator of the same name.
fn checked_lowering<T>(
    result: Result<T, SmolStr>,
    span: Span,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(name) => {
            diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0201,
                    format!("cannot index bound variable `{name}`"),
                )
                .with_primary_label(span, "only generators take indices"),
            );
            None
        }
    }
}

fn lower_term(
    ast: &CoreTermAst,
    gen_names: &BTreeSet<SmolStr>,
    bound: &BTreeSet<SmolStr>,
) -> Result<CoreTerm, SmolStr> {
    let sub = |term| lower_term(term, gen_names, bound);
    Ok(match ast {
        CoreTermAst::Ident { name, indices } => {
            if bound.contains(name) {
                if !indices.is_empty() {
                    return Err(name.clone());
                }
                CoreTerm::Var(name.clone())
            } else if gen_names.contains(name) || !indices.is_empty() {
                CoreTerm::Gen {
                    name: name.clone(),
                    indices: indices.iter().map(lower_index_arg).collect(),
                }
            } else {
                CoreTerm::Var(name.clone())
            }
        }
        CoreTermAst::Lam {
            param,
            param_ty,
            body,
        } => {
            let mut next_bound = bound.clone();
            next_bound.insert(param.clone());
            CoreTerm::Lam {
                param: param.clone(),
                param_ty: lower_obj(param_ty),
                body: Box::new(lower_term(body, gen_names, &next_bound)?),
            }
        }
        CoreTermAst::App { func, arg } => CoreTerm::App {
            func: Box::new(sub(func)?),
            arg: Box::new(sub(arg)?),
        },
        CoreTermAst::Id(obj) => CoreTerm::Id(lower_obj(obj)),
        CoreTermAst::Zero { dom, cod } => CoreTerm::Zero {
            dom: lower_obj(dom),
            cod: lower_obj(cod),
        },
        CoreTermAst::Comp(a, b) => CoreTerm::comp(sub(a)?, sub(b)?),
        CoreTermAst::Tensor(a, b) => CoreTerm::tensor(sub(a)?, sub(b)?),
        CoreTermAst::Scale { coeff, body } => CoreTerm::scale(lower_coeff(coeff), sub(body)?),
        CoreTermAst::Add(a, b) => CoreTerm::plus(sub(a)?, sub(b)?),
        CoreTermAst::Sub(a, b) => {
            CoreTerm::plus(sub(a)?, CoreTerm::scale(Coeff::from_i64(-1), sub(b)?))
        }
        CoreTermAst::Neg(body) => CoreTerm::scale(Coeff::from_i64(-1), sub(body)?),
        CoreTermAst::Adj(body) => CoreTerm::adj(sub(body)?),
        CoreTermAst::Braid {
            left,
            right,
            inverse,
        } => CoreTerm::Braid {
            left: lower_obj(left),
            right: lower_obj(right),
            inverse: *inverse,
        },
        CoreTermAst::Eval(obj) => CoreTerm::Eval(lower_obj(obj)),
        CoreTermAst::Coeval(obj) => CoreTerm::Coeval(lower_obj(obj)),
        CoreTermAst::Trace { traced, body } => CoreTerm::trace(lower_obj(traced), sub(body)?),
        CoreTermAst::Sum {
            binder,
            domain,
            body,
        } => {
            let mut next_bound = bound.clone();
            next_bound.insert(binder.clone());
            CoreTerm::Sum {
                binder: binder.clone(),
                domain: lower_index_domain(domain),
                body: Box::new(lower_term(body, gen_names, &next_bound)?),
            }
        }
        CoreTermAst::Prod {
            binder,
            domain,
            body,
        } => {
            let mut next_bound = bound.clone();
            next_bound.insert(binder.clone());
            CoreTerm::Prod {
                binder: binder.clone(),
                domain: lower_index_domain(domain),
                body: Box::new(lower_term(body, gen_names, &next_bound)?),
            }
        }
    })
}

fn lower_gen_decl(g: &CoreGenDeclAst) -> GenDecl {
    let index_params = g
        .index_params
        .iter()
        .map(|p| (p.clone(), SmolStr::new("Index")))
        .collect();
    let (dom, cod) = (lower_obj(&g.dom), lower_obj(&g.cod));
    let Some(algebra) = &g.algebra else {
        return GenDecl {
            name: g.name.clone(),
            index_params,
            dom,
            cod,
            hermitian: g.hermitian,
            unitary: g.unitary,
            algebra: None,
        };
    };
    let algebra = match algebra.clone() {
        CoreGenAlgebraAst::Pauli { family, axis } => GenAlgebra::Pauli {
            family,
            axis: match axis {
                CoreAxisAst::X => PauliAxis::X,
                CoreAxisAst::Y => PauliAxis::Y,
                CoreAxisAst::Z => PauliAxis::Z,
            },
        },
        CoreGenAlgebraAst::Majorana { family } => GenAlgebra::Majorana { family },
        CoreGenAlgebraAst::Fermion { family, dagger } => GenAlgebra::Fermion { family, dagger },
    };
    let decl = GenDecl::in_algebra(g.name.clone(), index_params, dom, algebra);
    GenDecl {
        cod,
        hermitian: decl.hermitian || g.hermitian,
        unitary: decl.unitary || g.unitary,
        ..decl
    }
}

fn lower_rel_decl(
    r: &CoreRelDeclAst,
    gen_names: &BTreeSet<SmolStr>,
) -> Result<CoreRelation, SmolStr> {
    let empty = BTreeSet::new();
    Ok(CoreRelation {
        name: r.name.clone(),
        params: Vec::new(),
        lhs: lower_term(&r.lhs, gen_names, &empty)?,
        rhs: lower_term(&r.rhs, gen_names, &empty)?,
    })
}

fn lower_rule(r: &CoreRuleAst, gen_names: &BTreeSet<SmolStr>) -> Result<CoreRule, SmolStr> {
    let params: Vec<(SmolStr, Obj)> = r
        .params
        .iter()
        .map(|(n, o)| (n.clone(), lower_obj(o)))
        .collect();
    let bound: BTreeSet<SmolStr> = params.iter().map(|(n, _)| n.clone()).collect();
    let soundness = match &r.soundness {
        CoreSoundnessAst::Exact => RuleSoundness::Exact,
        CoreSoundnessAst::Assumed(label) => RuleSoundness::Assumed(label.clone()),
        CoreSoundnessAst::Approx(label) => RuleSoundness::Approx(Err {
            trunc: Trunc::exact(),
            epi: EpiKind::from_source(
                EpiSource::External(format!("approximate rule `{label}`")),
                EpiMethod::ConservativeBound,
            ),
        }),
    };
    Ok(CoreRule {
        name: r.name.clone(),
        params,
        lhs: lower_term(&r.lhs, gen_names, &bound)?,
        rhs: lower_term(&r.rhs, gen_names, &bound)?,
        soundness,
        bidirectional: r.bidirectional,
    })
}

fn lower_transform(tr: &CoreTransformAst) -> CoreTransform {
    let kind = match &tr.kind {
        CoreTransformKindAst::Condense { algebra } => TransformKind::Condense {
            algebra: algebra
                .iter()
                .map(|s| AlgebraSummand {
                    name: s.name.clone(),
                    multiplicity: s.multiplicity,
                })
                .collect(),
        },
        CoreTransformKindAst::Dual { map_name } => TransformKind::Dual {
            realization: map_name.clone(),
        },
        CoreTransformKindAst::Gauge { group_name } => TransformKind::Gauge {
            group: group_name.clone(),
        },
        CoreTransformKindAst::Realize { realization_name } => TransformKind::Realize {
            realization: realization_name.clone(),
        },
        CoreTransformKindAst::Custom { name } => TransformKind::UserFunctor {
            rules: vec![name.clone()],
        },
    };
    CoreTransform {
        name: tr.name.clone(),
        input_theory: tr.source_theory.clone(),
        output_theory: tr.target_theory.clone(),
        preconditions: Vec::new(),
        grade: Err::exact(),
        kind,
    }
}

fn lower_derive(d: &CoreDeriveAst, gen_names: &BTreeSet<SmolStr>) -> Result<CoreDerive, SmolStr> {
    let empty = BTreeSet::new();
    let steps = d
        .steps
        .iter()
        .map(|s| match s {
            CoreDeriveStepAst::Apply { rule } => DeriveStep::Apply(vec![rule.clone()]),
            CoreDeriveStepAst::Saturate {
                rules,
                all_rules,
                node_limit,
                iter_limit,
            } => DeriveStep::Saturate {
                rules: if *all_rules {
                    Vec::new()
                } else {
                    rules.clone()
                },
                node_limit: *node_limit,
                iter_limit: *iter_limit,
            },
            CoreDeriveStepAst::Normalize { carrier } => DeriveStep::Normalize {
                carrier: carrier.clone(),
            },
            CoreDeriveStepAst::Transform { name } => DeriveStep::Transform {
                name: name.clone(),
                args: BTreeMap::new(),
            },
            CoreDeriveStepAst::Realize { name } => DeriveStep::Transform {
                name: name.clone(),
                args: BTreeMap::new(),
            },
            CoreDeriveStepAst::Extract { metric } => DeriveStep::Extract {
                metric: match metric {
                    CoreCostMetricAst::AstSize => CostMetric::AstSize,
                    CoreCostMetricAst::MinCrossings => CostMetric::MinCrossings,
                    CoreCostMetricAst::MinTerms => CostMetric::MinTerms,
                },
            },
        })
        .collect();
    Ok(CoreDerive {
        name: d.name.clone(),
        theory: d.theory.clone().unwrap_or_default(),
        start: lower_term(&d.start, gen_names, &empty)?,
        steps,
    })
}

fn lower_realize(
    rz: &CoreRealizeAst,
    target_gens: &BTreeSet<SmolStr>,
) -> Result<CoreRealize, SmolStr> {
    let empty = BTreeSet::new();
    Ok(CoreRealize {
        name: rz.name.clone(),
        source_theory: rz.source_theory.clone(),
        target_theory: rz.target_theory.clone(),
        obj_map: rz
            .obj_map
            .iter()
            .map(|(k, v)| (k.clone(), lower_obj(v)))
            .collect(),
        gen_map: rz
            .gen_map
            .iter()
            .map(|(k, v)| Ok((k.clone(), lower_term(v, target_gens, &empty)?)))
            .collect::<Result<_, SmolStr>>()?,
    })
}

#[cfg(test)]
mod tests {
    use weyl_core::{Coeff, CoreTerm};

    use weyl_syntax::{DiagCode, FileId, parse};

    use crate::elaborate;

    #[test]
    fn lowers_and_typechecks_core_theory_rules_and_realization() {
        let src = "\
theory Fib {
    obj 1, tau
    gen v : tau * tau -> tau
    rule bubble : adj(v) ; v ~> scale(phi_inv, id(tau)) @ exact
    derive d from adj(v) ; v {
        saturate(bubble, limit = 10)
        normalize(monoidal)
        extract(min_size)
    }
}

theory Lattice {
    obj Q
    gen M : Q * Q -> Q
    rel m_bubble : adj(M) ; M = scale(phi_inv, id(Q))
}

realize R : Fib -> Lattice {
    obj tau => Q
    gen v => M
}
";
        let parsed = parse(src, FileId(0));
        assert!(parsed.is_ok(), "{:?}", parsed.diagnostics);
        let elab = elaborate(&parsed.syntax(), FileId(0));
        assert!(elab.diagnostics.is_empty(), "{:?}", elab.diagnostics);
        assert!(elab.module.core.theories.contains_key("Fib"));
        assert!(elab.module.core.theories.contains_key("Lattice"));
        assert_eq!(elab.module.core.global_derives.len(), 1);
        assert_eq!(elab.module.core.global_realizations.len(), 1);
    }

    #[test]
    fn indexing_bound_variables_never_erases_indices_or_selects_a_shadowed_generator() {
        let src = "
theory T {
    obj Q
    gen f[i] : Q -> Q
    def bad := fn (f : End(Q)) => f[0] - f[1]
    rule bad_rule(x : End(Q)) : x ~> x[1]
    def bad_sum := sum(i in {0, 1}) i[0]
    def good := fn (f : End(Q)) => f
    def good_sum := sum(i in {0, 1}) f[i]
}
";
        let parsed = parse(src, FileId(0));
        assert!(parsed.is_ok(), "{:?}", parsed.diagnostics);
        let elab = elaborate(&parsed.syntax(), FileId(0));
        for name in ["f", "x", "i"] {
            assert!(
                elab.diagnostics.iter().any(|d| d
                    .message
                    .contains(&format!("cannot index bound variable `{name}`"))),
                "{:?}",
                elab.diagnostics
            );
        }
        assert_eq!(elab.diagnostics.len(), 3, "{:?}", elab.diagnostics);
        let theory = &elab.module.core.theories["T"];
        assert!(theory.rules.is_empty());
        assert_eq!(theory.defs.len(), 2);
        assert!(
            matches!(&theory.defs["good"], CoreTerm::Lam {body, ..} if matches!(body.as_ref(), CoreTerm::Var(_)))
        );
        assert!(
            matches!(&theory.defs["good_sum"], CoreTerm::Sum {body, ..} if matches!(body.as_ref(), CoreTerm::Gen { indices, .. } if indices.len() == 1))
        );
    }

    #[test]
    fn standalone_rules_require_a_theory_and_use_its_checker() {
        let check = |src: &str| {
            let parsed = parse(src, FileId(0));
            assert!(parsed.is_ok(), "{:?}", parsed.diagnostics);
            elaborate(&parsed.syntax(), FileId(0))
        };
        let missing = check(
            "rule bad : id(A) ~> id(B) @ exact
",
        );
        assert!(
            missing
                .diagnostics
                .iter()
                .any(|d| d.message.contains("[C0208]")),
            "{:?}",
            missing.diagnostics
        );
        assert!(missing.module.core.has_declared_items());
        assert!(weyl_core::check_module(&missing.module.core).is_err());

        let scoped = check(
            "theory T {
    obj A, B
}
rule bad in T : id(A) ~> id(B) @ exact
",
        );
        assert!(
            scoped
                .diagnostics
                .iter()
                .any(|d| d.message.contains("[C0201]")),
            "{:?}",
            scoped.diagnostics
        );
        let conflict = check(
            "theory T {
    obj A
    rule bad in U : id(A) ~> id(A)
}
",
        );
        assert!(
            conflict
                .diagnostics
                .iter()
                .any(|d| d.message.contains("different theory")),
            "{:?}",
            conflict.diagnostics
        );
        let valid = check(
            "theory T {
    obj A
    gen g : A -> A
}
rule unit in T : g ; id(A) ~> g @ exact
",
        );
        assert!(valid.diagnostics.is_empty(), "{:?}", valid.diagnostics);
        assert_eq!(valid.module.core.theories["T"].rules.len(), 1);
    }

    #[test]
    fn rejects_ill_typed_core_rule_during_elaboration() {
        let src = "\
theory Fib {
    obj tau
    gen v : tau * tau -> tau
    rule bad : v ~> id(tau)
}
";
        let parsed = parse(src, FileId(0));
        assert!(parsed.is_ok(), "{:?}", parsed.diagnostics);
        let elab = elaborate(&parsed.syntax(), FileId(0));
        assert!(
            elab.diagnostics.iter().any(|d| d.code == DiagCode::E0201),
            "expected E0201 for ill-typed rule, got {:?}",
            elab.diagnostics
        );
    }

    #[test]
    fn bridges_surface_model_into_core_surface_theory() {
        let src = "\
given Λ : open chain of 4 sites
given σ : qubit on vertices(Λ)
define H ≔ Σ_i σˣ_i
claim H : Hermitian

theory AbstractZ2 {
    obj X
    gen h : X -> X Hermitian
}

realize Bridge : AbstractZ2 -> SurfaceModel {
    obj X => Hilbert
    gen h => H
}
";
        let parsed = parse(src, FileId(0));
        assert!(parsed.is_ok(), "{:?}", parsed.diagnostics);
        let elab = elaborate(&parsed.syntax(), FileId(0));
        assert!(elab.diagnostics.is_empty(), "{:?}", elab.diagnostics);
        assert!(elab.module.core.theories.contains_key("SurfaceModel"));
        assert!(elab.module.core.theories.contains_key("AbstractZ2"));

        for (second, reason) in [
            (
                "theory SurfaceModel {\n    obj X\n}\n",
                "declared fields and models",
            ),
            ("theory AbstractZ2 {\n    obj Y\n}\n", "already declared"),
        ] {
            let parsed = parse(&format!("{src}\n{second}"), FileId(0));
            let elab = elaborate(&parsed.syntax(), FileId(0));
            assert!(
                elab.diagnostics.iter().any(|d| d.message.contains(reason)),
                "{:?}",
                elab.diagnostics
            );
        }
    }

    #[test]
    fn a_declared_i_is_not_the_imaginary_unit_in_the_surface_theory() {
        for (declaration, coefficient) in [
            ("", Coeff::imag_unit()),
            ("given i : energy", Coeff::sym("i")),
        ] {
            let src = format!(
                "
given Λ : ring of 4 sites
given σ : qubit on vertices(Λ)
{declaration}
define A ≔ i σˣ_1
"
            );
            let parsed = parse(&src, FileId(0));
            let elab = elaborate(&parsed.syntax(), FileId(0));
            assert!(elab.diagnostics.is_empty(), "{:?}", elab.diagnostics);
            let CoreTerm::Scale { coeff, .. } =
                &elab.module.core.theories["SurfaceModel"].defs["A"]
            else {
                panic!("{:?}", elab.module.core.theories["SurfaceModel"].defs["A"]);
            };
            assert_eq!(*coeff, coefficient);
        }
    }
}
