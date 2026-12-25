//! Lowering from `weyl-syntax::ast::core` and surface `HirModule` declarations into the
//! single authoritative `weyl_core::CoreModule`, followed by static type/grade checking.

use std::collections::{BTreeMap, BTreeSet};

use smol_str::SmolStr;
use weyl_canonical::CRational;
use weyl_core::{
    BulkCarrier, Coeff, CondensationSector, CoreDerive, CoreModule, CoreRealize, CoreRelation,
    CoreRule, CoreTerm, CoreTheory, CoreTransform, CostMetric, DeriveStep, DualityKind, GenDecl,
    IndexArg, IndexDomain, Obj, RuleSoundness, TransformKind, check_module_with_prover,
};
use weyl_syntax::ast::core::{
    CoreBulkCarrierAst, CoreCoeffAst, CoreCondenseSectorAst, CoreCostMetricAst, CoreDeriveAst,
    CoreDeriveStepAst, CoreDualityKindAst, CoreGenDeclAst, CoreIndexArgAst, CoreIndexDomainAst,
    CoreItemAst, CoreObjAst, CoreRealizeAst, CoreRelDeclAst, CoreRuleAst, CoreSoundnessAst,
    CoreTermAst, CoreTheoryAst, CoreTransformAst, CoreTransformKindAst, read_core_items,
};
use weyl_syntax::{DiagCode, Diagnostic, FileId, Span, SyntaxNode};
use weyl_types::{EpiKind, EpiMethod, EpiSource, Err, Trunc};

use crate::hir::{GivenIdentity, HirModule, Item};

/// Lower explicit Core declarations and surface model projections into `module.core`,
/// then validate every declared Core theory, rule, derivation, and realization.
pub fn elaborate_core_items(
    root: &SyntaxNode,
    file: FileId,
    module: &mut HirModule,
    diagnostics: &mut Vec<Diagnostic>,
    prove_equiv: &weyl_core::ExactEquivProver<'_>,
) {
    let (items, _syntax_diags) = read_core_items(root, file);

    let mut core = CoreModule::default();

    // Synthesize a unified CoreTheory view of the host surface model (when declared),
    // bridging all 5 physical/topological surface model families into Core Weyl.
    if let Some(surface_theory) = synthesize_surface_theory(module) {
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
        let mut theory = CoreTheory {
            name: raw.name.clone(),
            bulk_carrier: raw.bulk_carrier.as_ref().map(|c| match c {
                CoreBulkCarrierAst::DrinfeldCyclic(n) => BulkCarrier::DrinfeldCyclic(*n),
                CoreBulkCarrierAst::DrinfeldTwistedCyclic {
                    order,
                    cocycle_class,
                } => BulkCarrier::DrinfeldTwistedCyclic {
                    order: *order,
                    cocycle_class: *cocycle_class,
                },
                CoreBulkCarrierAst::DrinfeldSymmetric(n) => BulkCarrier::DrinfeldSymmetric(*n),
            }),
            ..Default::default()
        };

        for base_name in &raw.extends {
            if let Some(base) = core.theories.get(base_name) {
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
            let body = lower_term(&def.body, &gen_names, &BTreeSet::new());
            theory.defs.insert(def.name, body);
        }
        for rel in raw.relations {
            theory.relations.push(lower_rel_decl(&rel, &gen_names));
        }
        for rule in raw.rules {
            item_spans.insert(rule.name.to_string(), rule.span);
            theory.rules.push(lower_rule(&rule, &gen_names));
        }
        for tr in raw.transforms {
            item_spans.insert(tr.name.to_string(), tr.span);
            let lowered = lower_transform(&tr);
            theory.transforms.push(lowered.clone());
            core.global_transforms.push(lowered);
        }
        for d in raw.derives {
            item_spans.insert(d.name.to_string(), d.span);
            let mut lowered = lower_derive(&d, &gen_names);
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
            let lowered = lower_realize(&rz, &target_gens);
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
                theory.rules.push(lower_rule(&rule, &gen_names));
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
            core.global_rules.push(lower_rule(&rule, &BTreeSet::new()));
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
        core.global_derives.push(lower_derive(&d, &gen_names));
    }

    for rz in standalone_realizations {
        let target_gens = core
            .theories
            .get(&rz.target_theory)
            .map(|t| t.generators.keys().cloned().collect::<BTreeSet<_>>())
            .unwrap_or_default();
        core.global_realizations
            .push(lower_realize(&rz, &target_gens));
    }

    // Authoritative static checking of the entire Core module.
    if let Err(errors) = check_module_with_prover(&core, Some(prove_equiv)) {
        for err in errors {
            let span = item_spans
                .iter()
                .find_map(|(name, sp)| err.message.contains(name.as_str()).then_some(*sp))
                .unwrap_or_else(|| root.span(file));
            diagnostics.push(
                Diagnostic::error(DiagCode::E0201, format!("[{}] {}", err.code, err.message))
                    .with_primary_label(span, "core calculus check failed"),
            );
        }
    }

    module.core = core;
}

/// Project declared surface physical/topological models into a unified `SurfaceModel` CoreTheory.
fn synthesize_surface_theory(module: &HirModule) -> Option<CoreTheory> {
    let mut theory = CoreTheory {
        name: SmolStr::new("SurfaceModel"),
        ..Default::default()
    };
    let hilbert = SmolStr::new("Hilbert");
    let hilbert_obj = Obj::named(hilbert.clone());
    let mut active = false;

    for (_, item) in module.items.iter() {
        match item {
            Item::Given(g) => match &g.identity {
                GivenIdentity::FermionField { .. }
                | GivenIdentity::BosonField { .. }
                | GivenIdentity::MajoranaField { .. }
                | GivenIdentity::SpaceField { .. }
                | GivenIdentity::SpinField { .. }
                | GivenIdentity::ParafermionField { .. }
                | GivenIdentity::QubitField { .. }
                | GivenIdentity::Qudit { .. }
                | GivenIdentity::EdgeBasis { .. }
                | GivenIdentity::StringNet { .. } => {
                    active = true;
                    for name in &g.names {
                        theory.generators.insert(
                            name.clone(),
                            GenDecl {
                                name: name.clone(),
                                index_params: vec![(SmolStr::new("site"), SmolStr::new("sites"))],
                                dom: hilbert_obj.clone(),
                                cod: hilbert_obj.clone(),
                                hermitian: false,
                                unitary: false,
                            },
                        );
                    }
                }
                GivenIdentity::Lattice(_)
                | GivenIdentity::TopoOrder { .. }
                | GivenIdentity::FusionCategory { .. }
                | GivenIdentity::FiniteGroup { .. } => {
                    active = true;
                    for name in &g.names {
                        if !theory.objects.contains(name) {
                            theory.objects.push(name.clone());
                        }
                    }
                }
                _ => {}
            },
            Item::Define(d) => {
                active = true;
                theory.generators.entry(d.name.clone()).or_insert_with(|| {
                    let is_herm = module.hamiltonian.as_ref().is_some_and(|h| h == &d.name);
                    GenDecl {
                        name: d.name.clone(),
                        index_params: vec![],
                        dom: hilbert_obj.clone(),
                        cod: hilbert_obj.clone(),
                        hermitian: is_herm,
                        unitary: false,
                    }
                });
            }
            _ => {}
        }
    }

    if module.gauge.is_some()
        || module.cohomology.is_some()
        || module.string_net.is_some()
        || module.tensor.is_some()
        || !module.modular_orders.is_empty()
    {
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

fn lower_term(
    ast: &CoreTermAst,
    gen_names: &BTreeSet<SmolStr>,
    bound: &BTreeSet<SmolStr>,
) -> CoreTerm {
    match ast {
        CoreTermAst::Ident { name, indices } => {
            if !bound.contains(name) && (gen_names.contains(name) || !indices.is_empty()) {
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
                body: Box::new(lower_term(body, gen_names, &next_bound)),
            }
        }
        CoreTermAst::App { func, arg } => CoreTerm::App {
            func: Box::new(lower_term(func, gen_names, bound)),
            arg: Box::new(lower_term(arg, gen_names, bound)),
        },
        CoreTermAst::Id(obj) => CoreTerm::Id(lower_obj(obj)),
        CoreTermAst::Zero { dom, cod } => CoreTerm::Zero {
            dom: lower_obj(dom),
            cod: lower_obj(cod),
        },
        CoreTermAst::Comp(a, b) => CoreTerm::comp(
            lower_term(a, gen_names, bound),
            lower_term(b, gen_names, bound),
        ),
        CoreTermAst::Tensor(a, b) => CoreTerm::tensor(
            lower_term(a, gen_names, bound),
            lower_term(b, gen_names, bound),
        ),
        CoreTermAst::Scale { coeff, body } => {
            CoreTerm::scale(lower_coeff(coeff), lower_term(body, gen_names, bound))
        }
        CoreTermAst::Add(a, b) => CoreTerm::plus(
            lower_term(a, gen_names, bound),
            lower_term(b, gen_names, bound),
        ),
        CoreTermAst::Sub(a, b) => CoreTerm::plus(
            lower_term(a, gen_names, bound),
            CoreTerm::scale(Coeff::from_i64(-1), lower_term(b, gen_names, bound)),
        ),
        CoreTermAst::Neg(body) => {
            CoreTerm::scale(Coeff::from_i64(-1), lower_term(body, gen_names, bound))
        }
        CoreTermAst::Adj(body) => CoreTerm::adj(lower_term(body, gen_names, bound)),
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
        CoreTermAst::Trace { traced, body } => {
            CoreTerm::trace(lower_obj(traced), lower_term(body, gen_names, bound))
        }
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
                body: Box::new(lower_term(body, gen_names, &next_bound)),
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
                body: Box::new(lower_term(body, gen_names, &next_bound)),
            }
        }
    }
}

fn lower_gen_decl(g: &CoreGenDeclAst) -> GenDecl {
    GenDecl {
        name: g.name.clone(),
        index_params: g
            .index_params
            .iter()
            .map(|p| (p.clone(), SmolStr::new("Index")))
            .collect(),
        dom: lower_obj(&g.dom),
        cod: lower_obj(&g.cod),
        hermitian: g.hermitian,
        unitary: g.unitary,
    }
}

fn lower_rel_decl(r: &CoreRelDeclAst, gen_names: &BTreeSet<SmolStr>) -> CoreRelation {
    let empty = BTreeSet::new();
    CoreRelation {
        name: r.name.clone(),
        params: Vec::new(),
        lhs: lower_term(&r.lhs, gen_names, &empty),
        rhs: lower_term(&r.rhs, gen_names, &empty),
    }
}

fn lower_rule(r: &CoreRuleAst, gen_names: &BTreeSet<SmolStr>) -> CoreRule {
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
    CoreRule {
        name: r.name.clone(),
        params,
        lhs: lower_term(&r.lhs, gen_names, &bound),
        rhs: lower_term(&r.rhs, gen_names, &bound),
        soundness,
        bidirectional: r.bidirectional,
    }
}

fn lower_transform(tr: &CoreTransformAst) -> CoreTransform {
    let kind = match &tr.kind {
        CoreTransformKindAst::Condense { algebra, sector } => TransformKind::Condense {
            algebra: SmolStr::from(
                algebra
                    .iter()
                    .map(SmolStr::as_str)
                    .collect::<Vec<_>>()
                    .join("+"),
            ),
            sector: match sector {
                CoreCondenseSectorAst::ElectricDirichlet {
                    has_vacuum,
                    distinct_anyons,
                    named_algebra,
                } => CondensationSector::ElectricDirichlet {
                    has_vacuum: *has_vacuum,
                    distinct_anyons: *distinct_anyons,
                    named_algebra: *named_algebra,
                },
                CoreCondenseSectorAst::MagneticNeumann {
                    has_vacuum,
                    distinct_anyons,
                    named_algebra,
                } => CondensationSector::MagneticNeumann {
                    has_vacuum: *has_vacuum,
                    distinct_anyons: *distinct_anyons,
                    named_algebra: *named_algebra,
                },
                CoreCondenseSectorAst::FermionicObstructed => {
                    CondensationSector::FermionicObstructed
                }
                CoreCondenseSectorAst::MutuallyNonLocal => CondensationSector::MutuallyNonLocal,
                CoreCondenseSectorAst::DoubleSemionBoson {
                    has_vacuum,
                    distinct_anyons,
                } => CondensationSector::DoubleSemionBoson {
                    has_vacuum: *has_vacuum,
                    distinct_anyons: *distinct_anyons,
                },
                CoreCondenseSectorAst::DoubleSemionObstructed => {
                    CondensationSector::DoubleSemionObstructed
                }
                CoreCondenseSectorAst::Unrecognized => CondensationSector::Unrecognized,
            },
        },
        CoreTransformKindAst::Dual { map_name, kind } => TransformKind::Dual {
            duality: map_name.clone(),
            kind: match kind {
                CoreDualityKindAst::ElectromagneticSwap => DualityKind::ElectromagneticSwap,
                CoreDualityKindAst::SymmetricGauging => DualityKind::SymmetricGauging,
                CoreDualityKindAst::Custom => DualityKind::Custom,
            },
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

fn lower_derive(d: &CoreDeriveAst, gen_names: &BTreeSet<SmolStr>) -> CoreDerive {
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
    CoreDerive {
        name: d.name.clone(),
        theory: d.theory.clone().unwrap_or_default(),
        start: lower_term(&d.start, gen_names, &empty),
        steps,
    }
}

fn lower_realize(rz: &CoreRealizeAst, target_gens: &BTreeSet<SmolStr>) -> CoreRealize {
    let empty = BTreeSet::new();
    CoreRealize {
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
            .map(|(k, v)| (k.clone(), lower_term(v, target_gens, &empty)))
            .collect(),
    }
}

#[cfg(test)]
mod tests {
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
    }
}
