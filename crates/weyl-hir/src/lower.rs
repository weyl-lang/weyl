//! Deterministic `HIR → SIR` lowering.
//!
//! Translates symbolic Hamiltonian definitions into translation-invariant [`TermTemplate`]s
//! and translates `expand`, `estimate`, and `compare` declarations into a topologically
//! ordered [`DeriveGraph`].

use rustc_hash::FxHashMap;
use serde_json::json;
use smol_str::SmolStr;
use weyl_num::Rational;
use weyl_topo::AnyonTheory;
use weyl_types::{Err, GradeSet, Herm, RegionClassId, Ty, Typed};

use crate::elaborate::get_op_ty;
use crate::hir::{DomainExpr, Expr, ExprId, GivenIdentity, HirModule, Item};
use crate::query::{self, HamTerm};
use crate::sir::{
    BoundarySpec, DeriveGraph, Geometry, LocalFactor, LocalOp, NodeId, NodeState, OrbitSpec,
    ParamPoly, PassNode, SirModel, TermTags, TermTemplate, TopoData, ValueKind,
};

/// Lower a specific `expand <expand_name> ≔ … of H around H₀` declaration to its own
/// [`SirModel`], so multi-expansion files never evaluate a second expansion against the
/// first expansion's Hamiltonian split.
pub fn lower_sir_for_expand(hir: &HirModule, expand_name: &str) -> SirModel {
    lower_sir_model(hir, Some(expand_name))
}

fn lower_sir_model(hir: &HirModule, expand_name: Option<&str>) -> SirModel {
    let mut lattice_name = SmolStr::new("Λ");
    let mut lattice_desc = String::new();
    let mut boundaries = Vec::new();
    let mut topo = None;

    for (_, item) in hir.items.iter() {
        let Item::Given(g) = item else { continue };
        match &g.identity {
            GivenIdentity::Lattice(spec) => {
                if let Some(n) = g.names.first() {
                    lattice_name = n.clone();
                }
                lattice_desc = spec.to_string();
            }
            GivenIdentity::Boundary {
                host,
                termination,
                dangling_edge_prefix,
                dangling_cell_index,
                position,
            } => {
                if let Some(n) = g.names.first() {
                    let mut description = match termination {
                        crate::hir::BoundaryTermination::Smooth => {
                            format!("smooth termination of {host}")
                        }
                        crate::hir::BoundaryTermination::Rough => format!("boundary of {host}"),
                    };
                    if let Some((axis, row)) = position {
                        description.push_str(&format!(" at {axis} = {row}"));
                    }
                    if let Some(edge) = dangling_edge_prefix {
                        description.push_str(&format!(" with dangling edges {edge}"));
                        if let Some(cell) = dangling_cell_index {
                            description.push_str(&format!("_{cell}"));
                        }
                    }
                    boundaries.push(BoundarySpec {
                        name: n.clone(),
                        kind: SmolStr::new(format!("{termination:?}").to_lowercase()),
                        description,
                    });
                }
            }
            GivenIdentity::TopoOrder { group, excitations } => {
                let group_name = GivenIdentity::topo_group_name(group);
                let theory = query::theory_of(hir);
                let double = theory.inner();
                let lags: Vec<Vec<String>> = double
                    .lagrangians()
                    .into_iter()
                    .map(|sub| {
                        sub.elements
                            .into_iter()
                            .map(|a| double.anyon_name(a).to_string())
                            .collect()
                    })
                    .collect();
                topo = Some(TopoData {
                    theory_name: SmolStr::new(format!("D({group_name})")),
                    group_name,
                    lagrangian_subgroups: lags,
                    excitations: excitations
                        .iter()
                        .map(|e| (e.anyon.clone(), e.detectors_text()))
                        .collect(),
                });
            }
            _ => {}
        }
    }

    // Translation-invariant templates. The split into H₀ and V follows the `expand … of H
    // around H₀` declaration; without one, the conventional names are used.
    let theory = query::theory_of(hir);
    let (h0_terms, v_terms, v_overrides) = split_hamiltonian_for(hir, expand_name);
    let dq = query::delta_q_table(hir, &hir.catalog, &theory, &h0_terms, &v_terms);
    let mut terms = Vec::new();
    for term in &h0_terms {
        push_templates(hir, term, None, true, &dq, &mut terms);
    }
    for (term, override_coeff) in v_terms.iter().zip(v_overrides) {
        push_templates(hir, term, override_coeff, false, &dq, &mut terms);
    }

    // Fermion terms have no Pauli template; their model is `SirModel::fermi`.
    if !hir.sw_models.is_empty() {
        terms.retain(|t| !t.local.factors.is_empty());
    }

    SirModel {
        duality: None,
        conserved_axes: vec![],
        name: hir
            .model_title
            .clone()
            .unwrap_or_else(|| "unnamed_model".to_string()),
        geometry: Geometry {
            lattice_name,
            description: lattice_desc,
            boundaries,
        },
        terms,
        topo,
        fermi: hir.sw_models.clone(),
    }
}

/// Deterministically lower a typed [`HirModule`] to `(SirModel, DeriveGraph)`.
pub fn lower_to_sir(hir: &HirModule) -> (SirModel, DeriveGraph) {
    let model = lower_sir_model(hir, None);

    // Build topologically ordered DeriveGraph from `expand`, `estimate`, `compare`
    let mut graph = DeriveGraph::default();
    let mut produced_by: FxHashMap<SmolStr, NodeId> = FxHashMap::default();

    let model_node = graph.add_node(PassNode {
        pass: SmolStr::new("hir.lower_sir"),
        label: SmolStr::new("model"),
        params: json!({ "n_templates": model.terms.len() }),
        out_err: Err::exact(),
        state: NodeState::Done,
    });
    if let Some(h) = query::model_hamiltonian(hir) {
        produced_by.insert(h, model_node);
    }

    for (item_id, item) in hir.items.iter() {
        match item {
            Item::Expand(exp) => {
                let out_err = hir
                    .types
                    .get_item(item_id)
                    .map(|t| t.err.clone())
                    .unwrap_or_else(|| Err::perturbative(exp.primary_trunc.clone()));
                // A Schrieffer–Wolff expansion runs on the fermion cluster model the
                // elaborator built; it has no pCUT coefficient table and no cluster sum.
                if exp.method == crate::hir::ExpansionMethod::Sw {
                    let Some(model) = hir.sw_models.iter().find(|m| m.name == exp.name) else {
                        continue;
                    };
                    let sw_node = graph.add_node(PassNode {
                        pass: SmolStr::new("sw.expand"),
                        label: exp.name.clone(),
                        params: json!({
                            "method": exp.method,
                            "order": model.order,
                            "modes": model.modes.len(),
                        }),
                        out_err,
                        state: NodeState::Pending,
                    });
                    graph.add_edge(model_node, sw_node, ValueKind::Model);
                    produced_by.insert(exp.name.clone(), sw_node);
                    continue;
                }
                let coeffs_node = graph.add_node(PassNode {
                    pass: SmolStr::new("pcut.coeffs"),
                    label: SmolStr::new(format!("{}_coeffs", exp.name)),
                    params: json!({
                        "method": exp.method,
                        "trunc": exp.primary_trunc.to_string(),
                    }),
                    out_err: Err::exact(),
                    state: NodeState::Pending,
                });
                let eval_node = graph.add_node(PassNode {
                    pass: SmolStr::new("cluster.eval"),
                    label: exp.name.clone(),
                    params: json!({
                        "method": exp.method,
                        "trunc": exp.primary_trunc.to_string(),
                        "alt_trunc": exp.alt_trunc.as_ref().map(ToString::to_string),
                        "sector": exp.sector,
                        "zeroed": exp.zeroed,
                        "point": exp.point,
                        "integers": exp.integers,
                    }),
                    out_err,
                    state: NodeState::Pending,
                });
                graph.add_edge(model_node, coeffs_node, ValueKind::Model);
                graph.add_edge(model_node, eval_node, ValueKind::Model);
                graph.add_edge(coeffs_node, eval_node, ValueKind::Series);
                produced_by.insert(exp.name.clone(), eval_node);
            }
            Item::Define(d) => {
                // Track derived observables like `e₀`, `ω`, `Δ` that depend on `H_eff`
                if let Some(&eff_node) = produced_by.get("H_eff")
                    && let Some(Typed { err, .. }) = hir.types.get_item(item_id)
                    && !err.is_exact()
                {
                    produced_by.insert(d.name.clone(), eff_node);
                }
            }
            Item::Estimate(est) => {
                let names = est.qualified_targets();
                let out_err = names
                    .first()
                    .and_then(|t| hir.types.named_types.get(t))
                    .map(|t| t.err.clone())
                    .unwrap_or_else(Err::exact);
                let mut params = json!({
                    "source": est.source,
                    "method": est.method,
                    "targets": est.targets,
                    "var": est.var,
                });
                if let Some(point) = est.point_label() {
                    params["point"] = json!(point);
                    params["at"] = json!(
                        est.at
                            .iter()
                            .map(|(n, v)| json!([n, v.to_string()]))
                            .collect::<Vec<_>>()
                    );
                }
                let est_node = graph.add_node(PassNode {
                    pass: SmolStr::new("series.dlog_pade"),
                    label: SmolStr::new(match est.point_label() {
                        Some(point) => format!("{} @ {point}", est.targets.join(",")),
                        None => est.targets.join(","),
                    }),
                    params,
                    out_err,
                    state: NodeState::Pending,
                });
                let src_node = produced_by
                    .get(&est.source)
                    .or_else(|| produced_by.get("H_eff"))
                    .copied()
                    .unwrap_or(model_node);
                graph.add_edge(src_node, est_node, ValueKind::Series);
                for t in names {
                    produced_by.insert(t, est_node);
                }
            }
            Item::Require(req) => match &req.kind {
                crate::hir::RequireKind::Known { target, trunc } => {
                    let gate = graph.add_node(PassNode {
                        pass: SmolStr::new("gate.truncation"),
                        label: SmolStr::new(format!("require_{target}")),
                        params: json!({
                            "target": target, "required": trunc.to_string(),
                            "declared": hir.types.named_types.get(target).map(|t| t.err.trunc.to_string())
                        }),
                        out_err: Err::exact(),
                        state: NodeState::Pending,
                    });
                    let src = produced_by.get(target).copied().unwrap_or(model_node);
                    graph.add_edge(src, gate, ValueKind::Verdict);
                }
                crate::hir::RequireKind::Uncertainty {
                    target,
                    threshold,
                    otherwise,
                    ..
                } => {
                    // Runtime threshold gate on the measured uncertainty.
                    let gate = graph.add_node(PassNode {
                        pass: SmolStr::new("gate.uncertainty"),
                        label: SmolStr::new(format!("require_{target}")),
                        params: json!({
                            "target": target,
                            "threshold": threshold.value(),
                            "stated": threshold.to_string(),
                            "on_violation": if otherwise.is_some() { "fallback" } else { "error" },
                        }),
                        out_err: Err::exact(),
                        state: NodeState::Pending,
                    });
                    let src = produced_by.get(target).copied().unwrap_or(model_node);
                    graph.add_edge(src, gate, ValueKind::Estimate);
                    if let Some(action) = otherwise {
                        // The scheduler suspends the gated node and runs this instead.
                        let fallback = graph.add_node(PassNode {
                            pass: SmolStr::new("gate.fallback"),
                            label: SmolStr::new(format!("fallback_{target}")),
                            params: json!({ "action": action, "reruns": target }),
                            out_err: Err::exact(),
                            state: NodeState::Pending,
                        });
                        graph.add_edge(gate, fallback, ValueKind::Fallback);
                    }
                }
            },
            Item::Compare(cmp) => {
                use crate::hir::Reference;
                let sw = hir.sw_models.iter().any(|m| m.name == cmp.target);
                let pass_name = match &cmp.reference {
                    Reference::FreeFermions { .. } => "oracle.free_fermion",
                    Reference::ExactSpectrum | Reference::ExactDiagonalization(_) if sw => {
                        "oracle.sw_spectrum"
                    }
                    Reference::ExactDiagonalization(_) => "oracle.ed",
                    Reference::ExactSpectrum | Reference::Method { .. } => "oracle.check",
                };
                let mut params = json!({
                    "target": cmp.target,
                    "reference": cmp.reference.to_string(),
                    "order": cmp.order,
                });
                let pairs = |at: &[(SmolStr, crate::hir::PointValue)]| {
                    json!(
                        at.iter()
                            .map(|(n, v)| json!([n, v.to_string()]))
                            .collect::<Vec<_>>()
                    )
                };
                match &cmp.reference {
                    Reference::ExactSpectrum => {}
                    Reference::ExactDiagonalization(ed) => {
                        params["diagonalize"] = json!(true);
                        params["at"] = pairs(&ed.at);
                        let stated = |extent: &Option<crate::lattice::Extent>| match extent {
                            Some(crate::lattice::Extent::Symbol(symbol)) => ed
                                .sizes
                                .iter()
                                .find(|(name, _)| name == symbol)
                                .map(|(_, size)| *size),
                            _ => None,
                        };
                        if let Some(size) = stated(&hir.lattice.circumference) {
                            params["size_l"] = json!(size);
                        }
                        if let Some(size) = stated(&hir.lattice.height) {
                            params["height_w"] = json!(size);
                        }
                        params["sectors"] = json!(ed.sectors);
                        if let Some(precision) = ed.precision {
                            params["precision"] = json!(precision);
                        }
                    }
                    Reference::FreeFermions { zero_couplings } => {
                        params["zero_couplings"] = json!(zero_couplings);
                    }
                    Reference::Method { at, .. } => params["at"] = pairs(at),
                }
                let cmp_node = graph.add_node(PassNode {
                    pass: SmolStr::new(pass_name),
                    label: SmolStr::new(format!("compare_{}", cmp.target)),
                    params,
                    out_err: Err::exact(),
                    state: NodeState::Pending,
                });
                let src_node = produced_by.get(&cmp.target).copied().unwrap_or(model_node);
                graph.add_edge(model_node, cmp_node, ValueKind::Model);
                graph.add_edge(src_node, cmp_node, ValueKind::EffectiveOp);
            }
            _ => {}
        }
    }

    if hir
        .exprs
        .iter()
        .any(|(_, e)| matches!(e, Expr::Call { callee, .. } if callee == "spin_exchange"))
    {
        let node = graph.add_node(PassNode {
            pass: "sw.observables".into(),
            label: "spin exchange coefficients".into(),
            params: json!({}),
            out_err: Err::exact(),
            state: NodeState::Pending,
        });
        for m in &hir.sw_models {
            if let Some(source) = produced_by.get(&m.name) {
                graph.add_edge(*source, node, ValueKind::EffectiveOp);
            }
        }
    }
    (model, graph)
}

fn poly_sub(a: &ParamPoly, b: &ParamPoly) -> ParamPoly {
    let mut map: std::collections::BTreeMap<std::collections::BTreeMap<SmolStr, u32>, Rational> =
        std::collections::BTreeMap::new();
    for (m, c) in &a.terms {
        let slot = map.entry(m.clone()).or_insert_with(Rational::zero);
        *slot = slot.clone() + c.clone();
    }
    for (m, c) in &b.terms {
        let slot = map.entry(m.clone()).or_insert_with(Rational::zero);
        *slot = slot.clone() - c.clone();
    }
    ParamPoly {
        terms: map.into_iter().filter(|(_, c)| !c.is_zero()).collect(),
    }
}

fn poly_neg(p: &ParamPoly) -> ParamPoly {
    ParamPoly {
        terms: p
            .terms
            .iter()
            .map(|(m, c)| (m.clone(), -c.clone()))
            .collect(),
    }
}

/// Canonical structural identity of a Hamiltonian term body, independent of arena `ExprId`,
/// so `H₀ = Z` and `H = Z + x X` recognize that both occurrences of `Z` are the same operator.
#[derive(Debug, Clone, PartialEq, Eq)]
enum TermBodyKey {
    Family(SmolStr),
    Pauli(
        RegionClassId,
        weyl_canonical::Phase,
        std::collections::BTreeMap<(weyl_types::CellOffset, SmolStr), weyl_canonical::PauliAxis>,
    ),
    Expr(ExprId),
}

fn term_body_key(hir: &HirModule, term: &HamTerm) -> TermBodyKey {
    if let Expr::Ref { name, .. } = &hir.exprs[term.body]
        && let Some(fam) = query::family(hir, name)
    {
        return TermBodyKey::Family(fam.name.clone());
    }
    if query::product_contains_sum(hir, term.body) {
        return TermBodyKey::Expr(term.body);
    }
    let op_ty = get_op_ty(hir, term.body);
    let region = match &term.domain {
        Some(DomainExpr::Cells(b)) => hir.lattice.region_of(b),
        _ => None,
    }
    .or(op_ty.as_ref().map(|o| o.supp.region))
    .unwrap_or(RegionClassId(0));
    if let Some((phase, factors)) = query::pauli_expr_phase(hir, term.body) {
        return TermBodyKey::Pauli(region, phase, factors);
    }
    if let Some(op) = op_ty
        && let GradeSet::Single(g) = &op.reps.pauli
    {
        return TermBodyKey::Pauli(region, weyl_canonical::Phase::One, g.factors.clone());
    }
    TermBodyKey::Expr(term.body)
}

/// Split the model Hamiltonian into unperturbed and perturbation terms for either a specific
/// `expand <name>` declaration or the first `expand` declaration when `expand_name` is `None`.
fn split_hamiltonian_for(
    hir: &HirModule,
    expand_name: Option<&str>,
) -> (Vec<HamTerm>, Vec<HamTerm>, Vec<Option<ParamPoly>>) {
    let ref_name = |id: ExprId| match &hir.exprs[id] {
        Expr::Ref { name, .. } => Some(name.clone()),
        _ => None,
    };
    for (_, item) in hir.items.iter() {
        let Item::Expand(exp) = item else { continue };
        if expand_name.is_some_and(|n| exp.name != n) {
            continue;
        }
        let (Some(target), Some(around)) = (ref_name(exp.target), ref_name(exp.around)) else {
            continue;
        };
        // An operator that cannot be decomposed into terms is an elaboration error
        // (`E0301`), so a module that reaches lowering decomposes.
        let h0 = query::ham_terms(hir, &around).unwrap_or_default();
        let mut remaining: Vec<(HamTerm, TermBodyKey, Option<ParamPoly>)> =
            query::ham_terms(hir, &target)
                .unwrap_or_default()
                .into_iter()
                .map(|t| {
                    let key = term_body_key(hir, &t);
                    let p = query::coeff_poly(hir, &t);
                    (t, key, p)
                })
                .collect();
        // Compute V = H - H₀ by matching canonical operator keys and domains, subtracting
        // coefficients (and emitting -u into V when an H₀ term is absent from H).
        // Never treat two failed `None` polynomial conversions as equal.
        for u in &h0 {
            let u_key = term_body_key(hir, u);
            let u_poly = query::coeff_poly(hir, u);
            if let Some(u_p) = u_poly {
                if let Some(pos) = remaining.iter().position(|(t, t_key, t_poly)| {
                    *t_key == u_key
                        && t.domain == u.domain
                        && t.extra_domains == u.extra_domains
                        && t_poly.as_ref() == Some(&u_p)
                }) {
                    remaining.remove(pos);
                } else if let Some(pos) = remaining.iter().position(|(t, t_key, t_poly)| {
                    *t_key == u_key
                        && t.domain == u.domain
                        && t.extra_domains == u.extra_domains
                        && t_poly.is_some()
                }) {
                    let diff = poly_sub(remaining[pos].2.as_ref().expect("checked"), &u_p);
                    if diff.terms.is_empty() {
                        remaining.remove(pos);
                    } else {
                        remaining[pos].2 = Some(diff);
                    }
                } else {
                    remaining.push((u.clone(), u_key, Some(poly_neg(&u_p))));
                }
            } else if let Some(pos) = remaining.iter().position(|(t, t_key, _)| {
                *t_key == u_key
                    && t.domain == u.domain
                    && t.extra_domains == u.extra_domains
                    && t.sign == u.sign
                    && t.coeffs == u.coeffs
                    && t.recip_coeffs == u.recip_coeffs
            }) {
                remaining.remove(pos);
            }
        }
        let (v, overrides): (Vec<_>, Vec<_>) =
            remaining.into_iter().map(|(t, _, p)| (t, p)).unzip();
        return (h0, v, overrides);
    }
    // Without an `expand … around H₀`, nothing is declared unperturbed.
    let v = query::model_hamiltonian(hir)
        .and_then(|h| query::ham_terms(hir, &h).ok())
        .unwrap_or_default();
    let overrides = vec![None; v.len()];
    (Vec::new(), v, overrides)
}

/// Human name of a region class for a term summed over `domain`.
fn region_name(hir: &HirModule, region: RegionClassId, domain: Option<&DomainExpr>) -> SmolStr {
    if let Some(name) = hir.lattice.boundary_name(region) {
        return name.clone();
    }
    if region == crate::lattice::BOTTOM {
        return SmolStr::new("y=0");
    }
    if region == crate::lattice::TOP {
        return SmolStr::new("y=W");
    }
    let lat = &hir.lattice.name;
    match domain {
        Some(DomainExpr::Plaquettes(_)) => SmolStr::new(format!("bulk_plaquettes({lat})")),
        Some(DomainExpr::Vertices(_)) => SmolStr::new(format!("vertices({lat})")),
        Some(DomainExpr::Edges(_)) => SmolStr::new(format!("edges({lat})")),
        _ => lat.clone(),
    }
}

/// Emit the templates of one Hamiltonian term: one per region class in which its local
/// operator differs (a star has four edges in the bulk and three on a smooth boundary).
fn push_templates(
    hir: &HirModule,
    term: &HamTerm,
    coeff_override: Option<ParamPoly>,
    is_unperturbed: bool,
    dq: &query::DeltaQTable,
    out: &mut Vec<TermTemplate>,
) {
    // Only operators become templates.
    if !matches!(
        hir.types.get_expr(term.body).map(|t| &t.ty),
        Some(Ty::Ham(weyl_types::HamTy::Op(_))) | None
    ) {
        return;
    }
    let mut coeff = if !term.extra_domains.is_empty() {
        ParamPoly::linear(
            SmolStr::new(format!("__nested_sum_{}", term.name)),
            Rational::from_i64(term.sign),
        )
    } else {
        coeff_override
            .or_else(|| query::coeff_poly(hir, term))
            .unwrap_or_else(|| {
                // Never silently turn a non-polynomial coefficient (e.g. `Z / J` or `cos(θ) Z`)
                // into ±1; tag it with a distinct symbolic placeholder so downstream evaluators
                // fail closed instead of evaluating the wrong coupling.
                let label = if !term.recip_coeffs.is_empty() {
                    let denoms: Vec<String> = term
                        .recip_coeffs
                        .iter()
                        .map(|&id| crate::hir::format_expr(id, hir))
                        .collect();
                    format!("__nonpoly_recip_({})", denoms.join("*"))
                } else {
                    format!("__nonpoly_coeff_{}", term.name)
                };
                ParamPoly::linear(SmolStr::new(label), Rational::from_i64(term.sign))
            })
    };
    let op_ty = get_op_ty(hir, term.body);
    let herm = op_ty.as_ref().map(|o| o.herm).unwrap_or(Herm::Gen);

    let (allowed_delta_q, allowed_delta_q_sym) = if is_unperturbed {
        (vec![0], Vec::new())
    } else {
        let sym = dq.allowed.get(&term.name).cloned().unwrap_or_default();
        let ints: Option<Vec<i32>> = sym.iter().map(query::poly_as_int).collect();
        let mut ints = ints.unwrap_or_default();
        ints.sort_unstable();
        (ints, sym)
    };

    // (region, grade) placements: every region template of a family, or the term's own grade.
    let family = match &hir.exprs[term.body] {
        Expr::Ref { name, .. } => query::family(hir, name),
        _ => None,
    };
    let mut imaginary_pauli = false;
    if family.is_none()
        && let Some((phase, _)) = query::pauli_expr_phase(hir, term.body)
    {
        match phase {
            weyl_canonical::Phase::One => {}
            weyl_canonical::Phase::MinusOne => coeff = poly_neg(&coeff),
            weyl_canonical::Phase::I | weyl_canonical::Phase::MinusI => {
                imaginary_pauli = true;
            }
        }
    }
    let domain = term
        .domain
        .clone()
        .or_else(|| family.and_then(|f| family_domain(hir, &f.base)));
    let placements: Vec<(RegionClassId, Option<weyl_types::PauliGrade>)> = match family {
        Some(fam) => {
            let filter_region = match &term.domain {
                Some(DomainExpr::Cells(b)) => hir.lattice.region_of(b),
                _ => None,
            };
            fam.templates
                .iter()
                .filter(|(region, _)| filter_region.is_none_or(|r| **region == r))
                .map(|(region, grade)| (*region, Some(grade.clone())))
                .collect()
        }
        None => {
            let region = match &domain {
                Some(DomainExpr::Cells(b)) => hir.lattice.region_of(b),
                _ => None,
            }
            .or(op_ty.as_ref().map(|o| o.supp.region))
            .unwrap_or(RegionClassId(0));
            let grade = op_ty.as_ref().and_then(|o| match &o.reps.pauli {
                GradeSet::Single(g) => Some(g.clone()),
                GradeSet::Mixed(_) => None,
            });
            vec![(region, grade)]
        }
    };

    for (region, grade) in placements {
        // Never lower an unexpanded mixed Pauli grade (e.g. `(X_a + Z_a) Z_b`) or a product
        // containing an additive sum (e.g. `(X_a + X_a) Z_b`) silently as a unit/identity term.
        let is_unexpanded = imaginary_pauli
            || (family.is_none()
                && (op_ty
                    .as_ref()
                    .is_some_and(|o| matches!(o.reps.pauli, GradeSet::Mixed(_)))
                    || query::product_contains_sum(hir, term.body)));
        let term_coeff = if is_unexpanded {
            ParamPoly::linear(
                SmolStr::new(format!("__mixed_pauli_{}", term.name)),
                Rational::from_i64(term.sign),
            )
        } else {
            coeff.clone()
        };
        let factors: Vec<LocalFactor> = grade
            .iter()
            .flat_map(|g| g.factors.iter())
            .map(|((offset, sub), &axis)| LocalFactor {
                offset: *offset,
                sublattice: sub.clone(),
                axis,
            })
            .collect();
        // The template's operator type is the family's, specialized to this region.
        let template_ty = op_ty.clone().map(|mut o| {
            if let Some(g) = &grade {
                o.supp.sites = g.factors.keys().cloned().collect();
                o.reps.pauli = GradeSet::Single(g.clone());
            }
            o.supp.region = region;
            o
        });
        let axes = if region == RegionClassId(0) {
            vec![SmolStr::new("x"), SmolStr::new("y")]
        } else {
            vec![SmolStr::new("x")]
        };
        out.push(TermTemplate {
            name: term.name.clone(),
            coeff: term_coeff,
            local: LocalOp { factors },
            orbit: OrbitSpec {
                region_name: region_name(hir, region, domain.as_ref()),
                region_class: region,
                translation_axes: axes,
            },
            tags: TermTags {
                herm,
                is_unperturbed,
                op_ty: template_ty,
                allowed_delta_q: allowed_delta_q.clone(),
                allowed_delta_q_sym: allowed_delta_q_sym.clone(),
            },
        });
    }
}

/// Domain of the `for` clause of the definition named `base`.
fn family_domain(hir: &HirModule, base: &str) -> Option<DomainExpr> {
    hir.items.iter().find_map(|(_, item)| match item {
        Item::Define(d) if d.name == base => d.domain.clone(),
        _ => None,
    })
}
