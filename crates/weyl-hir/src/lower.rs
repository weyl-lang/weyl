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

/// Deterministically lower a typed [`HirModule`] to `(SirModel, DeriveGraph)`.
pub fn lower_to_sir(hir: &HirModule) -> (SirModel, DeriveGraph) {
    let mut lattice_name = SmolStr::new("Λ");
    let mut lattice_desc = String::new();
    let mut boundaries = Vec::new();
    let mut topo = None;

    for (_, item) in hir.items.iter() {
        let Item::Given(g) = item else { continue };
        {
            match &g.identity {
                GivenIdentity::Lattice { description } => {
                    if let Some(n) = g.names.first() {
                        lattice_name = n.clone();
                    }
                    lattice_desc = description.clone();
                }
                GivenIdentity::Boundary {
                    termination,
                    description,
                    ..
                } => {
                    if let Some(n) = g.names.first() {
                        boundaries.push(BoundarySpec {
                            name: n.clone(),
                            kind: SmolStr::new(format!("{termination:?}").to_lowercase()),
                            description: description.clone(),
                        });
                    }
                }
                GivenIdentity::TopoOrder {
                    group_name,
                    excitations,
                } => {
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
                        group_name: group_name.clone(),
                        lagrangian_subgroups: lags,
                        excitations: excitations.clone(),
                    });
                }
                _ => {}
            }
        }
    }

    // Translation-invariant templates. The split into H₀ and V follows the `expand … of H
    // around H₀` declaration; without one, the conventional names are used.
    let theory = query::theory_of(hir);
    let (h0_terms, v_terms) = split_hamiltonian(hir);
    let dq = query::delta_q_table(hir, &hir.catalog, &theory, &h0_terms, &v_terms);
    let mut terms = Vec::new();
    for term in &h0_terms {
        push_templates(hir, term, true, &dq, &mut terms);
    }
    for term in &v_terms {
        push_templates(hir, term, false, &dq, &mut terms);
    }

    // Fermion terms have no Pauli template; their model is `SirModel::fermi`.
    if !hir.sw_models.is_empty() {
        terms.retain(|t| !t.local.factors.is_empty());
    }

    let model = SirModel {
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
    };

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
                if let Some(model) = hir.sw_models.iter().find(|m| m.name == exp.name) {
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
                let out_err = est
                    .targets
                    .first()
                    .and_then(|t| hir.types.named_types.get(t))
                    .map(|t| t.err.clone())
                    .unwrap_or_else(Err::exact);
                let est_node = graph.add_node(PassNode {
                    pass: SmolStr::new("series.dlog_pade"),
                    label: SmolStr::new(
                        est.targets
                            .iter()
                            .map(SmolStr::as_str)
                            .collect::<Vec<_>>()
                            .join(","),
                    ),
                    params: json!({
                        "source": est.source,
                        "method": est.method,
                        "var": est.var,
                    }),
                    out_err,
                    state: NodeState::Pending,
                });
                let src_node = produced_by
                    .get(&est.source)
                    .or_else(|| produced_by.get("H_eff"))
                    .copied()
                    .unwrap_or(model_node);
                graph.add_edge(src_node, est_node, ValueKind::Series);
                for t in &est.targets {
                    produced_by.insert(t.clone(), est_node);
                }
            }
            Item::Require(req) => match &req.kind {
                crate::hir::RequireKind::Known { target, trunc } => {
                    // Decided statically by the type checker; recorded so the gate is visible.
                    let gate = graph.add_node(PassNode {
                        pass: SmolStr::new("gate.truncation"),
                        label: SmolStr::new(format!("require_{target}")),
                        params: json!({ "target": target, "required": trunc.to_string() }),
                        out_err: Err::exact(),
                        state: NodeState::Done,
                    });
                    let src = produced_by.get(target).copied().unwrap_or(model_node);
                    graph.add_edge(src, gate, ValueKind::Verdict);
                }
                crate::hir::RequireKind::Uncertainty {
                    target,
                    threshold,
                    otherwise,
                } => {
                    // Runtime threshold gate on the measured uncertainty.
                    let gate = graph.add_node(PassNode {
                        pass: SmolStr::new("gate.uncertainty"),
                        label: SmolStr::new(format!("require_{target}")),
                        params: json!({
                            "target": target,
                            "threshold": threshold,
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
                crate::hir::RequireKind::Raw => {}
            },
            Item::Compare(cmp) => {
                let pass_name = if hir.sw_models.iter().any(|m| m.name == cmp.target) {
                    "oracle.sw_spectrum"
                } else if cmp.reference.to_lowercase().contains("free fermion") {
                    "oracle.free_fermion"
                } else if cmp
                    .reference
                    .to_lowercase()
                    .contains("exact diagonalization")
                {
                    "oracle.ed"
                } else {
                    "oracle.check"
                };
                let cmp_node = graph.add_node(PassNode {
                    pass: SmolStr::new(pass_name),
                    label: SmolStr::new(format!("compare_{}", cmp.target)),
                    params: json!({
                        "target": cmp.target,
                        "reference": cmp.reference,
                        "raw": cmp.raw,
                    }),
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

/// Split the model Hamiltonian into unperturbed and perturbation terms.
fn split_hamiltonian(hir: &HirModule) -> (Vec<HamTerm>, Vec<HamTerm>) {
    let ref_name = |id: ExprId| match &hir.exprs[id] {
        Expr::Ref { name, .. } => Some(name.clone()),
        _ => None,
    };
    for (_, item) in hir.items.iter() {
        let Item::Expand(exp) = item else { continue };
        let (Some(target), Some(around)) = (ref_name(exp.target), ref_name(exp.around)) else {
            continue;
        };
        let h0 = query::ham_terms(hir, &around);
        let v = query::ham_terms(hir, &target)
            .into_iter()
            .filter(|t| !h0.iter().any(|u| u.body == t.body))
            .collect();
        return (h0, v);
    }
    // Without an `expand … around H₀`, nothing is declared unperturbed.
    let v = query::model_hamiltonian(hir)
        .map(|h| query::ham_terms(hir, &h))
        .unwrap_or_default();
    (Vec::new(), v)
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
    let coeff = query::coeff_poly(hir, term)
        .unwrap_or_else(|| ParamPoly::constant(Rational::from_i64(term.sign)));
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
    let domain = term
        .domain
        .clone()
        .or_else(|| family.and_then(|f| family_domain(hir, &f.base)));
    let placements: Vec<(RegionClassId, Option<weyl_types::PauliGrade>)> = match family {
        Some(fam) => fam
            .templates
            .iter()
            .map(|(region, grade)| (*region, Some(grade.clone())))
            .collect(),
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
            coeff: coeff.clone(),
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
