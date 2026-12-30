//! Deterministic `HIR → SIR` lowering.
//!
//! Translates symbolic Hamiltonian definitions into translation-invariant [`TermTemplate`]s
//! and translates `expand`, `estimate`, and `compare` declarations into a topologically
//! ordered [`DeriveGraph`].

mod tilted;
pub(crate) use tilted::Tilt;

use std::collections::{BTreeMap, BTreeSet};

use rustc_hash::FxHashMap;
use serde_json::json;
use smol_str::SmolStr;
use weyl_group::AnyonTheory;
use weyl_num::Rational;
use weyl_types::{Err, GradeSet, Herm, RegionClassId, Ty};

use crate::elaborate::get_op_ty;
use crate::hir::{DefinitionForm, DomainExpr, Expr, ExprId, GivenIdentity, HirModule, Item};
use crate::query::{self, HamTerm};
use crate::sir::{
    BoundarySpec, DeriveGraph, ExactSystemKind, Geometry, LocalFactor, LocalOp, NodeId, NodeState,
    OrbitSpec, ParamPoly, PassNode, SirModel, SirSystem, SwModel, TermTags, TermTemplate, TopoData,
    ValueKind, poly_scale, poly_sub,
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

    let (cylinder, mut terms) = if let Some(spec) = hir.double_cylinder() {
        lattice_desc = format!(
            "D({}) cylinder, rough top, subgroup {:?}, J={}",
            spec.group.name, spec.subgroup, spec.j
        );
        (
            Some(crate::CylinderModel {
                group: spec.group.clone(),
                subgroup: spec.subgroup.clone(),
                bulk_gap: spec.j,
                x: spec.x.clone(),
                kappa: spec.kappa.clone(),
            }),
            Vec::new(),
        )
    } else {
        (None, lower_templates(hir, expand_name))
    };
    // Fermion terms have no Pauli template; their model is `SirModel::fermi`.
    if hir.sw_models().next().is_some() {
        terms.retain(|t| !t.local.factors.is_empty());
    }
    let fermi: Vec<SwModel> = hir.operator_pass_models().cloned().collect();
    let mut systems = Vec::new();
    if !terms.is_empty() {
        systems.push(SirSystem::PauliLattice);
    }
    for (index, m) in fermi.iter().enumerate() {
        systems.push(SirSystem::MixedCluster {
            index,
            name: m.name().clone(),
            method: *m.kind(),
            order: *m.order(),
        });
    }
    if let Some(cyl) = cylinder {
        systems.push(SirSystem::QuantumDoubleCylinder(cyl));
    }
    if let Some(gauge) = hir.gauge()
        && gauge.active
    {
        systems.push(SirSystem::Exact {
            kind: ExactSystemKind::Gauge,
            summary: format!(
                "group={}, {} def(s), {} claim(s), {} theorem(s)",
                gauge.names.group,
                gauge.defs.len(),
                gauge.claims.len(),
                gauge.theorems.len()
            ),
        });
    }
    if let Some(tensor) = hir.tensor()
        && tensor.active
    {
        systems.push(SirSystem::Exact {
            kind: ExactSystemKind::Tensor,
            summary: format!("{} tensor statement(s)", tensor.statements.len()),
        });
    }
    if let Some(net) = hir.string_net()
        && net.active
    {
        let summary = net.hamiltonian.as_ref().map_or_else(
            || "string-net".to_string(),
            |h| format!("{} ({}x{} torus)", h.name, h.circumference, h.height),
        );
        systems.push(SirSystem::Exact {
            kind: ExactSystemKind::StringNet,
            summary,
        });
    }
    if let Some(coh) = hir.cohomology()
        && coh.active
    {
        systems.push(SirSystem::Exact {
            kind: ExactSystemKind::Cohomology,
            summary: format!(
                "{} cocycle(s), {} SPT(s), {} order(s)",
                coh.cocycles.len(),
                coh.spts.len(),
                coh.orders.len()
            ),
        });
    }
    for (tname, theory) in &hir.core.theories {
        if tname.as_str() == weyl_core::SURFACE_THEORY {
            continue;
        }
        systems.push(SirSystem::CoreTheory {
            name: tname.clone(),
            generators: theory.generators.len(),
            rules: theory.rules.len(),
            derives: theory.derives.len(),
        });
    }

    SirModel {
        systems,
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
            lattice: Some(hir.lattice.clone()),
        },
        terms,
        topo,
        fermi,
    }
}

fn lower_templates(hir: &HirModule, expand_name: Option<&str>) -> Vec<TermTemplate> {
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

    let units: Vec<&SmolStr> = hir
        .items
        .iter()
        .filter_map(|(_, item)| match item {
            Item::Units(u) => Some(u.names.iter()),
            _ => None,
        })
        .flatten()
        .collect();
    if !units.is_empty() {
        for t in &mut terms {
            t.coeff = in_units(&t.coeff, &units);
        }
    }

    if let Some(Item::Expand(exp)) = hir
        .items
        .iter()
        .map(|(_, i)| i)
        .find(|i| matches!(i, Item::Expand(e) if expand_name.is_none_or(|n| n == e.name)))
        && exp.method == crate::hir::ExpansionMethod::Pcut
        && !hir.operator_pcuts.contains(&exp.name)
        && let Some(tilt) = Tilt::detect(hir, &h0_terms)
    {
        terms = tilt.rotate(terms, hir.lattice.vertex_basis().map_or(1, |c| c.vertices));
    }

    terms
}

/// Deterministically lower a typed [`HirModule`] to `(SirModel, DeriveGraph)`.
pub fn lower_to_sir(hir: &HirModule) -> (SirModel, DeriveGraph) {
    let model = lower_sir_model(hir, None);

    // Build topologically ordered DeriveGraph from `expand`, `estimate`, `compare`
    let mut graph = DeriveGraph::default();
    // A definition may combine independent expansions. Keep their full, ordered
    // frontier so selecting a downstream node also selects every prerequisite.
    let series = query::series_plan(hir);
    let mut produced_by: FxHashMap<SmolStr, BTreeSet<NodeId>> = FxHashMap::default();

    let model_node = graph.add_node(PassNode {
        pass: SmolStr::new("hir.lower_sir"),
        label: SmolStr::new("model"),
        params: json!({
            "n_templates": model.terms.len(),
            "n_systems": model.systems.len(),
        }),
        out_err: Err::exact(),
        state: NodeState::Done,
    });
    for &(kind, active) in &[
        ("gauge", hir.gauge().is_some_and(|m| m.active)),
        ("tensor", hir.tensor().is_some_and(|m| m.active)),
        ("string_net", hir.string_net().is_some_and(|m| m.active)),
        ("cohomology", hir.cohomology().is_some_and(|m| m.active)),
    ] {
        if active {
            let exact_node = graph.add_node(PassNode {
                pass: SmolStr::new("exact.certify"),
                label: SmolStr::new(format!("exact.{kind}")),
                params: json!({ "kind": kind }),
                out_err: Err::exact(),
                state: NodeState::Pending,
            });
            graph.add_edge(model_node, exact_node, ValueKind::Model);
        }
    }
    let mut seen_derives: BTreeSet<(SmolStr, SmolStr)> = BTreeSet::new();
    for (tname, theory) in &hir.core.theories {
        if tname.as_str() == weyl_core::SURFACE_THEORY {
            continue;
        }
        for derive in &theory.derives {
            let theory_key = if derive.theory.is_empty() {
                tname.clone()
            } else {
                derive.theory.clone()
            };
            if !seen_derives.insert((theory_key.clone(), derive.name.clone())) {
                continue;
            }
            let node = graph.add_node(PassNode {
                pass: SmolStr::new("core.derive"),
                label: SmolStr::new(format!("{theory_key}::{}", derive.name)),
                params: json!({ "theory": theory_key, "derive": derive.name }),
                out_err: Err::exact(),
                state: NodeState::Pending,
            });
            graph.add_edge(model_node, node, ValueKind::Model);
        }
    }
    for derive in &hir.core.global_derives {
        if !seen_derives.insert((derive.theory.clone(), derive.name.clone())) {
            continue;
        }
        let label = if derive.theory.is_empty() {
            derive.name.clone()
        } else {
            SmolStr::new(format!("{}::{}", derive.theory, derive.name))
        };
        let node = graph.add_node(PassNode {
            pass: SmolStr::new("core.derive"),
            label,
            params: json!({ "theory": derive.theory, "derive": derive.name }),
            out_err: Err::exact(),
            state: NodeState::Pending,
        });
        graph.add_edge(model_node, node, ValueKind::Model);
    }
    if seen_derives.is_empty() && hir.core.has_declared_items() {
        let theories: Vec<&str> = hir
            .core
            .theories
            .keys()
            .filter(|n| n.as_str() != weyl_core::SURFACE_THEORY)
            .map(SmolStr::as_str)
            .collect();
        let node = graph.add_node(PassNode {
            pass: SmolStr::new("core.derive"),
            label: SmolStr::new("core"),
            params: json!({ "theories": theories }),
            out_err: Err::exact(),
            state: NodeState::Pending,
        });
        graph.add_edge(model_node, node, ValueKind::Model);
    }
    if let Some(spec) = hir.double_cylinder() {
        let eval = graph.add_node(PassNode {
            pass: "pcut.double".into(),
            label: spec.effective.clone(),
            params: json!({
                "effective": spec.effective, "compare_through": spec.compare,
                "density": spec.density, "dispersion": spec.dispersion, "gap": spec.gap,
                "pure_order": spec.pure,
                "total_order": spec.total,
            }),
            out_err: Err::perturbative(weyl_types::Trunc::total_trunc(
                &[&spec.x, &spec.kappa],
                spec.total + 1,
            )),
            state: NodeState::Pending,
        });
        graph.add_edge(model_node, eval, ValueKind::Model);
        for name in [
            &spec.effective,
            &spec.density,
            &spec.dispersion,
            &spec.gap,
        ] {
            produced_by.insert(name.clone(), BTreeSet::from([eval]));
        }
        if let Some(l) = spec.compare {
            let node = graph.add_node(PassNode {
                pass: "oracle.double".into(),
                label: format!("ED({})", spec.effective).into(),
                params: json!({
                    "density": spec.density, "dispersion": spec.dispersion, "gap": spec.gap,
                    "pure_order": spec.pure, "total_order": spec.total,
                    "target": spec.effective, "circumference": l,
                    "directions": spec.total + 1,
                    "precision": "double-double",
                }),
                out_err: Err::exact(),
                state: NodeState::Pending,
            });
            graph.add_edge(eval, node, ValueKind::Series);
        }
    }
    let connect = |graph: &mut DeriveGraph, sources: Option<&BTreeSet<NodeId>>, to, kind| {
        if let Some(sources) = sources {
            for &source in sources {
                graph.add_edge(source, to, kind);
            }
        } else {
            graph.add_edge(model_node, to, kind);
        }
    };

    // Publish SW readouts before the data consumers of those definitions.
    let mapped = hir.exprs.iter().any(
        |(_, expr)| matches!(expr,Expr::Call{callee,..} if crate::hir::is_spin_coefficient(callee)),
    );
    let data = |item: &Item| {
        mapped
            && matches!(
                item,
                Item::Infer(_)
                    | Item::Compare(crate::hir::CompareDecl {
                        reference: crate::hir::Reference::Data { .. },
                        ..
                    })
            )
    };
    for entry in hir
        .items
        .iter()
        .filter(|(_, i)| !data(i))
        .map(Some)
        .chain([None])
        .chain(hir.items.iter().filter(|(_, i)| data(i)).map(Some))
    {
        let Some((item_id, item)) = entry else {
            // Only schedule the operators actually read by coefficient calls,
            // including indirect references through a named spin manifold.
            let mut reads = BTreeSet::new();
            for (id, expr) in hir.exprs.iter() {
                if matches!(expr, Expr::Call { callee, .. } if crate::hir::is_spin_coefficient(callee))
                {
                    query::collect_refs(hir, id, &mut reads);
                }
            }
            if !reads.is_empty() {
                let node = graph.add_node(PassNode {
                    pass: "sw.observables".into(),
                    label: "spin coupling coefficients".into(),
                    params: json!({}),
                    out_err: Err::exact(),
                    state: NodeState::Pending,
                });
                let inputs: BTreeSet<_> = reads
                    .iter()
                    .filter_map(|name| produced_by.get(name))
                    .flatten()
                    .copied()
                    .collect();
                connect(&mut graph, Some(&inputs), node, ValueKind::EffectiveOp);
                for (_, item) in hir.items.iter() {
                    if let Item::Define(d) = item
                        && hir.depends_on_spin_coefficient(d.body)
                    {
                        produced_by.insert(d.name.clone(), BTreeSet::from([node]));
                    }
                }
            }
            continue;
        };
        match item {
            Item::Expand(exp) => {
                if hir
                    .double_cylinder()
                    .is_some_and(|spec| exp.name == spec.effective)
                {
                    continue;
                }
                let mut read = BTreeSet::new();
                for root in [exp.target, exp.around] {
                    query::collect_refs(hir, root, &mut read);
                }
                let inputs: BTreeSet<_> = read
                    .iter()
                    .filter_map(|name| produced_by.get(name))
                    .flatten()
                    .copied()
                    .collect();
                let out_err = hir
                    .types
                    .get_item(item_id)
                    .map(|t| t.err.clone())
                    .unwrap_or_else(|| Err::perturbative(exp.primary_trunc.clone()));
                // A nested pCUT has no microscopic templates. It uses the same
                // cluster representation as SW, with a distinct flow solver.
                let operator_pcut = hir.operator_pcuts.contains(&exp.name);
                if operator_pcut || exp.method == crate::hir::ExpansionMethod::SchriefferWolff {
                    let Some(model) = hir.operator_model(&exp.name) else {
                        continue;
                    };
                    let sw_node = graph.add_node(PassNode {
                        pass: SmolStr::new(if operator_pcut {
                            "pcut.operator"
                        } else {
                            "sw.expand"
                        }),
                        label: exp.name.clone(),
                        params: json!({
                            "method": exp.method,
                            "order": model.order(),
                            "start_order": exp.start_order,
                            "sector": exp.sector,
                            "modes": model.modes().len(),
                        }),
                        out_err,
                        state: NodeState::Pending,
                    });
                    graph.add_edge(model_node, sw_node, ValueKind::Model);
                    for input in inputs {
                        graph.add_edge(input, sw_node, ValueKind::EffectiveOp);
                    }
                    produced_by.insert(exp.name.clone(), BTreeSet::from([sw_node]));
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
                        "start_order": exp.start_order,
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
                for input in inputs {
                    graph.add_edge(input, eval_node, ValueKind::EffectiveOp);
                }
                produced_by.insert(exp.name.clone(), BTreeSet::from([eval_node]));
            }
            Item::Define(d) => {
                let mut read = BTreeSet::new();
                query::collect_refs(hir, d.body, &mut read);
                match &d.form {
                    DefinitionForm::Dispersion { of } => {
                        read.insert(of.clone());
                    }
                    DefinitionForm::Weight {
                        of,
                        observable,
                        partner,
                    } => {
                        read.extend([of.clone(), observable.clone()]);
                        read.extend(partner.iter().cloned());
                    }
                    DefinitionForm::StructureFactor { of, observables } => {
                        read.insert(of.clone());
                        read.extend(observables.iter().cloned());
                    }
                    DefinitionForm::Project { operator, .. } => {
                        read.insert(operator.clone());
                    }
                    DefinitionForm::Dress { observable, of } => {
                        read.insert(observable.clone());
                        read.insert(of.clone());
                    }
                    _ => {}
                }
                let sources: BTreeSet<_> = read
                    .iter()
                    .filter_map(|name| produced_by.get(name))
                    .flatten()
                    .copied()
                    .collect();
                if let Some(inputs) = series.combinations.get(&d.name)
                    && !sources.is_empty()
                {
                    let node = graph.add_node(PassNode {
                        pass: "series.combine".into(),
                        label: d.name.clone(),
                        params: json!({ "inputs": inputs }),
                        out_err: hir
                            .types
                            .get_item(item_id)
                            .map(|ty| ty.err.clone())
                            .unwrap_or_else(Err::exact),
                        state: NodeState::Pending,
                    });
                    connect(&mut graph, Some(&sources), node, ValueKind::Series);
                    produced_by.insert(d.name.clone(), BTreeSet::from([node]));
                } else if !sources.is_empty() {
                    produced_by.insert(d.name.clone(), sources);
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
                connect(
                    &mut graph,
                    produced_by.get(&est.source),
                    est_node,
                    ValueKind::Series,
                );
                for t in names {
                    produced_by.insert(t, BTreeSet::from([est_node]));
                }
            }
            Item::Infer(infer) => {
                let names = infer.qualified_targets();
                let mut params = json!({
                    "target": infer.source,"backend":infer.backend,"offset":infer.offset,
                    "targets": infer.targets,
                    "order": infer.order,
                    "column": infer.column,
                    "dataset": infer.dataset,
                    "sigmas": infer.sigmas,
                    "label": infer.label(),
                    "at": infer
                        .at
                        .iter()
                        .map(|(n, v)| json!([n, v.to_string()]))
                        .collect::<Vec<_>>(),
                    "estimated": infer
                        .estimated
                        .iter()
                        .map(|e| json!([e.parameter, e.estimate]))
                        .collect::<Vec<_>>(),
                });
                if let Some((file, columns)) = dataset_of(hir, &infer.dataset) {
                    params["file"] = json!(file);
                    params["columns"] = json!(columns);
                    data_scales(hir, &mut params);
                }
                let node = graph.add_node(PassNode {
                    pass: SmolStr::new("infer.least_squares"),
                    label: SmolStr::new(format!("{} @ {}", infer.targets.join(","), infer.label())),
                    params,
                    out_err: names
                        .first()
                        .and_then(|t| hir.types.named_types.get(t))
                        .map(|t| t.err.clone())
                        .unwrap_or_else(Err::exact),
                    state: NodeState::Pending,
                });
                let mut inputs = produced_by
                    .get(&infer.source)
                    .cloned()
                    .unwrap_or_else(|| BTreeSet::from([model_node]));
                for e in &infer.estimated {
                    if let Some(sources) = produced_by.get(&e.estimate) {
                        inputs.extend(sources);
                    }
                }
                connect(&mut graph, Some(&inputs), node, ValueKind::Series);
                for t in names {
                    produced_by.insert(t, BTreeSet::from([node]));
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
                    connect(
                        &mut graph,
                        produced_by.get(target),
                        gate,
                        ValueKind::Verdict,
                    );
                }
                crate::hir::RequireKind::Uncertainty {
                    target,
                    component,
                    threshold,
                    otherwise,
                } => {
                    // Runtime threshold gate on the measured uncertainty.
                    let gate = graph.add_node(PassNode {
                        pass: SmolStr::new("gate.uncertainty"),
                        label: SmolStr::new(format!("require_{target}")),
                        params: json!({
                            "target": target,
                            "threshold": threshold.value(),
                            "unit": threshold.unit,
                            "component": component,
                            "stated": threshold.to_string(),
                            "on_violation": if otherwise.is_some() { "fallback" } else { "error" },
                        }),
                        out_err: Err::exact(),
                        state: NodeState::Pending,
                    });
                    connect(
                        &mut graph,
                        produced_by.get(target),
                        gate,
                        ValueKind::Estimate,
                    );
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
                if hir
                    .double_cylinder()
                    .is_some_and(|spec| cmp.target == spec.effective && spec.compare.is_some())
                {
                    continue;
                }
                use crate::hir::Reference;
                let sw =
                    hir.sw_model(&cmp.target).is_some() || hir.operator_pcuts.contains(&cmp.target);
                let pass_name = match &cmp.reference {
                    Reference::FreeFermions { .. } => "oracle.free_fermion",
                    Reference::ExactSpectrum | Reference::ExactDiagonalization(_) if sw => {
                        "oracle.sw_spectrum"
                    }
                    Reference::ExactDiagonalization(_) => "oracle.ed",
                    Reference::ExactSpectrum | Reference::Method { .. } => "oracle.check",
                    Reference::Data { rival: None, .. } => "compare.data",
                    Reference::Data { .. } => "compare.models",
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
                    Reference::Data {
                        column,
                        dataset,
                        at,
                        sigmas,
                        rival,
                        extra,
                        estimated,
                    } => {
                        params["estimated"] = json!(
                            estimated
                                .iter()
                                .map(|e| json!([e.parameter, e.estimate]))
                                .collect::<Vec<_>>()
                        );
                        if let Some(rival) = rival {
                            params["extra"] = json!(
                                extra
                                    .iter()
                                    .map(|r| (&r.target, r.order))
                                    .collect::<Vec<_>>()
                            );
                            params["rival"] = json!(rival.target);
                            params["rival_order"] = json!(rival.order);
                        }
                        params["at"] = pairs(at);
                        params["column"] = json!(column);
                        params["dataset"] = json!(dataset);
                        params["sigmas"] = json!(sigmas);
                        if let Some((file, columns)) = dataset_of(hir, dataset) {
                            params["file"] = json!(file);
                            params["columns"] = json!(columns);
                            data_scales(hir, &mut params);
                        }
                    }
                }
                let cmp_node = graph.add_node(PassNode {
                    pass: SmolStr::new(pass_name),
                    label: SmolStr::new(format!("compare_{}", cmp.target)),
                    params,
                    out_err: Err::exact(),
                    state: NodeState::Pending,
                });
                graph.add_edge(model_node, cmp_node, ValueKind::Model);
                let producers = |name: &SmolStr| {
                    produced_by.get(name).or_else(|| {
                        let (base, _) = query::band_selector(name)?;
                        produced_by.get(base)
                    })
                };
                let sources = producers(&cmp.target);
                let kind = if series.combinations.contains_key(&cmp.target) {
                    ValueKind::Series
                } else {
                    ValueKind::EffectiveOp
                };
                connect(&mut graph, sources, cmp_node, kind);
                if let Reference::Data {
                    rival,
                    extra,
                    estimated,
                    ..
                } = &cmp.reference
                {
                    let other: BTreeSet<_> = rival
                        .iter()
                        .chain(extra)
                        .map(|r| &r.target)
                        .chain(estimated.iter().map(|e| &e.estimate))
                        .filter_map(producers)
                        .flatten()
                        .copied()
                        .filter(|id| !sources.is_some_and(|set| set.contains(id)))
                        .collect();
                    connect(&mut graph, Some(&other), cmp_node, ValueKind::Series);
                }
            }
            _ => {}
        }
    }

    (model, graph)
}

/// `p` with every quantity chosen as a unit set to one.
fn in_units(p: &ParamPoly, units: &[&SmolStr]) -> ParamPoly {
    let mut merged: BTreeMap<BTreeMap<SmolStr, u32>, Rational> = BTreeMap::new();
    for (mono, c) in &p.terms {
        let mono: BTreeMap<SmolStr, u32> = mono
            .iter()
            .filter(|(v, _)| !units.contains(v))
            .map(|(v, e)| (v.clone(), *e))
            .collect();
        let slot = merged.entry(mono).or_insert_with(Rational::zero);
        *slot = &*slot + c;
    }
    ParamPoly {
        terms: merged.into_iter().filter(|(_, c)| !c.is_zero()).collect(),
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
                    remaining.push((u.clone(), u_key, Some(poly_scale(&u_p, -1))));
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

    let query::TransitionTemplates {
        family,
        domain,
        placements,
    } = query::transition_templates(hir, term);
    let mut imaginary_pauli = false;
    if !family && let Some((phase, _)) = query::pauli_expr_phase(hir, term.body) {
        match phase {
            weyl_canonical::Phase::One => {}
            weyl_canonical::Phase::MinusOne => coeff = poly_scale(&coeff, -1),
            weyl_canonical::Phase::I | weyl_canonical::Phase::MinusI => {
                imaginary_pauli = true;
            }
        }
    }
    for (region, grade) in placements {
        // Never lower an unexpanded mixed Pauli grade (e.g. `(X_a + Z_a) Z_b`) or a product
        // containing an additive sum (e.g. `(X_a + X_a) Z_b`) silently as a unit/identity term.
        let is_unexpanded = imaginary_pauli
            || (!family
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

fn data_scales(hir: &HirModule, params: &mut serde_json::Value) {
    let mut units = Vec::new();
    let mut spreads = BTreeMap::new();
    for (_, item) in hir.items.iter() {
        match item {
            Item::Units(u) => units.extend(&u.names),
            Item::Given(g) => {
                let spread = match &g.identity {
                    crate::hir::GivenIdentity::SmallParameter(Some(s)) => s,
                    crate::hir::GivenIdentity::Physical {
                        uncertainty: Some(u),
                        ..
                    } => &u.spread,
                    _ => continue,
                };
                for name in &g.names {
                    spreads.insert(name, spread);
                }
            }
            _ => {}
        }
    }
    params["units"] = json!(units);
    params["spreads"] = json!(spreads);
}

fn dataset_of<'a>(
    hir: &'a HirModule,
    name: &SmolStr,
) -> Option<(&'a SmolStr, &'a Vec<crate::hir::DataColumn>)> {
    hir.items.iter().find_map(|(_, item)| match item {
        Item::Given(given) if given.names.contains(name) => match &given.identity {
            crate::hir::GivenIdentity::Dataset { file, columns } => Some((file, columns)),
            _ => None,
        },
        _ => None,
    })
}
