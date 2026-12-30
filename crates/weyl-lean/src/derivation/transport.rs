//! A realization changes the theory, so the step is substitution followed by
//! equality in the target. Neither proves that the map preserves all relations.
use crate::lean::LeanProject;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use weyl_core::{
    Coeff, CoreDerive, CoreModule, CoreRealize, CoreTerm, CoreTheory, DerivationTrace, DeriveStep,
    FormatStyle, LeanCheck, TransformKind, TransformVerdict, TransformVerdicts, VerifiedTransform,
    apply_realization_in_theory,
};
use weyl_egraph::{
    core_rewrite::{find_realization, find_transform},
    trace::{Endomorphisms, checked_terms, theorem},
};

type Leaves = BTreeMap<CoreTerm, usize>;

fn encode(
    term: &CoreTerm,
    leaves: &mut Leaves,
    scalars: &mut BTreeMap<Coeff, usize>,
) -> Result<String, String> {
    use CoreTerm::*;
    Ok(match term {
        Comp(a, b) | Tensor(a, b) | Add(a, b) => {
            let op = match term {
                Comp(..) => "comp",
                Tensor(..) => "tensor",
                _ => "add",
            };
            format!(
                "(.{op} {} {})",
                encode(a, leaves, scalars)?,
                encode(b, leaves, scalars)?
            )
        }
        Adj(f) => format!("(.adj {})", encode(f, leaves, scalars)?),
        Trace { traced, body } => format!(
            "(.close {} {})",
            encode(&Id(traced.clone()), leaves, scalars)?,
            encode(body, leaves, scalars)?
        ),
        Scale { coeff, body } => {
            let n = scalars.len();
            let k = *scalars.entry(coeff.clone()).or_insert(n);
            format!("(.scale {k} {})", encode(body, leaves, scalars)?)
        }
        Gen { .. }
        | Var(_)
        | Id(_)
        | Zero { .. }
        | Braid { .. }
        | Eval(_)
        | Coeval(_)
        | Scalar(_) => {
            let n = leaves.len();
            format!("(.atom {})", leaves.entry(term.clone()).or_insert(n))
        }
        _ => return Err("transport of a binder needs a separate proof".into()),
    })
}

fn substitution(
    real: &CoreRealize,
    target: &CoreTheory,
    before: &CoreTerm,
    after: &CoreTerm,
    i: usize,
) -> Result<(String, String), String> {
    let mut scalars = BTreeMap::new();
    let mut src = Leaves::new();
    let mut dst = Leaves::new();
    let input = encode(before, &mut src, &mut scalars)?;
    let output = encode(after, &mut dst, &mut scalars)?;
    let mut body = format!("def images{i} : Nat → WeylCore.Term\n");
    for (atom, id) in src {
        if let CoreTerm::Gen { name, .. } = &atom
            && !real.gen_map.contains_key(name)
        {
            return Err(format!("missing image for {name}"));
        }
        let image = apply_realization_in_theory(Some(target), real, &atom);
        writeln!(
            body,
            "  | {id} => {}",
            encode(&image, &mut dst, &mut scalars)?
        )
        .unwrap();
    }
    // The default is outside the target alphabet.
    writeln!(body, "  | _ => .atom {}", dst.len()).unwrap();
    let name = format!("transportStep{i}");
    writeln!(body,"theorem {name} : WeylCore.substitute images{i} {input} = {output} := rfl\n#print axioms {name}").unwrap();
    Ok((body, name))
}

struct Plan {
    source: String,
    names: Vec<String>,
    equalities: Vec<super::Job>,
    functors: Vec<(String, String)>,
    operators: Vec<(usize, String, Vec<String>)>,
    open: Vec<String>,
}

fn target_equality(
    trace: &DerivationTrace,
    target: &CoreTheory,
    name: &str,
    start: &CoreTerm,
    end: &CoreTerm,
) -> DerivationTrace {
    let mut equality = DerivationTrace {
        name: name.into(),
        theory: target.name.clone(),
        start: start.clone(),
        result: end.clone(),
        final_grade: trace.final_grade.clone(),
        lean: LeanCheck::unchecked(["target equality"]),
        steps: vec![],
        presentation: None,
    };
    equality.push_step(
        "normalize",
        "target equality",
        start,
        end,
        &trace.final_grade,
        FormatStyle::Ascii,
    );
    equality
}

// Test source equations using only the target presentation as hypotheses.
// A generator absent from a partial realization cannot be identified by name.
fn mapped_equations(
    src: &CoreTheory,
    dst: &CoreTheory,
    real: &CoreRealize,
    trace: &DerivationTrace,
    jobs: &mut Vec<super::Job>,
    open: &mut Vec<String>,
) {
    for law in weyl_core::check::mapped_laws(src, dst, real) {
        let law = match law {
            Ok(law) => law,
            Err(error) => {
                open.push(error.message);
                continue;
            }
        };
        let label = format!("{} maps {}", real.name, law.name);
        let eq = target_equality(trace, dst, &label, &law.lhs, &law.rhs);
        match weyl_egraph::trace::theorem_with_params(
            dst,
            &eq,
            trace.steps.len() + jobs.len(),
            &law.params,
        ) {
            Ok((body, name)) => jobs.push(super::Job {
                index: jobs.len(),
                body,
                name,
            }),
            Err(reason) => open.push(format!("{label}: {reason}")),
        }
    }
}

fn plan(
    module: &CoreModule,
    derive: &CoreDerive,
    trace: &DerivationTrace,
    verdicts: &TransformVerdicts,
) -> Result<Plan, String> {
    let terms = checked_terms(trace)?;
    let mut th = &module.theories[&trace.theory];
    let mut source = format!(
        "{}\n{}",
        weyl_egraph::trace::PRELUDE,
        include_str!("../../../../lean/CoreTransport.lean")
    );
    let mut equalities = Vec::new();
    let mut functors = Vec::new();
    let mut names = vec![];
    let mut open = vec![];
    let mut operators = vec![];
    for (i, (op, pair)) in derive.steps.iter().zip(terms.windows(2)).enumerate() {
        let mut start = pair[0];
        let raw;
        if let DeriveStep::Transform { name, .. } = op {
            let quotient;
            let real = if let Some(real) = find_realization(module, th, name) {
                if trace.steps[i].op != "realize"
                    || trace.steps[i].detail
                        != format!(
                            "{}: {} -> {}",
                            real.name, real.source_theory, real.target_theory
                        )
                {
                    return Err(format!("expected realization {name} at step {i}"));
                }
                real
            } else {
                let transform = find_transform(module, th, name)
                    .ok_or_else(|| format!("unknown transform {name}"))?;
                if trace.steps[i].op != "transform" || !transform.grade.is_exact() {
                    return Err(format!("expected exact transform {name} at step {i}"));
                }
                if matches!(
                    transform.kind,
                    TransformKind::Condense { .. } | TransformKind::Dual { .. }
                ) {
                    let mut declarations =
                        module.global_transforms.iter().filter(|t| t.name == *name);
                    if declarations.next() != Some(transform) || declarations.next().is_some() {
                        return Err(format!("ambiguous or unbound SymTFT transform {name}"));
                    }
                }
                let route = match (&transform.kind, verdicts.get(name)) {
                    (TransformKind::Realize { realization }, _)
                    | (
                        TransformKind::Condense { .. } | TransformKind::Dual { .. },
                        Some(TransformVerdict::Verified(VerifiedTransform::Functor {
                            realization,
                        })),
                    ) => find_realization(module, th, realization)
                        .ok_or_else(|| format!("unknown realization {realization}"))?,
                    (
                        TransformKind::Condense { .. },
                        Some(TransformVerdict::Verified(VerifiedTransform::Quotient { condensed })),
                    ) => {
                        quotient = CoreRealize::quotient(transform, condensed);
                        &quotient
                    }
                    (TransformKind::Gauge { group }, _) => {
                        let mut routes = module.realizations().filter(|r| {
                            r.source_theory == transform.input_theory
                                && r.target_theory == transform.output_theory
                        });
                        let route = routes
                            .next()
                            .ok_or_else(|| format!("missing gauge realization for {name}"))?;
                        if routes.next().is_some() {
                            return Err(format!("ambiguous gauge realization for {name}"));
                        }
                        open.push(format!(
                            "{} implements gauging by {group} for {name}",
                            route.name
                        ));
                        route
                    }
                    _ => {
                        return Err(format!(
                            "transport through {name} requires its categorical witness"
                        ));
                    }
                };
                if matches!(transform.kind, TransformKind::Dual { .. }) && !route.gen_map.is_empty()
                {
                    open.push(format!(
                        "the generator images of {} implement the braided lift for {name}",
                        route.name
                    ));
                }
                if transform.input_theory != route.source_theory
                    || transform.output_theory != route.target_theory
                {
                    return Err(format!(
                        "realization {} does not implement the declared endpoints of {name}",
                        route.name
                    ));
                }
                route
            };
            if th.name != real.source_theory {
                return Err("realization source mismatch".into());
            }
            if module.realizations().any(|other| {
                other.source_theory == real.source_theory
                    && other.name == real.name
                    && other != real
            }) {
                return Err(format!("ambiguous realization {}", real.name));
            }
            let src = th;
            th = module
                .theories
                .get(&real.target_theory)
                .ok_or("unknown target theory")?;
            let completed = real.completed(src, th)?;
            let real = completed.as_ref();
            raw = apply_realization_in_theory(Some(th), real, start);
            let concrete = if weyl_core::check::is_mpo_realization(module, real) {
                Some((
                    Endomorphisms::Fusion,
                    crate::fusion_trace::realization_source(module, real),
                ))
            } else if weyl_egraph::operator::is_operator_realization(module, real) {
                Some((
                    Endomorphisms::Operator,
                    weyl_egraph::operator::realization_source(module, real),
                ))
            } else {
                None
            };
            if let Some((algebra, proof)) = concrete {
                match proof {
                    Ok((mut file, mut proofs)) => {
                        match weyl_egraph::trace::strict_functor(
                            src,
                            th,
                            real,
                            i,
                            (start, &raw),
                            Some((algebra, &proofs)),
                        ) {
                            Ok((body, name)) => {
                                if algebra == Endomorphisms::Fusion {
                                    file.push_str(weyl_egraph::trace::PRELUDE);
                                }
                                file.push_str(include_str!("../../../../lean/CoreTransport.lean"));
                                file.push_str(&body);
                                proofs.push(name);
                            }
                            Err(e) => {
                                open.push(format!("operator functoriality of {}: {e}", real.name))
                            }
                        }
                        operators.push((i, file, proofs));
                    }
                    Err(e) => open.push(format!("operator relations of {}: {e}", real.name)),
                }
            } else {
                match weyl_egraph::trace::strict_functor(src, th, real, i, (start, &raw), None) {
                    Ok(theorem) => functors.push(theorem),
                    Err(e) => {
                        mapped_equations(src, th, real, trace, &mut equalities, &mut open);
                        open.push(format!("functoriality of {}: {e}", real.name));
                    }
                }
            }
            let (body, proof) = substitution(real, th, start, &raw, i)?;
            source.push_str(&body);
            names.push(proof);
            if &raw == pair[1] {
                continue;
            }
            start = &raw;
        }
        let equality = target_equality(trace, th, &trace.name, start, pair[1]);
        if let Some(proof) = super::carrier_source(th, &equality, std::slice::from_ref(op)) {
            match proof {
                Ok((file, proofs)) => operators.push((i, file, proofs)),
                Err(e) => open.push(format!("operator equality at step {i}: {e}")),
            }
        } else {
            match theorem(th, &equality, i) {
                Ok((body, proof)) => {
                    equalities.push(super::Job {
                        index: equalities.len(),
                        body,
                        name: proof,
                    });
                }
                Err(e) => open.push(format!("target equality at step {i}: {e}")),
            }
        }
    }
    Ok(Plan {
        source,
        names,
        equalities,
        functors,
        operators,
        open,
    })
}

pub(super) fn export(
    module: &CoreModule,
    derive: &CoreDerive,
    trace: &DerivationTrace,
    verdicts: &TransformVerdicts,
) -> Result<String, String> {
    let plan = plan(module, derive, trace, verdicts)?;
    let mut out = String::from("import Std\n");
    out.push_str(&plan.source);
    for (body, _) in plan.functors {
        out.push_str(&body);
    }
    for job in plan.equalities {
        out.push_str(&job.body);
    }
    for (i, source, _) in plan.operators {
        let body = source.strip_prefix("import Std\n").unwrap_or(&source);
        writeln!(out, "namespace Operator{i}\n{body}\nend Operator{i}").unwrap();
    }
    for obligation in plan.open {
        writeln!(out, "-- Open: {obligation:?}").unwrap();
    }
    Ok(out)
}

pub(super) fn check(
    project: &LeanProject,
    module: &CoreModule,
    derive: &CoreDerive,
    trace: &DerivationTrace,
    verdicts: &TransformVerdicts,
) -> Result<LeanCheck, String> {
    let Plan {
        source,
        names,
        equalities,
        functors,
        operators,
        open,
    } = plan(module, derive, trace, verdicts)?;
    let mut check = LeanCheck::unchecked(open);
    for (i, file, proofs) in operators {
        match project.certify(&file, &proofs) {
            Ok(()) => check
                .proved
                .extend(proofs.into_iter().map(|name| format!("step {i}: {name}"))),
            Err(e) => check
                .open
                .push(format!("operator equality at step {i}: {e}")),
        }
    }
    let mut combined = source.clone();
    let mut claims = names.clone();
    for (body, name) in &functors {
        combined.push_str(body);
        claims.push(name.clone());
    }
    match project.certify(&combined, &claims) {
        Ok(()) => check.proved.extend(claims),
        Err(e) if functors.is_empty() => check.open.push(e),
        Err(_) => {
            match project.certify(&source, &names) {
                Ok(()) => check.proved.extend(names),
                Err(e) => check.open.push(e),
            }
            for (body, name) in functors {
                match project.certify(&format!("{source}{body}"), std::slice::from_ref(&name)) {
                    Ok(()) => check.proved.push(name),
                    Err(e) => check.open.push(format!("{name}: {e}")),
                }
            }
        }
    }
    let mut judged = vec![LeanCheck::unchecked(["target equality"]); equalities.len()];
    super::certify(project, &equalities, &mut judged)?;
    for (job, decision) in equalities.into_iter().zip(judged) {
        if decision.is_complete() {
            check.proved.push(job.name);
        } else {
            check.open.extend(decision.open);
        }
    }
    Ok(check)
}
