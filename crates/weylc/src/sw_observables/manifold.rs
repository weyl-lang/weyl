//! Resolve named low-energy models before evaluating their scalar consumers.
use super::{C, Expr, ExprId, F, HirModule, Item, PassCx, Q, name, q, scalar};
use weyl_hir::sir::SwModel;
use weyl_series::spin_manifold::Manifold;

fn index(hir: &HirModule, id: ExprId) -> Result<u32, String> {
    if let Expr::Number(n) = hir.exprs[id]
        && let Ok(n) = u32::try_from(n)
    {
        return Ok(n);
    }
    Err("expected a nonnegative integer index".into())
}

pub(super) fn request<'a>(
    hir: &'a HirModule,
    args: &[ExprId],
) -> Result<(&'a SwModel, u32, Vec<Q>), String> {
    hir.spin_manifold_request(args)
}

/// Record the model at the actual order and with the error grade of the
/// completed SW node. A retry at a different order replaces the previous value.
pub(crate) fn record(
    cx: &mut PassCx,
    eff: &weyl_hir::sir::SwEffective,
    error: &weyl_types::Err,
) -> Result<(), String> {
    let source = eff.name();
    let Some(model) = cx
        .original_sir()
        .fermi
        .iter()
        .find(|m| m.name() == source)
        .cloned()
    else {
        return Ok(());
    };
    let requests: Vec<_> = cx
        .hir()
        .items
        .iter()
        .filter_map(|(_, item)| {
            let Item::Define(def) = item else { return None };
            let Expr::Call { callee, args } = &cx.hir().exprs[def.body] else {
                return None;
            };
            if callee != "spin_manifold"
                || args.first().and_then(|&a| name(cx.hir(), a)) != Some(source.as_str())
            {
                return None;
            }
            Some((def.name.clone(), args.clone()))
        })
        .collect();
    let mut projected = Vec::new();
    for (def_name, args) in requests {
        let (_, n, point) = request(cx.hir(), &args)?;
        let value = Manifold::build(&model, eff, n, point, error.clone())
            .map_err(|e| format!("{def_name}: {e}"))?;
        verify_and_record(&mut cx.artifacts, &model, eff, def_name.to_string(), &value)?;
        projected.push((def_name, value));
    }
    if model.numeric().is_ok_and(crate::sw_exchange::candidate) {
        // Do not implicitly select half filling when the user selected a
        // different charge. Legacy triplet_* calls explicitly ask for N=4.
        let asks_triplets = cx.hir().exprs.iter().any(|(_, e)| {
            let Expr::Call { callee, args } = e else {
                return false;
            };
            weyl_hir::hir::is_triplet_coefficient(callee)
                && args.first().and_then(|&a| name(cx.hir(), a)) == Some(source.as_str())
        });
        let view = if let Some((_, m)) = projected.iter().find(|(_, m)| m.particles == 4) {
            Some(crate::sw_exchange::triplets(m))
        } else if projected.is_empty() || asks_triplets {
            match Manifold::build(&model, eff, 4, vec![], error.clone()) {
                Ok(m) => {
                    verify_and_record(
                        &mut cx.artifacts,
                        &model,
                        eff,
                        format!("{source}.spin_exchange"),
                        &m,
                    )?;
                    Some(crate::sw_exchange::triplets(&m))
                }
                Err(reason) => Some(Err(reason)),
            }
        } else {
            None
        };
        if let Some(result) = view {
            cx.artifacts.insert_spin_exchange(
                source.clone(),
                result
                    .unwrap_or_else(|reason| crate::sw_exchange::Exchange::Unavailable { reason }),
            );
        }
    }
    cx.artifacts.extend_spin_manifolds(projected);
    Ok(())
}

fn verify_and_record(
    artifacts: &mut crate::pass::Artifacts,
    model: &SwModel,
    eff: &weyl_hir::sir::SwEffective,
    subject: String,
    value: &Manifold,
) -> Result<(), String> {
    let res = match (model, eff) {
        (SwModel::Numeric(m), weyl_hir::sir::SwEffective::Numeric(e)) => {
            verify_projection(value, &m.h0, &e.terms, |c| F::constant(c.clone()))
        }
        (SwModel::Symbolic(m), weyl_hir::sir::SwEffective::Symbolic(e)) => {
            verify_projection(value, &m.data.h0, &e.data.terms, Clone::clone)
        }
        _ => Err("spin manifold and expansion use different fields".into()),
    };
    let outcome = match &res {
        Ok(()) => weyl_types::verdict::VerdictOutcome::Pass,
        Err(message) => weyl_types::verdict::VerdictOutcome::Fail {
            kind: weyl_types::verdict::FailureKind::DerivationRefuted,
            message: message.clone(),
            first_bad_order: None,
            hints: Vec::new(),
            counterexample: None,
        },
    };
    artifacts.push_verification(weyl_types::verdict::VerificationRecord {
        subject,
        verifier: weyl_types::verdict::VerifierKind::SwSpinBlock,
        oracle_name: "sw.spin_block".to_string(),
        outcome,
        coverage: Some(format!(
            "exact spin-block projection at N={}, order {}",
            value.particles, value.order
        )),
        certified_bound: None,
        notes: Vec::new(),
    });
    res
}

fn verify_projection<T>(
    value: &Manifold,
    h0: &[weyl_hir::sir::FermiTerm<T>],
    terms: &weyl_hir::sir::SwTermSeries<T>,
    lift: impl Fn(&T) -> F,
) -> Result<(), String> {
    if value.terms.len() != terms.len() + 1
        || value.basis.values().flatten().map(Vec::len).sum::<usize>() != value.dimension
    {
        return Err("incomplete spin manifold".into());
    }
    let zero = vec![0; value.variables.len()];
    for ((e, op), order) in std::iter::once((&zero, h0))
        .chain(terms.iter().map(|(e, t)| (e, t.as_slice())))
        .zip(&value.terms)
    {
        if e != &order.exponent || order.blocks.len() != value.basis.len() {
            return Err("inconsistent spin block index".into());
        }
        for (&j, ladders) in &value.basis {
            let block = order.blocks.get(&j).ok_or("missing spin block")?;
            weyl_oracle::sw::verify_spin_block(op, ladders, block, &lift, value.particles, j)?;
        }
    }
    Ok(())
}

pub(super) struct Query<'a> {
    target: &'a str,
    indices: Vec<u32>,
    powers: Vec<u8>,
}
pub(super) fn query<'a>(
    hir: &'a HirModule,
    callee: &str,
    args: &[ExprId],
) -> Result<Query<'a>, String> {
    let target = args
        .first()
        .and_then(|&a| name(hir, a))
        .ok_or("expected a named spin manifold")?;
    let Some(Expr::Call {
        callee: ctor,
        args: inputs,
    }) = hir.define_body(target).map(|id| &hir.exprs[id])
    else {
        return Err(format!("{target} is not a spin manifold"));
    };
    if ctor != "spin_manifold" {
        return Err(format!("{target} is not a spin manifold"));
    }
    let (model, _, _) = request(hir, inputs)?;
    let count = weyl_hir::hir::spin_block_indices(callee).ok_or("unknown manifold operation")?;
    let structural = matches!(
        callee,
        "spin_dimension" | "spin_invariant_dimension" | "spin_multiplicity"
    );
    let exps = if structural { 0 } else { model.vars().len() };
    if args.len() != 1 + count + exps {
        return Err(format!(
            "{callee} expects a spin manifold, {count} indices and {exps} exponents"
        ));
    }
    let indices = args[1..1 + count]
        .iter()
        .map(|&id| index(hir, id))
        .collect::<Result<Vec<_>, _>>()?;
    let powers = args[1 + count..]
        .iter()
        .map(|&id| u8::try_from(index(hir, id)?).map_err(|_| "exponent too large".to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    if powers.iter().copied().map(u32::from).sum::<u32>() > *model.order() {
        return Err("requested coefficient exceeds the declared SW order".into());
    }
    if callee == "spin_moment" && indices[0] > 32 {
        return Err("spin_moment supports powers 0 through 32".into());
    }
    Ok(Query {
        target,
        indices,
        powers,
    })
}

impl Query<'_> {
    pub(super) fn eval(
        self,
        cx: &PassCx,
        callee: &str,
        parameters: &[smol_str::SmolStr],
    ) -> Result<F, String> {
        let model = cx
            .spin_manifolds
            .get(self.target)
            .ok_or("spin manifold unavailable")?;
        let i = &self.indices;
        let f = match callee {
            "spin_dimension" => return Ok(scalar(q(model.dimension as i64))),
            "spin_invariant_dimension" => return Ok(scalar(q(model.invariant_dimension as i64))),
            "spin_multiplicity" => {
                return Ok(scalar(q(model.basis.get(&i[0]).map_or(0, Vec::len) as i64)));
            }
            "spin_dot" => model.dot(i[0] as usize, &self.powers)?,
            "spin_entry" | "spin_entry_im" => {
                model.entry(i[0], i[1] as usize, i[2] as usize, &self.powers)?
            }
            "spin_moment" => model.moment(i[0], &self.powers)?,
            _ => return Err("unknown manifold operation".into()),
        };
        let value = if callee == "spin_entry_im" {
            f.sub(&f.conj())
                .scale(&C::new(Q::zero(), Q::new_i64(-1, 2).unwrap()))
        } else {
            f.add(&f.conj()).scale(&C::ratio(1, 2))
        };
        // Operators from different expansions can use different local scale indices.
        if parameters == model.parameters {
            return Ok(value);
        }
        let indices = model
            .parameters
            .iter()
            .map(|p| {
                parameters
                    .binary_search(p)
                    .expect("collected energy parameter")
            })
            .collect::<Vec<_>>();
        let mut out = F::zero();
        for (exponent, c) in value.num.terms {
            let mut mapped = vec![0; parameters.len()];
            for (i, k) in exponent.into_iter().enumerate() {
                mapped[indices[i]] = k;
            }
            out.num.add_term(mapped, c);
        }
        for (form, power) in value.den {
            let mut mapped = vec![Q::zero(); parameters.len()];
            for (i, c) in form.coeffs.into_iter().enumerate() {
                mapped[indices[i]] = c;
            }
            for _ in 0..power {
                out = out.div_linear(&mapped).ok_or("zero energy denominator")?;
            }
        }
        Ok(out)
    }
}
