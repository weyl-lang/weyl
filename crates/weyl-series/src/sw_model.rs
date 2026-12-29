//! Between a cluster model ([`FermiSwModel`]) and the operators its expansion runs on: the
//! one place that knows in which words a model is written.

use std::collections::BTreeMap;

use smol_str::SmolStr;
use weyl_canonical::{Coefficient, FermiWord, Monomial, OperatorAlgebra, Poly};
use weyl_sir::{
    FermiSwModel, FermiTerm, MixedWord, SwExpansionKind, SwTermSeries, fermi_poly, fermi_terms,
    mixed_poly_with_bose_caps,
};

use crate::sw::{Expand, Exponent, SwError, SwOptions, SwProblem, SwResult};

/// The words a cluster model is expanded in.
pub trait ClusterWord: Monomial {
    /// The operator of a term list; `None` when it names a spin or a weight the model does
    /// not declare.
    fn read<M, C: Coefficient>(
        model: &FermiSwModel<M>,
        terms: &[FermiTerm<C>],
    ) -> Option<Poly<Self, C>>;

    /// The terms of an operator between physical states of the model.
    fn write<M, C: Coefficient>(model: &FermiSwModel<M>, op: &Poly<Self, C>) -> Vec<FermiTerm<C>>;
}

/// Clusters of fermion modes only, see [`is_fermionic`].
impl ClusterWord for FermiWord {
    fn read<M, C: Coefficient>(
        _: &FermiSwModel<M>,
        terms: &[FermiTerm<C>],
    ) -> Option<Poly<Self, C>> {
        Some(fermi_poly(terms))
    }

    fn write<M, C: Coefficient>(_: &FermiSwModel<M>, op: &Poly<Self, C>) -> Vec<FermiTerm<C>> {
        fermi_terms(op)
    }
}

/// Every cluster.
impl ClusterWord for MixedWord {
    fn read<M, C: Coefficient>(
        model: &FermiSwModel<M>,
        terms: &[FermiTerm<C>],
    ) -> Option<Poly<Self, C>> {
        mixed_poly_with_bose_caps(terms, &model.spins, &model.bose_max_occ)
    }

    fn write<M, C: Coefficient>(model: &FermiSwModel<M>, op: &Poly<Self, C>) -> Vec<FermiTerm<C>> {
        model.physical_terms(op)
    }
}

/// Whether the cluster has fermion modes only, so that [`FermiWord`] suffices.
pub fn is_fermionic<C>(model: &FermiSwModel<C>) -> bool {
    model.bose_modes.is_empty() && model.spins.is_empty()
}

fn read<W: ClusterWord, M, C: Coefficient>(
    model: &FermiSwModel<M>,
    terms: &[FermiTerm<C>],
) -> Result<Poly<W, C>, SwError> {
    W::read(model, terms).ok_or_else(|| {
        SwError::Internal(format!(
            "the cluster model of `{}` names a spin or a weight it does not declare",
            model.name
        ))
    })
}

/// `H₀`, the perturbations and the higher terms of a model as operators.
pub fn problem<W: ClusterWord, C: Coefficient>(
    model: &FermiSwModel<C>,
) -> Result<SwProblem<W, C>, SwError> {
    Ok(SwProblem {
        h0: read(model, &model.h0)?,
        perturbations: model
            .perturbations
            .iter()
            .map(|(name, terms)| Ok((name.clone(), read(model, terms)?)))
            .collect::<Result<_, SwError>>()?,
        higher: model
            .higher
            .iter()
            .map(|(e, terms)| Ok((e.clone(), read(model, terms)?)))
            .collect::<Result<_, SwError>>()?,
    })
}

/// A series of operators as term lists.
pub fn write_series<W: ClusterWord, M, C: Coefficient>(
    model: &FermiSwModel<M>,
    series: &BTreeMap<Exponent, Poly<W, C>>,
) -> SwTermSeries<C> {
    series
        .iter()
        .map(|(e, op)| (e.clone(), W::write(model, op)))
        .collect()
}

/// The observables of the model's `dress O in H_eff` statements in the frame of `result`,
/// to its order.
pub fn dressed<W: ClusterWord, C: Expand<W>>(
    model: &FermiSwModel<C>,
    result: &SwResult<W, C>,
    opts: &SwOptions,
) -> Result<BTreeMap<SmolStr, SwTermSeries<C>>, SwError> {
    if model.kind == SwExpansionKind::Pcut && !model.dressed_probes.is_empty() {
        return Err(SwError::Internal(format!(
            "`{}` is a pCUT expansion, whose flow has no generator to dress an observable with",
            model.name
        )));
    }
    let mut out = BTreeMap::new();
    for (name, series) in &model.dressed_probes {
        let mut total: BTreeMap<Exponent, Poly<W, C>> = BTreeMap::new();
        for (base, terms) in series {
            if base.len() != result.vars.len() {
                return Err(SwError::Internal(format!(
                    "a term of `{name}` has {} exponent(s) for {} parameter(s)",
                    base.len(),
                    result.vars.len()
                )));
            }
            let degree: u32 = base.iter().map(|&k| u32::from(k)).sum();
            let Some(order) = result.order.checked_sub(degree) else {
                continue;
            };
            let op: Poly<W, C> = read(model, terms)?.over();
            let part = C::dress(&result.generator, &op, result.vars.len(), order, opts);
            if let Some(limit) = part.stopped {
                return Err(limit);
            }
            for (e, op) in part.series {
                let e = (base.iter().zip(&e))
                    .map(|(a, b)| a.checked_add(*b))
                    .collect::<Option<Exponent>>()
                    .ok_or(SwError::OrderLimit(result.order))?;
                *total.entry(e).or_default() += op;
            }
        }
        total.retain(|_, op| !op.is_zero());
        out.insert(name.clone(), write_series(model, &total));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sw::schrieffer_wolff;
    use weyl_canonical::{CRational, FermiWord};
    use weyl_num::Rational;

    #[test]
    fn a_probe_term_has_an_exponent_for_every_parameter() {
        let hop = |a: u32, b: u32| FermiTerm {
            coeff: CRational::new(Rational::from_i64(1), Rational::from_i64(0)),
            create: vec![a],
            annihilate: vec![b],
            bose: Vec::new(),
            spin: Vec::new(),
        };
        let mut model = FermiSwModel {
            physical: Default::default(),
            kind: SwExpansionKind::SchriefferWolff,
            name: "H_eff".into(),
            modes: vec!["a".into(), "b".into()],
            h0: vec![hop(0, 0)],
            perturbations: vec![
                ("s".into(), vec![hop(1, 1)]),
                ("t".into(), vec![hop(0, 1), hop(1, 0)]),
            ],
            higher: Vec::new(),
            order: 2,
            symmetry: None,
            spin: None,
            bose_modes: Vec::new(),
            bose_max_occ: Vec::new(),
            host: None,
            spins: Vec::new(),
            geometry: Default::default(),
            lattice: None,
            probes: Vec::new(),
            dressed_probes: vec![("n".into(), vec![(vec![1, 0], vec![hop(0, 0)])])],
        };
        let opts = SwOptions {
            order: 2,
            ..SwOptions::default()
        };
        let problem = problem::<FermiWord, CRational>(&model).unwrap();
        let result = schrieffer_wolff(&problem, &opts).unwrap();
        let series = &dressed(&model, &result, &opts).unwrap()["n"];
        assert!(series.iter().any(|(e, _)| *e == [1, 1]), "{series:?}");

        model.dressed_probes[0].1[0].0 = vec![1];
        assert!(matches!(
            dressed(&model, &result, &opts),
            Err(SwError::Internal(_))
        ));
    }
}
