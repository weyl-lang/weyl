//! Half-filled two-orbital dimers in a finite numeric SW expansion.
use serde::Serialize;
use weyl_num::Rational;
use weyl_series::spin_manifold::Manifold;

#[derive(Debug, Clone, Serialize)]
pub struct Coupling {
    pub exponent: Vec<u8>,
    pub constant: Rational,
    pub bilinear: Rational,
    pub biquadratic: Rational,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Exchange {
    Resolved {
        energy: Rational,
        terms: Vec<Coupling>,
    },
    Unavailable {
        reason: String,
    },
}

pub(crate) fn candidate(model: &weyl_hir::FermiSwModel) -> bool {
    model.lattice.is_none()
        && model.geometry.sites == 2
        && model.modes.len() == 8
        && model.spin.as_ref().is_some_and(|s| s.doublets.len() == 4)
        && model.bose_modes.is_empty()
        && model.spins.is_empty()
}

/// Backward-compatible view of a multiplicity-free pair of spin-one sites.
pub(crate) fn triplets(m: &Manifold) -> Result<Exchange, String> {
    if m.dimension != 9
        || m.invariant_dimension != 3
        || m.basis.keys().copied().ne([0, 2, 4])
        || m.terms[0].dot_powers.is_none()
    {
        return Err("the N=4 space is not a product of two spin-1 triplets; use spin_manifold to retain all multiplets".into());
    }
    let mut terms = Vec::new();
    for term in &m.terms[1..] {
        let value = |k| {
            m.dot(k, &term.exponent)?
                .eval(&m.reference)
                .and_then(|v| v.as_real().cloned())
                .ok_or_else(|| "invalid exchange coefficient".to_string())
        };
        let (constant, bilinear, biquadratic) = (value(0)?, value(1)?, value(2)?);
        if !constant.is_zero() || !bilinear.is_zero() || !biquadratic.is_zero() {
            terms.push(Coupling {
                exponent: term.exponent.clone(),
                constant,
                bilinear,
                biquadratic,
            });
        }
    }
    let energy = m
        .dot(0, &vec![0; m.variables.len()])?
        .eval(&m.reference)
        .ok_or("invalid ground energy")?
        .re;
    Ok(Exchange::Resolved { energy, terms })
}
