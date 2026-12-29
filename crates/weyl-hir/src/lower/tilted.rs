//! Exact single-site change of basis for a uniform tilted qubit field.
//! If H₀ = −Σ(x X + z Z), r² = x² + z² and r is a positive integer,
//! Z'=(x X + z Z)/r, X'=(z X − x Z)/r and Y'=Y are Pauli axes.
//! Then Q=Σ(1−Z')/2 has level spacing 2r in energy units.

use super::*;
use weyl_canonical::{
    PauliAxis::{X, Y, Z},
    Phase,
};

pub(crate) struct Tilt {
    radius: Rational,
    sin: Rational,
    cos: Rational,
}

impl Tilt {
    pub(crate) fn detect(hir: &HirModule, h0: &[HamTerm]) -> Option<Self> {
        if !hir.lattice.bulk_orbit() || h0.len() < 2 {
            return None;
        }
        let units: Vec<_> = hir
            .items
            .iter()
            .filter_map(|(_, item)| match item {
                Item::Units(u) => Some(u.names.iter()),
                _ => None,
            })
            .flatten()
            .collect();
        let (mut x, mut z) = (Rational::zero(), Rational::zero());
        for term in h0 {
            let (phase, factors) = query::pauli_expr_phase(hir, term.body)?;
            let ((offset, site), axis) = factors.first_key_value()?;
            let uniform = match &term.domain {
                Some(DomainExpr::Vertices(host) | DomainExpr::Sites(host)) => {
                    host.is_empty() || *host == hir.lattice.name
                }
                Some(DomainExpr::Named(name)) => name == site,
                _ => false,
            };
            if !uniform
                || !term.extra_domains.is_empty()
                || factors.len() != 1
                || *offset != weyl_types::CellOffset::default()
                || site.contains('·')
            {
                return None;
            }
            let coeff = in_units(&query::coeff_poly(hir, term)?, &units);
            let [(powers, c)] = coeff.terms.as_slice() else {
                return None;
            };
            if !powers.is_empty() {
                return None;
            }
            let component = match axis {
                X => &mut x,
                Z => &mut z,
                Y => return None,
            };
            *component = match phase {
                Phase::One => &*component - c,
                Phase::MinusOne => &*component + c,
                _ => return None,
            };
        }
        if x.is_zero() || z.is_zero() {
            return None;
        }
        let square = &x * &x + &z * &z;
        let radius = Rational::from_bigint(square.numer().sqrt());
        if &radius * &radius != square {
            return None;
        }
        Some(Self {
            sin: &x / &radius,
            cos: &z / &radius,
            radius,
        })
    }

    /// Keep one diagonal term per translated basis vertex. Rotate every
    /// perturbation factor before computing the allowed changes in Q.
    pub(super) fn rotate(&self, terms: Vec<TermTemplate>, vertices: usize) -> Vec<TermTemplate> {
        // A missing placement cannot be interpreted as a one-site field.
        if terms
            .iter()
            .any(|t| t.tags.is_unperturbed && t.local.factors.len() != 1)
        {
            return terms;
        }
        let mut out = Vec::new();
        let mut kept_h0 = 0;
        for mut term in terms {
            if term.tags.is_unperturbed {
                if kept_h0 < vertices {
                    kept_h0 += 1;
                    term.coeff = ParamPoly::constant(-self.radius.clone());
                    term.local.factors[0].axis = Z;
                    out.push(term);
                }
                continue;
            }
            let first = out.len();
            out.push(term);
            for i in 0..out[first].local.factors.len() {
                let (cx, cz) = match out[first].local.factors[i].axis {
                    X => (self.cos.clone(), self.sin.clone()),
                    Z => (-self.sin.clone(), self.cos.clone()),
                    Y => continue,
                };
                for j in first..out.len() {
                    let mut second = out[j].clone();
                    for (part, c, axis) in [(&mut out[j], &cx, X), (&mut second, &cz, Z)] {
                        part.local.factors[i].axis = axis;
                        for (_, v) in &mut part.coeff.terms {
                            *v = &*v * c;
                        }
                    }
                    out.push(second);
                }
            }
        }
        for term in &mut out {
            let factors = &term.local.factors;
            if let Some(ty) = &mut term.tags.op_ty {
                ty.reps.pauli = GradeSet::Single(weyl_types::PauliGrade {
                    factors: factors
                        .iter()
                        .map(|f| ((f.offset, f.sublattice.clone()), f.axis))
                        .collect(),
                });
            }
            let n = factors.iter().filter(|f| f.axis != Z).count() as i32;
            term.tags.allowed_delta_q = (-n..=n).step_by(2).collect();
            term.tags.allowed_delta_q_sym = term
                .tags
                .allowed_delta_q
                .iter()
                .map(|&q| ParamPoly::constant(Rational::from_i64(i64::from(q))))
                .collect();
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_tilt() -> Tilt {
        Tilt {
            radius: Rational::from_i64(5),
            sin: Rational::new_i64(3, 5).unwrap(),
            cos: Rational::new_i64(4, 5).unwrap(),
        }
    }

    fn template(name: &str, is_unperturbed: bool, factors: Vec<LocalFactor>) -> TermTemplate {
        TermTemplate {
            name: SmolStr::new(name),
            coeff: ParamPoly::constant(Rational::one()),
            local: LocalOp { factors },
            orbit: OrbitSpec {
                region_name: SmolStr::new("bulk"),
                region_class: RegionClassId(0),
                translation_axes: vec![SmolStr::new("x")],
            },
            tags: TermTags {
                herm: weyl_types::Herm::Herm,
                is_unperturbed,
                op_ty: None,
                allowed_delta_q: Vec::new(),
                allowed_delta_q_sym: Vec::new(),
            },
        }
    }

    fn factor(sublattice: &str, axis: weyl_canonical::PauliAxis) -> LocalFactor {
        LocalFactor {
            offset: weyl_types::CellOffset::default(),
            sublattice: SmolStr::new(sublattice),
            axis,
        }
    }

    #[test]
    fn rotate_leaves_terms_with_missing_h0_factors_unchanged() {
        let tilt = test_tilt();
        let terms = vec![
            template("h0_empty", true, Vec::new()),
            template("v", false, vec![factor("a", X)]),
        ];
        let rotated = tilt.rotate(terms.clone(), 1);
        assert_eq!(rotated, terms);
    }

    #[test]
    fn rotate_counts_kept_h0_independently_of_preceding_perturbations() {
        let tilt = test_tilt();
        let terms = vec![
            template("v", false, vec![factor("a", X)]),
            template("h0_x0", true, vec![factor("a", X)]),
            template("h0_z0", true, vec![factor("a", Z)]),
            template("h0_x1", true, vec![factor("b", X)]),
            template("h0_z1", true, vec![factor("b", Z)]),
        ];
        let rotated = tilt.rotate(terms, 2);
        let h0: Vec<_> = rotated.iter().filter(|t| t.tags.is_unperturbed).collect();
        let pert: Vec<_> = rotated.iter().filter(|t| !t.tags.is_unperturbed).collect();
        assert_eq!(h0.len(), 2);
        for term in h0 {
            assert_eq!(term.coeff, ParamPoly::constant(Rational::from_i64(-5)));
            assert_eq!(term.local.factors[0].axis, Z);
            assert_eq!(term.tags.allowed_delta_q, vec![0]);
        }
        assert_eq!(pert.len(), 2);
        assert_eq!(pert[0].local.factors[0].axis, X);
        assert_eq!(pert[0].tags.allowed_delta_q, vec![-1, 1]);
        assert_eq!(pert[1].local.factors[0].axis, Z);
        assert_eq!(pert[1].tags.allowed_delta_q, vec![0]);
    }
}
