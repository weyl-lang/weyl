//! Exact finite-depth local-unitary witnesses and phase-separating invariants.
use crate::MatrixUnitOp;
use std::collections::BTreeSet;
use std::sync::Arc;
use weyl_canonical::OperatorAlgebra;
use weyl_num::Cyclotomic;

#[derive(Debug, Clone)]
pub struct LuGate {
    pub sites: Vec<u32>,
    pub op: MatrixUnitOp,
}
#[derive(Debug, Clone, Default)]
pub struct LuLayer {
    pub gates: Vec<LuGate>,
}
#[derive(Debug, Clone, Default)]
pub struct LuCircuit {
    pub layers: Vec<LuLayer>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LuCircuitSummary {
    pub depth: usize,
    pub max_support: usize,
}

/// A static unitary check tied to an immutable circuit. A different circuit
/// or a choice of metric requires its own check.
pub struct CheckedLuCircuit {
    circuit: Arc<LuCircuit>,
    summary: LuCircuitSummary,
}

impl CheckedLuCircuit {
    pub fn new(circuit: &Arc<LuCircuit>) -> Result<Self, String> {
        Ok(Self {
            summary: circuit.verify(None)?,
            circuit: circuit.clone(),
        })
    }

    pub fn summary(&self) -> &LuCircuitSummary {
        &self.summary
    }

    pub fn verify_hamiltonian_equivalence(
        &self,
        h_from: &[MatrixUnitOp],
        h_to: &[MatrixUnitOp],
        emit: impl FnMut(&MatrixUnitOp, &MatrixUnitOp, &MatrixUnitOp),
    ) -> Result<(), String> {
        self.circuit.compare_hamiltonians(h_from, h_to, None, emit)
    }
}

impl LuCircuit {
    pub fn verify(&self, metric: Option<&[Cyclotomic]>) -> Result<LuCircuitSummary, String> {
        let mut max_support = 0;
        let mut space = None;
        for (i, layer) in self.layers.iter().enumerate() {
            let mut occupied = BTreeSet::new();
            for (j, gate) in layer.gates.iter().enumerate() {
                if gate.sites.iter().any(|s| !occupied.insert(*s)) {
                    return Err(format!("layer {i} has overlapping or repeated gate sites"));
                }
                if gate.op.sites().iter().any(|s| !gate.sites.contains(s)) {
                    return Err(format!(
                        "layer {i} gate {j} operator acts outside its declared sites"
                    ));
                }
                let shape = (gate.op.order(), gate.op.dim());
                if space.is_some_and(|old| old != shape) {
                    return Err("gate coefficient fields or local dimensions differ".into());
                }
                space = Some(shape);
                let unitary =
                    metric.map_or_else(|| gate.op.is_unitary(), |m| gate.op.is_metric_unitary(m));
                if !unitary {
                    return Err(format!("layer {i} gate {j} is not unitary"));
                }
                max_support = max_support.max(gate.sites.len());
            }
        }
        Ok(LuCircuitSummary {
            depth: self.layers.len(),
            max_support,
        })
    }
    /// `U h U†`, layer by layer, conjugating only by gates that meet the current
    /// support. Skipping a disjoint gate is exact only for unitary gates, so the
    /// circuit must pass [`Self::verify`]; metric witnesses conjugate by the metric
    /// adjoint inside [`Self::verify_hamiltonian_equivalence`].
    pub fn conjugate_term(&self, term: &MatrixUnitOp) -> MatrixUnitOp {
        self.conjugate(term, None, &mut |_, _, _| {})
    }
    fn conjugate(
        &self,
        term: &MatrixUnitOp,
        metric: Option<&[Cyclotomic]>,
        emit: &mut impl FnMut(&MatrixUnitOp, &MatrixUnitOp, &MatrixUnitOp),
    ) -> MatrixUnitOp {
        let mut out = term.clone();
        for layer in &self.layers {
            for gate in &layer.gates {
                if !gate.op.sites().iter().any(|s| out.sites().contains(s)) {
                    continue;
                }
                let adjoint =
                    metric.map_or_else(|| gate.op.adjoint(), |m| gate.op.metric_adjoint(m));
                let step = gate.op.mul(&out);
                emit(&gate.op, &out, &step);
                out = step.mul(&adjoint);
                emit(&step, &adjoint, &out);
            }
        }
        out
    }
    pub fn verify_hamiltonian_equivalence(
        &self,
        h_from: &[MatrixUnitOp],
        h_to: &[MatrixUnitOp],
        metric: Option<&[Cyclotomic]>,
        emit: impl FnMut(&MatrixUnitOp, &MatrixUnitOp, &MatrixUnitOp),
    ) -> Result<(), String> {
        self.verify(metric)?;
        self.compare_hamiltonians(h_from, h_to, metric, emit)
    }

    fn compare_hamiltonians(
        &self,
        h_from: &[MatrixUnitOp],
        h_to: &[MatrixUnitOp],
        metric: Option<&[Cyclotomic]>,
        mut emit: impl FnMut(&MatrixUnitOp, &MatrixUnitOp, &MatrixUnitOp),
    ) -> Result<(), String> {
        let Some(first) = h_from.first().or(h_to.first()) else {
            return Ok(());
        };
        if h_from
            .iter()
            .chain(h_to)
            .chain(
                self.layers
                    .iter()
                    .flat_map(|l| l.gates.iter().map(|g| &g.op)),
            )
            .any(|op| (op.order(), op.dim()) != (first.order(), first.dim()))
        {
            return Err("Hamiltonian and circuit fields or local dimensions differ".into());
        }
        let lhs = h_from.iter().fold(first.zero_like(), |sum, h| {
            sum.add(&self.conjugate(h, metric, &mut emit))
        });
        let rhs = h_to.iter().fold(first.zero_like(), |sum, h| sum.add(h));
        if lhs == rhs {
            emit(&lhs, &lhs.identity_like(), &rhs);
            Ok(())
        } else {
            let difference = lhs.sub(&rhs);
            let (indices, value) = difference
                .terms()
                .first_key_value()
                .expect("nonzero difference");
            Err(format!(
                "LU Hamiltonian equivalence fails at sites {:?}, matrix indices {indices:?}: lhs - rhs = {value}",
                difference.sites()
            ))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PhaseInvariant {
    TorusGsd(usize),
    TSpectrum(Vec<Cyclotomic>),
    /// SPT invariant under symmetry-preserving LU. The group identifies the
    /// common symmetry and generator convention.
    H3Class {
        group: String,
        class: Vec<u32>,
    },
}
/// A separating invariant is a witness; agreement is not an LU construction.
pub fn check_lu_inequivalent(
    left: &[PhaseInvariant],
    right: &[PhaseInvariant],
) -> Result<String, String> {
    for a in left {
        for b in right {
            match (a, b) {
                (PhaseInvariant::TorusGsd(x), PhaseInvariant::TorusGsd(y)) if x != y => {
                    return Ok(format!("torus GSD separates phases: {x} versus {y}"));
                }
                (PhaseInvariant::TSpectrum(x), PhaseInvariant::TSpectrum(y)) => {
                    let spectrum = |values: &[Cyclotomic]| {
                        format!(
                            "{{{}}}",
                            values
                                .iter()
                                .map(ToString::to_string)
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    };
                    let separation = || {
                        format!(
                            "modular T-spectrum separates phases: {} versus {}",
                            spectrum(x),
                            spectrum(y)
                        )
                    };
                    let mut remaining = y.clone();
                    let mut undecidable = false;
                    for v in x {
                        let mut found = None;
                        let mut overflowed = false;
                        for (i, w) in remaining.iter().enumerate() {
                            if let (Some(rv), Some(rw)) = (v.as_rational(), w.as_rational()) {
                                if rv == rw {
                                    found = Some(i);
                                    break;
                                }
                                continue;
                            }
                            let order =
                                num_integer::lcm(u64::from(v.order()), u64::from(w.order()));
                            let Ok(n) = u32::try_from(order) else {
                                overflowed = true;
                                continue;
                            };
                            if v.embed(n) == w.embed(n) {
                                found = Some(i);
                                break;
                            }
                        }
                        if let Some(i) = found {
                            remaining.remove(i);
                        } else if overflowed {
                            undecidable = true;
                            break;
                        } else {
                            return Ok(separation());
                        }
                    }
                    if !undecidable && !remaining.is_empty() {
                        return Ok(separation());
                    }
                }
                (
                    PhaseInvariant::H3Class { group: g, class: x },
                    PhaseInvariant::H3Class { group: h, class: y },
                ) if g == h && x != y => {
                    return Ok(format!(
                        "H³({g}, U(1)) separates symmetry-preserving LU phases: {x:?} versus {y:?}"
                    ));
                }
                _ => {}
            }
        }
    }
    Err("no supplied invariant separates the phases".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn x(site: u32) -> MatrixUnitOp {
        MatrixUnitOp::ket_bra(4, 2, site, 0, 1).add(&MatrixUnitOp::ket_bra(4, 2, site, 1, 0))
    }
    fn z(site: u32) -> MatrixUnitOp {
        MatrixUnitOp::diag(
            4,
            2,
            site,
            &[Cyclotomic::one(4), Cyclotomic::from_i64(4, -1)],
        )
    }
    #[test]
    fn local_layers_and_hamiltonian_sums() {
        let circuit = LuCircuit {
            layers: vec![LuLayer {
                gates: vec![
                    LuGate {
                        sites: vec![0],
                        op: x(0),
                    },
                    LuGate {
                        sites: vec![9],
                        op: z(9),
                    },
                ],
            }],
        };
        assert_eq!(
            circuit.verify(None).unwrap(),
            LuCircuitSummary {
                depth: 1,
                max_support: 1
            }
        );
        let negative = z(0).scale(&Cyclotomic::from_i64(4, -1));
        assert_eq!(circuit.conjugate_term(&z(0)), negative);
        circuit
            .verify_hamiltonian_equivalence(
                &[z(0), z(1)],
                &[negative.add(&z(1))],
                None,
                |_, _, _| {},
            )
            .unwrap();
        assert!(
            circuit
                .verify_hamiltonian_equivalence(&[z(0)], &[z(0)], None, |_, _, _| {})
                .is_err()
        );
        let overlap = LuCircuit {
            layers: vec![LuLayer {
                gates: vec![
                    LuGate {
                        sites: vec![0],
                        op: x(0),
                    },
                    LuGate {
                        sites: vec![0],
                        op: z(0),
                    },
                ],
            }],
        };
        assert!(overlap.verify(None).unwrap_err().contains("overlapping"));
        let lie = LuCircuit {
            layers: vec![LuLayer {
                gates: vec![LuGate {
                    sites: vec![0],
                    op: x(1),
                }],
            }],
        };
        assert!(lie.verify(None).unwrap_err().contains("outside"));
        let bad = LuCircuit {
            layers: vec![LuLayer {
                gates: vec![LuGate {
                    sites: vec![0],
                    op: x(0).scale(&Cyclotomic::from_i64(4, 2)),
                }],
            }],
        };
        assert!(bad.verify(None).unwrap_err().contains("not unitary"));
    }
    #[test]
    fn shared_unitary_diagnostics_are_bound_to_the_circuit() {
        let mut raw = Arc::new(LuCircuit {
            layers: vec![LuLayer {
                gates: vec![LuGate {
                    sites: vec![0],
                    op: x(0),
                }],
            }],
        });
        let checked = CheckedLuCircuit::new(&raw).unwrap();
        Arc::make_mut(&mut raw).layers[0].gates[0].op = x(0).scale(&Cyclotomic::from_i64(4, 2));
        assert!(CheckedLuCircuit::new(&raw).is_err());
        assert_eq!(checked.summary().depth, 1);
        let negative = z(0).scale(&Cyclotomic::from_i64(4, -1));
        checked
            .verify_hamiltonian_equivalence(&[z(0)], &[negative], |_, _, _| {})
            .unwrap();
        assert!(
            checked
                .verify_hamiltonian_equivalence(&[z(0)], &[z(0)], |_, _, _| {})
                .is_err()
        );
    }

    #[test]
    fn metric_unitarity_uses_metric_adjoint_in_equivalence() {
        let two = Cyclotomic::from_i64(4, 2);
        let half = two.inv().unwrap();
        let op = MatrixUnitOp::ket_bra(4, 2, 0, 0, 1)
            .scale(&two)
            .add(&MatrixUnitOp::ket_bra(4, 2, 0, 1, 0).scale(&half));
        let circuit = LuCircuit {
            layers: vec![LuLayer {
                gates: vec![LuGate { sites: vec![0], op }],
            }],
        };
        let metric = [Cyclotomic::one(4), Cyclotomic::from_i64(4, 4)];
        let boost = MatrixUnitOp::identity(4, 2)
            .scale(&Cyclotomic::from_i64(4, 5))
            .add(&x(0).scale(&metric[1]))
            .scale(&Cyclotomic::from_i64(4, 3).inv().unwrap());
        let indefinite = [Cyclotomic::one(4), Cyclotomic::from_i64(4, -1)];
        let pseudo = LuCircuit {
            layers: vec![LuLayer {
                gates: vec![LuGate {
                    sites: vec![0],
                    op: boost,
                }],
            }],
        };
        assert!(pseudo.verify(Some(&indefinite)).is_err());
        assert!(circuit.verify(None).is_err());
        circuit.verify(Some(&metric)).unwrap();
        circuit
            .verify_hamiltonian_equivalence(
                &[MatrixUnitOp::ket_bra(4, 2, 0, 0, 1)],
                &[MatrixUnitOp::ket_bra(4, 2, 0, 1, 0).scale(&(&half * &half))],
                Some(&metric),
                |_, _, _| {},
            )
            .unwrap();
    }
    #[test]
    fn exact_phase_invariants_and_multisets() {
        let tc = vec![
            Cyclotomic::one(2),
            Cyclotomic::one(2),
            Cyclotomic::one(2),
            Cyclotomic::from_i64(2, -1),
        ];
        let ds = vec![
            Cyclotomic::one(4),
            Cyclotomic::one(4),
            Cyclotomic::root(4, 1),
            Cyclotomic::root(4, -1),
        ];
        assert!(
            check_lu_inequivalent(
                &[
                    PhaseInvariant::TorusGsd(4),
                    PhaseInvariant::TSpectrum(tc.clone())
                ],
                &[PhaseInvariant::TorusGsd(4), PhaseInvariant::TSpectrum(ds)]
            )
            .unwrap()
            .contains("T-spectrum")
        );
        let mut same: Vec<_> = tc.iter().map(|x| x.embed(4).unwrap()).collect();
        same.reverse();
        assert!(
            check_lu_inequivalent(
                &[PhaseInvariant::TSpectrum(tc)],
                &[PhaseInvariant::TSpectrum(same)]
            )
            .is_err()
        );
        assert!(
            check_lu_inequivalent(
                &[PhaseInvariant::H3Class {
                    group: "Z2".into(),
                    class: vec![0]
                }],
                &[PhaseInvariant::H3Class {
                    group: "Z2".into(),
                    class: vec![1]
                }]
            )
            .unwrap()
            .contains("symmetry-preserving")
        );
    }
}
