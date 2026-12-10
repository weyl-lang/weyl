//! Lower the equivariant network to sparse contractions over a fixed neighbour graph.
use super::*;
use crate::graph::{Graph, Id, Term, act};

impl EquivariantNetwork {
    pub(crate) fn energy_graph(
        &self,
        g: &mut Graph,
        basis: &EquivariantBasis,
        config: &Configuration,
        edges: &[Edge],
        xyz: &[[Id; 3]],
    ) -> Result<Id, NeuralError> {
        let c = self.channels;
        let atoms = config.atoms();
        let species = self.species_embedding.len();
        let r = basis.radial.len();
        let mut radial = Vec::new();
        let mut harmonics = Vec::new();
        for edge in edges {
            g.deadline.check()?;
            let mut field = |value: f64, gradient: [f64; 3]| {
                let base = g.input(value);
                if xyz.is_empty() {
                    return base;
                }
                let mut terms = vec![(base, 0, 1.)];
                for k in 0..3 {
                    terms.push((xyz[edge.src][k], 0, gradient[k] as f32));
                    terms.push((xyz[edge.dst][k], 0, -gradient[k] as f32));
                }
                g.row(terms, 0)
            };
            radial.push(
                edge.radial
                    .iter()
                    .zip(&edge.d_radial)
                    .map(|(&v, &d)| field(v, edge.unit.map(|x| x * d)))
                    .collect::<Vec<_>>(),
            );
            harmonics.push(
                edge.sh
                    .iter()
                    .zip(&edge.d_sh)
                    .map(|(sh, ds)| {
                        sh.iter()
                            .zip(ds)
                            .map(|(&v, &d)| field(v, d))
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>(),
            );
        }
        let mut h = Features::new(atoms, &[Irrep::SCALAR], c, 0u32);
        for (i, &s) in config.species.iter().enumerate() {
            g.deadline.check()?;
            for ch in 0..c {
                h[(i, 0, ch)][0] = (1 + s * c + ch) as Id;
            }
        }
        let mut offset = 1 + species * c;
        for (idx, _) in self.layers.iter().enumerate() {
            let p = basis.layer_plan(idx);
            let mut rows = Features::new(atoms, &p.out_irreps, c, Vec::<Term>::new());
            for (e, edge) in edges.iter().enumerate() {
                g.deadline.check()?;
                for (pidx, path) in p.paths.iter().enumerate() {
                    for ch in 0..c {
                        let w = g.row(
                            (0..r)
                                .map(|j| {
                                    ((offset + (pidx * c + ch) * r + j) as Id, radial[e][j], 1.)
                                })
                                .collect(),
                            0,
                        );
                        let inputs: Vec<_> = h[(edge.src, path.in_irrep, ch)]
                            .iter()
                            .map(|&i| g.row(vec![(i, w, 1.)], 0))
                            .collect();
                        for &(a, b, k, coefficient) in &path.cg {
                            rows[(edge.dst, path.out_irrep, ch)][k].push((
                                inputs[a],
                                harmonics[e][path.l_edge][b],
                                coefficient as f32,
                            ));
                        }
                    }
                }
            }
            offset += p.paths.len() * c * r;
            let mut msg = Features::new(atoms, &p.out_irreps, c, 0u32);
            for (out, terms) in msg.data.iter_mut().zip(rows.data) {
                *out = g.row(terms, 0);
            }
            let mix = offset;
            let skip = mix + p.out_irreps.len() * c * c;
            let bias = skip + species * p.self_pairs.len() * c * c;
            let gate = bias + species * c;
            let gb = gate + p.gated_irreps.len() * c * c;
            offset = gb + p.gated_irreps.len() * c;
            let mut pre = Features::new(atoms, &p.out_irreps, c, 0u32);
            let mut next = Features::new(atoms, &p.out_irreps, c, 0u32);
            for (i, &s) in config.species.iter().enumerate() {
                g.deadline.check()?;
                for (b, ir) in p.out_irreps.iter().enumerate() {
                    for co in 0..c {
                        for m in 0..ir.dim() {
                            let mut terms = (0..c)
                                .map(|ci| {
                                    ((mix + (b * c + co) * c + ci) as Id, msg[(i, b, ci)][m], 1.)
                                })
                                .collect::<Vec<_>>();
                            for (j, &(a, to)) in p.self_pairs.iter().enumerate() {
                                if b == to {
                                    terms.extend((0..c).map(|ci| {
                                        (
                                            (skip
                                                + ((s * p.self_pairs.len() + j) * c + co) * c
                                                + ci)
                                                as Id,
                                            h[(i, a, ci)][m],
                                            1.,
                                        )
                                    }));
                                }
                            }
                            if b == 0 {
                                terms.push(((bias + s * c + co) as Id, 0, 1.));
                            }
                            pre[(i, b, co)][m] = g.row(terms, 0);
                        }
                    }
                }
                for co in 0..c {
                    next[(i, 0, co)][0] =
                        g.row(vec![(pre[(i, 0, co)][0], 0, 1.)], act(self.activation));
                }
                for (j, &b) in p.gated_irreps.iter().enumerate() {
                    for co in 0..c {
                        let mut terms: Vec<_> = (0..c)
                            .map(|ci| {
                                ((gate + (j * c + co) * c + ci) as Id, pre[(i, 0, ci)][0], 1.)
                            })
                            .collect();
                        terms.push(((gb + j * c + co) as Id, 0, 1.));
                        let sig = g.row(terms, 3);
                        for m in 0..p.out_irreps[b].dim() {
                            next[(i, b, co)][m] = g.row(vec![(sig, pre[(i, b, co)][m], 1.)], 0);
                        }
                    }
                }
            }
            h = next;
        }
        let irreps = basis.hidden_irreps();
        let offsets: Vec<_> = self
            .readout
            .iter()
            .map(|net| {
                let at = offset;
                offset += net
                    .weights
                    .iter()
                    .flatten()
                    .map(|row| row.len() + 1)
                    .sum::<usize>();
                at as Id
            })
            .collect();
        let mut energy = Vec::new();
        for (i, &s) in config.species.iter().enumerate() {
            g.deadline.check()?;
            let mut inputs = Vec::new();
            for (b, ir) in irreps.iter().enumerate() {
                for ch in 0..c {
                    let v = &h[(i, b, ch)];
                    inputs.push(if ir.is_scalar() {
                        v[0]
                    } else {
                        g.row(v.iter().map(|&x| (x, x, 1.)).collect(), 0)
                    });
                }
            }
            energy.push((g.mlp(&self.readout[s], inputs, offsets[s]), 0, 1.));
        }
        Ok(g.row(energy, 0))
    }

    pub(crate) fn gpu_prediction(
        &self,
        basis: &EquivariantBasis,
        c: &Configuration,
        edges: &[Edge],
        params: bool,
        deadline: crate::Deadline,
    ) -> Option<(f64, Vec<[f64; 3]>, Vec<f64>)> {
        if edges.len() * self.parameter_count() < 32768
            || weyl_num::device::Compute::hardware(false).is_none()
        {
            return None;
        }
        let weights = self.parameters();
        let mut g = Graph::new(&weights);
        g.deadline = deadline;
        let xyz = (0..c.atoms())
            .map(|_| std::array::from_fn(|_| g.input(0.)))
            .collect::<Vec<_>>();
        let e = self.energy_graph(&mut g, basis, c, edges, &xyz).ok()?;
        let mut queries = vec![(e, false)];
        queries.extend(xyz.iter().flatten().map(|&i| (i, true)));
        if params {
            queries.extend((1..=weights.len()).map(|i| (i as Id, true)));
        }
        let y = g.run(e, 0, 0., &queries)?;
        let end = 1 + 3 * c.atoms();
        Some((
            y[0],
            y[1..end]
                .as_chunks::<3>()
                .0
                .iter()
                .map(|v| [-v[0], -v[1], -v[2]])
                .collect(),
            y[end..].to_vec(),
        ))
    }
}
