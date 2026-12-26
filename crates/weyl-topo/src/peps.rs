//! Exact recoupling tensor networks for multiplicity-free string nets.
//!
//! A local recoupling cell has coordinates [a,b,c,d,e,f] and amplitude
//! F^{abc}_d[e,f]. Fixing a gives the virtual loop MPO. Pulling through is
//! the pentagon, with the intermediate fusion channel explicitly summed.
use crate::fusion::{CoherenceEquation, coordinates::Coordinates};
use crate::string_net::{ContractionStep, Face, PlaquetteBlocks, State, StringNet, add};
use crate::{
    ExactTensor, FusionData, GaugeLattice, GroupCohomology, Leg, LegRole, MatrixUnitOp, NCocycle,
    TensorMismatch,
};
use std::collections::{BTreeMap, BTreeSet};
use weyl_canonical::OperatorAlgebra;
use weyl_group::FinGroup;
use weyl_num::Cyclotomic;

pub type PullingThroughDefect = TensorMismatch;
/// Fixed physical outer legs and one closed operator per simple label.
pub type MpoSector = (Vec<u32>, Vec<MatrixUnitOp>);

fn legs(names: &[&str], dim: usize) -> Vec<Leg> {
    names
        .iter()
        .map(|name| Leg::new(*name, dim, LegRole::Virtual))
        .collect()
}
fn entry(t: &ExactTensor, key: &[usize]) -> Cyclotomic {
    t.entries
        .get(key)
        .cloned()
        .unwrap_or_else(|| Cyclotomic::zero(t.n))
}
/// Named-index tensor-network contraction, retaining shared open indices.
/// Joining shared indices is indexed; only the final hidden channels are summed.
fn network(factors: &[(&ExactTensor, &[&str])], output: &[&str]) -> ExactTensor {
    let n = factors[0].0.n;
    let dim = factors[0].0.legs[0].dim;
    let mut names: Vec<&str> = vec![];
    let mut rows = BTreeMap::from([(vec![], Cyclotomic::one(n))]);
    for &(tensor, labels) in factors {
        let shared: Vec<_> = labels
            .iter()
            .enumerate()
            .filter_map(|(j, name)| names.iter().position(|s| s == name).map(|i| (i, j)))
            .collect();
        let fresh: Vec<_> = labels
            .iter()
            .enumerate()
            .filter(|(i, name)| !names.contains(name) && !labels[..*i].contains(name))
            .map(|(i, _)| i)
            .collect();
        let mut index: BTreeMap<Vec<usize>, Vec<_>> = BTreeMap::new();
        for (k, v) in &tensor.entries {
            if labels.iter().enumerate().any(|(i, name)| {
                labels[..i]
                    .iter()
                    .position(|s| s == name)
                    .is_some_and(|j| k[i] != k[j])
            }) {
                continue;
            }
            index
                .entry(shared.iter().map(|&(_, j)| k[j]).collect())
                .or_default()
                .push((k, v));
        }
        let mut next = BTreeMap::new();
        for (k, v) in rows {
            let key: Vec<_> = shared.iter().map(|&(i, _)| k[i]).collect();
            if let Some(matches) = index.get(&key) {
                for (q, w) in matches {
                    let mut key = k.clone();
                    key.extend(fresh.iter().map(|&j| q[j]));
                    let value = &v * *w;
                    let old = next.entry(key).or_insert_with(|| Cyclotomic::zero(n));
                    *old = &*old + &value;
                }
            }
        }
        names.extend(fresh.iter().map(|&j| labels[j]));
        rows = next;
    }
    ExactTensor::from_entries(
        n,
        legs(output, dim),
        rows.into_iter().map(|(k, v)| {
            (
                output
                    .iter()
                    .map(|name| k[names.iter().position(|s| s == name).unwrap()])
                    .collect(),
                v,
            )
        }),
    )
    .unwrap()
}

pub fn check_mpo_pulls_through(
    peps: &ExactTensor,
    mpo: &ExactTensor,
) -> Result<(), PullingThroughDefect> {
    pulling(peps, mpo, None, true)
}

/// Open pentagon coordinates. Index the two paths on the shared legs once.
/// A family generated from the same F data already passed the input checks.
fn pulling(
    a: &ExactTensor,
    m: &ExactTensor,
    mut cert: Option<&mut Coordinates>,
    diagnose: bool,
) -> Result<(), PullingThroughDefect> {
    if a.n != m.n || a.legs.len() != 6 || m.legs != a.legs {
        return Err(TensorMismatch::Shape(
            "MPO and PEPS must share one field and the six recoupling legs".into(),
        ));
    }
    let open = [
        "mpo",
        "virtual_b",
        "physical_c",
        "physical_d",
        "total",
        "incoming_p",
        "incoming_q",
        "outgoing_s",
        "outgoing_t",
    ];
    let mut rows = BTreeMap::<_, CoherenceEquation>::new();
    let mut left = BTreeMap::<_, Vec<_>>::new();
    let mut right = BTreeMap::<_, Vec<_>>::new();
    for (k, v) in &a.entries {
        left.entry((k[0], k[3], k[5])).or_default().push((k, v));
        right
            .entry((k[0], k[1], k[2], k[3], k[4]))
            .or_default()
            .push((k[5], v));
    }
    let mut second = BTreeMap::<_, Vec<_>>::new();
    for (k, v) in &m.entries {
        second.entry((k[0], k[1], k[4])).or_default().push((k, v));
        for &(l, w) in left.get(&(k[4], k[3], k[2])).into_iter().flatten() {
            let key = [k[0], k[1], l[1], l[2], k[3], k[4], l[4], k[2], k[5]];
            rows.entry(key).or_default().pairs.push([v, w]);
        }
    }
    for (k, v) in &m.entries {
        for &(l, w) in second.get(&(k[0], k[5], k[3])).into_iter().flatten() {
            for &(s, u) in right
                .get(&(k[1], k[2], l[2], l[5], k[5]))
                .into_iter()
                .flatten()
            {
                let key = [k[0], k[1], k[2], l[2], l[3], k[4], k[3], s, l[5]];
                rows.entry(key).or_default().right.push([v, w, u]);
            }
        }
    }
    for (key, equation) in rows {
        if diagnose {
            let (lhs, rhs) = equation.values(a.n);
            if lhs != rhs {
                return Err(TensorMismatch::Entry {
                    coords: open.into_iter().map(str::to_owned).zip(key).collect(),
                    lhs,
                    rhs,
                });
            }
        }
        if let Some(c) = cert.as_deref_mut() {
            c.record_equation(&equation);
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct StringNetPeps {
    pub data: FusionData,
    pub a: ExactTensor,
    pub mpos: Vec<ExactTensor>,
}
impl StringNetPeps {
    pub fn from_fusion(data: FusionData) -> Result<Self, String> {
        if data.has_multiplicities() {
            return Err("PEPS requires multiplicity-free fusion data".into());
        }
        let s = data.simples();
        let n = data.n;
        let mut terms = vec![];
        for a in 0..s {
            for b in 0..s {
                for c in 0..s {
                    for d in 0..s {
                        let (left, right) = data.channels(a, b, c, d);
                        for e in &left {
                            for f in &right {
                                terms
                                    .push((vec![a, b, c, d, e.0, f.0], data.f(a, b, c, d, *e, *f)));
                            }
                        }
                    }
                }
            }
        }
        let mut shape = legs(
            &[
                "loop",
                "virtual_left",
                "physical_edge",
                "physical_out",
                "bond_left",
                "bond_right",
            ],
            s,
        );
        shape[0].role = LegRole::MpoBond;
        shape[2].role = LegRole::Physical;
        shape[3].role = LegRole::Physical;
        let a = ExactTensor::from_entries(n, shape, terms)?;
        let mpos = (0..s)
            .map(|label| {
                ExactTensor::from_entries(
                    n,
                    a.legs.clone(),
                    a.entries
                        .iter()
                        .filter(|(k, _)| k[0] == label)
                        .map(|(k, v)| (k.clone(), v.clone())),
                )
                .unwrap()
            })
            .collect();
        Ok(Self { data, a, mpos })
    }
    /// Emit all open-index equations. Provide a coordinate diagnostic at
    /// elaboration time for a modified MPO or a different PEPS family.
    pub fn pulling_equations(
        &self,
        mpo: &ExactTensor,
        cert: &mut Coordinates,
    ) -> Result<(), PullingThroughDefect> {
        pulling(&self.a, mpo, Some(cert), !self.mpos.contains(mpo))
    }

    pub fn check_pulling_through(&self, a: usize) -> Result<(), PullingThroughDefect> {
        let Some(mpo) = self.mpos.get(a) else {
            return Err(TensorMismatch::Shape(format!("no MPO with label {a}")));
        };
        check_mpo_pulls_through(&self.a, mpo)
    }
    /// The MPO algebra: every recoupling block of A is invertible, every MPO pulls
    /// through A (the pentagon), and closed loops multiply as O_a O_b = Σ N_ab^c O_c
    /// in every three-site physical sector.
    pub fn check_mpo_fusion(&self) -> Result<(), String> {
        let s = self.data.simples();
        for a in 0..s {
            for b in 0..s {
                for c in 0..s {
                    for d in 0..s {
                        let (left, _) = self.data.channels(a, b, c, d);
                        if left.is_empty() {
                            continue;
                        }
                        let block = ExactTensor::from_entries(
                            self.data.n,
                            legs(&["left_channel", "right_channel"], s),
                            self.a
                                .entries
                                .iter()
                                .filter(|(k, _)| k[..4] == [a, b, c, d])
                                .map(|(k, v)| (vec![k[4], k[5]], v.clone())),
                        )?;
                        if block.rank(&[0])? != left.len() {
                            return Err(format!("singular recoupling block at ({a},{b},{c},{d})"));
                        }
                    }
                }
            }
        }
        for a in 0..s {
            self.check_pulling_through(a).map_err(|e| e.to_string())?;
        }
        self.mpo_products(|a, b, terms| {
            let rhs = terms
                .iter()
                .fold(MatrixUnitOp::zero(self.data.n, s as u32), |sum, c| {
                    sum.add(c)
                });
            if a.mul(b) != rhs {
                return Err("MPO fusion fails".into());
            }
            Ok(())
        })
    }

    /// Enumerate all three-site sectors in lexicographic order, including
    /// the empty sectors. The tensor and Core checkers use the same ordering.
    pub fn three_site_sectors(&self) -> impl Iterator<Item = Result<MpoSector, String>> + '_ {
        let s = self.data.simples();
        crate::string_net::configurations(s as u32, 3)
            .into_iter()
            .map(move |outer| {
                let operators = (0..s)
                    .map(|a| self.loop_operator(&outer, a))
                    .collect::<Result<_, _>>()?;
                Ok((outer, operators))
            })
    }

    /// Generate the closed-loop multiplication table for a checker.
    pub fn mpo_products(
        &self,
        mut emit: impl FnMut(&MatrixUnitOp, &MatrixUnitOp, &[&MatrixUnitOp]) -> Result<(), String>,
    ) -> Result<(), String> {
        let s = self.data.simples();
        for sector in self.three_site_sectors() {
            let (outer, operators) = sector?;
            for a in 0..s {
                for b in 0..s {
                    let terms = self
                        .data
                        .product(a, b)
                        .iter()
                        .map(|&c| &operators[c])
                        .collect::<Vec<_>>();
                    emit(&operators[a], &operators[b], &terms)
                        .map_err(|e| format!("{e} for ({a},{b}) in physical sector {outer:?}"))?;
                }
            }
        }
        Ok(())
    }
    /// The cell of MPO `label` at a site whose outer physical leg carries `outer`, on
    /// legs [output_prev, input, input_prev, output]: inner edge labels after and
    /// before the loop, at the previous and at this site.
    fn cell(&self, label: usize, outer: usize) -> ExactTensor {
        ExactTensor::from_entries(
            self.data.n,
            legs(
                &["output_prev", "input", "input_prev", "output"],
                self.data.simples(),
            ),
            self.mpos[label]
                .entries
                .iter()
                .filter(|(k, _)| k[2] == outer)
                .map(|(k, v)| (vec![k[1], k[3], k[4], k[5]], v.clone())),
        )
        .expect("cells inherit the MPO leg dimensions")
    }
    /// Close the MPO bonds by an indexed trace. Physical outer labels are fixed.
    /// The oriented loop uses the dual label: without this reversal closed
    /// loops would represent the opposite fusion algebra for nonabelian groups.
    /// O_a is therefore the Step 2 loop block of label ā.
    pub fn loop_operator(&self, outer: &[u32], a: usize) -> Result<MatrixUnitOp, String> {
        let s = self.data.simples();
        if a >= s {
            return Err("unknown MPO label".into());
        }
        if outer.is_empty() || outer.iter().any(|&i| i as usize >= s) {
            return Err("invalid loop physical sector".into());
        }
        let len = outer.len();
        let cells: Vec<_> = outer
            .iter()
            .map(|&b| self.cell(self.data.dual(a), b as usize))
            .collect();
        let labels: Vec<Vec<String>> = (0..len)
            .map(|i| {
                let prev = (i + len - 1) % len;
                vec![
                    format!("o{prev}"),
                    format!("i{i}"),
                    format!("i{prev}"),
                    format!("o{i}"),
                ]
            })
            .collect();
        let labels: Vec<Vec<&str>> = labels
            .iter()
            .map(|l| l.iter().map(String::as_str).collect())
            .collect();
        let names: Vec<_> = (0..len)
            .flat_map(|i| [format!("o{i}"), format!("i{i}")])
            .collect();
        let names: Vec<_> = names.iter().map(String::as_str).collect();
        let factors: Vec<_> = cells
            .iter()
            .zip(&labels)
            .map(|(t, l)| (t, l.as_slice()))
            .collect();
        let tensor = network(&factors, &names);
        Ok(MatrixUnitOp::from_terms(
            self.data.n,
            s as u32,
            (0..len as u32).collect(),
            tensor.entries.into_iter().map(|(k, v)| {
                (
                    k.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&[out, inp]| (out as u32, inp as u32))
                        .collect(),
                    v,
                )
            }),
        ))
    }
    /// The fusion tensor of MPO `first` followed by MPO `second`, solved from the
    /// cells alone. The stacked cell S, on bonds t = (input, middle, output), must be
    /// a single cell C up to a bond gauge, S(t, t′) = Y(t) C(t̄, t̄′) / Y(t′), at every
    /// site for every outer label; t̄ forgets the middle label. Y is propagated from
    /// the least vacuum-input bond, normalized to 1, and every cell is then checked.
    /// Returns the fused label and X = Y on legs [input, middle, output]. The solve
    /// requires each stacked bond to project to a distinct fused bond, as in
    /// pointed categories; otherwise X is not diagonal and an error is returned.
    pub fn fusion_tensor(
        &self,
        first: usize,
        second: usize,
    ) -> Result<(usize, ExactTensor), String> {
        let (n, s) = (self.data.n, self.data.simples());
        if first >= s || second >= s {
            return Err("unknown MPO label".into());
        }
        let stacked: Vec<_> = (0..s)
            .map(|c| {
                network(
                    &[
                        (&self.cell(first, c), &["m_prev", "i", "i_prev", "m"]),
                        (&self.cell(second, c), &["o_prev", "m", "m_prev", "o"]),
                    ],
                    &["i_prev", "m_prev", "o_prev", "i", "m", "o"],
                )
            })
            .collect();
        let fused_key = |k: &[usize]| vec![k[2], k[3], k[0], k[5]];
        let fused = (0..s)
            .find(|&label| {
                stacked.iter().enumerate().all(|(c, t)| {
                    let projected: BTreeSet<_> = t.entries.keys().map(|k| fused_key(k)).collect();
                    projected.len() == t.entries.len()
                        && projected.iter().eq(self.cell(label, c).entries.keys())
                })
            })
            .ok_or_else(|| {
                format!(
                    "stacked MPOs {first}, {second} are not one MPO up to a diagonal bond gauge"
                )
            })?;
        // Y(t′) = Y(t) · C / S along every stacked cell.
        let mut edges = vec![];
        for (c, tensor) in stacked.iter().enumerate() {
            let cell = self.cell(fused, c);
            for (k, v) in &tensor.entries {
                let ratio =
                    &entry(&cell, &fused_key(k)) * &v.inv().expect("stored entries are nonzero");
                edges.push((k[..3].to_vec(), k[3..].to_vec(), ratio));
            }
        }
        let root = edges
            .iter()
            .map(|e| &e.0)
            .filter(|t| t[0] == 0)
            .min()
            .ok_or("stacked MPOs have no vacuum bond")?
            .clone();
        let mut gauge = BTreeMap::from([(root, Cyclotomic::one(n))]);
        loop {
            let before = gauge.len();
            for (t, u, ratio) in &edges {
                match (gauge.get(t), gauge.get(u)) {
                    (Some(y), None) => {
                        gauge.insert(u.clone(), y * ratio);
                    }
                    (None, Some(z)) => {
                        gauge.insert(t.clone(), z * &ratio.inv().expect("matched support"));
                    }
                    _ => {}
                }
            }
            if gauge.len() == before {
                break;
            }
        }
        for (t, u, ratio) in &edges {
            let (Some(y), Some(z)) = (gauge.get(t), gauge.get(u)) else {
                return Err(format!(
                    "stacked bonds of MPOs {first}, {second} are not connected to the vacuum"
                ));
            };
            if &(y * ratio) != z {
                return Err(format!(
                    "no bond gauge fuses MPOs {first}, {second}: cells disagree at bond {u:?}"
                ));
            }
        }
        let x = ExactTensor::from_entries(n, legs(&["input", "middle", "output"], s), gauge)?;
        Ok((fused, x))
    }
    /// The associator of the MPO fusion tensors. Stacking g, h, k (g applied first),
    /// fusing (h,k) first equals fusing (g,h) first times a scalar ω(g,h,k):
    /// X_{h,k}(m₁,m₂,o) X_{g,hk}(i,m₁,o) = ω(g,h,k) X_{g,h}(i,m₁,m₂) X_{gh,k}(i,m₂,o).
    /// The scalar must not depend on the bond. Since the cell of MPO a reads
    /// F^{a,…}, ω is the associator class of the category, here for every group.
    pub fn extract_three_cocycle(&self) -> Result<NCocycle, String> {
        let group = self.pointed_group()?;
        let s = group.order as usize;
        let n = self.data.n;
        let mut fusion = BTreeMap::new();
        for a in 0..s {
            for b in 0..s {
                fusion.insert((a, b), self.fusion_tensor(a, b)?);
            }
        }
        let mut values = vec![];
        for g in 0..s {
            for h in 0..s {
                for k in 0..s {
                    let (gh, x_gh) = &fusion[&(g, h)];
                    let (hk, x_hk) = &fusion[&(h, k)];
                    let x_gh_k = &fusion[&(*gh, k)].1;
                    let x_g_hk = &fusion[&(g, *hk)].1;
                    let outputs: BTreeMap<_, _> = x_gh_k
                        .entries
                        .keys()
                        .map(|t| ((t[0], t[1]), t[2]))
                        .collect();
                    let mut phase = None;
                    for (t, y) in &x_gh.entries {
                        let (i, m1, m2) = (t[0], t[1], t[2]);
                        let o = *outputs
                            .get(&(i, m2))
                            .ok_or("MPO fusion tensors do not compose")?;
                        let left = y * &entry(x_gh_k, &[i, m2, o]);
                        let right = &entry(x_hk, &[m1, m2, o]) * &entry(x_g_hk, &[i, m1, o]);
                        let ratio =
                            &right * &left.inv().ok_or("MPO fusion tensors do not compose")?;
                        if phase.as_ref().is_some_and(|p| p != &ratio) {
                            return Err(format!(
                                "MPO associator at ({g},{h},{k}) depends on the bond {t:?}"
                            ));
                        }
                        phase = Some(ratio);
                    }
                    values.push(
                        (0..n)
                            .find(|&e| Some(Cyclotomic::root(n, e as i64)) == phase)
                            .ok_or(
                                "MPO associator is not a root of unity in its coefficient field",
                            )?,
                    );
                }
            }
        }
        let omega = NCocycle {
            degree: 3,
            order: group.order,
            den: n,
            values,
        };
        if !omega.is_cocycle(&group) {
            return Err("extracted MPO associator is not a 3-cocycle".into());
        }
        Ok(omega)
    }
    pub fn pointed_group(&self) -> Result<FinGroup, String> {
        let s = self.data.simples();
        let mut table = vec![vec![0; s]; s];
        for (a, row) in table.iter_mut().enumerate() {
            for (b, value) in row.iter_mut().enumerate() {
                let p = self.data.product(a, b);
                if p.len() != 1 {
                    return Err("MPO category is not pointed".into());
                }
                *value = p[0] as u32;
            }
        }
        FinGroup::from_table("MPO fusion group", &table)
            .ok_or("pointed fusion table is not a group".into())
    }
    pub fn three_cocycle_class(&self) -> Result<Vec<u32>, String> {
        GroupCohomology::compute(&self.pointed_group()?, 3)?
            .class_of(&self.extract_three_cocycle()?)
    }
    /// Face-frame blocks of the closed virtual loop Σ_a d_ā O_a / D² on faces of
    /// length `len`; O_a is the Step 2 loop of label ā, weighted by its loop value.
    fn loop_blocks(&self, net: &StringNet, len: usize) -> Result<PlaquetteBlocks, String> {
        let (n, s) = (self.data.n, self.data.simples());
        let norm = (0..s)
            .fold(Cyclotomic::zero(n), |sum, a| {
                &sum + &(&net.dimensions[a] * &net.dimensions[self.data.dual(a)])
            })
            .inv()
            .ok_or("zero loop normalization")?;
        let mut sectors = BTreeMap::new();
        for outer in crate::string_net::configurations(s as u32, len) {
            let mut op = MatrixUnitOp::zero(n, s as u32);
            for a in 0..s {
                let weight = &net.dimensions[self.data.dual(a)] * &norm;
                op = op.add(&self.loop_operator(&outer, a)?.scale(&weight));
            }
            if !op.is_zero() {
                sectors.insert(outer, op);
            }
        }
        Ok(PlaquetteBlocks::from_sectors(sectors, len))
    }
    /// Contract the PEPS on a closed lattice: from the vacuum, close the virtual loop
    /// MPO around every face. The physical vector is then checked against the
    /// independent Step 2 Hamiltonian `net`: every Q_v and every B_p must fix it.
    pub fn check_ground_state_of_string_net(
        &self,
        net: &StringNet,
        lattice: &GaugeLattice,
        emit: impl FnMut(ContractionStep<'_>),
    ) -> Result<ExactTensor, String> {
        self.ground_state_equations(net, lattice, true, emit)
    }

    /// Generate the nonzero vector and equations QᵥΨ = BₚΨ = Ψ. Only evaluate
    /// those final equations locally when diagnosing a user-specified mismatch.
    pub fn ground_state_equations(
        &self,
        net: &StringNet,
        lattice: &GaugeLattice,
        diagnose: bool,
        mut emit: impl FnMut(ContractionStep<'_>),
    ) -> Result<ExactTensor, String> {
        if (net.category.n, net.category.simples()) != (self.data.n, self.data.simples()) {
            return Err("PEPS and string net have different coefficient fields or labels".into());
        }
        let n = self.data.n;
        let faces: Vec<_> = (0..lattice.plaquettes.len())
            .map(|p| Face::of(lattice, p))
            .collect();
        let lengths: BTreeSet<_> = faces.iter().map(|f| f.boundary.len()).collect();
        let mut peps_blocks = BTreeMap::new();
        let mut hamiltonian_blocks = BTreeMap::new();
        for &len in &lengths {
            peps_blocks.insert(len, self.loop_blocks(net, len)?);
            let blocks = net.build_blocks(len, diagnose)?;
            if !diagnose {
                emit(ContractionStep::Projectors(&blocks));
            }
            hamiltonian_blocks.insert(len, blocks);
        }
        let mut state = State::from([(vec![0; lattice.edges.len()], Cyclotomic::one(n))]);
        for face in &faces {
            state = net.apply_column(&peps_blocks[&face.boundary.len()], face, &state, &mut emit);
            emit(ContractionStep::Column(&state));
        }
        if state.is_empty() {
            return Err("contracted PEPS is zero".into());
        }
        for i in 0..lattice.n_vertices + faces.len() {
            let mut result = State::new();
            let product = |output: Vec<u32>, c: &Cyclotomic, d: &Cyclotomic| {
                emit(ContractionStep::Product(&output, c, d));
                if diagnose {
                    add(&mut result, output, c * d);
                }
            };
            let (kind, index) = if i < lattice.n_vertices {
                vertex_products(&net.vertex_projector(lattice, i as u32)?, &state, product);
                ("Q", i)
            } else {
                let p = i - lattice.n_vertices;
                let face = &faces[p];
                net.column_products(
                    &hamiltonian_blocks[&face.boundary.len()],
                    face,
                    &state,
                    product,
                );
                ("B", p)
            };
            if diagnose && result != state {
                return Err(format!("{kind}_{index} does not fix the contracted PEPS"));
            }
            emit(ContractionStep::Column(&state));
        }
        ExactTensor::from_entries(
            n,
            (0..lattice.edges.len())
                .map(|i| Leg::new(format!("edge_{i}"), self.data.simples(), LegRole::Physical))
                .collect(),
            state
                .into_iter()
                .map(|(k, v)| (k.into_iter().map(|i| i as usize).collect(), v)),
        )
    }
}

fn vertex_products(
    op: &MatrixUnitOp,
    state: &State,
    mut product: impl FnMut(Vec<u32>, &Cyclotomic, &Cyclotomic),
) {
    let mut columns: BTreeMap<Vec<u32>, Vec<_>> = BTreeMap::new();
    for (key, c) in op.terms() {
        columns
            .entry(key.iter().map(|&(_, j)| j).collect())
            .or_default()
            .push((key, c));
    }
    for (input, c) in state {
        let key: Vec<_> = op.sites().iter().map(|&s| input[s as usize]).collect();
        for (term, d) in columns.get(&key).into_iter().flatten() {
            let mut output = input.clone();
            for (&s, &(i, _)) in op.sites().iter().zip(term.iter()) {
                output[s as usize] = i;
            }
            product(output, c, d);
        }
    }
}

#[derive(Debug, Clone)]
pub struct GInjectivePeps {
    pub group: FinGroup,
    pub a: ExactTensor,
    pub projector: ExactTensor,
}
impl GInjectivePeps {
    /// Quotient tensor A|(x,y,z)> = |x⁻¹y,x⁻¹z>. All three virtual legs
    /// transform by simultaneous left multiplication.
    pub fn new(group: FinGroup) -> Self {
        let d = group.order as usize;
        let mut a = vec![];
        let mut p = vec![];
        let weight = Cyclotomic::from_i64(1, d as i64).inv().unwrap();
        for x in 0..group.order {
            for y in 0..group.order {
                for z in 0..group.order {
                    let physical = group.multiply(group.inverse(x), y) as usize * d
                        + group.multiply(group.inverse(x), z) as usize;
                    a.push((
                        vec![physical, x as usize, y as usize, z as usize],
                        Cyclotomic::one(1),
                    ));
                    for g in 0..group.order {
                        p.push((
                            vec![
                                group.multiply(g, x) as usize,
                                group.multiply(g, y) as usize,
                                group.multiply(g, z) as usize,
                                x as usize,
                                y as usize,
                                z as usize,
                            ],
                            weight.clone(),
                        ));
                    }
                }
            }
        }
        let mut shape = vec![Leg::new("physical", d * d, LegRole::Physical)];
        shape.extend(legs(&["x", "y", "z"], d));
        Self {
            group,
            a: ExactTensor::from_entries(1, shape, a).unwrap(),
            projector: ExactTensor::from_entries(
                1,
                legs(&["out_x", "out_y", "out_z", "x", "y", "z"], d),
                p,
            )
            .unwrap(),
        }
    }
    pub fn check_g_injective(&self) -> Result<(), String> {
        self.a
            .contract(&self.projector, &[(1, 0), (2, 1), (3, 2)])?
            .equals_with_witness(&self.a)
            .map_err(|e| e.to_string())?;
        let rank = self.a.rank(&[0])?;
        let invariant = self.projector.rank(&[0, 1, 2])?;
        if rank != invariant {
            return Err(format!(
                "G-injectivity rank mismatch: rank(A)={rank}, rank(P_G)={invariant}"
            ));
        }
        Ok(())
    }
    /// Rank of the two boundary averaging maps composed on the virtual space of a
    /// cylinder. G-injectivity (see [`Self::check_g_injective`]) reduces that space
    /// to flat data: a transport x between the boundaries and a holonomy h around
    /// the left one, with x⁻¹hx around the right. A subgroup boundary K acts by
    /// k·(x,h) = (kx, khk⁻¹), and K′ by (x,h)·k′ = (xk′⁻¹, h); flatness at the
    /// boundaries requires h ∈ K and x⁻¹hx ∈ K′. The averaging maps commute, so
    /// rank(L·R) counts K×K′ orbits. Without holonomy only h = e remains.
    pub fn boundary_rank(
        &self,
        left: &[u32],
        right: &[u32],
        holonomy: bool,
    ) -> Result<usize, String> {
        let g = &self.group;
        if !g.is_subgroup(left) || !g.is_subgroup(right) {
            return Err("boundaries must be sorted subgroups containing identity 0".into());
        }
        let holonomies = if holonomy { left } else { &[0][..] };
        let states: Vec<_> = (0..g.order)
            .flat_map(|x| holonomies.iter().map(move |&h| (x, h)))
            .filter(|&(x, h)| right.contains(&g.conjugate(h, g.inverse(x))))
            .collect();
        let index: BTreeMap<_, _> = states.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        let average = |subgroup: &[u32], act: &dyn Fn(u32, (u32, u32)) -> (u32, u32)| {
            let weight = Cyclotomic::from_i64(1, subgroup.len() as i64)
                .inv()
                .unwrap();
            let mut terms = vec![];
            for (j, &state) in states.iter().enumerate() {
                for &k in subgroup {
                    let i = *index
                        .get(&act(k, state))
                        .ok_or("boundary action leaves the flat virtual space")?;
                    terms.push((vec![i, j], weight.clone()));
                }
            }
            ExactTensor::from_entries(1, legs(&["out", "in"], states.len()), terms)
        };
        let l = average(left, &|k, (x, h)| {
            (g.multiply(k, x), g.multiply(g.multiply(k, h), g.inverse(k)))
        })?;
        let r = average(right, &|k, (x, h)| (g.multiply(x, g.inverse(k)), h))?;
        l.contract(&r, &[(1, 0)])?.rank(&[0])
    }
    /// Topological sectors of the G-injective PEPS on a cylinder with subgroup
    /// boundaries K, K′, cross-checked against the quantum double D(G):
    /// Σ over double cosets KxK′ of the class number of K ∩ xK′x⁻¹.
    pub fn cylinder_degeneracy(&self, left: &[u32], right: &[u32]) -> Result<usize, String> {
        let rank = self.boundary_rank(left, right, true)?;
        let g = &self.group;
        let double = crate::QuantumDouble::new(g.clone())?;
        let kl = double.multiplicities(left, &crate::Cocycle::trivial(left.len() as u32))?;
        let kr = double.multiplicities(right, &crate::Cocycle::trivial(right.len() as u32))?;
        let expected = double.cylinder_degeneracy(&kl, &kr) as usize;
        if rank != expected {
            return Err(format!(
                "cylinder contraction rank {rank} differs from D(G) degeneracy {expected}"
            ));
        }
        Ok(rank)
    }
    /// The trivial-holonomy part: the boundary averaging maps on C[G], whose rank
    /// is the number of double cosets K\G/K′. Full cylinder sectors additionally
    /// carry stabilizer classes; see [`Self::cylinder_degeneracy`].
    pub fn double_coset_boundary_rank(&self, left: &[u32], right: &[u32]) -> Result<usize, String> {
        let rank = self.boundary_rank(left, right, false)?;
        let expected = self.group.double_coset_representatives(left, right).len();
        if rank != expected {
            return Err(format!(
                "boundary contraction rank {rank} differs from double-coset count {expected}"
            ));
        }
        Ok(rank)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pointed(g: &FinGroup, twist: bool) -> StringNetPeps {
        let w = if twist {
            GroupCohomology::compute(g, 3)
                .unwrap()
                .generator(0)
                .unwrap()
        } else {
            NCocycle::trivial(g.order, 3)
        };
        StringNetPeps::from_fusion(FusionData::vec_group_twisted(g, &w).unwrap()).unwrap()
    }
    /// The PEPS and the independently built Step 2 Hamiltonian of one category.
    fn levin_wen(g: &FinGroup, twist: bool) -> (StringNetPeps, StringNet) {
        let peps = pointed(g, twist);
        let net = StringNet::new(peps.data.clone()).unwrap();
        (peps, net)
    }
    #[test]
    fn recoupling_and_fusion() {
        for peps in [
            StringNetPeps::from_fusion(FusionData::fibonacci()).unwrap(),
            pointed(&FinGroup::cyclic(2), false),
            pointed(&FinGroup::cyclic(2), true),
            pointed(&FinGroup::cyclic(3), false),
            pointed(&FinGroup::cyclic(3), true),
            pointed(&FinGroup::symmetric(3), false),
        ] {
            for a in 0..peps.data.simples() {
                peps.check_pulling_through(a).unwrap();
            }
            peps.check_mpo_fusion().unwrap();
            let bad = peps.mpos[1].scale(&Cyclotomic::from_i64(peps.data.n, 2));
            let e = check_mpo_pulls_through(&peps.a, &bad).unwrap_err();
            assert!(e.to_string().contains("physical_c="));
        }
    }
    #[test]
    fn pointed_associators_are_extracted_from_fusion_maps() {
        for (g, twist) in [
            (FinGroup::cyclic(2), false),
            (FinGroup::cyclic(2), true),
            (FinGroup::cyclic(3), true),
            (FinGroup::symmetric(3), true),
        ] {
            let h3 = GroupCohomology::compute(&g, 3).unwrap();
            let omega = if twist {
                h3.generator(0).unwrap()
            } else {
                NCocycle::trivial(g.order, 3)
            };
            let peps = pointed(&g, twist);
            assert!(peps.extract_three_cocycle().unwrap().is_cocycle(&g));
            assert_eq!(
                peps.three_cocycle_class().unwrap(),
                h3.class_of(&omega).unwrap()
            );
            // The cocycle is solved from the MPO cells, so corrupting one cell breaks it.
            let mut broken = peps.clone();
            let first = broken.mpos[1].entries.values_mut().next().unwrap();
            *first = &*first * &Cyclotomic::from_i64(peps.data.n, 2);
            assert!(broken.extract_three_cocycle().is_err());
            assert!(broken.check_mpo_fusion().is_err());
        }
    }
    #[test]
    fn closed_honeycomb_state_is_fixed_by_step_two() {
        let lattice = GaugeLattice::honeycomb_torus(2, 2);
        for (peps, net) in [
            (
                StringNetPeps::from_fusion(FusionData::fibonacci()).unwrap(),
                StringNet::fibonacci(),
            ),
            levin_wen(&FinGroup::cyclic(2), false),
            levin_wen(&FinGroup::cyclic(2), true),
            levin_wen(&FinGroup::cyclic(3), true),
        ] {
            let state = peps
                .check_ground_state_of_string_net(&net, &lattice, |_| {})
                .unwrap();
            assert!(!state.entries.is_empty());
            assert_eq!(state.legs.len(), 12);
        }
        // A PEPS checked against a different Hamiltonian is rejected by Step 2.
        let (semion, _) = levin_wen(&FinGroup::cyclic(2), true);
        let (_, toric) = levin_wen(&FinGroup::cyclic(2), false);
        assert!(
            semion
                .check_ground_state_of_string_net(&toric, &lattice, |_| {})
                .is_err()
        );
    }
    #[test]
    fn group_injectivity_and_boundary_contractions() {
        for g in [
            FinGroup::cyclic(2),
            FinGroup::cyclic(3),
            FinGroup::symmetric(3),
        ] {
            let peps = GInjectivePeps::new(g.clone());
            peps.check_g_injective().unwrap();
            for left in g.subgroups() {
                for right in g.subgroups() {
                    let expected: usize = g
                        .double_coset_representatives(&left, &right)
                        .into_iter()
                        .map(|x| {
                            let moved = g.conjugate_subgroup(&right, x);
                            let stabilizer: Vec<_> =
                                left.iter().copied().filter(|h| moved.contains(h)).collect();
                            g.subgroup(&stabilizer).conjugacy_classes().len()
                        })
                        .sum();
                    assert_eq!(peps.cylinder_degeneracy(&left, &right).unwrap(), expected);
                    assert_eq!(
                        peps.double_coset_boundary_rank(&left, &right).unwrap(),
                        g.double_coset_representatives(&left, &right).len()
                    );
                }
            }
        }
    }
}
