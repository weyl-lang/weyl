//! Equal-time response. Keep all intermediate Fock states in O†O, even when
//! the initial and final vectors live in the singly occupied block.
use super::*;

pub(super) struct Structure {
    probes: Vec<ExpectationRequest>,
    staggered: bool,
}
pub(super) fn parse(hir: &HirModule, args: &[ExprId]) -> Result<Structure, String> {
    let [obs @ .., h, phase, order] = args else {
        return Err("expected static_structure_factor(O₁_eff, …, H_eff, phase, order)".into());
    };
    let staggered = match literal_int(hir, *phase, "static_structure_factor")? {
        0 => false,
        1 => true,
        _ => return Err("Fourier phase must be 0 or 1 in units of π".into()),
    };
    let probes = obs
        .iter()
        .map(|&id| request_expectation(hir, &[id, *h, *order]))
        .collect::<Result<Vec<_>, _>>()?;
    let first = probes.first().ok_or("expected a dressed probe per site")?;
    let model = numeric_sw_model(hir, &first.expansion, "static_structure_factor")?;
    if probes.len() * 2 != model.modes.len() {
        return Err("expected one dressed probe per site in chain order".into());
    }
    for (i, p) in probes.iter().enumerate() {
        let terms = model
            .dressed_probes
            .iter()
            .find(|(k, _)| k == p.observable.as_str())
            .map(|(_, ts)| ts)
            .ok_or("missing microscopic probe")?;
        if terms.iter().flat_map(|(_, ts)| ts).any(|t| {
            t.create
                .iter()
                .chain(&t.annihilate)
                .any(|&m| m as usize / 2 != i)
        }) {
            return Err(format!("probe {} must act on site {}", p.obs_def, i + 1));
        }
    }
    if !hir.local_spin_bases.contains(first.expansion.as_str()) {
        return Err("static structure factor requires declared spin doublets".into());
    }
    Ok(Structure { probes, staggered })
}

#[derive(Clone)]
pub(super) struct Response {
    pub source: String,
    pub var: String,
    pub coeffs: Vec<Q>,
    pub phase_pi: u8,
    pub state_order: usize,
}

impl Structure {
    pub(super) fn series(&self, cx: &PassCx) -> Result<Response, String> {
        let first = &self.probes[0];
        let eff = computed(cx, &first.expansion, first.order)?;
        let model = numeric_sw_model(cx.hir(), &first.expansion, "static_structure_factor")?;
        let (_, states, _) = p0_ground_state_series(&model.h0, eff, eff.order as usize)?;
        let n = self.probes.len();
        let dim = 1usize << n;
        let top = first.order as usize;
        // Sparse columns A[k][ket] of Σ exp(i q j) O_j[k] on P₀.
        let mut a = vec![vec![BTreeMap::<u64, C>::new(); dim]; top + 1];
        for (j, p) in self.probes.iter().enumerate() {
            for (e, terms) in eff
                .dressed
                .get(p.observable.as_str())
                .ok_or("missing dressed probe")?
            {
                let Some(cols) = a.get_mut(e[0] as usize) else {
                    continue;
                };
                for (cfg, col) in cols.iter_mut().enumerate() {
                    let ket = (0..n).fold(0u64, |m, s| m | (1 << (2 * s + ((cfg >> s) & 1))));
                    for t in terms {
                        if let Some((bra, neg)) = fock_action(&t.create, &t.annihilate, ket) {
                            let slot = col.entry(bra).or_default();
                            *slot = if neg ^ (self.staggered && j % 2 == 1) {
                                &*slot - &t.coeff
                            } else {
                                &*slot + &t.coeff
                            };
                        }
                    }
                }
            }
        }
        // Real ground-state coefficients annihilate the imaginary antisymmetric part.
        let mut mats = vec![vec![vec![q(0); dim]; dim]; top + 1];
        for (k, mat) in mats.iter_mut().enumerate() {
            for l in 0..=k {
                for (row, left) in mat.iter_mut().zip(&a[l]) {
                    for (x, right) in row.iter_mut().zip(&a[k - l]) {
                        for (bra, v) in left {
                            if let Some(w) = right.get(bra) {
                                *x = &*x + &(&v.conj() * w).re;
                            }
                        }
                    }
                }
            }
            for x in mat.iter_mut().flatten() {
                *x = &*x / &q(n as i64);
            }
        }
        let coeffs = p0_expectation_series(&states, &mats, top)?;
        Ok(Response {
            source: first.expansion.clone(),
            var: eff.vars[0].to_string(),
            coeffs,
            phase_pi: u8::from(self.staggered),
            state_order: states.len() - 1,
        })
    }
}
