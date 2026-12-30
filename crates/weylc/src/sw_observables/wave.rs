//! Exact square-lattice exchange polynomials in the unit of H₀.
use super::*;
use weyl_hir::GivenIdentity;
const CALL: &str = "spin_wave_dispersion";

#[derive(Clone, Debug)]
pub(crate) struct Wave {
    pub source: String,
    pub vars: Vec<String>,
    pub z: Q,
    pub coefficients: Vec<[Q; 4]>,
}

impl Wave {
    pub fn error(&self) -> weyl_types::Err {
        use weyl_types::{EpiKind, EpiMethod, EpiSource, Err, Trunc};
        let n = self.coefficients.len() as u32;
        let mut err = Err::perturbative(Trunc::total_trunc(&[&self.vars[0]], n));
        let mut source = weyl_hir::hir::mapping_contract(CALL)
            .unwrap()
            .source(CALL, n - 1);
        if let EpiSource::ObservableMapping { conditions, .. } = &mut source {
            conditions.push_str(&format!(" = {} from {}", self.z, self.source));
        }
        err.epi = EpiKind::from_source(source, EpiMethod::JointEnsemble);
        err
    }
}

pub(super) fn parse<'a>(
    hir: &'a HirModule,
    args: &[ExprId],
) -> Result<(&'a FermiSwModel, String, Q), String> {
    let [h, z] = args else {
        return Err(format!("{CALL} expects (H_eff, Z_c)"));
    };
    let target = name(hir, *h).ok_or("spin_wave_dispersion needs a named SW expansion")?;
    let model = numeric_sw_model(hir, target, CALL)?;
    let square = weyl_hir::hir::LatticeCell::square();
    let host = hir.items.iter().any(|(_, item)| {
        let Item::Given(g) = item else { return false };
        let GivenIdentity::Lattice(lattice) = &g.identity else {
            return false;
        };
        model.host.as_ref().is_some_and(|h| g.names.contains(h))
            && lattice.cell.as_ref().is_some_and(|c| {
                c.vertices == 1 && c.vectors == square.vectors && c.bonds == square.bonds
            })
    });
    if !host
        || !model
            .lattice
            .is_some_and(|l| l.per_cell == 1 && l.dims.1 > 1)
    {
        return Err(format!("{CALL} requires a one-site square lattice"));
    }
    let sites = model.geometry.sites as usize;
    let spins = model.modes.is_empty()
        && model.spins.len() == sites
        && model.spins.iter().all(|s| s.two_s == 1)
        && model.geometry.spin_site.iter().copied().eq(0..sites as u32);
    if sites == 0
        || !model.bose_modes.is_empty()
        || !(spins || (model.spins.is_empty() && has_single_doublet_geometry(model, sites)))
        || model.perturbations.len() != 1
    {
        return Err(format!(
            "{CALL} requires one small parameter and one spin-1/2 doublet per site"
        ));
    }
    let unit = weyl_hir::hir::sw_energy_unit(hir, target)
        .ok_or("spin_wave_dispersion requires a single H₀ energy unit set to one")?;
    let invalid = "spin_wave_dispersion requires positive numeric Z_c";
    let z = match hir.exprs[*z] {
        Expr::Number(n) if n > 0 => q(n),
        Expr::Div(a, b) => match (&hir.exprs[a], &hir.exprs[b]) {
            (Expr::Number(a), Expr::Number(b)) if *a > 0 && *b > 0 => {
                Q::new_i64(*a, *b).map_err(|_| invalid)?
            }
            _ => return Err(invalid.into()),
        },
        _ => return Err(invalid.into()),
    };
    Ok((model, unit, z))
}

/// Reconstruct every Pauli word including both orientations of each bond.
/// Mixed XXYY words distinguish the three plaquette pairings uniquely.
fn resolve(mut op: SpinOperator, l: &Layout) -> Result<[Q; 4], String> {
    op.remove(&vec![]); // identity shifts every energy equally
    let [a, b, c, d] = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)];
    let pairs = [[a, b], [a, c], [a, (2, 0, 0)]];
    let [j1, j2, j3] = pairs.map(|p| coefficient(&op, l, &p));
    let ring = coefficient(&op, l, &[a, b, c, d]);
    let diagonal = &q(-1) * &ring;
    if coefficient(&op, l, &[a, d, b, c]) != ring || coefficient(&op, l, &[a, c, b, d]) != diagonal
    {
        return Err("expected plaquette pairings (+J_c, +J_c, −J_c)".into());
    }
    let mut subtract = |word, v: &Q, n| {
        let x = op.entry(l.anchored(word)).or_insert_with(Q::zero);
        *x = &*x - &(v * &Q::new_i64(1, n).unwrap());
    };
    for x in 1..=3 {
        for (i, j, v) in [
            (a, b, &j1),
            (a, d, &j1),
            (a, c, &j2),
            (b, d, &j2),
            (a, (2, 0, 0), &j3),
            (a, (0, 2, 0), &j3),
        ] {
            subtract(vec![(i, x), (j, x)], v, 4);
        }
        for y in 1..=3 {
            for (i, j, k, v) in [(b, c, d, &ring), (d, b, c, &ring), (c, b, d, &diagonal)] {
                subtract(vec![(a, x), (i, x), (j, y), (k, y)], v, 16);
            }
        }
    }
    if let Some((word, v)) = op.iter().find(|(_, v)| !v.is_zero()) {
        return Err(format!(
            "unsupported residual Pauli string {word:?} with coefficient {v}"
        ));
    }
    Ok([j1, j2, j3, ring])
}

pub(super) fn extract(cx: &PassCx, args: &[ExprId]) -> Result<Wave, String> {
    let (m, unit, z) = parse(cx.hir(), args)?;
    let eff = computed(cx, &m.name, 0)?;
    let [var] = eff.vars.as_slice() else {
        return Err("expected one SW variable".into());
    };
    let h0 = weyl_series::sw_lattice::unperturbed_per_cell(m, m.lattice.unwrap())?;
    let mut coefficients = vec![std::array::from_fn(|_| Q::zero()); eff.order as usize + 1];
    for h in [&h0, eff] {
        let layout = Layout::of(h, 1);
        for (powers, terms) in &h.terms {
            let degree = powers.iter().copied().map(usize::from).sum::<usize>();
            coefficients[degree] = resolve(project(terms, &layout)?, &layout)
                .map_err(|e| format!("{CALL}({}) order {degree}: {e}", m.name))?;
        }
    }
    Ok(Wave {
        source: m.name.to_string(),
        vars: vec![var.to_string(), unit],
        z,
        coefficients,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spin_wave_rejects_unmatched_pauli_words_and_wrong_ring() {
        let layout = Layout {
            modes: vec![],
            spins: vec![],
            orbitals: 1,
            per_cell: true,
        };
        let [a, b, c, d] = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)];
        for word in [
            vec![(a, 3), (b, 3)],
            vec![(a, 1), ((3, 0, 0), 1)],
            vec![(a, 1), (b, 2), (c, 3)],
        ] {
            assert!(
                resolve(BTreeMap::from([(word, q(1))]), &layout)
                    .unwrap_err()
                    .contains("residual")
            );
        }
        let mut op = SpinOperator::new();
        for [i, j, k] in [[b, c, d], [d, b, c], [c, b, d]] {
            op.insert(layout.anchored(vec![(a, 1), (i, 1), (j, 2), (k, 2)]), q(1));
        }
        assert!(resolve(op, &layout).unwrap_err().contains("pairings"));
    }
}
