//! Exact spin couplings of SW Hamiltonians: of fermions on the states with one fermion
//! per site, and of spins 1/2 as they stand.
pub(crate) mod manifold;
mod structure;
pub(crate) mod wave;
use crate::pass::{Pass, PassCx, PassOutcome};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use weyl_canonical::fermion::fock_action;
use weyl_canonical::{CRational as C, Coefficient, SymRatFunc as F};
use weyl_hir::{
    ClaimKind, EffectiveHamiltonian, Expr, ExprId, FermiSwModel, FermiTerm, HirModule, Item,
    NodeState, PassNode, ScalarExpr,
};
use weyl_num::Rational as Q;
use weyl_syntax::{ClaimCause, ClaimFailure, DiagCode, Diagnostic};

/// A site, including its sublattice. Differences of i32 coordinates fit in i64.
type Site = (i64, i64, u32);
/// Local matrices (4 × orbital label + spin axis) on distinct sites, sorted by site.
type PauliString = Vec<(Site, usize)>;
type SpinOperator = BTreeMap<PauliString, Q>;

/// The coefficient functions and the number of sites each takes.
const COEFFICIENTS: [(&str, usize); 3] = [
    ("spin_exchange", 2),
    ("spin_chirality", 3),
    ("ring_exchange", 4),
];

fn q(n: i64) -> Q {
    Q::from_i64(n)
}

/// Where each fermion mode sits and its spin and orbital labels, and
/// where each spin 1/2 sits; on a lattice the operator is per unit cell and sites are
/// compared up to translation.
struct Layout {
    modes: Vec<(Site, usize)>,
    orbitals: usize,
    spins: Vec<Site>,
    per_cell: bool,
}

impl Layout {
    fn of(effective: &EffectiveHamiltonian, orbitals: usize) -> Self {
        match &effective.cell {
            Some(cell) => Self {
                orbitals,
                modes: cell
                    .fermion_at
                    .iter()
                    .map(|&(x, y, s, k)| ((x.into(), y.into(), s), k as usize))
                    .collect(),
                spins: cell
                    .spin_at
                    .iter()
                    .map(|&(x, y, s, _)| (x.into(), y.into(), s))
                    .collect(),
                per_cell: true,
            },
            None => Self {
                orbitals,
                modes: (0..effective.modes.len())
                    .map(|m| (((m / (2 * orbitals)) as i64, 0, 0), m % (2 * orbitals)))
                    .collect(),
                spins: (0..effective.spins.len() as i64)
                    .map(|i| (i, 0, 0))
                    .collect(),
                per_cell: false,
            },
        }
    }

    /// On a lattice, the translate of the string whose bounding box has its corner in
    /// the cell `(0, 0)`.
    fn anchored(&self, mut string: PauliString) -> PauliString {
        if self.per_cell && !string.is_empty() {
            let x = string.iter().map(|(s, _)| s.0).min().unwrap_or(0);
            let y = string.iter().map(|(s, _)| s.1).min().unwrap_or(0);
            for (site, _) in &mut string {
                site.0 -= x;
                site.1 -= y;
            }
        }
        string.sort();
        string
    }
}

/// The position in the monomial and the local mode (2 × orbital + spin).
type Ladders = Vec<(usize, usize)>;

/// Decompose |row⟩⟨col| into an orthogonal Hermitian basis. Label i*d+j
/// denotes X_ij for i<j, Y_ji for i>j, and diag(1,…,1,−i,0,…) for
/// i=j>0. Zero denotes identity. At d=2 this is exactly I, X, Y, Z.
fn matrix_unit(d: usize, row: usize, col: usize) -> Vec<(usize, C)> {
    if row != col {
        let (i, j) = (row.min(col), row.max(col));
        return vec![
            (i * d + j, C::ratio(1, 2)),
            (
                j * d + i,
                C::new(
                    Q::zero(),
                    Q::from_reduced_i64_u64(if row < col { 1 } else { -1 }, 2),
                ),
            ),
        ];
    }
    let mut factors = vec![(0, C::ratio(1, d as i64))];
    for i in row.max(1)..d {
        let factor = if row == i {
            C::ratio(-1, (i + 1) as i64)
        } else {
            C::ratio(1, (i * (i + 1)) as i64)
        };
        factors.push((i * d + i, factor));
    }
    factors
}

/// The restriction of `terms` to the states with one fermion on every site, as a
/// polynomial in the Pauli matrices of the site spins. A monomial acts there only if it
/// removes and adds one fermion on each site it touches; it is then a signed product of
/// `c†_σ c_σ'` over sites, each of which is `(1 ± σᶻ)/2` or `(σˣ ± iσʸ)/2`. The factors
/// `Π_↑`, `S⁺` and `S⁻` of a spin 1/2 are the same three operators.
fn project(terms: &[FermiTerm], layout: &Layout) -> Result<SpinOperator, String> {
    let mut out: BTreeMap<PauliString, C> = BTreeMap::new();
    for term in terms {
        let mut sites: BTreeMap<Site, (Ladders, Ladders)> = BTreeMap::new();
        let place = |m: &u32| {
            layout
                .modes
                .get(*m as usize)
                .copied()
                .ok_or("the effective Hamiltonian names a mode outside its cluster")
        };
        for (at, m) in term.create.iter().enumerate() {
            let (site, mode) = place(m)?;
            sites.entry(site).or_default().0.push((at, mode));
        }
        for (at, m) in term.annihilate.iter().enumerate() {
            let (site, mode) = place(m)?;
            sites
                .entry(site)
                .or_default()
                .1
                .push((term.create.len() + at, mode));
        }
        if sites.values().any(|(c, a)| c.len() != 1 || a.len() != 1) {
            continue;
        }
        if !term.bose.is_empty() {
            return Err("the effective Hamiltonian acts on boson modes".into());
        }
        // The sign of bringing the product to `Π_site c† c`; the two operators of a
        // site keep their order, so no anticommutator appears.
        let order: Vec<usize> = sites.values().flat_map(|(c, a)| [c[0].0, a[0].0]).collect();
        let inversions = (0..order.len())
            .flat_map(|i| (i + 1..order.len()).map(move |j| (i, j)))
            .filter(|&(i, j)| order[i] > order[j])
            .count();
        let mut factors = Vec::new();
        for (&site, (c, a)) in &sites {
            let (row, col) = (c[0].1, a[0].1);
            let spin = matrix_unit(2, row % 2, col % 2);
            let mut choices = Vec::new();
            for (orbital, amplitude) in matrix_unit(layout.orbitals, row / 2, col / 2) {
                for (axis, weight) in &spin {
                    choices.push((4 * orbital + axis, &amplitude * weight));
                }
            }
            factors.push((site, choices));
        }
        for power in &term.spin {
            let site = layout
                .spins
                .get(power.spin as usize)
                .copied()
                .ok_or("the effective Hamiltonian names a spin outside its cluster")?;
            let (row, col) = match (power.shift, power.m2) {
                (0, 1) => (0, 0),
                (1, -1) => (0, 1),
                (-1, 1) => (1, 0),
                _ => return Err("the effective Hamiltonian acts on a spin above 1/2".into()),
            };
            factors.push((site, matrix_unit(2, row, col)));
        }
        let count = factors
            .iter()
            .try_fold(1usize, |n, (_, choices)| n.checked_mul(choices.len()))
            .filter(|&n| n <= 1 << 20)
            .ok_or("a projected monomial exceeds the limit of 2^20 local basis strings")?;
        let signed = if inversions.is_multiple_of(2) {
            term.coeff.clone()
        } else {
            -&term.coeff
        };
        for mut pick in 0..count {
            let mut string = PauliString::new();
            let mut coefficient = signed.clone();
            for (site, choices) in &factors {
                let (axis, weight) = &choices[pick % choices.len()];
                pick /= choices.len();
                coefficient = &coefficient * weight;
                if *axis != 0 {
                    string.push((*site, *axis));
                }
            }
            let entry = out.entry(layout.anchored(string)).or_default();
            *entry = &*entry + &coefficient;
        }
    }
    if out.values().any(|c| !c.is_real()) {
        return Err("the projected spin operator is not Hermitian".into());
    }
    Ok(out
        .into_iter()
        .filter(|(_, c)| !c.is_zero())
        .map(|(string, c)| (string, c.re))
        .collect())
}

const EPSILON: [([usize; 3], i64); 6] = [
    ([1, 2, 3], 1),
    ([2, 3, 1], 1),
    ([3, 1, 2], 1),
    ([1, 3, 2], -1),
    ([3, 2, 1], -1),
    ([2, 1, 3], -1),
];

/// A Pauli polynomial is a rotation scalar exactly when both [Sˣ, H]
/// and [Sʸ, H] vanish. This also covers higher-rank tensors for which the
/// products of pair exchanges are linearly dependent. Commutation replaces
/// one axis in place, so each word keeps its canonical translation.
fn check_rotation_invariant(operator: &SpinOperator) -> Result<(), String> {
    for generator in [1, 2] {
        let mut commutator = SpinOperator::new();
        for (string, c) in operator {
            for (i, &(_, axis)) in string.iter().enumerate() {
                if let Some(&([_, _, image], sign)) = EPSILON
                    .iter()
                    .find(|([a, b, _], _)| *a == generator && *b == axis)
                {
                    let mut rotated = string.clone();
                    rotated[i].1 = image;
                    let entry = commutator.entry(rotated).or_insert_with(Q::zero);
                    *entry = &*entry + &(c * &q(sign));
                }
            }
        }
        if let Some((word, _)) = commutator.iter().find(|(_, c)| !c.is_zero()) {
            return Err(format!(
                "the projected spin operator is not rotation invariant: the commutator with total spin has a term on {} site(s)",
                word.len()
            ));
        }
    }
    Ok(())
}

/// The coefficient of `S_a·S_b`, of `S_a·(S_b×S_c)` or of `(S_a·S_b)(S_c·S_d)` in an
/// operator that passed `check_rotation_invariant`.
fn coefficient(operator: &SpinOperator, layout: &Layout, sites: &[Site]) -> Q {
    let (kinds, weight): (&[usize], i64) = match sites.len() {
        2 => (&[1, 1], 4),
        3 => (&[1, 2, 3], 8),
        4 => (&[1, 1, 2, 2], 16),
        6 => (&[1, 1, 2, 2, 3, 3], 64),
        _ => unreachable!(),
    };
    let string = layout.anchored(sites.iter().copied().zip(kinds.iter().copied()).collect());
    operator
        .get(&string)
        .map_or_else(Q::zero, |c| c * &q(weight))
}

fn diagnostic(message: impl Into<String>) -> Diagnostic {
    ClaimFailure::Undecided(ClaimCause::NormalForm).diagnostic(message)
}

fn name(hir: &HirModule, id: ExprId) -> Option<&str> {
    match &hir.exprs[id] {
        Expr::Ref { name, .. } | Expr::ScalarRef(name) => Some(name),
        _ => None,
    }
}

/// A coefficient request: the SW result, the sites of the spin term and the order.
struct Request {
    target: String,
    sites: Vec<Site>,
    axes: Option<Vec<usize>>,
    orbitals: usize,
    powers: Vec<u8>,
    order: u8,
}

/// The model of the Schrieffer–Wolff expansion `name`, whose energy scales must be numbers.
fn numeric_sw_model<'a>(
    hir: &'a HirModule,
    name: &str,
    callee: &str,
) -> Result<&'a FermiSwModel, String> {
    hir.sw_model(name)
        .ok_or_else(|| format!("{callee}: `{name}` is not an SW expansion"))?
        .numeric()
        .map_err(|h0_params| {
            format!(
                "{callee} requires numeric H₀ energy scales; fix units (e.g. `units {} = 1`)",
                h0_params.first().map_or("U", smol_str::SmolStr::as_str)
            )
        })
}

/// The computed effective Hamiltonian of the expansion `name`, through at least `order`.
fn computed<'a>(cx: &'a PassCx, name: &str, order: u8) -> Result<&'a EffectiveHamiltonian, String> {
    let eff = cx
        .effective
        .iter()
        .find(|e| e.name() == name)
        .ok_or("SW result has not been computed")?
        .numeric()
        .map_err(|_| format!("`{name}` has symbolic energy scales"))?;
    if u32::from(order) > eff.order {
        return Err(format!(
            "`{name}` was computed through order {}, below the requested order {order}",
            eff.order
        ));
    }
    Ok(eff)
}

fn triplet_request<'a>(
    hir: &'a HirModule,
    callee: &str,
    args: &[ExprId],
) -> Result<(&'a str, Vec<u8>, u8), String> {
    let target = args
        .first()
        .and_then(|id| name(hir, *id))
        .ok_or_else(|| format!("{callee} needs a named SW result"))?;
    let model = numeric_sw_model(hir, target, callee)?;
    if !crate::sw_exchange::candidate(model) {
        return Err(format!(
            "{callee} requires two sites with two declared spin doublets each"
        ));
    }
    if args.len() != 1 + model.perturbations.len() {
        return Err(format!("{callee} expects one exponent per small parameter"));
    }
    let powers = args[1..]
        .iter()
        .map(|id| match hir.exprs[*id] {
            Expr::Number(n) => u8::try_from(n).ok(),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| format!("{callee} requires nonnegative integer exponents"))?;
    let order: u32 = powers.iter().copied().map(u32::from).sum();
    if order > model.order {
        return Err(format!(
            "{callee} requires total order {order}, above the declared order {}",
            model.order
        ));
    }
    Ok((target, powers, order as u8))
}

fn request(hir: &HirModule, callee: &str, args: &[ExprId]) -> Result<Request, String> {
    let mut count = COEFFICIENTS
        .iter()
        .find(|(name, _)| *name == callee)
        .map_or(2, |(_, count)| *count);
    let target = args
        .first()
        .and_then(|id| name(hir, *id))
        .ok_or_else(|| format!("{callee} needs a named SW result"))?;
    let model = numeric_sw_model(hir, target, callee)?;
    let planar = model.lattice.is_some_and(|l| l.dims.1 > 1);
    let sublattices = model.lattice.map_or(1, |l| l.per_cell);
    let local = callee == "spin_orbital";
    let address = 1 + usize::from(planar) + usize::from(sublattices > 1);
    let per_site = address + if local { 2 } else { 0 };
    let fixed = 1 + model.perturbations.len();
    if local {
        count = args.len().saturating_sub(fixed) / per_site;
    } else if callee == "ring_exchange" && args.len() == fixed + 6 * per_site {
        count = 6;
    }
    if args.len() != fixed + count * per_site {
        let mut fields = if planar { "x, y" } else { "site" }.to_string();
        if sublattices > 1 {
            fields.push_str(", sublattice");
        }
        if local {
            fields.push_str(", orbital, spin");
        }
        return Err(format!(
            "{callee} expects (SW result, {}, one exponent per small parameter)",
            vec![fields; count.max(1)].join(", ")
        ));
    }
    let integer = |id: ExprId| match hir.exprs[id] {
        Expr::Number(n) => Ok(n),
        Expr::Neg(a) => match hir.exprs[a] {
            Expr::Number(n) => Ok(-n),
            _ => Err(format!("{callee} sites and order must be integer literals")),
        },
        _ => Err(format!("{callee} sites and order must be integer literals")),
    };
    let (coordinates, exponents) = args[1..].split_at(count * per_site);
    let coordinates = coordinates
        .iter()
        .map(|id| integer(*id))
        .collect::<Result<Vec<_>, _>>()?;
    let powers = exponents
        .iter()
        .map(|&id| {
            u8::try_from(integer(id)?)
                .map_err(|_| format!("{callee} requires nonnegative exponents through 255"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let order: u32 = powers.iter().copied().map(u32::from).sum();
    let spins = model.modes.is_empty() && !model.spins.is_empty();
    let host_sites = model.geometry.sites as usize;
    let mut orbitals = 1;
    if !model.bose_modes.is_empty() || host_sites == 0 {
        return Err(format!(
            "{callee} reads a model with sites and without boson modes"
        ));
    }
    if spins {
        let single_spin_per_site = model.spins.len() == host_sites
            && model.geometry.spin_site.len() == host_sites
            && (0..host_sites).all(|s| model.geometry.spin_site[s] == s as u32);
        if model.spins.iter().any(|s| s.two_s != 1) || !single_spin_per_site {
            return Err(format!(
                "{callee} reads one spin 1/2 per site in site order"
            ));
        }
    } else {
        orbitals = model.modes.len() / (2 * host_sites);
        if !model.spins.is_empty()
            || orbitals == 0
            || (!local && orbitals != 1)
            || model.modes.len() != 2 * host_sites * orbitals
            || !model
                .geometry
                .fermion_site
                .iter()
                .copied()
                .eq((0..model.geometry.sites)
                    .flat_map(|site| std::iter::repeat_n(site, 2 * orbitals)))
            || !hir.local_spin_bases.contains(target)
        {
            let requirement = if local {
                "declared spin doublets"
            } else {
                "one declared spin doublet"
            };
            return Err(format!(
                "{callee} requires {requirement} per site in site order, or a model of spins 1/2"
            ));
        }
    }
    let mut sites = Vec::new();
    let mut axes = local.then(Vec::new);
    for c in coordinates.chunks_exact(per_site) {
        if model.lattice.is_some() {
            let x = c[0];
            let y = if planar { c[1] } else { 0 };
            if i32::try_from(x).is_err() || i32::try_from(y).is_err() {
                return Err(format!("{callee} expects 32-bit cell coordinates"));
            }
            let sub = if sublattices > 1 { c[address - 1] } else { 1 };
            if !(1..=i64::from(sublattices)).contains(&sub) {
                return Err(format!(
                    "{callee} sublattices lie between 1 and {sublattices}"
                ));
            }
            sites.push((x, y, sub as u32 - 1));
        } else {
            if !(1..=i64::from(model.geometry.sites)).contains(&c[0]) {
                return Err(format!("{callee} sites lie between 1 and {host_sites}"));
            }
            sites.push((c[0] - 1, 0, 0));
        }
        if let Some(axes) = &mut axes {
            let (orbital, spin) = (c[address], c[address + 1]);
            if !(0..(orbitals * orbitals) as i64).contains(&orbital)
                || !(0..=3).contains(&spin)
                || (orbital, spin) == (0, 0)
            {
                return Err(format!(
                    "{callee} requires a nonidentity local basis label, orbital 0..{} and spin 0..3",
                    orbitals * orbitals - 1
                ));
            }
            axes.push(4 * orbital as usize + spin as usize);
        }
    }
    if (0..sites.len()).any(|i| sites[..i].contains(&sites[i])) {
        return Err(format!("{callee} requires distinct sites"));
    }
    if order > model.order || order > u32::from(u8::MAX) {
        return Err(format!(
            "{callee} requires an expansion computed through the requested total order {order}"
        ));
    }
    Ok(Request {
        target: target.into(),
        sites,
        axes,
        orbitals,
        powers,
        order: order as u8,
    })
}

/// Validated `sw_expectation(D_eff, H_eff, order)` call.
struct ExpectationRequest {
    obs_def: String,
    observable: String,
    expansion: String,
    order: u8,
}

/// Validated `sw_ground_energy(H_eff, order)` call.
struct GroundEnergyRequest {
    expansion: String,
    order: u8,
}

fn literal_int(hir: &HirModule, id: ExprId, callee: &str) -> Result<i64, String> {
    match &hir.exprs[id] {
        Expr::Number(n) => Ok(*n),
        Expr::Neg(inner) => match &hir.exprs[*inner] {
            Expr::Number(n) => Ok(-n),
            _ => Err(format!("{callee} order must be an integer literal")),
        },
        _ => Err(format!("{callee} order must be an integer literal")),
    }
}

fn has_single_doublet_geometry(model: &FermiSwModel, n_sites: usize) -> bool {
    model.geometry.sites as usize == n_sites
        && model.modes.len() == 2 * n_sites
        && model.geometry.fermion_site.len() == model.modes.len()
        && (0..n_sites).all(|s| {
            model.geometry.fermion_site[2 * s] == s as u32
                && model.geometry.fermion_site[2 * s + 1] == s as u32
        })
}

fn validate_single_param_fermi_cluster(
    hir: &HirModule,
    expansion: &str,
    order: i64,
    callee: &str,
) -> Result<(), String> {
    let model = numeric_sw_model(hir, expansion, callee)?;
    if model.lattice.is_some() {
        return Err(format!("{callee} requires a finite cluster SW expansion"));
    }
    if !model.bose_modes.is_empty() || !model.spins.is_empty() {
        return Err(format!(
            "{callee} currently supports fermion spin-doublet finite clusters"
        ));
    }
    if model.modes.is_empty() || !model.modes.len().is_multiple_of(2) {
        return Err(format!(
            "{callee} requires an even number of spin-doublet fermion modes"
        ));
    }
    let n_sites = model.modes.len() / 2;
    if n_sites > 6 {
        return Err(format!(
            "{callee}: exact P₀ ground-state solver supports at most 6 sites, got {n_sites}"
        ));
    }
    let expected_doublets: Vec<(u32, u32)> =
        (0..n_sites as u32).map(|i| (2 * i, 2 * i + 1)).collect();
    if !has_single_doublet_geometry(model, n_sites)
        || model
            .spin
            .as_ref()
            .is_some_and(|s| s.doublets != expected_doublets)
    {
        return Err(format!(
            "{callee} requires one spin doublet (two fermion modes) per site in site order"
        ));
    }
    if model.perturbations.len() != 1 || order < 0 || order > i64::from(model.order) {
        return Err(format!(
            "{callee} requires a single-parameter SW expansion computed through order {order}"
        ));
    }
    Ok(())
}

fn request_expectation(hir: &HirModule, args: &[ExprId]) -> Result<ExpectationRequest, String> {
    if args.len() != 3 {
        return Err("sw_expectation(D_eff, H_eff, order) expects 3 arguments".into());
    }
    let obs_def = match &hir.exprs[args[0]] {
        Expr::Ref { name, indices, .. } if indices.is_empty() => name.clone(),
        _ => return Err("sw_expectation first argument must name a dressed observable".into()),
    };
    let expansion = match &hir.exprs[args[1]] {
        Expr::Ref { name, indices, .. } if indices.is_empty() => name.clone(),
        _ => return Err("sw_expectation second argument must name an SW expansion".into()),
    };
    let order = literal_int(hir, args[2], "sw_expectation")?;
    validate_single_param_fermi_cluster(hir, &expansion, order, "sw_expectation")?;
    let observable = match hir.morphisms.get(&obs_def) {
        Some(weyl_hir::TheoryMorphism::Dress {
            observable,
            expansion: dressed_in,
        }) if *dressed_in == expansion => observable.clone(),
        Some(weyl_hir::TheoryMorphism::Dress {
            expansion: dressed_in,
            ..
        }) => {
            return Err(format!(
                "sw_expectation frame mismatch: `{obs_def}` was dressed in `{dressed_in}`, not `{expansion}`"
            ));
        }
        _ => {
            return Err(format!(
                "sw_expectation frame mismatch: `{obs_def}` is not dressed in `{expansion}` (use `dress O in {expansion}`)"
            ));
        }
    };
    Ok(ExpectationRequest {
        obs_def: obs_def.to_string(),
        observable: observable.to_string(),
        expansion: expansion.to_string(),
        order: order as u8,
    })
}

fn request_ground_energy(hir: &HirModule, args: &[ExprId]) -> Result<GroundEnergyRequest, String> {
    if args.len() != 2 {
        return Err("sw_ground_energy(H_eff, order) expects 2 arguments".into());
    }
    let expansion = match &hir.exprs[args[0]] {
        Expr::Ref { name, indices, .. } if indices.is_empty() => name.clone(),
        _ => return Err("sw_ground_energy first argument must name an SW expansion".into()),
    };
    let order = literal_int(hir, args[1], "sw_ground_energy")?;
    validate_single_param_fermi_cluster(hir, &expansion, order, "sw_ground_energy")?;
    Ok(GroundEnergyRequest {
        expansion: expansion.to_string(),
        order: order as u8,
    })
}

/// Build the exact real-rational matrix of `terms` restricted to the `one fermion per site`
/// low-energy manifold `P₀` (modes `(2s, 2s+1)` per site `s`).
fn p0_real_matrix(terms: &[FermiTerm], n_sites: usize) -> Result<Vec<Vec<Q>>, String> {
    if n_sites == 0 || n_sites > 6 {
        return Err(format!(
            "exact P₀ ground-state solver supports 1..=6 sites, got {n_sites}"
        ));
    }
    let dim = 1usize << n_sites;
    let mut basis = Vec::with_capacity(dim);
    let mut index_of = BTreeMap::new();
    for cfg in 0..dim {
        let mut mask = 0u64;
        for s in 0..n_sites {
            let spin = (cfg >> s) & 1;
            mask |= 1u64 << (2 * s + spin);
        }
        basis.push(mask);
        index_of.insert(mask, cfg);
    }
    let mut mat = vec![vec![q(0); dim]; dim];
    for term in terms {
        if !term.bose.is_empty() || !term.spin.is_empty() {
            return Err("P₀ fermion matrix expects pure fermion terms".into());
        }
        for (col, &ket) in basis.iter().enumerate() {
            if let Some((bra, neg)) = fock_action(&term.create, &term.annihilate, ket)
                && let Some(&row) = index_of.get(&bra)
            {
                if !term.coeff.im.is_zero() {
                    return Err("P₀ matrix has non-zero imaginary entry".into());
                }
                let val = if neg {
                    -term.coeff.re.clone()
                } else {
                    term.coeff.re.clone()
                };
                mat[row][col] = mat[row][col].clone() + val;
            }
        }
    }
    Ok(mat)
}

fn mat_vec(a: &[Vec<Q>], v: &[Q]) -> Vec<Q> {
    a.iter()
        .map(|row| {
            row.iter()
                .zip(v)
                .fold(q(0), |acc, (x, y)| acc + x.clone() * y.clone())
        })
        .collect()
}

fn vec_dot(u: &[Q], v: &[Q]) -> Q {
    u.iter()
        .zip(v)
        .fold(q(0), |acc, (x, y)| acc + x.clone() * y.clone())
}

/// Approximate a finite `f64` by a small-denominator rational via continued fractions.
fn rationalize_f64(x: f64) -> Q {
    if x.abs() < 1e-12 {
        return q(0);
    }
    let neg = x < 0.0;
    let mut val = x.abs();
    let (mut p0, mut q0) = (0i64, 1i64);
    let (mut p1, mut q1) = (1i64, 0i64);
    for _ in 0..24 {
        let a = val.floor() as i64;
        let p2 = a.saturating_mul(p1).saturating_add(p0);
        let q2 = a.saturating_mul(q1).saturating_add(q0);
        if q2 > 10_000 {
            break;
        }
        p0 = p1;
        q0 = q1;
        p1 = p2;
        q1 = q2;
        let frac = val - (a as f64);
        if frac < 1e-11 {
            break;
        }
        val = 1.0 / frac;
    }
    let num = if neg { -p1 } else { p1 };
    Q::from_reduced_i64_u64(num, q1.unsigned_abs())
}

/// Minimum eigenvalue of a small real symmetric matrix via Jacobi sweeps (used only to
/// propose a rational candidate which is then certified exactly over `ℚ`).
fn approx_min_eigenvalue(mat: &[Vec<Q>]) -> f64 {
    let n = mat.len();
    let mut a: Vec<Vec<f64>> = mat
        .iter()
        .map(|r| r.iter().map(Q::to_f64).collect())
        .collect();
    for _ in 0..80 {
        let mut best = 0.0f64;
        let (mut p, mut q_idx) = (0, 0);
        for (i, row) in a.iter().enumerate() {
            for (j, &v) in row.iter().enumerate().skip(i + 1) {
                if v.abs() > best {
                    best = v.abs();
                    p = i;
                    q_idx = j;
                }
            }
        }
        if best < 1e-14 {
            break;
        }
        let diff = a[q_idx][q_idx] - a[p][p];
        let t = if diff.abs() < 1e-15 {
            1.0f64.copysign(a[p][q_idx])
        } else {
            let tau = diff / (2.0 * a[p][q_idx]);
            if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            }
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p][p];
        let aqq = a[q_idx][q_idx];
        let apq = a[p][q_idx];
        a[p][p] = app - t * apq;
        a[q_idx][q_idx] = aqq + t * apq;
        a[p][q_idx] = 0.0;
        a[q_idx][p] = 0.0;
        for i in 0..n {
            if i != p && i != q_idx {
                let aip = a[i][p];
                let aiq = a[i][q_idx];
                a[i][p] = c * aip - s * aiq;
                a[p][i] = a[i][p];
                a[i][q_idx] = s * aip + c * aiq;
                a[q_idx][i] = a[i][q_idx];
            }
        }
    }
    (0..n).map(|i| a[i][i]).fold(f64::INFINITY, f64::min)
}

/// Exact certification over `ℚ` that a symmetric matrix `A` is positive semi-definite
/// (by exact symmetric pivot / LDLᵀ elimination with pivoting on the diagonal).
fn is_exact_psd(mat: &[Vec<Q>]) -> bool {
    let n = mat.len();
    let mut a = mat.to_vec();
    for k in 0..n {
        // Choose largest positive diagonal among remaining rows, or verify remaining block is 0.
        let mut pivot_row = None;
        for (i, row) in a.iter().enumerate().skip(k) {
            if row[i] < q(0) {
                return false;
            }
            if row[i] > q(0) {
                pivot_row = Some(i);
                break;
            }
        }
        let Some(p) = pivot_row else {
            // All remaining diagonals are 0: PSD iff all remaining off-diagonals are 0.
            for row in a.iter().skip(k) {
                if row.iter().skip(k).any(|v| !v.is_zero()) {
                    return false;
                }
            }
            return true;
        };
        if p != k {
            a.swap(k, p);
            for row in &mut a {
                row.swap(k, p);
            }
        }
        let piv = a[k][k].clone();
        for i in (k + 1)..n {
            let factor = a[i][k].clone() / piv.clone();
            if factor.is_zero() {
                continue;
            }
            for j in (k + 1)..n {
                let sub = factor.clone() * a[k][j].clone();
                a[i][j] = a[i][j].clone() - sub;
            }
            a[i][k] = q(0);
        }
        // Clear pivot row only after all trailing rows have used a[k][j].
        for entry in a[k].iter_mut().take(n).skip(k + 1) {
            *entry = q(0);
        }
    }
    true
}

/// Exact kernel basis of `mat` over `ℚ` via Gauss-Jordan elimination.
fn exact_kernel(mat: &[Vec<Q>]) -> Vec<Vec<Q>> {
    let m = mat.len();
    let n = mat.first().map_or(0, Vec::len);
    let mut a = mat.to_vec();
    let mut pivot_cols = Vec::new();
    let mut row = 0usize;
    for col in 0..n {
        let Some(p) = (row..m).find(|&r| !a[r][col].is_zero()) else {
            continue;
        };
        a.swap(row, p);
        let piv = a[row][col].clone();
        for entry in &mut a[row][col..n] {
            *entry = entry.clone() / piv.clone();
        }
        for r in 0..m {
            if r != row && !a[r][col].is_zero() {
                let f = a[r][col].clone();
                for c in col..n {
                    let sub = f.clone() * a[row][c].clone();
                    a[r][c] = a[r][c].clone() - sub;
                }
            }
        }
        pivot_cols.push(col);
        row += 1;
        if row == m {
            break;
        }
    }
    let free_cols: Vec<usize> = (0..n).filter(|c| !pivot_cols.contains(c)).collect();
    let mut basis = Vec::with_capacity(free_cols.len());
    for fc in free_cols {
        let mut v = vec![q(0); n];
        v[fc] = q(1);
        for (r, &pc) in pivot_cols.iter().enumerate() {
            v[pc] = -a[r][fc].clone();
        }
        basis.push(v);
    }
    basis
}

/// Solve an exact full-column-rank linear system `A x = b` over `ℚ` (possibly overdetermined
/// with consistent rows, such as `(H_k0 - e_k0 I) x = rhs` augmented with `⟨ψ₀|x⟩ = 0`).
fn solve_exact_linear(a_in: &[Vec<Q>], b_in: &[Q]) -> Result<Vec<Q>, String> {
    let m = a_in.len();
    let n = a_in.first().map_or(0, Vec::len);
    let mut aug: Vec<Vec<Q>> = a_in
        .iter()
        .zip(b_in)
        .map(|(r, bi)| {
            let mut row = r.clone();
            row.push(bi.clone());
            row
        })
        .collect();
    let mut row = 0usize;
    let mut pivots = Vec::new();
    for col in 0..n {
        let Some(p) = (row..m).find(|&r| !aug[r][col].is_zero()) else {
            return Err("singular linear system in exact Rayleigh–Schrödinger solver".into());
        };
        aug.swap(row, p);
        let piv = aug[row][col].clone();
        for entry in &mut aug[row][col..=n] {
            *entry = entry.clone() / piv.clone();
        }
        for r in 0..m {
            if r != row && !aug[r][col].is_zero() {
                let f = aug[r][col].clone();
                for c in col..=n {
                    let sub = f.clone() * aug[row][c].clone();
                    aug[r][c] = aug[r][c].clone() - sub;
                }
            }
        }
        pivots.push(col);
        row += 1;
    }
    for aug_row in aug.iter().take(m).skip(row) {
        if !aug_row[n].is_zero() {
            return Err("inconsistent linear system in exact Rayleigh–Schrödinger solver".into());
        }
    }
    let mut x = vec![q(0); n];
    for (r, &col) in pivots.iter().enumerate() {
        x[col] = aug[r][n].clone();
    }
    Ok(x)
}

type GroundStateSeries = (Vec<Q>, Vec<Vec<Q>>, usize);

/// Exact rational ground-state energy series `E(t) = Σ e_k t^k`, unnormalized state
/// series `|ψ(t)⟩ = Σ |ψ_m⟩ t^m` inside `P₀` (`one fermion per site`), and the leading
/// non-scalar lifting order `k₀` (so state corrections are known through `max_order - k₀`).
fn p0_ground_state_series(
    h0: &[FermiTerm],
    eff: &EffectiveHamiltonian,
    max_order: usize,
) -> Result<GroundStateSeries, String> {
    let n_sites = eff.modes.len() / 2;
    if n_sites == 0 || n_sites > 6 {
        return Err(format!(
            "exact P₀ ground-state solver supports 1..=6 sites, got {n_sites}"
        ));
    }
    let dim = 1usize << n_sites;
    let n_modes = eff.modes.len();
    let fock_dim = 1usize << n_modes;
    // Verify that `H₀` is diagonal on the Fock basis and that the `one fermion per site`
    // subspace `P₀` achieves the global minimum unperturbed energy of `H₀` (rather than
    // silently computing excited-sector energies when e.g. vacuum has strictly lower energy).
    let mut fock_min_h0: Option<Q> = None;
    let mut p0_min_h0: Option<Q> = None;
    for state in 0..fock_dim {
        let mut diag = q(0);
        for term in h0 {
            if !term.bose.is_empty() || !term.spin.is_empty() {
                return Err("P₀ fermion matrix expects pure fermion H₀ terms".into());
            }
            if let Some((bra, neg)) = fock_action(&term.create, &term.annihilate, state as u64) {
                if bra != state as u64 {
                    return Err(
                        "sw_ground_energy / sw_expectation requires H₀ diagonal in the Fock basis"
                            .into(),
                    );
                }
                if !term.coeff.im.is_zero() {
                    return Err("H₀ has non-zero imaginary diagonal entry".into());
                }
                let val = if neg {
                    -term.coeff.re.clone()
                } else {
                    term.coeff.re.clone()
                };
                diag = diag + val;
            }
        }
        let in_p0 = (0..n_sites).all(|s| {
            let occ = ((state >> (2 * s)) & 1) + ((state >> (2 * s + 1)) & 1);
            occ == 1
        });
        fock_min_h0 = Some(match fock_min_h0 {
            None => diag.clone(),
            Some(cur) if diag < cur => diag.clone(),
            Some(cur) => cur,
        });
        if in_p0 {
            p0_min_h0 = Some(match p0_min_h0 {
                None => diag,
                Some(cur) if diag < cur => diag,
                Some(cur) => cur,
            });
        }
    }
    if let (Some(fmin), Some(pmin)) = (fock_min_h0, p0_min_h0)
        && pmin > fmin
    {
        return Err(format!(
            "one-fermion-per-site sector P₀ has minimum H₀ energy {pmin}, strictly above the Fock ground energy {fmin}"
        ));
    }

    let mut h_mats: Vec<Vec<Vec<Q>>> = Vec::with_capacity(max_order + 1);
    h_mats.push(p0_real_matrix(h0, n_sites)?);
    for k in 1..=max_order {
        let terms = eff
            .terms
            .iter()
            .find(|(e, _)| e.len() == 1 && usize::from(e[0]) == k)
            .map_or(&[][..], |(_, t)| t.as_slice());
        h_mats.push(p0_real_matrix(terms, n_sites)?);
    }

    // Locate the first non-scalar order k₀ (starting at k = 0 for H₀) that lifts the P₀
    // ground-state degeneracy; earlier purely scalar orders shift all P₀ states equally.
    let mut energies = vec![q(0); max_order + 1];
    let mut k0 = None;
    for (k, h) in h_mats.iter().enumerate() {
        let diag0 = &h[0][0];
        let is_scalar = (0..dim).all(|i| {
            (0..dim).all(|j| {
                if i == j {
                    &h[i][j] == diag0
                } else {
                    h[i][j].is_zero()
                }
            })
        });
        if is_scalar {
            energies[k] = diag0.clone();
        } else {
            k0 = Some(k);
            break;
        }
    }
    let Some(k0) = k0 else {
        return Err(
            "H_eff is purely scalar on P₀ through the requested order; ground state is degenerate"
                .into(),
        );
    };

    let h_lead = &h_mats[k0];
    let lambda_cand = rationalize_f64(approx_min_eigenvalue(h_lead));
    let mut shifted = h_lead.clone();
    for (i, row) in shifted.iter_mut().enumerate() {
        row[i] = row[i].clone() - lambda_cand.clone();
    }
    if !is_exact_psd(&shifted) {
        return Err(format!(
            "ground eigenvalue of H_eff on P₀ at order {k0} is not a certified rational"
        ));
    }
    let ker = exact_kernel(&shifted);
    if ker.len() != 1 {
        return Err(format!(
            "ground state of H_eff on P₀ at order {k0} is {}-fold degenerate (expected unique)",
            ker.len()
        ));
    }
    let psi0 = ker.into_iter().next().unwrap();
    let norm0 = vec_dot(&psi0, &psi0);
    energies[k0] = lambda_cand;

    // Exact Rayleigh-Schrödinger corrections inside P₀ up to order `max_order - k0`.
    let mut states: Vec<Vec<Q>> = vec![psi0.clone()];
    let mut sys_mat = shifted;
    sys_mat.push(psi0.clone());
    for m in 1..=(max_order - k0) {
        let mut e_num = q(0);
        for j in 1..=m {
            let hv = mat_vec(&h_mats[k0 + j], &states[m - j]);
            e_num = e_num + vec_dot(&psi0, &hv);
        }
        let e_next = e_num / norm0.clone();
        energies[k0 + m] = e_next;

        let mut rhs = vec![q(0); dim];
        for j in 1..=m {
            let hv = mat_vec(&h_mats[k0 + j], &states[m - j]);
            let ej = &energies[k0 + j];
            for i in 0..dim {
                rhs[i] = rhs[i].clone() + ej.clone() * states[m - j][i].clone() - hv[i].clone();
            }
        }
        rhs.push(q(0));
        let psi_m = solve_exact_linear(&sys_mat, &rhs)?;
        states.push(psi_m);
    }

    Ok((energies, states, k0))
}

/// Exact rational expectation series `⟨ψ(t)| P₀ O_eff(t) P₀ |ψ(t)⟩ / ⟨ψ(t)|ψ(t)⟩`
/// through `max_order`.
///
/// Decomposes each `O_k = c_k I + Õ_k` into its scalar trace part (whose expectation is
/// identically `c_k` independent of `|ψ(t)⟩`) and non-scalar remainder `Õ_k`, then
/// verifies that `states` provides enough perturbative state orders `m ≤ max_order - k_ns`
/// (where `k_ns` is the first order at which `Õ_k ≠ 0`) before computing the series.
fn p0_expectation_series(
    states: &[Vec<Q>],
    obs_mats: &[Vec<Vec<Q>>],
    max_order: usize,
) -> Result<Vec<Q>, String> {
    let dim = states.first().map_or(0, Vec::len);
    let mut scalar_parts = vec![q(0); max_order + 1];
    let mut nonscalar_mats: Vec<Vec<Vec<Q>>> = Vec::with_capacity(obs_mats.len());
    let mut first_nonscalar: Option<usize> = None;
    for (k, mat) in obs_mats.iter().enumerate() {
        let diag0 = mat[0][0].clone();
        let is_scalar = (0..dim).all(|i| {
            (0..dim).all(|j| {
                if i == j {
                    mat[i][j] == diag0
                } else {
                    mat[i][j].is_zero()
                }
            })
        });
        if is_scalar {
            scalar_parts[k] = diag0;
            nonscalar_mats.push(vec![vec![q(0); dim]; dim]);
        } else {
            first_nonscalar.get_or_insert(k);
            nonscalar_mats.push(mat.clone());
        }
    }
    let available_state_order = states.len().saturating_sub(1);
    if let Some(k_ns) = first_nonscalar {
        let required_state_order = max_order.saturating_sub(k_ns);
        if available_state_order < required_state_order {
            return Err(format!(
                "dressed expectation at order {max_order} with non-scalar observable starting at order {k_ns} requires ground-state corrections through order {required_state_order}, but H_eff only provides state corrections through order {available_state_order}"
            ));
        }
    }
    let mut num = vec![q(0); max_order + 1];
    let mut den = vec![q(0); max_order + 1];
    for a in 0..states.len() {
        for b in 0..states.len() {
            if a + b <= max_order {
                den[a + b] = den[a + b].clone() + vec_dot(&states[a], &states[b]);
            }
            for (k, mat) in nonscalar_mats.iter().enumerate() {
                if a + k + b <= max_order {
                    let mv = mat_vec(mat, &states[b]);
                    num[a + k + b] = num[a + k + b].clone() + vec_dot(&states[a], &mv);
                }
            }
        }
    }
    if den[0].is_zero() {
        return Err("zero norm ground state".into());
    }
    let mut out = vec![q(0); max_order + 1];
    for n in 0..=max_order {
        let mut acc = num[n].clone();
        for j in 1..=n {
            acc = acc - den[j].clone() * out[n - j].clone();
        }
        out[n] = acc / den[0].clone();
    }
    for n in 0..=max_order {
        out[n] = out[n].clone() + scalar_parts[n].clone();
    }
    Ok(out)
}

pub fn check(hir: &HirModule) -> Vec<Diagnostic> {
    hir.exprs
        .iter()
        .filter_map(|(_, e)| match e {
            Expr::Call { callee, args } if callee == "spin_wave_dispersion" => {
                wave::parse(hir, args).err().map(diagnostic)
            }
            Expr::Call { callee, args } if callee == "static_structure_factor" => {
                structure::parse(hir, args).err().map(diagnostic)
            }
            Expr::Call { callee, args } if callee == "sw_expectation" => {
                request_expectation(hir, args).err().map(diagnostic)
            }
            Expr::Call { callee, args } if callee == "sw_ground_energy" => {
                request_ground_energy(hir, args).err().map(diagnostic)
            }
            Expr::Call { callee, args } if callee == "spin_manifold" => {
                manifold::request(hir, args).err().map(diagnostic)
            }
            Expr::Call { callee, args } if weyl_hir::hir::spin_block_indices(callee).is_some() => {
                manifold::query(hir, callee, args).err().map(diagnostic)
            }
            Expr::Call { callee, args } if weyl_hir::hir::is_triplet_coefficient(callee) => {
                triplet_request(hir, callee, args).err().map(diagnostic)
            }
            Expr::Call { callee, args } if weyl_hir::is_spin_coefficient(callee) => {
                request(hir, callee, args).err().map(diagnostic)
            }
            _ => None,
        })
        .collect()
}

fn scalar(v: Q) -> F {
    F::constant(C::real(v))
}

/// Cumulative polynomial degree cap for symbolic coefficient expressions, well below
/// `u16::MAX` so nested powers cannot overflow or wrap exponent vectors.
const MAX_COEFF_DEGREE: u32 = 256;

fn checked_mul_coeff(lhs: &F, rhs: &F) -> Result<F, String> {
    if !lhs.is_zero()
        && !rhs.is_zero()
        && lhs.max_degree().saturating_add(rhs.max_degree()) > MAX_COEFF_DEGREE
    {
        return Err(format!(
            "symbolic coefficient degree exceeds the limit of {MAX_COEFF_DEGREE}"
        ));
    }
    lhs.checked_mul(rhs).ok_or_else(|| {
        format!("symbolic coefficient degree exceeds the limit of {MAX_COEFF_DEGREE}")
    })
}

fn checked_add_coeff(lhs: &F, rhs: &F) -> Result<F, String> {
    if !lhs.is_zero() && !rhs.is_zero() {
        let lhs_den = lhs.den_degree();
        let rhs_den = rhs.den_degree();
        let worst = lhs
            .num
            .max_degree()
            .saturating_add(rhs_den)
            .max(rhs.num.max_degree().saturating_add(lhs_den))
            .max(lhs_den.saturating_add(rhs_den));
        if worst > MAX_COEFF_DEGREE {
            return Err(format!(
                "symbolic coefficient degree exceeds the limit of {MAX_COEFF_DEGREE}"
            ));
        }
    }
    let sum = lhs.checked_add(rhs).ok_or_else(|| {
        format!("symbolic coefficient degree exceeds the limit of {MAX_COEFF_DEGREE}")
    })?;
    if sum.max_degree() > MAX_COEFF_DEGREE {
        return Err(format!(
            "symbolic coefficient degree exceeds the limit of {MAX_COEFF_DEGREE}"
        ));
    }
    Ok(sum)
}

/// A checked readout can expose a scalar coefficient or the series
/// containing it. Publish both only after all exact claims succeed.
struct ObservableMapping {
    name: String,
    error: weyl_types::Err,
    response: Option<structure::Response>,
}

struct Evaluator<'a> {
    cx: &'a PassCx,
    parameters: Vec<smol_str::SmolStr>,
    structures: BTreeMap<ExprId, structure::Response>,
    cache: BTreeMap<(String, Vec<u8>, bool), SpinOperator>,
}

impl Evaluator<'_> {
    fn mapping(&self, name: &str, id: ExprId) -> Result<Option<ObservableMapping>, String> {
        use weyl_types::{EpiKind, EpiMethod, EpiSource, Err, Trunc};
        let hir = self.cx.hir();
        let Expr::Call { callee, args } = &hir.exprs[id] else {
            return Ok(None);
        };
        let Some(contract) = weyl_hir::hir::mapping_contract(callee) else {
            return Ok(None);
        };
        let order = if weyl_hir::hir::is_projected_coefficient(callee) {
            u32::from(request(hir, callee, args)?.order)
        } else {
            literal_int(hir, *args.last().ok_or("missing order")?, callee)? as u32
        };
        let response = self.structures.get(&id).cloned();
        let mut error = response.as_ref().map_or_else(Err::exact, |r| {
            Err::perturbative(Trunc::total_trunc(&[&r.var], order + 1))
        });
        let mut source = contract.source(callee, order);
        if let (Some(r), EpiSource::ObservableMapping { errors, .. }) = (&response, &mut source) {
            errors.push_str(&format!(
                ", ground-state corrections available through order {}",
                r.state_order
            ));
        }
        error.epi = EpiKind::from_source(source, EpiMethod::JointEnsemble);
        Ok(Some(ObservableMapping {
            name: name.into(),
            error,
            response,
        }))
    }

    fn eval(&mut self, id: ExprId, depth: usize) -> Result<F, String> {
        if depth > 96 {
            return Err("cyclic or deeply nested coefficient definition".into());
        }
        let hir = self.cx.hir();
        let expr = hir.exprs[id].clone();
        let d = depth + 1;
        match expr {
            Expr::Number(n) => Ok(scalar(q(n))),
            Expr::Ref { name, .. } | Expr::ScalarRef(name) => {
                if let Some(i) = self.parameters.iter().position(|p| p == &name) {
                    return Ok(F::var(i));
                }
                let next = hir
                    .define_body(&name)
                    .ok_or_else(|| format!("no exact scalar definition for `{name}`"))?;
                self.eval(next, d)
            }
            Expr::Neg(a) => Ok(self.eval(a, d)?.neg()),
            Expr::Add(a, b) => checked_add_coeff(&self.eval(a, d)?, &self.eval(b, d)?),
            Expr::Sub(a, b) => checked_add_coeff(&self.eval(a, d)?, &self.eval(b, d)?.neg()),
            Expr::Mul(a, b) => checked_mul_coeff(&self.eval(a, d)?, &self.eval(b, d)?),
            Expr::Div(a, b) => {
                let den = self.eval(b, d)?;
                if den.is_zero() {
                    return Err("division by zero in coefficient expression".into());
                }
                let num = self.eval(a, d)?;
                if !num.is_zero()
                    && num.max_degree().saturating_add(den.max_degree()) > MAX_COEFF_DEGREE
                {
                    return Err(format!(
                        "symbolic coefficient degree exceeds the limit of {MAX_COEFF_DEGREE}"
                    ));
                }
                num.checked_div(&den).ok_or_else(|| {
                    "coefficient denominator must be a monomial or linear energy scale".into()
                })
            }
            Expr::Pow { base, exp } => {
                if !(0..=32).contains(&exp) {
                    return Err("coefficient powers must be between 0 and 32".into());
                }
                let value = self.eval(base, d)?;
                let exp = exp as u32;
                if value.max_degree().saturating_mul(exp) > MAX_COEFF_DEGREE {
                    return Err(format!(
                        "symbolic coefficient degree exceeds the limit of {MAX_COEFF_DEGREE}"
                    ));
                }
                value.checked_pow(exp).ok_or_else(|| {
                    format!("symbolic coefficient degree exceeds the limit of {MAX_COEFF_DEGREE}")
                })
            }
            Expr::Scale(s, a) => {
                let scale = match s {
                    ScalarExpr::Int(n) => scalar(q(n)),
                    ScalarExpr::Expr(e) => self.eval(e, d)?,
                    ScalarExpr::Var(n) if self.parameters.contains(&n) => {
                        F::var(self.parameters.iter().position(|p| p == &n).unwrap())
                    }
                    ScalarExpr::Var(n) => {
                        self.eval(hir.define_body(&n).ok_or("undefined scalar")?, d)?
                    }
                    _ => return Err("unsupported scalar in exchange coefficient".into()),
                };
                checked_mul_coeff(&scale, &self.eval(a, d)?)
            }
            Expr::Call { callee, args } if callee == "static_structure_factor" => {
                if let std::collections::btree_map::Entry::Vacant(entry) = self.structures.entry(id)
                {
                    entry.insert(structure::parse(hir, &args)?.series(self.cx)?);
                }
                Ok(scalar(self.structures[&id].coeffs.last().unwrap().clone()))
            }
            Expr::Call { callee, args } if callee == "sw_expectation" => {
                let req = request_expectation(hir, &args)?;
                let eff = computed(self.cx, &req.expansion, req.order)?;
                let dressed_series = eff.dressed.get(req.observable.as_str()).ok_or_else(|| {
                    format!(
                        "dressed observable `{}` (from `{}`) was not computed for `{}`",
                        req.obs_def, req.observable, req.expansion
                    )
                })?;
                let model = numeric_sw_model(hir, &req.expansion, &callee)?;
                let max_order = usize::from(req.order).max(eff.order as usize);
                let (_energies, states, _k0) = p0_ground_state_series(&model.h0, eff, max_order)?;
                let n_sites = eff.modes.len() / 2;
                let mut obs_mats = Vec::with_capacity(usize::from(req.order) + 1);
                for k in 0..=usize::from(req.order) {
                    let terms = dressed_series
                        .iter()
                        .find(|(e, _)| e.len() == 1 && usize::from(e[0]) == k)
                        .map_or(&[][..], |(_, t)| t.as_slice());
                    obs_mats.push(p0_real_matrix(terms, n_sites)?);
                }
                let series = p0_expectation_series(&states, &obs_mats, usize::from(req.order))?;
                Ok(scalar(series[usize::from(req.order)].clone()))
            }
            Expr::Call { callee, args } if callee == "sw_ground_energy" => {
                let req = request_ground_energy(hir, &args)?;
                let eff = computed(self.cx, &req.expansion, req.order)?;
                let model = numeric_sw_model(hir, &req.expansion, &callee)?;
                let max_order = usize::from(req.order).max(eff.order as usize);
                let (energies, _states, _k0) = p0_ground_state_series(&model.h0, eff, max_order)?;
                Ok(scalar(energies[usize::from(req.order)].clone()))
            }
            Expr::Call { callee, args } if weyl_hir::hir::spin_block_indices(&callee).is_some() => {
                manifold::query(hir, &callee, &args)?.eval(self.cx, &callee, &self.parameters)
            }
            Expr::Call { callee, args } if weyl_hir::hir::is_triplet_coefficient(&callee) => {
                use crate::sw_exchange::Exchange;
                let (target, powers, order) = triplet_request(hir, &callee, &args)?;
                computed(self.cx, target, order)?;
                let (energy, terms) = match self.cx.spin_exchange.get(target) {
                    Some(Exchange::Resolved { energy, terms }) => (energy, terms),
                    Some(Exchange::Unavailable { reason }) => return Err(reason.clone()),
                    None => return Err(format!("no triplet decomposition for {target}")),
                };
                if order == 0 && callee == "triplet_constant" {
                    return Ok(scalar(energy.clone()));
                }
                Ok(scalar(
                    terms
                        .iter()
                        .find(|t| t.exponent == powers)
                        .map_or_else(Q::zero, |t| match callee.as_str() {
                            "triplet_constant" => t.constant.clone(),
                            "triplet_bilinear" => t.bilinear.clone(),
                            _ => t.biquadratic.clone(),
                        }),
                ))
            }
            Expr::Call { callee, args } if weyl_hir::is_spin_coefficient(&callee) => {
                let Request {
                    target,
                    sites,
                    axes,
                    orbitals,
                    powers,
                    order,
                } = request(hir, &callee, &args)?;
                let key = (target.clone(), powers.clone(), axes.is_some());
                let eff = computed(self.cx, &target, order)?;
                let layout = Layout::of(eff, orbitals);
                if !self.cache.contains_key(&key) {
                    let operator = if order == 0 {
                        let model = numeric_sw_model(hir, &target, &callee)?;
                        if let Some(lattice) = model.lattice {
                            let h0 = weyl_series::sw_lattice::unperturbed_per_cell(model, lattice)?;
                            project(&h0.terms[0].1, &Layout::of(&h0, orbitals))?
                        } else {
                            project(&model.h0, &layout)?
                        }
                    } else {
                        let terms = eff
                            .terms
                            .iter()
                            .find(|(e, _)| e == &powers)
                            .map_or(&[][..], |(_, t)| t.as_slice());
                        project(terms, &layout)?
                    };
                    if axes.is_none() {
                        check_rotation_invariant(&operator)?;
                    }
                    self.cache.insert(key.clone(), operator);
                }
                if let Some(axes) = axes {
                    let word = layout.anchored(sites.into_iter().zip(axes).collect());
                    Ok(scalar(
                        self.cache[&key].get(&word).cloned().unwrap_or_else(Q::zero),
                    ))
                } else {
                    Ok(scalar(coefficient(&self.cache[&key], &layout, &sites)))
                }
            }
            _ => Err("unsupported exact coefficient expression".into()),
        }
    }
}

#[derive(Default, Serialize, Deserialize, JsonSchema)]
pub struct SwObservablesParams {}
#[derive(Default)]
pub struct SwObservablesPass;

impl Pass for SwObservablesPass {
    const NAME: &'static str = "sw.observables";
    type Params = SwObservablesParams;
    fn run(&self, node: &mut PassNode, cx: &mut PassCx, _: &SwObservablesParams) -> PassOutcome {
        let start = std::time::Instant::now();
        let result = (|| -> Result<_, Diagnostic> {
            let mut eval = Evaluator {
                cx,
                parameters: cx
                    .spin_manifolds
                    .values()
                    .flat_map(|m| m.parameters.iter().cloned())
                    .collect::<std::collections::BTreeSet<_>>()
                    .into_iter()
                    .collect(),
                structures: BTreeMap::new(),
                cache: BTreeMap::new(),
            };
            let mut values = BTreeMap::new();
            let mut symbolic = BTreeMap::new();
            let mut mapped = Vec::new();
            let mut waves = BTreeMap::new();
            let mut claims = 0;
            for (_, item) in cx.hir().items.iter() {
                match item {
                    Item::Define(def) if cx.spin_manifolds.contains_key(&def.name) => {}
                    Item::Define(def) if cx.hir().depends_on_spin_coefficient(def.body) => {
                        if let Expr::Call { callee, args } = &cx.hir().exprs[def.body]
                            && callee == "spin_wave_dispersion"
                        {
                            let wave = wave::extract(cx, args).map_err(diagnostic)?;
                            mapped.push(ObservableMapping {
                                name: def.name.to_string(),
                                error: wave.error(),
                                response: None,
                            });
                            waves.insert(def.name.to_string(), wave);
                            continue;
                        }
                        let value = eval.eval(def.body, 0).map_err(diagnostic)?;
                        if let Some(c) = value.as_scalar() {
                            if let Some(mapping) =
                                eval.mapping(&def.name, def.body).map_err(diagnostic)?
                            {
                                mapped.push(mapping);
                            }
                            values.insert(def.name.to_string(), c.re);
                        } else {
                            symbolic.insert(
                                def.name.to_string(),
                                weyl_hir::sir::Symbolic {
                                    h0_params: eval.parameters.clone(),
                                    data: value,
                                },
                            );
                        }
                    }
                    Item::Claim(claim) => {
                        for clause in &claim.clauses {
                            if let ClaimKind::Equation {
                                approx,
                                exprs: Some((lhs, rhs)),
                                ..
                            } = clause
                                && (cx.hir().depends_on_spin_coefficient(*lhs)
                                    || cx.hir().depends_on_spin_coefficient(*rhs))
                            {
                                if *approx {
                                    return Err(ClaimFailure::Undecided(ClaimCause::Unsupported)
                                        .diagnostic(
                                            "use exact equality for exact exchange coefficients",
                                        ));
                                }
                                let (left, right) = (
                                    eval.eval(*lhs, 0).map_err(diagnostic)?,
                                    eval.eval(*rhs, 0).map_err(diagnostic)?,
                                );
                                if !left.sub(&right).is_zero() {
                                    let left = left.format_with_vars(&eval.parameters);
                                    let right = right.format_with_vars(&eval.parameters);
                                    return Err(ClaimFailure::Refuted(DiagCode::E0341).diagnostic(format!(
                                        "exchange coefficient claim failed: computed {left}, expected {right}"
                                    )));
                                }
                                claims += 1;
                            }
                        }
                    }
                    _ => {}
                }
            }
            Ok((values, symbolic, claims, mapped, waves))
        })();
        match result {
            Ok((values, symbolic, claims, mapped, waves)) => {
                for ObservableMapping {
                    name,
                    error: err,
                    response,
                } in mapped
                {
                    node.out_err.epi = node.out_err.epi.join(&err.epi);
                    let Some(structure::Response {
                        source,
                        var,
                        coeffs,
                        phase_pi,
                        ..
                    }) = response
                    else {
                        cx.artifacts.insert_mapping_error(name, err);
                        continue;
                    };
                    let kernel = weyl_tir::TirKernel::SeriesTable { var, coeffs, err };
                    cx.artifacts.push_tir_kernel(kernel.clone());
                    cx.artifacts.push_series(crate::pass::NamedSeries {
                        coefficient_coverage: vec![],
                        name,
                        source,
                        fixed: BTreeMap::new(),
                        kind: crate::pass::SeriesKind::StaticStructureFactor { phase_pi },
                        kernel,
                        slice: None,
                    });
                }
                cx.artifacts.extend_spin_waves(waves);
                cx.artifacts.extend_observables(values);
                cx.artifacts.extend_symbolic_observables(symbolic);
                if claims > 0 {
                    cx.artifacts.push_verdict((
                        format!("{claims} exchange coefficient claims"),
                        weyl_oracle::Verdict::Pass,
                    ));
                }
                node.state = NodeState::Done;
                let mut telemetry = weyl_mcp::TelemetryRecord::done(
                    &cx.run_id,
                    Self::NAME,
                    &node.out_err,
                    start.elapsed().as_millis() as u64,
                );
                telemetry.hints.extend(
                    cx.observables
                        .iter()
                        .map(|(n, v)| format!("{n} = {v} (exact coefficient)")),
                );
                PassOutcome::Done {
                    telemetry: Box::new(telemetry),
                }
            }
            Err(diagnostic) => {
                node.state = NodeState::Failed;
                PassOutcome::Failed(diagnostic)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn term(re: i64, create: &[u32], annihilate: &[u32]) -> FermiTerm {
        FermiTerm {
            coeff: weyl_canonical::CRational::new(q(re), Q::zero()),
            create: create.to_vec(),
            annihilate: annihilate.to_vec(),
            bose: Vec::new(),
            spin: Vec::new(),
        }
    }

    fn cluster(sites: i64) -> Layout {
        Layout {
            orbitals: 1,
            modes: (0..2 * sites)
                .map(|m| ((m / 2, 0, 0), (m % 2) as usize))
                .collect(),
            spins: (0..sites).map(|i| (i, 0, 0)).collect(),
            per_cell: false,
        }
    }

    #[test]
    fn a_spin_flip_projects_onto_the_transverse_exchange() {
        // c↑†_1 c↓†_2 c↑_2 c↓_1 = −(c↑†_1 c↓_1)(c↓†_2 c↑_2) = −S⁺_1 S⁻_2, and with its
        // adjoint −(σˣσˣ + σʸσʸ)/2.
        let layout = cluster(2);
        let flips = [term(1, &[0, 3], &[1, 2]), term(1, &[1, 2], &[0, 3])];
        let operator = project(&flips, &layout).unwrap();
        let half = Q::from_reduced_i64_u64(-1, 2);
        let expected: SpinOperator = [
            (vec![((0, 0, 0), 1), ((1, 0, 0), 1)], half.clone()),
            (vec![((0, 0, 0), 2), ((1, 0, 0), 2)], half),
        ]
        .into();
        assert_eq!(operator, expected);
        // Without σᶻσᶻ it is not a multiple of S₁·S₂.
        assert!(check_rotation_invariant(&operator).is_err());

        // −Σ_{σσ'} c†_{1σ} c_{1σ'} c†_{2σ'} c_{2σ} = −(1 + σ₁·σ₂)/2 = −2 S₁·S₂ − 1/2.
        let exchange = [
            term(1, &[0, 3], &[1, 2]),
            term(1, &[1, 2], &[0, 3]),
            term(1, &[0, 2], &[0, 2]),
            term(1, &[1, 3], &[1, 3]),
        ];
        let operator = project(&exchange, &layout).unwrap();
        check_rotation_invariant(&operator).unwrap();
        assert_eq!(
            coefficient(&operator, &layout, &[(0, 0, 0), (1, 0, 0)]),
            q(-2)
        );
        assert_eq!(operator[&Vec::new()], Q::from_reduced_i64_u64(-1, 2));
    }

    #[test]
    fn spin_factors_are_read_as_pauli_matrices() {
        use weyl_hir::SpinPower;
        let spin = |re: i64, factors: &[(u32, i16, i16)]| FermiTerm {
            spin: factors
                .iter()
                .map(|&(spin, shift, m2)| SpinPower { spin, shift, m2 })
                .collect(),
            ..term(re, &[], &[])
        };
        // S₁·S₂ = (S⁺₁S⁻₂ + S⁻₁S⁺₂)/2 + Sᶻ₁Sᶻ₂ with Sᶻ = Π_↑ − 1/2; twice it is
        // S⁺S⁻ + S⁻S⁺ + 2Π_↑Π_↑ − Π_↑ ⊗ 1 − 1 ⊗ Π_↑ + 1/2.
        let layout = cluster(2);
        let twice = [
            spin(1, &[(0, 1, -1), (1, -1, 1)]),
            spin(1, &[(0, -1, 1), (1, 1, -1)]),
            spin(2, &[(0, 0, 1), (1, 0, 1)]),
            spin(-1, &[(0, 0, 1)]),
            spin(-1, &[(1, 0, 1)]),
        ];
        let operator = project(&twice, &layout).unwrap();
        check_rotation_invariant(&operator).unwrap();
        assert_eq!(
            coefficient(&operator, &layout, &[(0, 0, 0), (1, 0, 0)]),
            q(2)
        );
        assert_eq!(operator[&Vec::new()], Q::from_reduced_i64_u64(-1, 2));
        assert!(project(&[spin(1, &[(0, 2, -2)])], &layout).is_err());
    }

    #[test]
    fn terms_off_the_singly_occupied_states_do_not_contribute() {
        let layout = cluster(2);
        let off = [
            term(1, &[0, 1], &[0, 1]),
            term(1, &[0], &[2]),
            term(1, &[0, 1], &[2, 3]),
        ];
        assert!(project(&off, &layout).unwrap().is_empty());
    }

    #[test]
    fn six_spin_pairings_are_resolved_before_readout() {
        let layout = cluster(6);
        let mut op = SpinOperator::new();
        for a in 1..=3 {
            for b in 1..=3 {
                for c in 1..=3 {
                    for (axes, weight) in [([a, b, c, a, b, c], 2), ([a, a, b, b, c, c], -1)] {
                        let word = axes
                            .into_iter()
                            .enumerate()
                            .map(|(i, p)| ((i as i64, 0, 0), p))
                            .collect();
                        let entry = op.entry(word).or_insert_with(Q::zero);
                        *entry = &*entry + &q(weight);
                    }
                }
            }
        }
        check_rotation_invariant(&op).unwrap();
        let sites = |v: [i64; 6]| v.map(|x| (x, 0, 0));
        assert_eq!(
            coefficient(&op, &layout, &sites([0, 3, 1, 4, 2, 5])),
            q(128)
        );
        assert_eq!(
            coefficient(&op, &layout, &sites([0, 1, 2, 3, 4, 5])),
            q(-64)
        );
        op.pop_first();
        assert!(check_rotation_invariant(&op).is_err());
    }

    #[test]
    fn rotation_test_accepts_eight_spin_scalars_and_detects_a_missing_component() {
        // Product of four dot products. Pairings at this rank are overcomplete.
        let mut op = SpinOperator::new();
        for mut n in 0..81 {
            let mut word = Vec::new();
            for i in 0..4 {
                let axis = 1 + n % 3;
                n /= 3;
                word.push(((2 * i, 0, 0), axis));
                word.push(((2 * i + 1, 0, 0), axis));
            }
            op.insert(word, Q::one());
        }
        check_rotation_invariant(&op).unwrap();
        op.pop_first();
        assert!(check_rotation_invariant(&op).is_err());
    }

    #[test]
    fn three_orbital_projectors_have_exact_trace_and_diagonal_components() {
        assert_eq!(
            matrix_unit(3, 0, 0),
            vec![
                (0, C::ratio(1, 3)),
                (4, C::ratio(1, 2)),
                (8, C::ratio(1, 6))
            ]
        );
        assert_eq!(
            matrix_unit(3, 2, 2),
            vec![(0, C::ratio(1, 3)), (8, C::ratio(-1, 3))]
        );
        let mut layout = cluster(3);
        layout.orbitals = 3;
        layout.modes = (0..6).map(|m| ((0, 0, 0), m)).collect();
        // |a↑⟩⟨c↓| + h.c. = (X_ac X_spin − Y_ac Y_spin)/2
        let op = project(&[term(1, &[0], &[5]), term(1, &[5], &[0])], &layout).unwrap();
        assert_eq!(op.len(), 2);
        assert_eq!(
            op[&vec![((0, 0, 0), 4 * 2 + 1)]],
            Q::from_reduced_i64_u64(1, 2)
        );
        assert_eq!(
            op[&vec![((0, 0, 0), 4 * 6 + 2)]],
            Q::from_reduced_i64_u64(-1, 2)
        );
    }

    #[test]
    fn a_per_cell_operator_is_read_up_to_translation() {
        let layout = Layout {
            orbitals: 1,
            modes: vec![
                ((0, 0, 0), 0),
                ((0, 0, 0), 1),
                ((0, 1, 0), 0),
                ((0, 1, 0), 1),
            ],
            spins: Vec::new(),
            per_cell: true,
        };
        let exchange = [
            term(1, &[0, 3], &[1, 2]),
            term(1, &[1, 2], &[0, 3]),
            term(1, &[0, 2], &[0, 2]),
            term(1, &[1, 3], &[1, 3]),
        ];
        let operator = project(&exchange, &layout).unwrap();
        check_rotation_invariant(&operator).unwrap();
        assert_eq!(
            coefficient(&operator, &layout, &[(3, 5, 0), (3, 4, 0)]),
            q(-2)
        );
        assert_eq!(
            coefficient(&operator, &layout, &[(3, 5, 0), (4, 5, 0)]),
            Q::zero()
        );
    }

    #[test]
    fn exact_psd_handles_rank_one_all_ones_and_expectation_requires_sufficient_state_order() {
        // 3×3 all-ones matrix is PSD (eigenvalues 3, 0, 0); pivot row must stay intact during elimination.
        let ones = vec![vec![q(1); 3]; 3];
        assert!(is_exact_psd(&ones));

        // Indefinite matrix must still be rejected.
        let indef = vec![
            vec![q(1), q(2), q(0)],
            vec![q(2), q(1), q(0)],
            vec![q(0), q(0), q(1)],
        ];
        assert!(!is_exact_psd(&indef));

        // Non-scalar O₀ at max_order=4 requires state corrections through order 4;
        // providing only orders 0..=2 (3 state vectors) must be rejected.
        let states = vec![vec![q(1), q(0)], vec![q(0), q(0)], vec![q(0), q(0)]];
        let o0 = vec![vec![q(1), q(0)], vec![q(0), q(-1)]];
        let zero2 = vec![vec![q(0); 2]; 2];
        let obs_mats = vec![o0, zero2.clone(), zero2.clone(), zero2.clone(), zero2];
        let err = p0_expectation_series(&states, &obs_mats, 4)
            .expect_err("insufficient state orders for non-scalar O₀ must be rejected");
        assert!(err.contains("requires ground-state corrections through order 4"));
    }
}
