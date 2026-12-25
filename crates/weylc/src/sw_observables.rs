//! Exact spin couplings of SW Hamiltonians: of fermions on the states with one fermion
//! per site, and of spins 1/2 as they stand.
use crate::pass::{Pass, PassCx, PassOutcome};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use weyl_hir::{
    ClaimKind, EffectiveHamiltonian, Expr, ExprId, FermiTerm, HirModule, Item, NodeState, PassNode,
    ScalarExpr,
};
use weyl_num::Rational as Q;
use weyl_syntax::{ClaimCause, ClaimFailure, DiagCode, Diagnostic};

/// A site: its place on a finite cluster, or its cell on a lattice.
type Site = (i32, i32);
/// A product of Pauli matrices (1, 2, 3 for x, y, z) on distinct sites, sorted by site.
type PauliString = Vec<(Site, u8)>;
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

/// Where each fermion mode sits and whether it is the lower spin of its doublet, and
/// where each spin 1/2 sits; on a lattice the operator is per unit cell and sites are
/// compared up to translation.
struct Layout {
    modes: Vec<(Site, bool)>,
    spins: Vec<Site>,
    per_cell: bool,
}

impl Layout {
    fn of(effective: &EffectiveHamiltonian) -> Self {
        match &effective.cell {
            Some(cell) => Self {
                modes: cell
                    .fermion_at
                    .iter()
                    .map(|&(x, y, _, k)| ((x, y), k == 1))
                    .collect(),
                spins: cell.spin_at.iter().map(|&(x, y, _, _)| (x, y)).collect(),
                per_cell: true,
            },
            None => Self {
                modes: (0..effective.modes.len() as i32)
                    .map(|m| ((m / 2, 0), m % 2 == 1))
                    .collect(),
                spins: (0..effective.spins.len() as i32).map(|i| (i, 0)).collect(),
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
                *site = (site.0 - x, site.1 - y);
            }
        }
        string.sort();
        string
    }
}

/// The creation or annihilation operators of a term on one site: the place of each in
/// the product and whether it carries spin down.
type Ladders = Vec<(usize, bool)>;

/// One summand of `c†_σ c_σ'` on a site: the Pauli matrix (0 for the identity), its
/// sign, and whether it carries a factor `i`.
type Factor = (u8, i64, bool);

/// The restriction of `terms` to the states with one fermion on every site, as a
/// polynomial in the Pauli matrices of the site spins. A monomial acts there only if it
/// removes and adds one fermion on each site it touches; it is then a signed product of
/// `c†_σ c_σ'` over sites, each of which is `(1 ± σᶻ)/2` or `(σˣ ± iσʸ)/2`. The factors
/// `Π_↑`, `S⁺` and `S⁻` of a spin 1/2 are the same three operators.
fn project(terms: &[FermiTerm], layout: &Layout) -> Result<SpinOperator, String> {
    let mut out: BTreeMap<PauliString, (Q, Q)> = BTreeMap::new();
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
            let (site, down) = place(m)?;
            sites.entry(site).or_default().0.push((at, down));
        }
        for (at, m) in term.annihilate.iter().enumerate() {
            let (site, down) = place(m)?;
            sites
                .entry(site)
                .or_default()
                .1
                .push((term.create.len() + at, down));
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
        let scale = Q::from_reduced_i64_u64(
            if inversions.is_multiple_of(2) { 1 } else { -1 },
            1u64 << (sites.len() + term.spin.len()),
        );
        let (re, im) = (&term.re * &scale, &term.im * &scale);
        // Each site contributes the identity or `±σᶻ`, or `σˣ` or `±iσʸ`.
        let mut factors: Vec<(Site, [Factor; 2])> = sites
            .iter()
            .map(|(&site, (c, a))| {
                let choices = match (c[0].1, a[0].1) {
                    (false, false) => [(0, 1, false), (3, 1, false)],
                    (true, true) => [(0, 1, false), (3, -1, false)],
                    (false, true) => [(1, 1, false), (2, 1, true)],
                    (true, false) => [(1, 1, false), (2, -1, true)],
                };
                (site, choices)
            })
            .collect();
        for power in &term.spin {
            let site = layout
                .spins
                .get(power.spin as usize)
                .copied()
                .ok_or("the effective Hamiltonian names a spin outside its cluster")?;
            let choices = match (power.shift, power.m2) {
                (0, 1) => [(0, 1, false), (3, 1, false)],
                (1, -1) => [(1, 1, false), (2, 1, true)],
                (-1, 1) => [(1, 1, false), (2, -1, true)],
                _ => return Err("the effective Hamiltonian acts on a spin above 1/2".into()),
            };
            factors.push((site, choices));
        }
        for pick in 0..1usize << factors.len() {
            let mut string = PauliString::new();
            let (mut sign, mut quarter_turns) = (1i64, 0u32);
            for (i, (site, choices)) in factors.iter().enumerate() {
                let (pauli, s, imaginary) = choices[pick >> i & 1];
                sign *= s;
                quarter_turns += u32::from(imaginary);
                if pauli != 0 {
                    string.push((*site, pauli));
                }
            }
            let (mut a, mut b) = (re.clone(), im.clone());
            for _ in 0..quarter_turns % 4 {
                (a, b) = (-b, a);
            }
            let entry = out
                .entry(layout.anchored(string))
                .or_insert_with(|| (Q::zero(), Q::zero()));
            entry.0 = &entry.0 + &(&a * &q(sign));
            entry.1 = &entry.1 + &(&b * &q(sign));
        }
    }
    if out.values().any(|(_, im)| !im.is_zero()) {
        return Err("the projected spin operator is not Hermitian".into());
    }
    Ok(out
        .into_iter()
        .filter(|(_, (re, _))| !re.is_zero())
        .map(|(string, (re, _))| (string, re))
        .collect())
}

const EPSILON: [([u8; 3], i64); 6] = [
    ([1, 2, 3], 1),
    ([2, 3, 1], 1),
    ([3, 1, 2], 1),
    ([1, 3, 2], -1),
    ([3, 2, 1], -1),
    ([2, 1, 3], -1),
];

/// Check that `operator` is a combination of `1`, `S_i·S_j`, `S_i·(S_j×S_k)` and
/// `(S_i·S_j)(S_k·S_l)`: the coefficients read off `σˣσˣ`, `σˣσʸσᶻ` and `σˣσˣσʸσʸ`
/// reproduce every Pauli string of it, with nothing left over.
fn check_rotation_invariant(operator: &SpinOperator, layout: &Layout) -> Result<(), String> {
    let mut rebuilt = SpinOperator::new();
    let mut add = |string: PauliString, c: &Q| {
        let entry = rebuilt
            .entry(layout.anchored(string))
            .or_insert_with(Q::zero);
        *entry = &*entry + c;
    };
    for (string, c) in operator {
        let kinds: Vec<u8> = string.iter().map(|(_, p)| *p).collect();
        match kinds[..] {
            [] => add(Vec::new(), c),
            [1, 1] => {
                for p in 1..=3 {
                    add(string.iter().map(|&(s, _)| (s, p)).collect(), c);
                }
            }
            [1, 2, 3] => {
                for (perm, sign) in EPSILON {
                    add(
                        string.iter().zip(perm).map(|(&(s, _), p)| (s, p)).collect(),
                        &(c * &q(sign)),
                    );
                }
            }
            _ if matches!(kinds.len(), 4 | 6)
                && kinds[0] == 1
                && kinds.iter().find(|&&a| a != 1) == Some(&2)
                && (1..=kinds.len() / 2)
                    .all(|axis| kinds.iter().filter(|&&a| usize::from(a) == axis).count() == 2) =>
            {
                for assignment in 0..3usize.pow((kinds.len() / 2) as u32) {
                    let axes = [
                        1 + assignment % 3,
                        1 + assignment / 3 % 3,
                        1 + assignment / 9,
                    ];
                    add(
                        string
                            .iter()
                            .map(|&(site, p)| (site, axes[usize::from(p) - 1] as u8))
                            .collect(),
                        c,
                    );
                }
            }
            _ => {}
        }
    }
    rebuilt.retain(|_, c| !c.is_zero());
    if &rebuilt == operator {
        return Ok(());
    }
    let left = operator
        .iter()
        .filter(|(string, c)| rebuilt.get(*string) != Some(c))
        .map(|(string, _)| string.len())
        .max()
        .unwrap_or(0);
    Err(format!(
        "the projected spin operator is not a combination of 1, S_i·S_j, S_i·(S_j×S_k) and products of up to three pair exchanges: a term on {left} site(s) is left over"
    ))
}

/// The coefficient of `S_a·S_b`, of `S_a·(S_b×S_c)` or of `(S_a·S_b)(S_c·S_d)` in an
/// operator that passed `check_rotation_invariant`.
fn coefficient(operator: &SpinOperator, layout: &Layout, sites: &[Site]) -> Q {
    let (kinds, weight): (&[u8], i64) = match sites.len() {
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
    order: u8,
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
    let model = hir
        .sw_models
        .iter()
        .find(|m| m.name == target)
        .ok_or_else(|| format!("`{target}` is not an SW expansion"))?;
    let planar = model.lattice.is_some_and(|l| l.dims.1 > 1);
    let per_site = if planar { 2 } else { 1 };
    if callee == "ring_exchange" && args.len() == 2 + 6 * per_site {
        count = 6;
    }
    if args.len() != 2 + count * per_site {
        return Err(format!(
            "{callee} expects (SW result, {}, order)",
            vec![if planar { "x, y" } else { "site" }; count].join(", ")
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
    let coordinates = args[1..args.len() - 1]
        .iter()
        .map(|id| integer(*id))
        .collect::<Result<Vec<_>, _>>()?;
    let order = integer(args[args.len() - 1])?;
    let spins = model.modes.is_empty() && !model.spins.is_empty();
    let host_sites = if spins {
        model.spins.len()
    } else {
        model.modes.len() / 2
    };
    if !model.bose_modes.is_empty() {
        return Err(format!("{callee} reads a model without boson modes"));
    }
    if spins {
        if model.spins.iter().any(|s| s.two_s != 1) {
            return Err(format!("{callee} reads spins 1/2"));
        }
    } else if !model.spins.is_empty()
        || model.spin.as_ref().is_none_or(|s| {
            s.doublets
                != (0..host_sites as u32)
                    .map(|i| (2 * i, 2 * i + 1))
                    .collect::<Vec<_>>()
        })
    {
        return Err(format!(
            "{callee} requires one declared spin doublet per site in site order, or a model of spins 1/2"
        ));
    }
    if model.lattice.is_some_and(|l| l.per_cell != 1) {
        return Err(format!(
            "{callee} on a lattice requires one site per unit cell"
        ));
    }
    let sites: Vec<Site> = match model.lattice {
        Some(_) if planar => coordinates
            .chunks(2)
            .map(|c| (c[0] as i32, c[1] as i32))
            .collect(),
        Some(_) => coordinates.iter().map(|&x| (x as i32, 0)).collect(),
        None => {
            if coordinates
                .iter()
                .any(|&i| i < 1 || i as usize > host_sites)
            {
                return Err(format!("{callee} sites lie between 1 and {host_sites}"));
            }
            coordinates.iter().map(|&i| (i as i32 - 1, 0)).collect()
        }
    };
    if (0..sites.len()).any(|i| sites[..i].contains(&sites[i])) {
        return Err(format!("{callee} requires distinct sites"));
    }
    if model.perturbations.len() != 1 || order < 0 || order > i64::from(model.order) {
        return Err(format!(
            "{callee} requires an expansion in a single parameter computed through the requested order"
        ));
    }
    Ok(Request {
        target: target.into(),
        sites,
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

fn validate_single_param_fermi_cluster(
    hir: &HirModule,
    expansion: &str,
    order: i64,
    callee: &str,
) -> Result<(), String> {
    let model = hir
        .sw_models
        .iter()
        .find(|m| m.name == expansion)
        .ok_or_else(|| format!("{callee} requires a Schrieffer–Wolff expansion `{expansion}`"))?;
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
    let has_spin_doublets = model
        .spin
        .as_ref()
        .is_some_and(|s| s.doublets == expected_doublets);
    let has_two_per_site_geometry = model.geometry.sites as usize == n_sites
        && model.geometry.fermion_site.len() == model.modes.len()
        && (0..n_sites).all(|s| {
            model.geometry.fermion_site[2 * s] == s as u32
                && model.geometry.fermion_site[2 * s + 1] == s as u32
        });
    if !has_spin_doublets && !has_two_per_site_geometry {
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

/// Apply a normal-ordered `FermiTerm` to Fock bitmask `state`.
fn apply_fermi_term_bits(term: &FermiTerm, mut state: u64) -> Option<(u64, bool)> {
    let mut negative = false;
    for &m in term.annihilate.iter().rev() {
        if (state >> m) & 1 == 0 {
            return None;
        }
        negative ^= (state & ((1u64 << m) - 1)).count_ones() & 1 == 1;
        state &= !(1u64 << m);
    }
    for &m in term.create.iter().rev() {
        if (state >> m) & 1 == 1 {
            return None;
        }
        negative ^= (state & ((1u64 << m) - 1)).count_ones() & 1 == 1;
        state |= 1u64 << m;
    }
    Some((state, negative))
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
            if let Some((bra, neg)) = apply_fermi_term_bits(term, ket)
                && let Some(&row) = index_of.get(&bra)
            {
                if !term.im.is_zero() {
                    return Err("P₀ matrix has non-zero imaginary entry".into());
                }
                let val = if neg {
                    -term.re.clone()
                } else {
                    term.re.clone()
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
            if let Some((bra, neg)) = apply_fermi_term_bits(term, state as u64) {
                if bra != state as u64 {
                    return Err(
                        "sw_ground_energy / sw_expectation requires H₀ diagonal in the Fock basis"
                            .into(),
                    );
                }
                if !term.im.is_zero() {
                    return Err("H₀ has non-zero imaginary diagonal entry".into());
                }
                let val = if neg {
                    -term.re.clone()
                } else {
                    term.re.clone()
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
            Expr::Call { callee, args } if callee == "sw_expectation" => {
                request_expectation(hir, args).err().map(diagnostic)
            }
            Expr::Call { callee, args } if callee == "sw_ground_energy" => {
                request_ground_energy(hir, args).err().map(diagnostic)
            }
            Expr::Call { callee, args } if weyl_hir::is_spin_coefficient(callee) => {
                request(hir, callee, args).err().map(diagnostic)
            }
            _ => None,
        })
        .collect()
}

struct Evaluator<'a> {
    cx: &'a PassCx,
    cache: BTreeMap<(String, u8), SpinOperator>,
}

impl Evaluator<'_> {
    fn eval(&mut self, id: ExprId, depth: usize) -> Result<Q, String> {
        if depth > 96 {
            return Err("cyclic or deeply nested coefficient definition".into());
        }
        let hir = &self.cx.hir;
        let expr = hir.exprs[id].clone();
        let d = depth + 1;
        match expr {
            Expr::Number(n) => Ok(q(n)),
            Expr::Ref { name, .. } | Expr::ScalarRef(name) => {
                let next = hir
                    .define_body(&name)
                    .ok_or_else(|| format!("no exact scalar definition for `{name}`"))?;
                self.eval(next, d)
            }
            Expr::Neg(a) => Ok(-self.eval(a, d)?),
            Expr::Add(a, b) => Ok(self.eval(a, d)? + self.eval(b, d)?),
            Expr::Sub(a, b) => Ok(self.eval(a, d)? - self.eval(b, d)?),
            Expr::Mul(a, b) => Ok(self.eval(a, d)? * self.eval(b, d)?),
            Expr::Div(a, b) => {
                let den = self.eval(b, d)?;
                if den.is_zero() {
                    return Err("division by zero in coefficient expression".into());
                }
                Ok(self.eval(a, d)? / den)
            }
            Expr::Pow { base, exp } => {
                if !(0..=32).contains(&exp) {
                    return Err("coefficient powers must be between 0 and 32".into());
                }
                let value = self.eval(base, d)?;
                Ok((0..exp).fold(q(1), |x, _| x * value.clone()))
            }
            Expr::Scale(s, a) => {
                let scale = match s {
                    ScalarExpr::Int(n) => q(n),
                    ScalarExpr::Expr(e) => self.eval(e, d)?,
                    ScalarExpr::Var(n) => {
                        self.eval(hir.define_body(&n).ok_or("undefined scalar")?, d)?
                    }
                    _ => return Err("unsupported scalar in exchange coefficient".into()),
                };
                Ok(scale * self.eval(a, d)?)
            }
            Expr::Call { callee, args } if callee == "sw_expectation" => {
                let req = request_expectation(hir, &args)?;
                let eff = self
                    .cx
                    .effective
                    .iter()
                    .find(|e| e.name == req.expansion)
                    .ok_or("SW result has not been computed")?;
                if u32::from(req.order) > eff.order {
                    return Err("executed SW order is below the requested expectation order".into());
                }
                let dressed_series = eff.dressed.get(req.observable.as_str()).ok_or_else(|| {
                    format!(
                        "dressed observable `{}` (from `{}`) was not computed for `{}`",
                        req.obs_def, req.observable, req.expansion
                    )
                })?;
                let model = hir
                    .sw_models
                    .iter()
                    .find(|m| m.name == req.expansion)
                    .ok_or("SW model not found in HIR")?;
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
                Ok(series[usize::from(req.order)].clone())
            }
            Expr::Call { callee, args } if callee == "sw_ground_energy" => {
                let req = request_ground_energy(hir, &args)?;
                let eff = self
                    .cx
                    .effective
                    .iter()
                    .find(|e| e.name == req.expansion)
                    .ok_or("SW result has not been computed")?;
                if u32::from(req.order) > eff.order {
                    return Err("executed SW order is below the requested energy order".into());
                }
                let model = hir
                    .sw_models
                    .iter()
                    .find(|m| m.name == req.expansion)
                    .ok_or("SW model not found in HIR")?;
                let max_order = usize::from(req.order).max(eff.order as usize);
                let (energies, _states, _k0) = p0_ground_state_series(&model.h0, eff, max_order)?;
                Ok(energies[usize::from(req.order)].clone())
            }
            Expr::Call { callee, args } if weyl_hir::is_spin_coefficient(&callee) => {
                let Request {
                    target,
                    sites,
                    order,
                } = request(hir, &callee, &args)?;
                let key = (target.clone(), order);
                let eff = self
                    .cx
                    .effective
                    .iter()
                    .find(|e| e.name == target)
                    .ok_or("SW result has not been computed")?;
                if u32::from(order) > eff.order {
                    return Err("executed SW order is below the requested coefficient order".into());
                }
                let layout = Layout::of(eff);
                if !self.cache.contains_key(&key) {
                    let terms = eff
                        .terms
                        .iter()
                        .find(|(e, _)| e == &[order])
                        .map_or(&[][..], |(_, t)| t.as_slice());
                    let operator = project(terms, &layout)?;
                    check_rotation_invariant(&operator, &layout)?;
                    self.cache.insert(key.clone(), operator);
                }
                Ok(coefficient(&self.cache[&key], &layout, &sites))
            }
            _ => Err("unsupported exact coefficient expression".into()),
        }
    }
}

#[derive(Default, Serialize, Deserialize, JsonSchema)]
pub struct Params {}
#[derive(Default)]
pub struct SpinExchangePass;

impl Pass for SpinExchangePass {
    const NAME: &'static str = "sw.observables";
    type Params = Params;
    fn run(&self, node: &mut PassNode, cx: &mut PassCx, _: &Params) -> PassOutcome {
        let start = std::time::Instant::now();
        let result = (|| -> Result<_, Diagnostic> {
            let mut eval = Evaluator {
                cx,
                cache: BTreeMap::new(),
            };
            let mut values = BTreeMap::new();
            let mut claims = 0;
            for (_, item) in cx.hir.items.iter() {
                match item {
                    Item::Define(def) if cx.hir.depends_on_spin_coefficient(def.body) => {
                        values.insert(
                            def.name.to_string(),
                            eval.eval(def.body, 0).map_err(diagnostic)?,
                        );
                    }
                    Item::Claim(claim) => {
                        for clause in &claim.clauses {
                            if let ClaimKind::Equation {
                                approx,
                                exprs: Some((lhs, rhs)),
                                ..
                            } = clause
                                && (cx.hir.depends_on_spin_coefficient(*lhs)
                                    || cx.hir.depends_on_spin_coefficient(*rhs))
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
                                if left != right {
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
            Ok((values, claims))
        })();
        match result {
            Ok((values, claims)) => {
                cx.observables.extend(values);
                if claims > 0 {
                    cx.verdicts.push((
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
            re: q(re),
            im: Q::zero(),
            create: create.to_vec(),
            annihilate: annihilate.to_vec(),
            bose: Vec::new(),
            spin: Vec::new(),
        }
    }

    fn cluster(sites: i32) -> Layout {
        Layout {
            modes: (0..2 * sites).map(|m| ((m / 2, 0), m % 2 == 1)).collect(),
            spins: (0..sites).map(|i| (i, 0)).collect(),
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
            (vec![((0, 0), 1), ((1, 0), 1)], half.clone()),
            (vec![((0, 0), 2), ((1, 0), 2)], half),
        ]
        .into();
        assert_eq!(operator, expected);
        // Without σᶻσᶻ it is not a multiple of S₁·S₂.
        assert!(check_rotation_invariant(&operator, &layout).is_err());

        // −Σ_{σσ'} c†_{1σ} c_{1σ'} c†_{2σ'} c_{2σ} = −(1 + σ₁·σ₂)/2 = −2 S₁·S₂ − 1/2.
        let exchange = [
            term(1, &[0, 3], &[1, 2]),
            term(1, &[1, 2], &[0, 3]),
            term(1, &[0, 2], &[0, 2]),
            term(1, &[1, 3], &[1, 3]),
        ];
        let operator = project(&exchange, &layout).unwrap();
        check_rotation_invariant(&operator, &layout).unwrap();
        assert_eq!(coefficient(&operator, &layout, &[(0, 0), (1, 0)]), q(-2));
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
        check_rotation_invariant(&operator, &layout).unwrap();
        assert_eq!(coefficient(&operator, &layout, &[(0, 0), (1, 0)]), q(2));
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
                            .map(|(i, p)| ((i as i32, 0), p))
                            .collect();
                        let entry = op.entry(word).or_insert_with(Q::zero);
                        *entry = &*entry + &q(weight);
                    }
                }
            }
        }
        check_rotation_invariant(&op, &layout).unwrap();
        let sites = |v: [i32; 6]| v.map(|x| (x, 0));
        assert_eq!(
            coefficient(&op, &layout, &sites([0, 3, 1, 4, 2, 5])),
            q(128)
        );
        assert_eq!(
            coefficient(&op, &layout, &sites([0, 1, 2, 3, 4, 5])),
            q(-64)
        );
        op.pop_first();
        assert!(check_rotation_invariant(&op, &layout).is_err());
    }

    #[test]
    fn a_per_cell_operator_is_read_up_to_translation() {
        let layout = Layout {
            modes: vec![
                ((0, 0), false),
                ((0, 0), true),
                ((0, 1), false),
                ((0, 1), true),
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
        check_rotation_invariant(&operator, &layout).unwrap();
        assert_eq!(coefficient(&operator, &layout, &[(3, 5), (3, 4)]), q(-2));
        assert_eq!(
            coefficient(&operator, &layout, &[(3, 5), (4, 5)]),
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
