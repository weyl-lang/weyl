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

pub fn check(hir: &HirModule) -> Vec<Diagnostic> {
    hir.exprs
        .iter()
        .filter_map(|(_, e)| match e {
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
}
