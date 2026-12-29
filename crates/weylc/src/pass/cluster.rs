use super::*;

/// How `cluster.eval` cuts up the one-particle block (see [`weyl_series::cluster::Shard`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ShardParam {
    /// One search per order that counts the linked sequences directly.
    #[default]
    Linked,
    /// One shard per cluster length, subtracted by the term-stream kernel.
    ByClusterLength,
}

impl From<ShardParam> for weyl_series::cluster::Shard {
    fn from(s: ShardParam) -> Self {
        match s {
            ShardParam::Linked => Self::Linked,
            ShardParam::ByClusterLength => Self::ByClusterLength,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ClusterEvalParams {
    /// Highest order to evaluate; defaults to the order below the expansion's truncation.
    #[serde(default)]
    pub order: Option<u32>,
    #[serde(default)]
    pub order_limit: Option<u32>,
    /// Number of reconstruction primes every order uses at least. The a-priori bound of
    /// each order may require more and is never undercut; fewer than 4 is raised to 4.
    #[serde(default = "default_primes")]
    pub primes: usize,
    /// How the one-particle block is sharded. Does not change a coefficient.
    #[serde(default)]
    pub shard: ShardParam,
    /// Memory this node may use, in GiB; at most the session's. The state search fails
    /// rather than exceed it, and the term-stream kernel spills.
    #[serde(default)]
    pub mem_gb: Option<u32>,
    /// Worker threads; default: all cores. Does not change a coefficient.
    #[serde(default)]
    pub threads: Option<usize>,
    /// Wall-clock limit in milliseconds; defaults to the session budget. When it passes,
    /// the series stops at the last complete order and the error tag says so.
    #[serde(default)]
    pub deadline_ms: Option<u64>,
    /// Highest total order of the multi-parameter expansion (`to total order N in (…)
    /// otherwise`); defaults to the program's, and `0` skips that expansion.
    #[serde(default)]
    pub alt_order: Option<u32>,
    /// Values at which the positive-integer parameters are fixed, one run each, for the
    /// multi-parameter expansion, whose coefficients depend on them. `"∞"` is the exact
    /// limit: every coefficient is reconstructed as a rational function of the parameter
    /// from runs at large enough values, certified at further ones, and taken to infinity.
    #[serde(default = "default_integer_values")]
    pub integer_values: Vec<IntegerPoint>,
}

pub(super) fn default_primes() -> usize {
    4
}

pub(super) fn default_integer_values() -> Vec<IntegerPoint> {
    vec![IntegerPoint::Value(1), IntegerPoint::Value(2)]
}

/// The highest complete total order of a total-degree truncation in several variables.
pub(super) fn total_order(trunc: &Trunc) -> Option<(Vec<SmolStr>, u32)> {
    let vars = trunc.vars.vars.clone();
    (vars.len() >= 2).then_some((vars, trunc.total_order()?.checked_sub(1)?))
}

/// Directory for persisted pCUT coefficient tables: `$WEYL_CACHE_DIR`, else
/// `$XDG_CACHE_HOME/weyl`, else `~/.cache/weyl`. Set `WEYL_PCUT_NO_CACHE=1`
/// to keep coefficient tables and the cluster merge in memory.
pub fn coefficient_cache_dir() -> Option<std::path::PathBuf> {
    use std::path::PathBuf;
    if std::env::var_os("WEYL_PCUT_NO_CACHE").is_some_and(|v| v == "1") {
        return None;
    }
    let nonempty = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty());
    nonempty("WEYL_CACHE_DIR")
        .map(PathBuf::from)
        .or_else(|| nonempty("XDG_CACHE_HOME").map(|d| PathBuf::from(d).join("weyl")))
        .or_else(|| nonempty("HOME").map(|h| PathBuf::from(h).join(".cache").join("weyl")))
}

pub(super) fn expansion_roles(hir: &HirModule, name: &str) -> Option<ParamRoles> {
    let (vars, zeroed, fixed) = hir.items.iter().find_map(|(_, item)| match item {
        Item::Expand(e) if e.name == name && e.method == weyl_hir::hir::ExpansionMethod::Pcut => {
            e.primary_trunc.total_order().map(|_| {
                let mut zeroed = e.zeroed.clone();
                zeroed.extend(e.point.iter().map(|(v, _)| v.clone()));
                (
                    e.primary_trunc.vars.vars.clone(),
                    zeroed,
                    (!e.integers.is_empty()).then(|| e.integers.clone()),
                )
            })
        }
        _ => None,
    })?;
    let mut integers: Vec<SmolStr> = Vec::new();
    for (_, item) in hir.items.iter() {
        let Item::Given(g) = item else { continue };
        if matches!(g.identity, GivenIdentity::PositiveInteger) {
            integers.extend(g.names.iter().cloned());
        }
    }
    Some(ParamRoles {
        zeroed,
        vars,
        integers,
        fixed,
    })
}

/// One series of one run of the multi-parameter expansion, before it is named in the
/// session: its coefficients at a fixed integer value, complete through `reached`.
#[derive(Clone)]
struct SampledSeries {
    name: String,
    kind: SeriesKind,
    terms: BTreeMap<Vec<u32>, Rational>,
    reached: u32,
}

/// Emit all directed matrix entries and each rational point series.
/// Preserve compact scalar and common-diagonal names for existing reports.
fn dispersion_series(
    hops: &weyl_series::cluster::HoppingSeries,
    name: &str,
    points: &[weyl_hir::query::DispersionPoint],
    suffix: &str,
    diagnostics: &mut Vec<String>,
) -> Vec<SampledSeries> {
    let mut out = Vec::new();
    if let Some(matrix) = &hops.matrix {
        let dim = matrix.len();
        for (a, row) in matrix.iter().enumerate() {
            for (b, entry) in row.iter().enumerate() {
                for (imaginary, component, block) in
                    [(false, "", &entry.real), (true, ".im", &entry.imaginary)]
                {
                    for (&delta, terms) in block {
                        out.push(SampledSeries {
                            name: format!(
                                "{name}.t[{a},{b};{}]{component}{suffix}",
                                shift_index(delta, true)
                            ),
                            kind: SeriesKind::MatrixHopping {
                                dispersion: name.into(),
                                delta,
                                basis: [a, b],
                                dim,
                                imaginary,
                            },
                            terms: terms.clone(),
                            reached: hops.reached,
                        });
                    }
                }
            }
        }
        for pt in points.iter().filter(|pt| pt.function == name) {
            let pi = pt.momentum == weyl_hir::query::Momentum::Pi;
            if hops.vars.len() != 1 {
                diagnostics.push(format!("{}{}: multivariate eigenvalues require a coupling ray; evaluate the {dim}×{dim} Bloch matrix",pt.name,suffix));
                continue;
            }
            let branches = match hops.branches(pi) {
                Ok(v) => v,
                Err(e) => {
                    diagnostics.push(format!("{}{}: {e}", pt.name, suffix));
                    continue;
                }
            };
            for (i, band) in branches.into_iter().enumerate() {
                let branch = if i == 0 {
                    String::new()
                } else if i + 1 == dim {
                    ".upper".into()
                } else {
                    format!(".band{i}")
                };
                let label = format!("{}{branch}{suffix}", pt.name);
                match band {
                    Err(e) => diagnostics
                        .push(format!("{label}: {e}; evaluate {name}_band{i} numerically")),
                    Ok(v) => out.push(SampledSeries {
                        name: label,
                        kind: SeriesKind::DispersionPoint {
                            dispersion: format!("{name}{branch}"),
                            momentum: if pi { "π".into() } else { "0".into() },
                        },
                        terms: v
                            .into_iter()
                            .enumerate()
                            .filter(|(_, c)| !c.is_zero())
                            .map(|(i, c)| (vec![i as u32], c))
                            .collect(),
                        reached: hops.reached,
                    }),
                }
            }
        }
        return out;
    }
    let planar = hops.off_diagonal.is_some() || hops.terms.keys().any(|d| d[1] != 0);
    for (&delta, terms) in hops.terms.iter().filter(|(d, _)| forward(d)) {
        out.push(SampledSeries {
            name: format!("{name}.t[{}]{suffix}", shift_index(delta, planar)),
            kind: SeriesKind::Hopping {
                dispersion: name.to_string(),
                delta: delta[0],
                row: delta[1],
                imaginary: false,
            },
            terms: terms.clone(),
            reached: hops.reached,
        });
    }
    if let Some(block) = &hops.off_diagonal {
        for (&delta, terms) in block {
            out.push(SampledSeries {
                name: format!("{name}.t01[{}]{suffix}", shift_index(delta, true)),
                kind: SeriesKind::InterbandHopping {
                    dispersion: name.to_string(),
                    delta,
                },
                terms: terms.clone(),
                reached: hops.reached,
            });
        }
    }
    for pt in points.iter().filter(|pt| pt.function == name) {
        let pi = pt.momentum == weyl_hir::query::Momentum::Pi;
        for upper in [false, true]
            .into_iter()
            .take(if hops.off_diagonal.is_some() { 2 } else { 1 })
        {
            let branch = if upper { ".upper" } else { "" };
            out.push(SampledSeries {
                name: format!("{}{branch}{suffix}", pt.name),
                kind: SeriesKind::DispersionPoint {
                    dispersion: format!("{name}{branch}"),
                    momentum: if pi { "π".into() } else { "0".into() },
                },
                terms: hops.band_terms(pi, upper),
                reached: hops.reached,
            });
        }
    }
    out
}

/// Runs beyond the minimum that every reconstructed coefficient is checked at.
const LIMIT_CHECKS: u32 = 2;

/// The integer values the `param → ∞` limit is read off, and the bounds that make the
/// reconstruction exact: `samples_needed` values past the last resonance `J*`, then
/// [`LIMIT_CHECKS`] more.
fn limit_samples(
    sir: &weyl_hir::SirModel,
    lattice: &weyl_hir::lattice::Lattice,
    roles: &ParamRoles,
    param: &SmolStr,
    alt_order: u32,
) -> Result<(Vec<i64>, weyl_series::jlimit::FamilyBounds), String> {
    let family = weyl_series::cluster::integer_family(sir, lattice, roles, param)
        .map_err(|e| e.to_string())?;
    let bounds =
        weyl_series::jlimit::family_bounds(&family.delta_q, &family.term_energies, alt_order)
            .map_err(|e| e.to_string())?;
    let first = bounds.j_star.max(0) + 1;
    let n = i64::from(bounds.samples_needed() + LIMIT_CHECKS);
    Ok(((first..first + n).collect(), bounds))
}

/// Each series of the runs `sampled` (one per integer value, in the same order) at the
/// parameter's `∞`: every coefficient of total order `k` is the rational function
/// `P(J)/D_k(J)` with `deg P ≤ num_deg` interpolated through the first `num_deg + 1` runs
/// and checked at every other one, then taken to infinity. A series whose coefficients do
/// not all converge, or whose reconstruction fails a check, is dropped with the reason.
fn limit_series(
    bounds: &weyl_series::jlimit::FamilyBounds,
    sampled: &[(i64, Vec<SampledSeries>)],
) -> (Vec<SampledSeries>, Vec<String>) {
    use weyl_num::interp::{Limit, interpolate_with_denominator};
    let mut out = Vec::new();
    let mut dropped = Vec::new();
    // Series are joined by name over every run: a hopping table lists only the
    // displacements with surviving terms, so one cancellation at one sampled value would
    // shift every later position, and a hopping may first appear in a later run.
    let mut heads: Vec<&SampledSeries> = Vec::new();
    for s in sampled.iter().flat_map(|(_, run)| run) {
        if !heads.iter().any(|h| h.name == s.name) {
            heads.push(s);
        }
    }
    let dispersion_of = |kind: &SeriesKind| match kind {
        SeriesKind::Hopping { dispersion, .. }
        | SeriesKind::InterbandHopping { dispersion, .. }
        | SeriesKind::MatrixHopping { dispersion, .. }
        | SeriesKind::DispersionPoint { dispersion, .. } => Some(dispersion.clone()),
        SeriesKind::VacuumDensity { .. }
        | SeriesKind::EndpointEnergy { .. }
        | SeriesKind::Weight { .. }
        | SeriesKind::StaticStructureFactor { .. }
        | SeriesKind::Combination { .. }
        | SeriesKind::WeightPoint { .. } => None,
    };
    'series: for head in heads {
        let mut runs: Vec<(i64, std::borrow::Cow<'_, SampledSeries>)> = Vec::new();
        for (j, run) in sampled {
            if let Some(s) = run.iter().find(|s| s.name == head.name) {
                runs.push((*j, std::borrow::Cow::Borrowed(s)));
                continue;
            }
            // A hopping absent from a run whose one-particle block was computed vanished
            // there through the order that block reached; anything else was not computed.
            let sibling = matches!(
                head.kind,
                SeriesKind::Hopping { .. }
                    | SeriesKind::InterbandHopping { .. }
                    | SeriesKind::MatrixHopping { .. }
            )
            .then(|| {
                run.iter()
                    .find(|s| dispersion_of(&s.kind) == dispersion_of(&head.kind))
            })
            .flatten();
            let Some(sibling) = sibling else {
                dropped.push(format!("`{}` is not computed at every run", head.name));
                continue 'series;
            };
            runs.push((
                *j,
                std::borrow::Cow::Owned(SampledSeries {
                    name: head.name.clone(),
                    kind: head.kind.clone(),
                    terms: BTreeMap::new(),
                    reached: sibling.reached,
                }),
            ));
        }
        let reached = runs.iter().map(|(_, s)| s.reached).min().unwrap_or(0);
        let monomials: BTreeSet<&Vec<u32>> = runs
            .iter()
            .flat_map(|(_, s)| s.terms.keys())
            .filter(|m| m.iter().sum::<u32>() <= reached)
            .collect();
        let mut terms = BTreeMap::new();
        for m in monomials {
            let k: u32 = m.iter().sum();
            let Some(ob) = bounds.orders.iter().find(|o| o.order == k) else {
                dropped.push(format!("`{}`: no bound at order {k}", head.name));
                continue 'series;
            };
            let points: Vec<(Rational, Rational)> = runs
                .iter()
                .map(|(j, s)| {
                    (
                        Rational::from_i64(*j),
                        s.terms.get(m).cloned().unwrap_or_else(Rational::zero),
                    )
                })
                .collect();
            let f = match interpolate_with_denominator(&points, &ob.den_poly(), ob.num_deg) {
                Ok(f) => f,
                Err(e) => {
                    dropped.push(format!(
                        "`{}`: the coefficient of {m:?} is not P/D_{k} with deg P ≤ {}: {e}",
                        head.name, ob.num_deg
                    ));
                    continue 'series;
                }
            };
            match f.limit_at_infinity() {
                Limit::Finite(v) => {
                    if !v.is_zero() {
                        terms.insert(m.clone(), v);
                    }
                }
                Limit::Infinite { .. } => {
                    dropped.push(format!(
                        "`{}` has no limit: its coefficient of {m:?} is {f}, unbounded",
                        head.name
                    ));
                    continue 'series;
                }
            }
        }
        out.push(SampledSeries {
            name: head.name.clone(),
            kind: head.kind.clone(),
            terms,
            reached,
        });
    }
    (out, dropped)
}

pub(super) fn pcut_failure(node: &mut PassNode, code: DiagCode, msg: String) -> PassOutcome {
    node.state = NodeState::Failed;
    PassOutcome::Failed(Diagnostic::error(code, msg))
}

/// Evaluate `poly` at integer values of its parameters.
pub(super) fn eval_poly_at(poly: &ParamPoly, values: &BTreeMap<SmolStr, i64>) -> Option<Rational> {
    let mut acc = Rational::zero();
    for (mono, c) in &poly.terms {
        let mut term = c.clone();
        for (v, &e) in mono {
            let n = Rational::from_i64(*values.get(v)?);
            for _ in 0..e {
                term = &term * &n;
            }
        }
        acc = acc + term;
    }
    Some(acc)
}

/// The unit cells of the instantiated lattice, and the values its symbolic extents take
/// there. A lattice periodic in both directions has `cells × rows` unit cells; a strip is
/// counted per cell along it.
pub(super) fn instantiated_extents(
    lattice: &weyl_hir::Lattice,
    strip: weyl_series::cluster::StripSize,
) -> (i64, BTreeMap<SmolStr, i64>) {
    let periodic = lattice.topology != weyl_hir::lattice::Topology::Cylinder;
    let rows = i64::from(strip.wc) + i64::from(periodic);
    let mut at = BTreeMap::new();
    if let Some(Extent::Symbol(along)) = &lattice.circumference {
        at.insert(along.clone(), i64::from(strip.lc));
    }
    if let Some(Extent::Symbol(across)) = &lattice.height {
        at.insert(across.clone(), rows);
    }
    let cells = i64::from(strip.lc) * if periodic { rows } else { 1 };
    (cells, at)
}

/// Split a symbolic open-chain vacuum density offset `offset(L) = a·L + b` into its
/// extensive per-cell part `a` (which shifts `e₀[0]`) and its constant boundary part `b`
/// (which shifts `e₀.end[0]`).
fn symbolic_open_offsets(
    density: &weyl_hir::query::VacuumDensity,
    series: &VacuumSeries,
    lattice: &weyl_hir::Lattice,
) -> Result<(Rational, Rational, Rational, Rational), String> {
    let Some(Extent::Symbol(length_var)) = &lattice.circumference else {
        return Err("expected symbolic length on open chain".into());
    };
    if density.per.as_slice() != [length_var.clone()] {
        return Err(format!(
            "`{}` divides by `{}`, which is not the length `{length_var}` of the open chain",
            density.name,
            density.per.join(" ")
        ));
    }
    let mut bulk_val = None;
    let mut end_val = None;
    let mut bulk_shift = None;
    let mut end_shift = None;
    for (assignment, _) in &series.e_ref {
        let mut by_deg: BTreeMap<u32, Rational> = BTreeMap::new();
        for (mono, c) in &density.offset.terms {
            let mut deg = 0u32;
            let mut coeff = c.clone();
            for (v, &e) in mono {
                if v == length_var {
                    deg += e;
                } else {
                    let val = assignment.get(v).ok_or_else(|| {
                        format!(
                            "the offset of `{}` depends on parameters other than lattice extents and fixed integers",
                            density.name
                        )
                    })?;
                    let n = Rational::from_i64(*val);
                    for _ in 0..e {
                        coeff = &coeff * &n;
                    }
                }
            }
            let entry = by_deg.entry(deg).or_insert_with(Rational::zero);
            *entry = &*entry + &coeff;
        }
        if by_deg.iter().any(|(&deg, c)| deg >= 2 && !c.is_zero()) {
            return Err(format!(
                "the offset of `{}` is not linear in the open-chain length `{length_var}`",
                density.name
            ));
        }
        let o0 = by_deg.remove(&0).unwrap_or_else(Rational::zero);
        let slope = by_deg.remove(&1).unwrap_or_else(Rational::zero);
        let bulk0 = &series
            .per_cell
            .first()
            .cloned()
            .unwrap_or_else(Rational::zero)
            - &slope;
        let end0 = &series
            .endpoint
            .as_ref()
            .and_then(|e| e.first().cloned())
            .or_else(|| {
                series
                    .endpoint_terms
                    .get(&vec![
                        0;
                        series.endpoint_terms.keys().next().map_or(0, Vec::len)
                    ])
                    .cloned()
            })
            .unwrap_or_else(Rational::zero)
            - &o0;
        if let Some(prev) = &bulk_val
            && prev != &bulk0
        {
            return Err(format!(
                "the order-0 bulk value of `{}` changes from {prev} to {bulk0} at {assignment:?}",
                density.name
            ));
        }
        if let Some(prev) = &end_val
            && prev != &end0
        {
            return Err(format!(
                "the order-0 endpoint value of `{}` changes from {prev} to {end0} at {assignment:?}",
                density.name
            ));
        }
        bulk_val = Some(bulk0);
        end_val = Some(end0);
        bulk_shift = Some(-slope);
        end_shift = Some(-o0);
    }
    match (bulk_val, end_val, bulk_shift, end_shift) {
        (Some(b), Some(e), Some(bs), Some(es)) => Ok((b, e, bs, es)),
        _ => Err(format!("missing vacuum reference for {}", density.name)),
    }
}

pub(super) fn density_constant(
    density: &weyl_hir::query::VacuumDensity,
    series: &VacuumSeries,
    lattice: &weyl_hir::Lattice,
) -> Result<Rational, String> {
    let (cells, extents) = instantiated_extents(lattice, series.strip);
    let length = SmolStr::new(cells.to_string());
    let mut expected: Vec<&SmolStr> = match (&lattice.circumference, &lattice.height) {
        (Some(Extent::Symbol(along)), Some(Extent::Symbol(across)))
            if lattice.topology != weyl_hir::lattice::Topology::Cylinder =>
        {
            vec![along, across]
        }
        (Some(Extent::Symbol(along)), _) => vec![along],
        (Some(Extent::Fixed(_)), _) if lattice.open_chain() => vec![&length],
        _ => Vec::new(),
    };
    expected.sort();
    if expected.is_empty() || expected != density.per.iter().collect::<Vec<_>>() {
        return Err(format!(
            "`{}` divides by `{}`, which is not the number of unit cells of the lattice",
            density.name,
            density.per.join(" ")
        ));
    }
    let mut result = None;
    for (assignment, energy) in &series.e_ref {
        let mut at = assignment.clone();
        at.extend(extents.clone());
        let offset = eval_poly_at(&density.offset, &at).ok_or_else(|| format!("the offset of `{}` depends on parameters other than lattice extents and fixed integers", density.name))?;
        let value = (Rational::from_i64(*energy) - offset) / Rational::from_i64(cells);
        if let Some(previous) = &result
            && previous != &value
        {
            return Err(format!(
                "the order-0 value of `{}` changes from {previous} to {value} at {assignment:?}",
                density.name
            ));
        }
        result = Some(value);
    }
    result.ok_or_else(|| format!("missing vacuum reference for {}", density.name))
}

/// Slicing changes the remainder of every coefficient but keeps the input uncertainty.
pub(super) fn slice_errors(
    var: &str,
    at: &[(String, Rational)],
    first: u32,
    input: &EpiKind,
) -> (Err, Vec<Err>) {
    let names: Vec<_> = at
        .iter()
        .filter(|(_, v)| !v.is_zero())
        .map(|(n, _)| n.as_str())
        .collect();
    let sliced = |keep, degree| {
        let mut err = Err::sliced_total(keep, &names, degree);
        err.epi = err.epi.join(input);
        err
    };
    let errors = (0..first).map(|i| sliced(None, first - i)).collect();
    (sliced(Some(var), first), errors)
}

#[derive(Default)]
pub struct ClusterEvalPass;

impl Pass for ClusterEvalPass {
    const NAME: &'static str = "cluster.eval";
    type Params = ClusterEvalParams;

    fn run(&self, node: &mut PassNode, cx: &mut PassCx, p: &Self::Params) -> PassOutcome {
        let t0 = Instant::now();
        let Some(exp) = cx.hir.items.iter().find_map(|(_, item)| match item {
            Item::Expand(e) if e.name == node.label => Some(e.clone()),
            _ => None,
        }) else {
            return pcut_failure(
                node,
                DiagCode::E0412,
                format!("no `expand {} ≔ …` declaration to evaluate", node.label),
            );
        };
        // A retry may extend a previous run. Inherit the operands' errors and
        // scoped assumptions, never the previous run's remainder or slice.
        let mut inherited = Err::exact();
        for id in [exp.target, exp.around] {
            if let Some(operand) = cx.hir.types.get_expr(id) {
                inherited.trunc = inherited.trunc.join(&operand.err.trunc);
                inherited.epi = inherited.epi.join(&operand.err.epi);
            }
        }
        for source in cx.hir.idealizations_of(&exp.name) {
            inherited.epi = inherited
                .epi
                .join(&EpiKind::from_source(source, EpiMethod::ConservativeBound));
        }
        let series_error = |trunc| Err {
            trunc: inherited.trunc.join(&trunc),
            epi: inherited.epi.clone(),
        };
        let primary = &exp.primary_trunc;
        let multi = primary.vars.len() > 1;
        let Some(trunc_order) = primary.total_order().and_then(|n| n.checked_sub(1)) else {
            return pcut_failure(
                node,
                DiagCode::E0412,
                format!(
                    "cluster evaluation needs a total-order truncation; `{}` is truncated at {}",
                    exp.name, exp.primary_trunc
                ),
            );
        };
        let var = primary.vars.vars[0].clone();
        let order = match p.order {
            Some(req) if req > trunc_order => {
                return pcut_failure(
                    node,
                    DiagCode::E0412,
                    format!(
                        "requested order {req} exceeds declared truncation order {trunc_order} of `{}`",
                        exp.name
                    ),
                );
            }
            Some(req) => req,
            None => trunc_order,
        };
        let order = order.min(p.order_limit.unwrap_or(u32::MAX));

        // Every other small parameter is set to zero; positive integers must drop out.
        let mut small: Vec<SmolStr> = Vec::new();
        let mut integers: Vec<SmolStr> = Vec::new();
        for (_, item) in cx.hir.items.iter() {
            let Item::Given(g) = item else { continue };
            match g.identity {
                GivenIdentity::SmallParameter(_) => small.extend(g.names.iter().cloned()),
                GivenIdentity::PositiveInteger => integers.extend(g.names.iter().cloned()),
                _ => {}
            }
        }
        let roles = ParamRoles {
            vars: primary.vars.vars.clone(),
            zeroed: small
                .iter()
                .filter(|n| !primary.vars.vars.contains(n))
                .cloned()
                .collect(),
            integers: integers.clone(),
            fixed: (!exp.integers.is_empty()).then(|| exp.integers.clone()),
        };

        let eval_sir = cx.expansion_models.get(&exp.name).unwrap_or(&cx.sir);

        let deadline = p
            .deadline_ms
            .and_then(|ms| t0.checked_add(std::time::Duration::from_millis(ms)))
            .into_iter()
            .chain(cx.deadline)
            .min();
        let mem_gb = p.mem_gb.unwrap_or(cx.budget.max_mem_gb);
        if mem_gb == 0 || mem_gb > cx.budget.max_mem_gb {
            return pcut_failure(
                node,
                DiagCode::E0412,
                format!(
                    "`cluster.eval` asks for {mem_gb} GB of memory; the session allows {}",
                    cx.budget.max_mem_gb
                ),
            );
        }
        let eval = EvalOpts {
            deadline,
            min_primes: p.primes,
            shard: p.shard.into(),
            mem_bytes: Some(u64::from(mem_gb) << 30),
            threads: p.threads.filter(|&t| t > 0),
            spill: coefficient_cache_dir().map(|d| d.join("spill")),
            unreduced: false,
        };
        // Work of every evaluation of this node, for the telemetry.
        let mut work = weyl_series::cluster::EvalStats::default();
        let mut densities: Vec<_> = weyl_hir::query::vacuum_densities(&cx.hir)
            .into_iter()
            .filter(|d| d.operator == exp.name)
            .map(|d| (d.name.to_string(), Some(d)))
            .collect();
        if densities.is_empty() {
            let parameters = roles.vars.join(", ");
            densities.push((
                format!("(E₀({parameters}) − E₀(0)) / L of {}", exp.name),
                None,
            ));
        }
        let mut hopping_reached = None;
        let mut band_diagnostics = Vec::new();
        let dispersions: Vec<_> = weyl_hir::query::dispersions(&cx.hir)
            .into_iter()
            .filter(|d| d.operator == exp.name)
            .collect();

        let dir = coefficient_cache_dir();
        let shifted = !exp.point.is_empty();
        let origin_requested = cx.hir.items.iter().any(|(_, item)| {
            matches!(item,
            Item::Compare(c) if c.target == exp.name
                && matches!(&c.reference, weyl_hir::Reference::FreeFermions { zero_couplings }
                    if exp.point.iter().all(|(n, _)| zero_couplings.contains(n))))
        });
        let mut reached = order;
        if !multi && (!shifted || origin_requested) {
            let start = cx.series.len();
            let fixed: BTreeMap<_, _> = exp
                .integers
                .iter()
                .map(|(n, v)| (n.to_string(), IntegerPoint::Value(*v)))
                .collect();
            // The selection rule is read off the instantiated strip.
            let prefix = match ClusterPrefix::for_slice(
                &mut cx.prefixes,
                &exp.name,
                eval_sir,
                &cx.hir.lattice,
                &roles,
            ) {
                Ok(prefix) => prefix,
                Err(e) => {
                    return pcut_failure(
                        node,
                        DiagCode::E0412,
                        format!("cluster evaluation of `{}` failed: {e}", exp.name),
                    );
                }
            };

            let (tables, cache) = cx.tables.get(&prefix.delta_q, order, dir.as_deref());

            let series = match vacuum_energy_series_extending(
                eval_sir,
                &cx.hir.lattice,
                &roles,
                order,
                tables,
                &eval,
                prefix.vacuum.take(),
            ) {
                Ok(s) => s,
                Err(e) => {
                    let code = match e {
                        ClusterError::Stabilizer(_) => DiagCode::E0413,
                        _ => DiagCode::E0412,
                    };
                    return pcut_failure(
                        node,
                        code,
                        format!("cluster evaluation of `{}` failed: {e}", exp.name),
                    );
                }
            };
            work.absorb(&series.stats);
            if let Some(k) = series.primes_per_order[1..]
                .iter()
                .position(|&n| n < p.primes)
            {
                return pcut_failure(
                    node,
                    DiagCode::E0412,
                    format!(
                        "order {} was reconstructed from {} primes, fewer than the required {}",
                        k + 1,
                        series.primes_per_order[k + 1],
                        p.primes
                    ),
                );
            }

            let err = series_error(Trunc::box_trunc(&[(var.as_str(), series.reached + 1)]));
            node.out_err = err.clone();
            if let Some(obj) = node.params.as_object_mut() {
                obj.insert(
                    "observables".to_string(),
                    serde_json::json!(densities.iter().map(|(name, _)| name).collect::<Vec<_>>()),
                );
                obj.insert(
                    "zeroed".to_string(),
                    serde_json::json!(roles.zeroed.iter().map(SmolStr::as_str).collect::<Vec<_>>()),
                );
                obj.insert(
                    "independent_of".to_string(),
                    serde_json::json!(
                        roles
                            .integers
                            .iter()
                            .map(SmolStr::as_str)
                            .collect::<Vec<_>>()
                    ),
                );
                obj.insert("requested_order".to_string(), serde_json::json!(order));
                obj.insert(
                    "reached_order".to_string(),
                    serde_json::json!(series.reached),
                );
                obj.insert(
                    "strip".to_string(),
                    serde_json::json!({
                        "cells": series.strip.lc,
                        "rows": series.strip.wc + 1,
                        "qubits": series.n_qubits,
                        "perturbation_ops": series.n_ops,
                    }),
                );
                obj.insert("epsilon_0".to_string(), serde_json::json!(series.epsilon_0));
                obj.insert(
                    "primes_per_order".to_string(),
                    serde_json::json!(series.primes_per_order),
                );
                obj.insert(
                    "denominators".to_string(),
                    serde_json::json!(series.denominators),
                );
                obj.insert("coefficient_tables".to_string(), serde_json::json!(cache));
                obj.insert(
                    "wall_ms_per_order".to_string(),
                    serde_json::json!(series.stats.wall_ms_per_order),
                );
            }
            for (name, density) in &densities {
                let mut coeffs = series.per_cell.clone();
                let mut endpoint_coeffs = series.endpoint.clone();
                let reference_shift = if let Some(d) = density {
                    if let Some(ref mut end) = endpoint_coeffs {
                        match symbolic_open_offsets(d, &series, &cx.hir.lattice) {
                            Ok((bulk0, end0, bulk_shift, _)) => {
                                coeffs[0] = bulk0;
                                if let Some(slot) = end.first_mut() {
                                    *slot = end0;
                                }
                                bulk_shift
                            }
                            Err(e) => return pcut_failure(node, DiagCode::E0412, e),
                        }
                    } else {
                        coeffs[0] = match density_constant(d, &series, &cx.hir.lattice) {
                            Ok(value) => value,
                            Err(e) => return pcut_failure(node, DiagCode::E0412, e),
                        };
                        let (cells, mut at) = instantiated_extents(&cx.hir.lattice, series.strip);
                        at.extend(roles.integers.iter().cloned().map(|n| (n, 0)));
                        let offset = eval_poly_at(&d.offset, &at).unwrap();
                        -offset / Rational::from_i64(cells)
                    }
                } else {
                    coeffs[0] = Rational::zero();
                    Rational::one()
                };
                let kernel = TirKernel::SeriesTable {
                    var: var.to_string(),
                    coeffs,
                    err: err.clone(),
                };
                cx.artifacts.push_tir_kernel(kernel.clone());
                cx.artifacts.push_series(NamedSeries {
                    coefficient_coverage: Vec::new(),
                    slice: None,
                    name: name.clone(),
                    source: exp.name.to_string(),
                    fixed: fixed.clone(),
                    kind: SeriesKind::VacuumDensity {
                        density: density.as_ref().map(|d| d.name.to_string()),
                        reference_shift,
                    },
                    kernel,
                });
                if let Some(end_coeffs) = endpoint_coeffs {
                    let end_kernel = TirKernel::SeriesTable {
                        var: var.to_string(),
                        coeffs: end_coeffs,
                        err: err.clone(),
                    };
                    cx.artifacts.push_tir_kernel(end_kernel.clone());
                    cx.artifacts.push_series(NamedSeries {
                        coefficient_coverage: Vec::new(),
                        slice: None,
                        name: format!("{name}.end"),
                        source: exp.name.to_string(),
                        fixed: fixed.clone(),
                        kind: SeriesKind::EndpointEnergy {
                            density: density.as_ref().map(|d| d.name.to_string()),
                        },
                        kernel: end_kernel,
                    });
                }
            }

            // One-particle block, when the program defines a dispersion of this operator.
            if !dispersions.is_empty() {
                let hops = match one_particle_series_extending(
                    eval_sir,
                    &cx.hir.lattice,
                    &roles,
                    series.reached,
                    tables,
                    &series,
                    &eval,
                    prefix.hopping.take(),
                ) {
                    Ok(h) => {
                        work.absorb(&h.stats);
                        h
                    }
                    Err(e) => {
                        return pcut_failure(
                            node,
                            DiagCode::E0412,
                            format!(
                                "one-particle block of `{}` (needed by `{}`) failed: {e}",
                                exp.name, dispersions[0].name
                            ),
                        );
                    }
                };
                let hop_err = series_error(Trunc::box_trunc(&[(var.as_str(), hops.reached + 1)]));
                let table = |coeffs: Vec<Rational>| TirKernel::SeriesTable {
                    var: var.to_string(),
                    coeffs,
                    err: hop_err.clone(),
                };
                let points = weyl_hir::query::dispersion_points(&cx.hir);
                for d in &dispersions {
                    for sampled in
                        dispersion_series(&hops, &d.name, &points, "", &mut band_diagnostics)
                    {
                        let kernel = table(hops.by_order(&sampled.terms));
                        cx.artifacts.push_tir_kernel(kernel.clone());
                        cx.artifacts.push_series(NamedSeries {
                            coefficient_coverage: Vec::new(),
                            slice: None,
                            name: sampled.name,
                            source: exp.name.to_string(),
                            fixed: fixed.clone(),
                            kind: sampled.kind,
                            kernel,
                        });
                    }
                }
                if let Some(obj) = node.params.as_object_mut() {
                    obj.insert(
                    "one_particle".to_string(),
                    serde_json::json!({
                        "band": hops.band.as_str(),
                        "band_row": hops.band_row,
                        "reached_order": hops.reached,
                        "max_displacement": hops.hops.keys().chain(hops.off_diagonal.iter().flat_map(|block| block.keys())).chain(hops.matrix.iter().flatten().flatten().flat_map(|e| e.real.keys().chain(e.imaginary.keys()))).map(|d| d[0].abs().max(d[1].abs())).max().unwrap_or(0),
                        "strip": { "cells": hops.strip.lc, "rows": hops.strip.wc + 1, "qubits": hops.n_qubits },
                        "primes_per_order": hops.primes_per_order,
                        "wall_ms_per_order": hops.stats.wall_ms_per_order,
                    }),
                );
                }
                if hops.dimension() > 1 {
                    node.params["one_particle"]["bands"] = serde_json::json!(hops.dimension());
                }
                // The effective operator as a whole is known only as far as its weakest block.
                if hops.reached < series.reached {
                    node.out_err = hop_err;
                }
                hopping_reached = Some(hops.reached);
                prefix.hopping = Some(hops);
            }

            if !fixed.is_empty()
                && let Some(params) = node.params.as_object_mut()
            {
                params.remove("independent_of");
            }
            reached = series.reached;
            prefix.vacuum = Some(series);
            if shifted {
                for s in &mut cx.artifacts.series[start..] {
                    s.name.push_str(" @ origin");
                }
            }
        }
        let mut alt_hints = Vec::new();
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum TableKind {
            Primary,
            Alternate,
            Slice,
        }
        let mut jobs = Vec::new();
        if multi {
            jobs.push((roles.vars.clone(), order, TableKind::Primary));
        }
        if let Some(alt) = &exp.alt_trunc {
            let Some((vars, alt_trunc_order)) = total_order(alt) else {
                return pcut_failure(
                    node,
                    DiagCode::E0412,
                    format!(
                        "the multi-parameter truncation {alt} of `{}` is not a total-order truncation",
                        exp.name
                    ),
                );
            };
            if let Some(v) = vars.iter().find(|v| !small.contains(v)) {
                return pcut_failure(
                    node,
                    DiagCode::E0412,
                    format!(
                        "`{v}` in the truncation of `{}` is not a small parameter",
                        exp.name
                    ),
                );
            }
            let alt_order = match p.alt_order {
                Some(req) if req > alt_trunc_order => {
                    return pcut_failure(
                        node,
                        DiagCode::E0412,
                        format!(
                            "requested alternate order {req} exceeds declared alternate truncation order {alt_trunc_order} of `{}`",
                            exp.name
                        ),
                    );
                }
                Some(req) => req,
                None => alt_trunc_order,
            };
            if alt_order > 0 {
                jobs.push((
                    vars,
                    alt_order.min(p.order_limit.unwrap_or(u32::MAX)),
                    TableKind::Alternate,
                ));
            }
        }
        if shifted {
            let mut vars = vec![var.clone()];
            vars.extend(exp.point.iter().map(|(n, _)| n.clone()));
            vars.sort();
            jobs.push((vars, order, TableKind::Slice));
        }
        for (vars, alt_order, kind) in jobs {
            let main = kind == TableKind::Primary;
            let slice = kind == TableKind::Slice;
            let mut runs = Vec::new();
            let var_names: Vec<String> = vars.iter().map(SmolStr::to_string).collect();
            let name_refs: Vec<&str> = var_names.iter().map(String::as_str).collect();
            let err_through =
                |reached: u32| series_error(Trunc::total_trunc(&name_refs, reached + 1));
            let points = if main || integers.is_empty() || (slice && !exp.integers.is_empty()) {
                vec![IntegerPoint::Value(1)]
            } else {
                p.integer_values.clone()
            };
            if slice && points.is_empty() {
                return pcut_failure(
                    node,
                    DiagCode::E0412,
                    "a nonzero expansion point needs integer parameter values".into(),
                );
            }
            for point in points {
                let fixed: BTreeMap<String, IntegerPoint> = integers
                    .iter()
                    .filter(|n| !main || exp.integers.contains_key(*n))
                    .map(|n| {
                        (
                            n.to_string(),
                            if slice || main {
                                exp.integers
                                    .get(n)
                                    .copied()
                                    .map(IntegerPoint::Value)
                                    .unwrap_or(point)
                            } else {
                                point
                            },
                        )
                    })
                    .collect();
                let point_label = fixed
                    .iter()
                    .map(|(n, v)| format!("{n} = {v}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                let suffix = if point_label.is_empty() {
                    String::new()
                } else {
                    format!(" @ {point_label}")
                };
                // The runs this point is read off: the value itself, or for `∞` the values
                // past every resonance the coefficients are reconstructed from.
                let (samples, bounds) = match point {
                    IntegerPoint::Value(v) => (vec![v], None),
                    IntegerPoint::Limit(_) => {
                        let [param] = integers.as_slice() else {
                            return pcut_failure(
                                node,
                                DiagCode::E0412,
                                format!(
                                    "the `∞` limit of `{}` is taken along one positive-integer parameter; the model has {integers:?}",
                                    exp.name
                                ),
                            );
                        };
                        let roles = ParamRoles {
                            vars: vars.clone(),
                            zeroed: small
                                .iter()
                                .filter(|n| !vars.contains(n))
                                .cloned()
                                .collect(),
                            integers: integers.clone(),
                            fixed: None,
                        };
                        match limit_samples(eval_sir, &cx.hir.lattice, &roles, param, alt_order) {
                            Ok((samples, bounds)) => (samples, Some(bounds)),
                            Err(why) => {
                                return pcut_failure(
                                    node,
                                    DiagCode::E0412,
                                    format!(
                                        "the `{param} → ∞` limit of `{}` in ({}): {why}",
                                        exp.name,
                                        vars.join(", ")
                                    ),
                                );
                            }
                        }
                    }
                };
                let mut sampled: Vec<(i64, Vec<SampledSeries>)> = Vec::new();
                for &value in &samples {
                    let mut out: Vec<SampledSeries> = Vec::new();
                    let at: BTreeMap<SmolStr, i64> = fixed
                        .iter()
                        .map(|(n, point)| (SmolStr::new(n), point.value().unwrap_or(value)))
                        .collect();
                    let label = at
                        .iter()
                        .map(|(n, v)| format!("{n} = {v}"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let roles = if main {
                        roles.clone()
                    } else {
                        ParamRoles {
                            vars: vars.clone(),
                            zeroed: small
                                .iter()
                                .filter(|n| !vars.contains(n))
                                .cloned()
                                .collect(),
                            integers: integers.clone(),
                            fixed: Some(at.clone()),
                        }
                    };
                    let fail = |node: &mut PassNode, e: ClusterError| {
                        pcut_failure(
                            node,
                            DiagCode::E0412,
                            format!(
                                "cluster evaluation of `{}` in ({}) at {label} failed: {e}",
                                exp.name,
                                vars.join(", ")
                            ),
                        )
                    };
                    let prefix = match ClusterPrefix::for_slice(
                        &mut cx.prefixes,
                        &exp.name,
                        eval_sir,
                        &cx.hir.lattice,
                        &roles,
                    ) {
                        Ok(prefix) => prefix,
                        Err(e) => return fail(node, e),
                    };
                    let (tables, _) = cx.tables.get(&prefix.delta_q, alt_order, dir.as_deref());
                    let vac = match vacuum_energy_series_extending(
                        eval_sir,
                        &cx.hir.lattice,
                        &roles,
                        alt_order,
                        tables,
                        &eval,
                        prefix.vacuum.take(),
                    ) {
                        Ok(v) => {
                            work.absorb(&v.stats);
                            v
                        }
                        Err(e) => return fail(node, e),
                    };

                    for (name, density) in &densities {
                        let mut terms = vac.terms.clone();
                        let mut end_terms = vac.endpoint_terms.clone();
                        let value = match density {
                            Some(d) if !end_terms.is_empty() => {
                                match symbolic_open_offsets(d, &vac, &cx.hir.lattice) {
                                    Ok((bulk0, end0, _, _)) => {
                                        end_terms.insert(vec![0; vars.len()], end0);
                                        bulk0
                                    }
                                    Err(e) => return pcut_failure(node, DiagCode::E0412, e),
                                }
                            }
                            Some(d) => match density_constant(d, &vac, &cx.hir.lattice) {
                                Ok(value) => value,
                                Err(e) => return pcut_failure(node, DiagCode::E0412, e),
                            },
                            None => Rational::zero(),
                        };
                        terms.insert(vec![0; vars.len()], value);
                        out.push(SampledSeries {
                            name: format!("{name}{suffix}"),
                            kind: SeriesKind::VacuumDensity {
                                density: density.as_ref().map(|d| d.name.to_string()),
                                reference_shift: Rational::zero(),
                            },
                            terms,
                            reached: vac.reached,
                        });
                        if !end_terms.is_empty() {
                            out.push(SampledSeries {
                                name: format!("{name}.end{suffix}"),
                                kind: SeriesKind::EndpointEnergy {
                                    density: density.as_ref().map(|d| d.name.to_string()),
                                },
                                terms: end_terms,
                                reached: vac.reached,
                            });
                        }
                    }

                    let mut hop_reached = None;
                    if !dispersions.is_empty() {
                        let hops = match one_particle_series_extending(
                            eval_sir,
                            &cx.hir.lattice,
                            &roles,
                            vac.reached,
                            tables,
                            &vac,
                            &eval,
                            prefix.hopping.take(),
                        ) {
                            Ok(h) => {
                                work.absorb(&h.stats);
                                h
                            }
                            Err(e) => return fail(node, e),
                        };
                        let points = weyl_hir::query::dispersion_points(&cx.hir);
                        for d in &dispersions {
                            out.extend(dispersion_series(
                                &hops,
                                &d.name,
                                &points,
                                &suffix,
                                &mut band_diagnostics,
                            ));
                        }
                        hop_reached = Some(hops.reached);
                        if hops.reached < alt_order {
                            alt_hints.push(format!(
                            "deadline reached: one-particle block in ({}) at {label} complete through total order {} of {alt_order}",
                            vars.join(", "),
                            hops.reached
                        ));
                        }
                        prefix.hopping = Some(hops);
                    }
                    if main {
                        reached = vac.reached.min(hop_reached.unwrap_or(vac.reached));
                        node.out_err = err_through(reached);
                        node.params["requested_order"] = serde_json::json!(order);
                        node.params["reached_order"] = serde_json::json!(reached);
                        node.params["zeroed"] = serde_json::json!(roles.zeroed);
                    }
                    if vac.reached < alt_order {
                        alt_hints.push(format!(
                        "deadline reached: vacuum energy in ({}) at {label} complete through total order {} of {alt_order}",
                        vars.join(", "),
                        vac.reached
                    ));
                    }
                    runs.push(serde_json::json!({
                    "at": at,
                    "for": point_label,
                    "delta_q": prefix.delta_q,
                    "epsilon_0": vac.epsilon_0,
                    "requested_order": alt_order,
                    "vacuum_reached_order": vac.reached,
                    "one_particle_reached_order": hop_reached,
                    "strip": { "cells": vac.strip.lc, "rows": vac.strip.wc + 1, "qubits": vac.n_qubits },
                    "vacuum_wall_ms_per_order": vac.stats.wall_ms_per_order,
                }));
                    prefix.vacuum = Some(vac);
                    sampled.push((value, out));
                }
                let emitted: Vec<SampledSeries> = match &bounds {
                    None => sampled.pop().map(|(_, out)| out).unwrap_or_default(),
                    Some(bounds) => {
                        let (series, dropped) = limit_series(bounds, &sampled);
                        for why in dropped {
                            alt_hints.push(format!("{point_label}: {why}"));
                        }
                        if let Some(obj) = node.params.as_object_mut() {
                            obj.insert(
                                "integer_limit".to_string(),
                                serde_json::json!({
                                    "at": point_label,
                                    "threshold": bounds.j_star,
                                    "samples": samples,
                                    "orders": bounds.orders.iter().map(|o| serde_json::json!({
                                        "order": o.order,
                                        "denominator": o.den.iter().map(|(f, e)| format!("({f})^{e}")).collect::<Vec<_>>(),
                                        "numerator_degree": o.num_deg,
                                        "sequences": o.sequences,
                                    })).collect::<Vec<_>>(),
                                }),
                            );
                        }
                        series
                    }
                };
                for s in emitted {
                    if slice {
                        let at: Vec<_> = exp
                            .point
                            .iter()
                            .map(|(n, v)| (n.to_string(), v.clone()))
                            .collect();
                        let first = s.reached + 1;
                        let terms: Vec<_> = s.terms.into_iter().collect();
                        let coeffs = match total_order_slice(&var_names, &terms, &var, &at, first) {
                            Ok(c) => c,
                            Err(e) => return pcut_failure(node, DiagCode::E0412, e.to_string()),
                        };
                        let (mut err, mut coefficient_errors) =
                            slice_errors(&var, &at, first, &inherited.epi);
                        for error in std::iter::once(&mut err).chain(&mut coefficient_errors) {
                            error.trunc = error.trunc.join(&inherited.trunc);
                        }
                        let label = fixed
                            .iter()
                            .map(|(n, v)| format!("{n} = {v}"))
                            .chain(at.iter().map(|(n, v)| format!("{n} = {v}")))
                            .collect::<Vec<_>>()
                            .join(", ");
                        let kernel = TirKernel::SeriesTable {
                            var: var.to_string(),
                            coeffs,
                            err,
                        };
                        cx.artifacts.push_tir_kernel(kernel.clone());
                        cx.artifacts.push_series(NamedSeries {
                            coefficient_coverage: Vec::new(),
                            name: s.name.strip_suffix(&suffix).unwrap_or(&s.name).to_string(),
                            source: exp.name.to_string(),
                            fixed: fixed.clone(),
                            kind: s.kind,
                            kernel,
                            slice: Some(SeriesSlice {
                                point: label,
                                at,
                                coefficient_errors,
                            }),
                        });
                        reached = reached.min(s.reached);
                        continue;
                    }
                    let kernel =
                        TirKernel::multi_series(var_names.clone(), s.terms, err_through(s.reached));
                    cx.artifacts.push_tir_kernel(kernel.clone());
                    cx.artifacts.push_series(NamedSeries {
                        coefficient_coverage: Vec::new(),
                        slice: None,
                        name: s.name,
                        source: exp.name.to_string(),
                        fixed: fixed.clone(),
                        kind: s.kind,
                        kernel,
                    });
                }
            }
            if let Some(obj) = node.params.as_object_mut() {
                obj.insert(
                    if slice || main {
                        "primary_table"
                    } else {
                        "multi_parameter"
                    }
                    .to_string(),
                    serde_json::json!({
                        "vars": vars.iter().map(SmolStr::as_str).collect::<Vec<_>>(),
                        "runs": runs,
                    }),
                );
            }
        }

        if shifted {
            let names: Vec<_> = exp.point.iter().map(|(n, _)| n.as_str()).collect();
            node.out_err = Err::sliced_total(Some(&var), &names, reached + 1);
            node.out_err.trunc = node.out_err.trunc.join(&inherited.trunc);
            node.out_err.epi = node.out_err.epi.join(&inherited.epi);
            node.params["requested_order"] = serde_json::json!(order);
            node.params["reached_order"] = serde_json::json!(reached);
            node.params["zeroed"] = serde_json::json!(exp.zeroed);
            if let Some(params) = node.params.as_object_mut() {
                params.remove("independent_of");
            }
        }
        node.state = NodeState::Done;
        let mut rec = TelemetryRecord::done(
            &cx.run_id,
            Self::NAME,
            &node.out_err,
            t0.elapsed().as_millis() as u64,
        );
        rec.ir = IrStats {
            layer: "KIR".to_string(),
            terms_peak: work.states_peak.max(work.stream_terms),
            bytes_peak: work.states_peak * 16,
            spill_bytes: work.spill_bytes,
            // The ring of the vacuum block, and every chain segment of the band block.
            clusters: 1 + work.segments,
        };
        rec.timing_ms.normalize_ms = work.normalize_ms;
        if !multi && reached < order {
            rec.hints.push(format!(
                "deadline reached: series complete through order {} of {order}",
                reached
            ));
        }
        if let Some(r) = hopping_reached.filter(|r| *r < order) {
            rec.hints.push(format!(
                "deadline reached: one-particle block complete through order {r} of {order}"
            ));
        }
        if !rec.hints.is_empty() || !alt_hints.is_empty() {
            node.state = NodeState::Pending;
            rec.status = "needs_more".into();
        }
        rec.hints.extend(alt_hints);
        if let Some(params) = node.params.as_object_mut() {
            params.remove("band_diagnostics");
        }
        if !band_diagnostics.is_empty() {
            node.params["band_diagnostics"] = serde_json::json!(band_diagnostics);
            rec.hints.extend(band_diagnostics);
        }
        rec.err = weyl_mcp::err_value(&node.out_err);
        PassOutcome::Done {
            telemetry: Box::new(rec),
        }
    }
}
