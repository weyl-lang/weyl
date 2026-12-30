use super::cluster::*;
use super::*;

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct OracleParams {
    #[serde(default)]
    pub target: String,
    #[serde(default)]
    pub reference: String,
    /// Compare through this order only; default: every order the series has.
    #[serde(default)]
    pub order: Option<u32>,
}

pub(crate) fn comparison_verdict(
    verdict: Verdict,
    requested: Option<u32>,
    reached: u32,
) -> Verdict {
    if let Some(order) = requested
        && order > reached
        && !matches!(verdict, Verdict::Fail(_))
    {
        let mut reason =
            format!("requested comparison through order {order}, computed through order {reached}");
        if let Verdict::Inconclusive { reason: detail, .. } = verdict {
            reason.push_str(&format!("; {detail}"));
        }
        return Verdict::Inconclusive {
            cause: weyl_oracle::InconclusiveCause::ExpansionOrder,
            reason,
        };
    }
    verdict
}

fn through_order(kernel: &TirKernel, order: Option<u32>) -> TirKernel {
    match (kernel, order) {
        (TirKernel::SeriesTable { var, coeffs, err }, Some(order))
            if (order as usize) < coeffs.len().saturating_sub(1) =>
        {
            let mut err = err.clone();
            err.trunc = Trunc::box_trunc(&[(var.as_str(), order + 1)]);
            TirKernel::SeriesTable {
                var: var.clone(),
                coeffs: coeffs[..=order as usize].to_vec(),
                err,
            }
        }
        (TirKernel::MultiSeriesTable { vars, terms, err }, Some(order))
            if total_order(&err.trunc).is_some_and(|(_, n)| n > order) =>
        {
            let mut err = err.clone();
            err.trunc = Trunc::total_trunc(
                &vars.iter().map(String::as_str).collect::<Vec<_>>(),
                order + 1,
            );
            TirKernel::MultiSeriesTable {
                vars: vars.clone(),
                terms: terms
                    .iter()
                    .filter(|(e, _)| e.iter().sum::<u32>() <= order)
                    .cloned()
                    .collect(),
                err,
            }
        }
        _ => kernel.clone(),
    }
}

/// Independently derive the expected order-0 reference shift for a free-fermion
/// vacuum density series from the immutable source HIR and `original_sir`.
///
/// The oracle must never trust `SeriesKind::VacuumDensity.reference_shift` emitted by
/// the solver, otherwise a correlated mutation `(coeff[0] += δ, reference_shift += δ)`
/// would bypass verification.
fn canonical_free_fermion_name(name: &str) -> &str {
    name.strip_suffix(" @ origin").unwrap_or(name)
}

fn expected_free_fermion_shift(
    hir: &HirModule,
    original_sir: &SirModel,
    source: &str,
    series_name: &str,
    density: Option<&str>,
) -> Result<Rational, String> {
    let canon = canonical_free_fermion_name(series_name);
    let declared: Vec<_> = weyl_hir::query::vacuum_densities(hir)
        .into_iter()
        .filter(|d| d.operator == source)
        .collect();
    let Some(density_name) = density else {
        if !declared.is_empty() {
            return Err(format!(
                "vacuum series `{series_name}` of `{source}` omitted its declared density metadata"
            ));
        }
        return Ok(Rational::one());
    };
    if density_name != canon {
        return Err(format!(
            "vacuum series `{series_name}` of `{source}` claims density `{density_name}`, which does not match its declared observable identity `{canon}`"
        ));
    }
    let Some(d) = declared.iter().find(|d| d.name == canon) else {
        return Err(format!(
            "vacuum density `{canon}` of `{source}` is not declared in HIR"
        ));
    };
    let integers: Vec<SmolStr> = hir
        .items
        .iter()
        .filter_map(|(_, item)| match item {
            Item::Given(g) if matches!(g.identity, GivenIdentity::PositiveInteger) => {
                Some(g.names.iter().cloned())
            }
            _ => None,
        })
        .flatten()
        .collect();
    let zero_ints: BTreeMap<SmolStr, i64> = integers.iter().cloned().map(|n| (n, 0)).collect();
    let mut h0_const = Rational::zero();
    for term in original_sir
        .terms
        .iter()
        .filter(|t| t.tags.is_unperturbed && t.local.factors.is_empty())
    {
        if let Some(c) = eval_poly_at(&term.coeff, &zero_ints) {
            h0_const = h0_const + c;
        }
    }
    if d.offset.terms.is_empty() {
        return Ok(h0_const);
    }
    let lattice = original_sir
        .geometry
        .lattice
        .as_ref()
        .unwrap_or(&hir.lattice);
    if lattice.open_chain() {
        match &lattice.circumference {
            Some(Extent::Symbol(length_var)) => {
                let mut slope = Rational::zero();
                for (mono, c) in &d.offset.terms {
                    let mut deg = 0u32;
                    let mut coeff = c.clone();
                    for (v, &e) in mono {
                        if v == length_var {
                            deg += e;
                        } else if let Some(&val) = zero_ints.get(v) {
                            let n = Rational::from_i64(val);
                            for _ in 0..e {
                                coeff = &coeff * &n;
                            }
                        } else {
                            return Err(format!(
                                "the offset of `{}` depends on unexpected symbol `{v}`",
                                d.name
                            ));
                        }
                    }
                    if deg >= 2 && !coeff.is_zero() {
                        return Err(format!(
                            "the offset of `{}` is not linear in `{length_var}`",
                            d.name
                        ));
                    }
                    if deg == 1 {
                        slope = slope + coeff;
                    }
                }
                return Ok(h0_const - slope);
            }
            Some(Extent::Fixed(n)) => {
                let offset = eval_poly_at(&d.offset, &zero_ints).ok_or_else(|| {
                    format!(
                        "the offset of `{}` depends on parameters other than fixed integers",
                        d.name
                    )
                })?;
                return Ok(h0_const - offset / Rational::from_i64(i64::from(*n)));
            }
            None => {}
        }
    }
    let probe = |lc: i32, wc: i32| -> Result<Rational, String> {
        let (cells, mut at) =
            instantiated_extents(lattice, weyl_series::cluster::StripSize { lc, wc });
        at.extend(zero_ints.iter().map(|(k, v)| (k.clone(), *v)));
        let offset = eval_poly_at(&d.offset, &at).ok_or_else(|| {
            format!(
                "the offset of `{}` depends on parameters other than lattice extents and fixed integers",
                d.name
            )
        })?;
        Ok(h0_const.clone() - offset / Rational::from_i64(cells))
    };
    let s1 = probe(2, 1)?;
    let s2 = probe(3, 2)?;
    if s1 != s2 {
        return Err(format!(
            "the reference offset of `{}` is not extensive per cell ({s1} vs {s2})",
            d.name
        ));
    }
    Ok(s1)
}

enum FreeFermionItem {
    Claim {
        claim: Claim,
        shift_mismatch: Option<(Rational, Rational)>,
    },
    ContractViolation {
        observable: String,
        series: TirKernel,
        diag: weyl_oracle::OracleDiag,
    },
}

#[derive(Default)]
pub struct FreeFermionOraclePass;

impl Pass for FreeFermionOraclePass {
    const NAME: &'static str = "oracle.free_fermion";
    type Params = OracleParams;

    fn run(&self, node: &mut PassNode, cx: &mut PassCx, p: &Self::Params) -> PassOutcome {
        let t0 = Instant::now();
        let declared_densities = weyl_hir::query::vacuum_densities(cx.hir());
        let declared_dispersions = weyl_hir::query::dispersions(cx.hir());
        let contract_violation =
            |observable: String, series: TirKernel, message: String, hint: &str| {
                FreeFermionItem::ContractViolation {
                    observable: observable.clone(),
                    series,
                    diag: weyl_oracle::OracleDiag {
                        kind: weyl_oracle::FailureKind::ContractViolated,
                        oracle: Self::NAME.to_string(),
                        observable,
                        message,
                        residual_slope: None,
                        expected_slope: None,
                        first_bad_order: Some(0),
                        precision: Precision::F64,
                        hints: vec![hint.to_string()],
                        counterexample: None,
                    },
                }
            };
        let mut seen_densities: BTreeSet<(String, String)> = BTreeSet::new();
        let mut seen_hoppings: BTreeSet<(String, String, i32)> = BTreeSet::new();
        let mut sources_seen: BTreeSet<String> = BTreeSet::new();
        // Every series of the compared operator that the closed form covers: the vacuum
        // density and each hopping amplitude. All of them are compared, term by term,
        // and bound against the independently enumerated HIR observable declarations.
        let mut claims: Vec<(Option<usize>, FreeFermionItem)> = cx
            .series
            .iter()
            .enumerate()
            .filter(|(_, s)| p.target.is_empty() || s.source == p.target)
            .filter(|(_, s)| s.slice.is_none() && matches!(s.kernel, TirKernel::SeriesTable { .. }))
            .filter_map(|(position, s)| {
                let canon = canonical_free_fermion_name(&s.name);
                let item = match &s.kind {
                    SeriesKind::VacuumDensity {
                        density,
                        reference_shift,
                    } => {
                        sources_seen.insert(s.source.clone());
                        let series = through_order(&s.kernel, p.order);
                        if !seen_densities.insert((s.source.clone(), canon.to_string())) {
                            Some(contract_violation(
                                s.name.clone(),
                                series,
                                format!(
                                    "duplicate vacuum density series `{canon}` submitted for `{}`",
                                    s.source
                                ),
                                "each declared vacuum density must appear at most once",
                            ))
                        } else {
                            let sir_ref = if cx.expansion_models.contains_key(s.source.as_str()) {
                                std::borrow::Cow::Owned(weyl_hir::lower_sir_for_expand(
                                    cx.hir(),
                                    &s.source,
                                ))
                            } else {
                                std::borrow::Cow::Borrowed(cx.original_sir())
                            };
                            match expected_free_fermion_shift(
                                cx.hir(),
                                sir_ref.as_ref(),
                                &s.source,
                                &s.name,
                                density.as_deref(),
                            ) {
                                Ok(expected_shift) => {
                                    let shift_mismatch = (*reference_shift != expected_shift)
                                        .then(|| (reference_shift.clone(), expected_shift.clone()));
                                    Some(FreeFermionItem::Claim {
                                        claim: Claim::FreeFermionGroundEnergy {
                                            reference_shift: expected_shift,
                                            observable: s.name.clone(),
                                            series,
                                        },
                                        shift_mismatch,
                                    })
                                }
                                Err(reason) => Some(contract_violation(
                                    s.name.clone(),
                                    series,
                                    reason,
                                    "free-fermion vacuum shift must derive from the declared HIR density",
                                )),
                            }
                        }
                    }
                    SeriesKind::Hopping {
                        dispersion,
                        delta,
                        row: 0,
                        imaginary: false,
                    } => {
                        sources_seen.insert(s.source.clone());
                        let series = through_order(&s.kernel, p.order);
                        let declared = declared_dispersions
                            .iter()
                            .any(|d| d.operator == s.source && d.name == dispersion.as_str());
                        let expected_1d = format!("{dispersion}.t[{delta}]");
                        let expected_2d = format!("{dispersion}.t[{delta},0]");
                        if !declared {
                            Some(contract_violation(
                                s.name.clone(),
                                series,
                                format!(
                                    "hopping series `{}` of `{}` references undeclared dispersion `{dispersion}`",
                                    s.name, s.source
                                ),
                                "free-fermion hopping series must match a declared HIR dispersion",
                            ))
                        } else if canon != expected_1d && canon != expected_2d {
                            Some(contract_violation(
                                s.name.clone(),
                                series,
                                format!(
                                    "hopping series `{}` of `{}` does not match declared dispersion `{dispersion}` at delta {delta}",
                                    s.name, s.source
                                ),
                                "free-fermion hopping series names must bind to their declared (dispersion, delta)",
                            ))
                        } else if !seen_hoppings.insert((
                            s.source.clone(),
                            dispersion.clone(),
                            *delta,
                        )) {
                            Some(contract_violation(
                                s.name.clone(),
                                series,
                                format!(
                                    "duplicate hopping series for `{dispersion}` at delta {delta} of `{}`",
                                    s.source
                                ),
                                "each (dispersion, delta) hopping amplitude must appear at most once",
                            ))
                        } else {
                            Some(FreeFermionItem::Claim {
                                claim: Claim::FreeFermionHopping {
                                    observable: s.name.clone(),
                                    delta: *delta,
                                    series,
                                },
                                shift_mismatch: None,
                            })
                        }
                    }
                    SeriesKind::Hopping { .. }
                    | SeriesKind::StaticStructureFactor { .. }
                    | SeriesKind::Combination { .. }
                    | SeriesKind::InterbandHopping { .. }
                    | SeriesKind::MatrixHopping { .. }
                    | SeriesKind::EndpointEnergy { .. }
                    | SeriesKind::DispersionPoint { .. }
                    | SeriesKind::Weight { .. }
                    | SeriesKind::WeightPoint { .. } => None,
                }?;
                Some((Some(position), item))
            })
            .collect();
        if claims.is_empty()
            && cx
                .series
                .iter()
                .any(|s| s.source == p.target && s.slice.is_some())
        {
            let reason = format!(
                "the free-fermion comparison of {} requires an explicit zero point for the auxiliary couplings",
                p.target
            );
            let v = Verdict::Inconclusive {
                cause: weyl_oracle::InconclusiveCause::MissingInput,
                reason: reason.clone(),
            };
            cx.artifacts.push_verdict((Self::NAME.into(), v.clone()));
            cx.artifacts.push_verification(v.to_record(
                p.target.clone(),
                weyl_oracle::VerifierKind::FreeFermion,
                Self::NAME,
            ));
            node.state = NodeState::Done;
            return PassOutcome::NeedsMore { hint: reason };
        }
        if claims.is_empty() {
            node.state = NodeState::Failed;
            return PassOutcome::Failed(Diagnostic::error(
                DiagCode::E0330,
                format!(
                    "no series of `{}` is available for the free-fermion comparison",
                    p.target
                ),
            ));
        }
        let target_sources: BTreeSet<&str> = if !p.target.is_empty() {
            BTreeSet::from([p.target.as_str()])
        } else {
            sources_seen.iter().map(String::as_str).collect()
        };
        for d in &declared_densities {
            if target_sources.contains(d.operator.as_str())
                && !seen_densities.contains(&(d.operator.to_string(), d.name.to_string()))
            {
                claims.push((
                    None,
                    contract_violation(
                        d.name.to_string(),
                        TirKernel::SeriesTable {
                            var: "x".to_string(),
                            coeffs: Vec::new(),
                            err: Err::exact(),
                        },
                        format!(
                            "declared vacuum density `{}` of `{}` is missing from submitted free-fermion series",
                            d.name, d.operator
                        ),
                        "all declared free-fermion densities for the target expansion must be submitted",
                    ),
                ));
            }
        }

        let oracle = FreeFermionOracle;
        let mut coverage = Vec::new();
        let mut compared = Vec::new();
        let mut verdict = Verdict::Pass;
        for &(position, ref item) in &claims {
            let (name, series, checked) = match item {
                FreeFermionItem::Claim {
                    claim,
                    shift_mismatch,
                } => {
                    let (name, series) = match claim {
                        Claim::FreeFermionGroundEnergy {
                            observable, series, ..
                        }
                        | Claim::FreeFermionHopping {
                            observable, series, ..
                        } => (observable.clone(), series),
                        Claim::ExactDiagonalization(_) => unreachable!("built above"),
                    };
                    let remaining_ms = cx.deadline.map_or(cx.budget.wall_ms(), |end| {
                        end.saturating_duration_since(Instant::now()).as_millis() as u64
                    });
                    let oracle_budget = Budget {
                        max_wall_ms: remaining_ms,
                        max_mem_bytes: u64::from(cx.budget.max_mem_gb) << 30,
                        ..Budget::default()
                    };
                    let mut checked = oracle.check(claim, &oracle_budget);
                    if checked.is_pass()
                        && let Some((got_shift, exp_shift)) = shift_mismatch
                    {
                        checked = Verdict::Fail(weyl_oracle::OracleDiag {
                            kind: weyl_oracle::FailureKind::ContractViolated,
                            oracle: oracle.name().to_string(),
                            observable: name.clone(),
                            message: format!(
                                "solver-reported reference_shift ({got_shift}) disagrees with HIR-derived reference_shift ({exp_shift})"
                            ),
                            residual_slope: None,
                            expected_slope: None,
                            first_bad_order: Some(0),
                            precision: Precision::F64,
                            hints: vec![
                                "free-fermion reference shifts are computed independently from the source HIR"
                                    .to_string(),
                            ],
                            counterexample: None,
                        });
                    }
                    (name, series, checked)
                }
                FreeFermionItem::ContractViolation {
                    observable,
                    series,
                    diag,
                } => (observable.clone(), series, Verdict::Fail(diag.clone())),
            };
            let TirKernel::SeriesTable { coeffs, .. } = series else {
                unreachable!()
            };
            let reached = coeffs.len().saturating_sub(1) as u32;
            if checked.is_pass()
                && let Some(pos) = position
            {
                let row = &mut cx.artifacts.series[pos];
                let through = row
                    .coefficient_coverage
                    .first()
                    .filter(|c| c.verdict == weyl_oracle::protocol::RayStatus::Pass)
                    .map_or(0, |c| c.through);
                row.mark_coverage(Some(through.max(reached)));
            }
            use weyl_oracle::protocol::RayStatus;
            let (status, bad) = match &checked {
                Verdict::Fail(d) => (RayStatus::Fail, d.first_bad_order),
                Verdict::Pass => (RayStatus::Pass, None),
                Verdict::Inconclusive { .. } => (RayStatus::Inconclusive, None),
            };
            coverage.push(serde_json::json!({
                "observable":name,
                "coefficient_coverage":weyl_oracle::protocol::order_coverage(reached,p.order,status,bad),
            }));
            match comparison_verdict(checked, p.order, reached) {
                Verdict::Pass => compared.push(name),
                // Every series is compared; the failure reported is the one at the
                // lowest order, which is where the damage starts.
                Verdict::Fail(diag) => {
                    let earlier = match &verdict {
                        Verdict::Fail(best) => {
                            diag.first_bad_order.unwrap_or(u32::MAX)
                                < best.first_bad_order.unwrap_or(u32::MAX)
                        }
                        _ => true,
                    };
                    if earlier {
                        verdict = Verdict::Fail(diag);
                    }
                }
                other => {
                    if verdict.is_pass() {
                        verdict = other;
                    }
                }
            }
        }
        cx.artifacts
            .push_verdict((oracle.name().to_string(), verdict.clone()));
        let subject = match &verdict {
            Verdict::Fail(d) => d.observable.clone(),
            _ if !compared.is_empty() => compared.join(", "),
            _ => p.target.clone(),
        };
        let mut vrec = verdict.to_record(
            subject,
            weyl_oracle::VerifierKind::FreeFermion,
            oracle.name(),
        );
        vrec.coverage = Some(
            "exact rational comparison against 1D TFIM free-fermion series".to_string(),
        );
        cx.artifacts.push_verification(vrec);

        let wall_ms = t0.elapsed().as_millis() as u64;
        match verdict {
            Verdict::Pass => {
                node.state = NodeState::Done;
                let rec = TelemetryRecord {
                    graph_node: None,
                    inferred_order: None,
                    expansion_scope: None,
                    obligations: vec![],
                    remarks: vec![],
                    verifications: vec![],
                    schema: TELEMETRY_SCHEMA.to_string(),
                    run_id: cx.run_id.clone(),
                    node: Self::NAME.to_string(),
                    status: "pass".to_string(),
                    ir: IrStats {
                        layer: "TIR".to_string(),
                        ..Default::default()
                    },
                    timing_ms: TimingStats {
                        wall_ms,
                        normalize_ms: 0,
                    },
                    err: weyl_mcp::err_value(&node.out_err),
                    oracle: Some(OracleTelemetry {
                        kind: "free_fermion".to_string(),
                        verdict: "pass".to_string(),
                        observable: compared.join(", "),
                        residual_slope: None,
                        expected_slope: None,
                        first_bad_order: None,
                        sectors: None,
                        precision: Some("exact rational".to_string()),
                        size_l: None,
                        comparisons: Some(serde_json::json!(coverage)),
                        unreduced_control: None,
                        ed_work: None,
                        counterexample: None,
                    }),
                    hints: Vec::new(),
                };
                PassOutcome::Done {
                    telemetry: Box::new(rec),
                }
            }
            Verdict::Fail(diag) => {
                node.state = NodeState::Failed;
                let rec = TelemetryRecord {
                    graph_node: None,
                    inferred_order: None,
                    expansion_scope: None,
                    obligations: vec![],
                    remarks: vec![],
                    verifications: vec![],
                    schema: TELEMETRY_SCHEMA.to_string(),
                    run_id: cx.run_id.clone(),
                    node: Self::NAME.to_string(),
                    status: "oracle_failed".to_string(),
                    ir: IrStats {
                        layer: "TIR".to_string(),
                        ..Default::default()
                    },
                    timing_ms: TimingStats {
                        wall_ms,
                        normalize_ms: 0,
                    },
                    err: weyl_mcp::err_value(&node.out_err),
                    oracle: Some(OracleTelemetry {
                        kind: "free_fermion".to_string(),
                        verdict: "oracle_failed".to_string(),
                        observable: diag.observable.clone(),
                        residual_slope: diag.residual_slope,
                        expected_slope: diag.expected_slope,
                        first_bad_order: diag.first_bad_order,
                        sectors: None,
                        precision: Some("exact rational".to_string()),
                        size_l: None,
                        comparisons: Some(serde_json::json!(coverage)),
                        unreduced_control: None,
                        ed_work: None,
                        counterexample: diag
                            .counterexample
                            .as_ref()
                            .and_then(|c| serde_json::to_value(c).ok()),
                    }),
                    hints: diag.hints.clone(),
                };
                cx.telemetry.push(rec);
                PassOutcome::Failed(diag.to_compiler_diagnostic())
            }
            Verdict::Inconclusive { reason, .. } => {
                node.state = NodeState::Done;
                PassOutcome::NeedsMore { hint: reason }
            }
        }
    }
}

/// Parameters of the ED comparison. Unset fields come from the `compare` statement.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct EdOracleParams {
    #[serde(default)]
    pub order: Option<u32>,
    #[serde(default)]
    pub target: String,
    #[serde(default)]
    pub reference: String,
    /// The sectors the statement states.
    #[serde(default)]
    #[schemars(with = "Vec<serde_json::Value>")]
    pub sectors: Vec<weyl_hir::ComparedSector>,
    /// Ring circumference; default: `L = …` of the statement.
    #[serde(default)]
    pub size_l: Option<u32>,
    /// Cylinder height; default: `W = …` of the statement.
    #[serde(default)]
    pub height_w: Option<u32>,
    /// `"f64"` or `"double-double"`; default: what the statement names, else double-double.
    #[serde(default)]
    pub precision: Option<String>,
    /// Ray directions, one rational per expansion variable (`"1"`, `"-1/2"`).
    #[serde(default)]
    pub rays: Option<Vec<Vec<String>>>,
    /// Wall-clock limit of the whole comparison; default: the session budget.
    #[serde(default)]
    pub max_wall_ms: Option<u64>,
    /// Ring length of the unreduced control that checks the oracle's stabilizer reduction
    /// against the full microscopic Hamiltonian; default 3, `0` skips the control. The
    /// full basis limits it to `(2W + 2)·L ≤ 24` qubits.
    #[serde(default)]
    pub control_size: Option<u32>,
}

#[derive(Default)]
struct SectorRequest {
    particle: bool,
    momentum: Option<weyl_oracle::ed::Momentum>,
    loops: BTreeMap<String, i8>,
}

fn requested_sectors(sectors: &[weyl_hir::ComparedSector]) -> Result<Vec<SectorRequest>, String> {
    use weyl_hir::SectorValue;
    use weyl_oracle::ed::Momentum;
    let mut out = Vec::new();
    for particle in [false, true] {
        let Some(sector) = sectors.iter().find(|s| s.particle == particle) else {
            continue;
        };
        let key = if particle {
            "one-particle sector"
        } else {
            "vacuum sector"
        };
        let mut request = SectorRequest {
            particle,
            ..Default::default()
        };
        for value in sector.momenta.iter().flatten() {
            let k = match value {
                SectorValue::Exact(zero) if zero.is_zero() => Momentum::Zero,
                SectorValue::Pi => Momentum::Pi,
                SectorValue::Exact(_) => {
                    return Err(format!("unsupported {key} momentum {value}"));
                }
            };
            if request.momentum.replace(k).is_some() {
                return Err(format!("duplicate momentum in {key}"));
            }
        }
        for (name, value) in &sector.symmetries {
            let one = Rational::one();
            let sign = match value {
                SectorValue::Exact(v) if *v == one => 1,
                SectorValue::Exact(v) if *v == -one => -1,
                _ => return Err(format!("{key}: {name} requires eigenvalue ±1, got {value}")),
            };
            if request.loops.insert(name.to_string(), sign).is_some() {
                return Err(format!("duplicate {name} in {key}"));
            }
        }
        out.push(request);
    }
    Ok(out)
}

/// The loop a symmetry name denotes: `W_e^top` and `W_e^bottom` are the `σᶻ` Wilson loops
/// along the horizontal edges of the top and bottom rows.
pub fn named_loop(name: &str) -> Option<weyl_oracle::micro::ZLoop> {
    use weyl_oracle::micro::{LoopRow, ZLoop};
    let row = match name {
        "W_e^top" => LoopRow::Top,
        "W_e^bottom" => LoopRow::Bottom,
        _ => return None,
    };
    Some(ZLoop {
        name: name.to_string(),
        sublattice: SmolStr::new("h"),
        row,
    })
}

/// The telemetry key of a named loop (`W_e^top` is `wilson_top`).
fn loop_key(name: &str) -> String {
    match name.strip_prefix("W_e^") {
        Some(row) => format!("wilson_{row}"),
        None => name.to_string(),
    }
}

/// The sectors of a report in the telemetry's form: the vacuum sector and the excitation
/// sector, each with its momentum and the eigenvalue of every named loop.
fn sectors_json(sectors: &[weyl_oracle::protocol::SectorReport]) -> serde_json::Value {
    use weyl_oracle::ed::{Momentum, Reference};
    let momentum = |m: Momentum| match m {
        Momentum::Zero => "0",
        Momentum::Pi => "pi",
    };
    let mut out = serde_json::Map::new();
    for (key, particle) in [("vacuum", false), ("excitation", true)] {
        let members: Vec<_> = sectors
            .iter()
            .filter(|s| matches!(s.reference, Reference::Particle { .. }) == particle)
            .collect();
        let Some(first) = members.first() else {
            continue;
        };
        let mut doc = serde_json::Map::new();
        let momenta: Vec<&str> = members.iter().map(|s| momentum(s.momentum)).collect();
        doc.insert(
            "momentum".to_string(),
            match momenta.as_slice() {
                [one] => serde_json::json!(one),
                many => serde_json::json!(many),
            },
        );
        for (name, value) in &first.loops {
            doc.insert(loop_key(name), serde_json::json!(value));
        }
        if let Reference::Particle { template } = &first.reference {
            doc.insert("band".to_string(), serde_json::json!(template));
        }
        doc.insert(
            "symmetry_eigenvalues".to_string(),
            serde_json::json!(first.symmetry_values),
        );
        doc.insert(
            "dimension".to_string(),
            serde_json::json!(members.iter().map(|s| s.dimension).collect::<Vec<_>>()),
        );
        out.insert(key.to_string(), serde_json::Value::Object(doc));
    }
    serde_json::Value::Object(out)
}

/// Why the sectors the oracle diagonalized in are not the ones the comparison states, if
/// they are not.
fn sector_mismatch(
    stated: &[SectorRequest],
    sectors: &[weyl_oracle::protocol::SectorReport],
) -> Option<String> {
    use weyl_oracle::ed::Reference;
    for st in stated {
        let kind = if st.particle {
            "one-particle"
        } else {
            "vacuum"
        };
        let mut matched = false;
        for sector in sectors.iter().filter(|s| {
            matches!(s.reference, Reference::Particle { .. }) == st.particle
                && st.momentum.is_none_or(|k| k == s.momentum)
        }) {
            matched = true;
            for (name, value) in &st.loops {
                match sector.loops.iter().find(|(n, _)| n == name) {
                    Some((_, Some(v))) if v == value => {}
                    Some((_, Some(v))) => {
                        return Some(format!(
                            "the comparison states {name} = {value:+} in the {kind} sector; the sector of the oracle's reference state has {name} = {v:+}"
                        ));
                    }
                    _ => {
                        return Some(format!(
                            "the comparison states {name} = {value:+} in the {kind} sector, but {name} is not a symmetry of the Hamiltonian on this cylinder"
                        ));
                    }
                }
            }
        }
        if !matched {
            return Some(format!(
                "no {kind} sector with requested momentum {:?} was computed",
                st.momentum
            ));
        }
    }
    None
}

fn default_rays(n: usize) -> Vec<Vec<Rational>> {
    let basis: Vec<_> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    if i == j + 1 {
                        Rational::new_i64(1, 2).unwrap()
                    } else {
                        Rational::one()
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let mut rays = basis.clone();
    for (i, a) in basis.iter().enumerate() {
        for b in &basis[..i] {
            rays.push(
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x + y) / Rational::from_i64(2))
                    .collect(),
            );
        }
    }
    rays
}

#[derive(Default)]
pub struct EdOraclePass;

impl Pass for EdOraclePass {
    const NAME: &'static str = "oracle.ed";
    type Params = EdOracleParams;

    fn run(&self, node: &mut PassNode, cx: &mut PassCx, p: &Self::Params) -> PassOutcome {
        use weyl_oracle::ed::Momentum;
        use weyl_oracle::protocol::EdClaim;
        use weyl_oracle::protocol::{EdObservable, EdQuantity, RayStatus, default_t_values};

        let t0 = Instant::now();
        let Some(lattice) = cx.original_sir().geometry.lattice.clone() else {
            let reason = format!(
                "SIR model for `{}` is missing lowered lattice geometry (`geometry.lattice`)",
                p.target
            );
            let v = Verdict::Inconclusive {
                cause: weyl_oracle::InconclusiveCause::MissingInput,
                reason: reason.clone(),
            };
            cx.artifacts.push_verdict((Self::NAME.into(), v.clone()));
            cx.artifacts.push_verification(v.to_record(
                p.target.clone(),
                weyl_oracle::VerifierKind::ExactDiagonalization,
                Self::NAME,
            ));
            node.state = NodeState::Done;
            return PassOutcome::NeedsMore { hint: reason };
        };
        let size_l = p.size_l;
        let height_w = p.height_w;
        let precision = match p.precision.as_deref() {
            Some("f64") => Precision::F64,
            Some(_) => Precision::DoubleDouble,
            None => Precision::DoubleDouble,
        };
        let precision_name = match precision {
            Precision::F64 => "f64",
            Precision::DoubleDouble => "double-double",
        };

        // The multi-parameter series of the compared operator, grouped by the expand item
        // and the values of the fixed parameters. The single-variable series are the
        // free-fermion oracle's.
        // A table at an integer parameter's `∞` has no finite Hamiltonian to diagonalize;
        // it is checked against Stage A by the slice instead.
        let mut groups: BTreeMap<(String, BTreeMap<String, i64>), Vec<&NamedSeries>> =
            BTreeMap::new();
        for s in cx.artifacts.series.iter().filter(|s| {
            (p.target.is_empty() || s.source == p.target)
                && matches!(s.kernel, TirKernel::MultiSeriesTable { .. })
        }) {
            let Some(fixed) = s
                .fixed
                .iter()
                .map(|(n, v)| v.value().map(|v| (n.clone(), v)))
                .collect::<Option<BTreeMap<String, i64>>>()
            else {
                continue;
            };
            groups.entry((s.source.clone(), fixed)).or_default().push(s);
        }
        let densities = weyl_hir::query::vacuum_densities(cx.hir());

        let budget_ms =
            p.max_wall_ms
                .unwrap_or(u64::MAX)
                .min(cx.deadline.map_or(u64::MAX, |end| {
                    end.saturating_duration_since(t0).as_millis() as u64
                }));
        let max_mem_bytes = u64::from(cx.budget.max_mem_gb) << 29; // half the session's memory
        let oracle = EdOracle;
        // The sectors the comparison states, and the loops they are stated with. Without a
        // statement the report still names the top Wilson loop.
        let (stated, invalid) = match requested_sectors(&p.sectors) {
            Ok(s) => (s, None),
            Err(reason) => (Vec::new(), Some(reason)),
        };
        let mut loop_names: Vec<String> = stated
            .iter()
            .flat_map(|s| s.loops.keys().cloned())
            .collect();
        if loop_names.is_empty() {
            loop_names.push("W_e^top".to_string());
        }
        loop_names.sort();
        loop_names.dedup();
        let unknown_loop = loop_names.iter().find(|n| named_loop(n).is_none()).cloned();
        let z_loops: Vec<_> = loop_names.iter().filter_map(|n| named_loop(n)).collect();
        let mut verdict = match (size_l, height_w) {
            _ if invalid.is_some() => Verdict::Inconclusive {
                cause: weyl_oracle::InconclusiveCause::MissingInput,
                reason: invalid.unwrap(),
            },
            _ if stated
                .iter()
                .any(|s| !s.particle && s.momentum == Some(Momentum::Pi)) =>
            {
                Verdict::Inconclusive {
                    cause: weyl_oracle::InconclusiveCause::MissingInput,
                    reason: "the vacuum reference has k = 0, requested k = π".into(),
                }
            }
            _ if unknown_loop.is_some() => Verdict::Inconclusive {
                cause: weyl_oracle::InconclusiveCause::SymmetryCoverage,
                reason: format!(
                    "the comparison names the symmetry `{}`, which the oracle cannot construct (known: W_e^top, W_e^bottom)",
                    unknown_loop.unwrap_or_default()
                ),
            },
            _ if groups.is_empty() => Verdict::Inconclusive {
                cause: weyl_oracle::InconclusiveCause::MissingInput,
                reason: format!(
                    "no multi-parameter series of `{}` to compare with exact diagonalization",
                    p.target
                ),
            },
            (Some(_), Some(_)) => Verdict::Pass,
            _ => Verdict::Inconclusive {
                cause: weyl_oracle::InconclusiveCause::MissingInput,
                reason: "the comparison does not state the cylinder size (`on L = …, W = …`)"
                    .to_string(),
            },
        };
        let mut comparisons = Vec::new();
        let mut work = weyl_oracle::protocol::EdWork::default();
        let mut control_us = 0u64;
        let mut control_hits = 0;
        let mut control_runs = 0;
        let mut controls: Vec<serde_json::Value> = Vec::new();
        let mut control_records: Vec<weyl_types::verdict::VerificationRecord> = Vec::new();
        let mut tir_kernels: Vec<TirKernel> = Vec::new();
        let mut matvec_hints: Vec<String> = Vec::new();
        let mut sectors = serde_json::Value::Null;
        let mut observables_done: Vec<String> = Vec::new();
        let mut worst: Option<(f64, f64, Option<u32>)> = None;
        if verdict.is_pass() {
            let (size_l, height_w) = (size_l.expect("checked"), height_w.expect("checked"));
            let n_groups = groups.len() as u64;
            for (index, ((source, fixed), members)) in groups.iter().enumerate() {
                let vars: Vec<SmolStr> = match &members[0].kernel {
                    TirKernel::MultiSeriesTable { vars, .. } => {
                        vars.iter().map(SmolStr::new).collect()
                    }
                    _ => unreachable!("filtered above"),
                };
                let mut observables = Vec::new();
                let mut has_pi = BTreeSet::new();
                let mut hoppings = BTreeMap::<&str, Vec<(&NamedSeries, i32)>>::new();
                for s in members {
                    let quantity = match &s.kind {
                        SeriesKind::VacuumDensity { density, .. } => densities
                            .iter()
                            .find(|d| {
                                d.operator == s.source
                                    && Some(d.name.as_str()) == density.as_deref()
                            })
                            .map(|d| EdQuantity::VacuumDensity {
                                offset: d.offset.clone(),
                            }),
                        SeriesKind::DispersionPoint { momentum, .. } if momentum == "0" => {
                            Some(EdQuantity::Gap {
                                momentum: Momentum::Zero,
                            })
                        }
                        SeriesKind::Hopping {
                            dispersion,
                            delta,
                            row: 0,
                            imaginary: false,
                        } if size_l % 2 == 0 => {
                            hoppings.entry(dispersion).or_default().push((s, *delta));
                            None
                        }
                        SeriesKind::DispersionPoint { dispersion, .. } if size_l % 2 == 0 => {
                            has_pi.insert(dispersion.as_str());
                            Some(EdQuantity::Gap {
                                momentum: Momentum::Pi,
                            })
                        }
                        _ => None,
                    };
                    if let Some(quantity) = quantity {
                        observables.push(EdObservable {
                            name: s.name.clone(),
                            quantity,
                            series: s.kernel.clone(),
                        });
                    }
                }
                // ω(π) = Σ_δ (−1)^δ t_δ tests every hopping amplitude with alternating
                // weights; build it from the amplitudes when the program did not.
                for (dispersion, hops) in hoppings {
                    if has_pi.contains(dispersion) {
                        continue;
                    }
                    let mut terms: BTreeMap<Vec<u32>, Rational> = BTreeMap::new();
                    let mut err = None;

                    for (s, delta) in &hops {
                        let TirKernel::MultiSeriesTable {
                            terms: t, err: e, ..
                        } = &s.kernel
                        else {
                            continue;
                        };

                        err.get_or_insert_with(|| e.clone());
                        let weight = Rational::from_i64(
                            if *delta == 0 { 1 } else { 2 } * if delta % 2 == 0 { 1 } else { -1 },
                        );
                        for (exps, c) in t {
                            let slot = terms.entry(exps.clone()).or_insert_with(Rational::zero);
                            *slot = slot.clone() + c.clone() * weight.clone();
                        }
                    }
                    if let Some(err) = err {
                        let label: Vec<String> =
                            fixed.iter().map(|(n, v)| format!("{n} = {v}")).collect();
                        observables.push(EdObservable {
                            name: format!("{dispersion}(π) @ {}", label.join(", ")),
                            quantity: EdQuantity::Gap {
                                momentum: Momentum::Pi,
                            },
                            series: TirKernel::multi_series(
                                vars.iter().map(SmolStr::to_string).collect(),
                                terms,
                                err,
                            ),
                        });
                    }
                }
                if let Some(k) = stated.iter().find(|s| s.particle).and_then(|s| s.momentum) {
                    observables.retain(
                        |o| !matches!(o.quantity, EdQuantity::Gap { momentum } if momentum != k),
                    );
                    if !observables
                        .iter()
                        .any(|o| matches!(o.quantity, EdQuantity::Gap { .. }))
                    {
                        verdict = Verdict::Inconclusive {
                            cause: weyl_oracle::InconclusiveCause::MissingInput,
                            reason: format!(
                                "no one-particle observable at requested momentum {k:?}"
                            ),
                        };
                        break;
                    }
                }
                let reached = observables
                    .iter()
                    .filter_map(|o| match &o.series {
                        TirKernel::MultiSeriesTable { err, .. } => {
                            total_order(&err.trunc).map(|(_, k)| k)
                        }
                        _ => None,
                    })
                    .min()
                    .unwrap_or(0);
                if p.order.is_some() {
                    for obs in &mut observables {
                        obs.series = through_order(&obs.series, p.order);
                    }
                }
                let rays = match &p.rays {
                    Some(rays) => {
                        let parsed: Option<Vec<Vec<Rational>>> = rays
                            .iter()
                            .map(|r| r.iter().map(|x| x.parse::<Rational>().ok()).collect())
                            .collect();
                        match parsed {
                            Some(r) => r,
                            None => {
                                verdict = Verdict::Inconclusive {
                                    cause: weyl_oracle::InconclusiveCause::MissingInput,
                                    reason: "a ray component is not a rational number".to_string(),
                                };
                                break;
                            }
                        }
                    }
                    None => default_rays(vars.len()),
                };
                // The unreduced control: before the reduction is used at this point of the
                // fixed parameters, its sector energies are checked against the compiled
                // microscopic Hamiltonian on a small ring.
                let control_l = p.control_size.unwrap_or(3);
                if control_l > 0 {
                    let mut at: BTreeMap<SmolStr, Rational> = fixed
                        .iter()
                        .map(|(n, v)| (SmolStr::new(n), Rational::from_i64(*v)))
                        .collect();
                    for v in &vars {
                        at.insert(v.clone(), Rational::new_i64(1, 8).expect("nonzero"));
                    }
                    for (extent, value) in [
                        (&lattice.circumference, control_l),
                        (&lattice.height, height_w),
                    ] {
                        if let Some(Extent::Symbol(s)) = extent {
                            at.insert(s.clone(), Rational::from_i64(i64::from(value)));
                        }
                    }
                    let tick = Instant::now();
                    let sir = weyl_hir::lower_sir_for_expand(cx.hir(), source);
                    let result = if let Some(entry) = cx.ed_controls.iter().find(|entry| {
                        entry.report.size_l == control_l
                            && entry.report.height_w == height_w
                            && entry.at == at
                            && entry.sir == sir
                            && entry.lattice == lattice
                    }) {
                        control_hits += 1;
                        Ok(entry.report.clone())
                    } else {
                        control_runs += 1;
                        crate::control::unreduced_control_for_expand(
                            cx.hir(),
                            Some(source.as_str()),
                            control_l,
                            height_w,
                            &at,
                            None,
                        )
                        .inspect(|report| {
                            if report.max_difference < crate::control::CONTROL_TOLERANCE {
                                cx.ed_controls.push(CachedControl {
                                    sir,
                                    lattice: lattice.clone(),
                                    at,
                                    report: report.clone(),
                                });
                            }
                        })
                    };
                    control_us += tick.elapsed().as_micros() as u64;
                    match result {
                        Ok(report) => {
                            let agrees = report.max_difference < crate::control::CONTROL_TOLERANCE;
                            let max_diff = report.max_difference;
                            controls.push(serde_json::json!({ "at": fixed, "agrees": agrees, "report": report }));
                            if !agrees {
                                let reason = format!(
                                    "the oracle's stabilizer reduction disagrees with the unreduced Hamiltonian on L = {control_l}, W = {height_w} by {max_diff:.2e}; no comparison of the series is made with it"
                                );
                                control_records.push(
                                    Verdict::Inconclusive {
                                        cause: weyl_oracle::InconclusiveCause::MissingInput,
                                        reason: reason.clone(),
                                    }
                                    .to_record(
                                        format!("{source} (L={control_l}, W={height_w})"),
                                        weyl_oracle::VerifierKind::UnreducedControl,
                                        "oracle.ed.unreduced_control",
                                    ),
                                );
                                verdict = Verdict::Inconclusive {
                                    cause: weyl_oracle::InconclusiveCause::MissingInput,
                                    reason,
                                };
                                break;
                            }
                            control_records.push(Verdict::Pass.to_record(
                                format!("{source} (L={control_l}, W={height_w})"),
                                weyl_oracle::VerifierKind::UnreducedControl,
                                "oracle.ed.unreduced_control",
                            ));
                        }
                        Err(e) => {
                            let reason = format!(
                                "the unreduced control on L = {control_l}, W = {height_w} could not run: {e}"
                            );
                            control_records.push(
                                Verdict::Inconclusive {
                                    cause: weyl_oracle::InconclusiveCause::MissingInput,
                                    reason: reason.clone(),
                                }
                                .to_record(
                                    format!("{source} (L={control_l}, W={height_w})"),
                                    weyl_oracle::VerifierKind::UnreducedControl,
                                    "oracle.ed.unreduced_control",
                                ),
                            );
                            verdict = Verdict::Inconclusive {
                                cause: weyl_oracle::InconclusiveCause::MissingInput,
                                reason,
                            };
                            break;
                        }
                    }
                }
                // Publish a matrix-free TIR kernel for small microscopic lattices so
                // `dump-ir --emit tir-json` and `weyl-ffi` can consume the exact lattice
                // Hamiltonian directly.
                let matvec_l = if control_l > 0 { control_l } else { size_l };
                let matvec_max_qubits = if control_l > 0 { 18 } else { 16 };
                let mut matvec_at: BTreeMap<SmolStr, Rational> = fixed
                    .iter()
                    .map(|(n, v)| (SmolStr::new(n), Rational::from_i64(*v)))
                    .collect();
                for v in &vars {
                    matvec_at.insert(v.clone(), Rational::new_i64(1, 8).expect("nonzero"));
                }
                for (extent, value) in [
                    (&lattice.circumference, matvec_l),
                    (&lattice.height, height_w),
                ] {
                    if let Some(Extent::Symbol(s)) = extent {
                        matvec_at.insert(s.clone(), Rational::from_i64(i64::from(value)));
                    }
                }
                let matvec_sir = weyl_hir::lower_sir_for_expand(cx.hir(), source);
                let matvec_role = if control_l > 0 {
                    "unreduced_control"
                } else {
                    "ed_cylinder"
                };
                match weyl_oracle::micro::MicroModel::place(
                    &matvec_sir,
                    &lattice,
                    matvec_l as i32,
                    height_w as i32,
                ) {
                    Ok(m) if m.n_qubits <= matvec_max_qubits => {
                        match EdOracle::build_microscopic_matvec(
                            &matvec_sir,
                            &lattice,
                            matvec_l,
                            height_w,
                            &matvec_at,
                            Precision::F64,
                        ) {
                            Ok(mut kernel) => {
                                if let TirKernel::MatVec { basis, .. } = &mut kernel {
                                    let params: Vec<String> = matvec_at
                                        .iter()
                                        .map(|(k, v)| format!("{k}={v}"))
                                        .collect();
                                    basis.label = format!(
                                        "{} ({matvec_l}x{height_w}; role: {matvec_role}; at: {}; {})",
                                        matvec_sir.name,
                                        params.join(", "),
                                        basis.label
                                    );
                                }
                                tir_kernels.push(kernel);
                            }
                            Err(err) => {
                                matvec_hints.push(format!(
                                    "skipped microscopic MatVec kernel ({matvec_l}x{height_w}, {matvec_role}): {err}"
                                ));
                            }
                        }
                    }
                    Ok(m) => {
                        matvec_hints.push(format!(
                            "skipped microscopic MatVec kernel ({matvec_l}x{height_w}, {matvec_role}): {} qubits exceeds limit {matvec_max_qubits}",
                            m.n_qubits
                        ));
                    }
                    Err(err) => {
                        matvec_hints.push(format!(
                            "skipped microscopic MatVec kernel ({matvec_l}x{height_w}, {matvec_role}): {err}"
                        ));
                    }
                }
                let spent = t0.elapsed().as_millis() as u64;
                // Each group gets an equal share of what is left.
                let share = budget_ms.saturating_sub(spent) / (n_groups - index as u64);
                let claim = Claim::ExactDiagonalization(Box::new(EdClaim {
                    sir: weyl_hir::lower_sir_for_expand(cx.hir(), source),
                    lattice: lattice.clone(),
                    size_l,
                    height_w,
                    vars,
                    fixed: fixed
                        .iter()
                        .map(|(n, v)| (SmolStr::new(n), Rational::from_i64(*v)))
                        .collect(),
                    observables,
                    band: None,
                    rays,
                    t_values: default_t_values(),
                    precision,
                    z_loops: z_loops.clone(),
                }));
                let budget = Budget {
                    max_wall_ms: share,
                    max_mem_bytes,
                    ..Budget::default()
                };
                let (v, report) =
                    oracle.check_cached(&claim, &budget, &mut cx.ed_energies, &mut work);
                if let Some(report) = &report {
                    sectors = sectors_json(&report.sectors);
                    // A comparison in other sectors than the stated ones is not the
                    // comparison the program asks for, whatever its residuals say.
                    if let Some(reason) = sector_mismatch(&stated, &report.sectors) {
                        verdict = Verdict::Inconclusive {
                            cause: weyl_oracle::InconclusiveCause::Comparison,
                            reason,
                        };
                        break;
                    }
                    for o in &report.outcomes {
                        if o.status == RayStatus::Pass && !observables_done.contains(&o.observable)
                        {
                            observables_done.push(o.observable.clone());
                        }
                        if o.status == RayStatus::Fail && worst.is_none() {
                            worst = Some((
                                o.fitted_slope.unwrap_or(f64::NAN),
                                o.expected_slope,
                                o.first_bad_order,
                            ));
                        }
                        comparisons.push(serde_json::json!({
                            "at": fixed,
                            "observable": o.observable,
                            "ray": o.ray,
                            "known_order": o.known_order,
                            "coefficient_coverage":o.coefficient_coverage(p.order),
                            "expected_slope": o.expected_slope,
                            "fitted_slope": o.fitted_slope,
                            "fit_window_t": o.window,
                            "residuals": o.residuals,
                            "status": o.status,
                            "first_bad_order": o.first_bad_order,
                            "note": o.note,
                            "finite_size": format!(
                                "ring of {} cells; conclusive only while the first omitted order stays below it",
                                report.size_l
                            ),
                            "effective_qubits": report.effective_qubits,
                            "lanczos_iterations_max": report.lanczos_iterations_max,
                            "wall_ms": report.wall_ms,
                        }));
                    }
                }
                match comparison_verdict(v, p.order, reached) {
                    Verdict::Pass => {}
                    failure @ Verdict::Fail(_) => {
                        verdict = failure;
                        break;
                    }
                    unknown @ Verdict::Inconclusive { .. } => {
                        if verdict.is_pass() {
                            verdict = unknown;
                        }
                    }
                }
            }
        }
        cx.artifacts
            .push_verdict((oracle.name().to_string(), verdict.clone()));
        cx.artifacts.extend_verifications(control_records);
        cx.artifacts.extend_tir_kernels(tir_kernels);
        let subject = match &verdict {
            Verdict::Fail(d) => d.observable.clone(),
            _ => p.target.clone(),
        };
        let mut vrec = verdict.to_record(
            subject,
            weyl_oracle::VerifierKind::ExactDiagonalization,
            oracle.name(),
        );
        vrec.coverage = Some(format!(
            "finite-size ED rays (L={:?}, W={:?}, precision={precision_name})",
            size_l, height_w
        ));
        cx.artifacts.push_verification(vrec);


        let status = match &verdict {
            Verdict::Pass => "pass",
            Verdict::Fail(_) => "oracle_failed",
            Verdict::Inconclusive { .. } => "inconclusive",
        };
        let (residual_slope, expected_slope, first_bad_order) = match worst {
            Some((s, e, o)) => (Some(s), Some(e), o),
            None => (None, None, None),
        };
        let rec = TelemetryRecord {
            graph_node: None,
            inferred_order: None,
            expansion_scope: None,
            obligations: vec![],
            remarks: vec![],
            verifications: vec![],
            schema: TELEMETRY_SCHEMA.to_string(),
            run_id: cx.run_id.clone(),
            node: Self::NAME.to_string(),
            status: status.to_string(),
            ir: IrStats {
                layer: "TIR".to_string(),
                ..Default::default()
            },
            timing_ms: TimingStats {
                wall_ms: t0.elapsed().as_millis() as u64,
                normalize_ms: 0,
            },
            err: weyl_mcp::err_value(&node.out_err),
            oracle: Some(OracleTelemetry {
                kind: "ed".to_string(),
                verdict: status.to_string(),
                observable: match &verdict {
                    Verdict::Fail(d) => d.observable.clone(),
                    _ => p.target.clone(),
                },
                residual_slope,
                expected_slope,
                first_bad_order,
                sectors: (!sectors.is_null()).then_some(sectors),
                precision: Some(precision_name.to_string()),
                size_l,
                comparisons: (!comparisons.is_empty()).then(|| serde_json::json!(comparisons)),
                ed_work: Some(serde_json::json!({ "spectrum": work, "control_us": control_us, "control_runs": control_runs, "control_hits": control_hits })),
                unreduced_control: (!controls.is_empty()).then(|| serde_json::json!(controls)),
                counterexample: match &verdict {
                    Verdict::Fail(d) => d
                        .counterexample
                        .as_ref()
                        .and_then(|c| serde_json::to_value(c).ok()),
                    _ => None,
                },
            }),
            hints: {
                let mut hints = match &verdict {
                    Verdict::Inconclusive { reason, .. } => vec![reason.clone()],
                    Verdict::Fail(d) => d.hints.clone(),
                    Verdict::Pass => vec![
                        "finite-size residuals agree on the sampled rays; this checks directional series only"
                            .to_string(),
                    ],
                };
                hints.extend(matvec_hints);
                hints
            },
        };
        match verdict {
            Verdict::Fail(mut diag) => {
                node.state = NodeState::Failed;
                cx.telemetry.push(rec);
                // Every comparison made, so the failing one can be read against the rest.
                for c in &comparisons {
                    diag.hints.push(format!(
                        "{} on ray ({}): {} (slope {}, expected {})",
                        c["observable"].as_str().unwrap_or("?"),
                        c["ray"]
                            .as_array()
                            .map(|r| r
                                .iter()
                                .filter_map(|x| x.as_str())
                                .collect::<Vec<_>>()
                                .join(", "))
                            .unwrap_or_default(),
                        c["status"].as_str().unwrap_or("?"),
                        c["fitted_slope"]
                            .as_f64()
                            .map_or("none".to_string(), |s| format!("{s:.2}")),
                        c["expected_slope"],
                    ));
                    if c["status"] == "fail" {
                        diag.hints
                            .push(format!("  (t, |residual|, error): {}", c["residuals"]));
                    }
                }
                PassOutcome::Failed(diag.to_compiler_diagnostic())
            }
            _ => {
                node.state = NodeState::Done;
                PassOutcome::Done {
                    telemetry: Box::new(rec),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn free_fermion_series(shift: Rational, coeff0_delta: Rational) -> NamedSeries {
        let mut coeffs: Vec<Rational> = (0..=4)
            .map(FreeFermionOracle::exact_e0_coeff)
            .collect();
        coeffs[0] = coeffs[0].clone() + coeff0_delta;
        NamedSeries {
            coefficient_coverage: Vec::new(),
            name: "e₀".to_string(),
            source: "H_eff".to_string(),
            fixed: BTreeMap::new(),
            kind: SeriesKind::VacuumDensity {
                density: Some("e₀".to_string()),
                reference_shift: shift,
            },
            kernel: TirKernel::SeriesTable {
                var: "x".to_string(),
                coeffs,
                err: Err::perturbative(Trunc::box_trunc(&[("x", 5)])),
            },
            slice: None,
        }
    }

    #[test]
    fn free_fermion_oracle_rejects_correlated_coeff0_and_reference_shift_mutation() {
        let src = include_str!("../../../../examples/toric_boundary.weyl");
        let checked = crate::CompileSession::from_source("toric.weyl", src).check();
        assert!(!checked.has_errors(), "{:?}", checked.diagnostics);
        let (sir, graph) = weyl_hir::lower_to_sir(&checked.hir);
        let base_node = graph
            .nodes
            .iter()
            .find(|(_, n)| n.pass == FreeFermionOraclePass::NAME)
            .expect("free-fermion oracle node")
            .1
            .clone();
        let params = OracleParams {
            target: "H_eff".to_string(),
            reference: "free fermions".to_string(),
            order: Some(4),
        };

        // 1. Unmutated series with HIR-consistent shift (0) passes.
        let mut cx_ok = PassCx::new(checked.hir.clone(), sir.clone(), SessionBudget::default());
        cx_ok
            .artifacts
            .push_series(free_fermion_series(Rational::zero(), Rational::zero()));
        let mut node_ok = base_node.clone();
        assert!(matches!(
            FreeFermionOraclePass.run(&mut node_ok, &mut cx_ok, &params),
            PassOutcome::Done { .. }
        ));
        assert!(cx_ok.verdicts.iter().all(|(_, v)| v.is_pass()));

        // 2. Correlated mutation: coeff[0] += 1 AND reference_shift += 1 MUST be rejected!
        let mut cx_corr = PassCx::new(checked.hir.clone(), sir.clone(), SessionBudget::default());
        cx_corr
            .artifacts
            .push_series(free_fermion_series(Rational::one(), Rational::one()));
        let mut node_corr = base_node.clone();
        assert!(matches!(
            FreeFermionOraclePass.run(&mut node_corr, &mut cx_corr, &params),
            PassOutcome::Failed(_)
        ));
        assert!(
            cx_corr
                .verdicts
                .iter()
                .any(|(_, v)| matches!(v, Verdict::Fail(d) if d.first_bad_order == Some(0))),
            "{:?}",
            cx_corr.verdicts
        );
        assert!(
            cx_corr
                .verifications
                .iter()
                .any(|r| r.verifier == weyl_oracle::VerifierKind::FreeFermion && r.outcome.is_fail())
        );

        // 3. Tampering with reference_shift alone (while leaving coeff[0] unchanged) is also rejected.
        let mut cx_shift = PassCx::new(checked.hir, sir, SessionBudget::default());
        cx_shift
            .artifacts
            .push_series(free_fermion_series(Rational::one(), Rational::zero()));
        let mut node_shift = base_node;
        assert!(matches!(
            FreeFermionOraclePass.run(&mut node_shift, &mut cx_shift, &params),
            PassOutcome::Failed(_)
        ));
        assert!(cx_shift.verdicts.iter().any(|(_, v)| matches!(
            v,
            Verdict::Fail(d) if d.kind == weyl_oracle::FailureKind::ContractViolated
        )));
    }

    #[test]
    fn free_fermion_oracle_rejects_density_substitution_omission_and_duplicate_hopping() {
        let base = include_str!("../../../../examples/toric_boundary.weyl");
        let src = format!(
            "{base}\ndefine E_alt ≔ −J (2W + 1) L − 2 L\ndefine e₁ ≔ (⟨vac| H_eff |vac⟩ − E_alt) / L\n"
        );
        let checked = crate::CompileSession::from_source("toric_two_densities.weyl", src).check();
        assert!(!checked.has_errors(), "{:?}", checked.diagnostics);
        let (sir, graph) = weyl_hir::lower_to_sir(&checked.hir);
        let base_node = graph
            .nodes
            .iter()
            .find(|(_, n)| n.pass == FreeFermionOraclePass::NAME)
            .expect("free-fermion oracle node")
            .1
            .clone();
        let params = OracleParams {
            target: "H_eff".to_string(),
            reference: "free fermions".to_string(),
            order: Some(4),
        };
        let make_density = |name: &str, density: &str, shift: Rational| -> NamedSeries {
            let mut coeffs: Vec<Rational> =
                (0..=4).map(FreeFermionOracle::exact_e0_coeff).collect();
            coeffs[0] = coeffs[0].clone() + shift.clone();
            NamedSeries {
                coefficient_coverage: Vec::new(),
                name: name.to_string(),
                source: "H_eff".to_string(),
                fixed: BTreeMap::new(),
                kind: SeriesKind::VacuumDensity {
                    density: Some(density.to_string()),
                    reference_shift: shift,
                },
                kernel: TirKernel::SeriesTable {
                    var: "x".to_string(),
                    coeffs,
                    err: Err::perturbative(Trunc::box_trunc(&[("x", 5)])),
                },
                slice: None,
            }
        };
        let make_hopping = |name: &str, dispersion: &str, delta: i32| -> NamedSeries {
            let coeffs: Vec<Rational> = (0..=4)
                .map(|k| FreeFermionOracle::exact_hopping_coeff(delta, k))
                .collect();
            NamedSeries {
                coefficient_coverage: Vec::new(),
                name: name.to_string(),
                source: "H_eff".to_string(),
                fixed: BTreeMap::new(),
                kind: SeriesKind::Hopping {
                    dispersion: dispersion.to_string(),
                    delta,
                    row: 0,
                    imaginary: false,
                },
                kernel: TirKernel::SeriesTable {
                    var: "x".to_string(),
                    coeffs,
                    err: Err::perturbative(Trunc::box_trunc(&[("x", 5)])),
                },
                slice: None,
            }
        };
        let shift_e0 = Rational::zero();
        let shift_e1 = Rational::from_i64(2);

        // 1. Honest pair (e₀, e₁) passes.
        let mut cx_ok = PassCx::new(checked.hir.clone(), sir.clone(), SessionBudget::default());
        cx_ok
            .artifacts
            .push_series(make_density("e₀", "e₀", shift_e0.clone()));
        cx_ok
            .artifacts
            .push_series(make_density("e₁", "e₁", shift_e1.clone()));
        let mut node_ok = base_node.clone();
        assert!(matches!(
            FreeFermionOraclePass.run(&mut node_ok, &mut cx_ok, &params),
            PassOutcome::Done { .. }
        ));
        assert!(cx_ok.verdicts.iter().all(|(_, v)| v.is_pass()));

        // 2. Substitution attack: density A (`e₀`) masquerades as density B (`e₁`)
        //    with `density = Some("e₁")`, `reference_shift = shift(e₁)`, and `coeffs[0] = coeff(e₁)`.
        let mut cx_sub = PassCx::new(checked.hir.clone(), sir.clone(), SessionBudget::default());
        cx_sub
            .artifacts
            .push_series(make_density("e₀", "e₁", shift_e1.clone()));
        cx_sub
            .artifacts
            .push_series(make_density("e₁", "e₁", shift_e1.clone()));
        let mut node_sub = base_node.clone();
        assert!(matches!(
            FreeFermionOraclePass.run(&mut node_sub, &mut cx_sub, &params),
            PassOutcome::Failed(_)
        ));
        assert!(
            cx_sub.verdicts.iter().any(|(_, v)| matches!(
                v,
                Verdict::Fail(d) if d.kind == weyl_oracle::FailureKind::ContractViolated
            )),
            "{:?}",
            cx_sub.verdicts
        );

        // 3. Silent omission of declared density `e₁` is rejected.
        let mut cx_omit = PassCx::new(checked.hir.clone(), sir.clone(), SessionBudget::default());
        cx_omit
            .artifacts
            .push_series(make_density("e₀", "e₀", shift_e0.clone()));
        let mut node_omit = base_node.clone();
        assert!(matches!(
            FreeFermionOraclePass.run(&mut node_omit, &mut cx_omit, &params),
            PassOutcome::Failed(_)
        ));
        assert!(
            cx_omit.verdicts.iter().any(|(_, v)| matches!(
                v,
                Verdict::Fail(d) if d.kind == weyl_oracle::FailureKind::ContractViolated
            )),
            "{:?}",
            cx_omit.verdicts
        );

        // 4. Duplicate hopping `(ω, delta = 1)` is rejected.
        let mut cx_dup = PassCx::new(checked.hir.clone(), sir.clone(), SessionBudget::default());
        cx_dup
            .artifacts
            .push_series(make_density("e₀", "e₀", shift_e0.clone()));
        cx_dup
            .artifacts
            .push_series(make_density("e₁", "e₁", shift_e1.clone()));
        cx_dup.artifacts.push_series(make_hopping("ω.t[1]", "ω", 1));
        cx_dup.artifacts.push_series(make_hopping("ω.t[1]", "ω", 1));
        let mut node_dup = base_node.clone();
        assert!(matches!(
            FreeFermionOraclePass.run(&mut node_dup, &mut cx_dup, &params),
            PassOutcome::Failed(_)
        ));
        assert!(
            cx_dup.verdicts.iter().any(|(_, v)| matches!(
                v,
                Verdict::Fail(d) if d.kind == weyl_oracle::FailureKind::ContractViolated
            )),
            "{:?}",
            cx_dup.verdicts
        );

        // 5. Undeclared hopping dispersion is rejected.
        let mut cx_undec = PassCx::new(checked.hir, sir, SessionBudget::default());
        cx_undec
            .artifacts
            .push_series(make_density("e₀", "e₀", shift_e0));
        cx_undec
            .artifacts
            .push_series(make_density("e₁", "e₁", shift_e1));
        cx_undec
            .artifacts
            .push_series(make_hopping("bogus.t[1]", "bogus", 1));
        let mut node_undec = base_node;
        assert!(matches!(
            FreeFermionOraclePass.run(&mut node_undec, &mut cx_undec, &params),
            PassOutcome::Failed(_)
        ));
        assert!(
            cx_undec.verdicts.iter().any(|(_, v)| matches!(
                v,
                Verdict::Fail(d) if d.kind == weyl_oracle::FailureKind::ContractViolated
            )),
            "{:?}",
            cx_undec.verdicts
        );
    }
}
