use super::*;

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct PcutCoeffsParams {
    #[serde(default = "default_order")]
    pub max_order: u32,
    /// The ΔQ selection rule the plan assumes. It is not a choice: the kernel derives the
    /// rule from the model, and a plan that states a different one is rejected.
    #[serde(default)]
    pub n_set: Option<Vec<i32>>,
    /// The energy quantum `ε₀` the plan assumes; checked against the model like `n_set`.
    #[serde(default)]
    pub energy_quantum: Option<u32>,
}

fn default_order() -> u32 {
    4
}

/// The ΔQ selection rule of the model's perturbation, from the SIR tags derived by the
/// type checker; the Stage A rule when no template carries a fixed-integer rule.
pub fn sir_delta_q(sir: &SirModel) -> Vec<i32> {
    let mut dq: Vec<i32> = sir
        .terms
        .iter()
        .filter(|t| !t.tags.is_unperturbed)
        .flat_map(|t| t.tags.allowed_delta_q.iter().copied())
        .collect();
    dq.sort_unstable();
    dq.dedup();
    if dq.is_empty() { vec![-2, 0, 2] } else { dq }
}

#[derive(Default)]
pub struct PcutCoeffsPass;

impl Pass for PcutCoeffsPass {
    const NAME: &'static str = "pcut.coeffs";
    type Params = PcutCoeffsParams;

    fn run(&self, node: &mut PassNode, cx: &mut PassCx, p: &Self::Params) -> PassOutcome {
        let t0 = Instant::now();
        let name = node.label.strip_suffix("_coeffs").unwrap_or(&node.label);
        let sir = cx.expansion_models.get(name).unwrap_or(&cx.sir);
        if let Some(proof) = cx.rewrites.get(name)
            && let Some(obj) = node.params.as_object_mut()
        {
            obj.insert(
                "rewrite_verified".to_string(),
                serde_json::json!(proof.verified),
            );
            obj.insert(
                "rewrite_rules".to_string(),
                serde_json::json!(proof.rules_applied()),
            );
        }

        // What a plan states about the model is checked, never adopted.
        let derived = sir_delta_q(sir);
        if let Some(n_set) = &p.n_set
            && weyl_series::canonical_delta_q(n_set) != weyl_series::canonical_delta_q(&derived)
        {
            return pcut_failure(
                node,
                DiagCode::E0412,
                format!(
                    "the plan states the selection rule ΔQ ∈ {n_set:?}; the model's is {derived:?}"
                ),
            );
        }
        let mut opts = ExpandOpts {
            max_order: p.max_order,
            allowed_delta_q: derived,
            ..Default::default()
        };
        match expansion_roles(&cx.hir, name)
            .map(|roles| weyl_series::cluster::energy_quantum(sir, &cx.hir.lattice, &roles))
        {
            Some(Ok(eps)) => {
                if let Some(stated) = p.energy_quantum
                    && i64::from(stated) != eps
                {
                    return pcut_failure(
                        node,
                        DiagCode::E0412,
                        format!(
                            "the plan states the energy quantum ε₀ = {stated}; the model's is {eps}"
                        ),
                    );
                }
                if let Ok(eps) = u32::try_from(eps) {
                    opts.energy_quantum = eps;
                }
            }
            // No strip to read ε₀ from: a stated value cannot be confirmed.
            _ if p.energy_quantum.is_some() => {
                return pcut_failure(
                    node,
                    DiagCode::E0412,
                    "the plan states an energy quantum, but the model has no evaluable expansion to derive it from".to_string(),
                );
            }
            _ => {}
        }
        let (tables, _) = cx.tables.get(
            &opts.allowed_delta_q,
            opts.max_order,
            coefficient_cache_dir().as_deref(),
        );
        let plan = tables.plan(sir, &opts);
        node.state = NodeState::Done;
        let mut rec = TelemetryRecord::done(
            &cx.run_id,
            Self::NAME,
            &node.out_err,
            t0.elapsed().as_millis() as u64,
        );
        rec.ir = IrStats {
            layer: "SIR".to_string(),
            terms_peak: plan.estimated_sequences,
            bytes_peak: 0,
            spill_bytes: 0,
            clusters: plan.n_clusters as u32,
        };
        PassOutcome::Done {
            telemetry: Box::new(rec),
        }
    }
}
