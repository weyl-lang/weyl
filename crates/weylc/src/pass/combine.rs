//! Evaluate a named linear combination of the real scalar series published by
//! upstream expansions. Never zero-pad beyond the shortest known prefix.

use super::*;

#[derive(Default)]
pub(super) struct CombinePass;

#[derive(Serialize, Deserialize, JsonSchema)]
pub(super) struct CombineParams {
    // Derived from the source, never adjustable by a schedule.
    #[schemars(skip)]
    inputs: BTreeMap<String, Rational>,
}

impl Pass for CombinePass {
    const NAME: &'static str = "series.combine";
    type Params = CombineParams;

    fn run(&self, node: &mut PassNode, cx: &mut PassCx, p: &Self::Params) -> PassOutcome {
        let start = Instant::now();
        let mut err = cx
            .hir
            .types
            .named_types
            .get(&node.label)
            .map(|t| t.err.clone())
            .unwrap_or_else(Err::exact);
        let mut context = None;
        let mut result = Vec::new();
        let pending = |node: &mut PassNode, why: String| {
            node.state = NodeState::Pending;
            PassOutcome::NeedsMore {
                hint: format!("cannot compute `{}`: {why}", node.label),
            }
        };
        for (name, factor) in &p.inputs {
            let mut tables = cx
                .series
                .iter()
                .filter(|s| s.name == *name && s.slice.is_none());
            let Some(input) = tables.next() else {
                return pending(node, format!("missing the series of `{name}`"));
            };
            let imaginary = format!("{name}.im");
            if tables.next().is_some() || cx.series.iter().any(|s| s.name == imaginary) {
                return pending(node, format!("expected one real series for `{name}`"));
            }
            let TirKernel::SeriesTable {
                var,
                coeffs,
                err: input_err,
            } = &input.kernel
            else {
                return pending(node, format!("expected a univariate table for `{name}`"));
            };
            let signature = (var, &input.fixed, input.kind.dimension());
            if let Some(first) = context {
                if signature != first {
                    return pending(
                        node,
                        format!(
                            "the variable, fixed parameters or physical dimension of `{name}` differ from the other inputs"
                        ),
                    );
                }
                result.truncate(coeffs.len());
            } else {
                context = Some(signature);
                result.resize(coeffs.len(), Rational::zero());
            }
            for (out, coefficient) in result.iter_mut().zip(coeffs) {
                *out = &*out + &(factor * coefficient);
            }
            err.trunc = err.trunc.join(&input_err.trunc);
            err.epi = err.epi.join(&input_err.epi);
        }
        let Some((var, fixed, dimension)) = context else {
            return pending(node, "no inputs".into());
        };
        if let Some(first_unknown) = err.trunc.total_order() {
            result.truncate(first_unknown as usize);
        }
        if result.is_empty() {
            return pending(node, "no common known order".into());
        }
        let kernel = TirKernel::SeriesTable {
            var: var.clone(),
            coeffs: result,
            err: err.clone(),
        };
        let fixed = fixed.clone();
        cx.artifacts.push_tir_kernel(kernel.clone());
        cx.artifacts.push_series(NamedSeries {
            coefficient_coverage: Vec::new(),
            name: node.label.to_string(),
            source: node.label.to_string(),
            fixed,
            kind: SeriesKind::Combination {
                inputs: p.inputs.clone(),
                dimension,
            },
            kernel,
            slice: None,
        });
        node.state = NodeState::Done;
        node.out_err = err;
        let mut telemetry = TelemetryRecord::done(
            &cx.run_id,
            Self::NAME,
            &node.out_err,
            start.elapsed().as_millis() as u64,
        );
        telemetry.ir.layer = "TIR".into();
        PassOutcome::Done {
            telemetry: Box::new(telemetry),
        }
    }
}
