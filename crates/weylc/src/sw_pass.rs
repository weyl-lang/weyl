//! Schrieffer–Wolff in the pass pipeline:
//!
//! * `sw.expand` runs `weyl_series::sw` on the fermion cluster model the front end put
//!   in the SIR and records the effective Hamiltonian;
//! * `oracle.sw_spectrum` hands that result, as plain term lists, to the independent
//!   reference in `weyl-oracle`.

use std::time::Instant;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use weyl_canonical::{CRational, FermiPoly, FermiWord, OperatorAlgebra};
use weyl_hir::{EffectiveHamiltonian, FermiSwModel, FermiTerm, NodeState, PassNode};
use weyl_mcp::{OracleTelemetry, TelemetryRecord};
use weyl_oracle::Verdict;
use weyl_series::sw::{SwError, SwOptions, SwProblem, schrieffer_wolff};
use weyl_syntax::{DiagCode, Diagnostic};
use weyl_types::Err;

use crate::pass::{Pass, PassCx, PassOutcome};

fn to_poly(terms: &[FermiTerm]) -> FermiPoly {
    let mut out = FermiPoly::zero();
    for term in terms {
        let mut op = FermiPoly::scalar(CRational::new(term.re.clone(), term.im.clone()));
        for &m in &term.create {
            op = op.mul(&FermiPoly::create(m));
        }
        for &m in &term.annihilate {
            op = op.mul(&FermiPoly::annihilate(m));
        }
        out = out.add(&op);
    }
    out
}

fn to_terms(poly: &FermiPoly) -> Vec<FermiTerm> {
    poly.terms()
        .map(|(word, c): (&FermiWord, &CRational)| FermiTerm {
            re: c.re.clone(),
            im: c.im.clone(),
            create: word.creators().to_vec(),
            annihilate: word.annihilators().to_vec(),
        })
        .collect()
}

/// Parameters of `sw.expand`: how far to go and how large an operator may grow. Neither
/// can change a coefficient.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct SwExpandParams {
    #[serde(default)]
    pub method: String,
    /// Highest total degree kept; default and upper limit: the order the program asks for.
    #[serde(default)]
    pub order: Option<u32>,
    #[serde(default)]
    pub modes: Option<u32>,
    /// Abort when an intermediate operator exceeds this many normal-ordered terms.
    #[serde(default)]
    pub max_terms: Option<usize>,
}

pub struct SwExpandPass;

fn model_for<'a>(cx: &'a PassCx, label: &str) -> Option<&'a FermiSwModel> {
    cx.sir.fermi.iter().find(|m| m.name == label)
}

impl Pass for SwExpandPass {
    const NAME: &'static str = "sw.expand";
    type Params = SwExpandParams;

    fn run(&self, node: &mut PassNode, cx: &mut PassCx, p: &Self::Params) -> PassOutcome {
        let t0 = Instant::now();
        let Some(model) = model_for(cx, node.label.as_str()).cloned() else {
            node.state = NodeState::Failed;
            return PassOutcome::Failed(Diagnostic::error(
                DiagCode::E0412,
                format!("no fermion cluster model for `{}` in the SIR", node.label),
            ));
        };
        // A plan may stop early, never go beyond what the program's type promises.
        let order = p.order.map_or(model.order, |o| o.clamp(1, model.order));
        let problem = SwProblem {
            h0: to_poly(&model.h0),
            perturbations: model
                .perturbations
                .iter()
                .map(|(name, terms)| (name.clone(), to_poly(terms)))
                .collect(),
        };
        let mut opts = SwOptions {
            order,
            ..SwOptions::default()
        };
        if let Some(max) = p.max_terms {
            opts.max_terms = max;
        }
        let result = match schrieffer_wolff(&problem, &opts) {
            Ok(r) => r,
            Err(err) => {
                node.state = NodeState::Failed;
                let code = match err {
                    SwError::NotHermitian { .. } => DiagCode::E0301,
                    SwError::Budget { .. } => DiagCode::E0330,
                    _ => DiagCode::E0412,
                };
                return PassOutcome::Failed(
                    Diagnostic::error(code, format!("Schrieffer–Wolff expansion of `{}`: {err}", node.label))
                        .with_help(match err {
                            SwError::IrrationalSpectrum { .. } => {
                                "choose couplings of H₀ whose level differences are rational"
                            }
                            SwError::Budget { .. } => "lower the order or raise `max_terms`",
                            _ => "see the premises of T-SW",
                        }),
                );
            }
        };
        let terms_peak = result.h_eff.values().map(|op| op.n_terms()).max().unwrap_or(0);
        let effective = EffectiveHamiltonian {
            name: model.name.clone(),
            vars: result.vars.clone(),
            order,
            modes: model.modes.clone(),
            terms: result
                .h_eff
                .iter()
                .map(|(e, op)| (e.clone(), to_terms(op)))
                .collect(),
            transfers: result
                .transfers
                .iter()
                .map(|ts| ts.iter().map(ToString::to_string).collect())
                .collect(),
        };
        // The node's tag is the remainder actually left: O(order + 1) in the parameters.
        node.out_err = Err::perturbative(result.trunc());
        if let Some(obj) = node.params.as_object_mut() {
            obj.insert("order".into(), serde_json::json!(order));
            obj.insert("energy_transfers".into(), serde_json::json!(effective.transfers));
        }
        cx.effective.retain(|e| e.name != effective.name);
        cx.effective.push(effective);
        node.state = NodeState::Done;
        let mut rec = TelemetryRecord::done(
            &cx.run_id,
            Self::NAME,
            &node.out_err,
            t0.elapsed().as_millis() as u64,
        );
        rec.ir.layer = "SIR".to_string();
        rec.ir.terms_peak = terms_peak as u64;
        rec.ir.clusters = 1;
        PassOutcome::Done { telemetry: rec }
    }
}

/// Parameters of `oracle.sw_spectrum` (those of every comparison).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct SwOracleParams {
    #[serde(default)]
    pub target: String,
    #[serde(default)]
    pub reference: String,
    #[serde(default)]
    pub raw: String,
}

pub struct SwSpectrumOraclePass;

impl Pass for SwSpectrumOraclePass {
    const NAME: &'static str = "oracle.sw_spectrum";
    type Params = SwOracleParams;

    fn run(&self, node: &mut PassNode, cx: &mut PassCx, p: &Self::Params) -> PassOutcome {
        let t0 = Instant::now();
        let (Some(model), Some(effective)) = (
            model_for(cx, &p.target),
            cx.effective.iter().find(|e| e.name == p.target),
        ) else {
            node.state = NodeState::Pending;
            return PassOutcome::NeedsMore {
                hint: format!("`{}` has not been expanded yet; run `sw.expand` first", p.target),
            };
        };
        let (verdict, report) = weyl_oracle::sw::check_sw_spectrum(model, effective);
        let status = match &verdict {
            Verdict::Pass => "pass",
            Verdict::Fail(_) => "fail",
            Verdict::Inconclusive { .. } => "inconclusive",
        };
        let first_bad_order = match &verdict {
            Verdict::Fail(d) => d.first_bad_order,
            _ => None,
        };
        let mut rec = TelemetryRecord::done(
            &cx.run_id,
            Self::NAME,
            &node.out_err,
            t0.elapsed().as_millis() as u64,
        );
        rec.status = status.to_string();
        rec.oracle = Some(OracleTelemetry {
            kind: "sw_spectrum".to_string(),
            verdict: status.to_string(),
            observable: p.target.clone(),
            residual_slope: None,
            expected_slope: None,
            first_bad_order,
            sectors: Some(serde_json::json!({
                "blocks": report.blocks,
                "largest_block": report.largest_block,
            })),
            precision: Some(format!("exact modulo {} prime(s)", report.primes)),
            size_l: None,
            comparisons: Some(serde_json::json!({
                "count": report.comparisons,
                "trace_powers": report.powers,
                "rays": report.rays,
            })),
            unreduced_control: None,
        });
        match &verdict {
            Verdict::Fail(d) => rec.hints.push(d.message.clone()),
            Verdict::Inconclusive { reason } => rec.hints.push(reason.clone()),
            Verdict::Pass => {}
        }
        cx.verdicts.push((Self::NAME.to_string(), verdict.clone()));
        if let Verdict::Fail(diag) = verdict {
            node.state = NodeState::Failed;
            return PassOutcome::Failed(diag.to_compiler_diagnostic());
        }
        node.state = NodeState::Done;
        PassOutcome::Done { telemetry: rec }
    }
}

/// Render an effective Hamiltonian for `weylc run`, one line per parameter monomial.
pub fn format_effective(effective: &EffectiveHamiltonian) -> String {
    let mut out = String::new();
    for (exponent, terms) in &effective.terms {
        let body: Vec<String> = terms
            .iter()
            .map(|t| {
                let op = t.format_operator(&effective.modes);
                match (t.format_coeff().as_str(), op.as_str()) {
                    (c, "1") => c.to_string(),
                    ("1", _) => op,
                    ("-1", _) => format!("−{op}"),
                    (c, _) => format!("{c} {op}"),
                }
            })
            .collect();
        let mut line = body.join(" + ").replace("+ −", "− ").replace("+ -", "− ");
        if let Some(rest) = line.strip_prefix('-') {
            line = format!("−{rest}");
        }
        out.push_str(&format!("  {} · [{line}]\n", effective.format_monomial(exponent)));
    }
    out
}
