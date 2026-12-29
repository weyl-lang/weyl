//! Exact instance calculations for the finite honeycomb string-net model
//! [`weyl_models::string_net_model`] reads.
use std::fmt::Write;

use weyl_group::FinGroup;
use weyl_hir::hir::{FSymbolEntry, HirModule};
use weyl_num::Cyclotomic;
use weyl_syntax::{DiagCode, Diagnostic, Span};
use weyl_topo::string_net::{StringNet, StringNetReport};
use weyl_types::{FusionCat, FusionCatRef};

#[derive(Debug, Clone, Default)]
pub struct StringNetProgram {
    pub contractions: weyl_lean::fusion::Contractions,
    pub category: Option<weyl_topo::FusionData>,
    pub active: bool,
    pub report: Option<StringNetReport>,
    pub diagnostics: Vec<Diagnostic>,
    pub model_name: String,
    pub adjacent_configurations: usize,
}

fn error(code: DiagCode, span: Span, text: impl Into<String>) -> Diagnostic {
    Diagnostic::error(code, text.into()).with_primary_label(span, "string-net model")
}

pub(crate) fn category(
    category: &FusionCatRef,
    f_symbols: &[FSymbolEntry],
) -> Result<StringNet, String> {
    let FusionCatRef::Known(category) = category else {
        return Err("expected fusion category Fibonacci, Ising, Semion, Rep(S3), or Vec(G)".into());
    };
    if let FusionCat::Vec(group) = category
        && FinGroup::named(group).is_some_and(|g| g.order > 3)
    {
        return Err("explicit string-net sectors currently have a budget of three simple labels; use a smaller group".into());
    }
    let mut net = weyl_symtft::string_net(category)?;
    for entry in f_symbols {
        let labels: Vec<_> = entry
            .labels
            .iter()
            .map(|name| {
                net.category
                    .resolve_simple(name.as_str())
                    .ok_or_else(|| format!("unknown simple {name}"))
            })
            .collect::<Result<_, _>>()?;
        if labels.len() != 6 {
            return Err("an F-symbol needs four objects and two intermediate channels".into());
        }
        let category = net
            .category
            .with_f_symbol(
                (
                    [labels[0], labels[1], labels[2], labels[3]],
                    (labels[4], 0, 0),
                    (labels[5], 0, 0),
                ),
                Cyclotomic::from_rational(net.category.n, entry.value.clone()),
            )
            .map_err(|e| e.to_string())?;
        // Loop values and vertex rotations are re-derived from the edited associator.
        net = StringNet::new(category).map(|edited| edited.with_metric(net.metric))?;
    }
    Ok(net)
}

/// Run the torus calculation of the string-net model of a module.
pub fn analyze(declared: &HirModule) -> StringNetProgram {
    let weyl_hir::ModelFamily::StringNet(model) = &declared.family else {
        return StringNetProgram::default();
    };
    if !model.active {
        return StringNetProgram::default();
    };
    let mut out = StringNetProgram {
        active: true,
        ..Default::default()
    };
    let Some(levin_wen) = &model.hamiltonian else {
        return out;
    };
    let net = match category(&levin_wen.category, &levin_wen.f_symbols) {
        Ok(net) => net,
        Err(e) => {
            out.diagnostics
                .push(error(DiagCode::E0370, levin_wen.category_span, e));
            return out;
        }
    };
    let span = levin_wen.span;
    out.model_name = levin_wen.name.to_string();
    match net.torus_and_patch_contractions(
        levin_wen.circumference,
        levin_wen.height,
        out.contractions.record_steps(net.category.n),
    ) {
        Ok((report, adjacent)) => {
            out.adjacent_configurations = adjacent;
            for (expected, claim_span) in &levin_wen.degeneracies {
                if report.ground_state_degeneracy != Cyclotomic::from_i64(net.category.n, *expected)
                {
                    out.diagnostics.push(
                        weyl_syntax::ClaimFailure::Refuted(DiagCode::E0341)
                            .diagnostic(format!(
                                "ground-space trace is {}, not {expected}",
                                report.ground_state_degeneracy
                            ))
                            .with_primary_label(*claim_span, "string-net model"),
                    );
                }
            }
            out.report = Some(report);
        }
        Err(e) => out.diagnostics.push(error(DiagCode::E0371, span, e)),
    }
    out.category = Some(net.category);
    out
}

pub fn render(program: &StringNetProgram) -> String {
    let Some(report) = &program.report else {
        return String::new();
    };
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{} : H = −Σ_v Q_v − Σ_p B_p, exact string-net Hamiltonian",
        program.model_name
    );
    let _ = writeln!(
        out,
        "honeycomb torus: {} vertices, {} edges, {} plaquettes",
        report.vertices, report.edges, report.plaquettes
    );
    let _ = writeln!(
        out,
        "B_p = Σ_s d_s B_p^s / Σ_s d_s d_s̄; each B_p^s is the six-F contraction with vertex projectors"
    );
    let _ = writeln!(
        out,
        "projectors: idempotent; Hermiticity: configuration diagonal metric, exact cyclotomic arithmetic"
    );
    let _ = writeln!(
        out,
        "19-edge adjacent patch: {} admissible configurations, commutator = 0",
        program.adjacent_configurations
    );
    let _ = writeln!(
        out,
        "torus: {} admissible states, {} adjacent pairs checked",
        report.allowed_states, report.adjacent_pairs
    );
    let _ = writeln!(
        out,
        "GSD = tr(∏_v Q_v ∏_p B_p) = {}",
        report.ground_state_degeneracy
    );
    out
}
