//! Schrieffer–Wolff in the pass pipeline:
//!
//! * `sw.expand` runs `weyl_series::sw` on the fermion cluster model the front end put
//!   in the SIR and records the effective Hamiltonian;
//! * `oracle.sw_spectrum` hands that result, as plain term lists, to the independent
//!   reference in `weyl-oracle`.

use std::time::Instant;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use weyl_canonical::{CRational, FermiPoly, OperatorAlgebra};
use weyl_hir::{
    EffectiveHamiltonian, FermiSwModel, NodeState, PassNode, ReducedForm, fermi_poly as to_poly,
    fermi_terms, format_fermi_terms, mixed_poly, mixed_terms,
};
use weyl_mcp::{OracleTelemetry, TelemetryRecord};
use weyl_num::Rational;
use weyl_oracle::Verdict;
use weyl_series::sw::{
    OrbitFrame, SwError, SwOptions, SwProblem, SwResult, schrieffer_wolff, schrieffer_wolff_in,
};
use weyl_syntax::{DiagCode, Diagnostic};
use weyl_types::Err;

use crate::pass::{Pass, PassCx, PassOutcome};

type Character = Vec<CRational>;

/// `H_eff` order by order in a basis of Hermitian operators of definite symmetry.
///
/// Each perturbation `V_j` transforms by a one-dimensional representation `χ_j` of the
/// group (the front end checked it) and `H₀` is invariant, so the order `e` transforms by
/// `χ^e = Π_j χ_j^{e_j}` and lands in the operators of that character. The candidates
/// for character `ψ` are the Hermitian parts of `|G|⁻¹ Σ_g ψ(g)* g·w` for the monomials
/// `w` of the orders of character `ψ` in `spanning`: `H_eff` itself, or its seeds when
/// the expansion ran on orbit representatives (one monomial per orbit spans the same
/// projections). The coordinates are always taken of the full `h_eff`.
///
/// `ground` is the bound on `P₀`, computed from the group before the expansion: the
/// invariants `H_eff` uses may span at most that many operators there, and the operators
/// of character `ψ` at most `|G|⁻¹ Σ_g ψ(g)* |χ_{P₀}(g)|²`, which may be zero.
fn reduce(
    model: &FermiSwModel,
    symmetry: &weyl_hir::ClusterSymmetry,
    h_eff: &std::collections::BTreeMap<Vec<u8>, FermiPoly>,
    spanning: &std::collections::BTreeMap<Vec<u8>, FermiPoly>,
    ground: Option<&GroundBound>,
) -> Result<ReducedForm, String> {
    let group = symmetry.group()?;
    let trivial: Character = vec![CRational::one(); group.order()];
    let chis = model
        .perturbations
        .iter()
        .map(|(name, terms)| {
            weyl_rep::character_of(&group, &to_poly(terms)).ok_or_else(|| {
                format!("the perturbation in `{name}` does not transform by a one-dimensional representation")
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let grade = |e: &[u8]| -> Character {
        let mut out = trivial.clone();
        for (chi, k) in chis.iter().zip(e) {
            for _ in 0..*k {
                out = out.iter().zip(chi).map(|(a, b)| a * b).collect();
            }
        }
        out
    };
    // One span per character; the trivial one first.
    let mut characters: Vec<Character> = vec![trivial.clone()];
    let mut bases: Vec<weyl_rep::InvariantBasis<weyl_canonical::FermiWord>> =
        vec![weyl_rep::InvariantBasis::default()];
    let slot = |chi: Character,
                characters: &mut Vec<Character>,
                bases: &mut Vec<weyl_rep::InvariantBasis<_>>| {
        characters
            .iter()
            .position(|c| *c == chi)
            .unwrap_or_else(|| {
                characters.push(chi);
                bases.push(weyl_rep::InvariantBasis::default());
                characters.len() - 1
            })
    };
    for (e, op) in spanning {
        let i = slot(grade(e), &mut characters, &mut bases);
        for (word, _) in op.terms() {
            for c in [CRational::one(), CRational::i()] {
                let t = FermiPoly::monomial(word.clone(), c);
                let h = t.add(&t.adjoint()).scale(&CRational::ratio(1, 2));
                bases[i].insert(&weyl_rep::project(&group, &h, &characters[i]));
            }
        }
    }
    let mut coords_by_order = Vec::new();
    for (e, op) in h_eff {
        let i = slot(grade(e), &mut characters, &mut bases);
        let coords = bases[i].coordinates(op).map_err(|rest| {
            format!(
                "the order {e:?} of H_eff does not transform by {} under `{}` (remainder with {} terms)",
                weyl_rep::character_label(&group, &characters[i]),
                symmetry.group,
                rest.n_terms()
            )
        })?;
        coords_by_order.push((e.clone(), i, coords));
    }
    // Keep the operators H_eff uses, each scaled so its leading coefficient is 1.
    let mut kept: Vec<(usize, usize, FermiPoly, Rational)> = Vec::new();
    for (i, basis) in bases.iter().enumerate() {
        for (k, op) in basis.elements().into_iter().enumerate() {
            if coords_by_order
                .iter()
                .all(|(_, j, c)| *j != i || c[k].is_zero())
            {
                continue;
            }
            let lead = op
                .terms()
                .next()
                .map(|(_, c)| {
                    if c.re.is_zero() {
                        c.im.abs()
                    } else {
                        c.re.abs()
                    }
                })
                .unwrap_or_else(Rational::one);
            let inv = lead.inv().map_err(|e| e.to_string())?;
            kept.push((i, k, op.scale(&CRational::real(inv)), lead));
        }
    }
    let coefficients = coords_by_order
        .iter()
        .map(|(e, i, coords)| {
            let row = kept
                .iter()
                .enumerate()
                .filter(|(_, (j, k, _, _))| j == i && !coords[*k].is_zero())
                .map(|(n, (_, k, _, lead))| (n, &coords[*k] * lead))
                .collect();
            (e.clone(), row)
        })
        .collect();
    let of_character = |i: usize| -> Vec<FermiPoly> {
        kept.iter()
            .filter(|(j, ..)| *j == i)
            .map(|(_, _, op, _)| op.clone())
            .collect()
    };
    let ground_space = match ground {
        None => None,
        Some(bound) => {
            let used = weyl_rep::fock::rank_on(&of_character(0), &bound.states);
            if used as u64 > bound.allowed {
                return Err(format!(
                    "H_eff uses {used} independent invariants on P₀ but the symmetry allows only {}",
                    bound.allowed
                ));
            }
            let mut covariant = Vec::new();
            for (i, chi) in characters.iter().enumerate().skip(1) {
                let label = weyl_rep::character_label(&group, chi);
                let allowed = match &bound.doublets {
                    Some(d) => {
                        weyl_rep::spin::spin_covariant_dimension(d, &group, &bound.states, chi)?
                    }
                    None => weyl_rep::fock::covariant_dimension(&group, &bound.states, chi)?,
                };
                let used = weyl_rep::fock::rank_on(&of_character(i), &bound.states);
                if used as u64 > allowed {
                    return Err(format!(
                        "H_eff uses {used} independent operators of {label} on P₀ but the symmetry allows only {allowed}"
                    ));
                }
                let orders = coords_by_order
                    .iter()
                    .filter(|(_, j, _)| *j == i)
                    .map(|(e, ..)| e.clone())
                    .collect();
                covariant.push(weyl_hir::CovariantCouplings {
                    label,
                    allowed,
                    used,
                    orders,
                });
            }
            Some(weyl_hir::GroundSpaceCouplings {
                states: bound.states.len(),
                allowed: bound.allowed,
                used,
                spin: bound.spin.clone(),
                covariant,
            })
        }
    };
    Ok(ReducedForm {
        group: symmetry.group.clone(),
        group_order: group.order(),
        basis: kept.iter().map(|(_, _, op, _)| fermi_terms(op)).collect(),
        labels: kept
            .iter()
            .map(|(i, ..)| match i {
                0 => String::new(),
                _ => weyl_rep::character_label(&group, &characters[*i]),
            })
            .collect(),
        coefficients,
        ground_space,
        seed_peak: None,
    })
}

/// The expansion on orbit representatives of the model's group when its elements map
/// monomials to monomials (signed permutations, phases); full operators otherwise, and
/// when `H₀` is not invariant or a perturbation does not transform by a one-dimensional
/// representation (the claims, not the expansion, report that).
fn expand(
    model: &FermiSwModel,
    problem: &SwProblem<weyl_canonical::FermiWord>,
    opts: &SwOptions,
) -> Result<SwResult<weyl_canonical::FermiWord>, SwError> {
    let group = model.symmetry.as_ref().and_then(|sym| sym.group().ok());
    let monomial = |g: &weyl_rep::SymmetryGroup<weyl_canonical::FermiWord>| {
        !g.has_antilinear()
            && g.elements
                .iter()
                .all(|a| a.moved().all(|m| a.image(m).n_terms() == 1))
    };
    if let Some(group) = group.filter(|g| g.order() > 1 && monomial(g)) {
        let frame = OrbitFrame::new(group.order(), |g, w: &weyl_canonical::FermiWord| {
            group.elements[g].apply(&FermiPoly::monomial(w.clone(), CRational::one()))
        });
        match schrieffer_wolff_in(&frame, problem, opts) {
            Err(SwError::NotInvariant { .. } | SwError::NotCovariant { .. }) => {}
            other => return other,
        }
    }
    schrieffer_wolff(problem, opts)
}

/// What the symmetry allows on the ground space `P₀` of `H₀`, before the expansion.
struct GroundBound {
    states: Vec<u64>,
    /// `dim End_G(P₀)`, or `dim End_{SU(2) × H}(P₀)` with spin rotations.
    allowed: u64,
    spin: Option<(smol_str::SmolStr, String)>,
    /// The spin doublets, when `allowed` counts SU(2)-invariant couplings.
    doublets: Option<weyl_rep::spin::Doublets>,
}

/// `P₀` (when `H₀` is diagonal in the occupation basis) and the number of couplings the
/// symmetry allows there: from the character of the finite group, refined by the SU(2)
/// multiplets when the model has spin rotations.
fn ground_space_bound(model: &FermiSwModel) -> Option<GroundBound> {
    let group = match &model.symmetry {
        Some(sym) => Some(sym.group().ok()?),
        None => None,
    };
    let states = weyl_rep::fock::ground_space(&to_poly(&model.h0), model.modes.len() as u32)?;
    if let Some(spin) = &model.spin {
        let doublets = weyl_rep::spin::Doublets(spin.doublets.clone());
        if let Ok(content) = weyl_rep::spin::spin_content(&doublets, group.as_ref(), &states) {
            return Some(GroundBound {
                states,
                allowed: content.commutant,
                spin: Some((spin.group.clone(), content.decomposition())),
                doublets: Some(doublets),
            });
        }
    }
    let allowed = weyl_rep::fock::commutant_dimension(group.as_ref()?, &states).ok()?;
    Some(GroundBound {
        states,
        allowed,
        spin: None,
        doublets: None,
    })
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

fn bose_of(term: &weyl_hir::FermiTerm) -> Vec<(u32, u16, u16)> {
    term.bose
        .iter()
        .map(|b| (b.mode, b.create, b.annihilate))
        .collect()
}

/// Export scalar coefficient functions together with the operators they multiply.
/// Reduced Hermitian bases use one real kernel per basis element. Without a
/// reduction, real and imaginary monomial components form the operator basis.
fn coefficient_kernels(effective: &EffectiveHamiltonian, err: &Err) -> Vec<weyl_tir::TirKernel> {
    use std::collections::BTreeMap;
    use weyl_tir::{FermionMonomial, FermionOperator, TirKernel};
    let vars: Vec<String> = effective.vars.iter().map(ToString::to_string).collect();
    let make =
        |label: String, operator: Vec<FermionMonomial>, coefficients: Vec<(Vec<u32>, Rational)>| {
            let TirKernel::MultiSeriesTable { vars, terms, err } =
                TirKernel::multi_series(vars.clone(), coefficients, err.clone())
            else {
                unreachable!()
            };
            TirKernel::OperatorSeries {
                operator: FermionOperator {
                    source: effective.name.to_string(),
                    label,
                    modes: effective.modes.iter().map(ToString::to_string).collect(),
                    bose_modes: effective
                        .bose_modes
                        .iter()
                        .map(ToString::to_string)
                        .collect(),
                    terms: operator,
                },
                vars,
                terms,
                err,
            }
        };
    if let Some(reduced) = &effective.reduced {
        return reduced
            .basis
            .iter()
            .enumerate()
            .map(|(index, basis)| {
                let coefficients = reduced
                    .coefficients
                    .iter()
                    .flat_map(|(exponent, row)| {
                        row.iter()
                            .filter(move |(i, _)| *i == index)
                            .map(|(_, value)| {
                                (
                                    exponent.iter().map(|e| u32::from(*e)).collect(),
                                    value.clone(),
                                )
                            })
                    })
                    .collect();
                let operator = basis
                    .iter()
                    .map(|term| FermionMonomial {
                        create: term.create.clone(),
                        annihilate: term.annihilate.clone(),
                        bose: bose_of(term),
                        re: term.re.clone(),
                        im: term.im.clone(),
                    })
                    .collect();
                make(format!("reduced_{index}"), operator, coefficients)
            })
            .collect();
    }
    type MonomialComponent = (Vec<u32>, Vec<u32>, Vec<(u32, u16, u16)>, bool);
    type Coefficients = Vec<(Vec<u32>, Rational)>;
    let mut basis: BTreeMap<MonomialComponent, Coefficients> = BTreeMap::new();
    for (exponent, terms) in &effective.terms {
        for term in terms {
            for (imaginary, coefficient) in [(false, &term.re), (true, &term.im)] {
                if !coefficient.is_zero() {
                    basis
                        .entry((
                            term.create.clone(),
                            term.annihilate.clone(),
                            bose_of(term),
                            imaginary,
                        ))
                        .or_default()
                        .push((
                            exponent.iter().map(|e| u32::from(*e)).collect(),
                            coefficient.clone(),
                        ));
                }
            }
        }
    }
    basis
        .into_iter()
        .enumerate()
        .map(
            |(index, ((create, annihilate, bose, imaginary), coefficients))| {
                let (re, im) = if imaginary {
                    (Rational::zero(), Rational::from_i64(1))
                } else {
                    (Rational::from_i64(1), Rational::zero())
                };
                make(
                    format!("monomial_{index}"),
                    vec![FermionMonomial {
                        create,
                        annihilate,
                        bose,
                        re,
                        im,
                    }],
                    coefficients,
                )
            },
        )
        .collect()
}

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
        if let Some(weyl_hir::hir::ExpansionSector::Named(sector)) =
            cx.hir.items.iter().find_map(|(_, item)| match item {
                weyl_hir::Item::Expand(e) if e.name == node.label => e.sector.as_ref(),
                _ => None,
            })
        {
            node.state = NodeState::Failed;
            return PassOutcome::Failed(Diagnostic::error(
                DiagCode::E0320,
                format!(
                    "SW computes the full block-diagonal operator and cannot project onto sector {sector}"
                ),
            ));
        }
        // A plan may stop early, never go beyond what the program's type promises.
        let order = p.order.map_or(model.order, |o| o.clamp(1, model.order));
        if cx.deadline.is_some_and(|d| Instant::now() >= d) {
            return sw_failure(node, &SwError::Deadline);
        }
        let mut opts = SwOptions {
            order,
            deadline: cx.deadline,
            ..SwOptions::default()
        };
        if let Some(max) = p.max_terms {
            opts.max_terms = max;
        }
        if !model.bose_modes.is_empty() {
            return run_mixed(node, cx, &model, &opts, t0);
        }
        let problem = SwProblem {
            h0: to_poly(&model.h0),
            perturbations: model
                .perturbations
                .iter()
                .map(|(name, terms)| (name.clone(), to_poly(terms)))
                .collect(),
        };
        // Symmetry first: what the group allows on P₀ is fixed before expanding.
        let ground = ground_space_bound(&model);
        let result = match expand(&model, &problem, &opts) {
            Ok(r) => r,
            Err(err) => return sw_failure(node, &err),
        };
        let reduced = match model
            .symmetry
            .as_ref()
            .map(|sym| reduce(&model, sym, &result.h_eff, &result.seeds, ground.as_ref()))
        {
            None => None,
            Some(Ok(mut r)) => {
                r.seed_peak = (result.frame_order > 1).then_some(result.peak_terms);
                Some(r)
            }
            Some(Err(msg)) => {
                // The front end checked H₀ and every V_j; an order off its character is a bug.
                node.state = NodeState::Failed;
                return PassOutcome::Failed(
                    Diagnostic::error(
                        DiagCode::E0520,
                        format!(
                            "internal: Schrieffer–Wolff expansion of `{}`: {msg}",
                            node.label
                        ),
                    )
                    .with_help("the expansion broke a symmetry of H₀ and V; please report this"),
                );
            }
        };
        let effective = EffectiveHamiltonian {
            name: model.name.clone(),
            vars: result.vars.clone(),
            order: result.order,
            modes: model.modes.clone(),
            bose_modes: Vec::new(),
            terms: result
                .h_eff
                .iter()
                .map(|(e, op)| (e.clone(), fermi_terms(op)))
                .collect(),
            transfers: result
                .transfers
                .iter()
                .map(|ts| ts.iter().map(ToString::to_string).collect())
                .collect(),
            reduced,
        };
        record(node, cx, effective, result.trunc(), result.peak_terms, t0)
    }
}

/// The expansion of a cluster with boson modes, on fermion ⊗ boson words. `H₀` must be
/// quadratic in the bosons (`ω a†a`) for `ad_{H₀}` to have a finite rational spectrum on
/// each monomial; the expansion reports an irrational or unbounded spectrum otherwise.
/// The symmetry reduction and the ground-space bound read the fermion Fock space, so a
/// mixed cluster's `H_eff` is recorded unreduced.
fn run_mixed(
    node: &mut PassNode,
    cx: &mut PassCx,
    model: &FermiSwModel,
    opts: &SwOptions,
    t0: Instant,
) -> PassOutcome {
    let problem = SwProblem {
        h0: mixed_poly(&model.h0),
        perturbations: model
            .perturbations
            .iter()
            .map(|(name, terms)| (name.clone(), mixed_poly(terms)))
            .collect(),
    };
    let result = match schrieffer_wolff(&problem, opts) {
        Ok(r) => r,
        Err(err) => return sw_failure(node, &err),
    };
    let effective = EffectiveHamiltonian {
        name: model.name.clone(),
        vars: result.vars.clone(),
        order: result.order,
        modes: model.modes.clone(),
        bose_modes: model.bose_modes.clone(),
        terms: result
            .h_eff
            .iter()
            .map(|(e, op)| (e.clone(), mixed_terms(op)))
            .collect(),
        transfers: result
            .transfers
            .iter()
            .map(|ts| ts.iter().map(ToString::to_string).collect())
            .collect(),
        reduced: None,
    };
    record(node, cx, effective, result.trunc(), result.peak_terms, t0)
}

fn sw_failure(node: &mut PassNode, err: &SwError) -> PassOutcome {
    node.state = NodeState::Failed;
    let code = match err {
        SwError::NotHermitian { .. } => DiagCode::E0301,
        SwError::Deadline | SwError::Budget { .. } => DiagCode::E0330,
        _ => DiagCode::E0412,
    };
    PassOutcome::Failed(
        Diagnostic::error(
            code,
            format!("Schrieffer–Wolff expansion of `{}`: {err}", node.label),
        )
        .with_help(match err {
            SwError::OrderLimit(_) => "use a total order of at most 200",
            SwError::IrrationalSpectrum { .. } => {
                "choose couplings of H₀ whose level differences are rational"
            }
            SwError::Budget { .. } => "lower the order or raise `max_terms`",
            SwError::Deadline => "increase --wall-minutes or lower the requested order",
            _ => "see the premises of T-SW",
        }),
    )
}

/// Record `H_eff`, its remainder and its coefficient kernels on the node and the context.
fn record(
    node: &mut PassNode,
    cx: &mut PassCx,
    effective: EffectiveHamiltonian,
    trunc: weyl_types::Trunc,
    terms_peak: usize,
    t0: Instant,
) -> PassOutcome {
    // The node's tag is the remainder actually left: O(order + 1) in the parameters,
    // preserving any inherited epistemic uncertainty from the input model.
    node.out_err = Err {
        trunc,
        epi: node.out_err.epi.clone(),
    };
    if let Some(obj) = node.params.as_object_mut() {
        obj.insert("order".into(), serde_json::json!(effective.order));
        obj.insert(
            "energy_transfers".into(),
            serde_json::json!(effective.transfers),
        );
    }
    cx.effective.retain(|e| e.name != effective.name);
    cx.tir_kernels.retain(|kernel| {
        !matches!(kernel,
        weyl_tir::TirKernel::OperatorSeries { operator, .. }
            if operator.source == effective.name.as_str())
    });
    cx.tir_kernels
        .extend(coefficient_kernels(&effective, &node.out_err));
    cx.effective.push(effective);
    node.state = NodeState::Done;
    let mut rec = TelemetryRecord::done(
        &cx.run_id,
        SwExpandPass::NAME,
        &node.out_err,
        t0.elapsed().as_millis() as u64,
    );
    rec.ir.layer = "SIR".to_string();
    rec.ir.terms_peak = terms_peak as u64;
    rec.ir.clusters = 1;
    PassOutcome::Done {
        telemetry: Box::new(rec),
    }
}

/// Parameters of `oracle.sw_spectrum` (those of every comparison).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct SwOracleParams {
    #[serde(default)]
    pub order: Option<u32>,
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
                hint: format!(
                    "`{}` has not been expanded yet; run `sw.expand` first",
                    p.target
                ),
            };
        };
        if cx.deadline.is_some_and(|end| t0 >= end) {
            let reason = format!(
                "deadline reached after SW order {} before checking `{}`",
                effective.order, p.target
            );
            cx.verdicts.push((
                Self::NAME.into(),
                Verdict::Inconclusive {
                    cause: weyl_oracle::InconclusiveCause::ResourceLimit,
                    reason: reason.clone(),
                },
            ));
            node.state = NodeState::Pending;
            return PassOutcome::NeedsMore { hint: reason };
        }
        let prefix;
        let effective = if let Some(order) = p.order.filter(|&n| n < effective.order) {
            let mut truncated = effective.clone();
            truncated.order = order;
            truncated
                .terms
                .retain(|(e, _)| e.iter().map(|&k| u32::from(k)).sum::<u32>() <= order);
            prefix = truncated;
            &prefix
        } else {
            effective
        };
        let (verdict, report) = weyl_oracle::sw::check_sw_spectrum(model, effective);
        // The locality criterion is independent of the trace identities: a failure of
        // either fails the pass; an inconclusive footprint leaves the spectral verdict.
        let (footprint, footprint_report) = weyl_oracle::sw::check_sw_footprint(model, effective);
        let footprint_status = match &footprint {
            Verdict::Pass => "pass",
            Verdict::Fail(_) => "fail",
            Verdict::Inconclusive { .. } => "inconclusive",
        };
        let footprint_note = match &footprint {
            Verdict::Inconclusive { reason, .. } => Some(format!("footprint criterion: {reason}")),
            _ => None,
        };
        let verdict = match (verdict, footprint) {
            (Verdict::Fail(d), _) => Verdict::Fail(d),
            (_, Verdict::Fail(d)) => Verdict::Fail(d),
            (v, _) => v,
        };
        let verdict = crate::pass::comparison_verdict(verdict, p.order, effective.order);
        let numerical = if p.reference.to_lowercase().contains("exact diagonalization") {
            let result = (|| -> Result<_, String> {
                let (_, point) = p
                    .reference
                    .split_once(" at ")
                    .ok_or("specify exact diagonalization at parameter = rational value")?;
                let (parameter, value) = point
                    .split_once('=')
                    .ok_or("expected parameter = rational value")?;
                if model.perturbations.len() != 1
                    || parameter.trim() != model.perturbations[0].0.as_str()
                {
                    return Err("ED parameter must name the single SW perturbation".into());
                }
                let value: String = value.chars().filter(|c| !c.is_whitespace()).collect();
                let (num, den) = value.split_once('/').unwrap_or((&value, "1"));
                let num = num
                    .parse::<i64>()
                    .map_err(|_| "ED numerator must be an integer")?;
                let den = den
                    .parse::<i64>()
                    .map_err(|_| "ED denominator must be an integer")?;
                let value = Rational::new_i64(num, den).map_err(|e| e.to_string())?;
                weyl_oracle::sw::diagonalize_sw(model, effective, value)
            })();
            match result {
                Ok(error) => Some(error),
                Err(message) => {
                    node.state = NodeState::Failed;
                    return PassOutcome::Failed(Diagnostic::error(DiagCode::E0340, message));
                }
            }
        } else {
            None
        };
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
        if let Some(mut error) = numerical {
            if let Some(previous) = cx
                .spectral_errors
                .iter()
                .rev()
                .find(|e| e.target == error.target && e.order == error.order)
                && previous.max_error > previous.solver_residual
                && error.max_error > error.solver_residual
                && previous.value.to_f64().abs() > 0.
                && error.value.to_f64().abs() > 0.
                && previous.value.to_f64().abs() != error.value.to_f64().abs()
            {
                error.observed_order = Some(
                    (previous.max_error / error.max_error).ln()
                        / (previous.value.to_f64().abs() / error.value.to_f64().abs()).ln(),
                );
            }
            rec.hints.push(format!(
                "ED [{}] at {} = {}: max spectral error {:.6e} ({} levels)",
                error.target, error.parameter, error.value, error.max_error, error.levels
            ));
            if let Some(order) = error.observed_order {
                rec.hints
                    .push(format!("observed spectral remainder order: {order:.3}"));
            }
            cx.spectral_errors.push(error);
        }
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
                "block_coverage": report.coverage,
                "scope": "modular trace identities and H₀ manifold splitting moments",
                "manifolds_skipped": report.manifolds_skipped,
                "footprint": {
                    "verdict": footprint_status,
                    "monomials": footprint_report.monomials,
                    "footprints": footprint_report.footprints,
                    "largest": footprint_report.largest,
                },
            })),
            precision: Some(format!("exact modulo {} prime(s)", report.primes)),
            size_l: None,
            comparisons: Some(serde_json::json!({
                "count": report.comparisons,
                "trace_powers": report.powers,
                "rays": report.rays,
            })),
            unreduced_control: None,
            ed_work: None,
            counterexample: match &verdict {
                Verdict::Fail(d) => d
                    .counterexample
                    .as_ref()
                    .and_then(|c| serde_json::to_value(c).ok()),
                _ => None,
            },
        });
        match &verdict {
            Verdict::Fail(d) => rec.hints.push(d.message.clone()),
            Verdict::Inconclusive { reason, .. } => rec.hints.push(reason.clone()),
            Verdict::Pass => {}
        }
        rec.hints.extend(footprint_note);
        cx.verdicts.push((Self::NAME.to_string(), verdict.clone()));
        if let Verdict::Fail(diag) = verdict {
            node.state = NodeState::Failed;
            return PassOutcome::Failed(diag.to_compiler_diagnostic());
        }
        node.state = NodeState::Done;
        PassOutcome::Done {
            telemetry: Box::new(rec),
        }
    }
}

/// Render an effective Hamiltonian for `weylc run`, one line per parameter monomial, then
/// its reduced form when the model has a symmetry group.
pub fn format_effective(effective: &EffectiveHamiltonian) -> String {
    let mut out = String::new();
    for (exponent, terms) in &effective.terms {
        out.push_str(&format!(
            "  {} · [{}]\n",
            effective.format_monomial(exponent),
            format_fermi_terms(terms, &effective.modes, &effective.bose_modes)
        ));
    }
    if let Some(r) = &effective.reduced {
        let plural = |n: usize| if n == 1 { "" } else { "s" };
        let invariants = r.labels.iter().filter(|l| l.is_empty()).count()
            + r.basis.len().saturating_sub(r.labels.len());
        if invariants == r.basis.len() {
            out.push_str(&format!(
                "  reduced by {} (order {}), {} invariant operator{}:\n",
                r.group,
                r.group_order,
                r.basis.len(),
                plural(r.basis.len())
            ));
        } else {
            out.push_str(&format!(
                "  reduced by {} (order {}), {} operator{} of definite symmetry ({invariants} invariant):\n",
                r.group,
                r.group_order,
                r.basis.len(),
                plural(r.basis.len())
            ));
        }
        if let Some(peak) = r.seed_peak {
            out.push_str(&format!(
                "  expanded on orbit representatives of {} (largest operator stored: {peak} terms)\n",
                r.group
            ));
        }
        for (k, op) in r.basis.iter().enumerate() {
            let label = match r.labels.get(k).map(String::as_str) {
                None | Some("") => String::new(),
                Some(l) => format!("   [{l}]"),
            };
            out.push_str(&format!(
                "    O{} = {}{label}\n",
                k + 1,
                format_fermi_terms(op, &effective.modes, &effective.bose_modes)
            ));
        }
        if let Some(g) = &r.ground_space {
            match &g.spin {
                Some((spin, multiplets)) => out.push_str(&format!(
                    "  on P₀ ({} states = {multiplets} under {spin}) the symmetry allows {} independent couplings; H_eff uses {}\n",
                    g.states, g.allowed, g.used
                )),
                None => out.push_str(&format!(
                    "  on P₀ ({} states) the group allows {} independent couplings; H_eff uses {}\n",
                    g.states, g.allowed, g.used
                )),
            }
            for c in &g.covariant {
                let orders: Vec<String> = c
                    .orders
                    .iter()
                    .map(|e| effective.format_monomial(e))
                    .collect();
                let orders = orders.join(", ");
                if c.allowed == 0 {
                    out.push_str(&format!(
                        "  selection rule: nothing on P₀ transforms by {}, so {orders} vanish{} there\n",
                        c.label,
                        if c.orders.len() == 1 { "es" } else { "" }
                    ));
                } else {
                    out.push_str(&format!(
                        "  on P₀ the symmetry allows {} independent couplings of {}; H_eff uses {} ({orders})\n",
                        c.allowed, c.label, c.used
                    ));
                }
            }
        }
        for (exponent, coords) in &r.coefficients {
            let body: Vec<String> = coords
                .iter()
                .map(|(k, c)| match c.to_string().as_str() {
                    "1" => format!("O{}", k + 1),
                    "-1" => format!("−O{}", k + 1),
                    text => format!("{text} O{}", k + 1),
                })
                .collect();
            let mut line = body.join(" + ").replace("+ -", "− ").replace("+ −", "− ");
            if let Some(rest) = line.strip_prefix('-') {
                line = format!("−{rest}");
            }
            out.push_str(&format!(
                "  {} · [{}]\n",
                effective.format_monomial(exponent),
                line
            ));
        }
    }
    out
}
