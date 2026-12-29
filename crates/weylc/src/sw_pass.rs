//! Schrieffer–Wolff in the pass pipeline:
//!
//! * `sw.expand` runs `weyl_series::sw` on the fermion cluster model the front end put
//!   in the SIR and records the effective Hamiltonian;
//! * `oracle.sw_spectrum` hands that result, as plain term lists, to the independent
//!   reference in `weyl-oracle`.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use weyl_canonical::{CRational, FermiPoly, FermiWord, OperatorAlgebra};
use weyl_hir::{
    EffectiveHamiltonian, ExpandOutcome, FermiSwModel, MixedWord, NodeState, PassNode, ReducedForm,
    SwLattice, fermi_poly as to_poly, fermi_terms, format_fermi_terms,
    sir::{SwEffective, SwExpansionKind, SwModel, Symbolic},
};
use weyl_mcp::{OracleTelemetry, TelemetryRecord};
use weyl_num::Rational;
use weyl_oracle::Verdict;
use weyl_series::sw::{
    Expand, OrbitFrame, SwError, SwOptions, SwProblem, SwResult, schrieffer_wolff_in,
};
use weyl_series::sw_lattice::{LatticeError, LatticeExpansion, expand_lattice};
use weyl_series::sw_model::{self, ClusterWord};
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
    let mut bases: Vec<weyl_rep::InvariantBasis<FermiWord>> =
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
    problem: &SwProblem<FermiWord>,
    opts: &SwOptions,
) -> Result<SwResult<FermiWord>, SwError> {
    let group = reducing_symmetry(model).and_then(|sym| sym.group().ok());
    let monomial = |g: &weyl_rep::SymmetryGroup<FermiWord>| {
        !g.has_antilinear()
            && g.elements
                .iter()
                .all(|a| a.moved().all(|m| a.image(m).n_terms() == 1))
    };
    if let Some(group) = group.filter(|g| g.order() > 1 && monomial(g)) {
        let frame = OrbitFrame::new(group.order(), |g, w: &FermiWord| {
            group.elements[g].apply(&FermiPoly::monomial(w.clone(), CRational::one()))
        });
        match schrieffer_wolff_in(&frame, problem, opts) {
            Err(SwError::NotInvariant { .. } | SwError::NotCovariant { .. }) => {}
            other => return other,
        }
    }
    CRational::expand(model.kind, problem, opts)
}

/// The symmetry an expansion is reduced by: that of a Schrieffer–Wolff expansion on
/// fermion modes. The reduction and the bound on `P₀` read the fermion Fock space.
fn reducing_symmetry(model: &FermiSwModel) -> Option<&weyl_hir::ClusterSymmetry> {
    model
        .symmetry
        .as_ref()
        .filter(|_| model.kind == SwExpansionKind::SchriefferWolff && sw_model::is_fermionic(model))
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
    /// Written by the pass on a lattice: the linked clusters in the order their weights
    /// were formed. A representative lists the subclusters its weight subtracts; any
    /// other cluster names its representative and the map and shift that carry it over.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clusters: Option<serde_json::Value>,
}

#[derive(Default)]
pub struct SwExpandPass;

fn spin_of(term: &weyl_hir::FermiTerm) -> Vec<(u32, i16, i16)> {
    term.spin.iter().map(|f| (f.spin, f.shift, f.m2)).collect()
}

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
                    spins: effective
                        .spins
                        .iter()
                        .map(|s| (s.name.to_string(), s.two_s))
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
                        spin: spin_of(term),
                        re: term.coeff.re.clone(),
                        im: term.coeff.im.clone(),
                    })
                    .collect();
                make(format!("reduced_{index}"), operator, coefficients)
            })
            .collect();
    }
    type MonomialComponent = (
        Vec<u32>,
        Vec<u32>,
        Vec<(u32, u16, u16)>,
        Vec<(u32, i16, i16)>,
        bool,
    );
    type Coefficients = Vec<(Vec<u32>, Rational)>;
    let mut basis: BTreeMap<MonomialComponent, Coefficients> = BTreeMap::new();
    for (exponent, terms) in &effective.terms {
        for term in terms {
            for (imaginary, coefficient) in [(false, &term.coeff.re), (true, &term.coeff.im)] {
                if !coefficient.is_zero() {
                    basis
                        .entry((
                            term.create.clone(),
                            term.annihilate.clone(),
                            bose_of(term),
                            spin_of(term),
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
            |(index, ((create, annihilate, bose, spin, imaginary), coefficients))| {
                let coeff = if imaginary {
                    CRational::i()
                } else {
                    CRational::one()
                };
                make(
                    format!("monomial_{index}"),
                    vec![FermionMonomial {
                        create,
                        annihilate,
                        bose,
                        spin,
                        re: coeff.re,
                        im: coeff.im,
                    }],
                    coefficients,
                )
            },
        )
        .collect()
}

fn model_for<'a>(cx: &'a PassCx, label: &str) -> Option<&'a SwModel> {
    cx.sir.fermi.iter().find(|m| m.name() == label)
}

/// The model kind selects the flow in both finite and linked-cluster solvers.
#[derive(Default)]
pub struct PcutOperatorPass;

impl Pass for PcutOperatorPass {
    const NAME: &'static str = "pcut.operator";
    type Params = SwExpandParams;

    fn run(&self, node: &mut PassNode, cx: &mut PassCx, p: &Self::Params) -> PassOutcome {
        SwExpandPass.run(node, cx, p)
    }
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
                format!("no operator cluster model for `{}` in the SIR", node.label),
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
        let order = p
            .order
            .map_or(*model.order(), |o| o.clamp(1, *model.order()));
        if cx.deadline.is_some_and(|d| Instant::now() >= d) {
            return sw_failure(node, *model.kind(), &SwError::Deadline);
        }
        let mut opts = SwOptions {
            order,
            deadline: cx.deadline,
            gauge: Some(gauge(&cx.budget)),
            ..SwOptions::default()
        };
        if let Some(max) = p.max_terms {
            opts.max_terms = max;
        }
        if p.max_terms.is_none()
            && model.lattice().is_none()
            && let Some((cached_model, cached)) = cx.hir.expanded_sw.get(model.name().as_str())
            && cached_model == &model
            && *cached.order() == order
        {
            let cached = cached.clone();
            let terms_peak = cached.reduced().as_ref().and_then(|r| r.seed_peak);
            let progress = Progress {
                trunc: remainder_after(&cached),
                terms_peak: terms_peak.unwrap_or_else(|| cached.largest_order()),
                requested: opts.order,
                stopped: None,
            };
            let mut outcome = record(node, cx, cached, progress, t0);
            if let PassOutcome::Done { telemetry } = &mut outcome {
                telemetry.hints.push(format!(
                    "reused {} expansion from elaboration cache",
                    if node.pass == PcutOperatorPass::NAME {
                        "pCUT"
                    } else {
                        "SW"
                    }
                ));
            }
            return outcome;
        }
        if let SwModel::Numeric(numeric) = &model
            && let Some(lattice) = numeric.lattice
        {
            return run_lattice(node, cx, numeric, lattice, &opts, p.clusters.as_ref(), t0);
        }
        match expand_finite(&model, &opts) {
            Ok((effective, progress)) => record(node, cx, effective, progress, t0),
            Err(diagnostic) => {
                node.state = NodeState::Failed;
                PassOutcome::Failed(diagnostic)
            }
        }
    }
}

/// The static remainder of an effective Hamiltonian known through its order.
fn remainder_after(effective: &SwEffective) -> weyl_types::Trunc {
    let vars: Vec<&str> = effective.vars().iter().map(|v| v.as_str()).collect();
    weyl_types::Trunc::total_trunc(&vars, effective.order() + 1)
}

/// An expansion written on the model it came from.
fn assemble<W: ClusterWord, C: Expand<W>>(
    model: &FermiSwModel<C>,
    h0_params: &[smol_str::SmolStr],
    result: &SwResult<W, C>,
    reduced: Option<ReducedForm>,
    opts: &SwOptions,
) -> Result<EffectiveHamiltonian<C>, SwError> {
    let generator_poles: Vec<weyl_canonical::LinearForm> = result
        .generator
        .values()
        .flat_map(|op| op.terms())
        .flat_map(|(_, coeff)| coeff.denominator_forms())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    Ok(EffectiveHamiltonian {
        name: model.name.clone(),
        vars: result.vars.clone(),
        order: result.order,
        modes: model.modes.clone(),
        bose_modes: model.bose_modes.clone(),
        spins: model.spins.clone(),
        terms: sw_model::write_series(model, &result.h_eff),
        dressed: sw_model::dressed(model, result, opts)?,
        generator_poles,
        transfers: result
            .transfers
            .iter()
            .map(|ts| ts.iter().map(|t| t.render(h0_params)).collect())
            .collect(),
        reduced,
        cell: None,
    })
}

/// The expansion of a finite cluster in words `W`, over the coefficient field of its model.
fn expand_in<W: ClusterWord, C: Expand<W>>(
    model: &FermiSwModel<C>,
    h0_params: &[smol_str::SmolStr],
    opts: &SwOptions,
) -> Result<(EffectiveHamiltonian<C>, Progress), SwError> {
    let problem = sw_model::problem::<W, C>(model)?;
    let result = C::expand(model.kind, &problem, opts)?;
    let effective = assemble(model, h0_params, &result, None, opts)?;
    Ok((effective, Progress::of(&result, opts.order)))
}

/// The expansion of a cluster of fermion modes in a basis of definite symmetry.
fn expand_reduced(
    model: &FermiSwModel,
    symmetry: &weyl_hir::ClusterSymmetry,
    opts: &SwOptions,
) -> Result<(EffectiveHamiltonian, Progress), Diagnostic> {
    let failed = |err: SwError| sw_diagnostic(&model.name, model.kind, &err);
    // Symmetry first: what the group allows on P₀ is fixed before expanding.
    let ground = ground_space_bound(model);
    let problem = sw_model::problem(model).map_err(failed)?;
    let result = expand(model, &problem, opts).map_err(failed)?;
    let mut reduced = reduce(
        model,
        symmetry,
        &result.h_eff,
        &result.seeds,
        ground.as_ref(),
    )
    .map_err(|msg| {
        // The front end checked H₀ and every V_j; an order off its character is a bug.
        Diagnostic::error(
            DiagCode::E0520,
            format!(
                "internal: Schrieffer–Wolff expansion of `{}`: {msg}",
                model.name
            ),
        )
        .with_help("the expansion broke a symmetry of H₀ and V; please report this")
    })?;
    reduced.seed_peak = (result.frame_order > 1).then_some(result.peak_terms);
    let effective = assemble(model, &[], &result, Some(reduced), opts).map_err(failed)?;
    Ok((effective, Progress::of(&result, opts.order)))
}

/// The expansion of a model on a finite cluster by its method, through the order of
/// `opts` or the last one a limit allows.
///
/// With boson modes `H₀` must be quadratic in them (`ω a†a`) for `ad_{H₀}` to have a
/// finite rational spectrum on each monomial; the expansion reports an irrational or
/// unbounded spectrum otherwise.
fn expand_finite(model: &SwModel, opts: &SwOptions) -> Result<(SwEffective, Progress), Diagnostic> {
    if model.lattice().is_some() {
        return Err(Diagnostic::error(
            DiagCode::E0412,
            format!(
                "`{}` is expanded on a lattice of symbolic size",
                model.name()
            ),
        ));
    }
    let failed = |err: SwError| sw_diagnostic(model.name(), *model.kind(), &err);
    match model {
        SwModel::Numeric(m) => {
            let solved = match reducing_symmetry(m) {
                Some(symmetry) => expand_reduced(m, symmetry, opts),
                None if sw_model::is_fermionic(m) => {
                    expand_in::<FermiWord, _>(m, &[], opts).map_err(failed)
                }
                None => expand_in::<MixedWord, _>(m, &[], opts).map_err(failed),
            };
            solved.map(|(e, progress)| (SwEffective::Numeric(e), progress))
        }
        SwModel::Symbolic(m) => {
            let solved = if sw_model::is_fermionic(&m.data) {
                expand_in::<FermiWord, _>(&m.data, &m.h0_params, opts)
            } else {
                expand_in::<MixedWord, _>(&m.data, &m.h0_params, opts)
            };
            let (data, progress) = solved.map_err(failed)?;
            let h0_params = m.h0_params.clone();
            Ok((
                SwEffective::Symbolic(Symbolic { h0_params, data }),
                progress,
            ))
        }
    }
}

/// The result of an expansion that has to be complete.
fn complete(
    kind: SwExpansionKind,
    (effective, progress): (SwEffective, Progress),
) -> Result<SwEffective, Diagnostic> {
    match progress.stopped {
        Some(limit) => Err(Diagnostic::error(
            DiagCode::E0330,
            format!(
                "the expansion of `{}` stops at order {} of {}: {limit}",
                effective.name(),
                effective.order(),
                progress.requested
            ),
        )
        .with_reasoning(kind.rule(), None, limit.to_string())
        .with_help("lower the order or raise the session budget")),
        None => Ok(effective),
    }
}

// Keep the series-layer data here. HIR only owns the operator read by the source.
#[derive(PartialEq)]
struct LatticeKey {
    model: FermiSwModel,
    lattice: SwLattice,
    order: u32,
    max_terms: usize,
    max_transfers: usize,
}

impl LatticeKey {
    fn new(model: &FermiSwModel, lattice: SwLattice, opts: &SwOptions) -> Self {
        Self {
            model: model.clone(),
            lattice,
            order: opts.order,
            max_terms: opts.max_terms,
            max_transfers: opts.max_transfers,
        }
    }
}

const CACHE_CAPACITY: usize = 8;
static LATTICE_CACHE: Mutex<VecDeque<(LatticeKey, Arc<LatticeExpansion>)>> =
    Mutex::new(VecDeque::new());

fn elaboration_options(order: u32) -> SwOptions {
    SwOptions {
        order,
        deadline: None,
        gauge: None,
        ..SwOptions::default()
    }
}

fn elaboration_failure(diagnostic: Diagnostic) -> ExpandOutcome {
    if diagnostic.code == DiagCode::E0330 {
        ExpandOutcome::Deferred(diagnostic.with_help("lower the expansion order or simplify the perturbation to stay within the elaboration work limits"))
    } else {
        ExpandOutcome::Failed(diagnostic)
    }
}

/// Operator reads use only deterministic work limits. Session time and memory
/// limits apply when the pass computes an expansion itself.
pub fn effective_hamiltonian(model: &SwModel) -> ExpandOutcome {
    let opts = elaboration_options(*model.order());
    if let SwModel::Numeric(model) = model
        && let Some(lattice) = model.lattice
    {
        let expansion = match expand_lattice(model, lattice, &opts) {
            Ok(expansion) => expansion,
            Err(error) => return elaboration_failure(lattice_diagnostic(model, error, None)),
        };
        if let Some(limit) = &expansion.stopped {
            return elaboration_failure(
                Diagnostic::error(
                    DiagCode::E0330,
                    format!(
                        "the lattice expansion of `{}` stops at order {} of {}: {limit}",
                        model.name, expansion.effective.order, model.order
                    ),
                )
                .with_reasoning(model.kind.rule(), None, limit.to_string()),
            );
        }
        let effective = expansion.effective.clone();
        let key = LatticeKey::new(model, lattice, &opts);
        if let Ok(mut cache) = LATTICE_CACHE.lock() {
            cache.retain(|(k, _)| k != &key);
            if cache.len() == CACHE_CAPACITY {
                cache.pop_front();
            }
            cache.push_back((key, Arc::new(expansion)));
        }
        return ExpandOutcome::Ready(SwEffective::Numeric(effective));
    }
    match expand_finite(model, &opts).and_then(|result| complete(*model.kind(), result)) {
        Ok(effective) => ExpandOutcome::Ready(effective),
        Err(diagnostic) => elaboration_failure(diagnostic),
    }
}

#[test]
fn elaboration_has_only_deterministic_work_limits() {
    let opts = elaboration_options(3);
    assert_eq!(opts.order, 3);
    assert!(opts.deadline.is_none() && opts.gauge.is_none());
    let error = SwError::Budget {
        order: 1,
        terms: opts.max_terms + 1,
    };
    let ExpandOutcome::Deferred(d) =
        elaboration_failure(sw_diagnostic("H", SwExpansionKind::SchriefferWolff, &error))
    else {
        panic!("term cap must defer")
    };
    assert_eq!(d.code, DiagCode::E0330);
    assert!(!d.help.unwrap().contains("--wall-minutes"));
}

fn lattice_diagnostic(
    model: &FermiSwModel,
    error: LatticeError,
    cx: Option<&mut PassCx>,
) -> Diagnostic {
    match error {
        LatticeError::Sw(err) => sw_diagnostic(&model.name, model.kind, &err),
        LatticeError::Model(reason) => Diagnostic::error(
            DiagCode::E0412,
            format!("linked-cluster {} expansion of `{}`: {reason}", model.kind.method(), model.name),
        ).with_help("the expansion on a lattice takes a translation-invariant Hamiltonian whose unperturbed part acts on bounded groups of sites"),
        error @ (LatticeError::Disagreement(_) | LatticeError::MissingSupport(..)) => {
            let (order, message) = match error {
                LatticeError::Disagreement(e) => (
                    e.iter().copied().map(u32::from).sum(),
                    format!(
                        "linked-cluster subtraction and direct embedding counts disagree for powers {e:?}"
                    ),
                ),
                LatticeError::MissingSupport(n, sites) => (
                    n,
                    format!("independent cluster enumeration disagrees for sites {sites:?}"),
                ),
                _ => unreachable!(),
            };
            let diag = weyl_oracle::OracleDiag {
                oracle: "sw_embeddings".into(),
                observable: model.name.to_string(),
                message,
                first_bad_order: Some(order),
                precision: Default::default(),
                hints: vec![],
                counterexample: None,
                residual_slope: None,
                expected_slope: None,
            };
            let error = diag.to_compiler_diagnostic();
            if let Some(cx) = cx {
                cx.verdicts.push(("sw_embeddings".into(), Verdict::Fail(diag)));
            }
            error
        }
    }
}

/// The expansion of a model on a translation-invariant lattice: a sum over linked
/// clusters, recorded as the part of `H_eff` attached to one unit cell.
fn run_lattice(
    node: &mut PassNode,
    cx: &mut PassCx,
    model: &FermiSwModel,
    lattice: weyl_hir::SwLattice,
    opts: &SwOptions,
    recorded: Option<&serde_json::Value>,
    t0: Instant,
) -> PassOutcome {
    let method = model.kind.method();
    let cached = cx.hir.expanded_sw.get(&model.name).and_then(|_| {
        let key = LatticeKey::new(model, lattice, opts);
        let cache = LATTICE_CACHE.lock().ok()?;
        cache
            .iter()
            .find(|(k, _)| k == &key)
            .map(|(_, expansion)| Arc::clone(expansion))
    });
    let reused = cached.is_some();
    let expansion = match cached {
        Some(expansion) => (*expansion).clone(),
        None => match expand_lattice(model, lattice, opts) {
            Ok(expansion) => expansion,
            Err(error) => {
                node.state = NodeState::Failed;
                return PassOutcome::Failed(lattice_diagnostic(model, error, Some(cx)));
            }
        },
    };
    let effective = SwEffective::Numeric(expansion.effective);
    let progress = Progress {
        trunc: remainder_after(&effective),
        terms_peak: expansion.peak_terms,
        requested: opts.order,
        stopped: expansion.stopped,
    };
    if recorded.is_some_and(|r| *r != expansion.plan) {
        node.state = NodeState::Failed;
        return PassOutcome::Failed(
            Diagnostic::error(
                DiagCode::E0412,
                format!(
                    "linked-cluster {method} expansion of `{}`: the recorded clusters are not the ones this model and order enumerate",
                    node.label
                ),
            )
            .with_help("drop `clusters` from the expansion plan to enumerate them"),
        );
    }
    let clusters = expansion.clusters.len();
    if let Some(obj) = node.params.as_object_mut() {
        obj.insert("clusters".into(), expansion.plan);
    }
    cx.sw_clusters
        .insert(model.name.clone(), expansion.clusters);
    let cell = expansion.cell;
    let probes = expansion.probes;
    let mut outcome = record(node, cx, effective, progress, t0);
    if let PassOutcome::Done { telemetry } = &mut outcome {
        if reused {
            telemetry
                .hints
                .push("reused lattice SW expansion from elaboration cache".into());
        }
        telemetry.ir.clusters = clusters as u32;
        if let Err(reason) = one_particle_series(node, cx, model, cell.as_ref(), &probes) {
            node.state = NodeState::Failed;
            return PassOutcome::Failed(Diagnostic::error(DiagCode::E0412, reason).with_help(
                "the vacuum and the one-particle dispersion of a Schrieffer–Wolff expansion are read on a lattice of spins 1/2 whose cell has a unique ground state",
            ));
        }
    }
    outcome
}

/// The real part of a series and, when it is not zero, the imaginary part.
fn complex_parts(coeffs: &[CRational]) -> [(bool, Option<Vec<Rational>>); 2] {
    let re = coeffs.iter().map(|c| c.re.clone()).collect();
    let im: Vec<Rational> = coeffs.iter().map(|c| c.im.clone()).collect();
    let complex = im.iter().any(|c| !c.is_zero());
    [(false, Some(re)), (true, complex.then_some(im))]
}

/// The Fourier sums of the real-space weights `table` at the points where the source
/// evaluates `weight`.
fn weight_points(
    points: &[weyl_hir::query::DispersionPoint],
    weight: &str,
    table: &std::collections::BTreeMap<(i32, i32), Vec<CRational>>,
    orders: usize,
) -> Vec<(String, crate::pass::SeriesKind, Vec<Rational>)> {
    use crate::pass::SeriesKind;
    use weyl_hir::query::Momentum;
    let mut series = Vec::new();
    for pt in points.iter().filter(|pt| pt.function == weight) {
        let mut coeffs = vec![CRational::zero(); orders];
        for (&(x, y), part) in table {
            let odd = pt.momentum == Momentum::Pi && (x + y).rem_euclid(2) == 1;
            for (total, c) in coeffs.iter_mut().zip(part) {
                *total = if odd { &*total - c } else { &*total + c };
            }
        }
        for (imaginary, part) in complex_parts(&coeffs) {
            let Some(part) = part else { continue };
            let suffix = if imaginary { ".im" } else { "" };
            series.push((
                format!("{}{suffix}", pt.name),
                SeriesKind::WeightPoint {
                    weight: weight.to_string(),
                    momentum: match pt.momentum {
                        Momentum::Zero => "0",
                        Momentum::Pi => "π",
                    }
                    .to_string(),
                    imaginary,
                },
                part,
            ));
        }
    }
    series
}

/// The series the program defines on the product vacuum of a lattice expansion: the
/// vacuum energy per cell, and the hopping amplitudes and band edges of one particle.
fn one_particle_series(
    node: &mut PassNode,
    cx: &mut PassCx,
    model: &FermiSwModel,
    cell: Option<&FermiSwModel>,
    probes: &[(smol_str::SmolStr, EffectiveHamiltonian)],
) -> Result<(), String> {
    use crate::pass::{NamedSeries, SeriesKind, forward, shift_index};
    use weyl_hir::query::{Momentum, dispersion_points, dispersions, vacuum_densities, weights};
    use weyl_tir::TirKernel;

    let dispersions: Vec<_> = dispersions(&cx.hir)
        .into_iter()
        .filter(|d| d.operator == model.name)
        .collect();
    let densities: Vec<_> = vacuum_densities(&cx.hir)
        .into_iter()
        .filter(|d| d.operator == model.name)
        .collect();
    let weights: Vec<_> = weights(&cx.hir)
        .into_iter()
        .filter(|w| w.operator == model.name)
        .collect();
    let struct_factors: Vec<_> = weyl_hir::query::structure_factors(&cx.hir)
        .into_iter()
        .filter(|s| s.operator == model.name)
        .collect();
    let Some(asked) = dispersions
        .first()
        .map(|d| &d.name)
        .or(densities.first().map(|d| &d.name))
        .or(weights.first().map(|w| &w.name))
        .or(struct_factors.first().map(|s| &s.name))
    else {
        return Ok(());
    };
    let refused = |reason: String| format!("`{asked}` of `{}`: {reason}", model.name);
    let Some(Ok(effective)) = cx
        .effective
        .iter()
        .find(|e| *e.name() == model.name)
        .map(SwEffective::numeric)
    else {
        return Ok(());
    };
    let Some(cell) = cell else {
        return Err(refused(
            "the unperturbed Hamiltonian ties several sites, or a cell has several sites".into(),
        ));
    };
    if let Some(d) = densities.iter().find(|d| !d.offset.terms.is_empty()) {
        return Err(format!(
            "`{}` of `{}`: the vacuum energy per cell of a Schrieffer–Wolff expansion takes no reference energy",
            d.name, model.name
        ));
    }
    let sector = weyl_series::sw_particle::one_particle(cell, effective).map_err(refused)?;
    let var = effective.vars[0].to_string();
    let planar = effective.cell.as_ref().is_some_and(|c| c.planar);
    let err = node.out_err.clone();
    let mut series = Vec::new();
    for d in &densities {
        series.push((
            d.name.to_string(),
            SeriesKind::VacuumDensity {
                density: Some(d.name.to_string()),
                reference_shift: Rational::zero(),
            },
            sector.vacuum.clone(),
        ));
    }
    let points = dispersion_points(&cx.hir);
    for d in &dispersions {
        for (&(x, y), coeffs) in sector.hops.iter().filter(|(d, _)| forward(&[d.0, d.1])) {
            for (imaginary, part) in complex_parts(coeffs) {
                let Some(part) = part else { continue };
                let suffix = if imaginary { ".im" } else { "" };
                series.push((
                    format!("{}.t[{}]{suffix}", d.name, shift_index([x, y], planar)),
                    SeriesKind::Hopping {
                        dispersion: d.name.to_string(),
                        delta: x,
                        row: y,
                        imaginary,
                    },
                    part,
                ));
            }
        }
        for pt in points.iter().filter(|pt| pt.function == d.name) {
            let (coeffs, momentum) = match pt.momentum {
                Momentum::Zero => (sector.omega(false), "0"),
                Momentum::Pi => (sector.omega(true), "π"),
            };
            series.push((
                pt.name.to_string(),
                SeriesKind::DispersionPoint {
                    dispersion: d.name.to_string(),
                    momentum: momentum.to_string(),
                },
                coeffs,
            ));
        }
    }
    for w in &weights {
        let dressed =
            |name: &smol_str::SmolStr| probes.iter().find(|(n, _)| n == name).map(|(_, d)| d);
        let Some(left) = dressed(&w.observable) else {
            continue;
        };
        let Some(right) = dressed(w.partner.as_ref().unwrap_or(&w.observable)) else {
            continue;
        };
        let mut table = weyl_series::sw_particle::one_particle_weight(cell, left, right)
            .map_err(|reason| format!("`{}` of `{}`: {reason}", w.name, model.name))?;
        let orders = left.order.min(right.order) as usize + 1;
        table
            .entry((0, 0))
            .or_insert_with(|| vec![CRational::zero(); orders]);
        let crossed = w.partner.is_some();
        for (&(x, y), coeffs) in table
            .iter()
            .filter(|(d, _)| crossed || forward(&[d.0, d.1]))
        {
            let mirrored = table
                .get(&(-x, -y))
                .is_some_and(|m| m.iter().zip(coeffs).all(|(m, c)| *m == c.conj()));
            if !crossed && !mirrored {
                return Err(format!(
                    "`{}` of `{}`: the weights at the displacements ({x}, {y}) and ({}, {}) are not conjugate",
                    w.name, model.name, -x, -y
                ));
            }
            for (imaginary, part) in complex_parts(coeffs) {
                let Some(part) = part else { continue };
                let suffix = if imaginary { ".im" } else { "" };
                series.push((
                    format!("{}.w[{}]{suffix}", w.name, shift_index([x, y], planar)),
                    SeriesKind::Weight {
                        weight: w.name.to_string(),
                        delta: x,
                        row: y,
                        imaginary,
                    },
                    part,
                ));
            }
        }
        series.extend(weight_points(&points, &w.name, &table, orders));
    }
    let cell_positions: Vec<[i32; 2]> = model
        .host
        .as_ref()
        .and_then(|host| {
            cx.hir.items.iter().find_map(|(_, item)| {
                if let weyl_hir::Item::Given(g) = item
                    && g.names.iter().any(|n| n == host)
                    && let weyl_hir::GivenIdentity::Lattice(spec) = &g.identity
                    && let Some(c) = &spec.cell
                    && !c.positions.is_empty()
                {
                    Some(
                        c.positions
                            .iter()
                            .map(|p| {
                                [
                                    p.first().copied().unwrap_or(0),
                                    p.get(1).copied().unwrap_or(0),
                                ]
                            })
                            .collect(),
                    )
                } else {
                    None
                }
            })
        })
        .unwrap_or_default();
    for sf in &struct_factors {
        let dressed =
            |name: &smol_str::SmolStr| probes.iter().find(|(n, _)| n == name).map(|(_, d)| d);
        let mut ops = Vec::with_capacity(sf.observables.len());
        for obs in &sf.observables {
            if let Some(d) = dressed(obs) {
                ops.push(d);
            }
        }
        if ops.len() != sf.observables.len() {
            continue;
        }
        let orders = ops.iter().map(|d| d.order as usize).min().unwrap_or(0) + 1;
        let positions: Vec<[i32; 2]> = if cell_positions.len() == ops.len() {
            cell_positions.clone()
        } else {
            vec![[0, 0]; ops.len()]
        };
        let mut combined: std::collections::BTreeMap<(i32, i32), Vec<CRational>> =
            std::collections::BTreeMap::new();
        for (a, left) in ops.iter().enumerate() {
            for (b, right) in ops.iter().enumerate() {
                let pair_table =
                    weyl_series::sw_particle::one_particle_weight(cell, left, right)
                        .map_err(|reason| format!("`{}` of `{}`: {reason}", sf.name, model.name))?;
                let dr = [
                    positions[a][0] - positions[b][0],
                    positions[a][1] - positions[b][1],
                ];
                for (&(dx, dy), coeffs) in &pair_table {
                    let shifted = (dx - dr[0], dy - dr[1]);
                    let entry = combined
                        .entry(shifted)
                        .or_insert_with(|| vec![CRational::zero(); orders]);
                    for (dst, src) in entry.iter_mut().zip(coeffs) {
                        *dst = &*dst + src;
                    }
                }
            }
        }
        combined
            .entry((0, 0))
            .or_insert_with(|| vec![CRational::zero(); orders]);
        for (&(x, y), coeffs) in combined.iter().filter(|(d, _)| forward(&[d.0, d.1])) {
            for (imaginary, part) in complex_parts(coeffs) {
                let Some(part) = part else { continue };
                let suffix = if imaginary { ".im" } else { "" };
                series.push((
                    format!("{}.w[{}]{suffix}", sf.name, shift_index([x, y], planar)),
                    SeriesKind::Weight {
                        weight: sf.name.to_string(),
                        delta: x,
                        row: y,
                        imaginary,
                    },
                    part,
                ));
            }
        }
        series.extend(weight_points(&points, &sf.name, &combined, orders));
    }
    for (name, kind, coeffs) in series {
        let kernel = TirKernel::SeriesTable {
            var: var.clone(),
            coeffs,
            err: err.clone(),
        };
        cx.tir_kernels.push(kernel.clone());
        cx.series.push(NamedSeries {
            coefficient_coverage: Vec::new(),
            slice: None,
            name,
            source: model.name.to_string(),
            fixed: Default::default(),
            kind,
            kernel,
        });
    }
    if let Some(obj) = node.params.as_object_mut() {
        obj.insert(
            "one_particle".into(),
            serde_json::json!({
                "level_states": sector.multiplicity,
                "max_displacement": sector.hops.keys().map(|d| d.0.abs().max(d.1.abs())).max().unwrap_or(0),
            }),
        );
    }
    Ok(())
}

fn sw_diagnostic(label: &str, kind: SwExpansionKind, err: &SwError) -> Diagnostic {
    let method = kind.method();
    let code = match err {
        SwError::NotHermitian { .. } => DiagCode::E0301,
        SwError::Internal(_) => DiagCode::E0520,
        SwError::Deadline | SwError::Exhausted(_) | SwError::Budget { .. } => DiagCode::E0330,
        _ => DiagCode::E0412,
    };
    Diagnostic::error(
        code,
        match err {
            SwError::Deadline | SwError::Exhausted(_) | SwError::Budget { .. } => {
                format!("{method} expansion of `{label}`: {err} before the first order completed")
            }
            _ => format!("{method} expansion of `{label}`: {err}"),
        },
    )
    .with_reasoning(kind.rule(), None, err.to_string())
    .with_help(match err {
        SwError::OrderLimit(_) => "use a total order of at most 200",
        SwError::IrrationalSpectrum { .. } => {
            "choose couplings of H₀ whose level differences are rational"
        }
        SwError::Budget { .. } => "lower the order or raise `max_terms`",
        SwError::Deadline => "increase --wall-minutes or lower the requested order",
        SwError::Exhausted(_) => "raise the session budget or lower the requested order",
        _ if kind == SwExpansionKind::Pcut => "see the premises of T-Pcut",
        _ => "see the premises of T-SW",
    })
}

fn sw_failure(node: &mut PassNode, kind: SwExpansionKind, err: &SwError) -> PassOutcome {
    node.state = NodeState::Failed;
    PassOutcome::Failed(sw_diagnostic(node.label.as_str(), kind, err))
}

/// The CPU time and the resident memory of the process against the session budget.
fn gauge(budget: &weyl_mcp::SessionBudget) -> weyl_series::sw::Gauge {
    let cpu_ms = (budget.cpu_hours * 3_600_000.0) as u64;
    let bytes = u64::from(budget.max_mem_gb) << 30;
    let started = crate::mcp::process_cpu_ms();
    weyl_series::sw::Gauge(std::sync::Arc::new(move || {
        if let (Some(before), Some(now)) = (started, crate::mcp::process_cpu_ms())
            && now.saturating_sub(before) >= cpu_ms
        {
            return Some("CPU");
        }
        crate::mcp::resident_bytes()
            .is_some_and(|resident| resident > bytes)
            .then_some("memory")
    }))
}

/// How far an expansion got and what it cost.
struct Progress {
    trunc: weyl_types::Trunc,
    terms_peak: usize,
    requested: u32,
    stopped: Option<SwError>,
}

impl Progress {
    fn of<W: weyl_canonical::Monomial, C: weyl_canonical::Coefficient>(
        result: &SwResult<W, C>,
        requested: u32,
    ) -> Self {
        Self {
            trunc: result.trunc(),
            terms_peak: result.peak_terms,
            requested,
            stopped: result.stopped.clone(),
        }
    }
}

/// Record `H_eff`, its remainder and its coefficient kernels on the node and the context.
/// An expansion a limit ended early is recorded through its last complete order and the
/// node stays pending.
fn record(
    node: &mut PassNode,
    cx: &mut PassCx,
    effective: SwEffective,
    progress: Progress,
    t0: Instant,
) -> PassOutcome {
    let Progress {
        trunc,
        terms_peak,
        requested,
        stopped,
    } = progress;
    let reached = *effective.order();
    // A fallback can extend this run. Combine its actual remainder with the
    // source contract, not with the lower order left on the node by a prior run.
    node.out_err.trunc = cx
        .hir
        .types
        .named_types
        .get(&node.label)
        .map_or_else(|| trunc.clone(), |typed| typed.err.trunc.join(&trunc));
    if let Some(obj) = node.params.as_object_mut() {
        obj.insert("order".into(), serde_json::json!(effective.order()));
        if stopped.is_some() {
            obj.insert("requested_order".into(), serde_json::json!(requested));
        } else {
            obj.remove("requested_order");
        }
        obj.insert(
            "energy_transfers".into(),
            serde_json::json!(effective.transfers()),
        );
    }
    cx.remove_operator(effective.name());
    // A kernel holds numbers; a series over symbolic energy scales has none.
    if let Ok(numeric) = effective.numeric() {
        cx.tir_kernels
            .extend(coefficient_kernels(numeric, &node.out_err));
    }
    if let Err(why) = crate::sw_observables::manifold::record(cx, &effective, &node.out_err) {
        node.state = NodeState::Failed;
        return PassOutcome::Failed(Diagnostic::error(DiagCode::E0412, why));
    }
    cx.effective.push(effective);
    node.state = NodeState::Done;
    let mut rec = TelemetryRecord::done(
        &cx.run_id,
        node.pass.as_str(),
        &node.out_err,
        t0.elapsed().as_millis() as u64,
    );
    rec.ir.layer = "SIR".to_string();
    rec.ir.terms_peak = terms_peak as u64;
    rec.ir.clusters = 1;
    if let Some(limit) = stopped {
        node.state = NodeState::Pending;
        rec.status = "needs_more".into();
        rec.hints.push(format!(
            "{limit}: H_eff complete through order {reached} of {requested}"
        ));
    }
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
    /// Compare with the numerical spectrum at the point `at` as well.
    #[serde(default)]
    pub diagonalize: bool,
    /// The point of the numerical comparison: the perturbation and its rational value.
    #[serde(default)]
    pub at: Vec<(String, String)>,
}

#[derive(Default)]
pub struct SwSpectrumOraclePass;

impl Pass for SwSpectrumOraclePass {
    const NAME: &'static str = "oracle.sw_spectrum";
    type Params = SwOracleParams;

    fn run(&self, node: &mut PassNode, cx: &mut PassCx, p: &Self::Params) -> PassOutcome {
        let t0 = Instant::now();
        let (Some(model), Some(effective)) = (
            model_for(cx, &p.target),
            cx.effective.iter().find(|e| *e.name() == p.target),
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
                effective.order(),
                p.target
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
        let order = p
            .order
            .map_or(*effective.order(), |n| n.min(*effective.order()));
        let effective = if order < *effective.order() {
            Cow::Owned(effective.through_order(order))
        } else {
            Cow::Borrowed(effective)
        };
        let lattice_check = model.lattice().is_some();
        if lattice_check && p.diagonalize {
            node.state = NodeState::Failed;
            return PassOutcome::Failed(weyl_syntax::ClaimFailure::Undecided(weyl_syntax::ClaimCause::Unsupported).diagnostic(
                format!(
                    "`{}` is an effective Hamiltonian per unit cell of a lattice; exact diagonalization compares on a finite cluster",
                    p.target
                ),
            ));
        }
        let clusters = cx.sw_clusters.get(model.name().as_str());
        if lattice_check && clusters.is_none() {
            node.state = NodeState::Pending;
            return PassOutcome::NeedsMore {
                hint: format!(
                    "the clusters of `{}` are not at hand; run `sw.expand` first",
                    p.target
                ),
            };
        }
        let samples = match checked_points(model, &effective, p) {
            Ok(samples) => samples,
            Err(diagnostic) => {
                node.state = NodeState::Failed;
                return PassOutcome::Failed(diagnostic);
            }
        };
        let Sample {
            model: check_model,
            effective: check_eff,
            h0_at: specialized_h0_at,
        } = &samples[0];
        let (check_model, check_eff) = (check_model.as_ref(), check_eff.as_ref());
        let mut tested_h0_points: Vec<&[(String, Rational)]> = Vec::new();
        let mut failed_h0_point: Option<&[(String, Rational)]> = None;
        let (verdict, report, footprint, footprint_report) = match clusters {
            Some(clusters) if lattice_check => check_clusters(clusters, order),
            _ => {
                let mut worst = check_cluster(check_model, check_eff);
                for (at, sample) in samples.iter().enumerate() {
                    let checked = if at == 0 {
                        None
                    } else {
                        Some(check_cluster(&sample.model, &sample.effective))
                    };
                    let (v, _, f, _) = checked.as_ref().unwrap_or(&worst);
                    let failed = matches!(v, Verdict::Fail(_)) || matches!(f, Verdict::Fail(_));
                    if !sample.h0_at.is_empty() {
                        tested_h0_points.push(&sample.h0_at);
                        if failed {
                            failed_h0_point = Some(&sample.h0_at);
                        }
                    }
                    if let Some((v, r, f, fr)) = checked {
                        if severity(&v) > severity(&worst.0) {
                            (worst.0, worst.1) = (v, r);
                        }
                        if severity(&f) > severity(&worst.2) {
                            (worst.2, worst.3) = (f, fr);
                        }
                    }
                    if failed {
                        break;
                    }
                }
                worst
            }
        };
        let footprint_status = match &footprint {
            Verdict::Pass => "pass",
            Verdict::Fail(_) => "fail",
            Verdict::Inconclusive { .. } => "inconclusive",
        };
        let footprint_note = match &footprint {
            Verdict::Inconclusive { reason, .. } => Some(format!("footprint criterion: {reason}")),
            _ => None,
        };
        let spectrum_status = match &verdict {
            Verdict::Pass => "pass",
            Verdict::Fail(_) => "fail",
            Verdict::Inconclusive { .. } => "inconclusive",
        };
        let verdict = match (verdict, footprint) {
            (Verdict::Fail(d), _) => Verdict::Fail(d),
            (_, Verdict::Fail(d)) => Verdict::Fail(d),
            (v, _) => v,
        };
        let verdict = crate::pass::comparison_verdict(verdict, p.order, order);
        let numerical = if p.diagonalize {
            let result = (|| -> Result<_, String> {
                let ed_at: Vec<&(String, String)> =
                    p.at.iter()
                        .filter(|(k, _)| !specialized_h0_at.iter().any(|(name, _)| name == k))
                        .collect();
                let [(parameter, value)] = ed_at.as_slice() else {
                    return Err(
                        "specify exact diagonalization at parameter = rational value".into(),
                    );
                };
                if check_model.perturbations.len() != 1
                    || parameter != check_model.perturbations[0].0.as_str()
                {
                    return Err("ED parameter must name the single SW perturbation".into());
                }
                let value = value
                    .parse::<Rational>()
                    .map_err(|_| "the ED parameter value must be a rational number")?;
                weyl_oracle::sw::diagonalize_sw(check_model, check_eff, value)
            })();
            match result {
                Ok(error) => Some(error),
                Err(message) => {
                    node.state = NodeState::Failed;
                    return PassOutcome::Failed(
                        weyl_syntax::ClaimFailure::Undecided(weyl_syntax::ClaimCause::NormalForm)
                            .diagnostic(message),
                    );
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
        let mut spectral_error = None;
        if let Some(mut error) = numerical {
            error.h0_at = specialized_h0_at.clone();
            if !verdict.is_pass() {
                error.certified_bound = None;
            }
            if let Some(previous) = cx.spectral_errors.iter().rev().find(|e| {
                e.target == error.target && e.order == error.order && e.h0_at == error.h0_at
            }) && previous.max_error > previous.solver_residual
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
            if let Some(b) = &error.certified_bound {
                rec.hints.push(format!(
                    "certified SW remainder bound [{}] at {} = {}: ≤ {:.6e} (Δ = {}, ‖V‖₁ ≤ {}, C = {})",
                    error.target,
                    error.parameter,
                    error.value,
                    b.bound,
                    b.gap,
                    b.perturbation_norm,
                    b.resolvent
                ));
            }
            spectral_error = Some(error);
        }
        let mut coverage = Vec::new();
        let mut by_order = std::collections::BTreeMap::<u32, Vec<_>>::new();
        for (powers, _) in &check_eff.terms {
            let degree = powers.iter().copied().map(u32::from).sum();
            by_order.entry(degree).or_default().push(powers);
        }
        for degree in 1..=order {
            let checked = if first_bad_order == Some(degree) {
                "fail"
            } else if spectrum_status == "pass" && footprint_status != "fail" {
                "pass"
            } else {
                "inconclusive"
            };
            coverage.push(serde_json::json!({
                "order":degree, "powers":by_order.remove(&degree).unwrap_or_default(),
                "variables":effective.vars(), "truncated_at":order,
                "spectrum":spectrum_status, "footprint":footprint_status,
                "embedding_counts":lattice_check.then_some("pass"), "verdict":checked,
            }));
        }
        if let Some(last) = p.order.filter(|&n| n > order) {
            coverage.push(serde_json::json!({
                "from":order+1, "through":last, "truncated_at":order,
                "verdict":"inconclusive",
            }));
        }
        let format_h0_pt = |pts: &[(String, Rational)]| -> String {
            pts.iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let h0_scope_labels: Vec<String> = tested_h0_points
            .iter()
            .map(|pts| format_h0_pt(pts))
            .collect();
        let failed_h0_label = failed_h0_point.map(format_h0_pt);
        if !h0_scope_labels.is_empty() {
            if let Some(ref fail_pt) = failed_h0_label {
                rec.hints.push(format!(
                    "symbolic H₀ checked at specialization(s): {} (failed at {fail_pt})",
                    h0_scope_labels.join("; ")
                ));
            } else if status == "pass" {
                rec.hints.push(format!(
                    "symbolic H₀ verified at specialization(s): {}",
                    h0_scope_labels.join("; ")
                ));
            } else {
                rec.hints.push(format!(
                    "symbolic H₀ checked at specialization(s): {} ({status})",
                    h0_scope_labels.join("; ")
                ));
            }
        }
        let oracle_scope = if h0_scope_labels.is_empty() {
            "modular trace identities and H₀ manifold splitting moments".to_string()
        } else {
            format!(
                "modular trace identities and H₀ manifold splitting moments at H₀ specialization(s): {}",
                h0_scope_labels.join("; ")
            )
        };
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
                "coefficient_coverage": coverage,
                "h0_specializations": h0_scope_labels,
                "failed_h0_specialization": failed_h0_label,
                "scope": oracle_scope,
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
        cx.spectral_errors.extend(spectral_error);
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

/// A numeric instance of an expansion and the values of the energy scales it is taken at.
struct Sample<'a> {
    model: Cow<'a, FermiSwModel>,
    effective: Cow<'a, EffectiveHamiltonian>,
    h0_at: Vec<(String, Rational)>,
}

/// The numeric instances the reference checks: the expansion itself, or a symbolic one at
/// the scales `p.at` gives, the others at primes. There is always at least one.
fn checked_points<'a>(
    model: &'a SwModel,
    effective: &'a SwEffective,
    p: &SwOracleParams,
) -> Result<Vec<Sample<'a>>, Diagnostic> {
    const PRIMES: [i64; 14] = [5, 11, 17, 23, 29, 37, 43, 53, 61, 71, 79, 83, 89, 97];
    let fail = |message: String| Err(Diagnostic::error(DiagCode::E0412, message));
    let mut seen_at = std::collections::BTreeSet::new();
    for (name, _) in &p.at {
        if !seen_at.insert(name.as_str()) {
            return fail(format!(
                "duplicate assignment for `{name}` in comparison of `{}`",
                model.name()
            ));
        }
    }
    let h0_params = match (model.numeric(), effective.numeric()) {
        (Ok(model), Ok(effective)) => {
            return Ok(vec![Sample {
                model: Cow::Borrowed(model),
                effective: Cow::Borrowed(effective),
                h0_at: Vec::new(),
            }]);
        }
        (Err(params), Err(_)) => params,
        _ => {
            return fail(format!(
                "`{}` is expanded over another coefficient field than its model",
                model.name()
            ));
        }
    };
    let mut given: Vec<Option<Rational>> = Vec::with_capacity(h0_params.len());
    for name in h0_params {
        given.push(match p.at.iter().find(|(k, _)| k == name.as_str()) {
            Some((_, raw)) => match raw.parse() {
                Ok(value) => Some(value),
                Err(_) => return fail(format!("value for `{name}` must be a rational number")),
            },
            None => None,
        });
    }
    let missing: Vec<&str> = h0_params
        .iter()
        .zip(&given)
        .filter(|(_, value)| value.is_none())
        .map(|(name, _)| name.as_str())
        .collect();
    if p.diagonalize && !missing.is_empty() {
        return fail(format!(
            "exact diagonalization of `{}` requires explicit values for symbolic H₀ scale(s): {}",
            model.name(),
            missing.join(", ")
        ));
    }
    // At least `order + 1` distinct non-proportional prime tuples, so that a univariate
    // defect of degree ≤ order cannot vanish on all of them.
    let (wanted, shifts) = if missing.is_empty() {
        (1, 1)
    } else {
        ((*effective.order() as usize + 1).clamp(3, 6), PRIMES.len())
    };
    let mut samples: Vec<Sample> = Vec::with_capacity(wanted);
    for shift in 0..shifts {
        let values: Vec<Rational> = given
            .iter()
            .enumerate()
            .map(|(at, fixed)| {
                fixed.clone().unwrap_or_else(|| {
                    Rational::from_i64(PRIMES[(at * (shift + 1) + shift) % PRIMES.len()])
                })
            })
            .collect();
        let (Some(model), Some(effective)) = (model.at(&values), effective.at(&values)) else {
            continue;
        };
        let h0_at: Vec<(String, Rational)> = h0_params
            .iter()
            .map(ToString::to_string)
            .zip(values)
            .collect();
        if samples.iter().all(|s| s.h0_at != h0_at) {
            samples.push(Sample {
                model: Cow::Owned(model),
                effective: Cow::Owned(effective),
                h0_at,
            });
        }
        if samples.len() == wanted {
            break;
        }
    }
    if samples.is_empty() {
        return fail(format!(
            "symbolic energy denominator of `{}` vanishes at the evaluation point",
            model.name()
        ));
    }
    Ok(samples)
}

type ClusterCheck = (
    Verdict,
    weyl_oracle::sw::SwSpectrumReport,
    Verdict,
    weyl_oracle::sw::FootprintReport,
);

/// The spectrum and the footprint criterion on one finite cluster.
fn check_cluster(model: &FermiSwModel, effective: &EffectiveHamiltonian) -> ClusterCheck {
    let (verdict, report) = weyl_oracle::sw::check_sw_spectrum(model, effective);
    let (footprint, footprint_report) = weyl_oracle::sw::check_sw_footprint(model, effective);
    (verdict, report, footprint, footprint_report)
}

fn severity(verdict: &Verdict) -> u8 {
    match verdict {
        Verdict::Pass => 0,
        Verdict::Inconclusive { .. } => 1,
        Verdict::Fail(_) => 2,
    }
}

/// The spectrum and footprint criteria on every finite cluster of a lattice expansion,
/// through `order`: the first failure, else the first inconclusive verdict, else a pass;
/// the reports add up.
fn check_clusters(clusters: &[(FermiSwModel, EffectiveHamiltonian)], order: u32) -> ClusterCheck {
    let merge = |total: &mut Verdict, one: Verdict| {
        if severity(&one) > severity(total) {
            *total = one;
        }
    };
    let mut verdict = Verdict::Pass;
    let mut footprint = Verdict::Pass;
    let mut report = weyl_oracle::sw::SwSpectrumReport::default();
    let mut footprint_report = weyl_oracle::sw::FootprintReport::default();
    for (model, effective) in clusters {
        let effective = if order < effective.order {
            Cow::Owned(effective.through_order(order))
        } else {
            Cow::Borrowed(effective)
        };
        let (v, r, f, fr) = check_cluster(model, &effective);
        merge(&mut verdict, v);
        report.blocks += r.blocks;
        report.largest_block = report.largest_block.max(r.largest_block);
        report.powers = report.powers.max(r.powers);
        report.rays = report.rays.max(r.rays);
        report.primes = report.primes.max(r.primes);
        report.comparisons += r.comparisons;
        report.manifolds_skipped += r.manifolds_skipped;
        report.coverage.extend(r.coverage);
        merge(&mut footprint, f);
        footprint_report.monomials += fr.monomials;
        footprint_report.footprints += fr.footprints;
        footprint_report.largest = footprint_report.largest.max(fr.largest);
    }
    (verdict, report, footprint, footprint_report)
}

/// Render an effective Hamiltonian for `weylc run`, one line per parameter monomial, then
/// its reduced form when the model has a symmetry group.
pub fn format_effective(effective: &SwEffective) -> String {
    let mut out = String::new();
    match effective {
        SwEffective::Numeric(e) => {
            for (exponent, terms) in &e.terms {
                let body = format_fermi_terms(terms, &e.modes, &e.bose_modes, &e.spins);
                out.push_str(&format!("  {} · [{body}]\n", e.format_monomial(exponent)));
            }
        }
        SwEffective::Symbolic(Symbolic { h0_params, data: e }) => {
            for (exponent, terms) in &e.terms {
                let parts: Vec<String> = terms
                    .iter()
                    .map(|t| {
                        let c = t.coeff.format_with_vars(h0_params);
                        match t
                            .format_operator(&e.modes, &e.bose_modes, &e.spins)
                            .as_str()
                        {
                            "1" => c,
                            op => format!("({c}) {op}"),
                        }
                    })
                    .collect();
                let body = if parts.is_empty() {
                    "0".to_string()
                } else {
                    parts.join(" + ")
                };
                out.push_str(&format!("  {} · [{body}]\n", e.format_monomial(exponent)));
            }
        }
    }
    if let Some(r) = effective.reduced() {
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
                format_fermi_terms(
                    op,
                    effective.modes(),
                    effective.bose_modes(),
                    effective.spins()
                )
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

/// A finite cluster of an expansion with its effective Hamiltonian, both over numbers.
pub fn export_cluster(
    model: &SwModel,
    index: Option<usize>,
) -> Result<(FermiSwModel, EffectiveHamiltonian), String> {
    let model = model.numeric().map_err(|h0_params| {
        format!(
            "`{}` has symbolic H₀ energy denominators ({}); fix units (e.g. `units {} = 1`) before exporting a numeric ED cluster",
            model.name(),
            h0_params.join(", "),
            h0_params.first().map_or("U", smol_str::SmolStr::as_str)
        )
    })?;
    let bare = match (model.lattice, index) {
        (Some(lattice), _) => weyl_series::sw_lattice::representative_model(model, lattice, index)?,
        (None, None) => model.clone(),
        (None, Some(_)) => {
            return Err("--cluster selects a linked cluster on a periodic lattice".into());
        }
    };
    let opts = SwOptions {
        order: bare.order,
        ..SwOptions::default()
    };
    let bare = SwModel::Numeric(bare);
    let effective = expand_finite(&bare, &opts)
        .and_then(|result| complete(*bare.kind(), result))
        .map_err(|d| d.message)?;
    match (bare, effective) {
        (SwModel::Numeric(bare), SwEffective::Numeric(effective)) => Ok((bare, effective)),
        _ => Err("internal: a numeric model has a symbolic expansion".into()),
    }
}
