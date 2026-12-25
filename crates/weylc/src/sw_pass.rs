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
    fermi_terms, format_fermi_terms, mixed_poly_with_bose_caps, mixed_terms,
};
use weyl_mcp::{OracleTelemetry, TelemetryRecord};
use weyl_num::Rational;
use weyl_oracle::Verdict;
use weyl_series::sw::{
    OrbitFrame, SwError, SwOptions, SwProblem, SwResult, schrieffer_wolff_fermi,
    schrieffer_wolff_in, schrieffer_wolff_mixed,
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
    schrieffer_wolff_fermi(problem, opts)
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
                        re: term.re.clone(),
                        im: term.im.clone(),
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
            for (imaginary, coefficient) in [(false, &term.re), (true, &term.im)] {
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
                        spin,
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
            gauge: Some(gauge(&cx.budget)),
            ..SwOptions::default()
        };
        if let Some(max) = p.max_terms {
            opts.max_terms = max;
        }
        if let Some(lattice) = model.lattice {
            return run_lattice(node, cx, &model, lattice, &opts, p.clusters.as_ref(), t0);
        }
        if p.max_terms.is_none()
            && let Some((cached_model, cached)) = cx.hir.expanded_sw.get(model.name.as_str())
            && cached_model == &model
            && cached.order == order
        {
            let cached = cached.clone();
            let vars: Vec<&str> = cached.vars.iter().map(smol_str::SmolStr::as_str).collect();
            let progress = Progress {
                trunc: weyl_types::Trunc::total_trunc(&vars, cached.order + 1),
                terms_peak: cached
                    .reduced
                    .as_ref()
                    .and_then(|r| r.seed_peak)
                    .unwrap_or_else(|| {
                        cached.terms.iter().map(|(_, t)| t.len()).max().unwrap_or(0)
                    }),
                requested: opts.order,
                stopped: None,
            };
            let mut outcome = record(node, cx, cached, progress, t0);
            if let PassOutcome::Done { telemetry } = &mut outcome {
                telemetry
                    .hints
                    .push("reused SW expansion from elaboration cache".into());
            }
            return outcome;
        }
        if !model.bose_modes.is_empty() || !model.spins.is_empty() {
            return run_mixed(node, cx, &model, &opts, t0);
        }
        let problem = fermi_problem(&model);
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
        let effective = match fermi_effective(&model, &result, reduced) {
            Ok(eff) => eff,
            Err(err) => return sw_failure(node, &err),
        };
        let progress = Progress::of(&result, opts.order);
        record(node, cx, effective, progress, t0)
    }
}

fn fermi_problem(model: &FermiSwModel) -> SwProblem<weyl_canonical::FermiWord> {
    SwProblem {
        h0: to_poly(&model.h0),
        perturbations: model
            .perturbations
            .iter()
            .map(|(name, terms)| (name.clone(), to_poly(terms)))
            .collect(),
        higher: model
            .higher
            .iter()
            .map(|(e, terms)| (e.clone(), to_poly(terms)))
            .collect(),
    }
}

fn transfers_of<W: weyl_canonical::Monomial>(result: &SwResult<W>) -> Vec<Vec<String>> {
    result
        .transfers
        .iter()
        .map(|ts| ts.iter().map(ToString::to_string).collect())
        .collect()
}

fn dress_fermi_probes(
    model: &FermiSwModel,
    result: &SwResult<weyl_canonical::FermiWord>,
) -> Result<std::collections::BTreeMap<smol_str::SmolStr, weyl_hir::sir::SwTermSeries>, SwError> {
    use std::collections::BTreeMap;
    let mut out = BTreeMap::new();
    let n_vars = result.vars.len();
    let opts = SwOptions {
        order: result.order,
        ..SwOptions::default()
    };
    for (name, poly_terms) in &model.dressed_probes {
        let mut combined: BTreeMap<Vec<u8>, weyl_canonical::Poly<weyl_canonical::FermiWord>> =
            BTreeMap::new();
        for (base_exp, terms) in poly_terms {
            let base_deg: u32 = base_exp.iter().map(|&k| u32::from(k)).sum();
            if base_deg > result.order {
                continue;
            }
            let rem_order = result.order - base_deg;
            let op = weyl_hir::fermi_poly(terms);
            let tr = weyl_series::sw::transformed_fermi(
                &result.generator,
                &op,
                n_vars,
                rem_order,
                &opts,
            );
            if let Some(limit) = tr.stopped {
                return Err(limit);
            }
            if tr.order < rem_order {
                return Err(SwError::Internal(format!(
                    "dressed observable `{name}` completed only through order {} of {rem_order}",
                    tr.order
                )));
            }
            for (e, part) in tr.series {
                let shifted: Vec<u8> = base_exp.iter().zip(&e).map(|(&a, &b)| a + b).collect();
                *combined
                    .entry(shifted)
                    .or_insert_with(weyl_canonical::Poly::zero) += part;
            }
        }
        combined.retain(|_, op| !op.is_zero());
        out.insert(
            name.clone(),
            combined
                .into_iter()
                .map(|(e, op)| (e, fermi_terms(&op)))
                .collect(),
        );
    }
    Ok(out)
}

fn dress_mixed_probes(
    model: &FermiSwModel,
    result: &SwResult<weyl_hir::MixedWord>,
) -> Result<std::collections::BTreeMap<smol_str::SmolStr, weyl_hir::sir::SwTermSeries>, SwError> {
    use std::collections::BTreeMap;
    let mut out = BTreeMap::new();
    let n_vars = result.vars.len();
    let opts = SwOptions {
        order: result.order,
        ..SwOptions::default()
    };
    for (name, poly_terms) in &model.dressed_probes {
        let mut combined: BTreeMap<Vec<u8>, weyl_canonical::Poly<weyl_hir::MixedWord>> =
            BTreeMap::new();
        for (base_exp, terms) in poly_terms {
            let base_deg: u32 = base_exp.iter().map(|&k| u32::from(k)).sum();
            if base_deg > result.order {
                continue;
            }
            let rem_order = result.order - base_deg;
            let Some(op) = mixed_poly_with_bose_caps(terms, &model.spins, &model.bose_max_occ)
            else {
                return Err(SwError::Internal(format!(
                    "dressed observable `{name}` names a spin or boson cap outside `{}`",
                    model.name
                )));
            };
            let tr = weyl_series::sw::transformed_mixed(
                &result.generator,
                &op,
                n_vars,
                rem_order,
                &opts,
            );
            if let Some(limit) = tr.stopped {
                return Err(limit);
            }
            if tr.order < rem_order {
                return Err(SwError::Internal(format!(
                    "dressed observable `{name}` completed only through order {} of {rem_order}",
                    tr.order
                )));
            }
            for (e, part) in tr.series {
                let shifted: Vec<u8> = base_exp.iter().zip(&e).map(|(&a, &b)| a + b).collect();
                *combined
                    .entry(shifted)
                    .or_insert_with(weyl_canonical::Poly::zero) += part;
            }
        }
        combined.retain(|_, op| !op.is_zero());
        out.insert(
            name.clone(),
            combined
                .into_iter()
                .map(|(e, op)| (e, mixed_terms(&op)))
                .collect(),
        );
    }
    Ok(out)
}

fn fermi_effective(
    model: &FermiSwModel,
    result: &SwResult<weyl_canonical::FermiWord>,
    reduced: Option<ReducedForm>,
) -> Result<EffectiveHamiltonian, SwError> {
    let dressed = dress_fermi_probes(model, result)?;
    Ok(EffectiveHamiltonian {
        name: model.name.clone(),
        vars: result.vars.clone(),
        order: result.order,
        modes: model.modes.clone(),
        bose_modes: Vec::new(),
        spins: Vec::new(),
        terms: result
            .h_eff
            .iter()
            .map(|(e, op)| (e.clone(), fermi_terms(op)))
            .collect(),
        dressed,
        transfers: transfers_of(result),
        reduced,
        cell: None,
    })
}

/// `None` when a term names a spin or a weight the cluster does not declare.
fn mixed_problem(model: &FermiSwModel) -> Option<SwProblem<weyl_hir::MixedWord>> {
    let poly = |terms: &[weyl_hir::FermiTerm]| {
        mixed_poly_with_bose_caps(terms, &model.spins, &model.bose_max_occ)
    };
    Some(SwProblem {
        h0: poly(&model.h0)?,
        perturbations: model
            .perturbations
            .iter()
            .map(|(name, terms)| Some((name.clone(), poly(terms)?)))
            .collect::<Option<Vec<_>>>()?,
        higher: model
            .higher
            .iter()
            .map(|(e, terms)| Some((e.clone(), poly(terms)?)))
            .collect::<Option<Vec<_>>>()?,
    })
}

fn mixed_effective(
    model: &FermiSwModel,
    result: &SwResult<weyl_hir::MixedWord>,
) -> Result<EffectiveHamiltonian, SwError> {
    let dressed = dress_mixed_probes(model, result)?;
    Ok(EffectiveHamiltonian {
        name: model.name.clone(),
        vars: result.vars.clone(),
        order: result.order,
        modes: model.modes.clone(),
        bose_modes: model.bose_modes.clone(),
        spins: model.spins.clone(),
        terms: result
            .h_eff
            .iter()
            .map(|(e, op)| (e.clone(), mixed_terms(op)))
            .collect(),
        dressed,
        transfers: transfers_of(result),
        reduced: None,
        cell: None,
    })
}

/// Wall-clock seconds an expansion may take while a program is checked.
const CHECK_EXPANSION_SECONDS: u64 = 60;

/// The effective Hamiltonian of a finite cluster model through its full order, for the
/// statements that read it as an operator while the program is checked.
pub fn effective_hamiltonian(model: &FermiSwModel) -> Result<EffectiveHamiltonian, Diagnostic> {
    expand_finite(
        model,
        Some(Instant::now() + std::time::Duration::from_secs(CHECK_EXPANSION_SECONDS)),
    )
}

fn expand_finite(
    model: &FermiSwModel,
    deadline: Option<Instant>,
) -> Result<EffectiveHamiltonian, Diagnostic> {
    if model.lattice.is_some() {
        return Err(Diagnostic::error(
            DiagCode::E0412,
            format!("`{}` is expanded on a lattice of symbolic size", model.name),
        ));
    }
    let opts = SwOptions {
        order: model.order,
        deadline,
        ..SwOptions::default()
    };
    let failed = |err: SwError| sw_diagnostic(model.name.as_str(), &err);
    let (effective, stopped) = if model.bose_modes.is_empty() && model.spins.is_empty() {
        let ground = ground_space_bound(model);
        let result = expand(model, &fermi_problem(model), &opts).map_err(failed)?;
        let reduced = match model
            .symmetry
            .as_ref()
            .map(|sym| reduce(model, sym, &result.h_eff, &result.seeds, ground.as_ref()))
        {
            None => None,
            Some(Ok(mut r)) => {
                r.seed_peak = (result.frame_order > 1).then_some(result.peak_terms);
                Some(r)
            }
            Some(Err(msg)) => {
                return Err(Diagnostic::error(
                    DiagCode::E0520,
                    format!(
                        "internal: Schrieffer–Wolff expansion of `{}`: {msg}",
                        model.name
                    ),
                )
                .with_help("the expansion broke a symmetry of H₀ and V; please report this"));
            }
        };
        (
            fermi_effective(model, &result, reduced).map_err(failed)?,
            result.stopped,
        )
    } else {
        let problem = mixed_problem(model).ok_or_else(|| {
            Diagnostic::error(
                DiagCode::E0520,
                format!(
                    "the cluster model of `{}` names a spin or a weight it does not declare",
                    model.name
                ),
            )
        })?;
        let result = schrieffer_wolff_mixed(&problem, &opts).map_err(failed)?;
        (
            mixed_effective(model, &result).map_err(failed)?,
            result.stopped,
        )
    };
    match stopped {
        Some(limit) => Err(Diagnostic::error(
            DiagCode::E0330,
            format!(
                "the expansion of `{}` stops at order {} of {}: {limit}",
                model.name, effective.order, model.order
            ),
        )
        .with_reasoning("T-SW", None, limit.to_string())
        .with_help("lower the order or raise the session budget")),
        None => Ok(effective),
    }
}

/// The expansion of a cluster with boson modes or spins, on fermion ⊗ boson ⊗ spin
/// words. `H₀` must be quadratic in the bosons (`ω a†a`) for `ad_{H₀}` to have a finite
/// rational spectrum on each monomial; the expansion reports an irrational or unbounded
/// spectrum otherwise. The symmetry reduction and the ground-space bound read the
/// fermion Fock space, so a mixed cluster's `H_eff` is recorded unreduced.
fn run_mixed(
    node: &mut PassNode,
    cx: &mut PassCx,
    model: &FermiSwModel,
    opts: &SwOptions,
    t0: Instant,
) -> PassOutcome {
    let Some(problem) = mixed_problem(model) else {
        node.state = NodeState::Failed;
        return PassOutcome::Failed(Diagnostic::error(
            DiagCode::E0520,
            format!(
                "internal: the cluster model of `{}` names a spin or a weight it does not declare",
                node.label
            ),
        ));
    };
    let result = match schrieffer_wolff_mixed(&problem, opts) {
        Ok(r) => r,
        Err(err) => return sw_failure(node, &err),
    };
    let effective = match mixed_effective(model, &result) {
        Ok(eff) => eff,
        Err(err) => return sw_failure(node, &err),
    };
    let progress = Progress::of(&result, opts.order);
    record(node, cx, effective, progress, t0)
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
    use weyl_series::sw_lattice::{LatticeError, expand_lattice};
    let expansion = match expand_lattice(model, lattice, opts) {
        Ok(e) => e,
        Err(LatticeError::Sw(err)) => return sw_failure(node, &err),
        Err(error @ (LatticeError::Disagreement(_) | LatticeError::MissingSupport(..))) => {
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
            node.state = NodeState::Failed;
            let error = diag.to_compiler_diagnostic();
            cx.verdicts
                .push(("sw_embeddings".into(), Verdict::Fail(diag)));
            return PassOutcome::Failed(error);
        }
        Err(LatticeError::Model(reason)) => {
            node.state = NodeState::Failed;
            return PassOutcome::Failed(
                Diagnostic::error(
                    DiagCode::E0412,
                    format!(
                        "linked-cluster Schrieffer–Wolff expansion of `{}`: {reason}",
                        node.label
                    ),
                )
                .with_help(
                    "the expansion on a lattice takes a translation-invariant Hamiltonian whose unperturbed part acts on bounded groups of sites",
                ),
            );
        }
    };
    let vars: Vec<&str> = expansion
        .effective
        .vars
        .iter()
        .map(|v| v.as_str())
        .collect();
    let progress = Progress {
        trunc: weyl_types::Trunc::total_trunc(&vars, expansion.effective.order + 1),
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
                    "linked-cluster Schrieffer–Wolff expansion of `{}`: the recorded clusters are not the ones this model and order enumerate",
                    node.label
                ),
            )
            .with_help("drop `clusters` from the plan of `sw.expand` to enumerate them"),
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
    let mut outcome = record(node, cx, expansion.effective, progress, t0);
    if let PassOutcome::Done { telemetry } = &mut outcome {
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
    let Some(effective) = cx.effective.iter().find(|e| e.name == model.name) else {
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
    let err = Err::perturbative(weyl_types::Trunc::box_trunc(&[(
        var.as_str(),
        effective.order + 1,
    )]));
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
    let parts = |coeffs: &[weyl_canonical::CRational]| {
        let re: Vec<Rational> = coeffs.iter().map(|c| c.re.clone()).collect();
        let im: Vec<Rational> = coeffs.iter().map(|c| c.im.clone()).collect();
        let complex = im.iter().any(|c| !c.is_zero());
        [(false, Some(re)), (true, complex.then_some(im))]
    };
    let points = dispersion_points(&cx.hir);
    for d in &dispersions {
        for (&(x, y), coeffs) in sector.hops.iter().filter(|(d, _)| forward(&[d.0, d.1])) {
            for (imaginary, part) in parts(coeffs) {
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
            .or_insert_with(|| vec![weyl_canonical::CRational::zero(); orders]);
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
            for (imaginary, part) in parts(coeffs) {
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
        for pt in points.iter().filter(|pt| pt.function == w.name) {
            let mut coeffs = vec![weyl_canonical::CRational::zero(); orders];
            for (&(x, y), part) in &table {
                let odd = pt.momentum == Momentum::Pi && (x + y).rem_euclid(2) == 1;
                for (total, c) in coeffs.iter_mut().zip(part) {
                    *total = if odd { &*total - c } else { &*total + c };
                }
            }
            for (imaginary, part) in parts(&coeffs) {
                let Some(part) = part else { continue };
                let suffix = if imaginary { ".im" } else { "" };
                series.push((
                    format!("{}{suffix}", pt.name),
                    SeriesKind::WeightPoint {
                        weight: w.name.to_string(),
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
        let mut combined: std::collections::BTreeMap<(i32, i32), Vec<weyl_canonical::CRational>> =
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
                        .or_insert_with(|| vec![weyl_canonical::CRational::zero(); orders]);
                    for (dst, src) in entry.iter_mut().zip(coeffs) {
                        *dst = &*dst + src;
                    }
                }
            }
        }
        combined
            .entry((0, 0))
            .or_insert_with(|| vec![weyl_canonical::CRational::zero(); orders]);
        for (&(x, y), coeffs) in combined.iter().filter(|(d, _)| forward(&[d.0, d.1])) {
            for (imaginary, part) in parts(coeffs) {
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
        for pt in points.iter().filter(|pt| pt.function == sf.name) {
            let mut coeffs = vec![weyl_canonical::CRational::zero(); orders];
            for (&(x, y), part) in &combined {
                let odd = pt.momentum == Momentum::Pi && (x + y).rem_euclid(2) == 1;
                for (total, c) in coeffs.iter_mut().zip(part) {
                    *total = if odd { &*total - c } else { &*total + c };
                }
            }
            for (imaginary, part) in parts(&coeffs) {
                let Some(part) = part else { continue };
                let suffix = if imaginary { ".im" } else { "" };
                series.push((
                    format!("{}{suffix}", pt.name),
                    SeriesKind::WeightPoint {
                        weight: sf.name.to_string(),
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

fn sw_diagnostic(label: &str, err: &SwError) -> Diagnostic {
    let code = match err {
        SwError::NotHermitian { .. } => DiagCode::E0301,
        SwError::Deadline | SwError::Exhausted(_) | SwError::Budget { .. } => DiagCode::E0330,
        _ => DiagCode::E0412,
    };
    Diagnostic::error(
        code,
        match err {
            SwError::Deadline | SwError::Exhausted(_) | SwError::Budget { .. } => format!(
                "Schrieffer–Wolff expansion of `{label}`: {err} before the first order completed"
            ),
            _ => format!("Schrieffer–Wolff expansion of `{label}`: {err}"),
        },
    )
    .with_reasoning("T-SW", None, err.to_string())
    .with_help(match err {
        SwError::OrderLimit(_) => "use a total order of at most 200",
        SwError::IrrationalSpectrum { .. } => {
            "choose couplings of H₀ whose level differences are rational"
        }
        SwError::Budget { .. } => "lower the order or raise `max_terms`",
        SwError::Deadline => "increase --wall-minutes or lower the requested order",
        SwError::Exhausted(_) => "raise the session budget or lower the requested order",
        _ => "see the premises of T-SW",
    })
}

fn sw_failure(node: &mut PassNode, err: &SwError) -> PassOutcome {
    node.state = NodeState::Failed;
    PassOutcome::Failed(sw_diagnostic(node.label.as_str(), err))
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
    fn of<W: weyl_canonical::Monomial>(result: &SwResult<W>, requested: u32) -> Self {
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
    effective: EffectiveHamiltonian,
    progress: Progress,
    t0: Instant,
) -> PassOutcome {
    let Progress {
        trunc,
        terms_peak,
        requested,
        stopped,
    } = progress;
    let reached = effective.order;
    // The node's tag is the remainder actually left: O(order + 1) in the parameters,
    // preserving any inherited epistemic uncertainty from the input model.
    node.out_err = Err {
        trunc,
        epi: node.out_err.epi.clone(),
    };
    if let Some(obj) = node.params.as_object_mut() {
        obj.insert("order".into(), serde_json::json!(effective.order));
        if stopped.is_some() {
            obj.insert("requested_order".into(), serde_json::json!(requested));
        } else {
            obj.remove("requested_order");
        }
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
        if model.lattice.is_some() && p.diagonalize {
            node.state = NodeState::Failed;
            return PassOutcome::Failed(weyl_syntax::ClaimFailure::Undecided(weyl_syntax::ClaimCause::Unsupported).diagnostic(
                format!(
                    "`{}` is an effective Hamiltonian per unit cell of a lattice; exact diagonalization compares on a finite cluster",
                    p.target
                ),
            ));
        }
        let clusters = cx.sw_clusters.get(model.name.as_str());
        if model.lattice.is_some() && clusters.is_none() {
            node.state = NodeState::Pending;
            return PassOutcome::NeedsMore {
                hint: format!(
                    "the clusters of `{}` are not at hand; run `sw.expand` first",
                    p.target
                ),
            };
        }
        let (verdict, report, footprint, footprint_report) = match clusters {
            Some(clusters) if model.lattice.is_some() => check_clusters(clusters, effective.order),
            _ => {
                let (verdict, report) = weyl_oracle::sw::check_sw_spectrum(model, effective);
                // The locality criterion is independent of the trace identities: a failure
                // of either fails the pass; an inconclusive footprint leaves the spectral
                // verdict.
                let (footprint, footprint_report) =
                    weyl_oracle::sw::check_sw_footprint(model, effective);
                (verdict, report, footprint, footprint_report)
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
        let lattice_check = model.lattice.is_some();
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
        let verdict = crate::pass::comparison_verdict(verdict, p.order, effective.order);
        let numerical = if p.diagonalize {
            let result = (|| -> Result<_, String> {
                let [(parameter, value)] = p.at.as_slice() else {
                    return Err(
                        "specify exact diagonalization at parameter = rational value".into(),
                    );
                };
                if model.perturbations.len() != 1 || parameter != model.perturbations[0].0.as_str()
                {
                    return Err("ED parameter must name the single SW perturbation".into());
                }
                let value = value
                    .parse::<Rational>()
                    .map_err(|_| "the ED parameter value must be a rational number")?;
                weyl_oracle::sw::diagonalize_sw(model, effective, value)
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
        if let Some(mut error) = numerical {
            if !verdict.is_pass() {
                error.certified_bound = None;
            }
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
            cx.spectral_errors.push(error);
        }
        let mut coverage = Vec::new();
        let mut by_order = std::collections::BTreeMap::<u32, Vec<_>>::new();
        for (powers, _) in &effective.terms {
            let degree = powers.iter().copied().map(u32::from).sum();
            by_order.entry(degree).or_default().push(powers);
        }
        for order in 1..=effective.order {
            let checked = if first_bad_order == Some(order) {
                "fail"
            } else if spectrum_status == "pass" && footprint_status != "fail" {
                "pass"
            } else {
                "inconclusive"
            };
            coverage.push(serde_json::json!({
                "order":order, "powers":by_order.remove(&order).unwrap_or_default(),
                "variables":effective.vars, "truncated_at":effective.order,
                "spectrum":spectrum_status, "footprint":footprint_status,
                "embedding_counts":lattice_check.then_some("pass"), "verdict":checked,
            }));
        }
        if let Some(last) = p.order.filter(|&n| n > effective.order) {
            coverage.push(serde_json::json!({
                "from":effective.order+1, "through":last, "truncated_at":effective.order,
                "verdict":"inconclusive",
            }));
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
                "coefficient_coverage": coverage,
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

/// The spectrum and footprint criteria on every finite cluster of a lattice expansion,
/// through `order`: the first failure, else the first inconclusive verdict, else a pass;
/// the reports add up.
fn check_clusters(
    clusters: &[(FermiSwModel, EffectiveHamiltonian)],
    order: u32,
) -> (
    Verdict,
    weyl_oracle::sw::SwSpectrumReport,
    Verdict,
    weyl_oracle::sw::FootprintReport,
) {
    let merge = |total: &mut Verdict, one: Verdict| {
        let rank = |v: &Verdict| match v {
            Verdict::Pass => 0,
            Verdict::Inconclusive { .. } => 1,
            Verdict::Fail(_) => 2,
        };
        if rank(&one) > rank(total) {
            *total = one;
        }
    };
    let mut verdict = Verdict::Pass;
    let mut footprint = Verdict::Pass;
    let mut report = weyl_oracle::sw::SwSpectrumReport::default();
    let mut footprint_report = weyl_oracle::sw::FootprintReport::default();
    for (model, effective) in clusters {
        let mut effective = effective.clone();
        effective.order = effective.order.min(order);
        effective
            .terms
            .retain(|(e, _)| e.iter().map(|&k| u32::from(k)).sum::<u32>() <= order);
        let (v, r) = weyl_oracle::sw::check_sw_spectrum(model, &effective);
        merge(&mut verdict, v);
        report.blocks += r.blocks;
        report.largest_block = report.largest_block.max(r.largest_block);
        report.powers = report.powers.max(r.powers);
        report.rays = report.rays.max(r.rays);
        report.primes = report.primes.max(r.primes);
        report.comparisons += r.comparisons;
        report.manifolds_skipped += r.manifolds_skipped;
        report.coverage.extend(r.coverage);
        let (v, r) = weyl_oracle::sw::check_sw_footprint(model, &effective);
        merge(&mut footprint, v);
        footprint_report.monomials += r.monomials;
        footprint_report.footprints += r.footprints;
        footprint_report.largest = footprint_report.largest.max(r.largest);
    }
    (verdict, report, footprint, footprint_report)
}

/// Render an effective Hamiltonian for `weylc run`, one line per parameter monomial, then
/// its reduced form when the model has a symmetry group.
pub fn format_effective(effective: &EffectiveHamiltonian) -> String {
    let mut out = String::new();
    for (exponent, terms) in &effective.terms {
        out.push_str(&format!(
            "  {} · [{}]\n",
            effective.format_monomial(exponent),
            format_fermi_terms(
                terms,
                &effective.modes,
                &effective.bose_modes,
                &effective.spins
            )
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
                format_fermi_terms(
                    op,
                    &effective.modes,
                    &effective.bose_modes,
                    &effective.spins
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

pub fn export_cluster(
    model: &FermiSwModel,
    index: Option<usize>,
) -> Result<(FermiSwModel, EffectiveHamiltonian), String> {
    let bare = match (model.lattice, index) {
        (Some(lattice), _) => weyl_series::sw_lattice::representative_model(model, lattice, index)?,
        (None, None) => model.clone(),
        (None, Some(_)) => {
            return Err("--cluster selects a linked cluster on a periodic lattice".into());
        }
    };
    let effective = expand_finite(&bare, None).map_err(|d| d.message)?;
    Ok((bare, effective))
}
