//! Core type synthesis and declaration-checking rules (`T-Gen`, `T-Mul`, `T-Add`,
//! `T-Scale`, `T-Comm`, `T-Ham`, `T-Pcut`).

use smol_str::SmolStr;
use weyl_canonical::{PauliAxis, Phase};
use weyl_syntax::{DiagCode, Diagnostic, Span};

use weyl_group::AnyonTheory;

use crate::err::{Err, Trunc, Valuation, ValueInfo, add_err, mul_err};
use crate::reps::{Exchange, Reps};
use crate::traits::AbelianTopoTheory;
use crate::ty::{
    AlgId, AnyonCharge, CellOffset, Herm, IndexVal, OpFrame, OpTy, OpTyId, Parity, PauliGrade,
    RegionClassId, StrictIndices, SuppTemplate, Ty, TypeInterner, Typed, VectorKind,
};

/// The toric-code theory `D(ℤ₂)`, the charge theory of [`synth_mul`] and [`synth_comm`].
fn z2_theory() -> &'static AbelianTopoTheory {
    static Z2: std::sync::OnceLock<AbelianTopoTheory> = std::sync::OnceLock::new();
    Z2.get_or_init(AbelianTopoTheory::z2)
}

/// Classification of a scalar multiplier for `T-Scale`.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum ScalarClass {
    Real,
    PureImaginary,
    Complex,
}

/// `T-Gen` for a fermion mode `c_i` / `c†_i`: parity-odd, not Hermitian, supported on one
/// site. The type is marked as a mode operator (`modes`), so the Pauli bicharacter is never
/// used to decide its brackets; boson and Majorana modes refine it with
/// [`crate::refine_herm_grade`], which keeps the mark.
pub fn synth_fermion_gen(
    interner: &mut TypeInterner,
    alg: AlgId,
    offset: CellOffset,
    site_label: impl Into<SmolStr>,
    region: RegionClassId,
) -> Typed {
    synth_mode_gen(
        interner,
        alg,
        Reps::fermion_mode(),
        offset,
        site_label,
        region,
    )
}

/// `T-Gen` for a mode generator of any species: a general single-site operator carrying
/// the species' representation content `reps` (its algebra factor and parity).
pub fn synth_mode_gen(
    interner: &mut TypeInterner,
    alg: AlgId,
    reps: Reps,
    offset: CellOffset,
    site_label: impl Into<SmolStr>,
    region: RegionClassId,
) -> Typed {
    let op = OpTy {
        alg,
        supp: SuppTemplate::single(region, offset, site_label.into()),
        herm: Herm::Gen,
        reps,
        frame: OpFrame::Bare,
    };
    let id = interner.intern_op(op);
    Typed::exact(Ty::op(id))
}

/// `T-Gen`: synthesize the operator type of a single-site Pauli generator.
pub fn synth_gen(
    interner: &mut TypeInterner,
    alg: AlgId,
    axis: PauliAxis,
    offset: CellOffset,
    site_label: impl Into<SmolStr>,
    region: RegionClassId,
    charge: AnyonCharge,
) -> Typed {
    let label: SmolStr = site_label.into();
    let op = OpTy {
        alg,
        supp: SuppTemplate::single(region, offset, label.clone()),
        herm: Herm::Herm,
        reps: Reps::pauli(PauliGrade::single(offset, label, axis), charge),
        frame: OpFrame::Bare,
    };
    let id = interner.intern_op(op);
    Typed::exact(Ty::op(id))
}

/// `T-Mul`: synthesize operator product `a * b` using the bicharacter $\varepsilon(g, g')$.
///
/// Hermiticity table:
/// - `Herm * Herm` with `ε = +1` -> `Herm`; with `ε = -1` -> `AntiHerm`
/// - `AntiHerm * AntiHerm` with `ε = +1` -> `Herm`; with `ε = -1` -> `AntiHerm`
/// - `Herm * AntiHerm` or `AntiHerm * Herm` with `ε = +1` -> `AntiHerm`; with `ε = -1` -> `Herm`
/// - Otherwise (non-homogeneous grades or `Gen`) -> `Gen`
///
/// The bicharacter only describes Pauli factors. When both operands contain mode factors
/// (fermions, bosons, Majoranas) it says nothing about their exchange, so the product is
/// `Gen`. When only one does, the table is exact: Pauli operators are parity-even and act
/// on a different tensor factor, so they commute with every mode operator.
///
/// Charges fuse pairwise (every branch of `lhs` with every branch of `rhs`) in `D(ℤ₂)`;
/// use [`synth_mul_in`] for another theory.
pub fn synth_mul(
    interner: &mut TypeInterner,
    lhs: &Typed,
    rhs: &Typed,
    span: Span,
) -> Result<Typed, Diagnostic> {
    synth_mul_in(interner, z2_theory(), lhs, rhs, span)
}

/// [`synth_mul`] with charges fused in `theory`.
pub fn synth_mul_in<T: AnyonTheory>(
    interner: &mut TypeInterner,
    theory: &T,
    lhs: &Typed,
    rhs: &Typed,
    span: Span,
) -> Result<Typed, Diagnostic> {
    let (Some(a), Some(b)) = (lhs.ty.op_in(interner), rhs.ty.op_in(interner)) else {
        return Err(Diagnostic::error(
            DiagCode::E0101,
            "operator multiplication requires operator operands",
        )
        .with_primary_label(span, "expected operator"));
    };

    if a.alg != b.alg {
        return Err(Diagnostic::error(
            DiagCode::E0101,
            "cannot multiply operators from incompatible algebras without tensor product",
        )
        .with_primary_label(span, "algebra mismatch"));
    }

    if a.frame != b.frame {
        return Err(Diagnostic::error(
            DiagCode::E0305,
            format!(
                "cannot multiply operators from incompatible frames: {} vs {}",
                a.frame, b.frame
            ),
        )
        .with_primary_label(span, "frame mismatch")
        .with_reasoning("T-Frame", Some(span), format!("{} != {}", a.frame, b.frame))
        .with_help(
            "transform bare operators into the expansion frame via `dress O in H_eff` using the same generator S before combining",
        ));
    }

    let herm = match a.reps.exchange(&b.reps) {
        Exchange::Uniform(eps) => herm_product(a.herm, b.herm, eps),
        Exchange::Mixed | Exchange::Unknown => Herm::Gen,
    };
    let op = OpTy {
        alg: a.alg,
        supp: a.supp.union(&b.supp),
        herm,
        reps: a.reps.tensor(&b.reps, theory),
        frame: a.frame.clone(),
    };
    let id = interner.intern_op(op);
    let err = mul_err(
        &ValueInfo::with_err(lhs.err.clone(), Valuation::constant()),
        &ValueInfo::with_err(rhs.err.clone(), Valuation::constant()),
    );
    Ok(Typed::new(Ty::op(id), err))
}

/// `T-Adj`: the adjoint `a†` keeps algebra, support and Hermiticity class and carries the
/// dual representation, so that `a† a` contains the vacuum channel.
pub fn synth_adjoint_in<T: AnyonTheory>(
    interner: &mut TypeInterner,
    theory: &T,
    inner: &Typed,
) -> Typed {
    let Some(op) = inner.ty.op_in(interner) else {
        return inner.clone();
    };
    let dual = OpTy {
        reps: op.reps.dual(theory),
        ..op.clone()
    };
    Typed::new(Ty::op(interner.intern_op(dual)), inner.err.clone())
}

/// `T-Add`: synthesize operator sum `a + b`, verifying strict indices match and merging mixable ones.
pub fn synth_add(
    interner: &mut TypeInterner,
    lhs: &Typed,
    rhs: &Typed,
    span: Span,
) -> Result<Typed, Diagnostic> {
    synth_add_in_units(interner, &UnitContext::default(), lhs, rhs, span)
}

/// `T-Add` parameterized by a [`UnitContext`] (natural unit quotient `units ℏ = 1`, etc.).
pub fn synth_add_in_units(
    interner: &mut TypeInterner,
    units: &UnitContext,
    lhs: &Typed,
    rhs: &Typed,
    span: Span,
) -> Result<Typed, Diagnostic> {
    let (Some(a), Some(b)) = (lhs.ty.op_in(interner), rhs.ty.op_in(interner)) else {
        return Err(Diagnostic::error(
            DiagCode::E0101,
            "operator addition requires operator operands",
        )
        .with_primary_label(span, "expected operator"));
    };

    if a.alg != b.alg {
        return Err(Diagnostic::error(
            DiagCode::E0101,
            "cannot add operators from incompatible algebras",
        )
        .with_primary_label(span, "algebra mismatch"));
    }

    if a.frame != b.frame {
        return Err(Diagnostic::error(
            DiagCode::E0305,
            format!(
                "cannot add operators from incompatible frames: {} vs {}",
                a.frame, b.frame
            ),
        )
        .with_primary_label(span, "frame mismatch")
        .with_reasoning("T-Frame", Some(span), format!("{} != {}", a.frame, b.frame))
        .with_help(
            "transform bare operators into the expansion frame via `dress O in H_eff` using the same generator S before combining",
        ));
    }

    let op = OpTy {
        alg: a.alg,
        supp: a.supp.union(&b.supp),
        herm: a.herm.intersect(b.herm),
        reps: a.reps.direct_sum(&b.reps, units, span)?,
        frame: a.frame.clone(),
    };
    let id = interner.intern_op(op);
    let err = add_err(
        &ValueInfo::with_err(lhs.err.clone(), Valuation::constant()),
        &ValueInfo::with_err(rhs.err.clone(), Valuation::constant()),
    );
    Ok(Typed::new(Ty::op(id), err))
}

/// `T-Scale`: scale an operator by a real, pure-imaginary, or general complex scalar.
pub fn synth_scale(
    interner: &mut TypeInterner,
    coeff_class: ScalarClass,
    coeff_info: &ValueInfo,
    op_typed: &Typed,
) -> Typed {
    let Some(mut op) = op_typed.ty.op_in(interner).cloned() else {
        let err = mul_err(
            coeff_info,
            &ValueInfo::with_err(op_typed.err.clone(), Valuation::constant()),
        );
        return Typed::new(op_typed.ty.clone(), err);
    };

    op.herm = match coeff_class {
        ScalarClass::Real => op.herm,
        ScalarClass::PureImaginary => op.herm.flip(),
        ScalarClass::Complex => Herm::Gen,
    };
    if coeff_class == ScalarClass::PureImaginary {
        op.reps.spacetime.t_parity = op.reps.spacetime.t_parity.map(Parity::flip);
    } else if coeff_class == ScalarClass::Complex {
        op.reps.spacetime.t_parity = Some(Parity::Mixed);
    }
    let id = interner.intern_op(op);
    let err = mul_err(
        coeff_info,
        &ValueInfo::with_err(op_typed.err.clone(), Valuation::constant()),
    );
    Typed::new(Ty::op(id), err)
}

/// `T-Comm`: synthesize `[lhs, rhs]` (`anti = false`) or `[lhs, rhs]₊` (`anti = true`),
/// returning `(Typed, Option<bool>)` where `Some(true)` certifies the bracket is identically
/// zero and `Some(false)` certifies it is not.
///
/// The verdict dispatches on the algebra:
/// - two Pauli operators: the bicharacter decides the bracket exactly;
/// - one mode operator and one Pauli operator: the Pauli operator commutes with the mode
///   factors, so the bracket vanishes when the bicharacter says so (`Some(true)`); otherwise
///   it is `None`, since the mode factor may itself vanish (`c_i c_i = 0`);
/// - two mode operators: `None`. The bracket is decided by the normal form
///   (`weyl-hir`'s fermion normal form), never by the bicharacter.
pub fn synth_comm(
    interner: &mut TypeInterner,
    lhs: &Typed,
    rhs: &Typed,
    anti: bool,
    span: Span,
) -> Result<(Typed, Option<bool>), Diagnostic> {
    synth_comm_in(interner, z2_theory(), lhs, rhs, anti, span)
}

/// [`synth_comm`] with charges fused in `theory`.
pub fn synth_comm_in<T: AnyonTheory>(
    interner: &mut TypeInterner,
    theory: &T,
    lhs: &Typed,
    rhs: &Typed,
    anti: bool,
    span: Span,
) -> Result<(Typed, Option<bool>), Diagnostic> {
    if let Some((alg_a, st_a, alg_b, st_b)) = match (&lhs.ty, &rhs.ty) {
        (
            Ty::Zero(crate::ty::ZeroOf::Op {
                alg: alg_a,
                spacetime: st_a,
            }),
            Ty::Zero(crate::ty::ZeroOf::Op {
                alg: alg_b,
                spacetime: st_b,
            }),
        ) => Some((*alg_a, (**st_a).clone(), *alg_b, (**st_b).clone())),
        (
            Ty::Zero(crate::ty::ZeroOf::Op {
                alg: alg_a,
                spacetime: st_a,
            }),
            Ty::Ham(crate::ty::HamTy::Op(rhs_id)),
        ) => {
            let b = interner.get_op(*rhs_id);
            Some((*alg_a, (**st_a).clone(), b.alg, b.reps.spacetime.clone()))
        }
        (
            Ty::Ham(crate::ty::HamTy::Op(lhs_id)),
            Ty::Zero(crate::ty::ZeroOf::Op {
                alg: alg_b,
                spacetime: st_b,
            }),
        ) => {
            let a = interner.get_op(*lhs_id);
            Some((a.alg, a.reps.spacetime.clone(), *alg_b, (**st_b).clone()))
        }
        _ => None,
    } {
        if alg_a != alg_b {
            return Err(Diagnostic::error(
                DiagCode::E0101,
                "cannot take bracket of operators from incompatible algebras",
            )
            .with_primary_label(span, "algebra mismatch"));
        }
        let err = mul_err(
            &ValueInfo::with_err(lhs.err.clone(), Valuation::constant()),
            &ValueInfo::with_err(rhs.err.clone(), Valuation::constant()),
        );
        let spacetime = st_a.mul(&st_b);
        return Ok((Typed::new(Ty::op_zero(alg_a, spacetime), err), Some(true)));
    }
    let (Some(a), Some(b)) = (lhs.ty.op_in(interner), rhs.ty.op_in(interner)) else {
        return Err(Diagnostic::error(
            DiagCode::E0101,
            "commutator/anticommutator requires operator operands",
        )
        .with_primary_label(span, "expected operator"));
    };

    if a.alg != b.alg {
        return Err(Diagnostic::error(
            DiagCode::E0101,
            "cannot take bracket of operators from incompatible algebras",
        )
        .with_primary_label(span, "algebra mismatch"));
    }

    if a.frame != b.frame {
        return Err(Diagnostic::error(
            DiagCode::E0305,
            format!(
                "cannot take bracket of operators from incompatible frames: {} vs {}",
                a.frame, b.frame
            ),
        )
        .with_primary_label(span, "frame mismatch")
        .with_reasoning("T-Frame", Some(span), format!("{} != {}", a.frame, b.frame))
        .with_help(
            "transform bare operators into the expansion frame via `dress O in H_eff` using the same generator S before taking a commutator",
        ));
    }

    let is_zero = a.reps.bracket_vanishes(&b.reps, anti);

    if is_zero == Some(true) {
        let err = mul_err(
            &ValueInfo::with_err(lhs.err.clone(), Valuation::constant()),
            &ValueInfo::with_err(rhs.err.clone(), Valuation::constant()),
        );
        let spacetime = a.reps.spacetime.mul(&b.reps.spacetime);
        return Ok((Typed::new(Ty::op_zero(a.alg, spacetime), err), Some(true)));
    }

    let prod = synth_mul_in(interner, theory, lhs, rhs, span)?;
    Ok((prod, is_zero))
}

#[derive(Default)]
pub struct OperatorClaim {
    pub hermitian: bool,
    pub hamiltonian: bool,
    pub locality: Option<(i32, Result<i32, String>)>,
}

pub fn check_operator_properties(
    interner: &TypeInterner,
    name: &str,
    op_typed: &Typed,
    claim: OperatorClaim,
    claim_span: Span,
    def_span: Option<Span>,
) -> Result<(), Vec<Diagnostic>> {
    let Some(op) = op_typed.ty.op_in(interner) else {
        return Err(vec![
            Diagnostic::error(
                DiagCode::E0101,
                format!("`{name}` is not an operator and cannot be checked as Hermitian/local"),
            )
            .with_primary_label(claim_span, "not an operator"),
        ]);
    };
    let mut diags = Vec::new();

    if (claim.hermitian || claim.hamiltonian) && op.herm != Herm::Herm {
        let mut d = Diagnostic::error(
            DiagCode::E0301,
            format!("`{name}` is claimed Hermitian but inferred as {}", op.herm),
        )
        .with_primary_label(claim_span, format!("inferred as {}", op.herm))
        .with_reasoning(
            "T-Ham",
            def_span,
            format!(
                "hermiticity synthesis yielded `{}` (note: product of anticommuting Hermitian generators is anti-Hermitian under T-Mul)",
                op.herm
            ),
        )
        .with_help("ensure every term is Hermitian (e.g. multiply anticommuting Pauli products by i or replace σˣ σᶻ with -i σʸ)");
        if let Some(ds) = def_span {
            d = d.with_secondary_label(ds, "defined here");
        }
        diags.push(d);
    }

    if (claim.hamiltonian || claim.locality.is_some())
        && !crate::ChargeTheory::is_trivial(&crate::traits::ParityCharges, &op.reps.parity)
    {
        diags.push(
            Diagnostic::error(
                DiagCode::E0305,
                format!("`{name}` contains a fermion-parity-odd term"),
            )
            .with_primary_label(claim_span, "odd fermion parity")
            .with_help(
                "a Hamiltonian and a local operator are both fermion-parity even: an odd \
                 operator fails to commute with odd operators arbitrarily far away; pair \
                 each fermion operator with another (`c†_i c_j`)",
            ),
        );
    }

    let Some((max_diam, diameter)) = claim.locality else {
        return if diags.is_empty() { Ok(()) } else { Err(diags) };
    };
    let diam = match diameter {
        Ok(diam) => diam,
        Err(reason) => {
            diags.push(
                Diagnostic::error(DiagCode::E0303, reason)
                    .with_primary_label(claim_span, "locality undecided"),
            );
            return Err(diags);
        }
    };
    if diam > max_diam {
        diags.push(
            Diagnostic::error(
                DiagCode::E0303,
                format!(
                    "`{name}` has support diameter {diam} exceeding locality bound R_max = {max_diam}"
                ),
            )
            .with_primary_label(claim_span, "non-local support"),
        );
    }

    if diags.is_empty() { Ok(()) } else { Err(diags) }
}

fn translated_commute(a: &PauliGrade, b: &PauliGrade, dy: Option<i64>) -> bool {
    let mut odd = std::collections::BTreeSet::new();
    for ((u, label), axis) in &a.factors {
        for ((v, other), rhs) in &b.factors {
            if label != other || axis == rhs {
                continue;
            }
            let shift = (
                i64::from(u.0[0]) - i64::from(v.0[0]),
                i64::from(u.0[1]) - i64::from(v.0[1]),
            );
            if dy.is_none_or(|y| y == shift.1) && !odd.insert(shift) {
                odd.remove(&shift);
            }
        }
    }
    odd.is_empty()
}

/// Summary of one unperturbed Hamiltonian term for `T-Pcut` validation.
#[derive(Debug, Clone)]
pub struct PcutTermInfo<T> {
    pub placements: Option<Vec<(i32, PauliGrade)>>,
    pub planar: bool,
    pub operand: T,
    pub name: SmolStr,
    pub op_ty: OpTyId,
    pub coeff_is_integer: bool,
    pub coeff_desc: SmolStr,
    pub span: Span,
}

/// `T-Pcut`: check pCUT preconditions on `H₀`.
///
/// - Emits `E0412` if any unperturbed term has a non-integer/continuous symbol coefficient,
///   or is not shown to square to 1.
/// - Emits `E0413` if any two terms in `H₀` fail to commute.
pub fn check_pcut<T: Copy>(
    interner: &TypeInterner,
    h0_terms: &[PcutTermInfo<T>],
    normal_form: impl Fn(T, Option<T>) -> Option<bool>,
    expand_span: Span,
) -> Result<(), Vec<Diagnostic>> {
    use weyl_syntax::{ClaimCause, ClaimFailure};
    let mut diags = Vec::new();
    if h0_terms.is_empty() {
        diags.push(
            ClaimFailure::Undecided(ClaimCause::MissingInput)
                .diagnostic("pCUT needs a quasiparticle number operator from H₀")
                .with_primary_label(expand_span, "no unperturbed terms")
                .with_help("supply a nonconstant H₀ or expand by SW"),
        );
    }

    // 1. Equidistant spectrum check (Assumption A3: integer/rational commensurable couplings)
    for term in h0_terms {
        if !term.coeff_is_integer {
            diags.push(
                Diagnostic::error(
                    DiagCode::E0412,
                    "pCUT requires a provably equidistant unperturbed spectrum",
                )
                .with_primary_label(
                    term.span,
                    format!(
                        "term `{}` has coupling `{}` without a certified integer weight",
                        term.name, term.coeff_desc
                    ),
                )
                .with_reasoning(
                    "T-Pcut",
                    Some(expand_span),
                    format!(
                        "coupling `{}` on `{}` needs an integer weight in the chosen energy units",
                        term.coeff_desc, term.name
                    ),
                )
                .with_help(
                    "declare the coupling as `positive integer` (assumption A3), or use SW with numeric level spacings",
                ),
            );
        }
    }

    for term in h0_terms {
        let op = interner.get_op(term.op_ty);
        let (failure, reason) = if op.herm == Herm::Herm
            && op
                .reps
                .transition_word()
                .is_some_and(|g| !g.factors.is_empty())
        {
            continue;
        } else {
            match normal_form(term.operand, None) {
                Some(true) => continue,
                Some(false) => (
                    ClaimFailure::Refuted(DiagCode::E0412),
                    "its exact normal form violates Hermiticity or the square identity",
                ),
                None => (
                    ClaimFailure::Undecided(ClaimCause::NormalForm),
                    "the Hermitian square identity is undecided",
                ),
            }
        };
        diags.push(
            failure
                .diagnostic("pCUT requires a provably equidistant unperturbed spectrum")
                .with_primary_label(
                    term.span,
                    format!("term `{}` must be Hermitian and square to 1", term.name),
                )
                .with_reasoning(
                    "T-Pcut",
                    Some(expand_span),
                    format!(
                        "for `{}` the solver needs a Hermitian involution, but {reason}",
                        term.name
                    ),
                )
                .with_help("expand by SW, which needs no equidistant spectrum"),
        );
    }

    // 3. Pairwise commutativity check across all terms in H₀
    for i in 0..h0_terms.len() {
        for j in i..h0_terms.len() {
            let ti = &h0_terms[i];
            let tj = &h0_terms[j];
            if i == j && ti.placements.is_none() {
                continue;
            }
            let op_i = interner.get_op(ti.op_ty);
            let op_j = interner.get_op(tj.op_ty);
            let commutes = if let (Some(left), Some(right)) = (&ti.placements, &tj.placements) {
                Some(left.iter().all(|(y, a)| {
                    right.iter().all(|(z, b)| {
                        translated_commute(
                            a,
                            b,
                            if ti.planar && tj.planar {
                                None
                            } else {
                                Some(i64::from(*z) - i64::from(*y))
                            },
                        )
                    })
                }))
            } else {
                op_i.reps
                    .bracket_vanishes(&op_j.reps, false)
                    .or_else(|| normal_form(ti.operand, Some(tj.operand)))
            };
            if commutes.is_none() {
                diags.push(
                    ClaimFailure::Undecided(ClaimCause::NormalForm)
                        .diagnostic("the terms of H₀ are not shown to commute")
                        .with_primary_label(
                            expand_span,
                            format!("`{}` and `{}` cannot be shown to commute", ti.name, tj.name),
                        )
                        .with_reasoning(
                            "T-Pcut",
                            Some(expand_span),
                            format!(
                                "the commutator of `{}` and `{}` has no exact normal form",
                                ti.name, tj.name
                            ),
                        )
                        .with_help(
                            "move these terms to V or use SW with a known level decomposition",
                        ),
                );
            } else if commutes == Some(false) {
                diags.push(
                    ClaimFailure::Refuted(DiagCode::E0413)
                        .diagnostic("the terms of H₀ do not commute")
                        .with_primary_label(
                            expand_span,
                            if i==j {format!("overlapping translations of `{}` do not commute",ti.name)} else {format!("`{}` and `{}` do not commute",ti.name,tj.name)},
                        )
                        .with_reasoning(
                            "T-Pcut",
                            Some(expand_span),
                            format!(
                                "the commutator of overlapping placements of `{}` and `{}` is non-zero",
                                ti.name, tj.name
                            ),
                        )
                        .with_help(
                            "move these terms to V or use SW with a known level decomposition",
                        ),
                );
            }
        }
    }

    if diags.is_empty() { Ok(()) } else { Err(diags) }
}

// =============================================================================
// B.6 Physical Identities, Natural Units, Transcendentals, T-Select & `require`
// =============================================================================

/// Natural-unit quotient context over generalized `ℤᵏ ⊕ ℚ·ε` dimensions (`units ℏ = 1`, etc.).
///
/// Two dimension vectors `a, b ∈ ℤᵏ ⊕ ℚ·ε` are equivalent iff `a.eps == b.eps` and
/// `a.exps - b.exps` lies in the $\mathbb{Z}$-span of declared natural-unit constants
/// (e.g. `ℏ = [1, 0, 1, 0]`, `c = [0, 1, -1, 0]`, `e = [0, 0, 0, 1]`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UnitContext {
    /// Upper-triangular integer Hermite basis rows `(pivot_col, row)` of the quotient lattice.
    echelon: Vec<(usize, Vec<i64>)>,
    pub boltzmann_one: bool,
    pub declared_units: Vec<SmolStr>,
}

impl UnitContext {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a natural-unit constant set equal to `1` (e.g. `"ℏ"`, `"hbar"`, `"c"`, `"e"`, `"k_B"`).
    pub fn add_unit_one(&mut self, name: &str) {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return;
        }
        self.declared_units.push(SmolStr::new(trimmed));
        match trimmed {
            "ℏ" | "hbar" | "h_bar" => self.add_relation([1, 0, 1, 0]),
            "c" => self.add_relation([0, 1, -1, 0]),
            "e" | "q_e" => self.add_relation([0, 0, 0, 1]),
            "k_B" | "kB" | "k_b" => self.boltzmann_one = true,
            _ => {}
        }
    }

    /// Add a 4-component `[energy, length, time, charge]` relation `rel = 0` in the quotient.
    pub fn add_relation(&mut self, rel: [i64; 4]) {
        self.add_relation_vec(rel.to_vec());
    }

    /// Add an arbitrary rank-`k` integer exponent relation `rel = 0` in the quotient.
    pub fn add_relation_vec(&mut self, mut r: Vec<i64>) {
        let Some(mut r_piv) = r.iter().position(|&v| v != 0) else {
            return;
        };
        for idx in 0..self.echelon.len() {
            let piv = self.echelon[idx].0;
            if r_piv < piv {
                break;
            }
            if r_piv > piv {
                continue;
            }
            let max_len = r.len().max(self.echelon[idx].1.len());
            r.resize(max_len, 0);
            self.echelon[idx].1.resize(max_len, 0);
            let a = self.echelon[idx].1[piv];
            let b = r[piv];
            let (g, s, t) = egcd(a, b);
            let erow = self.echelon[idx].1.clone();
            let mut new_erow = vec![0i64; max_len];
            let mut new_r = vec![0i64; max_len];
            let a_g = a / g;
            let b_g = b / g;
            for k in piv..max_len {
                new_erow[k] = s * erow[k] + t * r[k];
                new_r[k] = -b_g * erow[k] + a_g * r[k];
            }
            self.echelon[idx].1 = new_erow;
            r = new_r;
            match r.iter().position(|&v| v != 0) {
                Some(p) => r_piv = p,
                None => return,
            }
        }
        if r[r_piv] < 0 {
            for v in &mut r {
                *v = -*v;
            }
        }
        self.echelon.push((r_piv, r));
        self.echelon.sort_by_key(|(p, _)| *p);
    }

    pub fn is_in_span_vec(&self, v: &[i64]) -> bool {
        let mut max_len = v.len();
        for (_, erow) in &self.echelon {
            max_len = max_len.max(erow.len());
        }
        let mut cur = v.to_vec();
        cur.resize(max_len, 0);
        for &(piv, ref erow) in &self.echelon {
            if piv < cur.len() && cur[piv] != 0 {
                if cur[piv] % erow[piv] != 0 {
                    return false;
                }
                let q = cur[piv] / erow[piv];
                for (k, &ev) in erow.iter().enumerate().skip(piv) {
                    cur[k] -= q * ev;
                }
            }
        }
        cur.iter().all(|&x| x == 0)
    }

    pub fn dim_eq(&self, a: &crate::ty::DimVec, b: &crate::ty::DimVec) -> bool {
        if a.eps != b.eps {
            return false;
        }
        let n = a.rank().max(b.rank());
        let diff: Vec<i64> = (0..n)
            .map(|i| i64::from(a.get(i)) - i64::from(b.get(i)))
            .collect();
        if diff.iter().all(|&d| d == 0) {
            return true;
        }
        self.is_in_span_vec(&diff)
    }

    pub fn is_dimensionless(&self, d: &crate::ty::DimVec) -> bool {
        self.dim_eq(d, &crate::ty::DimVec::zero())
    }
}

fn egcd(a: i64, b: i64) -> (i64, i64, i64) {
    if b == 0 {
        if a >= 0 { (a, 1, 0) } else { (-a, -1, 0) }
    } else {
        let (g, x, y) = egcd(b, a.rem_euclid(b));
        let q = a.div_euclid(b);
        (g, y, x - q * y)
    }
}

/// Symmetry group specification for `E0520` invariance and `T-Select` selection rules.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SymmetrySpec {
    pub name: SmolStr,
    pub has_inversion: bool,
    pub has_time_reversal: bool,
    pub generators: Vec<SmolStr>,
}

/// Validate strict physical indices across addition/subtraction (`E0510`, `E0521`, `E0520`).
pub fn check_strict_add(
    units: &UnitContext,
    lhs: &StrictIndices,
    rhs: &StrictIndices,
    span: Span,
) -> Result<StrictIndices, Diagnostic> {
    if !units.dim_eq(&lhs.dim, &rhs.dim) {
        return Err(Diagnostic::error(
            DiagCode::E0510,
            format!(
                "physical dimension mismatch in addition: {:?} vs {:?}",
                lhs.dim, rhs.dim
            ),
        )
        .with_primary_label(span, "incompatible physical dimensions"));
    }
    if lhs.vector_kind != rhs.vector_kind {
        return Err(Diagnostic::error(
            DiagCode::E0521,
            format!(
                "cannot add {:?} and {:?} quantities",
                lhs.vector_kind, rhs.vector_kind
            ),
        )
        .with_primary_label(span, "polar/axial mismatch"));
    }
    match (lhs.t_parity, rhs.t_parity) {
        (Some(Parity::Mixed), Some(Parity::Even | Parity::Odd))
        | (Some(Parity::Even | Parity::Odd), Some(Parity::Mixed)) => {
            return Err(Diagnostic::error(
                DiagCode::E0520,
                "cannot add a term with definite 𝒯-parity to one with mixed/broken 𝒯-parity",
            )
            .with_primary_label(span, "mixed 𝒯-parity"));
        }
        (Some(ta), Some(tb)) if ta != tb => {
            return Err(Diagnostic::error(
                DiagCode::E0520,
                format!("time-reversal parity mismatch in addition: 𝒯-{ta} vs 𝒯-{tb}"),
            )
            .with_primary_label(span, "𝒯-parity mismatch"));
        }
        _ => {}
    }
    match (lhs.p_parity, rhs.p_parity) {
        (Some(Parity::Mixed), Some(Parity::Even | Parity::Odd))
        | (Some(Parity::Even | Parity::Odd), Some(Parity::Mixed)) => {
            return Err(Diagnostic::error(
                DiagCode::E0520,
                "cannot add a term with definite 𝒫-parity to one with mixed/broken 𝒫-parity",
            )
            .with_primary_label(span, "mixed 𝒫-parity"));
        }
        (Some(pa), Some(pb)) if pa != pb => {
            return Err(Diagnostic::error(
                DiagCode::E0520,
                format!("spatial-inversion parity mismatch in addition: 𝒫-{pa} vs 𝒫-{pb}"),
            )
            .with_primary_label(span, "𝒫-parity mismatch"));
        }
        _ => {}
    }
    for (key, va) in lhs.extra.iter().chain(&rhs.extra) {
        if va.is_conflict() {
            return Err(Diagnostic::error(
                DiagCode::E0510,
                format!("strict index `{key}` is inconsistent in an addend: {va:?}"),
            )
            .with_primary_label(span, "incompatible strict index"));
        }
    }
    for (key, va) in &lhs.extra {
        match rhs.extra.get(key) {
            Some(vb) if va != vb => {
                return Err(Diagnostic::error(
                    DiagCode::E0510,
                    format!("strict index `{key}` mismatch in addition: {va:?} vs {vb:?}"),
                )
                .with_primary_label(span, "incompatible strict index"));
            }
            None if !va.is_identity() => {
                return Err(Diagnostic::error(
                    DiagCode::E0510,
                    format!(
                        "strict index `{key}` is non-trivial ({va:?}) on only one side of addition"
                    ),
                )
                .with_primary_label(span, "missing strict index on right operand"));
            }
            _ => {}
        }
    }
    for (key, vb) in &rhs.extra {
        if !lhs.extra.contains_key(key) && !vb.is_identity() {
            return Err(Diagnostic::error(
                DiagCode::E0510,
                format!(
                    "strict index `{key}` is non-trivial ({vb:?}) on only one side of addition"
                ),
            )
            .with_primary_label(span, "missing strict index on left operand"));
        }
    }
    let mut extra = lhs.extra.clone();
    for (key, vb) in &rhs.extra {
        extra.entry(key.clone()).or_insert_with(|| vb.clone());
    }
    Ok(StrictIndices {
        dim: lhs.dim.clone(),
        vector_kind: lhs.vector_kind,
        t_parity: match (lhs.t_parity, rhs.t_parity) {
            (Some(a), Some(b)) if a == b => Some(a),
            (Some(a), None) | (None, Some(a)) => Some(a),
            _ => None,
        },
        p_parity: match (lhs.p_parity, rhs.p_parity) {
            (Some(a), Some(b)) if a == b => Some(a),
            (Some(a), None) | (None, Some(a)) => Some(a),
            _ => None,
        },
        extra,
    })
}

/// Alias for scalar addition strict-index checking (`T-Idx-Add`).
pub fn check_scalar_add(
    units: &UnitContext,
    lhs: &StrictIndices,
    rhs: &StrictIndices,
    span: Span,
) -> Result<StrictIndices, Diagnostic> {
    check_strict_add(units, lhs, rhs, span)
}

/// Validate a transcendental function argument (`cos`, `sin`, `tan`, `exp`, `log`):
/// dimensionless (`E0510`), scalar (`E0521`), and non-`Zero @ Exact` / nonzero constant term
/// for `log` (`E0530`).
pub fn check_transcendental_arg(
    units: &UnitContext,
    fn_name: &str,
    arg: &Typed,
    arg_strict: &StrictIndices,
    span: Span,
) -> Result<StrictIndices, Diagnostic> {
    if fn_name == "log" && arg.ty.is_zero() && arg.err.is_exact() {
        return Err(Diagnostic::error(
            DiagCode::E0530,
            "logarithm of a symmetry-forbidden Zero quantity",
        )
        .with_primary_label(span, "argument to `log` has type Zero @ exact"));
    }
    if fn_name == "log"
        && let Ty::Series { val, .. } = &arg.ty
        && !val.has_constant_term()
    {
        return Err(Diagnostic::error(
            DiagCode::E0530,
            "formal logarithm requires a series with nonzero constant term (valuation 0)",
        )
        .with_primary_label(
            span,
            "series vanishes at expansion point; log is not a formal power series",
        ));
    }
    if !units.is_dimensionless(&arg_strict.dim) {
        return Err(Diagnostic::error(
            DiagCode::E0510,
            format!(
                "argument to `{fn_name}` must be dimensionless, got dimension {:?}",
                arg_strict.dim
            ),
        )
        .with_primary_label(span, format!("dimensionful argument to `{fn_name}`")));
    }
    if arg_strict.vector_kind != VectorKind::Scalar {
        return Err(Diagnostic::error(
            DiagCode::E0521,
            format!(
                "argument to `{fn_name}` must be a scalar, got {:?}",
                arg_strict.vector_kind
            ),
        )
        .with_primary_label(span, "non-scalar argument"));
    }
    let odd_fn = matches!(fn_name, "sin" | "tan" | "sinh");
    let even_fn = matches!(fn_name, "cos" | "cosh");
    // An unconstrained (`None`) parity stays unconstrained: nothing certifies `f(x)`.
    let map_parity = |p: Option<Parity>| {
        let p = p?;
        Some(match fn_name {
            // Odd functions: f(-x) = -f(x) preserve parity.
            _ if odd_fn => p,
            // Even functions: f(-x) = f(x) turn both Even and Odd into Even; Mixed stays Mixed.
            "cos" | "cosh" => match p {
                Parity::Mixed => Parity::Mixed,
                _ => Parity::Even,
            },
            // Neither even nor odd (exp, log, etc.): Even stays Even; Odd or Mixed becomes Mixed.
            _ => match p {
                Parity::Odd | Parity::Mixed => Parity::Mixed,
                Parity::Even => Parity::Even,
            },
        })
    };
    // `f(x)` is a series in `x`: its terms carry the charges `0, q, 2q, …` (odd powers
    // only, `q, 3q, …`, for an odd `f`; even powers only, `0, 2q, …`, for an even one),
    // which agree only for a neutral `x`, or a ℤ₂ charge under an odd or even `f`: odd
    // `f` keeps the charge, even `f` is neutral.
    let mut extra = std::collections::BTreeMap::new();
    for (key, val) in &arg_strict.extra {
        match val {
            _ if val.is_conflict() => {
                return Err(Diagnostic::error(
                    DiagCode::E0510,
                    format!("strict index `{key}` is inconsistent in the argument of `{fn_name}`: {val:?}"),
                )
                .with_primary_label(span, "incompatible strict index"));
            }
            _ if val.is_identity() => {}
            IndexVal::Mod { modulus: 2, .. } if odd_fn => {
                extra.insert(key.clone(), val.clone());
            }
            IndexVal::Mod { modulus: 2, .. } if even_fn => {}
            _ => {
                return Err(Diagnostic::error(
                    DiagCode::E0510,
                    format!(
                        "argument to `{fn_name}` carries the non-trivial strict index `{key}` = {val:?}, which the terms of its series do not share"
                    ),
                )
                .with_primary_label(span, "charged argument to a transcendental function"));
            }
        }
    }
    let mut out = StrictIndices::scalar_even([0, 0, 0, 0]);
    out.t_parity = map_parity(arg_strict.t_parity);
    out.p_parity = map_parity(arg_strict.p_parity);
    out.extra = extra;
    Ok(out)
}

/// Reject division by an exact `Zero` quantity or a formal series vanishing at the
/// expansion point (`E0530`).
pub fn check_div_operand(rhs: &Typed, span: Span) -> Result<(), Diagnostic> {
    if rhs.ty.is_zero() && rhs.err.is_exact() {
        return Err(Diagnostic::error(
            DiagCode::E0530,
            "division by a symmetry-forbidden Zero quantity",
        )
        .with_primary_label(span, "divisor has type Zero @ exact"));
    }
    if let Ty::Series { val, .. } = &rhs.ty
        && !val.has_constant_term()
    {
        return Err(Diagnostic::error(
            DiagCode::E0530,
            "formal division requires a series with nonzero constant term (valuation 0)",
        )
        .with_primary_label(
            span,
            "series vanishes at expansion point; inverse is a Laurent series",
        ));
    }
    Ok(())
}

/// Verify invariance under a declared symmetry group (`E0520`).
pub fn check_symmetry_invariance(
    label: &str,
    strict: &StrictIndices,
    irrep_is_trivial: bool,
    sym: &SymmetrySpec,
    span: Span,
) -> Result<(), Diagnostic> {
    if sym.has_inversion
        && (matches!(strict.p_parity, Some(Parity::Odd | Parity::Mixed))
            || matches!(
                strict.vector_kind,
                VectorKind::Polar | VectorKind::PseudoScalar
            ))
    {
        return Err(weyl_syntax::ClaimFailure::Refuted(DiagCode::E0520).diagnostic(
            format!(
                "`{label}` is not 𝒫-even and breaks inversion symmetry declared in `{}`",
                sym.name
            ),
        )
        .with_primary_label(span, "term violates inversion symmetry")
        .with_reasoning(
            "T-Sym",
            Some(span),
            format!(
                "strict indices carry {:?} / p_parity={:?}, which is not invariant under 𝒫 ∈ {}",
                strict.vector_kind, strict.p_parity, sym.name
            ),
        ));
    }
    if sym.has_time_reversal && matches!(strict.t_parity, Some(Parity::Odd | Parity::Mixed)) {
        return Err(weyl_syntax::ClaimFailure::Refuted(DiagCode::E0520)
            .diagnostic(format!(
                "`{label}` is not 𝒯-even and breaks time-reversal symmetry declared in `{}`",
                sym.name
            ))
            .with_primary_label(span, "term violates time-reversal symmetry")
            .with_reasoning(
                "T-Sym",
                Some(span),
                format!(
                    "term has t_parity={:?} while antiunitary 𝒯 ∈ {}",
                    strict.t_parity, sym.name
                ),
            ));
    }
    if !irrep_is_trivial {
        return Err(weyl_syntax::ClaimFailure::Refuted(DiagCode::E0520)
            .diagnostic(format!(
                "`{label}` transforms in a non-trivial irrep and breaks symmetry `{}`",
                sym.name
            ))
            .with_primary_label(span, "non-invariant under declared symmetry"));
    }
    Ok(())
}

/// `T-Select`: returns `true` if expectation value `⟨O⟩` in a `sym`-invariant equilibrium
/// state is symmetry-forbidden and therefore synthesizes `Ty::Zero`.
///
/// Assumes `O` is Hermitian; for general (possibly non-Hermitian) operators, use
/// [`synth_select_expectation_with_herm`].
pub fn synth_select_expectation(
    op_strict: &StrictIndices,
    op_charge_trivial: bool,
    op_irrep_trivial: bool,
    eq_state_sym: &SymmetrySpec,
) -> bool {
    synth_select_expectation_with_herm(
        op_strict,
        op_charge_trivial,
        op_irrep_trivial,
        true,
        eq_state_sym,
    )
}

/// `T-Select` with explicit Hermiticity: antiunitary time reversal `𝒯` forces `⟨O⟩ = -⟨O⟩*`,
/// which vanishes only when `O` is Hermitian (`⟨O⟩ ∈ ℝ`). Unitary inversion `𝒫` forces
/// `⟨O⟩ = -⟨O⟩ = 0` regardless of Hermiticity.
pub fn synth_select_expectation_with_herm(
    op_strict: &StrictIndices,
    op_charge_trivial: bool,
    op_irrep_trivial: bool,
    op_hermitian: bool,
    eq_state_sym: &SymmetrySpec,
) -> bool {
    if !op_charge_trivial || !op_irrep_trivial {
        return true;
    }
    if eq_state_sym.has_inversion
        && (op_strict.p_parity == Some(Parity::Odd)
            || matches!(
                op_strict.vector_kind,
                VectorKind::Polar | VectorKind::PseudoScalar
            ))
    {
        return true;
    }
    if op_hermitian && eq_state_sym.has_time_reversal && op_strict.t_parity == Some(Parity::Odd) {
        return true;
    }
    false
}

/// Static truncation check for `require <expr> known to O(...)` (`E0331`).
pub fn check_require_trunc(
    target: &str,
    actual: &Err,
    required: &Trunc,
    span: Span,
) -> Result<(), Diagnostic> {
    if !actual.epi.is_exact() {
        return Err(Diagnostic::error(
            DiagCode::E0331,
            format!(
                "`{target}` has epistemic uncertainty ({}) and does not satisfy formal truncation `{required}`",
                actual.epi
            ),
        )
        .with_primary_label(span, "epistemic quantity lacks formal truncation guarantee"));
    }
    if !actual.trunc.leq(required) {
        return Err(Diagnostic::error(
            DiagCode::E0331,
            format!(
                "required truncation `{required}` for `{target}` is not satisfied by `{}`",
                actual.trunc
            ),
        )
        .with_primary_label(
            span,
            format!(
                "inferred truncation `{}` is weaker than `{required}`",
                actual.trunc
            ),
        )
        .with_reasoning(
            "Err-Lattice",
            Some(span),
            format!(
                "checked {} ⊑ {} in the monomial-ideal lattice: false",
                actual.trunc, required
            ),
        ));
    }
    Ok(())
}

/// Static epistemic-kind check for `require uncertainty of <target> < <threshold>` (`E0331`).
pub fn check_require_epistemic(target: &str, actual: &Err, span: Span) -> Result<(), Diagnostic> {
    if actual.epi.is_exact() {
        return Err(Diagnostic::error(
            DiagCode::E0331,
            format!(
                "`{target}` carries error grade `{actual}` without an epistemic uncertainty component (`± σ`)"
            ),
        )
        .with_primary_label(span, "epistemic uncertainty required for threshold gate")
        .with_help("apply an estimator such as `estimate` before gating on runtime uncertainty"));
    }
    Ok(())
}

fn herm_product(h1: Herm, h2: Herm, eps: Phase) -> Herm {
    if !eps.is_real() {
        return Herm::Gen;
    }
    let sign_flip = eps == Phase::MinusOne;
    let base = match (h1, h2) {
        (Herm::Herm, Herm::Herm) | (Herm::AntiHerm, Herm::AntiHerm) => Herm::Herm,
        (Herm::Herm, Herm::AntiHerm) | (Herm::AntiHerm, Herm::Herm) => Herm::AntiHerm,
        _ => return Herm::Gen,
    };
    if sign_flip { base.flip() } else { base }
}

#[cfg(test)]
mod tests {
    use smallvec::smallvec;
    use weyl_canonical::{Grade, PauliAxis};
    use weyl_group::{
        AbelianDouble, AnyonId, AnyonSubgroup, AnyonTheory, FinGroup, FusionResult, RootOfUnity,
    };
    use weyl_syntax::{DiagCode, Span};

    use super::*;
    use crate::algebra::refine_herm_grade;
    use crate::bdy::{StabilizerCatalog, check_boundary_charge_absorption};

    fn mode(interner: &mut TypeInterner, site: &str) -> Typed {
        synth_fermion_gen(
            interner,
            AlgId(0),
            CellOffset::new(0, 0),
            site,
            RegionClassId(0),
        )
    }

    fn pauli(interner: &mut TypeInterner, axis: PauliAxis, site: &str) -> Typed {
        synth_gen(
            interner,
            AlgId(0),
            axis,
            CellOffset::new(0, 0),
            site,
            RegionClassId(0),
            AnyonCharge::trivial(),
        )
    }

    fn op<'a>(interner: &'a TypeInterner, t: &Typed) -> &'a OpTy {
        let Some(id) = t.ty.as_op() else {
            panic!("not an operator: {:?}", t.ty)
        };
        interner.get_op(id)
    }

    fn with_charge(
        interner: &mut TypeInterner,
        base: &Typed,
        charge: crate::ty::ChargeSet,
    ) -> Typed {
        let mut o = op(interner, base).clone();
        o.reps.anyon = charge;
        let id = interner.intern_op(o);
        Typed::exact(Ty::op(id))
    }

    // ---- PROBLEMS.md entry 3: mode operators are not decided by the Pauli bicharacter ----

    #[test]
    fn mode_generators_are_marked_and_refinement_keeps_the_mark() {
        let mut interner = TypeInterner::default();
        let c = mode(&mut interner, "i");
        assert!(op(&interner, &c).reps.has_modes());
        let boson = refine_herm_grade(&mut interner, &c, Herm::Gen, Some(Grade::Even));
        assert!(
            op(&interner, &boson).reps.has_modes(),
            "a boson is even with identity grade but still a mode"
        );
        let x = pauli(&mut interner, PauliAxis::X, "l");
        assert!(!op(&interner, &x).reps.has_modes());
    }

    #[test]
    fn fermion_and_boson_brackets_are_never_typed_zero_by_the_bicharacter() {
        let mut interner = TypeInterner::default();
        let c = mode(&mut interner, "i");
        let a = refine_herm_grade(&mut interner, &c, Herm::Gen, Some(Grade::Even));
        for x in [&c, &a] {
            for anti in [false, true] {
                let (ty, verdict) = synth_comm(&mut interner, x, x, anti, Span::dummy()).unwrap();
                assert_eq!(verdict, None, "anti = {anti}");
                assert!(ty.ty.is_op(), "[a, a†]-like bracket must not be Zero");
            }
        }
    }

    #[test]
    fn majorana_products_take_no_hermiticity_from_the_bicharacter() {
        let mut interner = TypeInterner::default();
        let c1 = mode(&mut interner, "i");
        let c2 = mode(&mut interner, "j");
        let g1 = refine_herm_grade(&mut interner, &c1, Herm::Herm, Some(Grade::Odd));
        let g2 = refine_herm_grade(&mut interner, &c2, Herm::Herm, Some(Grade::Odd));
        // γ_i γ_j is anti-Hermitian; the bicharacter (ε = +1) would have said Hermitian.
        let p = synth_mul(&mut interner, &g1, &g2, Span::dummy()).unwrap();
        assert_eq!(op(&interner, &p).herm, Herm::Gen);
        assert!(op(&interner, &p).reps.has_modes());
        assert_eq!(op(&interner, &p).reps.parity, crate::reps::ParitySet::Even);
    }

    #[test]
    fn a_pauli_operator_against_a_mode_only_certifies_vanishing() {
        let mut interner = TypeInterner::default();
        let c = mode(&mut interner, "i");
        let x = pauli(&mut interner, PauliAxis::X, "l");
        // Pauli operators commute with mode operators: [X, c] = 0 exactly.
        let (ty, verdict) = synth_comm(&mut interner, &x, &c, false, Span::dummy()).unwrap();
        assert_eq!(verdict, Some(true));
        assert!(ty.ty.is_op_zero());
        // {X, c} = 2Xc may or may not vanish as far as the types know: no `Some(false)`.
        let (ty, verdict) = synth_comm(&mut interner, &x, &c, true, Span::dummy()).unwrap();
        assert_eq!(verdict, None);
        assert!(ty.ty.is_op());
        // X (Herm) times a Majorana (Herm): they commute, so the product is Hermitian.
        let g = refine_herm_grade(&mut interner, &c, Herm::Herm, Some(Grade::Odd));
        let p = synth_mul(&mut interner, &x, &g, Span::dummy()).unwrap();
        assert_eq!(op(&interner, &p).herm, Herm::Herm);
    }

    #[test]
    fn pauli_brackets_are_still_decided_by_the_bicharacter() {
        let mut interner = TypeInterner::default();
        let x = pauli(&mut interner, PauliAxis::X, "l");
        let z = pauli(&mut interner, PauliAxis::Z, "l");
        let (_, comm) = synth_comm(&mut interner, &x, &z, false, Span::dummy()).unwrap();
        assert_eq!(comm, Some(false));
        let (ty, anti) = synth_comm(&mut interner, &x, &z, true, Span::dummy()).unwrap();
        assert!(ty.ty.is_op_zero() && anti == Some(true));
    }

    #[test]
    fn pcut_does_not_assume_mode_terms_commute() {
        let mut interner = TypeInterner::default();
        let c = mode(&mut interner, "i");
        let Some(id) = c.ty.as_op() else {
            unreachable!()
        };
        let term = |name: &str| PcutTermInfo {
            placements: None,
            planar: false,
            operand: (),
            name: SmolStr::new(name),
            op_ty: id,
            coeff_is_integer: true,
            coeff_desc: SmolStr::new("1"),
            span: Span::dummy(),
        };
        let diags = check_pcut(
            &interner,
            &[term("n"), term("hop")],
            |_, _| None,
            Span::dummy(),
        )
        .unwrap_err();
        assert!(diags.iter().any(|d| d.claim
            == Some(weyl_syntax::ClaimFailure::Undecided(
                weyl_syntax::ClaimCause::NormalForm
            ))));
    }

    // ---- PROBLEMS.md entry 4: a product fuses charges pairwise, a sum unions them ----

    use crate::ty::ChargeSet;

    #[test]
    fn mixed_charges_fuse_pairwise_under_multiplication() {
        let theory = AbelianTopoTheory::z2();
        let e = theory.inner().anyon_by_name("e").unwrap();
        let m = theory.inner().anyon_by_name("m").unwrap();
        let mut interner = TypeInterner::default();
        let x = pauli(&mut interner, PauliAxis::X, "l");
        let at_p = AnyonCharge::single("A@(0,0)", e);
        let at_q = AnyonCharge::single("B@(0,0)", m);
        let lhs = with_charge(
            &mut interner,
            &x,
            ChargeSet::Mixed(smallvec![at_p.clone(), at_q.clone()]),
        );
        let rhs = with_charge(&mut interner, &x, ChargeSet::Single(at_p.clone()));
        let p = synth_mul(&mut interner, &lhs, &rhs, Span::dummy()).unwrap();
        // (e_p + m_q) · e_p has branches e_p e_p = 1 and m_q e_p; the union would have kept
        // e_p and m_q, neither of which the product carries.
        let both = at_q.fuse_in(&theory, &at_p).unwrap();
        assert_eq!(
            op(&interner, &p).reps.anyon,
            ChargeSet::Mixed(smallvec![AnyonCharge::trivial(), both])
        );
        // One surviving branch collapses to `Single`.
        let lhs = with_charge(
            &mut interner,
            &x,
            ChargeSet::Mixed(smallvec![at_p.clone(), at_p.clone()]),
        );
        let p = synth_mul(&mut interner, &lhs, &rhs, Span::dummy()).unwrap();
        assert_eq!(op(&interner, &p).reps.anyon, ChargeSet::trivial());
        // A sum still takes the union.
        let lhs = with_charge(&mut interner, &x, ChargeSet::Single(at_q.clone()));
        let s = synth_add(&mut interner, &lhs, &rhs, Span::dummy()).unwrap();
        assert_eq!(
            op(&interner, &s).reps.anyon,
            ChargeSet::Mixed(smallvec![at_q, at_p])
        );
    }

    #[test]
    fn product_charges_fuse_in_the_declared_theory_not_by_xor() {
        let theory = AbelianTopoTheory::new(AbelianDouble::from_group(FinGroup::cyclic(3)));
        let a = *theory
            .anyons()
            .iter()
            .find(|&&a| {
                let aa = theory.inner().fuse_abelian(a, a);
                aa.0 != 0 && aa.0 != (a.0 ^ a.0)
            })
            .expect("D(Z3) has an anyon of order 3");
        let mut interner = TypeInterner::default();
        let x = pauli(&mut interner, PauliAxis::X, "l");
        let q = with_charge(
            &mut interner,
            &x,
            ChargeSet::Single(AnyonCharge::single("A@(0,0)", a)),
        );
        let p = synth_mul_in(&mut interner, &theory, &q, &q, Span::dummy()).unwrap();
        let aa = theory.inner().fuse_abelian(a, a);
        assert_eq!(
            op(&interner, &p).reps.anyon,
            ChargeSet::Single(AnyonCharge::single("A@(0,0)", aa)),
            "a × a in D(ℤ₃) is a², not the vacuum that XOR gives"
        );
    }

    #[test]
    fn the_adjoint_carries_the_dual_charge() {
        let theory = AbelianTopoTheory::new(AbelianDouble::from_group(FinGroup::cyclic(3)));
        let a = *theory
            .anyons()
            .iter()
            .find(|&&a| theory.inner().fuse_abelian(a, a).0 != 0)
            .expect("D(Z3) has an anyon of order 3");
        let mut interner = TypeInterner::default();
        let x = pauli(&mut interner, PauliAxis::X, "l");
        let q = with_charge(
            &mut interner,
            &x,
            ChargeSet::Single(AnyonCharge::single("A@(0,0)", a)),
        );
        let dagger = synth_adjoint_in(&mut interner, &theory, &q);
        assert_ne!(
            op(&interner, &dagger).reps.anyon,
            op(&interner, &q).reps.anyon
        );
        let p = synth_mul_in(&mut interner, &theory, &dagger, &q, Span::dummy()).unwrap();
        assert_eq!(op(&interner, &p).reps.anyon, ChargeSet::trivial());
    }

    // ---- Non-abelian charges: the tensor product in the fusion ring is a direct sum ----

    /// Ising fusion rules `{1, σ, ψ}` with `σ × σ = 1 + ψ`; braiding data is irrelevant here.
    struct Ising {
        anyons: [AnyonId; 3],
    }

    impl Ising {
        const ONE: AnyonId = AnyonId(0);
        const SIGMA: AnyonId = AnyonId(1);
        const PSI: AnyonId = AnyonId(2);
        fn new() -> Self {
            Self {
                anyons: [Self::ONE, Self::SIGMA, Self::PSI],
            }
        }
    }

    impl AnyonTheory for Ising {
        fn anyons(&self) -> &[AnyonId] {
            &self.anyons
        }
        fn anyon_name(&self, a: AnyonId) -> &str {
            ["1", "σ", "ψ"][a.0 as usize]
        }
        fn fuse(&self, a: AnyonId, b: AnyonId) -> FusionResult {
            match (a, b) {
                (Self::ONE, x) | (x, Self::ONE) => FusionResult::abelian(x),
                (Self::PSI, Self::PSI) => FusionResult::abelian(Self::ONE),
                (Self::SIGMA, Self::SIGMA) => FusionResult {
                    channels: smallvec![(Self::ONE, 1), (Self::PSI, 1)],
                },
                _ => FusionResult::abelian(Self::SIGMA),
            }
        }
        fn spin(&self, _: AnyonId) -> RootOfUnity {
            RootOfUnity::new(0, 1)
        }
        fn mutual(&self, _: AnyonId, _: AnyonId) -> RootOfUnity {
            RootOfUnity::new(0, 1)
        }
        fn lagrangians(&self) -> Vec<AnyonSubgroup> {
            Vec::new()
        }
    }

    #[test]
    fn non_abelian_charges_are_direct_sums_of_channels() {
        let ising = Ising::new();
        let s = Ising::SIGMA;
        let at_p = AnyonCharge::single("p", s);
        // A single definite charge still refuses to pick a channel.
        let err = AnyonCharge::from_terms(&ising, [("p".into(), s), ("p".into(), s)]).unwrap_err();
        assert_eq!((err.a, err.b, err.channels), (s, s, 2));
        assert!(at_p.fuse_in(&ising, &at_p).is_err());
        // The ring product keeps every channel: σ_p × σ_p = 1 ⊕ ψ_p.
        let psi_p = AnyonCharge::single("p", Ising::PSI);
        let channels = at_p.fuse_channels(&ising, &at_p);
        assert_eq!(
            channels.as_slice(),
            &[AnyonCharge::trivial(), psi_p.clone()]
        );
        let two = AnyonCharge::from_terms(&ising, [("p".into(), s), ("q".into(), s)]).unwrap();
        assert_eq!(
            two.net_channels(&ising).as_slice(),
            &[Ising::ONE, Ising::PSI]
        );
        assert_eq!(
            ChargeSet::Single(two.clone())
                .net_charges(&ising)
                .as_slice(),
            &[Ising::ONE, Ising::PSI]
        );
        // Unique channels fuse as before: σ × ψ = σ, ψ × ψ = 1.
        assert_eq!(at_p.fuse_in(&ising, &psi_p).unwrap(), at_p);
        assert!(psi_p.fuse_in(&ising, &psi_p).unwrap().is_trivial());

        // T-Mul: σ · σ carries the direct sum 1 ⊕ ψ.
        let mut interner = TypeInterner::default();
        let x = pauli(&mut interner, PauliAxis::X, "l");
        let q = with_charge(&mut interner, &x, ChargeSet::Single(at_p));
        let p = synth_mul_in(&mut interner, &ising, &q, &q, Span::dummy()).unwrap();
        assert_eq!(
            op(&interner, &p).reps.anyon,
            ChargeSet::Mixed(smallvec![AnyonCharge::trivial(), psi_p])
        );

        // T-Ham absorption: the ψ channel of σ_p σ_q is not absorbed in the bulk.
        let catalog = StabilizerCatalog::new(3);
        let mut o = op(&interner, &x).clone();
        o.reps.anyon = ChargeSet::Single(two);
        let d =
            check_boundary_charge_absorption(&catalog, &ising, "t", &o, Span::dummy()).unwrap_err();
        assert_eq!(d.code, DiagCode::E0311);
    }

    #[test]
    fn blind_spot_fixes_strict_parity_cross_algebra_zero_and_err() {
        let mut interner = TypeInterner::default();
        let units = UnitContext::new();

        // 1. Complex scaling produces Parity::Mixed, which is rejected by time-reversal invariance
        //    and cannot be added to a definite-parity quantity.
        let x = pauli(&mut interner, PauliAxis::X, "l");
        let scaled = synth_scale(
            &mut interner,
            ScalarClass::Complex,
            &ValueInfo::exact_nonzero(),
            &x,
        );
        let s_op = op(&interner, &scaled);
        assert_eq!(s_op.reps.spacetime.t_parity, Some(Parity::Mixed));
        let sym_t = SymmetrySpec {
            name: "𝒢".into(),
            has_inversion: false,
            has_time_reversal: true,
            generators: vec!["𝒯".into()],
        };
        assert_eq!(
            check_symmetry_invariance("O", &s_op.reps.spacetime, true, &sym_t, Span::dummy())
                .unwrap_err()
                .code,
            DiagCode::E0520
        );

        // 2. Parity transitivity: (Even + None) + Odd must still fail E0520.
        let even = StrictIndices::scalar_even([0, 0, 0, 0]);
        let unspec = StrictIndices::default();
        let odd = StrictIndices::default().with_parities(Some(Parity::Odd), Some(Parity::Even));
        let sum_en = check_strict_add(&units, &even, &unspec, Span::dummy()).unwrap();
        assert_eq!(sum_en.t_parity, Some(Parity::Even));
        assert_eq!(
            check_strict_add(&units, &sum_en, &odd, Span::dummy())
                .unwrap_err()
                .code,
            DiagCode::E0520
        );

        // 3. Open strict index: non-identity value on only one side fails E0510; identity (0) passes.
        let v1 = StrictIndices::default().with_index(
            "valley",
            crate::ty::IndexVal::Mod {
                value: 1,
                modulus: 2,
            },
        );
        let v0 = StrictIndices::default().with_index(
            "valley",
            crate::ty::IndexVal::Mod {
                value: 0,
                modulus: 2,
            },
        );
        assert_eq!(
            check_strict_add(&units, &v1, &unspec, Span::dummy())
                .unwrap_err()
                .code,
            DiagCode::E0510
        );
        assert!(check_strict_add(&units, &v0, &unspec, Span::dummy()).is_ok());

        // 4. Cross-algebra Add and Comm both fail with E0101.
        let other_alg = synth_gen(
            &mut interner,
            AlgId(1),
            PauliAxis::X,
            CellOffset::new(0, 0),
            "l",
            RegionClassId(0),
            AnyonCharge::trivial(),
        );
        assert_eq!(
            synth_add(&mut interner, &x, &other_alg, Span::dummy())
                .unwrap_err()
                .code,
            DiagCode::E0101
        );
        assert_eq!(
            synth_comm(&mut interner, &x, &other_alg, false, Span::dummy())
                .unwrap_err()
                .code,
            DiagCode::E0101
        );

        // 5. Division/log on non-exact Zero @ O(x^5) does NOT falsely trigger E0530, while
        //    formal Series with valuation > 0 DOES trigger E0530.
        let approx_zero = Typed::new(
            Ty::scalar_zero(StrictIndices::default()),
            Err::perturbative(Trunc::box_trunc(&[("x", 5)])),
        );
        assert!(check_div_operand(&approx_zero, Span::dummy()).is_ok());
        assert!(
            check_transcendental_arg(&units, "log", &approx_zero, &unspec, Span::dummy()).is_ok()
        );
        let vanishing_series = Typed::exact(Ty::Series {
            base: crate::ty::ScalarTy::Real,
            vars: crate::err::VarSet::new(vec!["x".into()]),
            val: Valuation::of_var("x", 1),
        });
        assert_eq!(
            check_div_operand(&vanishing_series, Span::dummy())
                .unwrap_err()
                .code,
            DiagCode::E0530
        );
        assert_eq!(
            check_transcendental_arg(&units, "log", &vanishing_series, &unspec, Span::dummy())
                .unwrap_err()
                .code,
            DiagCode::E0530
        );

        // 6. Multivariate Est projects out only the extrapolated variable.
        let multi = Trunc::total_trunc(&["x", "κ"], 11);
        let projected = multi.extrapolate_var("x");
        assert_eq!(projected, Trunc::box_trunc(&[("κ", 11)]));
    }
}
