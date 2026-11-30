//! Core type synthesis and declaration-checking rules (`T-Gen`, `T-Mul`, `T-Add`,
//! `T-Scale`, `T-Comm`, `T-Ham`, `T-Pcut`).

use smol_str::SmolStr;
use weyl_canonical::{Grade, PauliAxis, Phase};
use weyl_syntax::{DiagCode, Diagnostic, Span};

use crate::err::{Err, Trunc, Valuation, ValueInfo, add_err, mul_err};
use crate::traits::{GradingGroup, PauliGrading};
use crate::ty::{
    AlgId, AnyonCharge, CellOffset, ChargeSet, GradeSet, Herm, OpTy, OpTyId, Parity, PauliGrade,
    RegionClassId, StrictIndices, SuppTemplate, Ty, TypeInterner, Typed, VectorKind,
};

/// Classification of a scalar multiplier for `T-Scale`.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum ScalarClass {
    Real,
    PureImaginary,
    Complex,
}

/// `T-Gen` for a fermion mode `c_i` / `c†_i`: parity-odd, not Hermitian, supported on one
/// site.
pub fn synth_fermion_gen(
    interner: &mut TypeInterner,
    alg: AlgId,
    offset: CellOffset,
    site_label: impl Into<SmolStr>,
    region: RegionClassId,
) -> Typed {
    let op = OpTy {
        alg,
        grade: GradeSet::identity(),
        charge: ChargeSet::trivial(),
        herm: Herm::Gen,
        supp: SuppTemplate::single(region, offset, site_label.into()),
        strict: StrictIndices::default(),
        fermion_grade: Grade::Odd,
    };
    let id = interner.intern_op(op);
    Typed::exact(Ty::Op(id))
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
        grade: GradeSet::Single(PauliGrade::single(offset, label.clone(), axis)),
        charge: ChargeSet::Single(charge),
        herm: Herm::Herm,
        supp: SuppTemplate::single(region, offset, label),
        strict: StrictIndices::default(),
        fermion_grade: Grade::Even,
    };
    let id = interner.intern_op(op);
    Typed::exact(Ty::Op(id))
}

/// `T-Mul`: synthesize operator product `a * b` using the bicharacter $\varepsilon(g, g')$.
///
/// Hermiticity table:
/// - `Herm * Herm` with `ε = +1` -> `Herm`; with `ε = -1` -> `AntiHerm`
/// - `AntiHerm * AntiHerm` with `ε = +1` -> `Herm`; with `ε = -1` -> `AntiHerm`
/// - `Herm * AntiHerm` or `AntiHerm * Herm` with `ε = +1` -> `AntiHerm`; with `ε = -1` -> `Herm`
/// - Otherwise (non-homogeneous grades or `Gen`) -> `Gen`
#[allow(clippy::result_large_err)]
pub fn synth_mul(
    interner: &mut TypeInterner,
    lhs: &Typed,
    rhs: &Typed,
    span: Span,
) -> Result<Typed, Diagnostic> {
    let (Ty::Op(lhs_id), Ty::Op(rhs_id)) = (&lhs.ty, &rhs.ty) else {
        return Err(Diagnostic::error(
            DiagCode::E0101,
            "operator multiplication requires operator operands",
        )
        .with_primary_label(span, "expected operator"));
    };
    let a = interner.get_op(*lhs_id).clone();
    let b = interner.get_op(*rhs_id).clone();

    if a.alg != b.alg {
        return Err(Diagnostic::error(
            DiagCode::E0101,
            "cannot multiply operators from incompatible algebras without tensor product",
        )
        .with_primary_label(span, "algebra mismatch"));
    }

    let (grade, herm) = match (&a.grade, &b.grade) {
        (GradeSet::Single(ga), GradeSet::Single(gb)) => {
            let eps = PauliGrading::comm_factor(ga, gb);
            let h = herm_product(a.herm, b.herm, eps);
            (GradeSet::Single(PauliGrading::add(ga, gb)), h)
        }
        _ => {
            // Pairwise grade sums for mixed operands; hermiticity conservatively Gen
            // unless every pair shares the exact same bicharacter phase.
            let gs_a = grade_elems(&a.grade);
            let gs_b = grade_elems(&b.grade);
            let mut combined: Option<GradeSet> = None;
            let mut common_eps: Option<Phase> = None;
            let mut uniform_eps = true;
            for ga in &gs_a {
                for gb in &gs_b {
                    let eps = PauliGrading::comm_factor(ga, gb);
                    match common_eps {
                        None => common_eps = Some(eps),
                        Some(prev) if prev != eps => uniform_eps = false,
                        Some(_) => {}
                    }
                    let sum = GradeSet::Single(PauliGrading::add(ga, gb));
                    combined = Some(match combined {
                        None => sum,
                        Some(acc) => acc.union(&sum),
                    });
                }
            }
            let h = if uniform_eps {
                common_eps.map_or(Herm::Gen, |eps| herm_product(a.herm, b.herm, eps))
            } else {
                Herm::Gen
            };
            (combined.unwrap_or_else(GradeSet::identity), h)
        }
    };

    let charge = match (&a.charge, &b.charge) {
        (ChargeSet::Single(ca), ChargeSet::Single(cb)) => ChargeSet::Single(ca.fuse_z2(cb)),
        _ => a.charge.union(&b.charge),
    };

    let mut dim = [0i8; 4];
    for i in 0..4 {
        dim[i] = a.strict.dim[i].saturating_add(b.strict.dim[i]);
    }
    let vector_kind = a.strict.vector_kind.mul(b.strict.vector_kind);
    let t_parity = combine_opt_parity(a.strict.t_parity, b.strict.t_parity);
    let p_parity = combine_opt_parity(a.strict.p_parity, b.strict.p_parity);

    let op = OpTy {
        alg: a.alg,
        grade,
        charge,
        herm,
        supp: a.supp.union(&b.supp),
        strict: StrictIndices {
            dim,
            vector_kind,
            t_parity,
            p_parity,
        },
        fermion_grade: a.fermion_grade.combine(b.fermion_grade),
    };
    let id = interner.intern_op(op);
    let err = mul_err(
        &ValueInfo::with_err(lhs.err.clone(), Valuation::constant()),
        &ValueInfo::with_err(rhs.err.clone(), Valuation::constant()),
    );
    Ok(Typed::new(Ty::Op(id), err))
}

/// `T-Add`: synthesize operator sum `a + b`, verifying strict indices match and merging mixable ones.
#[allow(clippy::result_large_err)]
pub fn synth_add(
    interner: &mut TypeInterner,
    lhs: &Typed,
    rhs: &Typed,
    span: Span,
) -> Result<Typed, Diagnostic> {
    synth_add_in_units(interner, &UnitContext::default(), lhs, rhs, span)
}

/// `T-Add` parameterized by a [`UnitContext`] (natural unit quotient `units ℏ = 1`, etc.).
#[allow(clippy::result_large_err)]
pub fn synth_add_in_units(
    interner: &mut TypeInterner,
    units: &UnitContext,
    lhs: &Typed,
    rhs: &Typed,
    span: Span,
) -> Result<Typed, Diagnostic> {
    let (Ty::Op(lhs_id), Ty::Op(rhs_id)) = (&lhs.ty, &rhs.ty) else {
        return Err(Diagnostic::error(
            DiagCode::E0101,
            "operator addition requires operator operands",
        )
        .with_primary_label(span, "expected operator"));
    };
    let a = interner.get_op(*lhs_id).clone();
    let b = interner.get_op(*rhs_id).clone();

    let strict = check_strict_add(units, &a.strict, &b.strict, span)?;

    let op = OpTy {
        alg: a.alg,
        grade: a.grade.union(&b.grade),
        charge: a.charge.union(&b.charge),
        herm: a.herm.intersect(b.herm),
        supp: a.supp.union(&b.supp),
        strict,
        fermion_grade: if a.fermion_grade == b.fermion_grade {
            a.fermion_grade
        } else {
            Grade::Odd
        },
    };
    let id = interner.intern_op(op);
    let err = add_err(
        &ValueInfo::with_err(lhs.err.clone(), Valuation::constant()),
        &ValueInfo::with_err(rhs.err.clone(), Valuation::constant()),
    );
    Ok(Typed::new(Ty::Op(id), err))
}

/// `T-Scale`: scale an operator by a real, pure-imaginary, or general complex scalar.
pub fn synth_scale(
    interner: &mut TypeInterner,
    coeff_class: ScalarClass,
    coeff_info: &ValueInfo,
    op_typed: &Typed,
) -> Typed {
    let Ty::Op(op_id) = op_typed.ty else {
        let err = mul_err(
            coeff_info,
            &ValueInfo::with_err(op_typed.err.clone(), Valuation::constant()),
        );
        return Typed::new(op_typed.ty.clone(), err);
    };
    let mut op = interner.get_op(op_id).clone();
    op.herm = match coeff_class {
        ScalarClass::Real => op.herm,
        ScalarClass::PureImaginary => op.herm.flip(),
        ScalarClass::Complex => Herm::Gen,
    };
    if coeff_class == ScalarClass::PureImaginary {
        op.strict.t_parity = op.strict.t_parity.map(Parity::flip);
    } else if coeff_class == ScalarClass::Complex {
        op.strict.t_parity = None;
    }
    let id = interner.intern_op(op);
    let err = mul_err(
        coeff_info,
        &ValueInfo::with_err(op_typed.err.clone(), Valuation::constant()),
    );
    Typed::new(Ty::Op(id), err)
}

/// `T-Comm`: synthesize `[lhs, rhs]` (`anti = false`) or `[lhs, rhs]₊` (`anti = true`),
/// returning `(Typed, Option<bool>)` where `Some(true)` certifies the bracket is identically zero.
#[allow(clippy::result_large_err)]
pub fn synth_comm(
    interner: &mut TypeInterner,
    lhs: &Typed,
    rhs: &Typed,
    anti: bool,
    span: Span,
) -> Result<(Typed, Option<bool>), Diagnostic> {
    let (Ty::Op(lhs_id), Ty::Op(rhs_id)) = (&lhs.ty, &rhs.ty) else {
        return Err(Diagnostic::error(
            DiagCode::E0101,
            "commutator/anticommutator requires operator operands",
        )
        .with_primary_label(span, "expected operator"));
    };
    let a = interner.get_op(*lhs_id).clone();
    let b = interner.get_op(*rhs_id).clone();

    let is_zero = match (&a.grade, &b.grade) {
        (GradeSet::Single(ga), GradeSet::Single(gb)) => {
            let eps = PauliGrading::comm_factor(ga, gb);
            if anti {
                Some(eps == Phase::MinusOne)
            } else {
                Some(eps == Phase::One)
            }
        }
        _ => {
            // Sufficient condition: if all pairs commute (for [A,B]) or all anticommute (for [A,B]_+).
            let gs_a = grade_elems(&a.grade);
            let gs_b = grade_elems(&b.grade);
            let target = if anti { Phase::MinusOne } else { Phase::One };
            if gs_a.iter().all(|ga| {
                gs_b.iter()
                    .all(|gb| PauliGrading::comm_factor(ga, gb) == target)
            }) {
                Some(true)
            } else {
                None
            }
        }
    };

    if is_zero == Some(true) {
        let err = mul_err(
            &ValueInfo::with_err(lhs.err.clone(), Valuation::constant()),
            &ValueInfo::with_err(rhs.err.clone(), Valuation::constant()),
        );
        return Ok((Typed::new(Ty::Zero, err), Some(true)));
    }

    let prod = synth_mul(interner, lhs, rhs, span)?;
    Ok((prod, is_zero))
}

/// `T-Ham`: check `claim H : Hermitian, local`.
pub fn check_hermitian_local(
    interner: &TypeInterner,
    name: &str,
    op_typed: &Typed,
    max_diam: i32,
    claim_span: Span,
    def_span: Option<Span>,
) -> Result<(), Vec<Diagnostic>> {
    let Ty::Op(op_id) = op_typed.ty else {
        return Err(vec![
            Diagnostic::error(
                DiagCode::E0101,
                format!("`{name}` is not an operator and cannot be checked as Hermitian/local"),
            )
            .with_primary_label(claim_span, "not an operator"),
        ]);
    };
    let op = interner.get_op(op_id);
    let mut diags = Vec::new();

    if op.herm != Herm::Herm {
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

    if op.fermion_grade != Grade::Even {
        diags.push(
            Diagnostic::error(
                DiagCode::E0305,
                format!("`{name}` contains a fermion-parity-odd term"),
            )
            .with_primary_label(claim_span, "odd fermion parity"),
        );
    }

    let diam = op.supp.diameter();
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

/// Summary of one unperturbed Hamiltonian term for `T-Pcut` validation.
#[derive(Debug, Clone)]
pub struct PcutTermInfo {
    pub name: SmolStr,
    pub op_ty: OpTyId,
    pub coeff_is_integer: bool,
    pub coeff_desc: SmolStr,
    pub span: Span,
}

/// `T-Pcut`: check pCUT preconditions on `H₀`.
///
/// - Emits `E0412` if any unperturbed term has a non-integer/continuous symbol coefficient.
/// - Emits `E0413` if any two terms in `H₀` fail to commute.
pub fn check_pcut(
    interner: &TypeInterner,
    h0_terms: &[PcutTermInfo],
    expand_span: Span,
) -> Result<(), Vec<Diagnostic>> {
    let mut diags = Vec::new();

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
                        "term `{}` carries non-integer coupling `{}`; no common energy quantum exists",
                        term.name, term.coeff_desc
                    ),
                )
                .with_reasoning(
                    "T-Pcut",
                    Some(expand_span),
                    format!(
                        "coupling `{}` on `{}` is continuous, so H₀ eigenvalues are not provably integer multiples of a single quantum ε₀",
                        term.coeff_desc, term.name
                    ),
                )
                .with_help(
                    "declare the coupling as `positive integer` (assumption A3), or use epCUT (planned for Phase 2)",
                ),
            );
        }
    }

    // 2. Pairwise commutativity check across all terms in H₀
    for i in 0..h0_terms.len() {
        for j in (i + 1)..h0_terms.len() {
            let ti = &h0_terms[i];
            let tj = &h0_terms[j];
            let op_i = interner.get_op(ti.op_ty);
            let op_j = interner.get_op(tj.op_ty);
            if !grades_all_commute(&op_i.grade, &op_j.grade) {
                diags.push(
                    Diagnostic::error(DiagCode::E0413, "the terms of H₀ do not commute")
                        .with_primary_label(
                            expand_span,
                            format!("`{}` and `{}` do not commute", ti.name, tj.name),
                        )
                        .with_reasoning(
                            "T-Pcut",
                            Some(expand_span),
                            format!(
                                "symplectic inner product between `{}` and `{}` is non-zero (ω = 1)",
                                ti.name, tj.name
                            ),
                        )
                        .with_help("keep non-commuting terms in the perturbation V rather than H₀"),
                );
            }
        }
    }

    if diags.is_empty() { Ok(()) } else { Err(diags) }
}

// =============================================================================
// B.6 Physical Identities, Natural Units, Transcendentals, T-Select & `require`
// =============================================================================

/// Natural-unit quotient context over `[energy, length, time, charge]` dimensions (`units ℏ = 1`, etc.).
///
/// Two dimension vectors `a, b ∈ ℤ⁴` are equivalent iff `a - b` lies in the $\mathbb{Z}$-span
/// of declared natural-unit constants (e.g. `ℏ = [1, 0, 1, 0]`, `c = [0, 1, -1, 0]`, `e = [0, 0, 0, 1]`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UnitContext {
    /// Upper-triangular integer Hermite basis rows `(pivot_col, row)` of the quotient lattice.
    echelon: Vec<(usize, [i64; 4])>,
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

    /// Add an arbitrary `[energy, length, time, charge]` exponent relation `rel = 0` in the quotient.
    pub fn add_relation(&mut self, rel: [i64; 4]) {
        let mut r = rel;
        for idx in 0..self.echelon.len() {
            let piv = self.echelon[idx].0;
            if r[piv] == 0 {
                continue;
            }
            let a = self.echelon[idx].1[piv];
            let b = r[piv];
            let (g, s, t) = egcd(a, b);
            let erow = self.echelon[idx].1;
            let mut new_erow = [0i64; 4];
            let mut new_r = [0i64; 4];
            let a_g = a / g;
            let b_g = b / g;
            for k in piv..4 {
                new_erow[k] = s * erow[k] + t * r[k];
                new_r[k] = -b_g * erow[k] + a_g * r[k];
            }
            self.echelon[idx].1 = new_erow;
            r = new_r;
        }
        if let Some(piv) = r.iter().position(|&v| v != 0) {
            if r[piv] < 0 {
                for v in &mut r {
                    *v = -*v;
                }
            }
            self.echelon.push((piv, r));
            self.echelon.sort_by_key(|(p, _)| *p);
        }
    }

    pub fn is_in_span(&self, v: [i64; 4]) -> bool {
        let mut cur = v;
        for &(piv, ref erow) in &self.echelon {
            if cur[piv] != 0 {
                if cur[piv] % erow[piv] != 0 {
                    return false;
                }
                let q = cur[piv] / erow[piv];
                for k in piv..4 {
                    cur[k] -= q * erow[k];
                }
            }
        }
        cur == [0, 0, 0, 0]
    }

    pub fn dim_eq(&self, a: [i8; 4], b: [i8; 4]) -> bool {
        if a == b {
            return true;
        }
        let diff = [
            i64::from(a[0]) - i64::from(b[0]),
            i64::from(a[1]) - i64::from(b[1]),
            i64::from(a[2]) - i64::from(b[2]),
            i64::from(a[3]) - i64::from(b[3]),
        ];
        self.is_in_span(diff)
    }

    pub fn is_dimensionless(&self, d: [i8; 4]) -> bool {
        self.dim_eq(d, [0, 0, 0, 0])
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
#[allow(clippy::result_large_err)]
pub fn check_strict_add(
    units: &UnitContext,
    lhs: &StrictIndices,
    rhs: &StrictIndices,
    span: Span,
) -> Result<StrictIndices, Diagnostic> {
    if !units.dim_eq(lhs.dim, rhs.dim) {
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
    if let (Some(ta), Some(tb)) = (lhs.t_parity, rhs.t_parity)
        && ta != tb
    {
        return Err(Diagnostic::error(
            DiagCode::E0520,
            format!("time-reversal parity mismatch in addition: 𝒯-{ta} vs 𝒯-{tb}"),
        )
        .with_primary_label(span, "𝒯-parity mismatch"));
    }
    if let (Some(pa), Some(pb)) = (lhs.p_parity, rhs.p_parity)
        && pa != pb
    {
        return Err(Diagnostic::error(
            DiagCode::E0520,
            format!("spatial-inversion parity mismatch in addition: 𝒫-{pa} vs 𝒫-{pb}"),
        )
        .with_primary_label(span, "𝒫-parity mismatch"));
    }
    Ok(StrictIndices {
        dim: lhs.dim,
        vector_kind: lhs.vector_kind,
        t_parity: match (lhs.t_parity, rhs.t_parity) {
            (Some(a), Some(b)) if a == b => Some(a),
            _ => None,
        },
        p_parity: match (lhs.p_parity, rhs.p_parity) {
            (Some(a), Some(b)) if a == b => Some(a),
            _ => None,
        },
    })
}

/// Alias for scalar addition strict-index checking (`T-Idx-Add`).
#[allow(clippy::result_large_err)]
pub fn check_scalar_add(
    units: &UnitContext,
    lhs: &StrictIndices,
    rhs: &StrictIndices,
    span: Span,
) -> Result<StrictIndices, Diagnostic> {
    check_strict_add(units, lhs, rhs, span)
}

/// Validate a transcendental function argument (`cos`, `sin`, `tan`, `exp`, `log`):
/// dimensionless (`E0510`), scalar (`E0521`), and non-`Zero` for `log` (`E0530`).
#[allow(clippy::result_large_err)]
pub fn check_transcendental_arg(
    units: &UnitContext,
    fn_name: &str,
    arg_ty: &Ty,
    arg_strict: &StrictIndices,
    span: Span,
) -> Result<StrictIndices, Diagnostic> {
    if fn_name == "log" && matches!(arg_ty, Ty::Zero) {
        return Err(Diagnostic::error(
            DiagCode::E0530,
            "logarithm of a symmetry-forbidden Zero quantity",
        )
        .with_primary_label(span, "argument to `log` has type Zero"));
    }
    if !units.is_dimensionless(arg_strict.dim) {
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
    Ok(StrictIndices::scalar_even([0, 0, 0, 0]))
}

/// Reject division by a symmetry-forbidden `Ty::Zero` value (`E0530`).
#[allow(clippy::result_large_err)]
pub fn check_div_operand(rhs_ty: &Ty, span: Span) -> Result<(), Diagnostic> {
    if matches!(rhs_ty, Ty::Zero) {
        return Err(Diagnostic::error(
            DiagCode::E0530,
            "division by a symmetry-forbidden Zero quantity",
        )
        .with_primary_label(span, "divisor has type Zero"));
    }
    Ok(())
}

/// Verify invariance under a declared symmetry group (`E0520`).
#[allow(clippy::result_large_err)]
pub fn check_symmetry_invariance(
    label: &str,
    strict: &StrictIndices,
    irrep_is_trivial: bool,
    sym: &SymmetrySpec,
    span: Span,
) -> Result<(), Diagnostic> {
    if sym.has_inversion
        && (strict.p_parity == Some(Parity::Odd)
            || matches!(
                strict.vector_kind,
                VectorKind::Polar | VectorKind::PseudoScalar
            ))
    {
        return Err(Diagnostic::error(
            DiagCode::E0520,
            format!(
                "`{label}` is 𝒫-odd and breaks inversion symmetry declared in `{}`",
                sym.name
            ),
        )
        .with_primary_label(span, "𝒫-odd term violates symmetry")
        .with_reasoning(
            "T-Sym",
            Some(span),
            format!(
                "strict indices carry {:?} / p_parity={:?}, which transforms non-trivially under 𝒫 ∈ {}",
                strict.vector_kind, strict.p_parity, sym.name
            ),
        ));
    }
    if sym.has_time_reversal && strict.t_parity == Some(Parity::Odd) {
        return Err(Diagnostic::error(
            DiagCode::E0520,
            format!(
                "`{label}` is 𝒯-odd and breaks time-reversal symmetry declared in `{}`",
                sym.name
            ),
        )
        .with_primary_label(span, "𝒯-odd term violates symmetry")
        .with_reasoning(
            "T-Sym",
            Some(span),
            format!("term is 𝒯-odd while antiunitary 𝒯 ∈ {}", sym.name),
        ));
    }
    if !irrep_is_trivial {
        return Err(Diagnostic::error(
            DiagCode::E0520,
            format!(
                "`{label}` transforms in a non-trivial irrep and breaks symmetry `{}`",
                sym.name
            ),
        )
        .with_primary_label(span, "non-invariant under declared symmetry"));
    }
    Ok(())
}

/// `T-Select`: returns `true` if expectation value `⟨O⟩` in a `sym`-invariant equilibrium
/// state is symmetry-forbidden and therefore synthesizes `Ty::Zero`.
pub fn synth_select_expectation(
    op_strict: &StrictIndices,
    op_charge_trivial: bool,
    op_irrep_trivial: bool,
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
    if eq_state_sym.has_time_reversal && op_strict.t_parity == Some(Parity::Odd) {
        return true;
    }
    false
}

/// `T-Select` for general matrix elements `⟨f | O | i⟩`: returns `true` when trivial irrep
/// is absent from `ρ_f* ⊗ ρ_O ⊗ ρ_i` or conserved charge / parity selection forbids the transition.
pub fn synth_select_braket(
    bra_irrep: Option<&str>,
    op_irrep: Option<&str>,
    ket_irrep: Option<&str>,
    op_strict: &StrictIndices,
    op_charge_trivial: bool,
    same_state_eq_sym: Option<&SymmetrySpec>,
) -> bool {
    if let Some(sym) = same_state_eq_sym {
        let irrep_triv = op_irrep.is_none_or(|r| r == "1" || r == "A1" || r == "A1g");
        return synth_select_expectation(op_strict, op_charge_trivial, irrep_triv, sym);
    }
    if !op_charge_trivial && bra_irrep == ket_irrep {
        return true;
    }
    if let (Some(b), Some(o), Some(k)) = (bra_irrep, op_irrep, ket_irrep)
        && b == k
        && o != "1"
        && o != "A1"
        && o != "A1g"
    {
        return true;
    }
    false
}

/// Static truncation check for `require <expr> known to O(...)` (`E0331`).
#[allow(clippy::result_large_err)]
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
#[allow(clippy::result_large_err)]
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

fn combine_opt_parity(a: Option<Parity>, b: Option<Parity>) -> Option<Parity> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.combine(y)),
        _ => None,
    }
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

fn grade_elems(gs: &GradeSet) -> Vec<&PauliGrade> {
    match gs {
        GradeSet::Single(g) => vec![g],
        GradeSet::Mixed(list) => list.iter().collect(),
    }
}

fn grades_all_commute(a: &GradeSet, b: &GradeSet) -> bool {
    let gs_a = grade_elems(a);
    let gs_b = grade_elems(b);
    gs_a.iter().all(|ga| {
        gs_b.iter()
            .all(|gb| PauliGrading::comm_factor(ga, gb) == Phase::One)
    })
}
