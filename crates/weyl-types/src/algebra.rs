//! Operator algebras beyond Pauli as type-level citizens:
//! Majorana, CAR, CCR, `Spin<S>`, ℤ_N parafermions and `Qudit<G>`.
//!
//! Pauli, Majorana and parafermion monomials have a pure-phase exchange law, so their
//! Hermiticity and commutation follow from a grade and a bicharacter. CAR, CCR,
//! `Spin<S>` beyond `S = ½` and non-abelian group qudits do not: on overlapping support the typing rules ask for the normal
//! form. [`LocalOp`] is that normal form on the symbolic support of an expression, and
//! the functions here are the normal-form halves of `T-Mul`, `T-Comm` and `T-Ham`:
//! they *decide* Hermiticity, parity and vanishing commutators instead of
//! approximating them.

use std::fmt;

use smol_str::SmolStr;
use weyl_canonical::{
    BosePoly, CRational, FermiPoly, Grade, MajoranaPoly, OperatorAlgebra, ParafermionPoly,
    PauliPoly, SpinPoly, gauss_to_cyclotomic,
};
use weyl_num::Cyclotomic;
use weyl_syntax::{DiagCode, Diagnostic, Span};
use weyl_topo::GroupQuditOp;

use crate::traits::SpaceKind;
use crate::ty::{Herm, Ty, TypeInterner, Typed};

/// The generator algebra a local Hilbert space carries.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum AlgebraKind {
    /// Qubits: `X² = 1`, `XY = iZ`.
    Pauli,
    /// `γ_i γ_j + γ_j γ_i = 2δ_ij`.
    Majorana,
    /// `{c_i, c_j†} = δ_ij`.
    Car,
    /// `[a_i, a_j†] = δ_ij`.
    Ccr,
    /// `Spin<S>` (carrying `2S`, when one `S` is shown: a scalar or an operator on sites
    /// of different spins has none): `[Sᵃ, Sᵇ] = i ε_abc Sᶜ`, `S·S = S(S+1)`.
    Spin(Option<u16>),
    /// ℤ_N parafermions (carrying `N`): `χ_j χ_k = ω χ_k χ_j` for `j < k`, `χ^N = 1`.
    Parafermion(u32),
    /// The group algebra `C[G]` on each edge, with shifts `L^h` and projectors `δ_k`.
    GroupQudit(SmolStr),
}

impl AlgebraKind {
    /// The algebra a local space carries by default.
    pub fn of_space(space: SpaceKind) -> Option<Self> {
        match space {
            SpaceKind::Qubit => Some(Self::Pauli),
            SpaceKind::Spin(two_s) => Some(Self::Spin(Some(two_s))),
            SpaceKind::Fermion => Some(Self::Car),
            SpaceKind::Boson(_) => Some(Self::Ccr),
            SpaceKind::Parafermion(n) => Some(Self::Parafermion(n)),
            SpaceKind::Qudit(_) => None,
        }
    }

    /// Whether two monomials always commute up to a phase, so that the bicharacter
    /// decides commutation and Hermiticity without a normal form.
    pub fn has_pure_phase_exchange(&self) -> bool {
        matches!(self, Self::Pauli | Self::Majorana | Self::Parafermion(_))
    }

    /// Whether the algebra has a fermion parity (odd elements anticommute at a distance).
    pub fn is_fermionic(&self) -> bool {
        matches!(self, Self::Majorana | Self::Car | Self::Parafermion(2))
    }

    /// The defining relations, for diagnostics and `weylc explain`.
    pub fn relations(&self) -> &'static [&'static str] {
        match self {
            Self::Pauli => &["X² = Y² = Z² = 1", "XY = iZ, YZ = iX, ZX = iY"],
            Self::Majorana => &["γᵢ γⱼ + γⱼ γᵢ = 2δᵢⱼ", "γᵢ† = γᵢ"],
            Self::Car => &["{cᵢ, cⱼ†} = δᵢⱼ", "{cᵢ, cⱼ} = 0"],
            Self::Ccr => &["[aᵢ, aⱼ†] = δᵢⱼ", "[aᵢ, aⱼ] = 0"],
            Self::Spin(_) => &[
                "[Sˣ, Sʸ] = iSᶻ (cyclic), S± = Sˣ ± iSʸ",
                "Sˣ² + Sʸ² + Sᶻ² = S(S+1)",
                "(S⁺)^{2S+1} = 0",
            ],
            Self::Parafermion(_) => &[
                "χⱼ χₖ = ω χₖ χⱼ (j < k), ω = e^{2πi/N}",
                "χⱼ^N = 1, χⱼ† = χⱼ^{N−1}",
            ],
            Self::GroupQudit(_) => &["Lᵍ Lʰ = Lᵍʰ", "δ_g δ_h = δ_{g,h} δ_g", "Lʰ δ_k = δ_{hk} Lʰ"],
        }
    }
}

impl fmt::Display for AlgebraKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pauli => write!(f, "Pauli"),
            Self::Majorana => write!(f, "Majorana"),
            Self::Car => write!(f, "fermion (CAR)"),
            Self::Ccr => write!(f, "boson (CCR)"),
            Self::Spin(Some(two_s)) if two_s % 2 == 0 => write!(f, "Spin<{}>", two_s / 2),
            Self::Spin(Some(two_s)) => write!(f, "Spin<{two_s}/2>"),
            Self::Spin(None) => write!(f, "spin"),
            Self::Parafermion(n) => write!(f, "ℤ_{n} parafermion"),
            Self::GroupQudit(g) => write!(f, "Qudit<{g}>"),
        }
    }
}

/// The exact normal form of an operator on its symbolic support.
#[derive(Debug, Clone, PartialEq)]
pub enum LocalOp {
    Pauli(PauliPoly),
    Majorana(MajoranaPoly),
    Fermi(FermiPoly),
    Bose(BosePoly),
    Spin(SpinPoly),
    Parafermion(ParafermionPoly),
    Qudit(GroupQuditOp),
}

/// A scalar that multiplies a [`LocalOp`].
#[derive(Debug, Clone, PartialEq)]
pub enum LocalScalar {
    Gauss(CRational),
    Cyclotomic(Cyclotomic),
}

/// What the normal form proves about an operator beyond its grade (the
/// refinements `Hermitian`, `anti-Hermitian`, `unitary`, `projector`).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default)]
pub struct Refinements {
    pub herm: Herm,
    pub unitary: bool,
    pub projector: bool,
}

/// Whether every site of the two spin polynomials carries one spin `S`, within each
/// polynomial and across both.
fn spins_agree(x: &SpinPoly, y: &SpinPoly) -> bool {
    let mut spins = std::collections::BTreeMap::new();
    x.terms()
        .chain(y.terms())
        .flat_map(|(w, _)| w.factors())
        .all(|f| *spins.entry(f.site).or_insert(f.two_s) == f.two_s)
}

macro_rules! same_algebra {
    ($a:expr, $b:expr, |$x:ident, $y:ident| $body:expr) => {
        match ($a, $b) {
            (LocalOp::Pauli($x), LocalOp::Pauli($y)) => Some(LocalOp::Pauli($body)),
            (LocalOp::Majorana($x), LocalOp::Majorana($y)) => Some(LocalOp::Majorana($body)),
            (LocalOp::Fermi($x), LocalOp::Fermi($y)) => Some(LocalOp::Fermi($body)),
            (LocalOp::Bose($x), LocalOp::Bose($y)) => Some(LocalOp::Bose($body)),
            (LocalOp::Spin($x), LocalOp::Spin($y)) if spins_agree($x, $y) => {
                Some(LocalOp::Spin($body))
            }
            (LocalOp::Parafermion($x), LocalOp::Parafermion($y)) if $x.order() == $y.order() => {
                Some(LocalOp::Parafermion($body))
            }
            (LocalOp::Qudit($x), LocalOp::Qudit($y)) if $x.group == $y.group => {
                Some(LocalOp::Qudit($body))
            }
            _ => None,
        }
    };
}

macro_rules! each_algebra {
    ($a:expr, |$x:ident| $body:expr) => {
        match $a {
            LocalOp::Pauli($x) => $body,
            LocalOp::Majorana($x) => $body,
            LocalOp::Fermi($x) => $body,
            LocalOp::Bose($x) => $body,
            LocalOp::Spin($x) => $body,
            LocalOp::Parafermion($x) => $body,
            LocalOp::Qudit($x) => $body,
        }
    };
}

impl LocalOp {
    pub fn kind(&self) -> AlgebraKind {
        match self {
            Self::Pauli(_) => AlgebraKind::Pauli,
            Self::Majorana(_) => AlgebraKind::Majorana,
            Self::Fermi(_) => AlgebraKind::Car,
            Self::Bose(_) => AlgebraKind::Ccr,
            Self::Spin(x) => {
                let mut spins = x
                    .terms()
                    .flat_map(|(w, _)| w.factors().iter().map(|f| f.two_s));
                let first = spins.next();
                AlgebraKind::Spin(first.filter(|&s| spins.all(|t| t == s)))
            }
            Self::Parafermion(x) => AlgebraKind::Parafermion(x.order()),
            Self::Qudit(op) => AlgebraKind::GroupQudit(SmolStr::new(&op.group.name)),
        }
    }

    /// `self · rhs`; `None` if the operands live in different algebras.
    pub fn mul(&self, rhs: &Self) -> Option<Self> {
        same_algebra!(self, rhs, |x, y| x.mul(y))
    }

    pub fn add(&self, rhs: &Self) -> Option<Self> {
        same_algebra!(self, rhs, |x, y| x.add(y))
    }

    pub fn sub(&self, rhs: &Self) -> Option<Self> {
        same_algebra!(self, rhs, |x, y| x.sub(y))
    }

    pub fn commutator(&self, rhs: &Self) -> Option<Self> {
        same_algebra!(self, rhs, |x, y| x.commutator(y))
    }

    pub fn anticommutator(&self, rhs: &Self) -> Option<Self> {
        same_algebra!(self, rhs, |x, y| x.anticommutator(y))
    }

    pub fn neg(&self) -> Self {
        match self {
            Self::Pauli(x) => Self::Pauli(x.neg()),
            Self::Majorana(x) => Self::Majorana(x.neg()),
            Self::Fermi(x) => Self::Fermi(x.neg()),
            Self::Bose(x) => Self::Bose(x.neg()),
            Self::Spin(x) => Self::Spin(x.neg()),
            Self::Parafermion(x) => Self::Parafermion(x.neg()),
            Self::Qudit(x) => Self::Qudit(x.neg()),
        }
    }

    pub fn adjoint(&self) -> Self {
        match self {
            Self::Pauli(x) => Self::Pauli(x.adjoint()),
            Self::Majorana(x) => Self::Majorana(x.adjoint()),
            Self::Fermi(x) => Self::Fermi(x.adjoint()),
            Self::Bose(x) => Self::Bose(x.adjoint()),
            Self::Spin(x) => Self::Spin(x.adjoint()),
            Self::Parafermion(x) => Self::Parafermion(x.adjoint()),
            Self::Qudit(x) => Self::Qudit(x.adjoint()),
        }
    }

    /// `by · self`; `None` if the scalar is not in the algebra's coefficient field.
    pub fn scale(&self, by: &LocalScalar) -> Option<Self> {
        Some(match (self, by) {
            (Self::Pauli(x), LocalScalar::Gauss(c)) => Self::Pauli(x.scale(c)),
            (Self::Majorana(x), LocalScalar::Gauss(c)) => Self::Majorana(x.scale(c)),
            (Self::Fermi(x), LocalScalar::Gauss(c)) => Self::Fermi(x.scale(c)),
            (Self::Bose(x), LocalScalar::Gauss(c)) => Self::Bose(x.scale(c)),
            (Self::Spin(x), LocalScalar::Gauss(c)) => Self::Spin(x.scale(c)),
            (Self::Parafermion(x), LocalScalar::Gauss(c)) => {
                Self::Parafermion(x.scale(&gauss_to_cyclotomic(x.field(), c)?))
            }
            (Self::Parafermion(x), LocalScalar::Cyclotomic(c)) => {
                Self::Parafermion(x.scale(&x.lift(c)?))
            }
            (Self::Qudit(x), LocalScalar::Cyclotomic(c)) => Self::Qudit(x.scale(&x.op.lift(c)?)),
            (Self::Qudit(x), LocalScalar::Gauss(c)) => {
                Self::Qudit(x.scale(&gauss_to_cyclotomic(x.op.order(), c)?))
            }
            _ => return None,
        })
    }

    pub fn is_zero(&self) -> bool {
        each_algebra!(self, |x| x.is_zero())
    }

    pub fn n_terms(&self) -> usize {
        each_algebra!(self, |x| x.n_terms())
    }

    /// The fermion parity shared by all terms; `None` if the operator mixes parities.
    /// ℤ₂ parafermions are Majorana modes, graded by their charge; for N > 2 a ℤ_N charge
    /// is not a fermion parity, and [`LocalOp::zn_charged`] reports it.
    pub fn grade(&self) -> Option<Grade> {
        match self {
            Self::Majorana(x) => x.grade(),
            Self::Fermi(x) => x.grade(),
            Self::Parafermion(x) if x.order() > 2 => Some(Grade::Even),
            Self::Parafermion(x) => x
                .charge()
                .map(|q| if q == 0 { Grade::Even } else { Grade::Odd }),
            Self::Pauli(_) | Self::Bose(_) | Self::Spin(_) | Self::Qudit(_) => Some(Grade::Even),
        }
    }

    /// The `N` of a ℤ_N parafermion operator (N > 2) with a term of nonzero charge.
    pub fn zn_charged(&self) -> Option<u32> {
        match self {
            Self::Parafermion(x) if x.order() > 2 && x.charge() != Some(0) => Some(x.order()),
            _ => None,
        }
    }

    /// Hermiticity, decided by comparing the normal form with its adjoint.
    pub fn herm(&self) -> Herm {
        let (h, a) = each_algebra!(self, |x| (x.is_hermitian(), x.is_anti_hermitian()));
        match (h, a) {
            // The zero operator is both; report it as Hermitian.
            (true, _) => Herm::Herm,
            (false, true) => Herm::AntiHerm,
            (false, false) => Herm::Gen,
        }
    }

    pub fn refinements(&self) -> Refinements {
        Refinements {
            herm: self.herm(),
            unitary: each_algebra!(self, |x| x.is_unitary()),
            projector: each_algebra!(self, |x| x.is_projector()),
        }
    }
}

/// Hermiticity of any exact operator, decided by comparing it with its adjoint.
pub fn herm_of<A: OperatorAlgebra>(op: &A) -> Herm {
    if op.is_hermitian() {
        // The zero operator is both Hermitian and anti-Hermitian; report Hermitian.
        Herm::Herm
    } else if op.is_anti_hermitian() {
        Herm::AntiHerm
    } else {
        Herm::Gen
    }
}

/// Replace the conservative Hermiticity and parity of `typed` by what the normal form
/// `nf` of the same expression proves (the overlapping-support clause of `T-Mul`).
pub fn refine_by_normal_form(interner: &mut TypeInterner, typed: &Typed, nf: &LocalOp) -> Typed {
    refine_herm_grade(interner, typed, nf.herm(), nf.grade())
}

/// [`refine_by_normal_form`] for a normal form kept outside [`LocalOp`] (for example
/// one with symbolic couplings): `grade` is `None` for a parity-mixed operator.
pub fn refine_herm_grade(
    interner: &mut TypeInterner,
    typed: &Typed,
    herm: Herm,
    grade: Option<Grade>,
) -> Typed {
    let Some(id) = typed.ty.as_op() else {
        return typed.clone();
    };
    let mut op = interner.get_op(id).clone();
    op.herm = herm;
    op.reps.parity = crate::reps::ParitySet::from_opt_grade(grade);
    Typed::new(Ty::op(interner.intern_op(op)), typed.err.clone())
}

/// `T-Comm` by normal form: `Some(true)` if `[a, b]` (or `{a, b}` for `anti`) is exactly
/// zero, `Some(false)` if it is exactly nonzero, `None` if the operands are in
/// different algebras.
pub fn commutator_vanishes(a: &LocalOp, b: &LocalOp, anti: bool) -> Option<bool> {
    let bracket = if anti {
        a.anticommutator(b)
    } else {
        a.commutator(b)
    };
    bracket.map(|x| x.is_zero())
}

/// `T-Ham` by normal form: a Hamiltonian term must be Hermitian (`E0301`) and of even
/// fermion parity (`E0305`).
pub fn check_hermitian_normal_form(name: &str, nf: &LocalOp, span: Span) -> Result<(), Diagnostic> {
    let herm = nf.herm();
    if herm != Herm::Herm {
        let residue = nf.sub(&nf.adjoint()).map_or(0, |d| d.n_terms());
        return Err(Diagnostic::error(
            DiagCode::E0301,
            format!(
                "`{name}` is not Hermitian: its {} normal form is {herm}",
                nf.kind()
            ),
        )
        .with_primary_label(span, "differs from its adjoint")
        .with_reasoning(
            "T-Ham",
            Some(span),
            format!("`{name} − {name}†` has {residue} nonzero normal-ordered terms"),
        )
        .with_help("add the Hermitian conjugate of each term (`+ h.c.`)"));
    }
    let (what, label) = if let Some(n) = nf.zn_charged() {
        (
            format!("a ℤ_{n}-charged term"),
            format!("nonzero ℤ_{n} charge"),
        )
    } else if nf.grade() != Some(Grade::Even) {
        (
            "a fermion-parity-odd term".to_string(),
            "odd fermion parity".to_string(),
        )
    } else {
        return Ok(());
    };
    Err(
        Diagnostic::error(DiagCode::E0305, format!("`{name}` contains {what}"))
            .with_primary_label(span, label),
    )
}

/// `claim U : unitary` / `claim P : projector` / `claim S : anti-Hermitian` against the
/// normal form (`E0301`; `E0302` for a generator that is not anti-Hermitian).
pub fn check_refinement(
    name: &str,
    nf: &LocalOp,
    claimed: &str,
    span: Span,
) -> Result<(), Diagnostic> {
    let have = nf.refinements();
    let (ok, code) = match claimed {
        "Hermitian" | "hermitian" => (have.herm == Herm::Herm, DiagCode::E0301),
        "anti-Hermitian" | "antihermitian" | "anti-hermitian" => {
            (have.herm == Herm::AntiHerm || nf.is_zero(), DiagCode::E0302)
        }
        "unitary" => (have.unitary, DiagCode::E0301),
        "projector" => (have.projector, DiagCode::E0301),
        _ => (false, DiagCode::E0101),
    };
    if ok {
        return Ok(());
    }
    Err(Diagnostic::error(
        code,
        format!("`{name}` is claimed to be {claimed}, but its normal form is not"),
    )
    .with_primary_label(span, format!("not {claimed}")))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use weyl_canonical::{MajoranaWord, PauliAxis};
    use weyl_topo::{FinGroup, QuditOp};

    use super::*;
    use crate::rules::synth_fermion_gen;
    use crate::ty::{AlgId, CellOffset, RegionClassId};

    fn half() -> CRational {
        CRational::ratio(1, 2)
    }

    #[test]
    fn car_hermiticity_and_commutators_are_decided_on_overlapping_support() {
        let c = |m| LocalOp::Fermi(FermiPoly::annihilate(m));
        let cd = |m| LocalOp::Fermi(FermiPoly::create(m));
        let n = |m| LocalOp::Fermi(FermiPoly::number(m));

        // n = c†c is Hermitian although neither factor is: the bicharacter cannot see it.
        assert_eq!(cd(0).mul(&c(0)).unwrap().herm(), Herm::Herm);
        assert_eq!(c(0).herm(), Herm::Gen);
        // Hopping needs its conjugate.
        let hop = cd(0).mul(&c(1)).unwrap();
        assert_eq!(hop.herm(), Herm::Gen);
        let h = hop.add(&hop.adjoint()).unwrap();
        assert!(check_hermitian_normal_form("H", &h, Span::dummy()).is_ok());
        let err = check_hermitian_normal_form("H", &hop, Span::dummy()).unwrap_err();
        assert_eq!(err.code, DiagCode::E0301);
        // A single c + c† is Hermitian but parity-odd: not a Hamiltonian.
        let odd = c(0).add(&cd(0)).unwrap();
        assert_eq!(odd.herm(), Herm::Herm);
        assert_eq!(
            check_hermitian_normal_form("H", &odd, Span::dummy())
                .unwrap_err()
                .code,
            DiagCode::E0305
        );

        // [n_0, c†_0] = c†_0 ≠ 0 on the same site, zero on different sites; odd
        // operators at a distance anticommute.
        assert_eq!(commutator_vanishes(&n(0), &cd(0), false), Some(false));
        assert_eq!(commutator_vanishes(&n(0), &cd(1), false), Some(true));
        assert_eq!(commutator_vanishes(&c(0), &cd(1), true), Some(true));
        assert_eq!(commutator_vanishes(&c(0), &cd(0), true), Some(false));
        // The Hubbard interaction commutes with the hopping-free number operators.
        let u = n(0).mul(&n(1)).unwrap();
        assert_eq!(commutator_vanishes(&u, &n(0), false), Some(true));
        // Hopping within the interacting pair is blocked by Pauli exclusion on both
        // sides, hopping out of it is not.
        assert_eq!(commutator_vanishes(&u, &h, false), Some(true));
        let out = cd(2).mul(&c(1)).unwrap();
        let out = out.add(&out.adjoint()).unwrap();
        assert_eq!(commutator_vanishes(&u, &out, false), Some(false));

        // Refinements: n is a projector; exp(iπ n) = 1 − 2n is unitary and Hermitian.
        assert!(n(0).refinements().projector);
        let parity = LocalOp::Fermi(
            FermiPoly::identity().sub(&FermiPoly::number(0).scale(&CRational::from_i64(2))),
        );
        let r = parity.refinements();
        assert!(r.unitary && r.herm == Herm::Herm && !r.projector);
        assert!(check_refinement("P", &n(0), "projector", Span::dummy()).is_ok());
        assert!(check_refinement("P", &hop, "unitary", Span::dummy()).is_err());
        let s = hop.sub(&hop.adjoint()).unwrap();
        assert!(check_refinement("S", &s, "anti-Hermitian", Span::dummy()).is_ok());
        assert_eq!(
            check_refinement("S", &h, "anti-Hermitian", Span::dummy())
                .unwrap_err()
                .code,
            DiagCode::E0302
        );
    }

    #[test]
    fn the_normal_form_refines_the_conservative_operator_type() {
        let mut interner = TypeInterner::new();
        let typed = synth_fermion_gen(
            &mut interner,
            AlgId(0),
            CellOffset::new(0, 0),
            "i",
            RegionClassId(0),
        );
        // The generator type says "general, odd"; the normal form of c†c says more.
        let n = LocalOp::Fermi(FermiPoly::number(0));
        let refined = refine_by_normal_form(&mut interner, &typed, &n);
        let Some(id) = refined.ty.as_op() else {
            unreachable!()
        };
        let op = interner.get_op(id);
        assert_eq!(op.herm, Herm::Herm);
        assert_eq!(op.reps.parity, crate::reps::ParitySet::Even);
    }

    #[test]
    fn bosons_majoranas_spins_and_group_qudits_share_the_interface() {
        // Bosons: x = (a + a†)/√2 up to scale is Hermitian; [a, a†] ≠ 0.
        let (a, ad) = (
            LocalOp::Bose(BosePoly::annihilate(0)),
            LocalOp::Bose(BosePoly::create(0)),
        );
        assert_eq!(a.add(&ad).unwrap().herm(), Herm::Herm);
        assert_eq!(a.sub(&ad).unwrap().herm(), Herm::AntiHerm);
        assert_eq!(commutator_vanishes(&a, &ad, false), Some(false));
        assert_eq!(a.grade(), Some(Grade::Even));
        assert_eq!(
            AlgebraKind::of_space(SpaceKind::Boson(4)),
            Some(AlgebraKind::Ccr)
        );

        // Majorana: iγ₀γ₁ is Hermitian, γ₀γ₁ anti-Hermitian; a single γ is unitary.
        let g = |i| MajoranaPoly::monomial(MajoranaWord::single(i), CRational::one());
        let bilinear = LocalOp::Majorana(g(0).mul(&g(1)));
        assert_eq!(bilinear.herm(), Herm::AntiHerm);
        let i_bilinear = bilinear.scale(&LocalScalar::Gauss(CRational::i())).unwrap();
        assert_eq!(i_bilinear.herm(), Herm::Herm);
        assert!(LocalOp::Majorana(g(3)).refinements().unitary);
        assert_eq!(LocalOp::Majorana(g(3)).grade(), Some(Grade::Odd));
        assert!(AlgebraKind::Majorana.has_pure_phase_exchange());
        assert!(!AlgebraKind::Car.has_pure_phase_exchange());

        // Spins: (1 + Z)/2 is a projector.
        let z = PauliPoly::pauli(0, PauliAxis::Z);
        let up = LocalOp::Pauli(PauliPoly::identity().add(&z).scale(&half()));
        assert!(up.refinements().projector);

        // Qudit<S₃>: the shift L^h is unitary, δ_k a projector, and they do not commute
        // up to a phase: L^h δ_k = δ_{hk} L^h moves the label.
        let s3 = Arc::new(FinGroup::symmetric(3));
        let n = s3.exponent();
        let wrap = |op| LocalOp::Qudit(GroupQuditOp::new(s3.clone(), op));
        let shift = wrap(QuditOp::left(&s3, n, 0, 1));
        let delta = wrap(QuditOp::delta(n, 0, 2));
        assert!(shift.refinements().unitary);
        assert!(delta.refinements().projector);
        assert_eq!(commutator_vanishes(&shift, &delta, false), Some(false));
        assert_eq!(
            commutator_vanishes(&shift, &wrap(QuditOp::delta(n, 1, 2)), false),
            Some(true)
        );
        assert_eq!(shift.kind().to_string(), "Qudit<S_3>");
        // A scalar of a subfield is embedded; one outside ℚ(ζ_n) is refused, not a panic.
        let scalar = |c| LocalScalar::Cyclotomic(c);
        assert!(
            shift
                .scale(&scalar(weyl_num::Cyclotomic::from_i64(1, 2)))
                .is_some()
        );
        assert!(
            shift
                .scale(&scalar(weyl_num::Cyclotomic::root(5, 1)))
                .is_none()
        );
        assert!(!shift.kind().has_pure_phase_exchange());
        // Operators of different algebras do not multiply without a tensor product.
        assert!(shift.mul(&a).is_none());
        assert_eq!(commutator_vanishes(&shift, &a, false), None);
    }

    #[test]
    fn spin_s_and_parafermions_are_decided_by_normal_form() {
        use weyl_canonical::SpinComponent as C;
        // Spin 1: the Heisenberg bond and the single-ion anisotropy are Hamiltonians;
        // S⁺ alone is not Hermitian, and Sᶻ does not commute with Sˣ on the same site.
        let s = |i, c| LocalOp::Spin(SpinPoly::spin(i, 2, c));
        let bond = [C::X, C::Y, C::Z]
            .into_iter()
            .map(|c| s(0, c).mul(&s(1, c)).unwrap())
            .reduce(|a, b| a.add(&b).unwrap())
            .unwrap();
        assert!(check_hermitian_normal_form("H", &bond, Span::dummy()).is_ok());
        let d = s(0, C::Z).mul(&s(0, C::Z)).unwrap();
        assert!(check_hermitian_normal_form("D", &d, Span::dummy()).is_ok());
        assert_eq!(s(0, C::Plus).herm(), Herm::Gen);
        assert_eq!(
            commutator_vanishes(&s(0, C::Z), &s(0, C::X), false),
            Some(false)
        );
        assert_eq!(
            commutator_vanishes(&s(0, C::Z), &s(1, C::X), false),
            Some(true)
        );
        assert_eq!(bond.kind(), AlgebraKind::Spin(Some(2)));
        assert_eq!(bond.kind().to_string(), "Spin<1>");
        assert_eq!(
            AlgebraKind::of_space(SpaceKind::Spin(3)),
            Some(AlgebraKind::Spin(Some(3)))
        );
        assert!(!AlgebraKind::Spin(Some(2)).has_pure_phase_exchange());
        // One site cannot carry two spins: spin 1 and spin 3/2 on site 0 do not combine.
        let s32 = LocalOp::Spin(SpinPoly::spin(0, 3, C::Z));
        assert_eq!(s(0, C::Z).mul(&s32), None);
        assert_eq!(commutator_vanishes(&s(0, C::Z), &s32, false), None);
        assert!(s(1, C::Z).mul(&s32).is_some());
        // A scalar, or an operator on sites of different spins, shows no single S.
        assert_eq!(
            s(1, C::Z).mul(&s32).unwrap().kind(),
            AlgebraKind::Spin(None)
        );
        assert_eq!(
            s(0, C::Z).sub(&s(0, C::Z)).unwrap().kind(),
            AlgebraKind::Spin(None)
        );

        // ℤ₃ parafermions: the clock bond χ₀† χ₁ + h.c. is a neutral Hamiltonian;
        // χ + χ† is Hermitian but charged.
        let chi = |j| LocalOp::Parafermion(ParafermionPoly::generator(3, j));
        let hop = chi(0).adjoint().mul(&chi(1)).unwrap();
        let h = hop.add(&hop.adjoint()).unwrap();
        assert!(check_hermitian_normal_form("H", &h, Span::dummy()).is_ok());
        let charged = chi(0).add(&chi(0).adjoint()).unwrap();
        assert_eq!(charged.herm(), Herm::Herm);
        let err = check_hermitian_normal_form("H", &charged, Span::dummy()).unwrap_err();
        assert_eq!(err.code, DiagCode::E0305);
        assert!(err.message.contains("ℤ_3"));
        // A ℤ₃ charge is not a fermion parity; a ℤ₂ parafermion is a Majorana mode.
        assert_eq!(charged.grade(), Some(Grade::Even));
        assert_eq!(charged.zn_charged(), Some(3));
        let majorana = LocalOp::Parafermion(ParafermionPoly::generator(2, 0));
        assert_eq!(majorana.grade(), Some(Grade::Odd));
        assert_eq!(majorana.zn_charged(), None);
        // A Gaussian scalar lifts into ℚ(ζ₁₂): i(hop − hop†) is Hermitian.
        let ih = hop
            .sub(&hop.adjoint())
            .unwrap()
            .scale(&LocalScalar::Gauss(CRational::i()))
            .unwrap();
        assert_eq!(ih.herm(), Herm::Herm);
        assert!(AlgebraKind::Parafermion(3).has_pure_phase_exchange());
        assert!(
            chi(0)
                .mul(&LocalOp::Parafermion(ParafermionPoly::generator(4, 0)))
                .is_none()
        );
    }
}
