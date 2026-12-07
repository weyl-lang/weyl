//! Fibered symmetry actions: spin groups, tensor indices and response tensors.
//!
//! A symmetry element acts separately on each declared *fiber* of the degrees of
//! freedom, plus one global bit:
//!
//! * `spin`: an `O(3)` matrix on the spin fiber. Reversal of all spin components
//!   (`𝒯_s`) is the matrix `−1`.
//! * `space`: an `O(3)` matrix on real space.
//! * `antilinear`: whether the element conjugates c-numbers. There is exactly one such
//!   bit per element. Momentum is not an independent slot: `k ↦ ±space·k`, with the
//!   minus sign for antilinear elements, because `e^{ik·r}` is conjugated.
//!
//! "Time reversal" is therefore three things (antilinearity, spin reversal, momentum
//! reversal) that an ordinary magnetic group locks together and a spin group does not:
//! `[𝒯_s C₂⊥ ‖ 𝒯_r]` is the single element (`spin = −C₂⊥`, `space = 1`, antilinear).
//! Writing `𝒯_s` and `𝒯_r` as two antiunitary operators would conjugate twice and make
//! their product linear; the representation here cannot express that mistake.
//!
//! Quantities carry a [`TensorTy`]: which fiber each index lives in. The polar/axial
//! vector kinds and the single `𝒯` parity of [`StrictIndices`] are the pull-back of
//! this along the diagonal embedding in which spin and space rotate together
//! ([`SpinGroup::locked`], [`TensorTy::from_strict`]).
//!
//! Selection rules are computed, not tabulated: the invariant subspace of a tensor is
//! the image of the group average, in exact integer arithmetic. A linear-response
//! tensor is a different object from an equal-time expectation value: an antilinear
//! element relates `χ_AB` to `χ_BA` (Onsager), which constrains a single tensor only
//! when `A` and `B` are the same kind of observable.

use std::fmt;

use serde::{Deserialize, Serialize};
use smol_str::SmolStr;
use weyl_num::Rational;
use weyl_topo::PointGroup;
use weyl_topo::point_group::{
    self as pg, IDENTITY, Mat3, close_under_products, mat_det, mat_mul, mat_neg,
};

use crate::irrep::LatticeHarmonic;
use crate::ty::{Parity, StrictIndices, VectorKind};

/// One element of a spin group.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpinGroupElem {
    /// Action on the spin fiber (spin components transform by this matrix as written).
    pub spin: Mat3,
    /// Action on real space.
    pub space: Mat3,
    /// Whether the element is antilinear.
    pub antilinear: bool,
}

impl SpinGroupElem {
    pub const IDENTITY: Self = Self {
        spin: IDENTITY,
        space: IDENTITY,
        antilinear: false,
    };

    pub fn new(spin: Mat3, space: Mat3, antilinear: bool) -> Self {
        Self {
            spin,
            space,
            antilinear,
        }
    }

    /// The element with spin and space locked together, as with spin–orbit coupling: a
    /// spatial operation `r` rotates spin as an axial vector, `det(r)·r`.
    pub fn locked(space: Mat3) -> Self {
        let det = mat_det(&space);
        Self::new(space.map(|row| row.map(|x| x * det)), space, false)
    }

    /// Physical time reversal `[𝒯_s ‖ 𝒯_r]`.
    pub fn time_reversal() -> Self {
        Self::new(mat_neg(&IDENTITY), IDENTITY, true)
    }

    pub fn compose(&self, rhs: &Self) -> Self {
        Self::new(
            mat_mul(&self.spin, &rhs.spin),
            mat_mul(&self.space, &rhs.space),
            self.antilinear ^ rhs.antilinear,
        )
    }

    /// A linear operation rotates spin properly; an antilinear one reverses it as well.
    /// Both spin and space matrices must be signed permutation matrices (one `±1` per row
    /// and column).
    pub fn is_physical(&self) -> bool {
        let is_signed_perm = |m: &Mat3| -> bool {
            let mut col_used = [false; 3];
            for row in m {
                let mut found = None;
                for (c, &v) in row.iter().enumerate() {
                    if v == 1 || v == -1 {
                        if found.is_some() || col_used[c] {
                            return false;
                        }
                        found = Some(c);
                        col_used[c] = true;
                    } else if v != 0 {
                        return false;
                    }
                }
                if found.is_none() {
                    return false;
                }
            }
            true
        };
        is_signed_perm(&self.spin)
            && is_signed_perm(&self.space)
            && mat_det(&self.spin) == if self.antilinear { -1 } else { 1 }
    }

    /// The matrix by which momentum transforms.
    pub fn momentum(&self) -> Mat3 {
        if self.antilinear {
            mat_neg(&self.space)
        } else {
            self.space
        }
    }
}

impl fmt::Display for SpinGroupElem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let show = |m: &Mat3| {
            m.iter()
                .map(|row| format!("{row:?}"))
                .collect::<Vec<_>>()
                .join("")
        };
        write!(
            f,
            "[{} ‖ {}]{}",
            show(&self.spin),
            show(&self.space),
            if self.antilinear { " antilinear" } else { "" }
        )
    }
}

/// Why a spin-group declaration was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpinGroupError {
    /// A generator is not of the form `[spin ‖ space]`.
    Syntax(String),
    UnknownOperation {
        slot: &'static str,
        token: String,
    },
    /// `𝒯_s` and `𝒯_r` must come together: an element has one antilinear bit.
    Unphysical(String),
    /// The generators do not close into a finite group of the supported kind.
    NotClosed,
}

impl fmt::Display for SpinGroupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax(text) => {
                write!(f, "`{text}` is not a spin-group generator `[spin ‖ space]`")
            }
            Self::UnknownOperation { slot, token } => {
                write!(f, "`{token}` is not a known operation in the {slot} slot")
            }
            Self::Unphysical(text) => write!(
                f,
                "`{text}` reverses spin without complex conjugation (or the converse); an element has a single antilinear bit, so `𝒯_s` and `𝒯_r` must appear together"
            ),
            Self::NotClosed => write!(f, "the generators do not close into a finite group"),
        }
    }
}

impl std::error::Error for SpinGroupError {}

/// A finite spin group: all elements, identity first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpinGroup {
    pub name: SmolStr,
    pub elements: Vec<SpinGroupElem>,
}

fn normalize(token: &str) -> String {
    token
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '_' && *c != '{' && *c != '}')
        .map(|c| match c {
            '₀'..='₉' => char::from(b'0' + (c as u32 - '₀' as u32) as u8),
            '𝒯' => 'T',
            '𝒫' => 'P',
            '⊥' => 'p',
            other => other,
        })
        .collect()
}

/// A proper rotation or mirror named in either slot.
fn named_operation(token: &str) -> Option<Mat3> {
    Some(match token {
        "E" | "1" => IDENTITY,
        "C2z" | "2z" => pg::C2Z,
        "C2x" | "2x" | "C2p" => pg::C2X,
        "C2y" | "2y" => pg::C2Y,
        "C4z" | "4z" => pg::C4Z,
        "C2xy" => pg::C2XY,
        "C3" | "C3111" => pg::C3_111,
        "mx" => pg::MX,
        "my" => pg::MY,
        "mz" => pg::MZ,
        "mxy" => pg::MXY,
        "P" | "I" | "-1" => pg::INVERSION,
        _ => return None,
    })
}

impl SpinGroup {
    /// The group generated by `generators`.
    pub fn from_generators(
        name: impl Into<SmolStr>,
        generators: &[SpinGroupElem],
    ) -> Result<Self, SpinGroupError> {
        if let Some(bad) = generators.iter().find(|g| !g.is_physical()) {
            return Err(SpinGroupError::Unphysical(bad.to_string()));
        }
        let elements = close_under_products(
            SpinGroupElem::IDENTITY,
            generators,
            SpinGroupElem::compose,
            4608,
        )
        .ok_or(SpinGroupError::NotClosed)?;
        Ok(Self {
            name: name.into(),
            elements,
        })
    }

    /// The diagonal embedding of a point group: spin and space locked, optionally with
    /// physical time reversal. This is the symmetry of a model with spin–orbit coupling
    /// (a magnetic point group of type I or II).
    pub fn locked(name: impl Into<SmolStr>, group: &PointGroup, time_reversal: bool) -> Self {
        let mut gens: Vec<SpinGroupElem> = group
            .mats
            .iter()
            .map(|m| SpinGroupElem::locked(*m))
            .collect();
        if time_reversal {
            gens.push(SpinGroupElem::time_reversal());
        }
        Self::from_generators(name, &gens).expect("locked elements are physical and finite")
    }

    /// Parse generators written in the surface syntax:
    ///
    /// ```text
    /// [E ‖ mmm], [C₂⊥ ‖ C₄z], [𝒯_s C₂⊥ ‖ 𝒯_r], spin rotations about z
    /// ```
    ///
    /// A slot is a product of named operations (`E`, `C₂z`, `C₂x`, `C₂y`, `C₄z`,
    /// `m_x`, `m_y`, `m_z`, `m_xy`, `𝒫`); `C₂⊥` is a twofold spin rotation about an axis
    /// perpendicular to the collinear axis `z`. The space slot may instead name a point
    /// group, standing for all its elements. `𝒯_s` reverses spin and `𝒯_r` marks the
    /// element antilinear; they must appear together. `spin rotations about z` stands
    /// for the continuous group, represented by its fourfold subgroup, which has the
    /// same invariants on tensors with at most one spin index.
    pub fn parse(name: impl Into<SmolStr>, text: &str) -> Result<Self, SpinGroupError> {
        let mut generators = Vec::new();
        let mut rest = text;
        while let Some(open) = rest.find('[') {
            let Some(len) = rest[open..].find(']') else {
                return Err(SpinGroupError::Syntax(rest[open..].trim().to_string()));
            };
            let body = &rest[open + 1..open + len];
            rest = &rest[open + len + 1..];
            let Some((spin_text, space_text)) =
                body.split_once('‖').or_else(|| body.split_once("||"))
            else {
                return Err(SpinGroupError::Syntax(format!("[{body}]")));
            };

            let mut spin = IDENTITY;
            let mut spin_reversed = false;
            for token in spin_text.split_whitespace() {
                let key = normalize(token);
                if key == "Ts" {
                    spin = mat_neg(&spin);
                    spin_reversed = !spin_reversed;
                } else {
                    let m = named_operation(&key)
                        .filter(|m| mat_det(m) == 1)
                        .ok_or_else(|| SpinGroupError::UnknownOperation {
                            slot: "spin",
                            token: token.to_string(),
                        })?;
                    spin = mat_mul(&spin, &m);
                }
            }

            let mut spaces = vec![IDENTITY];
            let mut antilinear = false;
            for token in space_text.split_whitespace() {
                let key = normalize(token);
                if key == "Tr" {
                    antilinear = !antilinear;
                } else if let Some(m) = named_operation(&key) {
                    spaces = spaces.iter().map(|s| mat_mul(s, &m)).collect();
                } else if let Some(group) = PointGroup::named(token) {
                    spaces = spaces
                        .iter()
                        .flat_map(|s| group.mats.iter().map(move |m| mat_mul(s, m)))
                        .collect();
                } else {
                    return Err(SpinGroupError::UnknownOperation {
                        slot: "space",
                        token: token.to_string(),
                    });
                }
            }
            if spin_reversed != antilinear {
                return Err(SpinGroupError::Unphysical(format!("[{body}]")));
            }
            generators.extend(
                spaces
                    .into_iter()
                    .map(|space| SpinGroupElem::new(spin, space, antilinear)),
            );
        }
        if text.to_lowercase().contains("spin rotations about z") {
            generators.push(SpinGroupElem::new(pg::C4Z, IDENTITY, false));
        }
        if generators.is_empty() {
            return Err(SpinGroupError::Syntax(text.trim().to_string()));
        }
        Self::from_generators(name, &generators)
    }

    pub fn order(&self) -> usize {
        self.elements.len()
    }

    pub fn contains(&self, g: &SpinGroupElem) -> bool {
        self.elements.contains(g)
    }

    pub fn has_antilinear(&self) -> bool {
        self.elements.iter().any(|g| g.antilinear)
    }

    /// Whether physical time reversal `[𝒯_s ‖ 𝒯_r]` is a symmetry (a non-magnetic state).
    pub fn has_time_reversal(&self) -> bool {
        self.contains(&SpinGroupElem::time_reversal())
    }

    /// Whether a collinear spin splitting `Δ(k) = E_↑(k) − E_↓(k)` of the form `f` is
    /// compatible with the group: every element maps `(k, σ)` to
    /// `(±space·k, spin_zz·σ)`, so `f(±space·k) = spin_zz·f(k)`.
    pub fn admits_spin_splitting(&self, f: &LatticeHarmonic) -> bool {
        self.admits_diagonal_harmonic(f, true, false)
    }

    /// A diagonal one-particle coefficient in the scalar or longitudinal spin channel.
    /// Antiunitary elements conjugate the coefficient as well as reversing momentum.
    pub fn admits_diagonal_harmonic(
        &self,
        f: &LatticeHarmonic,
        spin_odd: bool,
        imaginary: bool,
    ) -> bool {
        self.elements.iter().all(|g| {
            let spin = if spin_odd { i64::from(g.spin[2][2]) } else { 1 };
            let sign = if imaginary && g.antilinear {
                -spin
            } else {
                spin
            };
            sign != 0 && f.transform(&g.momentum()) == f.scale(&Rational::from_i64(sign))
        })
    }

    /// `T-Select`: whether symmetry forces the combination `Σ c_I T_I` of components of
    /// `quantity` to vanish. Each component is `(indices, coefficient)`, one index
    /// (0, 1, 2 for x, y, z) per slot, response slots before field slots.
    pub fn forbids(&self, quantity: &Quantity, combination: &[(Vec<u8>, Rational)]) -> bool {
        let rank = quantity.rank();
        let split = quantity.transposition();
        let acting: Vec<&SpinGroupElem> = self
            .elements
            .iter()
            .filter(|g| !g.antilinear || quantity.constrained_by_antilinear())
            .collect();
        // Sparse action of Σ_{g ∈ acting} ρ(g)ᵀ on `combination`: avoids allocating 3^rank × 3^rank.
        // Note: `forbids` checks `P^T c = 0`, where `P_{j,i} = (1/|G|) Σ_g ρ(g)_{i,j}`, so
        // `(P^T c)_j = (1/|G|) Σ_g Σ_k c_k ρ(g)_{I_k, j}`.
        let mut accum: std::collections::BTreeMap<Vec<u8>, Rational> =
            std::collections::BTreeMap::new();
        for (index, c) in combination {
            assert_eq!(index.len(), rank, "one index per tensor slot");
            if c.is_zero() {
                continue;
            }
            for g in &acting {
                let mut sign = quantity.scalar_sign(g);
                // Invert the rotation/matrix action to find the unique `j` with ρ(g)_{index, j} != 0.
                let mut unrotated = index.clone();
                if g.antilinear
                    && let Some(cut) = split
                {
                    unrotated.rotate_right(cut);
                }
                let mut preimage = vec![0u8; rank];
                for (slot, (kind, &row)) in quantity.slots().zip(&unrotated).enumerate() {
                    let m = kind.matrix(g);
                    let col = (0..3)
                        .find(|&col| m[row as usize][col] != 0)
                        .expect("an orthogonal matrix has no zero row");
                    sign *= i32::from(m[row as usize][col]);
                    preimage[slot] = col as u8;
                }
                let delta = if sign > 0 { c.clone() } else { -c.clone() };
                accum
                    .entry(preimage)
                    .and_modify(|v| *v = &*v + &delta)
                    .or_insert(delta);
            }
        }
        accum.values().all(Rational::is_zero)
    }

    /// The number of independent components of `quantity` that symmetry allows.
    ///
    /// Uses `rank(P) = Tr(P) = (1/|G|) Σ_{g ∈ G} Tr(ρ(g))` in O(|G| · rank) time and O(1)
    /// memory instead of materializing the `3^rank × 3^rank` projector matrix.
    pub fn independent_components(&self, quantity: &Quantity) -> usize {
        let rank = quantity.rank();
        let split = quantity.transposition();
        let acting: Vec<&SpinGroupElem> = self
            .elements
            .iter()
            .filter(|g| !g.antilinear || quantity.constrained_by_antilinear())
            .collect();
        let slots: Vec<Slot> = quantity.slots().collect();
        let mut total_trace = Rational::zero();
        for g in &acting {
            let mut tr = Rational::from_i64(i64::from(quantity.scalar_sign(g)));
            if g.antilinear
                && let Some(cut) = split
                && rank > 0
            {
                let mut visited = vec![false; rank];
                for start in 0..rank {
                    if visited[start] {
                        continue;
                    }
                    // On a cycle s -> (s + rank - cut) % rank, image[new_s] = M_{s} index[s]
                    // where new_s = (s + rank - cut) % rank. Multiplying the 3×3 matrices along
                    // the cycle and taking the trace gives the exact fixed-point sum.
                    let mut prod = [[1i64, 0, 0], [0, 1, 0], [0, 0, 1]];
                    let mut cur = start;
                    while !visited[cur] {
                        visited[cur] = true;
                        let m = slots[cur].matrix(g);
                        let mut next_prod = [[0i64; 3]; 3];
                        for r in 0..3 {
                            for c in 0..3 {
                                next_prod[r][c] =
                                    (0..3).map(|k| i64::from(m[r][k]) * prod[k][c]).sum();
                            }
                        }
                        prod = next_prod;
                        cur = (cur + rank - cut) % rank;
                    }
                    let cycle_tr = prod[0][0] + prod[1][1] + prod[2][2];
                    tr = &tr * &Rational::from_i64(cycle_tr);
                }
            } else {
                for slot in &slots {
                    let m = slot.matrix(g);
                    let slot_tr = i64::from(m[0][0]) + i64::from(m[1][1]) + i64::from(m[2][2]);
                    tr = &tr * &Rational::from_i64(slot_tr);
                }
            }
            total_trace = &total_trace + &tr;
        }
        let dim = &total_trace / &Rational::from_i64(acting.len() as i64);
        dim.to_f64().round() as usize
    }
}

/// The fiber a tensor index lives in.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Slot {
    /// A spin component; transforms by the spin matrix.
    Spin,
    /// A polar spatial index (position, electric field, velocity).
    Polar,
    /// An axial spatial index (orbital angular momentum, magnetic field).
    Axial,
}

impl Slot {
    fn matrix(self, g: &SpinGroupElem) -> Mat3 {
        match self {
            Self::Spin => g.spin,
            Self::Polar => g.space,
            Self::Axial => {
                let det = mat_det(&g.space);
                g.space.map(|row| row.map(|x| x * det))
            }
        }
    }
}

/// How an observable transforms: one fiber per index, and two scalar signs.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct TensorTy {
    pub slots: Vec<Slot>,
    /// Odd under antilinear elements beyond what its spin indices already account for:
    /// momentum, velocity and currents are; position, density and spin are not.
    pub momentum_odd: bool,
    /// Picks up `det(space)`: a spatial pseudoscalar.
    pub pseudo: bool,
}

impl TensorTy {
    pub fn scalar() -> Self {
        Self::default()
    }

    pub fn new(slots: impl IntoIterator<Item = Slot>) -> Self {
        Self {
            slots: slots.into_iter().collect(),
            ..Self::default()
        }
    }

    /// The spin density or magnetization `⟨S⟩`.
    pub fn spin() -> Self {
        Self::new([Slot::Spin])
    }

    /// A charge current or velocity.
    pub fn current() -> Self {
        Self::new([Slot::Polar]).momentum_odd()
    }

    /// A spin current `{v_i, S^a}/2`, indices `(a, i)`.
    pub fn spin_current() -> Self {
        Self::new([Slot::Spin, Slot::Polar]).momentum_odd()
    }

    pub fn momentum_odd(mut self) -> Self {
        self.momentum_odd = !self.momentum_odd;
        self
    }

    /// The pull-back of the coarse indices of [`StrictIndices`] along the diagonal
    /// embedding: a polar or axial vector is one spatial index, and `𝒯`-odd becomes
    /// odd under antilinear elements. Exact for groups built by [`SpinGroup::locked`],
    /// where spin and space cannot be told apart.
    pub fn from_strict(strict: &StrictIndices) -> Self {
        let (slots, pseudo) = match strict.vector_kind {
            VectorKind::Scalar => (vec![], false),
            VectorKind::Polar => (vec![Slot::Polar], false),
            VectorKind::Axial => (vec![Slot::Axial], false),
            VectorKind::PseudoScalar => (vec![], true),
        };
        Self {
            slots,
            momentum_odd: strict.t_parity == Some(Parity::Odd),
            pseudo,
        }
    }

    fn scalar_sign(&self, g: &SpinGroupElem) -> i32 {
        let mut sign = 1;
        if self.momentum_odd && g.antilinear {
            sign = -sign;
        }
        if self.pseudo {
            sign *= i32::from(mat_det(&g.space));
        }
        sign
    }
}

/// What kind of object a tensor is; this decides how antilinear elements constrain it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Quantity {
    /// An expectation value `⟨A⟩` in a state invariant under the group.
    Expectation(TensorTy),
    /// A linear-response coefficient `χ_AB`: the response of `A` to the field that
    /// couples to `B` (for a conductivity, both are currents).
    Response {
        response: TensorTy,
        field: TensorTy,
        /// Onsager transposition acts within this tensor only for the same observable.
        same_observable: bool,
    },
}

impl Quantity {
    /// The charge conductivity `σ_ij`.
    pub fn conductivity() -> Self {
        Self::Response {
            same_observable: true,
            response: TensorTy::current(),
            field: TensorTy::current(),
        }
    }

    /// The spin conductivity `σ^a_ij`, indices `(a, i, j)`.
    pub fn spin_conductivity() -> Self {
        Self::Response {
            same_observable: false,
            response: TensorTy::spin_current(),
            field: TensorTy::current(),
        }
    }

    pub fn rank(&self) -> usize {
        self.slots().count()
    }

    fn slots(&self) -> Box<dyn Iterator<Item = Slot> + '_> {
        match self {
            Self::Expectation(t) => Box::new(t.slots.iter().copied()),
            Self::Response {
                response, field, ..
            } => Box::new(response.slots.iter().chain(&field.slots).copied()),
        }
    }

    fn scalar_sign(&self, g: &SpinGroupElem) -> i32 {
        match self {
            Self::Expectation(t) => t.scalar_sign(g),
            Self::Response {
                response, field, ..
            } => response.scalar_sign(g) * field.scalar_sign(g),
        }
    }

    /// An antilinear element maps `χ_AB` to `χ_BA`. That is a constraint on one tensor
    /// only if `A` and `B` are the same kind of observable; otherwise it relates two
    /// different response functions and says nothing about either alone.
    fn constrained_by_antilinear(&self) -> bool {
        match self {
            Self::Expectation(_) => true,
            Self::Response {
                same_observable, ..
            } => *same_observable,
        }
    }

    /// Where the response block ends, when antilinear elements exchange the blocks.
    fn transposition(&self) -> Option<usize> {
        match self {
            Self::Response {
                response,
                same_observable: true,
                ..
            } => Some(response.slots.len()),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use weyl_topo::point_group::{C2X, C4Z, MX};

    use super::*;
    use crate::rules::{SymmetrySpec, synth_select_expectation};

    const X: u8 = 0;
    const Y: u8 = 1;
    const Z: u8 = 2;

    fn q(n: i64) -> Rational {
        Rational::from_i64(n)
    }

    fn one(index: &[u8]) -> Vec<(Vec<u8>, Rational)> {
        vec![(index.to_vec(), q(1))]
    }

    fn altermagnet() -> SpinGroup {
        SpinGroup::parse(
            "𝒢",
            "[E ‖ mmm], [C₂⊥ ‖ C₄z], [𝒯_s C₂⊥ ‖ 𝒯_r], spin rotations about z",
        )
        .unwrap()
    }

    #[test]
    fn spin_group_elements_have_one_antilinear_bit() {
        let g = altermagnet();
        // [𝒯_s C₂⊥ ‖ 𝒯_r]: spin −C₂ₓ, space 1, antilinear.
        let effective_tr = SpinGroupElem::new(mat_neg(&C2X), IDENTITY, true);
        assert!(g.contains(&effective_tr));
        assert!(g.contains(&SpinGroupElem::new(C2X, C4Z, false)));
        // It keeps σ_z and reverses k: (k, σ) ↦ (−k, σ).
        assert_eq!(effective_tr.spin[2][2], 1);
        assert_eq!(effective_tr.momentum(), mat_neg(&IDENTITY));
        // Its square is linear and trivial; physical time reversal is broken.
        assert_eq!(effective_tr.compose(&effective_tr), SpinGroupElem::IDENTITY);
        assert!(g.has_antilinear() && !g.has_time_reversal());
        assert!(g.elements.iter().all(SpinGroupElem::is_physical));

        // 𝒯_s without 𝒯_r would reverse spin linearly; it is rejected, not composed.
        for bad in ["[𝒯_s ‖ E]", "[E ‖ 𝒯_r]", "[𝒯_s C₂⊥ ‖ C₄z]"] {
            assert!(
                matches!(
                    SpinGroup::parse("bad", bad),
                    Err(SpinGroupError::Unphysical(_))
                ),
                "{bad}"
            );
        }
        assert!(matches!(
            SpinGroup::parse("bad", "[E ‖ C₇]"),
            Err(SpinGroupError::UnknownOperation { slot: "space", .. })
        ));
        assert!(matches!(
            SpinGroup::parse("bad", "inversion"),
            Err(SpinGroupError::Syntax(_))
        ));
    }

    /// Every claim about the d-wave altermagnet that is decided by the type checker.
    #[test]
    fn d_wave_altermagnet_selection_rules() {
        let g = altermagnet();
        let lattice = Arc::new(PointGroup::named("4/mmm").unwrap());
        let cos = |n| LatticeHarmonic::cos(n, q(1));
        let d_wave = cos([1, 0, 0]).sub(&cos([0, 1, 0]));
        let s_wave = cos([1, 0, 0]).add(&cos([0, 1, 0]));

        // `claim Δ : B₁g of 4/mmm` and `Δ(k) = 0 on k_x = ±k_y`.
        assert_eq!(
            d_wave.irrep_content(&lattice).unwrap().to_string(),
            "B1g of 4/mmm"
        );
        assert!(d_wave.odd_under(&pg::MXY));
        // The spin group admits a d-wave spin splitting and no uniform (ferromagnetic) one.
        assert!(g.admits_spin_splitting(&d_wave));
        assert!(!g.admits_spin_splitting(&s_wave));
        assert!(!g.admits_spin_splitting(&cos([0, 0, 0])));

        // `claim Mᶻ = 0`: odd under [C₂⊥ ‖ C₄z].
        let magnetization = Quantity::Expectation(TensorTy::spin());
        assert!(g.forbids(&magnetization, &one(&[Z])));
        assert_eq!(g.independent_components(&magnetization), 0);

        // `claim σ_[xy] = 0` (Onsager, through the antilinear element), `σ_(xy) = 0`
        // (mirror m_x), hence `σ_xy = 0`; σ_xx is allowed and equals σ_yy.
        let sigma = Quantity::conductivity();
        let antisym = vec![(vec![X, Y], q(1)), (vec![Y, X], q(-1))];
        let sym = vec![(vec![X, Y], q(1)), (vec![Y, X], q(1))];
        assert!(g.forbids(&sigma, &antisym));
        assert!(g.forbids(&sigma, &sym));
        assert!(g.forbids(&sigma, &one(&[X, Y])));
        assert!(!g.forbids(&sigma, &one(&[X, X])));
        assert!(g.forbids(&sigma, &[(vec![X, X], q(1)), (vec![Y, Y], q(-1))]));
        assert_eq!(g.independent_components(&sigma), 2);

        // `claim σˢ_xx − σˢ_yy : allowed`: the hallmark of the d-wave altermagnet, while
        // the isotropic part σˢ_xx + σˢ_yy and the spin Hall part are forbidden.
        let spin_sigma = Quantity::spin_conductivity();
        let diff = vec![(vec![Z, X, X], q(1)), (vec![Z, Y, Y], q(-1))];
        let total = vec![(vec![Z, X, X], q(1)), (vec![Z, Y, Y], q(1))];
        assert!(!g.forbids(&spin_sigma, &diff));
        assert!(g.forbids(&spin_sigma, &total));
        assert!(g.forbids(&spin_sigma, &one(&[Z, X, Y])));
        assert!(g.forbids(&spin_sigma, &one(&[X, X, X])));
    }

    #[test]
    fn onsager_needs_the_antilinear_element_and_equal_observables() {
        // Without [𝒯_s C₂⊥ ‖ 𝒯_r], and with only a fourfold axis in space, a Hall
        // response is allowed; adding the element forbids it.
        let linear = SpinGroup::parse("G", "[E ‖ C₄z]").unwrap();
        let hall = vec![(vec![X, Y], q(1)), (vec![Y, X], q(-1))];
        assert!(!linear.forbids(&Quantity::conductivity(), &hall));
        let with_tr = SpinGroup::parse("G", "[E ‖ C₄z], [𝒯_s C₂⊥ ‖ 𝒯_r]").unwrap();
        assert!(with_tr.forbids(&Quantity::conductivity(), &hall));
        // The spin Hall conductivity is not constrained by Onsager (a spin current and
        // a charge current are different observables); it survives time reversal.
        let nonmagnetic = SpinGroup::locked("4/mmm1′", &PointGroup::named("4/mmm").unwrap(), true);
        assert!(nonmagnetic.has_time_reversal());
        let spin_hall = vec![(vec![Z, X, Y], q(1)), (vec![Z, Y, X], q(-1))];
        assert!(!nonmagnetic.forbids(&Quantity::spin_conductivity(), &spin_hall));
        assert!(nonmagnetic.forbids(&Quantity::conductivity(), &hall));
        // A non-magnetic metal has no spin-polarized current: σˢ_xx − σˢ_yy vanishes.
        let diff = vec![(vec![Z, X, X], q(1)), (vec![Z, Y, Y], q(-1))];
        assert!(nonmagnetic.forbids(&Quantity::spin_conductivity(), &diff));
    }

    /// With spin and space locked, the fibered rules reduce to the coarse rules of
    /// `StrictIndices`: the old indices are the pull-back along the diagonal embedding.
    #[test]
    fn locked_groups_reproduce_the_strict_index_rules() {
        let cases = [
            ("m-3m", true, true),
            ("m-3m", false, true),
            ("432", true, false),
            ("432", false, false),
        ];
        for (symbol, time_reversal, inversion) in cases {
            let group =
                SpinGroup::locked(symbol, &PointGroup::named(symbol).unwrap(), time_reversal);
            let legacy = SymmetrySpec {
                name: symbol.into(),
                has_inversion: inversion,
                has_time_reversal: time_reversal,
                generators: vec![],
            };
            for kind in [
                VectorKind::Scalar,
                VectorKind::Polar,
                VectorKind::Axial,
                VectorKind::PseudoScalar,
            ] {
                for t in [Parity::Even, Parity::Odd] {
                    let strict = StrictIndices::default()
                        .with_vector_kind(kind)
                        .with_parities(Some(t), None);
                    let tensor = TensorTy::from_strict(&strict);
                    let rank = tensor.slots.len();
                    let fibered = group.independent_components(&Quantity::Expectation(tensor)) == 0;
                    let coarse = synth_select_expectation(&strict, true, true, &legacy);
                    // The coarse rule only knows 𝒫 and 𝒯; the cubic rotations add that
                    // any vector vanishes, which the fibered rule also sees.
                    let expected = coarse || rank == 1;
                    assert_eq!(
                        fibered, expected,
                        "{symbol} {kind:?} {t:?} tr={time_reversal}"
                    );
                }
            }
        }
        // In a locked group a spin index and an axial spatial index are the same thing.
        let d4h = SpinGroup::locked("4/mmm", &PointGroup::named("4/mmm").unwrap(), false);
        for z in [X, Y, Z] {
            assert_eq!(
                d4h.forbids(&Quantity::Expectation(TensorTy::spin()), &one(&[z])),
                d4h.forbids(
                    &Quantity::Expectation(TensorTy::new([Slot::Axial])),
                    &one(&[z])
                ),
            );
        }
        // A polar vector along z is allowed in the polar group 4mm and forbidden by m_z.
        let c4v = SpinGroup::locked("4mm", &PointGroup::named("4mm").unwrap(), true);
        let polar = Quantity::Expectation(TensorTy::new([Slot::Polar]));
        assert!(!c4v.forbids(&polar, &one(&[Z])));
        assert!(c4v.forbids(&polar, &one(&[X])));
        assert!(c4v.contains(&SpinGroupElem::locked(MX)));
    }
}
