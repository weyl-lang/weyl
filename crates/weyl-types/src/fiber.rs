//! Fibered symmetry actions: spin groups, tensor indices and response tensors.
//!
//! A symmetry element acts separately on each declared *fiber* of the degrees of
//! freedom, plus one global bit:
//!
//! * `spin`: an `O(3)` matrix on the spin fiber. Reversal of all spin components
//!   (`𝒯_s`) is the matrix `−1`.
//! * `space`: an `O(3)` matrix on real space.
//!
//! Each fiber is written in a lattice [`Basis`]: Cartesian, or the hexagonal
//! `(a₁, a₂, c)` of the hexagonal and trigonal point groups, in which every operation is
//! still an integer matrix. Tensor components are always named in Cartesian axes
//! (`x ‖ a₁`, `z ‖ c`); a hexagonal fiber converts them exactly (see
//! [`SpinGroup::forbids`]).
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
    self as pg, Basis, IDENTITY, Mat3, close_under_products, mat_det, mat_mul, mat_neg,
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
    /// The spin and space matrices must be isometries of their fibers' lattice bases
    /// (signed permutations in the Cartesian basis).
    pub fn is_physical(&self, spin: Basis, space: Basis) -> bool {
        spin.is_isometry(&self.spin)
            && space.is_isometry(&self.space)
            && mat_det(&self.spin) == if self.antilinear { -1 } else { 1 }
    }

    /// The action on lattice vectors `n` of a harmonic `cos(n·k)`, `sin(n·k)`: the space
    /// matrix, negated for an antilinear element (which also reverses `k`). Momentum in
    /// reciprocal-lattice coordinates transforms by the inverse transpose of this, which
    /// differs from it in the hexagonal basis; [`LatticeHarmonic::transform`] takes this.
    pub fn harmonic_action(&self) -> Mat3 {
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
    /// An operation of one lattice basis is combined with a point group of another
    /// (a fourfold axis with a hexagonal group, say).
    MixedBasis(String),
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
            Self::MixedBasis(text) => write!(
                f,
                "`{text}` is not an operation of the lattice the other generators act on (a hexagonal or trigonal group admits no fourfold axis, and a Cartesian one no threefold or sixfold axis about z)"
            ),
        }
    }
}

impl std::error::Error for SpinGroupError {}

/// A finite spin group: all elements, identity first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpinGroup {
    pub name: SmolStr,
    /// The lattice basis of the spin fiber's matrices.
    pub spin_basis: Basis,
    /// The lattice basis of the space fiber's matrices (and of momenta).
    pub space_basis: Basis,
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

/// The Cartesian operation `m` in the hexagonal basis `(a₁, a₂, c)` with `x ∥ a₁`, if it
/// maps the hexagonal lattice to itself: `B⁻¹ m B` for `B = (a₁ a₂ c)`, `a₂ = (−½, √3/2, 0)`.
/// That needs `m` to keep x, y and z axes apart (`diag(p, t, u)`); then `a₁ ↦ p a₁` and
/// `a₂ ↦ ((t − p)/2) a₁ + t a₂`. `C₂x` becomes `C2_100_HEX`; `m_xy` and `C₄z` have none.
fn to_hexagonal(m: &Mat3) -> Option<Mat3> {
    let diagonal = (0..3).all(|i| (0..3).all(|j| i == j || m[i][j] == 0));
    let (p, t, u) = (m[0][0], m[1][1], m[2][2]);
    (diagonal && (t - p) % 2 == 0).then_some([[p, (t - p) / 2, 0], [0, t, 0], [0, 0, u]])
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
    /// The group generated by `generators`, whose spin and space matrices are written in
    /// `spin_basis` and `space_basis`.
    pub fn from_generators(
        name: impl Into<SmolStr>,
        spin_basis: Basis,
        space_basis: Basis,
        generators: &[SpinGroupElem],
    ) -> Result<Self, SpinGroupError> {
        if let Some(bad) = generators
            .iter()
            .find(|g| !g.is_physical(spin_basis, space_basis))
        {
            let isometries =
                spin_basis.is_isometry(&bad.spin) && space_basis.is_isometry(&bad.space);
            return Err(if isometries {
                SpinGroupError::Unphysical(bad.to_string())
            } else {
                SpinGroupError::MixedBasis(bad.to_string())
            });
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
            spin_basis,
            space_basis,
            elements,
        })
    }

    /// The diagonal embedding of a point group: spin and space locked, optionally with
    /// physical time reversal. This is the symmetry of a model with spin–orbit coupling
    /// (a magnetic point group of type I or II). Both fibers are in the group's basis.
    pub fn locked(name: impl Into<SmolStr>, group: &PointGroup, time_reversal: bool) -> Self {
        let mut gens: Vec<SpinGroupElem> = group
            .mats
            .iter()
            .map(|m| SpinGroupElem::locked(*m))
            .collect();
        if time_reversal {
            gens.push(SpinGroupElem::time_reversal());
        }
        Self::from_generators(name, group.basis, group.basis, &gens)
            .expect("locked elements are physical and finite")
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
    /// group, standing for all its elements; naming a hexagonal or trigonal group puts
    /// the space fiber in the hexagonal basis (`x ∥ a₁`), into which every Cartesian
    /// operation that preserves the hexagonal lattice is converted (`C₂x`, `m_y`, `mmm`;
    /// not `m_xy`, `C₄z`). `𝒯_s` reverses spin and `𝒯_r` marks the
    /// element antilinear; they must appear together. `spin rotations about z` stands
    /// for the continuous group, represented by its fourfold subgroup, which has the
    /// same invariants on tensors with at most one spin index.
    pub fn parse(name: impl Into<SmolStr>, text: &str) -> Result<Self, SpinGroupError> {
        let mut generators = Vec::new();
        let mut slots = Vec::new();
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
            slots.push((body, spin_text, space_text));
        }
        // A hexagonal or trigonal group in any space slot puts every space operation in
        // its basis; a token that names an operation is that operation, not a group.
        // Each group is built once (closing it computes its character table) and kept
        // for the generator pass.
        let mut groups: std::collections::BTreeMap<&str, PointGroup> = Default::default();
        for token in slots
            .iter()
            .flat_map(|(_, _, space_text)| space_text.split_whitespace())
        {
            if !groups.contains_key(token)
                && named_operation(&normalize(token)).is_none()
                && let Some(group) = PointGroup::named(token)
            {
                groups.insert(token, group);
            }
        }
        let space_basis = groups
            .values()
            .map(|group| group.basis)
            .max()
            .unwrap_or(Basis::Cartesian);
        let in_basis = |token: &str, m: &Mat3| match space_basis {
            Basis::Hexagonal => {
                to_hexagonal(m).ok_or_else(|| SpinGroupError::MixedBasis(token.to_string()))
            }
            Basis::Cartesian => Ok(*m),
        };
        for (body, spin_text, space_text) in slots {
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
                    let m = in_basis(token, &m)?;
                    spaces = spaces.iter().map(|s| mat_mul(s, &m)).collect();
                } else if let Some(group) = groups.get(token) {
                    let mats = if group.basis == space_basis {
                        group.mats.clone()
                    } else {
                        group
                            .mats
                            .iter()
                            .map(|m| in_basis(token, m))
                            .collect::<Result<Vec<_>, _>>()?
                    };
                    spaces = spaces
                        .iter()
                        .flat_map(|s| mats.iter().map(move |m| mat_mul(s, m)))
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
        Self::from_generators(name, Basis::Cartesian, space_basis, &generators)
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
            sign != 0 && f.transform(&g.harmonic_action()) == f.scale(&Rational::from_i64(sign))
        })
    }

    /// Whether every element fixes the Cartesian axis `axis` (0, 1, 2 for x, y, z) of a
    /// `slot` index: then the component along it is mapped to itself, a decision the
    /// group average over whole tensors cannot make. An antilinear element also
    /// conjugates the coefficients of whatever carries the component, so it fixes nothing
    /// here unless `time_reversal_fixed` says time reversal fixes that carrier: then the
    /// element acts as its unitary part `g Θ⁻¹`.
    pub fn fixes_axis(&self, slot: Slot, axis: u8, time_reversal_fixed: bool) -> bool {
        let basis = match slot {
            Slot::Spin => self.spin_basis,
            Slot::Polar | Slot::Axial => self.space_basis,
        };
        // The axis in lattice coordinates, up to scale: ŷ ∝ a₁ + 2a₂ in the hexagonal basis.
        let v: [i64; 3] = match (basis, axis) {
            (Basis::Hexagonal, 1) => [1, 2, 0],
            (_, 0) => [1, 0, 0],
            (_, 1) => [0, 1, 0],
            _ => [0, 0, 1],
        };
        self.elements.iter().all(|g| {
            // On an operator time reversal fixes, `g` acts as its unitary part `g Θ⁻¹`.
            let g = match (g.antilinear, time_reversal_fixed) {
                (false, _) => *g,
                (true, true) => g.compose(&SpinGroupElem::time_reversal()),
                (true, false) => return false,
            };
            let m = slot.matrix(&g);
            (0..3).all(|r| (0..3).map(|c| i64::from(m[r][c]) * v[c]).sum::<i64>() == v[r])
        })
    }

    /// `T-Select`: whether symmetry forces the combination `Σ c_I T_I` of components of
    /// `quantity` to vanish. Each component is `(indices, coefficient)`, one Cartesian
    /// index (0, 1, 2 for x, y, z) per slot, response slots before field slots.
    ///
    /// The group acts on lattice components, `T_cart = H^{⊗} T_lat` with `H` the basis
    /// vectors of each slot's fiber. For the hexagonal basis `H` has the entry `√3/2`
    /// (`ŷ · a₂`), so the functional splits as `f + √3 f′` with `f`, `f′` rational, by
    /// the parity of the number of `y` indices; the invariant tensors have a rational
    /// basis, so the combination vanishes on them exactly when both parts do.
    pub fn forbids(&self, quantity: &Quantity, combination: &[(Vec<u8>, Rational)]) -> bool {
        let rank = quantity.rank();
        let slots: Vec<Slot> = quantity.slots().collect();
        let bases: Vec<Basis> = slots
            .iter()
            .map(|slot| match slot {
                Slot::Spin => self.spin_basis,
                Slot::Polar | Slot::Axial => self.space_basis,
            })
            .collect();
        let mut parts: [Functional; 2] = Default::default();
        for (index, c) in combination {
            assert_eq!(index.len(), rank, "one index per tensor slot");
            if c.is_zero() {
                continue;
            }
            let mut terms: Vec<(Vec<u8>, Rational, bool)> = vec![(Vec::new(), c.clone(), false)];
            for (&axis, &basis) in index.iter().zip(&bases) {
                let column = cartesian_axis(basis, axis);
                terms = terms
                    .into_iter()
                    .flat_map(|(lattice, c, root)| {
                        column.iter().map(move |(j, h, sqrt3)| {
                            let mut lattice = lattice.clone();
                            lattice.push(*j);
                            let mut c = &c * h;
                            if root && *sqrt3 {
                                c = &c * &Rational::from_i64(3);
                            }
                            (lattice, c, root ^ sqrt3)
                        })
                    })
                    .collect();
            }
            for (lattice, c, root) in terms {
                add_to(&mut parts[usize::from(root)], lattice, c);
            }
        }
        parts
            .iter()
            .all(|f| self.annihilates_invariants(quantity, &slots, f))
    }

    /// Whether `Pᵀ f = 0` for the group average `P = (1/|G|) Σ_g ρ(g)` on lattice
    /// components: `(Pᵀ f)_J ∝ Σ_g Σ_I f_I ρ(g)_{I, J}`, expanded sparsely over the
    /// nonzero entries of each slot's matrix.
    fn annihilates_invariants(&self, quantity: &Quantity, slots: &[Slot], f: &Functional) -> bool {
        let split = quantity.transposition();
        let mut accum = Functional::new();
        for g in self
            .elements
            .iter()
            .filter(|g| !g.antilinear || quantity.constrained_by_antilinear())
        {
            let sign = Rational::from_i64(i64::from(quantity.scalar_sign(g)));
            let mats: Vec<Mat3> = slots.iter().map(|slot| slot.matrix(g)).collect();
            for (index, c) in f {
                let mut unrotated = index.clone();
                if g.antilinear
                    && let Some(cut) = split
                {
                    unrotated.rotate_right(cut);
                }
                let mut images: Vec<(Vec<u8>, Rational)> = vec![(Vec::new(), &sign * c)];
                for (m, &row) in mats.iter().zip(&unrotated) {
                    images = images
                        .into_iter()
                        .flat_map(|(cols, c)| {
                            (0..3u8).filter_map(move |col| {
                                let v = m[row as usize][col as usize];
                                (v != 0).then(|| {
                                    let mut cols = cols.clone();
                                    cols.push(col);
                                    (cols, &c * &Rational::from_i64(i64::from(v)))
                                })
                            })
                        })
                        .collect();
                }
                for (cols, c) in images {
                    add_to(&mut accum, cols, c);
                }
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

/// A linear functional on tensor components, by component index.
type Functional = std::collections::BTreeMap<Vec<u8>, Rational>;

fn add_to(f: &mut Functional, index: Vec<u8>, c: Rational) {
    f.entry(index).and_modify(|v| *v = &*v + &c).or_insert(c);
}

/// Row `axis` of the basis matrix `H` (`T_cart = H T_lat`): the lattice components a
/// Cartesian component draws on, each as `(lattice index, coefficient, times √3)`.
fn cartesian_axis(basis: Basis, axis: u8) -> Vec<(u8, Rational, bool)> {
    let half = || Rational::new_i64(1, 2).expect("nonzero denominator");
    match (basis, axis) {
        (Basis::Cartesian, _) | (Basis::Hexagonal, 2) => vec![(axis, Rational::from_i64(1), false)],
        // x̂ · a₁ = 1, x̂ · a₂ = −½.
        (Basis::Hexagonal, 0) => vec![(0, Rational::from_i64(1), false), (1, -half(), false)],
        // ŷ · a₂ = √3/2.
        (Basis::Hexagonal, _) => vec![(1, half(), true)],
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
        assert_eq!(effective_tr.harmonic_action(), mat_neg(&IDENTITY));
        // Its square is linear and trivial; physical time reversal is broken.
        assert_eq!(effective_tr.compose(&effective_tr), SpinGroupElem::IDENTITY);
        assert!(g.has_antilinear() && !g.has_time_reversal());
        assert!(
            g.elements
                .iter()
                .all(|e| e.is_physical(Basis::Cartesian, Basis::Cartesian))
        );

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

    /// Hexagonal groups act on lattice components; claims are still written in
    /// Cartesian `x, y, z` and converted exactly, `√3` included.
    #[test]
    fn hexagonal_groups_decide_cartesian_components() {
        let sigma = Quantity::conductivity();
        let hall = vec![(vec![X, Y], q(1)), (vec![Y, X], q(-1))];
        let shear = vec![(vec![X, Y], q(1)), (vec![Y, X], q(1))];
        let anisotropy = vec![(vec![X, X], q(1)), (vec![Y, Y], q(-1))];
        // A threefold axis makes the basal plane isotropic and leaves the Hall part.
        let c3 = SpinGroup::locked("3", &PointGroup::named("3").unwrap(), false);
        assert_eq!(c3.space_basis, Basis::Hexagonal);
        assert!(c3.forbids(&sigma, &anisotropy));
        assert!(c3.forbids(&sigma, &shear));
        assert!(!c3.forbids(&sigma, &hall));
        assert!(!c3.forbids(&sigma, &one(&[X, Y])));
        assert!(c3.forbids(&sigma, &one(&[X, Z])));
        assert_eq!(c3.independent_components(&sigma), 3);
        // D6h with time reversal: σ_xx = σ_yy and σ_zz only.
        let d6h = SpinGroup::locked("6/mmm1′", &PointGroup::named("6/mmm").unwrap(), true);
        assert!(d6h.forbids(&sigma, &anisotropy));
        assert!(d6h.forbids(&sigma, &hall));
        assert!(!d6h.forbids(&sigma, &one(&[Y, Y])));
        assert_eq!(d6h.independent_components(&sigma), 2);
        // The second-order response of D3h: β_yyy = −β_yxx ≠ 0 and β_xxx = 0, with the
        // twofold axes along the Cartesian x of −6m2's C₂ ⟂ a₁ (here y ⟂ x = a₁).
        let d3h = SpinGroup::locked("-6m2", &PointGroup::named("-6m2").unwrap(), false);
        let rank3 = Quantity::Expectation(TensorTy::new([Slot::Polar; 3]));
        assert!(d3h.forbids(&rank3, &one(&[X, X, X])));
        assert!(!d3h.forbids(&rank3, &one(&[Y, Y, Y])));
        assert!(d3h.forbids(&rank3, &[(vec![Y, Y, Y], q(1)), (vec![Y, X, X], q(1))]));
        assert_eq!(d3h.independent_components(&rank3), 1);
        // A spin group in the hexagonal basis: a hexagonal space group with spin flips.
        let g = SpinGroup::parse("G", "[E ‖ 6/mmm], [𝒯_s ‖ 𝒯_r]").unwrap();
        assert_eq!((g.order(), g.space_basis), (48, Basis::Hexagonal));
        // A fourfold axis cannot join a hexagonal group.
        assert!(matches!(
            SpinGroup::parse("bad", "[E ‖ 6/mmm], [E ‖ C₄z]"),
            Err(SpinGroupError::MixedBasis(_))
        ));
        // Nor a Cartesian operation that is no hexagonal isometry: `m_xy` swaps x and y,
        // which the hexagonal lattice does not allow (as a matrix in (a₁, a₂, c) it would
        // be the mirror swapping a₁ and a₂, another plane). Nor a tetragonal group.
        for bad in [
            "[E ‖ 6/mmm], [E ‖ m_xy]",
            "[E ‖ m_xy 6/mmm]",
            "[E ‖ 6/mmm], [E ‖ 4/mmm]",
        ] {
            assert!(
                matches!(
                    SpinGroup::parse("bad", bad),
                    Err(SpinGroupError::MixedBasis(_))
                ),
                "{bad}"
            );
        }
        // Cartesian operations that preserve the lattice are converted, so redundant
        // generators change nothing: C₂x is C2_100_HEX, mmm the orthohexagonal subgroup.
        let g = SpinGroup::parse("G", "[E ‖ 6/mmm], [𝒯_s ‖ 𝒯_r m_z], [E ‖ 𝒫 C₂z]").unwrap();
        assert_eq!(g.space_basis, Basis::Hexagonal);
        let plain = SpinGroup::parse("G", "[E ‖ 6/mmm]").unwrap();
        for redundant in [
            "[E ‖ 6/mmm], [E ‖ C₂x]",
            "[E ‖ C₂x 6/mmm]",
            "[E ‖ 6/mmm], [E ‖ mmm]",
        ] {
            let g = SpinGroup::parse("G", redundant).unwrap();
            assert_eq!(
                (g.order(), g.space_basis),
                (plain.order(), Basis::Hexagonal),
                "{redundant}"
            );
        }
        assert!(
            SpinGroup::parse("G", "[E ‖ 6/mmm]")
                .unwrap()
                .contains(&SpinGroupElem::new(IDENTITY, pg::C2_100_HEX, false))
        );
        // A token naming an operation is that operation, and a spin slot names no
        // space group: neither moves the space fiber into the hexagonal basis.
        for cartesian in ["[E ‖ C3]", "[C3 ‖ C₂z]"] {
            let g = SpinGroup::parse("G", cartesian).unwrap();
            assert_eq!(g.space_basis, Basis::Cartesian, "{cartesian}");
        }
    }
}
