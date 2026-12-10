//! Crystallographic point groups as groups of integer matrices, with character tables
//! and Mulliken labels.
//!
//! Every crystallographic point group is covered, each in the basis of its lattice
//! ([`Basis`]): the subgroups of the cubic group `m-3m` act on Cartesian coordinates by
//! signed permutation matrices, and the hexagonal and trigonal groups (subgroups of
//! `6/mmm`) act on the hexagonal lattice coordinates `(a₁, a₂, c)`, `|a₁| = |a₂|`,
//! `∠(a₁, a₂) = 120°`, where they are integer matrices as well. Every operation on
//! vectors, tensors and lattice harmonics is therefore exact integer arithmetic; traces
//! and determinants, and with them the characters, do not depend on the basis.
//!
//! The irreducible characters come from [`CharacterTable`] (Burnside–Dixon, verified in
//! `Q(ζ_n)`); only the names are conventional, and they are derived from the characters
//! on distinguished elements rather than tabulated.

use std::collections::BTreeSet;

use weyl_num::{Cyclotomic, Rational};

use crate::character::CharacterTable;
use crate::group::FinGroup;

/// A `3 × 3` integer matrix, `m[row][col]`.
pub type Mat3 = [[i8; 3]; 3];

pub const IDENTITY: Mat3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
/// Spatial inversion `−1`.
pub const INVERSION: Mat3 = [[-1, 0, 0], [0, -1, 0], [0, 0, -1]];
/// Fourfold rotation about `z`: `(x, y, z) ↦ (−y, x, z)`.
pub const C4Z: Mat3 = [[0, -1, 0], [1, 0, 0], [0, 0, 1]];
pub const C2Z: Mat3 = [[-1, 0, 0], [0, -1, 0], [0, 0, 1]];
pub const C2X: Mat3 = [[1, 0, 0], [0, -1, 0], [0, 0, -1]];
pub const C2Y: Mat3 = [[-1, 0, 0], [0, 1, 0], [0, 0, -1]];
/// Mirror `x ↦ −x`.
pub const MX: Mat3 = [[-1, 0, 0], [0, 1, 0], [0, 0, 1]];
/// Mirror `y ↦ −y`.
pub const MY: Mat3 = [[1, 0, 0], [0, -1, 0], [0, 0, 1]];
/// Mirror `z ↦ −z`.
pub const MZ: Mat3 = [[1, 0, 0], [0, 1, 0], [0, 0, -1]];
/// Diagonal mirror exchanging `x` and `y`.
pub const MXY: Mat3 = [[0, 1, 0], [1, 0, 0], [0, 0, 1]];
/// Twofold rotation about the diagonal `[110]`.
pub const C2XY: Mat3 = [[0, 1, 0], [1, 0, 0], [0, 0, -1]];
/// Threefold rotation about `[111]`: `(x, y, z) ↦ (z, x, y)`.
pub const C3_111: Mat3 = [[0, 0, 1], [1, 0, 0], [0, 1, 0]];

/// Sixfold rotation about `c` in hexagonal coordinates: `a₁ ↦ a₁ + a₂`, `a₂ ↦ −a₁`.
pub const C6Z_HEX: Mat3 = [[1, -1, 0], [1, 0, 0], [0, 0, 1]];
/// Threefold rotation about `c` in hexagonal coordinates: `a₁ ↦ a₂`, `a₂ ↦ −a₁ − a₂`.
pub const C3Z_HEX: Mat3 = [[0, -1, 0], [1, -1, 0], [0, 0, 1]];
/// Twofold rotation about `a₁` (the `[100]` direction): `a₂ ↦ −a₁ − a₂`, `c ↦ −c`.
pub const C2_100_HEX: Mat3 = [[1, -1, 0], [0, -1, 0], [0, 0, -1]];
/// Twofold rotation about `a₁ − a₂` (the `[1-10]` direction): `a₁ ↦ −a₂`, `a₂ ↦ −a₁`.
pub const C2_1M10_HEX: Mat3 = [[0, -1, 0], [-1, 0, 0], [0, 0, -1]];
/// Mirror with normal along `a₁`, `−C2_100_HEX`.
pub const M_100_HEX: Mat3 = [[-1, 1, 0], [0, 1, 0], [0, 0, 1]];
/// Mirror with normal along `a₁ − a₂`, exchanging `a₁` and `a₂`.
pub const M_1M10_HEX: Mat3 = [[0, 1, 0], [1, 0, 0], [0, 0, 1]];
/// Mirror containing `a₁` and `c` (normal along `[120]`): `a₂ ↦ −a₁ − a₂`.
pub const M_120_HEX: Mat3 = [[1, -1, 0], [0, -1, 0], [0, 0, 1]];

/// The lattice basis in which a point group's matrices are written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Basis {
    /// Cartesian (cubic, tetragonal, orthorhombic, monoclinic, triclinic) coordinates.
    Cartesian,
    /// Hexagonal coordinates `(a₁, a₂, c)` with `∠(a₁, a₂) = 120°` and `c ⟂ a₁, a₂`.
    Hexagonal,
}

impl Basis {
    /// The Gram matrix `G_ij = e_i · e_j` up to scale, with `|c|² = c2` (in units of
    /// `|a|²/2` for the hexagonal basis). An isometry preserves `G` for every `c2`.
    pub fn metric(self, c2: i64) -> [[i64; 3]; 3] {
        match self {
            Self::Cartesian => [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            Self::Hexagonal => [[2, -1, 0], [-1, 2, 0], [0, 0, c2]],
        }
    }

    /// Whether `m` is an isometry of the lattice metric (for the hexagonal basis, of
    /// every `c/a`). In the Cartesian basis these are the signed permutations.
    pub fn is_isometry(self, m: &Mat3) -> bool {
        [1, 3].into_iter().all(|c2| {
            let g = self.metric(c2);
            (0..3).all(|i| {
                (0..3).all(|j| {
                    let mut v = 0i64;
                    for (k, gk) in g.iter().enumerate() {
                        for (l, gkl) in gk.iter().enumerate() {
                            v += i64::from(m[k][i]) * gkl * i64::from(m[l][j]);
                        }
                    }
                    v == g[i][j]
                })
            })
        })
    }

    /// The symbol `named` and diagnostics use for the basis.
    pub fn name(self) -> &'static str {
        match self {
            Self::Cartesian => "Cartesian",
            Self::Hexagonal => "hexagonal",
        }
    }
}

pub fn mat_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0i8; 3]; 3];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, slot) in row.iter_mut().enumerate() {
            *slot = (0..3).map(|k| a[r][k] * b[k][c]).sum();
        }
    }
    out
}

pub fn mat_neg(a: &Mat3) -> Mat3 {
    a.map(|row| row.map(|x| -x))
}

pub fn mat_det(a: &Mat3) -> i8 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

pub fn mat_trace(a: &Mat3) -> i8 {
    a[0][0] + a[1][1] + a[2][2]
}

pub fn mat_apply(a: &Mat3, v: [i32; 3]) -> [i32; 3] {
    let mut out = [0i32; 3];
    for (r, slot) in out.iter_mut().enumerate() {
        *slot = (0..3).map(|k| i32::from(a[r][k]) * v[k]).sum();
    }
    out
}

/// The closure of a set of matrices under multiplication, identity first and the rest
/// in lexicographic order. `None` if the closure exceeds `limit` elements (the
/// generators do not generate a finite group of signed permutations).
pub fn close_under_products<T: Clone + Ord>(
    identity: T,
    generators: &[T],
    mul: impl Fn(&T, &T) -> T,
    limit: usize,
) -> Option<Vec<T>> {
    let mut elements: BTreeSet<T> = BTreeSet::new();
    elements.insert(identity.clone());
    let mut frontier = vec![identity.clone()];
    while let Some(x) = frontier.pop() {
        for g in generators {
            let y = mul(g, &x);
            if elements.insert(y.clone()) {
                if elements.len() > limit {
                    return None;
                }
                frontier.push(y);
            }
        }
    }
    elements.remove(&identity);
    let mut out = vec![identity];
    out.extend(elements);
    Some(out)
}

/// The multiplication table of a closed list of elements (element `0` the identity).
pub fn cayley_table<T: Ord>(elements: &[T], mul: impl Fn(&T, &T) -> T) -> Vec<Vec<u32>> {
    let index = |x: &T| {
        elements
            .iter()
            .position(|e| e == x)
            .expect("closed under products") as u32
    };
    elements
        .iter()
        .map(|a| elements.iter().map(|b| index(&mul(a, b))).collect())
        .collect()
}

/// A point group realized by integer matrices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PointGroup {
    pub name: String,
    /// The lattice basis the matrices act on.
    pub basis: Basis,
    /// The abstract group; element `g` is the matrix `mats[g]`.
    pub group: FinGroup,
    pub mats: Vec<Mat3>,
    pub table: CharacterTable,
    /// Mulliken label of each irreducible character of `table`.
    pub labels: Vec<String>,
}

impl PointGroup {
    /// The group generated by `generators`, isometries of the `basis` lattice metric.
    pub fn from_generators(
        name: impl Into<String>,
        basis: Basis,
        generators: &[Mat3],
    ) -> Result<Self, String> {
        let name = name.into();
        if generators.iter().any(|m| !basis.is_isometry(m)) {
            return Err(format!(
                "point group `{name}` generators must be isometries of the {} lattice basis",
                basis.name()
            ));
        }
        let mats = close_under_products(IDENTITY, generators, mat_mul, 48)
            .ok_or_else(|| format!("the generators of `{name}` do not close into a point group"))?;
        let group = FinGroup::from_table(name.clone(), &cayley_table(&mats, mat_mul))
            .ok_or_else(|| format!("the matrices of `{name}` do not form a group"))?;
        let table = CharacterTable::compute(&group, group.exponent())?;
        table.verify(&group)?;
        let labels = mulliken_labels(&group, &mats, &table);
        Ok(Self {
            name,
            basis,
            group,
            mats,
            table,
            labels,
        })
    }

    /// A point group by its Hermann–Mauguin or Schoenflies symbol in the standard
    /// setting (principal axis `z`): `4/mmm` = `D4h`, `mmm` = `D2h`, `4mm` = `C4v`,
    /// `m-3m` = `Oh`, `6/mmm` = `D6h`, `-3m` = `-3m1` = `D3d`, …. Hexagonal and trigonal
    /// groups are in the hexagonal basis; where the setting matters the full symbol
    /// selects it (`321` / `312`, `3m1` / `31m`, `-3m1` / `-31m`, `-6m2` / `-62m`), and the
    /// short or Schoenflies symbol means the first.
    pub fn named(symbol: &str) -> Option<Self> {
        let key: String = symbol
            .chars()
            .filter(|c| !c.is_whitespace() && *c != '_')
            .map(|c| match c {
                '₀'..='₉' => char::from(b'0' + (c as u32 - '₀' as u32) as u8),
                '̄' | '−' => '-',
                other => other,
            })
            .collect();
        let s4 = mat_neg(&C4Z);
        let (canonical, gens): (&str, Vec<Mat3>) = match key.as_str() {
            "1" | "C1" => ("1", vec![]),
            "-1" | "Ci" => ("-1", vec![INVERSION]),
            "2" | "C2" => ("2", vec![C2Z]),
            "m" | "Cs" => ("m", vec![MZ]),
            "2/m" | "C2h" => ("2/m", vec![C2Z, INVERSION]),
            "222" | "D2" => ("222", vec![C2Z, C2X]),
            "mm2" | "C2v" => ("mm2", vec![MX, MY]),
            "mmm" | "D2h" => ("mmm", vec![MX, MY, MZ]),
            "4" | "C4" => ("4", vec![C4Z]),
            "-4" | "S4" => ("-4", vec![s4]),
            "4/m" | "C4h" => ("4/m", vec![C4Z, INVERSION]),
            "422" | "D4" => ("422", vec![C4Z, C2X]),
            "4mm" | "C4v" => ("4mm", vec![C4Z, MX]),
            "-42m" | "D2d" => ("-42m", vec![s4, C2X]),
            "4/mmm" | "D4h" => ("4/mmm", vec![C4Z, C2X, INVERSION]),
            "23" | "T" => ("23", vec![C2Z, C3_111]),
            "m-3" | "Th" => ("m-3", vec![C2Z, C3_111, INVERSION]),
            "432" | "O" => ("432", vec![C4Z, C3_111]),
            "-43m" | "Td" => ("-43m", vec![s4, C3_111]),
            "m-3m" | "Oh" => ("m-3m", vec![C4Z, C3_111, INVERSION]),
            _ => return Self::named_hexagonal(&key),
        };
        Self::from_generators(canonical, Basis::Cartesian, &gens).ok()
    }

    /// The hexagonal and trigonal groups, in hexagonal coordinates.
    fn named_hexagonal(key: &str) -> Option<Self> {
        let (c6, c3, i) = (C6Z_HEX, C3Z_HEX, INVERSION);
        let (c2a, c2b, ma, mb) = (C2_100_HEX, C2_1M10_HEX, M_100_HEX, M_1M10_HEX);
        let (canonical, gens): (&str, Vec<Mat3>) = match key {
            "3" | "C3" => ("3", vec![c3]),
            "-3" | "C3i" | "S6" => ("-3", vec![c3, i]),
            "32" | "321" | "D3" => ("321", vec![c3, c2a]),
            "312" => ("312", vec![c3, c2b]),
            "3m" | "3m1" | "C3v" => ("3m1", vec![c3, ma]),
            "31m" => ("31m", vec![c3, mb]),
            "-3m" | "-3m1" | "D3d" => ("-3m1", vec![c3, c2a, i]),
            "-31m" => ("-31m", vec![c3, c2b, i]),
            "6" | "C6" => ("6", vec![c6]),
            "-6" | "C3h" => ("-6", vec![c3, MZ]),
            "6/m" | "C6h" => ("6/m", vec![c6, i]),
            "622" | "D6" => ("622", vec![c6, c2a]),
            "6mm" | "C6v" => ("6mm", vec![c6, ma]),
            "-6m2" | "D3h" => ("-6m2", vec![c3, MZ, ma]),
            "-62m" => ("-62m", vec![c3, MZ, mb]),
            "6/mmm" | "D6h" => ("6/mmm", vec![c6, c2a, i]),
            _ => return None,
        };
        Self::from_generators(canonical, Basis::Hexagonal, &gens).ok()
    }

    pub fn order(&self) -> u32 {
        self.group.order
    }

    /// The element whose matrix is `m`.
    pub fn element(&self, m: &Mat3) -> Option<u32> {
        self.mats.iter().position(|x| x == m).map(|i| i as u32)
    }

    pub fn contains(&self, m: &Mat3) -> bool {
        self.element(m).is_some()
    }

    /// The irreducible character named `label` (`B1g`, `B₁g`, `A1`, `Eu`, …).
    pub fn irrep(&self, label: &str) -> Option<usize> {
        let key = normalize_label(label);
        self.labels.iter().position(|l| normalize_label(l) == key)
    }

    /// The character of the vector representation on every element: polar vectors
    /// transform by the matrix, axial vectors by `det · matrix`.
    pub fn vector_character(&self, axial: bool) -> Vec<Cyclotomic> {
        self.mats
            .iter()
            .map(|m| {
                let chi = i64::from(mat_trace(m)) * if axial { i64::from(mat_det(m)) } else { 1 };
                Cyclotomic::from_i64(self.table.n, chi)
            })
            .collect()
    }

    /// Irrep multiplicities of the polar or axial vector representation.
    pub fn vector_rep(&self, axial: bool) -> Vec<u32> {
        self.table
            .decompose(&self.vector_character(axial))
            .expect("a matrix representation has a character")
    }

    /// Multiplicity vector of a single irrep.
    pub fn irrep_rep(&self, irrep: usize) -> Vec<u32> {
        let mut out = vec![0; self.table.n_irreps()];
        out[irrep] = 1;
        out
    }

    /// A readable form of a multiplicity vector, e.g. `A2u ⊕ Eu`.
    pub fn format_rep(&self, multiplicities: &[u32]) -> String {
        let mut present: Vec<(&String, u32)> = multiplicities
            .iter()
            .zip(&self.labels)
            .filter(|(m, _)| **m > 0)
            .map(|(m, l)| (l, *m))
            .collect();
        present.sort();
        let parts: Vec<String> = present
            .into_iter()
            .map(|(l, m)| if m == 1 { l.clone() } else { format!("{m}{l}") })
            .collect();
        if parts.is_empty() {
            "0".into()
        } else {
            parts.join(" ⊕ ")
        }
    }

    /// The value of irreducible character `irrep` on the element with matrix `m`, when
    /// it is rational.
    pub fn character_at(&self, irrep: usize, m: &Mat3) -> Option<Rational> {
        self.table.value(irrep, self.element(m)?).as_rational()
    }
}

fn normalize_label(label: &str) -> String {
    label
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '_')
        .map(|c| match c {
            '₀'..='₉' => char::from(b'0' + (c as u32 - '₀' as u32) as u8),
            '′' => '\'',
            '″' => '"',
            other => other,
        })
        .collect()
}

/// Mulliken labels derived from the characters. If the conventions below do not
/// separate all irreps (a non-standard setting), the labels fall back to `Γ1, Γ2, …`.
fn mulliken_labels(group: &FinGroup, mats: &[Mat3], table: &CharacterTable) -> Vec<String> {
    let find = |m: &Mat3| mats.iter().position(|x| x == m).map(|i| i as u32);
    let sign_of = |v: &Cyclotomic| -> Option<i32> {
        let v = v.as_rational()?;
        Some(if v > Rational::zero() {
            1
        } else if v < Rational::zero() {
            -1
        } else {
            0
        })
    };
    let sign_at = |irrep: usize, g: u32| sign_of(table.value(irrep, g));
    // The sign of `Im χ`: `i (χ̄ − χ) = 2 Im χ` is real; rational for fourfold
    // characters, a multiple of `√3` for three- and sixfold ones. Its sign is read off the
    // embedding `ζ_n ↦ e^{2πi/n}`, decided only when clear of rounding.
    let imag_sign = |irrep: usize, g: u32| -> Option<i32> {
        let v = table.value(irrep, g);
        let n = num_integer::Integer::lcm(&v.order(), &4);
        let v = v.embed(n)?;
        let twice_im = &(&v.conj() - &v) * &Cyclotomic::root(n, i64::from(n / 4));
        if let Some(sign) = sign_of(&twice_im) {
            return Some(sign);
        }
        let x: f64 = twice_im
            .coeffs()
            .iter()
            .enumerate()
            .map(|(k, c)| c.to_f64() * (std::f64::consts::TAU * k as f64 / f64::from(n)).cos())
            .sum();
        (x.abs() > 1e-9).then_some(if x > 0.0 { 1 } else { -1 })
    };
    let order_of = |g: u32| group.element_order(g);
    let elements = 0..group.order;
    let proper = |g: u32| mat_det(&mats[g as usize]) == 1;
    // An operation about the `c` axis maps `c` to `±c` and the basal plane to itself.
    let about_z = |g: u32| {
        let m = &mats[g as usize];
        m[0][2] == 0 && m[1][2] == 0 && m[2][0] == 0 && m[2][1] == 0
    };
    let flips_z = |g: u32| mats[g as usize][2][2] == -1;
    let cubic = elements.clone().any(|g| order_of(g) == 3 && !about_z(g));
    let inversion = find(&INVERSION);
    let sigma_h = find(&MZ);
    let c2z = find(&C2Z);
    let (c2y, c2x) = (find(&C2Y), find(&C2X));
    // Of a rotation and its inverse, the counterclockwise one: it turns the first basis
    // vector to angle `2π/k` (`x ↦ y`, `a₁ ↦ a₂`, or `a₁ ↦ a₁ + a₂` for k = 6).
    let ccw = |g: u32| {
        let m = &mats[g as usize];
        let turned = if order_of(g) == 6 { 1 } else { 0 };
        about_z(g) && m[0][0] == turned && m[1][0] == 1
    };
    let four = elements.clone().find(|g| order_of(*g) == 4 && proper(*g));
    let s4 = elements
        .clone()
        .filter(|g| order_of(*g) == 4 && !proper(*g))
        .max_by_key(|g| ccw(*g));

    // The principal rotation decides A against B: the proper rotation of highest order
    // (at least 3) about `c`, else the rotoreflection S₄, else C₂ about `c`.
    let rotation = elements
        .clone()
        .filter(|g| proper(*g) && about_z(*g) && order_of(*g) >= 3)
        .max_by_key(|g| (order_of(*g), ccw(*g)));
    let three_axes = !cubic
        && rotation.is_none()
        && s4.is_none()
        && c2z.is_some()
        && c2y.is_some()
        && c2x.is_some();
    let principal = if cubic || three_axes {
        None
    } else {
        rotation.or(s4).or(c2z)
    };
    let sixfold = rotation.is_some_and(|g| order_of(g) == 6);
    // The secondary operation decides subscript 1 against 2: the twofold axis along `x`
    // (= `a₁`), else the vertical mirror containing `x` and `c`, else any perpendicular
    // twofold axis or vertical mirror; in a cubic group the fourfold operation.
    let secondary = if cubic {
        four.or(s4)
    } else if three_axes {
        None
    } else {
        [C2X, C2_100_HEX, MY, M_120_HEX]
            .iter()
            .find_map(&find)
            .or_else(|| {
                elements
                    .clone()
                    .find(|g| order_of(*g) == 2 && proper(*g) && about_z(*g) && flips_z(*g))
            })
            .or_else(|| {
                elements
                    .clone()
                    .find(|g| order_of(*g) == 2 && !proper(*g) && about_z(*g) && !flips_z(*g))
            })
    };
    // Complex pairs are told apart by the phase of the principal rotation (a threefold
    // axis in a cubic group): `¹` where its character has positive imaginary part.
    let phase = principal.or_else(|| elements.clone().find(|g| order_of(*g) == 3 && proper(*g)));

    let mut labels: Vec<String> = Vec::new();
    let mut complex_seen = 0;
    for i in 0..table.n_irreps() {
        let degree = table.degree(i);
        let real = (0..group.order).all(|g| table.value(i, g).as_rational().is_some());
        let mut label = String::new();
        if !real {
            complex_seen += 1;
            let first = match phase.and_then(|g| imag_sign(i, g)) {
                Some(1) => true,
                Some(-1) => false,
                _ => complex_seen % 2 == 1,
            };
            label.push_str(if first { "¹E" } else { "²E" });
        } else {
            match degree {
                1 if three_axes => {
                    let signs = [c2z, c2y, c2x].map(|g| sign_at(i, g.expect("checked")));
                    label.push_str(match signs {
                        [Some(1), Some(1), Some(1)] => "A",
                        [Some(1), _, _] => "B1",
                        [_, Some(1), _] => "B2",
                        _ => "B3",
                    });
                }
                1 => {
                    let b = principal.is_some_and(|p| sign_at(i, p) == Some(-1));
                    label.push(if b { 'B' } else { 'A' });
                }
                2 => label.push('E'),
                3 => label.push('T'),
                d => label.push_str(&format!("Γ{d}")),
            }
        }
        // E₁ against E₂ about a sixfold axis: odd or even under C₂ = C₆³.
        if sixfold && (!real || degree == 2) {
            match c2z.and_then(|g| sign_at(i, g)) {
                Some(-1) => label.push('1'),
                Some(1) => label.push('2'),
                _ => {}
            }
        } else if real
            && (degree == 1 || degree == 3)
            && let Some(sec) = secondary
        {
            match sign_at(i, sec) {
                Some(1) => label.push('1'),
                Some(-1) => label.push('2'),
                _ => {}
            }
        }
        if let Some(inv) = inversion {
            label.push(if sign_at(i, inv) == Some(-1) {
                'u'
            } else {
                'g'
            });
        } else if let Some(h) = sigma_h {
            // σh is central: its character is ±dim, also on a complex pair.
            label.push(if sign_at(i, h) == Some(-1) {
                '″'
            } else {
                '′'
            });
        }
        labels.push(label);
    }
    // Drop subscripts that distinguish nothing (a lone `A1` is `A`).
    let base = |l: &str| {
        l.chars()
            .filter(|c| !matches!(c, '1' | '2'))
            .collect::<String>()
    };
    for i in 0..labels.len() {
        let stripped = base(&labels[i]);
        if !three_axes && labels.iter().filter(|l| base(l) == stripped).count() == 1 {
            labels[i] = stripped;
        }
    }
    let distinct: BTreeSet<&String> = labels.iter().collect();
    if distinct.len() != labels.len() {
        return (1..=labels.len()).map(|i| format!("Γ{i}")).collect();
    }
    labels
}

#[cfg(test)]
mod tests {
    use super::*;

    fn label_set(symbol: &str) -> Vec<String> {
        let mut labels = PointGroup::named(symbol).unwrap().labels;
        labels.sort();
        labels
    }

    #[test]
    fn standard_groups_have_their_orders_and_mulliken_labels() {
        for (symbol, order) in [
            ("1", 1),
            ("-1", 2),
            ("2", 2),
            ("m", 2),
            ("2/m", 4),
            ("222", 4),
            ("mm2", 4),
            ("mmm", 8),
            ("4", 4),
            ("-4", 4),
            ("4/m", 8),
            ("422", 8),
            ("4mm", 8),
            ("-42m", 8),
            ("4/mmm", 16),
            ("23", 12),
            ("m-3", 24),
            ("432", 24),
            ("-43m", 24),
            ("m-3m", 48),
        ] {
            let g = PointGroup::named(symbol).unwrap();
            assert_eq!(g.order(), order, "{symbol}");
            let distinct: BTreeSet<&String> = g.labels.iter().collect();
            assert_eq!(
                distinct.len(),
                g.table.n_irreps(),
                "{symbol}: {:?}",
                g.labels
            );
            assert!(
                g.labels.iter().all(|l| !l.starts_with('Γ')),
                "{symbol}: {:?}",
                g.labels
            );
        }
        assert_eq!(label_set("4mm"), ["A1", "A2", "B1", "B2", "E"]);
        assert_eq!(
            label_set("D4h"),
            [
                "A1g", "A1u", "A2g", "A2u", "B1g", "B1u", "B2g", "B2u", "Eg", "Eu"
            ]
        );
        assert_eq!(
            label_set("mmm"),
            ["Ag", "Au", "B1g", "B1u", "B2g", "B2u", "B3g", "B3u"]
        );
        assert_eq!(label_set("mm2"), ["A1", "A2", "B1", "B2"]);
        assert_eq!(
            label_set("Oh"),
            [
                "A1g", "A1u", "A2g", "A2u", "Eg", "Eu", "T1g", "T1u", "T2g", "T2u"
            ]
        );
        assert_eq!(label_set("Td"), ["A1", "A2", "E", "T1", "T2"]);
        assert_eq!(label_set("m"), ["A′", "A″"]);
    }

    #[test]
    fn vectors_decompose_as_in_the_published_tables() {
        let show = |symbol: &str, axial: bool| {
            let g = PointGroup::named(symbol).unwrap();
            g.format_rep(&g.vector_rep(axial))
        };
        // D4h: (x, y) ~ Eu, z ~ A2u; (Rx, Ry) ~ Eg, Rz ~ A2g.
        assert_eq!(show("4/mmm", false), "A2u ⊕ Eu");
        assert_eq!(show("4/mmm", true), "A2g ⊕ Eg");
        // C4v: z ~ A1, (x, y) ~ E; Rz ~ A2.
        assert_eq!(show("4mm", false), "A1 ⊕ E");
        assert_eq!(show("4mm", true), "A2 ⊕ E");
        // Oh: vectors are T1u, axial vectors T1g. Td: vectors are T2.
        assert_eq!(show("m-3m", false), "T1u");
        assert_eq!(show("m-3m", true), "T1g");
        assert_eq!(show("-43m", false), "T2");
        // D2h: x ~ B3u, y ~ B2u, z ~ B1u.
        assert_eq!(show("mmm", false), "B1u ⊕ B2u ⊕ B3u");
        // C2v: z ~ A1, x ~ B1, y ~ B2.
        assert_eq!(show("mm2", false), "A1 ⊕ B1 ⊕ B2");
    }

    #[test]
    fn hexagonal_and_trigonal_groups_have_their_orders_and_mulliken_labels() {
        for (symbol, order) in [
            ("3", 3),
            ("-3", 6),
            ("321", 6),
            ("312", 6),
            ("3m1", 6),
            ("31m", 6),
            ("-3m1", 12),
            ("-31m", 12),
            ("6", 6),
            ("-6", 6),
            ("6/m", 12),
            ("622", 12),
            ("6mm", 12),
            ("-6m2", 12),
            ("-62m", 12),
            ("6/mmm", 24),
        ] {
            let g = PointGroup::named(symbol).unwrap();
            assert_eq!((g.order(), g.basis), (order, Basis::Hexagonal), "{symbol}");
            assert!(g.mats.iter().all(|m| Basis::Hexagonal.is_isometry(m)));
            let distinct: BTreeSet<&String> = g.labels.iter().collect();
            assert_eq!(
                distinct.len(),
                g.table.n_irreps(),
                "{symbol}: {:?}",
                g.labels
            );
            assert!(
                g.labels.iter().all(|l| !l.starts_with('Γ')),
                "{symbol}: {:?}",
                g.labels
            );
        }
        assert_eq!(label_set("C3"), ["A", "²E", "¹E"]);
        assert_eq!(label_set("S6"), ["Ag", "Au", "²Eg", "²Eu", "¹Eg", "¹Eu"]);
        assert_eq!(label_set("D3"), ["A1", "A2", "E"]);
        assert_eq!(label_set("C3v"), ["A1", "A2", "E"]);
        assert_eq!(label_set("D3d"), ["A1g", "A1u", "A2g", "A2u", "Eg", "Eu"]);
        assert_eq!(label_set("C6"), ["A", "B", "²E1", "²E2", "¹E1", "¹E2"]);
        assert_eq!(label_set("C3h"), ["A′", "A″", "²E′", "²E″", "¹E′", "¹E″"]);
        // `¹E` is the pair partner whose character on the counterclockwise rotation
        // (`a₁ ↦ a₂` for C₃, `a₁ ↦ a₁ + a₂` for C₆) has positive imaginary part, `ε`.
        let ccw3: Mat3 = [[0, -1, 0], [1, -1, 0], [0, 0, 1]];
        let ccw6: Mat3 = [[1, -1, 0], [1, 0, 0], [0, 0, 1]];
        for (symbol, m, label) in [("C3", ccw3, "¹E"), ("C6", ccw6, "¹E1"), ("C6", ccw6, "¹E2")]
        {
            let g = PointGroup::named(symbol).unwrap();
            let chi = g
                .table
                .value(g.irrep(label).unwrap(), g.element(&m).unwrap());
            let n = num_integer::Integer::lcm(&chi.order(), &4);
            let chi = chi.embed(n).unwrap();
            let twice_im = &(&chi.conj() - &chi) * &Cyclotomic::root(n, i64::from(n / 4));
            let x: f64 = twice_im
                .coeffs()
                .iter()
                .enumerate()
                .map(|(k, c)| c.to_f64() * (std::f64::consts::TAU * k as f64 / f64::from(n)).cos())
                .sum();
            assert!(x > 0.5, "{symbol} {label}: 2 Im χ = {x}");
        }
        assert_eq!(label_set("C6v"), ["A1", "A2", "B1", "B2", "E1", "E2"]);
        assert_eq!(label_set("D3h"), ["A1′", "A1″", "A2′", "A2″", "E′", "E″"]);
        assert_eq!(label_set("-62m"), label_set("-6m2"));
        assert_eq!(
            label_set("D6h"),
            [
                "A1g", "A1u", "A2g", "A2u", "B1g", "B1u", "B2g", "B2u", "E1g", "E1u", "E2g", "E2u"
            ]
        );
        // A metric-preserving matrix of the wrong lattice is rejected.
        assert!(PointGroup::from_generators("bad", Basis::Cartesian, &[C3Z_HEX]).is_err());
        assert!(PointGroup::from_generators("bad", Basis::Hexagonal, &[C4Z]).is_err());
    }

    #[test]
    fn hexagonal_vectors_decompose_as_in_the_published_tables() {
        let show = |symbol: &str, axial: bool| {
            let g = PointGroup::named(symbol).unwrap();
            g.format_rep(&g.vector_rep(axial))
        };
        // D6h: z ~ A2u, (x, y) ~ E1u; Rz ~ A2g, (Rx, Ry) ~ E1g.
        assert_eq!(show("6/mmm", false), "A2u ⊕ E1u");
        assert_eq!(show("6/mmm", true), "A2g ⊕ E1g");
        // D3h: z ~ A2″, (x, y) ~ E′; Rz ~ A2′, (Rx, Ry) ~ E″.
        assert_eq!(show("-6m2", false), "A2″ ⊕ E′");
        assert_eq!(show("-6m2", true), "A2′ ⊕ E″");
        // C3v: z ~ A1, (x, y) ~ E. D3d: z ~ A2u, (x, y) ~ Eu. C6v: z ~ A1, (x, y) ~ E1.
        assert_eq!(show("3m", false), "A1 ⊕ E");
        assert_eq!(show("-3m", false), "A2u ⊕ Eu");
        assert_eq!(show("6mm", false), "A1 ⊕ E1");
        // C6: (x, y) is the complex pair ¹E1 ⊕ ²E1.
        assert_eq!(show("6", false), "A ⊕ ²E1 ⊕ ¹E1");
        // E2g of D6h is (x² − y², xy): E1g ⊗ E1g = A1g ⊕ A2g ⊕ E2g.
        let g = PointGroup::named("6/mmm").unwrap();
        let rep = |label: &str| g.irrep_rep(g.irrep(label).unwrap());
        assert_eq!(
            g.format_rep(&g.table.tensor(&rep("E1g"), &rep("E1g"))),
            "A1g ⊕ A2g ⊕ E2g"
        );
    }

    #[test]
    fn tensor_products_and_duals_follow_the_character_table() {
        let g = PointGroup::named("4/mmm").unwrap();
        let rep = |label: &str| g.irrep_rep(g.irrep(label).unwrap());
        let t = &g.table;
        assert_eq!(
            g.format_rep(&t.tensor(&rep("Eg"), &rep("Eg"))),
            "A1g ⊕ A2g ⊕ B1g ⊕ B2g"
        );
        assert_eq!(g.format_rep(&t.tensor(&rep("B₁g"), &rep("B2g"))), "A2g");
        assert_eq!(g.format_rep(&t.tensor(&rep("Eu"), &rep("B1g"))), "Eu");
        assert_eq!(t.dual(&rep("Eu")), rep("Eu"));
        // C4 has a pair of complex conjugate one-dimensional irreps.
        let c4 = PointGroup::named("4").unwrap();
        let e1 = c4.irrep_rep(c4.irrep("¹E").unwrap());
        let e2 = c4.irrep_rep(c4.irrep("²E").unwrap());
        assert_eq!(c4.table.dual(&e1), e2);
        assert_eq!(c4.format_rep(&c4.table.tensor(&e1, &e2)), "A");
        // B1g is x² − y²: even under C2x, odd under the diagonal mirror.
        let b1g = g.irrep("B1g").unwrap();
        assert_eq!(g.character_at(b1g, &C2X), Some(Rational::from_i64(1)));
        assert_eq!(g.character_at(b1g, &MXY), Some(Rational::from_i64(-1)));
    }
}
