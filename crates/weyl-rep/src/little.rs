//! Little groups and the star of a wavevector, for symmorphic space groups.
//!
//! A point operation `R` sends a Bloch state at `k` to one at `R k` (with `R` acting on
//! reciprocal coordinates as `(R⁻¹)ᵀ`). The little group `G_k = {R : R k ≡ k}` (modulo
//! reciprocal lattice vectors) fixes the momentum; the star of `k` is its orbit, of size
//! `|G| / |G_k|`. In a symmorphic space group the small representations at `k` are the
//! irreps of `G_k`, and the irreps of the space group are labelled by (star, small irrep).

use weyl_num::Rational;
use weyl_topo::point_group::{Basis, IDENTITY, mat_mul};
use weyl_topo::{CharacterTable, FinGroup, Mat3, PointGroup};

/// A wavevector in reciprocal-lattice coordinates.
pub type Wavevector = [Rational; 3];

/// The little group of a wavevector.
#[derive(Debug, Clone)]
pub struct LittleGroup {
    pub k: Wavevector,
    /// Elements of the point group fixing `k`, as indices into its `mats`.
    pub elements: Vec<u32>,
    /// `G_k` as an abstract group, element `i` being `elements[i]`.
    pub group: FinGroup,
    /// The small representations (symmorphic case): the irreps of `G_k`.
    pub characters: CharacterTable,
    /// The star of `k`: its distinct images, `k` first.
    pub star: Vec<Wavevector>,
}

fn reduce(k: &Wavevector) -> Wavevector {
    k.clone().map(|x| x.fract_euclid())
}

/// `(R⁻¹)ᵀ k` for the point-group element `g`.
fn act(pg: &PointGroup, g: u32, k: &Wavevector) -> Wavevector {
    let m = &pg.mats[pg.group.inverse(g) as usize];
    std::array::from_fn(|i| {
        (0..3).fold(Rational::zero(), |acc, j| {
            &acc + &(&Rational::from_i64(i64::from(m[j][i])) * &k[j])
        })
    })
}

/// The little group and star of `k` in the symmorphic space group with point group `pg`.
pub fn little_group(pg: &PointGroup, k: &Wavevector) -> Result<LittleGroup, String> {
    let k0 = reduce(k);
    let mut elements = Vec::new();
    let mut star: Vec<Wavevector> = vec![k0.clone()];
    for g in 0..pg.group.order {
        let image = reduce(&act(pg, g, &k0));
        if image == k0 {
            elements.push(g);
        } else if !star.contains(&image) {
            star.push(image);
        }
    }
    let index = |g: u32| {
        elements
            .iter()
            .position(|&e| e == g)
            .expect("G_k is a subgroup") as u32
    };
    let table: Vec<Vec<u32>> = elements
        .iter()
        .map(|&a| {
            elements
                .iter()
                .map(|&b| index(pg.group.multiply(a, b)))
                .collect()
        })
        .collect();
    let group = FinGroup::from_table(format!("{}_k", pg.name), &table)
        .ok_or("the little group is not closed")?;
    let characters = CharacterTable::compute(&group, group.exponent())?;
    debug_assert_eq!(star.len() * elements.len(), pg.group.order as usize);
    Ok(LittleGroup {
        k: k0,
        elements,
        group,
        characters,
        star,
    })
}

/// The crystallographic point groups in their standard settings, as `PointGroup::named`
/// knows them: all 32, with both settings of the trigonal and `-6m2` groups.
const STANDARD: [&str; 36] = [
    "1", "-1", "2", "m", "2/m", "222", "mm2", "mmm", "4", "-4", "4/m", "422", "4mm", "-42m",
    "4/mmm", "3", "-3", "321", "312", "3m1", "31m", "-3m1", "-31m", "6", "-6", "6/m", "622", "6mm",
    "-6m2", "-62m", "6/mmm", "23", "m-3", "432", "-43m", "m-3m",
];

/// The standard point groups with their character tables, built once per process.
fn standard_groups() -> &'static [PointGroup] {
    static GROUPS: std::sync::OnceLock<Vec<PointGroup>> = std::sync::OnceLock::new();
    GROUPS.get_or_init(|| {
        STANDARD
            .iter()
            .filter_map(|s| PointGroup::named(s))
            .collect()
    })
}

/// A little group identified with a point group in its standard setting.
#[derive(Debug, Clone)]
pub struct NamedLittleGroup {
    pub little: LittleGroup,
    /// `P G_k P⁻¹` in the standard setting, whose irreps give the labels.
    pub standard: PointGroup,
    /// The integer change of frame `P` that brings `G_k` to the standard setting (the
    /// identity when it is already there): an axis permutation, or for a hexagonal parent
    /// group an orthohexagonal frame. A function `f` of `k` is labelled through `P·f`.
    pub frame: Mat3,
}

/// The six axis permutations, the identity first, then the cyclic ones.
fn axis_permutations() -> [Mat3; 6] {
    let p = |a: usize, b: usize, c: usize| -> Mat3 {
        let mut m = [[0i8; 3]; 3];
        // P sends axis a to x, b to y, c to z.
        m[0][a] = 1;
        m[1][b] = 1;
        m[2][c] = 1;
        m
    };
    [
        p(0, 1, 2),
        p(1, 2, 0),
        p(2, 0, 1),
        p(1, 0, 2),
        p(0, 2, 1),
        p(2, 1, 0),
    ]
}

/// `C₆⁻¹` in hexagonal coordinates: `a₁ ↦ −a₂`, `a₂ ↦ a₁ + a₂`.
const C6Z_HEX_INVERSE: Mat3 = [[0, 1, 0], [-1, 1, 0], [0, 0, 1]];

/// The frames tried for a parent group in `basis`, the identity first. A Cartesian
/// group is relabelled by axis permutations. A hexagonal group is first tried as it is
/// (its little groups at Γ, A, K, H are hexagonal or trigonal groups), then through the
/// orthohexagonal frames `x ‖ C₆ʲ a₁`, `y ⟂ x` in the basal plane, each followed by an
/// axis permutation; they bring the rectangular little groups at M and L to Cartesian
/// standard settings. The orthohexagonal frame is scaled by 2 to stay integral:
/// hexagonal coordinates `(u, v, w)` become `(2u − v, v, 2w)` for `j = 0`, and a uniform
/// scale changes neither a conjugate `P m P⁻¹` nor the irreps a function falls into.
fn frames(basis: Basis) -> Vec<Mat3> {
    match basis {
        Basis::Cartesian => axis_permutations().to_vec(),
        Basis::Hexagonal => {
            let ortho: Mat3 = [[2, -1, 0], [0, 1, 0], [0, 0, 2]];
            let mut out = vec![IDENTITY];
            let mut turn = IDENTITY;
            for _ in 0..3 {
                let rotated = mat_mul(&ortho, &turn);
                out.extend(axis_permutations().iter().map(|p| mat_mul(p, &rotated)));
                turn = mat_mul(&turn, &C6Z_HEX_INVERSE);
            }
            out
        }
    }
}

/// `P m P⁻¹` for an integer `P`, if it is an integer matrix.
fn conjugate(p: &Mat3, m: &Mat3) -> Option<Mat3> {
    let wide = |a: &Mat3| a.map(|row| row.map(i64::from));
    let (p, m) = (wide(p), wide(m));
    let mul = |a: &[[i64; 3]; 3], b: &[[i64; 3]; 3]| -> [[i64; 3]; 3] {
        std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
    };
    // adj(P)_ij is the (j, i) cofactor; P adj(P) = det(P) 1.
    let adj: [[i64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let (r0, r1) = ((j + 1) % 3, (j + 2) % 3);
            let (c0, c1) = ((i + 1) % 3, (i + 2) % 3);
            p[r0][c0] * p[r1][c1] - p[r0][c1] * p[r1][c0]
        })
    });
    let det = (0..3).map(|k| p[0][k] * adj[k][0]).sum::<i64>();
    if det == 0 {
        return None;
    }
    let full = mul(&mul(&p, &m), &adj);
    let mut out = [[0i8; 3]; 3];
    for (row, full_row) in out.iter_mut().zip(&full) {
        for (x, &v) in row.iter_mut().zip(full_row) {
            if v % det != 0 {
                return None;
            }
            *x = i8::try_from(v / det).ok()?;
        }
    }
    Some(out)
}

/// The little group of `k`, labelled by a standard point group: `G_k` itself if its
/// matrices are one of the standard settings, otherwise `P G_k P⁻¹` for the first frame
/// `P` that makes them so (e.g. the `D_4h` at `X = (½, 0, 0)` of `m-3m`, whose four-fold
/// axis is `x`, or the `D_2h` at `M = (½, 0, 0)` of `6/mmm`, in an orthohexagonal frame).
pub fn named_little_group(pg: &PointGroup, k: &Wavevector) -> Result<NamedLittleGroup, String> {
    let little = little_group(pg, k)?;
    let mats: Vec<Mat3> = little
        .elements
        .iter()
        .map(|&g| pg.mats[g as usize])
        .collect();
    let candidates: Vec<&PointGroup> = standard_groups()
        .iter()
        .filter(|g| g.mats.len() == mats.len())
        .collect();
    for frame in frames(pg.basis) {
        let Some(image) = mats
            .iter()
            .map(|m| conjugate(&frame, m))
            .collect::<Option<Vec<Mat3>>>()
        else {
            continue;
        };
        if let Some(standard) = candidates
            .iter()
            .find(|g| image.iter().all(|m| g.contains(m)))
        {
            return Ok(NamedLittleGroup {
                little,
                standard: (*standard).clone(),
                frame,
            });
        }
    }
    Err(format!(
        "the little group ({} elements) is not a point group in a standard setting, up to a change of frame",
        mats.len()
    ))
}

impl NamedLittleGroup {
    /// Whether `G_k` needed a change of frame.
    pub fn relabelled(&self) -> bool {
        self.frame != IDENTITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn k(a: (i64, i64), b: (i64, i64), c: (i64, i64)) -> Wavevector {
        [a, b, c].map(|(n, d)| Rational::new_i64(n, d).unwrap())
    }

    #[test]
    fn little_groups_of_the_simple_cubic_lattice() {
        let oh = PointGroup::named("m-3m").unwrap();
        let cases = [
            // (k, |G_k|, number of small irreps, |star|)
            (k((0, 1), (0, 1), (0, 1)), 48, 10, 1), // Γ: O_h
            (k((0, 1), (0, 1), (1, 2)), 16, 10, 3), // X: D_4h
            (k((1, 2), (1, 2), (0, 1)), 16, 10, 3), // M: D_4h
            (k((1, 2), (1, 2), (1, 2)), 48, 10, 1), // R: O_h
            (k((0, 1), (0, 1), (1, 4)), 8, 5, 6),   // Δ: C_4v
            (k((1, 4), (1, 4), (1, 4)), 6, 3, 8),   // Λ: C_3v
        ];
        for (kv, order, irreps, star) in cases {
            let lg = little_group(&oh, &kv).unwrap();
            assert_eq!(lg.elements.len(), order, "{kv:?}");
            assert_eq!(lg.characters.n_irreps(), irreps, "{kv:?}");
            assert_eq!(lg.star.len(), star, "{kv:?}");
        }
        // −k ≡ k at X: (0, 0, −½) reduces to (0, 0, ½).
        let lg = little_group(&oh, &k((0, 1), (0, 1), (-1, 2))).unwrap();
        assert_eq!(lg.k, k((0, 1), (0, 1), (1, 2)));
    }

    #[test]
    fn little_groups_are_named_in_a_standard_setting() {
        let d4h = PointGroup::named("4/mmm").unwrap();
        let x = named_little_group(&d4h, &k((1, 2), (0, 1), (0, 1))).unwrap();
        assert_eq!((x.standard.name.as_str(), x.relabelled()), ("mmm", false));
        let m = named_little_group(&d4h, &k((1, 2), (1, 2), (0, 1))).unwrap();
        assert_eq!(m.standard.name, "4/mmm");
        // In O_h the four-fold axis at X = (½, 0, 0) is x: D_4h after relabelling.
        let oh = PointGroup::named("m-3m").unwrap();
        let x = named_little_group(&oh, &k((1, 2), (0, 1), (0, 1))).unwrap();
        assert_eq!((x.standard.name.as_str(), x.relabelled()), ("4/mmm", true));
        let z = named_little_group(&oh, &k((0, 1), (0, 1), (1, 2))).unwrap();
        assert_eq!((z.standard.name.as_str(), z.relabelled()), ("4/mmm", false));
        // Λ = (¼, ¼, ¼): C_3v with its axis along [111] is not a standard setting.
        assert!(named_little_group(&oh, &k((1, 4), (1, 4), (1, 4))).is_err());
    }

    #[test]
    fn little_groups_of_the_hexagonal_lattice() {
        let d6h = PointGroup::named("6/mmm").unwrap();
        let cases = [
            // (k, |G_k|, |star|, standard name)
            (k((0, 1), (0, 1), (0, 1)), 24, 1, "6/mmm"), // Γ
            (k((0, 1), (0, 1), (1, 2)), 24, 1, "6/mmm"), // A
            (k((1, 2), (0, 1), (0, 1)), 8, 3, "mmm"),    // M
            (k((1, 2), (0, 1), (1, 2)), 8, 3, "mmm"),    // L
            (k((1, 3), (1, 3), (0, 1)), 12, 2, "-62m"),  // K ‖ a₁ + a₂: 2 ‖ [100]
            (k((1, 3), (1, 3), (1, 2)), 12, 2, "-62m"),  // H
        ];
        for (kv, order, star, name) in cases {
            let named = named_little_group(&d6h, &kv).unwrap();
            assert_eq!(named.little.elements.len(), order, "{kv:?}");
            assert_eq!(named.little.star.len(), star, "{kv:?}");
            assert_eq!(named.standard.name, name, "{kv:?}");
        }
        // At M the rectangular little group needs the orthohexagonal frame.
        let m = named_little_group(&d6h, &k((1, 2), (0, 1), (0, 1))).unwrap();
        assert!(m.relabelled());
        // In the trigonal -3m1, M has the monoclinic little group 2/m.
        let d3d = PointGroup::named("-3m1").unwrap();
        let m = named_little_group(&d3d, &k((1, 2), (0, 1), (0, 1))).unwrap();
        assert_eq!(m.standard.name, "2/m");
    }
}
