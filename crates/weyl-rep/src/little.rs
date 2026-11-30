//! Little groups and the star of a wavevector, for symmorphic space groups.
//!
//! A point operation `R` sends a Bloch state at `k` to one at `R k` (with `R` acting on
//! reciprocal coordinates as `(R⁻¹)ᵀ`). The little group `G_k = {R : R k ≡ k}` (modulo
//! reciprocal lattice vectors) fixes the momentum; the star of `k` is its orbit, of size
//! `|G| / |G_k|`. In a symmorphic space group the small representations at `k` are the
//! irreps of `G_k`, and the irreps of the space group are labelled by (star, small irrep).

use weyl_num::Rational;
use weyl_topo::point_group::{IDENTITY, mat_mul};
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
    k.clone().map(|x| {
        // x − ⌊x⌋ ∈ [0, 1).
        let floor = x.to_f64().floor() as i64;
        let mut r = &x - &Rational::from_i64(floor);
        while r < Rational::zero() {
            r = &r + &Rational::one();
        }
        while r >= Rational::one() {
            r = &r - &Rational::one();
        }
        r
    })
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

/// The crystallographic point groups (cubic, tetragonal, orthorhombic and lower) in
/// their standard settings, as `PointGroup::named` knows them.
const STANDARD: [&str; 20] = [
    "1", "-1", "2", "m", "2/m", "222", "mm2", "mmm", "4", "-4", "4/m", "422", "4mm", "-42m",
    "4/mmm", "23", "m-3", "432", "-43m", "m-3m",
];

/// A little group identified with a point group in its standard setting.
#[derive(Debug, Clone)]
pub struct NamedLittleGroup {
    pub little: LittleGroup,
    /// `P G_k P⁻¹` in the standard setting, whose irreps give the labels.
    pub standard: PointGroup,
    /// The axis permutation `P` that brings `G_k` to the standard setting (the identity
    /// when it is already there). A function `f` of `k` is labelled through `P·f`.
    pub frame: Mat3,
}

fn transpose(m: &Mat3) -> Mat3 {
    std::array::from_fn(|i| std::array::from_fn(|j| m[j][i]))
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

/// The little group of `k`, labelled by a standard point group: `G_k` itself if its
/// matrices are one of the standard settings, otherwise `P G_k P⁻¹` for the first axis
/// permutation `P` that makes them so (e.g. the `D_4h` at `X = (½, 0, 0)` of `m-3m`,
/// whose four-fold axis is `x`).
pub fn named_little_group(pg: &PointGroup, k: &Wavevector) -> Result<NamedLittleGroup, String> {
    let little = little_group(pg, k)?;
    let mats: Vec<Mat3> = little
        .elements
        .iter()
        .map(|&g| pg.mats[g as usize])
        .collect();
    let candidates: Vec<PointGroup> = STANDARD
        .iter()
        .filter_map(|s| PointGroup::named(s))
        .filter(|g| g.mats.len() == mats.len())
        .collect();
    for frame in axis_permutations() {
        let inv = transpose(&frame);
        let image: Vec<Mat3> = mats
            .iter()
            .map(|m| mat_mul(&mat_mul(&frame, m), &inv))
            .collect();
        if let Some(standard) = candidates
            .iter()
            .find(|g| image.iter().all(|m| g.contains(m)))
        {
            return Ok(NamedLittleGroup {
                little,
                standard: standard.clone(),
                frame,
            });
        }
    }
    Err(format!(
        "the little group ({} elements) is not a point group in a standard setting, up to relabelling the axes",
        mats.len()
    ))
}

impl NamedLittleGroup {
    /// Whether `G_k` needed its axes relabelled.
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
}
