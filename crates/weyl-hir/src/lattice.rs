//! Structure expansion and affine index reduction.
//!
//! A [`Lattice`] is built from the `given` declarations: the square-lattice unit cell, which
//! directions are periodic or open, and how each open end terminates. It answers the questions
//! the type checker needs without ever instantiating a system of size `L`:
//!
//! - which sublattices exist and in which rows ([`Lattice::site_exists`]);
//! - how rows are partitioned into translation-equivalent region classes for a given support
//!   radius ([`Lattice::region_classes`]);
//! - what `l ∋ v`, `l ∈ ∂p` and `d_{i+1}` mean as "cell offset + sublattice + region class"
//!   ([`Lattice::star`], [`Lattice::plaquette`], [`Lattice::reduce_site`]);
//! - whether an index crosses an open boundary or a template overlaps itself (`E0201`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use smol_str::SmolStr;
use weyl_canonical::PauliAxis;
use weyl_types::{CellOffset, PauliGrade, RegionClassId};

use crate::hir::{BoundaryTermination, GivenIdentity, Item, SiteExpr};

/// Region class of the rows far from every open end.
pub const BULK: RegionClassId = RegionClassId(0);
/// Region class of the boundary row `y = 0`.
pub const BOTTOM: RegionClassId = RegionClassId(1);
/// Region class of the boundary row `y = W`.
pub const TOP: RegionClassId = RegionClassId(2);

/// Global shape of the lattice.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Topology {
    /// Periodic in `x`, open at `y = 0` and `y = W`.
    #[default]
    Cylinder,
    /// Periodic in both directions: no boundary rows.
    Torus,
    /// Open in both directions.
    Plane,
}

/// A linear size: a symbol such as `L`, or a literal fixed in the declaration.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Extent {
    Symbol(SmolStr),
    Fixed(i32),
}

/// One open end of the lattice, as declared by a boundary `given`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundaryEnd {
    pub name: SmolStr,
    pub termination: BoundaryTermination,
    /// Sublattice label of the dangling edges of a rough end that declares them.
    pub dangling: Option<SmolStr>,
}

/// Where a region class sits relative to the open ends.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RegionKind {
    Bulk,
    /// Row at the given distance above the bottom end (`0` is the boundary row itself).
    NearBottom(i32),
    /// Row at the given distance below the top end.
    NearTop(i32),
}

/// One translation-equivalence class of rows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegionClass {
    pub id: RegionClassId,
    pub kind: RegionKind,
    pub name: SmolStr,
}

/// Why an index expression could not be reduced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndexError {
    /// The label is not a sublattice of this lattice.
    UnknownSublattice(SmolStr),
    /// The site lies beyond an open end.
    CrossesBoundary { label: SmolStr, row: i32 },
    /// A template wraps around a periodic direction onto itself.
    SelfOverlap { extent: i32, size: i32 },
}

impl std::fmt::Display for IndexError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownSublattice(l) => write!(
                f,
                "site index `{l}` is not reduced to a cell offset and sublattice"
            ),
            Self::CrossesBoundary { label, row } => write!(
                f,
                "site `{label}` at row {row} lies beyond an open boundary"
            ),
            Self::SelfOverlap { extent, size } => write!(
                f,
                "a support spanning {extent} cells overlaps itself on a periodic direction of size {size}"
            ),
        }
    }
}

/// Square lattice with qubits on edges.
///
/// Sublattices per unit cell: the horizontal edge `h` leaving the vertex to the right, the
/// vertical edge `u` leaving it upwards, and the dangling edges of a rough end on its
/// boundary row.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Lattice {
    pub name: SmolStr,
    pub topology: Topology,
    pub circumference: Option<Extent>,
    pub height: Option<Extent>,
    pub bottom: Option<BoundaryEnd>,
    pub top: Option<BoundaryEnd>,
}

fn parse_extent(desc: &str, keyword: &str) -> Option<Extent> {
    let rest = &desc[desc.find(keyword)? + keyword.len()..];
    let token: String = rest
        .trim_start()
        .chars()
        .take_while(|c| !c.is_whitespace() && *c != ',' && *c != ')')
        .collect();
    if token.is_empty() {
        None
    } else if let Ok(n) = token.parse::<i32>() {
        Some(Extent::Fixed(n))
    } else {
        Some(Extent::Symbol(SmolStr::new(token)))
    }
}

impl Lattice {
    /// Build the lattice from the `given` declarations of a module.
    pub fn from_items<'a>(items: impl Iterator<Item = &'a Item>) -> Self {
        let mut lat = Self {
            name: SmolStr::new("Λ"),
            ..Self::default()
        };
        for item in items {
            let Item::Given(decl) = item else { continue };
            match &decl.identity {
                GivenIdentity::Lattice { description } => {
                    if let Some(n) = decl.names.first() {
                        lat.name = n.clone();
                    }
                    let lower = description.to_lowercase();
                    lat.topology = if lower.contains("torus") {
                        Topology::Torus
                    } else if lower.contains("cylinder") || lower.contains("strip") {
                        Topology::Cylinder
                    } else if lower.contains("plane") || lower.contains("open") {
                        Topology::Plane
                    } else {
                        Topology::Cylinder
                    };
                    lat.circumference = parse_extent(description, "circumference")
                        .or_else(|| parse_extent(description, "width"))
                        .or_else(|| parse_extent(description, "length"));
                    lat.height = parse_extent(description, "height");
                }
                GivenIdentity::Boundary {
                    termination,
                    dangling_edge_prefix,
                    description,
                    ..
                } => {
                    let Some(name) = decl.names.first() else {
                        continue;
                    };
                    let end = BoundaryEnd {
                        name: name.clone(),
                        termination: *termination,
                        dangling: dangling_edge_prefix.clone(),
                    };
                    // `at y = 0` is the bottom end; any other stated row is the top end.
                    let compact: String = description.split_whitespace().collect();
                    if compact.contains("y=0") || !compact.contains("y=") {
                        lat.bottom = Some(end);
                    } else {
                        lat.top = Some(end);
                    }
                }
                _ => {}
            }
        }
        lat
    }

    /// Whether the `y` direction has open ends.
    pub fn open_y(&self) -> bool {
        self.topology != Topology::Torus
    }

    /// Whether the `x` direction is periodic.
    pub fn periodic_x(&self) -> bool {
        self.topology != Topology::Plane
    }

    fn dangling(end: Option<&BoundaryEnd>) -> Option<&SmolStr> {
        end.and_then(|b| b.dangling.as_ref())
    }

    /// Region class of the declared boundary named `boundary`.
    pub fn region_of(&self, boundary: &str) -> Option<RegionClassId> {
        if self.bottom.as_ref().is_some_and(|b| b.name == boundary) {
            Some(BOTTOM)
        } else if self.top.as_ref().is_some_and(|b| b.name == boundary) {
            Some(TOP)
        } else {
            None
        }
    }

    /// Name of the declared boundary occupying `region`, if any.
    pub fn boundary_name(&self, region: RegionClassId) -> Option<&SmolStr> {
        match region {
            BOTTOM => self.bottom.as_ref().map(|b| &b.name),
            TOP => self.top.as_ref().map(|b| &b.name),
            _ => None,
        }
    }

    /// Region class of a sublattice that exists on one boundary row only.
    pub fn region_of_label(&self, label: &str) -> Option<RegionClassId> {
        if Self::dangling(self.bottom.as_ref()).is_some_and(|d| d == label) {
            Some(BOTTOM)
        } else if Self::dangling(self.top.as_ref()).is_some_and(|d| d == label) {
            Some(TOP)
        } else {
            None
        }
    }

    /// Every sublattice label carrying a qubit.
    pub fn edge_sublattices(&self) -> Vec<SmolStr> {
        let mut out = vec![SmolStr::new("h"), SmolStr::new("u")];
        for end in [self.bottom.as_ref(), self.top.as_ref()] {
            if let Some(d) = Self::dangling(end)
                && !out.contains(d)
            {
                out.push(d.clone());
            }
        }
        out
    }

    pub fn is_sublattice(&self, label: &str) -> bool {
        label == "h" || label == "u" || self.region_of_label(label).is_some()
    }

    /// Whether the site `label` exists in row `y` of a reference strip of height `w`.
    pub fn site_exists(&self, label: &str, y: i32, w: i32) -> bool {
        if !self.open_y() {
            return label == "h" || label == "u";
        }
        match label {
            "h" => (0..=w).contains(&y),
            "u" => (0..w).contains(&y),
            _ => match self.region_of_label(label) {
                Some(BOTTOM) => y == 0,
                Some(TOP) => y == w,
                _ => false,
            },
        }
    }

    // ---------------------------------------------------------------------
    // Region classes
    // ---------------------------------------------------------------------

    /// Height of the reference strip for support radius `r_max`: every row closer than
    /// `r_max` to an open end is its own class, and at least one bulk row remains.
    pub fn ref_height(&self, r_max: i32) -> i32 {
        (2 * r_max.max(1) + 1).max(3)
    }

    /// Region class of row `y` on a reference strip of height `w` (rows
    /// closer than `r_max` to an open end are each their own class).
    pub fn region_of_row(&self, y: i32, w: i32, r_max: i32) -> RegionClassId {
        if !self.open_y() {
            return BULK;
        }
        let r = r_max.max(1);
        if y < r {
            RegionClassId((1 + 2 * y) as u32)
        } else if w - y < r {
            RegionClassId((2 + 2 * (w - y)) as u32)
        } else {
            BULK
        }
    }

    /// All region classes for support radius `r_max`, with their representative rows on the
    /// reference strip.
    pub fn region_classes(&self, r_max: i32) -> Vec<(RegionClass, i32)> {
        let r = r_max.max(1);
        let w = self.ref_height(r);
        let mut out = vec![(
            RegionClass {
                id: BULK,
                kind: RegionKind::Bulk,
                name: SmolStr::new("bulk"),
            },
            r.min(w - r),
        )];
        if !self.open_y() {
            return out;
        }
        for d in 0..r {
            let bottom_name = match (d, self.bottom.as_ref()) {
                (0, Some(b)) => b.name.clone(),
                _ => SmolStr::new(format!("y={d}")),
            };
            out.push((
                RegionClass {
                    id: RegionClassId((1 + 2 * d) as u32),
                    kind: RegionKind::NearBottom(d),
                    name: bottom_name,
                },
                d,
            ));
            let top_name = match (d, self.top.as_ref()) {
                (0, Some(b)) => b.name.clone(),
                (0, None) => SmolStr::new("y=W"),
                _ => SmolStr::new(format!("y=W-{d}")),
            };
            out.push((
                RegionClass {
                    id: RegionClassId((2 + 2 * d) as u32),
                    kind: RegionKind::NearTop(d),
                    name: top_name,
                },
                w - d,
            ));
        }
        out
    }

    // ---------------------------------------------------------------------
    // Index reduction
    // ---------------------------------------------------------------------

    fn build(axis: PauliAxis, sites: &[(i32, i32, &str)]) -> PauliGrade {
        PauliGrade {
            factors: sites
                .iter()
                .map(|&(x, y, lbl)| ((CellOffset::new(x, y), SmolStr::new(lbl)), axis))
                .collect(),
        }
    }

    /// `l ∋ v`: the edges incident to a vertex, per region class. Four edges in the bulk; on a
    /// boundary row the two horizontal edges, the inward vertical edge and the dangling edge
    /// of a rough end.
    pub fn star(&self, axis: PauliAxis) -> BTreeMap<RegionClassId, PauliGrade> {
        let bulk = Self::build(
            axis,
            &[(0, -1, "u"), (0, 0, "h"), (-1, 0, "h"), (0, 0, "u")],
        );
        if !self.open_y() {
            return BTreeMap::from([(BULK, bulk)]);
        }
        let mut bottom = vec![(0, 0, "h"), (-1, 0, "h"), (0, 0, "u")];
        if let Some(d) = Self::dangling(self.bottom.as_ref()) {
            bottom.push((0, 0, d.as_str()));
        }
        let mut top = vec![(0, -1, "u"), (0, 0, "h"), (-1, 0, "h")];
        if let Some(d) = Self::dangling(self.top.as_ref()) {
            top.push((0, 0, d.as_str()));
        }
        BTreeMap::from([
            (BULK, bulk),
            (BOTTOM, Self::build(axis, &bottom)),
            (TOP, Self::build(axis, &top)),
        ])
    }

    /// `l ∈ ∂p`: the four edges around a plaquette, the same in every plaquette row.
    pub fn plaquette(&self, axis: PauliAxis) -> BTreeMap<RegionClassId, PauliGrade> {
        BTreeMap::from([(
            BULK,
            Self::build(axis, &[(0, 0, "h"), (0, 0, "u"), (0, 1, "h"), (1, 0, "u")]),
        )])
    }

    /// Reduce a symbolic site such as `d_{i+1}` to "cell offset + sublattice".
    pub fn reduce_site(&self, site: &SiteExpr) -> Result<(CellOffset, SmolStr), IndexError> {
        match site {
            SiteExpr::Indexed { prefix, delta, .. } => {
                if self.is_sublattice(prefix) {
                    Ok((CellOffset::new(*delta, 0), prefix.clone()))
                } else {
                    Err(IndexError::UnknownSublattice(prefix.clone()))
                }
            }
            SiteExpr::Var(v) | SiteExpr::Raw(v) => Err(IndexError::UnknownSublattice(v.clone())),
        }
    }

    /// Check that a template placed in row `y` of a strip of height `w` stays inside the
    /// open ends.
    pub fn check_placement(&self, grade: &PauliGrade, y: i32, w: i32) -> Result<(), IndexError> {
        for (off, label) in grade.factors.keys() {
            if !self.is_sublattice(label) {
                return Err(IndexError::UnknownSublattice(label.clone()));
            }
            let row = y + off.0[1];
            if !self.site_exists(label, row, w) {
                return Err(IndexError::CrossesBoundary {
                    label: label.clone(),
                    row,
                });
            }
        }
        Ok(())
    }

    /// Reject a declared periodic size smaller than twice the support radius, where a
    /// template would overlap itself.
    pub fn check_self_overlap(&self, r_max: i32) -> Result<(), IndexError> {
        if self.periodic_x()
            && let Some(Extent::Fixed(size)) = self.circumference
            && size < 2 * r_max
        {
            return Err(IndexError::SelfOverlap {
                extent: r_max,
                size,
            });
        }
        if !self.open_y()
            && let Some(Extent::Fixed(size)) = self.height
            && size < 2 * r_max
        {
            return Err(IndexError::SelfOverlap {
                extent: r_max,
                size,
            });
        }
        Ok(())
    }

    /// Sites lying on a boundary line itself, for a patch of `nx` cells and height `w`.
    pub fn boundary_line_sites(&self, top: bool, nx: i32, w: i32) -> Vec<(i32, i32, SmolStr)> {
        let (y, end) = if top {
            (w, self.top.as_ref())
        } else {
            (0, self.bottom.as_ref())
        };
        let mut out = Vec::new();
        for x in 0..nx {
            out.push((x, y, SmolStr::new("h")));
            if let Some(d) = Self::dangling(end) {
                out.push((x, y, d.clone()));
            }
        }
        out
    }
}

/// Horizontal and vertical extent (in cells) of a set of templates.
pub fn extents<'a>(grades: impl Iterator<Item = &'a PauliGrade>) -> (i32, i32) {
    let (mut dx, mut dy) = (0, 0);
    for g in grades {
        let xs = g.factors.keys().map(|(off, _)| off.0[0]);
        let ys = g.factors.keys().map(|(off, _)| off.0[1]);
        if let (Some(lo), Some(hi)) = (xs.clone().min(), xs.max()) {
            dx = dx.max(hi - lo);
        }
        if let (Some(lo), Some(hi)) = (ys.clone().min(), ys.max()) {
            dy = dy.max(hi - lo);
        }
    }
    (dx, dy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hir::{GivenDecl, GivenIdentity};
    use weyl_types::Kind;

    fn cylinder() -> Lattice {
        let items = [
            Item::Given(GivenDecl {
                names: vec![SmolStr::new("Λ")],
                kind: Kind::Lattice,
                identity: GivenIdentity::Lattice {
                    description: "square lattice on a cylinder (circumference L, height W)".into(),
                },
            }),
            Item::Given(GivenDecl {
                names: vec![SmolStr::new("∂Λ")],
                kind: Kind::SiteSet,
                identity: GivenIdentity::Boundary {
                    host: SmolStr::new("Λ"),
                    termination: BoundaryTermination::Rough,
                    dangling_edge_prefix: Some(SmolStr::new("d")),
                    description: "boundary of Λ at y = 0 with dangling edges d_i".into(),
                },
            }),
            Item::Given(GivenDecl {
                names: vec![SmolStr::new("∂top")],
                kind: Kind::SiteSet,
                identity: GivenIdentity::Boundary {
                    host: SmolStr::new("Λ"),
                    termination: BoundaryTermination::Smooth,
                    dangling_edge_prefix: None,
                    description: "smooth termination of Λ at y = W".into(),
                },
            }),
        ];
        Lattice::from_items(items.iter())
    }

    #[test]
    fn geometry_and_sublattices_follow_the_declarations() {
        let lat = cylinder();
        assert_eq!(lat.topology, Topology::Cylinder);
        assert_eq!(lat.circumference, Some(Extent::Symbol(SmolStr::new("L"))));
        assert_eq!(lat.height, Some(Extent::Symbol(SmolStr::new("W"))));
        assert_eq!(lat.region_of("∂Λ"), Some(BOTTOM));
        assert_eq!(lat.region_of("∂top"), Some(TOP));
        assert_eq!(lat.region_of("∂side"), None);
        assert!(lat.site_exists("d", 0, 3) && !lat.site_exists("d", 1, 3));
        assert!(lat.site_exists("u", 2, 3) && !lat.site_exists("u", 3, 3));
        assert!(lat.site_exists("h", 3, 3) && !lat.site_exists("h", 4, 3));
        // Rough bottom star has the dangling edge; smooth top star has three edges.
        let star = lat.star(PauliAxis::X);
        assert_eq!(star[&BOTTOM].factors.len(), 4);
        assert_eq!(star[&TOP].factors.len(), 3);
        assert_eq!(star[&BULK].factors.len(), 4);
    }

    #[test]
    fn region_classes_split_rows_within_the_support_radius() {
        let lat = cylinder();
        // Radius 1: bulk plus the two boundary rows.
        assert_eq!(lat.region_classes(1).len(), 3);
        assert_eq!(lat.ref_height(1), 3);
        // Radius 2: the rows next to each boundary become their own classes.
        let classes = lat.region_classes(2);
        assert_eq!(classes.len(), 5);
        let w = lat.ref_height(2);
        assert_eq!(w, 5);
        let ids: Vec<u32> = (0..=w).map(|y| lat.region_of_row(y, w, 2).0).collect();
        assert_eq!(ids, [1, 3, 0, 0, 4, 2]);
        // Each representative row maps back to its own class.
        for (class, rep) in &classes {
            assert_eq!(lat.region_of_row(*rep, w, 2), class.id);
        }
    }

    #[test]
    fn index_reduction_rejects_unknown_sites_and_boundary_crossings() {
        let lat = cylinder();
        let site = SiteExpr::Indexed {
            prefix: SmolStr::new("d"),
            var: SmolStr::new("i"),
            delta: 1,
        };
        assert_eq!(
            lat.reduce_site(&site).unwrap(),
            (CellOffset::new(1, 0), SmolStr::new("d"))
        );
        assert!(matches!(
            lat.reduce_site(&SiteExpr::Var(SmolStr::new("l"))),
            Err(IndexError::UnknownSublattice(_))
        ));
        // The bulk star placed on the bottom row reaches a vertical edge below y = 0.
        let star = lat.star(PauliAxis::X);
        assert!(matches!(
            lat.check_placement(&star[&BULK], 0, 3),
            Err(IndexError::CrossesBoundary { row: -1, .. })
        ));
        assert!(lat.check_placement(&star[&BOTTOM], 0, 3).is_ok());

        let mut small = cylinder();
        small.circumference = Some(Extent::Fixed(1));
        assert!(matches!(
            small.check_self_overlap(1),
            Err(IndexError::SelfOverlap { .. })
        ));
        assert!(cylinder().check_self_overlap(4).is_ok());
    }
}
