//! Structure expansion and affine index reduction.
//!
//! A [`Lattice`] is built from the `given` declarations: the declared unit cell, which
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

use crate::hir::{
    Axis, BoundaryTermination, ClusterShape, GivenIdentity, Item, LatticeCell, LatticeGeometry,
    LatticeSurface, SiteExpr,
};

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

pub use crate::hir::Extent;
/// One open end of the lattice, as declared by a boundary `given`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundaryEnd {
    pub name: SmolStr,
    pub termination: BoundaryTermination,
    /// Sublattice label of the dangling edges of a rough end that declares them.
    pub dangling: Option<SmolStr>,
    /// The index naming the boundary cells in that declaration (`i` in `d_i`).
    #[serde(default)]
    pub cell_index: Option<SmolStr>,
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

/// The lattice site of a Pauli-grade site label: a qubit field other than the primary
/// one qualifies its sites by name (`h·τ` is the edge `h`).
pub fn site_of_label(label: &str) -> &str {
    label.split_once('·').map_or(label, |(site, _)| site)
}

pub fn check_bulk_template<'a>(
    name: &str,
    region: RegionClassId,
    labels: impl Iterator<Item = &'a str>,
) -> Result<(), String> {
    let mut sites = labels.map(site_of_label);
    let first = sites.next();
    if first.is_some_and(|site| site.parse::<i64>().is_ok()) {
        return Err(format!(
            "template {name} uses a fixed site instead of a translation index"
        ));
    }
    if sites.any(|s| Some(s) != first) {
        return Err(format!(
            "template {name} names sites by more than one variable"
        ));
    }
    if region != BULK {
        return Err(format!(
            "template {name} sits on a boundary outside the bulk orbit"
        ));
    }
    Ok(())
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

/// Inclusive lower row and upper row relative to the strip height.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SublatticeSpec {
    pub name: SmolStr,
    pub first_row: i32,
    pub last_row_offset: i32,
    pub on_boundary_line: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StarSpec {
    pub name: SmolStr,
    pub incident: Vec<(CellOffset, SmolStr)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlaquetteSpec {
    pub name: SmolStr,
    pub boundary: Vec<(CellOffset, SmolStr)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitCell {
    pub kind: LatticeCell,
    pub sublattices: Vec<SublatticeSpec>,
    pub stars: Vec<StarSpec>,
    pub plaquettes: Vec<PlaquetteSpec>,
}

#[cfg(test)]
fn entries(sites: &[(i32, i32, &str)]) -> Vec<(CellOffset, SmolStr)> {
    sites
        .iter()
        .map(|&(x, y, s)| (CellOffset::new(x, y), SmolStr::new(s)))
        .collect()
}

impl Default for UnitCell {
    fn default() -> Self {
        Self::square()
    }
}

impl UnitCell {
    pub fn square() -> Self {
        Self::from_cell(LatticeCell::square())
    }
    pub fn honeycomb() -> Self {
        Self::from_cell(LatticeCell::honeycomb())
    }
    fn from_cell(kind: LatticeCell) -> Self {
        if kind.vectors.len() > 2 {
            return Self {
                kind,
                sublattices: Vec::new(),
                stars: Vec::new(),
                plaquettes: Vec::new(),
            };
        }
        let (edge_names, site_names) = (&kind.edge_labels, &kind.vertex_labels);
        let mut sublattices = Vec::new();
        let mut incidents = BTreeMap::<usize, Vec<_>>::new();
        let shift = |i: usize| {
            let d = &kind.bonds[i].shift;
            (
                d.first().copied().unwrap_or(0),
                d.get(1).copied().unwrap_or(0),
            )
        };
        for (i, b) in kind.bonds.iter().enumerate() {
            let name = edge_names
                .get(i)
                .map_or_else(|| SmolStr::new(format!("e{}", i + 1)), SmolStr::new);
            let (x, y) = shift(i);
            incidents
                .entry(b.source)
                .or_default()
                .push((CellOffset::new(0, 0), name.clone()));
            incidents
                .entry(b.target)
                .or_default()
                .push((CellOffset::new(-x, -y), name.clone()));
            sublattices.push(SublatticeSpec {
                name,
                first_row: (-y).max(0),
                last_row_offset: (-y).min(0),
                on_boundary_line: y == 0,
            });
        }
        let stars = incidents
            .into_iter()
            .map(|(i, mut incident)| {
                incident.sort_by_key(|(p, n)| (p.0[1], n.clone(), -p.0[0]));
                StarSpec {
                    name: site_names
                        .get(i)
                        .map_or_else(|| SmolStr::new(format!("v{}", i + 1)), SmolStr::new),
                    incident,
                }
            })
            .collect();
        let plaquettes = kind
            .faces
            .iter()
            .enumerate()
            .map(|(i, face)| {
                let (mut x, mut y) = (0, 0);
                let mut boundary = Vec::new();
                for &e in face {
                    let j = e.unsigned_abs() as usize - 1;
                    let (a, b) = shift(j);
                    if e < 0 {
                        x -= a;
                        y -= b
                    }
                    boundary.push((CellOffset::new(x, y), sublattices[j].name.clone()));
                    if e > 0 {
                        x += a;
                        y += b
                    }
                }
                let ymin = boundary.iter().map(|(p, _)| p.0[1]).min().unwrap_or(0);
                for (p, _) in &mut boundary {
                    p.0[1] -= ymin
                }
                boundary.sort();
                PlaquetteSpec {
                    name: if i == 0 {
                        "p".into()
                    } else {
                        SmolStr::new(format!("p{}", i + 1))
                    },
                    boundary,
                }
            })
            .collect();
        Self {
            kind,
            sublattices,
            stars,
            plaquettes,
        }
    }
}

/// Edge lattice with a declarative unit cell and row-based boundary regions.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Lattice {
    pub unit_cell: UnitCell,
    pub name: SmolStr,
    pub topology: Topology,
    pub circumference: Option<Extent>,
    pub height: Option<Extent>,
    pub bottom: Option<BoundaryEnd>,
    pub top: Option<BoundaryEnd>,
    /// Whether the lattice is a chain: one vertex per cell and no second direction.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub chain: bool,
    /// Nearest-neighbour bonds of a lattice with one vertex per cell, each once: the cell
    /// offset from one end to the other. Empty when the cell holds several vertices.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bonds: Vec<CellOffset>,
}

/// Distance of a region class from the bottom (`Ok(Some(d))`), the top (`Err(d)`), or bulk.
pub fn region_distance(class: u32) -> Option<Result<i32, i32>> {
    if class == BULK.0 {
        None
    } else if class % 2 == 1 {
        Some(Ok(((class - 1) / 2) as i32))
    } else {
        Some(Err(((class - 2) / 2) as i32))
    }
}

/// Horizontal and vertical reach of the model's templates, in unit cells.
pub struct Reach {
    /// Cells spanned by one perturbation operator.
    pub s_v: i64,
    /// Rows spanned by one perturbation operator, minus one.
    h_v: i64,
    /// Horizontal span of an `H₀` term (`max_x - min_x`), invariant under shifting the anchor.
    pub e_hx: i64,
    /// Rows an `H₀` term spans, minus one.
    e_hy: i64,
    d_bot: i64,
    d_top: i64,
}

impl Default for Reach {
    fn default() -> Self {
        Self {
            s_v: 1,
            h_v: 0,
            e_hx: 0,
            e_hy: 0,
            d_bot: 0,
            d_top: 0,
        }
    }
}
impl Reach {
    pub fn span(&self) -> i64 {
        (self.s_v - 1).max(self.h_v) + self.e_hx.max(self.e_hy)
    }
    pub fn include(
        &mut self,
        region: RegionClassId,
        offsets: impl Iterator<Item = CellOffset>,
        unperturbed: bool,
    ) {
        let Some((x0, x1, y0, y1)) = offsets
            .map(|p| (i64::from(p.0[0]), i64::from(p.0[1])))
            .map(|(x, y)| (x, x, y, y))
            .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1), a.2.min(b.2), a.3.max(b.3)))
        else {
            return;
        };
        if unperturbed {
            self.e_hx = self.e_hx.max(x1 - x0);
            self.e_hy = self.e_hy.max(y1 - y0);
        } else {
            self.s_v = self.s_v.max(x1 - x0 + 1);
            self.h_v = self.h_v.max(y1 - y0);
            match region_distance(region.0) {
                Some(Ok(d)) => self.d_bot = self.d_bot.max(i64::from(d) + y1.max(0)),
                Some(Err(d)) => self.d_top = self.d_top.max(i64::from(d) - y0.min(0)),
                None => {}
            }
        }
    }

    pub fn cells(&self, k: i64) -> i32 {
        i32::try_from(
            k.saturating_mul(self.s_v)
                .saturating_add(self.e_hx)
                .saturating_add(1)
                .max(3),
        )
        .unwrap_or(i32::MAX)
    }

    /// Cells one perturbation operator can move an excitation.
    pub fn hop(&self) -> i64 {
        self.s_v.saturating_sub(1).saturating_add(self.e_hx)
    }

    pub fn rows(&self, k: i64) -> i32 {
        let total = self
            .d_bot
            .saturating_add(self.d_top)
            .saturating_add(k.saturating_mul(self.h_v))
            .saturating_add(self.e_hy.saturating_mul(2))
            .saturating_add(2);
        i32::try_from(total.max(3)).unwrap_or(i32::MAX)
    }
}

impl Lattice {
    pub fn open_chain(&self) -> bool {
        self.chain && self.topology == Topology::Plane
    }

    pub fn symbolic_open_chain(&self) -> bool {
        self.open_chain() && matches!(self.circumference, Some(Extent::Symbol(_)))
    }

    pub fn open_chain_length(&self) -> Result<Option<i32>, String> {
        if !self.open_chain() {
            return Ok(None);
        }
        match self.circumference {
            Some(Extent::Fixed(n)) if n > 0 => Ok(Some(n)),
            Some(Extent::Symbol(_)) => Ok(None),
            _ => Err(
                "open-chain endpoint corrections require a positive numeric or symbolic length"
                    .into(),
            ),
        }
    }

    pub fn check_extent(&self, lc: i32, rows: Option<i32>) -> Result<(), String> {
        if self.open_chain_length()?.is_some() {
            return Ok(());
        }
        if let Some(Extent::Fixed(sites)) = self.circumference
            && sites < lc
        {
            return Err(format!(
                "a lattice of {sites} cells along its first direction: the clusters of this order span {lc} cells and wrap around it (declare the length as a symbol for the infinite lattice, or lower the order)"
            ));
        }
        if let (Some(rows), Some(Extent::Fixed(sites))) = (rows, &self.height)
            && *sites < rows
        {
            return Err(format!(
                "a lattice of {sites} rows: the clusters of this order span {rows} rows and wrap around it (declare the size as a symbol for the infinite lattice, or lower the order)"
            ));
        }
        Ok(())
    }
    pub fn check_connectivity(&self) -> Result<(), String> {
        if self.topology != Topology::Cylinder && self.bonds.is_empty() {
            return Err("no single-site translation template spans this graph with several sites per unit cell".into());
        }
        Ok(())
    }

    /// Build the lattice from the `given` declarations of a module.
    pub fn from_items<'a>(items: impl Iterator<Item = &'a Item>) -> Self {
        let mut lat = Self {
            name: SmolStr::new("Λ"),
            ..Self::default()
        };
        for item in items {
            let Item::Given(decl) = item else { continue };
            match &decl.identity {
                GivenIdentity::Lattice(spec) => {
                    if let Some(n) = decl.names.first() {
                        lat.name = n.clone();
                    }
                    lat.unit_cell = spec
                        .cell
                        .clone()
                        .map(|cell| UnitCell::from_cell(*cell))
                        .unwrap_or_default();
                    match &spec.geometry {
                        LatticeGeometry::Extended {
                            surface,
                            circumference,
                            height,
                            width,
                            length,
                            size,
                        } => {
                            lat.bonds = spec
                                .cell
                                .iter()
                                .filter(|c| c.vertices == 1 && c.vectors.len() <= 2)
                                .flat_map(|c| &c.bonds)
                                .map(|b| {
                                    CellOffset::new(
                                        b.shift[0],
                                        b.shift.get(1).copied().unwrap_or(0),
                                    )
                                })
                                .collect();
                            lat.topology = match surface {
                                Some(LatticeSurface::Torus) => Topology::Torus,
                                Some(LatticeSurface::Plane | LatticeSurface::HalfPlane) => {
                                    Topology::Plane
                                }
                                Some(LatticeSurface::Cylinder | LatticeSurface::Strip) | None => {
                                    Topology::Cylinder
                                }
                            };
                            lat.circumference = circumference
                                .clone()
                                .or_else(|| width.clone())
                                .or_else(|| length.clone());
                            lat.height = height.clone();
                            if let (Some(LatticeSurface::Torus), Some((along, across))) =
                                (surface, size)
                            {
                                lat.circumference.get_or_insert_with(|| along.clone());
                                lat.height.get_or_insert_with(|| across.clone());
                            }
                        }
                        LatticeGeometry::Cluster {
                            periodic,
                            shape,
                            size,
                            ..
                        } => {
                            lat.topology = match shape {
                                ClusterShape::Torus => Topology::Torus,
                                ClusterShape::Cylinder | ClusterShape::Strip => Topology::Cylinder,
                                _ if *periodic == Some(false) => Topology::Plane,
                                _ => Topology::Cylinder,
                            };
                            lat.chain = matches!(shape, ClusterShape::Chain | ClusterShape::Ring);
                            if lat.chain {
                                lat.bonds = vec![CellOffset::new(1, 0)];
                            }
                            lat.circumference = match size {
                                Some((length, None)) if lat.chain => Some(length.clone()),
                                Some((x, Some(_)))
                                    if matches!(
                                        shape,
                                        ClusterShape::Torus | ClusterShape::Cylinder
                                    ) =>
                                {
                                    Some(x.clone())
                                }
                                _ => None,
                            };
                            lat.height = size.as_ref().and_then(|(_, y)| y.clone());
                        }
                    }
                }
                GivenIdentity::Boundary {
                    termination,
                    dangling_edge_prefix,
                    dangling_cell_index,
                    position,
                    ..
                } => {
                    let Some(name) = decl.names.first() else {
                        continue;
                    };
                    let end = BoundaryEnd {
                        name: name.clone(),
                        termination: *termination,
                        dangling: dangling_edge_prefix.clone(),
                        cell_index: dangling_cell_index.clone(),
                    };
                    // `at y = 0` is the bottom end; any other stated row is the top end.
                    let bottom = position
                        .as_ref()
                        .is_none_or(|(axis, row)| *axis != Axis::Y || *row == Extent::Fixed(0));
                    if bottom {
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

    pub fn bulk_orbit(&self) -> bool {
        self.chain || self.topology != Topology::Cylinder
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

    /// The boundary whose declaration names its cells by `index` (`d_i` names them `i`).
    pub fn boundary_of_index(&self, index: &str) -> Option<&SmolStr> {
        [self.bottom.as_ref(), self.top.as_ref()]
            .into_iter()
            .flatten()
            .find(|b| b.cell_index.as_deref() == Some(index))
            .map(|b| &b.name)
    }

    /// Region class of a sublattice that exists on one boundary row only.
    pub fn region_of_label(&self, label: &str) -> Option<RegionClassId> {
        let label = site_of_label(label);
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
        let mut out: Vec<_> = self
            .unit_cell
            .sublattices
            .iter()
            .map(|s| s.name.clone())
            .collect();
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
        let label = site_of_label(label);
        self.unit_cell.sublattices.iter().any(|s| s.name == label)
            || self.region_of_label(label).is_some()
    }

    /// Whether the site `label` exists in row `y` of a reference strip of height `w`.
    pub fn site_exists(&self, label: &str, y: i32, w: i32) -> bool {
        let label = site_of_label(label);
        if let Some(spec) = self.unit_cell.sublattices.iter().find(|s| s.name == label) {
            return !self.open_y() || (spec.first_row..=w + spec.last_row_offset).contains(&y);
        }
        self.open_y()
            && match self.region_of_label(label) {
                Some(BOTTOM) => y == 0,
                Some(TOP) => y == w,
                _ => false,
            }
    }

    // ---------------------------------------------------------------------
    // Region classes
    // ---------------------------------------------------------------------

    /// Height of the reference strip for support radius `r_max`: every row closer than
    /// `r_max` to an open end is its own class, and at least one bulk row remains.
    pub fn ref_height(&self, r_max: i32) -> i32 {
        r_max.max(1).saturating_mul(2).saturating_add(1).max(3)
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

    fn build(axis: PauliAxis, sites: &[(CellOffset, SmolStr)]) -> PauliGrade {
        PauliGrade {
            factors: sites.iter().cloned().map(|site| (site, axis)).collect(),
        }
    }

    /// Star of the first vertex sublattice. Families on cells with several vertex
    /// sublattices (honeycomb A/B) are rejected with E0201 before reaching here.
    pub fn star(&self, axis: PauliAxis) -> BTreeMap<RegionClassId, PauliGrade> {
        self.unit_cell
            .stars
            .first()
            .and_then(|p| self.star_for(&p.name, axis))
            .unwrap_or_default()
    }

    /// Select a vertex sublattice, including both A and B of the honeycomb.
    pub fn star_for(
        &self,
        name: &str,
        axis: PauliAxis,
    ) -> Option<BTreeMap<RegionClassId, PauliGrade>> {
        let spec = self.unit_cell.stars.iter().find(|s| s.name == name)?;
        let mut result = BTreeMap::from([(BULK, Self::build(axis, &spec.incident))]);
        if self.open_y() {
            let w = self.ref_height(1);
            for (region, row, end) in [
                (BOTTOM, 0, self.bottom.as_ref()),
                (TOP, w, self.top.as_ref()),
            ] {
                let mut sites: Vec<_> = spec
                    .incident
                    .iter()
                    .filter(|(off, s)| self.site_exists(s, row + off.0[1], w))
                    .cloned()
                    .collect();
                if sites.len() < spec.incident.len()
                    && let Some(d) = Self::dangling(end)
                {
                    sites.push((CellOffset::new(0, 0), d.clone()));
                }
                result.insert(region, Self::build(axis, &sites));
            }
        }
        Some(result)
    }

    /// Boundary of the first plaquette sublattice.
    pub fn plaquette(&self, axis: PauliAxis) -> BTreeMap<RegionClassId, PauliGrade> {
        self.unit_cell
            .plaquettes
            .first()
            .and_then(|p| self.plaquette_for(&p.name, axis))
            .unwrap_or_default()
    }

    pub fn plaquette_for(
        &self,
        name: &str,
        axis: PauliAxis,
    ) -> Option<BTreeMap<RegionClassId, PauliGrade>> {
        let spec = self.unit_cell.plaquettes.iter().find(|p| p.name == name)?;
        Some(BTreeMap::from([(BULK, Self::build(axis, &spec.boundary))]))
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
            let row_i64 = i64::from(y) + i64::from(off.0[1]);
            let Ok(row) = i32::try_from(row_i64) else {
                return Err(IndexError::CrossesBoundary {
                    label: label.clone(),
                    row: if row_i64 < 0 { i32::MIN } else { i32::MAX },
                });
            };
            if !self.site_exists(label, row, w) {
                return Err(IndexError::CrossesBoundary {
                    label: label.clone(),
                    row,
                });
            }
        }
        Ok(())
    }

    /// Reject a declared periodic size not exceeding twice the support extent, where a
    /// template would overlap its own periodic image (the rule `T-Bdy` patches obey).
    pub fn check_self_overlap(&self, r_max: i32) -> Result<(), IndexError> {
        if self.periodic_x()
            && let Some(Extent::Fixed(size)) = self.circumference
            && i64::from(size) <= 2 * i64::from(r_max)
        {
            return Err(IndexError::SelfOverlap {
                extent: r_max,
                size,
            });
        }
        if !self.open_y()
            && let Some(Extent::Fixed(size)) = self.height
            && i64::from(size) <= 2 * i64::from(r_max)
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
            for spec in &self.unit_cell.sublattices {
                if spec.on_boundary_line && self.site_exists(&spec.name, y, w) {
                    out.push((x, y, spec.name.clone()));
                }
            }
            if let Some(d) = Self::dangling(end) {
                out.push((x, y, d.clone()));
            }
        }
        out
    }
}

/// Horizontal and vertical extent (in cells) of a set of templates.
pub fn extents<'a>(grades: impl Iterator<Item = &'a PauliGrade>) -> (i32, i32) {
    let (mut dx, mut dy) = (0i64, 0i64);
    for g in grades {
        let xs = g.factors.keys().map(|(off, _)| i64::from(off.0[0]));
        let ys = g.factors.keys().map(|(off, _)| i64::from(off.0[1]));
        if let (Some(lo), Some(hi)) = (xs.clone().min(), xs.max()) {
            dx = dx.max(hi - lo);
        }
        if let (Some(lo), Some(hi)) = (ys.clone().min(), ys.max()) {
            dy = dy.max(hi - lo);
        }
    }
    (
        i32::try_from(dx).unwrap_or(i32::MAX),
        i32::try_from(dy).unwrap_or(i32::MAX),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hir::{GivenDecl, GivenIdentity};
    use weyl_types::Kind;

    #[test]
    fn unit_cells_drive_stars_plaquettes_and_regions() {
        let square = UnitCell::square();
        assert_eq!(
            square.stars[0].incident,
            entries(&[(0, -1, "u"), (0, 0, "h"), (-1, 0, "h"), (0, 0, "u")])
        );
        assert_eq!(
            square.plaquettes[0].boundary,
            entries(&[(0, 0, "h"), (0, 0, "u"), (0, 1, "h"), (1, 0, "u")])
        );
        for topology in [Topology::Torus, Topology::Cylinder] {
            let lat = Lattice {
                unit_cell: UnitCell::honeycomb(),
                topology,
                ..Lattice::default()
            };
            assert_eq!(
                lat.edge_sublattices(),
                vec![SmolStr::new("x"), "y".into(), "z".into()]
            );
            for name in ["A", "B"] {
                let stars = lat.star_for(name, PauliAxis::X).unwrap();
                assert_eq!(stars[&BULK].factors.len(), 3);
                if topology == Topology::Cylinder {
                    assert_eq!(
                        stars[&BOTTOM].factors.len(),
                        if name == "A" { 2 } else { 3 }
                    );
                    assert_eq!(stars[&TOP].factors.len(), if name == "A" { 3 } else { 2 });
                    assert!(lat.check_placement(&stars[&BOTTOM], 0, 3).is_ok());
                    assert!(lat.check_placement(&stars[&TOP], 3, 3).is_ok());
                }
            }
            let p = lat.plaquette(PauliAxis::Z);
            assert_eq!(p[&BULK].factors.len(), 6);
            assert!(lat.check_placement(&p[&BULK], 0, 3).is_ok());
            assert_eq!(
                lat.region_classes(2).len(),
                if topology == Topology::Torus { 1 } else { 5 }
            );
            for (region, row) in lat.region_classes(2) {
                assert_eq!(lat.region_of_row(row, lat.ref_height(2), 2), region.id);
            }
            assert_eq!(lat.site_exists("z", 0, 3), topology == Topology::Torus);
            assert!(lat.site_exists("z", 3, 3));
            assert!(!lat.site_exists("h", 1, 3));
            let site = SiteExpr::Indexed {
                prefix: "z".into(),
                var: "i".into(),
                delta: -1,
            };
            assert_eq!(
                lat.reduce_site(&site).unwrap(),
                (CellOffset::new(-1, 0), "z".into())
            );
            assert!(lat.star_for("missing", PauliAxis::X).is_none());
            assert_eq!(lat.boundary_line_sites(false, 2, 3).len(), 4);
        }
        for surface in [LatticeSurface::Torus, LatticeSurface::Cylinder] {
            let items = [Item::Given(GivenDecl {
                names: vec!["Λ".into()],
                kind: Kind::Lattice,
                identity: GivenIdentity::Lattice(extended(
                    LatticeCell::honeycomb(),
                    surface,
                    None,
                    None,
                )),
            })];
            assert_eq!(
                Lattice::from_items(items.iter()).unit_cell.kind,
                LatticeCell::honeycomb()
            );
        }
        let cubic_items = [Item::Given(GivenDecl {
            names: vec!["Λ".into()],
            kind: Kind::Lattice,
            identity: GivenIdentity::Lattice(extended(
                LatticeCell::library("cubic"),
                LatticeSurface::Plane,
                None,
                None,
            )),
        })];
        let cubic = Lattice::from_items(cubic_items.iter());
        assert!(cubic.unit_cell.sublattices.is_empty());
        assert!(cubic.unit_cell.stars.is_empty());
        assert!(cubic.unit_cell.plaquettes.is_empty());
        assert!(cubic.bonds.is_empty());
        assert!(cubic.star_for("v", PauliAxis::X).is_none());
        assert!(cubic.plaquette_for("p", PauliAxis::Z).is_none());
    }

    fn extended(
        cell: LatticeCell,
        surface: LatticeSurface,
        circumference: Option<Extent>,
        height: Option<Extent>,
    ) -> crate::hir::LatticeSpec {
        crate::hir::LatticeSpec {
            oriented: false,
            cell: Some(Box::new(cell)),
            geometry: LatticeGeometry::Extended {
                surface: Some(surface),
                circumference,
                height,
                width: None,
                length: None,
                size: None,
            },
            basis: None,
            constant: None,
        }
    }

    fn cylinder() -> Lattice {
        let items = [
            Item::Given(GivenDecl {
                names: vec![SmolStr::new("Λ")],
                kind: Kind::Lattice,
                identity: GivenIdentity::Lattice(extended(
                    LatticeCell::square(),
                    LatticeSurface::Cylinder,
                    Some(Extent::Symbol("L".into())),
                    Some(Extent::Symbol("W".into())),
                )),
            }),
            Item::Given(GivenDecl {
                names: vec![SmolStr::new("∂Λ")],
                kind: Kind::SiteSet,
                identity: GivenIdentity::Boundary {
                    host: SmolStr::new("Λ"),
                    termination: BoundaryTermination::Rough,
                    dangling_edge_prefix: Some(SmolStr::new("d")),
                    dangling_cell_index: Some(SmolStr::new("i")),
                    position: Some((Axis::Y, Extent::Fixed(0))),
                },
            }),
            Item::Given(GivenDecl {
                names: vec![SmolStr::new("∂top")],
                kind: Kind::SiteSet,
                identity: GivenIdentity::Boundary {
                    host: SmolStr::new("Λ"),
                    termination: BoundaryTermination::Smooth,
                    dangling_edge_prefix: None,
                    dangling_cell_index: None,
                    position: Some((Axis::Y, Extent::Symbol("W".into()))),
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
