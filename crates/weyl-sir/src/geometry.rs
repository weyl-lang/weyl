use crate::hir::Extent;
use crate::hir::{Bond, ClusterShape, LatticeCell, LatticeGeometry, LatticeSpec, LatticeSurface};
use smol_str::SmolStr;
use std::sync::LazyLock;
use weyl_syntax::{
    FileId,
    ast::{self, Geometry, Given},
};

static CELLS: LazyLock<Vec<LatticeCell>> = LazyLock::new(|| {
    let parsed = weyl_syntax::parse(include_str!("cells.weyl"), FileId(0));
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    parsed
        .syntax()
        .children()
        .iter()
        .filter_map(|stmt| {
            let parts = stmt.children();
            let name = parts
                .iter()
                .find(|n| n.kind() == weyl_syntax::SyntaxKind::NameList)?;
            let data = parts
                .iter()
                .find_map(|n| ast::given_production(n).and_then(|p| ast::given(&p)))?;
            let Given::Geometry(g) = data else {
                return None;
            };
            Some(LatticeCell::declared(ast::spelled(name), g).unwrap())
        })
        .collect()
});

impl LatticeCell {
    pub fn library(name: &str) -> Self {
        CELLS
            .iter()
            .find(|c| c.name == name)
            .expect("declared library cell")
            .clone()
    }
    pub fn square() -> Self {
        Self::library("square")
    }
    pub fn honeycomb() -> Self {
        Self::library("honeycomb")
    }

    pub fn declared(name: SmolStr, g: Geometry) -> Result<Self, &'static str> {
        let rank = g.vectors.len();
        if g.surface.is_some() && rank != 2 {
            return Err("a torus or cylinder needs two primitive vectors");
        }
        let vertices = match g.vertices {
            Some(n) if n > 0 => n as usize,
            Some(_) => return Err("a graph needs at least one vertex"),
            None => g.sites.len(),
        };
        if rank > 0 {
            let dim = g.vectors[0].len();
            if rank > 3 || dim < rank || g.vectors.iter().chain(&g.sites).any(|v| v.len() != dim) {
                return Err(
                    "expected one to three primitive vectors and sites of the same coordinate dimension",
                );
            }
            let mut basis = g
                .vectors
                .iter()
                .map(|v| v.iter().map(|x| i128::from(*x)).collect::<Vec<_>>())
                .collect::<Vec<_>>();
            for i in 0..rank {
                let (head, tail) = basis[i..].split_first_mut().unwrap();
                let Some(p) = head.iter().position(|x| *x != 0) else {
                    return Err("primitive vectors must be linearly independent");
                };
                for row in tail {
                    let b = row[p];
                    for (v, a) in row.iter_mut().zip(head.iter()) {
                        *v = *v * head[p] - b * a;
                    }
                }
            }
            if !g.patch.is_empty() && (g.patch.len() != rank || g.patch.iter().any(|n| *n <= 0)) {
                return Err("a patch needs a positive extent per primitive vector");
            }
        }
        for (labels, count) in [
            (&g.vertex_labels, vertices),
            (&g.edge_labels, g.bonds.len()),
        ] {
            if !labels.is_empty()
                && (labels.len() != count
                    || labels
                        .iter()
                        .collect::<std::collections::BTreeSet<_>>()
                        .len()
                        != count)
            {
                return Err("expected distinct labels for each declared orbit");
            }
        }
        let vertex = |n: i32| {
            if n >= 1 && n as usize <= vertices {
                Ok(n as usize - 1)
            } else {
                Err("vertex outside the declared site set")
            }
        };
        let mut bonds = Vec::new();
        for row in g.bonds {
            if row.len() != rank + 2 {
                return Err("a bond needs two endpoints and one displacement per primitive vector");
            }
            let (source, target) = (vertex(row[0])?, vertex(row[1])?);
            let shift = row[2..].to_vec();
            if source == target && shift.iter().all(|d| *d == 0) {
                return Err("a bond must have distinct endpoints");
            }
            bonds.push(Bond {
                source,
                target,
                shift,
            });
        }
        for face in &g.faces {
            let mut start = None;
            let mut last = None;
            let mut displacement = vec![0i64; rank];
            for &e in face {
                let bond = bonds
                    .get((e.unsigned_abs() as usize).wrapping_sub(1))
                    .ok_or("face references an unknown edge")?;
                let (a, b) = if e > 0 {
                    (bond.source, bond.target)
                } else {
                    (bond.target, bond.source)
                };
                if last.is_some_and(|v| v != a) {
                    return Err("face edges must form a walk");
                }
                start.get_or_insert(a);
                last = Some(b);
                for (d, &x) in displacement.iter_mut().zip(&bond.shift) {
                    *d += i64::from(e.signum() * x);
                }
            }
            if start != last || displacement.iter().any(|&x| x != 0) {
                return Err("face boundary must close");
            }
        }
        let indices = |row: Vec<i32>| row.into_iter().map(vertex).collect::<Result<Vec<_>, _>>();
        let hyperedges = g
            .hyperedges
            .into_iter()
            .map(indices)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            name,
            vertex_labels: g.vertex_labels,
            edge_labels: g.edge_labels,
            vectors: g.vectors,
            positions: g.sites,
            vertices,
            bonds,
            faces: g.faces,
            hyperedges,
            boundary: indices(g.boundary)?,
            patch: g.patch,
        })
    }

    pub fn spec(self, surface: Option<ast::PatchSurface>) -> LatticeSpec {
        let geometry = if self.vectors.is_empty() || !self.patch.is_empty() {
            LatticeGeometry::Cluster {
                periodic: Some(matches!(surface, Some(ast::PatchSurface::Torus))),
                shape: match surface {
                    None => ClusterShape::Patch,
                    Some(ast::PatchSurface::Torus) => ClusterShape::Torus,
                    Some(ast::PatchSurface::Cylinder) => ClusterShape::Cylinder,
                },
                size: Some((
                    Extent::Fixed(self.patch.first().copied().unwrap_or(1)),
                    Some(Extent::Fixed(self.patch.get(1).copied().unwrap_or(1))),
                )),
                in_cells: true,
            }
        } else {
            LatticeGeometry::Extended {
                surface: Some(LatticeSurface::Plane),
                circumference: None,
                height: None,
                width: None,
                length: None,
                size: None,
            }
        };
        LatticeSpec {
            oriented: false,
            cell: Some(Box::new(self)),
            geometry,
            basis: None,
            constant: None,
        }
    }

    pub fn point_group(&self) -> Vec<weyl_rep::crystal::Symmetry> {
        let edges = self.bonds.iter().map(|b| {
            let mut v = [0; 3];
            v[..b.shift.len()].copy_from_slice(&b.shift);
            (b.source as u32, b.target as u32, v)
        });
        let group = weyl_rep::crystal::point_group(self.vertices as u32, self.vectors.len(), edges);
        if !self.vectors.is_empty() {
            return group;
        }
        let canonical = |sites: &[usize]| {
            sites
                .iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>()
        };
        let boundary = canonical(&self.boundary);
        let hyperedges: std::collections::BTreeSet<_> =
            self.hyperedges.iter().map(|v| canonical(v)).collect();
        let directed: std::collections::BTreeSet<_> =
            self.bonds.iter().map(|b| (b.source, b.target)).collect();
        group
            .into_iter()
            .filter(|g| {
                let image = |&i: &usize| g.images[i].1 as usize;
                boundary.iter().all(|i| boundary.contains(&image(i)))
                    && directed
                        .iter()
                        .all(|(a, b)| directed.contains(&(image(a), image(b))))
                    && hyperedges.iter().all(|e| {
                        hyperedges.contains(
                            &e.iter()
                                .map(image)
                                .collect::<std::collections::BTreeSet<_>>(),
                        )
                    })
            })
            .collect()
    }

    pub fn pairs(&self, dims: [i64; 3], periodic: [bool; 3]) -> Vec<(i64, i64)> {
        let mut out = std::collections::BTreeSet::new();
        let count = self.vertices as i64;
        for origin in 0..dims.iter().product() {
            for bond in &self.bonds {
                let mut target = origin;
                let mut stride = 1;
                let mut inside = true;
                for (axis, &shift) in bond.shift.iter().enumerate() {
                    let n = dims[axis];
                    let x = origin / stride % n;
                    let y = x + i64::from(shift);
                    if !periodic[axis] && !(0..n).contains(&y) {
                        inside = false;
                        break;
                    }
                    target += (y.rem_euclid(n) - x) * stride;
                    stride *= n;
                }
                let a = 1 + origin * count + bond.source as i64;
                let b = 1 + target * count + bond.target as i64;
                if inside && a != b {
                    out.insert((a.min(b), a.max(b)));
                }
            }
        }
        out.into_iter().collect()
    }
}

impl LatticeSpec {
    pub fn trivalent_torus(&self) -> Option<(Option<Extent>, Option<Extent>)> {
        let cell = self.cell.as_ref()?;
        let ([a, _, _], [face]) = (cell.bonds.as_slice(), cell.faces.as_slice()) else {
            return None;
        };
        if cell.vertices != 2
            || cell.vectors.len() != 2
            || !cell.boundary.is_empty()
            || !cell.hyperedges.is_empty()
            || cell
                .bonds
                .iter()
                .any(|e| e.source != a.source || e.target != a.target || e.source == e.target)
            || face.len() != 6
            || !(1..=3).all(|e| face.contains(&e) && face.contains(&-e))
            || (0..6).any(|i| face[i] == -face[(i + 1) % 6])
        {
            return None;
        }
        let v = |i: usize, j: usize| i64::from(cell.bonds[i].shift[j]) - i64::from(a.shift[j]);
        if (i128::from(v(1, 0)) * i128::from(v(2, 1)) - i128::from(v(1, 1)) * i128::from(v(2, 0)))
            .abs()
            != 1
        {
            return None;
        }
        match &self.geometry {
            LatticeGeometry::Extended {
                surface: Some(LatticeSurface::Torus),
                circumference,
                height,
                ..
            } => Some((circumference.clone(), height.clone())),
            LatticeGeometry::Cluster {
                shape: ClusterShape::Torus,
                size: Some((x, y)),
                ..
            } => Some((Some(x.clone()), y.clone())),
            _ => None,
        }
    }
    pub fn coordinates(&self) -> Option<Vec<[i64; 3]>> {
        let cell = self.cell.as_ref()?;
        if cell.vectors.is_empty() || cell.vectors[0].len() > 3 {
            return None;
        }
        let LatticeGeometry::Cluster {
            size: Some((Extent::Fixed(x), Some(Extent::Fixed(y)))),
            ..
        } = self.geometry
        else {
            return None;
        };
        let dims = [x, y, cell.patch.get(2).copied().unwrap_or(1)];
        let mut points = Vec::new();
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    for r in &cell.positions {
                        let mut p = [0; 3];
                        for (j, &v) in r.iter().enumerate() {
                            p[j] = i64::from(v);
                            for (a, b) in [x, y, z].iter().zip(&cell.vectors) {
                                p[j] += i64::from(*a) * i64::from(b[j])
                            }
                        }
                        points.push(p)
                    }
                }
            }
        }
        Some(points)
    }
}
