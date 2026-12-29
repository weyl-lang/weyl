//! `given` declarations, read from the production tree of each description.
use smol_str::SmolStr;
use weyl_num::Rational;
use weyl_syntax::ast::term::{self, Term};
use weyl_syntax::ast::{self, Given, PhysicalClause};
use weyl_syntax::{DiagCode, Diagnostic, Span, SyntaxElement, SyntaxKind, SyntaxNode, TokenKind};
use weyl_types::{
    CovTy, FunctionalTy, FusionCatRef, Kind, Quantity, ResponsePart, Slot, TensorTy, Ty,
};

use super::symmetry::{DeclaredState, TensorQuantity, axis_of};
use super::{Elaborator, IndexedFermion, SiteIndex, action, compact_atom_name, states, strict};
use crate::hir::{
    BoundaryTermination, CellSet, ClusterShape, Detector, Excitation, FSymbolEntry, GivenDecl,
    GivenIdentity, HirModule, Item, LatticeCell, LatticeConstant, LatticeGeometry, LatticeSpec,
    ResponseSpec, SiteSet,
};
use crate::lattice::Extent;

fn declared_names(list: &SyntaxNode) -> Vec<SmolStr> {
    let mut names = Vec::new();
    for elem in list.significant_children() {
        match elem {
            SyntaxElement::Node(n) => {
                let s = compact_atom_name(&n);
                if !s.is_empty() {
                    names.push(SmolStr::new(s));
                }
            }
            SyntaxElement::Token(t) if t.kind() == TokenKind::Ident => {
                names.push(SmolStr::new(t.text()));
            }
            SyntaxElement::Token(_) => {}
        }
    }
    names
}

fn extent(extent: ast::Extent) -> Result<Extent, String> {
    match extent {
        ast::Extent::Fixed(written) => written.parse().map(Extent::Fixed).map_err(|_| {
            format!(
                "the size `{written}` is not a whole number up to {}",
                i32::MAX
            )
        }),
        ast::Extent::Symbol(name) => Ok(Extent::Symbol(name)),
    }
}

fn cluster_spec(cluster: ast::Cluster) -> Result<LatticeSpec, String> {
    let (shape, cell) = match cluster.shape {
        ast::ClusterShape::Chain => (ClusterShape::Chain, None),
        ast::ClusterShape::Ring => (ClusterShape::Ring, None),
        ast::ClusterShape::Dimer => (ClusterShape::Dimer, None),
        ast::ClusterShape::Trimer => (ClusterShape::Trimer, None),
        ast::ClusterShape::Tetramer => (ClusterShape::Tetramer, None),
        ast::ClusterShape::Patch(cell) => (ClusterShape::Patch, Some(cell)),
        ast::ClusterShape::Cylinder(cell) => (ClusterShape::Cylinder, Some(cell)),
        ast::ClusterShape::Torus(cell) => (ClusterShape::Torus, Some(cell)),
        ast::ClusterShape::Strip(cell) => (ClusterShape::Strip, Some(cell)),
    };
    let size = match cluster.size {
        Some((x, y)) => Some((extent(x)?, y.map(extent).transpose()?)),
        None => None,
    };
    Ok(LatticeSpec {
        oriented: false,
        cell: cell.map(LatticeCell::library).map(Box::new),
        geometry: LatticeGeometry::Cluster {
            periodic: cluster.periodic,
            shape,
            size,
            in_cells: cluster.in_cells,
        },
        basis: None,
        constant: None,
    })
}

fn number_text(number: &ast::Number) -> SmolStr {
    let sign = if number.negative { "−" } else { "" };
    match &number.denominator {
        Some(denominator) => SmolStr::new(format!("{sign}{}/{denominator}", number.numerator)),
        None => SmolStr::new(format!("{sign}{}", number.numerator)),
    }
}

fn rational(number: &ast::Number) -> Option<Rational> {
    let numerator: i64 = number.numerator.parse().ok()?;
    let denominator: i64 = match &number.denominator {
        Some(denominator) => denominator.parse().ok()?,
        None => 1,
    };
    let sign = if number.negative { -1 } else { 1 };
    Rational::new_i64(sign * numerator, denominator).ok()
}

/// A written number as the rational it denotes: `1/5`, `0.2`.
fn exact_number(written: &str) -> Option<Rational> {
    if let Ok(value) = written.parse() {
        return Some(value);
    }
    let (whole, fraction) = written.split_once('.')?;
    let digits: Rational = format!("{whole}{fraction}").parse().ok()?;
    let denominator: Rational = format!("1{}", "0".repeat(fraction.len())).parse().ok()?;
    Some(&digits / &denominator)
}

fn group_factors(group: &ast::GroupExpr) -> Vec<SmolStr> {
    group
        .factors
        .iter()
        .map(|factor| match factor.as_str() {
            "Z2" => SmolStr::new("ℤ₂"),
            written => SmolStr::new(written),
        })
        .collect()
}

fn response_part(parts: &[ast::ResponsePart]) -> Option<ResponsePart> {
    parts.last().map(|part| match part {
        ast::ResponsePart::TimeOdd => ResponsePart::TOdd,
        ast::ResponsePart::TimeEven => ResponsePart::TEven,
    })
}

/// The tensor a labelled expectation value or conductivity is, and the indices its
/// label fixes (the `z` of a `z-spin conductivity`).
fn labelled_quantity(label: ast::Quantity) -> (Quantity, Vec<(usize, u8)>) {
    match label {
        ast::Quantity::SpinConductivity(axis) => (
            Quantity::spin_conductivity(),
            axis.and_then(axis_of).into_iter().enumerate().collect(),
        ),
        ast::Quantity::Conductivity => (Quantity::conductivity(), Vec::new()),
        ast::Quantity::Magnetization
        | ast::Quantity::SpinDensity
        | ast::Quantity::SpinPolarization => (Quantity::Expectation(TensorTy::spin()), Vec::new()),
        ast::Quantity::ElectricPolarization => (
            Quantity::Expectation(TensorTy::new([Slot::Polar])),
            Vec::new(),
        ),
        ast::Quantity::OrbitalMoment => (
            Quantity::Expectation(TensorTy::new([Slot::Axial])),
            Vec::new(),
        ),
    }
}

impl IndexedFermion {
    /// `c_{kσ} : fermion, k ∈ BZ(Λ), σ ∈ {↑, ↓}`: the base name `c`, the field, and the
    /// set its coordinate runs over.
    fn declared(
        name: &str,
        bindings: &[ast::IndexBinding],
        module: &HirModule,
    ) -> Option<(SmolStr, Self, SiteSet)> {
        let mut momentum: Option<(SmolStr, SiteSet)> = None;
        let mut site: Option<(SiteIndex, SiteSet)> = None;
        let mut internal: Option<(SmolStr, Vec<SmolStr>)> = None;
        for binding in bindings {
            match &binding.domain {
                ast::IndexDomain::Sites(set) => {
                    let set = set.clone();
                    if set.cells == Some(CellSet::Zone) {
                        if module.symbols.get(&set.lattice)?.kind != Kind::Lattice
                            || momentum.replace((binding.var.clone(), set)).is_some()
                        {
                            return None;
                        }
                        continue;
                    }
                    let symbol = module.symbols.get(set.site_host()?)?;
                    let Item::Given(GivenDecl {
                        identity: GivenIdentity::Lattice(spec),
                        ..
                    }) = &module.items[symbol.item]
                    else {
                        return None;
                    };
                    let basis = spec.basis.clone().unwrap_or_default();
                    let valid = basis.len() <= 3
                        && basis
                            .iter()
                            .enumerate()
                            .all(|(i, v)| !v.is_empty() && !basis[..i].contains(v));
                    let index = SiteIndex {
                        var: binding.var.clone(),
                        domain: SmolStr::new(set.to_string()),
                        basis,
                    };
                    if !valid || site.replace((index, set)).is_some() {
                        return None;
                    }
                }
                ast::IndexDomain::Labels(labels) => {
                    if labels.is_empty()
                        || internal
                            .replace((binding.var.clone(), labels.clone()))
                            .is_some()
                    {
                        return None;
                    }
                }
            }
        }
        let (coordinate, zone, on_sites) = match (&site, &momentum) {
            (Some((index, set)), dual) => {
                let zone = SiteSet::new(CellSet::Zone, set.lattice.clone());
                if dual.as_ref().is_some_and(|(_, written)| *written != zone) {
                    return None;
                }
                (index.var.clone(), zone, set.clone())
            }
            (None, Some((k, zone))) => (k.clone(), zone.clone(), zone.clone()),
            (None, None) => return None,
        };
        let written = term::read(name);
        let (base, sub) = written.subscripted()?;
        let sub: Vec<String> = sub.iter().map(Term::spelled).collect();
        let label = internal.as_ref().map(|(v, _)| v.as_str());
        let written = match (sub.as_slice(), label) {
            ([one], label) => *one == format!("{coordinate}{}", label.unwrap_or("")),
            ([k, v], Some(label)) => *k == coordinate.as_str() && v == label,
            _ => false,
        };
        if !written {
            return None;
        }
        let (internal, labels) = match internal {
            Some((v, labels)) => (Some(v), labels),
            None => (None, Vec::new()),
        };
        Some((
            SmolStr::new(base),
            Self {
                momentum: momentum.map(|(k, _)| k),
                site: site.map(|(index, _)| index),
                zone: SmolStr::new(zone.to_string()),
                internal,
                labels,
            },
            on_sites,
        ))
    }
}

impl Elaborator {
    /// The declarations of one `given` statement, one item for each `names : description`.
    pub(super) fn collect_given(&mut self, stmt: &SyntaxNode) -> Vec<Item> {
        let span = stmt.span(self.file);
        let mut items = Vec::new();
        let mut names = Vec::new();
        let mut pending = false;
        for child in stmt.children() {
            match child.kind() {
                SyntaxKind::NameList => {
                    if pending {
                        items.push(Item::Given(GivenDecl {
                            names: std::mem::take(&mut names),
                            kind: Kind::Real,
                            identity: GivenIdentity::Unrecognized,
                        }));
                    }
                    names = declared_names(&child);
                    pending = true;
                }
                SyntaxKind::TypeDesc => {
                    let mut declared = std::mem::take(&mut names);
                    pending = false;
                    let (kind, identity) =
                        match ast::given_production(&child).and_then(|decl| ast::given(&decl)) {
                            Some(given) => self.given_identity(&mut declared, given, &child, span),
                            None => (Kind::Real, GivenIdentity::Unrecognized),
                        };
                    items.push(Item::Given(GivenDecl {
                        names: declared,
                        kind,
                        identity,
                    }));
                }
                _ => {}
            }
        }
        if pending || items.is_empty() {
            items.push(Item::Given(GivenDecl {
                names,
                kind: Kind::Real,
                identity: GivenIdentity::Unrecognized,
            }));
        }
        items
    }

    fn lattice_spec(&self, lattice: ast::Lattice) -> Result<LatticeSpec, String> {
        let size = match lattice.size {
            Some((l, m)) => Some((extent(l)?, extent(m)?)),
            None => None,
        };
        Ok(LatticeSpec {
            oriented: lattice.oriented,
            cell: Some(Box::new(LatticeCell::library(lattice.cell))),
            geometry: LatticeGeometry::Extended {
                surface: lattice.topology,
                circumference: lattice.circumference.map(extent).transpose()?,
                height: lattice.height.map(extent).transpose()?,
                width: lattice.width.map(extent).transpose()?,
                length: lattice.length.map(extent).transpose()?,
                size,
            },
            basis: lattice.basis,
            constant: lattice.constant.map(|constant| LatticeConstant {
                strict: strict::physical_identity(&constant.quantity, &self.index_registry).strict,
                name: constant.name,
            }),
        })
    }

    fn geometry_identity(
        &mut self,
        kind: Kind,
        identity: Result<GivenIdentity, String>,
        span: Span,
    ) -> (Kind, GivenIdentity) {
        let identity = identity.unwrap_or_else(|message| {
            self.diagnostics.push(
                Diagnostic::error(DiagCode::E0002, message)
                    .with_primary_label(span, "invalid geometry"),
            );
            GivenIdentity::Unrecognized
        });
        (kind, identity)
    }

    fn default_sites(&self) -> SiteSet {
        match self.declared_lattice() {
            Some(lattice) => SiteSet::new(CellSet::Vertices, lattice),
            None => SiteSet {
                cells: None,
                lattice: SmolStr::default(),
            },
        }
    }

    fn field_identity(
        &mut self,
        names: &[SmolStr],
        field: ast::Field,
        span: Span,
    ) -> (Kind, GivenIdentity) {
        let name = names.first().cloned().unwrap_or_default();
        let written = field.sites.clone();
        let mut clauses = Vec::new();
        if let Some(label) = &field.spin {
            clauses.push(PhysicalClause::Spin {
                label: label.clone(),
                vector: None,
            });
        }
        clauses.extend(field.clauses.iter().cloned());
        let particle = matches!(
            field.species,
            Some(ast::Species::Fermion | ast::Species::Boson | ast::Species::Majorana)
        );
        let vector = field.clauses.iter().any(|clause| {
            matches!(
                clause,
                PhysicalClause::Vector(_)
                    | PhysicalClause::Spin {
                        vector: Some(_),
                        ..
                    }
            )
        });
        if field.species == Some(ast::Species::Parafermion) {
            let max = weyl_canonical::MAX_PARAFERMION_ORDER;
            let n = field
                .order
                .filter(|n| (2..=max).contains(n))
                .unwrap_or_else(|| {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0101,
                            format!(
                                "`{name}`: a parafermion field needs its ℤ_N order, 2 ≤ N ≤ {max}"
                            ),
                        )
                        .with_primary_label(span, "order missing or out of range")
                        .with_help("write e.g. `given χ : ℤ_3 parafermion on vertices(Λ)`"),
                    );
                    3
                });
            let on_sites = written.unwrap_or_else(|| SiteSet::new(CellSet::Vertices, "Λ"));
            return (
                Kind::Algebra,
                GivenIdentity::ParafermionField { on_sites, n },
            );
        }
        let spin = field
            .spin
            .as_ref()
            .filter(|_| !particle && !vector)
            .map(|label| (label, label.two_s()));
        if let Some((label, two_s)) = spin.filter(|(_, two_s)| *two_s != Some(1)) {
            let two_s = two_s.unwrap_or_else(|| {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!(
                            "`{name}`: `spin-{}` is not a spin; S is a positive integer or half-integer",
                            label.0
                        ),
                    )
                    .with_primary_label(span, "unsupported spin label")
                    .with_help("write e.g. `spin-1` or `spin-3/2`"),
                );
                2
            });
            let max = weyl_canonical::MAX_TWO_S;
            let two_s = if two_s > max {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!(
                            "`{name}`: spin S = {} exceeds the largest supported S = {}",
                            if two_s % 2 == 0 {
                                format!("{}", two_s / 2)
                            } else {
                                format!("{two_s}/2")
                            },
                            max / 2
                        ),
                    )
                    .with_primary_label(span, "spin out of range"),
                );
                max
            } else {
                two_s
            };
            return (
                Kind::Algebra,
                GivenIdentity::SpinField {
                    on_sites: written.unwrap_or_else(|| SiteSet::new(CellSet::Vertices, "Λ")),
                    two_s,
                    identity: strict::physical_identity(&clauses, &self.index_registry).strict,
                },
            );
        }
        match field.species {
            Some(ast::Species::Boson) => {
                let max_occupation = match &field.max_occupation {
                    None => None,
                    Some(raw) => match raw.parse::<u16>() {
                        Ok(n @ 1..=256) => Some(n),
                        _ => {
                            self.diagnostics.push(
                                Diagnostic::error(
                                    DiagCode::E0412,
                                    format!(
                                        "`{name}`: boson `max occupation {raw}` must be an integer between 1 and 256"
                                    ),
                                )
                                .with_primary_label(span, "invalid occupation cutoff")
                                .with_help("write e.g. `with max occupation 2`"),
                            );
                            None
                        }
                    },
                };
                (
                    Kind::Algebra,
                    GivenIdentity::BosonField {
                        on_sites: written.unwrap_or_else(|| self.default_sites()),
                        max_occupation,
                    },
                )
            }
            Some(ast::Species::Majorana) => (
                Kind::Algebra,
                GivenIdentity::MajoranaField {
                    on_sites: written.unwrap_or_else(|| self.default_sites()),
                },
            ),
            Some(ast::Species::Fermion) => (
                Kind::Algebra,
                GivenIdentity::FermionField {
                    on_sites: written.unwrap_or_else(|| self.default_sites()),
                },
            ),
            species if species == Some(ast::Species::Qubit) || spin.is_some() => {
                if self.primary_qubit.is_none() {
                    self.primary_qubit = names.first().cloned();
                }
                (
                    Kind::Algebra,
                    GivenIdentity::QubitField {
                        on_sites: written.unwrap_or_else(|| SiteSet::new(CellSet::Edges, "Λ")),
                        identity: strict::physical_identity(&clauses, &self.index_registry).strict,
                    },
                )
            }
            _ => self.physical_identity(&clauses, None, span),
        }
    }

    fn physical_identity(
        &mut self,
        clauses: &[PhysicalClause],
        declared: Option<ast::Uncertainty>,
        span: Span,
    ) -> (Kind, GivenIdentity) {
        let parsed = strict::physical_identity(clauses, &self.index_registry);
        let Some(strict) = parsed.strict else {
            if let [PhysicalClause::Quantity { text, .. }] = clauses {
                let label = text.split_whitespace().collect::<Vec<_>>().join(" ");
                if states::is_physical_observable(&label) {
                    return (
                        Kind::Real,
                        GivenIdentity::Observable {
                            label: label.into(),
                        },
                    );
                }
            }
            return (Kind::Real, GivenIdentity::Unrecognized);
        };
        for unknown in parsed.unknown_clauses {
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0101,
                    format!(
                        "unrecognized physical identity clause `{unknown}` in `given` declaration"
                    ),
                )
                .with_primary_label(span, format!("unknown modifier `{unknown}`")),
            );
        }
        (
            Kind::Real,
            GivenIdentity::Physical {
                strict,
                uncertainty: declared,
            },
        )
    }

    fn given_identity(
        &mut self,
        names: &mut [SmolStr],
        given: Given,
        description: &SyntaxNode,
        span: Span,
    ) -> (Kind, GivenIdentity) {
        let name = names.first().cloned().unwrap_or_default();
        match given {
            Given::Space(space, sites) => match weyl_types::space::FiniteSpace::declare(&space) {
                Ok(family) => {
                    for field in names {
                        self.module.spaces.insert(field.clone(), family.clone());
                    }
                    (
                        Kind::Algebra,
                        GivenIdentity::SpaceField {
                            on_sites: sites,
                            space,
                        },
                    )
                }
                Err(e) => {
                    self.diagnostics.push(
                        Diagnostic::error(DiagCode::E0101, e)
                            .with_primary_label(span, "invalid local representation"),
                    );
                    (Kind::Real, GivenIdentity::Unrecognized)
                }
            },
            Given::Geometry(data) => {
                let surface = data.surface.clone();
                let identity = LatticeCell::declared(name, data)
                    .map(|cell| GivenIdentity::Lattice(cell.spec(surface)))
                    .map_err(String::from);
                self.geometry_identity(Kind::Lattice, identity, span)
            }
            Given::Lattice(lattice) => {
                let identity = self.lattice_spec(lattice).map(GivenIdentity::Lattice);
                self.geometry_identity(Kind::Lattice, identity, span)
            }
            Given::Cluster(cluster) => {
                let identity = cluster_spec(cluster).map(GivenIdentity::Lattice);
                self.geometry_identity(Kind::Lattice, identity, span)
            }
            Given::Boundary(boundary) => {
                let host = Some(boundary.host)
                    .filter(|host| !host.is_empty())
                    .or_else(|| self.declared_lattice())
                    .unwrap_or_default();
                let (dangling_edge_prefix, dangling_cell_index) = match boundary.dangling {
                    Some((prefix, cell)) => (Some(prefix), cell),
                    None => (None, None),
                };
                let position = boundary
                    .position
                    .map(|(axis, row)| extent(row).map(|row| (axis, row)))
                    .transpose();
                let identity = position.map(|position| GivenIdentity::Boundary {
                    host,
                    termination: if boundary.smooth {
                        BoundaryTermination::Smooth
                    } else {
                        BoundaryTermination::Rough
                    },
                    dangling_edge_prefix,
                    dangling_cell_index,
                    position,
                });
                self.geometry_identity(Kind::SiteSet, identity, span)
            }
            Given::Field(field) => self.field_identity(names, field, span),
            Given::IndexedField(bindings) => {
                let fields = names
                    .iter()
                    .map(|name| IndexedFermion::declared(name, &bindings, &self.module))
                    .collect::<Option<Vec<_>>>();
                match fields {
                    Some(fields) if !fields.is_empty() => {
                        let on_sites = fields[0].2.clone();
                        for (name, (base, field, _)) in names.iter_mut().zip(fields) {
                            *name = base.clone();
                            self.indexed_fermions.insert(base, field);
                        }
                        (Kind::Algebra, GivenIdentity::FermionField { on_sites })
                    }
                    _ => {
                        self.construction_error(
                            format!(
                                "invalid indexed fermion declaration `{}`",
                                description.trimmed_text()
                            ),
                            span,
                        );
                        (
                            Kind::Algebra,
                            GivenIdentity::FermionField {
                                on_sites: self.default_sites(),
                            },
                        )
                    }
                }
            }
            Given::EdgeBasis {
                group,
                sites,
                index,
            } => (
                Kind::Real,
                GivenIdentity::EdgeBasis {
                    group,
                    on_sites: sites,
                    index: index.map(|binding| binding.var),
                },
            ),
            Given::Qudit { group, sites } => (
                Kind::Real,
                GivenIdentity::Qudit {
                    group,
                    on_sites: sites.clone(),
                },
            ),
            Given::StringNet { category, sites } => (
                Kind::Real,
                GivenIdentity::StringNet {
                    category,
                    on_sites: sites,
                },
            ),
            Given::FiniteGroup(instance) => (
                Kind::Real,
                GivenIdentity::FiniteGroup {
                    instance: instance.as_ref().map(group_factors),
                },
            ),
            Given::Subgroup { of } => (Kind::Real, GivenIdentity::Subgroup { of }),
            Given::Dataset { file, columns } => {
                let mut seen: Vec<&SmolStr> = Vec::new();
                for written in columns
                    .iter()
                    .flat_map(|column| std::iter::once(&column.name).chain(&column.uncertainty))
                {
                    if seen.contains(&written) {
                        self.diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0101,
                                format!("the data set `{name}` names the column `{written}` twice"),
                            )
                            .with_primary_label(span, "repeated column"),
                        );
                    }
                    seen.push(written);
                }
                for read in std::iter::once(&file).chain(
                    columns
                        .iter()
                        .filter_map(|column| column.correlations.as_ref()),
                ) {
                    let path = std::path::Path::new(read.as_str());
                    if read.is_empty()
                        || !path
                            .components()
                            .all(|part| matches!(part, std::path::Component::Normal(_)))
                    {
                        self.diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0101,
                                format!(
                                    "the data set `{name}` is read from `{read}`, which is not a path below the directory of the source"
                                ),
                            )
                            .with_primary_label(span, "path outside the directory of the source"),
                        );
                    }
                }
                (Kind::Real, GivenIdentity::Dataset { file, columns })
            }
            Given::ModelOmission {
                description,
                scale,
                targets,
            } => {
                let written = scale.as_deref().map(ast::normalize_vulgar_fraction);
                let scale = written
                    .and_then(exact_number)
                    .filter(|s| *s > Rational::zero());
                if let (Some(written), None) = (written, &scale) {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0101,
                            format!(
                                "model assumption `{name}` has non-positive or invalid scale `{written}`"
                            ),
                        )
                        .with_primary_label(span, "expected positive scale"),
                    );
                }
                (
                    Kind::Real,
                    GivenIdentity::ModelOmission {
                        description,
                        scale,
                        targets,
                    },
                )
            }
            Given::FusionCategory { theory, f_symbols } => {
                let group = theory.group.as_ref().map(ast::GroupExpr::spelled);
                let category = FusionCatRef::from_spelling(&theory.name, group.as_deref());
                let mut entries = Vec::new();
                for symbol in f_symbols {
                    match rational(&symbol.value) {
                        Some(value) => entries.push(FSymbolEntry {
                            labels: symbol.labels,
                            value,
                        }),
                        None => self.diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0370,
                                format!(
                                    "`{name}`: the F-symbol value `{}` is not a rational number",
                                    number_text(&symbol.value)
                                ),
                            )
                            .with_primary_label(span, "F-symbol value")
                            .with_help("write an F-symbol as `F[a, b, c, d, e, f] = p/q`"),
                        ),
                    }
                }
                (
                    Kind::Real,
                    GivenIdentity::FusionCategory {
                        category,
                        f_symbols: entries,
                    },
                )
            }
            Given::TopoOrder {
                theory,
                excitations,
            } => (
                Kind::Topo,
                GivenIdentity::TopoOrder {
                    group: theory.double_of().map(group_factors).unwrap_or_default(),
                    excitations: excitations
                        .into_iter()
                        .map(|excitation| Excitation {
                            anyon: excitation.anyon,
                            detectors: excitation
                                .detectors
                                .into_iter()
                                .map(|detector| Detector {
                                    family: detector.family,
                                    value: detector.value.as_ref().map(number_text),
                                })
                                .collect(),
                        })
                        .collect(),
                },
            ),
            Given::Ribbon { group, endpoint } => (
                Kind::Real,
                GivenIdentity::RibbonCoefficients { group, endpoint },
            ),
            Given::Symmetry { actions, .. } => {
                let spec = strict::symmetry_group(&name, false, false);
                if !actions.is_empty() {
                    match action::raw_action(&spec.name, &actions) {
                        Ok(raw) => self.symmetry_actions.push(raw),
                        Err(err) => self.diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0520,
                                format!(
                                    "the action of `{}` is not well formed: {err}",
                                    spec.name
                                ),
                            )
                            .with_primary_label(span, "invalid generator action")
                            .with_help(
                                "write each generator as `P : (c↑_i, c↓_i) ↦ (c↑_{3−i}, c↓_{3−i})`, separated by commas",
                            ),
                        ),
                    }
                }
                (Kind::Group, GivenIdentity::Symmetry(spec))
            }
            Given::SymmetryGroup {
                inversion,
                time_reversal,
            } => (
                Kind::Group,
                GivenIdentity::Symmetry(strict::symmetry_group(&name, inversion, time_reversal)),
            ),
            Given::SpinRotations(fields) => {
                if !fields.is_empty()
                    && fields.len().is_multiple_of(2)
                    && fields
                        .iter()
                        .collect::<std::collections::BTreeSet<_>>()
                        .len()
                        == fields.len()
                {
                    self.spin_rotations.push((name.clone(), fields.clone()));
                } else {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0520,
                            format!(
                                "`{name}`: spin rotations act on one or more disjoint pairs of up and down fields"
                            ),
                        )
                        .with_primary_label(span, "not a doublet")
                        .with_help("write `given 𝒮 : spin rotations of (c↑, c↓)`"),
                    );
                }
                (
                    Kind::Group,
                    GivenIdentity::Symmetry(weyl_types::SymmetrySpec {
                        name,
                        ..Default::default()
                    }),
                )
            }
            Given::SpinGroup(generators) => {
                let spec = match weyl_types::SpinGroup::declared(name.clone(), &generators) {
                    Ok(group) => {
                        let spec = strict::spin_group_pullback(&group);
                        self.spin_groups.push(group);
                        spec
                    }
                    Err(err) => {
                        self.diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0520,
                                format!("the spin group `{name}` is not well formed: {err}"),
                            )
                            .with_primary_label(span, "invalid spin-group generator")
                            .with_help(
                                "write each generator as `[spin ‖ space]`, e.g. `[C₂x ‖ C₄z]` or `[𝒯_s C₂⊥ ‖ 𝒯_r]` (with `spin rotations about z`)",
                            ),
                        );
                        weyl_types::SymmetrySpec {
                            name,
                            ..Default::default()
                        }
                    }
                };
                (Kind::Group, GivenIdentity::Symmetry(spec))
            }
            Given::State {
                sector,
                equilibrium,
                hamiltonian,
                group,
            } => {
                let state = DeclaredState {
                    name: name.clone(),
                    group,
                    equilibrium_of: hamiltonian,
                    equilibrium,
                };
                let mut ty = state.ty();
                ty.sector = sector;
                self.symmetric_states
                    .extend(names.iter().map(|name| DeclaredState {
                        name: name.clone(),
                        ..state.clone()
                    }));
                (Kind::State, GivenIdentity::Carrier(Ty::State(ty)))
            }
            Given::Response(response) => (
                Kind::State,
                GivenIdentity::Response(ResponseSpec {
                    observable: response.output,
                    field: response.input,
                    state: response.state,
                    part: response_part(&response.parts).unwrap_or(ResponsePart::Full),
                }),
            ),
            Given::TensorQuantity(declared) => {
                let Some((quantity, fixed)) = declared.quantity.map(labelled_quantity) else {
                    return (Kind::Real, GivenIdentity::Unrecognized);
                };
                let part = declared.parts.first().map(|part| match part {
                    ast::ResponsePart::TimeOdd => ResponsePart::TOdd,
                    ast::ResponsePart::TimeEven => ResponsePart::TEven,
                });
                let quantity = match part {
                    Some(part) => quantity.with_part(part),
                    None => quantity,
                };
                let mut description = declared.label.to_string();
                if let Some(state) = &declared.state {
                    description.push_str(&format!(" in {state}"));
                }
                match part {
                    Some(ResponsePart::TOdd) => description.push_str(", T-odd part"),
                    Some(ResponsePart::TEven) => description.push_str(", T-even part"),
                    Some(ResponsePart::Full) | None => {}
                }
                for name in names.iter() {
                    self.tensor_quantities.push(TensorQuantity {
                        name: name.clone(),
                        base: term::last_subscript(name)
                            .map_or_else(|| name.clone(), |(base, _)| base.into()),
                        quantity: quantity.clone(),
                        fixed: fixed.clone(),
                        state: declared.state.clone().unwrap_or_default(),
                        description: description.clone(),
                    });
                }
                (
                    Kind::Real,
                    GivenIdentity::TensorQuantity {
                        label: declared.label,
                        state: declared.state,
                        part: part.unwrap_or(ResponsePart::Full),
                    },
                )
            }
            Given::Model(model) => (
                Kind::Model,
                GivenIdentity::LatticeModel {
                    family: model.family,
                },
            ),
            Given::Carrier(carrier) => match carrier {
                ast::Carrier::Amplitude => (
                    Kind::Covariant,
                    GivenIdentity::Carrier(Ty::Cov(CovTy::Amplitude)),
                ),
                ast::Carrier::LoopIntegral => (
                    Kind::Covariant,
                    GivenIdentity::Carrier(Ty::Cov(CovTy::LoopIntegral)),
                ),
                ast::Carrier::IbpRelation => (
                    Kind::Covariant,
                    GivenIdentity::Carrier(Ty::Cov(CovTy::IbpRelation)),
                ),
                ast::Carrier::Correlator => (
                    Kind::State,
                    GivenIdentity::Carrier(Ty::Functional(FunctionalTy::Correlator)),
                ),
                ast::Carrier::Operator => (Kind::Real, GivenIdentity::Operator),
            },
            Given::Sector => (Kind::Sector, GivenIdentity::Sector),
            Given::Number(sort, spread) => match sort {
                ast::NumberSort::PositiveInteger => (Kind::Nat, GivenIdentity::PositiveInteger),
                ast::NumberSort::Integer => (Kind::Int, GivenIdentity::Integer),
                ast::NumberSort::SmallParameter => {
                    (Kind::Real, GivenIdentity::SmallParameter(spread))
                }
                ast::NumberSort::Real => (Kind::Real, GivenIdentity::RealNumber),
            },
            Given::StrictIndex(group) => match strict::index_kind(&group) {
                Some(kind) => {
                    for name in names.iter() {
                        self.index_registry
                            .register_slot(name.clone(), kind.clone());
                    }
                    (Kind::Real, GivenIdentity::StrictIndex { kind })
                }
                None => {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0510,
                            format!("`{group}` is not a strict-index group"),
                        )
                        .with_primary_label(span, "unknown index group")
                        .with_help("write `strict index ℤ` (additive), `strict index ℤ₂` (cyclic) or `strict index tag`"),
                    );
                    (Kind::Real, GivenIdentity::Unrecognized)
                }
            },
            Given::BaseDimension => {
                let slot = names
                    .iter()
                    .map(|n| self.index_registry.register_dim(n.to_lowercase()))
                    .last()
                    .unwrap_or(0);
                (Kind::Real, GivenIdentity::BaseDimension { slot })
            }
            Given::Physical(physical) => {
                self.physical_identity(&physical.clauses, physical.uncertainty, span)
            }
        }
    }
}
