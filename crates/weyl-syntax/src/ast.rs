//! Typed views of the phrase productions: what each production says, read from its
//! nodes and tokens.

use serde::{Deserialize, Serialize};
use smol_str::SmolStr;

pub mod claim;
pub mod core;
pub mod statement;
pub mod term;

use crate::cst::{SyntaxElement, SyntaxKind, SyntaxNode, SyntaxToken};
use crate::token::TokenKind;

fn node(parent: &SyntaxNode, kind: SyntaxKind) -> Option<SyntaxNode> {
    parent.children().into_iter().find(|n| n.kind() == kind)
}

fn nodes(parent: &SyntaxNode, kind: SyntaxKind) -> Vec<SyntaxNode> {
    parent
        .children()
        .into_iter()
        .filter(|n| n.kind() == kind)
        .collect()
}

fn tokens(parent: &SyntaxNode) -> Vec<SyntaxToken> {
    parent
        .significant_children()
        .into_iter()
        .filter_map(|e| match e {
            SyntaxElement::Token(t) => Some(t),
            SyntaxElement::Node(_) => None,
        })
        .collect()
}

fn is_word(token: &SyntaxToken, word: &str) -> bool {
    token.kind() != TokenKind::Number && token.text().eq_ignore_ascii_case(word)
}

fn has(parent: &SyntaxNode, word: &str) -> bool {
    tokens(parent).iter().any(|t| is_word(t, word))
}

/// The text of a node without spaces or comments.
pub fn spelled(node: &SyntaxNode) -> SmolStr {
    node.descendants_tokens()
        .iter()
        .filter(|t| !t.kind().is_trivia())
        .map(SyntaxToken::text)
        .collect::<String>()
        .into()
}

fn names(parent: &SyntaxNode) -> Vec<SmolStr> {
    nodes(parent, SyntaxKind::NameRef)
        .iter()
        .map(spelled)
        .collect()
}

fn name(parent: &SyntaxNode) -> Option<SmolStr> {
    node(parent, SyntaxKind::NameRef).map(|n| spelled(&n))
}

fn ascii_digits(text: &str) -> Option<String> {
    text.chars()
        .map(|c| match c {
            '0'..='9' => Some(c),
            '₀'..='₉' => char::from_digit(c as u32 - '₀' as u32, 10),
            '⁰' => Some('0'),
            '¹' => Some('1'),
            '²' => Some('2'),
            '³' => Some('3'),
            '⁴'..='⁹' => char::from_digit(c as u32 - '⁰' as u32, 10),
            '⁻' | '₋' | '−' | '-' => Some('-'),
            _ => None,
        })
        .collect()
}

/// A name split into its head and the whole number written as its subscript:
/// `ℤ₃`, `ℤ_3`, `Z_{3}` give `("ℤ", Some(3))`; `ℤ` gives `("ℤ", None)`.
pub fn numbered(name: &str) -> Option<(SmolStr, Option<u32>)> {
    let split = name
        .char_indices()
        .find(|(_, c)| *c == '_' || ('₀'..='₉').contains(c))
        .map_or(name.len(), |(at, _)| at);
    let (head, script) = name.split_at(split);
    if script.is_empty() {
        return Some((head.into(), None));
    }
    let script = script.strip_prefix('_').unwrap_or(script);
    let script = script
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .unwrap_or(script);
    let number = ascii_digits(script)?.parse().ok()?;
    Some((head.into(), Some(number)))
}

/// A size: a number as written, or a named parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Extent {
    Fixed(SmolStr),
    Symbol(SmolStr),
}

fn extents(parent: &SyntaxNode) -> Vec<Extent> {
    parent
        .children()
        .iter()
        .filter_map(|n| match n.kind() {
            SyntaxKind::NumberLit => Some(Extent::Fixed(spelled(n))),
            SyntaxKind::NameRef => Some(Extent::Symbol(spelled(n))),
            _ => None,
        })
        .collect()
}

/// `[−] N [/ M]`, as written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Number {
    pub negative: bool,
    pub numerator: SmolStr,
    pub denominator: Option<SmolStr>,
}

fn number(node: &SyntaxNode) -> Number {
    let parts = tokens(node);
    let mut digits = parts
        .iter()
        .filter(|t| t.kind() == TokenKind::Number)
        .map(|t| SmolStr::new(t.text()));
    Number {
        negative: parts.iter().any(|t| t.kind() == TokenKind::Minus),
        numerator: digits.next().unwrap_or_default(),
        denominator: digits.next(),
    }
}

/// Which cells of a lattice a set names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CellSet {
    Sites,
    Vertices,
    Edges,
    Plaquettes,
    Cells,
    /// The Brillouin zone `BZ(Λ)`.
    Zone,
}

/// `vertices(Λ)`, `edges(∂Λ)`, `BZ(Λ)`, or a lattice by its name.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SiteSet {
    pub cells: Option<CellSet>,
    pub lattice: SmolStr,
}

impl SiteSet {
    pub fn new(cells: CellSet, lattice: impl Into<SmolStr>) -> Self {
        Self {
            cells: Some(cells),
            lattice: lattice.into(),
        }
    }

    /// The lattice whose vertices the set is, or the set itself as written when it is
    /// another kind of cell: fields on `edges(Λ)` and on `Λ` have different hosts.
    pub fn host(&self) -> SmolStr {
        self.site_host()
            .map_or_else(|| SmolStr::new(self.to_string()), SmolStr::new)
    }

    /// The lattice whose sites these are: `Λ`, `sites(Λ)` and `vertices(Λ)` name the
    /// sites of `Λ`; its edges, plaquettes and Brillouin zone are other sets.
    pub fn site_host(&self) -> Option<&str> {
        matches!(self.cells, None | Some(CellSet::Sites | CellSet::Vertices))
            .then_some(self.lattice.as_str())
    }
}

impl std::fmt::Display for SiteSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let cells = match self.cells {
            None => return write!(f, "{}", self.lattice),
            Some(CellSet::Sites) => "sites",
            Some(CellSet::Vertices) => "vertices",
            Some(CellSet::Edges) => "edges",
            Some(CellSet::Plaquettes) => "plaquettes",
            Some(CellSet::Cells) => "cells",
            Some(CellSet::Zone) => "BZ",
        };
        write!(f, "{cells}({})", self.lattice)
    }
}

fn site_set(node: &SyntaxNode) -> SiteSet {
    let cells = tokens(node).first().and_then(|t| {
        Some(match t.text().to_ascii_lowercase().as_str() {
            "sites" => CellSet::Sites,
            "vertices" => CellSet::Vertices,
            "edges" => CellSet::Edges,
            "plaquettes" => CellSet::Plaquettes,
            "cells" => CellSet::Cells,
            "bz" => CellSet::Zone,
            _ => return None,
        })
    });
    SiteSet {
        cells,
        lattice: name(node).unwrap_or_default(),
    }
}

fn sites(parent: &SyntaxNode) -> Option<SiteSet> {
    node(parent, SyntaxKind::SiteSet).map(|n| site_set(&n))
}

pub type LatticeCell = &'static str;

fn lattice_cell(parent: &SyntaxNode) -> Option<LatticeCell> {
    tokens(parent)
        .iter()
        .find_map(|t| {
            crate::given::LATTICE_KINDS
                .iter()
                .copied()
                .find(|w| is_word(t, w))
        })
        .map(|name| match name {
            "hexagonal" | "graphene" => "honeycomb",
            other => other,
        })
}

/// The surface a lattice is drawn on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LatticeSurface {
    Torus,
    Cylinder,
    Strip,
    Plane,
    HalfPlane,
}

/// A quantity that belongs to a lattice: `lattice constant a : length`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LatticeConstant {
    pub name: SmolStr,
    pub quantity: Vec<PhysicalClause>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lattice {
    pub oriented: bool,
    pub cell: LatticeCell,
    pub topology: Option<LatticeSurface>,
    pub circumference: Option<Extent>,
    pub height: Option<Extent>,
    pub width: Option<Extent>,
    pub length: Option<Extent>,
    /// `(L by M)`.
    pub size: Option<(Extent, Extent)>,
    pub constant: Option<LatticeConstant>,
    /// The primitive vectors of `with basis (a₁, a₂)`.
    pub basis: Option<Vec<SmolStr>>,
}

fn lattice(decl: &SyntaxNode) -> Option<Lattice> {
    let mut out = Lattice {
        oriented: has(decl, "oriented"),
        cell: lattice_cell(decl)?,
        topology: node(decl, SyntaxKind::LatticeTopology).map(|n| {
            if has(&n, "half") {
                LatticeSurface::HalfPlane
            } else if has(&n, "torus") {
                LatticeSurface::Torus
            } else if has(&n, "cylinder") {
                LatticeSurface::Cylinder
            } else if has(&n, "strip") {
                LatticeSurface::Strip
            } else {
                LatticeSurface::Plane
            }
        }),
        circumference: None,
        height: None,
        width: None,
        length: None,
        size: None,
        constant: None,
        basis: node(decl, SyntaxKind::LatticeBasis).map(|n| names(&n)),
    };
    for param in nodes(decl, SyntaxKind::LatticeParam) {
        let mut sizes = extents(&param).into_iter();
        if has(&param, "constant") {
            out.constant = Some(LatticeConstant {
                name: name(&param)?,
                quantity: node(&param, SyntaxKind::PhysicalDecl)
                    .map(|n| physical_clauses(&n))
                    .unwrap_or_default(),
            });
        } else if has(&param, "by") {
            out.size = Some((sizes.next()?, sizes.next()?));
        } else if has(&param, "circumference") {
            out.circumference = sizes.next();
        } else if has(&param, "height") {
            out.height = sizes.next();
        } else if has(&param, "width") {
            out.width = sizes.next();
        } else {
            out.length = sizes.next();
        }
    }
    Some(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClusterShape {
    Chain,
    Ring,
    Dimer,
    Trimer,
    Tetramer,
    /// A patch of a two-dimensional lattice.
    Patch(LatticeCell),
    /// A patch periodic along its first direction.
    Cylinder(LatticeCell),
    /// A patch periodic along both directions.
    Torus(LatticeCell),
    /// A patch open along both directions.
    Strip(LatticeCell),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cluster {
    /// `open` (`Some(false)`) or `periodic` (`Some(true)`), if written.
    pub periodic: Option<bool>,
    pub shape: ClusterShape,
    /// `of N sites`, `of N×M sites`.
    pub size: Option<(Extent, Option<Extent>)>,
    /// Whether the size counts unit cells rather than sites.
    pub in_cells: bool,
}

fn cluster(decl: &SyntaxNode) -> Option<Cluster> {
    let shape = match lattice_cell(decl) {
        Some(cell) if has(decl, "cylinder") => ClusterShape::Cylinder(cell),
        Some(cell) if has(decl, "torus") => ClusterShape::Torus(cell),
        Some(cell) if has(decl, "strip") => ClusterShape::Strip(cell),
        Some(cell) => ClusterShape::Patch(cell),
        None if has(decl, "chain") => ClusterShape::Chain,
        None if has(decl, "ring") => ClusterShape::Ring,
        None if has(decl, "dimer") => ClusterShape::Dimer,
        None if has(decl, "trimer") => ClusterShape::Trimer,
        None if has(decl, "tetramer") => ClusterShape::Tetramer,
        None => return None,
    };
    let periodic = if has(decl, "periodic") {
        Some(true)
    } else if has(decl, "open") {
        Some(false)
    } else {
        None
    };
    let size = node(decl, SyntaxKind::ClusterSize).and_then(|n| {
        let mut sizes = extents(&n).into_iter();
        Some((sizes.next()?, sizes.next()))
    });
    Some(Cluster {
        periodic,
        shape,
        size,
        in_cells: has(decl, "cells") || has(decl, "cell"),
    })
}

/// A lattice direction: `x` runs around the circumference, `y` along the height.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Axis {
    X,
    Y,
}

impl std::fmt::Display for Axis {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::X => "x",
            Self::Y => "y",
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Boundary {
    /// `smooth termination of Λ` rather than `boundary of Λ`.
    pub smooth: bool,
    pub host: SmolStr,
    /// `at y = 0`: the coordinate and its value.
    pub position: Option<(Axis, Extent)>,
    /// `with dangling edges d_i`: the edge label and its cell index.
    pub dangling: Option<(SmolStr, Option<SmolStr>)>,
}

fn boundary(decl: &SyntaxNode) -> Option<Boundary> {
    Some(Boundary {
        smooth: has(decl, "smooth"),
        host: name(decl)?,
        position: node(decl, SyntaxKind::BoundaryPosition).and_then(|n| {
            let axis = if has(&n, "y") { Axis::Y } else { Axis::X };
            Some((axis, extents(&n).into_iter().next()?))
        }),
        dangling: node(decl, SyntaxKind::DanglingEdges)
            .and_then(|n| node(&n, SyntaxKind::NameRef))
            .map(|n| {
                let mode = mode(&n);
                let index = mode.site.first().map(|term| term.text.clone());
                (mode.field, index)
            }),
    })
}

/// The value after `spin-`, as written: `½`, `1`, `3/2`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpinLabel(pub SmolStr);

impl SpinLabel {
    /// `2S`, when the label is a positive integer or half-integer.
    pub fn two_s(&self) -> Option<u16> {
        let two_s = match self.0.as_str() {
            "½" => 1,
            label => match label.split_once('/') {
                Some((numerator, "2")) => numerator.parse::<u16>().ok()?,
                Some(_) => return None,
                None => label.parse::<u16>().ok()?.checked_mul(2)?,
            },
        };
        (two_s >= 1).then_some(two_s)
    }
}

fn spin_label(parent: &SyntaxNode) -> Option<SpinLabel> {
    let label = node(parent, SyntaxKind::SpinLabel)?;
    let text: String = tokens(&label)
        .iter()
        .skip(2)
        .map(SyntaxToken::text)
        .collect();
    Some(SpinLabel(text.into()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Species {
    Fermion,
    Boson,
    Majorana,
    Qubit,
    Parafermion,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Field {
    pub spin: Option<SpinLabel>,
    pub species: Option<Species>,
    /// The `N` of a `ℤ_N` parafermion, when it is a whole number.
    pub order: Option<u32>,
    pub sites: Option<SiteSet>,
    /// Optional explicit occupation cutoff `with max occupation N` on a boson field (raw literal).
    pub max_occupation: Option<SmolStr>,
    pub clauses: Vec<PhysicalClause>,
}

fn field(decl: &SyntaxNode) -> Field {
    let species = tokens(decl).iter().find_map(|t| {
        Some(match t.text().to_ascii_lowercase().as_str() {
            "fermion" => Species::Fermion,
            "boson" | "bosonic" => Species::Boson,
            "majorana" => Species::Majorana,
            "qubit" => Species::Qubit,
            "parafermion" => Species::Parafermion,
            _ => return None,
        })
    });
    Field {
        spin: spin_label(decl),
        species,
        order: node(decl, SyntaxKind::CyclicOrder)
            .and_then(|n| numbered(&spelled(&n)))
            .and_then(|(_, order)| order),
        sites: sites(decl),
        max_occupation: node(decl, SyntaxKind::NumberLit).map(|n| spelled(&n)),
        clauses: physical_clauses(decl),
    }
}

/// What an index of a field ranges over.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndexDomain {
    Sites(SiteSet),
    /// `{↑, ↓}`.
    Labels(Vec<SmolStr>),
}

/// `k ∈ BZ(Λ)`, `σ ∈ {↑, ↓}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexBinding {
    pub var: SmolStr,
    pub domain: IndexDomain,
}

fn index_binding(binding: &SyntaxNode) -> Option<IndexBinding> {
    let domain = match node(binding, SyntaxKind::SetLiteral) {
        Some(set) => {
            let mut labels = vec![String::new()];
            let inner = tokens(&set);
            for token in inner.iter().skip(1).take(inner.len().saturating_sub(2)) {
                if token.kind() == TokenKind::Comma {
                    labels.push(String::new());
                } else if let Some(label) = labels.last_mut() {
                    label.push_str(token.text());
                }
            }
            IndexDomain::Labels(
                labels
                    .into_iter()
                    .filter(|l| !l.is_empty())
                    .map(SmolStr::new)
                    .collect(),
            )
        }
        None => IndexDomain::Sites(sites(binding)?),
    };
    Some(IndexBinding {
        var: name(binding)?,
        domain,
    })
}

fn index_bindings(parent: &SyntaxNode) -> Vec<IndexBinding> {
    nodes(parent, SyntaxKind::IndexBinding)
        .iter()
        .filter_map(index_binding)
        .collect()
}

/// A group written as a product of factors: `ℤ₂ × ℤ₂`, `S₃`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupExpr {
    pub factors: Vec<SmolStr>,
}

impl GroupExpr {
    /// The group as one name: `ℤ₂×ℤ₂`.
    pub fn spelled(&self) -> String {
        self.factors.join("×")
    }
}

fn group_exprs(parent: &SyntaxNode) -> Vec<GroupExpr> {
    nodes(parent, SyntaxKind::GroupExpr)
        .iter()
        .map(|n| GroupExpr { factors: names(n) })
        .collect()
}

fn group_expr(parent: &SyntaxNode) -> Option<GroupExpr> {
    group_exprs(parent).into_iter().next()
}

/// `Fibonacci`, `Vec(G)`, `D(ℤ₂ × ℤ₂)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Theory {
    pub name: SmolStr,
    pub group: Option<GroupExpr>,
}

impl Theory {
    /// The gauge group `G` of a quantum double `D(G)`.
    pub fn double_of(&self) -> Option<&GroupExpr> {
        self.group.as_ref().filter(|_| self.name == "D")
    }
}

/// Normalize a single Unicode vulgar fraction token (`½`, `⅕`, …) into ASCII `p/q` form.
pub fn normalize_vulgar_fraction(raw: &str) -> &str {
    match raw {
        "½" => "1/2",
        "⅓" => "1/3",
        "⅔" => "2/3",
        "¼" => "1/4",
        "¾" => "3/4",
        "⅕" => "1/5",
        "⅙" => "1/6",
        "⅛" => "1/8",
        other => other,
    }
}

fn theory(parent: &SyntaxNode) -> Option<Theory> {
    let expr = node(parent, SyntaxKind::TheoryExpr)?;
    Some(Theory {
        name: name(&expr)?,
        group: group_expr(&expr),
    })
}

/// `F[a, b, c, d, e, f] = r`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FSymbol {
    pub labels: Vec<SmolStr>,
    pub value: Number,
}

fn f_symbol(symbol: &SyntaxNode) -> Option<FSymbol> {
    let children = symbol.children();
    let (value, labels) = children.split_last()?;
    Some(FSymbol {
        labels: labels.iter().map(spelled).collect(),
        value: number(value),
    })
}

/// One way to detect an anyon: the operator family and the value it takes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Detector {
    pub family: SmolStr,
    pub value: Option<Number>,
}

/// `e ↔ A_v = −1 or P_j = −1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Excitation {
    pub anyon: SmolStr,
    pub detectors: Vec<Detector>,
}

fn excitation(map: &SyntaxNode) -> Option<Excitation> {
    Some(Excitation {
        anyon: name(map)?,
        detectors: nodes(map, SyntaxKind::ExcitationAlt)
            .iter()
            .filter_map(|alt| {
                Some(Detector {
                    family: name(alt)?,
                    value: node(alt, SyntaxKind::NumberLit).map(|n| number(&n)),
                })
            })
            .collect(),
    })
}

/// One signed term of a site index or of an image: `3`, `−i`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignedTerm {
    pub negative: bool,
    pub text: SmolStr,
    pub numeric: bool,
}

/// A mode of a field at a site: `c↑_i`, `c↓_{3−i}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mode {
    pub field: SmolStr,
    /// The terms of the site index; empty when the name carries none.
    pub site: Vec<SignedTerm>,
}

fn mode(name: &SyntaxNode) -> Mode {
    let parts = tokens(name);
    let split = parts
        .iter()
        .position(|t| t.kind() == TokenKind::Underscore)
        .unwrap_or(parts.len());
    let field: String = parts[..split].iter().map(SyntaxToken::text).collect();
    let mut site = Vec::new();
    let mut negative = false;
    for token in parts.iter().skip(split + 1) {
        match token.kind() {
            TokenKind::Minus => negative = !negative,
            TokenKind::Ident | TokenKind::Number => {
                site.push(SignedTerm {
                    negative,
                    text: token.text().into(),
                    numeric: token.kind() == TokenKind::Number,
                });
                negative = false;
            }
            _ => {}
        }
    }
    Mode {
        field: field.into(),
        site,
    }
}

/// One term of an image: `− c↑_i`, `i c↑_1`, `2 c↓_2`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageTerm {
    pub negative: bool,
    /// `i` or a whole number, if written.
    pub coefficient: Option<SmolStr>,
    pub mode: Mode,
}

/// `P : antiunitary (c↑_i, c↓_i) ↦ (c↑_{3−i}, c↓_{3−i})`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratorAction {
    pub name: SmolStr,
    pub antilinear: bool,
    pub modes: Vec<Mode>,
    pub images: Vec<Vec<ImageTerm>>,
}

fn generator_action(action: &SyntaxNode) -> Option<GeneratorAction> {
    let modes = node(action, SyntaxKind::ModeList)?;
    let images = node(action, SyntaxKind::ImageList)?;
    Some(GeneratorAction {
        name: name(action)?,
        antilinear: has(action, "antiunitary") || has(action, "antilinear"),
        modes: nodes(&modes, SyntaxKind::NameRef)
            .iter()
            .map(mode)
            .collect(),
        images: nodes(&images, SyntaxKind::Image)
            .iter()
            .map(|image| {
                nodes(image, SyntaxKind::ImageTerm)
                    .iter()
                    .filter_map(|term| {
                        let parts = tokens(term);
                        Some(ImageTerm {
                            negative: parts.iter().any(|t| t.kind() == TokenKind::Minus),
                            coefficient: parts
                                .iter()
                                .find(|t| matches!(t.kind(), TokenKind::Number | TokenKind::Ident))
                                .map(|t| t.text().into()),
                            mode: mode(&node(term, SyntaxKind::NameRef)?),
                        })
                    })
                    .collect()
            })
            .collect(),
    })
}

/// One generator of a spin group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpinGroupGenerator {
    /// `[spin ‖ space]`: the operations composed on each side.
    Pair {
        spin: Vec<SmolStr>,
        space: Vec<SmolStr>,
    },
    /// `spin rotations about z`.
    RotationsAbout(SmolStr),
}

fn spin_group_generators(decl: &SyntaxNode) -> Vec<SpinGroupGenerator> {
    decl.children()
        .iter()
        .filter_map(|child| match child.kind() {
            SyntaxKind::SpinGenerator => {
                let sides = nodes(child, SyntaxKind::SpinGeneratorPart);
                Some(SpinGroupGenerator::Pair {
                    spin: names(sides.first()?),
                    space: names(sides.get(1)?),
                })
            }
            SyntaxKind::SpinRotationAxis => Some(SpinGroupGenerator::RotationsAbout(name(child)?)),
            _ => None,
        })
        .collect()
}

/// `T-odd part`, `𝒯-even part`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponsePart {
    TimeOdd,
    TimeEven,
}

fn response_parts(parent: &SyntaxNode) -> Vec<ResponsePart> {
    nodes(parent, SyntaxKind::ResponsePart)
        .iter()
        .map(|part| {
            if has(part, "odd") {
                ResponsePart::TimeOdd
            } else {
                ResponsePart::TimeEven
            }
        })
        .collect()
}

/// The words of an observable or a quantity label, lower-cased and joined by spaces,
/// with hyphenated words kept whole: `z-spin current`.
fn phrase_words(node: &SyntaxNode) -> SmolStr {
    let mut out = String::new();
    let mut glue = true;
    for token in node.descendants_tokens() {
        if token.kind().is_trivia() {
            continue;
        }
        if token.kind() == TokenKind::Minus {
            out.push('-');
            glue = true;
            continue;
        }
        let script = matches!(
            token.kind(),
            TokenKind::Underscore | TokenKind::Subscript | TokenKind::Superscript
        );
        if !glue && !script && token.kind() == TokenKind::Ident && !out.ends_with('_') {
            out.push(' ');
        }
        out.push_str(token.text());
        glue = false;
    }
    out.into()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Response {
    /// The declared tensor name of the response (`z-spin conductivity`), if written.
    pub label: Option<SmolStr>,
    pub parts: Vec<ResponsePart>,
    pub output: SmolStr,
    pub input: SmolStr,
    pub state: SmolStr,
}

fn response(decl: &SyntaxNode) -> Option<Response> {
    let observables = nodes(decl, SyntaxKind::Observable);
    Some(Response {
        label: node(decl, SyntaxKind::QuantityLabel).map(|n| phrase_words(&n)),
        parts: response_parts(decl),
        output: phrase_words(observables.first()?),
        input: phrase_words(observables.get(1)?),
        state: name(decl)?,
    })
}

/// The tensor a quantity label names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quantity {
    Conductivity,
    /// `z-spin conductivity`: the spin axis, when written.
    SpinConductivity(Option<char>),
    Magnetization,
    SpinDensity,
    SpinPolarization,
    ElectricPolarization,
    OrbitalMoment,
}

fn quantity(label: &SyntaxNode) -> Option<Quantity> {
    let words: Vec<String> = label
        .descendants_tokens()
        .iter()
        .filter(|t| !t.kind().is_trivia())
        .map(|t| match t.kind() {
            TokenKind::Minus => "-".to_owned(),
            _ => t.text().to_lowercase(),
        })
        .collect();
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    Some(match words.as_slice() {
        ["charge", "conductivity"] | ["conductivity"] => Quantity::Conductivity,
        [axis, "-", "spin", "conductivity"] => {
            Quantity::SpinConductivity(Some(axis.chars().next()?))
        }
        ["spin", "conductivity"] => Quantity::SpinConductivity(None),
        ["magnetization"] => Quantity::Magnetization,
        ["spin", "density"] => Quantity::SpinDensity,
        ["spin", "polarization"] => Quantity::SpinPolarization,
        ["electric", "polarization"] => Quantity::ElectricPolarization,
        ["orbital", "moment"] => Quantity::OrbitalMoment,
        _ => return None,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorQuantity {
    pub label: SmolStr,
    pub quantity: Option<Quantity>,
    pub state: Option<SmolStr>,
    pub parts: Vec<ResponsePart>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Model {
    /// `critical point` rather than `model`.
    pub critical: bool,
    /// The dotted family after `from`.
    pub family: Option<SmolStr>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Carrier {
    Amplitude,
    LoopIntegral,
    IbpRelation,
    Correlator,
    Operator,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumberSort {
    PositiveInteger,
    Integer,
    SmallParameter,
    Real,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorSort {
    Scalar,
    Pseudoscalar,
    Polar,
    Axial,
}

fn vector_sort(clause: &SyntaxNode) -> VectorSort {
    if has(clause, "polar") {
        VectorSort::Polar
    } else if has(clause, "axial") {
        VectorSort::Axial
    } else if has(clause, "pseudoscalar") {
        VectorSort::Pseudoscalar
    } else {
        VectorSort::Scalar
    }
}

/// One factor of a dimension: `length⁻¹` is `length` to the power −1.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DimensionFactor {
    pub word: SmolStr,
    /// The written power, negated after `per` or `/`; `None` if it does not fit.
    pub power: Option<i16>,
}

/// One clause of a physical identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PhysicalClause {
    /// `𝒯-odd`, `𝒫-even`.
    Parity {
        time: bool,
        odd: bool,
    },
    Vector(VectorSort),
    /// `spin-½`, `spin-½ axial vector`.
    Spin {
        label: SpinLabel,
        vector: Option<VectorSort>,
    },
    /// A product of dimension factors, with the value written after it if any:
    /// `energy per length`, `valley 1`, `valley = K`.
    Quantity {
        factors: Vec<DimensionFactor>,
        value: Option<SmolStr>,
        text: SmolStr,
    },
}

fn quantity_clause(clause: &SyntaxNode) -> PhysicalClause {
    let parts = tokens(clause);
    let mut factors: Vec<DimensionFactor> = Vec::new();
    let mut value = None;
    let mut inverse = false;
    let mut assigned = false;
    let mut i = 0;
    while i < parts.len() {
        let token = &parts[i];
        match token.kind() {
            TokenKind::Slash => inverse = true,
            TokenKind::Eq => assigned = true,
            TokenKind::Number => value = Some(SmolStr::new(token.text())),
            TokenKind::Superscript => {
                if let Some(last) = factors.last_mut() {
                    last.power = ascii_digits(token.text())
                        .and_then(|d| d.parse::<i16>().ok())
                        .and_then(|k| last.power?.checked_mul(k));
                }
            }
            TokenKind::Caret => {
                let negative = parts
                    .get(i + 1)
                    .is_some_and(|t| t.kind() == TokenKind::Minus);
                let at = i + 1 + usize::from(negative);
                if let (Some(last), Some(digits)) = (factors.last_mut(), parts.get(at)) {
                    last.power = digits
                        .text()
                        .parse::<i16>()
                        .ok()
                        .map(|k| if negative { -k } else { k })
                        .and_then(|k| last.power?.checked_mul(k));
                }
                i = at;
            }
            TokenKind::Ident if assigned => value = Some(SmolStr::new(token.text())),
            _ if is_word(token, "per") => inverse = true,
            TokenKind::Ident => {
                factors.push(DimensionFactor {
                    word: token.text().to_lowercase().into(),
                    power: Some(if inverse { -1 } else { 1 }),
                });
                inverse = false;
            }
            _ => {}
        }
        i += 1;
    }
    PhysicalClause::Quantity {
        factors,
        value,
        text: clause.trimmed_text().into(),
    }
}

fn physical_clauses(parent: &SyntaxNode) -> Vec<PhysicalClause> {
    parent
        .children()
        .iter()
        .filter_map(|clause| match clause.kind() {
            SyntaxKind::ParityClause => {
                let head = tokens(clause).first().map(|t| t.text().to_owned())?;
                Some(PhysicalClause::Parity {
                    time: matches!(head.as_str(), "𝒯" | "T" | "t"),
                    odd: has(clause, "odd"),
                })
            }
            SyntaxKind::VectorClause => Some(PhysicalClause::Vector(vector_sort(clause))),
            SyntaxKind::SpinClause => Some(PhysicalClause::Spin {
                label: spin_label(clause)?,
                vector: node(clause, SyntaxKind::VectorClause).map(|n| vector_sort(&n)),
            }),
            SyntaxKind::QuantityClause => Some(quantity_clause(clause)),
            _ => None,
        })
        .collect()
}

/// Where the uncertainty of a declared quantity comes from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum UncertaintySource {
    /// `from neural potential M`.
    NeuralPotential(SmolStr),
    /// `from instrument`, `from measurement`.
    External(SmolStr),
}

/// A column of a data set. A column with an uncertainty takes two columns of the file: the
/// value, then its standard uncertainty. `correlations` is the file of the correlation
/// matrix of the values over the rows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataColumn {
    pub unit: Option<SmolStr>,
    pub name: SmolStr,
    pub uncertainty: Option<SmolStr>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlations: Option<SmolStr>,
}

/// `± σ [from SOURCE]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Uncertainty {
    pub spread: SmolStr,
    pub source: Option<UncertaintySource>,
}

fn uncertainty_source(words: &[SmolStr]) -> Option<UncertaintySource> {
    match words {
        [] => None,
        [neural, potential, model @ ..]
            if neural.eq_ignore_ascii_case("neural")
                && potential.eq_ignore_ascii_case("potential") =>
        {
            Some(UncertaintySource::NeuralPotential(model.join(" ").into()))
        }
        words => Some(UncertaintySource::External(words.join(" ").into())),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Physical {
    pub clauses: Vec<PhysicalClause>,
    pub uncertainty: Option<Uncertainty>,
}

fn physical(decl: &SyntaxNode) -> Physical {
    Physical {
        clauses: physical_clauses(decl),
        uncertainty: node(decl, SyntaxKind::Uncertainty).and_then(|n| {
            let words = names(&n);
            let number = node(&n, SyntaxKind::NumberLit);
            let offset = usize::from(number.is_none());
            Some(Uncertainty {
                spread: number
                    .map(|v| v.trimmed_text().into())
                    .or_else(|| words.first().cloned())?,
                source: uncertainty_source(&words[offset..]),
            })
        }),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatchSurface {
    Torus,
    Cylinder,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Geometry {
    pub surface: Option<PatchSurface>,
    pub vertex_labels: Vec<SmolStr>,
    pub edge_labels: Vec<SmolStr>,
    pub vertices: Option<i32>,
    pub vectors: Vec<Vec<i32>>,
    pub sites: Vec<Vec<i32>>,
    pub bonds: Vec<Vec<i32>>,
    pub faces: Vec<Vec<i32>>,
    pub hyperedges: Vec<Vec<i32>>,
    pub boundary: Vec<i32>,
    pub patch: Vec<i32>,
}

fn integer_rows(section: &SyntaxNode) -> Vec<Vec<i32>> {
    nodes(section, SyntaxKind::IntegerRow)
        .iter()
        .map(|row| {
            nodes(row, SyntaxKind::SignedInteger)
                .iter()
                .map(|n| {
                    let t = tokens(n);
                    let v = t.last().unwrap().text().parse::<i32>().unwrap();
                    if t.len() == 2 { -v } else { v }
                })
                .collect()
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MatrixGenerator {
    pub name: SmolStr,
    pub entries: Vec<Vec<i32>>,
    pub adjoint: SmolStr,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Space {
    pub basis: Vec<SmolStr>,
    pub roots: u32,
    pub statistics: u32,
    pub grades: Vec<i32>,
    pub generators: Vec<MatrixGenerator>,
    pub relations: Vec<Vec<SmolStr>>,
}

fn space(decl: &SyntaxNode) -> Option<Space> {
    let numbers = tokens(decl);
    let mut orders = numbers
        .iter()
        .filter(|t| t.kind() == TokenKind::Number)
        .filter_map(|t| t.text().parse::<u32>().ok());
    Some(Space {
        basis: names(&node(decl, SyntaxKind::StateBasis)?),
        roots: orders.next()?,
        statistics: orders.next()?,
        grades: integer_rows(&node(decl, SyntaxKind::StateGrades)?).pop()?,
        generators: nodes(decl, SyntaxKind::MatrixGenerator)
            .iter()
            .map(|g| {
                let n = names(g);
                MatrixGenerator {
                    name: n[0].clone(),
                    adjoint: n[1].clone(),
                    entries: integer_rows(g),
                }
            })
            .collect(),
        relations: nodes(decl, SyntaxKind::MatrixRelation)
            .iter()
            .map(names)
            .collect(),
    })
}

fn geometry(decl: &SyntaxNode) -> Geometry {
    use SyntaxKind::*;
    let rows = |k| node(decl, k).map(|n| integer_rows(&n)).unwrap_or_default();
    Geometry {
        surface: tokens(decl).last().and_then(|t| match t.text() {
            "torus" => Some(PatchSurface::Torus),
            "cylinder" => Some(PatchSurface::Cylinder),
            _ => None,
        }),
        vertices: tokens(decl)
            .iter()
            .find(|t| t.kind() == TokenKind::Number)
            .and_then(|t| t.text().parse().ok()),
        vertex_labels: node(decl, VertexLabels)
            .map(|n| names(&n))
            .unwrap_or_default(),
        edge_labels: node(decl, EdgeLabels)
            .map(|n| names(&n))
            .unwrap_or_default(),
        vectors: rows(PrimitiveVectors),
        sites: rows(SitePositions),
        bonds: rows(BondOrbits),
        faces: rows(FaceOrbits),
        hyperedges: rows(Hyperedges),
        boundary: rows(BoundaryVertices).pop().unwrap_or_default(),
        patch: rows(PatchSize).pop().unwrap_or_default(),
    }
}

/// What the description after `given NAME :` declares.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Given {
    Geometry(Geometry),
    Space(Space, SiteSet),
    Lattice(Lattice),
    Cluster(Cluster),
    Boundary(Boundary),
    Field(Field),
    IndexedField(Vec<IndexBinding>),
    EdgeBasis {
        group: SmolStr,
        sites: SiteSet,
        index: Option<IndexBinding>,
    },
    Qudit {
        group: SmolStr,
        sites: Option<SiteSet>,
    },
    StringNet {
        category: SmolStr,
        sites: SiteSet,
    },
    FiniteGroup(Option<GroupExpr>),
    Subgroup {
        of: SmolStr,
    },
    /// `data from "gap.csv" with columns J, Δ ± σ`.
    Dataset {
        file: SmolStr,
        columns: Vec<DataColumn>,
    },
    ModelOmission {
        description: Option<SmolStr>,
        scale: Option<SmolStr>,
        targets: Vec<SmolStr>,
    },
    FusionCategory {
        theory: Theory,
        f_symbols: Vec<FSymbol>,
    },
    TopoOrder {
        theory: Theory,
        excitations: Vec<Excitation>,
    },
    Ribbon {
        group: SmolStr,
        /// The product rule; `fixed` unless `endpoint` is written.
        endpoint: bool,
    },
    Symmetry {
        generators: Vec<SmolStr>,
        actions: Vec<GeneratorAction>,
    },
    SymmetryGroup {
        inversion: bool,
        time_reversal: bool,
    },
    SpinRotations(Vec<SmolStr>),
    SpinGroup(Vec<SpinGroupGenerator>),
    State {
        equilibrium: bool,
        sector: Option<SmolStr>,
        hamiltonian: Option<SmolStr>,
        group: SmolStr,
    },
    Response(Response),
    TensorQuantity(TensorQuantity),
    Model(Model),
    Carrier(Carrier),
    Sector,
    Number(NumberSort, Option<SmolStr>),
    StrictIndex(SmolStr),
    BaseDimension,
    Physical(Physical),
}

/// The production node of a `TypeDesc`, if its description matched one.
pub fn given_production(type_desc: &SyntaxNode) -> Option<SyntaxNode> {
    type_desc.children().into_iter().next()
}

/// Read the declaration of a production node of the `given` table.
pub fn given(decl: &SyntaxNode) -> Option<Given> {
    Some(match decl.kind() {
        SyntaxKind::SpaceDecl => Given::Space(space(decl)?, sites(decl)?),
        SyntaxKind::CrystalDecl | SyntaxKind::GraphDecl => Given::Geometry(geometry(decl)),
        SyntaxKind::LatticeDecl => Given::Lattice(lattice(decl)?),
        SyntaxKind::ClusterDecl => Given::Cluster(cluster(decl)?),
        SyntaxKind::BoundaryDecl => Given::Boundary(boundary(decl)?),
        SyntaxKind::FieldDecl => Given::Field(field(decl)),
        SyntaxKind::IndexedFieldDecl => Given::IndexedField(index_bindings(decl)),
        SyntaxKind::EdgeBasisDecl => Given::EdgeBasis {
            group: name(decl)?,
            sites: sites(decl)?,
            index: index_bindings(decl).into_iter().next(),
        },
        SyntaxKind::QuditDecl => Given::Qudit {
            group: name(decl)?,
            sites: sites(decl),
        },
        SyntaxKind::StringNetDecl => Given::StringNet {
            category: name(decl)?,
            sites: sites(decl)?,
        },
        SyntaxKind::FiniteGroupDecl => Given::FiniteGroup(group_expr(decl)),
        SyntaxKind::SubgroupDecl => Given::Subgroup { of: name(decl)? },
        SyntaxKind::DatasetDecl => Given::Dataset {
            file: node(decl, SyntaxKind::StringLit)?
                .trimmed_text()
                .trim_matches('"')
                .into(),
            columns: nodes(decl, SyntaxKind::DataColumn)
                .iter()
                .filter_map(|column| {
                    let mut written = names(column).into_iter();
                    Some(DataColumn {
                        unit: node(column, SyntaxKind::Unit).map(|n| n.trimmed_text().into()),
                        name: written.next()?,
                        uncertainty: written.next(),
                        correlations: node(column, SyntaxKind::StringLit)
                            .map(|file| file.trimmed_text().trim_matches('"').into()),
                    })
                })
                .collect(),
        },
        SyntaxKind::ModelOmissionDecl => Given::ModelOmission {
            description: node(decl, SyntaxKind::StringLit)
                .map(|s| s.trimmed_text().trim_matches('"').into()),
            scale: node(decl, SyntaxKind::NumberLit).map(|n| n.trimmed_text().into()),
            targets: names(decl),
        },
        SyntaxKind::FusionCategoryDecl => Given::FusionCategory {
            theory: theory(decl)?,
            f_symbols: nodes(decl, SyntaxKind::FSymbol)
                .iter()
                .filter_map(f_symbol)
                .collect(),
        },
        SyntaxKind::TopoOrderDecl => Given::TopoOrder {
            theory: theory(decl)?,
            excitations: nodes(decl, SyntaxKind::ExcitationMap)
                .iter()
                .filter_map(excitation)
                .collect(),
        },
        SyntaxKind::RibbonDecl => Given::Ribbon {
            group: name(decl)?,
            endpoint: has(decl, "endpoint"),
        },
        SyntaxKind::SymmetryDecl => Given::Symmetry {
            generators: names(decl),
            actions: nodes(decl, SyntaxKind::GeneratorAction)
                .iter()
                .filter_map(generator_action)
                .collect(),
        },
        SyntaxKind::SymmetryGroupDecl => Given::SymmetryGroup {
            inversion: has(decl, "inversion") || has(decl, "parity"),
            time_reversal: has(decl, "reversal"),
        },
        SyntaxKind::SpinRotationsDecl => Given::SpinRotations(names(decl)),
        SyntaxKind::SpinGroupDecl => Given::SpinGroup(spin_group_generators(decl)),
        SyntaxKind::StateDecl => {
            let mut written = names(decl);
            let sector = if has(decl, "sector") {
                Some(written.pop()?)
            } else {
                None
            };
            let group = written.pop()?;
            Given::State {
                sector,
                equilibrium: has(decl, "equilibrium"),
                hamiltonian: written.pop(),
                group,
            }
        }
        SyntaxKind::ResponseDecl => Given::Response(response(decl)?),
        SyntaxKind::TensorQuantityDecl => Given::TensorQuantity(TensorQuantity {
            label: phrase_words(&node(decl, SyntaxKind::QuantityLabel)?),
            quantity: quantity(&node(decl, SyntaxKind::QuantityLabel)?),
            state: name(decl),
            parts: response_parts(decl),
        }),
        SyntaxKind::ModelDecl => Given::Model(Model {
            critical: has(decl, "critical"),
            family: node(decl, SyntaxKind::ModelFamily).map(|n| spelled(&n)),
        }),
        SyntaxKind::CarrierDecl => Given::Carrier(if has(decl, "amplitude") {
            Carrier::Amplitude
        } else if has(decl, "loop") {
            Carrier::LoopIntegral
        } else if has(decl, "IBP") {
            Carrier::IbpRelation
        } else if has(decl, "correlator") {
            Carrier::Correlator
        } else {
            Carrier::Operator
        }),
        SyntaxKind::SectorDecl => Given::Sector,
        SyntaxKind::NumberDecl => Given::Number(
            if has(decl, "positive") {
                NumberSort::PositiveInteger
            } else if has(decl, "integer") {
                NumberSort::Integer
            } else if has(decl, "small") {
                NumberSort::SmallParameter
            } else {
                NumberSort::Real
            },
            node(decl, SyntaxKind::NumberLit)
                .map(|n| n.trimmed_text().into())
                .or_else(|| name(decl)),
        ),
        SyntaxKind::StrictIndexDecl => Given::StrictIndex(name(decl)?),
        SyntaxKind::BaseDimensionDecl => Given::BaseDimension,
        SyntaxKind::PhysicalDecl => Given::Physical(physical(decl)),
        _ => return None,
    })
}

/// The free-form title of a `model` statement.
pub fn model_title(stmt: &SyntaxNode) -> Option<String> {
    let title: String = stmt
        .descendants_tokens()
        .iter()
        .skip_while(|t| t.kind() != TokenKind::KwModel)
        .skip(1)
        .filter(|t| t.kind() != TokenKind::Comment)
        .map(SyntaxToken::text)
        .collect();
    Some(title.trim().to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::span::FileId;

    fn read(description: &str) -> Given {
        let source = format!("given X : {description}\n");
        let parsed = crate::parse(&source, FileId(0));
        assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
        let statement = parsed.syntax().children().remove(0);
        let desc = node(&statement, SyntaxKind::TypeDesc).unwrap();
        given(&given_production(&desc).unwrap()).unwrap()
    }

    #[test]
    fn a_lattice_reads_its_geometry() {
        let Given::Lattice(lattice) = read(
            "honeycomb lattice on a torus (circumference L, height 2, lattice constant a : length) with basis (a₁, a₂)",
        ) else {
            panic!()
        };
        assert_eq!(lattice.cell, "honeycomb");
        assert_eq!(lattice.topology, Some(LatticeSurface::Torus));
        assert_eq!(lattice.circumference, Some(Extent::Symbol("L".into())));
        assert_eq!(lattice.height, Some(Extent::Fixed("2".into())));
        assert_eq!(lattice.constant.unwrap().name, "a");
        assert_eq!(lattice.basis.unwrap(), ["a₁", "a₂"]);
    }

    #[test]
    fn a_cluster_reads_its_shape_and_size() {
        let Given::Cluster(cluster) = read("periodic triangular cluster of 3×3 sites") else {
            panic!()
        };
        assert_eq!(cluster.periodic, Some(true));
        assert_eq!(cluster.shape, ClusterShape::Patch("triangular"));
        assert_eq!(
            cluster.size,
            Some((Extent::Fixed("3".into()), Some(Extent::Fixed("3".into()))))
        );
    }

    #[test]
    fn a_field_reads_its_species_and_sites() {
        let Given::Field(field) = read("ℤ_3 parafermion on vertices(Λ)") else {
            panic!()
        };
        assert_eq!(field.species, Some(Species::Parafermion));
        assert_eq!(field.order, Some(3));
        assert_eq!(
            field.sites,
            Some(SiteSet {
                cells: Some(CellSet::Vertices),
                lattice: "Λ".into()
            })
        );
        let Given::Field(field) = read("spin-3/2 on Λ") else {
            panic!()
        };
        assert_eq!(field.spin.unwrap().two_s(), Some(3));
    }

    #[test]
    fn an_action_reads_modes_and_images() {
        let Given::Symmetry {
            generators,
            actions,
        } = read(
            "symmetry generated by P, S with P : (c↑_i, c↓_i) ↦ (c↑_{3−i}, c↓_{3−i}), S : (c↑_i, c↓_i) ↦ (c↓_i, −c↑_i)",
        )
        else {
            panic!()
        };
        assert_eq!(generators, ["P", "S"]);
        assert_eq!(actions.len(), 2);
        assert_eq!(actions[0].images[0][0].mode.field, "c↑");
        let site = &actions[0].images[0][0].mode.site;
        assert_eq!(site.len(), 2);
        assert!(site[1].negative && site[1].text == "i");
        assert!(actions[1].images[1][0].negative);
    }

    #[test]
    fn a_physical_identity_reads_its_clauses() {
        let Given::Physical(physical) =
            read("energy per length², 𝒯-odd ± σ from neural potential M")
        else {
            panic!()
        };
        let PhysicalClause::Quantity { factors, .. } = &physical.clauses[0] else {
            panic!()
        };
        assert_eq!(factors[0].power, Some(1));
        assert_eq!(factors[1].power, Some(-2));
        assert_eq!(
            physical.clauses[1],
            PhysicalClause::Parity {
                time: true,
                odd: true
            }
        );
        let uncertainty = physical.uncertainty.unwrap();
        assert_eq!(uncertainty.spread, "σ");
        assert_eq!(
            uncertainty.source,
            Some(UncertaintySource::NeuralPotential("M".into()))
        );
    }

    #[test]
    fn an_f_symbol_keeps_all_six_labels() {
        let Given::FusionCategory { theory, f_symbols } =
            read("fusion category Vec(ℤ₂) with F[1,1,1,1,0,0] = -1")
        else {
            panic!()
        };
        assert!(theory.name == "Vec" && theory.group.is_some());
        assert_eq!(f_symbols[0].labels, ["1", "1", "1", "1", "0", "0"]);
        assert!(f_symbols[0].value.negative);
    }

    #[test]
    fn a_topological_order_reads_its_detectors() {
        let Given::TopoOrder {
            theory,
            excitations,
        } = read("topological order D(ℤ₂ × ℤ₂) with e ↔ A_v = −1, m ↔ B_p = −1 or P_j = −1")
        else {
            panic!()
        };
        assert_eq!(theory.group.unwrap().factors, ["ℤ₂", "ℤ₂"]);
        assert_eq!(excitations[1].detectors.len(), 2);
        assert!(excitations[1].detectors[1].value.as_ref().unwrap().negative);
    }
}
