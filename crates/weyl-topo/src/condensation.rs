//! Generate SymTFT tables, boundary candidates and permutations over `Q(ζ_n)`.
//! Search filters and input diagnostics prepare claims for `ModularCheck` in Lean.
//! A symmetry of modular data alone need not lift to a braided autoequivalence.

mod hecke;

use weyl_group::{FinGroup, canonical_group_name};
use weyl_num::{Cyclotomic, Rational};

use crate::fusion::ascii_label;
use crate::{FusionData, GroupCohomology, QuantumDouble, TwistedQuantumDouble};

/// Exact boundary fusion / module category `Mod_A(Z(C))` obtained by condensing a
/// Lagrangian algebra `A` in a bulk modular tensor category `Z(C)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundaryModuleCategory {
    pub name: String,
    pub simple_objects: Vec<String>,
    pub simple_dims: Vec<Cyclotomic>,
    /// Boundary fusion ring `M[x][y][z] = N_{xy}^z`.
    pub fusion_rules: Vec<Vec<Vec<u32>>>,
    /// Exact condensation / forgetful functor branching matrix:
    /// `branching[a][x] = dim Hom_{Mod_A}(F_A(a), x)` for bulk anyon `a` and boundary simple `x`.
    pub branching: Vec<Vec<u32>>,
    /// Multiplicities `K_a = branching[a][0]` of bulk anyons condensing to the boundary vacuum.
    pub algebra_multiplicities: Vec<u32>,
    /// True when at least one simple boundary defect has quantum dimension `d_x != 1`.
    pub non_invertible: bool,
    /// True when every column of `branching[a][x]` (including non-vacuum boundary defects)
    /// has been computed exactly; false when only the vacuum column `branching[a][0] = K_a`
    /// is supplied. Such partial input cannot certify full branching.
    pub branching_complete: bool,
}

impl BoundaryModuleCategory {
    /// Format the image `F_A(a) = ⨁_x n_a^x · x` of a bulk anyon `a`.
    pub fn format_image(&self, bulk_anyon: usize) -> String {
        if !self.branching_complete {
            let k = self
                .algebra_multiplicities
                .get(bulk_anyon)
                .copied()
                .unwrap_or(0);
            return match k {
                0 => "(non-vacuum branching uncomputed)".into(),
                1 => "1 + (non-vacuum branching uncomputed)".into(),
                k => format!("{k}*1 + (non-vacuum branching uncomputed)"),
            };
        }
        let mut parts = Vec::new();
        for (x, &mult) in self.branching[bulk_anyon].iter().enumerate() {
            if mult == 0 {
                continue;
            }
            if mult == 1 {
                parts.push(self.simple_objects[x].clone());
            } else {
                parts.push(format!("{mult}*{}", self.simple_objects[x]));
            }
        }
        if parts.is_empty() {
            "0".into()
        } else {
            parts.join(" + ")
        }
    }
}

/// A realization's images in one common numbering of the boundary simples.
/// Unused columns may be omitted. The kernel checks all their entries are zero
/// on the specified rows as well as comparing the visible multiplicities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchingRealization {
    /// Indices of the visible boundary labels, beginning with the vacuum.
    pub labels: Vec<usize>,
    /// Each declared bulk index and the multiplicities in the visible labels.
    pub images: Vec<(usize, Vec<u32>)>,
}

/// A candidate Lagrangian algebra `A = Σ_a K_a · a` together with its
/// boundary module category `Mod_A`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedLagrangian {
    /// Optional extra claim about an explicitly supplied realization.
    pub realization: Option<BranchingRealization>,
    /// For D(G), the subgroup and normalized cocycle used to induce this algebra.
    pub subgroup_witness: Option<(Vec<u32>, crate::Cocycle)>,
    pub label: String,
    pub aliases: Vec<String>,
    pub multiplicities: Vec<u32>,
    pub quantum_dim: Cyclotomic,
    pub boundary: BoundaryModuleCategory,
}

impl VerifiedLagrangian {
    /// The underlying algebra and module data can be shared by claims that
    /// give different realizations. Each realization is still checked separately.
    pub fn same_boundary(&self, other: &Self) -> bool {
        self.label == other.label
            && self.aliases == other.aliases
            && self.subgroup_witness == other.subgroup_witness
            && self.multiplicities == other.multiplicities
            && self.quantum_dim == other.quantum_dim
            && self.boundary == other.boundary
    }
}

/// A candidate duality on anyon labels, with its action on the boundary list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedDuality {
    pub name: String,
    /// Permutation `perm[a] = Φ(a)` of bulk simple anyons.
    pub perm: Vec<usize>,
    /// Induced mapping of Lagrangian algebra labels `A_i -> Φ(A_i)`.
    pub induced_boundary_map: Vec<(String, Option<String>)>,
}

/// The largest rank on which autoequivalences are enumerated.
const MAX_DUALITY_SEARCH_RANK: usize = 16;

/// A diagnostic may include a negative claim for the Lean checker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CandidateError {
    /// The proposed data violate an explicit equation.
    Refuted(String, ModularClaim),
    /// No candidate can be formed from this input.
    Obstructed(String),
    /// Whether there is one was not decided.
    Undetermined(String),
}

/// A statement about the modular data of a category that a checker can evaluate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModularClaim {
    /// The multiplicities solve the Lagrangian conditions, and the boundary fusion ring and
    /// branching, where complete, are consistent with them.
    Lagrangian(Box<VerifiedLagrangian>),
    /// The multiplicities violate a Lagrangian condition.
    NotLagrangian(Vec<u32>),
    /// The permutation of the anyons fixes the vacuum, `S` and `T`.
    Symmetry(Vec<usize>),
    /// The map of the anyons is no such permutation.
    NotSymmetry(Vec<usize>),
    /// Every modular permutation fixes each listed boundary multiplicity vector.
    NoExchange,
}

/// The source of the instance, for checking the table against the construction.
#[derive(Debug, Clone)]
pub enum ModularOrigin {
    Double(Box<crate::double::DoubleCharacters>),
    Twisted(Box<crate::twisted_double::TwistedCharacters>),
    Chiral(Box<FusionData>),
}

/// Unified exact Drinfeld-center modular tensor category over `Q(ζ_n)`.
#[derive(Debug, Clone)]
pub struct ModularCategory {
    pub origin: ModularOrigin,
    pub name: String,
    pub n: u32,
    pub anyon_names: Vec<String>,
    pub aliases: Vec<Vec<String>>,
    pub dims: Vec<Cyclotomic>,
    /// Total quantum dimension `D = √(Σ_a d_a²) ∈ Q(ζ_n)` (exact in `Q(ζ_n)` for every Drinfeld center).
    pub total_dim: Cyclotomic,
    /// Normalized symmetric unitary modular S-matrix (`S_{0a} = d_a / D`, `S S† = I`, `(ST)³ = S²`).
    pub s: Vec<Vec<Cyclotomic>>,
    /// Topological spins `θ_a = T_{aa}`.
    pub t: Vec<Cyclotomic>,
    pub lagrangians: Vec<VerifiedLagrangian>,
}

/// Quantum dimension of the object specified by a complete multiplicity vector.
fn object_dimension(n: u32, dims: &[Cyclotomic], k: &[u32]) -> Cyclotomic {
    dims.iter()
        .zip(k)
        .filter(|&(_, &m)| m != 0)
        .fold(Cyclotomic::zero(n), |sum, (d, &m)| {
            &sum + &d.scale(&Rational::from_i64(i64::from(m)))
        })
}

fn first_nonboson(t: &[Cyclotomic], k: &[u32]) -> Option<usize> {
    k.iter()
        .zip(t)
        .position(|(&m, spin)| m > 0 && !spin.is_one())
}

fn first_failed_s_row(
    n: u32,
    s: &[Vec<Cyclotomic>],
    k: &[u32],
) -> Option<(usize, Cyclotomic, Cyclotomic)> {
    s.iter().zip(k).enumerate().find_map(|(i, (row, &m))| {
        let actual = object_dimension(n, row, k);
        let expected = Cyclotomic::from_i64(n, i64::from(m));
        (actual != expected).then_some((i, actual, expected))
    })
}

/// Only diagnose unmatched user input. Generated candidates go directly to Lean.
fn diagnose_lagrangian(
    n: u32,
    dims: &[Cyclotomic],
    total_dim: &Cyclotomic,
    s: &[Vec<Cyclotomic>],
    t: &[Cyclotomic],
    k: &[u32],
) -> Result<(), String> {
    let m = dims.len();
    if k.len() != m {
        return Err("multiplicity vector length mismatch".into());
    }
    if k[0] != 1 {
        return Err(format!(
            "Lagrangian algebra must contain vacuum with multiplicity 1 (got {})",
            k[0]
        ));
    }
    if let Some(a) = first_nonboson(t, k) {
        return Err(format!(
            "condensation obstructed: anyon #{a} has nontrivial topological spin θ = {} ≠ 1",
            t[a]
        ));
    }
    let dim_a = object_dimension(n, dims, k);
    if &dim_a != total_dim {
        return Err(format!(
            "quantum dimension d_A = {dim_a} does not equal bulk total quantum dimension D = {total_dim}"
        ));
    }
    if let Some((a, sk, expected)) = first_failed_s_row(n, s, k) {
        return Err(format!(
            "modular invariance (S·K = K) failed at anyon #{a}: (S·K)[{a}] = {sk}, expected {expected}"
        ));
    }
    Ok(())
}

/// Flux and charge exponents relative to a dual pair of generators.
/// Neither the conjugacy classes nor the character table need to be in power order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CyclicCoordinates {
    flux: Vec<usize>,
    charge: Vec<usize>,
    class_of_flux: Vec<usize>,
    irrep_of_charge: Vec<usize>,
}

impl CyclicCoordinates {
    /// A primitive spin identifies a generating flux and a character dual to it.
    /// Their column and row give both coordinate permutations. The Lean certificate
    /// independently checks every product and every spin against these coordinates.
    pub fn from_spins(n: u32, q: usize, t: &[Cyclotomic]) -> Option<Self> {
        if q == 0 || q.checked_mul(q)? != t.len() || n == 0 || !(n as usize).is_multiple_of(q) {
            return None;
        }
        let step = i64::from(n) / q as i64;
        let roots: Vec<_> = (0..q)
            .map(|k| Cyclotomic::root(n, k as i64 * step))
            .collect();
        let generator = t.iter().position(|z| z == &roots[1 % q])?;
        let decode = |start: usize, stride: usize| {
            let mut exponents = Vec::with_capacity(q);
            let mut inverse = vec![q; q];
            for i in 0..q {
                let at = start + i * stride;
                let k = roots.iter().position(|z| z == &t[at])?;
                if inverse[k] != q {
                    return None;
                }
                inverse[k] = i;
                exponents.push(k);
            }
            Some((exponents, inverse))
        };
        let (flux, class_of_flux) = decode(generator % q, q)?;
        let (charge, irrep_of_charge) = decode((generator / q) * q, 1)?;
        Some(Self {
            flux,
            charge,
            class_of_flux,
            irrep_of_charge,
        })
    }

    pub fn fluxes(&self) -> &[usize] {
        &self.flux
    }

    pub fn charges(&self) -> &[usize] {
        &self.charge
    }

    pub fn coordinates(&self, index: usize) -> (usize, usize) {
        let q = self.flux.len();
        (self.flux[index / q], self.charge[index % q])
    }

    pub fn index(&self, flux: usize, charge: usize) -> usize {
        let q = self.flux.len();
        self.class_of_flux[flux % q] * q + self.irrep_of_charge[charge % q]
    }
}

fn cyclic_anyon_labels(
    order: u32,
    class: usize,
    charge_exp: usize,
    raw_class: usize,
    raw_irrep: usize,
) -> (String, Vec<String>) {
    if order == 2 {
        match (class, charge_exp) {
            (0, 0) => ("1".into(), vec!["I".into(), "[0;0]".into(), "e0m0".into()]),
            (0, 1) => ("e".into(), vec![format!("[0;{raw_irrep}]"), "e1m0".into()]),
            (1, 0) => ("m".into(), vec![format!("[1;{raw_irrep}]"), "e0m1".into()]),
            (1, 1) => (
                "f".into(),
                vec![
                    "em".into(),
                    "psi".into(),
                    format!("[1;{raw_irrep}]"),
                    "e1m1".into(),
                ],
            ),
            _ => unreachable!(),
        }
    } else {
        let primary = match (class, charge_exp) {
            (0, 0) => "1".to_string(),
            (0, 1) => "e".to_string(),
            (0, r) => format!("e{r}"),
            (1, 0) => "m".to_string(),
            (c, 0) => format!("m{c}"),
            (1, 1) => "em".to_string(),
            (c, r) => format!("e{r}m{c}"),
        };
        let mut al = vec![
            format!("[{raw_class};{raw_irrep}]"),
            format!("e{charge_exp}m{class}"),
        ];
        if class == 0 && charge_exp == 0 {
            al.push("I".into());
        }
        if class == 0 && charge_exp > 1 {
            al.push(format!("e^{charge_exp}"));
        }
        if charge_exp == 0 && class > 1 {
            al.push(format!("m^{class}"));
        }
        if class == 1 && charge_exp == 1 {
            al.push("f".into());
        }
        (primary, al)
    }
}

/// Precomputed `O(1)` pointed fusion table for an abelian quantum double `D(G)`
/// avoiding repeated `O(m)` Verlinde sums across every intermediate subgroup boundary.
struct AbelianPointedProduct {
    ord: usize,
    group: FinGroup,
    irrep_mul: Vec<Vec<usize>>,
    anyon_elem_irrep: Vec<(u32, usize)>,
    elem_irrep_to_anyon: Vec<usize>,
}

impl AbelianPointedProduct {
    fn build(qd: &QuantumDouble) -> Result<Self, String> {
        let g = &qd.group;
        let ord = g.order as usize;
        let table0 = &qd.centralizers[0].table;
        if table0.n_irreps() != ord {
            return Err("abelian quantum double character table size mismatch".into());
        }
        let mut irrep_mul = vec![vec![0usize; ord]; ord];
        for (r1, row) in irrep_mul.iter_mut().enumerate() {
            for (r2, slot) in row.iter_mut().enumerate() {
                let prod_r = (0..ord)
                    .find(|&r3| {
                        (0..g.order).all(|x| {
                            table0.value(r1, x) * table0.value(r2, x) == *table0.value(r3, x)
                        })
                    })
                    .ok_or_else(|| "abelian character product failed to close".to_string())?;
                *slot = prod_r;
            }
        }
        let m = qd.anyons.len();
        let mut anyon_elem_irrep = vec![(0u32, 0usize); m];
        let mut elem_irrep_to_anyon = vec![usize::MAX; ord * ord];
        for (idx, a) in qd.anyons.iter().enumerate() {
            let elem = qd.classes[a.class][0];
            let z = &qd.centralizers[a.class];
            let r0 = if (0..g.order).all(|x| z.table.value(a.irrep, x) == table0.value(a.irrep, x))
            {
                a.irrep
            } else {
                (0..ord)
                    .find(|&r| {
                        (0..g.order).all(|x| z.table.value(a.irrep, x) == table0.value(r, x))
                    })
                    .ok_or_else(|| "abelian centralizer character mismatch".to_string())?
            };
            anyon_elem_irrep[idx] = (elem, r0);
            elem_irrep_to_anyon[(elem as usize) * ord + r0] = idx;
        }
        Ok(Self {
            ord,
            group: g.clone(),
            irrep_mul,
            anyon_elem_irrep,
            elem_irrep_to_anyon,
        })
    }

    fn fuse(&self, a: usize, b: usize) -> usize {
        let (e1, r1) = self.anyon_elem_irrep[a];
        let (e2, r2) = self.anyon_elem_irrep[b];
        let e3 = self.group.multiply(e1, e2) as usize;
        let r3 = self.irrep_mul[r1][r2];
        self.elem_irrep_to_anyon[e3 * self.ord + r3]
    }
}

fn s3_anyon_labels(index: usize, qd: &QuantumDouble) -> (String, Vec<String>) {
    // Standard alphabetical convention A..H for the 8 anyons of D(S₃):
    // Class 0 (identity): A=[1,1], B=[1,ε], C=[1,σ]
    // Class 1 (order 3 or 2 depending on FinGroup::symmetric(3)): map deterministically by
    // class size and irrep degree so standard labels A..H always align with physics literature.
    let a = &qd.anyons[index];
    let class_len = qd.classes[a.class].len();
    let deg = qd.centralizers[a.class].table.degree(a.irrep);
    let raw = qd.anyon_name(index);
    let canonical = if class_len == 1 {
        match (deg, a.irrep) {
            (1, 0) => "A",
            (1, _) => "B",
            (2, _) => "C",
            _ => "?",
        }
    } else if class_len == 2 {
        // 3-cycle class (size 2, centralizer Z_3): irreps D (trivial), G (ω), H (ω²)
        if qd.t[index].is_one() {
            "D"
        } else if qd.t[index] == Cyclotomic::root(qd.n, i64::from(qd.n / 3)) {
            "G"
        } else {
            "H"
        }
    } else {
        // Transposition class (size 3, centralizer Z_2): irreps F (+1 boson), E (-1 fermion)
        if qd.t[index].is_one() { "F" } else { "E" }
    };
    let mut aliases = vec![raw];
    if index == 0 {
        aliases.push("1".into());
        aliases.push("I".into());
    }
    (canonical.to_string(), aliases)
}

/// Whether `g` is `S₃`, the only nonabelian group of order six.
fn is_s3(g: &FinGroup) -> bool {
    g.order == 6 && !g.is_abelian()
}

/// The electric boundary forgets the (possibly projective) charge. Its degree
/// is the bulk dimension divided by the size of the flux conjugacy class.
fn electric_boundary(
    name: String,
    g: &FinGroup,
    n: u32,
    classes: &[Vec<u32>],
    anyons: &[crate::DoubleAnyon],
) -> BoundaryModuleCategory {
    let ord = g.order as usize;
    let simple_objects = (0..ord)
        .map(|x| if x == 0 { "1".into() } else { format!("g{x}") })
        .collect();
    let mut fusion_rules = vec![vec![vec![0u32; ord]; ord]; ord];
    for (x, row) in fusion_rules.iter_mut().enumerate() {
        for (y, cell) in row.iter_mut().enumerate() {
            cell[g.multiply(x as u32, y as u32) as usize] = 1;
        }
    }
    let mut branching = vec![vec![0u32; ord]; anyons.len()];
    for (row, a) in branching.iter_mut().zip(anyons) {
        let class = &classes[a.class];
        for &elem in class {
            row[elem as usize] = a.dim / class.len() as u32;
        }
    }
    BoundaryModuleCategory {
        name,
        simple_objects,
        simple_dims: vec![Cyclotomic::one(n); ord],
        fusion_rules,
        algebra_multiplicities: branching.iter().map(|row| row[0]).collect(),
        branching,
        non_invertible: false,
        branching_complete: true,
    }
}

/// Boundary fusion in a pointed category is the product of cosets.
fn pointed_quotient(
    name: String,
    n: u32,
    multiplicities: &[u32],
    fuse: impl Fn(usize, usize) -> Result<usize, String>,
) -> Result<BoundaryModuleCategory, String> {
    let m = multiplicities.len();
    let condensed: Vec<usize> = multiplicities
        .iter()
        .enumerate()
        .filter_map(|(i, &k)| (k > 0).then_some(i))
        .collect();
    let mut coset_of = vec![usize::MAX; m];
    let mut reps = Vec::new();
    for a in 0..m {
        if coset_of[a] != usize::MAX {
            continue;
        }
        for &c in &condensed {
            coset_of[fuse(a, c)?] = reps.len();
        }
        reps.push(a);
    }
    let r = reps.len();
    let simple_objects = (0..r)
        .map(|c| if c == 0 { "1".into() } else { format!("x{c}") })
        .collect();
    let mut fusion_rules = vec![vec![vec![0u32; r]; r]; r];
    for (i, &a) in reps.iter().enumerate() {
        for (j, &b) in reps.iter().enumerate() {
            fusion_rules[i][j][coset_of[fuse(a, b)?]] = 1;
        }
    }
    let mut branching = vec![vec![0u32; r]; m];
    for (row, c) in branching.iter_mut().zip(coset_of) {
        row[c] = 1;
    }
    Ok(BoundaryModuleCategory {
        name,
        simple_objects,
        simple_dims: vec![Cyclotomic::one(n); r],
        fusion_rules,
        branching,
        algebra_multiplicities: multiplicities.to_vec(),
        non_invertible: false,
        branching_complete: true,
    })
}

/// Model of the boundary category for an inducing pair.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum GroupBoundaryKind {
    Electric,
    Magnetic,
    Hecke,
}

/// The public boundary name and the precise pair it denotes. Equal-order
/// subgroup classes are numbered in the canonical enumeration order.
pub struct GroupBoundaryName {
    pub kind: GroupBoundaryKind,
    pair: crate::double::InducingPair,
    label: String,
    aliases: Vec<String>,
    name: String,
}

impl GroupBoundaryName {
    pub fn matches(&self, a: &VerifiedLagrangian) -> bool {
        a.label == self.label
            && a.aliases == self.aliases
            && a.boundary.name == self.name
            && a.subgroup_witness
                .as_ref()
                .is_some_and(|(h, psi)| h == &self.pair.subgroup && psi == &self.pair.cocycle)
    }

    fn enumerate(g: &FinGroup) -> Result<Vec<Self>, String> {
        let mut out = Vec::new();
        let mut labels = std::collections::BTreeMap::<String, Vec<usize>>::new();
        for pair in crate::double::InducingPair::enumerate(g)? {
            let (kind, label, aliases, name) = boundary_label(g, &pair);
            labels.entry(label.clone()).or_default().push(out.len());
            out.push(Self {
                kind,
                pair,
                label,
                aliases,
                name,
            });
        }
        // Keep the unsuffixed shorthand as an alias so ambiguous lookups fail.
        for (base, indices) in labels {
            if indices.len() > 1 {
                for (i, index) in indices.into_iter().enumerate() {
                    let entry = &mut out[index];
                    entry.label = format!("{base}_{}", i + 1);
                    entry.aliases.push(entry.label.clone());
                    entry.name = format!("{} #{}", entry.name, i + 1);
                }
            }
        }
        Ok(out)
    }
}

fn boundary_label(
    g: &FinGroup,
    lag: &crate::double::InducingPair,
) -> (GroupBoundaryKind, String, Vec<String>, String) {
    let g_name = canonical_group_name(&g.name);
    let size = lag.subgroup.len();
    if size == 1 {
        let aliases = vec![
            "A_Vec".into(),
            "A_e".into(),
            format!("A_Vec({g_name})"),
            "Dirichlet".into(),
        ];
        return (
            GroupBoundaryKind::Electric,
            "A_Vec".into(),
            aliases,
            format!("Vec({g_name})"),
        );
    }
    let trivial = lag.cocycle.is_trivial();
    if size == g.order as usize && trivial {
        let aliases = vec![
            "A_Rep".into(),
            "A_m".into(),
            format!("A_Rep({g_name})"),
            "Neumann".into(),
        ];
        return (
            GroupBoundaryKind::Magnetic,
            "A_Rep".into(),
            aliases,
            format!("Rep({g_name})"),
        );
    }
    let class = &lag.class;
    let (label, name) = if trivial {
        (format!("A_H{size}"), format!("Mod(H={size} <= {g_name})"))
    } else {
        (
            format!("A_H{size}_w{class:?}"),
            format!("Mod(H={size}, w={class:?} <= {g_name})"),
        )
    };
    let mut aliases = vec![label.clone()];
    if is_s3(g) && matches!(size, 2 | 3) {
        aliases.push(format!("A_Z{size}"));
    }
    (GroupBoundaryKind::Hecke, label, aliases, name)
}

fn build_group_double_boundary(
    qd: &QuantumDouble,
    traces: &[crate::RibbonElement],
    lag: &crate::LagrangianAlgebra,
    kind: GroupBoundaryKind,
    name: String,
    abelian_prod: Option<&AbelianPointedProduct>,
) -> Result<BoundaryModuleCategory, String> {
    if kind == GroupBoundaryKind::Electric {
        return Ok(electric_boundary(
            name,
            &qd.group,
            qd.n,
            &qd.classes,
            &qd.anyons,
        ));
    }
    if let Some(prod_table) = abelian_prod
        && kind == GroupBoundaryKind::Hecke
    {
        pointed_quotient(name, qd.n, &lag.multiplicities, |a, b| {
            Ok(prod_table.fuse(a, b))
        })
    } else {
        hecke::boundary(qd, traces, lag, name)
    }
}

/// In a pointed double a set of |G| mutually transparent bosons is already
/// maximal isotropic: the subgroup it generates has size at most |G|. Generate
/// in increasing label order, pruning as soon as a pair braids nontrivially.
fn isotropic_subsets(
    double: &TwistedQuantumDouble,
    remaining: &[usize],
    chosen: &mut Vec<usize>,
    out: &mut Vec<Vec<u32>>,
) {
    let need = double.group.order as usize - chosen.len();
    if need == 0 {
        let mut k = vec![0; double.anyons.len()];
        for &a in chosen.iter() {
            k[a] = 1;
        }
        out.push(k);
        return;
    }
    for (i, &a) in remaining.iter().enumerate() {
        if remaining.len() - i < need {
            break;
        }
        if chosen.iter().all(|&b| double.s[a][b] == double.s[0][0]) {
            chosen.push(a);
            isotropic_subsets(double, &remaining[i + 1..], chosen, out);
            chosen.pop();
        }
    }
}

impl ModularCategory {
    /// Recover the canonical names from the group, independently of the
    /// editable candidate list. No character or fusion tables are rebuilt.
    pub fn group_boundary_names(&self) -> Result<Vec<GroupBoundaryName>, String> {
        let ModularOrigin::Double(d) = &self.origin else {
            return Ok(Vec::new());
        };
        if !d.group.validate() || self.name != format!("D({})", canonical_group_name(&d.group.name))
        {
            return Err("invalid group double source".into());
        }
        GroupBoundaryName::enumerate(&d.group)
    }

    /// A candidate channel for a self-braiding or twist obstruction.
    pub fn nonboson(&self, k: &[u32]) -> Option<usize> {
        first_nonboson(&self.t, k)
    }

    /// Return the candidate dimension, or no value for an incomplete vector.
    pub fn object_dimension(&self, k: &[u32]) -> Option<Cyclotomic> {
        (k.len() == self.dims.len()).then(|| object_dimension(self.n, &self.dims, k))
    }

    /// A row with nonzero residual in S·k − k, and its exact value.
    pub fn s_residual(&self, k: &[u32]) -> Option<(usize, Cyclotomic)> {
        if k.len() != self.dims.len() {
            return None;
        }
        first_failed_s_row(self.n, &self.s, k).map(|(i, actual, expected)| (i, &actual - &expected))
    }

    /// A pair of present channels with no fusion output in the support.
    /// Missing or nonintegral data never serve as a negative witness.
    pub fn unsupported_product(&self, k: &[u32]) -> Option<(usize, usize)> {
        if k.len() != self.dims.len()
            || self.s.len() != k.len()
            || self.s.iter().any(|row| row.len() != k.len())
        {
            return None;
        }
        let support: Vec<_> = (0..k.len()).filter(|&i| k[i] != 0).collect();
        for (pos, &i) in support.iter().enumerate() {
            for &j in &support[pos..] {
                if support
                    .iter()
                    .all(|&out| crate::modular::verlinde(self.n, &self.s, i, j, out) == Some(0))
                {
                    return Some((i, j));
                }
            }
        }
        None
    }

    /// Order of the cyclic group in an untwisted cyclic double.
    pub fn cyclic_order(&self) -> Option<usize> {
        let ModularOrigin::Double(double) = &self.origin else {
            return None;
        };
        let g = &double.group;
        (g.is_abelian() && g.exponent() == g.order).then_some(g.order as usize)
    }

    /// For each boundary, index of the first matching permuted multiplicity vector.
    /// The length of the list is the sentinel for an unlisted boundary.
    pub fn boundary_action(&self, perm: &[usize]) -> Vec<usize> {
        self.lagrangians
            .iter()
            .map(|lag| {
                self.lagrangians
                    .iter()
                    .position(|other| {
                        perm.iter().enumerate().all(|(a, &b)| {
                            lag.multiplicities
                                .get(a)
                                .is_some_and(|k| other.multiplicities.get(b) == Some(k))
                        })
                    })
                    .unwrap_or(self.lagrangians.len())
            })
            .collect()
    }

    /// Construct the exact Drinfeld center `D(G) = Z(Vec_G)` for any finite group `G`.
    pub fn from_quantum_double(group: FinGroup) -> Result<Self, String> {
        let (qd, traces) = QuantumDouble::with_creating_rows(group)?;
        let n = qd.n;
        let m = qd.anyons.len();
        let dims: Vec<Cyclotomic> = qd
            .anyons
            .iter()
            .map(|a| Cyclotomic::from_i64(n, i64::from(a.dim)))
            .collect();
        let total_dim = Cyclotomic::from_i64(n, i64::from(qd.group.order));

        let g_clean = canonical_group_name(&qd.group.name);
        // A finite abelian group is cyclic iff its exponent equals its order (distinguishing
        // Z_4 from Z_2 × Z_2 regardless of ASCII/Unicode product separator spelling).
        let is_cyclic = qd.group.is_abelian() && qd.group.exponent() == qd.group.order;
        let is_s3 = is_s3(&qd.group);
        let cyclic = is_cyclic
            .then(|| CyclicCoordinates::from_spins(n, qd.group.order as usize, &qd.t))
            .flatten();
        let mut anyon_names = Vec::with_capacity(m);
        let mut aliases = Vec::with_capacity(m);
        for (i, a) in qd.anyons.iter().enumerate() {
            let (name, al) = if let Some(coords) = &cyclic {
                let (flux, charge) = coords.coordinates(i);
                cyclic_anyon_labels(qd.group.order, flux, charge, a.class, a.irrep)
            } else if is_s3 {
                s3_anyon_labels(i, &qd)
            } else {
                let raw = qd.anyon_name(i);
                let mut al = vec![raw.clone()];
                if i == 0 {
                    al.push("1".into());
                    al.push("I".into());
                }
                (if i == 0 { "1".into() } else { raw }, al)
            };
            anyon_names.push(name);
            aliases.push(al);
        }

        let abelian_prod = if qd.group.is_abelian() {
            Some(AbelianPointedProduct::build(&qd)?)
        } else {
            None
        };

        let names = GroupBoundaryName::enumerate(&qd.group)?;
        let mut lagrangians = Vec::with_capacity(names.len());
        for entry in names {
            let lag = entry.pair.algebra(&qd)?;
            let boundary = build_group_double_boundary(
                &qd,
                &traces,
                &lag,
                entry.kind,
                entry.name,
                abelian_prod.as_ref(),
            )?;
            lagrangians.push(VerifiedLagrangian {
                realization: None,
                subgroup_witness: Some((lag.subgroup, lag.cocycle)),
                label: entry.label,
                aliases: entry.aliases,
                multiplicities: lag.multiplicities,
                quantum_dim: total_dim.clone(),
                boundary,
            });
        }

        let mc = Self {
            name: format!("D({g_clean})"),
            n,
            anyon_names,
            aliases,
            dims,
            total_dim,
            s: qd.s,
            t: qd.t,
            origin: ModularOrigin::Double(Box::new(qd.characters)),
            lagrangians,
        };
        Ok(mc)
    }

    /// Construct the exact twisted Drinfeld center `D^ω(G) = Z(Vec_G^ω)` for any finite
    /// group `G` and 3-cocycle class `[ω] ∈ H³(G, U(1))`.
    pub fn from_twisted_double(group: FinGroup, cocycle_class: &[u32]) -> Result<Self, String> {
        let h3 = GroupCohomology::compute(&group, 3)?;
        let invs = h3.invariants();
        if cocycle_class.len() != invs.len() {
            return Err(format!(
                "cocycle class length {} does not match H^3({}, U(1)) invariants {:?}",
                cocycle_class.len(),
                group.name,
                invs
            ));
        }
        for (&c, &m) in cocycle_class.iter().zip(invs) {
            if c >= m {
                return Err(format!(
                    "cocycle class coordinate {c} out of range for Z_{m} in H^3({}, U(1))",
                    group.name
                ));
            }
        }
        if cocycle_class.iter().all(|&c| c == 0) {
            return Self::from_quantum_double(group);
        }

        let omega = h3.cocycle(cocycle_class);
        let tqd = TwistedQuantumDouble::new(group.clone(), omega)?;
        let n = tqd.n;
        let m = tqd.anyons.len();
        let dims: Vec<Cyclotomic> = tqd
            .anyons
            .iter()
            .map(|a| Cyclotomic::from_i64(n, i64::from(a.dim)))
            .collect();
        let total_dim = Cyclotomic::from_i64(n, i64::from(tqd.group.order));

        let g_clean = canonical_group_name(&tqd.group.name);
        let is_double_semion = g_clean == "Z2" && cocycle_class == [1];
        let mut anyon_names = Vec::with_capacity(m);
        let mut aliases = Vec::with_capacity(m);
        for (i, a) in tqd.anyons.iter().enumerate() {
            if is_double_semion {
                // Identify 1 (class 0, trivial), b (class 0, nontrivial bosonic), s (θ = +i), sbar (θ = -i)
                let (name, al) = if i == 0 {
                    ("1".into(), vec!["I".into(), "[0;0]".into()])
                } else if a.class == 0 {
                    ("b".into(), vec!["s*sbar".into(), "[0;1]".into()])
                } else if tqd.t[i] == Cyclotomic::root(n, i64::from(n / 4)) {
                    (
                        "s".into(),
                        vec!["semion".into(), format!("[{};{}]", a.class, a.irrep)],
                    )
                } else {
                    (
                        "sbar".into(),
                        vec![
                            "s̄".into(),
                            "s_bar".into(),
                            "antisemion".into(),
                            format!("[{};{}]", a.class, a.irrep),
                        ],
                    )
                };
                anyon_names.push(name);
                aliases.push(al);
            } else {
                let raw = format!("[{};{}]", a.class, a.irrep);
                let mut al = vec![raw.clone()];
                if i == 0 {
                    al.push("1".into());
                    al.push("I".into());
                }
                anyon_names.push(if i == 0 { "1".into() } else { raw });
                aliases.push(al);
            }
        }

        let boundary = electric_boundary(
            format!("Vec_omega({g_clean})"),
            &tqd.group,
            n,
            &tqd.classes,
            &tqd.anyons,
        );
        let mut lagrangians = vec![VerifiedLagrangian {
            realization: None,
            subgroup_witness: None,
            label: if is_double_semion {
                "A_b".into()
            } else {
                "A_Vec".into()
            },
            aliases: vec![
                "A_b".into(),
                "A_Vec".into(),
                "A_e".into(),
                "Dirichlet".into(),
            ],
            multiplicities: boundary.algebra_multiplicities.clone(),
            quantum_dim: total_dim.clone(),
            boundary,
        }];
        // The coset construction needs pointed fusion. An abelian input group
        // need not have a pointed twisted double (projective charges may be larger).
        if tqd.group.order <= 8 && tqd.anyons.iter().all(|a| a.dim == 1) {
            let bosons: Vec<_> = (1..m).filter(|&a| tqd.t[a].is_one()).collect();
            let mut extras = Vec::new();
            isotropic_subsets(&tqd, &bosons, &mut vec![0], &mut extras);
            for k in extras {
                if k == lagrangians[0].multiplicities {
                    continue;
                }
                let index = lagrangians.len();
                let label = format!("A_omega_{index}");
                let boundary =
                    pointed_quotient(format!("Mod_omega_{index}({g_clean})"), n, &k, |a, b| {
                        (0..m)
                            .find(|&z| tqd.fusion(a, b, z) == Some(1))
                            .ok_or_else(|| format!("no product for pointed labels ({a}, {b})"))
                    })?;
                lagrangians.push(VerifiedLagrangian {
                    realization: None,
                    subgroup_witness: None,
                    label: label.clone(),
                    aliases: vec![label],
                    multiplicities: k,
                    quantum_dim: total_dim.clone(),
                    boundary,
                });
            }
        }

        Ok(Self {
            name: format!("D^omega({g_clean},{cocycle_class:?})"),
            n,
            anyon_names,
            aliases,
            dims,
            total_dim,
            s: tqd.s,
            t: tqd.t,
            origin: ModularOrigin::Twisted(Box::new(tqd.characters)),
            lagrangians,
        })
    }

    /// Construct the exact Drinfeld center `Z(C) = C ⊠ C̄` of a modular fusion category `C`
    /// (such as Fibonacci, Ising, or Semion) directly from its verified `N, F, R` data.
    pub fn from_chiral_double(name: &str, data: FusionData) -> Result<Self, String> {
        let n = data.n;
        let r = data.simples();
        let (c_dims, c_twists, c_s_tilde) = data.chiral_data()?;
        // The product formula only applies to a nondegenerate input. Reject e.g.
        // Rep(S₃) before constructing a large table of the wrong kind.
        if crate::linalg::invert(n, &c_s_tilde).is_none() {
            return Err(format!("{name} has degenerate braiding"));
        }

        // Total quantum dimension squared of C is D_C² = Σ d_a² = D_{Z(C)} ∈ Q(ζ_n).
        let d_c_sq = c_dims
            .iter()
            .fold(Cyclotomic::zero(n), |acc, d| &acc + &(d * d));
        let inv_d_c_sq = d_c_sq
            .inv()
            .ok_or_else(|| format!("D({name})² is not invertible"))?;

        let m = r * r;
        let pair_idx = |a: usize, b: usize| a * r + b;
        let mut anyon_names = Vec::with_capacity(m);
        let mut aliases = Vec::with_capacity(m);
        let mut dims = Vec::with_capacity(m);
        let mut t = Vec::with_capacity(m);

        for a in 0..r {
            for b in 0..r {
                let na = &data.names[a];
                let nb = &data.names[b];
                let aa = ascii_label(na).to_string();
                let ab = ascii_label(nb).to_string();
                let primary = format!("({na},{nb}̄)");
                let mut al = vec![
                    format!("({na},{nb})"),
                    format!("({aa},{ab}_bar)"),
                    format!("({aa},{ab})"),
                    format!("{aa}_{ab}bar"),
                    format!("{aa}_{ab}"),
                ];
                if a == 0 && b == 0 {
                    al.push("1".into());
                    al.push("I".into());
                } else if b == 0 {
                    al.push(na.clone());
                    al.push(aa.clone());
                } else if a == 0 {
                    al.push(format!("{nb}̄"));
                    al.push(format!("{ab}_bar"));
                    al.push(format!("{ab}bar"));
                } else if a == b {
                    al.push(format!("{aa}_{ab}bar"));
                    al.push(format!("{na}{nb}̄"));
                }
                anyon_names.push(primary);
                aliases.push(al);
                dims.push(&c_dims[a] * &c_dims[b]);
                t.push(&c_twists[a] * &c_twists[b].conj());
            }
        }

        let mut s = vec![vec![Cyclotomic::zero(n); m]; m];
        for a1 in 0..r {
            for b1 in 0..r {
                let i = pair_idx(a1, b1);
                for a2 in 0..r {
                    for b2 in 0..r {
                        let j = pair_idx(a2, b2);
                        s[i][j] = &(&c_s_tilde[a1][a2] * &c_s_tilde[b1][b2].conj()) * &inv_d_c_sq;
                    }
                }
            }
        }

        // Canonical diagonal Lagrangian algebra A_diag = ⨁_a (a, ā), yielding Mod_{A_diag} = C
        // via the exact tensor-product functor F_{A_diag}(a, b̄) = a ⊗ b.
        let mut k_diag = vec![0u32; m];
        for a in 0..r {
            k_diag[pair_idx(a, a)] = 1;
        }

        let mut c_fusion = vec![vec![vec![0u32; r]; r]; r];
        for (a, plane) in c_fusion.iter_mut().enumerate() {
            for (b, row) in plane.iter_mut().enumerate() {
                for (c, slot) in row.iter_mut().enumerate() {
                    *slot = data.multiplicity(a, b, c) as u32;
                }
            }
        }
        let mut branching = vec![vec![0u32; r]; m];
        for a in 0..r {
            for b in 0..r {
                let b_dual = data.dual(b);
                for (c, slot) in branching[pair_idx(a, b)].iter_mut().enumerate() {
                    *slot = data.multiplicity(a, b_dual, c) as u32;
                }
            }
        }
        let non_invertible = c_dims.iter().any(|d| !d.is_one());

        let lag = VerifiedLagrangian {
            realization: None,
            subgroup_witness: None,
            label: "A_diag".into(),
            aliases: vec![
                "A_diag".into(),
                format!("A_{name}"),
                "Diagonal".into(),
                "Dirichlet".into(),
            ],
            multiplicities: k_diag.clone(),
            quantum_dim: d_c_sq.clone(),
            boundary: BoundaryModuleCategory {
                name: name.to_string(),
                simple_objects: data.names.clone(),
                simple_dims: c_dims,
                fusion_rules: c_fusion,
                branching,
                algebra_multiplicities: k_diag,
                non_invertible,
                branching_complete: true,
            },
        };

        Ok(Self {
            name: format!("Z({name})"),
            origin: ModularOrigin::Chiral(Box::new(data)),
            n,
            anyon_names,
            aliases,
            dims,
            total_dim: d_c_sq,
            s,
            t,
            lagrangians: vec![lag],
        })
    }

    /// Resolve a bulk anyon token (canonical name or alias) to its index.
    pub fn resolve_anyon(&self, token: &str) -> Option<usize> {
        let trimmed = token.trim();
        self.anyon_names
            .iter()
            .position(|n| n == trimmed)
            .or_else(|| {
                self.aliases
                    .iter()
                    .position(|al| al.iter().any(|a| a == trimmed))
            })
    }

    /// Whether every simple anyon is invertible (`d_a = 1`), so that fusion is a group law.
    pub fn is_pointed(&self) -> bool {
        self.dims.iter().all(Cyclotomic::is_one)
    }

    /// The multiplicity of every anyon in `Σ_a K_a · a`.
    fn multiplicities(&self, submitted: &[(&str, u32)]) -> Result<Vec<u32>, String> {
        let mut k = vec![0u32; self.anyon_names.len()];
        for (name, multiplicity) in submitted {
            let Some(idx) = self.resolve_anyon(name) else {
                return Err(format!(
                    "unknown bulk anyon `{name}` in {} (available anyons: {})",
                    self.name,
                    self.anyon_names.join(", ")
                ));
            };
            k[idx] = k[idx]
                .checked_add(*multiplicity)
                .ok_or_else(|| format!("multiplicity of `{name}` exceeds u32"))?;
        }
        Ok(k)
    }

    /// Match a condensation against the generated catalog. Diagnose a failed match
    /// once, retaining the exact input vector for Lean if an equation fails.
    pub fn verify_condensation(
        &self,
        submitted: &[(&str, u32)],
    ) -> Result<VerifiedLagrangian, CandidateError> {
        if submitted.is_empty() {
            return Err(CandidateError::Obstructed(format!(
                "empty condensation algebra submitted for {}",
                self.name
            )));
        }
        // Single named Lagrangian algebra alias (e.g. `A_Vec`, `A_Rep`, `A_diag`).
        // Reject ambiguous shorthand (e.g. bare `A_H2` in `D(Z2 × Z2)`) rather than picking arbitrarily.
        if let [(tok, 1)] = submitted {
            let matches: Vec<&VerifiedLagrangian> = self
                .lagrangians
                .iter()
                .filter(|l| l.label == *tok || l.aliases.iter().any(|a| a == tok))
                .collect();
            if matches.len() == 1 {
                return Ok(matches[0].clone());
            }
            if matches.len() > 1 {
                let choices: Vec<&str> = matches.iter().map(|l| l.label.as_str()).collect();
                return Err(CandidateError::Obstructed(format!(
                    "ambiguous Lagrangian algebra alias `{tok}` in {} matches {} distinct algebras ({}); specify a disambiguated label or explicit anyon summands",
                    self.name,
                    matches.len(),
                    choices.join(", ")
                )));
            }
        }

        let k = self
            .multiplicities(submitted)
            .map_err(CandidateError::Obstructed)?;
        let mut matches = self.lagrangians.iter().filter(|l| l.multiplicities == k);
        if let Some(lag) = matches.next() {
            if matches.next().is_some() {
                return Err(CandidateError::Undetermined(format!(
                    "multiple algebras in {} have these multiplicities; specify an algebra label",
                    self.name
                )));
            }
            return Ok(lag.clone());
        }
        if let Err(reason) =
            diagnose_lagrangian(self.n, &self.dims, &self.total_dim, &self.s, &self.t, &k)
        {
            return Err(CandidateError::Refuted(
                reason,
                ModularClaim::NotLagrangian(k),
            ));
        }
        if let Some((i, j)) = self.unsupported_product(&k) {
            return Err(CandidateError::Refuted(
                format!(
                    "condensation obstructed: anyons #{i} and #{j} have no fusion output among the proposed summands"
                ),
                ModularClaim::NotLagrangian(k),
            ));
        }
        Err(CandidateError::Undetermined(format!(
            "algebra {{{}}} satisfies modular invariants in {} but is not among the {} constructive Lagrangian algebras",
            submitted
                .iter()
                .map(|(name, k)| format!("{k}·{name}"))
                .collect::<Vec<_>>()
                .join(" + "),
            self.name,
            self.lagrangians.len()
        )))
    }

    /// The map of the anyons that `pairs` declares, the identity where it says nothing.
    fn permutation(
        &self,
        duality_name: &str,
        pairs: &[(String, String)],
    ) -> Result<Vec<usize>, String> {
        let m = self.anyon_names.len();
        let mut p: Vec<usize> = (0..m).collect();
        let mut assigned: Vec<Option<usize>> = vec![None; m];
        for (src, dst) in pairs {
            let s_idx = self.resolve_anyon(src).ok_or_else(|| {
                format!(
                    "duality `{duality_name}` references unknown source anyon `{src}` in {}",
                    self.name
                )
            })?;
            let d_idx = self.resolve_anyon(dst).ok_or_else(|| {
                format!(
                    "duality `{duality_name}` references unknown target anyon `{dst}` in {}",
                    self.name
                )
            })?;
            if let Some(prev) = assigned[s_idx]
                && prev != d_idx
            {
                return Err(format!(
                    "duality `{duality_name}` assigns conflicting images `{}` and `{}` to anyon `{}` in {}",
                    self.anyon_names[prev],
                    self.anyon_names[d_idx],
                    self.anyon_names[s_idx],
                    self.name
                ));
            }
            assigned[s_idx] = Some(d_idx);
            p[s_idx] = d_idx;
        }
        Ok(p)
    }

    /// Construct a symmetry of the modular data given either by an explicit
    /// object permutation `[(src, dst)]` or by a standard duality generator (`EM` swap).
    pub fn verify_duality(
        &self,
        duality_name: &str,
        explicit_map: Option<&[(String, String)]>,
    ) -> Result<VerifiedDuality, CandidateError> {
        let perm = if let Some(pairs) = explicit_map {
            self.permutation(duality_name, pairs)
                .map_err(CandidateError::Obstructed)?
        } else {
            // Find a nontrivial modular autoequivalence (S- and T-preserving permutation)
            // exchanging distinct Lagrangian algebras when present.
            self.find_canonical_autoequivalence(duality_name)?
        };

        if explicit_map.is_some()
            && let Err(reason) = self.diagnose_permutation(duality_name, &perm)
        {
            return Err(CandidateError::Refuted(
                reason,
                ModularClaim::NotSymmetry(perm),
            ));
        }

        let induced_boundary_map = self
            .lagrangians
            .iter()
            .zip(self.boundary_action(&perm))
            .map(|(lag, target)| {
                let target_name = self
                    .lagrangians
                    .get(target)
                    .map(|l| l.boundary.name.clone());
                (lag.boundary.name.clone(), target_name)
            })
            .collect();

        Ok(VerifiedDuality {
            name: duality_name.to_string(),
            perm,
            induced_boundary_map,
        })
    }

    /// Find a permutation preserving `S` and `T` that acts
    /// nontrivially on Lagrangian algebras (e.g. `e^r m^c <-> e^c m^r` in `D(Z_n)` for any `n`,
    /// `C <-> D` in `D(S_3)`).
    fn find_canonical_autoequivalence(
        &self,
        duality_name: &str,
    ) -> Result<Vec<usize>, CandidateError> {
        let m = self.anyon_names.len();
        // Exchange the two exponents in dual bases, including for cyclic
        // groups whose first nonidentity element does not generate the group.
        if self.is_pointed()
            && self.resolve_anyon("e").is_some()
            && self.resolve_anyon("m").is_some()
            && let Some(coords) = CyclicCoordinates::from_spins(self.n, m.isqrt(), &self.t)
        {
            let perm: Vec<usize> = (0..m)
                .map(|i| {
                    let (x, y) = coords.coordinates(i);
                    coords.index(y, x)
                })
                .collect();
            if self.exchanges_boundary(&perm)
                && self.diagnose_permutation(duality_name, &perm).is_ok()
            {
                return Ok(perm);
            }
        }
        // Prefer a normalized group cocycle to an arbitrary S,T symmetry
        // when it moves a boundary. This construction needs no permutation
        // search. Keep the established small abelian exchange when available.
        if let ModularOrigin::Double(d) = &self.origin
            && (!d.group.is_abelian() || m > MAX_DUALITY_SEARCH_RANK)
        {
            for (h, psi) in self
                .lagrangians
                .iter()
                .filter_map(|a| a.subgroup_witness.as_ref())
            {
                if let Some((_, image)) = d.cocycle_image(h, psi)
                    && self.exchanges_boundary(&image)
                    && self.diagnose_permutation(duality_name, &image).is_ok()
                {
                    return Ok(image);
                }
            }
        }
        // General exact search for S- and T-preserving autoequivalences on small MTCs that
        // exchange at least two distinct Lagrangian algebras.
        if m > MAX_DUALITY_SEARCH_RANK {
            return Err(CandidateError::Undetermined(format!(
                "the search for a boundary-exchanging autoequivalence is bounded to rank ≤ {MAX_DUALITY_SEARCH_RANK}, and {} has rank {m}; declare the permutation with `realize`",
                self.name
            )));
        }
        {
            let mut candidates: Vec<Vec<usize>> = vec![vec![0]];
            for a in 1..m {
                let mut imgs = Vec::new();
                for b in 1..m {
                    if self.t[a] == self.t[b] && self.dims[a] == self.dims[b] {
                        imgs.push(b);
                    }
                }
                candidates.push(imgs);
            }
            let mut perm = vec![usize::MAX; m];
            perm[0] = 0;
            let mut used = vec![false; m];
            used[0] = true;
            let mut found_swap: Option<Vec<usize>> = None;
            self.search_autoequiv(1, &candidates, &mut perm, &mut used, &mut found_swap);
            if let Some(p) = found_swap {
                return Ok(p);
            }
        }
        Err(CandidateError::Refuted(
            format!(
                "no S- and T-preserving permutation `{duality_name}` of {} moves a listed boundary multiplicity vector",
                self.name
            ),
            ModularClaim::NoExchange,
        ))
    }

    fn diagnose_permutation(&self, duality_name: &str, perm: &[usize]) -> Result<(), String> {
        let m = self.anyon_names.len();
        // Verify bijection, vacuum preservation, and exact S & T invariance.
        let mut seen = vec![false; m];
        for &img in perm {
            if img >= m || seen[img] {
                return Err(format!(
                    "duality `{duality_name}` is not a bijection on the simple anyons of {}",
                    self.name
                ));
            }
            seen[img] = true;
        }
        if perm[0] != 0 {
            return Err(format!(
                "duality `{duality_name}` does not preserve the vacuum anyon of {}",
                self.name
            ));
        }
        for a in 0..m {
            if self.t[perm[a]] != self.t[a] {
                return Err(format!(
                    "duality `{duality_name}` violates topological spin invariance on `{}` -> `{}` (θ = {} ≠ {})",
                    self.anyon_names[a], self.anyon_names[perm[a]], self.t[a], self.t[perm[a]]
                ));
            }
            for b in 0..m {
                if self.s[perm[a]][perm[b]] != self.s[a][b] {
                    return Err(format!(
                        "duality `{duality_name}` violates modular S-matrix invariance on (`{}`, `{}`)",
                        self.anyon_names[a], self.anyon_names[b]
                    ));
                }
            }
        }

        Ok(())
    }

    fn exchanges_boundary(&self, perm: &[usize]) -> bool {
        self.lagrangians.iter().any(|lag| {
            perm.iter()
                .enumerate()
                .any(|(i, &j)| lag.multiplicities[i] != lag.multiplicities[j])
        })
    }

    fn search_autoequiv(
        &self,
        idx: usize,
        candidates: &[Vec<usize>],
        perm: &mut [usize],
        used: &mut [bool],
        found_swap: &mut Option<Vec<usize>>,
    ) {
        if found_swap.is_some() {
            return;
        }
        let m = self.anyon_names.len();
        if idx == m {
            if self.exchanges_boundary(perm) {
                *found_swap = Some(perm.to_vec());
            }
            return;
        }
        for &img in &candidates[idx] {
            if used[img] {
                continue;
            }
            // Incremental S-matrix consistency pruning against all already-assigned indices.
            let mut ok = self.s[img][img] == self.s[idx][idx];
            if ok {
                for prev in 0..idx {
                    if self.s[perm[prev]][img] != self.s[prev][idx] {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }
            perm[idx] = img;
            used[img] = true;
            self.search_autoequiv(idx + 1, candidates, perm, used, found_swap);
            used[img] = false;
            perm[idx] = usize::MAX;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::StringNetPeps;
    use crate::string_net::StringNet;

    #[test]
    fn catalog_misses_and_invalid_input_are_not_kernel_refutations() {
        let mut c = ModularCategory::from_quantum_double(FinGroup::cyclic(2)).unwrap();
        assert!(matches!(
            c.verify_condensation(&[("1", 1), ("f", 1)]),
            Err(CandidateError::Refuted(_, ModularClaim::NotLagrangian(k))) if k == [1,0,0,1]
        ));
        assert!(matches!(
            c.verify_duality("bad", Some(&[("e".into(), "m".into())])),
            Err(CandidateError::Refuted(_, ModularClaim::NotSymmetry(p))) if p == [0,2,2,3]
        ));
        for input in [vec![("missing", 1)], vec![("1", u32::MAX), ("I", 1)]] {
            assert!(matches!(
                c.verify_condensation(&input),
                Err(CandidateError::Obstructed(_))
            ));
        }
        c.lagrangians.clear();
        assert!(matches!(
            c.verify_condensation(&[("1", 1), ("e", 1)]),
            Err(CandidateError::Undetermined(_))
        ));
        assert!(ModularCategory::from_chiral_double("Rep(S3)", FusionData::rep_s3()).is_err());
    }

    #[test]
    fn incompatible_channels_can_pass_the_modular_tests() {
        let c = ModularCategory::from_quantum_double(FinGroup::symmetric(3)).unwrap();
        let input = [("A", 1), ("B", 1), ("C", 1), ("D", 1)];
        let k = c.multiplicities(&input).unwrap();
        diagnose_lagrangian(c.n, &c.dims, &c.total_dim, &c.s, &c.t, &k).unwrap();
        assert!(c.unsupported_product(&k).is_some());
        assert!(matches!(
            c.verify_condensation(&input),
            Err(CandidateError::Refuted(_, ModularClaim::NotLagrangian(v))) if v == k
        ));
        for a in &c.lagrangians {
            assert_eq!(c.unsupported_product(&a.multiplicities), None);
        }
    }

    #[test]
    fn twisted_pointed_quotient_uses_the_same_vacuum_column() {
        // In Z₄ the twist of order two restricts trivially to Z₂, furnishing
        // a second boundary besides the electric one.
        let c = ModularCategory::from_twisted_double(FinGroup::cyclic(4), &[2]).unwrap();
        assert_eq!(c.lagrangians.len(), 2);
        for lag in &c.lagrangians {
            assert_eq!(lag.boundary.simple_objects.len(), 4);
            assert!(
                lag.boundary
                    .branching
                    .iter()
                    .zip(&lag.multiplicities)
                    .all(|(row, &k)| row[0] == k && row.iter().sum::<u32>() == 1)
            );
            assert!(
                diagnose_lagrangian(c.n, &c.dims, &c.total_dim, &c.s, &c.t, &lag.multiplicities)
                    .is_ok()
            );
        }
    }

    #[test]
    fn klein_exchange_keeps_the_original_permutation_with_cocycle_witnesses() {
        let z = FinGroup::cyclic(2);
        let mut category =
            ModularCategory::from_quantum_double(FinGroup::direct_product(&z, &z)).unwrap();
        let symmetry = category.verify_duality("exchange", None).unwrap();
        assert!(category.lagrangians.iter().any(|a| {
            a.subgroup_witness
                .as_ref()
                .is_some_and(|(_, psi)| psi.order == 4 && !psi.is_trivial())
        }));
        // Retain the complete columns and force the legacy modular search.
        for a in &mut category.lagrangians {
            a.subgroup_witness = None;
        }
        assert_eq!(category.verify_duality("exchange", None).unwrap(), symmetry);
    }

    #[test]
    fn five_benchmark_categories_verify_exact_condensation_and_duality() {
        // 1. D(Z_2): 4 anyons, 2 Lagrangian algebras (Vec(Z2), Rep(Z2)), EM swap exchanges them.
        let dz2 = ModularCategory::from_quantum_double(FinGroup::cyclic(2)).unwrap();
        assert_eq!(dz2.anyon_names.len(), 4);
        assert_eq!(dz2.lagrangians.len(), 2);
        let ae = dz2.verify_condensation(&[("1", 1), ("e", 1)]).unwrap();
        assert_eq!(ae.boundary.name, "Vec(Z2)");
        assert!(!ae.boundary.non_invertible);
        let am = dz2.verify_condensation(&[("1", 1), ("m", 1)]).unwrap();
        assert_eq!(am.boundary.name, "Rep(Z2)");
        assert!(dz2.verify_condensation(&[("1", 1), ("f", 1)]).is_err());
        assert!(
            dz2.verify_condensation(&[("1", 1), ("e", 1), ("m", 1)])
                .is_err()
        );
        let em = dz2.verify_duality("EM", None).unwrap();
        assert!(
            em.induced_boundary_map
                .contains(&("Vec(Z2)".into(), Some("Rep(Z2)".into())))
        );

        // 2. D^omega(Z_2) (Double Semion): unique Lagrangian algebra A_b = 1 + b, s obstructed, no EM swap.
        let ds = ModularCategory::from_twisted_double(FinGroup::cyclic(2), &[1]).unwrap();
        assert_eq!(ds.anyon_names.len(), 4);
        assert_eq!(ds.lagrangians.len(), 1);
        let ab = ds.verify_condensation(&[("1", 1), ("b", 1)]).unwrap();
        assert_eq!(ab.boundary.name, "Vec_omega(Z2)");
        assert!(ds.verify_condensation(&[("1", 1), ("s", 1)]).is_err());
        assert!(ds.verify_condensation(&[("1", 1), ("sbar", 1)]).is_err());
        assert!(ds.verify_duality("EM", None).is_err());

        // 3. D(S_3): 8 anyons, 4 Lagrangian algebras; A_Vec = A + B + 2C -> Vec(S3),
        //    A_Rep = A + D + F -> Rep(S3) (non-invertible!), exact C <-> D autoequivalence.
        let ds3 = ModularCategory::from_quantum_double(FinGroup::symmetric(3)).unwrap();
        assert_eq!(ds3.anyon_names.len(), 8);
        assert_eq!(ds3.lagrangians.len(), 4);
        let a_vec = ds3
            .verify_condensation(&[("A", 1), ("B", 1), ("C", 2)])
            .unwrap();
        assert_eq!(a_vec.boundary.name, "Vec(S3)");
        assert!(!a_vec.boundary.non_invertible);
        let a_rep = ds3
            .verify_condensation(&[("A", 1), ("D", 1), ("F", 1)])
            .unwrap();
        assert_eq!(a_rep.boundary.name, "Rep(S3)");
        assert!(a_rep.boundary.non_invertible);
        // Verify exact Frobenius reciprocity image of F = [s, +] in Rep(S3): 1 + σ.
        let f_idx = ds3.resolve_anyon("F").unwrap();
        assert_eq!(a_rep.boundary.format_image(f_idx), "1 + σ");
        // Verify fermionic E is obstructed.
        assert!(ds3.verify_condensation(&[("A", 1), ("E", 1)]).is_err());
        // Verify braided autoequivalence swapping C <-> D (exchanging Vec(S3) <-> Mod(H=3) and Rep(S3) <-> Mod(H=2)).
        let s3_auto = ds3.verify_duality("S3_EM", None).unwrap();
        let c_idx = ds3.resolve_anyon("C").unwrap();
        let d_idx = ds3.resolve_anyon("D").unwrap();
        assert_eq!(s3_auto.perm[c_idx], d_idx);
        assert_eq!(s3_auto.perm[d_idx], c_idx);

        // 4. Z(Fibonacci) = Fib ⊠ Fib̄: 4 anyons, diagonal Lagrangian A = (1,1) + (τ,τ̄) -> Fibonacci.
        let zfib =
            ModularCategory::from_chiral_double("Fibonacci", FusionData::fibonacci()).unwrap();
        assert_eq!(zfib.anyon_names.len(), 4);
        assert_eq!(zfib.lagrangians.len(), 1);
        let afib = zfib
            .verify_condensation(&[("(1,1)", 1), ("(tau,tau_bar)", 1)])
            .unwrap();
        assert_eq!(afib.boundary.name, "Fibonacci");
        assert!(afib.boundary.non_invertible);
        // Chiral (tau, 1) has spin θ_τ != 1 -> obstructed!
        assert!(
            zfib.verify_condensation(&[("(1,1)", 1), ("(tau,1)", 1)])
                .is_err()
        );

        // 5. Z(Ising) = Ising ⊠ Isinḡ: 9 anyons, diagonal Lagrangian A = (1,1) + (σ,σ̄) + (ψ,ψ̄) -> Ising.
        let zising = ModularCategory::from_chiral_double("Ising", FusionData::ising()).unwrap();
        assert_eq!(zising.anyon_names.len(), 9);
        assert_eq!(zising.lagrangians.len(), 1);
        let aising = zising
            .verify_condensation(&[("(1,1)", 1), ("(sigma,sigma_bar)", 1), ("(psi,psi_bar)", 1)])
            .unwrap();
        assert_eq!(aising.boundary.name, "Ising");
        assert!(aising.boundary.non_invertible);
        // Chiral fermion (psi, 1) has spin -1 -> obstructed!
        assert!(
            zising
                .verify_condensation(&[("(1,1)", 1), ("(psi,1)", 1)])
                .is_err()
        );
    }

    #[test]
    fn rep_s3_and_ising_string_nets_and_mpo_fusion_verify_exactly() {
        let rep_s3 = FusionData::rep_s3();
        assert_eq!(rep_s3.simples(), 3);
        let dims = rep_s3.quantum_dimensions().unwrap();
        assert_eq!(dims[0], Cyclotomic::from_i64(2, 1));
        assert_eq!(dims[1], Cyclotomic::from_i64(2, 1));
        assert_eq!(dims[2], Cyclotomic::from_i64(2, 2));

        // Exact MPO pulling-through (pentagon) & closed loop fusion O_a O_b = Σ N_ab^c O_c
        // for Fibonacci, Ising, and Rep(S₃).
        for data in [
            FusionData::fibonacci(),
            FusionData::ising(),
            FusionData::rep_s3(),
        ] {
            let peps = StringNetPeps::from_fusion(data).expect("valid string-net PEPS");
            peps.check_mpo_fusion()
                .expect("exact MPO pulling-through and fusion algebra");
        }

        // Exact Levin-Wen plaquette idempotence & Hermiticity on hexagon faces (plus full
        // 19-edge adjacent commutation on Fibonacci).
        StringNet::fibonacci()
            .verify_adjacent()
            .expect("Fibonacci string-net adjacent commutation");
        StringNet::ising()
            .plaquette_blocks(6)
            .expect("Ising string-net hexagon projectors Hermitian and idempotent");
        StringNet::rep_s3()
            .plaquette_blocks(6)
            .expect("Rep(S₃) string-net hexagon projectors Hermitian and idempotent");
    }

    #[test]
    fn large_cyclic_doubles_and_s3_subgroup_boundaries_verify_cleanly() {
        // D(Z_5) has 25 anyons (> 16 backtracking limit); analytic EM swap must succeed.
        let dz5 = ModularCategory::from_quantum_double(FinGroup::cyclic(5)).unwrap();
        assert_eq!(dz5.anyon_names.len(), 25);
        let em5 = dz5.verify_duality("EM", None).unwrap();
        assert!(
            em5.induced_boundary_map
                .contains(&("Vec(Z5)".into(), Some("Rep(Z5)".into())))
        );

        // D(Z_12) has 144 anyons (> 64); must construct without dense m^3 OOM/slowdown.
        let dz12 = ModularCategory::from_quantum_double(FinGroup::cyclic(12)).unwrap();
        assert_eq!(dz12.anyon_names.len(), 144);
        assert!(dz12.verify_duality("EM", None).is_ok());

        // D(S_3) subgroup boundaries A_{Z2} (Morita-equivalent to Rep(S3)) and A_{Z3} (Vec(S3))
        // must carry exact module categories rather than placeholder defects.
        let ds3 = ModularCategory::from_quantum_double(FinGroup::symmetric(3)).unwrap();
        let a_z2 = ds3
            .verify_condensation(&[("A", 1), ("C", 1), ("F", 1)])
            .unwrap();
        assert_eq!(a_z2.boundary.simple_objects, vec!["1", "ε", "σ"]);
        assert!(a_z2.boundary.non_invertible);
        let a_z3 = ds3
            .verify_condensation(&[("A", 1), ("B", 1), ("D", 2)])
            .unwrap();
        assert_eq!(a_z3.boundary.simple_objects.len(), 6);
        assert!(!a_z3.boundary.non_invertible);

        // D^omega(Z_3, 1) has unique Lagrangian algebra; charge conjugation does NOT exchange
        // distinct boundaries, so canonical `EM` duality must be rejected.
        let dz3_tw = ModularCategory::from_twisted_double(FinGroup::cyclic(3), &[1]).unwrap();
        assert_eq!(dz3_tw.lagrangians.len(), 1);
        assert!(matches!(
            dz3_tw.verify_duality("EM", None),
            Err(CandidateError::Refuted(_, ModularClaim::NoExchange))
        ));

        // Labels follow the group, not its spelling.
        let mut renamed = FinGroup::symmetric(3);
        renamed.name = "Permutations".into();
        let renamed = ModularCategory::from_quantum_double(renamed).unwrap();
        let s3 = ModularCategory::from_quantum_double(FinGroup::symmetric(3)).unwrap();
        assert_eq!(renamed.anyon_names, s3.anyon_names);
        assert_eq!(renamed.lagrangians.len(), s3.lagrangians.len());
        for (a, b) in renamed.lagrangians.iter().zip(&s3.lagrangians) {
            assert_eq!(a.multiplicities, b.multiplicities);
        }

        // D(Z2 × Z2) has three distinct order-2 subgroups; bare `A_H2` must be rejected as
        // ambiguous, while disambiguated `A_H2_1`, `A_H2_2`, `A_H2_3` resolve uniquely.
        let dz2z2 = ModularCategory::from_quantum_double(FinGroup::direct_product(
            &FinGroup::cyclic(2),
            &FinGroup::cyclic(2),
        ))
        .unwrap();
        assert!(
            dz2z2.verify_condensation(&[("A_H2", 1)]).is_err_and(
                |e| matches!(e, CandidateError::Obstructed(m) if m.contains("ambiguous"))
            ),
            "ambiguous bare `A_H2` alias must be rejected in D(Z2xZ2)"
        );
        for unique in ["A_H2_1", "A_H2_2", "A_H2_3"] {
            assert!(
                dz2z2.verify_condensation(&[(unique, 1)]).is_ok(),
                "disambiguated `{unique}` must succeed in D(Z2xZ2)"
            );
        }

        // D(D4) exceeds the permutation search bound, but its nontrivial
        // group cocycle exchanges actual listed boundary vectors.
        let dd4 = ModularCategory::from_quantum_double(FinGroup::dihedral(4)).unwrap();
        assert!(dd4.dims.len() > MAX_DUALITY_SEARCH_RANK);
        let exchange = dd4.verify_duality("exchange", None).unwrap();
        let action = dd4.boundary_action(&exchange.perm);
        assert!(action.iter().all(|&i| i < dd4.lagrangians.len()));
        assert!(action.iter().enumerate().any(|(i, &j)| i != j));
        assert!(dd4.lagrangians.iter().any(|l| {
            let (h, w) = l.subgroup_witness.as_ref().unwrap();
            h.len() > 1 && h.len() < 8 && !w.is_trivial()
        }));
        for lag in &dd4.lagrangians {
            let b = &lag.boundary;
            assert!(b.branching_complete, "{}", lag.label);
            for (i, row) in b.branching.iter().enumerate() {
                assert_eq!(row[0], lag.multiplicities[i]);
                assert_eq!(object_dimension(dd4.n, &b.simple_dims, row), dd4.dims[i]);
            }
            for (i, block) in b.fusion_rules.iter().enumerate() {
                for (j, row) in block.iter().enumerate() {
                    assert_eq!(
                        object_dimension(dd4.n, &b.simple_dims, row),
                        &b.simple_dims[i] * &b.simple_dims[j]
                    );
                }
            }
        }

        // D(Z_4) cyclic charge labeling: `e` must have true cyclic order 4 (braiding S_{e,m} = +i/4
        // or -i/4, NOT -1/4), so `T[em] = i` (order 4) while `T[e2m] = -1` (order 2).
        let dz4 = ModularCategory::from_quantum_double(FinGroup::cyclic(4)).unwrap();
        let em_idx = dz4.resolve_anyon("em").unwrap();
        let e2m_idx = dz4.resolve_anyon("e2m1").unwrap();
        assert_eq!(dz4.t[em_idx], Cyclotomic::root(4, 1));
        assert_eq!(dz4.t[e2m_idx], Cyclotomic::from_i64(4, -1));

        // Conflicting duality assignments via distinct aliases (`e -> m` and `[0;1] -> e`) must fail.
        let dz2 = ModularCategory::from_quantum_double(FinGroup::cyclic(2)).unwrap();
        let conflict = dz2.verify_duality(
            "Conflict",
            Some(&[("e".into(), "m".into()), ("[0;1]".into(), "e".into())]),
        );
        assert!(
            conflict.is_err_and(
                |e| matches!(e, CandidateError::Obstructed(m) if m.contains("conflicting"))
            ),
            "conflicting duality alias assignments must be rejected"
        );
    }
}
