use super::*;

// ---------------------------------------------------------------------------------------
// Concrete clusters: the fermion model handed to a Schrieffer–Wolff expansion
// ---------------------------------------------------------------------------------------

#[derive(Clone)]
pub(in crate::elaborate) struct Cluster {
    pub(super) host: SmolStr,
    pub(super) chain: bool,
    periodic: (bool, bool),
    pub(super) n_sites: i64,
    /// Fermion fields, in declaration order: mode `site0·|species| + s`.
    pub(super) species: Vec<SmolStr>,
    /// Boson fields, in declaration order: boson mode `site0·|bosons| + b`.
    pub(super) bosons: Vec<SmolStr>,
    /// Explicit max occupation per boson field (`0` = untruncated).
    pub(super) boson_caps: Vec<u16>,
    /// The fields of `species` that are Majorana: `γ = c + c†` on the mode.
    majoranas: Vec<SmolStr>,
    /// Spin and qubit fields with `2S`, in declaration order: spin `site0·|spins| + s`.
    /// A qubit field is written with Pauli matrices, `σ = 2S`.
    pub(super) spins: Vec<(SmolStr, u16, bool)>,
    /// Nearest-neighbour bonds `(i, j)`, `i < j`, 1-based, each once.
    pub(super) bonds: Vec<(i64, i64)>,
    hyperedges: Vec<Vec<usize>>,
    /// Set when the cluster is one periodic box of a lattice of symbolic size.
    lattice: Option<crate::sir::SwLattice>,
}

impl Cluster {
    /// A periodic box of `side` cells in each direction of a translation-invariant
    /// lattice whose extents are symbols (or left out on a plane): a periodic chain, a
    /// torus or a plane.
    fn host_box(
        spec: &LatticeSpec,
        side: i64,
        species: &[SmolStr],
        bosons: &[SmolStr],
    ) -> Option<Self> {
        let range = spec
            .cell
            .iter()
            .flat_map(|c| &c.bonds)
            .flat_map(|b| &b.shift)
            .map(|x| i64::from(*x).abs())
            .max()
            .unwrap_or(1)
            .max(1);
        let side = side.checked_mul(range)?;
        let symbolic = |extent: &Extent| matches!(extent, Extent::Symbol(_));
        let (kind, dims) = match &spec.geometry {
            LatticeGeometry::Cluster {
                periodic,
                shape: ClusterShape::Chain | ClusterShape::Ring,
                size: Some((n, None)),
                ..
            } if symbolic(n)
                && (*periodic == Some(true)
                    || matches!(
                        spec.geometry,
                        LatticeGeometry::Cluster {
                            shape: ClusterShape::Ring,
                            ..
                        }
                    )) =>
            {
                (None, (side, 1))
            }
            LatticeGeometry::Cluster {
                periodic,
                shape: shape @ (ClusterShape::Patch | ClusterShape::Torus),
                size: Some((lx, Some(ly))),
                ..
            } if symbolic(lx)
                && symbolic(ly)
                && (*periodic == Some(true) || *shape == ClusterShape::Torus) =>
            {
                (Some(spec.cell.as_deref()?), (side, side))
            }
            LatticeGeometry::Extended {
                surface: Some(crate::hir::LatticeSurface::Torus),
                size: Some((lx, ly)),
                ..
            } if symbolic(lx) && symbolic(ly) => (Some(spec.cell.as_deref()?), (side, side)),
            LatticeGeometry::Extended {
                surface: Some(crate::hir::LatticeSurface::Plane),
                size,
                ..
            } if size
                .as_ref()
                .is_none_or(|(lx, ly)| symbolic(lx) && symbolic(ly)) =>
            {
                (Some(spec.cell.as_deref()?), (side, side))
            }
            _ => return None,
        };
        if kind.is_some_and(|c| c.vectors.len() > 2) {
            return None;
        }
        let dims = if kind.is_some_and(|c| c.vectors.len() == 1) {
            (side, 1)
        } else {
            dims
        };
        let per_cell = kind.map_or(1, |c| c.vertices as i64);
        let depth = kind.and_then(|c| c.patch.get(2)).copied().unwrap_or(1) as i64;
        let n_sites = dims
            .0
            .checked_mul(dims.1)?
            .checked_mul(per_cell)?
            .checked_mul(depth)?;
        if n_sites > MAX_CLUSTER_MODES {
            return None;
        }
        let mut cluster = Self {
            host: SmolStr::default(),
            chain: kind.is_none(),
            periodic: (true, kind.is_some_and(|c| c.vectors.len() > 1)),
            n_sites,
            species: species.to_vec(),
            bosons: bosons.to_vec(),
            boson_caps: vec![0; bosons.len()],
            majoranas: Vec::new(),
            spins: Vec::new(),
            bonds: Vec::new(),
            hyperedges: kind.map(|c| c.hyperedges.clone()).unwrap_or_default(),
            lattice: Some(crate::sir::SwLattice {
                dims: (dims.0 as u32, dims.1 as u32),
                per_cell: per_cell as u32,
            }),
        };
        cluster.bonds = cluster.make_bonds(kind, [dims.0, dims.1, depth]);
        Some(cluster)
    }

    /// The finite cluster a lattice declaration gives: a chain or ring of counted sites,
    /// or an `Lx × Ly` patch; a cylinder is periodic along x.
    fn declared(spec: &LatticeSpec, species: &[SmolStr], bosons: &[SmolStr]) -> Option<Self> {
        let LatticeGeometry::Cluster {
            periodic,
            shape,
            size,
            ..
        } = &spec.geometry
        else {
            return None;
        };
        let fixed = |extent: &Extent| match extent {
            Extent::Fixed(n) => Some(i64::from(*n)).filter(|n| *n >= 1),
            Extent::Symbol(_) => None,
        };
        let periodic_both =
            *periodic == Some(true) || matches!(shape, ClusterShape::Torus | ClusterShape::Ring);
        let (kind, dims, periodic) = match shape {
            ClusterShape::Chain
            | ClusterShape::Ring
            | ClusterShape::Dimer
            | ClusterShape::Trimer
            | ClusterShape::Tetramer => {
                let named = match shape {
                    ClusterShape::Dimer => Some(2),
                    ClusterShape::Trimer => Some(3),
                    ClusterShape::Tetramer => Some(4),
                    _ => None,
                };
                let n = size.as_ref().and_then(|(n, _)| fixed(n)).or(named)?;
                (None, (n, 1), (periodic_both, false))
            }
            ClusterShape::Patch
            | ClusterShape::Cylinder
            | ClusterShape::Torus
            | ClusterShape::Strip => {
                let kind = Some(spec.cell.as_deref()?);
                let (lx, ly) = size.as_ref()?;
                let dims = (fixed(lx)?, fixed(ly.as_ref()?)?);
                let cylinder = *shape == ClusterShape::Cylinder;
                (kind, dims, (periodic_both || cylinder, periodic_both))
            }
        };
        let per_cell = kind.map_or(1, |c| c.vertices as i64);
        let depth = kind.and_then(|c| c.patch.get(2)).copied().unwrap_or(1) as i64;
        let n_sites = dims
            .0
            .checked_mul(dims.1)?
            .checked_mul(per_cell)?
            .checked_mul(depth)?;
        let mut cluster = Self {
            host: SmolStr::default(),
            chain: kind.is_none(),
            periodic,
            n_sites,
            species: species.to_vec(),
            bosons: bosons.to_vec(),
            boson_caps: vec![0; bosons.len()],
            majoranas: Vec::new(),
            spins: Vec::new(),
            bonds: Vec::new(),
            hyperedges: kind.map(|c| c.hyperedges.clone()).unwrap_or_default(),
            lattice: None,
        };
        if n_sites <= MAX_CLUSTER_MODES {
            cluster.bonds = cluster.make_bonds(kind, [dims.0, dims.1, depth]);
        }
        Some(cluster)
    }

    fn is_chain(&self) -> bool {
        self.chain
    }

    fn chain_distance(&self, x: i64, y: i64) -> i32 {
        let mut d = x.abs_diff(y);
        if self.periodic.0 {
            let n = self.n_sites as u64;
            d %= n;
            d = d.min(n - d);
        }
        i32::try_from(d).unwrap_or(i32::MAX)
    }

    fn distance(&self, x: i64, y: i64) -> Result<i32, String> {
        if self.is_chain() {
            return Ok(self.chain_distance(x, y));
        }
        if self.site0(x).is_none() || self.site0(y).is_none() {
            return Err(format!("cannot resolve sites {x} and {y} on this cluster"));
        }
        let mut queue = std::collections::VecDeque::from([(x, 0)]);
        let mut seen = std::collections::BTreeSet::from([x]);
        while let Some((site, d)) = queue.pop_front() {
            if site == y {
                return Ok(d);
            }
            for edge in &self.hyperedges {
                if edge.contains(&(site as usize - 1)) {
                    for &v in edge {
                        let other = v as i64 + 1;
                        if seen.insert(other) {
                            queue.push_back((other, d + 1))
                        }
                    }
                }
            }
            for &(a, b) in &self.bonds {
                let other = if a == site {
                    b
                } else if b == site {
                    a
                } else {
                    continue;
                };
                if seen.insert(other) {
                    queue.push_back((other, d + 1))
                }
            }
        }
        Err(format!("sites {x} and {y} are disconnected"))
    }

    fn make_bonds(&self, cell: Option<&LatticeCell>, dims: [i64; 3]) -> Vec<(i64, i64)> {
        if let Some(cell) = cell {
            return cell.pairs(dims, [self.periodic.0, self.periodic.1, false]);
        }
        let mut bonds: Vec<_> = (1..self.n_sites).map(|i| (i, i + 1)).collect();
        if self.periodic.0 && self.n_sites > 2 {
            bonds.push((1, self.n_sites));
            bonds.sort()
        }
        bonds
    }

    /// The 0-based position of `site` (1-based), wrapping a ring; `None` outside an open
    /// chain or beyond a two-dimensional cluster.
    pub(super) fn site0(&self, site: i64) -> Option<i64> {
        if self.is_chain() && self.periodic.0 {
            Some(((i128::from(site) - 1).rem_euclid(i128::from(self.n_sites))) as i64)
        } else if (1..=self.n_sites).contains(&site) {
            Some(site - 1)
        } else {
            None
        }
    }

    /// The fermion mode of `species` at the 1-based site `site`.
    fn mode(&self, species: &SmolStr, site: i64) -> Option<u32> {
        let s = self.species.iter().position(|x| x == species)? as i64;
        u32::try_from(
            self.site0(site)?
                .checked_mul(i64::try_from(self.species.len()).ok()?)?
                .checked_add(s)?,
        )
        .ok()
    }

    /// The boson mode of `field` at the 1-based site `site`, with its explicit occupation cap (`0` = untruncated).
    fn boson_mode(&self, field: &SmolStr, site: i64) -> Option<(u32, u16)> {
        let b = self.bosons.iter().position(|x| x == field)?;
        let cap = self.boson_caps.get(b).copied().unwrap_or(0);
        let mode = u32::try_from(
            self.site0(site)?
                .checked_mul(i64::try_from(self.bosons.len()).ok()?)?
                .checked_add(b as i64)?,
        )
        .ok()?;
        Some((mode, cap))
    }

    fn boson_max_occ(&self) -> Vec<u16> {
        if self.boson_caps.iter().all(|&c| c == 0) {
            return Vec::new();
        }
        (1..=self.n_sites)
            .flat_map(|_| self.boson_caps.iter().copied())
            .collect()
    }

    /// The spin of `field` at the 1-based site `site`, with `2S` and whether the field is
    /// written with Pauli matrices.
    pub(super) fn spin(&self, field: &SmolStr, site: i64) -> Option<(u32, u16, bool)> {
        let s = self.spins.iter().position(|(x, ..)| x == field)?;
        let index = u32::try_from(
            self.site0(site)?
                .checked_mul(i64::try_from(self.spins.len()).ok()?)?
                .checked_add(s as i64)?,
        )
        .ok()?;
        Some((index, self.spins[s].1, self.spins[s].2))
    }

    /// Refuse a cluster with more than [`MAX_CLUSTER_MODES`] modes before anything is
    /// allocated per mode.
    pub(super) fn check_modes(&self) -> Result<(), String> {
        let per_site = (self.species.len() + self.bosons.len() + self.spins.len()).max(1) as i128;
        let modes = i128::from(self.n_sites) * per_site;
        if modes > i128::from(MAX_CLUSTER_MODES) {
            return Err(format!(
                "the cluster has {modes} modes, beyond the {MAX_CLUSTER_MODES} an exact check allocates"
            ));
        }
        Ok(())
    }

    fn mode_names(&self) -> Vec<SmolStr> {
        Self::names(self.n_sites, &self.species)
    }

    fn boson_names(&self) -> Vec<SmolStr> {
        Self::names(self.n_sites, &self.bosons)
    }

    fn spin_sites(&self) -> Vec<crate::sir::SpinSite> {
        (1..=self.n_sites)
            .flat_map(|site| {
                self.spins
                    .iter()
                    .map(move |(field, two_s, pauli)| crate::sir::SpinSite {
                        name: SmolStr::new(format!("{field}_{site}")),
                        two_s: *two_s,
                        pauli: *pauli,
                    })
            })
            .collect()
    }

    fn names(n_sites: i64, fields: &[SmolStr]) -> Vec<SmolStr> {
        (1..=n_sites)
            .flat_map(|site| {
                fields
                    .iter()
                    .map(move |s| SmolStr::new(format!("{s}_{site}")))
            })
            .collect()
    }

    /// Sites, bonds and the site of every mode, 0-based, for the SIR.
    fn geometry(&self) -> crate::sir::ClusterGeometry {
        let site_of = |fields: usize| -> Vec<u32> {
            (0..self.n_sites as u32)
                .flat_map(|site| std::iter::repeat_n(site, fields))
                .collect()
        };
        crate::sir::ClusterGeometry {
            sites: self.n_sites as u32,
            bonds: self
                .bonds
                .iter()
                .map(|&(a, b)| ((a - 1) as u32, (b - 1) as u32))
                .collect(),
            fermion_site: site_of(self.species.len()),
            boson_site: site_of(self.bosons.len()),
            spin_site: site_of(self.spins.len()),
        }
    }
}

/// The normal-ordered terms of a cluster operator; `Err` when a term carries a
/// parafermion factor, which a cluster model has no mode for.
fn terms_of(poly: &SymFermi) -> Result<Vec<crate::sir::FermiTerm>, String> {
    poly.terms()
        .map(|(Tensor(_, Tensor(word, Tensor(bose, Tensor(spin, para)))), c)| {
            if *para != ParaWord::identity() {
                return Err(
                    "the exact normal form needs coefficients outside the Gaussian rational field of the SW solver"
                        .to_string(),
                );
            }
            Ok(crate::sir::FermiTerm {
                re: c.re.clone(),
                im: c.im.clone(),
                create: word.creators().to_vec(),
                annihilate: word.annihilators().to_vec(),
                bose: bose
                    .factors()
                    .iter()
                    .map(|f| crate::sir::BosePower {
                        mode: f.mode,
                        create: f.cre,
                        annihilate: f.ann,
                    })
                    .collect(),
                spin: spin
                    .factors()
                    .iter()
                    .map(|f| crate::sir::SpinPower {
                        spin: f.site,
                        shift: f.shift,
                        m2: f.m2,
                    })
                    .collect(),
            })
        })
        .collect()
}

/// The largest number of uncapped (`max_occ == 0`) boson operators in a term.
fn uncapped_bose_operators(poly: &SymFermi) -> u32 {
    poly.terms()
        .map(|(Tensor(_, Tensor(_, Tensor(bose, _))), _)| {
            bose.factors()
                .iter()
                .filter(|f| f.max_occ == 0)
                .map(|f| u32::from(f.cre) + u32::from(f.ann))
                .sum()
        })
        .max()
        .unwrap_or(0)
}

/// Whether every term is a product of occupation numbers and spin weights.
fn occupation_diagonal(poly: &SymFermi) -> bool {
    poly.terms().all(
        |(Tensor(_, Tensor(fermi, Tensor(bose, Tensor(spin, para)))), _)| {
            let (mut c, mut a) = (fermi.creators().to_vec(), fermi.annihilators().to_vec());
            c.sort_unstable();
            a.sort_unstable();
            c == a
                && bose.factors().iter().all(|f| f.cre == f.ann)
                && spin.factors().iter().all(|f| f.shift == 0)
                && *para == ParaWord::identity()
        },
    )
}

/// Whether the energy `v` transfers under an occupation-diagonal `h0` depends on a boson
/// occupation, so that `v` has infinitely many energy transfers.
///
/// `ad_{h0}` multiplies the part of `v` in each sector of the fermion occupations and
/// spin weights by the transferred energy, a polynomial `g` in the boson numbers. Where
/// `g` is not constant every application raises the boson degree by at least two, so
/// after `⌊D/2⌋ + 1` applications the degree exceeds `D`, the degree of `v`; where it is
/// constant the degree never rises.
fn transfer_is_unbounded(h0: &SymFermi, v: &SymFermi) -> bool {
    if !occupation_diagonal(h0) {
        return false;
    }
    let degree = uncapped_bose_operators(v);
    let mut x = v.clone();
    for _ in 0..=degree / 2 {
        x = h0.commutator(&x);
    }
    uncapped_bose_operators(&x) > degree
}

impl Elaborator {
    fn cluster_scalar(
        &self,
        s: &ScalarExpr,
        env: &mut Vec<(SmolStr, i64)>,
        cluster: &Cluster,
        table: &mut ModeTable,
        depth: u32,
    ) -> Result<SymFermi, String> {
        match s {
            ScalarExpr::Int(n) => Ok(scalar(CRational::from_i64(*n))),
            ScalarExpr::ImagUnit => Ok(scalar(table.imaginary())),
            ScalarExpr::Var(name) => match env.iter().rev().find(|(v, _)| v == name) {
                Some(&(_, at)) => Ok(scalar(CRational::from_i64(at))),
                None => self.cluster_param(name, table),
            },
            ScalarExpr::Neg(inner) => Ok(self
                .cluster_scalar(inner, env, cluster, table, depth)?
                .neg()),
            ScalarExpr::Expr(id) => self.cluster_nf(*id, env, cluster, table, depth + 1),
        }
    }

    /// A named scalar on the cluster: one for a quantity chosen as the unit, otherwise a
    /// real indeterminate.
    fn cluster_param(&self, name: &SmolStr, table: &mut ModeTable) -> Result<SymFermi, String> {
        if self.units.declared_units.iter().any(|u| u == name) {
            return Ok(scalar(CRational::one()));
        }
        self.param_nf(name, table)
            .ok_or_else(|| format!("`{name}` is not a real parameter"))
    }

    fn cluster_site(&self, site: &SiteExpr, env: &[(SmolStr, i64)]) -> Result<i64, String> {
        let lookup = |v: &SmolStr| {
            env.iter()
                .rev()
                .find(|(name, _)| name == v)
                .map(|(_, at)| *at)
                .or_else(|| v.parse::<i64>().ok())
                .ok_or_else(|| {
                    format!("the site index `{v}` is neither bound by a sum nor a number")
                })
        };
        match site {
            SiteExpr::Indexed { prefix, var, delta } if prefix == var => lookup(var)?
                .checked_add(i64::from(*delta))
                .ok_or_else(|| format!("site index `{var}` + {delta} overflows i64")),
            SiteExpr::Indexed { prefix, .. } => {
                Err(format!("`{prefix}_…` is not a site of the chain"))
            }
            SiteExpr::Var(v) | SiteExpr::Raw(v) => lookup(v),
        }
    }

    /// The expression `id` on a concrete cluster, with every sum carried out.
    pub(super) fn cluster_nf(
        &self,
        id: ExprId,
        env: &mut Vec<(SmolStr, i64)>,
        cluster: &Cluster,
        table: &mut ModeTable,
        depth: u32,
    ) -> Result<SymFermi, String> {
        if depth > 96 {
            return Err("the expression is nested too deeply".into());
        }
        table.cluster_steps += 1;
        if table.cluster_steps > MAX_CLUSTER_STEPS {
            return Err(format!(
                "the cluster expansion exceeds {MAX_CLUSTER_STEPS} steps"
            ));
        }
        let d = depth + 1;
        Ok(match &self.module.exprs[id] {
            Expr::Gen {
                generator,
                site,
                comp,
            } => {
                if let SiteExpr::Indexed { delta, var, .. } = site
                    && *delta != 0
                    && !cluster.is_chain()
                {
                    return Err(format!(
                        "a site shift `{var}{delta:+}` has no meaning on a two-dimensional cluster; sum over its bonds with `Σ_⟨i,j⟩`"
                    ));
                }
                let at = self.cluster_site(site, env)?;
                let boundary = cluster.is_chain()
                    && matches!(site,
                    SiteExpr::Indexed { var, delta, .. } if *delta != 0 &&
                    env.iter().rev().find(|(v, _)| v == var)
                        .is_some_and(|(_, i)| (1..=cluster.n_sites).contains(i)));
                if cluster.species.contains(generator) {
                    let op = match cluster.mode(generator, at) {
                        Some(mode) if cluster.majoranas.contains(generator) => {
                            fermi(FermiWord::annihilate(mode)).add(&fermi(FermiWord::create(mode)))
                        }
                        Some(mode) => fermi(FermiWord::annihilate(mode)),
                        // Beyond the end of an open chain there is no mode: the term is absent.
                        None if boundary => SymFermi::zero(),
                        None => return Err(format!("site {at} is not on the cluster")),
                    };
                    if table.charge_action == Some(2) {
                        SymFermi::zero().sub(&op)
                    } else {
                        op
                    }
                } else if cluster.spins.iter().any(|(f, ..)| f == generator) {
                    match cluster.spin(generator, at) {
                        Some((index, two_s, pauli)) => {
                            if matches!(
                                self.species_of(generator),
                                Some(Species::Parafermion(_) | Species::Finite)
                            ) {
                                let CompIdx::Named(c) = comp else {
                                    return Err("missing matrix component".into());
                                };
                                return self
                                    .cluster_matrix(generator, c, at, cluster, table)
                                    .ok_or_else(|| {
                                        format!("no bounded matrix normal form for {generator}^{c}")
                                    });
                            }
                            let component = match comp {
                                crate::hir::CompIdx::Pauli(axis) if pauli => Some(match axis {
                                    weyl_canonical::PauliAxis::X => SpinComponent::X,
                                    weyl_canonical::PauliAxis::Y => SpinComponent::Y,
                                    weyl_canonical::PauliAxis::Z => SpinComponent::Z,
                                }),
                                crate::hir::CompIdx::Named(c) if !pauli => SpinComponent::parse(c),
                                _ => None,
                            }
                            .ok_or_else(|| format!("`{generator}` carries no such component"))?;
                            let op = if let Some(action) = &table.spin_image {
                                let image = action.sites[cluster.site0(at).unwrap() as usize];
                                let (slot, ..) = cluster
                                    .spin(generator, image)
                                    .ok_or("site outside spin orbit")?;
                                spin(&action.component(slot, two_s, component))
                            } else {
                                spin(&SpinPoly::spin(index, two_s, component))
                            };
                            if pauli {
                                op.scale(&CRational::from_i64(2))
                            } else {
                                op
                            }
                        }
                        None if boundary => SymFermi::zero(),
                        None => return Err(format!("site {at} is not on the cluster")),
                    }
                } else if cluster.bosons.contains(generator) {
                    match cluster.boson_mode(generator, at) {
                        Some((mode, cap)) => bose(BoseWord::power_truncated(mode, 0, 1, cap)),
                        None if boundary => SymFermi::zero(),
                        None => return Err(format!("site {at} is not on the cluster")),
                    }
                } else {
                    return Err(format!(
                        "no exact local action for `{generator}` on {}",
                        cluster.host
                    ));
                }
            }
            Expr::Number(n) => scalar(CRational::from_i64(*n)),
            Expr::ScalarRef(_) if self.is_imaginary_ref(id) => scalar(table.imaginary()),
            Expr::ScalarRef(name) => match env.iter().rev().find(|(v, _)| v == name) {
                Some(&(_, at)) => scalar(CRational::from_i64(at)),
                None => self.cluster_param(name, table)?,
            },
            Expr::Adjoint(inner) => self.cluster_nf(*inner, env, cluster, table, d)?.adjoint(),
            Expr::Neg(inner) => self.cluster_nf(*inner, env, cluster, table, d)?.neg(),
            Expr::Add(a, b) => within_nf(
                self.cluster_nf(*a, env, cluster, table, d)?
                    .add(&self.cluster_nf(*b, env, cluster, table, d)?),
            )
            .ok_or(OVER_BUDGET)?,
            Expr::Sub(a, b) => within_nf(
                self.cluster_nf(*a, env, cluster, table, d)?
                    .sub(&self.cluster_nf(*b, env, cluster, table, d)?),
            )
            .ok_or(OVER_BUDGET)?,
            Expr::Mul(a, b) => bounded_mul(
                &self.cluster_nf(*a, env, cluster, table, d)?,
                &self.cluster_nf(*b, env, cluster, table, d)?,
            )
            .ok_or(OVER_BUDGET)?,
            Expr::Div(a, b) => {
                let denom = self.cluster_nf(*b, env, cluster, table, d)?;
                let inv = (denom == SymFermi::scalar(denom.constant()))
                    .then(|| denom.constant().inv())
                    .flatten()
                    .ok_or("only division by a nonzero number is supported")?;
                within_nf(self.cluster_nf(*a, env, cluster, table, d)?.scale(&inv))
                    .ok_or(OVER_BUDGET)?
            }
            Expr::Scale(s, inner) => bounded_mul(
                &self.cluster_scalar(s, env, cluster, table, d)?,
                &self.cluster_nf(*inner, env, cluster, table, d)?,
            )
            .ok_or(OVER_BUDGET)?,
            Expr::Pow { base, exp } if (0..=16).contains(exp) => bounded_pow(
                &self.cluster_nf(*base, env, cluster, table, d)?,
                *exp as u32,
            )
            .ok_or(OVER_BUDGET)?,
            Expr::Comm { lhs, rhs, anti } => {
                let x = self.cluster_nf(*lhs, env, cluster, table, d)?;
                let y = self.cluster_nf(*rhs, env, cluster, table, d)?;
                bounded_bracket(&x, &y, *anti).ok_or(OVER_BUDGET)?
            }
            Expr::Sum {
                binder,
                domain,
                body,
            } => {
                if let crate::DomainExpr::Bonds { partner } = domain {
                    if cluster.bonds.len() as i64 > MAX_CLUSTER_SUM_TERMS {
                        return Err(format!(
                            "a sum over the bonds exceeds {MAX_CLUSTER_SUM_TERMS} terms"
                        ));
                    }
                    let mut total = SymFermi::zero();
                    for &(a, b) in &cluster.bonds {
                        env.push((binder.clone(), a));
                        env.push((partner.clone(), b));
                        let origin = table.bond_origin;
                        if cluster.lattice.is_some() && cluster.is_chain() {
                            table.bond_origin = Some(if (b - a).abs() == 1 {
                                a.min(b)
                            } else {
                                a.max(b)
                            });
                        }
                        let term = self.cluster_nf(*body, env, cluster, table, d);
                        table.bond_origin = origin;
                        env.truncate(env.len() - 2);
                        total = within_nf(total.add(&term?)).ok_or(OVER_BUDGET)?;
                    }
                    return Ok(total);
                }
                let every_site = match domain {
                    crate::DomainExpr::Named(name) => name == binder || *name == cluster.host,
                    crate::DomainExpr::Sites(lattice) | crate::DomainExpr::Vertices(lattice) => {
                        lattice.is_empty() || *lattice == cluster.host
                    }
                    _ => false,
                };
                let sites: Vec<i64> = match domain {
                    _ if every_site => {
                        if cluster.n_sites > MAX_CLUSTER_SUM_TERMS {
                            return Err(format!(
                                "a sum over the cluster exceeds {MAX_CLUSTER_SUM_TERMS} sites"
                            ));
                        }
                        (1..=cluster.n_sites).collect()
                    }
                    crate::DomainExpr::Range {
                        start,
                        end,
                        inclusive,
                    } => {
                        // Every summand is a normal form of its own: a range far beyond
                        // the cluster is refused before it is allocated. The length is
                        // taken in `i128`, where no pair of endpoints overflows.
                        let len = i128::from(*end) + i128::from(*inclusive) - i128::from(*start);
                        if len > i128::from(MAX_CLUSTER_SUM_TERMS) {
                            return Err(format!(
                                "sum domain `{domain}` exceeds {MAX_CLUSTER_SUM_TERMS} sites on a finite cluster"
                            ));
                        }
                        (0..len.max(0) as i64).map(|k| start + k).collect()
                    }
                    crate::DomainExpr::Listed(sites) => {
                        if sites.len() as i64 > MAX_CLUSTER_SUM_TERMS {
                            return Err(format!(
                                "sum domain `{domain}` exceeds {MAX_CLUSTER_SUM_TERMS} sites on a finite cluster"
                            ));
                        }
                        sites.clone()
                    }
                    _ => {
                        return Err(format!(
                            "unsupported sum domain `{domain}` on finite cluster"
                        ));
                    }
                };
                let mut total = SymFermi::zero();
                for site in sites {
                    env.push((binder.clone(), site));
                    let term = self.cluster_nf(*body, env, cluster, table, d);
                    env.pop();
                    total = within_nf(total.add(&term?)).ok_or(OVER_BUDGET)?;
                }
                total
            }
            Expr::Ref { name, indices, .. } if indices.is_empty() => {
                if let Some((op_name, constraint)) = self.projected_defs.get(name) {
                    let h = self.resolve_named_op_nf(op_name, cluster, table, d)?;
                    let p = self.projector_nf(constraint, cluster)?;
                    return within_nf(p.mul(&h)).ok_or_else(|| OVER_BUDGET.to_owned());
                }
                if let Some((obs_name, exp_name)) = self.dressed_defs.get(name) {
                    return self.dressed_nf(obs_name, exp_name, cluster, table);
                }
                let Some(&body) = self.define_exprs.get(name) else {
                    return self.effective_nf(name, cluster, table);
                };
                // A definition sees none of the caller's summation indices: a coupling
                // `j` in its body is not the `j` of an enclosing `Σ_j`.
                self.cluster_nf(body, &mut Vec::new(), cluster, table, d)?
            }
            other => {
                return Err(format!(
                    "this construction is not a polynomial in fermion modes: {other:?}"
                ));
            }
        })
    }

    /// The target and the unperturbed part of the expansion `name`.
    pub(super) fn expansion_roots(&self, name: &SmolStr) -> Option<(ExprId, ExprId)> {
        self.expansion_roots.get(name).copied()
    }

    /// The first expansion whose result `id` reads.
    pub(in crate::elaborate) fn reads_expansion(&self, id: ExprId) -> Option<SmolStr> {
        let found = std::cell::RefCell::new(None);
        let expansion = |name: &str, _: Option<&CompIdx>| {
            let name = SmolStr::new(name);
            let read = self.expansion_roots(&name).is_some();
            if read {
                found.borrow_mut().get_or_insert(name);
            }
            read
        };
        self.mentions(id, &expansion, &mut HashMap::new(), 0);
        found.into_inner()
    }

    /// The effective Hamiltonian of the expansion `name` as an operator on `cluster`:
    /// `H₀ + Σ_e x^e · terms[e]`, truncated at the order of the expansion. The host
    /// computes the terms, once for each expansion.
    fn effective_nf(
        &self,
        name: &SmolStr,
        cluster: &Cluster,
        table: &mut ModeTable,
    ) -> Result<SymFermi, String> {
        let model = self
            .module
            .sw_models
            .iter()
            .find(|m| m.name == *name)
            .ok_or_else(|| match self.expansion_roots(name) {
                Some(_) => format!(
                    "`{name}` is expanded by pCUT, whose result is a series for each quantity and not an operator"
                ),
                None => format!("`{name}` is not defined"),
            })?;
        if model.lattice.is_some() || cluster.lattice.is_some() {
            return Err(format!(
                "`{name}` is expanded on a lattice of symbolic size, where it is a sum over cells and not an operator on one cluster"
            ));
        }
        if model.modes != cluster.mode_names()
            || model.bose_modes != cluster.boson_names()
            || model.spins != cluster.spin_sites()
        {
            return Err(format!("`{name}` is expanded on another cluster"));
        }
        let (_, effective) = self
            .effective
            .borrow_mut()
            .entry(name.clone())
            .or_insert_with(|| (self.host.expand)(model).map(|eff| (model.clone(), eff)))
            .clone()
            .map_err(|d| d.message)?;
        let lift = |terms: &[crate::sir::FermiTerm]| {
            let poly =
                crate::sir::mixed_poly_with_bose_caps(terms, &model.spins, &model.bose_max_occ)
                    .ok_or_else(|| format!("`{name}` names a spin its cluster does not have"))?;
            Ok::<_, String>(SymFermi::from_terms(poly.terms().map(
                |(Tensor(fermi, Tensor(bose, spin)), c)| {
                    let word = Tensor(
                        fermi.clone(),
                        Tensor(bose.clone(), Tensor(spin.clone(), ParaWord::identity())),
                    );
                    (Tensor(ParamWord::identity(), word), c.clone())
                },
            )))
        };
        let mut total = lift(&model.h0)?;
        for (exponent, terms) in &effective.terms {
            let mut term = lift(terms)?;
            for (var, power) in effective.vars.iter().zip(exponent) {
                let x = bounded_pow(&self.cluster_param(var, table)?, u32::from(*power))
                    .ok_or(OVER_BUDGET)?;
                term = bounded_mul(&x, &term).ok_or(OVER_BUDGET)?;
            }
            total = within_nf(total.add(&term)).ok_or(OVER_BUDGET)?;
        }
        Ok(total)
    }

    fn dressed_nf(
        &self,
        observable: &SmolStr,
        expansion: &SmolStr,
        cluster: &Cluster,
        table: &mut ModeTable,
    ) -> Result<SymFermi, String> {
        let model = self
            .module
            .sw_models
            .iter()
            .find(|m| m.name == *expansion)
            .ok_or_else(|| format!("`{expansion}` is not a Schrieffer–Wolff expansion"))?;
        if model.lattice.is_some() || cluster.lattice.is_some() {
            return Err(format!(
                "`{expansion}` is expanded on a lattice of symbolic size; dressed operator normal form requires a finite cluster"
            ));
        }
        if model.modes != cluster.mode_names()
            || model.bose_modes != cluster.boson_names()
            || model.spins != cluster.spin_sites()
        {
            return Err(format!("`{expansion}` is expanded on another cluster"));
        }
        let (_, effective) = self
            .effective
            .borrow_mut()
            .entry(expansion.clone())
            .or_insert_with(|| (self.host.expand)(model).map(|eff| (model.clone(), eff)))
            .clone()
            .map_err(|d| d.message)?;
        let Some(series) = effective.dressed.get(observable) else {
            return Err(format!(
                "dressed observable `{observable}` was not computed for `{expansion}`"
            ));
        };
        let lift = |terms: &[crate::sir::FermiTerm]| {
            let poly =
                crate::sir::mixed_poly_with_bose_caps(terms, &model.spins, &model.bose_max_occ)
                    .ok_or_else(|| {
                        format!("`{expansion}` names a spin its cluster does not have")
                    })?;
            Ok::<_, String>(SymFermi::from_terms(poly.terms().map(
                |(Tensor(fermi, Tensor(bose, spin)), c)| {
                    let word = Tensor(
                        fermi.clone(),
                        Tensor(bose.clone(), Tensor(spin.clone(), ParaWord::identity())),
                    );
                    (Tensor(ParamWord::identity(), word), c.clone())
                },
            )))
        };
        let mut total = SymFermi::zero();
        for (exponent, terms) in series {
            let mut term = lift(terms)?;
            for (var, power) in effective.vars.iter().zip(exponent) {
                let x = bounded_pow(&self.cluster_param(var, table)?, u32::from(*power))
                    .ok_or(OVER_BUDGET)?;
                term = bounded_mul(&x, &term).ok_or(OVER_BUDGET)?;
            }
            total = within_nf(total.add(&term)).ok_or(OVER_BUDGET)?;
        }
        Ok(total)
    }

    fn resolve_named_op_nf(
        &self,
        name: &SmolStr,
        cluster: &Cluster,
        table: &mut ModeTable,
        depth: u32,
    ) -> Result<SymFermi, String> {
        if let Some((inner_op, constraint)) = self.projected_defs.get(name) {
            let h = self.resolve_named_op_nf(inner_op, cluster, table, depth + 1)?;
            let p = self.projector_nf(constraint, cluster)?;
            return within_nf(p.mul(&h)).ok_or_else(|| OVER_BUDGET.to_owned());
        }
        if let Some((obs_name, exp_name)) = self.dressed_defs.get(name) {
            return self.dressed_nf(obs_name, exp_name, cluster, table);
        }
        if let Some(&body) = self.define_exprs.get(name) {
            self.cluster_nf(body, &mut Vec::new(), cluster, table, depth + 1)
        } else {
            self.effective_nf(name, cluster, table)
        }
    }

    fn doublet_pairs(&self, cluster: &Cluster) -> Option<Vec<(u32, u32)>> {
        for (group, _, _) in &self.spin_rotations {
            if let Some(Ok(doublets)) = self.spin_doublets(group, cluster) {
                return Some(doublets.0);
            }
        }
        if cluster.species.len() == 2 && cluster.majoranas.is_empty() {
            let mut pairs = Vec::with_capacity(cluster.n_sites as usize);
            for site in 1..=cluster.n_sites {
                let u = cluster.mode(&cluster.species[0], site)?;
                let d = cluster.mode(&cluster.species[1], site)?;
                pairs.push((u, d));
            }
            return Some(pairs);
        }
        None
    }

    /// Construct the exact normal-form projector `P` (`P² = P = P†`) for a declared
    /// constraint on `cluster`.
    fn projector_nf(
        &self,
        constraint: &crate::hir::ProjectionConstraint,
        cluster: &Cluster,
    ) -> Result<SymFermi, String> {
        use crate::hir::ProjectionConstraint;
        let num_fermi = |m: u32| -> SymFermi {
            let c_dag = fermi(FermiWord::create(m));
            let c = fermi(FermiWord::annihilate(m));
            c_dag.mul(&c)
        };
        let lagrange = |op: &SymFermi,
                        spec: &std::collections::BTreeSet<i64>,
                        target: i64|
         -> Result<SymFermi, String> {
            let mut proj = scalar(CRational::one());
            for &k in spec {
                if k == target {
                    continue;
                }
                let inv = weyl_num::Rational::new_i64(1, target - k).expect("distinct eigenvalues");
                let factor = op
                    .sub(&scalar(CRational::from_i64(k)))
                    .scale(&CRational::real(inv));
                proj = within_nf(proj.mul(&factor)).ok_or_else(|| OVER_BUDGET.to_owned())?;
            }
            Ok(proj)
        };
        match constraint {
            ProjectionConstraint::NoDoubleOccupancy => {
                let pairs = self.doublet_pairs(cluster).ok_or_else(|| {
                    "no spin doublet declared on the cluster for `no double occupancy`".to_owned()
                })?;
                let one = scalar(CRational::one());
                let mut proj = one.clone();
                for (u, d) in pairs {
                    let docc = num_fermi(u).mul(&num_fermi(d));
                    let factor = one.sub(&docc);
                    proj = within_nf(proj.mul(&factor)).ok_or_else(|| OVER_BUDGET.to_owned())?;
                }
                Ok(proj)
            }
            ProjectionConstraint::SpinZ { two_m } => {
                let mut z_op = SymFermi::zero();
                let mut spec: std::collections::BTreeSet<i64> = [0].into_iter().collect();
                let mut convolve = |vals: &[i64]| {
                    let mut next = std::collections::BTreeSet::new();
                    for &s in &spec {
                        for &v in vals {
                            next.insert(s + v);
                        }
                    }
                    spec = next;
                };
                if let Some(pairs) = self.doublet_pairs(cluster) {
                    for (u, d) in pairs {
                        z_op = z_op.add(&num_fermi(u).sub(&num_fermi(d)));
                        convolve(&[-1, 0, 1]);
                    }
                }
                for site in 1..=cluster.n_sites {
                    for (field, _, _) in &cluster.spins {
                        let base = field.split('#').next().unwrap_or(field.as_str());
                        if self.module.spaces.contains_key(base)
                            || matches!(
                                self.species_of(base),
                                Some(Species::Parafermion(_) | Species::Finite)
                            )
                        {
                            continue;
                        }
                        if let Some((idx, two_s, _)) = cluster.spin(field, site) {
                            let sz2 = spin(&SpinPoly::spin(
                                idx,
                                two_s,
                                weyl_canonical::SpinComponent::Z,
                            ))
                            .scale(&CRational::from_i64(2));
                            z_op = z_op.add(&sz2);
                            let mut vals = Vec::new();
                            let mut m = -i64::from(two_s);
                            while m <= i64::from(two_s) {
                                vals.push(m);
                                m += 2;
                            }
                            convolve(&vals);
                        }
                    }
                }
                if z_op.is_zero() {
                    return Err("no spin or spin-doublet field on the cluster for `S_z`".into());
                }
                if !spec.contains(two_m) {
                    return Err(format!(
                        "projected value 2 S_z = {two_m} is outside the cluster spectrum {spec:?}"
                    ));
                }
                lagrange(&z_op, &spec, *two_m)
            }
            ProjectionConstraint::ParticleNumber { n } => {
                let mut modes = Vec::new();
                for site in 1..=cluster.n_sites {
                    for field in &cluster.species {
                        if cluster.majoranas.contains(field) {
                            continue;
                        }
                        if let Some(m) = cluster.mode(field, site) {
                            modes.push(m);
                        }
                    }
                }
                let n_modes = modes.len() as i64;
                if n_modes == 0 {
                    return Err("no complex fermion field on the cluster for `N`".into());
                }
                if *n < 0 || *n > n_modes {
                    return Err(format!(
                        "particle number N = {n} is outside 0..={n_modes} on this cluster"
                    ));
                }
                let mut num = SymFermi::zero();
                for m in modes {
                    num = num.add(&num_fermi(m));
                }
                let spec: std::collections::BTreeSet<i64> = (0..=n_modes).collect();
                lagrange(&num, &spec, *n)
            }
            ProjectionConstraint::Other { .. } => Err(
                "unsupported projection constraint; supported constraints are `S_z = M`, `N = k`, and `no double occupancy`".into(),
            ),
        }
    }

    /// Type-check `define name ≔ project operator to constraint`: build the exact cluster
    /// projector `P`, verify `[operator, P] = 0` (exact subspace preservation), and register
    /// `name` as a projected operator usable in downstream claims and expansions.
    pub(in crate::elaborate) fn check_projection(
        &mut self,
        name: &SmolStr,
        operator: &SmolStr,
        constraint: &crate::hir::ProjectionConstraint,
        body_id: ExprId,
        span: weyl_syntax::Span,
    ) {
        use weyl_syntax::{DiagCode, Diagnostic};
        let fail = |code: DiagCode, msg: String, label: &str, help: &str| {
            let mut d = Diagnostic::error(code, msg)
                .with_primary_label(span, label)
                .with_reasoning("T-Project", Some(span), label.to_owned());
            if !help.is_empty() {
                d = d.with_help(help);
            }
            d
        };
        let Some(input_ty) = self.module.types.named_types.get(operator).cloned() else {
            self.diagnostics.push(fail(
                DiagCode::E0101,
                format!("`{name}`: projected operator `{operator}` is not defined"),
                "undefined operator",
                "",
            ));
            return;
        };
        if input_ty.ty.outside_operators() {
            self.diagnostics.push(fail(
                DiagCode::E0101,
                format!("`{name}`: `{operator}` is not an operator"),
                "expected an operator",
                "",
            ));
            return;
        }
        // Follow chained `project` definitions back to the underlying expression or SW roots.
        let mut root_op = operator;
        let mut hops = 0usize;
        while let Some((inner, _)) = self.projected_defs.get(root_op) {
            root_op = inner;
            hops += 1;
            if hops > 64 {
                break;
            }
        }
        let roots: Vec<ExprId> = if let Some(&(t, a)) = self.expansion_roots.get(root_op) {
            vec![t, a]
        } else if let Some(&expr_id) = self.define_exprs.get(root_op) {
            vec![expr_id]
        } else {
            Vec::new()
        };
        let cluster = match self.cluster_in(&roots, None) {
            Ok(c) if c.lattice.is_none() => c,
            Ok(_) => {
                self.diagnostics.push(fail(
                    DiagCode::E0412,
                    format!("`{name}`: `project` requires a finite cluster"),
                    "finite cluster required",
                    "declare a finite cluster such as `open chain of 2 sites`",
                ));
                return;
            }
            Err(why) => {
                self.diagnostics.push(fail(
                    DiagCode::E0412,
                    format!("`{name}`: {why}"),
                    "no cluster normal form",
                    "",
                ));
                return;
            }
        };
        if let Err(why) = cluster.check_modes() {
            self.diagnostics.push(fail(
                DiagCode::E0412,
                format!("`{name}`: {why}"),
                "cluster exceeds exact check budget",
                "",
            ));
            return;
        }
        let mut table = ModeTable::default();
        let h = match self.resolve_named_op_nf(operator, &cluster, &mut table, 0) {
            Ok(h) => h,
            Err(msg) => {
                let reported_by_host = self
                    .effective
                    .borrow()
                    .values()
                    .any(|res| matches!(res, Err(diag) if diag.message == msg));
                if !reported_by_host {
                    self.diagnostics.push(fail(
                        DiagCode::E0412,
                        format!("`{name}`: cannot evaluate `{operator}` on the cluster: {msg}"),
                        "cannot evaluate operator",
                        "",
                    ));
                }
                return;
            }
        };
        let p = match self.projector_nf(constraint, &cluster) {
            Ok(p) => p,
            Err(msg) => {
                self.diagnostics.push(fail(
                    DiagCode::E0412,
                    format!("`{name}`: {msg}"),
                    "invalid projection constraint",
                    "",
                ));
                return;
            }
        };
        if !h.commutator(&p).is_zero() {
            self.diagnostics.push(fail(
                DiagCode::E0305,
                format!(
                    "`{name}`: operator `{operator}` does not preserve the projected subspace"
                ),
                "subspace not preserved",
                "ensure the operator commutes with the constraint projector, or apply `integrate out` before projecting",
            ));
            return;
        }
        self.projected_defs
            .insert(name.clone(), (operator.clone(), constraint.clone()));
        let mut proj_ty = input_ty;
        if let Some(op_id) = proj_ty.ty.as_op() {
            let mut op = self.module.interner.get_op(op_id).clone();
            let sector = match constraint {
                crate::hir::ProjectionConstraint::NoDoubleOccupancy => {
                    SmolStr::new("no double occupancy")
                }
                crate::hir::ProjectionConstraint::SpinZ { two_m } => {
                    SmolStr::new(format!("2 S_z = {two_m}"))
                }
                crate::hir::ProjectionConstraint::ParticleNumber { n } => {
                    SmolStr::new(format!("N = {n}"))
                }
                crate::hir::ProjectionConstraint::Other { operator, value } => {
                    SmolStr::new(format!("{operator} = {value}"))
                }
            };
            op.frame = weyl_types::OpFrame::Projected {
                base: Box::new(op.frame),
                sector,
            };
            proj_ty.ty = weyl_types::Ty::op(self.module.interner.intern_op(op));
        }
        self.module.types.set_expr(body_id, proj_ty);
    }

    /// Type-check `define name ≔ dress observable in of`: verify `of` is a Schrieffer–Wolff
    /// expansion, `observable` is a bare operator representable on `of`'s cluster, register
    /// the probe for `e^S O e^{-S}` using the exact same generator `S`, and tag `name` with
    /// `OpFrame::Effective { expansion: of }`.
    pub(in crate::elaborate) fn check_dress(
        &mut self,
        name: &SmolStr,
        observable: &SmolStr,
        of: &SmolStr,
        body_id: ExprId,
        span: weyl_syntax::Span,
    ) {
        use weyl_syntax::{DiagCode, Diagnostic};
        let fail = |code: DiagCode, msg: String, label: &str, help: &str| {
            let mut d = Diagnostic::error(code, msg)
                .with_primary_label(span, label)
                .with_reasoning("T-Dress", Some(span), label.to_owned());
            if !help.is_empty() {
                d = d.with_help(help);
            }
            d
        };
        let Some(cluster) = self.sw_clusters.get(of).cloned() else {
            self.diagnostics.push(fail(
                DiagCode::E0412,
                format!("`{name}`: `dress` requires a Schrieffer–Wolff expansion, got `{of}`"),
                "not a Schrieffer–Wolff expansion",
                "",
            ));
            return;
        };
        let Some(obs_typed) = self.module.types.named_types.get(observable).cloned() else {
            self.diagnostics.push(fail(
                DiagCode::E0101,
                format!("`{name}`: dressed observable `{observable}` is not defined"),
                "undefined observable",
                "",
            ));
            return;
        };
        let Some(obs_op_id) = obs_typed.ty.as_op() else {
            self.diagnostics.push(fail(
                DiagCode::E0101,
                format!("`{name}`: `{observable}` is not an operator"),
                "expected an operator",
                "",
            ));
            return;
        };
        let obs_op = self.module.interner.get_op(obs_op_id).clone();
        if obs_op.frame != weyl_types::OpFrame::Bare {
            self.diagnostics.push(fail(
                DiagCode::E0305,
                format!(
                    "`{name}`: cannot dress `{observable}` from {}; only bare operators can be dressed into `{of}`",
                    obs_op.frame
                ),
                "frame mismatch",
                "multiply bare operators first, then dress into `H_eff`, and project last",
            ));
            return;
        }
        let Some(obs_body) = self.module.define_body(observable) else {
            self.diagnostics.push(fail(
                DiagCode::E0101,
                format!("`{name}`: `{observable}` has no operator definition body"),
                "missing operator body",
                "",
            ));
            return;
        };
        let mut table = ModeTable::default();
        let nf = match self.cluster_nf(obs_body, &mut Vec::new(), &cluster, &mut table, 0) {
            Ok(nf) => nf,
            Err(reason) => {
                self.diagnostics.push(fail(
                    DiagCode::E0412,
                    format!(
                        "`{name}`: observable `{observable}` cannot be written on the cluster of `{of}`: {reason}"
                    ),
                    "not an operator on the cluster",
                    "",
                ));
                return;
            }
        };

        let Some(model_idx) = self.module.sw_models.iter().position(|m| m.name == *of) else {
            self.diagnostics.push(fail(
                DiagCode::E0412,
                format!("`{name}`: internal: missing SW model for `{of}`"),
                "missing SW model",
                "",
            ));
            return;
        };
        let vars: Vec<SmolStr> = self.module.sw_models[model_idx]
            .perturbations
            .iter()
            .map(|(v, _)| v.clone())
            .collect();
        let n_vars = vars.len();
        let mut by_exp: BTreeMap<Vec<u8>, SymFermi> = BTreeMap::new();
        for (Tensor(param, word), coeff) in nf.terms() {
            let mut exp = vec![0u8; n_vars];
            for (p_idx, p_pow) in param.powers() {
                let Some(pname) = table.params.get(*p_idx as usize) else {
                    self.diagnostics.push(fail(
                        DiagCode::E0412,
                        format!(
                            "`{name}`: `{observable}` depends on an unnamed symbolic parameter"
                        ),
                        "unsupported parameter",
                        "",
                    ));
                    return;
                };
                let Some(vpos) = vars.iter().position(|v| v == pname) else {
                    self.diagnostics.push(fail(
                        DiagCode::E0412,
                        format!(
                            "`{name}`: `{observable}` depends on symbolic parameter `{pname}` which is not an expansion parameter of `{of}`"
                        ),
                        "unknown expansion parameter",
                        "",
                    ));
                    return;
                };
                let Ok(pow_u8) = u8::try_from(*p_pow) else {
                    self.diagnostics.push(fail(
                        DiagCode::E0412,
                        format!("`{name}`: parameter power in `{observable}` exceeds u8 range"),
                        "power overflow",
                        "",
                    ));
                    return;
                };
                exp[vpos] = pow_u8;
            }
            let entry = by_exp.entry(exp).or_insert_with(SymFermi::zero);
            *entry = entry.add(&SymFermi::from_terms([(
                Tensor(ParamWord::identity(), word.clone()),
                coeff.clone(),
            )]));
        }

        let mut poly_terms: Vec<(Vec<u8>, Vec<crate::sir::FermiTerm>)> = Vec::new();
        for (exp, part) in by_exp {
            match terms_of(&part) {
                Ok(ts) if !ts.is_empty() => poly_terms.push((exp, ts)),
                Ok(_) => {}
                Err(reason) => {
                    self.diagnostics.push(fail(
                        DiagCode::E0412,
                        format!(
                            "`{name}`: cannot lower `{observable}` onto `{of}`'s cluster: {reason}"
                        ),
                        "cannot lower observable",
                        "",
                    ));
                    return;
                }
            }
        }
        if poly_terms.is_empty() {
            poly_terms.push((vec![0u8; n_vars], Vec::new()));
        }

        let model = &mut self.module.sw_models[model_idx];
        if !model.dressed_probes.iter().any(|(n, _)| n == observable) {
            model.dressed_probes.push((observable.clone(), poly_terms));
            // Invalidate cached expansion so downstream checks recompute with this probe.
            self.effective.borrow_mut().remove(of);
        }

        let exp_err = self
            .module
            .types
            .named_types
            .get(of)
            .map_or_else(weyl_types::Err::exact, |t| t.err.clone());
        let mut dressed_op = obs_op;
        dressed_op.frame = weyl_types::OpFrame::Effective {
            expansion: of.clone(),
        };
        use weyl_types::ErrLattice;
        let dressed_ty = weyl_types::Typed::new(
            weyl_types::Ty::op(self.module.interner.intern_op(dressed_op)),
            obs_typed.err.join(&exp_err),
        );
        self.dressed_defs
            .insert(name.clone(), (observable.clone(), of.clone()));
        self.module.exprs[body_id] =
            crate::hir::Expr::Morphism(crate::hir::TheoryMorphism::Dress {
                observable: observable.clone(),
                expansion: of.clone(),
            });
        self.module.types.set_expr(body_id, dressed_ty);
    }

    /// Decide an exact operator equality `lhs = rhs` on a finite cluster when either side
    /// references a projected, dressed, or expanded finite-cluster operator.
    pub(in crate::elaborate) fn decide_cluster_equation(
        &self,
        lhs: ExprId,
        rhs: ExprId,
    ) -> Option<bool> {
        let cluster = self.cluster_in(&[lhs, rhs], None).ok()?;
        if cluster.lattice.is_some() || cluster.check_modes().is_err() {
            return None;
        }
        let mut table = ModeTable::default();
        let l = self
            .cluster_nf(lhs, &mut Vec::new(), &cluster, &mut table, 0)
            .ok()?;
        let r = self
            .cluster_nf(rhs, &mut Vec::new(), &cluster, &mut table, 0)
            .ok()?;
        Some(l.sub(&r).is_zero())
    }

    /// `expand X ≔ SW of H around H₀ to O(…)`: check the premises of the expansion
    /// (`T-SW`) and build the cluster model it runs on.
    ///
    /// Premises: the lattice is a finite cluster (chain, ring, or a patch of the square,
    /// triangular or honeycomb lattice) of at most 64 fermion modes, 64 boson modes and
    /// 64 spins; `H₀`
    /// and `H − H₀` are Hermitian and of even fermion parity; the couplings of `H₀` are numbers (after `units`), so that
    /// the energy denominators are rational; every term of `H − H₀` is linear in exactly
    /// one real parameter.
    pub(in crate::elaborate) fn build_sw_model(
        &mut self,
        name: &SmolStr,
        target: ExprId,
        around: ExprId,
        trunc: &weyl_types::Trunc,
        span: weyl_syntax::Span,
    ) {
        use weyl_syntax::{DiagCode, Diagnostic};
        let fail = |code: DiagCode, message: String, label: &str, help: &str| {
            let mut d = if code == DiagCode::E0343 {
                weyl_syntax::ClaimFailure::Undecided(weyl_syntax::ClaimCause::Unsupported)
                    .diagnostic(message)
            } else {
                Diagnostic::error(code, message)
            };
            d = d.with_primary_label(span, label).with_reasoning(
                "T-SW",
                Some(span),
                label.to_owned(),
            );
            if !help.is_empty() {
                d = d.with_help(help);
            }
            d
        };
        // On a lattice of symbolic size the model is written on a periodic box that no
        // linked cluster of the requested order wraps around: a cluster of `n` terms of
        // reach `r` spans at most `n r + 1` cells.
        let reach = self
            .site_reach(target, &mut HashMap::new(), 0)
            .max(self.site_reach(around, &mut HashMap::new(), 0))
            .max(1);
        let steps = i64::from(trunc.minimum_degree().unwrap_or(3).saturating_sub(1).max(2));
        let cluster = match self.cluster_in(
            &[target, around],
            reach.checked_mul(steps).and_then(|n| n.checked_add(2)),
        ) {
            Ok(c) => c,
            Err(reason) => {
                self.diagnostics.push(fail(
                    DiagCode::E0412,
                    reason,
                    "invalid SW cluster",
                    "use fields on one finite cluster, e.g. `given Λ : open chain of 2 sites`, or on a periodic chain, a torus or a plane of symbolic size",
                ));
                return;
            }
        };
        // Fermion configurations are 64-bit words in the expansion's ground-space bound and
        // in the oracle; boson modes and spins are numbered the same way.
        let count = |fields: usize| i128::from(cluster.n_sites) * fields as i128;
        let (n_fermi, n_bose, n_spin) = (
            count(cluster.species.len()),
            count(cluster.bosons.len()),
            count(cluster.spins.len()),
        );
        let over = |n: i128| cluster.lattice.is_none() && n > 64;
        if n_fermi + n_bose + n_spin == 0 || over(n_fermi) || over(n_bose) || over(n_spin) {
            self.diagnostics.push(fail(
                DiagCode::E0412,
                format!(
                    "the cluster has {n_fermi} fermion modes, {n_bose} boson modes and {n_spin} spins; the expansion supports up to 64 of each and at least one in all"
                ),
                "cluster size out of range",
                "",
            ));
            return;
        }
        let mut table = ModeTable::default();
        {
            for (field, ..) in &cluster.spins {
                let d = match self.species_of(field) {
                    Some(Species::Parafermion(n)) => n as usize,
                    Some(Species::Finite) => self.module.spaces[field].dimension(),
                    _ => continue,
                };
                if !d.is_power_of_two() || d == 1 {
                    for site in 1..=cluster.n_sites {
                        if let Some((first, ..)) = cluster.spin(field, site) {
                            table.physical.insert(first, d);
                        }
                    }
                }
            }
        }
        let eval = |id: ExprId, table: &mut ModeTable| {
            let op = self.cluster_nf(id, &mut Vec::new(), &cluster, table, 0)?;
            if cluster.lattice.is_some() {
                return Ok(op);
            }
            table.restrict(op).ok_or_else(|| {
                "the physical subspace projector exceeds the normal-form budget".to_owned()
            })
        };
        let (h0, h) = match (eval(around, &mut table), eval(target, &mut table)) {
            (Ok(h0), Ok(h)) => (h0, h),
            (Err(msg), _) | (_, Err(msg)) => {
                let reported_by_host = self
                    .effective
                    .borrow()
                    .values()
                    .any(|res| matches!(res, Err(diag) if diag.message == msg));
                if !reported_by_host {
                    self.diagnostics.push(fail(
                        DiagCode::E0412,
                        format!("the Hamiltonian cannot be written on the cluster: {msg}"),
                        "no exact cluster normal form",
                        "supply polynomial matrix elements on the declared sites",
                    ));
                }
                return;
            }
        };
        let orders = self
            .exchange_orders(target)
            .union(&self.exchange_orders(around))
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        for n in &orders {
            table.charge_action = Some(*n);
            if ![(around, &h0), (target, &h)]
                .into_iter()
                .all(|(id, op)| eval(id, &mut table).is_ok_and(|image| image == *op))
            {
                self.diagnostics.push(fail(
                    DiagCode::E0305,
                    format!("the cluster Hamiltonian must preserve ℤ_{n} charge"),
                    "charge neutrality failed",
                    "pair generators with their adjoints",
                ));
                return;
            }
        }
        table.charge_action = None;
        let v = h.sub(&h0);
        let mixed = !cluster.bosons.is_empty() || !cluster.spins.is_empty();

        for (label, op) in [
            ("the unperturbed Hamiltonian", &h0),
            ("the perturbation", &v),
        ] {
            if !op.is_hermitian()
                || (!orders.contains(&2) && op.grade() != Some(weyl_canonical::Grade::Even))
            {
                self.diagnostics.push(fail(
                    DiagCode::E0301,
                    format!("{label} of `{name}` is not a Hermitian, parity-even operator on the cluster"),
                    "Schrieffer–Wolff needs Hermitian H₀ and V",
                    if self.index_i_is_a_factor(target, false, 0) {
                        "a factor `i` under `Σ_i` is the summation index, not the imaginary unit; name the index differently, e.g. `Σ_j`"
                    } else {
                        ""
                    },
                ));
                return;
            }
        }
        // H₀ must be numeric: its level spacings are the energy denominators.
        let symbolic: Vec<&str> = h0
            .terms()
            .flat_map(|(Tensor(p, _), _)| {
                p.powers()
                    .iter()
                    .map(|(v, _)| table.params[*v as usize].as_str())
            })
            .collect();
        if let Some(first) = symbolic.first() {
            self.diagnostics.push(fail(
                DiagCode::E0412,
                format!("the unperturbed Hamiltonian depends on the symbolic parameter `{first}`; its level spacings must be rational numbers"),
                "symbolic energy denominator",
                &format!("choose it as the unit of energy (`units {first} = 1`) or write a number"),
            ));
            return;
        }
        // V = Σ_j x_j V_j + Σ_e x^e V_e: the terms linear in one parameter, and on a
        // finite cluster the terms of higher degree, which a Hamiltonian that is itself
        // the result of an expansion has.
        let mut perturbations: Vec<(SmolStr, SymFermi)> = Vec::new();
        let mut products: Vec<(&[(u32, u16)], SymFermi)> = Vec::new();
        for (Tensor(params, word), coeff) in v.terms() {
            let term =
                SymFermi::monomial(Tensor(ParamWord::identity(), word.clone()), coeff.clone());
            match params.powers() {
                [(var, 1)] => {
                    let var_name = table.params[*var as usize].clone();
                    match perturbations.iter_mut().find(|(n, _)| *n == var_name) {
                        Some((_, op)) => *op = op.add(&term),
                        None => perturbations.push((var_name, term)),
                    }
                }
                powers if !powers.is_empty() && cluster.lattice.is_none() => {
                    match products.iter_mut().find(|(p, _)| *p == powers) {
                        Some((_, op)) => *op = op.add(&term),
                        None => products.push((powers, term)),
                    }
                }
                powers => {
                    let (message, label, help) = if powers.is_empty() {
                        (
                            "a term of the perturbation carries no small parameter",
                            "no small parameter",
                            "terms without a parameter belong to H₀",
                        )
                    } else {
                        (
                            "on a lattice of symbolic size every term of the perturbation must be linear in exactly one small parameter",
                            "not linear in a small parameter",
                            "expand a Hamiltonian with products of parameters on a finite cluster",
                        )
                    };
                    self.diagnostics
                        .push(fail(DiagCode::E0412, message.into(), label, help));
                    return;
                }
            }
        }
        for (powers, _) in &products {
            for (var, _) in *powers {
                let var_name = &table.params[*var as usize];
                if !perturbations.iter().any(|(n, _)| n == var_name) {
                    perturbations.push((var_name.clone(), SymFermi::zero()));
                }
            }
        }
        let mut higher: Vec<(Vec<u8>, SymFermi)> = Vec::new();
        for (powers, op) in products {
            let mut exponent = vec![0u8; perturbations.len()];
            for (var, power) in powers {
                let var_name = &table.params[*var as usize];
                let at = perturbations
                    .iter()
                    .position(|(n, _)| n == var_name)
                    .expect("every parameter of a product is listed");
                let Ok(power) = u8::try_from(*power) else {
                    self.diagnostics.push(fail(
                        DiagCode::E0412,
                        format!(
                            "`{name}`: the perturbation carries `{var_name}` to the power {power}"
                        ),
                        "power of a small parameter out of range",
                        "",
                    ));
                    return;
                };
                exponent[at] = power;
            }
            higher.push((exponent, op));
        }
        if perturbations.is_empty() {
            self.diagnostics.push(fail(
                DiagCode::E0412,
                format!("`{name}`: the Hamiltonian equals its unperturbed part, there is nothing to expand in"),
                "no perturbation",
                "",
            ));
            return;
        }
        let var_of = |exponent: &[u8]| {
            exponent
                .iter()
                .position(|k| *k > 0)
                .map(|at| &perturbations[at].0)
        };
        if let Some(var) = perturbations
            .iter()
            .find(|(_, op)| transfer_is_unbounded(&h0, op))
            .map(|(var, _)| var)
            .or_else(|| {
                higher
                    .iter()
                    .find(|(_, op)| transfer_is_unbounded(&h0, op))
                    .and_then(|(e, _)| var_of(e))
            })
        {
            self.diagnostics.push(fail(
                DiagCode::E0412,
                format!("`{name}`: the energy that the perturbation in `{var}` transfers under the unperturbed Hamiltonian depends on a boson occupation, so it takes infinitely many values and the energy denominators are not numbers"),
                "unbounded energy transfer",
                "keep H₀ at most quadratic in every boson mode the perturbation changes, with no coupling of that mode's occupation to an operator the perturbation changes",
            ));
            return;
        }
        if !trunc.vars.is_empty() {
            let missing: Vec<&str> = perturbations
                .iter()
                .map(|(n, _)| n.as_str())
                .filter(|n| trunc.vars.index_of(n).is_none())
                .collect();
            let extra: Vec<&str> = trunc
                .vars
                .vars
                .iter()
                .map(SmolStr::as_str)
                .filter(|v| !perturbations.iter().any(|(n, _)| n.as_str() == *v))
                .collect();
            if !missing.is_empty() || !extra.is_empty() {
                let mut detail = Vec::new();
                if !missing.is_empty() {
                    detail.push(format!(
                        "perturbation parameter(s) {} are not bounded by the truncation ideal",
                        missing.join(", ")
                    ));
                }
                if !extra.is_empty() {
                    detail.push(format!(
                        "truncation parameter(s) {} do not appear in the perturbation",
                        extra.join(", ")
                    ));
                }
                self.diagnostics.push(fail(
                    DiagCode::E0412,
                    format!("`{name}`: {}", detail.join("; ")),
                    "mismatched expansion parameter",
                    "expand to a remainder ideal over the same small parameters that appear in V",
                ));
                return;
            }
        }
        let min_rem_degree = trunc.minimum_degree().unwrap_or(3);
        if min_rem_degree <= 1 {
            self.diagnostics.push(fail(
                DiagCode::E0412,
                format!(
                    "`{name}`: Schrieffer–Wolff expansion requires a truncation remainder of order at least 2 (got {min_rem_degree})"
                ),
                "truncation order too low",
                "specify a remainder of order at least 2, such as `to O(t²)`",
            ));
            return;
        }
        let order = min_rem_degree - 1;
        let unreduced = mixed || cluster.lattice.is_some() || !higher.is_empty();
        // A declared symmetry of H₀ under which every V_j transforms by a one-dimensional
        // representation χ_j grades the expansion: the order-e term transforms by Π χ_j^{e_j},
        // so H_eff can be reduced onto the operators of those characters.
        let mut symmetry = None;
        let mut broken = Vec::new();
        if mixed && !self.symmetry_actions.is_empty() {
            self.diagnostics.push(
                Diagnostic::warning(
                    DiagCode::E0343,
                    format!(
                        "`{name}`: the cluster has boson modes or spins; the symmetry reduction acts on fermion modes only, so H_eff is left unreduced"
                    ),
                )
                .with_primary_label(span, "no symmetry reduction on a mixed cluster"),
            );
        }
        for raw in self.symmetry_actions.iter().filter(|_| !unreduced) {
            let (group, data) = match self.resolve_action(raw, &cluster) {
                Ok(x) => x,
                Err(_) => continue, // reported by the invariance claim, if any
            };
            let h0_invariant = split_by_params(&h0)
                .is_some_and(|ps| ps.iter().all(|p| weyl_rep::is_invariant(&group, p)));
            let covariant = perturbations.iter().all(|(_, op)| {
                let Some(pieces) = split_by_params(op) else {
                    return false;
                };
                let mut chars = pieces
                    .iter()
                    .filter(|p| !p.is_zero())
                    .map(|p| weyl_rep::character_of(&group, p));
                match chars.next() {
                    Some(Some(first)) => chars.all(|c| c.as_ref() == Some(&first)),
                    _ => false,
                }
            });
            if h0_invariant && covariant {
                symmetry = Some(data);
                break;
            }
            broken.push(&raw.group);
        }
        if symmetry.is_none() && !broken.is_empty() {
            self.diagnostics.push(
                Diagnostic::warning(
                    DiagCode::E0520,
                    format!(
                        "`{name}`: H₀ is not invariant, or a perturbation does not transform by a one-dimensional representation, under {}; H_eff is left unreduced",
                        broken.iter().map(|g| format!("`{g}`")).collect::<Vec<_>>().join(", ")
                    ),
                )
                .with_primary_label(span, "no symmetry to reduce by"),
            );
        }
        // Spin rotations commuting with H₀ and every V_j bound the couplings on P₀ further.
        let mut spin = None;
        for (group, _, _) in self.spin_rotations.iter().filter(|_| !mixed) {
            let Some(Ok(doublets)) = self.spin_doublets(group, &cluster) else {
                continue;
            };
            let all = std::iter::once(&h0)
                .chain(perturbations.iter().map(|(_, op)| op))
                .chain(higher.iter().map(|(_, op)| op))
                .map(split_by_params)
                .collect::<Option<Vec<_>>>();
            if all.is_some_and(|ps| ps.iter().flatten().all(|p| doublets.commutes(p))) {
                spin = Some(crate::sir::SpinRotations {
                    group: group.clone(),
                    doublets: doublets.0,
                });
                break;
            }
        }
        let terms = terms_of(&h0).and_then(|h0| {
            let perturbations = perturbations
                .iter()
                .map(|(n, op)| Ok((n.clone(), terms_of(op)?)))
                .collect::<Result<Vec<_>, String>>()?;
            let higher = higher
                .iter()
                .map(|(e, op)| Ok((e.clone(), terms_of(op)?)))
                .collect::<Result<Vec<_>, String>>()?;
            Ok((h0, perturbations, higher))
        });
        let (h0, perturbations, higher) = match terms {
            Ok(t) => t,
            Err(msg) => {
                self.diagnostics.push(fail(
                    DiagCode::E0343,
                    format!("`{name}`: {msg}"),
                    "SW requires a representable energy decomposition",
                    "supply an exact representation over ℚ(i)",
                ));
                return;
            }
        };
        self.module.sw_models.push(crate::sir::FermiSwModel {
            physical: table.physical,
            symmetry,
            spin,
            name: name.clone(),
            modes: cluster.mode_names(),
            h0,
            perturbations,
            higher,
            order,
            bose_modes: cluster.boson_names(),
            bose_max_occ: cluster.boson_max_occ(),
            host: Some(cluster.host.clone()),
            spins: cluster.spin_sites(),
            geometry: cluster.geometry(),
            lattice: cluster.lattice,
            probes: Vec::new(),
            dressed_probes: Vec::new(),
        });
        self.sw_clusters.insert(name.clone(), cluster);
    }

    /// `I(k) ≔ one-particle weight of M in X`: write the observable `M` on the cluster of
    /// the expansion `X`, which carries it into the frame of the effective Hamiltonian.
    pub(in crate::elaborate) fn add_sw_probe(
        &mut self,
        of: &SmolStr,
        observable: &SmolStr,
        span: weyl_syntax::Span,
    ) {
        use weyl_syntax::{DiagCode, Diagnostic};
        let fail = |message: String, label: &str| {
            Diagnostic::error(DiagCode::E0412, message).with_primary_label(span, label)
        };
        let Some(cluster) = self.sw_clusters.get(of) else {
            self.diagnostics.push(fail(
                format!("a one-particle weight is read from a Schrieffer–Wolff expansion; `{of}` is not one"),
                "not a Schrieffer–Wolff expansion",
            ));
            return;
        };
        if cluster.lattice.is_none() {
            self.diagnostics.push(fail(
                format!("a one-particle weight is read on a translation-invariant lattice; `{of}` is expanded on a finite cluster"),
                "expanded on a finite cluster",
            ));
            return;
        }
        let Some(body) = self.module.define_body(observable) else {
            self.diagnostics.push(fail(
                format!("the observable `{observable}` is not a defined operator"),
                "undefined observable",
            ));
            return;
        };
        let mut table = ModeTable::default();
        let terms = self
            .cluster_nf(body, &mut Vec::new(), cluster, &mut table, 0)
            .and_then(|nf| {
                if nf.terms().any(|(Tensor(p, _), _)| !p.powers().is_empty()) {
                    return Err("it depends on a symbolic parameter".into());
                }
                terms_of(&nf)
            });
        let terms = match terms {
            Ok(terms) => terms,
            Err(reason) => {
                let reported_by_host = self
                    .effective
                    .borrow()
                    .values()
                    .any(|res| matches!(res, Err(diag) if diag.message == reason));
                if !reported_by_host {
                    self.diagnostics.push(fail(
                        format!("the observable `{observable}` cannot be written on the cluster of `{of}`: {reason}"),
                        "not an operator on the cluster",
                    ));
                }
                return;
            }
        };
        if let Some(model) = self.module.sw_models.iter_mut().find(|m| m.name == *of)
            && !model.probes.iter().any(|(name, _)| name == observable)
        {
            model.probes.push((observable.clone(), terms));
        }
    }

    /// Whether a symbolic site `i + 1` may sit before `i`: unless every declared lattice
    /// is an open chain, some direction may close on itself. The period is known for a
    /// single declared ring of `L` sites.
    pub(in crate::elaborate) fn sites_wrap(&self) -> Wrap {
        let items = self.module.items.len();
        if let Some((at, wrap)) = &*self.sites_wrap.borrow()
            && *at == items
        {
            return wrap.clone();
        }
        let wrap = self.read_sites_wrap();
        *self.sites_wrap.borrow_mut() = Some((items, wrap.clone()));
        wrap
    }

    /// Whether some declared field lives off the vertices of its lattice: on its
    /// `edges(Λ)`, say, rather than on `Λ`, `sites(Λ)` or `vertices(Λ)`.
    fn fields_off_vertex(&self) -> bool {
        use crate::hir::GivenIdentity as G;
        let lattices: Vec<&SmolStr> = self
            .module
            .items
            .iter()
            .filter_map(|(_, item)| match item {
                crate::hir::Item::Given(g) if matches!(g.identity, G::Lattice { .. }) => {
                    Some(g.names.iter())
                }
                _ => None,
            })
            .flatten()
            .collect();
        self.module.items.iter().any(|(_, item)| match item {
            crate::hir::Item::Given(g) => match &g.identity {
                G::FermionField { on_sites }
                | G::BosonField { on_sites, .. }
                | G::MajoranaField { on_sites }
                | G::SpaceField { on_sites, .. }
                | G::SpinField { on_sites, .. }
                | G::ParafermionField { on_sites, .. }
                | G::QubitField { on_sites, .. } => !on_sites
                    .site_host()
                    .is_some_and(|host| lattices.iter().any(|name| name.as_str() == host)),
                _ => false,
            },
            _ => false,
        })
    }

    fn read_sites_wrap(&self) -> Wrap {
        let lattices: Vec<(SmolStr, Shape)> = self
            .module
            .items
            .iter()
            .filter_map(|(_, item)| match item {
                crate::hir::Item::Given(g) => match &g.identity {
                    crate::hir::GivenIdentity::Lattice(spec) => Some((g, spec)),
                    _ => None,
                },
                _ => None,
            })
            .flat_map(|(g, spec)| {
                let cluster = Cluster::declared(spec, &[], &[]);
                let shape = match cluster {
                    // Sites of a two-dimensional patch keep no order along a chain.
                    Some(c) if !c.is_chain() => Shape::Cluster(c.n_sites),
                    cluster if !spec.may_close() => Shape::Chain(cluster.map(|c| c.n_sites)),
                    cluster => match cluster {
                        Some(c) if c.periodic.0 => Shape::Ring(Some(c.n_sites)),
                        Some(c) => Shape::Cluster(c.n_sites),
                        None => Shape::MayClose,
                    },
                };
                g.names.iter().map(move |name| (name.clone(), shape))
            })
            .collect();
        let closed = lattices.is_empty()
            || lattices
                .iter()
                .any(|(_, shape)| !matches!(shape, Shape::Chain(_)));
        if let [(_, shape)] = lattices.as_slice() {
            return Wrap {
                closed,
                all: Some(*shape),
                fields: Rc::from([]),
                off_vertex: self.fields_off_vertex(),
            };
        }
        // With several lattices, a field takes the shape of the lattice it is declared on.
        let fields: Vec<(SmolStr, Shape)> = self
            .module
            .items
            .iter()
            .filter_map(|(_, item)| match item {
                crate::hir::Item::Given(g) => {
                    use crate::hir::GivenIdentity as G;
                    let on_sites = match &g.identity {
                        G::FermionField { on_sites }
                        | G::BosonField { on_sites, .. }
                        | G::MajoranaField { on_sites }
                        | G::SpaceField { on_sites, .. }
                        | G::SpinField { on_sites, .. }
                        | G::ParafermionField { on_sites, .. }
                        | G::QubitField { on_sites, .. } => on_sites,
                        _ => return None,
                    };
                    let shape = lattices
                        .iter()
                        .find_map(|(name, shape)| (on_sites.lattice == *name).then_some(*shape))?;
                    Some(g.names.iter().map(move |name| (name.clone(), shape)))
                }
                _ => None,
            })
            .flatten()
            .collect();
        Wrap {
            closed,
            all: None,
            fields: fields.into(),
            off_vertex: self.fields_off_vertex(),
        }
    }

    pub(in crate::elaborate) fn support_diameter(
        &self,
        supp: &weyl_types::SuppTemplate,
        body: Option<ExprId>,
    ) -> Result<i32, String> {
        use crate::hir::{GivenIdentity as G, Item};
        if supp.sites.len() < 2 {
            return Ok(0);
        }
        let mut hosts = std::collections::BTreeSet::new();
        for (_, item) in self.module.items.iter() {
            let Item::Given(g) = item else { continue };
            let on_sites = match &g.identity {
                G::FermionField { on_sites }
                | G::BosonField { on_sites, .. }
                | G::MajoranaField { on_sites }
                | G::SpaceField { on_sites, .. }
                | G::SpinField { on_sites, .. }
                | G::ParafermionField { on_sites, .. }
                | G::QubitField { on_sites, .. } => on_sites,
                _ => continue,
            };
            if body.is_some_and(|id| {
                self.mentions(
                    id,
                    &|field, _| g.names.iter().any(|n| n == field),
                    &mut HashMap::new(),
                    0,
                )
            }) {
                hosts.insert(on_sites.host());
            }
        }
        if hosts.len() > 1 {
            return Err("support spans distinct lattices without a shared distance".into());
        }
        let declared = self.module.items.iter().find_map(|(_, item)| {
            let Item::Given(g) = item else { return None };
            let G::Lattice(spec) = &g.identity else {
                return None;
            };
            g.names.iter().any(|n| hosts.contains(n)).then_some(spec)
        });
        let Some(cluster) = declared.and_then(|spec| Cluster::declared(spec, &[], &[])) else {
            return Ok(supp.diameter());
        };
        let mut diameter = 0;
        for (i, (a, left)) in supp.sites.iter().enumerate() {
            for (b, right) in &supp.sites[i + 1..] {
                let distance = match (left.parse::<i64>(), right.parse::<i64>()) {
                    (Ok(x), Ok(y)) => cluster.distance(x, y)?,
                    (Err(_), Err(_)) if left == right && cluster.is_chain() => {
                        cluster.chain_distance(i64::from(a.0[0]), i64::from(b.0[0]))
                    }
                    (Err(_), Err(_)) if !cluster.is_chain() => a.manhattan_dist(*b),
                    _ => return Err(format!("unknown relative position of {left} and {right}")),
                };
                diameter = diameter.max(distance);
            }
        }
        Ok(diameter)
    }

    pub(super) fn cluster(&self, roots: &[ExprId]) -> Result<Cluster, String> {
        self.cluster_in(roots, None)
    }

    /// The cluster of [`Self::cluster`]; with `side`, a lattice of symbolic size is
    /// taken as a periodic box of that many cells in each direction.
    fn cluster_in(&self, roots: &[ExprId], side: Option<i64>) -> Result<Cluster, String> {
        use crate::hir::{GivenIdentity as G, Item};
        #[derive(Clone, Copy, PartialEq)]
        enum Kind {
            Fermion,
            Majorana,
            Boson,
            Spin(u16, bool),
        }
        let mut fields = Vec::new();
        let mut lattices = HashMap::new();
        let mut boson_caps = HashMap::new();
        for (_, item) in self.module.items.iter() {
            let Item::Given(g) = item else { continue };
            for name in &g.names {
                let (kind, on_sites) = match &g.identity {
                    G::Lattice(spec) => {
                        lattices.insert(name.clone(), spec);
                        continue;
                    }
                    G::QubitField { on_sites, .. } => (Kind::Spin(1, true), on_sites),
                    G::BosonField {
                        on_sites,
                        max_occupation,
                    } => {
                        boson_caps.insert(name.clone(), max_occupation.unwrap_or(0));
                        (Kind::Boson, on_sites)
                    }
                    identity => {
                        let Some((species, sites)) = Species::field(identity) else {
                            continue;
                        };
                        let kind = match species {
                            Species::Fermion => Kind::Fermion,
                            Species::Majorana | Species::Parafermion(2) => Kind::Majorana,
                            Species::Boson => Kind::Boson,
                            Species::Spin(s) => Kind::Spin(s, false),
                            Species::Parafermion(_) | Species::Finite => Kind::Spin(1, false),
                        };
                        (kind, sites)
                    }
                };
                fields.push((name, kind, on_sites.host()));
            }
        }
        let mut selected = None;
        for (field, _, host) in &fields {
            let mut memo = HashMap::new();
            if !roots
                .iter()
                .any(|&id| self.mentions(id, &|f, _| f == field.as_str(), &mut memo, 0))
            {
                continue;
            }
            match selected {
                Some(first) if first != host => {
                    return Err(format!(
                        "SW requires one lattice, but the Hamiltonian uses fields on both {first} and {host}"
                    ));
                }
                _ => selected = Some(host),
            }
        }
        let host = selected.ok_or("no field of the Hamiltonian identifies a finite cluster")?;
        let spec = lattices
            .get(host)
            .ok_or_else(|| format!("no lattice declared for field domain {host}"))?;
        let on_host = |wanted: &dyn Fn(Kind) -> bool| {
            fields
                .iter()
                .filter(|(_, kind, h)| wanted(*kind) && h == host)
                .map(|(f, ..)| (*f).clone())
                .collect::<Vec<_>>()
        };
        let fermions = on_host(&|k| matches!(k, Kind::Fermion | Kind::Majorana));
        let bosons = on_host(&|k| k == Kind::Boson);
        let mut cluster = Cluster::declared(spec, &fermions, &bosons)
            .or_else(|| Cluster::host_box(spec, side?, &fermions, &bosons))
            .ok_or_else(|| format!("lattice {host} needs finite site counts and bond translations to enumerate the cluster"))?;
        cluster.host = host.clone();
        cluster.boson_caps = bosons
            .iter()
            .map(|b| boson_caps.get(b).copied().unwrap_or(0))
            .collect();
        cluster.majoranas = on_host(&|k| k == Kind::Majorana);
        for &(field, kind, ref h) in &fields {
            if h != host {
                continue;
            }
            if let Kind::Spin(two_s, pauli) = kind {
                let bits = match self.species_of(field) {
                    Some(Species::Parafermion(n)) => n.next_power_of_two().trailing_zeros(),
                    _ => self.module.spaces.get(field).map_or(1, |s| s.bits),
                };
                for bit in 0..bits {
                    let label = if bit == 0 {
                        field.clone()
                    } else {
                        SmolStr::new(format!("{field}#{bit}"))
                    };
                    cluster.spins.push((label, two_s, pauli));
                }
            }
        }
        Ok(cluster)
    }

    /// A declared action put on the cluster: the group it generates, and the same data
    /// for the SIR.
    fn resolve_action(
        &self,
        raw: &crate::elaborate::action::RawAction,
        cluster: &Cluster,
    ) -> Result<
        (
            weyl_rep::SymmetryGroup<FermiWord>,
            crate::sir::ClusterSymmetry,
        ),
        String,
    > {
        let (group, gens) = raw.on_cluster(&cluster.species, cluster.n_sites, |f, site| {
            cluster.mode(f, site)
        })?;
        if let Some(cell) = self.module.items.values().find_map(|item| {
            let crate::hir::Item::Given(decl) = item else {
                return None;
            };
            let crate::hir::GivenIdentity::Lattice(spec) = &decl.identity else {
                return None;
            };
            spec.cell
                .as_ref()
                .filter(|c| decl.names.contains(&cluster.host) && c.vectors.is_empty())
        }) {
            let width = cluster.species.len() as u32;
            let symmetries = cell.point_group();
            for (name, _, images) in &gens {
                let mut sites: Vec<_> = (0..cell.vertices as u32).collect();
                let mut spatial = true;
                for (from, image) in images {
                    let mut terms = image.terms();
                    let Some((word, _)) = terms.next() else {
                        continue;
                    };
                    let [to] = word.annihilators() else {
                        spatial = false;
                        break;
                    };
                    if terms.next().is_some() || from % width != to % width {
                        spatial = false;
                        break;
                    }
                    sites[(from / width) as usize] = to / width;
                }
                if spatial
                    && !symmetries
                        .iter()
                        .any(|g| g.images.iter().map(|x| x.1).eq(sites.iter().copied()))
                {
                    return Err(format!(
                        "{name} does not preserve graph incidence and boundary"
                    ));
                }
            }
        }
        let data = crate::sir::ClusterSymmetry {
            group: raw.group.clone(),
            generators: gens
                .into_iter()
                .map(|(name, antilinear, images)| crate::sir::SymmetryGenerator {
                    name,
                    antilinear,
                    images: images
                        .into_iter()
                        .map(|(m, img)| (m, crate::sir::fermi_terms(&img)))
                        .collect(),
                })
                .collect(),
        };
        Ok((group, data))
    }

    /// The spin doublets `(c↑_i, c↓_i)` of a declared `spin rotations of (c↑, c↓)` on the
    /// cluster.
    fn spin_doublets(
        &self,
        name: &str,
        cluster: &Cluster,
    ) -> Option<Result<weyl_rep::spin::Doublets, (weyl_syntax::ClaimCause, String)>> {
        use weyl_syntax::ClaimCause;
        let (_, up, down) = self.spin_rotations.iter().find(|(n, _, _)| n == name)?;
        if let Err(err) = cluster.check_modes() {
            return Some(Err((ClaimCause::ResourceLimit, err)));
        }
        let pairs: Option<Vec<(u32, u32)>> = (1..=cluster.n_sites)
            .map(|site| Some((cluster.mode(up, site)?, cluster.mode(down, site)?)))
            .collect();
        Some(match pairs {
            // On the periodic box of a lattice the doublets are distinct by construction and
            // no occupation of the whole box is formed.
            Some(p) if cluster.lattice.is_some() => Ok(weyl_rep::spin::Doublets(p)),
            Some(p) => {
                let d = weyl_rep::spin::Doublets(p);
                d.check()
                    .map(|()| d)
                    .map_err(|e| (ClaimCause::InvalidAction, e))
            }
            None => Err((
                ClaimCause::Unsupported,
                format!("`{up}` and `{down}` must both be fermion fields on the cluster"),
            )),
        })
    }

    /// `claim H : invariant under 𝒮` for spin rotations: `H` commutes with `S⁺`, `S⁻` and
    /// `S^z`, i.e. it is a rank-0 spherical tensor.
    pub(in crate::elaborate) fn exact_spin_invariance(
        &mut self,
        target: ExprId,
        sym_name: &str,
        span: weyl_syntax::Span,
    ) -> Option<weyl_syntax::ClaimDecision> {
        use weyl_syntax::{ClaimFailure, DiagCode};
        let cluster = self.cluster(&[target]).ok()?;
        let doublets = match self.spin_doublets(sym_name, &cluster)? {
            Ok(d) => d,
            Err((cause, err)) => {
                let failure = ClaimFailure::Undecided(cause);
                self.diagnostics.push(
                    failure
                        .diagnostic(format!("`{sym_name}` cannot act on the cluster: {err}"))
                        .with_primary_label(span, "invalid spin rotations"),
                );
                return Some(Err(failure));
            }
        };
        let mut table = ModeTable::default();
        let op = self
            .cluster_nf(target, &mut Vec::new(), &cluster, &mut table, 0)
            .ok()?;
        let pieces = split_by_params(&op)?;
        for (piece, params) in pieces.iter().zip(param_labels(&op, &table)) {
            if doublets.commutes(piece) {
                continue;
            }
            let coupling = if params.is_empty() {
                String::new()
            } else {
                format!(" (the part multiplying {params})")
            };
            let fmt_half = |twice: i64| -> String {
                if twice % 2 == 0 {
                    format!("{}", twice / 2)
                } else {
                    format!("{twice}/2")
                }
            };
            let ranks = weyl_rep::spin::tensor_ranks_doubled(&doublets, piece);
            let parts: Vec<String> = ranks
                .iter()
                .filter(|(_, k2)| **k2 > 0)
                .map(|(q2, k2)| {
                    format!(
                        "rank ≤ {} with ΔS^z = {}",
                        fmt_half(i64::from(*k2)),
                        fmt_half(*q2)
                    )
                })
                .collect();
            let names = cluster.mode_names();
            let commutator = doublets
                .s_plus()
                .mul(piece)
                .sub(&piece.mul(&doublets.s_plus()));
            let commutator = if commutator.is_zero() {
                doublets.s_z().mul(piece).sub(&piece.mul(&doublets.s_z()))
            } else {
                commutator
            };
            let failure = ClaimFailure::Refuted(DiagCode::E0520);
            self.diagnostics.push(
                failure.diagnostic(
                    format!(
                        "the operator is not invariant under the spin rotations `{sym_name}`{coupling}: it has a spherical-tensor component of {}",
                        parts.join(", ")
                    ),
                )
                .with_primary_label(
                    span,
                    format!(
                        "[S, H] = {}",
                        crate::sir::format_fermi_terms(&crate::sir::fermi_terms(&commutator), &names, &[], &[])
                    ),
                )
                .with_reasoning(
                    "T-Select",
                    Some(span),
                    "an SU(2)-invariant operator lies in Hom(1, ρ); every rank k ≥ 1 component must vanish".to_string(),
                ),
            );
            return Some(Err(failure));
        }
        Some(Ok(()))
    }

    /// `claim H : invariant under 𝒢` decided exactly, when `𝒢` acts on the modes of a
    /// finite cluster: `Some(holds)` after reporting, `None` when the claim cannot be
    /// decided this way (no action, no cluster, or `H` not a fermion polynomial on it).
    pub(in crate::elaborate) fn exact_invariance(
        &mut self,
        target: ExprId,
        sym_name: &str,
        span: weyl_syntax::Span,
    ) -> Option<weyl_syntax::ClaimDecision> {
        use weyl_syntax::{ClaimCause, ClaimFailure, DiagCode};
        let raw = self
            .symmetry_actions
            .iter()
            .find(|a| a.group == sym_name)?
            .clone();
        if let Some(field) = raw.fields().find(|f| {
            matches!(
                self.species_of(f),
                Some(Species::Finite | Species::Boson | Species::Spin(_) | Species::Parafermion(_))
            )
        }) {
            let failure = ClaimFailure::Undecided(ClaimCause::Unsupported);
            self.diagnostics.push(failure.diagnostic(format!("the action of `{sym_name}` on `{field}` requires a non-fermionic representation"))
                .with_primary_label(span, "explicit actions are implemented for fermion modes"));
            return Some(Err(failure));
        }
        let cluster = self.cluster(&[target]).ok()?;
        let (group, _) = match cluster
            .check_modes()
            .map_err(|e| (ClaimCause::ResourceLimit, e))
            .and_then(|()| {
                self.resolve_action(&raw, &cluster)
                    .map_err(|e| (ClaimCause::InvalidAction, e))
            }) {
            Ok(x) => x,
            Err((cause, err)) => {
                let failure = ClaimFailure::Undecided(cause);
                self.diagnostics.push(
                    failure
                        .diagnostic(format!("`{sym_name}` cannot act on the cluster: {err}"))
                        .with_primary_label(span, "invalid symmetry action"),
                );
                return Some(Err(failure));
            }
        };
        let mut table = ModeTable::default();
        let op = self
            .cluster_nf(target, &mut Vec::new(), &cluster, &mut table, 0)
            .ok()?;
        let pieces = split_by_params(&op)?;
        let names = cluster.mode_names();
        let show = |p: &FermiPoly| {
            crate::sir::format_fermi_terms(&crate::sir::fermi_terms(p), &names, &[], &[])
        };
        for (piece, params) in pieces.iter().zip(param_labels(&op, &table)) {
            let Some(v) = weyl_rep::violation(&group, piece) else {
                continue;
            };
            let coupling = if params.is_empty() {
                String::new()
            } else {
                format!(" (the part multiplying {params})")
            };
            let failure = ClaimFailure::Refuted(DiagCode::E0520);
            let mut d = failure
                .diagnostic(format!(
                    "the operator is not invariant under `{sym_name}`{coupling}: {} move{} it",
                    v.moved_by
                        .iter()
                        .map(|g| format!("`{g}`"))
                        .collect::<Vec<_>>()
                        .join(", "),
                    if v.moved_by.len() == 1 { "s" } else { "" },
                ))
                .with_primary_label(
                    span,
                    format!("symmetry-breaking part: {}", show(&v.breaking)),
                );
            if !v.components.is_empty() {
                let parts: Vec<String> = v
                    .components
                    .iter()
                    .map(|c| format!("{} in {}", show(&c.part), c.label))
                    .collect();
                d = d.with_help(format!(
                    "the breaking part transforms as {}; only the trivial component can appear",
                    parts.join("; ")
                ));
            }
            self.diagnostics.push(d);
            return Some(Err(failure));
        }
        Some(Ok(()))
    }
}

type FermiPoly = Poly<FermiWord>;

/// An operator split by its monomials in the couplings: one fermion polynomial per
/// distinct parameter word. `None` if a boson, spin or parafermion mode occurs.
fn split_by_params(op: &SymFermi) -> Option<Vec<FermiPoly>> {
    let mut keys: Vec<ParamWord> = Vec::new();
    let mut parts: Vec<FermiPoly> = Vec::new();
    for (Tensor(params, Tensor(word, rest)), c) in op.terms() {
        if *rest != Monomial::identity() {
            return None;
        }
        let term = FermiPoly::monomial(word.clone(), c.clone());
        match keys.iter().position(|k| k == params) {
            Some(i) => parts[i] = parts[i].add(&term),
            None => {
                keys.push(params.clone());
                parts.push(term);
            }
        }
    }
    Some(parts)
}

/// The parameter words of [`split_by_params`], in the same order, as text.
fn param_labels(op: &SymFermi, table: &ModeTable) -> Vec<String> {
    let mut keys: Vec<ParamWord> = Vec::new();
    for (Tensor(params, _), _) in op.terms() {
        if !keys.contains(params) {
            keys.push(params.clone());
        }
    }
    keys.iter()
        .map(|k| {
            k.powers()
                .iter()
                .map(|(v, e)| {
                    let n = table.params[*v as usize].as_str();
                    if *e == 1 {
                        n.to_string()
                    } else {
                        format!("{n}^{e}")
                    }
                })
                .collect::<Vec<_>>()
                .join("·")
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_written_out_sum_ranges_over_its_own_lattice_only() {
        let mut table = ModeTable::default();
        table.expand_over(4);
        for (domain, expands) in [
            (DomainExpr::Vertices("Λ".into()), true),
            (DomainExpr::Sites("Λ".into()), true),
            (DomainExpr::Vertices(SmolStr::default()), true),
            (DomainExpr::Vertices("∂Λ".into()), false),
            (DomainExpr::Sites("∂Λ".into()), false),
        ] {
            assert_eq!(table.expands("i", &domain, "Λ"), expands, "{domain}");
        }
    }
}
