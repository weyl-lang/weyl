//! Modular orders used by the construction rules. A Deligne product keeps its
//! factors so that fusion does not allocate a cubic table for the product.
use std::sync::Arc;

use weyl_group::{AnyonId, AnyonTheory, FinGroup, RootOfUnity};
use weyl_syntax::{DiagCode, Diagnostic, Span};
use weyl_types::{AbelianTheory, ModularTheory};

#[derive(Debug, Clone)]
pub enum ModularOrder {
    Abelian(AbelianTheory),
    Double(Arc<DoubleTopoTheory>),
    Twisted(Arc<weyl_topo::TwistedQuantumDouble>),
    Product {
        left: Arc<Self>,
        right: Arc<Self>,
        rank: usize,
    },
}

impl ModularOrder {
    pub fn double(group: FinGroup) -> Result<Self, String> {
        Ok(Self::Double(Arc::new(
            DoubleTopoTheory::new(group).map_err(|d| d.message)?,
        )))
    }

    pub fn deligne(self, other: Self) -> Result<Self, String> {
        let rank = self
            .rank()
            .checked_mul(other.rank())
            .ok_or("Deligne product rank overflows")?;
        Ok(Self::Product {
            left: Arc::new(self),
            right: Arc::new(other),
            rank,
        })
    }

    pub fn description(&self) -> String {
        match self {
            Self::Abelian(t) => t.name.to_string(),
            Self::Twisted(t) => format!("D^ω({})", t.group.name),
            Self::Double(t) => format!("D({})", t.inner().group.name),
            Self::Product { left, right, .. } => {
                format!("({} ⊠ {})", left.description(), right.description())
            }
        }
    }

    pub fn rank(&self) -> usize {
        match self {
            Self::Abelian(t) => t.dim(),
            Self::Twisted(t) => t.n_anyons(),
            Self::Double(t) => t.n_anyons(),
            Self::Product { rank, .. } => *rank,
        }
    }

    pub fn label(&self, a: usize) -> String {
        match self {
            Self::Abelian(t) => t.anyon_name(AnyonId(a as u32)).into(),
            Self::Twisted(t) => format!(
                "[{}; {}]",
                t.classes[t.anyons[a].class][0], t.anyons[a].irrep
            ),
            Self::Double(t) => t.name(a),
            Self::Product { left, right, .. } => format!(
                "({}, {})",
                left.label(a / right.rank()),
                right.label(a % right.rank())
            ),
        }
    }

    pub fn twist(&self, a: usize) -> RootOfUnity {
        match self {
            Self::Abelian(t) => t.spin(AnyonId(a as u32)),
            Self::Twisted(t) => {
                let k = (0..t.n)
                    .find(|k| weyl_num::Cyclotomic::root(t.n, i64::from(*k)) == t.t[a])
                    .expect("DPR twist in splitting field");
                RootOfUnity::new(i64::from(k), t.n)
            }
            Self::Double(t) => t.twist(a),
            Self::Product { left, right, .. } => left
                .twist(a / right.rank())
                .mul_phase(right.twist(a % right.rank())),
        }
    }

    pub fn quantum_dim(&self, a: usize) -> u64 {
        match self {
            Self::Abelian(_) => 1,
            Self::Twisted(t) => u64::from(t.anyons[a].dim),
            Self::Double(t) => u64::from(t.quantum_dim(a)),
            Self::Product { left, right, .. } => {
                left.quantum_dim(a / right.rank()) * right.quantum_dim(a % right.rank())
            }
        }
    }

    pub fn fusion(&self, a: usize, b: usize, c: usize) -> u64 {
        match self {
            Self::Abelian(t) => u64::from(
                t.fuse(AnyonId(a as u32), AnyonId(b as u32)).unique() == Some(AnyonId(c as u32)),
            ),
            Self::Twisted(t) => {
                u64::from(t.fusion(a, b, c).expect("verified Verlinde multiplicity"))
            }
            Self::Double(t) => u64::from(t.fusion(a, b, c)),
            Self::Product { left, right, .. } => {
                let n = right.rank();
                left.fusion(a / n, b / n, c / n) * right.fusion(a % n, b % n, c % n)
            }
        }
    }

    fn abelian_table(&self) -> Option<AbelianTheory> {
        match self {
            Self::Abelian(t) => Some(t.clone()),
            Self::Product { left, right, .. } => {
                Some(left.abelian_table()?.deligne(&right.abelian_table()?))
            }
            _ => None,
        }
    }

    pub fn group_data(&self) -> Result<(FinGroup, Option<weyl_topo::NCocycle>), String> {
        match self {
            Self::Double(t) => Ok((t.inner().group.clone(), None)),
            Self::Twisted(t) => Ok((t.group.clone(), Some(t.omega.clone()))),
            Self::Abelian(t) => t
                .name
                .strip_prefix("D(")
                .and_then(|s| s.strip_suffix(')'))
                .and_then(FinGroup::named)
                .map(|g| (g, None))
                .ok_or_else(|| "this algebra requires a quantum double".into()),
            Self::Product { left, right, .. } => {
                let (a, w) = left.group_data()?;
                let (b, v) = right.group_data()?;
                let group = FinGroup::direct_product(&a, &b);
                if w.is_none() && v.is_none() {
                    return Ok((group, None));
                }
                let w = w.unwrap_or_else(|| weyl_topo::NCocycle::trivial(a.order, 3));
                let v = v.unwrap_or_else(|| weyl_topo::NCocycle::trivial(b.order, 3));
                let mut twist = weyl_topo::NCocycle::trivial(group.order, 3);
                twist.den = w
                    .den
                    .checked_mul(v.den)
                    .ok_or("product cocycle denominator overflow")?;
                let n = group.order as usize;
                for (i, value) in twist.values.iter_mut().enumerate() {
                    let tuple = [(i / n / n) as u32, (i / n % n) as u32, (i % n) as u32];
                    let x = u64::from(w.value(&tuple.map(|j| j / b.order))) * u64::from(v.den);
                    let y = u64::from(v.value(&tuple.map(|j| j % b.order))) * u64::from(w.den);
                    *value = ((x + y) % u64::from(twist.den)) as u32;
                }
                Ok((group, Some(twist)))
            }
        }
    }

    /// Present a connected étale algebra by the tensor functor on the embedded
    /// subgroup H. Its pointed quotient has group H/F and associator ω/dJ.
    pub fn condense_quotient(
        &self,
        h: &[u32],
        f: &[u32],
        j: &weyl_topo::NCocycle,
    ) -> Result<Self, String> {
        let (g, w) = self.group_data()?;
        if !g.is_subgroup(h) || !g.is_subgroup(f) {
            return Err("invalid subgroup embedding".into());
        }
        let local = g.subgroup(h);
        let kernel = f
            .iter()
            .map(|x| {
                h.binary_search(x)
                    .map(|i| i as u32)
                    .map_err(|_| "F is not contained in H")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let omega = w
            .map(|w| w.restrict(h))
            .unwrap_or_else(|| weyl_topo::NCocycle::trivial(local.order, 3));
        let (q, twist) = weyl_topo::cohomology::descend_associator(&local, &kernel, &omega, j)?;
        if twist.values.iter().all(|v| *v == 0) {
            Self::double(q)
        } else {
            Ok(Self::Twisted(Arc::new(
                weyl_topo::TwistedQuantumDouble::new(q, twist)?,
            )))
        }
    }

    /// The full centre of a subgroup algebra is Lagrangian. Electric condensation
    /// by the function algebra on G/H leaves the double of the stabilizer H.
    pub fn condense(&self, algebra: &str) -> Result<Self, String> {
        let compact: String = algebra.split_whitespace().collect();
        if compact == "{1}" {
            return Ok(self.clone());
        }
        if let Some(body) = compact.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
            let abelian = self
                .abelian_table()
                .ok_or("supply a subgroup algebra with its multiplication data")?;
            let names = body
                .split(',')
                .map(smol_str::SmolStr::new)
                .collect::<Vec<_>>();
            return abelian
                .condense(&names)
                .map(Self::Abelian)
                .map_err(|e| e.to_string());
        }
        let (group, twist) = self.group_data()?;
        let group = &group;
        let (electric, data) = if let Some(s) = compact
            .strip_prefix("Fun(")
            .and_then(|s| s.strip_suffix(')'))
        {
            let (g, h) = s.split_once('/').ok_or("expected Fun(G/H)")?;
            if FinGroup::named(g).is_none_or(|g| g.mul != group.mul) {
                return Err("function algebra belongs to another group".into());
            }
            (true, h)
        } else {
            (
                false,
                compact
                    .strip_prefix("𝒜(")
                    .and_then(|s| s.strip_suffix(')'))
                    .ok_or("expected a subgroup algebra 𝒜(H) or Fun(G/H)")?,
            )
        };
        // An optional class tuple selects the H²(H,U(1)) representative in the
        // subgroup numbering. The multiplication data is part of the input.
        let (data, class) = data
            .split_once(";")
            .map_or((data, None), |(h, k)| (h, Some(k)));
        let subgroup = if data == "{1}" {
            vec![0]
        } else if let Some(labels) = data.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
            labels
                .split(',')
                .map(|s| {
                    s.parse::<u32>()
                        .map_err(|_| "expected integer subgroup labels")
                })
                .collect::<Result<Vec<_>, _>>()?
        } else if FinGroup::named(data).is_some_and(|g| g.mul == group.mul) {
            (0..group.order).collect()
        } else {
            return Err("specify the embedded subgroup by its sorted element labels".into());
        };
        if !group.is_subgroup(&subgroup) {
            return Err("invalid embedded subgroup".into());
        }
        let local = group.subgroup(&subgroup);
        if electric {
            if class.is_some() {
                return Err("Fun(G/H) takes only the subgroup embedding".into());
            }
            return if let Some(w) = twist {
                Ok(Self::Twisted(Arc::new(
                    weyl_topo::TwistedQuantumDouble::new(local, w.restrict(&subgroup))?,
                )))
            } else {
                Self::double(local)
            };
        }
        if let Some(w) = twist {
            if class.is_some() {
                return Err(
                    "for a twisted double the boundary needs a trivializing cochain".into(),
                );
            }
            weyl_topo::trivializes_on_subgroup(&w, group, &subgroup)?
                .ok_or("the twist is obstructed on this subgroup")?;
        } else {
            let cocycle = if let Some(tuple) = class {
                let classes = weyl_topo::SecondCohomology::compute(&local)?;
                let powers = tuple
                    .trim_matches(['(', ')'])
                    .split(',')
                    .map(|v| v.parse::<u32>().map_err(|_| "expected H² class exponents"))
                    .collect::<Result<Vec<_>, _>>()?;
                if powers.len() != classes.invariants.len()
                    || powers.iter().zip(&classes.invariants).any(|(v, m)| v >= m)
                {
                    return Err("invalid subgroup cocycle class".into());
                }
                classes.cocycle(&powers)
            } else {
                weyl_topo::Cocycle::trivial(local.order)
            };
            // (H,μ) constructs the full centre; compare the multiplicities with
            // the enumerated algebras when the modular double is materialized.
            if let Self::Double(t) = self {
                let object = t.inner().multiplicities(&subgroup, &cocycle)?;
                t.check_lagrangian_algebra(&object)?;
            }
        }
        Self::double(FinGroup::cyclic(1))
    }
}

/// T-Bdy for an untwisted D(G) lattice. The operator algebra supplies the subgroup
/// realized by the boundary terms after the declared algebra has been type checked.
pub fn verify_double_boundary(
    theory: &DoubleTopoTheory,
    declared: &[u32],
    microscopic_subgroup: impl FnOnce() -> Result<Vec<u32>, String>,
) -> Result<(), (DiagCode, String)> {
    let algebra_error = |msg| (DiagCode::E0372, msg);
    let boundary_error = |msg| (DiagCode::E0373, msg);
    let wanted = theory
        .boundary_multiplicities(declared)
        .map_err(algebra_error)?;

    let realized = microscopic_subgroup().map_err(boundary_error)?;
    let found = theory
        .boundary_multiplicities(&realized)
        .map_err(boundary_error)?;
    if found != wanted {
        return Err(boundary_error(format!(
            "the boundary terms realize the subgroup {realized:?}, whose algebra has multiplicities {found:?}; the declared algebra has {wanted:?}"
        )));
    }
    Ok(())
}

/// The quantum double `D(G)` of any finite group as a topological order of the type
/// system.
#[derive(Debug, Clone)]
pub struct DoubleTopoTheory {
    double: weyl_topo::QuantumDouble,
}

impl DoubleTopoTheory {
    pub fn new(group: weyl_group::FinGroup) -> Result<Self, Diagnostic> {
        weyl_topo::QuantumDouble::new(group)
            .map(|double| Self { double })
            .map_err(|msg| {
                Diagnostic::error(DiagCode::E0370, msg)
                    .with_primary_label(Span::dummy(), "not a finite group")
            })
    }

    pub fn inner(&self) -> &weyl_topo::QuantumDouble {
        &self.double
    }

    /// Condensation multiplicities for an untwisted subgroup boundary.
    pub fn boundary_multiplicities(&self, subgroup: &[u32]) -> Result<Vec<u32>, String> {
        self.double.multiplicities(
            subgroup,
            &weyl_topo::Cocycle::trivial(subgroup.len() as u32),
        )
    }

    fn as_root(&self, x: &weyl_num::Cyclotomic) -> Option<RootOfUnity> {
        let n = self.double.n;
        (0..n)
            .find(|k| weyl_num::Cyclotomic::root(n, i64::from(*k)) == *x)
            .map(|k| RootOfUnity::new(i64::from(k), n))
    }
}

impl ModularTheory for DoubleTopoTheory {
    fn check_lagrangian_algebra(&self, object: &[u32]) -> Result<(), String> {
        let algebras = self.double.lagrangian_algebras()?;
        if algebras.iter().any(|a| a.multiplicities == object) {
            Ok(())
        } else {
            Err(format!(
                "{object:?} is not among the {} enumerated Lagrangian algebras",
                algebras.len()
            ))
        }
    }

    fn n_anyons(&self) -> usize {
        self.double.n_anyons()
    }

    fn name(&self, a: usize) -> String {
        self.double.anyon_name(a)
    }

    fn quantum_dim(&self, a: usize) -> u32 {
        self.double.anyons[a].dim
    }

    fn fusion(&self, a: usize, b: usize, c: usize) -> u32 {
        self.double.fusion(a, b, c).unwrap_or(0)
    }

    fn twist(&self, a: usize) -> RootOfUnity {
        self.as_root(&self.double.t[a])
            .expect("a topological spin of D(G) is a root of unity of order exp(G)")
    }

    fn monodromy_phase(&self, a: usize, b: usize) -> Option<RootOfUnity> {
        let s = &self.double.s;
        let denom = (&s[0][a] * &s[0][b]).inv()?;
        self.as_root(&(&(&s[a][b] * &s[0][0]) * &denom))
    }

    fn lagrangian_algebras(&self) -> Vec<Vec<u32>> {
        self.double
            .lagrangian_algebras()
            .map(|algebras| algebras.into_iter().map(|l| l.multiplicities).collect())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use weyl_types::AbelianTopoTheory;

    #[test]
    fn non_abelian_doubles_are_topological_orders_of_the_type_system() {
        let s3 = DoubleTopoTheory::new(weyl_group::FinGroup::symmetric(3)).unwrap();
        assert_eq!(s3.n_anyons(), 8);
        assert_eq!(s3.global_dim_sq(), 36);
        assert!(!s3.is_abelian());
        let mut dims: Vec<u32> = (0..8).map(|a| s3.quantum_dim(a)).collect();
        dims.sort_unstable();
        assert_eq!(dims, [1, 1, 2, 2, 2, 2, 3, 3]);
        // Fusion is not single-valued: some pair has more than one outcome.
        let outcomes = |a, b| (0..8).filter(|c| s3.fusion(a, b, *c) > 0).count();
        assert!((0..8).any(|a| (0..8).any(|b| outcomes(a, b) > 1)));
        // Braiding with the vacuum is trivial; braiding two non-abelian anyons is in
        // general not a phase.
        assert!((0..8).all(|a| s3.monodromy_phase(0, a) == Some(RootOfUnity::new(0, 1))));
        assert!((0..8).any(|a| (0..8).any(|b| s3.monodromy_phase(a, b).is_none())));
        // The four gapped boundaries of D(S₃), one per subgroup class of S₃.
        let algebras = s3.lagrangian_algebras();
        assert_eq!(algebras.len(), 4);
        for k in &algebras {
            // dim A = Σ K_a d_a = |G|, and only bosons condense.
            let dim: u32 = k
                .iter()
                .enumerate()
                .map(|(a, m)| m * s3.quantum_dim(a))
                .sum();
            assert_eq!(dim, 6);
            assert!(
                k.iter()
                    .enumerate()
                    .all(|(a, m)| *m == 0 || s3.twist(a) == RootOfUnity::new(0, 1))
            );
        }

        // The abelian interface and the general one agree on the toric code.
        let abelian = AbelianTopoTheory::z2();
        let general = DoubleTopoTheory::new(weyl_group::FinGroup::cyclic(2)).unwrap();
        assert!(abelian.is_abelian() && general.is_abelian());
        assert_eq!(abelian.n_anyons(), general.n_anyons());
        assert_eq!(
            abelian.lagrangian_algebras().len(),
            general.lagrangian_algebras().len()
        );
        let twists = |t: &dyn ModularTheory| {
            let mut v: Vec<(u32, u32)> = (0..4).map(|a| (t.twist(a).num, t.twist(a).den)).collect();
            v.sort_unstable();
            v
        };
        assert_eq!(twists(&abelian), twists(&general));
    }
}
