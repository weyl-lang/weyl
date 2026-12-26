//! Anyon theories (`AnyonId`, `AnyonSubgroup`, `AnyonTheory`) and exact
//! finite abelian quantum double $D(G)$ with exhaustive Lagrangian subgroup enumeration.

use std::fmt;
use std::sync::OnceLock;

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use weyl_canonical::Phase;
use weyl_syntax::{DiagCode, Diagnostic, Span};

use crate::group::FinGroup;

/// Exact root of unity $e^{2\pi i \cdot \mathrm{num}/\mathrm{den}}$ kept in lowest terms
/// with `0 <= num < den` and `den >= 1`.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RootOfUnity {
    pub num: u32,
    pub den: u32,
}

impl RootOfUnity {
    pub fn new(num: i64, den: u32) -> Self {
        assert!(den >= 1, "denominator must be positive");
        let d = den as i64;
        let r = num.rem_euclid(d);
        let g = num_integer::gcd(r as u32, den);
        Self {
            num: (r as u32) / g,
            den: den / g,
        }
    }

    pub const fn one() -> Self {
        Self { num: 0, den: 1 }
    }

    pub const fn minus_one() -> Self {
        Self { num: 1, den: 2 }
    }

    pub const fn is_one(self) -> bool {
        self.num == 0
    }

    pub fn mul_phase(self, rhs: Self) -> Self {
        let g = u64::from(num_integer::gcd(self.den, rhs.den));
        let d1 = u64::from(self.den) / g;
        let d2 = u64::from(rhs.den) / g;
        let lcd = u128::from(d1) * u128::from(rhs.den);
        let num = u128::from(self.num) * u128::from(d2) + u128::from(rhs.num) * u128::from(d1);
        let r = num % lcd;
        let red_g = num_integer::gcd(r, lcd);
        let red_num = u32::try_from(r / red_g).expect("RootOfUnity numerator overflow");
        let red_den = u32::try_from(lcd / red_g).expect("RootOfUnity denominator overflow");
        Self {
            num: red_num,
            den: red_den,
        }
    }

    pub fn conj(self) -> Self {
        Self::new(-(self.num as i64), self.den)
    }

    pub fn pow(self, k: i32) -> Self {
        Self::new(self.num as i64 * k as i64, self.den)
    }

    /// Convert to [`Phase`] when this root of unity lies in $\mathbb{Z}_4 = \{\pm 1, \pm i\}$.
    pub fn as_z4_phase(self) -> Option<Phase> {
        if 4 % self.den != 0 {
            return None;
        }
        let q = (self.num * (4 / self.den)) & 3;
        Some(Phase::from_quarter_turns(q as u8))
    }
}

impl fmt::Display for RootOfUnity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.num, self.den) {
            (0, 1) => write!(f, "1"),
            (1, 2) => write!(f, "-1"),
            (1, 4) => write!(f, "i"),
            (3, 4) => write!(f, "-i"),
            (n, d) => write!(f, "exp(2πi·{n}/{d})"),
        }
    }
}

/// Identifier of an anyon type inside an [`AnyonTheory`].
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct AnyonId(pub u32);

/// Result of fusing two anyons (single channel for abelian theories, multi-channel in general).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FusionResult {
    pub channels: SmallVec<[(AnyonId, u32); 2]>,
}

impl FusionResult {
    pub fn abelian(a: AnyonId) -> Self {
        let mut channels = SmallVec::new();
        channels.push((a, 1));
        Self { channels }
    }

    pub fn unique(&self) -> Option<AnyonId> {
        if self.channels.len() == 1 && self.channels[0].1 == 1 {
            Some(self.channels[0].0)
        } else {
            None
        }
    }
}

/// A subgroup of anyons (used to represent Lagrangian subgroups in abelian $D(G)$).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct AnyonSubgroup {
    pub elements: Vec<AnyonId>,
}

impl AnyonSubgroup {
    pub fn new(mut elements: Vec<AnyonId>) -> Self {
        elements.sort_unstable();
        elements.dedup();
        Self { elements }
    }

    /// Close a set of charges under the fusion product of a finite abelian theory.
    pub fn generated_by(theory: &impl AnyonTheory, unit: AnyonId, gens: &[AnyonId]) -> Self {
        Self {
            elements: crate::group::generated_subgroup(unit, gens, |a, b| {
                theory.fuse(a, b).unique().expect("abelian fusion")
            }),
        }
    }

    /// Candidate labels for the Lean metric-group checker. Only bosonic generators
    /// can occur, and a non-bosonic product rules out every larger subgroup.
    pub fn lagrangians(theory: &impl AnyonTheory, unit: AnyonId) -> Vec<Self> {
        let rank = theory.anyons().len();
        let bosons = theory
            .anyons()
            .iter()
            .copied()
            .filter(|&a| theory.spin(a).is_one());
        crate::group::enumerate_subgroups(
            unit,
            bosons,
            |a, b| theory.fuse(a, b).unique().expect("abelian fusion"),
            |sub| sub.len() * sub.len() <= rank && sub.iter().all(|&a| theory.spin(a).is_one()),
        )
        .into_iter()
        .filter(|sub| sub.len() * sub.len() == rank)
        .map(|elements| Self { elements })
        .collect()
    }

    pub fn contains(&self, a: AnyonId) -> bool {
        self.elements.binary_search(&a).is_ok()
    }

    pub fn len(&self) -> usize {
        self.elements.len()
    }

    pub fn is_empty(&self) -> bool {
        self.elements.is_empty()
    }
}

/// Anyon theory abstraction.
pub trait AnyonTheory {
    fn anyons(&self) -> &[AnyonId];
    fn anyon_name(&self, a: AnyonId) -> &str;
    fn fuse(&self, a: AnyonId, b: AnyonId) -> FusionResult;
    fn spin(&self, a: AnyonId) -> RootOfUnity;
    /// For abelian fusion use the same balancing formula as Lean's metric-group checker.
    /// Theories with several fusion channels must supply their own implementation.
    fn mutual(&self, a: AnyonId, b: AnyonId) -> RootOfUnity {
        let ab = self.fuse(a, b).unique().expect("abelian fusion");
        self.spin(ab)
            .mul_phase(self.spin(a).conj())
            .mul_phase(self.spin(b).conj())
    }
    fn lagrangians(&self) -> Vec<AnyonSubgroup>;

    fn format_subgroup(&self, sub: &AnyonSubgroup) -> String {
        let names = sub
            .elements
            .iter()
            .map(|&a| self.anyon_name(a))
            .collect::<Vec<_>>();
        format!("{{{}}}", names.join(", "))
    }

    fn verify_lagrangian(&self, candidate: &AnyonSubgroup, span: Span) -> Result<(), Diagnostic> {
        let valid = self.lagrangians();
        if valid.contains(candidate) {
            return Ok(());
        }
        let choices = valid
            .iter()
            .map(|l| self.format_subgroup(l))
            .collect::<Vec<_>>();
        Err(Diagnostic::error(
            DiagCode::E0360,
            format!(
                "{} is not a Lagrangian subgroup",
                self.format_subgroup(candidate)
            ),
        )
        .with_primary_label(span, "not a Lagrangian subgroup")
        .with_help(format!(
            "valid Lagrangian subgroups are: {}",
            choices.join(", ")
        )))
    }

    /// The dual anyon $\bar a$: the one whose fusion with `a` contains the vacuum.
    fn dual(&self, a: AnyonId) -> AnyonId {
        self.anyons()
            .iter()
            .copied()
            .find(|&b| self.fuse(a, b).channels.iter().any(|&(c, _)| c.0 == 0))
            .unwrap_or(a)
    }
}

/// Exact quantum double $D(G)$ for any finite abelian group $G$.
///
/// Anyons are pairs $(g, \chi) \in G \times \hat{G}$ with:
/// - Fusion: $(g_1, \chi_1) \times (g_2, \chi_2) = (g_1 g_2, \chi_1 \chi_2)$
/// - Topological spin: $\theta(g, \chi) = \chi(g)$
/// - Mutual braiding: $M((g_1,\chi_1),(g_2,\chi_2)) = \chi_1(g_2)\chi_2(g_1)$
#[derive(Debug, Clone)]
pub struct AbelianDouble {
    group: FinGroup,
    exponent: u32,
    /// Characters $\chi: G \to \mathbb{Z}_{\mathrm{exp}}$ where $\chi(g) = e^{2\pi i \cdot \mathrm{chars}[\chi][g]/\mathrm{exp}}$.
    chars: Vec<Vec<u32>>,
    /// Anyon fusion group $A \cong G \times \hat{G}$.
    fusion_group: FinGroup,
    anyon_ids: Vec<AnyonId>,
    names: Vec<String>,
    name_to_id: FxHashMap<String, AnyonId>,
    spins: Vec<RootOfUnity>,
    cached_lagrangians: OnceLock<Vec<AnyonSubgroup>>,
}

impl AbelianDouble {
    /// Build $D(G)$ automatically from any finite abelian [`FinGroup`].
    pub fn from_group(group: FinGroup) -> Self {
        assert!(
            group.is_abelian(),
            "AbelianDouble requires a finite abelian group"
        );
        let n = group.order;
        let exp = group.exponent();
        let chars = enumerate_abelian_characters(&group, exp);
        assert_eq!(
            chars.len(),
            n as usize,
            "finite abelian group must have |G| characters"
        );

        let n_anyons = n * n;
        let anyon_ids: Vec<AnyonId> = (0..n_anyons).map(AnyonId).collect();

        // Build character group Cayley table
        let mut char_lookup: FxHashMap<Vec<u32>, u32> = FxHashMap::default();
        for (idx, c) in chars.iter().enumerate() {
            char_lookup.insert(c.clone(), idx as u32);
        }
        let mut char_mul = vec![0u32; (n * n) as usize];
        let mut char_inv = vec![0u32; n as usize];
        for c1 in 0..n {
            let inv_vec: Vec<u32> = chars[c1 as usize]
                .iter()
                .map(|&v| (exp - v) % exp)
                .collect();
            char_inv[c1 as usize] = char_lookup[&inv_vec];
            for c2 in 0..n {
                let prod_vec: Vec<u32> = chars[c1 as usize]
                    .iter()
                    .zip(&chars[c2 as usize])
                    .map(|(&u, &v)| (u + v) % exp)
                    .collect();
                char_mul[(c1 * n + c2) as usize] = char_lookup[&prod_vec];
            }
        }
        let char_group = FinGroup {
            name: format!("{}^", group.name),
            order: n,
            mul: char_mul,
            inv: char_inv,
        };
        // Indexing convention: anyon id = g * n + chi (so for Z_2: 0=(0,0)=1, 1=(0,1)=e, 2=(1,0)=m, 3=(1,1)=f)
        let fusion_group = FinGroup::direct_product(&group, &char_group);

        let mut spins = Vec::with_capacity(n_anyons as usize);
        for g in 0..n {
            for chi in 0..n {
                let angle = chars[chi as usize][g as usize];
                spins.push(RootOfUnity::new(angle as i64, exp));
            }
        }

        // Canonical naming: for Z_2 use {1, e, m, f}; otherwise (g, chi)
        let mut names = Vec::with_capacity(n_anyons as usize);
        let mut name_to_id = FxHashMap::default();
        for id in 0..n_anyons {
            let (g, chi) = (id / n, id % n);
            let name = if n == 2 {
                match (g, chi) {
                    (0, 0) => "1".to_string(),
                    (0, 1) => "e".to_string(),
                    (1, 0) => "m".to_string(),
                    (1, 1) => "f".to_string(),
                    _ => unreachable!(),
                }
            } else if g == 0 && chi == 0 {
                "1".to_string()
            } else {
                format!("({g},{chi})")
            };
            name_to_id.insert(name.clone(), AnyonId(id));
            names.push(name);
        }
        if exp == 2 && n > 2 {
            let count = n.ilog2();
            for layer in 0..count {
                let flux = 1 << (count - layer - 1);
                let character: Vec<_> = (0..n).map(|g| u32::from(g & flux != 0)).collect();
                if let Some(&charge) = char_lookup.get(&character) {
                    name_to_id.insert(Self::layer_label("e", layer as usize), AnyonId(charge));
                    name_to_id.insert(Self::layer_label("m", layer as usize), AnyonId(flux * n));
                }
            }
        }

        Self {
            group,
            exponent: exp,
            chars,
            fusion_group,
            anyon_ids,
            names,
            name_to_id,
            spins,
            cached_lagrangians: OnceLock::new(),
        }
    }

    /// Convenience constructor for the $\mathbb{Z}_2$ toric code quantum double $D(\mathbb{Z}_2)$.
    pub fn z2() -> Self {
        Self::from_group(FinGroup::cyclic(2))
    }

    pub fn group(&self) -> &FinGroup {
        &self.group
    }

    pub fn exponent(&self) -> u32 {
        self.exponent
    }

    pub fn characters(&self) -> &[Vec<u32>] {
        &self.chars
    }

    pub fn layer_label(anyon: &str, index: usize) -> String {
        const SUBSCRIPTS: [char; 10] = ['₀', '₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉'];
        let digits: String = (index + 1)
            .to_string()
            .bytes()
            .map(|digit| SUBSCRIPTS[usize::from(digit - b'0')])
            .collect();
        format!("{anyon}{digits}")
    }

    pub fn anyon_by_name(&self, name: &str) -> Option<AnyonId> {
        self.name_to_id.get(name).copied()
    }

    pub fn fuse_abelian(&self, a: AnyonId, b: AnyonId) -> AnyonId {
        AnyonId(self.fusion_group.multiply(a.0, b.0))
    }
}

impl AnyonTheory for AbelianDouble {
    fn anyons(&self) -> &[AnyonId] {
        &self.anyon_ids
    }

    fn anyon_name(&self, a: AnyonId) -> &str {
        self.names
            .get(a.0 as usize)
            .map(String::as_str)
            .unwrap_or("?")
    }

    fn fuse(&self, a: AnyonId, b: AnyonId) -> FusionResult {
        FusionResult::abelian(self.fuse_abelian(a, b))
    }

    fn spin(&self, a: AnyonId) -> RootOfUnity {
        self.spins[a.0 as usize]
    }

    fn lagrangians(&self) -> Vec<AnyonSubgroup> {
        self.cached_lagrangians
            .get_or_init(|| AnyonSubgroup::lagrangians(self, AnyonId(0)))
            .clone()
    }
}

/// Enumerate all group homomorphisms $\chi: G \to (\mathbb{Z}_{\mathrm{exp}}, +)$
/// by backtracking over elements of $G$, ensuring $\chi(0) = 0$ and $\chi(ab) \equiv \chi(a)+\chi(b)$.
fn enumerate_abelian_characters(group: &FinGroup, exp: u32) -> Vec<Vec<u32>> {
    let n = group.order as usize;
    let mut results = Vec::new();
    let mut assign: Vec<Option<u32>> = vec![None; n];
    assign[0] = Some(0);

    fn backtrack(
        group: &FinGroup,
        exp: u32,
        assign: &mut [Option<u32>],
        results: &mut Vec<Vec<u32>>,
    ) {
        let Some(next_idx) = assign.iter().position(Option::is_none) else {
            let full: Vec<u32> = assign.iter().map(|v| v.unwrap()).collect();
            results.push(full);
            return;
        };

        let elem = next_idx as u32;
        let ord = group.element_order(elem);
        let step = exp / ord;

        for k in 0..ord {
            let val = (k * step) % exp;
            // Propagate consequences of setting assign[elem] = val
            let mut snapshot = assign.to_vec();
            snapshot[next_idx] = Some(val);
            if propagate(group, exp, &mut snapshot) {
                backtrack(group, exp, &mut snapshot, results);
            }
        }
    }

    fn propagate(group: &FinGroup, exp: u32, assign: &mut [Option<u32>]) -> bool {
        let n = group.order as usize;
        loop {
            let mut changed = false;
            for a in 0..n {
                let Some(va) = assign[a] else { continue };
                for b in 0..n {
                    let Some(vb) = assign[b] else { continue };
                    let ab = group.multiply(a as u32, b as u32) as usize;
                    let expected = (va + vb) % exp;
                    match assign[ab] {
                        Some(existing) if existing != expected => return false,
                        Some(_) => {}
                        None => {
                            assign[ab] = Some(expected);
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                return true;
            }
        }
    }

    backtrack(group, exp, &mut assign, &mut results);
    results
}
