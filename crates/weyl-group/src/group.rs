//! Finite group representation with Cayley tables, inverses, abelian checks,
//! and standard constructors (`cyclic`, `direct_product`).

use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};
use weyl_syntax::ast::term::{Operator, Script, Term as Written};

/// Finite group stored via flat Cayley multiplication and inverse tables.
///
/// Element `0` is always the group identity.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FinGroup {
    pub name: String,
    pub order: u32,
    pub mul: Vec<u32>,
    pub inv: Vec<u32>,
}

/// The projection G → G/N and a section choosing the least element of each coset.
#[derive(Debug, Clone)]
pub struct Quotient {
    pub group: FinGroup,
    pub projection: Vec<u32>,
    pub representatives: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuotientError {
    NotNormal,
    InvalidTable,
}

/// The one spelling of a group name every table is keyed by: ASCII digits and letters, `x` for
/// products, no separators, and the Klein four-group as the product it is.
pub fn canonical_group_name(name: &str) -> String {
    let ascii: String = name
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '_')
        .map(|c| match c {
            '₀'..='₉' => char::from(b'0' + (c as u32 - '₀' as u32) as u8),
            'ℤ' => 'Z',
            '×' => 'x',
            other => other,
        })
        .collect();
    ascii
        .split('x')
        .map(|factor| if factor == "V4" { "Z2xZ2" } else { factor })
        .collect::<Vec<_>>()
        .join("x")
}

impl FinGroup {
    /// Construct the cyclic group $\mathbb{Z}_n$ of order $n \ge 1$.
    pub fn cyclic(n: u32) -> Self {
        assert!(n >= 1, "group order must be >= 1");
        let n_usize = n as usize;
        let table_len = n_usize
            .checked_mul(n_usize)
            .expect("cyclic group multiplication table size overflow");
        let mut mul = vec![0u32; table_len];
        let mut inv = vec![0u32; n_usize];
        for a in 0..n {
            inv[a as usize] = (n - a) % n;
            for b in 0..n {
                mul[a as usize * n_usize + b as usize] =
                    ((u64::from(a) + u64::from(b)) % u64::from(n)) as u32;
            }
        }
        Self {
            name: format!("Z_{n}"),
            order: n,
            mul,
            inv,
        }
    }

    /// Construct the direct product $G_1 \times G_2$.
    pub fn direct_product(g1: &Self, g2: &Self) -> Self {
        let n1 = g1.order;
        let n2 = g2.order;
        let order = n1
            .checked_mul(n2)
            .expect("direct product group order overflow");
        let table_len = (order as usize)
            .checked_mul(order as usize)
            .expect("direct product multiplication table size overflow");
        let mut mul = vec![0u32; table_len];
        let mut inv = vec![0u32; order as usize];

        for a1 in 0..n1 {
            for a2 in 0..n2 {
                let a = a1 * n2 + a2;
                let ia = g1.inverse(a1) * n2 + g2.inverse(a2);
                inv[a as usize] = ia;
                for b1 in 0..n1 {
                    for b2 in 0..n2 {
                        let b = b1 * n2 + b2;
                        let c = g1.multiply(a1, b1) * n2 + g2.multiply(a2, b2);
                        mul[a as usize * order as usize + b as usize] = c;
                    }
                }
            }
        }

        Self {
            name: format!("{} × {}", g1.name, g2.name),
            order,
            mul,
            inv,
        }
    }

    pub const fn identity(&self) -> u32 {
        0
    }

    #[inline]
    pub fn multiply(&self, a: u32, b: u32) -> u32 {
        self.mul[a as usize * self.order as usize + b as usize]
    }

    #[inline]
    pub fn inverse(&self, a: u32) -> u32 {
        self.inv[a as usize]
    }

    /// Check whether $ab = ba$ for all $a, b \in G$.
    pub fn is_abelian(&self) -> bool {
        for a in 0..self.order {
            for b in (a + 1)..self.order {
                if !self.commute(a, b) {
                    return false;
                }
            }
        }
        true
    }

    /// Multiplicative order of element `a`.
    pub fn element_order(&self, a: u32) -> u32 {
        let mut cur = a;
        let mut k = 1u32;
        while cur != 0 {
            cur = self.multiply(cur, a);
            k += 1;
        }
        k
    }

    /// Exponent of the group (lcm of all element orders).
    pub fn exponent(&self) -> u32 {
        let mut exp = 1u32;
        for a in 0..self.order {
            exp = num_integer::lcm(exp, self.element_order(a));
        }
        exp
    }

    /// Validate group axioms (identity, inverses, associativity).
    pub fn validate(&self) -> bool {
        let n = self.order;
        let Some(table_len) = (n as usize).checked_mul(n as usize) else {
            return false;
        };
        if n == 0 || self.mul.len() != table_len || self.inv.len() != n as usize {
            return false;
        }
        if self.mul.iter().any(|&x| x >= n) || self.inv.iter().any(|&x| x >= n) {
            return false;
        }
        for a in 0..n {
            if self.multiply(0, a) != a || self.multiply(a, 0) != a {
                return false;
            }
            if self.multiply(a, self.inverse(a)) != 0 || self.multiply(self.inverse(a), a) != 0 {
                return false;
            }
            for b in 0..n {
                let ab = self.multiply(a, b);
                if ab >= n {
                    return false;
                }
                for c in 0..n {
                    if self.multiply(ab, c) != self.multiply(a, self.multiply(b, c)) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Compute the subgroup generated by `gens` as a sorted `Vec<u32>`.
    pub fn subgroup_generated_by(&self, gens: &[u32]) -> Vec<u32> {
        generated_subgroup(0, gens, |a, b| self.multiply(a, b))
    }

    /// Enumerate all subgroups of a small finite group (sorted lexicographically).
    pub fn subgroups(&self) -> Vec<Vec<u32>> {
        enumerate_subgroups(0, 0..self.order, |a, b| self.multiply(a, b), |_| true)
    }
}

/// Positive words in the generators exhaust a finite subgroup, including inverses.
pub(crate) fn generated_subgroup<T: Copy + Ord>(
    unit: T,
    gens: &[T],
    mul: impl Fn(T, T) -> T,
) -> Vec<T> {
    let mut found = BTreeSet::from([unit]);
    let mut frontier = vec![unit];
    while let Some(a) = frontier.pop() {
        for &g in gens {
            let b = mul(a, g);
            if found.insert(b) {
                frontier.push(b);
            }
        }
    }
    found.into_iter().collect()
}

/// Enumerate subgroups in lexicographic order. A failed predicate prunes all supergroups.
pub(crate) fn enumerate_subgroups<T: Copy + Ord>(
    unit: T,
    elements: impl Iterator<Item = T> + Clone,
    mul: impl Fn(T, T) -> T,
    keep: impl Fn(&[T]) -> bool,
) -> Vec<Vec<T>> {
    let mut found = BTreeSet::from([vec![unit]]);
    let mut frontier = vec![vec![unit]];
    while let Some(sub) = frontier.pop() {
        for g in elements.clone() {
            if sub.binary_search(&g).is_ok() {
                continue;
            }
            let mut gens = sub.clone();
            gens.push(g);
            let next = generated_subgroup(unit, &gens, &mul);
            if keep(&next) && found.insert(next.clone()) {
                frontier.push(next);
            }
        }
    }
    found.into_iter().collect()
}

impl FinGroup {
    /// The group with the given multiplication table (`table[a][b] = ab`, element `0` the
    /// identity); `None` unless the table is a group.
    pub fn from_table(name: impl Into<String>, table: &[Vec<u32>]) -> Option<Self> {
        let order = table.len() as u32;
        if order == 0 || table.iter().any(|row| row.len() != order as usize) {
            return None;
        }
        let mul: Vec<u32> = table.iter().flatten().copied().collect();
        if mul.iter().any(|c| *c >= order) {
            return None;
        }
        let mut inv = vec![u32::MAX; order as usize];
        for a in 0..order {
            inv[a as usize] =
                (0..order).find(|&b| mul[a as usize * order as usize + b as usize] == 0)?;
        }
        let group = Self {
            name: name.into(),
            order,
            mul,
            inv,
        };
        group.validate().then_some(group)
    }

    /// The permutation group on `degree` points generated by `generators` (each a list of
    /// images). Elements are numbered in lexicographic order of their image lists, so the
    /// identity is element `0` and the numbering does not depend on the generators chosen.
    pub fn from_permutations(
        name: impl Into<String>,
        degree: usize,
        generators: &[Vec<u32>],
    ) -> Self {
        let identity: Vec<u32> = (0..degree as u32).collect();
        let compose = |a: &[u32], b: &[u32]| -> Vec<u32> {
            // (ab)(x) = a(b(x)).
            b.iter().map(|x| a[*x as usize]).collect()
        };
        let mut elements: BTreeSet<Vec<u32>> = BTreeSet::new();
        elements.insert(identity.clone());
        let mut frontier = vec![identity];
        while let Some(x) = frontier.pop() {
            for g in generators {
                assert_eq!(g.len(), degree, "a generator of the wrong degree");
                let y = compose(g, &x);
                if elements.insert(y.clone()) {
                    frontier.push(y);
                }
            }
        }
        let elements: Vec<Vec<u32>> = elements.into_iter().collect();
        let index = |p: &Vec<u32>| elements.binary_search(p).expect("closed under products") as u32;
        let table: Vec<Vec<u32>> = elements
            .iter()
            .map(|a| elements.iter().map(|b| index(&compose(a, b))).collect())
            .collect();
        Self::from_table(name, &table).expect("a set of permutations closed under products")
    }

    /// The symmetric group on `n` points.
    pub fn symmetric(n: u32) -> Self {
        assert!((1..=7).contains(&n), "S_{n} is outside the supported range");
        let mut gens = Vec::new();
        if n >= 2 {
            let mut swap: Vec<u32> = (0..n).collect();
            swap.swap(0, 1);
            gens.push(swap);
            gens.push((0..n).map(|i| (i + 1) % n).collect());
        }
        Self::from_permutations(format!("S_{n}"), n as usize, &gens)
    }

    /// The alternating group on `n` points.
    pub fn alternating(n: u32) -> Self {
        assert!((1..=7).contains(&n), "A_{n} is outside the supported range");
        // 3-cycles (0 1 k) generate A_n.
        let gens: Vec<Vec<u32>> = (2..n)
            .map(|k| {
                let mut p: Vec<u32> = (0..n).collect();
                p[0] = 1;
                p[1] = k;
                p[k as usize] = 0;
                p
            })
            .collect();
        Self::from_permutations(format!("A_{n}"), n as usize, &gens)
    }

    /// The dihedral group of order `2n`, the symmetries of a regular `n`-gon.
    pub fn dihedral(n: u32) -> Self {
        assert!(n >= 1, "the dihedral group of a 0-gon does not exist");
        if n <= 2 {
            // Degenerate polygons: Z₂ and Z₂ × Z₂.
            let z2 = Self::cyclic(2);
            let mut g = if n == 1 {
                z2
            } else {
                Self::direct_product(&z2, &z2)
            };
            g.name = format!("D_{n}");
            return g;
        }
        let rotation: Vec<u32> = (0..n).map(|i| (i + 1) % n).collect();
        let reflection: Vec<u32> = (0..n).map(|i| (n - i) % n).collect();
        Self::from_permutations(format!("D_{n}"), n as usize, &[rotation, reflection])
    }

    /// The quaternion group `Q₈ = {±1, ±i, ±j, ±k}`.
    pub fn quaternion() -> Self {
        // Element 2a + s is (−1)^s · (1, i, j, k)[a].
        let unit = |a: u32, b: u32| -> (u32, u32) {
            match (a, b) {
                (0, x) | (x, 0) => (x, 0),
                (x, y) if x == y => (0, 1),
                (1, 2) => (3, 0),
                (2, 3) => (1, 0),
                (3, 1) => (2, 0),
                (2, 1) => (3, 1),
                (3, 2) => (1, 1),
                (1, 3) => (2, 1),
                _ => unreachable!("units are numbered 0..4"),
            }
        };
        let table: Vec<Vec<u32>> = (0..8u32)
            .map(|x| {
                (0..8u32)
                    .map(|y| {
                        let (c, sign) = unit(x / 2, y / 2);
                        2 * c + ((x + y + sign) & 1)
                    })
                    .collect()
            })
            .collect();
        Self::from_table("Q_8", &table).expect("the quaternion relations define a group")
    }

    /// A group by its usual name: `Z4`, `S3`, `A4`, `D4` (of order 8), `Q8`, and direct
    /// products written with `x` or `×`. Subscripts may be ASCII or Unicode digits
    /// (`S3`, `S_3`, `S₃`); `V4` is the Klein four-group.
    pub fn named(name: &str) -> Option<Self> {
        Self::named_product(&canonical_group_name(name), 1024, Self::named_factor)
    }

    /// Nontrivial cyclic factors in the abelian-double declaration syntax.
    pub fn cyclic_product(name: &str) -> Option<Self> {
        for factor in name.split('×') {
            let digits = factor.trim_start().strip_prefix(['ℤ', 'Z'])?;
            if !digits
                .chars()
                .all(|c| c.is_whitespace() || matches!(c, '₀'..='₉' | '0'..='9' | '_' | '{' | '}'))
            {
                return None;
            }
        }
        let ascii = canonical_group_name(&name.replace(['{', '}'], ""));
        Self::named_product(&ascii, u32::MAX, |factor| {
            Self::named_factor(factor).filter(|group| group.order > 1)
        })
    }

    fn named_product(
        ascii: &str,
        limit: u32,
        factor: impl Fn(&str) -> Option<Self>,
    ) -> Option<Self> {
        let mut factors = ascii.split('x').map(factor);
        let first = factors.next()??;
        factors.try_fold(first, |group, factor| {
            let factor = factor?;
            (group.order.checked_mul(factor.order)? <= limit)
                .then(|| Self::direct_product(&group, &factor))
        })
    }

    fn named_factor(ascii: &str) -> Option<Self> {
        let (letter, digits) = ascii.split_at(ascii.chars().next()?.len_utf8());
        let n: u32 = digits.parse().ok()?;
        match letter {
            "Z" if (1..=64).contains(&n) => Some(Self::cyclic(n)),
            "S" if (1..=4).contains(&n) => Some(Self::symmetric(n)),
            "A" if (1..=5).contains(&n) => Some(Self::alternating(n)),
            "D" if (1..=16).contains(&n) => Some(Self::dihedral(n)),
            "Q" if n == 8 => Some(Self::quaternion()),
            _ => None,
        }
    }

    /// `a^k` for any integer `k`.
    pub fn power(&self, a: u32, k: i64) -> u32 {
        let order = i64::from(self.element_order(a));
        (0..k.rem_euclid(order)).fold(0, |acc, _| self.multiply(acc, a))
    }

    /// `x a x⁻¹`.
    pub fn conjugate(&self, a: u32, x: u32) -> u32 {
        self.multiply(self.multiply(x, a), self.inverse(x))
    }

    pub fn commute(&self, a: u32, b: u32) -> bool {
        self.multiply(a, b) == self.multiply(b, a)
    }

    /// The conjugacy classes, each sorted, ordered by their smallest element (so the class
    /// of the identity comes first).
    pub fn conjugacy_classes(&self) -> Vec<Vec<u32>> {
        let mut seen = vec![false; self.order as usize];
        let mut classes = Vec::new();
        for a in 0..self.order {
            if seen[a as usize] {
                continue;
            }
            let class: BTreeSet<u32> = (0..self.order).map(|x| self.conjugate(a, x)).collect();
            for &b in &class {
                seen[b as usize] = true;
            }
            classes.push(class.into_iter().collect());
        }
        classes
    }

    /// The elements commuting with `a`, sorted.
    pub fn centralizer(&self, a: u32) -> Vec<u32> {
        (0..self.order).filter(|x| self.commute(a, *x)).collect()
    }

    /// Whether `elements` is a sorted list, starting with the identity `0`, closed under
    /// products — the form `subgroup` and the cohomology restrictions take.
    pub fn is_subgroup(&self, elements: &[u32]) -> bool {
        elements.first() == Some(&0)
            && elements.windows(2).all(|x| x[0] < x[1])
            && elements.iter().all(|x| *x < self.order)
            && elements.iter().all(|a| {
                elements
                    .iter()
                    .all(|b| elements.binary_search(&self.multiply(*a, *b)).is_ok())
            })
    }

    /// The subgroup on the sorted element list `elements` as a group of its own; element
    /// `i` of the result is `elements[i]`.
    pub fn subgroup(&self, elements: &[u32]) -> Self {
        assert_eq!(
            elements.first(),
            Some(&0),
            "a subgroup contains the identity"
        );
        let index = |g: u32| {
            elements
                .binary_search(&g)
                .unwrap_or_else(|_| panic!("{elements:?} is not closed under products"))
                as u32
        };
        let table: Vec<Vec<u32>> = elements
            .iter()
            .map(|a| {
                elements
                    .iter()
                    .map(|b| index(self.multiply(*a, *b)))
                    .collect()
            })
            .collect();
        Self::from_table(format!("{} ≥ {elements:?}", self.name), &table)
            .expect("a subset closed under products")
    }

    /// `x H x⁻¹` as a sorted element list.
    pub fn conjugate_subgroup(&self, subgroup: &[u32], x: u32) -> Vec<u32> {
        let mut out: Vec<u32> = subgroup.iter().map(|h| self.conjugate(*h, x)).collect();
        out.sort_unstable();
        out
    }

    /// One subgroup from every conjugacy class of subgroups: the lexicographically least
    /// member of each class, ordered by size and then lexicographically.
    pub fn subgroup_classes(&self) -> Vec<Vec<u32>> {
        let mut reps: Vec<Vec<u32>> = self
            .subgroups()
            .into_iter()
            .filter(|h| (0..self.order).all(|x| self.conjugate_subgroup(h, x) >= *h))
            .collect();
        reps.sort_by(|a, b| (a.len(), a).cmp(&(b.len(), b)));
        reps
    }

    /// The elements `x` with `x H x⁻¹ = H`.
    pub fn normalizer(&self, subgroup: &[u32]) -> Vec<u32> {
        (0..self.order)
            .filter(|x| self.conjugate_subgroup(subgroup, *x) == subgroup)
            .collect()
    }

    /// The right conjugation action a ↦ x⁻¹ax on sorted subgroup indices.
    /// Keep the ambient elements in order so the first witness is the least one.
    pub fn normalizer_action(&self, subgroup: &[u32]) -> Vec<(u32, Vec<usize>)> {
        self.normalizer(subgroup)
            .into_iter()
            .map(|x| {
                let inverse = self.inverse(x);
                let permutation = subgroup
                    .iter()
                    .map(|&a| {
                        subgroup
                            .binary_search(&self.conjugate(a, inverse))
                            .expect("x normalizes H")
                    })
                    .collect();
                (x, permutation)
            })
            .collect()
    }

    pub fn is_normal_subgroup(&self, subgroup: &[u32]) -> bool {
        self.is_subgroup(subgroup) && self.normalizer(subgroup).len() == self.order as usize
    }

    /// Form G/N using the same numbering as [`Self::left_cosets`].
    pub fn quotient(
        &self,
        kernel: &[u32],
        name: impl Into<String>,
    ) -> Result<Quotient, QuotientError> {
        if !self.is_normal_subgroup(kernel) {
            return Err(QuotientError::NotNormal);
        }
        let representatives = self.left_cosets(kernel);
        let mut projection = vec![0; self.order as usize];
        for (i, &x) in representatives.iter().enumerate() {
            for &k in kernel {
                projection[self.multiply(x, k) as usize] = i as u32;
            }
        }
        let table = representatives
            .iter()
            .map(|&x| {
                representatives
                    .iter()
                    .map(|&y| projection[self.multiply(x, y) as usize])
                    .collect()
            })
            .collect::<Vec<_>>();
        let group = Self::from_table(name, &table).ok_or(QuotientError::InvalidTable)?;
        Ok(Quotient {
            group,
            projection,
            representatives,
        })
    }

    /// Representatives `x` of the left cosets `xH`, the least element of each.
    pub fn left_cosets(&self, subgroup: &[u32]) -> Vec<u32> {
        self.double_coset_representatives(&[self.identity()], subgroup)
    }

    /// Representatives `x` of the double cosets `H x K`, the least element of each.
    pub fn double_coset_representatives(&self, h: &[u32], k: &[u32]) -> Vec<u32> {
        let mut seen = vec![false; self.order as usize];
        let mut reps = Vec::new();
        for x in 0..self.order {
            if seen[x as usize] {
                continue;
            }
            reps.push(x);
            for &a in h {
                let ax = self.multiply(a, x);
                for &b in k {
                    seen[self.multiply(ax, b) as usize] = true;
                }
            }
        }
        reps
    }

    /// The number of double cosets `H x K`.
    pub fn double_cosets(&self, h: &[u32], k: &[u32]) -> usize {
        self.double_coset_representatives(h, k).len()
    }
}

/// A term denoting a group element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GroupTerm {
    Var(String),
    One,
    Mul(Box<GroupTerm>, Box<GroupTerm>),
    Inv(Box<GroupTerm>),
}

impl GroupTerm {
    pub fn var(name: &str) -> Self {
        Self::Var(name.to_string())
    }

    pub fn times(self, rhs: Self) -> Self {
        Self::Mul(Box::new(self), Box::new(rhs))
    }

    pub fn inv(self) -> Self {
        Self::Inv(Box::new(self))
    }

    /// The group element a term spells: `1`, a name, an inverse, a product. `name` accepts
    /// or refuses a variable, and `other` is the error for anything that is no element.
    pub fn read<E>(
        term: &Written,
        name: &impl Fn(&str) -> Result<(), E>,
        other: &impl Fn() -> E,
    ) -> Result<Self, E> {
        match term {
            Written::Number(_) if term.integer() == Some(1) => Ok(Self::One),
            Written::Name(variable) => {
                name(variable)?;
                Ok(Self::var(variable))
            }
            Written::Paren(inner) if inner.len() == 1 => Self::read(&inner[0], name, other),
            Written::Scripted { base, scripts } if scripts.iter().all(is_inverse) => {
                let base = Self::read(base, name, other)?;
                Ok(scripts.iter().fold(base, |g, _| g.inv()))
            }
            Written::Product(factors) => Self::read_product(factors, name, other),
            Written::Binary {
                operator: Operator::Dot | Operator::Star,
                lhs,
                rhs,
            } => Ok(Self::read(lhs, name, other)?.times(Self::read(rhs, name, other)?)),
            _ => Err(other()),
        }
    }

    /// The product of a nonempty run of factors.
    pub fn read_product<E>(
        factors: &[Written],
        name: &impl Fn(&str) -> Result<(), E>,
        other: &impl Fn() -> E,
    ) -> Result<Self, E> {
        let (first, rest) = factors.split_first().ok_or_else(other)?;
        rest.iter()
            .try_fold(Self::read(first, name, other)?, |product, factor| {
                Ok(product.times(Self::read(factor, name, other)?))
            })
    }
}

/// Whether a script is the superscript `⁻¹`.
fn is_inverse(script: &Script) -> bool {
    matches!(
        script,
        Script::Sup(entries)
            if matches!(entries.as_slice(), [Written::Negate(one)] if one.integer() == Some(1))
    )
}

impl fmt::Display for GroupTerm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Var(v) => write!(f, "{v}"),
            Self::One => write!(f, "1"),
            Self::Mul(a, b) => {
                let paren = |t: &GroupTerm| matches!(t, GroupTerm::Mul(..));
                if paren(b) {
                    write!(f, "{a} ({b})")
                } else {
                    write!(f, "{a} {b}")
                }
            }
            Self::Inv(a) => match a.as_ref() {
                GroupTerm::Var(_) | GroupTerm::One => write!(f, "{a}⁻¹"),
                _ => write!(f, "({a})⁻¹"),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_products_keep_factor_order_and_reject_oversized_tables() {
        let pair = FinGroup::direct_product(&FinGroup::cyclic(2), &FinGroup::cyclic(2));
        let group = FinGroup::direct_product(&pair, &FinGroup::symmetric(3));
        assert_eq!(FinGroup::named("V₄ × S_3"), Some(group));
        assert!(FinGroup::named("Z64xZ64").is_none());
        assert!(FinGroup::named("Z2xxZ3").is_none());
        assert!(FinGroup::named(&"Z1x".repeat(10_000)).is_none());
    }

    #[test]
    fn the_standard_nonabelian_groups_have_their_known_structure() {
        // (group, order, classes, exponent, subgroups, subgroup classes)
        let cases = [
            (FinGroup::symmetric(3), 6, 3, 6, 6, 4),
            (FinGroup::dihedral(3), 6, 3, 6, 6, 4),
            (FinGroup::dihedral(4), 8, 5, 4, 10, 8),
            (FinGroup::quaternion(), 8, 5, 4, 6, 6),
            (FinGroup::alternating(4), 12, 4, 6, 10, 5),
            (FinGroup::symmetric(4), 24, 5, 12, 30, 11),
            (FinGroup::alternating(5), 60, 5, 30, 59, 9),
        ];
        for (g, order, classes, exponent, subgroups, subgroup_classes) in cases {
            assert!(g.validate(), "{}", g.name);
            assert_eq!(g.order, order, "{}", g.name);
            assert!(!g.is_abelian(), "{}", g.name);
            let cls = g.conjugacy_classes();
            assert_eq!(cls.len(), classes, "{}", g.name);
            assert_eq!(cls[0], vec![0]);
            assert_eq!(cls.iter().map(Vec::len).sum::<usize>(), order as usize);
            assert_eq!(g.exponent(), exponent, "{}", g.name);
            assert_eq!(g.subgroups().len(), subgroups, "{}", g.name);
            assert_eq!(g.subgroup_classes().len(), subgroup_classes, "{}", g.name);
            // Orbit–stabilizer for every class.
            for class in &cls {
                assert_eq!(class.len() * g.centralizer(class[0]).len(), order as usize);
            }
        }
    }

    #[test]
    fn quaternions_and_dihedral_groups_differ_where_they_should() {
        let (q8, d4) = (FinGroup::quaternion(), FinGroup::dihedral(4));
        let involutions = |g: &FinGroup| (1..g.order).filter(|a| g.element_order(*a) == 2).count();
        assert_eq!(involutions(&q8), 1);
        assert_eq!(involutions(&d4), 5);
        // i j = k, j i = −k, i² = −1.
        assert_eq!(q8.multiply(2, 4), 6);
        assert_eq!(q8.multiply(4, 2), 7);
        assert_eq!(q8.multiply(2, 2), 1);
        assert_eq!(q8.power(2, -1), 3);
        assert_eq!(FinGroup::dihedral(2).order, 4);
        assert!(FinGroup::dihedral(1).is_abelian());
    }

    #[test]
    fn quotient_labels_and_right_conjugation_agree_with_the_ambient_group() {
        for g in [FinGroup::symmetric(3), FinGroup::alternating(4)] {
            for h in g.subgroups() {
                let action = g.normalizer_action(&h);
                assert!(action.windows(2).all(|w| w[0].0 < w[1].0));
                for (x, perm) in &action {
                    for (i, &j) in perm.iter().enumerate() {
                        // x · (x⁻¹ a x) = a · x distinguishes the two directions in A₄.
                        assert_eq!(g.multiply(*x, h[j]), g.multiply(h[i], *x));
                    }
                }
                let quotient = g.quotient(&h, "G/H");
                if action.len() != g.order as usize {
                    assert_eq!(quotient.unwrap_err(), QuotientError::NotNormal);
                    continue;
                }
                let q = quotient.unwrap();
                let image = |x: u32| q.projection[x as usize];
                for a in 0..g.order {
                    assert_eq!(image(a) == 0, h.contains(&a));
                    let least = h.iter().map(|&b| g.multiply(a, b)).min().unwrap();
                    assert_eq!(q.representatives[image(a) as usize], least);
                    for b in 0..g.order {
                        assert_eq!(
                            image(g.multiply(a, b)),
                            q.group.multiply(image(a), image(b))
                        );
                    }
                }
            }
            for bad in [&[][..], &[0, 0], &[0, g.order]] {
                assert_eq!(
                    g.quotient(bad, "bad").unwrap_err(),
                    QuotientError::NotNormal
                );
            }
        }
    }

    #[test]
    fn subgroups_cosets_and_double_cosets() {
        let s3 = FinGroup::symmetric(3);
        let classes = s3.subgroup_classes();
        assert_eq!(
            classes.iter().map(Vec::len).collect::<Vec<_>>(),
            [1, 2, 3, 6]
        );
        let (z2, z3) = (&classes[1], &classes[2]);
        assert!(s3.subgroup(z2).is_abelian());
        assert_eq!(s3.subgroup(z3).order, 3);
        assert_eq!(s3.left_cosets(z2).len(), 3);
        assert_eq!(s3.normalizer(z2).len(), 2);
        assert_eq!(s3.normalizer(z3).len(), 6);
        // |Z₂ \ S₃ / Z₂| = 2, |Z₃ \ S₃ / Z₃| = 2, |1 \ S₃ / 1| = 6.
        assert_eq!(s3.double_cosets(z2, z2), 2);
        assert_eq!(s3.double_cosets(z3, z3), 2);
        assert_eq!(s3.double_cosets(&[0], &[0]), 6);
        assert_eq!(s3.double_cosets(z2, z3), 1);
        assert!(FinGroup::from_table("bad", &[vec![0, 1], vec![1, 1]]).is_none());
    }
}
