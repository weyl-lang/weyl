//! Normalized bar cochains and integral Smith reduction, with explicit basis maps.
use super::Cocycle;
use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{One, Signed, ToPrimitive, Zero};
use weyl_group::group::{FinGroup, QuotientError};

type Matrix = Vec<Vec<BigInt>>;

#[derive(Debug, Clone)]
pub struct NCocycle {
    pub degree: usize,
    pub order: u32,
    pub den: u32,
    pub values: Vec<u32>,
}

// A cochain is a function into U(1), so equality is exact equality of phases,
// including when a trivialization needs a larger root-of-unity denominator.
impl PartialEq for NCocycle {
    fn eq(&self, other: &Self) -> bool {
        self.same_phases(other)
            || (self.degree == other.degree
                && self.order == other.order
                && self.den == other.den
                && self.values == other.values)
    }
}
impl Eq for NCocycle {}

pub(crate) fn tuples(order: u32, degree: usize) -> impl Iterator<Item = Vec<u32>> {
    (0..(order as usize).pow(degree as u32)).map(move |mut i| {
        let mut a = vec![0; degree];
        for x in a.iter_mut().rev() {
            *x = (i % order as usize) as u32;
            i /= order as usize;
        }
        a
    })
}
fn index(a: &[u32], base: u32) -> usize {
    a.iter().fold(0, |i, x| i * base as usize + *x as usize)
}
fn faces(g: &FinGroup, a: &[u32]) -> Vec<(Vec<u32>, i32)> {
    let mut out = vec![(a[1..].to_vec(), 1)];
    for i in 0..a.len() - 1 {
        let mut b = a.to_vec();
        b[i] = g.multiply(a[i], a[i + 1]);
        b.remove(i + 1);
        out.push((b, if i % 2 == 0 { -1 } else { 1 }));
    }
    out.push((
        a[..a.len() - 1].to_vec(),
        if a.len().is_multiple_of(2) { 1 } else { -1 },
    ));
    out
}
impl NCocycle {
    pub fn trivial(order: u32, degree: usize) -> Self {
        assert!(order > 0);
        Self {
            degree,
            order,
            den: 1,
            values: vec![0; (order as usize).pow(degree as u32)],
        }
    }
    pub fn value(&self, args: &[u32]) -> u32 {
        assert_eq!(args.len(), self.degree);
        assert!(args.iter().all(|x| *x < self.order));
        self.values[index(args, self.order)]
    }
    /// Check the expected arity, domain and residue table before evaluating it.
    pub fn is_cochain_on(&self, order: usize, degree: usize) -> bool {
        self.order as usize == order
            && self.degree == degree
            && super::valid_cochain(order, degree, self.den, &self.values)
    }
    fn valid(&self, g: &FinGroup) -> bool {
        self.is_cochain_on(g.order as usize, self.degree)
    }
    pub fn is_cocycle(&self, group: &FinGroup) -> bool {
        self.valid(group)
            && tuples(self.order, self.degree).all(|a| !a.contains(&0) || self.value(&a) == 0)
            && self.coboundary(group).values.iter().all(|v| *v == 0)
    }

    /// Pull back an `n`-cocycle `ω` on `dst_group` along a group homomorphism
    /// `φ : src_group → dst_group` (`hom[g] = φ(g)`): `(φ*ω)(g_1, …, g_n) = ω(φ(g_1), …, φ(g_n))`.
    /// Verifies that `hom` is a valid group homomorphism before pulling back.
    pub fn pullback(
        &self,
        src_group: &FinGroup,
        dst_group: &FinGroup,
        hom: &[u32],
    ) -> Result<Self, String> {
        if !self.valid(dst_group) {
            return Err(format!(
                "source cocycle is not a valid {}-cochain on {}",
                self.degree, dst_group.name
            ));
        }
        if hom.len() != src_group.order as usize {
            return Err(format!(
                "homomorphism table length {} does not match |{}| = {}",
                hom.len(),
                src_group.name,
                src_group.order
            ));
        }
        if hom.first().copied() != Some(0) {
            return Err("group homomorphism must map identity 0 to identity 0".into());
        }
        if let Some(&bad) = hom.iter().find(|&&img| img >= dst_group.order) {
            return Err(format!(
                "homomorphism image {bad} is out of range for |{}| = {}",
                dst_group.name, dst_group.order
            ));
        }
        for a in 0..src_group.order {
            for b in 0..src_group.order {
                let lhs = hom[src_group.multiply(a, b) as usize];
                let rhs = dst_group.multiply(hom[a as usize], hom[b as usize]);
                if lhs != rhs {
                    return Err(format!(
                        "map is not a group homomorphism: φ({a}·{b}) = {lhs} != φ({a})·φ({b}) = {rhs}"
                    ));
                }
            }
        }
        const MAX_PULLBACK_ENTRIES: usize = 2_000_000;
        let Some(deg_u32) = u32::try_from(self.degree).ok() else {
            return Err(format!("cochain degree {} overflows u32", self.degree));
        };
        let Some(table_len) = (src_group.order as usize).checked_pow(deg_u32) else {
            return Err(format!(
                "pullback table size |{}|^{} overflows usize",
                src_group.name, self.degree
            ));
        };
        if table_len > MAX_PULLBACK_ENTRIES {
            return Err(format!(
                "pullback table size |{}|^{} = {table_len} exceeds limit {MAX_PULLBACK_ENTRIES}",
                src_group.name, self.degree
            ));
        }
        Ok(self.reindex(hom))
    }

    /// Pullback along a validated table, including the subgroup inclusion.
    fn reindex(&self, images: &[u32]) -> Self {
        let order = images.len() as u32;
        Self {
            degree: self.degree,
            order,
            den: self.den,
            values: tuples(order, self.degree)
                .map(|mut args| {
                    for x in &mut args {
                        *x = images[*x as usize];
                    }
                    self.value(&args)
                })
                .collect(),
        }
    }
    pub fn coboundary(&self, group: &FinGroup) -> Self {
        assert!(self.valid(group), "invalid cochain");
        let values = tuples(self.order, self.degree + 1)
            .map(|a| {
                faces(group, &a).iter().fold(0i64, |v, (b, s)| {
                    (v + i64::from(*s) * i64::from(self.value(b))).rem_euclid(i64::from(self.den))
                }) as u32
            })
            .collect();
        Self {
            degree: self.degree + 1,
            order: self.order,
            den: self.den,
            values,
        }
    }
    pub fn restrict(&self, subgroup: &[u32]) -> Self {
        assert!(
            subgroup.first() == Some(&0)
                && subgroup.windows(2).all(|x| x[0] < x[1])
                && subgroup.iter().all(|x| *x < self.order),
            "restriction needs a sorted element list starting with the identity"
        );
        self.reindex(subgroup)
    }
    pub fn slant(&self, group: &FinGroup, g: u32, centralizer: &[u32]) -> Cocycle {
        assert_eq!(self.degree, 3);
        assert!(self.is_cocycle(group));
        assert_eq!(centralizer, group.centralizer(g));
        let result = Cocycle {
            order: centralizer.len() as u32,
            den: self.den,
            values: centralizer
                .iter()
                .flat_map(|&a| {
                    centralizer.iter().map(move |&b| {
                        (i64::from(self.value(&[g, a, b])) + i64::from(self.value(&[a, b, g]))
                            - i64::from(self.value(&[a, g, b])))
                        .rem_euclid(i64::from(self.den)) as u32
                    })
                })
                .collect(),
        };
        assert!(result.is_cocycle(&group.subgroup(centralizer)));
        result
    }
    /// Equality of phases, independent of the chosen root-of-unity denominator.
    pub fn same_phases(&self, other: &Self) -> bool {
        self.order == other.order
            && self.degree == other.degree
            && self.den > 0
            && other.den > 0
            && self.values.len() == other.values.len()
            && self.values.iter().zip(&other.values).all(|(a, b)| {
                u64::from(*a) * u64::from(other.den) == u64::from(*b) * u64::from(self.den)
            })
    }
}

fn bar(g: &FinGroup, degree: usize) -> Matrix {
    let m = g.order - 1;
    let cols = (m as usize).pow(degree as u32);
    tuples(m, degree + 1)
        .map(|a| {
            let a: Vec<_> = a.iter().map(|x| x + 1).collect();
            let mut row = vec![BigInt::zero(); cols];
            for (b, s) in faces(g, &a) {
                if !b.contains(&0) {
                    let b: Vec<_> = b.iter().map(|x| x - 1).collect();
                    row[index(&b, m)] += s;
                }
            }
            row
        })
        .collect()
}
fn identity(n: usize) -> Matrix {
    (0..n)
        .map(|i| (0..n).map(|j| BigInt::from(i == j)).collect())
        .collect()
}
struct Smith {
    d: Vec<BigInt>,
    v: Matrix,
    inverse: Matrix,
    rhs: Vec<BigInt>,
}
/// U A V = D. The optional right-hand side is transformed by U without storing U.
fn smith(mut a: Matrix, cols: usize, mut rhs: Vec<BigInt>) -> Smith {
    let mut v = identity(cols);
    let mut inverse = v.clone();
    let mut diagonal = Vec::new();
    for t in 0..a.len().min(cols) {
        let mut best: Option<(usize, usize)> = None;
        'search: for r in t..a.len() {
            for c in t..cols {
                let entry = &a[r][c];
                if entry.is_zero() {
                    continue;
                }
                let mag = entry.magnitude();
                if mag.is_one() {
                    best = Some((r, c));
                    break 'search;
                }
                if best.is_none_or(|(br, bc)| mag < a[br][bc].magnitude()) {
                    best = Some((r, c));
                }
            }
        }
        let Some((mut pr, mut pc)) = best else { break };
        loop {
            if pr != t {
                a.swap(t, pr);
                if !rhs.is_empty() {
                    rhs.swap(t, pr);
                }
            }
            if pc != t {
                for row in &mut a[t..] {
                    row.swap(t, pc);
                }
                for row in &mut v {
                    row.swap(t, pc);
                }
                inverse.swap(t, pc);
            }
            let pivot = a[t][t].clone();
            {
                let (top, rest) = a.split_at_mut(t + 1);
                let source = &top[t];
                for (offset, row) in rest.iter_mut().enumerate() {
                    if row[t].is_zero() {
                        continue;
                    }
                    let q = &row[t] / &pivot;
                    if !q.is_zero() {
                        for c in t..cols {
                            if !source[c].is_zero() {
                                row[c] -= &q * &source[c];
                            }
                        }
                        if !rhs.is_empty() && !rhs[t].is_zero() {
                            let x = &q * &rhs[t];
                            rhs[t + 1 + offset] -= x;
                        }
                    }
                }
            }
            for c in t + 1..cols {
                if a[t][c].is_zero() {
                    continue;
                }
                let q = &a[t][c] / &pivot;
                if q.is_zero() {
                    continue;
                }
                for row in &mut a[t..] {
                    if !row[t].is_zero() {
                        let x = &q * &row[t];
                        row[c] -= x;
                    }
                }
                for row in &mut v {
                    if !row[t].is_zero() {
                        let x = &q * &row[t];
                        row[c] -= x;
                    }
                }
                let (inv_lo, inv_hi) = inverse.split_at_mut(c);
                for (x, s) in inv_lo[t].iter_mut().zip(&inv_hi[0]) {
                    if !s.is_zero() {
                        *x += &q * s;
                    }
                }
            }
            if let Some(r) = (t + 1..a.len()).find(|&r| !a[r][t].is_zero()) {
                pr = r;
                pc = t;
                continue;
            }
            if let Some(c) = (t + 1..cols).find(|&c| !a[t][c].is_zero()) {
                pr = t;
                pc = c;
                continue;
            }
            // Make the pivot divide the entire remaining block (Smith, not just diagonal form).
            if !pivot.magnitude().is_one()
                && let Some((r, _)) = (t + 1..a.len())
                    .flat_map(|r| (t + 1..cols).map(move |c| (r, c)))
                    .find(|&(r, c)| !a[r][c].is_zero() && !(&a[r][c] % &pivot).is_zero())
            {
                let (lo, hi) = a.split_at_mut(r);
                for (x, s) in lo[t][t..cols].iter_mut().zip(&hi[0][t..cols]) {
                    if !s.is_zero() {
                        *x += s;
                    }
                }
                if !rhs.is_empty() && !rhs[r].is_zero() {
                    let x = rhs[r].clone();
                    rhs[t] += x;
                }
                pr = t;
                pc = t;
                continue;
            }
            break;
        }
        if a[t][t].is_negative() {
            for x in &mut a[t][t..cols] {
                if !x.is_zero() {
                    *x = -x.clone();
                }
            }
            if !rhs.is_empty() {
                rhs[t] = -rhs[t].clone();
            }
        }
        diagonal.push(a[t][t].clone());
    }
    Smith {
        d: diagonal,
        v,
        inverse,
        rhs,
    }
}

/// Find independent cyclic factors from the multiplication table, including relabelings.
fn abelian_coordinates(g: &FinGroup) -> Option<(Vec<u32>, Vec<Vec<u32>>)> {
    fn extend(
        g: &FinGroup,
        orders: Vec<u32>,
        elements: Vec<(u32, Vec<u32>)>,
    ) -> Option<(Vec<u32>, Vec<Vec<u32>>)> {
        if elements.len() == g.order as usize {
            let mut coords = vec![vec![]; g.order as usize];
            for (e, c) in elements {
                coords[e as usize] = c;
            }
            return Some((orders, coords));
        }
        let mut candidates: Vec<_> = (1..g.order).collect();
        candidates.sort_by_key(|a| std::cmp::Reverse(g.element_order(*a)));
        for a in candidates {
            let m = g.element_order(a);
            if elements.len() * m as usize > g.order as usize {
                continue;
            }
            let mut next = Vec::new();
            let mut seen = std::collections::BTreeSet::new();
            for (e, c) in &elements {
                for i in 0..m {
                    let v = g.multiply(*e, g.power(a, i64::from(i)));
                    let mut cs = c.clone();
                    cs.push(i);
                    seen.insert(v);
                    next.push((v, cs));
                }
            }
            if seen.len() != next.len() {
                continue;
            }
            let mut os = orders.clone();
            os.push(m);
            if let Some(result) = extend(g, os, next) {
                return Some(result);
            }
        }
        None
    }
    extend(g, vec![], vec![(0, vec![])])
}

#[derive(Debug, Clone)]
pub struct GroupCohomology {
    group: FinGroup,
    degree: usize,
    invariants: Vec<u32>,
    columns: Matrix,
    rows: Matrix,
    cyclic: Option<Vec<u32>>,
    explicit: Option<Vec<NCocycle>>,
    /// For explicit generators: the Smith basis and the generators' classes in it.
    classifier: std::sync::OnceLock<Result<Box<Classifier>, String>>,
}
#[derive(Debug, Clone)]
struct Classifier {
    bar: GroupCohomology,
    images: Vec<Vec<u32>>,
}
impl GroupCohomology {
    pub fn compute(group: &FinGroup, degree: usize) -> Result<Self, String> {
        if degree == 0 {
            return Err("H⁰(G,U(1)) is U(1), not a finite group".into());
        }
        let power = u32::try_from(degree).map_err(|_| "degree exceeds address space")?;
        if (group.order as usize)
            .checked_pow(power)
            .is_none_or(|n| n > 2_000_000)
        {
            return Err("cochain table exceeds two million entries".into());
        }
        if !group.validate() {
            return Err("invalid group".into());
        }
        if let Some(generator) = (0..group.order).find(|a| group.element_order(*a) == group.order) {
            let mut coords = vec![0; group.order as usize];
            for i in 0..group.order {
                coords[group.power(generator, i64::from(i)) as usize] = i;
            }
            let mut out = Self {
                group: group.clone(),
                degree,
                invariants: vec![],
                columns: vec![],
                rows: vec![],
                cyclic: Some(coords.clone()),
                explicit: Some(vec![]),
                classifier: Default::default(),
            };
            if degree % 2 == 1 && group.order > 1 {
                let m = group.order;
                let values = tuples(m, degree)
                    .map(|a| {
                        a[1..]
                            .chunks(2)
                            .fold(u64::from(coords[a[0] as usize]), |v, p| {
                                v * u64::from((coords[p[0] as usize] + coords[p[1] as usize]) / m)
                                    % u64::from(m)
                            }) as u32
                    })
                    .collect();
                out.invariants.push(m);
                out.explicit.as_mut().unwrap().push(NCocycle {
                    degree,
                    order: m,
                    den: m,
                    values,
                });
                let generator = out.generator(0)?;
                if !generator.is_cocycle(group) || out.class_of(&generator)? != [1] {
                    return Err("cyclic representative is not a generator of order |G|".into());
                }
            }
            return Ok(out);
        }
        if degree == 3 && group.is_abelian() {
            let (orders, coords) =
                abelian_coordinates(group).ok_or("failed to decompose abelian group")?;
            let mut inv = Vec::new();
            let mut generators = Vec::new();
            let mut add = |d: u32, den: u32, f: &dyn Fn(&[Vec<u32>]) -> u32| {
                if d > 1 {
                    inv.push(d);
                    generators.push(NCocycle {
                        degree: 3,
                        order: group.order,
                        den,
                        values: tuples(group.order, 3)
                            .map(|a| {
                                f(&a.iter()
                                    .map(|x| coords[*x as usize].clone())
                                    .collect::<Vec<_>>())
                                    % den
                            })
                            .collect(),
                    });
                }
            };
            for i in 0..orders.len() {
                let m = orders[i];
                add(m, m, &|a| a[0][i] * ((a[1][i] + a[2][i]) / m));
                for j in i + 1..orders.len() {
                    let n = orders[j];
                    add(m.gcd(&n), n, &|a| a[0][j] * ((a[1][i] + a[2][i]) / m));
                    for (k, &p) in orders.iter().enumerate().skip(j + 1) {
                        let d = m.gcd(&n).gcd(&p);
                        add(d, d, &|a| {
                            ((u64::from(a[0][i]) * u64::from(a[1][j]) * u64::from(a[2][k]))
                                % u64::from(d)) as u32
                        });
                    }
                }
            }
            let mut factors: Vec<_> = inv.into_iter().zip(generators).collect();
            factors.sort_by_key(|(d, _)| *d);
            let (inv, generators): (Vec<_>, Vec<_>) = factors.into_iter().unzip();
            if generators.iter().any(|w| !w.is_cocycle(group)) {
                return Err("abelian representative failed cocycle identity".into());
            }
            return Ok(Self {
                group: group.clone(),
                degree,
                invariants: inv,
                columns: vec![],
                rows: vec![],
                cyclic: None,
                explicit: Some(generators),
                classifier: Default::default(),
            });
        }
        Self::compute_bar(group, degree)
    }
    fn compute_bar(group: &FinGroup, degree: usize) -> Result<Self, String> {
        let power = u32::try_from(degree).map_err(|_| "degree exceeds address space")?;
        let cols = (group.order as usize - 1)
            .checked_pow(power)
            .ok_or("bar resolution exceeds address space")?;
        let rows = cols
            .checked_mul(group.order as usize - 1)
            .ok_or("bar resolution exceeds address space")?;
        if cols.checked_mul(rows).is_none_or(|x| x > 20_000_000) {
            return Err("bar resolution exceeds the 20 million entry budget".into());
        }
        let s = smith(bar(group, degree), cols, vec![]);
        let mut out = Self {
            group: group.clone(),
            degree,
            invariants: vec![],
            columns: vec![],
            rows: vec![],
            cyclic: None,
            explicit: None,
            classifier: Default::default(),
        };
        for (i, d) in s.d.iter().enumerate() {
            if d > &BigInt::one() {
                out.invariants
                    .push(d.to_u32().ok_or("cohomology invariant exceeds u32")?);
                out.columns.push(s.v.iter().map(|r| r[i].clone()).collect());
                out.rows.push(s.inverse[i].clone());
            }
        }
        for i in 0..out.invariants.len() {
            let w = out.generator(i)?;
            if !w.is_cocycle(group) {
                return Err("Smith representative failed cocycle identity".into());
            }
        }
        Ok(out)
    }
    pub fn group(&self) -> &FinGroup {
        &self.group
    }

    /// An integral normalized bar cycle pairing nontrivially with a nonzero class.
    /// For cyclic groups use the periodic resolution's odd-degree cycle. In Smith
    /// coordinates each torsion row of V⁻¹ is a cycle: a nonzero multiple is a
    /// boundary (a row of U D_bar), and integral chains are torsion free.
    pub fn separating_cycle(&self, w: &NCocycle) -> Result<Vec<(Vec<u32>, BigInt)>, String> {
        let class = self.class_of(w)?;
        let Some(i) = class.iter().position(|&x| x != 0) else {
            return Ok(vec![]);
        };
        if let Some(coords) = &self.cyclic {
            return Ok(self
                .cyclic_cycle(coords)?
                .map(|word| (word, BigInt::one()))
                .collect());
        }
        if let Some(classifier) = self.classifier.get() {
            // Explicit abelian generators were classified in this Smith basis.
            return classifier
                .as_ref()
                .map_err(Clone::clone)?
                .bar
                .separating_cycle(w);
        }
        Ok(tuples(self.group.order - 1, self.degree)
            .zip(&self.rows[i])
            .filter(|(_, n)| !n.is_zero())
            .map(|(word, n)| (word.into_iter().map(|x| x + 1).collect(), n.clone()))
            .collect())
    }

    fn cyclic_cycle(&self, coords: &[u32]) -> Result<impl Iterator<Item = Vec<u32>>, String> {
        let generator = coords
            .iter()
            .position(|&x| x == 1)
            .ok_or("missing cyclic generator")? as u32;
        Ok(tuples(self.group.order, (self.degree - 1) / 2)
            .filter(|bs| !bs.contains(&0))
            .map(move |bs| {
                let mut args = vec![generator];
                for b in bs {
                    args.extend([b, generator]);
                }
                args
            }))
    }

    pub fn invariants(&self) -> &[u32] {
        &self.invariants
    }
    pub fn size(&self) -> u64 {
        self.invariants.iter().fold(1u64, |a, d| {
            a.checked_mul(u64::from(*d))
                .expect("cohomology order exceeds u64")
        })
    }
    /// Zero-based index of a cyclic factor.
    pub fn generator(&self, k: usize) -> Result<NCocycle, String> {
        if k >= self.invariants.len() {
            return Err("generator index out of range".into());
        }
        let mut class = vec![0; self.invariants.len()];
        class[k] = 1;
        Ok(self.cocycle(&class))
    }
    pub fn cocycle(&self, class: &[u32]) -> NCocycle {
        assert_eq!(class.len(), self.invariants.len());
        if let Some(gens) = &self.explicit {
            let den = gens.iter().fold(1u32, |a, g| a.lcm(&g.den));
            let values = (0..(self.group.order as usize).pow(self.degree as u32))
                .map(|at| {
                    gens.iter().zip(class).fold(0u64, |v, (g, k)| {
                        (v + u64::from(*k) * u64::from(g.values[at]) * u64::from(den / g.den))
                            % u64::from(den)
                    }) as u32
                })
                .collect();
            return NCocycle {
                degree: self.degree,
                order: self.group.order,
                den,
                values,
            };
        }
        let den = self.invariants.iter().fold(1u32, |a, d| a.lcm(d));
        let values = tuples(self.group.order, self.degree)
            .map(|a| {
                if a.contains(&0) {
                    return 0;
                }
                let b: Vec<_> = a.iter().map(|x| x - 1).collect();
                let at = index(&b, self.group.order - 1);
                class
                    .iter()
                    .enumerate()
                    .fold(BigInt::zero(), |s, (i, k)| {
                        s + BigInt::from(*k) * &self.columns[i][at] * (den / self.invariants[i])
                    })
                    .mod_floor(&BigInt::from(den))
                    .to_u32()
                    .unwrap()
            })
            .collect();
        NCocycle {
            degree: self.degree,
            order: self.group.order,
            den,
            values,
        }
    }
    /// Coordinates of the class of `w` in the cyclic factors. `Err` when `w` is not a
    /// normalized cocycle of this degree on this group, or when the Smith classifier
    /// needed for explicit (Künneth) generators exceeds the bar-resolution budget.
    pub fn class_of(&self, w: &NCocycle) -> Result<Vec<u32>, String> {
        if w.degree != self.degree || !w.is_cocycle(&self.group) {
            return Err(format!(
                "not a normalized {}-cocycle on {}",
                self.degree, self.group.name
            ));
        }
        let inexact = || "class coordinate is not integral".to_string();
        if let Some(coords) = &self.cyclic {
            if self.invariants.is_empty() {
                return Ok(vec![]);
            }
            let total = self
                .cyclic_cycle(coords)?
                .fold(BigInt::zero(), |sum, args| sum + w.value(&args))
                * self.group.order;
            let (q, r) = total.div_rem(&BigInt::from(w.den));
            return if r.is_zero() {
                Ok(vec![
                    q.mod_floor(&BigInt::from(self.group.order))
                        .to_u32()
                        .unwrap(),
                ])
            } else {
                Err(inexact())
            };
        }
        if let Some(gens) = &self.explicit {
            // Classify in a Smith basis, then solve the finite change of generators over Z.
            let Classifier { bar, images } = &**self
                .classifier
                .get_or_init(|| {
                    let bar = Self::compute_bar(&self.group, self.degree)
                        .map_err(|e| format!("cannot classify on {}: {e}", self.group.name))?;
                    let images = gens
                        .iter()
                        .map(|g| bar.class_of(g))
                        .collect::<Result<Vec<_>, _>>()?;
                    Self::check_explicit_basis(&bar, &images, &self.invariants)?;
                    Ok(Box::new(Classifier { bar, images }))
                })
                .as_ref()
                .map_err(Clone::clone)?;
            let target = bar.class_of(w)?;
            let k = gens.len();
            let r = target.len();
            let matrix = (0..r)
                .map(|i| {
                    (0..k + r)
                        .map(|j| {
                            if j < k {
                                BigInt::from(images[j][i])
                            } else if j - k == i {
                                -BigInt::from(bar.invariants[i])
                            } else {
                                BigInt::zero()
                            }
                        })
                        .collect()
                })
                .collect();
            let s = smith(
                matrix,
                k + r,
                target.into_iter().map(BigInt::from).collect(),
            );
            let y: Vec<_> = s
                .rhs
                .iter()
                .zip(&s.d)
                .map(|(v, d)| {
                    let (q, r) = v.div_rem(d);
                    r.is_zero().then_some(q).ok_or_else(inexact)
                })
                .collect::<Result<_, _>>()?;
            return Ok((0..k)
                .map(|i| {
                    s.v[i]
                        .iter()
                        .zip(&y)
                        .fold(BigInt::zero(), |a, (v, y)| a + v * y)
                        .mod_floor(&BigInt::from(self.invariants[i]))
                        .to_u32()
                        .unwrap()
                })
                .collect());
        }
        let entries: Vec<_> = tuples(self.group.order - 1, self.degree)
            .map(|a| w.value(&a.iter().map(|x| x + 1).collect::<Vec<_>>()))
            .collect();
        self.rows
            .iter()
            .zip(&self.invariants)
            .map(|(row, d)| {
                let s = row
                    .iter()
                    .zip(&entries)
                    .fold(BigInt::zero(), |a, (r, x)| a + r * BigInt::from(*x))
                    * BigInt::from(*d);
                let (q, r) = s.div_rem(&BigInt::from(w.den));
                r.is_zero()
                    .then(|| q.mod_floor(&BigInt::from(*d)).to_u32().unwrap())
                    .ok_or_else(inexact)
            })
            .collect()
    }
    /// Whether the explicit generators, of claimed orders `invariants`, form a basis of the
    /// group computed by `bar`: each image is killed by its claimed order, the images
    /// generate, and the orders match, so `⊕ Z_{dᵢ} → Hⁿ` is an isomorphism and every
    /// generator is nontrivial of exactly its claimed order.
    fn check_explicit_basis(
        bar: &GroupCohomology,
        images: &[Vec<u32>],
        invariants: &[u32],
    ) -> Result<(), String> {
        let size = |inv: &[u32]| inv.iter().fold(BigInt::one(), |a, d| a * BigInt::from(*d));
        if size(invariants) != size(&bar.invariants) {
            return Err(format!(
                "explicit generators claim invariants {invariants:?}, the bar resolution gives {:?}",
                bar.invariants
            ));
        }
        for (image, d) in images.iter().zip(invariants) {
            if image
                .iter()
                .zip(&bar.invariants)
                .any(|(x, e)| (u64::from(*x) * u64::from(*d)) % u64::from(*e) != 0)
            {
                return Err(format!(
                    "an explicit generator does not have order dividing {d}"
                ));
            }
        }
        let r = bar.invariants.len();
        if r == 0 {
            return Ok(());
        }
        let k = images.len();
        let matrix = (0..r)
            .map(|i| {
                (0..k + r)
                    .map(|j| {
                        if j < k {
                            BigInt::from(images[j][i])
                        } else if j - k == i {
                            BigInt::from(bar.invariants[i])
                        } else {
                            BigInt::zero()
                        }
                    })
                    .collect()
            })
            .collect();
        let s = smith(matrix, k + r, vec![]);
        if s.d.len() != r || s.d.iter().any(|d| !d.magnitude().is_one()) {
            return Err("explicit generators do not generate the cohomology group".into());
        }
        Ok(())
    }
    pub fn equivalence_witness(
        &self,
        a: &NCocycle,
        b: &NCocycle,
    ) -> Result<Option<NCocycle>, String> {
        if !self.are_cohomologous(a, b)? {
            return Ok(None);
        }
        let den = u64::from(a.den).lcm(&u64::from(b.den));
        let values = a.values.iter().zip(&b.values).map(|(&x, &y)| {
            ((u64::from(x) * (den / u64::from(a.den)) + den
                - u64::from(y) * (den / u64::from(b.den)))
                % den) as u32
        });
        let den = u32::try_from(den).map_err(|_| "phase denominator exceeds u32")?;
        primitive(
            &self.group,
            &NCocycle {
                order: a.order,
                degree: a.degree,
                den,
                values: values.collect(),
            },
        )
    }

    pub fn are_cohomologous(&self, a: &NCocycle, b: &NCocycle) -> Result<bool, String> {
        Ok(self.class_of(a)? == self.class_of(b)?)
    }
}

pub fn trivializes_on_subgroup(
    omega: &NCocycle,
    group: &FinGroup,
    subgroup: &[u32],
) -> Result<Option<NCocycle>, String> {
    if omega.degree != 3 || !omega.is_cocycle(group) {
        return Err("expected a normalized 3-cocycle".into());
    }
    if !group.is_subgroup(subgroup) {
        return Err("expected a sorted subgroup containing identity 0".into());
    }
    let g = group.subgroup(subgroup);
    primitive(&g, &omega.restrict(subgroup))
}

fn primitive(g: &FinGroup, w: &NCocycle) -> Result<Option<NCocycle>, String> {
    let degree = w
        .degree
        .checked_sub(1)
        .ok_or("degree zero has no primitive")?;
    if w.values.iter().all(|&v| v == 0) {
        return Ok(Some(NCocycle::trivial(g.order, degree)));
    }
    let m = g.order as usize - 1;
    let cols = m
        .checked_pow(degree as u32)
        .ok_or("bar resolution exceeds address space")?;
    let rows = cols
        .checked_mul(m)
        .ok_or("bar resolution exceeds address space")?;
    if cols.checked_mul(rows).is_none_or(|x| x > 20_000_000) {
        return Err("bar resolution exceeds the 20 million entry budget".into());
    }
    let rhs = tuples(g.order - 1, w.degree)
        .map(|a| BigInt::from(w.value(&a.iter().map(|x| x + 1).collect::<Vec<_>>())))
        .collect();
    let s = smith(bar(g, degree), cols, rhs);
    if s.rhs
        .iter()
        .skip(s.d.len())
        .any(|r| !r.mod_floor(&BigInt::from(w.den)).is_zero())
    {
        return Ok(None);
    }
    let den =
        s.d.iter()
            .fold(BigInt::from(w.den), |a, d| a.lcm(&(d * w.den)));
    let den_u32 = den.to_u32().ok_or("witness denominator exceeds u32")?;
    let coords: Vec<_> =
        s.d.iter()
            .zip(&s.rhs)
            .map(|(d, r)| r * (&den / (d * w.den)))
            .collect();
    let mut psi = NCocycle::trivial(g.order, degree);
    psi.den = den_u32;
    for a in tuples(g.order - 1, degree) {
        let i = index(&a, g.order - 1);
        let full: Vec<_> = a.iter().map(|x| x + 1).collect();
        psi.values[index(&full, g.order)] = s.v[i]
            .iter()
            .zip(&coords)
            .fold(BigInt::zero(), |t, (v, x)| t + v * x)
            .mod_floor(&den)
            .to_u32()
            .unwrap();
    }
    // Reduce the representation when possible, keeping the input denominator for exact equality.
    if den_u32.is_multiple_of(w.den) {
        let scale = den_u32 / w.den;
        if psi.values.iter().all(|v| v % scale == 0) {
            psi.den = w.den;
            for v in &mut psi.values {
                *v /= scale;
            }
        }
    }
    if !psi.coboundary(g).same_phases(w) {
        return Err("boundary witness failed coboundary identity".into());
    }
    Ok(Some(psi))
}

/// Descend the associator of Vec_H along H → H/F with tensorator J.
/// In this convention the pullback of the quotient associator is ω / dJ.
pub fn descend_associator(
    h: &FinGroup,
    kernel: &[u32],
    omega: &NCocycle,
    tensorator: &NCocycle,
) -> Result<(FinGroup, NCocycle), String> {
    let quotient = h
        .quotient(kernel, format!("{}/F", h.name))
        .map_err(|e| match e {
            QuotientError::NotNormal => "the kernel of condensation must be a normal subgroup",
            QuotientError::InvalidTable => "invalid quotient group",
        })?;
    if omega.degree != 3
        || !omega.is_cocycle(h)
        || tensorator.degree != 2
        || !tensorator.valid(h)
        || (0..h.order).any(|x| tensorator.value(&[x, 0]) != 0 || tensorator.value(&[0, x]) != 0)
    {
        return Err("expected a normalized associator and a normalized tensorator on H".into());
    }
    let q = quotient.group;
    let reps = quotient.representatives;
    let quotient_map = quotient.projection;
    let delta = tensorator.coboundary(h);
    let den = (omega.den / omega.den.gcd(&delta.den))
        .checked_mul(delta.den)
        .ok_or("associator denominator overflow")?;
    let phase = |args: &[u32]| {
        let a = i64::from(omega.value(args)) * i64::from(den / omega.den);
        let b = i64::from(delta.value(args)) * i64::from(den / delta.den);
        (a - b).rem_euclid(i64::from(den)) as u32
    };
    let values = tuples(q.order, 3)
        .map(|t| {
            phase(&[
                reps[t[0] as usize],
                reps[t[1] as usize],
                reps[t[2] as usize],
            ])
        })
        .collect();
    let descended = NCocycle {
        degree: 3,
        order: q.order,
        den,
        values,
    };
    if !tuples(h.order, 3).all(|t| {
        phase(&t)
            == descended.value(&[
                quotient_map[t[0] as usize],
                quotient_map[t[1] as usize],
                quotient_map[t[2] as usize],
            ])
    }) {
        return Err("ω/dJ does not descend to H/F; the proposed tensorator fails coherence".into());
    }
    Ok((q, descended))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inflated_associator_descends_with_the_same_coset_numbering() {
        let g = FinGroup::symmetric(3);
        let kernel = (0..g.order)
            .filter(|&x| g.power(x, 3) == 0)
            .collect::<Vec<_>>();
        let q = g.quotient(&kernel, "Z₂").unwrap();
        let twist = NCocycle {
            degree: 3,
            order: 2,
            den: 2,
            values: vec![0, 0, 0, 0, 0, 0, 0, 1],
        };
        let inflated = twist.pullback(&g, &q.group, &q.projection).unwrap();
        assert_eq!(
            inflated.restrict(&kernel),
            inflated
                .pullback(&g.subgroup(&kernel), &g, &kernel)
                .unwrap()
        );
        let tensorator = NCocycle::trivial(g.order, 2);
        let (quotient, descended) =
            descend_associator(&g, &kernel, &inflated, &tensorator).unwrap();
        assert_eq!(quotient.mul, q.group.mul);
        assert_eq!(descended, twist);
        let transposition = (1..g.order).find(|&x| g.element_order(x) == 2).unwrap();
        assert_eq!(
            descend_associator(&g, &[0, transposition], &inflated, &tensorator).unwrap_err(),
            "the kernel of condensation must be a normal subgroup"
        );
    }

    #[test]
    fn trivialization_can_require_more_roots_of_unity() {
        let g = FinGroup::direct_product(&FinGroup::cyclic(2), &FinGroup::cyclic(2));
        let beta = crate::cohomology::SecondCohomology::compute(&g)
            .unwrap()
            .cocycle(&[1]);
        let psi = NCocycle {
            degree: 2,
            order: g.order,
            den: 4,
            values: beta.values,
        };
        let mut w = psi.coboundary(&g);
        assert!(w.values.iter().all(|x| x % 2 == 0));
        w.den /= 2;
        for x in &mut w.values {
            *x /= 2;
        }
        let witness = trivializes_on_subgroup(&w, &g, &[0, 1, 2, 3])
            .unwrap()
            .unwrap();
        assert_eq!(witness.coboundary(&g), w);
        assert_eq!(
            GroupCohomology::compute(&g, 3).unwrap().class_of(&w),
            Ok(vec![0; 3])
        );
    }

    #[test]
    fn cyclic_periodicity_and_abelian_kunneth_generators() {
        for degree in 1..=6 {
            let g = FinGroup::cyclic(3);
            let h = GroupCohomology::compute(&g, degree).unwrap();
            assert_eq!(h.size(), if degree % 2 == 1 { 3 } else { 1 });
            if degree % 2 == 1 {
                let w = h.generator(0).unwrap();
                assert!(w.is_cocycle(&g));
                assert_eq!(h.class_of(&w), Ok(vec![1]));
            }
        }
        let z2 = FinGroup::cyclic(2);
        for g in [
            FinGroup::direct_product(&FinGroup::cyclic(4), &z2),
            FinGroup::direct_product(&FinGroup::direct_product(&z2, &z2), &z2),
        ] {
            let h = GroupCohomology::compute(&g, 3).unwrap();
            assert_eq!(h.size(), if g.exponent() == 4 { 16 } else { 128 });
            for k in 0..h.size() {
                let mut remainder = k;
                let class: Vec<_> = h
                    .invariants()
                    .iter()
                    .map(|d| {
                        let c = (remainder % u64::from(*d)) as u32;
                        remainder /= u64::from(*d);
                        c
                    })
                    .collect();
                let w = h.cocycle(&class);
                assert!(w.is_cocycle(&g));
                assert_eq!(h.class_of(&w), Ok(class));
            }
        }
        let bar = GroupCohomology::compute_bar(&FinGroup::cyclic(4), 3).unwrap();
        assert!(GroupCohomology::check_explicit_basis(&bar, &[vec![1]], &[4]).is_ok());
        assert!(GroupCohomology::check_explicit_basis(&bar, &[vec![3]], &[4]).is_ok());
        assert!(GroupCohomology::check_explicit_basis(&bar, &[vec![2]], &[4]).is_err());
        assert!(GroupCohomology::check_explicit_basis(&bar, &[vec![1]], &[2]).is_err());
        assert!(GroupCohomology::check_explicit_basis(&bar, &[vec![1], vec![0]], &[2, 2]).is_err());
        let g = FinGroup::dihedral(4);
        let h = GroupCohomology::compute(&g, 3).unwrap();
        assert_eq!(h.invariants(), [2, 2, 4]);
        for i in 0..3 {
            let mut class = vec![0; 3];
            class[i] = 1;
            assert_eq!(h.class_of(&h.generator(i).unwrap()), Ok(class));
        }
    }

    #[test]
    fn higher_groups_and_representatives() {
        let z2 = FinGroup::cyclic(2);
        let v4 = FinGroup::direct_product(&z2, &z2);
        for (g, n, expected) in [
            (z2.clone(), 3, vec![2]),
            (FinGroup::cyclic(3), 3, vec![3]),
            (v4.clone(), 3, vec![2, 2, 2]),
            (FinGroup::symmetric(3), 3, vec![6]),
            (z2, 4, vec![]),
            (v4, 4, vec![2, 2]),
        ] {
            let h = GroupCohomology::compute(&g, n).unwrap();
            assert_eq!(h.invariants(), expected, "{} H{n}", g.name);
            for k in 0..h.invariants.len() {
                let w = h.generator(k).unwrap();
                assert!(w.is_cocycle(&g));
                let mut c = vec![0; expected.len()];
                c[k] = 1;
                assert_eq!(h.class_of(&w), Ok(c));
            }
            let mut cochain = NCocycle::trivial(g.order, n - 1);
            cochain.den = 5;
            for a in tuples(g.order, n - 1) {
                if !a.contains(&0) {
                    cochain.values[index(&a, g.order)] = (index(&a, g.order) % 5) as u32;
                }
            }
            assert_eq!(
                h.class_of(&cochain.coboundary(&g)),
                Ok(vec![0; expected.len()])
            );
            if n == 3 {
                let all: Vec<_> = (0..g.order).collect();
                let w = cochain.coboundary(&g);
                let psi = trivializes_on_subgroup(&w, &g, &all).unwrap().unwrap();
                assert_eq!(psi.coboundary(&g), w);
                for k in 0..expected.len() {
                    let w = h.generator(k).unwrap();
                    assert!(trivializes_on_subgroup(&w, &g, &all).unwrap().is_none());
                    let psi = trivializes_on_subgroup(&w, &g, &[0]).unwrap().unwrap();
                    assert_eq!(psi.coboundary(&g.subgroup(&[0])), w.restrict(&[0]));
                }
            }
        }
    }

    /// Every class survives the addition of a coboundary with a different denominator,
    /// on the cyclic (periodic), Künneth and Smith paths alike.
    #[test]
    fn classes_are_invariant_under_coboundaries() {
        let shift = |w: &NCocycle, g: &FinGroup, seed: usize| {
            let mut c = NCocycle::trivial(g.order, w.degree - 1);
            c.den = 12;
            for a in tuples(g.order, w.degree - 1).filter(|a| !a.contains(&0)) {
                let i = index(&a, g.order);
                c.values[i] = ((i * i + 7 * i + 13 * seed) % 12) as u32;
            }
            let d = c.coboundary(g);
            let den = w.den.lcm(&d.den);
            NCocycle {
                values: w
                    .values
                    .iter()
                    .zip(&d.values)
                    .map(|(x, y)| (x * (den / w.den) + y * (den / d.den)) % den)
                    .collect(),
                den,
                ..w.clone()
            }
        };
        for (g, n) in [
            (FinGroup::cyclic(3), 5),
            (FinGroup::cyclic(4), 5),
            (
                FinGroup::direct_product(&FinGroup::cyclic(4), &FinGroup::cyclic(2)),
                3,
            ),
            (FinGroup::symmetric(3), 3),
        ] {
            let h = GroupCohomology::compute(&g, n).unwrap();
            for k in 0..h.size() {
                let mut r = k;
                let class: Vec<_> = h
                    .invariants()
                    .iter()
                    .map(|d| {
                        let c = (r % u64::from(*d)) as u32;
                        r /= u64::from(*d);
                        c
                    })
                    .collect();
                let w = shift(&h.cocycle(&class), &g, k as usize);
                assert_eq!(h.class_of(&w), Ok(class), "{} H{n}", g.name);
            }
        }
    }

    #[test]
    fn classifier_budget_is_an_error_not_a_class() {
        let z4 = FinGroup::cyclic(4);
        let g = FinGroup::direct_product(&z4, &z4);
        let h = GroupCohomology::compute(&g, 3).unwrap();
        assert_eq!(h.invariants(), [4, 4, 4]);
        let w = h.generator(0).unwrap();
        assert!(w.is_cocycle(&g));
        assert!(h.class_of(&w).unwrap_err().contains("budget"));
        assert!(h.are_cohomologous(&w, &w).is_err());
    }
}
