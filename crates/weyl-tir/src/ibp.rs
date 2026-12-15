//! Integration-by-parts relations at an explicitly recorded rational kinematic point:
//! the exact homogeneous linear relations and their reduction to master integrals.
//!
//! The relations are either given or generated from an integral family
//! ([`IbpFamily`]): its propagators, kinematics and seed ranges give Laporta's system
//! `∫ ∂/∂k_i · v / Π D_j^{a_j} = 0` for every loop momentum `k_i`, every momentum `v`
//! and every seed `a`. Integrals of scaleless sectors vanish in dimensional
//! regularization and are dropped, by Lee's criterion on the Symanzik polynomials.

use crate::{AffineMap, TirKernel};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use weyl_num::{
    Rational,
    linear::{self, Limits, SparseRow, Statistics},
};
use weyl_types::Err;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IbpSystem {
    pub name: String,
    /// Includes dimension and mass/invariant values used to specialize the relations.
    pub point: BTreeMap<String, Rational>,
    pub integrals: Vec<String>,
    pub relations: Vec<SparseRow>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IbpReduction {
    pub system: String,
    pub point: BTreeMap<String, Rational>,
    pub masters: Vec<String>,
    pub statistics: Statistics,
    /// Maps master-integral values to all original integral values.
    pub kernel: TirKernel,
}

impl IbpSystem {
    pub fn reduce(
        &self,
        order: &[String],
        minimum_fill: bool,
        limits: Limits,
    ) -> Result<IbpReduction, String> {
        self.reduce_controlled(order, minimum_fill, limits, &mut || Ok(()))
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.integrals.is_empty()
            || self.integrals.iter().any(String::is_empty)
            || self.integrals.iter().collect::<BTreeSet<_>>().len() != self.integrals.len()
        {
            return Err("IBP integral labels must be nonempty and distinct".into());
        }
        if self.point.values().any(|value| value.denom().bits() == 0) {
            return Err("IBP kinematic point contains a zero denominator".into());
        }
        if self.relations.iter().any(|row| {
            row.iter()
                .any(|(column, value)| *column >= self.integrals.len() || value.denom().bits() == 0)
        }) {
            return Err("invalid IBP relation column or denominator".into());
        }
        Ok(())
    }

    pub fn reduce_controlled(
        &self,
        order: &[String],
        minimum_fill: bool,
        limits: Limits,
        control: &mut dyn FnMut() -> Result<(), String>,
    ) -> Result<IbpReduction, String> {
        self.validate()?;
        let order: Vec<usize> = if order.is_empty() {
            (0..self.integrals.len()).collect()
        } else {
            order
                .iter()
                .map(|name| {
                    self.integrals
                        .iter()
                        .position(|i| i == name)
                        .ok_or_else(|| format!("unknown IBP integral `{name}`"))
                })
                .collect::<Result<_, _>>()?
        };
        let reduced = linear::reduce_controlled(
            &self.relations,
            self.integrals.len(),
            &order,
            minimum_fill,
            limits,
            control,
        )?;
        let masters: Vec<_> = reduced
            .free_columns
            .iter()
            .map(|i| self.integrals[*i].clone())
            .collect();
        let map = AffineMap {
            name: self.name.clone(),
            sdp: None,
            parameters: self.point.clone(),
            inputs: masters.clone(),
            outputs: self.integrals.clone(),
            rows: reduced.expressions,
            offset: vec![Rational::zero(); self.integrals.len()],
            err: Err::exact(),
        };
        Ok(IbpReduction {
            system: self.name.clone(),
            point: self.point.clone(),
            masters,
            statistics: reduced.statistics,
            kernel: TirKernel::AffineMap(map),
        })
    }
}

/// One propagator `D = q² + mass_term`, `q` an integer combination of the momenta
/// (`mass_term = −m²` for a Minkowski `q² − m²`, `+m²` for a Euclidean `q² + m²`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Propagator {
    pub momentum: BTreeMap<String, i64>,
    pub mass_term: Rational,
}

/// An integral family `I(a) = ∫ Π_i d^d k_i / Π_j D_j^{a_j}` at a rational point, and
/// the seeds Laporta's system is generated from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IbpFamily {
    pub name: String,
    /// The dimension `d` and any other recorded values.
    pub point: BTreeMap<String, Rational>,
    pub loops: Vec<String>,
    /// Linearly independent external momenta.
    pub externals: Vec<String>,
    /// `(p, q, p·q)` for every unordered pair of external momenta, squares included.
    pub kinematics: Vec<(String, String, Rational)>,
    /// One per scalar product involving a loop momentum: those that are not
    /// denominators of any integral of interest enter as irreducible numerators.
    pub propagators: Vec<Propagator>,
    /// The top sectors: for each, the propagators that may carry a positive power.
    /// Seeds come from these and all their subsectors.
    pub sectors: Vec<Vec<usize>>,
    /// Seeds carry up to this many extra powers on their denominators…
    pub max_dots: u32,
    /// …and up to this total power of numerators.
    pub max_numerators: u32,
}

/// `Σ_l c_l D_l + constant`.
type Linear = (Vec<(usize, Rational)>, Rational);

/// A polynomial in the Feynman parameters: exponent vector → coefficient.
type Poly = BTreeMap<Vec<u32>, Rational>;

fn poly_add(a: &mut Poly, b: &Poly, scale: &Rational) {
    for (monomial, c) in b {
        let entry = a.entry(monomial.clone()).or_insert_with(Rational::zero);
        *entry = &*entry + &(c * scale);
        if entry.is_zero() {
            a.remove(monomial);
        }
    }
}

fn poly_mul(a: &Poly, b: &Poly) -> Poly {
    let mut out = Poly::new();
    for (ma, ca) in a {
        for (mb, cb) in b {
            // The empty monomial is the constant 1, whatever the variable count.
            let monomial: Vec<u32> = if ma.is_empty() {
                mb.clone()
            } else if mb.is_empty() {
                ma.clone()
            } else {
                ma.iter().zip(mb).map(|(x, y)| x + y).collect()
            };
            poly_add(
                &mut out,
                &Poly::from([(monomial, ca * cb)]),
                &Rational::one(),
            );
        }
    }
    out
}

/// The determinant by expansion along the first row: the matrices are loops × loops.
fn poly_det(m: &[Vec<Poly>]) -> Poly {
    match m.len() {
        0 => Poly::from([(Vec::new(), Rational::one())]),
        1 => m[0][0].clone(),
        n => {
            let mut out = Poly::new();
            for col in 0..n {
                let minor: Vec<Vec<Poly>> = m[1..]
                    .iter()
                    .map(|row| {
                        (0..n)
                            .filter(|&c| c != col)
                            .map(|c| row[c].clone())
                            .collect()
                    })
                    .collect();
                let sign = if col % 2 == 0 {
                    Rational::one()
                } else {
                    -Rational::one()
                };
                poly_add(&mut out, &poly_mul(&m[0][col], &poly_det(&minor)), &sign);
            }
            out
        }
    }
}

/// Whether `rows · k = 1` (every row against the all-ones right-hand side) has a
/// rational solution.
fn solvable_against_ones(rows: Vec<Vec<Rational>>) -> bool {
    let mut rows: Vec<Vec<Rational>> = rows
        .into_iter()
        .map(|mut r| {
            r.push(Rational::one());
            r
        })
        .collect();
    let width = rows.first().map_or(0, Vec::len);
    let mut rank = 0;
    for col in 0..width.saturating_sub(1) {
        let Some(pivot) = (rank..rows.len()).find(|&r| !rows[r][col].is_zero()) else {
            continue;
        };
        rows.swap(rank, pivot);
        let inv = rows[rank][col].inv().expect("nonzero pivot");
        let pivot_row: Vec<Rational> = rows[rank].iter().map(|x| x * &inv).collect();
        for (r, row) in rows.iter_mut().enumerate() {
            if r != rank && !row[col].is_zero() {
                let factor = row[col].clone();
                for (x, p) in row.iter_mut().zip(&pivot_row) {
                    *x = &*x - &(&factor * p);
                }
            }
        }
        rows[rank] = pivot_row;
        rank += 1;
    }
    rows[rank..]
        .iter()
        .all(|row| row.last().is_none_or(Rational::is_zero))
}

struct Generator<'a> {
    family: &'a IbpFamily,
    d: Rational,
    /// `coefficients[j][r]`: momentum `r` (loops first) in propagator `j`.
    coefficients: Vec<Vec<Rational>>,
    /// External products, `externals × externals`.
    gram: Vec<Vec<Rational>>,
    /// `products[v][r]` = `p_v · p_r` as a combination of propagators.
    products: Vec<Vec<Linear>>,
    zero: BTreeMap<Vec<bool>, bool>,
}

impl<'a> Generator<'a> {
    fn new(family: &'a IbpFamily) -> Result<Self, String> {
        let (loops, externals) = (family.loops.len(), family.externals.len());
        let names: Vec<&String> = family.loops.iter().chain(&family.externals).collect();
        if loops == 0 {
            return Err("an integral family needs a loop momentum".into());
        }
        if names.iter().any(|n| n.is_empty())
            || names.iter().collect::<BTreeSet<_>>().len() != names.len()
        {
            return Err("momentum names must be nonempty and distinct".into());
        }
        let d = family
            .point
            .get("d")
            .cloned()
            .ok_or("the point must give the dimension `d`")?;
        let m = names.len();
        let mut gram = vec![vec![None; externals]; externals];
        for (p, q, value) in &family.kinematics {
            let index = |name: &String| {
                family
                    .externals
                    .iter()
                    .position(|e| e == name)
                    .ok_or_else(|| {
                        format!("`{name}` in the kinematics is not an external momentum")
                    })
            };
            let (i, j) = (index(p)?, index(q)?);
            if gram[i][j].replace(value.clone()).is_some() || (i != j && gram[j][i].is_some()) {
                return Err(format!("the product {p}·{q} is given twice"));
            }
            gram[j][i] = Some(value.clone());
        }
        let gram: Vec<Vec<Rational>> = gram
            .into_iter()
            .enumerate()
            .map(|(i, row)| {
                row.into_iter()
                    .enumerate()
                    .map(|(j, v)| {
                        v.ok_or_else(|| {
                            format!(
                                "the product {}·{} is missing",
                                family.externals[i], family.externals[j]
                            )
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<_, _>>()?;
        // The scalar products that involve a loop momentum.
        let pairs: Vec<(usize, usize)> = (0..loops)
            .flat_map(|r| (r..m).map(move |t| (r, t)))
            .collect();
        if family.propagators.len() != pairs.len() {
            return Err(format!(
                "{} loop and {} external momenta make {} scalar products with a loop momentum; \
                 the family has {} propagators (add irreducible numerators)",
                loops,
                externals,
                pairs.len(),
                family.propagators.len()
            ));
        }
        let mut coefficients = Vec::new();
        for propagator in &family.propagators {
            let mut row = vec![Rational::zero(); m];
            for (name, c) in &propagator.momentum {
                let r = names
                    .iter()
                    .position(|n| *n == name)
                    .ok_or_else(|| format!("unknown momentum `{name}` in a propagator"))?;
                row[r] = Rational::from_i64(*c);
            }
            if row[..loops].iter().all(Rational::is_zero) {
                return Err("every propagator must depend on a loop momentum".into());
            }
            coefficients.push(row);
        }
        // D_j = Σ_s A[j][s] s + b_j over the loop scalar products s.
        let n = pairs.len();
        let mut a = vec![vec![Rational::zero(); n]; n];
        let mut b = Vec::with_capacity(n);
        for (j, c) in coefficients.iter().enumerate() {
            for (s, &(r, t)) in pairs.iter().enumerate() {
                a[j][s] = if r == t {
                    &c[r] * &c[r]
                } else {
                    &(&c[r] * &c[t]) * &Rational::from_i64(2)
                };
            }
            let mut constant = family.propagators[j].mass_term.clone();
            for e in 0..externals {
                for f in 0..externals {
                    constant = &constant + &(&(&c[loops + e] * &c[loops + f]) * &gram[e][f]);
                }
            }
            b.push(constant);
        }
        let inverse = invert(a)
            .ok_or("the propagators do not determine every scalar product with a loop momentum")?;
        let mut products = vec![vec![(Vec::new(), Rational::zero()); m]; m];
        for v in 0..m {
            for r in 0..m {
                products[v][r] = if v >= loops && r >= loops {
                    (Vec::new(), gram[v - loops][r - loops].clone())
                } else {
                    let key = (v.min(r), v.max(r));
                    let s = pairs.iter().position(|p| *p == key).expect("loop product");
                    // s = Σ_l inverse[s][l] (D_l − b_l).
                    let mut terms = Vec::new();
                    let mut constant = Rational::zero();
                    for (l, c) in inverse[s].iter().enumerate() {
                        if !c.is_zero() {
                            terms.push((l, c.clone()));
                            constant = &constant - &(c * &b[l]);
                        }
                    }
                    (terms, constant)
                };
            }
        }
        Ok(Self {
            family,
            d,
            coefficients,
            gram,
            products,
            zero: BTreeMap::new(),
        })
    }

    fn sector_polynomial(&self, sector: &[bool]) -> Poly {
        let loops = self.family.loops.len();
        let externals = self.family.externals.len();
        let n = sector.len();
        let x = |j: usize| -> Poly {
            let mut monomial = vec![0; n];
            monomial[j] = 1;
            Poly::from([(monomial, Rational::one())])
        };
        let mut m = vec![vec![Poly::new(); loops]; loops];
        let mut q = vec![vec![Poly::new(); externals]; loops];
        let mut j_poly = Poly::new();
        for j in (0..n).filter(|&j| sector[j]) {
            let c = &self.coefficients[j];
            for a in 0..loops {
                for b in 0..loops {
                    poly_add(&mut m[a][b], &x(j), &(&c[a] * &c[b]));
                }
                for e in 0..externals {
                    poly_add(&mut q[a][e], &x(j), &(&c[a] * &c[loops + e]));
                }
            }
            let mut constant = self.family.propagators[j].mass_term.clone();
            for e in 0..externals {
                for f in 0..externals {
                    constant = &constant + &(&(&c[loops + e] * &c[loops + f]) * &self.gram[e][f]);
                }
            }
            poly_add(&mut j_poly, &x(j), &constant);
        }
        let u = poly_det(&m);
        if u.is_empty() {
            return u;
        }
        // F = U J − Qᵀ adj(M) Q, with Q_a · Q_b through the external products.
        let mut f = poly_mul(&u, &j_poly);
        for a in 0..loops {
            for b in 0..loops {
                // adj(M)[a][b] = (−1)^{a+b} det(M without row b, column a).
                let minor: Vec<Vec<Poly>> = (0..loops)
                    .filter(|&r| r != b)
                    .map(|r| {
                        (0..loops)
                            .filter(|&c| c != a)
                            .map(|c| m[r][c].clone())
                            .collect()
                    })
                    .collect();
                let cofactor = poly_det(&minor);
                if cofactor.is_empty() {
                    continue;
                }
                let mut qq = Poly::new();
                for e in 0..externals {
                    for g in 0..externals {
                        if !self.gram[e][g].is_zero() {
                            poly_add(&mut qq, &poly_mul(&q[a][e], &q[b][g]), &self.gram[e][g]);
                        }
                    }
                }
                let sign = if (a + b) % 2 == 0 {
                    -Rational::one()
                } else {
                    Rational::one()
                };
                poly_add(&mut f, &poly_mul(&cofactor, &qq), &sign);
            }
        }
        let mut g = u;
        poly_add(&mut g, &f, &Rational::one());
        g
    }

    /// Lee's criterion: the sector is scaleless when `Σ_j κ_j x_j ∂_j G = G` has a
    /// constant solution for `G = U + F`, that is when one κ meets `κ · α = 1` on the
    /// exponent α of every monomial of `G`.
    fn is_zero_sector(&mut self, sector: &[bool]) -> bool {
        if let Some(known) = self.zero.get(sector) {
            return *known;
        }
        let g = self.sector_polynomial(sector);
        let zero = if g.is_empty() {
            true
        } else {
            let n = sector.len();
            let active: Vec<usize> = (0..n).filter(|&j| sector[j]).collect();
            solvable_against_ones(
                g.keys()
                    .map(|alpha| {
                        active
                            .iter()
                            .map(|&j| Rational::from_u64(alpha.get(j).copied().unwrap_or(0).into()))
                            .collect()
                    })
                    .collect(),
            )
        };
        self.zero.insert(sector.to_vec(), zero);
        zero
    }

    /// The seeds of a sector: positive powers on `sector` with at most `max_dots`
    /// extra, non-positive elsewhere with total at most `max_numerators`.
    fn seeds(&self, sector: &[bool]) -> Vec<Vec<i64>> {
        let mut out = Vec::new();
        let mut current = vec![0i64; sector.len()];
        fn fill(
            j: usize,
            sector: &[bool],
            dots: u32,
            numerators: u32,
            current: &mut Vec<i64>,
            out: &mut Vec<Vec<i64>>,
        ) {
            if j == sector.len() {
                out.push(current.clone());
                return;
            }
            if sector[j] {
                for extra in 0..=dots {
                    current[j] = 1 + i64::from(extra);
                    fill(j + 1, sector, dots - extra, numerators, current, out);
                }
            } else {
                for power in 0..=numerators {
                    current[j] = -i64::from(power);
                    fill(j + 1, sector, dots, numerators - power, current, out);
                }
            }
            current[j] = 0;
        }
        fill(
            0,
            sector,
            self.family.max_dots,
            self.family.max_numerators,
            &mut current,
            &mut out,
        );
        out
    }

    /// The relation `∫ ∂/∂k_i · p_v / Π D^a = 0`, integrals of zero sectors dropped.
    fn relation(&mut self, seed: &[i64], i: usize, v: usize) -> BTreeMap<Vec<i64>, Rational> {
        let mut row: BTreeMap<Vec<i64>, Rational> = BTreeMap::new();
        let add = |row: &mut BTreeMap<Vec<i64>, Rational>, exponents: Vec<i64>, c: Rational| {
            if c.is_zero() {
                return;
            }
            let entry = row.entry(exponents.clone()).or_insert_with(Rational::zero);
            *entry = &*entry + &c;
            if entry.is_zero() {
                row.remove(&exponents);
            }
        };
        if v == i {
            add(&mut row, seed.to_vec(), self.d.clone());
        }
        let m = self.coefficients[0].len();
        for j in 0..seed.len() {
            let cji = &self.coefficients[j][i];
            if seed[j] == 0 || cji.is_zero() {
                continue;
            }
            // p_v · ∂D_j/∂k_i = 2 C_{j,i} Σ_r C_{j,r} p_v · p_r.
            let factor = &(&Rational::from_i64(-2 * seed[j]) * cji);
            let mut raised = seed.to_vec();
            raised[j] += 1;
            for r in 0..m {
                let cjr = &self.coefficients[j][r];
                if cjr.is_zero() {
                    continue;
                }
                let f = factor * cjr;
                let (terms, constant) = &self.products[v][r];
                add(&mut row, raised.clone(), &f * constant);
                for (l, c) in terms {
                    let mut lowered = raised.clone();
                    lowered[*l] -= 1;
                    add(&mut row, lowered, &f * c);
                }
            }
        }
        row.retain(|exponents, _| {
            let sector: Vec<bool> = exponents.iter().map(|&a| a > 0).collect();
            !self.is_zero_sector(&sector)
        });
        row
    }
}

fn projected_terms<'a>(poly: &'a Poly, axes: &[usize]) -> Vec<(&'a Rational, Vec<u32>)> {
    let mut terms: Vec<_> = poly
        .iter()
        .map(|(powers, coefficient)| (coefficient, axes.iter().map(|&j| powers[j]).collect()))
        .collect();
    terms.sort_unstable();
    terms
}

struct SymmetryClass {
    column: usize,
    axes: Vec<usize>,
    polynomial: std::rc::Rc<Poly>,
}

impl SymmetryClass {
    fn matches(&self, poly: &Poly, axes: &mut [usize], powers: &[i64], depth: usize) -> bool {
        if projected_terms(&self.polynomial, &self.axes[..depth])
            != projected_terms(poly, &axes[..depth])
        {
            return false;
        }
        if depth == axes.len() {
            return true;
        }
        let power = powers[axes[depth]];
        for j in depth..axes.len() {
            if powers[axes[j]] != power {
                continue;
            }
            axes.swap(j, depth);
            let matched = self.matches(poly, axes, powers, depth + 1);
            axes.swap(j, depth);
            if matched {
                return true;
            }
        }
        false
    }
}

fn symmetry_relations(generator: &Generator<'_>, integrals: &[Vec<i64>]) -> Vec<SparseRow> {
    let mut polynomials = BTreeMap::new();
    let mut classes: BTreeMap<Vec<i64>, Vec<SymmetryClass>> = BTreeMap::new();
    let mut rows = Vec::new();
    for (column, powers) in integrals.iter().enumerate().rev() {
        let support: Vec<_> = powers.iter().map(|&a| a != 0).collect();
        let poly = polynomials
            .entry(support.clone())
            .or_insert_with(|| std::rc::Rc::new(generator.sector_polynomial(&support)));
        let mut axes: Vec<_> = (0..powers.len()).filter(|&j| support[j]).collect();
        axes.sort_by_key(|&j| powers[j]);
        let signature = axes.iter().map(|&j| powers[j]).collect();
        let candidates = classes.entry(signature).or_default();
        if let Some(class) = candidates
            .iter()
            .find(|c| c.matches(poly, &mut axes, powers, 0))
        {
            rows.push(SparseRow::from([
                (column, Rational::one()),
                (class.column, -Rational::one()),
            ]));
        } else {
            candidates.push(SymmetryClass {
                column,
                axes,
                polynomial: poly.clone(),
            });
        }
    }
    rows
}

/// The inverse of a square rational matrix, `None` when singular.
fn invert(mut a: Vec<Vec<Rational>>) -> Option<Vec<Vec<Rational>>> {
    let n = a.len();
    let mut inv: Vec<Vec<Rational>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    if i == j {
                        Rational::one()
                    } else {
                        Rational::zero()
                    }
                })
                .collect()
        })
        .collect();
    for col in 0..n {
        let pivot = (col..n).find(|&r| !a[r][col].is_zero())?;
        a.swap(col, pivot);
        inv.swap(col, pivot);
        let scale = a[col][col].inv().ok()?;
        for x in a[col].iter_mut().chain(inv[col].iter_mut()) {
            *x = &*x * &scale;
        }
        for r in 0..n {
            if r != col && !a[r][col].is_zero() {
                let factor = a[r][col].clone();
                for c in 0..n {
                    let (ac, ic) = (&factor * &a[col][c], &factor * &inv[col][c]);
                    a[r][c] = &a[r][c] - &ac;
                    inv[r][c] = &inv[r][c] - &ic;
                }
            }
        }
    }
    Some(inv)
}

/// Laporta's ordering, the most complex first: more denominators, then more powers on
/// them, then more numerator powers, then by the exponents.
fn complexity(exponents: &[i64]) -> (usize, i64, i64, Vec<i64>) {
    let positive = exponents.iter().filter(|&&a| a > 0).count();
    let dots: i64 = exponents.iter().filter(|&&a| a > 0).sum();
    let numerators: i64 = -exponents.iter().filter(|&&a| a < 0).sum::<i64>();
    (positive, dots, numerators, exponents.to_vec())
}

impl IbpFamily {
    /// The name of the integral with these powers, `I(a_1,…,a_n)`.
    pub fn label(exponents: &[i64]) -> String {
        let parts: Vec<String> = exponents.iter().map(i64::to_string).collect();
        format!("I({})", parts.join(","))
    }

    /// The powers named by a [`label`](Self::label).
    pub fn exponents(label: &str) -> Option<Vec<i64>> {
        label
            .strip_prefix("I(")?
            .strip_suffix(')')?
            .split(',')
            .map(|a| a.parse().ok())
            .collect()
    }

    /// Whether the integral is one of the seeds. The system determines seeds in terms
    /// of masters; integrals beyond the seeds enter only through the relations of
    /// seeds near the edge, and those the system cannot fix stay free columns of the
    /// reduction, listed with the masters: a sign that the seeds should reach further.
    pub fn is_seed(&self, exponents: &[i64]) -> bool {
        let dots: i64 = exponents.iter().filter(|&&a| a > 0).map(|a| a - 1).sum();
        let numerators: i64 = -exponents.iter().filter(|&&a| a < 0).sum::<i64>();
        exponents.len() == self.propagators.len()
            && dots <= i64::from(self.max_dots)
            && numerators <= i64::from(self.max_numerators)
            && self.sectors.iter().any(|top| {
                exponents
                    .iter()
                    .enumerate()
                    .all(|(j, &a)| a <= 0 || top.contains(&j))
            })
    }

    /// Whether the integrals with positive powers exactly on `sector` vanish
    /// (scaleless).
    pub fn is_zero_sector(&self, sector: &[usize]) -> Result<bool, String> {
        let mut generator = Generator::new(self)?;
        let n = self.propagators.len();
        if sector.iter().any(|&j| j >= n) {
            return Err("sector propagator out of range".into());
        }
        let mask: Vec<bool> = (0..n).map(|j| sector.contains(&j)).collect();
        Ok(generator.is_zero_sector(&mask))
    }

    /// Laporta's system for the seeds: its integrals in elimination order, the most
    /// complex first, so that the default (input-order) reduction keeps the simplest
    /// integrals as masters.
    pub fn generate(&self) -> Result<IbpSystem, String> {
        let mut generator = Generator::new(self)?;
        let n = self.propagators.len();
        let mut tops = BTreeSet::new();
        for top in &self.sectors {
            let mut mask = vec![false; n];
            for &j in top {
                *mask
                    .get_mut(j)
                    .ok_or("top sector propagator out of range")? = true;
            }
            if !top.is_empty() {
                tops.insert(mask);
            }
        }
        if tops.is_empty() {
            return Err("the family has no top sector".into());
        }
        let mut tops: Vec<_> = tops.into_iter().collect();
        tops.sort_by_key(|mask| std::cmp::Reverse(mask.iter().filter(|&&x| x).count()));
        let mut rows = BTreeSet::new();
        fn visit(
            generator: &mut Generator<'_>,
            sector: &mut [bool],
            start: usize,
            covered: &[Vec<bool>],
            rows: &mut BTreeSet<Vec<(Vec<i64>, Rational)>>,
        ) {
            if !sector.iter().any(|&x| x)
                || covered.iter().any(|top| {
                    sector
                        .iter()
                        .zip(top)
                        .all(|(&active, &included)| !active || included)
                })
                || generator.is_zero_sector(sector)
            {
                return;
            }
            let momenta = generator.family.loops.len() + generator.family.externals.len();
            for seed in generator.seeds(sector) {
                for i in 0..generator.family.loops.len() {
                    for v in 0..momenta {
                        let row = generator.relation(&seed, i, v);
                        if row.is_empty() {
                            continue;
                        }
                        // One normalization per relation, so duplicates collapse.
                        let lead = row
                            .values()
                            .next()
                            .expect("nonempty")
                            .inv()
                            .expect("nonzero");
                        rows.insert(row.into_iter().map(|(e, c)| (e, &c * &lead)).collect());
                    }
                }
            }

            for j in start..sector.len() {
                if sector[j] {
                    sector[j] = false;
                    visit(generator, sector, j + 1, covered, rows);
                    sector[j] = true;
                }
            }
        }
        for (i, top) in tops.iter().enumerate() {
            visit(&mut generator, &mut top.clone(), 0, &tops[..i], &mut rows);
        }
        let mut integrals: Vec<Vec<i64>> = rows
            .iter()
            .flat_map(|row| row.iter().map(|(e, _)| e.clone()))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if integrals.is_empty() {
            return Err("every seed lies in a scaleless sector".into());
        }
        integrals.sort_by_key(|e| std::cmp::Reverse(complexity(e)));
        let column: BTreeMap<&Vec<i64>, usize> =
            integrals.iter().enumerate().map(|(i, e)| (e, i)).collect();
        let mut relations: Vec<SparseRow> = rows
            .iter()
            .map(|row| row.iter().map(|(e, c)| (column[e], c.clone())).collect())
            .collect();
        relations.extend(symmetry_relations(&generator, &integrals));
        let mut point = self.point.clone();
        for (p, q, value) in &self.kinematics {
            point.insert(format!("{p}·{q}"), value.clone());
        }
        let system = IbpSystem {
            name: self.name.clone(),
            point,
            integrals: integrals.iter().map(|e| Self::label(e)).collect(),
            relations,
        };
        system.validate()?;
        Ok(system)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use weyl_num::linear::Limits;

    fn q(n: i64, d: i64) -> Rational {
        Rational::new_i64(n, d).unwrap()
    }

    fn propagator(momentum: &[(&str, i64)], mass_term: Rational) -> Propagator {
        Propagator {
            momentum: momentum.iter().map(|(n, c)| (n.to_string(), *c)).collect(),
            mass_term,
        }
    }

    fn family(
        loops: &[&str],
        externals: &[&str],
        kinematics: &[(&str, &str, Rational)],
        propagators: Vec<Propagator>,
        sectors: Vec<Vec<usize>>,
        (max_dots, max_numerators): (u32, u32),
    ) -> IbpFamily {
        IbpFamily {
            name: "family".into(),
            point: BTreeMap::from([("d".to_string(), q(37, 10))]),
            loops: loops.iter().map(|s| s.to_string()).collect(),
            externals: externals.iter().map(|s| s.to_string()).collect(),
            kinematics: kinematics
                .iter()
                .map(|(a, b, v)| (a.to_string(), b.to_string(), v.clone()))
                .collect(),
            propagators,
            sectors,
            max_dots,
            max_numerators,
        }
    }

    /// Every integral in terms of the masters: name → (master name → coefficient).
    fn reduce(family: &IbpFamily) -> (Vec<String>, BTreeMap<String, BTreeMap<String, Rational>>) {
        let system = family.generate().unwrap();
        let reduction = system.reduce(&[], true, Limits::default()).unwrap();
        let TirKernel::AffineMap(map) = &reduction.kernel else {
            panic!("expected an affine map")
        };
        let table = system
            .integrals
            .iter()
            .zip(&map.rows)
            .map(|(name, row)| {
                (
                    name.clone(),
                    row.iter()
                        .map(|(i, c)| (reduction.masters[*i].clone(), c.clone()))
                        .collect(),
                )
            })
            .collect();
        // Every generated relation holds for the reduction.
        for relation in &system.relations {
            for master in 0..reduction.masters.len() {
                let residual = relation.iter().fold(Rational::zero(), |sum, (column, c)| {
                    &sum + &(c * map.rows[*column].get(&master).unwrap_or(&Rational::zero()))
                });
                assert!(residual.is_zero());
            }
        }
        let masters = reduction
            .masters
            .iter()
            .filter(|m| family.is_seed(&IbpFamily::exponents(m).unwrap()))
            .cloned()
            .collect();
        (masters, table)
    }

    fn power(x: &Rational, n: i64) -> Rational {
        let base = if n < 0 { x.inv().unwrap() } else { x.clone() };
        (0..n.abs()).fold(Rational::one(), |out, _| &out * &base)
    }

    /// `Γ(x + n) / Γ(x)`.
    fn pochhammer(x: &Rational, n: i64) -> Rational {
        let mut out = Rational::one();
        if n >= 0 {
            for i in 0..n {
                out = &out * &(x + &Rational::from_i64(i));
            }
        } else {
            for i in 1..=-n {
                out = &out * &(x - &Rational::from_i64(i)).inv().unwrap();
            }
        }
        out
    }

    /// The Γ factors of the one-loop massless bubble `G(a, b)` (Euclidean, `p² = 1`):
    /// `(argument, +1)` in the numerator, `(argument, −1)` in the denominator.
    fn g_factors(d: &Rational, a: &Rational, b: &Rational) -> [(Rational, i32); 6] {
        let half = d * &q(1, 2);
        [
            (&(a + b) - &half, 1),
            (&half - a, 1),
            (&half - b, 1),
            (a.clone(), -1),
            (b.clone(), -1),
            (&(d - a) - b, -1),
        ]
    }

    /// The ratio of two products of Γ functions whose arguments differ by integers.
    fn gamma_ratio(new: &[(Rational, i32)], reference: &[(Rational, i32)]) -> Rational {
        new.iter()
            .zip(reference)
            .fold(Rational::one(), |out, ((x, sign), (x0, _))| {
                let shift = x - x0;
                assert!(shift.is_integer());
                let p = pochhammer(x0, shift.to_f64() as i64);
                if *sign > 0 {
                    &out * &p
                } else {
                    &out * &p.inv().unwrap()
                }
            })
    }

    #[test]
    fn the_tadpole_relations_are_the_textbook_ones() {
        let mut tadpole = family(
            &["k"],
            &[],
            &[],
            vec![propagator(&[("k", 1)], q(2, 1))],
            vec![vec![0]],
            (3, 0),
        );
        tadpole.point.insert("d".into(), q(3, 1));
        let (masters, table) = reduce(&tadpole);
        assert_eq!(masters, ["I(1)"]);
        // (d − 2a) I_a + 2a m² I_{a+1} = 0 at d = 3, m² = 2.
        for (name, value) in [
            ("I(2)", q(-1, 4)),
            ("I(3)", q(-1, 32)),
            ("I(4)", q(-1, 128)),
        ] {
            assert_eq!(table[name]["I(1)"], value, "{name}");
        }
        assert!(tadpole.is_zero_sector(&[]).unwrap());
        assert!(!tadpole.is_zero_sector(&[0]).unwrap());
    }

    #[test]
    fn the_massless_bubble_matches_its_gamma_function_closed_form() {
        let p2 = q(3, 1);
        let bubble = family(
            &["k"],
            &["p"],
            &[("p", "p", p2.clone())],
            vec![
                propagator(&[("k", 1)], Rational::zero()),
                propagator(&[("k", 1), ("p", 1)], Rational::zero()),
            ],
            vec![vec![0, 1]],
            (3, 1),
        );
        assert!(bubble.is_zero_sector(&[0]).unwrap() && bubble.is_zero_sector(&[1]).unwrap());
        assert!(!bubble.is_zero_sector(&[0, 1]).unwrap());
        let (masters, table) = reduce(&bubble);
        assert_eq!(masters, ["I(1,1)"]);
        let d = &bubble.point["d"];
        let reference = g_factors(d, &Rational::one(), &Rational::one());
        for (a, b) in [(2, 1), (1, 2), (2, 2), (3, 1), (1, 3), (3, 2), (2, 3)] {
            let ratio = gamma_ratio(
                &g_factors(d, &Rational::from_i64(a), &Rational::from_i64(b)),
                &reference,
            );
            let expected = &ratio * &power(&p2, 2 - a - b);
            assert_eq!(
                table[&IbpFamily::label(&[a, b])]["I(1,1)"],
                expected,
                "I({a},{b})"
            );
        }
        // A numerator on a scaleless sector vanishes.
        assert!(!table.contains_key("I(2,-1)"));
    }

    #[test]
    fn the_massless_sunset_matches_the_nested_bubble_closed_form() {
        let p2 = q(5, 2);
        let zero = Rational::zero;
        let sunset = family(
            &["k", "l"],
            &["p"],
            &[("p", "p", p2.clone())],
            vec![
                propagator(&[("k", 1)], zero()),
                propagator(&[("l", 1)], zero()),
                propagator(&[("k", 1), ("l", 1), ("p", 1)], zero()),
                propagator(&[("k", 1), ("p", 1)], zero()),
                propagator(&[("l", 1), ("p", 1)], zero()),
            ],
            vec![vec![0, 1, 2]],
            (2, 2),
        );
        let (masters, table) = reduce(&sunset);
        assert_eq!(masters, ["I(1,1,1,0,0)"]);
        let d = &sunset.point["d"];
        let half = d * &q(1, 2);
        // S(a1, a2, a3) = G(a2, a3) · G(a1, a2 + a3 − d/2) · (p²)^{d − a1 − a2 − a3}.
        let factors = |a1: i64, a2: i64, a3: i64| -> Vec<(Rational, i32)> {
            let (a1, a2, a3) = (
                Rational::from_i64(a1),
                Rational::from_i64(a2),
                Rational::from_i64(a3),
            );
            let mut out = g_factors(d, &a2, &a3).to_vec();
            out.extend(g_factors(d, &a1, &(&(&a2 + &a3) - &half)));
            out
        };
        for (a1, a2, a3) in [
            (2, 1, 1),
            (1, 2, 1),
            (1, 1, 2),
            (2, 2, 1),
            (1, 2, 2),
            (3, 1, 1),
        ] {
            let expected = &gamma_ratio(&factors(a1, a2, a3), &factors(1, 1, 1))
                * &power(&p2, 3 - a1 - a2 - a3);
            let name = IbpFamily::label(&[a1, a2, a3, 0, 0]);
            assert_eq!(table[&name]["I(1,1,1,0,0)"], expected, "{name}");
        }
    }

    #[test]
    fn the_equal_mass_bubble_merges_shifted_tadpoles_and_seeds_agree() {
        let m2 = q(1, 3);
        let make = |dots| {
            family(
                &["k"],
                &["p"],
                &[("p", "p", q(7, 2))],
                vec![
                    propagator(&[("k", 1)], m2.clone()),
                    propagator(&[("k", 1), ("p", 1)], m2.clone()),
                ],
                vec![vec![0, 1]],
                (dots, 1),
            )
        };
        let (masters, small) = reduce(&make(2));
        let mut sorted = masters.clone();
        sorted.sort();
        assert_eq!(sorted, ["I(0,1)", "I(1,1)"]);
        let (_, large) = reduce(&make(3));
        for name in ["I(2,1)", "I(1,2)", "I(2,2)", "I(2,0)", "I(1,-1)"] {
            assert_eq!(small[name], large[name], "{name}");
        }
        assert_eq!(small["I(1,0)"], small["I(0,1)"]);
        assert_eq!(small["I(1,-1)"], small["I(-1,1)"]);
        let mut unequal = make(2);
        unequal.propagators[1].mass_term = q(2, 3);
        let (masters, _) = reduce(&unequal);
        assert_eq!(masters.len(), 3);
        let d = &make(2).point["d"];
        let expected = &(&(d - &Rational::from_i64(2))
            * &(&m2 * &Rational::from_i64(2)).inv().unwrap())
            * &(-Rational::one());
        assert_eq!(
            small["I(2,0)"],
            BTreeMap::from([("I(0,1)".to_string(), expected)])
        );
    }

    #[test]
    fn families_that_cannot_be_reduced_are_errors() {
        let incomplete = family(
            &["k"],
            &["p"],
            &[("p", "p", q(1, 1))],
            vec![propagator(&[("k", 1)], q(1, 1))],
            vec![vec![0]],
            (1, 0),
        );
        assert!(
            incomplete
                .generate()
                .unwrap_err()
                .contains("scalar products")
        );
        let singular = family(
            &["k"],
            &["p"],
            &[("p", "p", q(1, 1))],
            vec![
                propagator(&[("k", 1)], q(1, 1)),
                propagator(&[("k", 1)], q(2, 1)),
            ],
            vec![vec![0, 1]],
            (1, 0),
        );
        assert!(singular.generate().unwrap_err().contains("determine"));
        let missing = family(
            &["k"],
            &["p"],
            &[],
            vec![
                propagator(&[("k", 1)], q(1, 1)),
                propagator(&[("k", 1), ("p", 1)], q(1, 1)),
            ],
            vec![vec![0, 1]],
            (1, 0),
        );
        assert!(missing.generate().unwrap_err().contains("missing"));
        let mut no_d = family(
            &["k"],
            &[],
            &[],
            vec![propagator(&[("k", 1)], q(1, 1))],
            vec![vec![0]],
            (1, 0),
        );
        no_d.point.clear();
        assert!(no_d.generate().unwrap_err().contains("`d`"));
        let unknown = family(
            &["k"],
            &[],
            &[],
            vec![propagator(&[("q", 1)], q(1, 1))],
            vec![vec![0]],
            (1, 0),
        );
        assert!(unknown.generate().unwrap_err().contains("unknown momentum"));
    }
}
