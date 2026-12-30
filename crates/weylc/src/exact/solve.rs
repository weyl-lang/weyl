use super::{ExactProgram, ExactResults, lower, lower::Scope};
use std::collections::BTreeMap;
use weyl_group::FinGroup;
use weyl_hir::hir::{ModuloDecl, ModuloGenerator};
use weyl_lean::ir::{Prop, Term};
use weyl_lean::{eval, library};
use weyl_num::{Cyclotomic, Rational};
use weyl_syntax::{DiagCode, Diagnostic, Span};
use weyl_topo::boundary::boundary_candidates;
use weyl_topo::solve::decompose::LinearAction;
use weyl_topo::solve::solve;
use weyl_topo::solve::{Component, GroebnerLimits, Poly};
use weyl_topo::{RibbonElement, RibbonProduct};

/// A `solve` statement after static checking.
#[derive(Debug, Clone)]
pub struct SolveStmt {
    pub unknown: String,
    pub product: RibbonProduct,
    pub group: String,
    pub equations: Vec<Prop>,
    /// `modulo K` or `modulo ⟨…⟩`: the finite group acting on the solutions.
    pub modulo: Option<Modulo>,
    /// The finite groups to solve on.
    pub instances: Vec<String>,
    pub span: Span,
}

/// The action named by a `modulo` clause.
///
/// `modulo K` acts by conjugation with the elements of the group or of a subgroup
/// parameter `K`. `modulo ⟨g₁, …, g_r⟩` acts by the finite linear group the generators
/// generate on the coefficients of the unknown; a generator is a group or subgroup name
/// (conjugation by its elements) or a linear map `a ↦ c·t` of the unknown `a`, where `t`
/// is a ribbon term linear in `a` (`S[a]`, `T[a]`, `a A[K]`, …) and the optional scalar
/// `c` is a root of unity (`ζₙ`, `ζₙ^k`, `i`, `−`).
#[derive(Debug, Clone)]
pub struct Modulo {
    /// The clause as written, after `modulo`.
    pub text: String,
    /// Whether the clause is the bare `modulo K`: then the acting elements are the
    /// elements of `K`, one each, rather than the distinct transformations.
    pub bare: bool,
    pub generators: Vec<Generator>,
}

impl std::fmt::Display for Modulo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)
    }
}

/// One generator of a `modulo` action.
#[derive(Debug, Clone)]
pub enum Generator {
    /// Conjugation by every element of the group or of a subgroup parameter.
    Conjugation(String),
    /// `a ↦ e^{2πi·num/den} · image`, `image` a ribbon term linear in the unknown.
    Linear {
        num: i64,
        den: u32,
        image: Term,
        text: String,
    },
}

/// The largest finite group a `modulo ⟨…⟩` clause may generate.
const MAX_ACTION: usize = 1024;

/// The largest `n` of the field `Q(ζ_n)` a statement is solved over. Checked before any
/// field element is built: `Φ_n` alone takes `n + 1` coefficients.
const MAX_FIELD: u32 = 1024;

/// An element of the ribbon algebra whose coefficients are polynomials in the unknowns.
type PolyRibbon = BTreeMap<(u32, u32), Poly>;

struct Symbolic<'a> {
    stmt: &'a SolveStmt,
    group: &'a FinGroup,
    n: u32,
    subgroups: &'a [(String, Vec<u32>)],
}

impl Symbolic<'_> {
    fn vars(&self) -> usize {
        (self.group.order * self.group.order) as usize
    }

    fn add(&self, into: &mut PolyRibbon, key: (u32, u32), p: &Poly) {
        let sum = match into.get(&key) {
            Some(old) => old.add(p),
            None => p.clone(),
        };
        if sum.is_zero() {
            into.remove(&key);
        } else {
            into.insert(key, sum);
        }
    }

    /// A closed element as constant polynomials over `Q(ζ_n)`, `n` possibly larger than
    /// the field the element was computed in (a `modulo` generator's root of unity).
    fn constant(&self, element: &RibbonElement) -> Result<PolyRibbon, String> {
        element
            .terms()
            .map(|(g, h, c)| {
                let c = if c.order() == self.n {
                    c.clone()
                } else {
                    c.embed(self.n)
                        .or_else(|| c.restrict(self.n))
                        .ok_or_else(|| format!("a coefficient does not lie in Q(ζ_{})", self.n))?
                };
                Ok(((g, h), Poly::constant(self.n, self.vars(), c)))
            })
            .collect()
    }

    fn term(&self, t: &Term) -> Result<PolyRibbon, String> {
        let order = self.group.order;
        Ok(match t {
            Term::Unknown(_) => (0..order * order)
                .map(|i| {
                    (
                        (i / order, i % order),
                        Poly::var(self.n, self.vars(), i as usize),
                    )
                })
                .collect(),
            Term::Label(..) => {
                return Err(format!(
                    "`{t}` is a basis label; write a sum of basis elements"
                ));
            }
            Term::Boundary(_) | Term::Vacuum | Term::Sum(_) => self.constant(
                &eval::closed_element(t, self.group, &self.stmt.group, self.subgroups)?,
            )?,
            Term::S(a) => self
                .term(a)?
                .into_iter()
                .map(|((g, h), p)| ((h, self.group.inverse(g)), p))
                .collect(),
            Term::T(a) => self
                .term(a)?
                .into_iter()
                .map(|((g, h), p)| ((g, self.group.multiply(g, h)), p))
                .collect(),
            Term::Ground(a) => {
                let weight = Cyclotomic::from_rational(
                    self.n,
                    Rational::new_i64(1, i64::from(order)).expect("group is nonempty"),
                );
                let mut out = PolyRibbon::new();
                for ((g, h), p) in self.term(a)? {
                    if self.group.commute(g, h) {
                        let scaled = p.scale(&weight);
                        for x in 0..order {
                            self.add(
                                &mut out,
                                (self.group.conjugate(g, x), self.group.conjugate(h, x)),
                                &scaled,
                            );
                        }
                    }
                }
                out
            }
            Term::Mul(a, b) => {
                let (a, b) = (self.term(a)?, self.term(b)?);
                let mut out = PolyRibbon::new();
                for ((g, h), p) in &a {
                    let source = self.stmt.product.source(self.group, *g, *h);
                    for ((_, h2), q) in b.range((source, 0)..=(source, u32::MAX)) {
                        self.add(&mut out, (*g, self.group.multiply(*h, *h2)), &p.mul(q));
                    }
                }
                out
            }
        })
    }

    /// The polynomial equations of the statement: one for every basis element of every
    /// equation, zero ones dropped.
    fn equations(&self) -> Result<Vec<Poly>, String> {
        let mut out = Vec::new();
        for prop in &self.stmt.equations {
            let Prop::Eq(lhs, rhs) = prop else {
                unreachable!("checked in `analyze`")
            };
            let mut difference = self.term(lhs)?;
            for (key, p) in self.term(rhs)? {
                let minus = p.scale(&Cyclotomic::from_i64(self.n, -1));
                self.add(&mut difference, key, &minus);
            }
            out.extend(difference.into_values());
        }
        Ok(out)
    }
}

/// The action a `modulo` clause names: each generator a group or subgroup of the scope, or
/// a linear map of the unknown.
pub(super) fn modulo(decl: &ModuloDecl, unknown: &str, scope: &Scope) -> Result<Modulo, String> {
    let text = &decl.text;
    let mut generators = Vec::new();
    for generator in &decl.generators {
        match generator {
            ModuloGenerator::Named(name)
                if *name == scope.group || scope.subgroups.iter().any(|s| s == name) =>
            {
                generators.push(Generator::Conjugation(name.to_string()));
            }
            ModuloGenerator::Named(name) => {
                return Err(format!(
                    "`{name}` in `modulo {text}` is neither `{}` nor a declared subgroup of it",
                    scope.group
                ));
            }
            ModuloGenerator::Map {
                variable,
                image,
                text: part,
            } => {
                if variable != unknown {
                    return Err(format!(
                        "the generator `{part}` must map the unknown: write `{unknown} ↦ …`"
                    ));
                }
                let (num, den, rest) = lower::root_of_unity(image, MAX_FIELD)
                    .map_err(|e| format!("in the generator `{part}`: {e}"))?;
                let image = lower::term(&weyl_hir::hir::Term::Product(rest), scope)
                    .map_err(|e| format!("in the generator `{part}`: {e}"))?;
                generators.push(Generator::Linear {
                    num,
                    den,
                    image,
                    text: part.clone(),
                });
            }
        }
    }
    Ok(Modulo {
        text: text.clone(),
        bare: decl.bare,
        generators,
    })
}

/// The field `Q(ζ_n)` a statement is solved over on `group`: the exponent of the group,
/// enlarged by the roots of unity of the `modulo` generators, at most [`MAX_FIELD`].
fn field(stmt: &SolveStmt, group: &FinGroup) -> Result<u32, String> {
    let too_large = || {
        format!(
            "solving over Q(ζ_n) with n above {MAX_FIELD} is not supported (the group \
             exponent and the roots of unity of `modulo` take their lcm)"
        )
    };
    let mut n = group.exponent();
    if n > MAX_FIELD {
        return Err(too_large());
    }
    for generator in stmt.modulo.iter().flat_map(|m| &m.generators) {
        if let Generator::Linear { den, .. } = generator {
            n = Cyclotomic::common_order(n, *den)
                .filter(|&l| l <= MAX_FIELD)
                .ok_or_else(too_large)?;
        }
    }
    Ok(n)
}

/// A matrix on the unknowns, row by row: row `i` is the image of `x_i` as a sparse
/// combination `Σ c_j x_j`, sorted by `j`, with no zero entries.
type Sparse = Vec<Vec<(usize, Cyclotomic)>>;

fn identity(n: u32, vars: usize) -> Sparse {
    (0..vars).map(|i| vec![(i, Cyclotomic::one(n))]).collect()
}

/// `a · b`: substituting `b` into `a`, the action of `b` after `a` on a polynomial.
fn compose(a: &Sparse, b: &Sparse, n: u32) -> Sparse {
    a.iter()
        .map(|row| {
            let mut out: BTreeMap<usize, Cyclotomic> = BTreeMap::new();
            for (k, c) in row {
                for (j, d) in &b[*k] {
                    let entry = out.entry(*j).or_insert_with(|| Cyclotomic::zero(n));
                    *entry = &*entry + &(c * d);
                }
            }
            out.into_iter().filter(|(_, c)| !c.is_zero()).collect()
        })
        .collect()
}

/// `M p`: where a point goes. If `f(M x)` lies in the span of the equations for every
/// equation `f`, `M p` solves them whenever `p` does.
fn apply(m: &Sparse, point: &[Cyclotomic], n: u32) -> Vec<Cyclotomic> {
    m.iter()
        .map(|row| {
            row.iter()
                .fold(Cyclotomic::zero(n), |acc, (j, c)| &acc + &(c * &point[*j]))
        })
        .collect()
}

fn dense(m: &Sparse, n: u32, vars: usize) -> Vec<Vec<Cyclotomic>> {
    m.iter()
        .map(|row| {
            let mut out = vec![Cyclotomic::zero(n); vars];
            for (j, c) in row {
                out[*j] = c.clone();
            }
            out
        })
        .collect()
}

/// The generators of the `modulo` action as matrices, each with how it is named in a
/// diagnostic. A conjugation generator stands for one matrix per element.
fn generator_matrices(symbolic: &Symbolic) -> Result<Vec<(String, Sparse)>, String> {
    let (group, n, vars) = (symbolic.group, symbolic.n, symbolic.vars());
    let order = group.order;
    let Some(modulo) = &symbolic.stmt.modulo else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for generator in &modulo.generators {
        match generator {
            Generator::Conjugation(name) => {
                let elements: Vec<u32> = if *name == symbolic.stmt.group {
                    (0..order).collect()
                } else {
                    symbolic
                        .subgroups
                        .iter()
                        .find(|(s, _)| s == name)
                        .map(|(_, e)| e.clone())
                        .ok_or_else(|| format!("no choice of the subgroup `{name}`"))?
                };
                for x in elements {
                    let matrix = (0..vars as u32)
                        .map(|i| {
                            let j = group.conjugate(i / order, x) * order
                                + group.conjugate(i % order, x);
                            vec![(j as usize, Cyclotomic::one(n))]
                        })
                        .collect();
                    out.push((format!("conjugation by element {x} of `{name}`"), matrix));
                }
            }
            Generator::Linear {
                num,
                den,
                image,
                text,
            } => {
                let scalar = Cyclotomic::root_of_unity(n, *num, *den)
                    .expect("the field contains the generator's root of unity");
                let unknown = &symbolic.stmt.unknown;
                let mut matrix: Sparse = vec![Vec::new(); vars];
                for ((g, h), p) in symbolic.term(image)? {
                    let row = &mut matrix[(g * order + h) as usize];
                    for (monomial, c) in p.terms() {
                        let j = (monomial.degree() == 1)
                            .then(|| monomial.0.iter().position(|&e| e == 1))
                            .flatten()
                            .ok_or_else(|| {
                                format!("the generator `{text}` is not linear in `{unknown}`")
                            })?;
                        row.push((j, &scalar * c));
                    }
                    row.sort_by_key(|(j, _)| *j);
                }
                out.push((format!("the generator `{text}`"), matrix));
            }
        }
    }
    Ok(out)
}

/// The acting matrices of a `modulo` clause, for one choice of the subgroup parameters:
/// for `modulo K` the elements of `K`, one matrix each (repeats included); for
/// `modulo ⟨…⟩` the finite group the generators generate, each element once. Without a
/// clause, the identity.
fn action(symbolic: &Symbolic) -> Result<Vec<Sparse>, String> {
    let (n, vars) = (symbolic.n, symbolic.vars());
    let generators = generator_matrices(symbolic)?;
    let Some(modulo) = &symbolic.stmt.modulo else {
        return Ok(vec![identity(n, vars)]);
    };
    if modulo.bare {
        return Ok(generators.into_iter().map(|(_, m)| m).collect());
    }
    let one = identity(n, vars);
    let mut seen = std::collections::HashSet::from([one.clone()]);
    let (mut elements, mut next) = (vec![one.clone()], 0);
    while next < elements.len() {
        for (_, g) in &generators {
            let product = compose(&elements[next], g, n);
            if seen.insert(product.clone()) {
                if elements.len() == MAX_ACTION {
                    return Err(format!(
                        "`modulo {modulo}` generates more than {MAX_ACTION} transformations of the unknowns"
                    ));
                }
                elements.push(product);
            }
        }
        next += 1;
    }
    // A finite set closed under the generators is a group once each generator has a
    // power that is the identity.
    for (name, g) in &generators {
        let mut power = g.clone();
        let mut k = 1;
        while power != one {
            if k > elements.len() {
                return Err(format!("{name} is not invertible"));
            }
            power = compose(&power, g, n);
            k += 1;
        }
    }
    Ok(elements)
}

/// The linear span of polynomials, in row echelon form by insertion order: each row is
/// monic and has no term at an earlier row's leading monomial.
struct LinearSpan(Vec<Poly>);

impl LinearSpan {
    fn reduce(&self, p: &Poly) -> Poly {
        let mut p = p.clone();
        for row in &self.0 {
            let (lead, _) = row.leading().expect("rows are nonzero");
            let c = p.coefficient(lead);
            if !c.is_zero() {
                p = p.sub(&row.scale(&c));
            }
        }
        p
    }

    fn insert(&mut self, p: &Poly) {
        let p = self.reduce(p);
        if !p.is_zero() {
            self.0.push(p.monic());
        }
    }
}

/// `f(M x)`.
fn substitute(f: &Poly, m: &Sparse, n: u32, vars: usize) -> Poly {
    let images: Vec<Poly> = m
        .iter()
        .map(|row| {
            row.iter().fold(Poly::zero(n, vars), |acc, (j, c)| {
                acc.add(&Poly::var(n, vars, *j).scale(c))
            })
        })
        .collect();
    f.substitute(&images, vars)
}

/// Every assignment of the subgroup parameters the equations mention.
fn subgroup_choices(
    stmt: &SolveStmt,
    declared: &[(String, String)],
    group: &FinGroup,
) -> Vec<Vec<(String, Vec<u32>)>> {
    fn uses(t: &Term, name: &str) -> bool {
        match t {
            Term::Boundary(h) => h == name,
            Term::Sum(s) => {
                s.inv_card.as_deref() == Some(name) || s.binders.iter().any(|(_, d)| d == name)
            }
            Term::S(a) | Term::T(a) | Term::Ground(a) => uses(a, name),
            Term::Mul(a, b) => uses(a, name) || uses(b, name),
            Term::Label(..) | Term::Vacuum | Term::Unknown(_) => false,
        }
    }
    let used: Vec<&String> = declared
        .iter()
        .filter(|(name, of)| {
            *of == stmt.group
                && (stmt
                    .modulo
                    .iter()
                    .flat_map(|m| &m.generators)
                    .any(|g| match g {
                        Generator::Conjugation(k) => k == name,
                        Generator::Linear { image, .. } => uses(image, name),
                    })
                    || stmt
                        .equations
                        .iter()
                        .any(|p| matches!(p, Prop::Eq(a, b) if uses(a, name) || uses(b, name))))
        })
        .map(|(name, _)| name)
        .collect();
    let all = group.subgroups();
    let mut out = vec![Vec::new()];
    for name in used {
        out = out
            .into_iter()
            .flat_map(|prefix: Vec<(String, Vec<u32>)>| {
                all.iter().map(move |s| {
                    let mut next = prefix.clone();
                    next.push((name.clone(), s.clone()));
                    next
                })
            })
            .collect();
    }
    out
}

/// T-Solve: every generator of the `modulo` action maps each equation into the linear
/// span of the equations, so the action preserves the ideal and permutes the solutions;
/// and the generators generate a finite group of invertible maps.
pub(super) fn check_invariance(
    stmt: &SolveStmt,
    declared: &[(String, String)],
    group: &FinGroup,
) -> Result<(), String> {
    // Every choice of the subgroup parameters the statement uses is checked.
    for subgroups in subgroup_choices(stmt, declared, group) {
        let symbolic = Symbolic {
            stmt,
            group,
            n: field(stmt, group)?,
            subgroups: &subgroups,
        };
        let (n, vars) = (symbolic.n, symbolic.vars());
        let equations = symbolic.equations()?;
        let mut span = LinearSpan(Vec::new());
        for e in &equations {
            span.insert(e);
        }
        for (name, m) in generator_matrices(&symbolic)? {
            if equations
                .iter()
                .any(|e| !span.reduce(&substitute(e, &m, n, vars)).is_zero())
            {
                return Err(format!("{name} does not preserve the equations"));
            }
        }
        action(&symbolic)?;
    }
    Ok(())
}

/// The solutions of a `solve` statement on one instance.
#[derive(Debug, Clone)]
pub struct SolveOutcome {
    pub instance: String,
    /// The subgroup parameters this outcome is for.
    pub subgroups: Vec<(String, Vec<u32>)>,
    pub unknowns: usize,
    pub free_unknowns: usize,
    /// Point solutions as elements of the algebra.
    pub solutions: Vec<RibbonElement>,
    /// Orbits under the `modulo` action (indices into `solutions`).
    pub orbits: Vec<Vec<usize>>,
    /// For each orbit: the subgroup and cocycle class of a constructed boundary `A_H^μ`
    /// in it, if there is one.
    pub known: Vec<Option<(Vec<u32>, Vec<u32>)>>,
    pub complete: bool,
    pub lean_exhaustive: bool,
    /// The largest dimension of a component; `Some(0)` when everything is a point.
    pub dimension: Option<usize>,
    /// Components that are not points over the coefficient field.
    pub unresolved: usize,
    /// Those components one by one, with the `modulo` action on them.
    pub families: Vec<FamilySummary>,
    /// Whether every component is proved irreducible over the coefficient field.
    pub irreducible: bool,
    pub notes: Vec<String>,
}

/// A component of the solution set that is not a point over the coefficient field.
#[derive(Debug, Clone)]
pub struct FamilySummary {
    /// Dimension, degree and what is known about it, in words.
    pub description: String,
    pub dimension: usize,
    /// The orbit of the component under the `modulo` action, numbered from zero.
    pub orbit: usize,
    /// How many of the acting elements map the component to itself.
    pub stabilizer: usize,
    /// How many of those fix every point of the component: the kernel of the induced
    /// action.
    pub kernel: usize,
    /// The order of the group the stabilizer induces on the component, counted in distinct
    /// transformations of the unknowns.
    pub effective: usize,
    /// The dimension of the points fixed by each stabilizing element outside the kernel
    /// (`None`: no point of the component is fixed). Off these loci a point has
    /// stabilizer exactly the kernel.
    pub fixed: Vec<Option<usize>>,
}

fn describe(component: &Component) -> Option<(usize, String, &[Poly])> {
    match component {
        Component::Point(_) => None,
        Component::ClosedPoint {
            degree,
            minimal,
            ideal,
            ..
        } => Some((
            0,
            format!(
                "{degree} points conjugate over Q(ζ), roots of an irreducible polynomial of degree {} in a linear form",
                minimal.degree()
            ),
            ideal,
        )),
        Component::Family {
            dimension,
            degree,
            ideal,
            sheets,
            parametrization,
            ..
        } => {
            let degree = degree.map_or(String::new(), |d| format!(", degree {d}"));
            let shape = match (parametrization, sheets) {
                (Some(p), _) => format!(
                    "polynomial parametrization by {} parameter(s)",
                    p.parameters.len()
                ),
                (None, Some((_, count))) => format!("{count} sheets over its free unknowns"),
                (None, None) => "no parametrization".to_string(),
            };
            Some((
                *dimension,
                format!("irreducible family of dimension {dimension}{degree}; {shape}"),
                ideal,
            ))
        }
        Component::Unresolved {
            dimension,
            points,
            ideal,
        } => {
            let size = points.map_or(String::new(), |k| format!(", {k} points"));
            Some((
                *dimension,
                format!("part of dimension {dimension}{size}, NOT proved irreducible"),
                ideal,
            ))
        }
    }
}

/// Solve one statement on one finite group.
pub fn solve_on(
    stmt: &SolveStmt,
    declared_subgroups: &[(String, String)],
    instance: &str,
    limits: GroebnerLimits,
) -> Result<Vec<SolveOutcome>, String> {
    let group = library::instance(instance)
        .ok_or_else(|| format!("`{instance}` is not a known finite group"))?;
    let n = field(stmt, &group)?;
    let order = group.order;
    let candidates = std::cell::OnceCell::new();
    let clause = stmt
        .modulo
        .as_ref()
        .map_or(String::new(), |m| m.text.clone());
    let mut outcomes = Vec::new();
    for subgroups in subgroup_choices(stmt, declared_subgroups, &group) {
        let symbolic = Symbolic {
            stmt,
            group: &group,
            n,
            subgroups: &subgroups,
        };
        let equations = symbolic.equations()?;
        let unknowns = symbolic.vars();
        let raw = solve(n, unknowns, &equations, limits).map_err(|e| e.to_string())?;
        let points: Vec<&[Cyclotomic]> = raw
            .components
            .iter()
            .filter_map(|c| match c {
                Component::Point(point) => Some(&point[..]),
                _ => None,
            })
            .collect();
        weyl_lean::ribbon::check_points(n, &equations, &points)?;
        let exhaustive =
            weyl_lean::completeness::check(n, unknowns, &equations, &raw, limits.max_reductions)?;
        let solutions: Vec<RibbonElement> = points
            .iter()
            .map(|point| {
                let mut element = RibbonElement::zero(n);
                for (i, c) in point.iter().enumerate() {
                    element.add_term(i as u32 / order, i as u32 % order, c);
                }
                element
            })
            .collect();
        let by = action(&symbolic)?;
        let mut orbit_of: Vec<Option<usize>> = vec![None; points.len()];
        let mut orbits: Vec<Vec<usize>> = Vec::new();
        for i in 0..points.len() {
            if orbit_of[i].is_some() {
                continue;
            }
            // The acting matrices form a group, so one pass over them gives the orbit.
            let mut orbit = Vec::new();
            for m in &by {
                let moved = apply(m, points[i], n);
                let j = points
                    .iter()
                    .position(|p| **p == moved[..])
                    .ok_or_else(|| {
                        format!("the solutions are not closed under `modulo {clause}`")
                    })?;
                if orbit_of[j].is_none() {
                    orbit_of[j] = Some(orbits.len());
                    orbit.push(j);
                }
            }
            orbit.sort_unstable();
            orbits.push(orbit);
        }
        let described: Vec<(usize, String, &[Poly])> =
            raw.components.iter().filter_map(describe).collect();
        let mut families = Vec::new();
        if !described.is_empty() {
            let ideals: Vec<Vec<Poly>> = described
                .iter()
                .map(|(_, _, ideal)| ideal.to_vec())
                .collect();
            let linear = LinearAction {
                matrices: by.iter().map(|m| dense(m, n, unknowns)).collect(),
            };
            let action = weyl_topo::solve::decompose::orbits(n, unknowns, &ideals, &linear, limits)
                .map_err(|e| {
                    format!("the components are not closed under `modulo {clause}`: {e}")
                })?;
            for (i, (dimension, description, _)) in described.iter().enumerate() {
                families.push(FamilySummary {
                    description: description.clone(),
                    dimension: *dimension,
                    orbit: action.orbit_of[i],
                    stabilizer: action.stabilizer[i].len(),
                    kernel: action.kernel[i].len(),
                    effective: action.effective[i],
                    fixed: action.fixed[i].iter().map(|f| f.dimension).collect(),
                });
            }
        }
        // The constructed boundaries live in Q(ζ_exponent), a subfield of Q(ζ_n).
        let mut notes = raw.notes.clone();
        if exhaustive {
            notes.push("Lean checked exhaustiveness in characteristic zero with the stated cyclotomic relations".into());
        }
        let constructed = if solutions.is_empty() {
            &[][..]
        } else {
            match candidates.get_or_init(|| boundary_candidates(&group, stmt.product)) {
                Ok(entries) => entries.as_slice(),
                Err(reason) => {
                    notes.push(format!("boundary comparison unavailable: {reason}"));
                    &[]
                }
            }
        };
        let lifted: Vec<(&Vec<u32>, &Vec<u32>, RibbonElement)> = constructed
            .iter()
            .filter_map(|(subgroup, class, element)| {
                let mut out = RibbonElement::zero(n);
                for (g, h, c) in element.terms() {
                    out.add_term(g, h, &c.embed(n)?);
                }
                Some((subgroup, class, out))
            })
            .collect();
        let known = orbits
            .iter()
            .map(|orbit| {
                lifted.iter().find_map(|(subgroup, class, element)| {
                    // Any conjugate of the constructed element may be the one in the orbit.
                    let hit = (0..order).any(|x| {
                        let moved = element.conjugated(&group, x);
                        orbit.iter().any(|i| solutions[*i] == moved)
                    });
                    hit.then(|| ((*subgroup).clone(), (*class).clone()))
                })
            })
            .collect();
        outcomes.push(SolveOutcome {
            instance: instance.to_string(),
            subgroups,
            unknowns,
            free_unknowns: raw.free_unknowns,
            unresolved: raw.components.len() - solutions.len(),
            families,
            irreducible: raw.irreducible,
            solutions,
            orbits,
            known,
            complete: raw.complete,
            lean_exhaustive: exhaustive,
            dimension: raw.dimension(),
            notes,
        });
    }
    Ok(outcomes)
}

const SOLVE_BUDGET_MSG: &str = "session budget deadline exceeded before exact solving";

pub(super) fn run(
    program: &ExactProgram,
    deadline: Option<std::time::Instant>,
    report: &mut ExactResults,
) {
    for (index, stmt) in program.solves.iter().enumerate() {
        if super::deadline_exceeded(deadline) {
            report.budget_exceeded.push((
                format!("solve {}", stmt.unknown),
                SOLVE_BUDGET_MSG.into(),
            ));
            return;
        }
        if stmt.instances.is_empty() {
            report.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0374,
                    format!(
                        "`solve for {}` has no finite instance of `{}` to solve on",
                        stmt.unknown, stmt.group
                    ),
                )
                .with_primary_label(stmt.span, "here")
                .with_help(format!(
                    "end the statement with `for {} = S₃`, or add a `check … for {} = S₃`",
                    stmt.group, stmt.group
                )),
            );
            continue;
        }
        let mut outcomes = Vec::new();
        for instance in &stmt.instances {
            if super::deadline_exceeded(deadline) {
                if !outcomes.is_empty() {
                    report.solved.push((index, outcomes));
                }
                report.budget_exceeded.push((
                    format!("solve {}", stmt.unknown),
                    SOLVE_BUDGET_MSG.into(),
                ));
                return;
            }
            match solve_on(
                stmt,
                &program.subgroups,
                instance,
                GroebnerLimits::default(),
            ) {
                Ok(found) => {
                    for outcome in &found {
                        if outcome.dimension.is_some_and(|d| d > 0) {
                            report.diagnostics.push(
                                Diagnostic::warning(
                                    DiagCode::W0376,
                                    format!(
                                        "on {instance} the solutions of `solve for {}` include a continuous family of dimension {}",
                                        stmt.unknown,
                                        outcome.dimension.unwrap_or(0)
                                    ),
                                )
                                .with_primary_label(stmt.span, "here")
                                .with_help("if the family is an orbit of a symmetry, state it with `modulo`"),
                            );
                        }
                    }
                    outcomes.extend(found);
                }
                Err(reason) => report.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0374,
                        format!("`solve` failed on {instance}: {reason}"),
                    )
                    .with_primary_label(stmt.span, "here"),
                ),
            }
        }
        report.solved.push((index, outcomes));
    }
}
