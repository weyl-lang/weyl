//! Polynomial system solving over `Q(ζ_n)`.
//!
//! `solve` finds **all** solutions of a system of polynomial equations and says whether
//! the list is complete:
//!
//! 1. **Linear preprocessing.** Every equation of degree one is eliminated exactly, as
//!    often as new ones appear, and the unknowns are replaced by coordinates on the
//!    linear solution space.
//! 2. **Gröbner basis** of what is left, by Buchberger's algorithm in exact arithmetic,
//!    then checked independently (generators and all S-polynomials reduce to zero).
//! 3. **Points.** For a zero-dimensional ideal the solutions are enumerated variable by
//!    variable from the minimal polynomial of each coordinate in the quotient algebra and
//!    its roots in `Q(ζ_n)` ([`roots::roots_in_field`]). Every point is substituted back
//!    into the original equations.
//! 4. **What is not a point** is reported, never dropped: a part of the variety whose
//!    points are not rational over `Q(ζ_n)`, or of positive dimension, is returned as an
//!    [`Component::Unresolved`] with its ideal, dimension and (when finite) its number of
//!    points. Such a part is not decomposed into irreducible components.
//!
//! Gröbner bases are computed through modular images ([`modular`]) and accepted only
//! after an exact check in `Q(ζ_n)`; where that route yields nothing, Buchberger's
//! algorithm runs in exact arithmetic. [`GroebnerLimits`] bounds the work. When a limit
//! is reached the result is an error, not a partial list.

pub mod decompose;
pub mod factor;
pub mod groebner;
pub mod modular;
pub mod poly;
pub mod roots;

use crate::cyclotomic::Cyclotomic;

pub use groebner::{
    GroebnerLimits, PrimeEngine, dimension, groebner_basis, standard_monomials, verify_groebner,
};
pub use modular::{ModularReport, groebner_modular};
pub use poly::{Monomial, Poly};
pub use roots::{Roots, UniPoly, roots_in_field};

/// One part of the solution set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Component {
    /// An isolated solution with coordinates in `Q(ζ_n)`, one value per unknown.
    Point(Vec<Cyclotomic>),
    /// An irreducible component of dimension zero whose points lie outside `Q(ζ_n)`:
    /// `degree` points conjugate over the field, the roots of `minimal` in the value of
    /// the linear form `form`.
    ClosedPoint {
        degree: usize,
        /// A linear form in the original unknowns that separates the points.
        form: Poly,
        /// Its minimal polynomial, irreducible over `Q(ζ_n)`.
        minimal: UniPoly,
        /// Generators of the (maximal) ideal in the original unknowns.
        ideal: Vec<Poly>,
    },
    /// An irreducible component of positive dimension: a continuous family of solutions.
    Family {
        dimension: usize,
        /// The degree of its projective closure, when computed.
        degree: Option<usize>,
        /// Generators of its prime ideal in the original unknowns.
        ideal: Vec<Poly>,
        /// Linear forms that are free on the family, and the number of points of the
        /// family over a general value of them.
        sheets: Option<(Vec<Poly>, usize)>,
        /// When the family is the graph of a polynomial map: the parameters (linear
        /// forms in the original unknowns) and every original unknown as a polynomial
        /// in them.
        parametrization: Option<decompose::Parametrization>,
        /// Why the ideal is prime.
        certificate: String,
    },
    /// A part of the variety that was not proved irreducible; the notes say why.
    Unresolved {
        /// Krull dimension; `0` for finitely many points outside `Q(ζ_n)`.
        dimension: usize,
        /// The number of points over the algebraic closure, when finite.
        points: Option<usize>,
        /// Generators of its ideal in the original unknowns.
        ideal: Vec<Poly>,
    },
}

/// The outcome of [`solve`].
#[derive(Debug, Clone)]
pub struct Solutions {
    pub components: Vec<Component>,
    /// `true` when every solution over the algebraic closure lies in a listed component.
    pub complete: bool,
    /// `true` when every listed component is proved irreducible over `Q(ζ_n)`.
    pub irreducible: bool,
    /// Unknowns left after linear preprocessing.
    pub free_unknowns: usize,
    pub notes: Vec<String>,
}

impl Solutions {
    pub fn points(&self) -> impl Iterator<Item = &Vec<Cyclotomic>> {
        self.components.iter().filter_map(|c| match c {
            Component::Point(p) => Some(p),
            _ => None,
        })
    }

    /// Whether the solution set is exactly a finite list of points over `Q(ζ_n)`.
    pub fn is_finite_and_rational(&self) -> bool {
        self.complete
            && self
                .components
                .iter()
                .all(|c| matches!(c, Component::Point(_)))
    }

    /// The largest dimension among the components; `None` if there is no solution.
    pub fn dimension(&self) -> Option<usize> {
        self.components
            .iter()
            .map(|c| match c {
                Component::Point(_) | Component::ClosedPoint { .. } => 0,
                Component::Family { dimension, .. } | Component::Unresolved { dimension, .. } => {
                    *dimension
                }
            })
            .max()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SolveError {
    #[error("the Gröbner basis computation exceeded its limit of {0} reductions")]
    Limit(usize),
    #[error(
        "an equation has {found} unknowns or lives in Q(ζ_{found_n}); expected {expected} unknowns in Q(ζ_{expected_n})"
    )]
    Shape {
        found: usize,
        found_n: u32,
        expected: usize,
        expected_n: u32,
    },
    #[error("the external Gröbner engine failed: {0}")]
    Engine(String),
    #[error("internal error: {0}")]
    Internal(String),
}

/// Linear preprocessing: `images[i]` expresses unknown `i` through the free unknowns.
struct Linear {
    images: Vec<Poly>,
    rest: Vec<Poly>,
    inconsistent: bool,
}

fn eliminate_linear(n: u32, vars: usize, equations: &[Poly]) -> Linear {
    let mut images: Vec<Poly> = (0..vars).map(|i| Poly::var(n, vars, i)).collect();
    let mut rest: Vec<Poly> = equations.iter().filter(|e| !e.is_zero()).cloned().collect();
    loop {
        if rest.iter().any(|e| e.degree() == 0) {
            return Linear {
                images,
                rest,
                inconsistent: true,
            };
        }
        // The sparsest linear equation, to keep the substitutions small.
        let Some(at) = (0..rest.len())
            .filter(|i| rest[*i].degree() == 1)
            .min_by_key(|i| rest[*i].len())
        else {
            break;
        };
        let equation = rest.swap_remove(at);
        let (pivot_monomial, pivot_coeff) = equation.leading().expect("nonzero");
        let pivot = pivot_monomial
            .0
            .iter()
            .position(|e| *e == 1)
            .expect("degree one");
        // x_pivot = −(equation − c·x_pivot) / c.
        let inv = pivot_coeff.inv().expect("nonzero");
        let mut solved = equation.scale(&-&inv);
        solved.add_term(Monomial::var(vars, pivot), &Cyclotomic::one(n));
        let mut step: Vec<Poly> = (0..vars).map(|i| Poly::var(n, vars, i)).collect();
        step[pivot] = solved;
        let uses = |p: &Poly| p.terms().any(|(m, _)| m.0[pivot] > 0);
        for image in images.iter_mut().filter(|p| uses(p)) {
            *image = image.substitute(&step, vars);
        }
        for e in rest.iter_mut().filter(|p| uses(p)) {
            *e = e.substitute(&step, vars);
        }
        rest.retain(|e| !e.is_zero());
    }
    Linear {
        images,
        rest,
        inconsistent: false,
    }
}

/// The minimal polynomial of the unknown `var` modulo a zero-dimensional ideal.
fn eliminant(basis: &[Poly], n: u32, vars: usize, var: usize) -> UniPoly {
    let standard = standard_monomials(basis, vars);
    let x = Poly::var(n, vars, var);
    // Rows in echelon form: (vector over the standard monomials, combination of powers).
    let mut rows: Vec<(Vec<Cyclotomic>, Vec<Cyclotomic>)> = Vec::new();
    let mut power = Poly::constant(n, vars, Cyclotomic::one(n)).normal_form(basis);
    for k in 0..=standard.len() {
        let mut vector: Vec<Cyclotomic> = standard.iter().map(|m| power.coefficient(m)).collect();
        let mut combo = vec![Cyclotomic::zero(n); k + 1];
        combo[k] = Cyclotomic::one(n);
        for (row, row_combo) in &rows {
            let lead = row
                .iter()
                .position(|c| !c.is_zero())
                .expect("rows are nonzero");
            if vector[lead].is_zero() {
                continue;
            }
            let factor = &vector[lead] * &row[lead].inv().expect("nonzero");
            for (v, r) in vector.iter_mut().zip(row) {
                *v = &*v - &(&factor * r);
            }
            for (c, r) in combo.iter_mut().zip(row_combo) {
                *c = &*c - &(&factor * r);
            }
        }
        if vector.iter().all(Cyclotomic::is_zero) {
            return UniPoly::new(n, combo).monic();
        }
        rows.push((vector, combo));
        power = power.mul(&x).normal_form(basis);
    }
    unreachable!("more powers than the dimension of the quotient are dependent")
}

struct Search<'a> {
    n: u32,
    vars: usize,
    limits: GroebnerLimits,
    images: &'a [Poly],
    /// Old index of every free unknown.
    free: &'a [usize],
    all_vars: usize,
    out: Vec<Component>,
    complete: bool,
    irreducible: bool,
    notes: Vec<String>,
    /// Gröbner bases obtained through modular images: how many, the most primes one
    /// needed, and the primes set aside in all.
    modular: (usize, usize, usize),
    /// Gröbner bases computed by exact arithmetic after the modular route gave none.
    exact: usize,
}

impl Search<'_> {
    /// The reduced Gröbner basis: through modular images where that yields a basis that
    /// passes the exact check, otherwise by exact arithmetic.
    fn basis(&mut self, generators: &[Poly]) -> Result<Vec<Poly>, SolveError> {
        if let Some((basis, report)) =
            groebner_modular(generators, self.limits).map_err(SolveError::Engine)?
        {
            self.modular.0 += 1;
            self.modular.1 = self.modular.1.max(report.primes.len());
            self.modular.2 += report.discarded.len();
            return Ok(basis);
        }
        self.exact += 1;
        let basis = groebner_basis(generators, self.limits)
            .ok_or(SolveError::Limit(self.limits.max_reductions))?;
        verify_groebner(&basis, generators).map_err(SolveError::Internal)?;
        Ok(basis)
    }

    /// The ideal in the original unknowns: the reduced generators re-indexed, plus the
    /// linear relations that were eliminated.
    fn lift_ideal(&self, basis: &[Poly]) -> Vec<Poly> {
        let back: Vec<Poly> = self
            .free
            .iter()
            .map(|old| Poly::var(self.n, self.all_vars, *old))
            .collect();
        let mut out: Vec<Poly> = basis
            .iter()
            .map(|g| g.substitute(&back, self.all_vars))
            .collect();
        for (i, image) in self.images.iter().enumerate() {
            let relation = Poly::var(self.n, self.all_vars, i).sub(image);
            if !relation.is_zero() {
                out.push(relation);
            }
        }
        out
    }

    /// A polynomial in the free unknowns as one in the original unknowns.
    fn lift(&self, f: &Poly) -> Poly {
        let back: Vec<Poly> = self
            .free
            .iter()
            .map(|old| Poly::var(self.n, self.all_vars, *old))
            .collect();
        f.substitute(&back, self.all_vars)
    }

    /// Split the variety of `basis` into irreducible components and record them.
    fn decomposed(&mut self, basis: &[Poly]) -> Result<(), SolveError> {
        let found = decompose::decompose(self.n, self.vars, basis, self.limits)?;
        self.modular.0 += found.modular.0;
        self.modular.1 = self.modular.1.max(found.modular.1);
        self.modular.2 += found.modular.2;
        self.exact += found.exact;
        if let Err(why) = &found.verified {
            self.complete = false;
            self.notes.push(format!(
                "the decomposition into components was not verified: {why}"
            ));
        }
        for piece in found.pieces {
            let ideal = self.lift_ideal(&piece.basis);
            match (&piece.status, piece.dimension) {
                (decompose::Status::Prime(_), 0) if piece.degree == Some(1) => {
                    self.descend(piece.basis, 0)?
                }
                (decompose::Status::Prime(_), 0) => {
                    let (form, minimal) = piece
                        .point
                        .expect("a prime piece of dimension zero has a separating form");
                    self.out.push(Component::ClosedPoint {
                        degree: minimal.degree(),
                        form: self.lift(&form),
                        minimal,
                        ideal,
                    });
                }
                (decompose::Status::Prime(certificate), dimension) => {
                    let parametrization = piece.parametrization.map(|p| {
                        let k = p.parameters.len();
                        // Original unknown i = images[i] evaluated on the free unknowns.
                        let mut by_old = vec![Poly::zero(self.n, k); self.all_vars];
                        for (new, old) in self.free.iter().enumerate() {
                            by_old[*old] = p.unknowns[new].clone();
                        }
                        decompose::Parametrization {
                            parameters: p.parameters.iter().map(|f| self.lift(f)).collect(),
                            unknowns: self
                                .images
                                .iter()
                                .map(|image| image.substitute(&by_old, k))
                                .collect(),
                        }
                    });
                    self.out.push(Component::Family {
                        dimension,
                        degree: piece.degree,
                        ideal,
                        sheets: piece.sheets.map(|s| {
                            (
                                s.independent.iter().map(|f| self.lift(f)).collect(),
                                s.count,
                            )
                        }),
                        parametrization,
                        certificate: certificate.clone(),
                    });
                }
                (decompose::Status::Undecided(why), dimension) => {
                    self.irreducible = false;
                    self.notes.push(format!(
                        "a part of dimension {dimension} was not proved irreducible: {why}"
                    ));
                    self.out.push(Component::Unresolved {
                        dimension,
                        points: if dimension == 0 { piece.degree } else { None },
                        ideal,
                    });
                }
            }
        }
        Ok(())
    }

    /// Enumerate the points of a zero-dimensional ideal whose unknowns before `var` are
    /// already determined by the basis.
    fn descend(&mut self, basis: Vec<Poly>, var: usize) -> Result<(), SolveError> {
        if var == self.vars {
            // Every unknown is pinned: the basis is {x_i − value_i}.
            let mut reduced = Vec::with_capacity(self.vars);
            for i in 0..self.vars {
                let value = Poly::var(self.n, self.vars, i).normal_form(&basis);
                if value.degree() != 0 {
                    return Err(SolveError::Internal(
                        "a pinned unknown is not constant".to_string(),
                    ));
                }
                reduced.push(value.coefficient(&Monomial::one(self.vars)));
            }
            let mut by_old = vec![Cyclotomic::zero(self.n); self.all_vars];
            for (new, old) in self.free.iter().enumerate() {
                by_old[*old] = reduced[new].clone();
            }
            let point: Vec<Cyclotomic> = self
                .images
                .iter()
                .map(|image| image.eval(&by_old))
                .collect();
            self.out.push(Component::Point(point));
            return Ok(());
        }
        let minimal = eliminant(&basis, self.n, self.vars, var);
        let found = roots_in_field(&minimal);
        if !found.complete {
            self.complete = false;
            self.notes.push(format!(
                "could not decide whether a factor of degree {} has roots in Q(ζ_{})",
                found.cofactor.degree(),
                self.n
            ));
        }
        if found.cofactor.degree() > 0 {
            // Points whose coordinate is not in the field: keep them as one component.
            let mut extra = Poly::zero(self.n, self.vars);
            for (k, c) in found.cofactor.coeffs.iter().enumerate() {
                let mut m = Monomial::one(self.vars);
                m.0[var] = k as u16;
                extra.add_term(m, c);
            }
            let mut generators = basis.clone();
            generators.push(extra);
            let sub = self.basis(&generators)?;
            if dimension(&sub, self.vars).is_some() {
                self.decomposed(&sub)?;
            }
        }
        for root in found.roots {
            let mut generators = basis.clone();
            let mut pin = Poly::var(self.n, self.vars, var);
            pin.add_term(Monomial::one(self.vars), &-&root);
            generators.push(pin);
            let sub = self.basis(&generators)?;
            if dimension(&sub, self.vars).is_none() {
                return Err(SolveError::Internal(
                    "a root of the eliminant has no point above it".to_string(),
                ));
            }
            self.descend(sub, var + 1)?;
        }
        Ok(())
    }
}

/// Solve `equations = 0` for `vars` unknowns in `Q(ζ_n)`: all solutions, as the
/// irreducible components of the variety. If a Gröbner basis exceeds `limits`, the
/// search over small supports ([`by_support`]) answers instead, marked incomplete.
pub fn solve(
    n: u32,
    vars: usize,
    equations: &[Poly],
    limits: GroebnerLimits,
) -> Result<Solutions, SolveError> {
    match solve_all(n, vars, equations, limits) {
        Err(SolveError::Limit(limit)) => by_support(n, vars, equations, limits, limit),
        other => other,
    }
}

fn solve_all(
    n: u32,
    vars: usize,
    equations: &[Poly],
    limits: GroebnerLimits,
) -> Result<Solutions, SolveError> {
    for e in equations {
        if e.vars() != vars || e.order() != n {
            return Err(SolveError::Shape {
                found: e.vars(),
                found_n: e.order(),
                expected: vars,
                expected_n: n,
            });
        }
    }
    let linear = eliminate_linear(n, vars, equations);
    let free: Vec<usize> = (0..vars)
        .filter(|i| linear.images[*i] == Poly::var(n, vars, *i))
        .collect();
    if linear.inconsistent {
        return Ok(Solutions {
            components: Vec::new(),
            complete: true,
            irreducible: true,
            free_unknowns: free.len(),
            notes: vec!["the linear equations are inconsistent".to_string()],
        });
    }
    // Re-index the remaining equations by the free unknowns.
    let m = free.len();
    let mut to_new: Vec<Poly> = vec![Poly::zero(n, m); vars];
    for (new, old) in free.iter().enumerate() {
        to_new[*old] = Poly::var(n, m, new);
    }
    let reduced: Vec<Poly> = linear
        .rest
        .iter()
        .map(|e| e.substitute(&to_new, m))
        .collect();
    let mut search = Search {
        n,
        vars: m,
        limits,
        images: &linear.images,
        free: &free,
        all_vars: vars,
        out: Vec::new(),
        complete: true,
        irreducible: true,
        notes: Vec::new(),
        modular: (0, 0, 0),
        exact: 0,
    };
    let basis = search.basis(&reduced)?;
    match dimension(&basis, m) {
        None => {}
        Some(0) => search.descend(basis, 0)?,
        Some(dim) => {
            search.decomposed(&basis)?;
            search.notes.push(format!(
                "the solution set has dimension {dim}: it contains continuous families of solutions"
            ));
        }
    }
    // Every point must satisfy the equations as given, and so must every other component.
    let mut components = std::mem::take(&mut search.out);
    for component in &components {
        match component {
            Component::Point(point) => {
                if let Some(i) = equations.iter().position(|e| !e.eval(point).is_zero()) {
                    return Err(SolveError::Internal(format!(
                        "a solution violates equation {i}"
                    )));
                }
            }
            Component::ClosedPoint { ideal, .. }
            | Component::Family { ideal, .. }
            | Component::Unresolved { ideal, .. } => {
                let basis = search.basis(ideal)?;
                if let Some(i) = equations
                    .iter()
                    .position(|e| !e.normal_form(&basis).is_zero())
                {
                    return Err(SolveError::Internal(format!(
                        "equation {i} does not vanish on a component"
                    )));
                }
            }
        }
        if let Component::Family {
            parametrization: Some(p),
            ..
        } = component
            && let Some(i) = equations
                .iter()
                .position(|e| !e.substitute(&p.unknowns, p.parameters.len()).is_zero())
        {
            return Err(SolveError::Internal(format!(
                "a parametrization violates equation {i}"
            )));
        }
    }
    components.sort_by(|a, b| match (a, b) {
        (Component::Point(x), Component::Point(y)) => x.cmp(y),
        (Component::Point(_), _) => std::cmp::Ordering::Less,
        (_, Component::Point(_)) => std::cmp::Ordering::Greater,
        _ => std::cmp::Ordering::Equal,
    });
    if search.modular.0 > 0 {
        search.notes.push(format!(
            "{} Gröbner bas{} through modular images (at most {} primes each, {} set aside), each verified exactly",
            search.modular.0,
            if search.modular.0 == 1 { "is" } else { "es" },
            search.modular.1,
            search.modular.2
        ));
    }
    if search.exact > 0 {
        search.notes.push(format!(
            "{} Gröbner bas{} by exact arithmetic",
            search.exact,
            if search.exact == 1 { "is" } else { "es" }
        ));
    }
    Ok(Solutions {
        components,
        complete: search.complete,
        irreducible: search.irreducible,
        free_unknowns: m,
        notes: search.notes,
    })
}

/// The most restricted systems the incomplete search solves.
const SUPPORT_SYSTEMS: usize = 96;

/// The fallback when the Gröbner basis of the whole system is out of reach: solve the
/// system restricted to solutions supported on few unknowns (all others zero), for
/// supports of growing size. This is an **incomplete search**: it reports the solutions
/// it finds and says nothing about the others.
fn by_support(
    n: u32,
    vars: usize,
    equations: &[Poly],
    limits: GroebnerLimits,
    limit: usize,
) -> Result<Solutions, SolveError> {
    let mut components: Vec<Component> = Vec::new();
    let mut tried = 0;
    let mut abandoned = 0;
    'sizes: for size in 0..=vars.saturating_sub(1) {
        for support in factor::combinations(vars, size) {
            if tried == SUPPORT_SYSTEMS {
                break 'sizes;
            }
            tried += 1;
            // The unknowns off the support are set to zero; the others keep their place.
            let mut restricted = equations.to_vec();
            restricted.extend(
                (0..vars)
                    .filter(|i| !support.contains(i))
                    .map(|i| Poly::var(n, vars, i)),
            );
            let linear = eliminate_linear(n, vars, &restricted);
            if linear.inconsistent {
                continue;
            }
            let free: Vec<usize> = (0..vars)
                .filter(|i| linear.images[*i] == Poly::var(n, vars, *i))
                .collect();
            let m = free.len();
            let mut to_new: Vec<Poly> = vec![Poly::zero(n, m); vars];
            for (new, old) in free.iter().enumerate() {
                to_new[*old] = Poly::var(n, m, new);
            }
            let reduced: Vec<Poly> = linear
                .rest
                .iter()
                .map(|e| e.substitute(&to_new, m))
                .collect();
            let mut search = Search {
                n,
                vars: m,
                limits,
                images: &linear.images,
                free: &free,
                all_vars: vars,
                out: Vec::new(),
                complete: true,
                irreducible: true,
                notes: Vec::new(),
                modular: (0, 0, 0),
                exact: 0,
            };
            let outcome = search
                .basis(&reduced)
                .and_then(|basis| match dimension(&basis, m) {
                    None => Ok(()),
                    Some(0) => search.descend(basis, 0),
                    Some(_) => search.decomposed(&basis),
                });
            match outcome {
                Ok(()) => {
                    for component in search.out {
                        if !components.contains(&component) {
                            components.push(component);
                        }
                    }
                }
                Err(SolveError::Limit(_)) => abandoned += 1,
                Err(other) => return Err(other),
            }
        }
    }
    for component in &components {
        if let Component::Point(point) = component
            && let Some(i) = equations.iter().position(|e| !e.eval(point).is_zero())
        {
            return Err(SolveError::Internal(format!(
                "a solution violates equation {i}"
            )));
        }
    }
    let irreducible = components
        .iter()
        .all(|c| !matches!(c, Component::Unresolved { .. }));
    Ok(Solutions {
        components,
        complete: false,
        irreducible,
        free_unknowns: vars,
        notes: vec![format!(
            "incomplete search: the Gröbner basis of the full system exceeded {limit} reductions; {tried} systems restricted to small supports were solved instead ({abandoned} abandoned), and solutions outside these supports are not excluded"
        )],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rational::Rational;

    fn c(n: u32, a: i64) -> Cyclotomic {
        Cyclotomic::from_i64(n, a)
    }

    /// Parse-free builder: a list of (coefficient, exponents).
    fn poly(n: u32, vars: usize, terms: &[(i64, &[u16])]) -> Poly {
        let mut out = Poly::zero(n, vars);
        for (coeff, exps) in terms {
            out.add_term(Monomial(exps.to_vec()), &c(n, *coeff));
        }
        out
    }

    #[test]
    fn monomial_order_is_graded_reverse_lexicographic() {
        let m = |e: &[u16]| Monomial(e.to_vec());
        // x0² > x0x1 > x1² > x0x2 > x1x2 > x2² > x0 > x1 > x2 > 1.
        let ordered = [
            m(&[0, 0, 0]),
            m(&[0, 0, 1]),
            m(&[0, 1, 0]),
            m(&[1, 0, 0]),
            m(&[0, 0, 2]),
            m(&[0, 1, 1]),
            m(&[1, 0, 1]),
            m(&[0, 2, 0]),
            m(&[1, 1, 0]),
            m(&[2, 0, 0]),
        ];
        for pair in ordered.windows(2) {
            assert!(pair[0] < pair[1], "{:?} < {:?}", pair[0], pair[1]);
        }
        assert!(m(&[1, 1, 0]).divides(&m(&[2, 1, 3])));
        assert_eq!(m(&[1, 0, 2]).lcm(&m(&[0, 3, 1])), m(&[1, 3, 2]));
    }

    #[test]
    fn a_textbook_groebner_basis() {
        // ⟨x² + y² − 1, x − y⟩: basis {x − y, y² − 1/2}.
        let gens = [
            poly(1, 2, &[(1, &[2, 0]), (1, &[0, 2]), (-1, &[0, 0])]),
            poly(1, 2, &[(1, &[1, 0]), (-1, &[0, 1])]),
        ];
        let basis = groebner_basis(&gens, GroebnerLimits::default()).unwrap();
        verify_groebner(&basis, &gens).unwrap();
        assert_eq!(basis.len(), 2);
        assert_eq!(dimension(&basis, 2), Some(0));
        assert_eq!(standard_monomials(&basis, 2).len(), 2);
        // A wrong "basis" is rejected.
        assert!(verify_groebner(&gens[..1], &gens).is_err());
        // The cyclic-3 system has 6 solutions.
        let cyclic = [
            poly(1, 3, &[(1, &[1, 0, 0]), (1, &[0, 1, 0]), (1, &[0, 0, 1])]),
            poly(1, 3, &[(1, &[1, 1, 0]), (1, &[0, 1, 1]), (1, &[1, 0, 1])]),
            poly(1, 3, &[(1, &[1, 1, 1]), (-1, &[0, 0, 0])]),
        ];
        let basis = groebner_basis(&cyclic, GroebnerLimits::default()).unwrap();
        verify_groebner(&basis, &cyclic).unwrap();
        assert_eq!(standard_monomials(&basis, 3).len(), 6);
        // The unit ideal and a curve.
        let unit = groebner_basis(
            &[
                poly(1, 1, &[(1, &[1])]),
                poly(1, 1, &[(1, &[1]), (1, &[0])]),
            ],
            GroebnerLimits::default(),
        )
        .unwrap();
        assert_eq!(dimension(&unit, 1), None);
        let curve = groebner_basis(
            &[poly(1, 3, &[(1, &[1, 1, 0]), (-1, &[0, 0, 1])])],
            GroebnerLimits::default(),
        )
        .unwrap();
        assert_eq!(dimension(&curve, 3), Some(2));
    }

    #[test]
    fn cyclic_three_roots_need_cube_roots_of_unity() {
        let system = |n| {
            vec![
                poly(n, 3, &[(1, &[1, 0, 0]), (1, &[0, 1, 0]), (1, &[0, 0, 1])]),
                poly(n, 3, &[(1, &[1, 1, 0]), (1, &[0, 1, 1]), (1, &[1, 0, 1])]),
                poly(n, 3, &[(1, &[1, 1, 1]), (-1, &[0, 0, 0])]),
            ]
        };
        // Over Q(ζ₃) all six solutions (permutations of 1, ζ, ζ²) are points.
        let over_z3 = solve(3, 3, &system(3), GroebnerLimits::default()).unwrap();
        assert!(over_z3.is_finite_and_rational());
        assert_eq!(over_z3.points().count(), 6);
        let zeta = Cyclotomic::root(3, 1);
        assert!(
            over_z3
                .points()
                .any(|p| *p == vec![Cyclotomic::one(3), zeta.clone(), zeta.pow(2)])
        );
        // Over Q none of them is rational: three irreducible components, each a pair of
        // conjugate points (one coordinate is 1, the other two are ζ and ζ²).
        let over_q = solve(1, 3, &system(1), GroebnerLimits::default()).unwrap();
        assert!(over_q.complete && over_q.irreducible && !over_q.is_finite_and_rational());
        assert_eq!(over_q.points().count(), 0);
        let degrees: Vec<usize> = over_q
            .components
            .iter()
            .map(|c| match c {
                Component::ClosedPoint {
                    degree, minimal, ..
                } => {
                    assert_eq!(minimal.degree(), *degree);
                    *degree
                }
                other => panic!("unexpected {other:?}"),
            })
            .collect();
        assert_eq!(degrees, [2, 2, 2]);
    }

    #[test]
    fn linear_preprocessing_and_idempotents() {
        // Idempotents of the group algebra of Z₂: a = (a0, a1), a0² + a1² = a0, 2 a0 a1 = a1.
        let eqs = [
            poly(1, 2, &[(1, &[2, 0]), (1, &[0, 2]), (-1, &[1, 0])]),
            poly(1, 2, &[(2, &[1, 1]), (-1, &[0, 1])]),
        ];
        let all = solve(1, 2, &eqs, GroebnerLimits::default()).unwrap();
        assert!(all.is_finite_and_rational());
        let half = Cyclotomic::from_rational(1, Rational::new_i64(1, 2).unwrap());
        let expected = [
            vec![c(1, 0), c(1, 0)],
            vec![c(1, 1), c(1, 0)],
            vec![half.clone(), half.clone()],
            vec![half.clone(), -&half],
        ];
        assert_eq!(all.points().count(), 4);
        for p in &expected {
            assert!(all.points().any(|q| q == p), "{p:?}");
        }
        // With the linear constraint a0 + a1 = 1 only two remain, on one free unknown.
        let mut constrained = eqs.to_vec();
        constrained.push(poly(1, 2, &[(1, &[1, 0]), (1, &[0, 1]), (-1, &[0, 0])]));
        let some = solve(1, 2, &constrained, GroebnerLimits::default()).unwrap();
        assert_eq!(some.free_unknowns, 1);
        assert_eq!(some.points().count(), 2);
        // Inconsistent linear equations: no solutions, and that is complete.
        let none = solve(
            1,
            1,
            &[
                poly(1, 1, &[(1, &[1])]),
                poly(1, 1, &[(1, &[1]), (-1, &[0])]),
            ],
            GroebnerLimits::default(),
        )
        .unwrap();
        assert!(none.complete && none.components.is_empty());
        assert_eq!(none.dimension(), None);
    }

    #[test]
    fn multiple_roots_and_continuous_families_are_reported_honestly() {
        // x² = 0, y² = y: two points, one of them double; each is listed once.
        let double = [
            poly(1, 2, &[(1, &[2, 0])]),
            poly(1, 2, &[(1, &[0, 2]), (-1, &[0, 1])]),
        ];
        let s = solve(1, 2, &double, GroebnerLimits::default()).unwrap();
        assert_eq!(s.points().count(), 2);
        // Rank-one projectors of 2 × 2 matrices form a two-dimensional family.
        // Unknowns a, b, c, d with [[a, b], [c, d]]² = itself and trace 1.
        let eqs = [
            poly(
                1,
                4,
                &[(1, &[2, 0, 0, 0]), (1, &[0, 1, 1, 0]), (-1, &[1, 0, 0, 0])],
            ),
            poly(
                1,
                4,
                &[(1, &[1, 1, 0, 0]), (1, &[0, 1, 0, 1]), (-1, &[0, 1, 0, 0])],
            ),
            poly(
                1,
                4,
                &[(1, &[1, 0, 1, 0]), (1, &[0, 0, 1, 1]), (-1, &[0, 0, 1, 0])],
            ),
            poly(
                1,
                4,
                &[(1, &[0, 1, 1, 0]), (1, &[0, 0, 0, 2]), (-1, &[0, 0, 0, 1])],
            ),
            poly(
                1,
                4,
                &[(1, &[1, 0, 0, 0]), (1, &[0, 0, 0, 1]), (-1, &[0, 0, 0, 0])],
            ),
        ];
        let s = solve(1, 4, &eqs, GroebnerLimits::default()).unwrap();
        assert_eq!(s.dimension(), Some(2));
        assert!(!s.is_finite_and_rational());
        assert!(s.notes.iter().any(|n| n.contains("continuous families")));
        assert!(s.complete && s.irreducible);
        assert_eq!(s.components.len(), 1);
        match &s.components[0] {
            Component::Family {
                dimension: 2,
                degree: Some(2),
                ideal,
                sheets: Some((free, 2)),
                parametrization: None,
                ..
            } => {
                // The ideal is given in the original four unknowns and contains the trace.
                assert!(ideal.iter().all(|g| g.vars() == 4));
                assert_eq!(free.len(), 2);
            }
            other => panic!("unexpected {other:?}"),
        }
        // Idempotent 2 × 2 matrices without the trace condition: the zero matrix, the
        // identity, and the same family of rank-one projectors.
        let s = solve(1, 4, &eqs[..4], GroebnerLimits::default()).unwrap();
        assert!(s.complete && s.irreducible);
        assert_eq!(s.points().count(), 2);
        assert_eq!(
            s.components
                .iter()
                .filter(|c| matches!(
                    c,
                    Component::Family {
                        dimension: 2,
                        degree: Some(2),
                        ..
                    }
                ))
                .count(),
            1
        );
        assert_eq!(s.components.len(), 3);
        // x² + y² = 1 with x = y: two points conjugate over Q, one component of degree 2;
        // over Q(ζ₈) they are two solutions.
        let conjugate = [
            poly(1, 2, &[(1, &[2, 0]), (1, &[0, 2]), (-1, &[0, 0])]),
            poly(1, 2, &[(1, &[1, 0]), (-1, &[0, 1])]),
        ];
        let s = solve(1, 2, &conjugate, GroebnerLimits::default()).unwrap();
        assert!(s.complete && s.irreducible && !s.is_finite_and_rational());
        match &s.components[..] {
            [
                Component::ClosedPoint {
                    degree: 2,
                    minimal,
                    ideal,
                    ..
                },
            ] => {
                assert_eq!(minimal.degree(), 2);
                assert!(ideal.iter().all(|g| g.vars() == 2));
            }
            other => panic!("unexpected {other:?}"),
        }
        let over8: Vec<Poly> = [
            poly(8, 2, &[(1, &[2, 0]), (1, &[0, 2]), (-1, &[0, 0])]),
            poly(8, 2, &[(1, &[1, 0]), (-1, &[0, 1])]),
        ]
        .to_vec();
        assert_eq!(
            solve(8, 2, &over8, GroebnerLimits::default())
                .unwrap()
                .points()
                .count(),
            2
        );
        // x y = 0, y z = 0, y² = y: the point (0, 1, 0) and the plane y = 0, which comes
        // with its parametrization.
        let planes = [
            poly(1, 3, &[(1, &[1, 1, 0])]),
            poly(1, 3, &[(1, &[0, 1, 1])]),
            poly(1, 3, &[(1, &[0, 2, 0]), (-1, &[0, 1, 0])]),
        ];
        let s = solve(1, 3, &planes, GroebnerLimits::default()).unwrap();
        assert!(s.complete && s.irreducible);
        match &s.components[..] {
            [
                Component::Point(point),
                Component::Family {
                    dimension: 2,
                    degree: Some(1),
                    parametrization: Some(p),
                    ..
                },
            ] => {
                assert_eq!(*point, [c(1, 0), c(1, 1), c(1, 0)]);
                assert_eq!(p.parameters, [Poly::var(1, 3, 0), Poly::var(1, 3, 2)]);
                assert_eq!(
                    p.unknowns,
                    [Poly::var(1, 2, 0), Poly::zero(1, 2), Poly::var(1, 2, 1)]
                );
            }
            other => panic!("unexpected {other:?}"),
        }
        // The search over small supports on the idempotent matrices: it finds the zero
        // matrix, the identity, diag(1, 0), diag(0, 1) and lines of projectors such as
        // [[1, b], [0, 0]], and it never claims to be complete.
        let partial = by_support(1, 4, &eqs[..4], GroebnerLimits::default(), 0).unwrap();
        assert!(!partial.complete);
        let unit = |entries: [i64; 4]| entries.iter().map(|x| c(1, *x)).collect::<Vec<_>>();
        for matrix in [[0, 0, 0, 0], [1, 0, 0, 1], [1, 0, 0, 0], [0, 0, 0, 1]] {
            assert!(partial.points().any(|p| *p == unit(matrix)), "{matrix:?}");
        }
        assert!(partial.components.iter().any(|c| matches!(
            c,
            Component::Family {
                dimension: 1,
                parametrization: Some(_),
                ..
            }
        )));
        // When the Gröbner basis is out of reach the search over small supports takes
        // over and says that it is incomplete.
        let tiny = GroebnerLimits {
            max_reductions: 0,
            ..GroebnerLimits::default()
        };
        let cyclic = [
            poly(1, 3, &[(1, &[1, 0, 0]), (1, &[0, 1, 0]), (1, &[0, 0, 1])]),
            poly(1, 3, &[(1, &[1, 1, 0]), (1, &[0, 1, 1]), (1, &[1, 0, 1])]),
            poly(1, 3, &[(1, &[1, 1, 1]), (-1, &[0, 0, 0])]),
        ];
        let partial = solve(1, 3, &cyclic, tiny).unwrap();
        assert!(!partial.complete);
        assert!(
            partial
                .notes
                .iter()
                .any(|n| n.starts_with("incomplete search"))
        );
        assert!(matches!(
            solve(2, 3, &cyclic, tiny),
            Err(SolveError::Shape { .. })
        ));
    }
}
