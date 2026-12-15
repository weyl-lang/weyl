//! Gapped boundaries of `D(G)` by solving the consistency conditions.
//!
//! The unknown is a general element `A = Σ a[g,h] F[g,h]` of the whole ribbon algebra,
//! `|G|²` coefficients in `Q(ζ_n)`. The four conditions `A² = A`, `A Ω = Ω`, `S[A] = A`,
//! `T[A] = A` are handed to [`weyl_num::solve`] as they stand: the solver eliminates the
//! linear ones and solves the quadratic rest. Conjugation by `G` acts on the solutions;
//! it is applied **after** solving, to sort the solutions into orbits. Restricting to
//! conjugation-invariant elements beforehand would lose solutions: the three `Z₂`
//! boundaries of `D(S₃)` form one orbit, none of them invariant.

use weyl_num::solve::{Component, GroebnerLimits, Monomial, Poly, Solutions, solve};
use weyl_num::{Cyclotomic, Rational};

use crate::cohomology::SecondCohomology;
use crate::group::FinGroup;
use crate::ribbon::{RibbonElement, RibbonProduct};

/// The consistency conditions as polynomial equations in the unknowns `a[g,h]`, numbered
/// `g·|G| + h`.
pub fn boundary_equations(group: &FinGroup, n: u32) -> Vec<Poly> {
    let order = group.order;
    let vars = (order * order) as usize;
    let index = |g: u32, h: u32| (g * order + h) as usize;
    let one = Cyclotomic::one(n);
    let minus = Cyclotomic::from_i64(n, -1);
    let var = |g: u32, h: u32| Monomial::var(vars, index(g, h));
    let mut equations = Vec::new();
    for g in 0..order {
        for h in 0..order {
            // T: the coefficient of F[g, gh] in T[A] is a[g, h].
            let mut t = Poly::zero(n, vars);
            t.add_term(var(g, group.multiply(g, h)), &one);
            t.add_term(var(g, h), &minus);
            equations.push(t);
            // S: the coefficient of F[h, g⁻¹] in S[A] is a[g, h].
            let mut s = Poly::zero(n, vars);
            s.add_term(var(h, group.inverse(g)), &one);
            s.add_term(var(g, h), &minus);
            equations.push(s);
            // A² = A: Σ_{h₁ h₂ = h} a[g, h₁] a[g, h₂] = a[g, h].
            let mut idempotent = Poly::zero(n, vars);
            for h1 in 0..order {
                let h2 = group.multiply(group.inverse(h1), h);
                idempotent.add_term(var(g, h1).mul(&var(g, h2)), &one);
            }
            idempotent.add_term(var(g, h), &minus);
            equations.push(idempotent);
        }
    }
    // A Ω = Ω: only the flux-free row of A meets Ω, and Σ_h a[1, h] = 1.
    let mut vacuum = Poly::zero(n, vars);
    for h in 0..order {
        vacuum.add_term(var(0, h), &one);
    }
    vacuum.add_term(Monomial::one(vars), &minus);
    equations.push(vacuum);
    equations
}

/// A solved boundary problem.
#[derive(Debug, Clone)]
pub struct BoundarySolutions {
    /// The solver's raw answer.
    pub raw: Solutions,
    /// One ribbon element for each point solution.
    pub elements: Vec<RibbonElement>,
    /// The solutions sorted into orbits under conjugation by `G` (indices into
    /// `elements`), each orbit sorted, orbits ordered by their first member.
    pub orbits: Vec<Vec<usize>>,
}

impl BoundarySolutions {
    /// One representative of every orbit.
    pub fn representatives(&self) -> impl Iterator<Item = &RibbonElement> {
        self.orbits.iter().map(|orbit| &self.elements[orbit[0]])
    }

    /// Whether the conditions have finitely many solutions, all found.
    pub fn is_complete(&self) -> bool {
        self.raw.is_finite_and_rational()
    }
}

/// Solve the consistency conditions of `D(G)` in the whole ribbon algebra.
pub fn solve_boundary(
    group: &FinGroup,
    limits: GroebnerLimits,
) -> Result<BoundarySolutions, String> {
    let n = group.exponent();
    let order = group.order;
    let equations = boundary_equations(group, n);
    let raw = solve(n, (order * order) as usize, &equations, limits).map_err(|e| e.to_string())?;
    let mut elements = Vec::new();
    for component in &raw.components {
        if let Component::Point(point) = component {
            let mut element = RibbonElement::zero(n);
            for (i, c) in point.iter().enumerate() {
                element.add_term(i as u32 / order, i as u32 % order, c);
            }
            // The solver verified the equations; verify the algebraic statement too.
            element
                .check_boundary(group)
                .map_err(|e| format!("a solution fails the boundary conditions: {e:?}"))?;
            elements.push(element);
        }
    }
    let mut orbit_of: Vec<Option<usize>> = vec![None; elements.len()];
    let mut orbits: Vec<Vec<usize>> = Vec::new();
    for i in 0..elements.len() {
        if orbit_of[i].is_some() {
            continue;
        }
        let mut orbit = Vec::new();
        for x in 0..order {
            let moved = elements[i].conjugated(group, x);
            let j = elements
                .iter()
                .position(|e| *e == moved)
                .ok_or("the solution set is not closed under conjugation")?;
            if orbit_of[j].is_none() {
                orbit_of[j] = Some(orbits.len());
                orbit.push(j);
            }
        }
        orbit.sort_unstable();
        orbits.push(orbit);
    }
    Ok(BoundarySolutions {
        raw,
        elements,
        orbits,
    })
}

/// A subgroup (sorted elements), a cohomology class on it, and the element `A_H^μ`.
pub type ConstructedBoundary = (Vec<u32>, Vec<u32>, RibbonElement);

/// The known solutions `A_H^μ`: every subgroup class with the trivial cocycle, and every
/// abelian subgroup class with every cocycle class.
pub fn constructed_boundaries(group: &FinGroup) -> Result<Vec<ConstructedBoundary>, String> {
    boundary_candidates(group, RibbonProduct::Fixed)
}

pub fn boundary_candidates(
    group: &FinGroup,
    product: RibbonProduct,
) -> Result<Vec<ConstructedBoundary>, String> {
    let n = group.exponent();
    let mut out = Vec::new();
    for subgroup in group.subgroup_classes() {
        let h = group.subgroup(&subgroup);
        let cohomology = SecondCohomology::compute(&h)?;
        for class in cohomology.classes() {
            let trivial = class.iter().all(|k| *k == 0);
            if product == RibbonProduct::Fixed && !trivial && !h.is_abelian() {
                // Theorem V.7 covers abelian subgroups only.
                continue;
            }
            let element = RibbonElement::weighted_boundary(
                n,
                &subgroup,
                &cohomology.cocycle(&class),
                |g, t| product.source(&h, g, t),
            )
            .ok_or("a cocycle value outside the coefficient field")?;
            out.push((subgroup.clone(), class, element));
        }
    }
    Ok(out)
}

/// `1/|G|`-free helper for tests and reports: the coefficient of `F[g,h]` as a rational,
/// if it is one.
pub fn rational_coefficient(element: &RibbonElement, g: u32, h: u32) -> Option<Rational> {
    element.coefficient(g, h).as_rational()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn twisted_dihedral_transport_is_a_projector_with_ground_symmetry() {
        let group = FinGroup::dihedral(4);
        let (_, _, p) = boundary_candidates(&group, RibbonProduct::Endpoint)
            .unwrap()
            .into_iter()
            .find(|(h, class, _)| h.len() == group.order as usize && class.iter().any(|x| *x != 0))
            .unwrap();
        assert_eq!(p.compose(&p, &group, RibbonProduct::Endpoint), p);
        assert_ne!(p.mul(&p, &group), p);
        let ground = p.ground(&group);
        assert_eq!(ground.s(&group), ground);
        assert_eq!(p.t(&group), p);
    }

    fn z2z2() -> FinGroup {
        FinGroup::direct_product(&FinGroup::cyclic(2), &FinGroup::cyclic(2))
    }

    /// Every orbit of solutions contains exactly one constructed boundary, and conversely.
    fn check(group: &FinGroup, expected: usize) -> BoundarySolutions {
        let solved = solve_boundary(group, GroebnerLimits::default()).unwrap();
        assert!(
            solved.is_complete(),
            "{}: {:?}",
            group.name,
            solved.raw.notes
        );
        assert_eq!(solved.orbits.len(), expected, "{}", group.name);
        let constructed = constructed_boundaries(group).unwrap();
        assert_eq!(constructed.len(), expected, "{}", group.name);
        let mut matched = vec![false; solved.orbits.len()];
        for (subgroup, class, element) in &constructed {
            let at = solved
                .orbits
                .iter()
                .position(|orbit| orbit.iter().any(|i| solved.elements[*i] == *element))
                .unwrap_or_else(|| {
                    panic!(
                        "{}: ({subgroup:?}, {class:?}) is not among the solutions",
                        group.name
                    )
                });
            assert!(!matched[at], "two constructed boundaries in one orbit");
            matched[at] = true;
            // The orbit is the set of conjugates of the subgroup.
            let conjugates: std::collections::BTreeSet<Vec<u32>> = (0..group.order)
                .map(|x| group.conjugate_subgroup(subgroup, x))
                .collect();
            assert_eq!(solved.orbits[at].len(), conjugates.len());
        }
        assert!(matched.iter().all(|m| *m));
        solved
    }

    #[test]
    fn the_double_of_z2_has_two_boundaries() {
        let solved = check(&FinGroup::cyclic(2), 2);
        assert_eq!(solved.elements.len(), 2);
        // Four unknowns, three linear orbits, one fixed by the vacuum condition.
        assert!(solved.raw.free_unknowns <= 1);
    }

    #[test]
    fn the_double_of_z2_x_z2_has_six_boundaries() {
        let solved = check(&z2z2(), 6);
        assert_eq!(solved.elements.len(), 6);
    }

    #[test]
    fn the_double_of_s3_has_four_boundaries_in_six_solutions() {
        let solved = check(&FinGroup::symmetric(3), 4);
        // The Z₂ boundary comes three times, once for each conjugate subgroup.
        assert_eq!(solved.elements.len(), 6);
        let sizes: Vec<usize> = solved.orbits.iter().map(Vec::len).collect();
        assert_eq!(sizes.iter().filter(|s| **s == 3).count(), 1);
        assert_eq!(sizes.iter().filter(|s| **s == 1).count(), 3);
    }

    #[test]
    fn the_double_of_z3_and_z4() {
        // Subgroups only: 2 and 3 boundaries.
        check(&FinGroup::cyclic(3), 2);
        check(&FinGroup::cyclic(4), 3);
    }

    #[test]
    fn the_equations_are_the_four_conditions() {
        let g = FinGroup::symmetric(3);
        let n = g.exponent();
        let equations = boundary_equations(&g, n);
        assert_eq!(equations.len(), 3 * 36 + 1);
        // Each constructed boundary is a zero of all of them; a perturbed one is not.
        for (_, _, element) in constructed_boundaries(&g).unwrap() {
            let point: Vec<Cyclotomic> = (0..36u32)
                .map(|i| element.coefficient(i / 6, i % 6))
                .collect();
            assert!(equations.iter().all(|e| e.eval(&point).is_zero()));
            let mut wrong = point.clone();
            wrong[7] = &wrong[7] + &Cyclotomic::one(n);
            assert!(equations.iter().any(|e| !e.eval(&wrong).is_zero()));
            assert!(rational_coefficient(&element, 0, 0).is_some());
        }
    }
}

#[cfg(test)]
mod research {
    //! Not a pass condition. These print what the solver finds
    //! for groups beyond the acceptance set, next to the (H, ω) count.
    use super::*;
    use crate::double::QuantumDouble;

    fn report(group: FinGroup) {
        let start = std::time::Instant::now();
        let enumerated = QuantumDouble::new(group.clone())
            .unwrap()
            .lagrangian_algebras()
            .unwrap()
            .len();
        let constructed = constructed_boundaries(&group).unwrap();
        match solve_boundary(&group, GroebnerLimits::default()) {
            Ok(solved) => {
                let covered = constructed
                    .iter()
                    .filter(|(_, _, e)| solved.elements.contains(e))
                    .count();
                eprintln!(
                    "{}: (H, ω) pairs {enumerated}; solve: {} points in {} orbits, free unknowns {}, \
                     complete {}, dimension {:?}; constructed A_H^μ found among the points: {covered}/{}; \
                     notes {:?}; {:.1?}",
                    group.name,
                    solved.elements.len(),
                    solved.orbits.len(),
                    solved.raw.free_unknowns,
                    solved.raw.complete,
                    solved.raw.dimension(),
                    constructed.len(),
                    solved.raw.notes,
                    start.elapsed()
                );
            }
            Err(e) => eprintln!(
                "{}: (H, ω) pairs {enumerated}; solve failed: {e}",
                group.name
            ),
        }
    }

    #[test]
    #[ignore = "research report, not a pass condition"]
    fn solutions_beyond_the_acceptance_set() {
        report(FinGroup::cyclic(6));
        report(FinGroup::direct_product(
            &FinGroup::cyclic(3),
            &FinGroup::cyclic(3),
        ));
        report(FinGroup::quaternion());
        report(FinGroup::dihedral(4));
        report(FinGroup::alternating(4));
    }
}
