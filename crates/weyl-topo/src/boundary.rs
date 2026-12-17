//! Scalar ribbon consistency equations for `D(G)` and their relation to boundary labels.
//!
//! The unknown is a general element `A = Σ a[g,h] F[g,h]` of the whole ribbon algebra,
//! `|G|²` coefficients in `Q(ζ_n)`. The four conditions `A² = A`, `A Ω = Ω`, `S[A] = A`,
//! `T[A] = A` are handed to [`weyl_num::solve`] as they stand: the solver eliminates the
//! linear ones and solves the quadratic rest. Conjugation by `G` acts on the solutions;
//! it is applied **after** solving, to sort the solutions into orbits. Restricting to
//! conjugation-invariant elements beforehand would lose solutions: the three `Z₂`
//! boundaries of `D(S₃)` form one orbit, none of them invariant.

use std::collections::{BTreeMap, BTreeSet};

use weyl_num::solve::{Component, GroebnerLimits, Monomial, Poly, Solutions, solve};
use weyl_num::{Cyclotomic, Rational};

use crate::cohomology::{Cocycle, SecondCohomology};
use crate::double::{LagrangianAlgebra, QuantumDouble};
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

/// One simultaneous G-conjugacy orbit of scalar fixed-flux solutions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RibbonBoundaryOrbit {
    /// Sorted ambient elements of the chosen subgroup H.
    pub subgroup: Vec<u32>,
    /// Least full table in the normalizer orbit, in row-major subgroup order.
    /// The coefficient at local indices (i, j) is `ζ_n^(beta[i·|H|+j]) / |H|`, with `n = exp(G)`.
    pub beta: Vec<u32>,
    pub element: RibbonElement,
    /// Number of distinct ribbon elements in the ambient orbit.
    pub orbit_size: usize,
}

/// A matching pair of indices in a [`BoundaryCorrespondence`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundaryMatch {
    pub ribbon: usize,
    pub lagrangian: usize,
    /// Least ambient x in N_G(H) for which β(x⁻¹ax, x⁻¹bx) agrees with the
    /// label's commutator phase on every commuting pair (a, b) in H.
    pub conjugator: u32,
}

/// The two enumerations and their relation, including labels with empty fibers.
#[derive(Debug, Clone)]
pub struct BoundaryCorrespondence {
    pub ribbons: Vec<RibbonBoundaryOrbit>,
    pub lagrangians: Vec<LagrangianAlgebra>,
    pub matches: Vec<BoundaryMatch>,
}

impl BoundaryCorrespondence {
    pub fn ribbons_for_lagrangian(
        &self,
        lagrangian: usize,
    ) -> impl Iterator<Item = &BoundaryMatch> {
        self.matches
            .iter()
            .filter(move |m| m.lagrangian == lagrangian)
    }

    pub fn lagrangians_for_ribbon(&self, ribbon: usize) -> impl Iterator<Item = &BoundaryMatch> {
        self.matches.iter().filter(move |m| m.ribbon == ribbon)
    }
}

// Number H/[H,H] by the least element in each coset, so q(1) has index zero.
fn abelianization(h: &FinGroup) -> Result<(FinGroup, Vec<u32>), String> {
    if h.is_abelian() {
        return Ok((h.clone(), (0..h.order).collect()));
    }
    let mut commutators = BTreeSet::new();
    for a in 0..h.order {
        for b in 0..h.order {
            commutators.insert(h.multiply(h.conjugate(b, a), h.inverse(b)));
        }
    }
    let generators: Vec<_> = commutators.into_iter().collect();
    let derived = h.subgroup_generated_by(&generators);
    let reps = h.left_cosets(&derived);
    let mut q = vec![0; h.order as usize];
    for (i, &a) in reps.iter().enumerate() {
        for &d in &derived {
            q[h.multiply(a, d) as usize] = i as u32;
        }
    }
    let table: Vec<Vec<u32>> = reps
        .iter()
        .map(|&a| reps.iter().map(|&b| q[h.multiply(a, b) as usize]).collect())
        .collect();
    let quotient = FinGroup::from_table(format!("{}_ab", h.name), &table)
        .ok_or("invalid abelianization table")?;
    Ok((quotient, q))
}

fn phase_exponent(mu: &Cocycle, n: u32, i: usize, j: usize) -> Result<u32, String> {
    let den = u64::from(mu.den);
    let scaled = u64::from(n) * u64::from(mu.commutator_phase(i as u32, j as u32));
    if !scaled.is_multiple_of(den) {
        return Err(format!("phase at ({i}, {j}) is not an {n}th root"));
    }
    // commutator_phase is reduced modulo den, so the quotient is less than n.
    Ok((scaled / den) as u32)
}

// Each x in ambient order, paired with the permutation a ↦ x⁻¹ax in local indices.
fn normalizer_action(group: &FinGroup, subgroup: &[u32]) -> Vec<(u32, Vec<usize>)> {
    group
        .normalizer(subgroup)
        .into_iter()
        .map(|x| {
            let inverse = group.inverse(x);
            let perm = subgroup
                .iter()
                .map(|&a| {
                    let image = group.conjugate(a, inverse);
                    subgroup.binary_search(&image).expect("x normalizes H")
                })
                .collect();
            (x, perm)
        })
        .collect()
}

fn moved_table(beta: &[u32], perm: &[usize], pairs: &[(usize, usize)]) -> Vec<u32> {
    pairs
        .iter()
        .map(|&(i, j)| beta[perm[i] * perm.len() + perm[j]])
        .collect()
}

fn local_pairs(size: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..size).flat_map(move |i| (0..size).map(move |j| (i, j)))
}

fn subgroup_orbits(
    group: &FinGroup,
    subgroup: &[u32],
    n: u32,
) -> Result<Vec<RibbonBoundaryOrbit>, String> {
    let h = group.subgroup(subgroup);
    let (h_ab, q) = abelianization(&h)?;
    let cohomology = SecondCohomology::compute(&h_ab)?;
    let action = normalizer_action(group, subgroup);
    let index = group.order as usize / action.len();
    let pairs: Vec<_> = local_pairs(subgroup.len()).collect();
    let mut out = Vec::new();
    for class in cohomology.classes() {
        let mu = cohomology.cocycle(&class);
        // Cocycle::pullback preserves the order. Inflation uses the order of H.
        let inflated = Cocycle {
            order: h.order,
            den: mu.den,
            values: pairs.iter().map(|&(i, j)| mu.value(q[i], q[j])).collect(),
        };
        let beta: Vec<u32> = pairs
            .iter()
            .map(|&(i, j)| phase_exponent(&inflated, n, i, j))
            .collect::<Result<_, _>>()?;
        let orbit: BTreeSet<_> = action
            .iter()
            .map(|(_, perm)| moved_table(&beta, perm, &pairs))
            .collect();
        // On the abelianization each alternating form occurs in exactly one class.
        if orbit.first() != Some(&beta) {
            continue;
        }
        let element = RibbonElement::boundary(n, subgroup, &inflated)
            .ok_or("a ribbon phase lies outside the coefficient field")?;
        out.push(RibbonBoundaryOrbit {
            subgroup: subgroup.to_vec(),
            beta,
            element,
            orbit_size: index * orbit.len(),
        });
    }
    Ok(out)
}

/// Enumerate scalar solutions directly using alternating forms on H_ab.
/// See `Twisted.lean`, `consistent_iff_twisted` and `AltBichar.descend`.
pub fn ribbon_boundary_orbits(group: &FinGroup) -> Result<Vec<RibbonBoundaryOrbit>, String> {
    if !group.validate() {
        return Err(format!("{} is not a group", group.name));
    }
    let n = group.exponent();
    let mut ribbons = Vec::new();
    for subgroup in group.subgroup_classes() {
        ribbons.extend(subgroup_orbits(group, &subgroup, n)?);
    }
    Ok(ribbons)
}

fn signature_matches(
    ribbon: usize,
    beta: &[u32],
    action: &[(u32, Vec<usize>)],
    commuting: &[(usize, usize)],
    labels: &[(usize, Vec<u32>)],
) -> Vec<BoundaryMatch> {
    let mut witnesses = BTreeMap::new();
    // normalizer_action visits x in increasing order, so the first witness is least.
    for (x, perm) in action {
        let signature = moved_table(beta, perm, commuting);
        witnesses.entry(signature).or_insert(*x);
    }
    // Keep distinct labels even when they have identical commuting-pair data.
    let mut matches = Vec::new();
    for (lagrangian, signature) in labels {
        if let Some(&conjugator) = witnesses.get(signature) {
            matches.push(BoundaryMatch {
                ribbon,
                lagrangian: *lagrangian,
                conjugator,
            });
        }
    }
    matches
}

/// Compare phases on commuting pairs as in `Twisted.lean`, `label_iff_abelianization`.
/// Both enumerations use [`FinGroup::subgroup_classes`], so only the normalizer
/// remains to act on each common support. Phases use the flux-first order of `double.rs`.
pub fn boundary_correspondence(double: &QuantumDouble) -> Result<BoundaryCorrespondence, String> {
    let group = &double.group;
    let ribbons = ribbon_boundary_orbits(group)?;
    let lagrangians = double.lagrangian_algebras()?;
    let mut matches = Vec::new();
    let mut start = 0;
    for block in ribbons.chunk_by(|a, b| a.subgroup == b.subgroup) {
        let subgroup = &block[0].subgroup;
        let action = normalizer_action(group, subgroup);
        let commuting: Vec<_> = local_pairs(subgroup.len())
            .filter(|&(i, j)| group.commute(subgroup[i], subgroup[j]))
            .collect();
        let mut labels = Vec::new();
        for (index, algebra) in lagrangians.iter().enumerate() {
            if &algebra.subgroup == subgroup {
                let signature = commuting
                    .iter()
                    .map(|&(i, j)| phase_exponent(&algebra.cocycle, double.n, i, j))
                    .collect::<Result<Vec<_>, _>>()?;
                labels.push((index, signature));
            }
        }
        for (offset, orbit) in block.iter().enumerate() {
            matches.extend(signature_matches(
                start + offset,
                &orbit.beta,
                &action,
                &commuting,
                &labels,
            ));
        }
        start += block.len();
    }
    Ok(BoundaryCorrespondence {
        ribbons,
        lagrangians,
        matches,
    })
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
        check_direct(group, &solved);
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

    fn correspondence(group: &FinGroup) -> BoundaryCorrespondence {
        let double = QuantumDouble::new(group.clone()).unwrap();
        let result = boundary_correspondence(&double).unwrap();
        for orbit in &result.ribbons {
            assert_eq!(orbit.element.check_boundary(group), Ok(()));
        }
        result
    }

    fn check_bijection(result: &BoundaryCorrespondence, expected: usize) {
        assert_eq!(result.ribbons.len(), expected);
        assert_eq!(result.lagrangians.len(), expected);
        assert_eq!(result.matches.len(), expected);
        for i in 0..expected {
            assert_eq!(result.lagrangians_for_ribbon(i).count(), 1);
            assert_eq!(result.ribbons_for_lagrangian(i).count(), 1);
        }
    }

    // Reuse the five complete Gröbner runs in check. Compare actual elements, since
    // the two enumerations can choose different representatives and orbit orderings.
    fn check_direct(group: &FinGroup, solved: &BoundarySolutions) {
        let result = correspondence(group);
        check_bijection(&result, solved.orbits.len());
        let mut seen = BTreeSet::new();
        for orbit in &result.ribbons {
            let at = solved
                .orbits
                .iter()
                .position(|indices| indices.iter().any(|&i| solved.elements[i] == orbit.element))
                .unwrap();
            assert!(seen.insert(at));
            let indices = &solved.orbits[at];
            assert_eq!(orbit.orbit_size, indices.len());
            for x in 0..group.order {
                let moved = orbit.element.conjugated(group, x);
                assert!(indices.iter().any(|&i| solved.elements[i] == moved));
            }
        }
        assert_eq!(seen.len(), solved.orbits.len());
    }

    #[test]
    fn trivial_group_has_one_scalar_solution() {
        let result = correspondence(&FinGroup::cyclic(1));
        check_bijection(&result, 1);
        assert_eq!(result.ribbons[0].beta, [0]);
        assert_eq!(result.ribbons[0].orbit_size, 1);
    }

    #[test]
    fn quaternion_full_support_solutions_agree_only_on_commuting_pairs() {
        let group = FinGroup::quaternion();
        let result = correspondence(&group);
        assert_eq!(result.ribbons.len(), 7);
        assert_eq!(result.lagrangians.len(), 6);
        let fibers: Vec<_> = (0..6)
            .map(|i| result.ribbons_for_lagrangian(i).count())
            .collect();
        assert_eq!(fibers, [1, 1, 1, 1, 1, 2]);
        let full: Vec<_> = result
            .ribbons_for_lagrangian(5)
            .map(|m| &result.ribbons[m.ribbon])
            .collect();
        for orbit in &full {
            assert_eq!(orbit.subgroup.len(), 8);
            let trivial = orbit.beta.iter().all(|&v| v == 0);
            for a in 0..8 {
                for b in 0..8 {
                    let sign = if trivial || group.commute(a, b) {
                        1
                    } else {
                        -1
                    };
                    assert_eq!(
                        rational_coefficient(&orbit.element, a, b),
                        Some(Rational::new_i64(sign, 8).unwrap())
                    );
                }
            }
        }
        assert_ne!(full[0].element, full[1].element);
        assert_eq!(
            full[0].element.ground(&group),
            full[1].element.ground(&group)
        );
    }

    #[test]
    fn dihedral_equal_counts_hide_an_empty_fiber() {
        let group = FinGroup::dihedral(4);
        let result = correspondence(&group);
        assert_eq!(result.ribbons.len(), 11);
        assert_eq!(result.lagrangians.len(), 11);
        let points: usize = result.ribbons.iter().map(|o| o.orbit_size).sum();
        assert_eq!(points, 13);

        // The commuting pair in Twisted.lean, no_extension. The full subgroup
        // uses the ambient numbering, and z = r² dies in the abelianization.
        let r = (0..8).find(|&a| group.element_order(a) == 4).unwrap();
        let s = (0..8).find(|&a| !group.commute(a, r)).unwrap();
        let z = group.multiply(r, r);
        assert!(group.commute(s, z));
        let mut proper = 0;
        let mut full = Vec::new();
        for (i, label) in result.lagrangians.iter().enumerate() {
            let count = result.ribbons_for_lagrangian(i).count();
            if label.subgroup.len() != 8 {
                assert_eq!(count, 1);
                proper += 1;
                continue;
            }
            let mu = &label.cocycle;
            let phase = phase_exponent(mu, group.exponent(), s as usize, z as usize).unwrap();
            full.push((label.class.iter().all(|&v| v == 0), count, phase));
        }
        assert_eq!(proper, 9);
        assert_eq!(full, [(true, 2, 0), (false, 0, 2)]);
        for orbit in result.ribbons.iter().filter(|o| o.subgroup.len() == 8) {
            assert_eq!(orbit.beta[(8 * s + z) as usize], 0);
        }
    }

    #[test]
    fn odd_order_phases_match_in_flux_first_order() {
        let z3 = FinGroup::cyclic(3);
        let group = FinGroup::direct_product(&z3, &z3);
        let result = correspondence(&group);
        check_bijection(&result, 8);
        let mut phases = Vec::new();
        for m in &result.matches {
            assert_eq!(m.conjugator, 0);
            let orbit = &result.ribbons[m.ribbon];
            let label = &result.lagrangians[m.lagrangian];
            assert_eq!(orbit.subgroup, label.subgroup);
            if orbit.subgroup.len() == 9 {
                // The two direct-product generators have ambient indices 1 and 3.
                let mu = &label.cocycle;
                let k = mu.commutator_phase(1, 3);
                let root = Cyclotomic::root_of_unity(3, i64::from(k), mu.den).unwrap();
                let exponent = orbit.beta[9 + 3];
                assert_eq!(Cyclotomic::root(3, i64::from(exponent)), root);
                assert_eq!(
                    orbit.element.coefficient(1, 3),
                    root.scale(&Rational::new_i64(1, 9).unwrap())
                );
                phases.push(exponent);
            }
        }
        phases.sort_unstable();
        assert_eq!(phases, [0, 1, 2]);
    }

    #[test]
    fn normalizer_exchanges_the_two_nonzero_forms() {
        let group = FinGroup::direct_product(&FinGroup::symmetric(3), &FinGroup::cyclic(3));
        // Only H = A₃ × Z₃ is needed here.
        let h: Vec<_> = (0..group.order)
            .filter(|&a| group.power(a, 3) == 0)
            .collect();
        assert_eq!(h.len(), 9);
        let n = group.exponent();
        let action = normalizer_action(&group, &h);
        assert_eq!(action.len(), 18);
        let forms = SecondCohomology::compute(&group.subgroup(&h)).unwrap();
        assert_eq!(forms.size(), 3);
        let orbits = subgroup_orbits(&group, &h, n).unwrap();
        let sizes: Vec<_> = orbits.iter().map(|o| o.orbit_size).collect();
        assert_eq!(sizes, [1, 2]);
        let beta = &orbits[1].beta;
        let inverse: Vec<_> = beta.iter().map(|&k| (n - k) % n).collect();
        assert!(beta < &inverse);
        let pairs: Vec<_> = local_pairs(h.len()).collect();
        let matches = signature_matches(1, beta, &action, &pairs, &[(0, inverse)]);
        let outside = (0..group.order).find(|a| !h.contains(a)).unwrap();
        assert_ne!(outside, 0);
        assert_eq!(
            matches,
            [BoundaryMatch {
                ribbon: 1,
                lagrangian: 0,
                conjugator: outside,
            }]
        );
    }

    #[test]
    fn equal_signatures_retain_all_label_indices() {
        let action = [(0, vec![0])];
        let labels = [(0, vec![0]), (1, vec![0])];
        let matches = signature_matches(0, &[0], &action, &[(0, 0)], &labels);
        let indices: Vec<_> = matches.iter().map(|m| m.lagrangian).collect();
        assert_eq!(indices, [0, 1]);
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
