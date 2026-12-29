//! Generate projective monomial bases. If a centralizer irrep of degree d
//! restricts to a line on a subgroup of index d, inducing that line realizes
//! the irrep.
use crate::twisted_double::TwistedCharacters;
use weyl_group::CharacterTable;
use weyl_num::Cyclotomic;

pub struct Monomial {
    pub dims: Vec<u32>,
    pub offsets: Vec<usize>,
    pub fluxes: Vec<u32>,
    pub targets: Vec<usize>,
    pub chars: Vec<u32>,
}

struct Line {
    subgroup: Vec<u32>,
    exponents: Vec<i64>,
}

fn inducing_line(
    d: &TwistedCharacters,
    i: usize,
    roots: &[Cyclotomic],
) -> Result<Option<Line>, String> {
    let a = &d.anyons[i];
    let z = &d.centralizers[a.class];
    let irrep = z.irreps[a.irrep];
    let degree = z.table.degree(irrep);
    let den = d.omega.den;
    let log = |value: &Cyclotomic| {
        roots
            .iter()
            .position(|root| root == value)
            .map(|k| k as i64)
            .ok_or("one-dimensional character outside the specified roots".to_string())
    };
    if degree == 1 {
        let exponents = (0..z.elements.len() as u32)
            .map(|x| log(z.table.value(irrep, x * den)))
            .collect::<Result<_, _>>()?;
        return Ok(Some(Line {
            subgroup: z.elements.clone(),
            exponents,
        }));
    }
    let centralizer = d.group.subgroup(&z.elements);
    for local in centralizer.subgroup_classes() {
        if local.len() as u32 * degree != centralizer.order {
            continue;
        }
        let preimage: Vec<_> = local
            .iter()
            .flat_map(|x| (0..den).map(move |u| x * den + u))
            .collect();
        let extension = z.extension.subgroup(&preimage);
        let table = CharacterTable::compute(&extension, d.n)?;
        let restriction = preimage
            .iter()
            .map(|&x| z.table.value(irrep, x).clone())
            .collect::<Vec<_>>();
        let multiplicities = table
            .decompose(&restriction)
            .ok_or("invalid character restriction")?;
        if let Some(j) =
            (0..table.n_irreps()).find(|&j| table.degree(j) == 1 && multiplicities[j] > 0)
        {
            let exponents = (0..local.len() as u32)
                .map(|x| log(table.value(j, x * den)))
                .collect::<Result<_, _>>()?;
            let subgroup = local.into_iter().map(|x| z.elements[x as usize]).collect();
            return Ok(Some(Line {
                subgroup,
                exponents,
            }));
        }
    }
    Ok(None)
}

/// For right cosets Ht and t*x = h*u, the transport coefficient is
/// θ_g(t,x) χ(h) / θ_g(h,u). Flux labels are t⁻¹gt.
pub fn induce(d: &TwistedCharacters, roots: &[Cyclotomic]) -> Result<Option<Monomial>, String> {
    let group = &d.group;
    let size = group.order;
    let n = d.n;
    let scale = n / d.omega.den;
    let mut offsets = Vec::new();
    let mut dims = Vec::new();
    let mut fluxes = Vec::new();
    let mut targets = Vec::new();
    let mut chars = Vec::new();
    for (i, a) in d.anyons.iter().enumerate() {
        let Some(line) = inducing_line(d, i, roots)? else {
            return Ok(None);
        };
        let g = d.centralizers[a.class].representative;
        let reps = group
            .left_cosets(&line.subgroup)
            .into_iter()
            .map(|x| group.inverse(x))
            .collect::<Vec<_>>();
        if reps.len() != a.dim as usize {
            return Err("incorrect projective induction index".into());
        }
        offsets.push(fluxes.len());
        dims.push(a.dim);
        let mut factor = vec![(0, 0); size as usize];
        for (j, &u) in reps.iter().enumerate() {
            for (k, &h) in line.subgroup.iter().enumerate() {
                factor[group.multiply(h, u) as usize] = (j, k);
            }
        }
        for &t in &reps {
            fluxes.push(group.conjugate(g, group.inverse(t)));
            for x in 0..size {
                let (j, k) = factor[group.multiply(t, x) as usize];
                let correction = d.theta(g, t, x) - d.theta(g, line.subgroup[k], reps[j]);
                let phase = line.exponents[k] + i64::from(scale) * correction;
                targets.push(j);
                chars.push(phase.rem_euclid(i64::from(n)) as u32);
            }
        }
    }
    Ok(Some(Monomial {
        dims,
        offsets,
        fluxes,
        targets,
        chars,
    }))
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GroupCohomology, condensation::ModularCategory, condensation::ModularOrigin};
    use weyl_group::FinGroup;

    /// The generating twists of the nonabelian groups whose doubles fit the default kernel
    /// budget have an inducing line for every simple object. A centralizer with a
    /// projective representation that no line induces is not expected below order 24.
    #[test]
    fn small_twisted_doubles_are_monomial() {
        for group in [
            FinGroup::symmetric(3),
            FinGroup::dihedral(4),
            FinGroup::quaternion(),
            FinGroup::dihedral(5),
            FinGroup::alternating(4),
        ] {
            let h3 = GroupCohomology::compute(&group, 3).unwrap();
            let invariants = h3.invariants();
            for i in 0..invariants.len() {
                let mut class = vec![0; invariants.len()];
                class[i] = 1;
                let category = ModularCategory::from_twisted_double(group.clone(), &class).unwrap();
                let ModularOrigin::Twisted(d) = &category.origin else {
                    unreachable!()
                };
                let roots: Vec<_> = (0..d.n)
                    .map(|k| Cyclotomic::root(d.n, i64::from(k)))
                    .collect();
                for i in 0..d.n_anyons() {
                    assert!(
                        inducing_line(d, i, &roots).unwrap().is_some(),
                        "{} {class:?}, simple object {i}",
                        group.name
                    );
                }
            }
        }
    }

    /// `C₂ × A₄` (order 24) is itself monomial, yet the cup product of the nontrivial
    /// `H¹(C₂, ℤ₂)` and `H²(A₄, U(1)) ≅ ℤ₂` classes gives a 3-cocycle whose slant product
    /// at the central involution extends `A₄` to `SL(2, 3)` — producing genuine
    /// non-monomial projective representations that no inducing line realizes.
    #[test]
    fn order_24_cup_product_has_non_monomial_projective_irrep() {
        let c2 = FinGroup::cyclic(2);
        let a4 = FinGroup::alternating(4);
        let h2 = GroupCohomology::compute(&a4, 2).unwrap();
        assert_eq!(h2.invariants(), &[2]);
        let beta = h2.cocycle(&[1]);
        assert_eq!(beta.den, 2);

        let g = FinGroup::direct_product(&c2, &a4);
        let ord = g.order as usize;
        let a4_ord = a4.order as usize;
        let mut values = vec![0u32; ord * ord * ord];
        for x in 0..ord {
            let a = (x / a4_ord) as u32;
            for y in 0..ord {
                let h = y % a4_ord;
                for z in 0..ord {
                    let k = z % a4_ord;
                    values[(x * ord + y) * ord + z] = (a * beta.values[h * a4_ord + k]) % 2;
                }
            }
        }
        let omega = crate::NCocycle {
            degree: 3,
            order: g.order,
            den: 2,
            values,
        };
        assert!(omega.is_cocycle(&g));
        let tqd = crate::TwistedQuantumDouble::new(g, omega).unwrap();
        let d = &tqd.characters;
        let roots: Vec<_> = (0..d.n)
            .map(|k| Cyclotomic::root(d.n, i64::from(k)))
            .collect();
        let non_monomial: Vec<_> = (0..d.n_anyons())
            .filter(|&i| inducing_line(d, i, &roots).unwrap().is_none())
            .collect();
        let rank = d.n_anyons();
        let noninvertible = d.anyons.iter().filter(|a| a.dim != 1).count();
        let work = (rank.pow(3) + (rank * noninvertible).pow(2)) * weyl_num::totient(d.n);
        assert_eq!(rank, 42);
        assert_eq!(non_monomial.len(), 6);
        assert_eq!(work, 9_440_928);
        assert!(work > 500_000);
    }
}
