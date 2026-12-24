use super::*;
use weyl_types::space::FiniteSpace;

fn klein(op: SymFermi, mode: u32) -> Option<SymFermi> {
    let gamma = fermi(FermiWord::annihilate(mode)).add(&fermi(FermiWord::create(mode)));
    bounded_mul(&op, &gamma)
}

impl Elaborator {
    pub(super) fn symbolic_matrix(
        &self,
        generator: &SmolStr,
        component: &str,
        site: &SiteExpr,
        mode: u32,
        table: &mut ModeTable,
    ) -> Option<SymFermi> {
        let space = &self.module.spaces[generator];
        let odd = space.statistics == 2 && space.grades[component] == 1;
        let mut first = None;
        for bit in 0..space.bits {
            let id = table.mode(&SmolStr::new(format!("{generator}#{bit}")), site)?;
            first.get_or_insert(id);
        }
        let first = first?;
        if space.dimension() != 1usize << space.bits {
            table.physical.insert(first, space.dimension());
        }
        let mut op = finite(&space.operator(
            component,
            first,
            [],
            self.coefficient_order()?,
            table.charge_action == Some(space.statistics),
        )?);
        if space.statistics > 2 && space.grades[component] != 0 {
            if self.coefficient_order()? != space.statistics {
                return None;
            }
            let field = self
                .mode_fields
                .iter()
                .position(|(name, _)| name == generator)?;
            let phase = para(ParaWord::generator(
                space.statistics,
                table.para_mode(field, generator, site)?,
            ));
            for _ in 0..space.grades[component] {
                op = bounded_mul(&op, &phase)?;
            }
        }
        if odd {
            klein(op, mode | (1 << 31))
        } else {
            Some(op)
        }
    }

    pub(super) fn cluster_matrix(
        &self,
        generator: &SmolStr,
        component: &str,
        site: i64,
        cluster: &Cluster,
        table: &ModeTable,
    ) -> Option<SymFermi> {
        let cyclic = match self.species_of(generator)? {
            Species::Parafermion(n) => Some(FiniteSpace::cyclic(n).ok()?),
            _ => None,
        };
        let space = cyclic
            .as_ref()
            .or_else(|| self.module.spaces.get(generator))?;
        let first = cluster.spin(generator, site)?.0;
        let mut previous = Vec::new();
        let native = if space.grades[component] != 0
            && self
                .mode_fields
                .iter()
                .any(|(_, s)| *s == Species::Parafermion(space.statistics))
        {
            Some(FiniteSpace::cyclic(space.statistics).ok()?)
        } else {
            None
        };
        if space.grades[component] != 0 {
            let start = table.bond_origin.unwrap_or(1);
            let end = start + (cluster.site0(site)? + 1 - start).rem_euclid(cluster.n_sites);
            for i in start..=end {
                for (name, species) in &self.mode_fields {
                    if i == end && name == generator {
                        break;
                    }
                    let other = match species {
                        Species::Parafermion(n) if *n == space.statistics => native.as_ref(),
                        _ => self
                            .module
                            .spaces
                            .get(name)
                            .filter(|s| s.statistics == space.statistics),
                    };
                    if let Some(s) = other
                        && let Some((index, ..)) = cluster.spin(name, i)
                    {
                        previous.push((s, index));
                    }
                }
            }
        }
        let op = finite(&space.operator(
            component,
            first,
            previous,
            self.coefficient_order()?,
            table.charge_action == Some(space.statistics),
        )?);
        if space.statistics == 2 && space.grades[component] == 1 && !cluster.species.is_empty() {
            let mut result = op;
            let modes = u32::try_from(cluster.n_sites)
                .ok()?
                .checked_mul(cluster.species.len() as u32)?;
            for i in 0..modes {
                let c = fermi(FermiWord::annihilate(i));
                let number = bounded_mul(&fermi(FermiWord::create(i)), &c)?;
                let parity = SymFermi::identity().sub(&number.add(&number));
                result = bounded_mul(&result, &parity)?;
            }
            Some(result)
        } else {
            Some(op)
        }
    }
}
