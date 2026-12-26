//! The finite and categorical certificates use the same character entries.
//! Ribbon coordinates are (holonomy, flux), and both Lean checkers read
//! (flux, holonomy). Only the categorical checker needs the sparse supports.
use super::{array, entry};
use std::borrow::Cow;
use weyl_group::FinGroup;
use weyl_topo::{double::DoubleCharacters, twisted_double::TwistedCharacters};

pub(super) struct Characters {
    pub ribbons: Vec<weyl_topo::RibbonElement>,
    /// One row per simple, split into consecutive flux blocks.
    rows: Vec<Vec<String>>,
    pub pairs: String,
    pub fibers: String,
}

impl Characters {
    pub fn new(d: &DoubleCharacters, n: u32) -> Result<Self, String> {
        if n == 0 || d.n != n {
            return Err("characters in a different cyclotomic field".into());
        }
        Self::from_rows(&d.group, n, d.creating_rows())
    }

    pub fn twisted(d: &TwistedCharacters, n: u32) -> Result<Self, String> {
        if !d.omega.is_cochain_on(d.group.order as usize, 3)
            || d.centralizers.iter().any(|z| {
                z.elements.len().checked_mul(d.omega.den as usize)
                    != Some(z.extension.order as usize)
            })
        {
            return Err("inconsistent 3-cochain and projective centralizers".into());
        }
        if n == 0 || d.n != n || !n.is_multiple_of(d.omega.den) {
            return Err("twisted characters in a different cyclotomic field".into());
        }
        Self::from_rows(&d.group, n, d.character_rows())
    }

    fn from_rows(
        group: &FinGroup,
        n: u32,
        ribbons: Vec<weyl_topo::RibbonElement>,
    ) -> Result<Self, String> {
        let size = group.order as usize;
        let zero = entry(n, &weyl_num::Cyclotomic::zero(n))?;
        let mut rows = Vec::with_capacity(ribbons.len());
        let mut pairs = Vec::with_capacity(ribbons.len());
        let mut fibers = Vec::with_capacity(ribbons.len());
        for row in &ribbons {
            let mut cells = vec![vec![Cow::Borrowed(zero.as_str()); size]; size];
            let mut support = Vec::new();
            let mut by_element = vec![Vec::new(); size];
            for (t, a, c) in row.terms() {
                cells[a as usize][t as usize] = Cow::Owned(entry(n, c)?);
                // The Hopf and orthogonality sums use inverse arguments.
                // Lean checks coverage and absence of duplicate indices.
                support.push((a, group.inverse(t)));
                by_element[t as usize].push(a);
            }
            rows.push(cells.iter().map(|block| block.join(",")).collect());
            pairs.push(format!("{support:?}"));
            fibers.push(array(by_element.iter().map(|xs| format!("{xs:?}"))));
        }
        Ok(Self {
            ribbons,
            rows,
            pairs: array(pairs),
            fibers: array(fibers),
        })
    }

    pub fn nested(&self) -> String {
        array(
            self.rows
                .iter()
                .map(|row| array(row.iter().map(|block| format!("#[{block}]")))),
        )
    }

    pub fn flat(&self, group: &FinGroup) -> String {
        let rows = self.rows.iter().map(|row| format!("#[{}]", row.join(",")));
        group_data(group, array(rows))
    }
}

fn group_data(group: &FinGroup, rows: String) -> String {
    format!(
        "def groupData : DoubleTable := ⟨#{:?}, #{:?}, {rows}⟩\n",
        group.mul, group.inv
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_twists_are_rejected_before_projective_transport() {
        let g = FinGroup::cyclic(2);
        let mut d =
            weyl_topo::TwistedQuantumDouble::new(g, weyl_topo::NCocycle::trivial(2, 3)).unwrap();
        for (order, degree, den, len) in [
            (3, 3, 1, 8),
            (2, 2, 1, 8),
            (2, 3, 1, 7),
            (2, 3, 0, 8),
            (2, 3, 2, 8),
        ] {
            d.characters.omega = weyl_topo::NCocycle {
                order,
                degree,
                den,
                values: vec![0; len],
            };
            assert!(Characters::twisted(&d, d.n).is_err());
        }
    }

    #[test]
    fn flat_and_nested_rows_preserve_flux_holonomy_order() {
        let d = weyl_topo::QuantumDouble::new(FinGroup::symmetric(3)).unwrap();
        let chars = Characters::new(&d.characters, d.n).unwrap();
        let mut flat_rows = Vec::new();
        let mut nested_rows = Vec::new();
        for i in 0..d.n_anyons() {
            let ribbon = d.creating(i);
            let mut flat = Vec::new();
            let mut nested = Vec::new();
            for a in 0..d.group.order {
                let block: Vec<_> = (0..d.group.order)
                    .map(|t| entry(d.n, &ribbon.coefficient(t, a)).unwrap())
                    .collect();
                flat.extend(block.iter().cloned());
                nested.push(array(block));
            }
            flat_rows.push(array(flat));
            nested_rows.push(array(nested));
        }
        assert_eq!(chars.nested(), array(nested_rows));
        assert_eq!(chars.flat(&d.group), group_data(&d.group, array(flat_rows)));
        assert!(Characters::new(&d.characters, d.n + 1).is_err());
    }
}
