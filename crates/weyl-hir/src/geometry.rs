#[cfg(test)]
mod tests {
    use weyl_syntax::FileId;
    #[test]
    fn periodic_coordination_and_orbits_are_independent_of_the_unit_cell_cut() {
        let parsed =
            weyl_syntax::parse(include_str!("../../../examples/geometries.weyl"), FileId(0));
        assert!(parsed.diagnostics.is_empty());
        let hir = crate::elaborate(&parsed.syntax(), FileId(0));
        assert!(hir.diagnostics.is_empty(), "{:?}", hir.diagnostics);
        let cells: Vec<_> = hir
            .module
            .items
            .values()
            .filter_map(|i| {
                let crate::hir::Item::Given(g) = i else {
                    return None;
                };
                let crate::hir::GivenIdentity::Lattice(s) = &g.identity else {
                    return None;
                };
                s.cell.as_ref()
            })
            .collect();
        let expected = [
            vec![4, 4, 4],
            vec![4, 2, 2],
            vec![5; 4],
            vec![6; 4],
            vec![3; 2],
            vec![5; 2],
        ];
        assert_eq!(cells.len(), expected.len());
        for (c, degrees) in cells.into_iter().zip(expected) {
            let pairs = c.pairs([3; 3], [true; 3]);
            let site_degrees: Vec<_> = (1..=c.vertices as i64)
                .map(|s| pairs.iter().filter(|&&(a, b)| a == s || b == s).count())
                .collect();
            assert_eq!(site_degrees, degrees, "{}", c.name);
            let group = c.point_group();
            assert!(group.len() > 1, "{}", c.name);
            for g in group {
                for b in &c.bonds {
                    let mut delta = [0; 3];
                    delta[..b.shift.len()].copy_from_slice(&b.shift);
                    let (start, s) = g.apply(([0; 3], b.source as u32));
                    let (end, t) = g.apply((delta, b.target as u32));
                    assert!(
                        c.bonds.iter().any(|edge| {
                            let (a, b) = (edge.source as u32, edge.target as u32);
                            let agrees = |sign| {
                                edge.shift
                                    .iter()
                                    .enumerate()
                                    .all(|(i, &x)| end[i] - start[i] == sign * x)
                            };
                            ((s, t) == (a, b) && agrees(1)) || ((s, t) == (b, a) && agrees(-1))
                        }),
                        "{}",
                        c.name
                    );
                }
                for (i, site) in g.images.iter().enumerate() {
                    assert_eq!(degrees[i], degrees[site.1 as usize]);
                }
            }
        }
    }
}
