use std::array::from_fn;
use std::collections::BTreeSet;

type Offset = [i32; 3];
type Linear = [Offset; 3];
type Site = (Offset, u32);
type Edge = (u32, u32, Offset);
const ID: Linear = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

fn transform(matrix: Linear, v: Offset) -> Offset {
    matrix.map(|row| row.into_iter().zip(v).map(|(a, b)| a * b).sum())
}
fn difference(a: Offset, b: Offset) -> Offset {
    from_fn(|i| a[i] - b[i])
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct Symmetry {
    pub linear: Linear,
    pub images: Vec<Site>,
}
impl Symmetry {
    pub fn identity(n: u32) -> Self {
        Self {
            linear: ID,
            images: (0..n).map(|s| ([0; 3], s)).collect(),
        }
    }
    pub fn apply(&self, (p, s): Site) -> Site {
        let (offset, t) = self.images[s as usize];
        let q = transform(self.linear, p);
        (from_fn(|i| q[i] + offset[i]), t)
    }
    pub fn compose(&self, next: &Self) -> Self {
        let mut images: Vec<_> = next.images.iter().map(|&p| self.apply(p)).collect();
        let origin = images[0].0;
        for (v, _) in &mut images {
            *v = difference(*v, origin)
        }
        let linear =
            from_fn(|i| from_fn(|j| (0..3).map(|k| self.linear[i][k] * next.linear[k][j]).sum()));
        Self { linear, images }
    }
}

fn extend(
    edges: &BTreeSet<Edge>,
    images: &mut [Option<Site>],
    linear: Linear,
    out: &mut BTreeSet<Symmetry>,
) {
    let mut choices = None;
    for &(s, t, shift) in edges {
        let Some((origin, u)) = images[s as usize] else {
            continue;
        };
        let delta = transform(linear, shift);
        let base = difference(origin, delta);
        if let Some((target, v)) = images[t as usize] {
            if !edges.contains(&(u, v, difference(target, base))) {
                return;
            }
        } else if choices.is_none() {
            choices = Some((t as usize, u, base));
        }
    }
    if let Some((t, u, base)) = choices {
        for &(w, v, shift) in edges {
            if w != u || images.iter().flatten().any(|p| p.1 == v) {
                continue;
            }
            images[t] = Some((from_fn(|i| base[i] + shift[i]), v));
            extend(edges, images, linear, out);
            images[t] = None;
            if out.len() > 48 {
                return;
            }
        }
    } else if images.iter().all(Option::is_some) {
        out.insert(Symmetry {
            linear,
            images: images.iter().flatten().copied().collect(),
        });
    }
}

pub fn point_group(n: u32, rank: usize, bonds: impl IntoIterator<Item = Edge>) -> Vec<Symmetry> {
    let identity = Symmetry::identity(n);
    let mut edges = BTreeSet::new();
    for (s, t, v) in bonds {
        edges.insert((s, t, v));
        edges.insert((t, s, v.map(|x| -x)));
    }
    let mut out = BTreeSet::from([identity.clone()]);
    let mut images = vec![None; n as usize];
    for mut code in 0..3usize.pow((rank * rank) as u32) {
        let mut linear = ID;
        for row in &mut linear[..rank] {
            for x in &mut row[..rank] {
                *x = (code % 3) as i32 - 1;
                code /= 3
            }
        }
        let [[a, b, c], [d, e, f], [g, h, i]] = linear;
        if (a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)).abs() != 1 {
            continue;
        }
        for t in 0..n {
            images[0] = Some(([0; 3], t));
            extend(&edges, &mut images, linear, &mut out);
            if out.len() > 48 {
                return vec![identity];
            }
        }
    }
    if out
        .iter()
        .all(|g| out.iter().all(|h| out.contains(&g.compose(h))))
    {
        out.into_iter().collect()
    } else {
        vec![identity]
    }
}

pub fn site_action(
    points: &[[i64; 3]],
    bonds: &[(i64, i64)],
    space: [[i8; 3]; 3],
) -> Option<Vec<i64>> {
    let n = points.len() as i128;
    let sum: [i128; 3] = std::array::from_fn(|i| points.iter().map(|p| i128::from(p[i])).sum());
    let centered: Vec<[i128; 3]> = points
        .iter()
        .map(|p| std::array::from_fn(|i| n * i128::from(p[i]) - sum[i]))
        .collect();
    let index: std::collections::BTreeMap<_, _> = centered
        .iter()
        .enumerate()
        .map(|(i, &p)| (p, i as i64 + 1))
        .collect();
    if index.len() != points.len() {
        return None;
    }
    let image = centered
        .iter()
        .map(|p| {
            let q = space.map(|row| row.into_iter().zip(p).map(|(a, b)| i128::from(a) * b).sum());
            index.get(&q).copied()
        })
        .collect::<Option<Vec<_>>>()?;
    bonds
        .iter()
        .all(|&(a, b)| {
            let (i, j) = (image[a as usize - 1], image[b as usize - 1]);
            bonds.binary_search(&(i.min(j), i.max(j))).is_ok()
        })
        .then_some(image)
}
