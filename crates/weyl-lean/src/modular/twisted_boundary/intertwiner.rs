//! Homogeneous intertwining equations over the exact character field.
//! Keep a row echelon basis as constraints arrive. A nonzero solution between
//! simples suffices, so no inverse matrix needs to be sent to the kernel.
use super::{matrix::InducedObject, packed};
use weyl_num::Cyclotomic as C;

pub(super) struct System {
    n: u32,
    rows: Vec<Option<Vec<C>>>,
}

impl System {
    pub fn new(n: u32, width: usize) -> Self {
        Self {
            n,
            rows: vec![None; width],
        }
    }

    pub fn constrain(&mut self, terms: impl IntoIterator<Item = (usize, C)>) {
        let mut row = vec![C::zero(self.n); self.rows.len()];
        for (i, x) in terms {
            row[i] = &row[i] + &x;
        }
        for (i, pivot) in self.rows.iter_mut().enumerate() {
            if row[i].is_zero() {
                continue;
            }
            if let Some(basis) = pivot {
                let factor = row[i].clone();
                for (x, b) in row[i..].iter_mut().zip(&basis[i..]) {
                    if !b.is_zero() {
                        *x = &*x - &(&factor * b);
                    }
                }
            } else {
                let inverse = row[i].inv().expect("nonzero field element");
                for x in &mut row[i..] {
                    *x = &*x * &inverse;
                }
                *pivot = Some(row);
                return;
            }
        }
    }

    pub fn solution(self, first_block: usize) -> Option<Vec<C>> {
        for (free, pivot) in self.rows.iter().enumerate() {
            if pivot.is_some() {
                continue;
            }
            let mut v = vec![C::zero(self.n); self.rows.len()];
            v[free] = C::one(self.n);
            for i in (0..free).rev() {
                if let Some(row) = &self.rows[i] {
                    for k in i + 1..=free {
                        if !row[k].is_zero() {
                            v[i] = &v[i] - &(&row[k] * &v[k]);
                        }
                    }
                }
            }
            if let Some(x) = v[..first_block].iter().find(|x| !x.is_zero()) {
                let inverse = x.inv()?;
                return Some(v.iter().map(|x| x * &inverse).collect());
            }
        }
        None
    }
}

pub(super) fn gauge(
    n: u32,
    x: &InducedObject,
    y: &InducedObject,
    e: &[u32],
    eta: &[u64],
) -> Option<Vec<C>> {
    let at = |a, b| a * y.dim + b;
    let phase = |g: u32, h: u32| eta[g as usize * e.len() + h as usize] as i64;
    let mut sys = System::new(n, x.dim * y.dim);
    for (a, &c) in x.fluxes.iter().enumerate() {
        for (b, &d) in y.fluxes.iter().enumerate() {
            if e[c as usize] != d {
                sys.constrain([(at(a, b), C::one(n))]);
            }
            for (g, &eg) in e.iter().enumerate() {
                let mut row = Vec::new();
                for (k, &f) in x.fluxes.iter().enumerate() {
                    let factor = C::root(n, phase(c, g as u32) - phase(g as u32, f));
                    row.push((at(k, b), &factor * &x.act[g][a][k]));
                }
                for (k, target) in y.act[eg as usize].iter().enumerate() {
                    row.push((at(a, k), -&target[b]));
                }
                sys.constrain(row);
            }
        }
    }
    sys.solution(x.dim * y.dim)
}

pub(super) fn encode(blocks: &[Vec<C>]) -> String {
    let mut offsets = Vec::new();
    let mut values = Vec::new();
    for block in blocks {
        offsets.push(values.len());
        values.extend(block.iter().map(crate::ribbon::value));
    }
    format!(
        "def entryOffsets := {}\ndef entryTable : Array Value := #[{}]",
        packed(&offsets),
        values.join(",")
    )
}

/// Separate reductions let the kernel release its cache between simple objects.
pub(super) fn acts(table: &str, rank: usize) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    for i in 0..rank {
        writeln!(
            out,
            "theorem acts{i} : {table}.Acts phi {i} := by decide +kernel"
        )
        .unwrap();
    }
    writeln!(
        out,
        "theorem acts : ∀ i, {table}.Acts phi i := by\n  intro i\n  fin_cases i"
    )
    .unwrap();
    for i in 0..rank {
        writeln!(out, "  · exact acts{i}").unwrap();
    }
    out
}
