//! Basis and matrix witnesses for algebra isomorphisms in DoubleRep.
use super::super::{array, double_algebra};
use super::{Change, Cocycle, FinGroup, ModularCategory, ModularClaim};
use crate::ribbon::value;
use std::fmt::Write;
use weyl_num::{Cyclotomic, Rational};
use weyl_topo::condensation::VerifiedLagrangian;

/// Channel coordinates x ∈ H, g ∈ G in the convention of BoundaryData.basis.
type Basis = Vec<(u32, u32)>;

fn basis(group: &FinGroup, h: &[u32]) -> Basis {
    let mut result = Vec::new();
    let mut seen = vec![false; group.order as usize];
    for t in 0..group.order {
        if !seen[t as usize] {
            for &a in h {
                seen[group.multiply(a, t) as usize] = true;
                result.push((a, t));
            }
        }
    }
    result
}

fn emit_basis(
    source: &mut String,
    name: &str,
    index: usize,
    group: &FinGroup,
    h: &[u32],
    cells: &Basis,
) -> Option<()> {
    let size = group.order as usize;
    if cells.len() != size {
        return None;
    }
    // t = u*g and source(a,u) = x. The kernel checks coverage, subgroup
    // membership, disjointness of cosets and all multiplication entries.
    let mut code = vec![0usize; size * size];
    for (i, &(a, t)) in cells.iter().enumerate() {
        for &u in h {
            let b = group.conjugate(a, u);
            let s = group.multiply(u, t);
            code[b as usize * size + s as usize] = i;
        }
    }
    let (x, g): (Vec<_>, Vec<_>) = cells.iter().copied().unzip();
    writeln!(
        source,
        r#"
local instance : DecidablePred (· ∈ Induced{index}.data.H) :=
  fun x => inferInstanceAs (Decidable (Induced{index}.member x = true))
def {name} : BoundaryData.Channels Induced{index}.data {size} where
  x i := ⟨(#{x:?} : Array (Fin {size}))[i.val]!⟩
  g i := ⟨(#{g:?} : Array (Fin {size}))[i.val]!⟩
  code a t := (#{code:?} : Array (Fin {size}))[a.id.val * {size} + t.id.val]!
  member := by decide +kernel
  card := (Fintype.card_fin _).symm.trans (Fintype.card_congr labelEquiv)
  cover := by decide +kernel
  apart := by decide +kernel
  closed := by decide +kernel"#
    )
    .unwrap();
    Some(())
}

/// In split dihedral coordinates with H = B ⋊ L, the high bit labels
/// either the coset parity (L trivial) or the flux parity (L = C₂).
fn split_basis(group: &FinGroup, labels: &[u32], big: bool, refl: bool) -> Basis {
    let q = labels.len() / 2;
    labels
        .iter()
        .enumerate()
        .map(|(i, &a)| {
            let k = i / q;
            let r = i % q;
            let rep = labels[if big { 0 } else { r } + if refl { 0 } else { q * k }];
            let x = if big {
                group.conjugate(if refl { a } else { labels[r] }, group.inverse(rep))
            } else if refl {
                labels[k * q]
            } else {
                0
            };
            (x, group.inverse(rep))
        })
        .collect()
}

/// Duality interchanges pointwise and convolution multiplication in each
/// rotation block. The two channel bases use opposite normalizations.
fn matrix(n: u32, q: u32, big: bool, refl: bool, inverse: bool) -> String {
    let scale = Rational::new_i64(1, if big != inverse { i64::from(q) } else { 1 }).unwrap();
    let zero = value(&Cyclotomic::zero(n));
    let roots = (0..q)
        .map(|i| value(&Cyclotomic::root(n, i64::from(i * (n / q))).scale(&scale)))
        .collect::<Vec<_>>();
    array((0..2 * q).flat_map(|a| {
        (0..2 * q).map({
            let roots = &roots;
            let zero = &zero;
            move |x| {
                if a / q != x / q {
                    return zero.clone();
                }
                let e = (a % q) * (x % q) % q;
                let neg = (big && !(refl && a >= q)) != inverse;
                roots[if neg { (q - e) % q } else { e } as usize].clone()
            }
        })
    }))
}

fn fourier(
    source: &mut String,
    group: &FinGroup,
    n: u32,
    labels: &[u32],
    from: (usize, &VerifiedLagrangian),
    to: (usize, &VerifiedLagrangian),
) -> Option<()> {
    let size = group.order;
    let q = size / 2;
    let (a, src) = from;
    let (b, dst) = to;
    let (h, psi) = src.subgroup_witness.as_ref()?;
    let (k, theta) = dst.subgroup_witness.as_ref()?;
    if !psi.is_trivial() || !theta.is_trivial() {
        return None;
    }
    let big = h.contains(&labels[1]);
    let refl = h.contains(&labels[q as usize]);
    if h.len() != (if big { q as usize } else { 1 }) * (if refl { 2 } else { 1 })
        || k.len() != (if big { 1 } else { q as usize }) * (if refl { 2 } else { 1 })
        || k.contains(&labels[q as usize]) != refl
    {
        return None;
    }
    emit_basis(
        source,
        "src",
        a,
        group,
        h,
        &split_basis(group, labels, big, refl),
    )?;
    emit_basis(
        source,
        "dst",
        b,
        group,
        k,
        &split_basis(group, labels, !big, refl),
    )?;
    for (name, inverse) in [("matrix", false), ("backward", true)] {
        writeln!(
            source,
            "def {name} (i j : Fin {size}) := ({} : Array Value)[i.val * {size} + j.val]!",
            matrix(n, q, big, refl, inverse)
        )
        .unwrap();
    }
    for (id, den) in [(a, psi.den), (b, theta.den)] {
        writeln!(
            source,
            r#"theorem trivial{id} : ∀ x y, Induced{id}.data.ω x y = 1 := by
  have h : ∀ x y, Induced{id}.f x y = 0 := by decide +kernel
  intro x y
  change BoundaryData.root ({n}*{den}) ^ Induced{id}.f x.val y.val = 1
  rw [h,pow_zero]"#
        )
        .unwrap();
    }
    writeln!(
        source,
        r#"theorem verified : src.Verified dst chart labelEquiv phi {step} matrix backward := by
  constructor <;> decide +kernel
theorem transport : Nonempty (Mon.mk Induced{b}.data.A.X ≅
    lift.functor.mapMon.obj (Mon.mk Induced{a}.data.A.X)) :=
  verified.transport relation (by decide +kernel) phaseRoot trivial{a} trivial{b}"#,
        step = n / q
    )
    .unwrap();
    Some(())
}

fn automorphism(
    source: &mut String,
    group: &FinGroup,
    f: &[u32],
    n: u32,
    from: (usize, &VerifiedLagrangian),
    to: (usize, &VerifiedLagrangian),
) -> Option<()> {
    let (a, src) = from;
    let (b, dst) = to;
    let (h, psi) = src.subgroup_witness.as_ref()?;
    let (k, theta) = dst.subgroup_witness.as_ref()?;
    let d = psi.den;
    if h.len() != k.len() || d != theta.den {
        return None;
    }
    // Select a conjugator preserving the entire cocycle, including
    // noncommuting pairs. The actual phases are then checked in Lean.
    let t = (0..group.order).find(|&t| {
        let ix = |x: u32| {
            k.iter()
                .position(|&y| y == group.conjugate(f[x as usize], t))
        };
        h.iter().enumerate().all(|(i, &x)| {
            ix(x).is_some_and(|u| {
                h.iter().enumerate().all(|(j, &y)| {
                    ix(y).is_some_and(|v| {
                        psi.values.get(i * h.len() + j) == theta.values.get(u * k.len() + v)
                    })
                })
            })
        })
    })?;
    let s = basis(group, h);
    let r = s
        .iter()
        .map(|&(x, g)| {
            (
                group.conjugate(f[x as usize], t),
                group.multiply(t, f[g as usize]),
            )
        })
        .collect();
    emit_basis(source, "src", a, group, h, &s)?;
    emit_basis(source, "dst", b, group, k, &r)?;
    writeln!(
        source,
        r#"
theorem matched : src.Matched dst chart := by
  apply src.matched_of_exponents dst chart (BoundaryData.root ({n}*{d}))
    Induced{a}.f Induced{b}.f (by intros; rfl) (by intros; rfl)
  all_goals decide +kernel
theorem transport : Nonempty (Mon.mk Induced{b}.data.A.X ≅
    (Relabel.functor chart).mapMon.obj (Mon.mk Induced{a}.data.A.X)) := ⟨matched.transport⟩"#
    )
    .unwrap();
    Some(())
}

/// Find a diagonal gauge by adjoining a generator of H and propagating
/// ρ(xy) = ρ(x) ρ(y) ψ(x,y) ω(x,y) / θ(x,y) on the subgroup it generates.
/// The period includes the exponent of G, to allow roots of the original
/// scalar group. The actual intertwining equations are checked in Lean.
fn gauge(
    group: &FinGroup,
    h: &[u32],
    period: u64,
    delta: &[u64],
    rho: Vec<u64>,
) -> Option<Vec<u64>> {
    let Some(&x) = h.iter().find(|&&x| rho[x as usize] == period) else {
        return Some(rho);
    };
    // ρ(x)^ord(x) is fixed by δ on the cyclic subgroup. Enumerate at
    // most ord(x) roots even when the supplied denominator is large.
    let order = u64::from(group.element_order(x));
    let mut y = 0;
    let mut rhs = 0;
    for _ in 0..order {
        let phase = delta[y as usize * group.order as usize + x as usize];
        rhs = (rhs + period - phase) % period;
        y = group.multiply(y, x);
    }
    if !period.is_multiple_of(order) || !rhs.is_multiple_of(order) {
        return None;
    }
    'candidate: for j in 0..order {
        let e = rhs / order + j * (period / order);
        let mut next = rho.clone();
        let mut queue = vec![(x, e)];
        while let Some((a, v)) = queue.pop() {
            let old = next[a as usize];
            if old == v {
                continue;
            }
            if old != period {
                continue 'candidate;
            }
            next[a as usize] = v;
            for &b in h.iter().filter(|&&b| next[b as usize] != period) {
                let sum = v + next[b as usize];
                for (s, t) in [(a, b), (b, a)] {
                    let k = s as usize * group.order as usize + t as usize;
                    queue.push((group.multiply(s, t), (sum + delta[k]) % period));
                }
            }
        }
        if let Some(solution) = gauge(group, h, period, delta, next) {
            return Some(solution);
        }
    }
    None
}

fn twist(
    source: &mut String,
    group: &FinGroup,
    omega: &Cocycle,
    n: u32,
    from: (usize, &VerifiedLagrangian),
    to: (usize, &VerifiedLagrangian),
) -> Option<()> {
    let (a, src) = from;
    let (b, dst) = to;
    let (h, psi) = src.subgroup_witness.as_ref()?;
    let (k, theta) = dst.subgroup_witness.as_ref()?;
    if h.len() != k.len() || !h.contains(&0) {
        return None;
    }
    let indices = h
        .iter()
        .map(|x| k.iter().position(|y| x == y))
        .collect::<Option<Vec<_>>>()?;
    let size = group.order as usize;
    let (u, v, w) = (
        u64::from(psi.den),
        u64::from(theta.den),
        u64::from(omega.den),
    );
    let period = u64::from(n)
        .checked_mul(u)?
        .checked_mul(v)?
        .checked_mul(w)?;
    if period == 0 || period > u64::MAX / 4 {
        return None;
    }
    let mut delta = vec![0; size * size];
    for (i, &x) in h.iter().enumerate() {
        for (j, &y) in h.iter().enumerate() {
            let f = u64::from(psi.value(i as u32, j as u32)) % u * (period / u);
            let g = u64::from(theta.value(indices[i] as u32, indices[j] as u32)) % v * (period / v);
            let t = u64::from(omega.value(x, y)) % w * (period / w);
            delta[x as usize * size + y as usize] = (f + t + period - g) % period;
        }
    }
    let mut rho = vec![period; size];
    rho[0] = 0;
    let rho = gauge(group, h, period, &delta, rho)?;
    let cells = basis(group, h);
    let diagonal = cells
        .iter()
        .map(|&(x, t)| {
            let phase = omega.transport_phase(x, t, group.conjugate(x, group.inverse(t)));
            (rho[x as usize] + u64::from(phase) * (period / w)) % period
        })
        .collect::<Vec<_>>();
    emit_basis(source, "src", a, group, h, &cells)?;
    emit_basis(source, "dst", b, group, k, &cells)?;
    writeln!(source, r#"
open BoundaryData.Channels
def diagonalPower (i : Fin {size}) := (#{diagonal:?} : Array Nat)[i.val]!
theorem weighted : src.Weighted dst lift (fun i => BoundaryData.root {period} ^ diagonalPower i) := by
  apply src.weighted_of_exponents dst lift {period} (by decide)
    (fun x y => {su} * Induced{a}.f x y) (fun x y => {sv} * Induced{b}.f x y)
    (fun x y => {sw} * f x y) diagonalPower
  · intro x y; exact scale_root ({n}*{u}) {su} (by decide) (by decide) (Induced{a}.f x.val y.val)
  · intro x y; exact scale_root ({n}*{v}) {sv} (by decide) (by decide) (Induced{b}.f x.val y.val)
  · intro x y; exact scale_root ({n}*{w}) {sw} (by decide) (by decide) (f x y)
  all_goals decide +kernel
theorem transport : Nonempty (Mon.mk Induced{b}.data.A.X ≅
    lift.functor.mapMon.obj (Mon.mk Induced{a}.data.A.X)) := ⟨weighted.transport⟩"#,
        su = v*w, sv = u*w, sw = u*v).unwrap();
    Some(())
}

pub(super) struct Action<'a> {
    pub claim: &'a str,
    pub image: &'a [usize],
    pub change: &'a Change,
}

impl Action<'_> {
    pub(super) fn append(
        &self,
        category: &ModularCategory,
        group: &FinGroup,
        claims: &[&ModularClaim],
        trace: &mut String,
        names: &mut Vec<String>,
    ) -> Result<bool, String> {
        if category.lagrangians.is_empty() {
            return Ok(false);
        }
        let index = |i| super::boundary_index(category, claims, i);
        let mut extra = String::new();
        let mut checked = Vec::new();
        for (i, j) in category.boundary_action(self.image).into_iter().enumerate() {
            let Some(dst) = category.lagrangians.get(j) else {
                return Ok(false);
            };
            for boundary in [&category.lagrangians[i], dst] {
                let Some((subgroup, cocycle)) = &boundary.subgroup_witness else {
                    return Ok(false);
                };
                if subgroup.iter().any(|&x| x >= group.order)
                    || !cocycle.is_cochain_on(subgroup.len())
                {
                    return Err("malformed symmetry boundary witness".into());
                }
            }
            let a = index(i);
            let b = index(j);
            let from = (a, &category.lagrangians[i]);
            let to = (b, dst);
            let scope = format!("Exchange{}.Transport{i}", self.claim);
            writeln!(
                extra,
                r#"namespace {scope}
open CategoryTheory WeylLib.Topo.DoubleRep
theorem columns : ∀ i, Induced{a}.v i = Induced{b}.v (image i) := by decide +kernel
#print axioms columns"#
            )
            .unwrap();
            let ok = match self.change {
                Change::Relabel(f) => automorphism(&mut extra, group, f, category.n, from, to),
                Change::Fourier(labels) => fourier(&mut extra, group, category.n, labels, from, to),
                Change::Twist(omega) => twist(&mut extra, group, omega, category.n, from, to),
            };
            if ok.is_none() {
                return Ok(false);
            }
            writeln!(extra, "#print axioms transport\nend {scope}").unwrap();
            checked.push(format!("{scope}.columns"));
            checked.push(format!("{scope}.transport"));
        }
        for (i, a) in category.lagrangians.iter().enumerate() {
            let b = index(i);
            if !names.contains(&format!("Induced{b}.multiplicities")) {
                double_algebra::witness(group.order, category.n, b, a, trace, names)?;
            }
        }
        trace.push_str(&extra);
        names.extend(checked);
        Ok(true)
    }
}
