//! Discover gauge-automorphism lifts (`e : G ≃* G`, `η : G × G → U(1)`)
//! for non-pointed twisted doubles with monomial simple objects.
use super::monomial::MonomialTable;
use super::{Fact, ModularCategory, ModularClaim, packed};
use super::{Presentation, intertwiner};
use std::collections::VecDeque;
use std::fmt::Write;
use weyl_group::FinGroup;
use weyl_topo::{GroupCohomology, NCocycle, twisted_double::TwistedCharacters};

const MAX_AUTOMORPHISMS: usize = 512;
const MAX_H2_CLASSES: usize = 4096;

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn lcm(a: u64, b: u64) -> u64 {
    if a == 0 || b == 0 {
        0
    } else {
        a / gcd(a, b) * b
    }
}

fn enumerate_automorphisms(
    g: &FinGroup,
    matches: &impl Fn(u32, u32) -> bool,
    f: Vec<u32>,
    visit: &mut impl FnMut(Vec<u32>) -> bool,
) -> bool {
    let Some(a) = (0..g.order).find(|&x| f[x as usize] == g.order) else {
        return visit(f);
    };
    'image: for b in 1..g.order {
        if f.contains(&b) || g.element_order(a) != g.element_order(b) || !matches(a, b) {
            continue;
        }
        let mut next = f.clone();
        let mut todo = vec![(a, b)];
        while let Some((x, y)) = todo.pop() {
            if next[x as usize] == y {
                continue;
            }
            if next[x as usize] != g.order || next.contains(&y) || !matches(x, y) {
                continue 'image;
            }
            next[x as usize] = y;
            for (t, &u) in next.iter().enumerate().filter(|(_, u)| **u != g.order) {
                let t = t as u32;
                todo.push((g.multiply(x, t), g.multiply(y, u)));
                todo.push((g.multiply(t, x), g.multiply(u, y)));
            }
        }
        if enumerate_automorphisms(g, matches, next, visit) {
            return true;
        }
    }
    false
}

struct GaugeWitness {
    e: Vec<u32>,
    step: u64,
    eta: Vec<u64>,
    action: Action,
}

enum Action {
    Monomial(Vec<usize>, Vec<usize>, Vec<u64>),
    Matrix(Vec<Vec<weyl_num::Cyclotomic>>),
}

/// Representatives of `H²(G, U(1))` in mixed-radix order, the trivial class first.
/// At most `MAX_H2_CLASSES` of them are tried, so for a larger group a lift that needs
/// one of the others is not found and the claim stays open.
fn h2_representatives(group: &FinGroup) -> Result<Vec<NCocycle>, String> {
    let h2 = GroupCohomology::compute(group, 2)?;
    let inv = h2.invariants();
    let mut class = vec![0u32; inv.len()];
    let mut out = Vec::new();
    loop {
        out.push(h2.cocycle(&class));
        if out.len() == MAX_H2_CLASSES {
            break;
        }
        let Some(at) = (0..inv.len()).find(|&k| class[k] + 1 < inv[k]) else {
            break;
        };
        class[..at].fill(0);
        class[at] += 1;
    }
    Ok(out)
}

fn check_coboundary(d: &TwistedCharacters, e: &[u32], eta: &[u64], n: u64, step: u64) -> bool {
    let size = d.group.order as usize;
    let modulus = n * step;
    let omega_scale = n / u64::from(d.omega.den);
    let phase = |a: usize, b: usize, c: usize| -> u64 {
        u64::from(d.omega.values[(a * size + b) * size + c]) * omega_scale
    };
    for g in 0..size {
        if !eta[g].is_multiple_of(modulus) || !eta[g * size].is_multiple_of(modulus) {
            return false;
        }
    }
    for a in 0..size {
        for b in 0..size {
            let ab = d.group.multiply(a as u32, b as u32) as usize;
            for c in 0..size {
                let bc = d.group.multiply(b as u32, c as u32) as usize;
                let lhs =
                    (eta[a * size + b] + eta[ab * size + c] + step * phase(a, b, c)) % modulus;
                let rhs = (step * phase(e[a] as usize, e[b] as usize, e[c] as usize)
                    + eta[b * size + c]
                    + eta[a * size + bc])
                    % modulus;
                if lhs != rhs {
                    return false;
                }
            }
        }
    }
    true
}

/// `η = base + class` over the common denominator, as exponents of a root of unity of
/// order `n · step`.
fn combine_eta(size: usize, base: &NCocycle, class: &NCocycle, n: u64) -> Option<(u64, Vec<u64>)> {
    let den = lcm(u64::from(base.den), u64::from(class.den));
    let step = den / gcd(n, den);
    let modulus = n * step;
    if modulus == 0 || !modulus.is_multiple_of(den) {
        return None;
    }
    let scale_b = modulus / u64::from(base.den);
    let scale_c = modulus / u64::from(class.den);
    let eta = (0..size * size)
        .map(|at| {
            (u64::from(base.values[at]) * scale_b + u64::from(class.values[at]) * scale_c) % modulus
        })
        .collect();
    Some((step, eta))
}

fn solve_monomial_action(
    d: &TwistedCharacters,
    table: &MonomialTable,
    p: &[usize],
    e: &[u32],
    eta: &[u64],
    n: u64,
    step: u64,
) -> Option<(Vec<usize>, Vec<usize>, Vec<u64>)> {
    let size = d.group.order as usize;
    let modulus = n * step;
    let m_i128 = i128::from(modulus);
    let total = table.fluxes.len();
    let mut all_perm = vec![0usize; total];
    let mut all_inv = vec![0usize; total];
    let mut all_scale = vec![0u64; total];

    for (i, &j) in p.iter().enumerate() {
        let dim = table.dims[i] as usize;
        if table.dims[j] as usize != dim {
            return None;
        }
        let off_i = table.offsets[i];
        let off_j = table.offsets[j];
        let target_flux0 = e[table.fluxes[off_i] as usize];
        let mut solved = None;

        'candidate: for m0 in 0..dim {
            if table.fluxes[off_j + m0] != target_flux0 {
                continue;
            }
            let mut perm = vec![usize::MAX; dim];
            let mut inv = vec![usize::MAX; dim];
            let mut scale = vec![0u64; dim];
            let mut queue = VecDeque::new();
            perm[0] = m0;
            inv[m0] = 0;
            scale[0] = 0;
            queue.push_back(0usize);

            while let Some(k) = queue.pop_front() {
                let mk = perm[k];
                let fk = table.fluxes[off_i + k] as usize;
                for t in 0..size {
                    let et = e[t] as usize;
                    let k_next = table.targets[(off_i + k) * size + t];
                    let m_next = table.targets[(off_j + mk) * size + et];
                    let fk_next = table.fluxes[off_i + k_next] as usize;
                    if e[fk_next] != table.fluxes[off_j + m_next] {
                        continue 'candidate;
                    }
                    let chi_j = u64::from(table.chars[(off_j + mk) * size + et]);
                    let chi_i = u64::from(table.chars[(off_i + k) * size + t]);
                    let req = (i128::from(scale[k])
                        + i128::from(step * chi_j)
                        + i128::from(eta[t * size + fk_next])
                        - i128::from(eta[fk * size + t])
                        - i128::from(step * chi_i))
                    .rem_euclid(m_i128) as u64;
                    if perm[k_next] == usize::MAX {
                        if inv[m_next] != usize::MAX {
                            continue 'candidate;
                        }
                        perm[k_next] = m_next;
                        inv[m_next] = k_next;
                        scale[k_next] = req;
                        queue.push_back(k_next);
                    } else if perm[k_next] != m_next || scale[k_next] != req {
                        continue 'candidate;
                    }
                }
            }
            if perm.iter().all(|&x| x != usize::MAX) && inv.iter().all(|&x| x != usize::MAX) {
                solved = Some((perm, inv, scale));
                break;
            }
        }
        let (perm, inv, scale) = solved?;
        all_perm[off_i..off_i + dim].copy_from_slice(&perm);
        all_inv[off_j..off_j + dim].copy_from_slice(&inv);
        all_scale[off_i..off_i + dim].copy_from_slice(&scale);
    }
    Some((all_perm, all_inv, all_scale))
}

fn find_witness(
    d: &TwistedCharacters,
    table: Presentation<'_>,
    h2_cocycles: &[NCocycle],
    h3: &GroupCohomology,
    p: &[usize],
) -> Result<Option<GaugeWitness>, String> {
    let rank = d.n_anyons();
    let size = d.group.order as usize;
    let n = u64::from(d.n);
    if p.iter()
        .enumerate()
        .any(|(i, &j)| table.fluxes(i).len() != table.fluxes(j).len())
    {
        return Ok(None);
    }
    let mut flux_class = vec![vec![false; size]; rank];
    for (i, row) in flux_class.iter_mut().enumerate() {
        for &flux in table.fluxes(i) {
            row[flux as usize] = true;
        }
    }
    let matches = |x: u32, y: u32| -> bool {
        p.iter()
            .enumerate()
            .all(|(i, &j)| flux_class[i][x as usize] == flux_class[j][y as usize])
    };

    let mut auts: Vec<Vec<u32>> = Vec::new();
    let id: Vec<u32> = (0..d.group.order).collect();
    if (0..d.group.order).all(|x| matches(x, x)) {
        auts.push(id);
    }
    let mut init = vec![d.group.order; size];
    init[0] = 0;
    enumerate_automorphisms(&d.group, &matches, init, &mut |e| {
        if !auts.contains(&e) {
            auts.push(e);
        }
        auts.len() >= MAX_AUTOMORPHISMS
    });

    for e in auts {
        let is_id = e.iter().enumerate().all(|(i, &x)| x as usize == i);
        // `dη = ω − e^*ω` with the coboundary of `NCocycle::coboundary`, which is the
        // convention of the witness returned by the cohomology solver.
        let base = if is_id {
            NCocycle::trivial(d.group.order, 2)
        } else {
            let pulled = d.omega.pullback(&d.group, &d.group, &e)?;
            if pulled.same_phases(&d.omega) {
                NCocycle::trivial(d.group.order, 2)
            } else if let Some(w) = h3.equivalence_witness(&d.omega, &pulled)? {
                w
            } else {
                continue;
            }
        };
        for (k, c) in h2_cocycles.iter().enumerate() {
            // Adding a 2-cocycle keeps `dη = ω − e^*ω`, so a failure here is an error
            // in the witness or the representative and not a candidate to pass over.
            let (step, eta) = combine_eta(size, &base, c, n)
                .ok_or_else(|| format!("H² representative {k} has no common root order"))?;
            if !check_coboundary(d, &e, &eta, n, step) {
                return Err(format!(
                    "automorphism {e:?} with H² representative {k} does not bound ω − e^*ω"
                ));
            }
            let action = match table {
                Presentation::Monomial(t) => solve_monomial_action(d, t, p, &e, &eta, n, step)
                    .map(|(a, b, c)| Action::Monomial(a, b, c)),
                Presentation::Matrix(t) if step == 1 => p
                    .iter()
                    .enumerate()
                    .map(|(i, &j)| intertwiner::gauge(d.n, &t[i], &t[j], &e, &eta))
                    .collect::<Option<Vec<_>>>()
                    .map(Action::Matrix),
                Presentation::Matrix(_) => None,
            };
            if let Some(action) = action {
                return Ok(Some(GaugeWitness {
                    e,
                    step,
                    eta,
                    action,
                }));
            }
        }
    }
    Ok(None)
}

fn is_electric_lagrangian(d: &TwistedCharacters, mults: &[u32]) -> bool {
    mults.len() == d.anyons.len()
        && mults
            .iter()
            .zip(&d.anyons)
            .all(|(&v, a)| v == if a.class == 0 { a.dim } else { 0 })
}

/// A primitive root `y` of order `n · step` with `y ^ step = zeta`.
pub(super) fn root(n: u32, step: u64) -> String {
    if step == 1 {
        format!(
            r#"abbrev y := zeta
theorem prim : IsPrimitiveRoot (y : ℂ) ({n} * 1) := by simpa using primitive
theorem extension : y ^ 1 = zeta := pow_one zeta"#
        )
    } else {
        format!(
            r#"def y := Units.mk0 (Complex.exp (2 * Real.pi * Complex.I / (↑({n} * {step} : ℕ) : ℂ))) (Complex.exp_ne_zero _)
theorem prim : IsPrimitiveRoot (y : ℂ) ({n} * {step}) := Complex.isPrimitiveRoot_exp _ (by decide)
theorem extension : y ^ {step} = zeta := by
  apply Units.ext
  rw [Units.val_pow_eq_pow_val]
  change Complex.exp (2 * Real.pi * Complex.I / (↑({n} * {step} : ℕ) : ℂ)) ^ {step} =
    Complex.exp (2 * Real.pi * Complex.I / ({n} : ℂ))
  rw [← Complex.exp_nat_mul]
  congr 1
  push_cast
  field_simp"#
        )
    }
}

pub(super) fn append(
    d: &TwistedCharacters,
    category: &ModularCategory,
    table: Presentation<'_>,
    claims: &[&ModularClaim],
    source: &mut String,
    names: &mut Vec<String>,
    facts: &mut crate::modular::Obligations,
) -> Result<(), String> {
    let rank = category.dims.len();
    let requests = claims
        .iter()
        .enumerate()
        .filter_map(|(i, claim)| match claim {
            ModularClaim::Symmetry(p)
                if super::is_permutation(p, rank) && !p.iter().copied().eq(0..rank) =>
            {
                Some((i, p))
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    if requests.is_empty() {
        return Ok(());
    }
    let h2_cocycles = h2_representatives(&d.group)?;
    let h3 = GroupCohomology::compute(&d.group, 3)?;
    let n = d.n;
    let size = d.group.order;
    let electric_only = category.lagrangians.len() == 1
        && is_electric_lagrangian(d, &category.lagrangians[0].multiplicities);
    let mut imported = false;

    for (claim_idx, p) in requests {
        let Some(w) = find_witness(d, table, &h2_cocycles, &h3, p)? else {
            continue;
        };
        if !imported {
            let extra = match table {
                Presentation::Monomial(_) => {
                    source.insert_str(0, "import WeylLib.TwistedDoubleLift\n");
                    ""
                }
                Presentation::Matrix(_) => {
                    source.insert_str(0, "import WeylLib.TwistedMatrixLift\n");
                    " relation pos"
                }
            };
            imported = true;
            if electric_only {
                // The transported algebra is the listed boundary: same multiplicities.
                writeln!(
                    source,
                    r#"def listedMult (j : I) := (#{:?} : Array Nat)[j.val]!
theorem listedElectric :
    ∀ j, Module.finrank ℂ (X j ⟶ (Electric.algebra w).X) = listedMult j :=
  valid.electric primitive{extra} listedMult (by decide +kernel)
#print axioms listedElectric"#,
                    category.lagrangians[0].multiplicities
                )
                .unwrap();
                names.push("listedElectric".into());
            }
        }
        let is_id = w.e.iter().enumerate().all(|(i, &x)| x as usize == i);
        let aut_def = if is_id {
            "def aut : Label ≃* Label := MulEquiv.refl Label".to_string()
        } else {
            let mut inv = vec![0u32; size as usize];
            for (i, &img) in w.e.iter().enumerate() {
                inv[img as usize] = i as u32;
            }
            format!(
                r#"def autFwd := {}
def autInv := {}
def aut : Label ≃* Label where
  toFun x := ⟨Fin.ofNat {size} (autFwd x.id.val)⟩
  invFun x := ⟨Fin.ofNat {size} (autInv x.id.val)⟩
  left_inv := by unfold Function.LeftInverse; decide +kernel
  right_inv := by unfold Function.RightInverse Function.LeftInverse; decide +kernel
  map_mul' := by decide +kernel"#,
                packed(&w.e),
                packed(&inv)
            )
        };
        let step = w.step;
        writeln!(
            source,
            r#"
namespace Exchange{claim_idx}
{aut_def}
def etaTable := {}
def image (i : I) := (#{p:?} : Array I)[i.val]!"#,
            packed(&w.eta)
        )
        .unwrap();
        let proof = match w.action {
            Action::Monomial(perm, inv_perm, scale) => {
                let root_def = root(n, step);
                writeln!(
                    source,
                    r#"def permTable := {}
def invPermTable := {}
def scaleTable := {}
def liftData : data.GaugeLift {n} {step} where
  e := aut
  eta a b := etaTable (a.id.val * {size} + b.id.val)
  image := image
  dimEq := by decide +kernel
  perm i k := permTable (offsets i.val + k)
  invPerm i k := invPermTable (offsets (image i).val + k)
  scale i k := scaleTable (offsets i.val + k)
theorem liftValid : liftData.Valid := by
  refine ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel⟩
{root_def}
def auto := liftData.gaugeAuto valid primitive prim extension liftValid"#,
                    packed(&perm),
                    packed(&inv_perm),
                    packed(&scale)
                )
                .unwrap();
                "liftData.onSimples valid primitive prim extension liftValid i"
            }
            Action::Matrix(blocks) => {
                writeln!(
                    source,
                    r#"{}
def liftData : data.GaugeLift {n} where
  e := aut
  eta a b := etaTable (a.id.val * {size} + b.id.val)
  image := image
  mat i a b := entryTable[entryOffsets i.val + a.val * dims (image i).val + b.val]!
theorem liftValid : liftData.Valid := by decide +kernel
{checks}
def auto := liftData.gaugeAuto valid primitive liftValid"#,
                    intertwiner::encode(&blocks),
                    checks = intertwiner::acts("liftData", rank)
                )
                .unwrap();
                "liftData.onSimples relation pos valid primitive liftValid i (acts i)"
            }
        };
        writeln!(
            source,
            r#"theorem braidedLift :
    Nonempty auto.centerFunctor.Braided ∧ auto.centerFunctor.IsEquivalence ∧
      auto.centerFunctor.Linear ℂ :=
  auto.braidedLift
theorem onSimples (i : I) : Nonempty (auto.centerFunctor.obj (X i) ≅ X (image i)) :=
  {proof}
#print axioms braidedLift
#print axioms onSimples"#,
        )
        .unwrap();
        names.push(format!("Exchange{claim_idx}.braidedLift"));
        names.push(format!("Exchange{claim_idx}.onSimples"));
        facts.lift(claim_idx, &format!("Exchange{claim_idx}"));
        if electric_only {
            writeln!(
                source,
                r#"theorem transport0 :
    Nonempty (auto.centerFunctor.mapMon.obj (Mon.mk (Electric.algebra w).X) ≅
      Mon.mk (Electric.algebra w).X) :=
  ⟨auto.electricIso⟩
#print axioms transport0"#
            )
            .unwrap();
            names.push(format!("Exchange{claim_idx}.transport0"));
            facts.bind(
                claim_idx,
                Fact::Transport,
                format!("Exchange{claim_idx}.transport0"),
            );
        }
        writeln!(source, "end Exchange{claim_idx}").unwrap();
    }
    Ok(())
}
