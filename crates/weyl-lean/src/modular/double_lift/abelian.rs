//! Finite abelian doubles. Choose cyclic coordinates to propose a tensorator
//! and scalar changes of basis. The kernel verifies the pentagon, braided
//! square and algebra maps independently of these choices.
use super::super::{ModularCategory, ModularClaim, ModularRow, array, double_algebra};
use std::fmt::Write;
use weyl_num::Cyclotomic;
use weyl_topo::{condensation::VerifiedLagrangian, double::DoubleCharacters};

use super::super::phase::{Coordinates, Phases, Product, integrate};

struct Chart {
    prod: Product,
    flux: Vec<usize>,
    log: Phases,
    coords: Coordinates,
    n: u64,
}

impl Chart {
    fn new(d: &DoubleCharacters, rows: &[ModularRow]) -> Option<Self> {
        let n = u64::from(d.n);
        let roots: Vec<_> = (0..d.n).map(|k| Cyclotomic::root(d.n, k.into())).collect();
        let prod = rows
            .iter()
            .map(ModularRow::pointed_products)
            .collect::<Result<_, _>>()
            .ok()?;
        let mut flux = Vec::new();
        let mut log = Vec::new();
        // In an abelian group every centralizer is the whole group, with
        // the same element numbering. Reuse these characters directly.
        for label in &d.anyons {
            let row = &d.centralizers[label.class];
            flux.push(row.representative as usize);
            log.push(
                (0..d.group.order)
                    .map(|t| {
                        let z = row.table.value(label.irrep, t);
                        roots.iter().position(|r| r == z).map(|x| x as u64)
                    })
                    .collect::<Option<Vec<_>>>()?,
            );
        }
        let coords = Coordinates::new(&prod)?;
        Some(Self {
            prod,
            flux,
            log,
            coords,
            n,
        })
    }

    fn tensorator(&self, p: &[usize]) -> Phases {
        let r = |i: usize, j: usize| self.log[i][self.flux[j]];
        self.coords.tensorator(
            &self.prod,
            self.n,
            |x, y| (r(p[x], p[y]) + self.n - r(x, y)) % self.n,
            |_, _, _| 0,
        )
    }

    fn emit(&self, source: &mut String, size: u32) {
        let rank = self.prod.len();
        let n = self.n;
        let logs = matrix(&self.log);
        let products = matrix(&self.prod);
        let flux = &self.flux;
        writeln!(
            source,
            r#"
namespace Joint
def chart : AbelianChart Label {rank} {n} where
  pos := by decide
  comm := by decide +kernel
  flux i := ⟨(#{flux:?} : Array (Fin {size}))[i.val]!⟩
  log i t := (({logs} : Array (Array ℕ))[i.val]!)[t.id.val]!
  prod i j := (({products} : Array (Array I))[i.val]!)[j.val]!
  unit := 0
  bounded := by decide +kernel
  trivial := by decide +kernel
  character := by decide +kernel
  vacuum := by decide +kernel
  degree := by decide +kernel
  tensor := by decide +kernel
  separate := by decide +kernel
theorem checked : chart.Valid data phi {size} := by constructor <;> decide +kernel
end Joint"#
        )
        .unwrap();
    }
}

fn matrix<T: std::fmt::Debug>(rows: &[Vec<T>]) -> String {
    array(rows.iter().map(|r| format!("#{r:?}")))
}

struct Boundary<'a> {
    id: usize,
    algebra: &'a VerifiedLagrangian,
}

impl Boundary<'_> {
    fn weights(&self, chart: &Chart, labels: &[usize]) -> Option<(u64, Phases)> {
        let (group, psi) = self.algebra.subgroup_witness.as_ref()?;
        if !psi.is_cochain_on(group.len()) {
            return None;
        }
        let channels = labels
            .iter()
            .map(|&i| group.iter().position(|&a| a as usize == chart.flux[i]))
            .collect::<Option<Vec<_>>>()?;
        let values = channels
            .iter()
            .map(|&x| {
                channels
                    .iter()
                    .map(|&y| u64::from(psi.values[x * group.len() + y]))
                    .collect()
            })
            .collect();
        Some((psi.den.into(), values))
    }
}

fn transport(
    source: &mut String,
    chart: &Chart,
    p: &[usize],
    tensor: &Phases,
    from: Boundary<'_>,
    to: Boundary<'_>,
) -> Option<()> {
    let n = chart.n;
    let a = from.id;
    let b = to.id;
    if [from.algebra, to.algebra]
        .iter()
        .any(|v| v.multiplicities.len() != p.len() || v.multiplicities.iter().any(|&x| x > 1))
    {
        return None;
    }
    let support: Vec<_> = from
        .algebra
        .multiplicities
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (v == 1).then_some(i))
        .collect();
    let size = support.len();
    if size * size != p.len() || support.first() != Some(&0) {
        return None;
    }
    let target: Vec<_> = support.iter().map(|&i| p[i]).collect();
    let product = support
        .iter()
        .map(|&i| {
            support
                .iter()
                .map(|&j| support.iter().position(|&k| k == chart.prod[i][j]))
                .collect::<Option<Vec<_>>>()
        })
        .collect::<Option<Vec<_>>>()?;
    let (d, omega) = from.weights(chart, &support)?;
    let (e, eta) = to.weights(chart, &target)?;
    let modulus = n.checked_mul(n)?.checked_mul(d)?.checked_mul(e)?;
    if modulus > u64::MAX / 4 {
        return None;
    }
    let scale = integrate(&product, modulus, |x, y| {
        (tensor[support[x]][support[y]] * (modulus / n) + omega[x][y] % d * (modulus / d) + modulus
            - eta[x][y] % e * (modulus / e))
            % modulus
    })?;
    let table = matrix(&product);
    writeln!(
        source,
        r#"
theorem columns : ∀ i, Induced{a}.v i = Induced{b}.v (image i) := by decide +kernel
def mulIndex (x y : Fin {size}) := (({table} : Array (Array (Fin {size})))[x.val]!)[y.val]!"#
    )
    .unwrap();
    for (s, id, den, v) in [("src", a, d, support), ("dst", b, e, target)] {
        writeln!(source,r#"
def {s}Index (x : Fin {size}) := (#{v:?} : Array I)[x.val]!
theorem {s}Support : ∀ i, Induced{id}.v i = if ∃ x, {s}Index x = i then 1 else 0 := by decide +kernel
def {s} := AbelianChart.waves (C := Joint.chart) relation (by decide +kernel) Joint.checked labelEquiv
  Induced{id}.data {den} (by decide) Induced{id}.f (by intros; rfl) {s}Index mulIndex
  (by unfold Function.Injective; decide +kernel)
  (by change ∀ x, Induced{id}.member (Joint.chart.flux ({s}Index x)) = true; decide +kernel)
  (by
    change ∀ x t, Induced{id}.member t = true →
      ({den} * Joint.chart.log ({s}Index x) t + Induced{id}.f t (Joint.chart.flux ({s}Index x))) % ({n}*{den}) =
        Induced{id}.f (Joint.chart.flux ({s}Index x)) t % ({n}*{den})
    decide +kernel)
  (by decide +kernel)
def {s}Weight (x y : Fin {size}) := Induced{id}.f (Joint.chart.flux ({s}Index x)) (Joint.chart.flux ({s}Index y))"#).unwrap();
    }
    writeln!(source,r#"
def scale (x : Fin {size}) := (#{scale:?} : Array ℕ)[x.val]!
def matchWaves := AbelianChart.change (C := Joint.chart) relation (by decide +kernel) Joint.checked labelEquiv
  lift src dst {modulus} {step} {d} {e} (by decide) (by decide) (by decide) (by decide)
  J (by intros; rfl) srcWeight dstWeight (by intros; rfl) (by intros; rfl)
  {u} {w} (by decide) (by decide) scale (by decide +kernel) (by decide +kernel)
def transport : lift.functor.mapMon.obj (Mon.mk Induced{a}.data.A.X) ≅ Mon.mk Induced{b}.data.A.X :=
  matchWaves.transport"#,step=modulus/n,u=modulus/(n*d),w=modulus/(n*e)).unwrap();
    Some(())
}

pub(super) fn append(
    category: &ModularCategory,
    d: &DoubleCharacters,
    rows: &[ModularRow],
    claims: &[&ModularClaim],
    source: &mut String,
    names: &mut Vec<String>,
    facts: &mut crate::modular::Obligations,
) -> Result<(), String> {
    let Some(chart) = Chart::new(d, rows) else {
        return Err("invalid joint character coordinates".into());
    };
    source.insert_str(0, "import WeylLib.DoubleLiftAbelian\n");
    chart.emit(source, d.group.order);
    let boundary = |j: usize| Boundary {
        id: super::boundary_index(category, claims, j),
        algebra: &category.lagrangians[j],
    };
    for (i, claim) in claims.iter().enumerate() {
        let ModularClaim::Symmetry(p) = claim else {
            continue;
        };
        if p.len() != rows.len() || p.iter().any(|&j| j >= rows.len()) {
            continue;
        }
        let tensor = chart.tensorator(p);
        let j = matrix(&tensor);
        writeln!(source,r#"
namespace Exchange{i}
open CategoryTheory
def image (i : I) : I := (#{p:?} : Array I)[i.val]!
def J (i k : I) := (({j} : Array (Array ℕ))[i.val]!)[k.val]!
def lift := AbelianChart.lift (C := Joint.chart) relation (by decide +kernel) Joint.checked labelEquiv
  image J (by unfold Function.Injective; decide +kernel) (by decide +kernel)
  (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
def braidedLift := lift.braidedLift
theorem onSimples (R : traceTable.Realization) (i : I) :
    Nonempty (lift.functor.obj (TraceTable.simpleObject (R.labels i)) ≅
      TraceTable.simpleObject (R.labels (image i))) :=
  AbelianChart.onSimples (C := Joint.chart) relation (by decide +kernel) Joint.checked labelEquiv lift R i
#print axioms braidedLift
#print axioms onSimples
end Exchange{i}"#).unwrap();
        names.push(format!("Exchange{i}.braidedLift"));
        names.push(format!("Exchange{i}.onSimples"));
        facts.lift(source, i, crate::modular::Action::Abelian);
        let mut extra = String::new();
        let mut audited = Vec::new();
        for (k, target) in category.boundary_action(p).into_iter().enumerate() {
            let scope = format!("Exchange{i}.Transport{k}");
            writeln!(extra, "namespace {scope}\nopen CategoryTheory").unwrap();
            if target >= category.lagrangians.len()
                || transport(
                    &mut extra,
                    &chart,
                    p,
                    &tensor,
                    boundary(k),
                    boundary(target),
                )
                .is_none()
            {
                break;
            }
            for name in ["columns", "srcSupport", "dstSupport", "transport"] {
                writeln!(extra, "#print axioms {name}").unwrap();
                audited.push(format!("{scope}.{name}"));
            }
            writeln!(extra, "end {scope}").unwrap();
        }
        if !audited.is_empty() && audited.len() == 4 * category.lagrangians.len() {
            for k in 0..category.lagrangians.len() {
                let Boundary { id, algebra } = boundary(k);
                if !names.contains(&format!("Induced{id}.multiplicities")) {
                    double_algebra::witness(d.group.order, category.n, id, algebra, source, names)?;
                }
            }
            names.extend(audited);
            source.push_str(&extra);
            facts.exchange(
                source,
                i,
                crate::modular::Action::Abelian,
                category
                    .boundary_action(p)
                    .into_iter()
                    .enumerate()
                    .map(|(k, j)| (boundary(k).id, boundary(j).id)),
            );
        }
    }
    Ok(())
}
