use crate::lean::{LeanProject, decide};
use std::fmt::Write;
use weyl_num::{Cyclotomic, Rational, cyclotomic_polynomial};
use weyl_topo::modular::ModularData;

fn array(items: impl IntoIterator<Item = String>) -> String {
    format!("#[{}]", items.into_iter().collect::<Vec<_>>().join(","))
}

fn entry(c: &Cyclotomic, factor: u32) -> Result<String, String> {
    let scaled = c.scale(&Rational::from_i64(factor.into()));
    if !scaled.coeffs().iter().all(Rational::is_integer) {
        return Err("nonintegral scaled modular entry".into());
    }
    Ok(format!(
        "[{}]",
        scaled
            .coeffs()
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",")
    ))
}

pub fn check(data: ModularData<'_>, vectors: &[Vec<u32>]) -> Result<(), String> {
    verify(data, vectors, None, &[], None)
}

pub fn check_subgroups(
    double: &weyl_topo::QuantumDouble,
    multiplicities: impl Fn(&[u32]) -> Result<Vec<u32>, String>,
) -> Result<(), String> {
    let subgroups = double.group.subgroups();
    let vectors = subgroups
        .iter()
        .map(|k| multiplicities(k))
        .collect::<Result<Vec<_>, _>>()?;
    verify(
        double.modular(),
        &vectors,
        None,
        &[],
        Some((double, &subgroups)),
    )
}

fn twist_table(g: &weyl_group::FinGroup, w: &weyl_topo::NCocycle) -> String {
    format!(
        "(⟨{}, #{:?}, {}, #{:?}⟩ : Twist)",
        g.order, g.mul, w.den, w.values
    )
}

pub fn cohomology<'a>(
    cocycles: impl Iterator<Item = &'a (weyl_group::FinGroup, weyl_topo::NCocycle)>,
    witnesses: &[weyl_topo::cohomology::CohomologyWitness],
) -> Result<(), String> {
    let mut source = format!(
        "import Std\n{}\nopen ModularCheck\nset_option maxHeartbeats 8000000\nset_option maxRecDepth 8192\n",
        include_str!("../../../lean/TwistCheck.lean")
    );
    let mut claims = std::collections::BTreeSet::new();
    let closed = |g, w: &weyl_topo::NCocycle| format!("{}.closed {}", twist_table(g, w), w.degree);
    for (g, w) in cocycles {
        claims.insert(closed(g, w));
    }
    use weyl_topo::cohomology::CohomologyWitness;
    for witness in witnesses {
        match witness {
            CohomologyWitness::Equivalent(g, a, b, p) => {
                claims.insert(closed(g, a));
                claims.insert(closed(g, b));
                claims.insert(format!(
                    "Twist.equivalent {} {} {} {}",
                    twist_table(g, a),
                    twist_table(g, b),
                    twist_table(g, p),
                    a.degree
                ));
            }
            CohomologyWitness::Admissible(g, w, k, p) => {
                claims.insert(closed(g, w));
                let t = twist_table(g, w);
                claims.insert(format!("{t}.trivializes #{k:?} {} #{:?}", p.den, p.values));
            }
        }
    }
    if claims.is_empty() {
        return Ok(());
    }
    let mut names = Vec::new();
    for (i, stmt) in claims.iter().enumerate() {
        decide(
            &mut source,
            &mut names,
            format!("cochain{i}"),
            &format!("({stmt})"),
        );
    }
    LeanProject::discover().certify(&source, &names)
}

pub fn check_twisted(
    double: &weyl_topo::TwistedQuantumDouble,
    vectors: &[Vec<u32>],
    actions: &[(&[u32], &weyl_topo::NCocycle)],
) -> Result<(), String> {
    if vectors.len() != actions.len() {
        return Err("each boundary requires a subgroup and a cochain".into());
    }
    if !actions.is_empty() && double.omega.values.iter().any(|&x| x != 0) {
        return Err("subgroup projectors require an untwisted bulk".into());
    }
    verify(double.modular(), vectors, Some(double), actions, None)
}

fn character_table<F: Fn(u32, u32) -> Cyclotomic>(
    group: &weyl_group::FinGroup,
    rank: usize,
    character: impl Fn(usize) -> F,
) -> Result<String, String> {
    let mut rows = Vec::with_capacity(rank);
    for i in 0..rank {
        let chi = character(i);
        let mut row = Vec::with_capacity(group.mul.len());
        for a in 0..group.order {
            for t in 0..group.order {
                row.push(entry(&chi(a, t), 1)?);
            }
        }
        rows.push(array(row));
    }
    Ok(format!(
        "def groupData : DoubleTable := ⟨#{:?}, #{:?}, {}⟩\n",
        group.mul,
        group.inv,
        array(rows)
    ))
}

fn verify(
    data: ModularData<'_>,
    vectors: &[Vec<u32>],
    twist: Option<&weyl_topo::TwistedQuantumDouble>,
    actions: &[(&[u32], &weyl_topo::NCocycle)],
    boundaries: Option<(&weyl_topo::QuantumDouble, &[Vec<u32>])>,
) -> Result<(), String> {
    let m = data.anyons.len();
    if data.n == 0
        || data.s.len() != m
        || data.s.iter().any(|r| r.len() != m)
        || data.t.len() != m
        || data
            .s
            .iter()
            .flatten()
            .chain(data.t)
            .any(|c| c.order() != data.n)
    {
        return Err("invalid modular table dimensions or coefficient field".into());
    }
    let p = cyclotomic_polynomial(data.n);
    let dims = data.anyons.iter().map(|a| a.dim).collect::<Vec<_>>();
    let mut source = include_str!("../../../lean/ModularCheck.lean").to_owned();
    source.push_str(
        "\nopen ModularCheck\nset_option maxHeartbeats 8000000\nset_option maxRecDepth 16384\n",
    );
    let mut dual = Vec::new();
    let mut rows = Vec::new();
    let mut fusion = Vec::new();
    for i in 0..m {
        dual.push(data.conjugate(i).ok_or("invalid charge conjugation")?);
        rows.push(array(
            data.s[i]
                .iter()
                .map(|c| entry(c, data.order))
                .collect::<Result<Vec<_>, _>>()?,
        ));
        let mut products = Vec::new();
        for j in 0..m {
            let ns = (0..m)
                .map(|k| data.fusion(i, j, k))
                .collect::<Option<Vec<_>>>()
                .ok_or("nonintegral fusion coefficient")?;
            products.push(format!("#{ns:?}"));
        }
        fusion.push(array(products));
    }
    let t = array(
        data.t
            .iter()
            .map(|c| entry(c, 1))
            .collect::<Result<Vec<_>, _>>()?,
    );
    writeln!(
        source,
        "def table : Data := ⟨{:?}, {}, {}, #{dims:?}, {}, {t}, #{dual:?}, {}⟩",
        &p[..p.len() - 1],
        data.n,
        data.order,
        array(rows),
        array(fusion)
    )
    .unwrap();
    if let Some(d) = twist {
        source.push_str(include_str!("../../../lean/TwistCheck.lean"));
        writeln!(
            source,
            "\ndef twist : Twist := {}",
            twist_table(&d.group, &d.omega)
        )
        .unwrap();
    }
    if let Some((d, _)) = boundaries {
        source.push_str(&character_table(&d.group, m, |i| {
            let ribbon = d.creating(i);
            move |a, t| ribbon.coefficient(t, a)
        })?);
    } else if let Some(d) = twist.filter(|_| !actions.is_empty()) {
        source.push_str(&character_table(&d.group, m, |i| {
            move |a, t| d.character_at(i, a, t)
        })?);
    }
    let mut names = vec![];
    let mut prove = |name: String, goal: String| decide(&mut source, &mut names, name, &goal);
    if twist.is_some() {
        prove("twistValid".into(), "twist.valid".into());
        for (i, (sub, psi)) in actions.iter().enumerate() {
            prove(
                format!("trivialization{i}"),
                format!("twist.trivializes #{sub:?} {} #{:?}", psi.den, psi.values),
            );
        }
    }
    prove("modularShape".into(), "table.valid".into());
    for i in 0..m {
        prove(format!("modularRow{i}"), format!("table.row {i}"));
    }
    if boundaries.is_some() || !actions.is_empty() {
        prove("doubleValid".into(), "groupData.valid table".into());
        for i in 0..m {
            prove(
                format!("characterRow{i}"),
                format!("groupData.orthogonal table {i}"),
            );
        }
    }
    for (i, v) in vectors.iter().enumerate() {
        let goal = if let Some((_, subgroups)) = boundaries {
            format!("groupData.absorbs table #{:?} #{v:?} 1 #[]", subgroups[i])
        } else if let Some((k, psi)) = actions.get(i) {
            format!(
                "groupData.absorbs table #{k:?} #{v:?} {} #{:?}",
                psi.den, psi.values
            )
        } else {
            format!("table.boundary #{v:?}")
        };
        prove(format!("modularBoundary{i}"), goal);
    }
    LeanProject::discover().certify(&source, &names)
}

pub fn lagrangian(
    theory: &weyl_group::AbelianDouble,
    subgroup: &weyl_group::AnyonSubgroup,
) -> Result<(), String> {
    metric_group(theory, Some(subgroup))
}

pub fn metric_group(
    theory: &impl weyl_group::AnyonTheory,
    subgroup: Option<&weyl_group::AnyonSubgroup>,
) -> Result<(), String> {
    let ids = theory.anyons();
    let product = array(ids.iter().map(|&a| {
        array(ids.iter().map(|&b| {
            theory
                .fuse(a, b)
                .unique()
                .map_or(ids.len(), |c| c.0 as usize)
                .to_string()
        }))
    }));
    let phases = array(ids.iter().map(|&a| {
        let t = theory.spin(a);
        format!("({}, {})", t.num, t.den)
    }));
    let mut source = format!(
        r#"import Std
set_option maxHeartbeats 8000000
def phases : Array (Nat × Nat) := {phases}
def product : Array (Array Nat) := {product}
def ids := List.range phases.size
def den := phases.foldl (fun d t => Nat.lcm d t.2) 1
def spin (a : Nat) := phases[a]!.1 * (den / phases[a]!.2)
def op (a b : Nat) := product[a]![b]!
def braid (a b : Nat) := (spin (op a b) + 2 * den - spin a - spin b) % den
def metric : Bool :=
  phases.size > 0 && den > 0 && spin 0 == 0 &&
  ids.all fun a =>
    spin a < den && op 0 a == a &&
    (ids.any fun b => op a b == 0 && spin a == spin b) &&
    (a == 0 || ids.any fun b => braid a b != 0) &&
    ids.all fun b =>
      op a b < phases.size && op a b == op b a &&
      ids.all fun c =>
        op (op a b) c == op a (op b c) &&
        braid a (op b c) == (braid a b + braid a c) % den
theorem metricGroup : metric = true := by decide +kernel
#print axioms metricGroup
"#
    );
    let mut names = vec!["metricGroup".to_owned()];
    if let Some(group) = subgroup {
        let labels = group.elements.iter().map(|a| a.0).collect::<Vec<_>>();
        writeln!(
            source,
            r#"
def labels : List Nat := {labels:?}
def lagrangian : Bool :=
  labels.contains 0 && labels.eraseDups.length == labels.length &&
  labels.length ^ 2 == phases.size &&
  (labels.all fun a => a < phases.size && spin a == 0 &&
    labels.all fun b => labels.contains (op a b)) &&
  ids.all fun i => labels.contains i == labels.all (fun a => braid a i == 0)
theorem condensed : lagrangian = true := by decide +kernel
#print axioms condensed"#
        )
        .unwrap();
        names.push("condensed".to_owned());
    }
    LeanProject::discover().certify(&source, &names)
}
