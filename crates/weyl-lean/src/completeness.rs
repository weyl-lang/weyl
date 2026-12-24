use crate::lean::{LeanProject, audited};
use std::{collections::BTreeMap, fmt::Write};
use weyl_num::Cyclotomic;
use weyl_topo::solve::{Monomial, Poly, Solutions};

type Combination = BTreeMap<(usize, Monomial), Cyclotomic>;
type Pivots = BTreeMap<Monomial, (Poly, Combination)>;

fn reduce(mut row: Poly, rows: &Pivots) -> (Poly, Combination) {
    let one = Monomial::one(row.vars());
    let mut combination = Combination::new();
    while let Some((lm, c)) = row.leading() {
        let Some((basis, trace)) = rows.get(lm) else {
            break;
        };
        for (key, v) in trace {
            let entry = combination
                .entry(key.clone())
                .or_insert_with(|| Cyclotomic::zero(row.order()));
            *entry = &*entry + &(c * v);
        }
        row.sub_multiple(&c.clone(), &one, basis);
    }
    combination.retain(|_, v| !v.is_zero());
    (row, combination)
}

fn membership(
    generators: &[Poly],
    basis: &[Poly],
    vars: usize,
    mut budget: usize,
) -> Option<Vec<Combination>> {
    if basis.is_empty() {
        return Some(vec![]);
    }
    let n = basis[0].order();
    let mut rows = Pivots::new();
    let mut frontier = vec![(Monomial::one(vars), 0)];
    let max_degree = basis.iter().map(Poly::degree).max()? + 1;
    for degree in 0..=max_degree {
        for (m, _) in &frontier {
            for (i, g) in generators.iter().enumerate().filter(|(_, g)| !g.is_zero()) {
                budget = budget.checked_sub(1)?;
                let mut row = Poly::zero(n, vars);
                row.sub_multiple(&-&Cyclotomic::one(n), m, g);
                let (row, mut trace) = reduce(row, &rows);
                if let Some((lm, c)) = row.leading() {
                    let inv = c.inv()?;
                    for x in trace.values_mut() {
                        *x = &-&*x * &inv;
                    }
                    trace.insert((i, m.clone()), inv.clone());
                    rows.insert(lm.clone(), (row.scale(&inv), trace));
                }
            }
        }
        let cert: Option<Vec<_>> = basis
            .iter()
            .map(|b| {
                let (rest, trace) = reduce(b.clone(), &rows);
                rest.is_zero().then_some(trace)
            })
            .collect();
        if cert.is_some() {
            return cert;
        }
        if degree == max_degree {
            break;
        }
        frontier = frontier
            .into_iter()
            .flat_map(|(m, start)| (start..vars).map(move |j| (m.mul(&Monomial::var(vars, j)), j)))
            .take(budget.saturating_add(1))
            .collect();
        if frontier.len() > budget {
            return None;
        }
    }
    None
}

fn quotient(mut row: Poly, basis: &[Poly]) -> Option<Combination> {
    let mut trace = Combination::new();
    while let Some((m, c)) = row.leading() {
        let (i, q, factor) = basis.iter().enumerate().find_map(|(i, g)| {
            let (lm, lc) = g.leading()?;
            Some((i, lm.quotient_of(m)?, c * &lc.inv()?))
        })?;
        row.sub_multiple(&factor, &q, &basis[i]);
        trace.insert((i, q), factor);
    }
    Some(trace)
}

fn number(c: &Cyclotomic) -> Option<String> {
    let mut terms = Vec::new();
    for (i, q) in c.coeffs().iter().enumerate() {
        if q.is_zero() {
            continue;
        }
        let a = if q.is_integer() {
            format!("({q})")
        } else {
            format!("({}/{})", q.numer(), q.denom())
        };
        terms.push(if i == 0 { a } else { format!("{a} * ζ^{i}") });
    }
    Some(match terms.len() {
        0 => "0".into(),
        1 if c.as_rational().is_some() => terms.pop()?,
        _ => format!("({})", terms.join(" + ")),
    })
}

fn term(m: &Monomial, c: &Cyclotomic, vars: &[usize]) -> Option<String> {
    let mut s = number(c)?;
    for (j, e) in m.0.iter().enumerate() {
        if *e > 0 {
            write!(s, " * x{}", vars[j]).unwrap();
        }
        if *e > 1 {
            write!(s, "^{e}").unwrap();
        }
    }
    Some(s)
}

fn poly(p: &Poly, vars: &[usize]) -> Option<String> {
    if p.is_zero() {
        return Some("0".into());
    }
    Some(
        p.terms()
            .map(|(m, c)| term(m, c, vars))
            .collect::<Option<Vec<_>>>()?
            .join(" + "),
    )
}

fn combination(trace: &Combination, vars: &[usize], label: &str) -> Option<String> {
    if trace.is_empty() {
        return Some("ring".into());
    }
    let terms = trace
        .iter()
        .map(|((i, m), c)| Some(format!("({}) * {label}{i}", term(m, c, vars)?)))
        .collect::<Option<Vec<_>>>()?;
    Some(format!("linear_combination {}", terms.join(" + ")))
}

fn radical_proof(mut row: Poly, basis: &[Poly], vars: &[usize], budget: usize) -> Option<String> {
    let mut steps = Vec::new();
    let mut exponent = 1usize;
    loop {
        let rem = row.normal_form(basis);
        let trace = quotient(row.sub(&rem), basis)?;
        let proof = combination(&trace, vars, "g")?;
        if rem.is_zero() {
            let mut result = proof;
            for (p, reduction) in steps.into_iter().rev() {
                result = format!(
                    "have nil : ({p} : K)^2 = 0 := (by {}); have red : ({p} : K) = 0 := eq_zero_of_pow_eq_zero nil; {}",
                    result, reduction
                );
            }
            return Some(result);
        }
        exponent = exponent.checked_mul(2)?;
        if exponent > budget || rem.len().checked_mul(rem.len())? > budget {
            return None;
        }
        let reduction = if proof == "ring" {
            "linear_combination red".to_owned()
        } else {
            format!("{proof} + red")
        };
        steps.push((poly(&rem, vars)?, reduction));
        row = rem.mul(&rem);
    }
}

fn trace(t: &Combination) -> String {
    let terms = t
        .iter()
        .map(|((i, m), c)| format!("({i},{},{:?})", crate::ribbon::value(c), m.0))
        .collect::<Vec<_>>();
    format!("[{}]", terms.join(","))
}

fn polynomials(ps: &[Poly]) -> String {
    let rows = ps
        .iter()
        .map(|p| {
            let terms = p
                .terms()
                .rev()
                .map(|(m, c)| format!("({},{:?})", crate::ribbon::value(c), m.0))
                .collect::<Vec<_>>();
            format!("[{}]", terms.join(","))
        })
        .collect::<Vec<_>>();
    format!("#[{}]", rows.join(","))
}

fn basis_source(
    n: u32,
    vars: usize,
    gens: &[Poly],
    basis: &[Poly],
    reverse: &[Combination],
    names: &mut Vec<String>,
) -> Option<String> {
    let phi = weyl_num::cyclotomic_polynomial(n);
    let mut pairs = Vec::new();
    for (i, f) in basis.iter().enumerate() {
        let mut row = Vec::new();
        let (m, c) = f.leading()?;
        for g in &basis[..i] {
            let (k, d) = g.leading()?;
            let lcm = m.lcm(k);
            let mut critical = Poly::zero(n, vars);
            critical.sub_multiple(&-d, &m.quotient_of(&lcm)?, f);
            critical.sub_multiple(c, &k.quotient_of(&lcm)?, g);
            row.push(trace(&quotient(critical, basis)?));
        }
        pairs.push(format!("#[{}]", row.join(",")));
    }
    let forward = gens
        .iter()
        .map(|g| Some(trace(&quotient(g.clone(), basis)?)))
        .collect::<Option<Vec<_>>>()?;
    let mut s = format!(
        "\nopen RibbonCheck\nset_option maxHeartbeats 16000000\nset_option maxRecDepth 16384\ndef modulus : Value := {:?}\ndef equations : Array Equation := {}\ndef basis : Array Equation := {}\n",
        &phi[..phi.len() - 1],
        polynomials(gens),
        polynomials(basis)
    );
    let mut prove = |name: String, goal: String| {
        writeln!(
            s,
            "theorem {name} : {goal} = true := by decide +kernel\n#print axioms {name}"
        )
        .unwrap();
        names.push(name);
    };
    prove(
        "ribbonBasis".into(),
        format!("wellFormed modulus {vars} equations basis"),
    );
    for (i, row) in forward.iter().enumerate() {
        if !gens[i].is_zero() {
            prove(
                format!("generator{i}"),
                format!("represented modulus equations[{i}]! basis {row} none"),
            );
        }
    }
    for (i, row) in pairs.iter().enumerate() {
        prove(
            format!("basisRow{i}"),
            format!(
                "basisRow modulus equations basis {i} {} {row}",
                trace(&reverse[i])
            ),
        );
    }
    Some(s)
}

fn source(
    n: u32,
    vars: usize,
    equations: &[Poly],
    raw: &Solutions,
    budget: usize,
    names: &mut Vec<String>,
) -> Option<(String, bool)> {
    let cert = raw.certificate.as_ref()?;
    let points = raw.points().collect::<Vec<_>>();
    let all = (0..vars).collect::<Vec<_>>();
    let free = &cert.free;
    let m = free.len();
    let basis = &cert.basis;
    let mut s = String::from(
        "import Mathlib.Tactic.LinearCombination\nimport Mathlib.Tactic.NormNum\nimport Mathlib.Tactic.Ring\nset_option maxHeartbeats 16000000\nset_option maxRecDepth 16384\ntheorem ribbonExhaustive {K : Type} [Field K] [CharZero K]\n",
    );
    let cyclotomic = n > 2
        && equations
            .iter()
            .chain(basis)
            .flat_map(Poly::terms)
            .any(|(_, c)| c.as_rational().is_none())
        || points
            .iter()
            .flat_map(|p| p.iter())
            .any(|c| c.as_rational().is_none());
    if cyclotomic {
        let phi = weyl_num::cyclotomic_polynomial(n)
            .iter()
            .enumerate()
            .filter(|(_, c)| **c != 0)
            .map(|(i, c)| format!("({c}) * ζ^{i}"))
            .collect::<Vec<_>>()
            .join(" + ");
        writeln!(s, "    (ζ : K) (hζ : {phi} = 0)").ok()?;
    }
    for j in &all {
        writeln!(s, "    (x{j} : K)").ok()?;
    }
    for (i, p) in equations.iter().enumerate() {
        if !p.is_zero() {
            writeln!(s, "    (h{i} : ({} : K) = 0)", poly(p, &all)?).ok()?;
        }
    }
    let mut goals = vec![];
    for p in &points {
        let coords = p
            .iter()
            .enumerate()
            .map(|(j, z)| Some(format!("x{j} = {}", number(z)?)))
            .collect::<Option<Vec<_>>>()?;
        goals.push(format!("({})", coords.join(" ∧ ")));
    }
    goals.push("False".into());
    writeln!(s, "    : {} := by", goals.join(" ∨ ")).ok()?;
    for step in &cert.steps {
        let x = step.variable;
        writeln!(
            s,
            "  have e{x} : x{x} = {} := by linear_combination {} * h{}\n  subst x{x}",
            poly(&step.image, &all)?,
            number(&step.multiplier)?,
            step.index
        )
        .ok()?;
    }
    let mut reduced = vec![Poly::zero(n, m); vars];
    for (i, j) in free.iter().enumerate() {
        reduced[*j] = Poly::var(n, m, i);
    }
    for step in cert.steps.iter().rev() {
        reduced[step.variable] = step.image.substitute(&reduced, m);
    }
    let gens = equations
        .iter()
        .map(|p| p.substitute(&reduced, m))
        .collect::<Vec<_>>();
    let proofs = membership(&gens, basis, m, budget)?;
    let certified = basis_source(n, m, &gens, basis, &proofs, names)?;
    if !raw.is_finite_and_rational() {
        return Some((
            include_str!("../../../lean/WeylLib/RibbonCheck.lean").to_owned() + &certified,
            false,
        ));
    }
    for (i, (b, trace)) in basis.iter().zip(proofs).enumerate() {
        writeln!(
            s,
            "  have g{i} : ({} : K) = 0 := by {}",
            poly(b, free)?,
            combination(&trace, free, "h")?
        )
        .ok()?;
    }
    let one = Poly::constant(n, m, Cyclotomic::one(n));
    let mut remaining = one.clone();
    let mut zeros = Vec::new();
    for (i, p) in points.iter().enumerate() {
        let mut selector = one.clone();
        for (j, q) in points.iter().enumerate() {
            if i == j {
                continue;
            }
            let (k, x) = free.iter().enumerate().find(|(_, x)| p[**x] != q[**x])?;
            let factor = Poly::var(n, m, k)
                .sub(&Poly::constant(n, m, q[*x].clone()))
                .scale(&(&p[*x] - &q[*x]).inv()?);
            selector = selector.mul(&factor).normal_form(basis);
        }
        remaining = remaining.sub(&selector);
        let sel = poly(&selector, free)?;
        writeln!(s, "  by_cases z{i} : ({sel} : K) = 0").ok()?;
        writeln!(s, "  case neg =>\n    left").ok()?;
        let mut eqs = Vec::new();
        for (k, x) in free.iter().enumerate() {
            let delta = Poly::var(n, m, k).sub(&Poly::constant(n, m, p[*x].clone()));
            let proof = radical_proof(selector.mul(&delta), basis, free, budget)?;
            writeln!(s,"    have a{x} : ({sel}) * (x{x} - {}) = 0 := by {}\n    have b{x} := sub_eq_zero.mp ((mul_eq_zero.mp a{x}).resolve_left z{i})",number(&p[*x])?,proof).ok()?;
            eqs.push(format!("b{x}"));
        }
        writeln!(
            s,
            "    norm_num [{}]{}",
            eqs.join(","),
            if cyclotomic { " <;> grind only" } else { "" }
        )
        .ok()?;
        writeln!(s, "  right").ok()?;
        zeros.push(format!("z{i}"));
    }
    let proof = radical_proof(remaining.clone(), basis, free, budget)?;
    writeln!(
        s,
        "  have finalZero : ({} : K) = 0 := by {proof}",
        poly(&remaining, free)?
    )
    .ok()?;
    zeros.push("finalZero".into());
    writeln!(s,"  have impossible : (1 : K) = 0 := by linear_combination {}\n  exact one_ne_zero impossible\n#print axioms ribbonExhaustive",zeros.join(" + ")).ok()?;
    if cyclotomic {
        s = s.replace("by ring", "by ring_nf <;> grind only").replace(
            "linear_combination ",
            "linear_combination (norm := ring_nf <;> grind only) ",
        );
    }
    Some((
        s + include_str!("../../../lean/WeylLib/RibbonCheck.lean").strip_prefix("import Std")?
            + &certified,
        true,
    ))
}

pub fn check(
    n: u32,
    vars: usize,
    equations: &[Poly],
    raw: &Solutions,
    budget: usize,
) -> Result<bool, String> {
    if vars == 0 {
        return Ok(false);
    }
    let mut names = Vec::new();
    let Some((source, exhaustive)) = source(n, vars, equations, raw, budget, &mut names) else {
        return Ok(false);
    };
    if exhaustive {
        names.push("ribbonExhaustive".into());
    }
    let output = LeanProject::discover().verified(&source, &names, &[])?;
    if !audited(&output, &names, &[]) {
        return Err(output
            .first_error()
            .unwrap_or_else(|| "Lean rejected Ribbon completeness".into()));
    }
    Ok(exhaustive)
}
