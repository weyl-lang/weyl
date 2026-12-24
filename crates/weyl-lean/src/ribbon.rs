use std::fmt::Write;

use weyl_num::{Cyclotomic, cyclotomic_polynomial};
use weyl_topo::solve::Poly;

use crate::lean::{LeanProject, decide};

pub(crate) fn value(c: &Cyclotomic) -> String {
    let terms = c
        .coeffs()
        .iter()
        .map(|q| format!("({})/{}", q.numer(), q.denom()))
        .collect::<Vec<_>>();
    format!("[{}]", terms.join(","))
}

pub fn check_points(n: u32, equations: &[Poly], points: &[&[Cyclotomic]]) -> Result<(), String> {
    if points.is_empty() {
        return Ok(());
    }
    if equations
        .iter()
        .any(|eq| eq.order() != n || points.iter().any(|p| p.len() != eq.vars()))
        || points.iter().flat_map(|p| p.iter()).any(|c| c.order() != n)
    {
        return Err("inconsistent field or dimension in Lean point certificate".into());
    }
    let project = LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        return Err(format!("Ribbon verification requires Lean: {reason}"));
    }
    let mut source = String::from("import WeylLib.RibbonCheck\n");
    let phi = cyclotomic_polynomial(n);
    writeln!(source,"\nopen RibbonCheck\nset_option maxHeartbeats 4000000\nset_option maxRecDepth 8192\ndef modulus : Value := {:?}", &phi[..phi.len()-1]).unwrap();
    let mut names = Vec::new();
    for (i, eq) in equations.iter().enumerate() {
        let terms = eq
            .terms()
            .map(|(m, c)| {
                let vars =
                    m.0.iter()
                        .enumerate()
                        .flat_map(|(i, e)| std::iter::repeat_n(i, usize::from(*e)))
                        .collect::<Vec<_>>();
                format!("({},{vars:?})", value(c))
            })
            .collect::<Vec<_>>();
        writeln!(source, "def eq{i} : Equation := [{}]", terms.join(",")).unwrap();
    }
    let ids = (0..equations.len())
        .map(|i| format!("eq{i}"))
        .collect::<Vec<_>>();
    for (i, p) in points.iter().enumerate() {
        let entries = p.iter().map(value).collect::<Vec<_>>();
        writeln!(
            source,
            "def point{i} : Array Value := #[{}]",
            entries.join(",")
        )
        .unwrap();
        decide(
            &mut source,
            &mut names,
            format!("ribbonPoint{i}"),
            &format!("[{}].all (holds modulus point{i})", ids.join(",")),
        );
    }
    project.certify(&source, &names)
}
