//! Evaluation of claims on concrete groups by the Weyl kernel: the `falsify` clause
//! and the Weyl side of the two-sided instance comparison.

use weyl_num::{Cyclotomic, Rational};
use weyl_topo::{Cocycle, FinGroup, RibbonElement};

use crate::ir::{Claim, GroupTerm, Prop, Term, Theorem};
use crate::library::instance;

/// The verdict on one claim for one choice of the subgroup parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Case {
    /// Each subgroup parameter with its elements (sorted, in the group's numbering).
    pub subgroups: Vec<(String, Vec<u32>)>,
    /// Each cocycle parameter with a representative of its class, on its subgroup with
    /// the elements numbered as they are listed there.
    pub cocycles: Vec<(String, Cocycle)>,
    pub holds: bool,
    /// When it fails: values of the quantified elements that violate the claim.
    pub witness: Option<Vec<(String, u32)>>,
}

/// A refutation found by `falsify`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Counterexample {
    pub group: String,
    pub claim: String,
    pub case: Case,
}

impl std::fmt::Display for Counterexample {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "claim `{}` fails for G = {}", self.claim, self.group)?;
        for (name, elements) in &self.case.subgroups {
            write!(f, ", {name} = {elements:?}")?;
        }
        for (name, value) in self.case.witness.iter().flatten() {
            write!(f, ", {name} = {value}")?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FalsifyReport {
    /// `(group, claim, cases checked)`.
    pub checked: Vec<(String, String, usize)>,
    pub counterexample: Option<Counterexample>,
}

enum Value {
    Label(u32, u32),
    Element(RibbonElement),
}

struct Env<'a> {
    group: &'a FinGroup,
    group_name: &'a str,
    n: u32,
    subgroups: &'a [(String, Vec<u32>)],
    /// Each cocycle with the name of its subgroup.
    cocycles: &'a [(String, String, Cocycle)],
    names: &'a [String],
    values: &'a [u32],
    /// Summation variables in scope, innermost last.
    bound: Vec<(String, u32)>,
}

impl Env<'_> {
    /// The elements a group or subgroup parameter stands for.
    fn domain(&self, name: &str) -> Vec<u32> {
        if name == self.group_name {
            (0..self.group.order).collect()
        } else {
            self.subgroups
                .iter()
                .find(|(n, _)| n == name)
                .expect("validated: bound")
                .1
                .clone()
        }
    }

    fn sum(&mut self, sum: &crate::ir::SumTerm) -> RibbonElement {
        let domains: Vec<Vec<u32>> = sum.binders.iter().map(|(_, d)| self.domain(d)).collect();
        let coefficient = match &sum.inv_card {
            Some(name) => Cyclotomic::from_rational(
                self.n,
                Rational::new_i64(1, self.domain(name).len() as i64).expect("groups are not empty"),
            ),
            None => Cyclotomic::one(self.n),
        };
        let mut out = RibbonElement::zero(self.n);
        let depth = self.bound.len();
        let mut choice = vec![0usize; domains.len()];
        'all: loop {
            self.bound.truncate(depth);
            for (i, (name, _)) in sum.binders.iter().enumerate() {
                self.bound.push((name.clone(), domains[i][choice[i]]));
            }
            let weight = match &sum.alt {
                None => coefficient.clone(),
                Some((mu, a, b)) => {
                    let (_, on, cocycle) = self
                        .cocycles
                        .iter()
                        .find(|(n, _, _)| n == mu)
                        .expect("validated: a cocycle");
                    let elements = self.domain(on);
                    let local = |t: &GroupTerm| {
                        elements
                            .binary_search(&self.element(t))
                            .expect("validated: in the subgroup") as u32
                    };
                    let phase = cocycle.commutator_phase(local(a), local(b));
                    let alt = Cyclotomic::root_of_unity(self.n, i64::from(phase), cocycle.den)
                        .expect("the field holds the values of the cocycle");
                    &coefficient * &alt
                }
            };
            out.add_term(self.element(&sum.g), self.element(&sum.h), &weight);
            for (i, c) in choice.iter_mut().enumerate() {
                *c += 1;
                if *c < domains[i].len() {
                    continue 'all;
                }
                *c = 0;
            }
            break;
        }
        self.bound.truncate(depth);
        out
    }

    fn element(&self, t: &GroupTerm) -> u32 {
        match t {
            GroupTerm::Var(v) => {
                if let Some((_, value)) = self.bound.iter().rev().find(|(n, _)| n == v) {
                    return *value;
                }
                let at = self
                    .names
                    .iter()
                    .position(|n| n == v)
                    .expect("validated: bound");
                self.values[at]
            }
            GroupTerm::One => 0,
            GroupTerm::Mul(a, b) => self.group.multiply(self.element(a), self.element(b)),
            GroupTerm::Inv(a) => self.group.inverse(self.element(a)),
        }
    }

    fn term(&mut self, t: &Term) -> Value {
        match t {
            Term::Label(g, h) => Value::Label(self.element(g), self.element(h)),
            Term::Sum(sum) => Value::Element(self.sum(sum)),
            Term::Unknown(_) => unreachable!("validated: no unknowns in claims"),
            Term::Boundary(name) => {
                let subgroup = &self
                    .subgroups
                    .iter()
                    .find(|(n, _)| n == name)
                    .expect("validated: bound")
                    .1;
                let trivial = Cocycle::trivial(subgroup.len() as u32);
                Value::Element(
                    RibbonElement::boundary(self.n, subgroup, &trivial)
                        .expect("the trivial cocycle is rational"),
                )
            }
            Term::Vacuum => Value::Element(RibbonElement::vacuum(self.n, self.group)),
            Term::S(a) => match self.term(a) {
                Value::Label(g, h) => Value::Label(h, self.group.inverse(g)),
                Value::Element(x) => Value::Element(x.s(self.group)),
            },
            Term::T(a) => match self.term(a) {
                Value::Label(g, h) => Value::Label(g, self.group.multiply(g, h)),
                Value::Element(x) => Value::Element(x.t(self.group)),
            },
            Term::Ground(a) => match self.term(a) {
                Value::Element(x) => Value::Element(x.ground(self.group)),
                Value::Label(..) => unreachable!("ground requires a ribbon element"),
            },
            Term::Mul(a, b) => match (self.term(a), self.term(b)) {
                (Value::Element(x), Value::Element(y)) => Value::Element(x.mul(&y, self.group)),
                _ => unreachable!("validated: only elements are multiplied"),
            },
        }
    }

    fn prop(&mut self, p: &Prop) -> bool {
        match p {
            Prop::GroupEq(a, b) => self.element(a) == self.element(b),
            Prop::Eq(a, b) => match (self.term(a), self.term(b)) {
                (Value::Label(g, h), Value::Label(g2, h2)) => (g, h) == (g2, h2),
                (Value::Element(x), Value::Element(y)) => x == y,
                _ => unreachable!("validated: sorts agree"),
            },
        }
    }
}

/// The value of a closed element term (no quantified elements, no unknowns) on a group,
/// with the given choice of the subgroup parameters.
pub fn closed_element(
    term: &Term,
    group: &FinGroup,
    group_name: &str,
    subgroups: &[(String, Vec<u32>)],
) -> Result<RibbonElement, String> {
    fn check_group_term(gt: &GroupTerm, bound: &[String]) -> Result<(), String> {
        match gt {
            GroupTerm::Var(v) => {
                if bound.iter().any(|b| b == v) {
                    Ok(())
                } else {
                    Err(format!("unbound group variable `{v}` in closed element"))
                }
            }
            GroupTerm::One => Ok(()),
            GroupTerm::Mul(a, b) => {
                check_group_term(a, bound)?;
                check_group_term(b, bound)
            }
            GroupTerm::Inv(a) => check_group_term(a, bound),
        }
    }
    fn check_closed(
        t: &Term,
        group_name: &str,
        subgroups: &[(String, Vec<u32>)],
    ) -> Result<(), String> {
        match t {
            Term::Label(..) | Term::Unknown(_) => {
                Err(format!("`{t}` is not a closed element of the algebra"))
            }
            Term::Vacuum => Ok(()),
            Term::Boundary(name) => {
                if subgroups.iter().any(|(n, _)| n == name) {
                    Ok(())
                } else {
                    Err(format!("unknown subgroup `{name}` in closed element"))
                }
            }
            Term::Sum(sum) => {
                if sum.alt.is_some() {
                    return Err(format!(
                        "`{t}` depends on a cocycle, which has no value here"
                    ));
                }
                let mut bound = Vec::new();
                for (var, dom) in &sum.binders {
                    if dom != group_name && !subgroups.iter().any(|(n, _)| n == dom) {
                        return Err(format!("unknown sum domain `{dom}` in closed element"));
                    }
                    bound.push(var.clone());
                }
                if let Some(dom) = &sum.inv_card
                    && dom != group_name
                    && !subgroups.iter().any(|(n, _)| n == dom)
                {
                    return Err(format!(
                        "unknown cardinality domain `{dom}` in closed element"
                    ));
                }
                check_group_term(&sum.g, &bound)?;
                check_group_term(&sum.h, &bound)
            }
            Term::S(a) | Term::T(a) | Term::Ground(a) => check_closed(a, group_name, subgroups),
            Term::Mul(a, b) => {
                check_closed(a, group_name, subgroups)?;
                check_closed(b, group_name, subgroups)
            }
        }
    }
    let mut seen_names = std::collections::BTreeSet::new();
    for (name, elems) in subgroups {
        if name == group_name {
            return Err(format!(
                "subgroup parameter `{name}` collides with ambient group name `{group_name}`"
            ));
        }
        if !seen_names.insert(name.as_str()) {
            return Err(format!(
                "duplicate subgroup name `{name}` in closed element"
            ));
        }
        let uniq: std::collections::BTreeSet<u32> = elems.iter().copied().collect();
        if elems.is_empty()
            || uniq.len() != elems.len()
            || !uniq.contains(&0)
            || elems.iter().any(|&e| e >= group.order)
            || !elems.iter().all(|&a| {
                uniq.contains(&group.inverse(a))
                    && elems.iter().all(|&b| uniq.contains(&group.multiply(a, b)))
            })
        {
            return Err(format!(
                "`{name}` is not a valid subgroup of `{group_name}`"
            ));
        }
    }
    check_closed(term, group_name, subgroups)?;
    let mut env = Env {
        group,
        group_name,
        n: group.exponent(),
        subgroups,
        cocycles: &[],
        names: &[],
        values: &[],
        bound: Vec::new(),
    };
    match env.term(term) {
        Value::Element(x) => Ok(x),
        Value::Label(..) => Err(format!("`{term}` is a basis label, not an element")),
    }
}

/// Evaluate one claim on a group: one [`Case`] for every choice of the subgroup
/// parameters among all subgroups (not only up to conjugacy).
pub fn evaluate_claim(
    theorem: &Theorem,
    claim: &Claim,
    group: &FinGroup,
) -> Result<Vec<Case>, String> {
    theorem.validate()?;
    let mut with_claim = theorem.clone();
    with_claim.claims = vec![claim.clone()];
    with_claim.validate()?;
    // Every choice of the subgroup parameters, abelian where declared so.
    let all = group.subgroups();
    let abelian = |s: &Vec<u32>| s.iter().all(|a| s.iter().all(|b| group.commute(*a, *b)));
    let mut choices: Vec<Vec<(String, Vec<u32>)>> = vec![Vec::new()];
    for name in theorem.subgroups() {
        let candidates: Vec<&Vec<u32>> = all
            .iter()
            .filter(|s| !theorem.is_abelian(name) || abelian(s))
            .collect();
        choices = choices
            .into_iter()
            .flat_map(|prefix| {
                candidates.iter().map(move |s| {
                    let mut next = prefix.clone();
                    next.push((name.to_string(), (*s).clone()));
                    next
                })
            })
            .collect();
    }
    let mut cases = Vec::new();
    for subgroups in choices {
        // Every class of every cocycle parameter on its subgroup.
        let mut cocycle_choices: Vec<Vec<(String, String, Cocycle)>> = vec![Vec::new()];
        for (name, on) in theorem.cocycles() {
            let elements = &subgroups
                .iter()
                .find(|(n, _)| n == on)
                .expect("validated: a subgroup")
                .1;
            let cohomology = weyl_topo::SecondCohomology::compute(&group.subgroup(elements))?;
            let representatives: Vec<Cocycle> = cohomology
                .classes()
                .iter()
                .map(|c| cohomology.cocycle(c))
                .collect();
            cocycle_choices = cocycle_choices
                .into_iter()
                .flat_map(|prefix| {
                    representatives.iter().map(move |c| {
                        let mut next = prefix.clone();
                        next.push((name.to_string(), on.to_string(), c.clone()));
                        next
                    })
                })
                .collect();
        }
        for cocycles in cocycle_choices {
            // The field has to hold the values of the cocycles.
            let n = cocycles
                .iter()
                .fold(group.exponent(), |n, (_, _, c)| lcm(n, c.den));
            // Every assignment of the quantified elements.
            let mut values = vec![0u32; claim.elements.len()];
            let mut witness = None;
            'elements: loop {
                let mut env = Env {
                    group,
                    group_name: theorem.group()?,
                    n,
                    subgroups: &subgroups,
                    cocycles: &cocycles,
                    names: &claim.elements,
                    values: &values,
                    bound: Vec::new(),
                };
                if claim.hypotheses.iter().all(|h| env.prop(h)) && !env.prop(&claim.conclusion) {
                    witness = Some(
                        claim
                            .elements
                            .iter()
                            .cloned()
                            .zip(values.iter().copied())
                            .collect(),
                    );
                    break;
                }
                for v in values.iter_mut() {
                    *v += 1;
                    if *v < group.order {
                        continue 'elements;
                    }
                    *v = 0;
                }
                break;
            }
            cases.push(Case {
                subgroups: subgroups.clone(),
                cocycles: cocycles.into_iter().map(|(name, _, c)| (name, c)).collect(),
                holds: witness.is_none(),
                witness,
            });
        }
    }
    Ok(cases)
}

fn lcm(a: u32, b: u32) -> u32 {
    fn gcd(a: u32, b: u32) -> u32 {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    a / gcd(a, b) * b
}

/// Run the `falsify` clause: every claim on every listed instance, stopping at the first
/// counterexample.
pub fn falsify(theorem: &Theorem) -> Result<FalsifyReport, String> {
    theorem.validate()?;
    let mut checked = Vec::new();
    for name in &theorem.falsify {
        let group =
            instance(name).ok_or_else(|| format!("`{name}` is not a known finite group"))?;
        for claim in &theorem.claims {
            let cases = evaluate_claim(theorem, claim, &group)?;
            if let Some(case) = cases.iter().find(|c| !c.holds) {
                return Ok(FalsifyReport {
                    checked,
                    counterexample: Some(Counterexample {
                        group: name.clone(),
                        claim: claim.name.clone(),
                        case: case.clone(),
                    }),
                });
            }
            checked.push((name.clone(), claim.name.clone(), cases.len()));
        }
    }
    Ok(FalsifyReport {
        checked,
        counterexample: None,
    })
}
