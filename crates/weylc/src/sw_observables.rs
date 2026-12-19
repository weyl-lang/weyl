//! Exact spin-exchange coefficients of finite-cluster SW Hamiltonians.
use crate::pass::{Pass, PassCx, PassOutcome};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use weyl_hir::{
    ClaimKind, Expr, ExprId, FermiTerm, HirModule, Item, NodeState, PassNode, ScalarExpr,
};
use weyl_num::Rational as Q;
use weyl_syntax::{DiagCode, Diagnostic};

type Transitions = BTreeMap<u64, BTreeMap<u64, Q>>;

fn q(n: i64) -> Q {
    Q::from_i64(n)
}

const UP: u64 = 0x5555_5555_5555_5555;

fn opposite(bits: u64) -> u64 {
    ((bits & UP) << 1) | ((bits >> 1) & UP)
}

fn act(term: &FermiTerm, mut state: u64) -> Option<(u64, i64)> {
    let mut sign = 1;
    for (m, create) in term
        .annihilate
        .iter()
        .rev()
        .map(|m| (*m, false))
        .chain(term.create.iter().rev().map(|m| (*m, true)))
    {
        let bit = 1u64 << m;
        if (state & bit != 0) == create {
            return None;
        }
        if !(state & (bit - 1)).count_ones().is_multiple_of(2) {
            sign = -sign;
        }
        state ^= bit;
    }
    Some((state, sign))
}

fn accumulate(map: &mut Transitions, change: u64, required: u64, value: Q) {
    let entry = map
        .entry(change)
        .or_default()
        .entry(required)
        .or_insert_with(Q::zero);
    *entry = &*entry + &value;
}

fn project(terms: &[FermiTerm], sites: usize) -> Result<Transitions, String> {
    let mut map = Transitions::new();
    let polarized = UP >> (64 - 2 * sites);
    for term in terms {
        if !term.im.is_zero() {
            return Err("unexpected imaginary exchange coefficient".into());
        }
        let mask = |modes: &[u32]| modes.iter().fold(0u64, |bits, m| bits | (1u64 << m));
        let removed = mask(&term.annihilate);
        let added = mask(&term.create);
        let required = removed | opposite(added & !removed);
        if required & opposite(required) != 0 {
            continue;
        }
        let state = required | (polarized & !opposite(required));
        if let Some((image, sign)) = act(term, state) {
            accumulate(&mut map, image ^ state, required, q(sign) * term.re.clone());
        }
    }
    Ok(map)
}

fn squared_norm(entries: &BTreeMap<u64, Q>, sites: usize) -> Q {
    let mut norm = Q::zero();
    for (&a, x) in entries {
        if x.is_zero() {
            continue;
        }
        for (&b, y) in entries.range(..=a) {
            if opposite(a) & b != 0 || y.is_zero() {
                continue;
            }
            let free = sites - (a | b).count_ones() as usize;
            let weight = (if a == b { 1i64 } else { 2 }) << free;
            norm = norm + (x * y) * q(weight);
        }
    }
    norm
}

fn exchanges(mut map: Transitions, sites: usize) -> Result<Vec<Q>, String> {
    let mut couplings = Vec::new();
    for i in 0..sites {
        for j in i + 1..sites {
            let antiparallel = (1u64 << (2 * i)) | (2u64 << (2 * j));
            let change = antiparallel | opposite(antiparallel);
            let state = UP ^ (3u64 << (2 * j));
            let half = map
                .get(&change)
                .into_iter()
                .flat_map(|entries| entries.iter())
                .filter(|(required, _)| **required & state == **required)
                .fold(Q::zero(), |sum, (_, value)| &sum + value);
            if !half.is_zero() {
                for spins in [antiparallel, opposite(antiparallel)] {
                    accumulate(&mut map, change, spins, -half.clone());
                    accumulate(&mut map, 0, spins, half.clone());
                }
            }
            couplings.push(q(2) * half);
        }
    }
    for (change, entries) in map {
        if !squared_norm(&entries, sites).is_zero() {
            if opposite(change) != change {
                return Err("effective Hamiltonian leaves the singly occupied subspace".into());
            }
            return Err(
                "projected operator is not the extracted sum of J_ij (S_i.S_j - 1/4)".into(),
            );
        }
    }
    Ok(couplings)
}

fn diagnostic(message: impl Into<String>) -> Diagnostic {
    Diagnostic::error(DiagCode::E0340, message)
}

fn name(hir: &HirModule, id: ExprId) -> Option<&str> {
    match &hir.exprs[id] {
        Expr::Ref { name, .. } | Expr::ScalarRef(name) => Some(name),
        _ => None,
    }
}

fn request(hir: &HirModule, args: &[ExprId]) -> Result<(String, usize, usize, u8), String> {
    if args.len() != 4 {
        return Err("spin_exchange expects (SW result, site, site, order)".into());
    }
    let target = name(hir, args[0]).ok_or("spin_exchange needs a named SW result")?;
    let model = hir
        .sw_models
        .iter()
        .find(|m| m.name == target)
        .ok_or_else(|| format!("`{target}` is not an SW expansion"))?;
    let integer = |id| match hir.exprs[id] {
        Expr::Number(n) if n > 0 => Ok(n as usize),
        _ => Err("spin_exchange sites and order must be positive integer literals".to_string()),
    };
    let (i, j, order) = (integer(args[1])?, integer(args[2])?, integer(args[3])?);
    let sites = model.modes.len() / 2;
    if !(2..=32).contains(&sites)
        || model.spin.as_ref().is_none_or(|s| {
            s.doublets
                != (0..sites as u32)
                    .map(|i| (2 * i, 2 * i + 1))
                    .collect::<Vec<_>>()
        })
    {
        return Err(
            "spin_exchange requires one declared spin doublet per site in site order".into(),
        );
    }
    if i >= j || j > sites {
        return Err(format!(
            "spin_exchange requires 1 ≤ first site < second site ≤ {sites}"
        ));
    }
    if model.perturbations.len() != 1 || order > model.order as usize {
        return Err("spin_exchange requires a single-parameter expansion computed through the requested order".into());
    }
    Ok((target.into(), i - 1, j - 1, order as u8))
}

pub fn check(hir: &HirModule) -> Vec<Diagnostic> {
    hir.exprs
        .iter()
        .filter_map(|(_, e)| match e {
            Expr::Call { callee, args } if callee == "spin_exchange" => {
                request(hir, args).err().map(diagnostic)
            }
            _ => None,
        })
        .collect()
}

struct Evaluator<'a> {
    cx: &'a PassCx,
    cache: BTreeMap<(String, u8), Vec<Q>>,
}

impl Evaluator<'_> {
    fn eval(&mut self, id: ExprId, depth: usize) -> Result<Q, String> {
        if depth > 96 {
            return Err("cyclic or deeply nested coefficient definition".into());
        }
        let hir = &self.cx.hir;
        let expr = hir.exprs[id].clone();
        let d = depth + 1;
        match expr {
            Expr::Number(n) => Ok(q(n)),
            Expr::Ref { name, .. } | Expr::ScalarRef(name) => {
                let next = hir
                    .define_body(&name)
                    .ok_or_else(|| format!("no exact scalar definition for `{name}`"))?;
                self.eval(next, d)
            }
            Expr::Neg(a) => Ok(-self.eval(a, d)?),
            Expr::Add(a, b) => Ok(self.eval(a, d)? + self.eval(b, d)?),
            Expr::Sub(a, b) => Ok(self.eval(a, d)? - self.eval(b, d)?),
            Expr::Mul(a, b) => Ok(self.eval(a, d)? * self.eval(b, d)?),
            Expr::Div(a, b) => {
                let den = self.eval(b, d)?;
                if den.is_zero() {
                    return Err("division by zero in coefficient expression".into());
                }
                Ok(self.eval(a, d)? / den)
            }
            Expr::Pow { base, exp } => {
                if !(0..=32).contains(&exp) {
                    return Err("coefficient powers must be between 0 and 32".into());
                }
                let value = self.eval(base, d)?;
                Ok((0..exp).fold(q(1), |x, _| x * value.clone()))
            }
            Expr::Scale(s, a) => {
                let scale = match s {
                    ScalarExpr::Int(n) => q(n),
                    ScalarExpr::Expr(e) => self.eval(e, d)?,
                    ScalarExpr::Var(n) => {
                        self.eval(hir.define_body(&n).ok_or("undefined scalar")?, d)?
                    }
                    _ => return Err("unsupported scalar in exchange coefficient".into()),
                };
                Ok(scale * self.eval(a, d)?)
            }
            Expr::Call { callee, args } if callee == "spin_exchange" => {
                let (target, i, j, order) = request(hir, &args)?;
                let key = (target.clone(), order);
                let eff = self
                    .cx
                    .effective
                    .iter()
                    .find(|e| e.name == target)
                    .ok_or("SW result has not been computed")?;
                if u32::from(order) > eff.order {
                    return Err("executed SW order is below the requested coefficient order".into());
                }
                let sites = eff.modes.len() / 2;
                if !self.cache.contains_key(&key) {
                    let terms = eff
                        .terms
                        .iter()
                        .find(|(e, _)| e == &[order])
                        .map_or(&[][..], |(_, t)| t.as_slice());
                    let transitions = project(terms, sites)?;
                    self.cache
                        .insert(key.clone(), exchanges(transitions, sites)?);
                }
                let index = (0..sites)
                    .flat_map(|a| (a + 1..sites).map(move |b| (a, b)))
                    .position(|p| p == (i, j))
                    .unwrap();
                Ok(self.cache[&key][index].clone())
            }
            _ => Err("unsupported exact coefficient expression".into()),
        }
    }
}

#[derive(Default, Serialize, Deserialize, JsonSchema)]
pub struct Params {}
pub struct SpinExchangePass;

impl Pass for SpinExchangePass {
    const NAME: &'static str = "sw.observables";
    type Params = Params;
    fn run(&self, node: &mut PassNode, cx: &mut PassCx, _: &Params) -> PassOutcome {
        let start = std::time::Instant::now();
        let result = (|| -> Result<_, String> {
            let mut eval = Evaluator {
                cx,
                cache: BTreeMap::new(),
            };
            let mut values = BTreeMap::new();
            let mut claims = 0;
            for (_, item) in cx.hir.items.iter() {
                match item {
                    Item::Define(def) if cx.hir.depends_on_spin_exchange(def.body) => {
                        values.insert(def.name.to_string(), eval.eval(def.body, 0)?);
                    }
                    Item::Claim(claim) => {
                        for clause in &claim.clauses {
                            if let ClaimKind::Equation {
                                approx,
                                exprs: Some((lhs, rhs)),
                                ..
                            } = clause
                                && (cx.hir.depends_on_spin_exchange(*lhs)
                                    || cx.hir.depends_on_spin_exchange(*rhs))
                            {
                                if *approx {
                                    return Err(
                                        "use exact equality for exact exchange coefficients".into(),
                                    );
                                }
                                let (left, right) = (eval.eval(*lhs, 0)?, eval.eval(*rhs, 0)?);
                                if left != right {
                                    return Err(format!(
                                        "exchange coefficient claim failed: computed {left}, expected {right}"
                                    ));
                                }
                                claims += 1;
                            }
                        }
                    }
                    _ => {}
                }
            }
            Ok((values, claims))
        })();
        match result {
            Ok((values, claims)) => {
                cx.observables.extend(values);
                if claims > 0 {
                    cx.verdicts.push((
                        format!("{claims} exchange coefficient claims"),
                        weyl_oracle::Verdict::Pass,
                    ));
                }
                node.state = NodeState::Done;
                let mut telemetry = weyl_mcp::TelemetryRecord::done(
                    &cx.run_id,
                    Self::NAME,
                    &node.out_err,
                    start.elapsed().as_millis() as u64,
                );
                telemetry.hints.extend(
                    cx.observables
                        .iter()
                        .map(|(n, v)| format!("{n} = {v} (exact coefficient)")),
                );
                PassOutcome::Done {
                    telemetry: Box::new(telemetry),
                }
            }
            Err(message) => {
                node.state = NodeState::Failed;
                PassOutcome::Failed(diagnostic(message))
            }
        }
    }
}
